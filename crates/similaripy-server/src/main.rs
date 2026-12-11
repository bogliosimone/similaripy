//! `similaripy-server --model DIR`: serves a `SparseKNN.save_model` directory.
//! Logs go to stderr. Exit 0 after a SIGTERM / SIGINT shutdown, 1 on any
//! error (config, model, bind, a second signal).

use std::net::TcpListener;
use std::sync::Arc;

use similaripy_core::serving::Model;
use similaripy_server::config::{Cli, parse, version};
use similaripy_server::{App, log, router, serve, serve_writes, write_router};

const USAGE: &str = "\
similaripy-server [--config FILE] [--section.key VALUE ...]
  Experimental. No auth, no TLS: run it on a private network only (it binds
  127.0.0.1 by default; put an ingress / mesh with TLS and auth in front).

Config: built-in defaults < FILE (TOML) < env SIMILARIPY_<SECTION>__<KEY> < flags.
  --model.path DIR            a SparseKNN.save_model directory (required); a symlink is
                              resolved once at start (then set model.name)
  --model.mmap BOOL           map the model's files; default true
  --model.name NAME           the model name in every answer; default the directory's name
  --server.addr HOST:PORT     default 127.0.0.1:8080
  --server.threads N          one Worker each; default: P-cores (macOS), available CPUs (Linux)
  --server.block_size B       auto | off | N entries; default auto (from threads)
  --limits.max_k N            reject a larger k; default 2000
  --limits.max_history_ids N  history ids a request uses; default 0 (no cap, as Python)
  --limits.history_policy P   keep_first | keep_last (the max_history_ids kept) | reject; default keep_first
  --limits.max_body_bytes N   reject a larger request body (JSON 413, gRPC OUT_OF_RANGE); default 1048576
  --limits.max_score_ids N    reject a score request with more ids; default 10000
  --limits.max_batch N        reject a batch request with more queries; default 64
  --limits.max_connections N  open connections; more wait in the OS backlog; default 1024
  --limits.max_view_body_bytes N  reject a larger view write body (413); default 67108864 (64 MiB)
  --views.path DIR|URL        the views store: a folder of NAME.view files or s3://BUCKET/PREFIX
                              (AWS_* env: keys / role, AWS_REGION, AWS_ENDPOINT); the server's
                              own, written through the view API; default empty (no views).
                              NAME: 1-64 of a-z 0-9 _ -. A request without views: the whole model
  --views.reload_interval S   seconds between checks of the store: new / changed views are
                              served from the next request on, views gone two checks in a row
                              are removed; 0 = read at start only; default 10
  --views.write_addr HOST:PORT  the writer's own address (view writes, JSON; one writer per
                              store); default empty (not a writer)
  --views.max_views N         views served at most (more in the store at start: a start
                              error); default 1024
  --timeouts.header_read S    seconds to send a request's headers (and a JSON body: else 408),
                              the first bytes after connecting, HTTP/1.1 keep-alive idle; default 30
  --timeouts.drain_delay S    after SIGTERM / SIGINT: seconds still accepting with /ready 503
                              (Kubernetes: e.g. 5); default 0
  --timeouts.shutdown_grace S then seconds for open requests to finish; default 10
                              (a second signal exits at once, code 1)
  --timeouts.view_write S     seconds a view write's body has to arrive (408); default 60
  --log.format F              text | json (one object per line: ts, level, msg); default text
  --log.access BOOL           one line per call on server.addr; default false
  --log.access_min_ms MS      with log.access: only calls at least this slow (0 = every call); default 0
  e.g. SIMILARIPY_LIMITS__MAX_K=500 = --limits.max_k 500 = [limits] max_k = 500
Short forms: --model, --addr.
  --print-config   print the resolved config (TOML) and exit
  --version, --help";

fn main() {
    similaripy_server::mark_start();
    if let Err(e) = run() {
        log::error(e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    // Non-UTF-8 env vars can't be config (names are ASCII): skipped.
    let env = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)));
    let cli =
        parse(std::env::args().skip(1), env).map_err(|e| format!("{e} (--help for usage)"))?;
    let cfg = match cli {
        Cli::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        Cli::Version => {
            println!("{}", version());
            return Ok(());
        }
        Cli::PrintConfig(cfg) => {
            print!("{}", cfg.to_toml());
            return Ok(());
        }
        Cli::Run(cfg) => cfg,
    };
    log::init(cfg.log.format);
    if log::json() {
        log::info(format_args!("{}\nconfig:\n{}", version(), cfg.to_toml()));
    } else {
        eprint!("{}\nconfig:\n{}", version(), cfg.to_toml());
    }
    let addr = cfg.server.addr.clone();
    // Resolved once: each file is opened through `dir`, so a symlink flipped
    // to another version mid-load would mix two models' files.
    let path = &cfg.model.path;
    let dir = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let t = std::time::Instant::now();
    let model = match cfg.model.mmap {
        // SAFETY: `model.mmap`'s documented contract (docs/server-config.md):
        // a saved model is never changed in place, a new version goes to a
        // new directory.
        true => unsafe { Model::load_mapped(&dir) },
        false => Model::load(&dir),
    }
    .map_err(|e| e.to_string())?;
    let loaded = t.elapsed();
    // Which similaripy saved it: the start-up log only
    let written_by = std::fs::read_to_string(dir.join("meta.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|m| m["written_by"].as_str().map(String::from))
        .unwrap_or_else(|| "?".into());
    if cfg.model.name == "model" {
        log::warning(
            "model.name is \"model\" (the directory's name): set model.name to tell model \
             versions apart in answers",
        );
    }
    let name = cfg.model.name.clone();
    let (ids, recommendable) = (model.n_ids(), model.n_recommendable());
    let threads = cfg.server.threads;
    let write_addr = cfg.views.write_addr.clone();
    // The token's value is never printed (`/config` and `--print-config` don't have it).
    // Read by a writer only: a reader sharing the env never fails on it.
    let token = match write_addr.as_str() {
        "" => None,
        _ => std::env::var_os("SIMILARIPY_VIEWS_TOKEN").map(|t| t.into_encoded_bytes()),
    };
    let has_token = token.is_some();
    let app = App::new(model, cfg).and_then(|a| a.views_token(token));
    let app = Arc::new(app?);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("{addr}: {e}"))?;
    // Bound before serving: a taken write address is a start error.
    let writes = match write_addr.as_str() {
        "" => None,
        a => Some(TcpListener::bind(a).map_err(|e| format!("views.write_addr {a}: {e}"))?),
    };
    // The bound address (port 0 = a free one)
    let addr = listener.local_addr().map_or(addr, |a| a.to_string());
    log::info(format_args!(
        "model {name:?} = {} ({ids} ids, {recommendable} recommendable, written by {written_by}, loaded \
         in {loaded:.1?}), {threads} threads, block {}, listening on {addr}",
        dir.display(),
        app.block(),
    ));
    for (level, line) in app.describe_views() {
        log::line(level, line);
    }
    if let Some(w) = writes {
        let at = w.local_addr().map_or(write_addr, |a| a.to_string());
        let (level, guard) = match has_token {
            true => (log::Level::Info, "SIMILARIPY_VIEWS_TOKEN required"),
            false => (
                log::Level::Warning,
                "no SIMILARIPY_VIEWS_TOKEN: anyone who reaches it can change the views",
            ),
        };
        log::line(level, format_args!("view writes on {at} ({guard})"));
        let (app, r) = (app.clone(), write_router(app.clone()));
        std::thread::Builder::new()
            .name("similaripy-writes".into())
            .spawn(move || {
                if let Err(e) = serve_writes(w, app, r) {
                    log::error(format_args!("writes: {e}: view writes stopped"));
                }
            })
            .map_err(|e| e.to_string())?;
    }
    serve(listener, app.clone(), router(app), shutdown()).map_err(|e| e.to_string())
}

/// The first SIGTERM / SIGINT (Ctrl-C) starts the graceful shutdown; a
/// second one exits at once with 1. The handlers are installed when `serve`
/// starts accepting: a signal before that (model load, warm-up) has the
/// default action (the process ends, nothing to drain).
async fn shutdown() {
    // One pair of handlers for both signals: none lost in between.
    let mut signals = Signals::new();
    let first = signals.next().await;
    log::info(format_args!("{first}: shutting down (again to exit now)"));
    tokio::spawn(async move {
        let second = signals.next().await;
        log::info(format_args!("{second} again: exiting now"));
        std::process::exit(1);
    });
}

#[cfg(unix)]
struct Signals(tokio::signal::unix::Signal, tokio::signal::unix::Signal);

#[cfg(unix)]
impl Signals {
    fn new() -> Self {
        use tokio::signal::unix::{SignalKind, signal};
        Self(
            signal(SignalKind::terminate()).expect("a SIGTERM handler"),
            signal(SignalKind::interrupt()).expect("a SIGINT handler"),
        )
    }

    async fn next(&mut self) -> &'static str {
        tokio::select! {
            _ = self.0.recv() => "SIGTERM",
            _ = self.1.recv() => "SIGINT",
        }
    }
}

#[cfg(not(unix))]
struct Signals;

#[cfg(not(unix))]
impl Signals {
    fn new() -> Self {
        Self
    }

    async fn next(&mut self) -> &'static str {
        let _ = tokio::signal::ctrl_c().await;
        "Ctrl-C"
    }
}

#[cfg(test)]
mod tests {
    /// `--help` lists every key `--print-config` prints, as `--section.key`.
    #[test]
    fn usage_lists_every_key() {
        let cfg = similaripy_server::Config::default().to_toml();
        let mut section = "";
        for line in cfg.lines() {
            if let Some(s) = line.strip_prefix('[') {
                section = s.trim_end_matches(']');
            } else if let Some((key, _)) = line.split_once(" = ") {
                let flag = format!("--{section}.{key} ");
                assert!(super::USAGE.contains(&flag), "{flag:?} not in USAGE");
            }
        }
    }
}
