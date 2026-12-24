//! The server's log: one line per event on stderr. `log.format = text`:
//! `similaripy-server: [warning: | error: ]message`; `json`: one object per
//! line, `{"ts", "level", "msg"}` (access lines: `msg` "access" + their
//! fields). Warnings:
//! served fine, but look (a view that allows nothing, a writer with no
//! token); errors: something failed (a view not served, a 500, a store that
//! doesn't list). Grep or alert on the prefix / `level`. Each line is built
//! in a per-thread buffer and written with one `write`: lines of different
//! threads never interleave.

use std::cell::RefCell;
use std::fmt::{Display, Write as _};
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{SystemTime, UNIX_EPOCH};

use similaripy_core::serving::Modified;

use crate::config::LogFormat;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Info,
    Warning,
    Error,
}

impl Level {
    fn as_str(self) -> &'static str {
        match self {
            Level::Info => "info",
            Level::Warning => "warning",
            Level::Error => "error",
        }
    }
}

/// `log.format = json` (set once by `init`, before the first line).
static JSON: AtomicBool = AtomicBool::new(false);

/// Panics since `init`, on any thread: `errors_total{code="internal"}` too.
pub(crate) static PANICS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static BUF: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The format for every line from here on; a panic is counted (`PANICS`)
/// and with JSON is a JSON `error` line too (else std's plain message).
/// main's first step.
pub fn init(format: LogFormat) {
    let json = format == LogFormat::Json;
    JSON.store(json, Relaxed);
    let plain = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        PANICS.fetch_add(1, Relaxed);
        if !json {
            return plain(p);
        }
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("?");
        // `p`: "panicked at file:line:\nmessage".
        error(format_args!("thread '{name}' {p}"));
    }));
}

/// `log.format = json`.
pub fn json() -> bool {
    JSON.load(Relaxed)
}

/// A line at `level`.
pub fn line(level: Level, msg: impl Display) {
    emit(|o| format_line(o, json(), now(), level, &msg));
}

pub fn info(msg: impl Display) {
    line(Level::Info, msg);
}

pub fn warning(msg: impl Display) {
    line(Level::Warning, msg);
}

pub fn error(msg: impl Display) {
    line(Level::Error, msg);
}

/// One call on `server.addr` (`log.access`): its request id, endpoint,
/// transport, outcome (`ok` or the error code) and handler time.
pub fn access(id: &str, endpoint: &str, transport: &str, code: &str, secs: f64) {
    let a = Access {
        id,
        endpoint,
        transport,
        code,
        ms: secs * 1e3,
    };
    emit(|o| format_access(o, json(), now(), &a));
}

pub struct Access<'a> {
    pub id: &'a str,
    pub endpoint: &'a str,
    pub transport: &'a str,
    pub code: &'a str,
    pub ms: f64,
}

/// The line `build` writes, then one `write` to stderr (a failed write is
/// dropped: nowhere to report it). The thread's buffer, or a fresh one when
/// it is busy (a line logged while building one: the panic hook) or gone
/// (thread exit): a log line never panics.
fn emit(build: impl FnOnce(&mut String)) {
    let write = |o: &mut String| {
        o.clear();
        build(o);
        o.push('\n');
        let _ = std::io::stderr().lock().write_all(o.as_bytes());
    };
    let mut build = Some(write);
    let _ = BUF.try_with(|b| {
        if let Ok(mut o) = b.try_borrow_mut() {
            (build.take().expect("once"))(&mut o);
        }
    });
    if let Some(write) = build {
        write(&mut String::new());
    }
}

/// Now, as RFC 3339 UTC with microseconds (the views' `modified` format).
fn now() -> Modified {
    let us = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros();
    Modified::from_micros(us as u64).unwrap_or_else(|_| Modified::from_micros(0).expect("0"))
}

fn format_line(o: &mut String, json: bool, ts: Modified, level: Level, msg: &dyn Display) {
    if json {
        let msg = msg.to_string();
        let msg = serde_json::to_string(&msg).expect("a string");
        let _ = write!(
            o,
            r#"{{"ts":"{ts}","level":"{}","msg":{msg}}}"#,
            level.as_str()
        );
    } else {
        let tag = match level {
            Level::Info => "",
            Level::Warning => "warning: ",
            Level::Error => "error: ",
        };
        let _ = write!(o, "similaripy-server: {tag}{msg}");
    }
}

fn format_access(o: &mut String, json: bool, ts: Modified, a: &Access) {
    if json {
        // The id is printable ASCII (`request_id`), the rest fixed names:
        // escaped anyway.
        let id = serde_json::to_string(a.id).expect("a string");
        let _ = write!(
            o,
            r#"{{"ts":"{ts}","level":"info","msg":"access","request_id":{id},"endpoint":"{}","transport":"{}","code":"{}","ms":{:.3}}}"#,
            a.endpoint, a.transport, a.code, a.ms
        );
    } else {
        let _ = write!(
            o,
            "similaripy-server: access: request {} {} {} {} {:.3} ms",
            a.id, a.endpoint, a.transport, a.code, a.ms
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ts() -> Modified {
        Modified::from_micros(1_765_040_450_112_588).unwrap()
    }

    #[test]
    fn text_lines_are_unchanged() {
        let mut o = String::new();
        format_line(&mut o, false, ts(), Level::Warning, &"a view \"x\"");
        assert_eq!(o, "similaripy-server: warning: a view \"x\"");
        o.clear();
        format_line(&mut o, false, ts(), Level::Info, &"listening");
        assert_eq!(o, "similaripy-server: listening");
    }

    #[test]
    fn json_lines_parse_with_their_fields() {
        let mut o = String::new();
        // Quotes, a newline (the start-up config), a control char: escaped.
        let msg = "config:\n[model]\npath = \"/m\"\t\u{1}";
        format_line(&mut o, true, ts(), Level::Error, &msg);
        assert!(!o.contains('\n'), "{o}");
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v["ts"], "2025-12-06T17:00:50.112588Z");
        assert_eq!(v["level"], "error");
        assert_eq!(v["msg"], msg);
        assert_eq!(v.as_object().unwrap().len(), 3);
    }

    #[test]
    fn access_lines() {
        let a = Access {
            id: "abc-1",
            endpoint: "recommend",
            transport: "http",
            code: "ok",
            ms: 0.4219,
        };
        let mut o = String::new();
        format_access(&mut o, false, ts(), &a);
        assert_eq!(
            o,
            "similaripy-server: access: request abc-1 recommend http ok 0.422 ms"
        );
        o.clear();
        format_access(&mut o, true, ts(), &a);
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v["msg"], "access");
        assert_eq!(
            (
                &v["transport"],
                &v["request_id"],
                &v["code"],
                v["ms"].as_f64()
            ),
            (
                &serde_json::json!("http"),
                &serde_json::json!("abc-1"),
                &serde_json::json!("ok"),
                Some(0.422)
            )
        );
    }
}
