//! Named views: the core `ViewTable` of the served model, filled from the
//! views store (`views.path`, design rule 14): one file per view,
//! `NAME.view` (`view_file::ViewFile`), in a folder or under an S3 prefix.
//! Each check lists the store once. A folder: the first `HEAD` bytes of
//! every view file are read; equal to the bytes held (and the same size) =
//! unchanged (the header names the view's state: rule 18). S3: the
//! listing's size + ETag (a hash of the content) say it, no read (LB10: one
//! LIST page per 1000 views, no GET when nothing changed). Else the whole
//! file is read, decoded and installed. A bad file keeps the view it
//! had (listed with its `error`), a name gone two checks in a row is
//! removed, a read error is retried once (an NFS `ESTALE`) before it counts.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::prefix::PrefixStore;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, PutPayload};
use similaripy_core::serving::valid_name;
use similaripy_core::serving::{View, ViewKind, ViewRecord, ViewTable};

use crate::log::{self, Level};
use crate::metrics::Counter;
use crate::view_file::ViewFile;
use crate::{Code, Fail};

/// A view file's name: `NAME.view`.
pub const SUFFIX: &str = ".view";

/// Bytes read per view file per check: the header's 5 lines (< 160 bytes)
/// and the first ids. A writer changes `version` and `modified` with every
/// change, so equal first bytes = the same state.
const HEAD: u64 = 192;

/// The views store: a folder, or an S3 prefix.
pub struct Store {
    inner: Arc<dyn ObjectStore>,
    /// S3: a change is seen in the listing (size + ETag), not by reading.
    by_listing: bool,
    /// A folder's path (None: S3).
    dir: Option<std::path::PathBuf>,
}

/// The store at `path`: `s3://BUCKET[/PREFIX]` (credentials, region and an
/// endpoint from the `AWS_*` environment: keys, web identity, ECS / EKS,
/// instance role), else a folder that must exist.
pub fn open(path: &Path) -> Result<Store, String> {
    let fail = |e: &dyn std::fmt::Display| format!("views.path {}: {e}", path.display());
    if let Some(rest) = path.to_str().and_then(|p| p.strip_prefix("s3://")) {
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        let s3 = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .build()
            .map_err(|e| fail(&e))?;
        let prefix = prefix.trim_matches('/');
        let inner: Arc<dyn ObjectStore> = match prefix {
            "" => Arc::new(s3),
            p => Arc::new(PrefixStore::new(s3, p)),
        };
        return Ok(Store {
            inner,
            by_listing: true,
            dir: None,
        });
    }
    if !path.is_dir() {
        return Err(fail(&"not a readable folder"));
    }
    // A writer's puts are durable when they return: the file and the
    // folder synced (deletes: `delete_view` syncs the folder).
    let fs = LocalFileSystem::new_with_prefix(path)
        .map_err(|e| fail(&e))?
        .with_fsync(true);
    Ok(Store {
        inner: Arc::new(fs),
        by_listing: false,
        dir: Some(path.to_path_buf()),
    })
}

/// What tells a file's state without reading it on S3: its ETag (or, from
/// a store without one, its last-modified time).
fn listed(meta: &ObjectMeta) -> Bytes {
    match &meta.e_tag {
        Some(t) => Bytes::from(t.clone()),
        None => Bytes::from(meta.last_modified.to_rfc3339()),
    }
}

/// Per view name, beside the table: requests per server thread, failed
/// reads and the last failure (None: none). Kept while the name is in the
/// store (a removed view's go with it: a re-added name starts at 0).
pub struct Side {
    pub served: Box<[Counter]>,
    pub errors: AtomicU64,
    error: Mutex<Option<String>>,
}

impl Side {
    fn new(threads: usize) -> Self {
        Self {
            served: (0..threads).map(|_| Counter::default()).collect(),
            errors: AtomicU64::new(0),
            error: Mutex::new(None),
        }
    }

    pub fn error(&self) -> Option<String> {
        self.error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Sets the failure; counted (and true) only when it differs from the
    /// current one: once per change, not once per check.
    fn fail(&self, e: String) -> bool {
        let mut cur = self.error.lock().unwrap_or_else(PoisonError::into_inner);
        if cur.as_deref() == Some(&e) {
            return false;
        }
        *cur = Some(e);
        self.errors.fetch_add(1, Relaxed);
        true
    }

    fn clear(&self) {
        *self.error.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// The names' side data, by name.
pub type Sides = BTreeMap<String, Arc<Side>>;

/// What the reader knows of the store between checks.
#[derive(Default)]
pub struct Reader {
    /// Per view file read: its size, its first `HEAD` bytes (S3: its ETag)
    /// and whether they belong to a bad file (a good one is in the table).
    /// The size too: a file read while written in place (cut, so bad) then
    /// finished has the same first bytes.
    held: BTreeMap<String, (u64, Bytes, bool)>,
    /// Names absent on the last check, still served: absent on the next
    /// one too = gone (an `rm` + `cp` sync never drops a view).
    missing: BTreeSet<String>,
    /// Files with a bad name and names past `max_views`: logged once while
    /// they stay.
    bad: BTreeSet<String>,
    skipped: BTreeSet<String>,
    /// The store failed to list on the last check (logged once).
    pub failed: bool,
}

impl Reader {
    /// Names past `max_views` at the last check.
    pub fn past_max(&self) -> usize {
        self.skipped.len()
    }

    /// Every file read again at the next check (a new table: a swap).
    /// Returns what was held: `remember` it back if the swap fails.
    pub fn forget(&mut self) -> BTreeMap<String, (u64, Bytes, bool)> {
        std::mem::take(&mut self.held)
    }

    pub fn remember(&mut self, held: BTreeMap<String, (u64, Bytes, bool)>) {
        self.held = held;
    }
}

/// A check's outcome: a view installed or removed (`view_reloads_total`; a
/// failure alone is not one), the log lines (each change once).
pub struct Checked {
    pub changed: bool,
    pub lines: Vec<(Level, String)>,
}

/// One check of `store` into `table`; `sides` gets the names listed (and
/// loses those removed). Err: the store didn't list (nothing changed).
pub async fn check(
    store: &Store,
    cfg: &crate::config::Views,
    table: &ViewTable,
    sides: &mut Sides,
    r: &mut Reader,
    threads: usize,
) -> Result<Checked, String> {
    let mut out = Checked {
        changed: false,
        lines: vec![],
    };
    let (by_listing, store) = (store.by_listing, &*store.inner);
    let listing = twice(|| store.list_with_delimiter(None))
        .await
        .map_err(|e| format!("views.path {}: {e}", cfg.path.display()))?;
    // The view files now, by name (sub-folders and other files ignored).
    let mut now = BTreeMap::new();
    let mut bad = BTreeSet::new();
    for o in listing.objects {
        let Some(file) = o.location.filename() else {
            continue;
        };
        // Dot-files: a writer's temp files, never views.
        let Some(name) = file.strip_suffix(SUFFIX).filter(|_| !file.starts_with('.')) else {
            continue;
        };
        if !valid_name(name) {
            if !r.bad.contains(file) {
                out.lines.push((
                    Level::Warning,
                    format!("{file}: not a view name (1-64 of a-z 0-9 _ -): skipped"),
                ));
            }
            bad.insert(file.to_string());
            continue;
        }
        now.insert(name.to_string(), o);
    }
    r.bad = bad;
    // At most `max_views`: the names listed here keep their place (a file
    // added past the limit never pushes out a served view), new ones take
    // the free places in name order; the rest listed with an error. At
    // start (nothing listed) more is a start error (`App::new`).
    let max = cfg.max_views;
    let placed = |n: &String| sides.contains_key(n) && !r.skipped.contains(n);
    let (mut ranked, new): (Vec<String>, Vec<String>) = now.keys().cloned().partition(placed);
    ranked.extend(new);
    let past = ranked.split_off(max.min(ranked.len()));
    for name in &past {
        now.remove(name);
        let side = sides
            .entry(name.clone())
            .or_insert_with(|| Arc::new(Side::new(threads)));
        if table.load().get(name).is_some() {
            let _ = table.delete(name);
            out.changed = true;
        }
        r.held.remove(name);
        if side.fail(format!("past views.max_views = {max}: not served")) {
            out.lines.push((
                Level::Error,
                format!("view {name:?}: past views.max_views = {max}: skipped"),
            ));
        }
    }
    r.skipped = past.into_iter().collect();

    // Gone between the listing and the read: absent, as if not listed.
    let mut gone = BTreeSet::new();
    for (name, meta) in &now {
        let side = sides
            .entry(name.clone())
            .or_insert_with(|| Arc::new(Side::new(threads)));
        let at = &meta.location;
        // A 0-byte file reads as empty (no range past its end): a bad file.
        let head = match meta.size {
            _ if by_listing => Ok(listed(meta)),
            0 => Ok(Bytes::new()),
            n => twice(|| store.get_range(at, 0..n.min(HEAD))).await,
        };
        let head = match head {
            Ok(b) => b,
            Err(object_store::Error::NotFound { .. }) => {
                gone.insert(name.clone());
                continue;
            }
            Err(e) => {
                if side.fail(format!("read: {e}")) {
                    out.lines
                        .push(failed(name, &side.error().unwrap_or_default(), table));
                }
                continue;
            }
        };
        if let Some((size, held, was_bad)) = r.held.get(name)
            && (*size, held) == (meta.size, &head)
        {
            // Unchanged; a passing read error since the good read is over.
            if !was_bad {
                side.clear();
            }
            continue;
        }
        // ponytail: S3: a put between the listing and this read installs the
        // newer state under the older ETag: the next check reads it once more.
        let whole = match meta.size <= HEAD && !by_listing {
            true => Ok(head.clone()),
            false => twice(|| async { store.get(at).await?.bytes().await }).await,
        };
        let bytes = match whole {
            Ok(b) => b,
            Err(object_store::Error::NotFound { .. }) => {
                gone.insert(name.clone());
                continue;
            }
            Err(e) => {
                if side.fail(format!("read: {e}")) {
                    out.lines
                        .push(failed(name, &side.error().unwrap_or_default(), table));
                }
                continue;
            }
        };
        // Decode and mask on the caller's runtime: the views thread's, or
        // the writes thread's (`put_view` / `patch_view`); never a serving one.
        let put = ViewFile::decode(&bytes).and_then(|f| {
            let (mask, _, _) = table.mask_of_ids(f.kind, &f.ids);
            table
                .put(name, View::new(mask, f.version, f.modified))
                .map_err(|e| e.to_string())
        });
        match put {
            Ok(rec) => {
                side.clear();
                r.held.insert(name.clone(), (meta.size, head, false));
                out.changed = true;
                let items = table.load().get(name).map_or(0, |v| v.model().n_kept());
                let (level, warn) = match rec.allowed {
                    0 => (Level::Warning, " (every answer will be empty)"),
                    _ => (Level::Info, ""),
                };
                out.lines.push((level, format!(
                    "view {name:?}: {} version {} ({}), {} of its ids known, allows {} of {items} items{warn}",
                    rec.kind.as_str(),
                    rec.version,
                    rec.modified,
                    rec.known,
                    rec.allowed,
                )));
            }
            Err(e) => {
                // Held: counted and logged once until the file changes.
                r.held.insert(name.clone(), (meta.size, head, true));
                if side.fail(e.clone()) {
                    out.lines.push(failed(name, &e, table));
                }
            }
        }
    }

    // Gone: absent now (or between the listing and the read) and on the
    // last check too.
    let present: BTreeSet<&String> = now.keys().filter(|n| !gone.contains(*n)).collect();
    let mut missing = BTreeSet::new();
    let known: Vec<String> = sides.keys().cloned().collect();
    for name in known {
        if present.contains(&name) || r.skipped.contains(&name) {
            continue;
        }
        if !r.missing.contains(&name) {
            missing.insert(name);
            continue;
        }
        if table.load().get(&name).is_some() {
            let _ = table.delete(&name);
        }
        sides.remove(&name);
        r.held.remove(&name);
        out.changed = true;
        out.lines.push((
            Level::Info,
            format!("view {name:?}: its file is gone: removed"),
        ));
    }
    r.missing = missing;
    Ok(out)
}

/// A failed read's log line: the view keeps what it served, or isn't served.
fn failed(name: &str, e: &str, table: &ViewTable) -> (Level, String) {
    let then = match table.load().get(name) {
        Some(_) => "serving the previous state",
        None => "not served",
    };
    (Level::Error, format!("view {name:?}: {e} ({then})"))
}

/// `f`, once more after an error other than `NotFound` (covers a file
/// replaced under an NFS reader: `ESTALE`, LB11).
async fn twice<T, F, Fut>(f: F) -> object_store::Result<T>
where
    F: Fn() -> Fut,
    Fut: Future<Output = object_store::Result<T>>,
{
    match f().await {
        Err(e) if !matches!(e, object_store::Error::NotFound { .. }) => f().await,
        r => r,
    }
}

/// `GET /v1/views`' entry: the core's record, or only `name` + `error` for
/// a view this instance never loaded.
#[derive(serde::Serialize)]
pub struct Entry {
    pub name: String,
    pub kind: Option<&'static str>,
    pub version: Option<u64>,
    pub modified: Option<String>,
    pub known: Option<usize>,
    pub allowed: Option<usize>,
    pub error: Option<String>,
}

/// Every name's entry, by name.
pub fn entries(table: &ViewTable, sides: &Sides) -> Vec<Entry> {
    let mut records: BTreeMap<String, _> = table
        .list()
        .into_iter()
        .map(|r| (r.name.clone(), r))
        .collect();
    let names: BTreeSet<String> = sides.keys().chain(records.keys()).cloned().collect();
    names
        .into_iter()
        .map(|name| {
            let r = records.remove(&name);
            let error = sides.get(&name).and_then(|s| s.error());
            Entry {
                kind: r.as_ref().map(|r| r.kind.as_str()),
                version: r.as_ref().map(|r| r.version),
                modified: r.as_ref().map(|r| r.modified.to_string()),
                known: r.as_ref().map(|r| r.known),
                allowed: r.as_ref().map(|r| r.allowed),
                error,
                name,
            }
        })
        .collect()
}

/// The start-up log's lines: one per view, then the memory they hold.
pub fn describe(table: &ViewTable, sides: &Sides, items: usize) -> Vec<(Level, String)> {
    let entries = entries(table, sides);
    let mut lines: Vec<(Level, String)> = entries
        .iter()
        .map(|e| match (&e.error, e.allowed) {
            (Some(err), None) => (
                Level::Error,
                format!("view {:?}: {err} (not served)", e.name),
            ),
            (Some(err), Some(_)) => (
                Level::Error,
                format!("view {:?}: {err} (serving the previous state)", e.name),
            ),
            (None, a) => {
                // As a check's line: a view that lets nothing through
                let (level, warn) = match a {
                    Some(0) => (Level::Warning, " (every answer will be empty)"),
                    _ => (Level::Info, ""),
                };
                let line = format!(
                    "view {:?}: {} version {} ({}), allows {} of {items} items{warn}",
                    e.name,
                    e.kind.unwrap_or_default(),
                    e.version.unwrap_or_default(),
                    e.modified.as_deref().unwrap_or_default(),
                    a.unwrap_or_default(),
                );
                (level, line)
            }
        })
        .collect();
    let loaded = entries.iter().filter(|e| e.allowed.is_some()).count();
    if loaded > 0 {
        let each = items.div_ceil(64) * 8;
        lines.push((
            Level::Info,
            format!(
                "views: {loaded} x {each} B = {} KiB",
                (loaded * each).div_ceil(1024)
            ),
        ));
    }
    lines
}

/// View `name`'s file in the store.
fn file(name: &str) -> object_store::path::Path {
    object_store::path::Path::from(format!("{name}{SUFFIX}"))
}

/// The ids as a set: ascending, no duplicates.
fn set_of(ids: &[i64]) -> Vec<i64> {
    let mut set = ids.to_vec();
    set.sort_unstable();
    set.dedup();
    set
}

/// The store's file of `name`, decoded: Ok(None) = no file, Err = a read
/// error or a bad file.
async fn read_file(store: &Store, name: &str) -> Result<Option<ViewFile>, String> {
    let at = file(name);
    match twice(|| async { store.inner.get(&at).await?.bytes().await }).await {
        Ok(b) => ViewFile::decode(&b).map(Some),
        Err(object_store::Error::NotFound { .. }) => Ok(None),
        Err(e) => Err(format!("read: {e}")),
    }
}

/// `read_file`, None for any failure (a `PUT` over it is the repair; a
/// store that is down fails the put).
async fn stored(store: &Store, name: &str) -> Option<ViewFile> {
    read_file(store, name).await.ok().flatten()
}

/// A name the check skips (past `views.max_views`): a write
/// would be served here, then dropped by the next check. After a `DELETE`
/// frees a slot, the next check serves it (its file is there): the message
/// says so.
fn past_max(name: &str, max: usize) -> Fail {
    let e = format!(
        "view {name:?} was past views.max_views = {max} at the last check: not served; if a \
         delete freed a slot since, the next check serves it (retry after views.reload_interval)"
    );
    Fail(Code::ViewsOverMax, e)
}

/// One view write (`PUT` / `PATCH` / `DELETE`) under the caller's
/// `App.reader` lock (one write or check at a time): the store, the limits,
/// the table it serves into, a copy of the sides (the caller keeps it after)
/// and the reader's state.
pub struct Write<'a> {
    pub store: &'a Store,
    pub cfg: &'a crate::config::Views,
    pub table: &'a ViewTable,
    pub sides: Sides,
    pub r: &'a mut Reader,
    pub threads: usize,
}

impl Write<'_> {
    /// `f` written as view `name`'s file, then served here, held as written. A
    /// put that errors is read back: written after all = done (e.g. a failed
    /// folder sync after the rename), else `store_error`, nothing changed.
    async fn write_file(&mut self, name: &str, f: &ViewFile) -> Result<ViewRecord, Fail> {
        let store = self.store;
        let bytes = Bytes::from(f.encode());
        let at = file(name);
        let held = match store.inner.put(&at, PutPayload::from(bytes.clone())).await {
            // As a check holds it: the listing's ETag (S3), else the first bytes.
            Ok(put) if store.by_listing => put.e_tag.map(|t| (bytes.len() as u64, Bytes::from(t))),
            Ok(_) => Some((
                bytes.len() as u64,
                bytes.slice(..bytes.len().min(HEAD as usize)),
            )),
            Err(e) => match stored(store, name).await {
                Some(back) if back == *f => None,
                _ => return Err(Fail(Code::StoreError, format!("view {name:?}: write: {e}"))),
            },
        };
        self.serve_file(name, f, held)
    }

    /// The record of `name` served from `f` (installed in `table`, its side's
    /// error cleared, its file held as `held`: the next check doesn't read it
    /// again; None: read it once more).
    fn serve_file(
        &mut self,
        name: &str,
        f: &ViewFile,
        held: Option<(u64, Bytes)>,
    ) -> Result<ViewRecord, Fail> {
        let (mask, _, _) = self.table.mask_of_ids(f.kind, &f.ids);
        let record = self
            .table
            .put(name, View::new(mask, f.version, f.modified))?;
        let threads = self.threads;
        self.sides
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(Side::new(threads)))
            .clear();
        self.r.missing.remove(name);
        match held {
            Some((size, key)) => self.r.held.insert(name.to_string(), (size, key, false)),
            None => self.r.held.remove(name),
        };
        Ok(record)
    }

    /// The record of `name` as stored in `f`, a write with no change: the
    /// served view if it is `f`'s state, else served from `f` now (a check may
    /// not have read it yet).
    fn as_stored(&mut self, name: &str, f: &ViewFile) -> Result<ViewRecord, Fail> {
        let same = self
            .table
            .load()
            .get(name)
            .map(|v| v.record(name))
            .filter(|h| (h.version, h.modified) == (f.version, f.modified));
        match same {
            Some(h) => Ok(h),
            None => self.serve_file(name, f, None),
        }
    }

    /// `PUT`: view `name` = `kind` + `ids` in the store, then served here (from
    /// this call on: the writer reads its own writes). The same kind and set as
    /// the stored file: no write, `version` kept. A bad or unreadable file is
    /// replaced (the repair: `version` = the held one + 1, or 1). Under the
    /// caller's `App.reader` lock (one write or check at a time).
    pub async fn put_view(
        &mut self,
        name: &str,
        kind: ViewKind,
        ids: &[i64],
    ) -> Result<(ViewRecord, usize, usize), Fail> {
        let (store, cfg, table) = (self.store, self.cfg, self.table);
        if self.r.skipped.contains(name) {
            return Err(past_max(name, cfg.max_views));
        }
        // The call's counts: ids as passed (duplicates counted), unknown ones.
        let (_, given, unknown) = table.mask_of_ids(kind, ids);
        let counts = |rec| (rec, given, unknown);
        let set = set_of(ids);
        let old = stored(store, name).await;
        if let Some(f) = old
            .as_ref()
            .filter(|f| f.kind == kind && set_of(&f.ids) == set)
        {
            return self.as_stored(name, f).map(counts);
        }
        if !self.sides.contains_key(name) && self.sides.len() >= cfg.max_views {
            let max = cfg.max_views;
            let e = format!("view {name:?}: a new name past views.max_views = {max}");
            return Err(Fail(Code::ViewsOverMax, e));
        }
        let held = table.load().get(name).map(|v| v.record(name).version);
        let Some(version) = old.map(|f| f.version).max(held).unwrap_or(0).checked_add(1) else {
            let e = format!("view {name:?} is at the last version");
            return Err(Fail(Code::BadViewUpdate, e));
        };
        let f = ViewFile {
            kind,
            version,
            modified: table.next_modified()?,
            ids: set,
        };
        self.write_file(name, &f).await.map(counts)
    }

    /// `PATCH`: Python's `update_view` through the store: the view's file read,
    /// `add` and `remove` applied to its list (the store keeps ids the model
    /// doesn't know), a whole new file written. No file: `unknown_view`; an id
    /// in both, or a view at the last `version`: `bad_view_update`; the file
    /// unreadable or bad: `store_error`, nothing changed. No change to the
    /// list (empty, ids already in or out): no write, `version` kept.
    pub async fn patch_view(
        &mut self,
        name: &str,
        add: &[i64],
        remove: &[i64],
    ) -> Result<(ViewRecord, usize, usize), Fail> {
        let (store, cfg, table) = (self.store, self.cfg, self.table);
        if self.r.skipped.contains(name) {
            return Err(past_max(name, cfg.max_views));
        }
        // The call's counts: ids as passed (duplicates counted), unknown ones.
        let (_, a, unknown_a) = table.mask_of_ids(ViewKind::Include, add);
        let (_, b, unknown_b) = table.mask_of_ids(ViewKind::Include, remove);
        let counts = |rec| (rec, a + b, unknown_a + unknown_b);
        let (add, remove) = (set_of(add), set_of(remove));
        if let Some(id) = add.iter().find(|id| remove.binary_search(id).is_ok()) {
            let e = format!("id {id} is in both add and remove");
            return Err(Fail(Code::BadViewUpdate, e));
        }
        let old = match read_file(store, name).await {
            Ok(Some(f)) => f,
            Ok(None) => return Err(Fail(Code::UnknownView, format!("no view named {name:?}"))),
            Err(e) => return Err(Fail(Code::StoreError, format!("view {name:?}: {e}"))),
        };
        let mut list: BTreeSet<i64> = old.ids.iter().copied().collect();
        list.extend(&add);
        list.retain(|id| remove.binary_search(id).is_err());
        let ids: Vec<i64> = list.into_iter().collect();
        if ids == set_of(&old.ids) {
            return self.as_stored(name, &old).map(counts);
        }
        let Some(version) = old.version.checked_add(1) else {
            let e = format!("view {name:?} is at the last version");
            return Err(Fail(Code::BadViewUpdate, e));
        };
        let f = ViewFile {
            kind: old.kind,
            version,
            modified: table.next_modified()?,
            ids,
        };
        self.write_file(name, &f).await.map(counts)
    }

    /// `DELETE`: view `name`'s file removed from the store, then here. No such
    /// view (served or listed with an error) is `unknown_view`; a file already
    /// gone is not an error. A delete that errors is read back as `put_view`.
    pub async fn delete_view(&mut self, name: &str) -> Result<(), Fail> {
        let (store, table) = (self.store, self.table);
        let at = file(name);
        // Known here, or a file this instance hasn't listed yet (S3 deletes a
        // missing key without an error: ask first).
        let known = table.load().get(name).is_some() || self.sides.contains_key(name);
        if !known {
            match store.inner.head(&at).await {
                Ok(_) => {}
                Err(object_store::Error::NotFound { .. }) => {
                    let e = format!("no view named {name:?}");
                    return Err(Fail(Code::UnknownView, e));
                }
                Err(e) => {
                    let e = format!("view {name:?}: delete: {e}");
                    return Err(Fail(Code::StoreError, e));
                }
            }
        }
        match store.inner.delete(&at).await {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => match store.inner.head(&at).await {
                Err(object_store::Error::NotFound { .. }) => {}
                _ => {
                    return Err(Fail(
                        Code::StoreError,
                        format!("view {name:?}: delete: {e}"),
                    ));
                }
            },
        }
        // The removal durable (object_store syncs puts only); it happened
        // either way: logged, not an error.
        // Off this thread: a hung folder can't hold the exit past the grace.
        if let Some(dir) = store.dir.clone()
            && let Err(e) = tokio::task::spawn_blocking(move || sync_dir(&dir))
                .await
                .unwrap_or_else(|e| Err(e.into()))
        {
            log::warning(format_args!(
                "view {name:?}: deleted, folder sync failed: {e}"
            ));
        }
        let _ = table.delete(name);
        self.sides.remove(name);
        self.r.held.remove(name);
        self.r.missing.remove(name);
        Ok(())
    }
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_dir(_: &Path) -> std::io::Result<()> {
    Ok(())
}

/// A writer's start: the store must take a write (a probe file put and
/// removed: a read-only mount or credentials without write access fail the
/// start, not the first write), and a folder loses the staging files of
/// puts cut short by a crash (`NAME.view#N`, never listed as views) older
/// than `stale` (`timeouts.view_write`). The log lines.
pub async fn ready_to_write(store: &Store, stale: Duration) -> Result<Vec<String>, String> {
    let fail = |e: &dyn std::fmt::Display| format!("views.path: not writable: {e}");
    let probe = object_store::path::Path::from(".similaripy-write-probe");
    let put = store.inner.put(&probe, PutPayload::from_static(b"probe\n"));
    put.await.map_err(|e| fail(&e))?;
    store.inner.delete(&probe).await.map_err(|e| fail(&e))?;
    let mut lines = vec![];
    if let Some(dir) = &store.dir {
        for e in std::fs::read_dir(dir).map_err(|e| fail(&e))?.flatten() {
            let file = e.file_name();
            let Some((view, n)) = file.to_str().and_then(|f| f.rsplit_once('#')) else {
                continue;
            };
            // Older than a write may take: never a live writer's (a rollout).
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| t.elapsed().is_ok_and(|age| age > stale));
            let staging = old
                && view.ends_with(SUFFIX)
                && !n.is_empty()
                && n.bytes().all(|b| b.is_ascii_digit());
            if staging && std::fs::remove_file(e.path()).is_ok() {
                lines.push(format!("{view}#{n}: a write cut short: removed"));
            }
        }
    }
    Ok(lines)
}
