//! View files: `ViewFile`, one view in a server's private views store
//! (design-1.0 rule 6): a view's state and ids in one file, bytes in and
//! out (the server reads and writes the store). Internal: no public spec, no
//! Python function.
//!
//! Cold code: files, never the request path.

use super::views::{Kind, Modified};
use crate::{Error, Reason};

/// A view name: 1-64 of `a-z 0-9 _ -` (Prometheus labels and URLs without
/// escaping, settable as a flag value, no path separator).
pub fn valid_name(name: &str) -> bool {
    let ok = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-".contains(&b);
    (1..=64).contains(&name.len()) && name.bytes().all(ok)
}

/// One view in a server's views store: its state and its ids as given (order,
/// duplicates and ids a model doesn't know kept, so a later model finds
/// them). Text, every line ending in `\n`:
///
/// ```text
/// similaripy-view 1
/// kind include
/// version 42
/// modified 2026-12-02T10:07:03.123456Z
/// count 3
/// 101
/// 7
/// 101
/// ```
///
/// `count` and the last `\n` catch a file cut at any byte.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewFile {
    pub kind: Kind,
    pub version: u64,
    pub modified: Modified,
    pub ids: Vec<i64>,
}

const FORMAT_LINE: &str = "similaripy-view 1";

impl ViewFile {
    /// The file's bytes. `version` >= 1, as every view's (`decode` refuses 0).
    pub fn encode(&self) -> Vec<u8> {
        use std::fmt::Write;
        debug_assert!(self.version >= 1, "a view's version is >= 1");
        let mut s = String::with_capacity(128 + self.ids.len() * 12);
        let _ = write!(
            s,
            "{FORMAT_LINE}\nkind {}\nversion {}\nmodified {}\ncount {}\n",
            self.kind.as_str(),
            self.version,
            self.modified,
            self.ids.len()
        );
        for id in &self.ids {
            let _ = writeln!(s, "{id}");
        }
        s.into_bytes()
    }

    /// The file `encode` writes. `Reason::ViewFile`: not UTF-8, another
    /// format line, header lines missing, repeated or out of order, a space
    /// or `\r` anywhere, version 0, an id count other than `count`, a missing
    /// last `\n`. (A number with a `+` or leading zeros reads as its value.)
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let bad = |line: usize, what: &str| -> Error {
            Error::Request(Reason::ViewFile, format!("view file, line {line}: {what}"))
        };
        let whole = |what: &str| Error::Request(Reason::ViewFile, format!("view file: {what}"));
        let text = std::str::from_utf8(bytes).map_err(|_| whole("not UTF-8"))?;
        let Some(body) = text.strip_suffix('\n') else {
            return Err(whole("cut (no final newline)"));
        };
        let mut lines = body.split('\n');
        if lines.next() != Some(FORMAT_LINE) {
            return Err(bad(1, "not a similaripy-view 1 file"));
        }
        let mut header = |n: usize, key: &str| -> Result<&str, Error> {
            lines
                .next()
                .and_then(|l| l.strip_prefix(key)?.strip_prefix(' '))
                .ok_or_else(|| bad(n, &format!("`{key} ...` expected")))
        };
        let (kind, version, modified, count) = (
            header(2, "kind")?,
            header(3, "version")?,
            header(4, "modified")?,
            header(5, "count")?,
        );
        let kind = Kind::parse(kind).map_err(|_| bad(2, "kind include or exclude"))?;
        let version = match version.parse::<u64>() {
            Ok(v) if v >= 1 => v,
            _ => return Err(bad(3, "version: an integer >= 1")),
        };
        let modified = Modified::parse(modified)
            .map_err(|_| bad(4, "modified: YYYY-MM-DDTHH:MM:SS.ffffffZ"))?;
        let count: usize = count.parse().map_err(|_| bad(5, "count: an integer"))?;
        // Every id line takes 2 bytes or more: a huge `count` reserves at most
        // 4x the file (8 bytes per id), never more.
        let mut ids = Vec::with_capacity(count.min(bytes.len() / 2));
        for (i, l) in lines.enumerate() {
            ids.push(l.parse().map_err(|_| bad(6 + i, "not an integer id"))?);
        }
        if ids.len() != count {
            return Err(bad(5, &format!("count {count}, {} ids", ids.len())));
        }
        Ok(Self {
            kind,
            version,
            modified,
            ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for ok in ["a", "in_stock", "eu-2026", &"x".repeat(64)] {
            assert!(valid_name(ok), "{ok}");
        }
        for bad in [
            "",
            "InStock",
            "in.stock",
            "a b",
            "../x",
            "a/b",
            &"x".repeat(65),
        ] {
            assert!(!valid_name(bad), "{bad}");
        }
    }
}
