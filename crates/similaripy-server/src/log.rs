//! The server's log: one line per event on stderr,
//! `similaripy-server: [warning: | error: ]message`. Warnings: served
//! fine, but look (a view that allows nothing, a writer with no token);
//! errors: something failed (a view not served, a 500, a store that
//! doesn't list). Grep or alert on the prefix.

use std::fmt::Display;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Info,
    Warning,
    Error,
}

/// A line at `level`.
pub fn line(level: Level, msg: impl Display) {
    let tag = match level {
        Level::Info => "",
        Level::Warning => "warning: ",
        Level::Error => "error: ",
    };
    eprintln!("similaripy-server: {tag}{msg}");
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
