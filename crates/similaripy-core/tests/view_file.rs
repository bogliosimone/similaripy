//! `ViewFile`: the views store's file format (encode / decode, strict).

use proptest::prelude::*;
use similaripy_core::serve::view_file::ViewFile;
use similaripy_core::serve::views::{Kind, Modified};
use similaripy_core::{Error, Reason};

fn file(kind: Kind, ids: Vec<i64>) -> ViewFile {
    ViewFile {
        kind,
        version: 42,
        modified: Modified::parse("2026-12-02T10:07:03.123456Z").unwrap(),
        ids,
    }
}

fn refused(bytes: &[u8]) -> String {
    match ViewFile::decode(bytes) {
        Err(Error::Request(Reason::ViewFile, m)) => m,
        other => panic!("{:?}: {other:?}", String::from_utf8_lossy(bytes)),
    }
}

#[test]
fn the_documented_example() {
    let f = file(Kind::Include, vec![101, 7, 101]);
    let text = "similaripy-view 1\nkind include\nversion 42\n\
                modified 2026-12-02T10:07:03.123456Z\ncount 3\n101\n7\n101\n";
    assert_eq!(f.encode(), text.as_bytes());
    assert_eq!(ViewFile::decode(text.as_bytes()).unwrap(), f);
}

#[test]
fn round_trips_keep_ids_as_given() {
    for ids in [
        vec![],
        vec![0],
        vec![i64::MIN, -1, i64::MAX, 3, 3, i64::MIN],
    ] {
        for kind in [Kind::Include, Kind::Exclude] {
            let f = file(kind, ids.clone());
            assert_eq!(ViewFile::decode(&f.encode()).unwrap(), f);
        }
    }
}

#[test]
fn round_trips_at_the_edges() {
    let last = Modified::parse("9999-12-31T23:59:59.999999Z").unwrap();
    for (version, modified) in [(1, 0), (u64::MAX, last.micros())] {
        let f = ViewFile {
            kind: Kind::Exclude,
            version,
            modified: Modified::from_micros(modified).unwrap(),
            ids: vec![i64::MIN, i64::MAX],
        };
        assert_eq!(ViewFile::decode(&f.encode()).unwrap(), f);
    }
    // Numbers with a `+` or leading zeros read as their value (documented).
    let loose = "similaripy-view 1\nkind include\nversion +042\n\
                 modified 2026-12-02T10:07:03.123456Z\ncount 03\n+5\n-0\n007\n";
    let f = ViewFile::decode(loose.as_bytes()).unwrap();
    assert_eq!((f.version, f.ids), (42, vec![5, 0, 7]));
    // More ids than `count`: refused as fewer are.
    let text = String::from_utf8(file(Kind::Include, vec![1]).encode()).unwrap() + "2\n";
    assert!(refused(text.as_bytes()).contains("count 1, 2 ids"));
}

#[test]
fn every_header_error_is_a_view_file_error() {
    let good = String::from_utf8(file(Kind::Exclude, vec![5, 6]).encode()).unwrap();
    let cases = [
        ("similaripy-view 1\n", "similaripy-view 2\n", "line 1"),
        ("similaripy-view 1\n", "", "line 1"),
        ("kind exclude\n", "kind both\n", "line 2"),
        ("kind exclude\n", "kind  exclude\n", "line 2"),
        ("kind exclude\n", "", "line 2"),
        ("version 42\n", "version 0\n", "line 3"),
        ("version 42\n", "version x\n", "line 3"),
        ("version 42\n", "version 42\nversion 42\n", "line 4"),
        (
            "modified 2026-12-02T10:07:03.123456Z\n",
            "modified 2026-12-02\n",
            "line 4",
        ),
        ("count 2\n", "count 3\n", "line 5"),
        ("count 2\n", "count -1\n", "line 5"),
        ("count 2\n", "count 2\n\n", "line 6"),
        ("5\n", "5\r\n", "line 6"),
        ("6\n", "6 \n", "line 7"),
        ("6\n", "1e3\n", "line 7"),
    ];
    for (from, to, at) in cases {
        let bad = good.replacen(from, to, 1);
        assert_ne!(bad, good);
        let m = refused(bad.as_bytes());
        assert!(m.contains(at), "{bad:?}: {m}");
    }
    // Header lines in another order.
    let swapped = good.replacen(
        "kind exclude\nversion 42\n",
        "version 42\nkind exclude\n",
        1,
    );
    refused(swapped.as_bytes());
    refused(b"");
    refused(b"\xff\n");
    refused(good.trim_end().as_bytes());
}

#[test]
fn a_file_cut_at_any_byte_is_refused() {
    for ids in [vec![], vec![101, 7, 101], vec![-12345678901234]] {
        let bytes = file(Kind::Include, ids).encode();
        for cut in 0..bytes.len() {
            refused(&bytes[..cut]);
        }
    }
}

#[test]
fn a_huge_count_on_a_tiny_file_allocates_nothing() {
    let text = "similaripy-view 1\nkind include\nversion 1\n\
                modified 2026-12-02T10:07:03.123456Z\ncount 18446744073709551615\n1\n";
    assert!(refused(text.as_bytes()).contains("1 ids"));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 1000 }))]

    #[test]
    fn round_trip(
        include in any::<bool>(),
        version in 1u64..,
        micros in 0u64..=253_402_300_799_999_999,
        ids in prop::collection::vec(any::<i64>(), 0..50),
    ) {
        let f = ViewFile {
            kind: if include { Kind::Include } else { Kind::Exclude },
            version,
            modified: Modified::from_micros(micros).unwrap(),
            ids,
        };
        prop_assert_eq!(ViewFile::decode(&f.encode()).unwrap(), f);
    }
}
