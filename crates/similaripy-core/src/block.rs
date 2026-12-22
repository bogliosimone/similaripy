//! `block_size='auto'`: a size estimated from the accumulator width, the L2
//! cache and the threads sharing it (M2 Pro vs the fixed `DEFAULT_BLOCK_SIZE`:
//! kernel −6..−10%, serving 'auto' −5..−27%).
//! Block size never changes results (same addition order), only speed.

use std::num::NonZeroUsize;
use std::sync::OnceLock;

use crate::DEFAULT_BLOCK_SIZE;

/// Column block size, as the similarity functions' `block_size`: shared by the
/// similarity driver and serving (a runtime setting of whoever serves the
/// model, never saved; resolved once per worker). Never changes the results
/// (an unsorted top-K may come in another order), only the speed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockSize {
    /// Picked from the machine's L2 cache for the threads that serve the model at once
    /// (one block wins alone, loses 9-38% under concurrent requests).
    #[default]
    Auto,
    /// One block (no blocking): for a lone request on an idle machine.
    Off,
    /// Entries per block.
    Size(NonZeroUsize),
}

impl BlockSize {
    /// The block for a model with `n_recommendable` columns
    /// (`Model::n_recommendable`) served by `threads` threads at once
    /// (`usize::MAX`: every core on the L2 busy, clamped to its cores); 0 =
    /// one block. `Worker::new` and the batch functions resolve their own;
    /// the similarity driver, `SparseKnn` and the server call it.
    #[doc(hidden)]
    pub fn resolve(self, n_recommendable: usize, threads: usize) -> usize {
        match self {
            BlockSize::Auto => auto_block_size(n_recommendable, threads, 4),
            BlockSize::Off => 0,
            BlockSize::Size(n) => n.get(),
        }
    }
}

/// Block size for `block_size='auto'` over `n_cols` columns on `threads`
/// threads, `col_bytes` hot bytes per column (4: the f32 accumulator; the
/// kernel adds 4 per norm array its drain reads); 0 = one block.
pub fn auto_block_size(n_cols: usize, threads: usize, col_bytes: usize) -> usize {
    estimate(n_cols, threads, l2_cache(), col_bytes)
}

/// The estimate: one block while a block's hot bytes (`col_bytes` per column:
/// the accumulator, plus the norm arrays the kernel's drain reads) fit the
/// thread's L2 share (L2 / threads on it); else the largest power of two that
/// fits, at least `DEFAULT_BLOCK_SIZE` (smaller blocks lost 11-41% in every M2
/// sweep).
/// Unknown cache: `DEFAULT_BLOCK_SIZE`.
// ponytail: width × hot bytes, no data shape. Flat column work can be up to ~10% off the best size;
// `dot_product(URM, S)` is +14..18% vs the fixed size on Yambda 50M, accepted (a discouraged
// path, cause not understood).
pub fn estimate(
    n_cols: usize,
    threads: usize,
    l2: Option<(usize, usize)>,
    col_bytes: usize,
) -> usize {
    let Some((bytes, cpus)) = l2 else {
        return DEFAULT_BLOCK_SIZE;
    };
    let share = bytes / threads.clamp(1, cpus.max(1));
    let col_bytes = col_bytes.max(1);
    if n_cols.saturating_mul(col_bytes) <= share {
        return 0;
    }
    let slots = (share / col_bytes).max(1);
    (1usize << (usize::BITS - 1 - slots.leading_zeros())).max(DEFAULT_BLOCK_SIZE)
}

/// (L2 bytes, logical CPUs sharing one L2) of the performance cores, read
/// once; None where unknown.
pub fn l2_cache() -> Option<(usize, usize)> {
    static L2: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *L2.get_or_init(detect)
}

/// Threads for a server: one per performance core. macOS: the P-cores
/// (`hw.perflevel0.physicalcpu`; std counts the E-cores too); elsewhere
/// `available_parallelism` (Linux: affinity- and cgroup-quota-aware).
pub fn perf_cores() -> usize {
    #[cfg(target_os = "macos")]
    if let Some(n) = sysctl("hw.perflevel0.physicalcpu").filter(|v| v[0] > 0) {
        return n[0] as usize;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

#[cfg(target_os = "macos")]
fn sysctl(name: &str) -> Option<Vec<u64>> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut buf = [0u64; 16];
    let mut len = std::mem::size_of_val(&buf);
    // SAFETY: a valid C string, a writable buffer of `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len > 0).then(|| {
        // 4-byte values (cpusperl2 is an int) or 8-byte arrays (cacheconfig)
        if len == 4 {
            vec![buf[0] & 0xffff_ffff]
        } else {
            buf[..len / 8].to_vec()
        }
    })
}

#[cfg(target_os = "macos")]
fn detect() -> Option<(usize, usize)> {
    // Apple silicon: perflevel0 = the performance cores; Intel Macs: hw.*
    let size = sysctl("hw.perflevel0.l2cachesize").or_else(|| sysctl("hw.l2cachesize"))?[0];
    let cpus = sysctl("hw.perflevel0.cpusperl2")
        .map(|v| v[0])
        .or_else(|| sysctl("hw.cacheconfig").and_then(|v| v.get(2).copied()))?;
    (size > 0 && cpus > 0).then_some((size as usize, cpus as usize))
}

#[cfg(target_os = "linux")]
fn detect() -> Option<(usize, usize)> {
    let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
    for e in std::fs::read_dir(base).ok()?.flatten() {
        let read = |f: &str| {
            std::fs::read_to_string(e.path().join(f))
                .ok()
                .map(|s| s.trim().to_string())
        };
        if read("level").as_deref() != Some("2") || read("type").as_deref() == Some("Instruction") {
            continue;
        }
        return Some((
            parse_size(&read("size")?)?,
            count_cpus(&read("shared_cpu_list")?)?,
        ));
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn detect() -> Option<(usize, usize)> {
    None
}

/// "1024K", "2M", "512" (bytes) → bytes.
#[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
fn parse_size(s: &str) -> Option<usize> {
    let (num, mul) = match s.as_bytes().last()? {
        b'K' => (&s[..s.len() - 1], 1 << 10),
        b'M' => (&s[..s.len() - 1], 1 << 20),
        b'G' => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    num.parse::<usize>().ok().map(|n| n * mul)
}

/// "0-1,8-9" / "0,16" → number of CPUs.
#[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
fn count_cpus(s: &str) -> Option<usize> {
    s.split(',')
        .map(|r| match r.split_once('-') {
            Some((a, b)) => {
                Some(b.trim().parse::<usize>().ok()? + 1 - a.trim().parse::<usize>().ok()?)
            }
            None => r.trim().parse::<usize>().ok().map(|_| 1),
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const M2_PRO: Option<(usize, usize)> = Some((16 << 20, 3));

    #[test]
    fn estimate_matches_the_m2_sweep() {
        // best sizes of the M2 Pro sweep (2026-11-04), cosine kernel + serving
        assert_eq!(estimate(84_432, 6, M2_PRO, 4), 0); // ML-32M
        assert_eq!(estimate(934_057, 1, M2_PRO, 4), 0); // Y50M 1t: none
        assert_eq!(estimate(934_057, 6, M2_PRO, 4), 0); // Y50M 6t: none
        assert_eq!(estimate(3_004_578, 1, M2_PRO, 4), 0); // Y500M 1t: none
        assert_eq!(estimate(3_004_578, 6, M2_PRO, 4), 1 << 20); // Y500M 6t: 1M
        // a single serving request assumes a loaded L2: all its cores
        assert_eq!(estimate(3_004_578, usize::MAX, M2_PRO, 4), 1 << 20);
        assert_eq!(estimate(934_057, usize::MAX, M2_PRO, 4), 0); // Y50M fits a third of 16 MB
    }

    #[test]
    fn estimate_counts_the_drain_norm_arrays() {
        // Y500M 6t: COSINE / FULL read one norm array per column in the drain → 8 B/column
        assert_eq!(estimate(3_004_578, 6, M2_PRO, 8), 1 << 19);
        assert_eq!(estimate(3_004_578, 6, M2_PRO, 12), 1 << 18);
        assert_eq!(estimate(934_057, 6, M2_PRO, 8), 1 << 19); // Y50M: 7.5 MB > the 5.3 MB share
        assert_eq!(estimate(84_432, 6, M2_PRO, 16), 0); // ML-32M fits at any mode
    }

    #[test]
    fn estimate_floor_and_unknown_cache() {
        let zen4 = Some((1 << 20, 2)); // 1 MB L2 per core, 2 SMT threads
        assert_eq!(estimate(3_004_578, 16, zen4, 4), DEFAULT_BLOCK_SIZE); // 512 KB share → floor
        assert_eq!(estimate(100_000, 16, zen4, 4), 0); // 400 KB fits
        assert_eq!(estimate(3_004_578, 6, None, 4), DEFAULT_BLOCK_SIZE);
        assert_eq!(estimate(3_004_578, 0, M2_PRO, 4), 0); // 0 threads read as 1
        assert_eq!(estimate(usize::MAX, 1, M2_PRO, 4), 4 << 20); // no overflow
    }

    #[test]
    fn sysfs_parsers() {
        assert_eq!(parse_size("1024K"), Some(1 << 20));
        assert_eq!(parse_size("2M"), Some(2 << 20));
        assert_eq!(parse_size("512"), Some(512));
        assert_eq!(parse_size("xK"), None);
        assert_eq!(count_cpus("0-1"), Some(2));
        assert_eq!(count_cpus("0,16"), Some(2));
        assert_eq!(count_cpus("0-3,8-11"), Some(8));
        assert_eq!(count_cpus("a"), None);
    }

    #[test]
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn detects_this_machine() {
        let (bytes, cpus) = l2_cache().expect("L2 readable on macOS / Linux");
        assert!(
            bytes >= 128 << 10 && (1..=256).contains(&cpus),
            "{bytes} {cpus}"
        );
    }
}
