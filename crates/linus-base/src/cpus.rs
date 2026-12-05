//! The processor cores a calculation may use: the default of `threads` ([`default_threads`]).
//!
//! The count is of physical cores, not of the hardware threads SMT adds (two per core on most
//! x86-64 CPUs): linus's kernels keep a core's floating-point units busy, so a second thread per
//! core adds little and makes timings noisy. It respects what the process is allowed to use:
//!
//! - Linux: the CPUs of the calling thread's affinity mask (`taskset`, a batch scheduler's
//!   binding, `os.sched_setaffinity`; `Cpus_allowed_list` in /proc/thread-self/status), counted
//!   as distinct physical cores by their `physical_package_id` and `core_id` in
//!   /sys/devices/system/cpu/cpuN/topology (not /proc/cpuinfo, which has no core id on many ARM
//!   machines), and at most the CPU quota of the process's cgroup (a container's `--cpus`, a
//!   systemd scope's CPUQuota), as Rust's `std::thread::available_parallelism` reads it.
//! - macOS: no affinity masks; the performance cores on Apple silicon
//!   (`hw.perflevel0.physicalcpu`: the efficiency cores are much slower and would hold back every
//!   parallel step, which waits for its slowest part), else `hw.physicalcpu`.
//! - Elsewhere, or when every probe fails: `available_parallelism`, else 1.
//!
//! [`default_threads`] caps the count at [`THREADS_AUTO_CAP`].

/// The most threads `threads: "auto"` takes: linus scales well to 8 cores and gains only about
/// 2x more from 8 to 64 on molecules of 40-60 atoms; a laptop has 4-12 physical cores, and a
/// shared machine must not be flooded by a default.
pub const THREADS_AUTO_CAP: usize = 8;

/// How many cores a process may use, and which probe said so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreCount {
    /// Physical cores (at least 1).
    pub cores: usize,
    /// The probe that gave the number: `affinity mask and core topology`, `cgroup CPU quota`,
    /// `hw.perflevel0.physicalcpu`, `hw.physicalcpu`, `available_parallelism` or `none`.
    pub source: &'static str,
}

/// The default of `threads`: the physical cores this process may use ([`usable_cores`]), at most
/// [`THREADS_AUTO_CAP`].
pub fn default_threads() -> CoreCount {
    let c = usable_cores();
    CoreCount {
        cores: c.cores.clamp(1, THREADS_AUTO_CAP),
        source: c.source,
    }
}

/// The physical cores this process may use (module docs), uncapped.
pub fn usable_cores() -> CoreCount {
    let parallelism = std::thread::available_parallelism().ok().map(|n| n.get());
    match (physical_cores(), parallelism) {
        // the cgroup quota (or an affinity std saw and the probe did not) binds
        (Some((cores, _)), Some(p)) if p < cores => CoreCount {
            cores: p,
            source: "cgroup CPU quota",
        },
        (Some((cores, source)), _) => CoreCount {
            cores: cores.max(1),
            source,
        },
        (None, Some(p)) => CoreCount {
            cores: p,
            source: "available_parallelism",
        },
        (None, None) => CoreCount {
            cores: 1,
            source: "none",
        },
    }
}

/// The logical CPUs (hardware threads) this process may use: `available_parallelism` (the
/// affinity mask and the cgroup quota), else 1.
pub fn usable_logical_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The physical cores of the affinity mask, by the sysfs core topology.
#[cfg(target_os = "linux")]
fn physical_cores() -> Option<(usize, &'static str)> {
    let status = std::fs::read_to_string("/proc/thread-self/status")
        .or_else(|_| std::fs::read_to_string("/proc/self/status"))
        .ok()?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    let cpus = parse_cpu_list(list)?;
    let topology = |cpu: usize, what: &str| -> Option<i64> {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{what}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    let cores = count_cores(&cpus, |cpu| {
        Some((
            topology(cpu, "physical_package_id")?,
            topology(cpu, "core_id")?,
        ))
    })?;
    Some((cores, "affinity mask and core topology"))
}

/// The physical cores of the Mac: the performance cores on Apple silicon, else all.
#[cfg(target_os = "macos")]
fn physical_cores() -> Option<(usize, &'static str)> {
    use std::ffi::{c_char, c_int, c_void, CStr};
    extern "C" {
        // libSystem's (sys/sysctl.h), which every macOS program links
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let read = |name: &CStr| -> Option<usize> {
        let mut n: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: the name is NUL-terminated, `oldp` points at `len` writable bytes, and
        // nothing is written (`newp` null).
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut n as *mut i32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<i32>() && n > 0).then_some(n as usize)
    };
    // (Intel Macs have no perflevels)
    read(c"hw.perflevel0.physicalcpu")
        .map(|n| (n, "hw.perflevel0.physicalcpu"))
        .or_else(|| read(c"hw.physicalcpu").map(|n| (n, "hw.physicalcpu")))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn physical_cores() -> Option<(usize, &'static str)> {
    None
}

/// The CPUs of a kernel CPU list (`0-3,8,10-11`); None if it does not parse or is empty.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = vec![];
    for part in list.trim().split(',').filter(|p| !p.trim().is_empty()) {
        let (a, b): (usize, usize) = match part.split_once('-') {
            Some((a, b)) => (a.trim().parse().ok()?, b.trim().parse().ok()?),
            None => {
                let a: usize = part.trim().parse().ok()?;
                (a, a)
            }
        };
        if a > b {
            return None;
        }
        cpus.extend(a..=b);
    }
    (!cpus.is_empty()).then_some(cpus)
}

/// The distinct cores (package, core id) of `cpus`; None if a CPU's topology is unknown.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn count_cores(cpus: &[usize], core_of: impl Fn(usize) -> Option<(i64, i64)>) -> Option<usize> {
    let mut seen = std::collections::BTreeSet::new();
    for &cpu in cpus {
        seen.insert(core_of(cpu)?);
    }
    (!seen.is_empty()).then_some(seen.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11\n"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("x"), None);
    }

    /// SMT siblings count once; cores of two packages with the same core id twice.
    #[test]
    fn cores_of_siblings() {
        // 2 packages x 2 cores x 2 threads: cpu = 4 package + 2 thread + core
        let core_of = |cpu: usize| Some(((cpu / 4) as i64, (cpu % 2) as i64));
        assert_eq!(count_cores(&(0..8).collect::<Vec<_>>(), core_of), Some(4));
        assert_eq!(count_cores(&[0, 2], core_of), Some(1));
        assert_eq!(count_cores(&[0, 4], core_of), Some(2));
        assert_eq!(count_cores(&[0, 9], |c| (c < 8).then_some((0, 0))), None);
    }

    /// Whatever the machine: at least 1, at most the cap, and never more than the logical CPUs.
    #[test]
    fn default_is_bounded() {
        let d = default_threads();
        assert!((1..=THREADS_AUTO_CAP).contains(&d.cores), "{d:?}");
        assert!(
            usable_cores().cores <= usable_logical_cpus().max(1),
            "{d:?}"
        );
    }
}
