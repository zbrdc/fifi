//! Runtime CPU topology resolution for the cold-expert pool.
//!
//! The worker count follows the online physical core count reported by Linux sysfs, bounded by
//! [`MIN_WORKERS`], [`MAX_WORKERS`] and the process's `available_parallelism`. A small pure
//! parser covers the sysfs CPU list format and topology files. Unit tests exercise those parsers
//! without sysfs access. No environment variable or model-specific constant enters this choice.

#[cfg(any(target_os = "linux", test))]
use std::collections::BTreeSet;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;

/// Lower bound for a topology-derived worker count.
pub const MIN_WORKERS: usize = 2;
/// Upper bound for a topology-derived worker count.
pub const MAX_WORKERS: usize = 16;
const FALLBACK_PARALLELISM: usize = 4;
const FALLBACK_MAX_WORKERS: usize = 8;
#[cfg(any(target_os = "linux", test))]
const MAX_CPUS: usize = 4096;
#[cfg(any(target_os = "linux", test))]
const MAX_INDEX_DIGITS: usize = 6;

/// Resolve the cold-expert pool worker count from runtime hardware topology.
///
/// Linux uses the distinct online physical cores. Other systems and unreadable sysfs use
/// `available_parallelism` clamped to `2..=8`. The result never exceeds
/// `available_parallelism`.
pub fn cold_expert_pool_workers() -> usize {
    let available = std::thread::available_parallelism().map_or(FALLBACK_PARALLELISM, |n| n.get());
    #[cfg(target_os = "linux")]
    let physical = linux_physical_core_count(Path::new("/sys/devices/system/cpu"));
    #[cfg(not(target_os = "linux"))]
    let physical = None;
    resolve_worker_count(physical, available)
}

/// Apply the topology bounds and the `available_parallelism` cap to `physical_cores`.
///
/// `None` or an empty topology selects the portable `2..=8` fallback. A positive core count is
/// clamped to `MIN_WORKERS..=MAX_WORKERS` and capped by `available`.
pub(crate) fn resolve_worker_count(physical_cores: Option<usize>, available: usize) -> usize {
    let available = available.max(1);
    match physical_cores {
        Some(cores) if cores > 0 => cores.clamp(MIN_WORKERS, MAX_WORKERS).min(available),
        _ => available.clamp(MIN_WORKERS, FALLBACK_MAX_WORKERS),
    }
}

#[cfg(any(target_os = "linux", test))]
/// Parse a sysfs CPU list such as `0-3,8,10-11` into a sorted list of indices.
///
/// Empty fields, reversed ranges, non-decimal text, oversized indices and lists over
/// [`MAX_CPUS`] entries return `None`.
pub(crate) fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = BTreeSet::new();
    for field in text.trim().split(',') {
        let (start, end) = match field.split_once('-') {
            Some((start, end)) => (parse_cpu_index(start)?, parse_cpu_index(end)?),
            None => {
                let cpu = parse_cpu_index(field)?;
                (cpu, cpu)
            }
        };
        if start > end || end - start >= MAX_CPUS || cpus.len() + (end - start + 1) > MAX_CPUS {
            return None;
        }
        cpus.extend(start..=end);
    }
    (!cpus.is_empty()).then(|| cpus.into_iter().collect())
}

#[cfg(any(target_os = "linux", test))]
fn parse_cpu_index(text: &str) -> Option<usize> {
    let text = text.trim();
    if text.is_empty() || text.len() > MAX_INDEX_DIGITS || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    text.parse().ok()
}

#[cfg(any(target_os = "linux", test))]
fn read_index(path: &Path) -> Option<usize> {
    parse_cpu_index(&std::fs::read_to_string(path).ok()?)
}

#[cfg(any(target_os = "linux", test))]
fn core_pairs(sysfs: &Path, cpus: &[usize]) -> Option<BTreeSet<(usize, usize)>> {
    let mut pairs = BTreeSet::new();
    for cpu in cpus {
        let topology = sysfs.join(format!("cpu{cpu}")).join("topology");
        let core = read_index(&topology.join("core_id"))?;
        let package = read_index(&topology.join("physical_package_id")).unwrap_or(0);
        pairs.insert((package, core));
    }
    (!pairs.is_empty()).then_some(pairs)
}

#[cfg(any(target_os = "linux", test))]
fn sibling_representatives(sysfs: &Path, cpus: &[usize]) -> Option<BTreeSet<usize>> {
    let mut representatives = BTreeSet::new();
    for cpu in cpus {
        let path = sysfs
            .join(format!("cpu{cpu}"))
            .join("topology")
            .join("thread_siblings_list");
        let siblings = parse_cpu_list(&std::fs::read_to_string(path).ok()?)?;
        representatives.insert(*siblings.first()?);
    }
    (!representatives.is_empty()).then_some(representatives)
}

#[cfg(any(target_os = "linux", test))]
fn linux_physical_core_count(sysfs: &Path) -> Option<usize> {
    let online = parse_cpu_list(&std::fs::read_to_string(sysfs.join("online")).ok()?)?;
    core_pairs(sysfs, &online)
        .map(|pairs| pairs.len())
        .or_else(|| sibling_representatives(sysfs, &online).map(|reps| reps.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpu_list_reads_single_indices_and_ranges() {
        assert_eq!(parse_cpu_list("0"), Some(vec![0]));
        assert_eq!(parse_cpu_list("0-3"), Some(vec![0, 1, 2, 3]));
        assert_eq!(
            parse_cpu_list(" 0-2 , 5 , 8-9 \n"),
            Some(vec![0, 1, 2, 5, 8, 9])
        );
        assert_eq!(parse_cpu_list("2-3,0-1"), Some(vec![0, 1, 2, 3]));
        assert_eq!(
            parse_cpu_list(&format!("0-{}", MAX_CPUS - 1))
                .unwrap()
                .len(),
            MAX_CPUS
        );
    }

    #[test]
    fn parse_cpu_list_rejects_hostile_input() {
        for bad in [
            "",
            "   ",
            ",",
            "0,",
            ",0",
            "0,,1",
            "3-1",
            "0-1-2",
            "0-a",
            "-1",
            "+2",
            "0 1",
            "999999999999999999999",
            "0-999999999999999999999",
            "0-4096",
        ] {
            assert_eq!(parse_cpu_list(bad), None, "input {bad:?}");
        }
    }

    fn write_topology(root: &Path, cpu: usize, file: &str, value: &str) {
        let path = root.join(format!("cpu{cpu}")).join("topology").join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value).unwrap();
    }

    #[test]
    fn linux_physical_core_count_uses_package_and_core_ids() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("online"), "0-4\n").unwrap();
        for (cpu, core, package) in [(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 1, 0), (4, 0, 1)] {
            write_topology(root.path(), cpu, "core_id", &format!("{core}\n"));
            write_topology(
                root.path(),
                cpu,
                "physical_package_id",
                &format!("{package}\n"),
            );
        }
        assert_eq!(linux_physical_core_count(root.path()), Some(3));
    }

    #[test]
    fn linux_physical_core_count_falls_back_to_thread_siblings() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("online"), "0-3").unwrap();
        for cpu in 0..4 {
            let siblings = if cpu % 2 == 0 { "0,2" } else { "1,3" };
            write_topology(root.path(), cpu, "thread_siblings_list", siblings);
        }
        assert_eq!(linux_physical_core_count(root.path()), Some(2));
    }

    #[test]
    fn linux_physical_core_count_rejects_hostile_sysfs() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(linux_physical_core_count(root.path()), None);

        std::fs::write(root.path().join("online"), "\n").unwrap();
        assert_eq!(linux_physical_core_count(root.path()), None);

        std::fs::write(root.path().join("online"), "0-bogus").unwrap();
        assert_eq!(linux_physical_core_count(root.path()), None);

        std::fs::write(root.path().join("online"), "0-1").unwrap();
        write_topology(root.path(), 0, "core_id", "0");
        assert_eq!(linux_physical_core_count(root.path()), None);

        write_topology(root.path(), 1, "core_id", "not-a-number");
        assert_eq!(linux_physical_core_count(root.path()), None);

        write_topology(root.path(), 1, "core_id", "  ");
        assert_eq!(linux_physical_core_count(root.path()), None);

        write_topology(root.path(), 1, "thread_siblings_list", "0-1-2");
        assert_eq!(linux_physical_core_count(root.path()), None);
    }

    #[test]
    fn resolve_worker_count_clamps_and_caps() {
        assert_eq!(resolve_worker_count(Some(10), 16), 10);
        assert_eq!(resolve_worker_count(Some(12), 24), 12);
        assert_eq!(resolve_worker_count(Some(1), 16), MIN_WORKERS);
        assert_eq!(resolve_worker_count(Some(32), 24), MAX_WORKERS);
        assert_eq!(resolve_worker_count(Some(10), 4), 4);
        assert_eq!(resolve_worker_count(Some(10), 1), 1);
        assert_eq!(resolve_worker_count(Some(0), 16), FALLBACK_MAX_WORKERS);
    }

    #[test]
    fn resolve_worker_count_uses_portable_fallback() {
        assert_eq!(resolve_worker_count(None, 24), FALLBACK_MAX_WORKERS);
        assert_eq!(resolve_worker_count(None, 3), 3);
        assert_eq!(resolve_worker_count(None, 1), MIN_WORKERS);
        assert_eq!(resolve_worker_count(None, 0), MIN_WORKERS);
    }

    #[test]
    fn cold_expert_pool_workers_stays_within_bounds() {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        let workers = cold_expert_pool_workers();
        assert!((1..=MAX_WORKERS).contains(&workers));
        assert!(workers <= available);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn cold_expert_pool_workers_uses_portable_fallback_off_linux() {
        let available =
            std::thread::available_parallelism().map_or(FALLBACK_PARALLELISM, |n| n.get());
        assert_eq!(
            cold_expert_pool_workers(),
            available.clamp(MIN_WORKERS, FALLBACK_MAX_WORKERS)
        );
    }
}
