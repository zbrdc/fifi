//! CUDA parent preflight. This does not route managed model loads. It requires an explicit lease in
//! full UUIDs. Neither NVML indices nor the first SMI row establish CUDA ordinal order. Discovery
//! supplies planning identities only.
use super::{
    HostFacts, HostLedger, IssuedWorkerGrantGuard, MIB_BYTES, Provenance, ResourceLedger,
    ResourceOwnerKind, WorkerProcess, is_integrated_uma_host,
};
use crate::EngError;
use crate::family::mem::{
    canonical_gpu_device_key,
    resource_ledger::worker_set::{DeviceSample, HostSample, StartupBacking},
};
use crate::family::project::cuda::startup::StartupDemand;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn refuse(reason: &str) -> EngError {
    EngError::MemoryPlan(format!("CUDA parent admission: {reason}"))
}

fn valid_uuid(id: &str) -> bool {
    id.len() == 40
        && id.starts_with("GPU-")
        && id.bytes().enumerate().skip(4).all(|(i, b)| {
            if matches!(i, 12 | 17 | 22 | 27) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

fn ordered_ids(visible: &str, order: &[usize]) -> Result<Vec<String>, EngError> {
    let ids: Vec<_> = visible.split(',').collect();
    if ids.len() < 2 || ids.len() != order.len() {
        return Err(refuse("expected a full device permutation"));
    }
    let mut selected = Vec::<String>::new();
    for &ordinal in order {
        let id = ids
            .get(ordinal)
            .ok_or_else(|| refuse("ordinal outside visibility"))?;
        if !valid_uuid(id) || selected.iter().any(|s| s.eq_ignore_ascii_case(id)) {
            return Err(refuse("expected distinct full GPU UUIDs"));
        }
        selected.push((*id).to_owned());
    }
    Ok(selected)
}

fn parse_snapshot(ids: &[String], csv: &str) -> Result<Vec<DeviceSample>, EngError> {
    let invalid = || refuse("invalid or incomplete physical GPU snapshot");
    let bytes = |field: &str| {
        if !field.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        field
            .parse::<u64>()
            .ok()
            .and_then(|mib| mib.checked_mul(MIB_BYTES))
            .ok_or_else(invalid)
    };
    let mut rows: Vec<Option<DeviceSample>> = (0..ids.len()).map(|_| None).collect();
    for line in csv.lines() {
        let fields: Vec<_> = line.split(',').map(str::trim).collect();
        let [uuid, bus, total, free, mig] = fields.as_slice() else {
            return Err(invalid());
        };
        let index = ids
            .iter()
            .position(|id| id.eq_ignore_ascii_case(uuid))
            .ok_or_else(invalid)?;
        let pci = crate::capability::probe::pci_sysfs_address(bus).ok_or_else(invalid)?;
        let key = canonical_gpu_device_key(Some(&pci), index);
        let total = bytes(total)?;
        let free = bytes(free)?;
        if !matches!(*mig, "Disabled" | "[N/A]")
            || total == 0
            || free > total
            || rows[index].is_some()
            || rows.iter().flatten().any(|r| r.key == key)
        {
            return Err(invalid());
        }
        rows[index] = Some(DeviceSample { key, total, free });
    }
    rows.into_iter()
        .map(|row| row.ok_or_else(invalid))
        .collect()
}

// Called under the HostLedger directory lock. Never let a wedged probe or a
// descendant inheriting stdout hold up every publisher. Fail closed on excess output.
fn probe_output(cmd: &mut Command, timeout: Duration) -> std::io::Result<String> {
    use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
    let start = Instant::now();
    let mut child = cmd
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut out = child.stdout.take().expect("piped stdout");
    let result = (|| {
        fcntl_setfl(&out, fcntl_getfl(&out)? | OFlags::NONBLOCK)?;
        let mut bytes = Vec::new();
        let mut buf = [0; 4096];
        loop {
            if start.elapsed() >= timeout {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            match out.read(&mut buf) {
                Ok(0) => {
                    if let Some(status) = child.try_wait()? {
                        if !status.success() {
                            return Err(std::io::Error::other("GPU probe failed"));
                        }
                        return String::from_utf8(bytes)
                            .map_err(|_| std::io::ErrorKind::InvalidData.into());
                    }
                }
                Ok(n) => {
                    bytes.extend_from_slice(&buf[..n]);
                    if bytes.len() > 65536 {
                        return Err(std::io::ErrorKind::InvalidData.into());
                    }
                    continue;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => (),
                Err(e) => return Err(e),
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

fn probe(ids: &[String]) -> Result<Vec<DeviceSample>, EngError> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "-i",
        &ids.join(","),
        "--query-gpu=uuid,pci.bus_id,memory.total,memory.free,mig.mode.current",
        "--format=csv,noheader,nounits",
    ]);
    let csv = probe_output(&mut cmd, Duration::from_secs(3))
        .map_err(|_| refuse("physical GPU probe unavailable"))?;
    parse_snapshot(ids, &csv)
}

fn visibility() -> Result<String, EngError> {
    if HostLedger::env_override() == Some(false)
        || HostLedger::worker_grant_raw()?.is_some()
        || is_integrated_uma_host()
    {
        return Err(refuse("requires a discrete parent with host accounting"));
    }
    std::env::var("CUDA_VISIBLE_DEVICES").map_err(|_| refuse("missing explicit GPU visibility"))
}

pub(crate) struct CudaWorkerSet {
    visible: String,
    ids: Vec<String>,
    devices: Vec<DeviceSample>,
}

impl CudaWorkerSet {
    pub(crate) fn discover(order: &[usize]) -> Result<Self, EngError> {
        let visible = visibility()?;
        let ids = ordered_ids(&visible, order)?;
        let devices = probe(&ids)?;
        Ok(Self {
            visible,
            ids,
            devices,
        })
    }

    pub(crate) fn devices(&self) -> &[DeviceSample] {
        &self.devices
    }

    pub(crate) fn reserve<'a>(
        &'a self,
        demand: &'a StartupDemand,
        directory: &Path,
        pin_limit: u64,
    ) -> Result<AdmittedSet<'a>, EngError> {
        if visibility()? != self.visible
            || demand
                .devices()
                .iter()
                .map(|d| &d.key)
                .ne(self.devices().iter().map(|d| &d.key))
        {
            return Err(refuse("visibility or startup order changed"));
        }
        let facts = HostFacts::read("worker supervisor", "supervisor")?.for_grant_parent();
        if matches!(facts.provenance(), Provenance::Unified) {
            return Err(refuse("unified host"));
        }
        let mut books = Vec::new();
        for device in self.devices() {
            // Do not install stale discovery usage. The fresh observation below
            // constrains this one transaction; the books never fund a second one.
            let ledger = Arc::new(if books.is_empty() {
                ResourceLedger::from_host_facts(&facts, device.total, device.total, 0)
            } else {
                ResourceLedger::discrete(device.total, 0)
            });
            ledger.attach_host_ledger(directory.into(), Some(device.key.clone()), None)?;
            let owner = ledger.register_owner(ResourceOwnerKind::Engine, "CUDA worker");
            books.push((ledger, owner));
        }
        let sample_host = || {
            // HostFacts reads procfs/cgroups and scans promises without acquiring
            // another directory lock. Never lose a verified clamp on refresh.
            let now = HostFacts::read("worker supervisor", "supervisor")?;
            if matches!(now.provenance(), Provenance::Unified)
                || (matches!(facts.provenance(), Provenance::Verified)
                    && !matches!(now.provenance(), Provenance::Verified))
            {
                return Err(refuse("host memory provenance changed"));
            }
            Ok(HostSample {
                total: now.total(),
                free: now.budget(),
                reserve: now.os_floor().saturating_add(now.others_promised()),
            })
        };
        let grants = demand.reserve(&books, pin_limit, sample_host, || probe(&self.ids))?;
        Ok(AdmittedSet {
            set: self,
            grants,
            demand,
        })
    }
}

pub(crate) struct AdmittedSet<'a> {
    set: &'a CudaWorkerSet,
    demand: &'a StartupDemand,
    grants: Vec<IssuedWorkerGrantGuard>,
}

impl<'a> AdmittedSet<'a> {
    #[cfg(test)]
    pub(crate) fn grants(&self) -> &[IssuedWorkerGrantGuard] {
        &self.grants
    }

    /// Child ordinals are dense in stage order, including a reversed lease.
    pub(crate) fn spawn(self, cmd: &mut Command) -> Result<PendingSet<'a>, String> {
        if visibility().map_err(|e| e.describe())? != self.set.visible {
            return Err("memory_plan: CUDA visibility changed before spawn".into());
        }
        cmd.env("CUDA_VISIBLE_DEVICES", self.set.ids.join(","));
        Ok(PendingSet {
            process: WorkerProcess::spawn(cmd, self.grants)?,
            demand: self.demand,
        })
    }
}

/// The caller owns cancellation by dropping this value. Do not expose a routable
/// process on a ready signal alone: it might precede the last worker publication.
pub(crate) struct PendingSet<'a> {
    process: WorkerProcess,
    demand: &'a StartupDemand,
}

impl PendingSet<'_> {
    #[cfg(test)]
    pub(crate) fn child(&mut self) -> &mut std::process::Child {
        &mut self.process.child
    }

    /// Once the worker has signalled readiness and is idle, consume this guard.
    /// On any error WorkerProcess reaps the child before releasing its grants.
    pub(crate) fn publish(mut self) -> Result<WorkerProcess, EngError> {
        let stages = self
            .demand
            .devices()
            .iter()
            .enumerate()
            .map(|(i, d)| StartupBacking {
                key: &d.key,
                device: d.startup,
                floor: d.free_floor,
                pin: if i == 0 { self.demand.settled_pin } else { 0 },
            })
            .collect::<Vec<_>>();
        ResourceLedger::verify_worker_startup(
            &self.process.grants,
            self.process.child.id(),
            &stages,
        )?;
        match self.process.child.try_wait() {
            Ok(None) => Ok(self.process),
            _ => Err(refuse("worker exited before startup publication")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const A: &str = "GPU-aaaa0000-1111-2222-3333-444455556666";
    const B: &str = "GPU-bbbb0000-1111-2222-3333-444455556666";

    #[test]
    fn parent_snapshot_is_matched_by_full_uuid_not_row_or_ordinal() {
        let visible = format!("{A},{B}");
        let ids = ordered_ids(&visible, &[1, 0]).unwrap();
        let a = format!("{A}, 00000000:0B:00.0, 12, 11, [N/A]");
        let b = format!("{B}, 0000:0c:00.0, 8, 0, Disabled");
        let rows = parse_snapshot(&ids, &format!("{a}\n{b}\n")).unwrap();
        assert_eq!(rows[0].key, "cuda:pci:0000:0c:00.0");
        assert_eq!(rows[0].total, 8 * MIB_BYTES);
        assert_eq!(rows[0].free, 0);
        assert_eq!(rows[1].key, "cuda:pci:0000:0b:00.0");
        assert_eq!(rows[1].free, 11 * MIB_BYTES);
        for bad in [
            "",
            "0,1",
            "GPU-aa,GPU-bb",
            "MIG-aa,MIG-bb",
            &format!("{A},{A}"),
            &format!("{A}, {B}"),
            &format!("{A},{}", A.to_uppercase()),
        ] {
            assert!(ordered_ids(bad, &[0, 1]).is_err());
        }
        for bad in [&[1, 1][..], &[0], &[0, 2]] {
            assert!(ordered_ids(&visible, bad).is_err());
        }
        for bad in [
            String::new(),
            a.clone(),
            b.replace(B, "GPU-not-leased"),
            b.replace("0c", "0B"),
            b.replace("0c", "xx"),
            b.replace("Disabled", "Enabled"),
            b.replace(", 0,", ", 9,"),
            b.replace(", 0,", ", [N/A],"),
            b.replace(", 8,", ", 0,"),
            b.replace(", 8,", ", 18446744073709551615,"),
            format!("{b},extra"),
            format!("{b}\n{b}"),
        ] {
            assert!(
                parse_snapshot(&ids, &format!("{a}\n{bad}")).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn parent_probe_rejects_failed_oversize_and_timed_out_commands() {
        let run =
            |script: &str, limit| probe_output(Command::new("sh").args(["-c", script]), limit);
        let limit = Duration::from_secs(2);
        assert_eq!(run("printf ok", limit).unwrap(), "ok");
        assert!(run("printf ok; exit 1", limit).is_err());
        assert!(run("exec head -c 65537 /dev/zero", limit).is_err());
        assert_eq!(
            run("exec sleep 30", Duration::from_millis(30))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::TimedOut
        );
    }
}
