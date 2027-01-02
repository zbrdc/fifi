//! The host half of the memory facts: `/proc/meminfo` clamped by the process's cgroup tree.
//!
//! [`HostFacts::read`] reads `/proc/meminfo` and the process's cgroup tree. For a tree that fails
//! checking, it reads the bare figures with their provenance. The admission checks refuse a
//! payload that would break the OS floor, the enclosing cgroup limit, or the process's own overhead
//! inside it. Every refusal names the caller that refused. The full-text tests in this module pin
//! the frozen families' exact texts.

use crate::EngError;

/// How sure the host facts are about the cgroup clamp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Provenance {
    /// The process's cgroup tree was found, verified and read: the budget is the cgroup-clamped one.
    Verified,
    /// The tree could not be verified (a namespace root, a hybrid layout, a missing controller):
    /// the budget is the bare `MemAvailable`. The text names what was refused.
    Bare(String),
    /// A unified-memory machine: one pool the whole machine shares, no cgroup. The budget is the
    /// physical memory and the floor is the unified-memory one ([`super::host_budget`]).
    Unified,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostFacts {
    mem_total: u64,
    mem_available: u64,
    // None means a confirmed unlimited cgroup, never a failed limit read.
    cgroup_remaining: Option<u64>,
    // What the tightest cgroup ancestor leaves once its reclaimable file cache (`inactive_file`
    // of `memory.stat`) is counted as free: `max - (current - inactive_file)`. Equal to
    // `cgroup_remaining` when no cache figure was read. None means no limit.
    cgroup_room: Option<u64>,
    provenance: Provenance,
    // This process's resident set when the facts were read; 0 when it could not be read.
    process_rss: u64,
    // The bytes the other live fifisrv processes promised inside their load window
    // ([`super::host_ledger`]); 0 when the ledger is off.
    others_promised: u64,
}

impl HostFacts {
    /// A per-launch grant book does not own the supervisor's RSS. Leave it in
    /// observed host usage instead of publishing it once per concurrent launch.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn for_grant_parent(mut self) -> Self {
        self.process_rss = 0;
        self
    }

    /// The host facts of this process: `/proc/meminfo` clamped by the process's cgroup tree.
    ///
    /// Every caller reads the host through this one function and gets the same answer for the same
    /// machine. For a cgroup tree that fails checking, the facts carry the bare `MemAvailable`
    /// figure and [`Provenance::Bare`], and the function logs one line. A startup inside a
    /// container the probe cannot parse must keep serving on the figure it always served on. A
    /// memory refusal where a smaller setting fits is a defect. Only an unreadable or inconsistent
    /// `/proc/meminfo` is an error.
    #[cfg(target_os = "linux")]
    pub(crate) fn read(label: &'static str, root_label: &'static str) -> Result<Self, EngError> {
        Self::read_in(
            label,
            root_label,
            std::path::Path::new("/proc"),
            std::path::Path::new("/sys/fs/cgroup"),
            std::process::id(),
        )
    }

    #[cfg(any(test, target_os = "linux"))]
    fn read_in(
        label: &'static str,
        root_label: &'static str,
        proc: &std::path::Path,
        root: &std::path::Path,
        pid: u32,
    ) -> Result<Self, EngError> {
        let mut facts = match Self::verified_in(label, root_label, proc, root, pid) {
            Ok(facts) => facts,
            Err(refusal) => {
                let meminfo = read_admission_file(label, &proc.join("meminfo"))?;
                Self::bare(label, root_label, &refusal, &meminfo)?
            }
        };
        facts.process_rss = resident_set_bytes(proc);
        facts.others_promised = super::host_ledger::HostLedger::try_others_promised_bytes()?;
        Ok(facts)
    }

    /// The bare figures of the given meminfo text, with one log line (per process) naming the
    /// refusal they replace.
    #[cfg(any(test, target_os = "linux"))]
    pub(crate) fn bare(
        label: &'static str,
        root_label: &'static str,
        refusal: &EngError,
        meminfo: &str,
    ) -> Result<Self, EngError> {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut facts = Self::from_meminfo(label, meminfo, None)?;
        facts.provenance = Provenance::Bare(format!("{refusal:?}"));
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "{root_label}: cgroup budget unknown ({refusal:?}); using the bare MemAvailable figure"
            );
        }
        Ok(facts)
    }

    /// The host facts of a Mac: the unified memory the machine has, read by the one Mac reader
    /// ([`super::physical_memory_bytes`]) and floored by the one Mac rule ([`super::host_budget`]).
    /// There is no cgroup and no `MemAvailable`: the pool is the whole physical memory.
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn read(label: &'static str, _root_label: &'static str) -> Result<Self, EngError> {
        let physical = super::physical_memory_bytes().ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "{label} could not read the physical memory (sysctl hw.memsize)."
            ))
        })?;
        Ok(Self::from_unified(physical))
    }

    /// The facts of a unified-memory machine of `physical` bytes.
    pub(crate) fn from_unified(physical: u64) -> Self {
        Self {
            mem_total: physical,
            mem_available: physical,
            cgroup_remaining: None,
            cgroup_room: None,
            provenance: Provenance::Unified,
            process_rss: 0,
            others_promised: 0,
        }
    }

    /// One line for a startup line or a report. It shows the budget and whether the cgroup clamp
    /// passed checking or bare `MemAvailable` stands in.
    pub(crate) fn provenance_note(&self) -> String {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        match &self.provenance {
            Provenance::Verified => format!(
                "host budget {:.1} GiB, cgroup limit verified",
                gib(self.budget())
            ),
            Provenance::Unified => {
                format!("host budget {:.1} GiB, unified memory", gib(self.budget()))
            }
            Provenance::Bare(reason) => format!(
                "host budget {:.1} GiB, cgroup limit unverified (bare MemAvailable): {reason}",
                gib(self.budget())
            ),
        }
    }

    /// `MemTotal` alone, from `/proc/meminfo`: what a plan that only needs the machine's size
    /// asks for (the unified-memory fractions), with no cgroup read.
    #[cfg(all(not(target_os = "macos"), any(test, target_os = "linux")))]
    pub(crate) fn physical_total() -> Option<u64> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        meminfo_bytes("the host", &text, "MemTotal:").ok()
    }

    /// Whether the cgroup clamp was verified or the facts are the bare figures.
    pub(crate) fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    /// The checked path finds the process's cgroup tree, checks it, and reads every limit on the
    /// way to the root. It refuses for any failed check. [`HostFacts::read`] turns that refusal
    /// into the bare figures.
    #[cfg(any(test, target_os = "linux"))]
    fn verified_in(
        label: &'static str,
        root_label: &'static str,
        proc: &std::path::Path,
        root: &std::path::Path,
        pid: u32,
    ) -> Result<Self, EngError> {
        let meminfo = read_admission_file(label, &proc.join("meminfo"))?;
        let membership = read_admission_file(label, &proc.join("self/cgroup"))?;
        let mounts = read_admission_file(label, &proc.join("self/mountinfo"))?;
        let group = cgroup_from_proc(label, root, &membership, &mounts, pid)?;
        let root = std::fs::canonicalize(root).map_err(|error| root_error(root_label, error))?;
        let mut facts =
            Self::from_meminfo(label, &meminfo, cgroup_remaining_in(label, &root, &group)?)?;
        facts.cgroup_room = cgroup_room_in(label, &root, &group)?;
        Ok(facts)
    }

    /// Private to `verified_in` except for tests: the host tests of the memory plans and the
    /// residency tests. Those tests build the synthetic snapshot that a startup reads through
    /// `read` (the same seam).
    #[cfg(any(test, target_os = "linux"))]
    pub(crate) fn from_meminfo(
        label: &'static str,
        contents: &str,
        cgroup_remaining: Option<u64>,
    ) -> Result<Self, EngError> {
        let total = meminfo_bytes(label, contents, "MemTotal:")?;
        let available = meminfo_bytes(label, contents, "MemAvailable:")?;
        if total == 0 || available > total {
            return Err(EngError::MemoryPlan(format!(
                "{label} memory snapshot has inconsistent totals."
            )));
        }
        Ok(Self {
            mem_total: total,
            mem_available: available,
            cgroup_remaining,
            cgroup_room: cgroup_remaining,
            provenance: Provenance::Verified,
            process_rss: 0,
            others_promised: 0,
        })
    }

    /// These facts with `inactive_file` bytes of the cgroup's charge as reclaimable file cache. The
    /// room the cgroup leaves a payload (`max - (current - inactive_file)`) grows by those bytes.
    /// The bytes the cgroup leaves unused do not grow. These facts with `bytes` promised by the
    /// other live fifisrv processes ([`super::host_ledger`]).
    #[cfg(test)]
    pub(crate) fn with_others_promised(mut self, bytes: u64) -> Self {
        self.others_promised = bytes;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_process_resident(mut self, bytes: u64) -> Self {
        self.process_rss = bytes;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_reclaimable_cache(mut self, inactive_file: u64) -> Self {
        self.cgroup_room = self
            .cgroup_remaining
            .map(|remaining| remaining.saturating_add(inactive_file));
        self
    }

    /// The byte budget admission admits against: `MemAvailable` clamped by every enclosing
    /// cgroup's remaining bytes. The same figure the admission checks refuse against,
    /// so a host plan sized from it cannot disagree with the guard that checks it. Names no
    /// model family, so any family's host plan may reuse it.
    pub(crate) fn budget(&self) -> u64 {
        self.cgroup_remaining
            .map_or(self.mem_available, |remaining| {
                remaining.min(self.mem_available)
            })
    }

    /// [`HostFacts::budget`] less the bytes the other live fifisrv processes promised inside their
    /// load window. This uses the larger of the snapshot's figure and the live figure. It fails
    /// closed for an unreadable host ledger directory.
    pub(crate) fn try_unreserved_budget(&self) -> Result<u64, EngError> {
        let live_promised = super::host_ledger::HostLedger::try_others_promised_bytes()?;
        Ok(self
            .budget()
            .saturating_sub(self.others_promised.max(live_promised)))
    }

    /// Best-effort wrapper around [`Self::try_unreserved_budget`] failing closed to `0` on
    /// ledger read errors.
    pub(crate) fn unreserved_budget(&self) -> u64 {
        self.try_unreserved_budget().unwrap_or(0)
    }

    /// `MemTotal`, bytes.
    pub(crate) fn total(&self) -> u64 {
        self.mem_total
    }

    /// The bytes the OS keeps out of every host plan on this machine ([`os_floor_of`]).
    pub(crate) fn os_floor(&self) -> u64 {
        match self.provenance {
            Provenance::Unified => self.mem_total - super::host_budget(self.mem_total),
            _ => super::os_floor_of(self.mem_total),
        }
    }

    /// What a plan may spend on the process and its stores: `MemAvailable` above the OS floor,
    /// and no more than the enclosing cgroup has left.
    ///
    /// The floor guards the rest of the host (the OS, other processes) from this one. A cgroup
    /// limit already fences this process off from the host. Thus the limit is spent whole, and the
    /// floor is not charged inside it. A startup under `MemoryMax=12G` plans against 12 GiB, not 4.
    /// This method subtracts the promises of the other live fifisrv processes inside
    /// their load window ([`super::host_ledger`]). It does not subtract what this process keeps
    /// back, so those promises are never charged as this process's own terms.
    pub(crate) fn spare(&self) -> u64 {
        self.spare_unreserved().saturating_sub(self.others_promised)
    }

    /// [`HostFacts::spare`] before the other processes' promises are subtracted.
    fn spare_unreserved(&self) -> u64 {
        let above_floor = self.mem_available.saturating_sub(self.os_floor());
        self.cgroup_remaining
            .map_or(above_floor, |remaining| remaining.min(above_floor))
    }

    /// The bytes of the budget a plan with its own process terms keeps back: the budget less
    /// what [`HostFacts::spare`] allows spending before other processes' promises. The whole OS
    /// floor while the host is the binding limit, less while a cgroup is.
    pub(crate) fn kept_back(&self) -> u64 {
        self.budget() - self.spare_unreserved()
    }

    /// The host's memory at a load that measures a peak against the whole pool beside a plan. It
    /// equals the budget less the other engines' promises, the same promises [`HostFacts::spare`]
    /// subtracts ([`super::host_ledger`]). While those promises stay within the spare, this equals
    /// the spare and [`HostFacts::kept_back`] together. The window is never below zero.
    pub(crate) fn window(&self) -> u64 {
        self.budget().saturating_sub(self.others_promised)
    }

    /// The resident set of this process at fact-read time, or zero on a read failure.
    pub(crate) fn process_resident(&self) -> u64 {
        self.process_rss
    }
    /// The bytes the other live fifisrv processes promised inside their load window at fact-read
    /// time. Zero with the ledger off.
    pub(crate) fn others_promised(&self) -> u64 {
        self.others_promised
    }

    /// What an admission that charges only its payload may spend: [`HostFacts::spare`]. Inside a
    /// binding cgroup (with no OS floor charged), it may spend no more than the cgroup's room less
    /// the shared host margin. That margin covers the heap, CUDA context, and staging the process
    /// still grows.
    ///
    /// The room is `max - (current - inactive_file)`. `memory.current` already holds the process's
    /// resident set once. The file cache a model read left behind is reclaimable. Thus neither the
    /// resident set nor the cache is charged a second time.
    pub(crate) fn payload_spare(&self) -> u64 {
        self.payload_spare_unreserved()
            .saturating_sub(self.others_promised)
    }

    /// [`HostFacts::payload_spare`] before the other processes' promises are subtracted.
    pub(crate) fn payload_spare_unreserved(&self) -> u64 {
        let above_floor = self.mem_available.saturating_sub(self.os_floor());
        self.cgroup_payload_room()
            .map_or(above_floor, |room| above_floor.min(room))
    }

    /// What the enclosing cgroup leaves a payload: its room (`max - (current - inactive_file)`)
    /// less the shared host margin. Returns `None` without a binding cgroup limit.
    /// [`HostFacts::admit_payload`] never refuses a store funded up to this figure for the
    /// cgroup's sake.
    pub(crate) fn cgroup_payload_room(&self) -> Option<u64> {
        self.cgroup_room
            .map(|room| room.saturating_sub(super::HOST_MARGIN_BYTES))
    }

    /// `MemTotal` paired with [`HostFacts::budget`], for host plans that carry
    /// both figures (the tier and bank plans read them as a pair).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the CUDA-build facts paths read the pair")
    )]
    pub(crate) fn host_memory(&self) -> (u64, u64) {
        (self.mem_total, self.budget())
    }

    /// [`HostFacts::admit_payload`] with the caller's label as the refusing name.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the refusals are pinned by this module's tests")
    )]
    pub(crate) fn admit(&self, label: &'static str, required: u64) -> Result<(), EngError> {
        self.admit_payload(required, label)
    }

    /// The admission check for a payload (a store, a snapshot, a pinned pool). The payload must fit
    /// [`HostFacts::payload_spare`]. Thus the host margin is always charged beside the payload,
    /// and no caller can leave the margin out. The refusal names the caller.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the refusals are pinned by this module's tests")
    )]
    pub(crate) fn admit_payload(&self, required: u64, what: &str) -> Result<(), EngError> {
        self.admit_within(required, what, self.payload_spare_unreserved())
    }

    /// Checks whether `required` bytes fit within the current payload headroom under the
    /// `HostLedger` admission lock without permanently recording an unwithdrawable load promise.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by transactional host staging buffer transitions and tests"
        )
    )]
    pub(crate) fn check_payload_headroom(&self, required: u64, what: &str) -> Result<(), EngError> {
        self.check_within_excluding(required, what, self.payload_spare_unreserved(), None)
    }

    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by transactional host staging buffer transitions and tests"
        )
    )]
    fn check_payload_headroom_excluding(
        &self,
        required: u64,
        what: &str,
        exclude_stage_key: Option<&str>,
    ) -> Result<(), EngError> {
        self.check_within_excluding(
            required,
            what,
            self.payload_spare_unreserved(),
            exclude_stage_key,
        )
    }

    /// Transactional, fail-closed host staging buffer growth:
    ///
    /// 1. Admits the **transient reallocation peak** (`needed` bytes for the new backing while the
    ///    previous backing remains live) against [`Self::check_payload_headroom`]. Publishes a
    ///    reversible `HostLedger` stage entry for the transition window.
    /// 2. Allocates the replacement backing via [`Vec::try_reserve_exact`] without mutating `buf`
    ///    in place. Thus any allocation failure leaves `buf` intact and rolls back the staged
    ///    commitment unconditionally.
    /// 3. Checks the allocator's actual returned capacity (`replacement.capacity()`). Any
    ///    allocator rounding above `needed` must also pass [`Self::check_payload_headroom`] before
    ///    retaining the new backing, failing closed otherwise.
    /// 4. Copies the live prefix, swaps `*buf = replacement` (freeing the previous backing), then
    ///    settles or withdraws the transient `HostLedger` stage commitment.
    ///
    /// Returns `Ok(true)` for grown backing capacity, or `Ok(false)` for sufficient
    /// existing capacity.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by CUDA compacted expert staging and host tests"
        )
    )]
    pub(crate) fn admit_and_resize_exact_buf(
        &self,
        buf: &mut Vec<u8>,
        needed: usize,
        what: &str,
    ) -> Result<bool, EngError> {
        self.admit_and_resize_exact_buf_with_alloc(buf, needed, what, |cap| {
            let mut replacement = Vec::new();
            replacement.try_reserve_exact(cap).map_err(|err| {
                EngError::MemoryPlan(format!(
                    "{what}: cannot reserve {cap} B exact host staging buffer: {err}"
                ))
            })?;
            Ok(replacement)
        })
    }

    /// Testable core of [`Self::admit_and_resize_exact_buf`] parameterized by the backing
    /// allocator so allocation failures and allocator over-allocation can be verified
    /// deterministically.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by admit_and_resize_exact_buf and deterministic rollback tests"
        )
    )]
    pub(crate) fn admit_and_resize_exact_buf_with_alloc<F>(
        &self,
        buf: &mut Vec<u8>,
        needed: usize,
        what: &str,
        alloc: F,
    ) -> Result<bool, EngError>
    where
        F: FnOnce(usize) -> Result<Vec<u8>, EngError>,
    {
        self.admit_and_resize_exact_buf_with_hooks(buf, needed, what, alloc, |_| Ok(()))
    }

    /// Transactional core with both a backing allocator hook and a pre-swap capacity admission hook
    /// (`on_actual_cap`, called AFTER allocation and BEFORE `*buf = replacement`). A refusal from
    /// `on_actual_cap` (for example, `ResourceLedger` rejecting allocator rounding above `needed`)
    /// drops `replacement` and leaves `buf` untouched.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by CompactedExpertStore ResourceLedger-coordinated staging and tests"
        )
    )]
    pub(crate) fn admit_and_resize_exact_buf_with_hooks<F, G>(
        &self,
        buf: &mut Vec<u8>,
        needed: usize,
        what: &str,
        alloc: F,
        mut on_actual_cap: G,
    ) -> Result<bool, EngError>
    where
        F: FnOnce(usize) -> Result<Vec<u8>, EngError>,
        G: FnMut(u64) -> Result<(), EngError>,
    {
        if needed <= buf.capacity() {
            if buf.len() < needed {
                buf.resize(needed, 0);
            }
            return Ok(false);
        }
        let peak_bytes = needed as u64;
        self.check_payload_headroom_excluding(peak_bytes, what, None)?;
        let stage = StagedHostTransition::enter(what, peak_bytes)?;
        // Re-check after publishing the stage entry so a concurrent process cannot race past,
        // explicitly excluding only this transition's own stage key so `peak_bytes` is counted
        // once rather than twice.
        self.check_payload_headroom_excluding(peak_bytes, what, stage.excluded_key())?;

        let mut replacement = alloc(needed)?;
        let actual_cap = replacement.capacity() as u64;
        if actual_cap < peak_bytes {
            return Err(EngError::MemoryPlan(format!(
                "{what}: allocated host staging capacity {actual_cap} B is below requested {peak_bytes} B"
            )));
        }
        if actual_cap > peak_bytes {
            // Allocator rounded up beyond the admitted peak: admit the true capacity before
            // retaining it, or fail closed and drop `replacement` + roll back `stage`.
            self.check_payload_headroom_excluding(actual_cap, what, stage.excluded_key())?;
            stage.update(actual_cap)?;
            self.check_payload_headroom_excluding(actual_cap, what, stage.excluded_key())?;
        }
        on_actual_cap(actual_cap)?;

        let live_len = buf.len();
        replacement.clear();
        replacement.extend_from_slice(&buf[..live_len]);
        replacement.resize(needed, 0);
        // Verify `resize` did not trigger an unexpected reallocation beyond admitted capacity.
        let post_cap = replacement.capacity() as u64;
        if post_cap > actual_cap {
            self.check_payload_headroom_excluding(post_cap, what, stage.excluded_key())?;
            stage.update(post_cap)?;
            self.check_payload_headroom_excluding(post_cap, what, stage.excluded_key())?;
            on_actual_cap(post_cap)?;
        }
        // Swap installs the admitted replacement and immediately drops the old backing; `stage`
        // settles/unstages the transient peak on drop right afterward.
        *buf = replacement;
        drop(stage);
        Ok(true)
    }

    /// The admission check for bytes that already include the process's own terms. Such a
    /// plan charges its heap, margin, and staging itself, as the Flash-Next host plan
    /// does. Those bytes must fit [`HostFacts::spare`]. A caller that charges only a
    /// payload uses [`HostFacts::admit_payload`].
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the refusals are pinned by this module's tests")
    )]
    pub(crate) fn admit_process_bytes(&self, required: u64, what: &str) -> Result<(), EngError> {
        self.admit_within(required, what, self.spare_unreserved())
    }

    fn check_within_excluding(
        &self,
        required: u64,
        what: &str,
        spare_unreserved: u64,
        exclude_stage_key: Option<&str>,
    ) -> Result<(), EngError> {
        super::host_ledger::HostLedger::try_admission(|| {
            self.verify_headroom_locked_excluding(
                required,
                what,
                spare_unreserved,
                exclude_stage_key,
            )
        })
    }

    fn verify_headroom_locked_excluding(
        &self,
        required: u64,
        what: &str,
        spare_unreserved: u64,
        exclude_stage_key: Option<&str>,
    ) -> Result<(), EngError> {
        let promised_others = self.others_promised.max(
            super::host_ledger::HostLedger::try_others_promised_bytes_excluding(exclude_stage_key)?,
        );
        #[cfg(test)]
        let materialized = super::host_ledger::HostLedger::own_materialized_bytes();
        #[cfg(not(test))]
        let materialized = 0;
        let spare = spare_unreserved
            .saturating_add(materialized)
            .saturating_sub(promised_others);
        let available = self.budget();
        if spare == 0 || required > spare {
            let promised = promised_others.min(available.saturating_sub(spare));
            let and_promised = if promised == 0 {
                String::new()
            } else {
                format!(" and {promised} bytes promised to other loading engines")
            };
            return Err(EngError::MemoryPlan(format!(
                "{what} needs {required} bytes plus {} bytes for the OS floor{and_promised}. Available host/cgroup budget: {available} bytes.",
                available.saturating_sub(spare) - promised
            )));
        }
        Ok(())
    }

    /// The one admission check, under the ledger lock. This check reads the other processes'
    /// promises again under the lock, because the facts were read before this decision. It charges
    /// any promise published in between. The snapshot's own figure stays charged as well. Its
    /// `MemAvailable` predates any allocation a since-withdrawn promise stood for. Test builds
    /// credit back the owner's materialized bytes inside its own window, because `MemAvailable`
    /// already lacks them. No production allocation reports inside a window yet.
    fn admit_within(
        &self,
        required: u64,
        what: &str,
        spare_unreserved: u64,
    ) -> Result<(), EngError> {
        super::host_ledger::HostLedger::try_admission(|| {
            self.verify_headroom_locked_excluding(required, what, spare_unreserved, None)?;
            super::host_ledger::HostLedger::try_record(required, what)?;
            Ok(())
        })
    }
}

/// RAII reversible `HostLedger` stage reservation for transient host buffer reallocations.
/// Unstages unconditionally on error, unwind, or successful swap settlement.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "used by transactional host buffer growth")
)]
struct StagedHostTransition {
    key: String,
    active: bool,
}

#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "used by transactional host buffer growth")
)]
impl StagedHostTransition {
    fn enter(what: &str, bytes: u64) -> Result<Self, EngError> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let key = format!(
            "host-staging-transition-{what}-{}-{seq}",
            std::process::id()
        );
        let active = super::host_ledger::HostLedger::try_stage_strict(&key, bytes)?;
        Ok(Self { key, active })
    }

    fn excluded_key(&self) -> Option<&str> {
        self.active.then_some(self.key.as_str())
    }

    fn update(&self, bytes: u64) -> Result<(), EngError> {
        if self.active {
            super::host_ledger::HostLedger::try_stage_strict(&self.key, bytes)?;
        }
        Ok(())
    }
}

impl Drop for StagedHostTransition {
    fn drop(&mut self) {
        if self.active {
            super::host_ledger::HostLedger::unstage(&self.key);
            self.active = false;
        }
    }
}

/// This process's resident set in bytes (`VmRSS` of `<proc>/self/status`), or 0 on an
/// unreadable file.
#[cfg(any(test, target_os = "linux"))]
fn resident_set_bytes(proc: &std::path::Path) -> u64 {
    std::fs::read_to_string(proc.join("self/status"))
        .ok()
        .and_then(|text| {
            let line = text.lines().find_map(|line| line.strip_prefix("VmRSS:"))?;
            let mut fields = line.split_whitespace();
            let kib = fields.next()?.parse::<u64>().ok()?;
            (fields.next() == Some("kB")).then(|| kib.saturating_mul(1024))
        })
        .unwrap_or(0)
}

#[cfg(any(test, target_os = "linux"))]
fn meminfo_bytes(label: &'static str, contents: &str, name: &str) -> Result<u64, EngError> {
    let invalid = || {
        EngError::MemoryPlan(format!(
            "{label} needs one valid {name} value in kB from /proc/meminfo."
        ))
    };
    let mut matches = contents.lines().filter_map(|line| line.strip_prefix(name));
    let mut fields = matches.next().ok_or_else(invalid)?.split_whitespace();
    let bytes = fields
        .next()
        .and_then(|value| value.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
        .ok_or_else(invalid)?;
    if fields.next() != Some("kB") || fields.next().is_some() || matches.next().is_some() {
        return Err(invalid());
    }
    Ok(bytes)
}

#[cfg(any(test, target_os = "linux"))]
fn cgroup_remaining_bytes(
    label: &'static str,
    maximum: &str,
    current: &str,
) -> Result<Option<u64>, EngError> {
    let invalid = || {
        EngError::MemoryPlan(format!(
            "{label} needs memory.max as max or an unsigned byte count, and memory.current as an unsigned byte count."
        ))
    };
    let parse = |value: &str| {
        let value = value.trim();
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid());
        }
        value.parse::<u64>().map_err(|_| invalid())
    };
    let current = parse(current)?;
    match maximum.trim() {
        "max" => Ok(None),
        maximum => Ok(Some(parse(maximum)?.saturating_sub(current))),
    }
}

#[cfg(any(test, target_os = "linux"))]
fn root_error(root_label: &str, error: std::io::Error) -> EngError {
    EngError::MemoryPlan(format!("{root_label} cgroup root: {error}"))
}

#[cfg(any(test, target_os = "linux"))]
fn read_admission_file(label: &'static str, path: &std::path::Path) -> Result<String, EngError> {
    std::fs::read_to_string(path).map_err(|error| {
        EngError::MemoryPlan(format!("{label} cannot read {}: {error}", path.display()))
    })
}

// Discovery must verify the global controller root and reject hidden ancestors first.
#[cfg(any(test, target_os = "linux"))]
fn cgroup_remaining_in(
    label: &'static str,
    root: &std::path::Path,
    cgroup: &std::path::Path,
) -> Result<Option<u64>, EngError> {
    if !root.is_absolute()
        || !cgroup.is_absolute()
        || !cgroup.starts_with(root)
        || root
            .components()
            .chain(cgroup.components())
            .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(EngError::MemoryPlan(format!(
            "{label} cgroup must be inside its verified controller root."
        )));
    }
    let mut minimum: Option<u64> = None;
    let mut group = cgroup;
    while group != root {
        let parent = group.parent().ok_or_else(|| {
            EngError::MemoryPlan(format!("{label} cgroup has no controller ancestor."))
        })?;
        if read_admission_file(label, &parent.join("cgroup.subtree_control"))?
            .split_whitespace()
            .any(|controller| controller == "memory")
            && let Some(remaining) = cgroup_remaining_bytes(
                label,
                &read_admission_file(label, &group.join("memory.max"))?,
                &read_admission_file(label, &group.join("memory.current"))?,
            )?
        {
            minimum = Some(minimum.map_or(remaining, |previous| previous.min(remaining)));
        }
        group = parent;
    }
    // The root of a cgroup namespace is the container's own cgroup: no parent is visible, so
    // its limit is the outermost one. The global root has no limit files.
    if root.join("memory.max").exists() {
        let remaining = cgroup_remaining_bytes(
            label,
            &read_admission_file(label, &root.join("memory.max"))?,
            &read_admission_file(label, &root.join("memory.current"))?,
        )?;
        if let Some(remaining) = remaining {
            minimum = Some(minimum.map_or(remaining, |previous| previous.min(remaining)));
        }
    }
    Ok(minimum)
}

/// The tightest room of the cgroup and its ancestors with a memory limit:
/// `max - (current - inactive_file)`. This counts the reclaimable file cache
/// (`inactive_file` of `memory.stat`, or zero on read failure) of each as free. This uses
/// the same walk as [`cgroup_remaining_in`].
#[cfg(any(test, target_os = "linux"))]
fn cgroup_room_in(
    label: &'static str,
    root: &std::path::Path,
    cgroup: &std::path::Path,
) -> Result<Option<u64>, EngError> {
    let room_of = |group: &std::path::Path| -> Result<Option<u64>, EngError> {
        let remaining = cgroup_remaining_bytes(
            label,
            &read_admission_file(label, &group.join("memory.max"))?,
            &read_admission_file(label, &group.join("memory.current"))?,
        )?;
        let inactive = std::fs::read_to_string(group.join("memory.stat"))
            .ok()
            .and_then(|stat| {
                stat.lines().find_map(|line| {
                    line.strip_prefix("inactive_file ")
                        .and_then(|value| value.trim().parse::<u64>().ok())
                })
            })
            .unwrap_or(0);
        Ok(remaining.map(|remaining| remaining.saturating_add(inactive)))
    };
    let mut minimum: Option<u64> = None;
    let mut group = cgroup;
    while group != root {
        let parent = group.parent().ok_or_else(|| {
            EngError::MemoryPlan(format!("{label} cgroup has no controller ancestor."))
        })?;
        if read_admission_file(label, &parent.join("cgroup.subtree_control"))?
            .split_whitespace()
            .any(|controller| controller == "memory")
            && let Some(room) = room_of(group)?
        {
            minimum = Some(minimum.map_or(room, |previous| previous.min(room)));
        }
        group = parent;
    }
    if root.join("memory.max").exists()
        && let Some(room) = room_of(root)?
    {
        minimum = Some(minimum.map_or(room, |previous| previous.min(room)));
    }
    Ok(minimum)
}

#[cfg(any(test, target_os = "linux"))]
fn verify_cgroup_root(
    label: &'static str,
    root: &std::path::Path,
    mounts: &str,
) -> Result<(), EngError> {
    let invalid = || {
        EngError::MemoryPlan(format!(
            "{label} needs one complete cgroup2 root with the memory controller."
        ))
    };
    let point = root.to_str().ok_or_else(invalid)?;
    let mut mounted = false;
    for line in mounts.lines() {
        let Some((head, tail)) = line.split_once(" - ") else {
            continue;
        };
        let fields: Vec<_> = head.split_ascii_whitespace().collect();
        if fields.get(4) != Some(&point) {
            continue;
        }
        if mounted
            || fields.get(3) != Some(&"/")
            || tail.split_ascii_whitespace().next() != Some("cgroup2")
        {
            return Err(invalid());
        }
        mounted = true;
    }
    if !mounted
        || !read_admission_file(label, &root.join("cgroup.controllers"))?
            .split_whitespace()
            .any(|controller| controller == "memory")
    {
        return Err(invalid());
    }
    // These interfaces exist on namespace/subtree roots (a container's own cgroup), but not on
    // the global root. All three together mean a namespace root, whose own limit
    // `cgroup_remaining_in` applies; some of them alone is an ambiguous tree.
    let mut present = 0;
    for name in ["cgroup.type", "memory.max", "memory.current"] {
        let path = root.join(name);
        match std::fs::metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) => present += 1,
            Err(error) => {
                return Err(EngError::MemoryPlan(format!(
                    "{label} cannot verify {}: {error}",
                    path.display()
                )));
            }
        }
    }
    if present != 0 && present != 3 {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(any(test, target_os = "linux"))]
fn cgroup_from_proc(
    label: &'static str,
    root: &std::path::Path,
    membership: &str,
    mounts: &str,
    pid: u32,
) -> Result<std::path::PathBuf, EngError> {
    let invalid = || {
        EngError::MemoryPlan(format!(
            "{label} cannot map its process inside a complete unified cgroup tree."
        ))
    };
    // Legacy hierarchies such as net_cls can coexist with v2 memory accounting.
    let mut unified_path = None;
    for line in membership.lines() {
        let mut fields = line.splitn(3, ':');
        let id = fields.next().ok_or_else(invalid)?;
        let controllers = fields.next().ok_or_else(invalid)?;
        let path = std::path::Path::new(fields.next().ok_or_else(invalid)?);
        if !path.is_absolute() {
            return Err(invalid());
        }
        if id == "0" {
            if !controllers.is_empty() || unified_path.replace(path).is_some() {
                return Err(invalid());
            }
        } else if !id.bytes().all(|b| b.is_ascii_digit())
            || id.parse::<u32>().ok().is_none_or(|id| id == 0)
            || controllers
                .split(',')
                .any(|c| c.is_empty() || c == "memory" || c.contains(char::is_whitespace))
        {
            return Err(invalid());
        }
    }
    let path = unified_path.ok_or_else(invalid)?;
    if pid == 0
        || !root.is_absolute()
        || root
            .components()
            .chain(path.components())
            .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(invalid());
    }
    let resolve = |path: &std::path::Path| {
        std::fs::canonicalize(path).map_err(|error| {
            EngError::MemoryPlan(format!(
                "{label} cannot resolve {}: {error}",
                path.display()
            ))
        })
    };
    let root = resolve(root)?;
    verify_cgroup_root(label, &root, mounts)?;
    let group = resolve(&root.join(path.strip_prefix("/").map_err(|_| invalid())?))?;
    if !group.starts_with(&root) {
        return Err(invalid());
    }
    if group != root && read_admission_file(label, &group.join("cgroup.type"))?.trim() != "domain" {
        return Err(invalid());
    }
    let mut found = false;
    for owner in read_admission_file(label, &group.join("cgroup.procs"))?.split_whitespace() {
        found |= owner.parse::<u32>().map_err(|_| invalid())? == pid;
    }
    if !found {
        return Err(invalid());
    }
    Ok(group)
}

#[cfg(test)]
mod tests {

    #[test]
    fn unreserved_budget_subtracts_the_other_processes_promises() {
        let mut host = HostFacts::from_unified(16 << 30);
        assert_eq!(
            host.unreserved_budget(),
            16 << 30,
            "no promise: the budget stands"
        );
        host.others_promised = 2 << 30;
        assert_eq!(host.unreserved_budget(), 14 << 30);
        host.others_promised = 20 << 30;
        assert_eq!(
            host.unreserved_budget(),
            0,
            "a promise above the budget leaves nothing"
        );
    }
    const LABEL: &str = "the caller";
    const ROOT_LABEL: &str = "the caller";
    use super::*;

    fn refusal_text<T>(result: Result<T, EngError>) -> String {
        match result {
            Err(EngError::MemoryPlan(message)) => message,
            Err(other) => panic!("unexpected refusal variant: {other:?}"),
            Ok(_) => panic!("expected a refusal"),
        }
    }

    #[test]
    fn the_window_is_the_budget_less_the_other_engines_promises() {
        let gib = 1u64 << 30;
        let facts = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 100000000 kB\nMemAvailable: 80000000 kB\n",
            None,
        )
        .unwrap();
        assert_eq!(
            facts.window(),
            facts.budget(),
            "no promises: the whole budget"
        );
        assert_eq!(facts.window(), facts.spare() + facts.kept_back());
        let (budget, spare_unreserved) = (facts.budget(), facts.spare_unreserved());
        let within = facts.with_others_promised(gib);
        assert_eq!(within.window(), budget - gib);
        assert_eq!(
            within.window(),
            within.spare() + within.kept_back(),
            "a promise within the spare"
        );
        let beyond = within.with_others_promised(spare_unreserved + gib);
        assert_eq!(beyond.spare(), 0);
        assert_eq!(beyond.window(), budget - spare_unreserved - gib);
        assert!(
            beyond.window() < beyond.spare() + beyond.kept_back(),
            "the spare could take none of the promises"
        );
        assert_eq!(beyond.with_others_promised(u64::MAX).window(), 0);
    }

    #[test]
    fn the_promises_of_other_loading_processes_reduce_the_spare_and_are_named_in_a_refusal() {
        let gib = 1u64 << 30;
        let facts = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 100000000 kB\nMemAvailable: 80000000 kB\n",
            Some(60 * gib),
        )
        .unwrap();
        let unreserved = facts.spare();
        assert_eq!(unreserved, 60 * gib, "the cgroup binds");
        assert_eq!(facts.payload_spare_unreserved(), 58 * gib);
        let promised = gib;
        let facts = facts.with_others_promised(promised);
        assert_eq!(facts.spare(), unreserved - promised);
        assert_eq!(
            facts.payload_spare(),
            facts.payload_spare_unreserved() - promised
        );
        assert_eq!(facts.kept_back(), facts.budget() - facts.spare_unreserved());
        let fits_alone = unreserved - gib / 2; // fits alone, not beside the promise
        let refusal = refusal_text(facts.admit_process_bytes(fits_alone, LABEL));
        assert!(
            refusal.contains(&format!(
                "and {promised} bytes promised to other loading engines"
            )),
            "{refusal}"
        );
        assert!(
            facts
                .admit_process_bytes(unreserved - promised - gib, LABEL)
                .is_ok()
        );
        let saturated = facts.clone().with_others_promised(u64::MAX);
        assert_eq!(saturated.spare(), 0);
        let refusal = refusal_text(saturated.admit(LABEL, gib));
        assert!(
            refusal.contains("promised to other loading engines"),
            "{refusal}"
        );
    }

    #[test]
    fn refusal_texts_carry_the_neutral_label_and_name_no_family() {
        let no_family = |message: &str| {
            assert!(message.contains(LABEL), "{message}");
            assert!(
                !message.contains("Flint") && !message.contains("Flash"),
                "{message}"
            );
        };
        // Every reachable refusal, produced, not quoted from the source.
        no_family(&refusal_text(HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
            None,
        )));
        no_family(&refusal_text(meminfo_bytes(LABEL, "junk", "MemAvailable:")));
        no_family(&refusal_text(cgroup_remaining_bytes(LABEL, "bogus", "0")));
        no_family(&refusal_text(read_admission_file(
            LABEL,
            std::path::Path::new("/nonexistent-admission-file"),
        )));
        no_family(&refusal_text(cgroup_remaining_in(
            LABEL,
            std::path::Path::new("/sys/fs/cgroup"),
            std::path::Path::new("/var"),
        )));
        no_family(&refusal_text(verify_cgroup_root(
            LABEL,
            std::path::Path::new("/definitely/not/here"),
            "",
        )));
        let (_root, _keep, directory, proc_dir) = namespace_root("max", "memory\n");
        no_family(&refusal_text(cgroup_from_proc(
            LABEL,
            &directory,
            "0::\nbroken",
            "",
            42,
        )));
        let mounts = std::fs::read_to_string(proc_dir.join("self/mountinfo")).unwrap();
        let looped = directory.join("cgroup.type");
        std::fs::remove_file(&looped).unwrap();
        std::os::unix::fs::symlink("cgroup.type", &looped).unwrap();
        no_family(&refusal_text(verify_cgroup_root(
            LABEL, &directory, &mounts,
        )));
        // The no-ancestor refusal is structurally unreachable: a cgroup that
        // starts_with(root) always walks up to root, so that branch stays
        // untriggered by design.
        // The root-label line only fires in the window between
        // cgroup_from_proc's canonicalize and verified_in's own, so it is
        // pinned through root_error rather than produced end to end.
        assert_eq!(
            refusal_text::<()>(Err(root_error(ROOT_LABEL, std::io::Error::other("x")))),
            "the caller cgroup root: x"
        );
        no_family(&refusal_text(cgroup_from_proc(
            LABEL,
            &directory,
            "0::/missing-group\n",
            &std::fs::read_to_string(proc_dir.join("self/mountinfo")).unwrap(),
            42,
        )));
        assert_eq!(
            refusal_text(HostFacts::from_meminfo(
                LABEL,
                "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
                None
            )),
            "the caller memory snapshot has inconsistent totals."
        );
        assert_eq!(
            refusal_text(meminfo_bytes(LABEL, "junk", "MemAvailable:")),
            "the caller needs one valid MemAvailable: value in kB from /proc/meminfo."
        );
        assert_eq!(
            refusal_text(cgroup_remaining_bytes(LABEL, "bogus", "0")),
            "the caller needs memory.max as max or an unsigned byte count, and memory.current as an unsigned byte count."
        );
        assert!(
            refusal_text(read_admission_file(
                LABEL,
                std::path::Path::new("/nonexistent-admission-file")
            ))
            .starts_with("the caller cannot read /nonexistent-admission-file: ")
        );
        assert_eq!(
            refusal_text(cgroup_remaining_in(
                LABEL,
                std::path::Path::new("/sys/fs/cgroup"),
                std::path::Path::new("/var")
            )),
            "the caller cgroup must be inside its verified controller root."
        );
        assert_eq!(
            refusal_text(verify_cgroup_root(
                LABEL,
                std::path::Path::new("/definitely/not/here"),
                ""
            )),
            "the caller needs one complete cgroup2 root with the memory controller."
        );
        assert_eq!(
            refusal_text(cgroup_from_proc(
                LABEL,
                std::path::Path::new("/sys/fs/cgroup"),
                "garbage",
                "",
                42
            )),
            "the caller cannot map its process inside a complete unified cgroup tree."
        );
    }

    #[test]
    fn flint_label_refusals_keep_the_frozen_texts_in_full() {
        const FLINT: &str = "Flint expert cache";
        assert_eq!(
            refusal_text(HostFacts::from_meminfo(
                FLINT,
                "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
                None
            )),
            "Flint expert cache memory snapshot has inconsistent totals."
        );
        assert_eq!(
            refusal_text(cgroup_remaining_in(
                FLINT,
                std::path::Path::new("/sys/fs/cgroup"),
                std::path::Path::new("/var")
            )),
            "Flint expert cache cgroup must be inside its verified controller root."
        );
        assert_eq!(
            refusal_text(verify_cgroup_root(
                FLINT,
                std::path::Path::new("/definitely/not/here"),
                ""
            )),
            "Flint expert cache needs one complete cgroup2 root with the memory controller."
        );
        assert_eq!(
            refusal_text(cgroup_from_proc(
                FLINT,
                std::path::Path::new("/sys/fs/cgroup"),
                "garbage",
                "",
                42
            )),
            "Flint expert cache cannot map its process inside a complete unified cgroup tree."
        );
        assert_eq!(
            refusal_text::<()>(Err(root_error("Flint", std::io::Error::other("x")))),
            "Flint cgroup root: x"
        );
    }

    #[test]
    fn captured_cgroup_roots_match_real_admission() {
        let captures: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/cgroup-views-20261028.json")).unwrap();
        let hostns: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/cgroup-hostns-20261028.json")).unwrap();
        let host_files = captures["host"]["root_file_names"].as_array().unwrap();
        for name in ["cgroup.type", "memory.max", "memory.current"] {
            assert!(!host_files.iter().any(|value| value.as_str() == Some(name)));
        }
        for (name, view, accepted) in [
            ("container", &captures["container"], false),
            ("host", &captures["host"], true),
            ("hostns", &hostns, true),
        ] {
            let root = tempfile::tempdir().unwrap();
            let directory = root.path().canonicalize().unwrap();
            let controllers = view["controllers"].as_str().unwrap();
            assert!(
                controllers
                    .split_whitespace()
                    .any(|value| value == "memory")
            );
            std::fs::write(directory.join("cgroup.controllers"), controllers).unwrap();
            for (file, key) in [
                ("cgroup.type", "cgroup_type"),
                ("memory.max", "memory_max"),
                ("memory.current", "memory_current"),
            ] {
                if let Some(contents) = view[key].as_str() {
                    std::fs::write(directory.join(file), contents).unwrap();
                }
            }
            let mounts = view["mountinfo"]
                .as_str()
                .unwrap()
                .replace("/sys/fs/cgroup", &directory.display().to_string());
            let result = verify_cgroup_root(LABEL, &directory, &mounts);
            eprintln!("captured view {name}: accepted={}", result.is_ok());
            if accepted {
                assert!(result.is_ok(), "{name}: {result:?}");
            } else {
                assert!(matches!(result, Err(EngError::MemoryPlan(message))
                    if message.contains("one complete cgroup2 root")));
            }
        }
    }

    #[test]
    fn an_unverified_budget_falls_back_to_the_bare_figure() {
        let refusal = EngError::MemoryPlan(String::from("admission: cannot map its process"));
        let bare = HostFacts::bare(
            LABEL,
            ROOT_LABEL,
            &refusal,
            "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n",
        )
        .unwrap();
        // The bare figures: machine-wide, no cgroup minimum applied.
        assert_eq!(bare.host_memory(), (32u64 << 30, 24u64 << 30));
        assert!(matches!(bare.provenance(), Provenance::Bare(text) if text.contains("cannot map")));
    }

    #[test]
    fn captured_jetson_layout_refuses_cleanly_to_the_bare_fallback() {
        // The Xavier (L4T) runs hybrid cgroup v1 with a controller-less unified tree: the
        // membership's first line is a v1 controller line, not `0::`, and no memory limit
        // lives anywhere the unified reader looks. The capture pins that this layout refuses
        // with the clean "cannot map" error — the refusal `read` turns into the
        // bare `/proc/meminfo` fallback — before any filesystem access at all.
        let jetson: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/cgroup-jetson-20261118.json")).unwrap();
        let view = &jetson["jetson"];
        assert_eq!(view["unified_controllers"].as_str().unwrap(), "");
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().canonicalize().unwrap();
        let result = cgroup_from_proc(
            LABEL,
            &directory,
            view["membership"].as_str().unwrap(),
            view["mountinfo"].as_str().unwrap(),
            std::process::id(),
        );
        assert!(
            matches!(&result, Err(EngError::MemoryPlan(message))
                if message.contains("cannot map its process")),
            "the Jetson layout must refuse, not resolve or panic: {result:?}"
        );
        // The refusal happens before the tree is read: the untouched directory proves it.
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 0);
        eprintln!("captured jetson view: refused cleanly, bare fallback applies");
    }

    #[test]
    fn captured_cgroup_host_member_maps_to_nested_group() {
        let captures: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/cgroup-views-20261028.json")).unwrap();
        let view = &captures["host"];
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().canonicalize().unwrap();
        std::fs::write(
            directory.join("cgroup.controllers"),
            view["controllers"].as_str().unwrap(),
        )
        .unwrap();
        let membership = view["membership"].as_str().unwrap();
        let group = directory.join(membership.trim().strip_prefix("0::/").unwrap());
        std::fs::create_dir_all(&group).unwrap();
        std::fs::write(
            group.join("cgroup.type"),
            view["member_type"].as_str().unwrap(),
        )
        .unwrap();
        std::fs::write(
            group.join("cgroup.procs"),
            view["member_procs"].as_str().unwrap(),
        )
        .unwrap();
        let mounts = view["mountinfo"]
            .as_str()
            .unwrap()
            .replace("/sys/fs/cgroup", &directory.display().to_string());
        let pid = u32::try_from(view["pid"].as_u64().unwrap()).unwrap();
        let result = cgroup_from_proc(LABEL, &directory, membership, &mounts, pid);
        assert_eq!(result.unwrap(), group);
        eprintln!("captured host member: mapped=true pid={pid}");
    }

    /// The canonical controller root and its member group, plus the mounts that cover it.
    /// Paths are canonical so the strict ParentDir refusal in `cgroup_from_proc` judges the
    /// fixture tree, never the caller's `TMPDIR` spelling.
    fn discovery_fixture() -> (
        tempfile::TempDir,
        std::path::PathBuf,
        std::path::PathBuf,
        String,
    ) {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().canonicalize().unwrap();
        let group = directory.join("work");
        std::fs::create_dir(&group).unwrap();
        std::fs::write(directory.join("cgroup.controllers"), "memory\n").unwrap();
        std::fs::write(group.join("cgroup.type"), "domain\n").unwrap();
        std::fs::write(group.join("cgroup.procs"), "41\n42\n").unwrap();
        let mounts = format!(
            "36 29 0:33 / {} rw - cgroup2 cgroup rw\n",
            directory.display()
        );
        (root, directory, group, mounts)
    }

    #[test]
    fn cgroup_discovery_resolves_own_pid_in_global_tree() {
        let (_root, directory, group, mounts) = discovery_fixture();
        let resolved = cgroup_from_proc(LABEL, &directory, "0::/work\n", &mounts, 42);
        assert!(
            resolved.is_ok(),
            "a complete global cgroup tree must resolve its own process group"
        );
        assert_eq!(resolved.unwrap(), group);
    }

    #[cfg(unix)]
    #[test]
    fn cgroup_discovery_matches_canonical_mount_paths() {
        let (_root, directory, group, mounts) = discovery_fixture();
        let aliases = tempfile::tempdir().unwrap();
        let alias = aliases
            .path()
            .canonicalize()
            .unwrap()
            .join("controller-root");
        std::os::unix::fs::symlink(&directory, &alias).unwrap();
        let resolved = cgroup_from_proc(LABEL, &alias, "0::/work\n", &mounts, 42).unwrap();
        assert_eq!(resolved, group);
    }

    #[cfg(unix)]
    #[test]
    fn a_root_spelled_through_parent_components_is_refused() {
        // The strictness is the point: a root that merely RESOLVES to the fixture
        // tree but is spelled with ".." (a TMPDIR like "/x/wt/../tmp") is refused
        // before canonicalization, so an ambiguous tree never becomes a budget.
        let (_root, directory, _group, mounts) = discovery_fixture();
        let dotted = directory.join("..").join(directory.file_name().unwrap());
        // The dotted spelling must resolve to the very fixture tree, so the
        // refusal below can only come from the strict ParentDir check.
        assert_eq!(
            std::fs::canonicalize(&dotted).unwrap(),
            std::fs::canonicalize(&directory).unwrap()
        );
        let result = cgroup_from_proc(LABEL, &dotted, "0::/work\n", &mounts, 42);
        assert!(
            matches!(&result, Err(EngError::MemoryPlan(message))
                if message.contains("cannot map its process")),
            "a root spelled with .. must be refused, got {result:?}"
        );
    }

    #[test]
    fn cgroup_discovery_rejects_hidden_or_ambiguous_roots() {
        for (name, contents) in [
            ("cgroup.type", "domain\n"),
            ("memory.max", "max\n"),
            ("memory.current", "0\n"),
            ("cgroup.controllers", "cpu\n"),
        ] {
            let (_root, directory, _, mounts) = discovery_fixture();
            std::fs::write(directory.join(name), contents).unwrap();
            let result = cgroup_from_proc(LABEL, &directory, "0::/work\n", &mounts, 42);
            assert!(
                matches!(result, Err(EngError::MemoryPlan(message))
                    if message.contains("complete cgroup2 root")),
                "must reject root interface {name}"
            );
        }
        for (source, filesystem, copies) in [
            ("/delegated", "cgroup2", 1),
            ("/", "tmpfs", 1),
            ("/", "cgroup2", 2),
        ] {
            let (_root, directory, group, _) = discovery_fixture();
            let mounts = format!(
                "36 29 0:33 {source} {} rw - {filesystem} cgroup rw\n",
                group.parent().unwrap().display()
            )
            .repeat(copies);
            let result = cgroup_from_proc(LABEL, &directory, "0::/work\n", &mounts, 42);
            assert!(
                matches!(result, Err(EngError::MemoryPlan(message))
                    if message.contains("complete cgroup2 root")),
                "must reject mount {source}/{filesystem}/{copies}"
            );
        }
    }

    /// A container's view: the cgroup root is the container's own cgroup, with limit files.
    /// Both returned paths are canonical so the strict ParentDir refusals judge the fixture
    /// tree, never the caller's `TMPDIR` spelling; the TempDirs only keep the trees alive.
    fn namespace_root(
        maximum: &str,
        controllers: &str,
    ) -> (
        tempfile::TempDir,
        tempfile::TempDir,
        std::path::PathBuf,
        std::path::PathBuf,
    ) {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().canonicalize().unwrap();
        for (name, contents) in [
            ("cgroup.controllers", controllers),
            ("cgroup.subtree_control", ""),
            ("cgroup.type", "domain\n"),
            ("cgroup.procs", "1\n42\n"),
            ("memory.max", maximum),
            ("memory.current", "2147483648\n"),
        ] {
            std::fs::write(directory.join(name), contents).unwrap();
        }
        let proc = tempfile::tempdir().unwrap();
        let proc_dir = proc.path().canonicalize().unwrap();
        std::fs::create_dir(proc_dir.join("self")).unwrap();
        std::fs::write(
            proc_dir.join("meminfo"),
            "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n",
        )
        .unwrap();
        std::fs::write(proc_dir.join("self/cgroup"), "0::/\n").unwrap();
        std::fs::write(
            proc_dir.join("self/mountinfo"),
            format!(
                "36 29 0:33 / {} rw - cgroup2 cgroup rw\n",
                directory.display()
            ),
        )
        .unwrap();
        (root, proc, directory, proc_dir)
    }

    #[test]
    fn a_namespace_root_applies_its_own_limit_or_falls_back_to_available_memory() {
        let (_root, _proc, directory, proc_dir) = namespace_root("8589934592\n", "memory\n");
        let budget = HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(budget.cgroup_remaining, Some(6u64 << 30));
        assert_eq!(budget.os_floor(), crate::family::mem::os_floor_of(32 << 30));
        // 6 GiB left in the cgroup: the cgroup is the binding limit, so the OS floor is not
        // charged inside it. A plan that carries its own process terms may spend the whole 6 GiB;
        // a payload keeps the process's overhead (the 2 GiB host margin here, no resident set
        // in this fixture) back inside it.
        assert!(budget.admit_process_bytes(6u64 << 30, LABEL).is_ok());
        assert!(budget.admit_process_bytes((6u64 << 30) + 1, LABEL).is_err());
        assert!(budget.admit(LABEL, 4u64 << 30).is_ok());
        assert!(budget.admit(LABEL, (4u64 << 30) + 1).is_err());
        let (_root, _proc, directory, proc_dir) = namespace_root("max\n", "memory\n");
        let budget = HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(budget.cgroup_remaining, None);
        // MemAvailable is 24 GiB; the floor of a 32 GiB host is a fifth of it.
        let spare = (24u64 << 30) - crate::family::mem::os_floor_of(32 << 30);
        assert!(budget.admit(LABEL, spare).is_ok());
        assert!(budget.admit(LABEL, spare + 1).is_err());
    }

    #[test]
    fn a_root_with_some_but_not_all_namespace_files_is_refused() {
        let files = [
            ("cgroup.type", "domain\n"),
            ("memory.max", "max\n"),
            ("memory.current", "0\n"),
        ];
        for skipped in 0..files.len() {
            let (_root, directory, _group, mounts) = discovery_fixture();
            for (index, (name, contents)) in files.iter().enumerate() {
                if index != skipped {
                    std::fs::write(directory.join(name), contents).unwrap();
                }
            }
            let result = cgroup_from_proc(LABEL, &directory, "0::/work\n", &mounts, 42);
            assert!(
                matches!(result, Err(EngError::MemoryPlan(message))
                    if message.contains("complete cgroup2 root")),
                "two of three root files without {} must be refused",
                files[skipped].0
            );
        }
    }

    #[test]
    fn a_namespace_root_without_the_memory_controller_is_refused_clearly() {
        let (_root, _proc, directory, proc_dir) = namespace_root("max\n", "cpu\n");
        let result = HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42);
        assert!(matches!(result, Err(EngError::MemoryPlan(message))
                if message.contains("complete cgroup2 root with the memory controller")));
    }

    #[test]
    fn hybrid_membership_uses_the_unified_memory_budget_in_either_order() {
        let (_root, _proc, directory, proc_dir) = namespace_root("8589934592\n", "memory\n");
        for membership in [
            "1:net_cls:/\n0::/\n",
            "0::/\n2:cpu,cpuacct:/work:bench\n",
            // A v1 line for a different controller whose path differs from the unified
            // path must not change which cgroup's limit is read.
            "0::/\n1:devices:/elsewhere\n",
        ] {
            std::fs::write(proc_dir.join("self/cgroup"), membership).unwrap();
            let budget =
                HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
            // Machine-wide MemAvailable is 24 GiB, but only 6 GiB remain in this group.
            assert_eq!(budget.budget(), 6u64 << 30);
        }
    }

    #[test]
    fn cgroup_discovery_rejects_bad_process_mapping() {
        for (membership, pid, owners, kind) in [
            ("0::/../work\n", 42, "41\n42\n", "domain"),
            ("0::work\n", 42, "41\n42\n", "domain"),
            ("0::/work\n0::/work\n", 42, "41\n42\n", "domain"),
            ("1:memory:/work\n", 42, "41\n42\n", "domain"),
            ("0::/work\n1:cpu,memory:/\n", 42, "42\n", "domain"),
            ("0::/work\n0:net_cls:/\n", 42, "42\n", "domain"),
            ("0::/work\n1::/\n", 42, "42\n", "domain"),
            ("0::/work\n1:cpu,:/\n", 42, "42\n", "domain"),
            ("0::/work\nx:cpu:/\n", 42, "42\n", "domain"),
            ("0::/work\n1:net_cls:relative\n", 42, "42\n", "domain"),
            ("0::/work\n", 0, "41\n42\n", "domain"),
            ("0::/work\n", 42, "41\n", "domain"),
            ("0::/work\n", 42, "41\n42\n", "threaded"),
            ("0::/work\n", 42, "41\n42\nnot-a-pid\n", "domain"),
        ] {
            let (_root, directory, group, mounts) = discovery_fixture();
            std::fs::write(group.join("cgroup.procs"), owners).unwrap();
            std::fs::write(group.join("cgroup.type"), kind).unwrap();
            let result = cgroup_from_proc(LABEL, &directory, membership, &mounts, pid);
            assert!(
                matches!(result, Err(EngError::MemoryPlan(message))
                    if message.contains("cannot map its process")),
                "must reject process mapping {membership:?}/{pid}/{owners:?}/{kind}"
            );
        }
    }

    #[test]
    fn cgroup_reader_rejects_missing_current_with_unlimited_max() {
        let _root = tempfile::tempdir().unwrap();
        let directory = _root.path().canonicalize().unwrap();
        let child = directory.join("child");
        std::fs::create_dir(&child).unwrap();
        std::fs::write(directory.join("cgroup.controllers"), "memory\n").unwrap();
        std::fs::write(directory.join("cgroup.subtree_control"), "memory\n").unwrap();
        std::fs::write(child.join("memory.max"), "max\n").unwrap();
        let result = cgroup_remaining_in(LABEL, &directory, &child);
        assert!(
            matches!(
                result,
                Err(EngError::MemoryPlan(message)) if message.contains("memory.current")
            ),
            "an unreadable active charge file must not become an unlimited budget"
        );
    }

    #[test]
    fn cgroup_reader_applies_finite_ancestor_charges() {
        let _root = tempfile::tempdir().unwrap();
        let directory = _root.path().canonicalize().unwrap();
        let parent = directory.join("parent");
        let child = parent.join("child");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::write(directory.join("cgroup.controllers"), "memory\n").unwrap();
        for dir in [directory.as_path(), parent.as_path()] {
            std::fs::write(dir.join("cgroup.subtree_control"), "memory\n").unwrap();
        }
        for (dir, maximum, current) in [
            (&parent, "17179869184\n", "4294967296\n"),
            (&child, "68719476736\n", "1073741824\n"),
        ] {
            std::fs::write(dir.join("memory.max"), maximum).unwrap();
            std::fs::write(dir.join("memory.current"), current).unwrap();
        }
        let remaining = cgroup_remaining_in(LABEL, &directory, &child);
        assert!(
            remaining.is_ok(),
            "a readable hierarchy must honor finite ancestor charges"
        );
        assert_eq!(remaining.unwrap(), Some(12u64 << 30));
    }

    #[test]
    fn cgroup_snapshot_accounts_for_current_charges() {
        let remaining = cgroup_remaining_bytes(LABEL, "17179869184\n", "4294967296\n");
        assert!(
            remaining.is_ok(),
            "valid finite cgroup limit and current charges must produce a budget"
        );
        let remaining = remaining.unwrap();
        assert_eq!(remaining, Some(12u64 << 30));
        let budget = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n",
            remaining,
        )
        .unwrap();
        assert!(budget.admit_process_bytes(12u64 << 30, LABEL).is_ok());
        assert!(
            budget
                .admit_process_bytes((12u64 << 30) + 1, LABEL)
                .is_err()
        );
        assert!(budget.admit(LABEL, 10u64 << 30).is_ok());
        assert!(budget.admit(LABEL, (10u64 << 30) + 1).is_err());
    }

    #[test]
    fn budget_is_the_cgroup_minimum_in_either_order() {
        // The plan-facing accessor must hand a plan the same number the guard refuses against:
        // MemAvailable clamped by the cgroup remaining bytes, whichever side is smaller, and
        // the bare host figure when the cgroup is unlimited.
        let unlimited = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 67108864 kB\nMemAvailable: 25165824 kB\n",
            None,
        )
        .unwrap();
        assert_eq!(unlimited.budget(), 24 << 30);
        assert_eq!(unlimited.host_memory(), (64 << 30, 24 << 30));

        let cgroup_smaller = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 67108864 kB\nMemAvailable: 25165824 kB\n",
            Some(12 << 30),
        )
        .unwrap();
        assert_eq!(cgroup_smaller.budget(), 12 << 30);

        let host_smaller = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 67108864 kB\nMemAvailable: 8388608 kB\n",
            Some(12 << 30),
        )
        .unwrap();
        assert_eq!(host_smaller.budget(), 8 << 30);

        // One budget for plan and guard: the last byte the guard admits is `spare`. With the
        // cgroup binding (12 GiB left of 24 GiB available) that is the whole cgroup remainder;
        // with the host binding it is the available figure minus the 8 GiB OS floor of the
        // 64 GiB host.
        assert_eq!(cgroup_smaller.spare(), 12 << 30);
        assert!(
            cgroup_smaller
                .admit_process_bytes(12u64 << 30, LABEL)
                .is_ok()
        );
        assert!(
            cgroup_smaller
                .admit_process_bytes((12u64 << 30) + 1, LABEL)
                .is_err()
        );
        assert_eq!(
            cgroup_smaller.payload_spare(),
            10 << 30,
            "the process overhead stays back"
        );
        assert_eq!(
            unlimited.payload_spare(),
            unlimited.spare(),
            "uncapped: the floor covers it"
        );
        assert_eq!(unlimited.spare(), 16 << 30);
        assert_eq!(unlimited.kept_back(), 8 << 30);
        assert_eq!(
            host_smaller.spare(),
            0,
            "the floor is above what the host has"
        );
        // A cgroup roomier than the host above its floor does not raise the spare.
        let roomy = HostFacts::from_meminfo(
            LABEL,
            "MemTotal: 67108864 kB\nMemAvailable: 25165824 kB\n",
            Some(20 << 30),
        )
        .unwrap();
        assert_eq!(roomy.spare(), 16 << 30);
    }

    #[test]
    fn cgroup_snapshot_distinguishes_unlimited_and_exhausted_limits() {
        for (maximum, current, remaining) in [
            ("max\n", "0\n", None),
            (" max\n", "18446744073709551615\n", None),
            ("0", "0", Some(0)),
            ("1024", "1024", Some(0)),
            ("4", "8", Some(0)),
            ("18446744073709551615", "0", Some(u64::MAX)),
            ("18446744073709551615", "18446744073709551615", Some(0)),
        ] {
            assert_eq!(
                cgroup_remaining_bytes(LABEL, maximum, current).unwrap(),
                remaining,
                "{maximum:?} / {current:?}"
            );
        }
    }

    #[test]
    fn cgroup_snapshot_rejects_malformed_limits_and_current_charges() {
        for (maximum, current) in [
            ("", "0"),
            ("MAX", "0"),
            ("bad", "0"),
            ("1 kB", "0"),
            ("1 2", "0"),
            ("1.5", "0"),
            ("-1", "0"),
            ("+1", "0"),
            ("18446744073709551616", "0"),
            ("1", ""),
            ("1", "bad"),
            ("1", "1 kB"),
            ("1", "-1"),
            ("1", "+1"),
            ("1", "18446744073709551616"),
            ("max", ""),
            ("max", "bad"),
            ("max", "max"),
            ("max", "-1"),
            ("max", "18446744073709551616"),
        ] {
            assert!(
                cgroup_remaining_bytes(LABEL, maximum, current).is_err(),
                "{maximum:?} / {current:?}"
            );
        }
    }

    #[test]
    fn host_snapshot_uses_mem_available_and_model_scaled_os_floor() {
        let result = HostFacts::from_meminfo(
            LABEL,
            "MemTotal:       268435456 kB\nMemAvailable:    50331648 kB\n",
            None,
        );
        assert!(
            result.is_ok(),
            "valid memory snapshot must produce an admission budget"
        );
        let budget = result.unwrap();
        assert_eq!(budget.mem_available, 48u64 << 30);
        assert_eq!(budget.os_floor(), 27_487_790_695);
        assert_eq!(budget.cgroup_remaining, None);
        assert!(budget.admit(LABEL, 256 * 47 * 1_603_584u64).is_ok());
    }

    #[test]
    fn host_snapshot_preserves_minimum_floor_and_finite_cgroup() {
        let text = "MemAvailable: 25165824 kB\nMemFree: 0 kB\nMemTotal: 33554432 kB\n";
        let floor = crate::family::mem::os_floor_of(32u64 << 30);
        let budget = HostFacts::from_meminfo(LABEL, text, Some(floor + 1)).unwrap();
        assert_eq!(budget.os_floor(), floor);
        assert_eq!(budget.cgroup_remaining, Some(floor + 1));
        assert!(budget.admit_process_bytes(floor + 1, LABEL).is_ok());
        assert!(budget.admit_process_bytes(floor + 2, LABEL).is_err());
        assert!(
            HostFacts::from_meminfo(LABEL, text, Some(0))
                .unwrap()
                .admit(LABEL, 0)
                .is_err()
        );
        let empty =
            HostFacts::from_meminfo(LABEL, "MemTotal: 1 kB\nMemAvailable: 0 kB\n", None).unwrap();
        assert_eq!(empty.mem_available, 0);
        assert!(empty.admit(LABEL, 0).is_err());
    }

    #[test]
    fn host_snapshot_rejects_malformed_or_inconsistent_fields() {
        for text in [
            "",
            "MemTotal: 1 kB\n",
            "MemAvailable: 1 kB\n",
            "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
            "MemTotal: -1 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 1 MB\nMemAvailable: 0 kB\n",
            "MemTotal: 1 kB\nMemAvailable: bad kB\n",
            "MemTotal: 1 kB\nMemAvailable: 0 MB\n",
            "MemTotal: 1 kB trailing\nMemAvailable: 0 kB\n",
            "MemTotal: 1 kB\nMemTotal: 1 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 1 kB\nMemAvailable: 0 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 18014398509481984 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 1 kB\nMemAvailable: 18014398509481984 kB\n",
        ] {
            assert!(
                HostFacts::from_meminfo(LABEL, text, None).is_err(),
                "{text:?}"
            );
        }
    }

    #[test]
    fn host_budget_rejects_unrepresentable_payload_plus_floor() {
        let budget = HostFacts {
            mem_total: 40 << 30,
            mem_available: u64::MAX,
            cgroup_remaining: None,
            cgroup_room: None,
            provenance: Provenance::Verified,
            process_rss: 0,
            others_promised: 0,
        };
        let floor = budget.os_floor();
        assert!(budget.admit(LABEL, u64::MAX).is_err());
        assert!(budget.admit(LABEL, u64::MAX - floor + 1).is_err());
        assert!(budget.admit(LABEL, u64::MAX - floor).is_ok());
    }

    #[test]
    fn host_budget_accepts_exact_model_demand_only_after_os_floor() {
        let required = 256 * 47 * 1_603_584u64;
        let floor = 8u64 << 30;
        let exact = HostFacts {
            mem_total: 40 << 30,
            mem_available: required + floor,
            cgroup_remaining: Some(required + floor),
            cgroup_room: Some(required + floor),
            provenance: Provenance::Verified,
            process_rss: 0,
            others_promised: 0,
        };
        assert!(
            exact.admit_process_bytes(required, LABEL).is_ok(),
            "exact model demand plus OS floor must admit"
        );
        assert!(
            HostFacts {
                mem_available: exact.mem_available - 1,
                ..exact.clone()
            }
            .admit_process_bytes(required, LABEL)
            .is_err()
        );
        assert!(
            HostFacts {
                cgroup_remaining: Some(required),
                ..exact.clone()
            }
            .admit_process_bytes(required, LABEL)
            .is_ok(),
            "a cgroup that holds the payload is not asked to hold the OS floor as well"
        );
        assert!(
            HostFacts {
                cgroup_remaining: Some(required - 1),
                ..exact.clone()
            }
            .admit_process_bytes(required, LABEL)
            .is_err()
        );
        assert!(
            HostFacts {
                cgroup_remaining: None,
                ..exact.clone()
            }
            .admit_process_bytes(required, LABEL)
            .is_ok(),
            "an unlimited cgroup still obeys host availability and the OS floor"
        );
    }

    #[test]
    fn composed_host_probe_uses_verified_tree_and_fails_closed() {
        let (_root, directory, group, mounts) = discovery_fixture();
        let proc = tempfile::tempdir().unwrap();
        let proc_dir = proc.path().canonicalize().unwrap();
        std::fs::create_dir(proc_dir.join("self")).unwrap();
        std::fs::write(
            proc_dir.join("meminfo"),
            "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n",
        )
        .unwrap();
        std::fs::write(proc_dir.join("self/cgroup"), "0::/work\n").unwrap();
        std::fs::write(proc_dir.join("self/mountinfo"), mounts).unwrap();
        std::fs::write(directory.join("cgroup.subtree_control"), "memory\n").unwrap();
        std::fs::write(group.join("memory.max"), "17179869184\n").unwrap();
        std::fs::write(group.join("memory.current"), "1073741824\n").unwrap();
        let budget = HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(budget.cgroup_remaining, Some(15u64 << 30));
        assert!(budget.admit_process_bytes(15u64 << 30, LABEL).is_ok());
        assert!(
            budget
                .admit_process_bytes((15u64 << 30) + 1, LABEL)
                .is_err()
        );
        assert!(budget.admit(LABEL, 13u64 << 30).is_ok());
        assert!(budget.admit(LABEL, (13u64 << 30) + 1).is_err());
        std::fs::remove_file(group.join("memory.current")).unwrap();
        assert!(HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).is_err());
        // The one read does not fail closed: the same unverifiable tree reads as the bare
        // figures with their provenance, so every caller of one machine gets one budget.
        let bare = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(bare.host_memory(), (32u64 << 30, 24u64 << 30));
        assert!(matches!(bare.provenance(), Provenance::Bare(_)));
    }

    /// Every cgroup layout the verifier refuses reads as the bare figures through `read_in`,
    /// where the old strict probe refused the start (Flash-Next, Flint) while the lenient one
    /// carried on (check, Bolt, Nemotron, Qwen3.6): one rule for all of them.
    #[test]
    fn a_tree_the_verifier_refuses_reads_as_the_bare_figures_never_as_a_refusal() {
        // A namespace root without the memory controller is refused by the verifier.
        let (_root, _proc, directory, proc_dir) = namespace_root("max\n", "cpu\n");
        assert!(HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).is_err());
        let read = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert!(matches!(read.provenance(), Provenance::Bare(_)), "{read:?}");
        // The same root with the controller is verified, and its own limit applies.
        let (_root, _proc, directory, proc_dir) = namespace_root("8589934592\n", "memory\n");
        let read = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(read.provenance(), &Provenance::Verified);
        assert_eq!(read.budget(), 6u64 << 30);
        // A membership file that maps the process nowhere.
        let (_root, _proc, directory, proc_dir) = namespace_root("max\n", "memory\n");
        std::fs::write(proc_dir.join("self/cgroup"), "1:net_cls:/\n").unwrap();
        assert!(HostFacts::verified_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).is_err());
        let read = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(read.budget(), 24u64 << 30, "the bare MemAvailable figure");
        assert!(matches!(read.provenance(), Provenance::Bare(_)));
        // An unreadable /proc/meminfo is the only refusal left.
        std::fs::remove_file(proc_dir.join("meminfo")).unwrap();
        assert!(HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).is_err());
    }

    /// A payload inside a binding cgroup keeps the shared margin back: the Flint expert cache
    /// charges only its payload, and under `MemoryMax=12G` a payload that fills the cgroup would be
    /// killed by the heap and CUDA context the process still grows. The resident set is already in
    /// `memory.current`, so it is not charged again.
    #[test]
    fn a_payload_under_a_twelve_gib_cap_keeps_the_margin_back() {
        const FLINT: &str = "Flint expert cache";
        // 62 GiB host, 50 GiB available, a 12 GiB cgroup with 1.5 GiB of it already resident.
        let meminfo = "MemTotal: 65011712 kB\nMemAvailable: 52428800 kB\n";
        let mut host =
            HostFacts::from_meminfo(FLINT, meminfo, Some(12 * (1 << 30) - (3 << 29))).unwrap();
        host.process_rss = 3 << 29;
        // 10.5 GiB remain in the cgroup; the 2 GiB margin leaves 8.5 GiB for the payload.
        assert_eq!(host.payload_spare(), (17 << 29));
        assert!(host.admit(FLINT, 17 << 29).is_ok());
        let refusal = host.admit(FLINT, 9 << 30).unwrap_err().describe();
        assert!(refusal.contains("Flint expert cache needs"), "{refusal}");
        // The same host without a cap charges the floor, as before.
        let uncapped = HostFacts::from_meminfo(FLINT, meminfo, None).unwrap();
        assert_eq!(uncapped.payload_spare(), (50u64 << 30) - 8 * (1 << 30));
    }

    /// The glue from a cgroup tree to the store budget: `read_in` over a fake tree carrying a large
    /// `inactive_file` gives `max - (current - inactive_file)` less the margin, the file cache a
    /// model read left behind does not shrink it, the resident set is counted once (inside
    /// `memory.current`), and the save admission admits exactly that figure.
    #[test]
    fn the_cgroup_room_counts_the_reclaimable_file_cache_as_free() {
        // The admission credits the process's own materialized bytes back while a load window is
        // open, and the ledger's tests open one: this test reads no ledger, so it waits for them.
        let _serialized = crate::family::mem::host_ledger::TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        const GIB: u64 = 1 << 30;
        let room_with = |inactive: Option<u64>| {
            let (_root, _proc, directory, proc_dir) = namespace_root("12884901888\n", "memory\n");
            std::fs::write(directory.join("memory.current"), "10737418240\n").unwrap();
            if let Some(inactive) = inactive {
                std::fs::write(
                    directory.join("memory.stat"),
                    format!("anon 1\ninactive_file {inactive}\nactive_file 7\n"),
                )
                .unwrap();
            }
            let facts = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
            assert_eq!(
                facts.budget(),
                2 * GIB,
                "the plan figure still reads max - current"
            );
            facts
        };
        // 12 GiB limit, 10 GiB current: with no cache figure the room is 2 GiB less the margin.
        let bare = room_with(None);
        assert_eq!(bare.cgroup_payload_room(), Some(0));
        // 8 GiB of that current is reclaimable cache: 10 GiB of room less the 2 GiB margin.
        let cached = room_with(Some(8 * GIB));
        assert_eq!(cached.cgroup_payload_room(), Some(8 * GIB));
        // The planner carries the payload headroom whole even when it exceeds the budget.
        let memory = crate::family::mem::HostMemory::of(&cached);
        assert_eq!(memory.available, 2 * GIB);
        assert_eq!(memory.payload_spare(), 8 * GIB);
        // More cache never shrinks the budget.
        let more = room_with(Some(9 * GIB));
        assert!(more.cgroup_payload_room() >= cached.cgroup_payload_room());
        // The resident set is not charged beside memory.current.
        let mut resident = room_with(Some(8 * GIB));
        resident.process_rss = 3 * GIB;
        assert_eq!(resident.cgroup_payload_room(), Some(8 * GIB));
        // The save admission is the same rule: the room, no more.
        assert!(cached.admit_payload(8 * GIB, "a stored entry").is_ok());
        assert!(cached.admit_payload(8 * GIB + 1, "a stored entry").is_err());
        // The store's budget under that tree is the room, not the host's figure.
        assert_eq!(
            crate::family::mem::host_store_budget_of(32 * GIB, GIB, cached.cgroup_payload_room()),
            8 * GIB
        );
    }

    /// The resident set comes from `<proc>/self/status`, and a missing file reads as zero.
    #[test]
    fn the_process_overhead_reads_the_resident_set() {
        let (_root, _proc, directory, proc_dir) = namespace_root("max\n", "memory\n");
        std::fs::write(
            proc_dir.join("self/status"),
            "Name:\tx\nVmRSS:\t  2097152 kB\n",
        )
        .unwrap();
        let read = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(read.process_rss, 2 << 30);
        std::fs::remove_file(proc_dir.join("self/status")).unwrap();
        let read = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &directory, 42).unwrap();
        assert_eq!(read.process_rss, 0);
    }

    #[test]
    fn a_unified_memory_machine_spends_the_unified_budget_and_keeps_the_unified_floor() {
        const GIB: u64 = 1 << 30;
        // The Mac rule is the one in `unified`: a sixth of the memory, at least 4 GiB, is the
        // floor. A 16 GiB Mac keeps 4 GiB and spends 12; a 64 GiB Mac keeps its sixth.
        for physical in [8 * GIB, 16 * GIB, 36 * GIB, 64 * GIB, 192 * GIB] {
            let host = HostFacts::from_unified(physical);
            assert_eq!(host.provenance(), &Provenance::Unified);
            assert_eq!(host.total(), physical);
            assert_eq!(host.spare(), crate::family::mem::host_budget(physical));
            assert_eq!(host.os_floor() + host.spare(), physical);
            assert_eq!(host.kept_back(), host.os_floor());
        }
        let sixteen = HostFacts::from_unified(16 * GIB);
        assert_eq!(sixteen.os_floor(), 4 * GIB);
        // There is no cgroup: the payload admission spends the whole spare, less nothing.
        assert!(sixteen.admit(LABEL, 12 * GIB).is_ok());
        assert!(sixteen.admit(LABEL, 12 * GIB + 1).is_err());
        assert!(sixteen.provenance_note().contains("unified memory"));
    }

    // --- The ledger across processes ---------------------------------------------

    const LEDGER_CHILD: &str =
        "family::mem::host::tests::ledger_child_waits_at_the_barrier_then_admits";

    /// The child of the tests below: the parent spawns this test binary with `--ignored
    /// --exact` on this name and `FIFI_LEDGER_CHILD=<role>`. The child opens its load window,
    /// reports `LEDGER:ready`, blocks on stdin until the parent releases it, then reads
    /// controlled host facts (as a plan reads them at its admission) and admits
    /// `FIFI_LEDGER_CHILD_NEED` bytes: `LEDGER:admitted` or `LEDGER:refused`. The role `hold`
    /// stays inside the window afterwards. The window closes as `start_one` closes it, on the
    /// success and the failure path alike.
    #[test]
    #[ignore = "the child role of the cross-process ledger tests; the parent spawns it"]
    fn ledger_child_waits_at_the_barrier_then_admits() {
        let Ok(role) = std::env::var("FIFI_LEDGER_CHILD") else {
            return;
        };
        let need: u64 = std::env::var("FIFI_LEDGER_CHILD_NEED")
            .expect("the parent sets the need")
            .parse()
            .expect("a figure");
        // A 32 GiB host with room for one plan and a half: one admission passes, a second one
        // against the first's promise does not.
        let total = 32u64 << 30;
        let mem_available = crate::family::mem::os_floor_of(total) + need + need / 2;
        let (_root, _proc, cgroup, _) = namespace_root("max\n", "memory\n");
        let proc = tempfile::tempdir().unwrap();
        let proc_dir = proc.path().canonicalize().unwrap();
        std::fs::create_dir(proc_dir.join("self")).unwrap();
        std::fs::write(
            proc_dir.join("meminfo"),
            format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                total / 1024,
                mem_available / 1024
            ),
        )
        .unwrap();
        std::fs::write(proc_dir.join("self/cgroup"), "0::/\n").unwrap();
        std::fs::write(
            proc_dir.join("self/mountinfo"),
            format!("36 29 0:33 / {} rw - cgroup2 cgroup rw\n", cgroup.display()),
        )
        .unwrap();

        let _load_window = crate::family::mem::HostLedger::begin_load();
        let mut stdin = std::io::stdin().lock();
        println!("LEDGER:ready");
        let mut release = [0u8];
        std::io::Read::read_exact(&mut stdin, &mut release).expect("the parent's release");
        let facts = HostFacts::read_in(LABEL, ROOT_LABEL, &proc_dir, &cgroup, std::process::id())
            .expect("controlled facts");
        let admitted = facts.admit_payload(need, "the child plan").is_ok();
        println!("LEDGER:{}", if admitted { "admitted" } else { "refused" });
        if role == "hold" {
            let mut line = String::new();
            let _ = std::io::BufRead::read_line(&mut stdin, &mut line);
        }
        drop(_load_window);
    }

    /// One spawned child at the barrier: its stdin is the release, its stdout carries the
    /// `LEDGER:` lines.
    struct BarrierChild {
        child: std::process::Child,
        pid: u32,
        stdout: std::io::BufReader<std::process::ChildStdout>,
    }

    impl BarrierChild {
        fn spawn(runtime: &std::path::Path, ledger: &str, role: &str, need: u64) -> Self {
            let mut child =
                std::process::Command::new(std::env::current_exe().expect("test binary"))
                    .args([
                        "--ignored",
                        "--exact",
                        LEDGER_CHILD,
                        "--test-threads",
                        "1",
                        "--nocapture",
                    ])
                    .env("FIFI_LEDGER_CHILD", role)
                    .env("FIFI_LEDGER_CHILD_NEED", need.to_string())
                    .env(crate::family::mem::host_ledger::HOST_LEDGER_VAR, ledger)
                    .env("XDG_RUNTIME_DIR", runtime)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::inherit())
                    .spawn()
                    .expect("spawn the ledger child");
            let pid = child.id();
            let stdout = std::io::BufReader::new(child.stdout.take().expect("piped stdout"));
            Self { child, pid, stdout }
        }

        /// The next `LEDGER:` line: `ready`, `admitted` or `refused`.
        fn line(&mut self) -> String {
            use std::io::BufRead;
            loop {
                let mut line = String::new();
                let read = self
                    .stdout
                    .read_line(&mut line)
                    .expect("the child's stdout");
                assert!(read > 0, "child {} closed its stdout first", self.pid);
                if let Some((_, word)) = line.split_once("LEDGER:") {
                    return word.trim().to_string();
                }
            }
        }

        fn release(&mut self) {
            use std::io::Write;
            self.child
                .stdin
                .as_mut()
                .expect("piped stdin")
                .write_all(b"g")
                .expect("the release");
        }

        /// Ends the `hold` role's window after the outcome was read.
        fn end_hold(&mut self) {
            use std::io::Write;
            self.child
                .stdin
                .as_mut()
                .expect("piped stdin")
                .write_all(b"\n")
                .expect("the end of the hold");
        }

        fn finish(&mut self) {
            let status = self.child.wait().expect("the child exits");
            assert!(
                status.success(),
                "ledger child {} exited {status}",
                self.pid
            );
        }
    }

    /// The promise files (the entries named by a pid) left under the runtime directory.
    fn promise_files(runtime: &std::path::Path) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(runtime.join("enginesrv-host-ledger")) else {
            return Vec::new();
        };
        entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.parse::<u32>().is_ok())
            .collect()
    }

    /// `count` children at one barrier: every one reports `ready` (its window open) before any
    /// is released, and all are released back to back. Each keeps its window open, as a load
    /// does, until the parent has read every outcome. Their outcomes, in spawn order, and the
    /// runtime directory they shared.
    fn simultaneous_admissions(
        count: usize,
        ledger: &str,
        need: u64,
    ) -> (Vec<String>, tempfile::TempDir) {
        let runtime = tempfile::tempdir().unwrap();
        let mut children: Vec<BarrierChild> = (0..count)
            .map(|_| BarrierChild::spawn(runtime.path(), ledger, "hold", need))
            .collect();
        for child in &mut children {
            assert_eq!(child.line(), "ready");
        }
        for child in &mut children {
            child.release();
        }
        let outcomes = children.iter_mut().map(BarrierChild::line).collect();
        for child in &mut children {
            child.end_hold();
            child.finish();
        }
        (outcomes, runtime)
    }

    /// Inspect, decision and publication of a host admission are one step across the fifisrv
    /// processes of the host: two processes that admit against room for one, released at one
    /// barrier, pass exactly one of them in every round. The children close their windows as
    /// `start_one` does, so no promise file survives a round.
    #[test]
    fn simultaneous_admissions_across_processes_admit_exactly_one() {
        const NEED: u64 = 4 << 30;
        const ROUNDS: usize = 150;
        let mut wrong = Vec::new();
        for round in 0..ROUNDS {
            let (outcomes, runtime) = simultaneous_admissions(2, "1", NEED);
            let admitted = outcomes.iter().filter(|o| *o == "admitted").count();
            if admitted != 1 {
                wrong.push((round, outcomes.clone()));
            }
            assert!(
                promise_files(runtime.path()).is_empty(),
                "round {round}: promise files survived the children: {:?}",
                promise_files(runtime.path())
            );
        }
        assert!(
            wrong.is_empty(),
            "{} of {ROUNDS} rounds did not admit exactly one process: {wrong:?}",
            wrong.len()
        );
    }

    /// The control: with the ledger off, the same barrier admits both processes in every round,
    /// so the test above fails on a race and not on a harness that cannot let two through.
    #[test]
    fn with_the_ledger_off_simultaneous_admissions_admit_both() {
        const NEED: u64 = 4 << 30;
        for round in 0..20 {
            let (outcomes, runtime) = simultaneous_admissions(2, "0", NEED);
            assert_eq!(outcomes, ["admitted", "admitted"], "round {round}");
            assert!(promise_files(runtime.path()).is_empty(), "round {round}");
        }
    }

    /// A process killed inside its window cannot withdraw its promise: the file stays, the next
    /// process's inspection ignores it (the pid is dead), removes it, and admits on the room that
    /// is really free.
    #[test]
    fn a_killed_process_leaves_a_stale_promise_the_next_reader_removes() {
        const NEED: u64 = 4 << 30;
        let runtime = tempfile::tempdir().unwrap();
        let mut killed = BarrierChild::spawn(runtime.path(), "1", "hold", NEED);
        assert_eq!(killed.line(), "ready");
        killed.release();
        assert_eq!(killed.line(), "admitted");
        let stale = runtime
            .path()
            .join("enginesrv-host-ledger")
            .join(killed.pid.to_string());
        assert!(stale.exists(), "the child promised inside its window");
        killed.child.kill().expect("SIGKILL");
        killed.child.wait().expect("reaped");
        assert!(stale.exists(), "a killed process leaves its promise file");
        let mut next = BarrierChild::spawn(runtime.path(), "1", "admit", NEED);
        assert_eq!(next.line(), "ready");
        next.release();
        assert_eq!(
            next.line(),
            "admitted",
            "a dead pid's promise is not charged"
        );
        next.finish();
        assert!(!stale.exists(), "the next reader removed the stale promise");
        assert!(promise_files(runtime.path()).is_empty());
    }

    #[test]
    fn admit_and_resize_exact_buf_enforces_transient_peak_actual_capacity_and_rollback() {
        let mut buf: Vec<u8> = vec![0xA5u8; 1_000_000];
        let orig_cap = buf.capacity();
        assert_eq!(orig_cap, 1_000_000);

        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";

        // 1. Transient-peak refusal: headroom covers `N - C` (100_000 B) and even 512 KiB, but is
        // below the transient reallocation peak `N` (1_100_000 B). Must fail closed without
        // mutating `buf`.
        let net_only = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 512 * 1024),
        )
        .expect("net-only facts");
        assert!(net_only.payload_spare() >= 100_000 && net_only.payload_spare() < 1_100_000);
        let err = net_only
            .admit_and_resize_exact_buf(&mut buf, 1_100_000, "test exact staging")
            .expect_err("headroom below transient peak N must fail closed");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        assert_eq!(buf.len(), 1_000_000);
        assert_eq!(buf.capacity(), orig_cap);
        assert_eq!(buf[0], 0xA5);

        // 2. Allocator over-allocation refusal: headroom covers `N` (1_100_000 B), but an
        // allocator returning `N + 512 KiB` exceeds headroom and must fail closed without
        // replacing `buf`.
        let peak_only = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 1_200_000),
        )
        .expect("peak-only facts");
        assert!(peak_only.payload_spare() >= 1_100_000 && peak_only.payload_spare() < 1_500_000);
        let over_err = peak_only
            .admit_and_resize_exact_buf_with_alloc(&mut buf, 1_100_000, "test over-alloc", |req| {
                Ok(Vec::with_capacity(req + 512 * 1024))
            })
            .expect_err("unadmitted allocator over-allocation must fail closed");
        assert!(matches!(over_err, EngError::MemoryPlan(_)));
        assert_eq!(buf.len(), 1_000_000);
        assert_eq!(buf.capacity(), orig_cap);

        // 3. Forced allocation failure + rollback: failed reservation leaves `buf` intact and
        // withdraws transient commitments so a subsequent permitted growth succeeds.
        let alloc_err = peak_only
            .admit_and_resize_exact_buf_with_alloc(
                &mut buf,
                1_100_000,
                "test alloc failure",
                |_req| Err(EngError::MemoryPlan("injected OOM".into())),
            )
            .expect_err("injected allocation failure must propagate");
        assert!(matches!(alloc_err, EngError::MemoryPlan(_)));
        assert_eq!(buf.len(), 1_000_000);
        assert_eq!(buf.capacity(), orig_cap);

        // 4. Permitted transient-peak growth succeeds, preserves prefix bytes, verifies actual
        // capacity <= admitted headroom, and avoids amortized doubling.
        let grew = peak_only
            .admit_and_resize_exact_buf(&mut buf, 1_100_000, "test exact staging")
            .expect("growth within transient-peak headroom must succeed");
        assert!(grew);
        assert_eq!(buf.len(), 1_100_000);
        assert!(buf.capacity() >= 1_100_000);
        assert!((buf.capacity() as u64) <= peak_only.payload_spare());
        assert_eq!(buf[0], 0xA5);
        assert_eq!(buf[999_999], 0xA5);
        assert_eq!(buf[1_000_000], 0);

        // 5. Subsequent non-growing request within capacity returns Ok(false).
        let grew_again = net_only
            .admit_and_resize_exact_buf(&mut buf, 1_100_000, "test exact staging")
            .expect("already-sized buffer needs zero growth admission");
        assert!(!grew_again);
    }

    #[test]
    fn admit_and_resize_exact_buf_with_host_ledger_excludes_own_stage_and_fails_closed_on_publish_error()
     {
        use super::super::host_ledger::HostLedger;

        let dir = tempfile::tempdir().expect("tempdir");
        let ledger_dir = dir.path().join("ledger");
        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";

        let stage_files = |root: &std::path::Path| -> Vec<String> {
            let Ok(entries) = std::fs::read_dir(root) else {
                return Vec::new();
            };
            entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| name.contains(".stage.") || name.ends_with(".tmp"))
                .collect()
        };

        HostLedger::with_test_ledger(&ledger_dir, || {
            assert!(HostLedger::is_active());

            // Spare is 1_200_000 B: covers transient peak 1_100_000 B ONCE, NOT twice (2_200_000 B).
            let single_peak_facts = HostFacts::from_meminfo(
                "test",
                meminfo,
                Some(crate::family::mem::HOST_MARGIN_BYTES + 1_200_000),
            )
            .expect("single-peak facts");
            assert!(single_peak_facts.payload_spare() >= 1_100_000);
            assert!(single_peak_facts.payload_spare() < 2_200_000);

            // (a) + (d): With HostLedger enabled, growth succeeds when spare covers peak ONCE
            // (own stage is excluded from own re-check while remaining visible to other processes),
            // and success withdraws the stage entry cleanly.
            let mut buf: Vec<u8> = vec![0x5Au8; 1_000_000];
            let orig_cap = buf.capacity();
            let mut saw_live_stage_during_alloc = false;
            let grew = single_peak_facts
                .admit_and_resize_exact_buf_with_hooks(
                    &mut buf,
                    1_100_000,
                    "ledger-single-peak",
                    |req| {
                        // While the transition is live, another reader sees our staged peak bytes.
                        let visible_to_other = HostLedger::try_others_promised_bytes()
                            .expect("other reader inspects ledger");
                        assert_eq!(visible_to_other, req as u64);
                        assert_eq!(stage_files(&ledger_dir).len(), 1);
                        saw_live_stage_during_alloc = true;
                        let mut v = Vec::new();
                        v.try_reserve_exact(req + 50_000).expect("reserve");
                        Ok(v)
                    },
                    |_| Ok(()),
                )
                .expect("growth must succeed when spare covers peak once (and rounding fits)");
            assert!(grew);
            assert!(saw_live_stage_during_alloc);
            assert_eq!(buf.len(), 1_100_000);
            assert!(buf.capacity() >= 1_150_000 && buf.capacity() as u64 <= 1_200_000);
            assert_eq!(buf[0], 0x5A);
            assert_eq!(buf[999_999], 0x5A);
            assert_eq!(buf[1_000_000], 0);
            assert!(
                stage_files(&ledger_dir).is_empty(),
                "success must withdraw stage file exactly once"
            );
            assert_eq!(
                HostLedger::try_others_promised_bytes().expect("clean ledger"),
                0
            );

            // (b): A concurrent other-process promise IS still charged and refuses growth when
            // `spare - other_promise < peak`.
            let other_pid = std::os::unix::process::parent_id();
            assert_ne!(other_pid, std::process::id());
            let other_file = ledger_dir.join(other_pid.to_string());
            std::fs::write(&other_file, "200000 other-engine\n").expect("write other promise");
            let mut buf_b: Vec<u8> = vec![0x33u8; orig_cap];
            let mut hook_called = false;
            let err_b = single_peak_facts
                .admit_and_resize_exact_buf_with_hooks(
                    &mut buf_b,
                    1_100_000,
                    "ledger-other-promise",
                    |req| {
                        let mut v = Vec::new();
                        v.try_reserve_exact(req).expect("reserve");
                        Ok(v)
                    },
                    |_| {
                        hook_called = true;
                        Ok(())
                    },
                )
                .expect_err("other live process promise must reduce spare below peak");
            assert!(matches!(err_b, EngError::MemoryPlan(_)), "got {err_b:?}");
            assert!(!hook_called);
            assert_eq!(buf_b.capacity(), orig_cap);
            assert!(stage_files(&ledger_dir).is_empty());
            std::fs::remove_file(&other_file).expect("cleanup other promise");

            // (c.1): Forced stage publication failure on enter fails closed and leaves buffer,
            // hooks, and ledger completely unchanged.
            let mut buf_c: Vec<u8> = vec![0x77u8; orig_cap];
            let mut alloc_called = false;
            let mut cap_hook_called = false;
            let err_c = HostLedger::with_test_stage_publish_failure(|| {
                single_peak_facts.admit_and_resize_exact_buf_with_hooks(
                    &mut buf_c,
                    1_100_000,
                    "ledger-publish-fail",
                    |req| {
                        alloc_called = true;
                        let mut v = Vec::new();
                        v.try_reserve_exact(req).expect("reserve");
                        Ok(v)
                    },
                    |_| {
                        cap_hook_called = true;
                        Ok(())
                    },
                )
            })
            .expect_err("stage publication failure must fail closed");
            assert!(matches!(err_c, EngError::MemoryPlan(_)), "got {err_c:?}");
            assert!(!alloc_called);
            assert!(!cap_hook_called);
            assert_eq!(buf_c.len(), orig_cap);
            assert_eq!(buf_c.capacity(), orig_cap);
            assert_eq!(buf_c[0], 0x77);
            assert!(stage_files(&ledger_dir).is_empty());

            // (c.2): Forced stage update failure on allocator rounding fails closed, drops
            // replacement, leaves `buf_c2` and hooks untouched, and withdraws the initial stage
            // entry cleanly.
            let mut buf_c2: Vec<u8> = vec![0x88u8; orig_cap];
            let mut cap_hook_called_c2 = false;
            let err_c2 = single_peak_facts
                .admit_and_resize_exact_buf_with_hooks(
                    &mut buf_c2,
                    1_100_000,
                    "ledger-update-fail",
                    |req| {
                        // Initial `enter` succeeded and published a live stage file; now inject
                        // failure before returning an over-allocated Vec so `stage.update` fails.
                        assert_eq!(stage_files(&ledger_dir).len(), 1);
                        HostLedger::set_test_stage_publish_failure(true);
                        let mut v = Vec::new();
                        v.try_reserve_exact(req + 40_000).expect("reserve");
                        Ok(v)
                    },
                    |_| {
                        cap_hook_called_c2 = true;
                        Ok(())
                    },
                )
                .expect_err("stage update failure on allocator rounding must fail closed");
            HostLedger::set_test_stage_publish_failure(false);
            assert!(matches!(err_c2, EngError::MemoryPlan(_)), "got {err_c2:?}");
            assert!(!cap_hook_called_c2);
            assert_eq!(buf_c2.capacity(), orig_cap);
            assert_eq!(buf_c2[0], 0x88);
            assert!(
                stage_files(&ledger_dir).is_empty(),
                "rollback after stage.update failure must withdraw the initial stage entry"
            );
        });
    }

    #[test]
    fn host_facts_read_matches_live_platform_topology() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceLedger};

        let facts = HostFacts::read("host_facts_test", "host_facts_test").expect("live host facts");
        assert!(facts.budget() > 0, "expected positive live host budget");

        let ledger = ResourceLedger::host_arc();
        let domain = ledger.canonical_host_domain();
        let headroom = ledger.domain_headroom(domain);

        #[cfg(target_os = "macos")]
        {
            assert!(
                matches!(facts.provenance(), Provenance::Unified),
                "expected unified provenance on macOS, got {:?}",
                facts.provenance()
            );
            assert_eq!(domain, PhysicalMemoryDomain::UnifiedMemory);
        }
        #[cfg(target_os = "linux")]
        assert!(
            matches!(
                domain,
                PhysicalMemoryDomain::HostRam | PhysicalMemoryDomain::UnifiedMemory
            ),
            "unexpected Linux host domain {domain:?}"
        );
        assert!(
            headroom > 0,
            "expected positive headroom on {domain:?}, got 0"
        );
    }
}
