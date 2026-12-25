//! One token's command structure on Metal: a frame.
//!
//! A [`Frame`] encodes each dispatch into one open command buffer and commits that buffer
//! after `DISPATCHES_PER_BUFFER` dispatches. The frame keeps one committed command buffer ahead of
//! the GPU. The frame waits once, in [`Frame::drain`]. The walk of a token encodes its device calls
//! into a frame and drains it at the end.
//!
//! Host access. The host may touch a buffer only while no command buffer that binds it is in
//! flight. A launch waits, so it keeps the rule. A frame does not wait, so the context keeps the
//! buffers each committed command buffer binds. For that reason, a host read or write waits for
//! them first. The dense matvec's non-finite flag is such host-side scratch. A frame keeps one
//! flag, clears it before its first matvec and reads it in its drain. One frame of a context
//! carries the flag at a time.
//!
//! A frame encodes a fill with zero bytes ([`Frame::zero`]) into the same command buffer, between
//! the dispatches around it. The reset of a state's buffers goes at the beginning of a frame,
//! and neither waits nor copies through the host.

use std::{
    cell::{RefCell, RefMut},
    collections::{BTreeMap, HashSet},
    ffi::c_void,
    rc::Rc,
    sync::{Mutex, OnceLock},
};

use crate::EngError;

use super::context::{DeviceRange, Grid, Shared, launch_failure};
use super::guard::DispatchGuard;
use super::native::{self, Binding, RawCommand, RawKernel};
use super::{TERMINAL, ensure_usable};

/// The dispatches one command buffer of a frame holds before it is committed.
pub(super) const DISPATCHES_PER_BUFFER: usize = 64;

/// The command buffers in flight at most: the one the GPU runs and one ahead of it.
pub(super) const BUFFERS_IN_FLIGHT: usize = 2;

#[derive(Default)]
struct ProfileAcc {
    by_kernel: BTreeMap<String, (u64, u64)>,
    by_shape: BTreeMap<String, (u64, u64)>,
}

fn profile_store() -> &'static Mutex<ProfileAcc> {
    static STORE: OnceLock<Mutex<ProfileAcc>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(ProfileAcc::default()))
}

/// Opt-in per-dispatch Metal GPU profiler (`FIFI_METAL_PROFILE=1`). Default off.
pub(crate) fn metal_profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_METAL_PROFILE").as_deref() == Ok("1"))
}

pub(crate) fn metal_profile_reset() {
    if let Ok(mut acc) = profile_store().lock() {
        acc.by_kernel.clear();
        acc.by_shape.clear();
    }
}

pub(crate) fn metal_profile_dump(tag: &str, denom: usize) {
    let denom = denom.max(1) as f64;
    let Ok(acc) = profile_store().lock() else {
        return;
    };
    let total_ns: u64 = acc.by_kernel.values().map(|&(_, ns)| ns).sum();
    let total_calls: u64 = acc.by_kernel.values().map(|&(c, _)| c).sum();
    println!(
        "METAL_PROFILE tag={tag} denom={denom} total_calls={total_calls} calls_per_step={:.1} total_gpu_ms_per_step={:.3}",
        total_calls as f64 / denom,
        (total_ns as f64 / denom) / 1e6
    );
    let mut kernels: Vec<_> = acc.by_kernel.iter().collect();
    kernels.sort_by_key(|a| std::cmp::Reverse(a.1.1));
    for (name, &(calls, ns)) in kernels {
        let ms = (ns as f64 / denom) / 1e6;
        let pct = if total_ns > 0 {
            100.0 * ns as f64 / total_ns as f64
        } else {
            0.0
        };
        let avg_us = if calls > 0 {
            (ns as f64 / calls as f64) / 1e3
        } else {
            0.0
        };
        println!(
            "  KERNEL {name:38} calls/step={:6.1} ms/step={:7.3} pct={:5.1}% avg_us={:7.1}",
            calls as f64 / denom,
            ms,
            pct,
            avg_us
        );
    }
    let mut shapes: Vec<_> = acc.by_shape.iter().collect();
    shapes.sort_by_key(|a| std::cmp::Reverse(a.1.1));
    println!("  --- Top 20 shapes ---");
    for (name, &(calls, ns)) in shapes.into_iter().take(20) {
        let ms = (ns as f64 / denom) / 1e6;
        let pct = if total_ns > 0 {
            100.0 * ns as f64 / total_ns as f64
        } else {
            0.0
        };
        let avg_us = if calls > 0 {
            (ns as f64 / calls as f64) / 1e3
        } else {
            0.0
        };
        println!(
            "  SHAPE  {name:58} calls/step={:6.1} ms/step={:7.3} pct={:5.1}% avg_us={:7.1}",
            calls as f64 / denom,
            ms,
            pct,
            avg_us
        );
    }
}

fn metal_profile_record(name: &str, grid: Grid, tg: Grid, repeats: usize, gpu_ns: u64) {
    if let Ok(mut acc) = profile_store().lock() {
        let e = acc.by_kernel.entry(name.to_owned()).or_insert((0, 0));
        e.0 += repeats as u64;
        e.1 += gpu_ns;
        let key = format!(
            "{name} g=[{},{},{}] tg=[{},{},{}]",
            grid[0], grid[1], grid[2], tg[0], tg[1], tg[2]
        );
        let s = acc.by_shape.entry(key).or_insert((0, 0));
        s.0 += repeats as u64;
        s.1 += gpu_ns;
    }
}

/// The command buffer being filled, with the buffers bound so far, each once.
struct Open {
    command: RawCommand,
    dispatches: usize,
    bound: HashSet<*mut c_void>,
}

pub(crate) struct Frame {
    shared: Rc<Shared>,
    /// The dispatches one command buffer holds before its commit.
    per_buffer: usize,
    open: Option<Open>,
    id: u64,
    /// Whether a dispatch of this frame bound the non-finite weight flag since its last drain.
    flagged: bool,
}

/// Interior-mutable handle to one [`Frame`], matching the shared-reference stream contract of
/// `family::step::rows::StepIo`.
pub(crate) struct MetalFrame(RefCell<Frame>);

impl MetalFrame {
    pub(crate) fn new(frame: Frame) -> Self {
        Self(RefCell::new(frame))
    }

    pub(crate) fn borrow_mut(&self) -> RefMut<'_, Frame> {
        self.0.borrow_mut()
    }

    pub(crate) fn drain(&self) -> Result<u64, EngError> {
        self.0.borrow_mut().drain()
    }

    #[cfg_attr(
        not(feature = "native-ane"),
        allow(dead_code, reason = "used by Metal+ANE co-execution")
    )]
    pub(crate) fn commit_async(&self) -> Result<(), EngError> {
        self.0.borrow_mut().commit_async()
    }
}

impl Frame {
    pub(super) fn new(shared: Rc<Shared>, per_buffer: usize) -> Self {
        debug_assert!(
            per_buffer >= 1,
            "a command buffer holds at least one dispatch"
        );
        let id = shared.next_frame_id();
        Self {
            shared,
            per_buffer,
            open: None,
            id,
            flagged: false,
        }
    }

    /// Encodes `repeats` dispatches of `kernel` back to back into the open command
    /// buffer, and commits that buffer after the dispatch that fills it. `bytes` are the
    /// kernel's parameters, bound after `bindings`. A kernel with threadgroup memory goes
    /// through [`Self::encode_with_threadgroup`].
    pub(super) fn encode(
        &mut self,
        kernel: &RawKernel,
        bindings: &[Binding],
        bytes: &[u8],
        grid: Grid,
        per_threadgroup: Grid,
        repeats: usize,
    ) -> Result<(), EngError> {
        self.encode_with_threadgroup(kernel, bindings, bytes, grid, per_threadgroup, repeats, 0)
    }

    /// [`Self::encode`] with `threadgroup_bytes` of threadgroup memory at index 0 for every
    /// dispatch. Metal gives a kernel none for an unset length: a dispatch without it runs
    /// and reads zeros. The bridge refuses a length above the device's maximum.
    #[expect(
        clippy::too_many_arguments,
        reason = "a dispatch's parameters and its threadgroup memory"
    )]
    pub(super) fn encode_with_threadgroup(
        &mut self,
        kernel: &RawKernel,
        bindings: &[Binding],
        bytes: &[u8],
        grid: Grid,
        per_threadgroup: Grid,
        repeats: usize,
        threadgroup_bytes: usize,
    ) -> Result<(), EngError> {
        if metal_profile_enabled() {
            if let Some(open) = self.open.take() {
                self.shared.commit_ahead(open.command, open.bound)?;
            }
            self.shared.wait_all()?;
            let _ = self.shared.take_settled();
            ensure_usable(&TERMINAL)?;
            let _guard = DispatchGuard::enter(&TERMINAL);
            let cmd = native::command_new(self.shared.runtime()).map_err(launch_failure)?;
            native::dispatch(
                &cmd,
                kernel,
                bindings,
                bytes,
                grid,
                per_threadgroup,
                repeats,
                threadgroup_bytes,
            )
            .map_err(launch_failure)?;
            let bound: HashSet<*mut c_void> = bindings.iter().map(|b| b.pointer).collect();
            self.shared.commit_ahead(cmd, bound)?;
            self.shared.wait_all()?;
            let ns = self.shared.take_settled();
            metal_profile_record(kernel.name(), grid, per_threadgroup, repeats, ns);
            return Ok(());
        }
        ensure_usable(&TERMINAL)?;
        let _guard = DispatchGuard::enter(&TERMINAL);
        {
            let open = self.open()?;
            native::dispatch(
                &open.command,
                kernel,
                bindings,
                bytes,
                grid,
                per_threadgroup,
                repeats,
                threadgroup_bytes,
            )
            .map_err(launch_failure)?;
        }
        self.note(bindings.iter().map(|binding| binding.pointer), repeats)
    }

    /// Encodes a fill of `range` with zero bytes into the frame, behind the work it encoded before:
    /// the next dispatch reads the zeros. The device fills. The host neither waits nor copies. The
    /// reset of a state's buffers is this call at the beginning of a frame.
    pub(crate) fn zero(&mut self, range: &DeviceRange<'_>) -> Result<(), EngError> {
        if range.owner() != self.shared.id() {
            return Err(EngError::BadRequest(format!(
                "the fill needs a range in a buffer of its own Metal context; the range holds {} bytes at offset {} of another adapter",
                range.bytes(),
                range.offset(),
            )));
        }
        ensure_usable(&TERMINAL)?;
        let _guard = DispatchGuard::enter(&TERMINAL);
        {
            let open = self.open()?;
            native::fill(
                &open.command,
                range.buffer().raw(),
                range.offset(),
                range.bytes(),
            )
            .map_err(launch_failure)?;
        }
        self.note([range.buffer().raw().pointer()], 1)
    }

    /// Encodes a device-side blit copy of `src` into `dst` (non-overlapping, equal byte length)
    /// into the frame, behind the work it encoded before.
    pub(crate) fn copy(
        &mut self,
        src: &DeviceRange<'_>,
        dst: &DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if src.owner() != self.shared.id() || dst.owner() != self.shared.id() {
            return Err(EngError::BadRequest(
                "the copy needs source and destination ranges in the same Metal context".to_owned(),
            ));
        }
        if src.bytes() == 0 || src.bytes() != dst.bytes() {
            return Err(EngError::BadRequest(format!(
                "the copy needs matching non-zero byte lengths (src={}, dst={})",
                src.bytes(),
                dst.bytes()
            )));
        }
        let same_buf = src.buffer().raw().pointer() == dst.buffer().raw().pointer();
        if same_buf
            && src.offset() < dst.offset().saturating_add(dst.bytes())
            && dst.offset() < src.offset().saturating_add(src.bytes())
        {
            return Err(EngError::BadRequest(
                "the copy ranges overlap within one Metal buffer".to_owned(),
            ));
        }
        ensure_usable(&TERMINAL)?;
        let _guard = DispatchGuard::enter(&TERMINAL);
        {
            let open = self.open()?;
            native::copy(
                &open.command,
                src.buffer().raw(),
                src.offset(),
                dst.buffer().raw(),
                dst.offset(),
                src.bytes(),
            )
            .map_err(launch_failure)?;
        }
        self.note(
            [src.buffer().raw().pointer(), dst.buffer().raw().pointer()],
            1,
        )
    }

    /// The open command buffer of the frame, made by a call that finds none.
    fn open(&mut self) -> Result<&mut Open, EngError> {
        if self.open.is_none() {
            let command = native::command_new(self.shared.runtime()).map_err(launch_failure)?;
            self.open = Some(Open {
                command,
                dispatches: 0,
                bound: HashSet::with_capacity(64),
            });
        }
        Ok(self.open.as_mut().expect("opened above"))
    }

    /// Notes `count` encoded operations that bind `pointers`, each once, and commits the command
    /// buffer after the operation that fills it.
    fn note(
        &mut self,
        pointers: impl IntoIterator<Item = *mut c_void>,
        count: usize,
    ) -> Result<(), EngError> {
        let full = {
            let open = self.open.as_mut().expect("an open command buffer");
            for pointer in pointers {
                open.bound.insert(pointer);
            }
            open.dispatches += count;
            open.dispatches >= self.per_buffer
        };
        if full {
            let full = self.open.take().expect("open");
            self.shared.commit_ahead(full.command, full.bound)?;
        }
        Ok(())
    }

    /// Encodes one dispatch of `kernel` with the context's non-finite weight flag bound
    /// after `bindings`. The flag is cleared before the frame's first such dispatch and read in
    /// [`Self::drain`]. One frame of a context carries the flag at a time. A kernel with
    /// threadgroup memory goes through [`Self::encode_flagged_with_threadgroup`].
    pub(super) fn encode_flagged(
        &mut self,
        kernel: &RawKernel,
        bindings: &[Binding],
        bytes: &[u8],
        grid: Grid,
        per_threadgroup: Grid,
    ) -> Result<(), EngError> {
        self.encode_flagged_with_threadgroup(kernel, bindings, bytes, grid, per_threadgroup, 0)
    }

    /// [`Self::encode_flagged`] with `threadgroup_bytes` of threadgroup memory at index 0.
    pub(super) fn encode_flagged_with_threadgroup(
        &mut self,
        kernel: &RawKernel,
        bindings: &[Binding],
        bytes: &[u8],
        grid: Grid,
        per_threadgroup: Grid,
        threadgroup_bytes: usize,
    ) -> Result<(), EngError> {
        if !self.flagged {
            self.shared.frame_takes_flag(self.id)?;
            self.shared.clear_flag()?;
            self.flagged = true;
        }
        let flag = Binding {
            pointer: self.shared.flag_pointer()?,
            offset: 0,
        };
        let bound: Vec<Binding> = bindings.iter().copied().chain([flag]).collect();
        self.encode_with_threadgroup(
            kernel,
            &bound,
            bytes,
            grid,
            per_threadgroup,
            1,
            threadgroup_bytes,
        )
    }

    /// Commits the open command buffer without waiting, so the GPU executes encoded work
    /// immediately after the commit. For example, the purpose is to overlap Metal GPU execution
    /// with an in-flight ANE evaluation.
    #[cfg_attr(
        not(feature = "native-ane"),
        allow(dead_code, reason = "used by Metal+ANE co-execution")
    )]
    pub(crate) fn commit_async(&mut self) -> Result<(), EngError> {
        if let Some(open) = self.open.take() {
            self.shared.commit_ahead(open.command, open.bound)?;
        }
        Ok(())
    }

    /// Commits the open command buffer, then waits for every command buffer of the frame. Returns
    /// the GPU time of these command buffers in nanoseconds, 0 for a device that reports none
    /// or for a frame that encoded nothing. A matvec of the frame that read a weight that is not
    /// finite refuses the drain.
    pub(crate) fn drain(&mut self) -> Result<u64, EngError> {
        if let Some(open) = self.open.take() {
            self.shared.commit_ahead(open.command, open.bound)?;
        }
        self.shared.wait_all()?;
        if self.flagged {
            // The flag leaves the frame whatever the read says: the next matvec clears it.
            self.flagged = false;
            self.shared.release_flag(self.id);
            self.shared.check_flag()?;
        }
        Ok(self.shared.take_settled())
    }

    /// The command buffers committed and not waited for.
    #[cfg(test)]
    pub(super) fn in_flight(&self) -> usize {
        self.shared.in_flight_count()
    }

    /// The context's shared half, for a kernel of the frame that plans its dispatch.
    pub(super) fn shared(&self) -> &Shared {
        &self.shared
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.shared.release_flag(self.id);
        // Unwinding or a terminal backend: no native call, and the process exit reclaims the
        // handles.
        if std::thread::panicking() || TERMINAL.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        // The work a frame encoded is not lost with it.
        let _ = self.drain();
    }
}

#[cfg(test)]
mod tests;
