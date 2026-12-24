//! The CPU expert pool of the tiered offload, host only.
//!
//! These staged types describe WHAT the pool consumes: shared mapped regions ([`MappedRegion`]),
//! one routed expert's slices and router weight ([`ExpertJob`]) and the typed failures of a run
//! ([`PoolError`]). The pool itself ([`CpuPool`]) makes no CUDA calls and holds no device
//! context (the CUDA context is thread-confined to the engine thread). Its workers read only
//! mapped bytes and the activation row they receive. These workers block at most a
//! caller-injected timeout, sum in fixed job order from +0.0, and return `None` for an empty job
//! list (signed zeros survive). Each pool runs one expert kernel, chosen at construction
//! ([`ExpertKernel`]). The kernel is the safe f32 reference, the Q8_K integer kernel
//! (`expert_cpu_q8k`, llama.cpp's activation grid) or the per-32 group integer kernel
//! (`expert_cpu_q8g`, the kernel of the tier). The kernel computes its dot product against the
//! same mapped Q4_K bytes. Nothing about Qwen3.6 is hard-coded: all geometry comes from the
//! kernel's [`ExpertShape`](crate::kernels::expert_cpu::ExpertShape). The tiered step drives it
//! through `TieredHost`.

use std::collections::VecDeque;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::kernels::expert_cpu::{
    ExpertActivation, ExpertCpuError, ExpertScratch, ExpertShape, ExpertSlices, Q4K_BLOCK_BYTES,
    Q4K_BLOCK_VALUES, expert_forward_with_activation,
};
use crate::kernels::expert_cpu_any::{
    ExpertScratchAny, expert_forward_typed_with_activation, expert_slice_bytes,
};
use crate::kernels::expert_cpu_q8g::{
    ExpertScratchQ8g, Q8QuantPolicy, expert_act_half_q8g_with_activation_and_policy,
    expert_down_half_q8g_with_policy, expert_forward_q8g_with_activation_and_policy,
};
use crate::kernels::expert_cpu_q8k::{
    DotBackend, ExpertScratchQ8k, expert_forward_q8k_with_activation,
};
use crate::weights::GgufType;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertKernel {
    /// The safe f32 reference kernel (what [`CpuPool::new`] uses).
    F32,
    /// Q8_K activations (llama.cpp's CPU grid, 256 values per scale), integer dot. The backend
    /// decides scalar or AVX2. NOT the tier's kernel: its rounding noise is independent of the
    /// oracle's and failed the model-level accuracy gate at 80 percent CPU picks.
    Q8k(DotBackend),
    /// Activations on the 32-value group grid of the device path, integer dot. The backend
    /// decides scalar or AVX2. [`Q8QuantPolicy`] selects legacy f32-scale rounding vs CUDA's
    /// fp16-rounded scale (`store_q8_1_block_rounded`). The tier's kernel: it passed that gate
    /// where Q8_K failed.
    Q8g(DotBackend, Q8QuantPolicy),
}

/// One worker's whole kernel state: the scratch of exactly the kernel its pool runs and nothing
/// else. Thus a worker never carries buffers it cannot use.
enum Worker {
    F32 {
        scratch: ExpertScratch,
    },
    /// The Q8_K integer kernel with its dot backend and its [`ExpertScratchQ8k`].
    Q8k {
        /// The scalar/AVX2 dispatch, fixed with the pool.
        backend: DotBackend,
        scratch: ExpertScratchQ8k,
    },
    /// The per-32 group integer kernel with its dot backend, quantization policy, and
    /// [`ExpertScratchQ8g`].
    Q8g {
        backend: DotBackend,
        policy: Q8QuantPolicy,
        scratch: ExpertScratchQ8g,
    },
}

impl Worker {
    fn new(kernel: ExpertKernel, shape: ExpertShape) -> Self {
        match kernel {
            ExpertKernel::F32 => Self::F32 {
                scratch: ExpertScratch::new(shape),
            },
            ExpertKernel::Q8k(backend) => Self::Q8k {
                backend,
                scratch: ExpertScratchQ8k::new(shape),
            },
            ExpertKernel::Q8g(backend, policy) => Self::Q8g {
                backend,
                policy,
                scratch: ExpertScratchQ8g::new(shape),
            },
        }
    }

    /// The errors are the kernel's own, so a kernel refusal surfaces per run as
    /// [`PoolError::Expert`].
    fn compute(
        &mut self,
        shape: ExpertShape,
        slices: &ExpertSlices<'_>,
        x: &[f32],
        activation: ExpertActivation,
        out: &mut [f32],
    ) -> Result<(), ExpertCpuError> {
        match self {
            Self::F32 { scratch } => {
                expert_forward_with_activation(shape, slices, x, activation, scratch, out)
            }
            Self::Q8k { backend, scratch } => expert_forward_q8k_with_activation(
                *backend, shape, slices, x, activation, scratch, out,
            ),
            Self::Q8g {
                backend,
                policy,
                scratch,
            } => expert_forward_q8g_with_activation_and_policy(
                *backend, shape, slices, x, activation, *policy, scratch, out,
            ),
        }
    }

    /// The split side pass of one half: Q8_G only. The other kernels have no split entry, and the
    /// pool refuses side runs for them before queueing.
    #[allow(clippy::too_many_arguments)]
    fn compute_side(
        &self,
        shape: ExpertShape,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        x: &[f32],
        activation: ExpertActivation,
        rows: Range<usize>,
    ) -> Result<Vec<f32>, ExpertCpuError> {
        match self {
            Self::Q8g {
                backend, policy, ..
            } => expert_act_half_q8g_with_activation_and_policy(
                *backend,
                shape,
                &ExpertSlices { gate, up, down },
                x,
                activation,
                *policy,
                rows,
            ),
            _ => Err(ExpertCpuError::BadShape(
                "the split side pass runs on the Q8_G kernel only".to_owned(),
            )),
        }
    }

    /// The split down pass of one half: Q8_G only, same refusal shape as the side.
    fn compute_down_half(
        &self,
        shape: ExpertShape,
        down: &[u8],
        act: &[f32],
        rows: Range<usize>,
    ) -> Result<Vec<f32>, ExpertCpuError> {
        match self {
            Self::Q8g {
                backend, policy, ..
            } => expert_down_half_q8g_with_policy(
                *backend,
                shape,
                &ExpertSlices {
                    gate: &[],
                    up: &[],
                    down,
                },
                act,
                *policy,
                rows,
            ),
            _ => Err(ExpertCpuError::BadShape(
                "the split down pass runs on the Q8_G kernel only".to_owned(),
            )),
        }
    }
}

/// Any shared, immutable region holding expert weight bytes (an mmap of the GGUF, a
/// `Vec<u8>`, ...). The pool only ever reads `bytes`, so every `AsRef<[u8]>` that can travel
/// between threads is a region.
pub trait MappedRegion: Send + Sync + 'static {
    /// The expert weight bytes, valid for as long as the region is alive.
    fn bytes(&self) -> &[u8];
}

impl<T: AsRef<[u8]> + Send + Sync + 'static> MappedRegion for T {
    fn bytes(&self) -> &[u8] {
        self.as_ref()
    }
}

/// One routed expert of one layer: where its three Q4_K slices live inside `region`
/// (half-open byte offsets) and its router weight. The pool checks the ranges
/// against its shape before any work starts.
pub struct ExpertJob {
    pub region: Arc<dyn MappedRegion>,
    /// The file's record types of the gate, up and down slices. Q4_K throughout runs the pool's own
    /// kernel. Any other mix runs the decoding kernel of `expert_cpu_any`.
    pub quant: [GgufType; 3],
    /// Gate projection bytes: `inter` rows over `hidden` inputs.
    pub gate: Range<usize>,
    /// Up projection bytes: `inter` rows over `hidden` inputs.
    pub up: Range<usize>,
    /// Down projection bytes: `hidden` rows over `inter` inputs.
    pub down: Range<usize>,
    /// Router weight. The layer sum scales this expert's output by it.
    pub weight: f32,
}

/// One HALF of a decode expert's side pass (the split-job lever): the gate/up slice offsets of the
/// expert and the `inter`-row range this half computes. Gate and up rows are independent integer
/// dots, so halves run on two workers concurrently. The down pass runs as its own worker job
/// ([`DownJob`]). The whole-forward kernels have no split entry — Q8_G pools only.
pub struct SideJob {
    pub region: Arc<dyn MappedRegion>,
    pub gate: Range<usize>,
    pub up: Range<usize>,
    /// The half-open `inter`-row range of this half.
    pub rows: Range<usize>,
}

/// One HALF of a decode expert's down pass (the second split round). The job holds the down slice
/// offsets, the `hidden`-row range this half computes, and the assembled `act` the whole expert's
/// halves produced. Two halves cover the output. Each quantizes `act` itself (duplicated, ~µs).
pub struct DownJob {
    pub region: Arc<dyn MappedRegion>,
    pub down: Range<usize>,
    /// The half-open `hidden`-row range of this half.
    pub rows: Range<usize>,
    /// The assembled intermediate activations (`inter` long), shared by the halves.
    pub act: Arc<[f32]>,
}

/// One DISTINCT missed expert of one chunk layer: the same three slices as [`ExpertJob`] in the
/// types its file stores. This expert serves the rows that routed to it. The row indices index the
/// chunk's shared `[m][hidden]` activation block. `rows.len() == row_weights.len()`.
pub struct GroupedExpertJob {
    pub region: Arc<dyn MappedRegion>,
    pub gate: Range<usize>,
    pub up: Range<usize>,
    pub down: Range<usize>,
    /// The file's record type of the gate, up and down slices.
    pub quant: [GgufType; 3],
    pub rows: Vec<usize>,
    pub row_weights: Vec<f32>,
}

/// The sparse outcome of one grouped job: for each row it serves, the expert's
/// unscaled `hidden`-long forward of that row's activation.
struct ChunkTaskItem(
    usize,
    GroupedExpertJob,
    Arc<[f32]>,
    usize,
    Sender<ChunkJobOutcome>,
);

enum ChunkJobOutcome {
    /// The rows this job served, each with its unscaled output.
    Done(usize, Vec<(usize, Vec<f32>)>),
    Failed(usize, ExpertCpuError),
    Lost,
}

/// Typed failure of a pool run. Every wait is bounded, so no call can hang and every failure of a
/// run is one of these variants.
#[derive(Debug, PartialEq)]
pub enum PoolError {
    /// Broken caller contract. The message names the job (for job-level violations) and what was
    /// wrong. The pool computed nothing.
    BadInput(String),
    /// [`expert_forward`](crate::kernels::expert_cpu::expert_forward) refused a job. `job` is the
    /// run's lowest failing index, whatever order failures arrived in.
    Expert { job: usize, error: ExpertCpuError },
    /// No job answered for the timeout (a stall, not a long run: every answer renews it)
    /// and `pending` jobs are still out. The pool discards their late results, so the run has
    /// no outcome.
    Timeout {
        /// Whole milliseconds actually waited before giving up.
        waited_ms: u64,
        pending: usize,
    },
    /// A worker died on a panic, so its job can never answer. The pool keeps serving with the
    /// surviving workers.
    WorkerLost,
}

/// The watchdog of a join: it fires after `window` passes without an answer from any job, never
/// because a run as a whole took long. A job that answers resets it, so a cold first token that
/// reads its pages slowly but keeps finishing jobs never trips it. Thus a hung worker fails the
/// wait `window` after the last answer. One rule for every start, named or automatic.
struct Stall {
    window: Duration,
    last: Instant,
}

impl Stall {
    fn new(window: Duration) -> Self {
        Self {
            window,
            last: Instant::now(),
        }
    }

    /// A job answered: the window starts again.
    fn progress(&mut self) {
        self.progress_at(Instant::now());
    }

    fn progress_at(&mut self, now: Instant) {
        self.last = now;
    }

    /// Time left before the watchdog fires. The value is zero after it fires.
    fn left(&self) -> Duration {
        self.left_at(Instant::now())
    }

    fn left_at(&self, now: Instant) -> Duration {
        (self.last + self.window).saturating_duration_since(now)
    }

    /// Whole milliseconds since the last answer.
    fn quiet_ms(&self) -> u64 {
        u64::try_from(self.last.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// One job as it travels to a worker: (index, expert, shared row, run sender).
struct TaskItem(usize, ExpertJob, Arc<[f32]>, Sender<JobOutcome>);

enum JobOutcome {
    /// The unscaled `hidden`-long output. The ordered sum applies the weight.
    Done(usize, Vec<f32>),
    Failed(usize, ExpertCpuError),
    /// A worker panicked while holding a job of this run.
    Lost,
}

/// One split half-job as it travels to a worker: (index, side, shared row, sender).
struct SideTaskItem(usize, SideJob, Arc<[f32]>, Sender<SideOutcome>);

/// One down half-job as it travels to a worker: (index, job, sender) — the act
/// rides in the job.
struct DownTaskItem(usize, DownJob, Sender<SideOutcome>);

enum SideOutcome {
    /// The swiglu'd `act` values of this half's row range, `rows.len()` long.
    Done(usize, Vec<f32>),
    Failed(usize, ExpertCpuError),
    Lost,
}

/// Queue state under the lock. The zero value is a valid idle queue.
#[derive(Default)]
struct PoolQueue {
    jobs: VecDeque<TaskItem>,
    chunk_jobs: VecDeque<ChunkTaskItem>,
    side_jobs: VecDeque<SideTaskItem>,
    down_jobs: VecDeque<DownTaskItem>,
    shutdown: bool,
}

/// Shared pool state. `gate` is `None` in real pools (gated tests hold workers).
struct PoolInner {
    queue: Mutex<PoolQueue>,
    ready: Condvar,
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait_gate(gate: &Arc<(Mutex<bool>, Condvar)>) {
    let (flag, cv) = &**gate;
    let mut open = lock(flag);
    while !*open {
        open = cv.wait(open).unwrap_or_else(PoisonError::into_inner);
    }
}

fn worker_loop(
    shared: Arc<PoolInner>,
    shape: ExpertShape,
    mut worker: Worker,
    activation: ExpertActivation,
) {
    // The decoding kernel's buffers, built on the first job that needs them.
    let mut any_scratch: Option<ExpertScratchAny> = None;
    loop {
        let item = {
            let mut queue = lock(&shared.queue);
            loop {
                if let Some(item) = queue.jobs.pop_front() {
                    break Some(WorkItem::PerToken(item));
                }
                if let Some(item) = queue.chunk_jobs.pop_front() {
                    break Some(WorkItem::Chunk(item));
                }
                if let Some(item) = queue.side_jobs.pop_front() {
                    break Some(WorkItem::Side(item));
                }
                if let Some(item) = queue.down_jobs.pop_front() {
                    break Some(WorkItem::Down(item));
                }
                if queue.shutdown {
                    break None;
                }
                queue = shared
                    .ready
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        let Some(item) = item else { return };
        if let Some(gate) = &shared.gate {
            wait_gate(gate);
        }
        match item {
            WorkItem::PerToken(item) => {
                let job = item.1;
                let bytes = job.region.bytes();
                let slices = ExpertSlices {
                    gate: &bytes[job.gate],
                    up: &bytes[job.up],
                    down: &bytes[job.down],
                };
                let mut out = vec![0.0f32; shape.hidden];
                match catch_unwind(AssertUnwindSafe(|| {
                    if job.quant == [GgufType::Q4K; 3] {
                        worker.compute(shape, &slices, &item.2, activation, &mut out)
                    } else {
                        let raw = [slices.gate, slices.up, slices.down];
                        expert_forward_typed_with_activation(
                            shape,
                            job.quant,
                            raw,
                            &item.2,
                            activation,
                            &mut any_scratch,
                            &mut out,
                        )
                    }
                })) {
                    Ok(Ok(())) => {
                        let _ = item.3.send(JobOutcome::Done(item.0, out));
                    }
                    Ok(Err(error)) => {
                        let _ = item.3.send(JobOutcome::Failed(item.0, error));
                    }
                    Err(_panic) => {
                        let _ = item.3.send(JobOutcome::Lost);
                        return;
                    }
                }
            }
            WorkItem::Chunk(item) => {
                let (at, job, block, _m, sender) = (item.0, item.1, item.2, item.3, item.4);
                let bytes = job.region.bytes();
                let slices = ExpertSlices {
                    gate: &bytes[job.gate],
                    up: &bytes[job.up],
                    down: &bytes[job.down],
                };
                let mut outs = Vec::with_capacity(job.rows.len());
                let mut failure: Option<ExpertCpuError> = None;
                for &row in job.rows.iter() {
                    let input = &block[row * shape.hidden..(row + 1) * shape.hidden];
                    let mut out = vec![0.0f32; shape.hidden];
                    match catch_unwind(AssertUnwindSafe(|| {
                        if job.quant == [GgufType::Q4K; 3] {
                            worker.compute(shape, &slices, input, activation, &mut out)
                        } else {
                            let raw = [slices.gate, slices.up, slices.down];
                            expert_forward_typed_with_activation(
                                shape,
                                job.quant,
                                raw,
                                input,
                                activation,
                                &mut any_scratch,
                                &mut out,
                            )
                        }
                    })) {
                        Ok(Ok(())) => outs.push((row, out)),
                        Ok(Err(error)) => {
                            failure = Some(error);
                            break;
                        }
                        Err(_panic) => {
                            let _ = sender.send(ChunkJobOutcome::Lost);
                            return;
                        }
                    }
                }
                match failure {
                    None => {
                        let _ = sender.send(ChunkJobOutcome::Done(at, outs));
                    }
                    Some(error) => {
                        let _ = sender.send(ChunkJobOutcome::Failed(at, error));
                    }
                }
            }
            WorkItem::Side(item) => {
                let (at, job, x, sender) = (item.0, item.1, item.2, item.3);
                let bytes = job.region.bytes();
                match catch_unwind(AssertUnwindSafe(|| {
                    worker.compute_side(
                        shape,
                        &bytes[job.gate.clone()],
                        &bytes[job.up.clone()],
                        &bytes[..0],
                        &x,
                        activation,
                        job.rows.clone(),
                    )
                })) {
                    Ok(Ok(act)) => {
                        let _ = sender.send(SideOutcome::Done(at, act));
                    }
                    Ok(Err(error)) => {
                        let _ = sender.send(SideOutcome::Failed(at, error));
                    }
                    Err(_panic) => {
                        let _ = sender.send(SideOutcome::Lost);
                        return;
                    }
                }
            }
            WorkItem::Down(item) => {
                let (at, job, sender) = (item.0, item.1, item.2);
                let bytes = job.region.bytes();
                match catch_unwind(AssertUnwindSafe(|| {
                    worker.compute_down_half(
                        shape,
                        &bytes[job.down.clone()],
                        &job.act,
                        job.rows.clone(),
                    )
                })) {
                    Ok(Ok(rows)) => {
                        let _ = sender.send(SideOutcome::Done(at, rows));
                    }
                    Ok(Err(error)) => {
                        let _ = sender.send(SideOutcome::Failed(at, error));
                    }
                    Err(_panic) => {
                        let _ = sender.send(SideOutcome::Lost);
                        return;
                    }
                }
            }
        }
    }
}

/// One item of work for the merged worker loop. It is a per-token expert job (the decode path), a
/// grouped chunk job (the chunked prefill path) or a split half-job (the decode split-job lever).
enum WorkItem {
    PerToken(TaskItem),
    Chunk(ChunkTaskItem),
    Side(SideTaskItem),
    Down(DownTaskItem),
}

/// A run allocates no kernel scratch: each worker owns the scratch of the
/// pool's [`ExpertKernel`].
pub struct CpuPool {
    threads: usize,
    shape: ExpertShape,
    kernel: ExpertKernel,
    shared: Arc<PoolInner>,
    handles: Vec<JoinHandle<()>>,
}

impl CpuPool {
    /// `threads >= 1`. A shape the kernel refuses surfaces per run as [`PoolError::Expert`], not
    /// at construction.
    pub fn new(threads: usize, shape: ExpertShape) -> Result<CpuPool, PoolError> {
        Self::build(
            threads,
            shape,
            ExpertKernel::F32,
            ExpertActivation::Swiglu,
            None,
        )
    }

    /// The run contract is the [`CpuPool::new`] one, with `kernel` in place of
    /// the f32 reference.
    pub fn with_kernel(
        threads: usize,
        shape: ExpertShape,
        kernel: ExpertKernel,
    ) -> Result<CpuPool, PoolError> {
        Self::build(threads, shape, kernel, ExpertActivation::Swiglu, None)
    }

    /// Like [`CpuPool::with_kernel`], selecting the gate/up [`ExpertActivation`].
    pub fn with_kernel_and_activation(
        threads: usize,
        shape: ExpertShape,
        kernel: ExpertKernel,
        activation: ExpertActivation,
    ) -> Result<CpuPool, PoolError> {
        Self::build(threads, shape, kernel, activation, None)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn kernel(&self) -> ExpertKernel {
        self.kernel
    }

    pub fn shape(&self) -> ExpertShape {
        self.shape
    }

    fn build(
        threads: usize,
        shape: ExpertShape,
        kernel: ExpertKernel,
        activation: ExpertActivation,
        gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    ) -> Result<CpuPool, PoolError> {
        if threads == 0 {
            return Err(PoolError::BadInput(format!(
                "cpu pool needs at least one thread, got {threads}"
            )));
        }
        let shared = Arc::new(PoolInner {
            queue: Mutex::new(PoolQueue::default()),
            ready: Condvar::new(),
            gate,
        });
        let mut handles = Vec::with_capacity(threads);
        for worker_at in 0..threads {
            let worker_shared = Arc::clone(&shared);
            let worker = Worker::new(kernel, shape);
            let spawned = std::thread::Builder::new()
                .name(format!("moe-cpu-pool-{worker_at}"))
                .spawn(move || worker_loop(worker_shared, shape, worker, activation));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    lock(&shared.queue).shutdown = true;
                    shared.ready.notify_all();
                    for handle in handles.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(PoolError::WorkerLost);
                }
            }
        }
        Ok(CpuPool {
            threads,
            shape,
            kernel,
            shared,
            handles,
        })
    }

    /// The grouped twin of [`Self::start_layer`]: checks every job against the shape and the shared
    /// activation block. The twin queues one grouped job per DISTINCT missed expert and returns at
    /// once with a [`PendingChunk`].
    pub fn start_chunk_layer(
        &self,
        jobs: Vec<GroupedExpertJob>,
        block: &[f32],
        m: usize,
    ) -> Result<Option<PendingChunk>, PoolError> {
        if jobs.is_empty() {
            return Ok(None);
        }
        if block.len() != m * self.shape.hidden {
            return Err(PoolError::BadInput(format!(
                "the activation block holds {} values, {} rows of {} want {}",
                block.len(),
                m,
                self.shape.hidden,
                m * self.shape.hidden
            )));
        }
        for (j, job) in jobs.iter().enumerate() {
            // Each slice is sized by its own type; a type off the block grid has no length.
            let [side, side_up, down] =
                expert_slice_bytes(self.shape, job.quant).ok_or_else(|| {
                    PoolError::BadInput(format!(
                        "grouped job {j}: the expert shape is off the block grid of its types"
                    ))
                })?;
            if job.rows.len() != job.row_weights.len() || job.rows.is_empty() {
                return Err(PoolError::BadInput(format!(
                    "grouped job {j} holds {} rows and {} weights",
                    job.rows.len(),
                    job.row_weights.len()
                )));
            }
            if let Some(&row) = job.rows.iter().find(|&&r| r >= m) {
                return Err(PoolError::BadInput(format!(
                    "grouped job {j} names row {row} of {m}"
                )));
            }
            for &w in &job.row_weights {
                if !w.is_finite() {
                    return Err(PoolError::BadInput(format!(
                        "grouped job {j} holds the non-finite weight {w}"
                    )));
                }
            }
            let bytes = job.region.bytes();
            for (name, range, want) in [
                ("gate", &job.gate, side),
                ("up", &job.up, side_up),
                ("down", &job.down, down),
            ] {
                let (start, end) = (range.start, range.end);
                if start > end || end > bytes.len() || end - start != want {
                    return Err(PoolError::BadInput(format!(
                        "grouped job {j}'s {name} slice is {start}..{end}, the shape wants {want} bytes"
                    )));
                }
            }
        }
        let row_weights: Vec<Vec<f32>> = jobs.iter().map(|job| job.row_weights.clone()).collect();
        let block_arc: Arc<[f32]> = Arc::from(block);
        let (tx, rx) = channel();
        {
            let mut queue = lock(&self.shared.queue);
            for (at, job) in jobs.into_iter().enumerate() {
                queue.chunk_jobs.push_back(ChunkTaskItem(
                    at,
                    job,
                    Arc::clone(&block_arc),
                    m,
                    tx.clone(),
                ));
            }
        }
        self.shared.ready.notify_all();
        Ok(Some(PendingChunk {
            rx,
            row_weights,
            m,
            hidden: self.shape.hidden,
        }))
    }

    /// Computes all jobs of ONE layer: the CPU half of its MoE output, or `Ok(None)` for an empty
    /// job list. In that case, the caller adds nothing and signed zeros survive. The pool checks
    /// every argument before any work: ranges inside the region and exactly the shape's slice
    /// lengths (gate/up `inter*hidden/256*144` bytes, down `hidden*inter/256*144`), `hidden`
    /// exactly `shape.hidden` long, finite weights. Violations are [`PoolError::BadInput`] naming
    /// the job. The pool queues nothing before every job passes. The result is the sum over jobs IN
    /// JOB ORDER of `weight_j * <pool kernel>(job_j)` (f32 `expert_forward`, `expert_forward_q8k`
    /// or `expert_forward_q8g` through the pool's backend), f32 from +0.0. Thus the bits never
    /// depend on which thread finished first. `timeout` bounds the wait. Late results die with the
    /// run's channel (one per run).
    pub fn run_layer(
        &self,
        jobs: Vec<ExpertJob>,
        hidden: &[f32],
        timeout: Duration,
    ) -> Result<Option<Vec<f32>>, PoolError> {
        match self.start_layer(jobs, hidden)? {
            None => Ok(None),
            Some(pending) => pending.finish(timeout).map(Some),
        }
    }

    /// The first half of [`CpuPool::run_layer`]: checks every argument exactly as `run_layer` does,
    /// queues all jobs and returns at once with a [`PendingLayer`] (`Ok(None)` for an empty job
    /// list). Thus the caller can enqueue GPU work while the workers run. [`PendingLayer::finish`]
    /// joins and sums. Dropping a pending layer without finishing discards its results. The queued
    /// jobs still run to completion.
    pub fn start_layer(
        &self,
        jobs: Vec<ExpertJob>,
        hidden: &[f32],
    ) -> Result<Option<PendingLayer>, PoolError> {
        if jobs.is_empty() {
            return Ok(None);
        }
        let weights: Vec<f32> = jobs.iter().map(|job| job.weight).collect();
        if hidden.len() != self.shape.hidden {
            return Err(PoolError::BadInput(format!(
                "hidden row is {} long, the shape wants {}",
                hidden.len(),
                self.shape.hidden
            )));
        }
        for (j, job) in jobs.iter().enumerate() {
            let bytes = job.region.bytes();
            // Each slice is sized by its own type; a type off the block grid has no length.
            let [side, side_up, down] =
                expert_slice_bytes(self.shape, job.quant).ok_or_else(|| {
                    PoolError::BadInput(format!(
                        "job {j}: the expert shape is off the block grid of its types"
                    ))
                })?;
            let check = |name: &str, range: &Range<usize>, want: usize| -> Result<(), PoolError> {
                let (start, end) = (range.start, range.end);
                if start > end || end > bytes.len() || end - start != want {
                    Err(PoolError::BadInput(format!(
                        "job {j} {name} range {start}..{end} is not a {want}-byte slice \
                        inside the {} region bytes",
                        bytes.len()
                    )))
                } else {
                    Ok(())
                }
            };
            check("gate", &job.gate, side)?;
            check("up", &job.up, side_up)?;
            check("down", &job.down, down)?;
            if !job.weight.is_finite() {
                return Err(PoolError::BadInput(format!(
                    "job {j} weight {} is not finite",
                    job.weight
                )));
            }
        }

        let (tx, rx) = channel();
        let x: Arc<[f32]> = hidden.iter().copied().collect();
        {
            let mut queue = lock(&self.shared.queue);
            for (index, job) in jobs.into_iter().enumerate() {
                queue
                    .jobs
                    .push_back(TaskItem(index, job, Arc::clone(&x), tx.clone()));
            }
        }
        self.shared.ready.notify_all();
        Ok(Some(PendingLayer {
            rx,
            weights,
            hidden: self.shape.hidden,
        }))
    }

    /// The split twin of [`Self::start_layer`]: one half-job per [`SideJob`], each computing
    /// its `rows` range of the expert's gate/up/swiglu pass on a worker. Q8_G pools only (the
    /// other kernels have no split entry) — a refusal names the kernel. `finish` returns the
    /// halves in job order. The caller assembles each expert's `act` and runs the down pass on
    /// its own thread.
    pub fn start_side_layer(
        &self,
        jobs: Vec<SideJob>,
        hidden: &[f32],
    ) -> Result<Option<PendingSides>, PoolError> {
        if jobs.is_empty() {
            return Ok(None);
        }
        if !matches!(self.kernel, ExpertKernel::Q8g(_, _)) {
            return Err(PoolError::BadInput(format!(
                "the split side pass needs the Q8_G kernel, the pool runs {:?}",
                self.kernel
            )));
        }
        if hidden.len() != self.shape.hidden {
            return Err(PoolError::BadInput(format!(
                "hidden row is {} long, the shape wants {}",
                hidden.len(),
                self.shape.hidden
            )));
        }
        let side =
            self.shape.inter.saturating_mul(self.shape.hidden) / Q4K_BLOCK_VALUES * Q4K_BLOCK_BYTES;
        for (j, job) in jobs.iter().enumerate() {
            let bytes = job.region.bytes();
            for (name, range) in [("gate", &job.gate), ("up", &job.up)] {
                let (start, end) = (range.start, range.end);
                if start > end || end > bytes.len() || end - start != side {
                    return Err(PoolError::BadInput(format!(
                        "side job {j} {name} range {start}..{end} is not a {side}-byte slice \
                        inside the {} region bytes",
                        bytes.len()
                    )));
                }
            }
            if job.rows.start >= job.rows.end || job.rows.end > self.shape.inter {
                return Err(PoolError::BadInput(format!(
                    "side job {j} rows {}..{} of {} inter rows",
                    job.rows.start, job.rows.end, self.shape.inter
                )));
            }
        }
        let (tx, rx) = channel();
        let x: Arc<[f32]> = hidden.iter().copied().collect();
        let count = jobs.len();
        {
            let mut queue = lock(&self.shared.queue);
            for (index, job) in jobs.into_iter().enumerate() {
                queue
                    .side_jobs
                    .push_back(SideTaskItem(index, job, Arc::clone(&x), tx.clone()));
            }
        }
        self.shared.ready.notify_all();
        Ok(Some(PendingSides { rx, count }))
    }

    /// The second split round: one down half-job per [`DownJob`] (each carries its expert's
    /// assembled `act`), Q8_G pools only. `finish` returns the output row halves in job order. The
    /// caller concatenates the halves of each expert.
    pub fn start_down_layer(&self, jobs: Vec<DownJob>) -> Result<Option<PendingSides>, PoolError> {
        if jobs.is_empty() {
            return Ok(None);
        }
        if !matches!(self.kernel, ExpertKernel::Q8g(_, _)) {
            return Err(PoolError::BadInput(format!(
                "the split down pass needs the Q8_G kernel, the pool runs {:?}",
                self.kernel
            )));
        }
        let shape = self.shape;
        let down_len =
            shape.hidden.saturating_mul(shape.inter) / Q4K_BLOCK_VALUES * Q4K_BLOCK_BYTES;
        for (j, job) in jobs.iter().enumerate() {
            let bytes = job.region.bytes();
            let (start, end) = (job.down.start, job.down.end);
            if start > end || end > bytes.len() || end - start != down_len {
                return Err(PoolError::BadInput(format!(
                    "down job {j} range {start}..{end} is not a {down_len}-byte slice \
                    inside the {} region bytes",
                    bytes.len()
                )));
            }
            if job.rows.start >= job.rows.end || job.rows.end > shape.hidden {
                return Err(PoolError::BadInput(format!(
                    "down job {j} rows {}..{} of {} hidden rows",
                    job.rows.start, job.rows.end, shape.hidden
                )));
            }
            if job.act.len() != shape.inter {
                return Err(PoolError::BadInput(format!(
                    "down job {j} act is {} long, the shape wants {}",
                    job.act.len(),
                    shape.inter
                )));
            }
        }
        let (tx, rx) = channel();
        let count = jobs.len();
        {
            let mut queue = lock(&self.shared.queue);
            for (index, job) in jobs.into_iter().enumerate() {
                queue
                    .down_jobs
                    .push_back(DownTaskItem(index, job, tx.clone()));
            }
        }
        self.shared.ready.notify_all();
        Ok(Some(PendingSides { rx, count }))
    }
}

/// The join half of a split side run: waits every half and returns the `act` halves in job order,
/// unscaled and unsummed. The caller owns the down pass.
pub struct PendingSides {
    rx: Receiver<SideOutcome>,
    count: usize,
}

impl PendingSides {
    /// Waits for every half (failing only after `timeout` passes without an answer) and returns
    /// them in job order. A failure fails the run exactly as `PendingLayer::finish` does.
    pub fn finish(self, timeout: Duration) -> Result<Vec<Vec<f32>>, PoolError> {
        let PendingSides { rx, count } = self;
        let mut halves: Vec<Option<Vec<f32>>> = (0..count).map(|_| None).collect();
        let mut first_err: Option<PoolError> = None;
        let mut stall = Stall::new(timeout);
        let mut got = 0usize;
        while got < count {
            let left = stall.left();
            if left.is_zero() {
                return Err(PoolError::Timeout {
                    waited_ms: stall.quiet_ms(),
                    pending: count - got,
                });
            }
            match rx.recv_timeout(left) {
                Ok(SideOutcome::Done(at, act)) => {
                    stall.progress();
                    if at < count && halves[at].is_none() {
                        halves[at] = Some(act);
                        got += 1;
                    }
                }
                Ok(SideOutcome::Failed(at, error)) => {
                    stall.progress();
                    first_err = first_err.or(Some(PoolError::Expert { job: at, error }));
                    got += 1;
                }
                Ok(SideOutcome::Lost) => {
                    first_err = first_err.or(Some(PoolError::WorkerLost));
                    got += 1;
                }
                Err(RecvTimeoutError::Timeout) => {
                    // A job that answered meanwhile renewed the window; a spent one is a stall,
                    // named as one, not a lost worker.
                    if stall.left().is_zero() {
                        return Err(PoolError::Timeout {
                            waited_ms: stall.quiet_ms(),
                            pending: count - got,
                        });
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    first_err = first_err.or(Some(PoolError::WorkerLost));
                    break;
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(halves.into_iter().map(|h| h.expect("counted")).collect()),
        }
    }
}

pub struct PendingLayer {
    rx: Receiver<JobOutcome>,
    weights: Vec<f32>,
    hidden: usize,
}

/// The join half of a chunk layer: waits every grouped job and scatters the scaled outputs into the
/// dense `[m][hidden]` partial. The partial is exactly the value the chunk arm's one M-row
/// moe_combine adds to the block output.
pub struct PendingChunk {
    rx: Receiver<ChunkJobOutcome>,
    /// Per job: the router weights of the rows it serves, for the finish-time scatter.
    row_weights: Vec<Vec<f32>>,
    m: usize,
    hidden: usize,
}

impl PendingChunk {
    /// Waits for every grouped job (failing only after `timeout` passes without an answer)
    /// and returns the dense `[m][hidden]` sum. Row `r` accumulates `weight * output` of every
    /// expert that served it, f32 from +0.0. A job's failure fails the chunk exactly
    /// as `PendingLayer::finish` fails a layer.
    pub fn finish(self, timeout: Duration) -> Result<Vec<f32>, PoolError> {
        let PendingChunk {
            rx,
            row_weights,
            m,
            hidden,
        } = self;
        let mut out = vec![0.0f32; m * hidden];
        let n = row_weights.len();
        // Each job's rows land in its own slot; the scatter below sums the slots
        // in JOB order once every job answered, so a row served by two experts
        // always sees the same addition order run to run — the same contract
        // PendingLayer::finish documents for the per-token path.
        /// One job's answered rows (`None` until it answers). Failure slots are empty.
        type Slot = Option<Vec<(usize, Vec<f32>)>>;
        let mut slots: Vec<Slot> = (0..n).map(|_| None).collect();
        let mut first_err: Option<PoolError> = None;
        let mut stall = Stall::new(timeout);
        let mut got = 0usize;
        while got < n {
            let left = stall.left();
            if left.is_zero() {
                return Err(PoolError::Timeout {
                    waited_ms: stall.quiet_ms(),
                    pending: n - got,
                });
            }
            match rx.recv_timeout(left) {
                Ok(ChunkJobOutcome::Done(at, rows_out)) => {
                    stall.progress();
                    if at >= n {
                        return Err(PoolError::BadInput(format!(
                            "a grouped job answered with the out-of-range index {at} of {n}"
                        )));
                    }
                    if slots[at].is_none() {
                        slots[at] = Some(rows_out);
                        got += 1;
                    }
                }
                Ok(ChunkJobOutcome::Failed(at, error)) => {
                    stall.progress();
                    if at >= n {
                        return Err(PoolError::BadInput(format!(
                            "a grouped job failed with the out-of-range index {at} of {n}"
                        )));
                    }
                    if slots[at].is_none() {
                        slots[at] = Some(Vec::new());
                        got += 1;
                        if first_err.is_none() {
                            first_err = Some(PoolError::Expert { job: at, error });
                        }
                    }
                }
                Ok(ChunkJobOutcome::Lost) => {
                    return Err(PoolError::WorkerLost);
                }
                Err(RecvTimeoutError::Timeout) => {
                    // The window may have been renewed by a job that answered meanwhile.
                    if stall.left().is_zero() {
                        return Err(PoolError::Timeout {
                            waited_ms: stall.quiet_ms(),
                            pending: n - got,
                        });
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(PoolError::WorkerLost);
                }
            }
        }
        let error = first_err;
        for (at, slot) in slots.into_iter().enumerate() {
            let Some(rows_out) = slot else { continue };
            let weights = &row_weights[at];
            for ((row, output), &weight) in rows_out.iter().zip(weights) {
                let slot = &mut out[row * hidden..(row + 1) * hidden];
                for (acc, value) in slot.iter_mut().zip(output) {
                    *acc += weight * value;
                }
            }
        }
        match error {
            None => Ok(out),
            Some(error) => Err(error),
        }
    }
}

impl PendingLayer {
    /// Waits for every job (failing only after `timeout` passes without an answer) and returns the
    /// job-order sum of `weight_j * output_j`, f32 from +0.0, exactly the value `run_layer`
    /// returns. Errors are those of `run_layer`: the lowest failing job as [`PoolError::Expert`],
    /// [`PoolError::Timeout`] (the pool discards late results with this layer's channel)
    /// or [`PoolError::WorkerLost`].
    pub fn finish(self, timeout: Duration) -> Result<Vec<f32>, PoolError> {
        let PendingLayer {
            rx,
            weights,
            hidden,
        } = self;
        let n = weights.len();
        // Collect: every job answers exactly once; failures are kept and the lowest
        // index wins (reported after every answer, so arrival order cannot change
        // it). `Lost` or a dead channel: a worker is gone.
        let mut outs: Vec<Option<Vec<f32>>> = (0..n).map(|_| None).collect();
        let mut failure: Option<(usize, ExpertCpuError)> = None;
        let mut stall = Stall::new(timeout);
        let mut received = 0usize;
        while received < n {
            let left = stall.left();
            if left.is_zero() {
                return Err(PoolError::Timeout {
                    waited_ms: stall.quiet_ms(),
                    pending: n - received,
                });
            }
            match rx.recv_timeout(left) {
                Ok(JobOutcome::Done(index, out)) => {
                    stall.progress();
                    if let Some(slot) = outs.get_mut(index) {
                        *slot = Some(out);
                        received += 1;
                    }
                }
                Ok(JobOutcome::Failed(index, error)) => {
                    stall.progress();
                    if failure.as_ref().is_none_or(|(i, _)| index < *i) {
                        failure = Some((index, error));
                    }
                    received += 1;
                }
                Ok(JobOutcome::Lost) => return Err(PoolError::WorkerLost),
                Err(RecvTimeoutError::Timeout) => {} // re-check the deadline
                Err(RecvTimeoutError::Disconnected) => return Err(PoolError::WorkerLost),
            }
        }
        if let Some((job, error)) = failure {
            return Err(PoolError::Expert { job, error });
        }

        let mut sum = vec![0.0f32; hidden];
        for (weight, out) in weights.into_iter().zip(outs) {
            let Some(out) = out else {
                // Unreachable (the loop returns unless every job answered); the
                // guard keeps a lost message from silently producing a wrong sum.
                return Err(PoolError::WorkerLost);
            };
            for (s, v) in sum.iter_mut().zip(out) {
                *s += weight * v;
            }
        }
        Ok(sum)
    }
}

impl Drop for CpuPool {
    /// Closes the queue and joins every worker. A join error only means an abort killed a worker,
    /// and dropping it keeps `drop` from ever panicking. Open a gated pool first, or the join
    /// blocks forever.
    fn drop(&mut self) {
        lock(&self.shared.queue).shutdown = true;
        self.shared.ready.notify_all();
        self.handles.drain(..).for_each(|h| {
            let _ = h.join();
        });
    }
}

/// Test seam: workers of a gated pool wait on it before each job (not public API).
#[cfg(test)]
struct Gate {
    inner: Arc<(Mutex<bool>, Condvar)>,
}

#[cfg(test)]
impl Gate {
    fn open(&self) {
        let (flag, cv) = &*self.inner;
        *lock(flag) = true;
        cv.notify_all();
    }
}

#[cfg(test)]
impl CpuPool {
    /// Test seam (not public API); open the gate before dropping the pool.
    fn new_gated(threads: usize, shape: ExpertShape) -> (CpuPool, Gate) {
        Self::new_gated_kernel(threads, shape, ExpertKernel::F32)
    }

    /// Test seam (not public API): a gated pool running `kernel`, so the timeout
    /// and late-result behaviour can be pinned for either kernel; open the gate
    /// before dropping the pool.
    fn new_gated_kernel(
        threads: usize,
        shape: ExpertShape,
        kernel: ExpertKernel,
    ) -> (CpuPool, Gate) {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let pool = Self::build(
            threads,
            shape,
            kernel,
            ExpertActivation::Swiglu,
            Some(gate.clone()),
        )
        .expect("gated test pool");
        (pool, Gate { inner: gate })
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuPool, ExpertJob, ExpertKernel, MappedRegion, PoolError};
    use crate::kernels::expert_cpu::{
        ExpertCpuError, ExpertScratch, ExpertShape, ExpertSlices, Q4K_BLOCK_BYTES,
        Q4K_BLOCK_VALUES, expert_forward,
    };
    use crate::kernels::expert_cpu_q8g::{
        ExpertScratchQ8g, Q8QuantPolicy, expert_forward_q8g_with_activation_and_policy,
    };
    use crate::kernels::expert_cpu_q8k::{DotBackend, ExpertScratchQ8k, expert_forward_q8k};
    use crate::weights::GgufType;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// The real Qwen3.6 expert shape as a test input (the pool hard-codes nothing).
    const REAL: ExpertShape = ExpertShape {
        hidden: 2048,
        inter: 512,
    };
    /// Generous timeout, reached only if something is broken.
    const LONG: Duration = Duration::from_secs(60);
    /// The gated tests' short budget (a run must give up within ~50 ms).
    const SHORT: Duration = Duration::from_millis(50);

    /// Tiny deterministic LCG (Knuth MMIX constants); tests never touch the OS.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
        fn f32_between(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * (self.next() as f32 / (1u64 << 53) as f32)
        }
    }

    /// Moderate f16 scale patterns; they keep the expert outputs finite and small.
    const F16_BITS: [u16; 4] = [0x3500, 0x3c00, 0x4000, 0xbc00];

    fn random_blocks(rng: &mut Lcg, blocks: usize) -> Vec<u8> {
        let mut w = vec![0u8; blocks * Q4K_BLOCK_BYTES];
        for blk in w.as_chunks_mut::<Q4K_BLOCK_BYTES>().0 {
            blk[4..].iter_mut().for_each(|b| *b = rng.next() as u8);
            let d = F16_BITS[(rng.next() % 4) as usize].to_le_bytes();
            blk[0..2].copy_from_slice(&d);
            blk[2..4].copy_from_slice(&d);
        }
        w
    }

    /// Byte length of a `rows x cols` Q4_K slice: the task's formula.
    fn slice_len(rows: usize, cols: usize) -> usize {
        rows * cols / Q4K_BLOCK_VALUES * Q4K_BLOCK_BYTES
    }

    /// `n` experts in one region: expert j is [gate | up | down], adjacent in order.
    fn expert_region(rng: &mut Lcg, shape: ExpertShape, n: usize) -> Vec<u8> {
        let side = shape.inter * shape.hidden / Q4K_BLOCK_VALUES;
        let down = shape.hidden * shape.inter / Q4K_BLOCK_VALUES;
        let mut region = Vec::new();
        for _ in 0..n {
            region.extend(random_blocks(rng, side));
            region.extend(random_blocks(rng, side));
            region.extend(random_blocks(rng, down));
        }
        region
    }

    fn jobs_over(region: &Arc<Vec<u8>>, shape: ExpertShape, weights: &[f32]) -> Vec<ExpertJob> {
        let region: Arc<dyn MappedRegion> = region.clone();
        let side = slice_len(shape.inter, shape.hidden);
        let stride = 3 * side;
        let mut jobs = Vec::with_capacity(weights.len());
        for (j, &weight) in weights.iter().enumerate() {
            let at = j * stride;
            jobs.push(ExpertJob {
                quant: [GgufType::Q4K; 3],
                region: region.clone(),
                gate: at..at + side,
                up: at + side..at + 2 * side,
                down: at + 2 * side..at + stride,
                weight,
            });
        }
        jobs
    }

    /// Serial reference: the pool's contract on the calling thread, visiting the
    /// experts in `order` (position -> expert index), one scratch like a worker.
    fn serial_sum(jobs: &[ExpertJob], order: &[usize], hidden: &[f32]) -> Vec<f32> {
        let mut scratch = ExpertScratch::new(REAL);
        let mut out = vec![0.0; REAL.hidden];
        let mut sum = vec![0.0; REAL.hidden];
        for &e in order {
            let job = &jobs[e];
            let bytes = job.region.bytes();
            let slices = ExpertSlices {
                gate: &bytes[job.gate.clone()],
                up: &bytes[job.up.clone()],
                down: &bytes[job.down.clone()],
            };
            expert_forward(REAL, &slices, hidden, &mut scratch, &mut out).unwrap();
            sum.iter_mut()
                .zip(&out)
                .for_each(|(s, v)| *s += job.weight * v);
        }
        sum
    }

    fn setup(rng: &mut Lcg, n: usize, wlo: f32, whi: f32) -> (Arc<Vec<u8>>, Vec<f32>, Vec<f32>) {
        let region = Arc::new(expert_region(rng, REAL, n));
        let hidden = (0..REAL.hidden)
            .map(|_| rng.f32_between(-1.0, 1.0))
            .collect();
        let weights: Vec<f32> = (0..n).map(|_| rng.f32_between(wlo, whi)).collect();
        (region, hidden, weights)
    }

    /// The bits of a row: the pool's contract is exact bits, not a tolerance.
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn assert_same_bits(got: &[f32], want: &[f32]) {
        assert_eq!(bits(got), bits(want));
    }

    #[test]
    fn a_region_is_any_shared_byte_source() {
        // The blanket impl covers Vec<u8> and Arc<Vec<u8>> (the in-memory stand-in
        // for a mapping); bytes() reads through AsRef without copying.
        let v = vec![7u8, 8, 9];
        assert_eq!(MappedRegion::bytes(&v), &[7u8, 8, 9][..]);
        let arc: Arc<dyn MappedRegion> = Arc::new(vec![7u8, 8, 9]);
        assert_eq!(arc.bytes(), &[7u8, 8, 9][..]);
        // The error type stays comparable, so callers can match on it exactly.
        assert_eq!(
            PoolError::Expert {
                job: 2,
                error: ExpertCpuError::BadShape(String::from("no")),
            },
            PoolError::Expert {
                job: 2,
                error: ExpertCpuError::BadShape(String::from("no")),
            }
        );
        assert_ne!(
            PoolError::WorkerLost,
            PoolError::Timeout {
                waited_ms: 0,
                pending: 0
            }
        );
    }

    #[test]
    fn cpu_pool_returns_none_for_no_jobs() {
        let shape = ExpertShape {
            hidden: 2048,
            inter: 512,
        };
        let pool = CpuPool::new(3, shape).unwrap();
        assert_eq!(
            pool.run_layer(Vec::new(), &[], Duration::from_secs(5)),
            Ok(None)
        );
    }

    #[test]
    fn cpu_pool_takes_no_device_types() {
        // A compile-level check by construction: the needles are assembled at run
        // time, so their text cannot appear in this file except through this test,
        // and any other mention of them fails here.
        let src = include_str!("cpu_pool.rs");
        for needle in [format!("kernels::{}", "cuda"), format!("{}Context", "Cuda")] {
            assert!(
                !src.contains(&needle),
                "cpu_pool.rs must not contain {needle}"
            );
        }
    }

    #[test]
    fn cpu_pool_matches_a_serial_sum_of_expert_forward() {
        let (region, hidden, weights) = setup(&mut Lcg(0x1B1E_55AD_EA7D_0001), 8, -0.5, 0.5);
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum(&jobs, &[0, 1, 2, 3, 4, 5, 6, 7], &hidden);
        let pool = CpuPool::new(4, REAL).unwrap();
        let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
        assert_same_bits(&got, &want);
    }

    #[test]
    fn cpu_pool_sum_is_in_job_order_and_independent_of_thread_count() {
        let (region, hidden, weights) = setup(&mut Lcg(0x00C0_FFEE_5EED_0002), 8, -0.6, 0.6);
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum(&jobs, &[0, 1, 2, 3, 4, 5, 6, 7], &hidden);
        for threads in [1, 2, 3, 8] {
            let pool = CpuPool::new(threads, REAL).unwrap();
            assert_eq!(pool.threads(), threads);
            let jobs = jobs_over(&region, REAL, &weights);
            let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
            assert_same_bits(&got, &want);
        }
        // (b) asserted: the submission order IS the sum order - reversed jobs give
        // the reversed-order reference bitwise, and for this seed the two
        // references differ somewhere (the reversal really re-orders the sum).
        let want_rev = serial_sum(&jobs, &[7, 6, 5, 4, 3, 2, 1, 0], &hidden);
        let mut rev = jobs_over(&region, REAL, &weights);
        rev.reverse();
        let pool = CpuPool::new(8, REAL).unwrap();
        let got_rev = pool.run_layer(rev, &hidden, LONG).unwrap().unwrap();
        assert_same_bits(&got_rev, &want_rev);
        assert!(bits(&want) != bits(&want_rev));
    }

    #[test]
    fn cpu_pool_rejects_bad_input_before_any_work() {
        // Each BadInput case is its own error naming its job; the valid run after
        // them proves the workers were never touched.
        let (region, hidden, weights) = setup(&mut Lcg(0xFEED_F00D_0000_0003), 3, -0.2, 0.2);
        let pool = CpuPool::new(2, REAL).unwrap();
        let cases = [
            ("range outside", hidden.clone()),
            ("wrong slice length", hidden.clone()),
            ("hidden short", hidden[..2047].to_vec()),
            ("hidden long", [hidden.as_slice(), &[0.0f32]].concat()),
            ("nan weight", hidden.clone()),
        ];
        let mut seen: Vec<String> = Vec::new();
        for (i, (name, row)) in cases.into_iter().enumerate() {
            let ws = if i == 4 {
                vec![f32::NAN, 0.3, 0.1]
            } else {
                weights.clone()
            };
            let mut jobs = jobs_over(&region, REAL, &ws);
            match i {
                0 => jobs[1].down.end = region.len() + 8,
                1 => jobs[2].up.end -= 1,
                _ => {}
            }
            let msg = match pool.run_layer(jobs, &row, LONG) {
                Err(PoolError::BadInput(msg)) => msg,
                other => panic!("{name}: expected BadInput, got {other:?}"),
            };
            assert!(!seen.contains(&msg), "{name}: error not its own: {msg}");
            seen.push(msg);
        }
        assert!(
            seen[0].contains("job 1") && seen[0].contains("down"),
            "{seen:?}"
        );
        assert!(seen[4].contains("job 0"), "{seen:?}");
        let jobs = jobs_over(&region, REAL, &weights);
        let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum(&jobs, &[0, 1, 2], &hidden);
        assert_same_bits(&got, &want);
    }

    #[test]
    fn cpu_pool_join_times_out_with_a_typed_error() {
        // Gate closed: the workers hold their jobs without computing, so a 50 ms
        // timeout fires (~50-250 ms by design; 2 s catches a stuck wait).
        let (region, hidden, weights) = setup(&mut Lcg(0xC10C_5EED_0000_0005), 8, -0.4, 0.4);
        let (pool, gate) = CpuPool::new_gated(4, REAL);
        let jobs = jobs_over(&region, REAL, &weights);
        let start = Instant::now();
        let err = pool.run_layer(jobs, &hidden, SHORT).unwrap_err();
        let wall = start.elapsed();
        assert!(wall >= Duration::from_millis(45) && wall <= Duration::from_secs(2));
        let PoolError::Timeout { waited_ms, pending } = err else {
            panic!("expected Timeout, got {err:?}")
        };
        assert!((50..1500).contains(&waited_ms), "waited {waited_ms} ms");
        assert!(pending > 0 && pending <= 8, "pending {pending}");
        gate.open(); // release the workers so Drop's join cannot block
    }

    #[test]
    fn a_timed_out_run_does_not_corrupt_the_next_run() {
        // Run 1 times out at the gate; opening it lets its late results flow into
        // the dropped channel (discarded). Run 2 must equal the reference bitwise:
        // a leaked late result would double-count an expert.
        let (region, hidden, weights) = setup(&mut Lcg(0xD1CE_C0DE_0000_0006), 8, -0.3, 0.3);
        let (pool, gate) = CpuPool::new_gated(4, REAL);
        let jobs = jobs_over(&region, REAL, &weights);
        let first = pool.run_layer(jobs, &hidden, SHORT);
        assert!(matches!(first, Err(PoolError::Timeout { .. })));
        gate.open();
        let jobs = jobs_over(&region, REAL, &weights);
        let next = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum(&jobs, &[0, 1, 2, 3, 4, 5, 6, 7], &hidden);
        assert_same_bits(&next, &want);
    }

    #[test]
    fn a_worker_error_names_the_lowest_failing_job() {
        // Choice (stated): a shape the kernel refuses - inter = 100 is not a
        // multiple of 256, so expert_forward answers BadShape for every job while
        // the slices keep the task-formula length (the pool's validation passes;
        // the failure surfaces from the kernel). All five jobs fail identically,
        // so job 0 must win whatever order they arrive in.
        let shape = ExpertShape {
            hidden: 2048,
            inter: 100,
        };
        let region = Arc::new(vec![0u8; 5 * 3 * 115_200]);
        let hidden = vec![0.25f32; 2048];
        let weights = [0.5f32, -0.5, 0.25, -0.25, 0.125];
        let pool = CpuPool::new(4, shape).unwrap();
        let jobs = jobs_over(&region, shape, &weights);
        let err = pool.run_layer(jobs, &hidden, LONG).unwrap_err();
        // The pool sizes each slice by its type before queueing, so the off-grid shape is
        // refused at the lowest job before any worker runs.
        let PoolError::BadInput(message) = err else {
            panic!("expected BadInput, got {err:?}")
        };
        assert!(
            message.starts_with("job 0:") && message.contains("block grid"),
            "{message}"
        );
    }

    #[test]
    fn drop_joins_workers_without_panicking() {
        // Create, run, drop - 50 times; every run stays bitwise correct (the pool
        // value drops at each loop-body end, joining its workers).
        let (region, hidden, weights) = setup(&mut Lcg(0xD0C7_5EED_0000_0004), 2, -0.3, 0.4);
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum(&jobs, &[0, 1], &hidden);
        for _ in 0..50 {
            let pool = CpuPool::new(2, REAL).unwrap();
            let jobs = jobs_over(&region, REAL, &weights);
            let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
            assert_same_bits(&got, &want);
        }
    }

    /// Serial reference for the Q8_K kernel: the pool's contract on the calling
    /// thread, each expert running `expert_forward_q8k` through `backend` (the
    /// f32 twin is `serial_sum`).
    fn serial_sum_q8k(
        backend: DotBackend,
        jobs: &[ExpertJob],
        order: &[usize],
        hidden: &[f32],
    ) -> Vec<f32> {
        let mut scratch = ExpertScratchQ8k::new(REAL);
        let mut out = vec![0.0; REAL.hidden];
        let mut sum = vec![0.0; REAL.hidden];
        for &e in order {
            let job = &jobs[e];
            let bytes = job.region.bytes();
            let slices = ExpertSlices {
                gate: &bytes[job.gate.clone()],
                up: &bytes[job.up.clone()],
                down: &bytes[job.down.clone()],
            };
            expert_forward_q8k(backend, REAL, &slices, hidden, &mut scratch, &mut out).unwrap();
            sum.iter_mut()
                .zip(&out)
                .for_each(|(s, v)| *s += job.weight * v);
        }
        sum
    }

    #[test]
    fn with_kernel_reports_its_kernel_and_new_is_f32() {
        let f32_pool = CpuPool::new(2, REAL).unwrap();
        assert_eq!(f32_pool.kernel(), ExpertKernel::F32);
        let explicit = CpuPool::with_kernel(2, REAL, ExpertKernel::F32).unwrap();
        assert_eq!(explicit.kernel(), ExpertKernel::F32);
        let kernel = ExpertKernel::Q8k(DotBackend::scalar());
        let pool = CpuPool::with_kernel(3, REAL, kernel).unwrap();
        assert_eq!(pool.kernel(), kernel);
        assert_eq!(pool.threads(), 3);
        assert!(matches!(
            CpuPool::with_kernel(0, REAL, kernel),
            Err(PoolError::BadInput(_))
        ));
    }

    #[test]
    fn q8k_pool_matches_a_serial_sum_of_expert_forward_q8k() {
        // The pool's order contract does not depend on the kernel: the bits equal
        // the serial ordered sum computed with `expert_forward_q8k` directly.
        let (region, hidden, weights) = setup(&mut Lcg(0x1B1E_55AD_EA7D_0007), 8, -0.5, 0.5);
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum_q8k(
            DotBackend::detect(),
            &jobs,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &hidden,
        );
        let pool = CpuPool::with_kernel(4, REAL, ExpertKernel::Q8k(DotBackend::detect())).unwrap();
        assert_eq!(pool.kernel(), ExpertKernel::Q8k(DotBackend::detect()));
        let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
        assert_same_bits(&got, &want);
    }

    /// Serial reference for the per-32 kernel (the Q8_K twin is `serial_sum_q8k`).
    fn serial_sum_q8g(
        backend: DotBackend,
        policy: Q8QuantPolicy,
        jobs: &[ExpertJob],
        order: &[usize],
        hidden: &[f32],
    ) -> Vec<f32> {
        let mut scratch = ExpertScratchQ8g::new(REAL);
        let mut out = vec![0.0; REAL.hidden];
        let mut sum = vec![0.0; REAL.hidden];
        for &e in order {
            let job = &jobs[e];
            let bytes = job.region.bytes();
            let slices = ExpertSlices {
                gate: &bytes[job.gate.clone()],
                up: &bytes[job.up.clone()],
                down: &bytes[job.down.clone()],
            };
            expert_forward_q8g_with_activation_and_policy(
                backend,
                REAL,
                &slices,
                hidden,
                super::ExpertActivation::Swiglu,
                policy,
                &mut scratch,
                &mut out,
            )
            .unwrap();
            sum.iter_mut()
                .zip(&out)
                .for_each(|(s, v)| *s += job.weight * v);
        }
        sum
    }

    #[test]
    fn q8g_pool_sum_is_independent_of_thread_count_and_backend() {
        // The per-32 kernels are bitwise equal across backends and the pool sums in job
        // order, so 1, 2, 3 and 8 threads with the scalar and the detected backend all give
        // the bits of the serial scalar reference under both quantization policies.
        let (region, hidden, weights) = setup(&mut Lcg(0x6E32_0C0A_1ED0_0009), 8, -0.5, 0.5);
        let jobs = jobs_over(&region, REAL, &weights);
        let order = [0, 1, 2, 3, 4, 5, 6, 7];
        for policy in [
            Q8QuantPolicy::LegacyFp32Scale,
            Q8QuantPolicy::RoundedFp16Scale,
        ] {
            let want = serial_sum_q8g(DotBackend::scalar(), policy, &jobs, &order, &hidden);
            for backend in [DotBackend::scalar(), DotBackend::detect()] {
                for threads in [1usize, 2, 3, 8] {
                    let kernel = ExpertKernel::Q8g(backend, policy);
                    let pool = CpuPool::with_kernel(threads, REAL, kernel).unwrap();
                    assert_eq!(pool.kernel(), kernel);
                    let jobs = jobs_over(&region, REAL, &weights);
                    let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
                    assert_same_bits(&got, &want);
                }
            }
        }
    }

    #[test]
    fn q8k_pool_sum_is_independent_of_thread_count_and_backend() {
        // The Q8_K kernels are bitwise equal across backends and the pool sums in
        // job order, so 1, 2, 3 and 8 threads with the scalar and the detected
        // backend all give the bits of the serial scalar reference.
        let (region, hidden, weights) = setup(&mut Lcg(0x7EAD_0C0A_1ED0_0008), 8, -0.5, 0.5);
        let jobs = jobs_over(&region, REAL, &weights);
        let order = [0, 1, 2, 3, 4, 5, 6, 7];
        let want = serial_sum_q8k(DotBackend::scalar(), &jobs, &order, &hidden);
        for backend in [DotBackend::scalar(), DotBackend::detect()] {
            for threads in [1usize, 2, 3, 8] {
                let kernel = ExpertKernel::Q8k(backend);
                let pool = CpuPool::with_kernel(threads, REAL, kernel).unwrap();
                let jobs = jobs_over(&region, REAL, &weights);
                let got = pool.run_layer(jobs, &hidden, LONG).unwrap().unwrap();
                assert_same_bits(&got, &want);
            }
        }
    }

    #[test]
    fn q8k_pool_is_close_to_the_f32_pool() {
        // Same jobs through both kernels. Metric: the largest element error of the
        // layer sum relative to the largest element of the f32 sum. The Q8_K path
        // quantizes the activation rows (half a step per value), so the sums differ
        // by that cost, not bitwise. Router-like positive weights, zero-mean random
        // weight bytes and activations in [-1, 1].
        let (region, hidden, weights) = setup(&mut Lcg(0x0C1E_5ED0_F32C_0009), 8, 0.05, 0.4);
        let f32_pool = CpuPool::new(4, REAL).unwrap();
        let kernel = ExpertKernel::Q8k(DotBackend::detect());
        let q8k_pool = CpuPool::with_kernel(4, REAL, kernel).unwrap();
        let want = f32_pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        let got = q8k_pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(peak > 0.0);
        // Measured 8.7e-3 on this seeded data; the bound keeps about 3x headroom.
        assert!(worst / peak <= 3e-2, "relative error {:e}", worst / peak);
    }

    #[test]
    fn q8k_pool_reports_kernel_errors_and_timeouts_like_the_f32_pool() {
        let shape = ExpertShape {
            hidden: 2048,
            inter: 100,
        };
        let kernel = ExpertKernel::Q8k(DotBackend::detect());
        let region = Arc::new(vec![0u8; 5 * 3 * 115_200]);
        let weights = [0.5f32, -0.5, 0.25, -0.25, 0.125];
        let pool = CpuPool::with_kernel(4, shape, kernel).unwrap();
        let jobs = jobs_over(&region, shape, &weights);
        let err = pool
            .run_layer(jobs, &vec![0.25f32; 2048], LONG)
            .unwrap_err();
        // The pool sizes each slice by its type before queueing, so the off-grid shape is
        // refused at the lowest job before any worker runs.
        let PoolError::BadInput(message) = err else {
            panic!("expected BadInput, got {err:?}")
        };
        assert!(
            message.starts_with("job 0:") && message.contains("block grid"),
            "{message}"
        );
        let (region, hidden, weights) = setup(&mut Lcg(0x6A7E_D8C0_0000_000A), 8, -0.3, 0.3);
        let (pool, gate) = CpuPool::new_gated_kernel(4, REAL, kernel);
        let first = pool.run_layer(jobs_over(&region, REAL, &weights), &hidden, SHORT);
        assert!(matches!(first, Err(PoolError::Timeout { .. })), "{first:?}");
        gate.open();
        let next = pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        let jobs = jobs_over(&region, REAL, &weights);
        let want = serial_sum_q8k(
            DotBackend::detect(),
            &jobs,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &hidden,
        );
        assert_same_bits(&next, &want);
    }

    #[test]
    fn start_layer_then_finish_equals_run_layer_bitwise() {
        // The caller may do other work (here: a second pool's run) between the
        // two halves; the sum is the job-order sum either way.
        let (region, hidden, weights) = setup(&mut Lcg(0x57A2_7F1E_0000_000B), 8, -0.5, 0.5);
        let kernel = ExpertKernel::Q8k(DotBackend::detect());
        let pool = CpuPool::with_kernel(4, REAL, kernel).unwrap();
        let pending = pool
            .start_layer(jobs_over(&region, REAL, &weights), &hidden)
            .unwrap()
            .expect("jobs were given");
        let other = CpuPool::new(2, REAL).unwrap();
        other
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap();
        let split = pending.finish(LONG).unwrap();
        let whole = pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        assert_same_bits(&split, &whole);
    }

    #[test]
    fn start_layer_validates_like_run_layer_and_returns_none_for_no_jobs() {
        let (region, hidden, weights) = setup(&mut Lcg(0x57A2_7F1E_0000_000C), 2, -0.5, 0.5);
        let pool = CpuPool::new(2, REAL).unwrap();
        assert!(pool.start_layer(Vec::new(), &hidden).unwrap().is_none());
        let short = &hidden[..hidden.len() - 1];
        assert!(matches!(
            pool.start_layer(jobs_over(&region, REAL, &weights), short),
            Err(PoolError::BadInput(_))
        ));
        let mut jobs = jobs_over(&region, REAL, &weights);
        jobs[1].weight = f32::NAN;
        assert!(matches!(
            pool.start_layer(jobs, &hidden),
            Err(PoolError::BadInput(_))
        ));
        // Nothing was queued by the refusals: the next run is still correct.
        let got = pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        let jobs = jobs_over(&region, REAL, &weights);
        assert_same_bits(&got, &serial_sum(&jobs, &[0, 1], &hidden));
    }

    #[test]
    fn a_pending_layer_times_out_typed_and_a_dropped_one_is_harmless() {
        let (region, hidden, weights) = setup(&mut Lcg(0x57A2_7F1E_0000_000D), 8, -0.3, 0.3);
        let (pool, gate) = CpuPool::new_gated(4, REAL);
        let pending = pool
            .start_layer(jobs_over(&region, REAL, &weights), &hidden)
            .unwrap()
            .expect("jobs were given");
        let err = pending.finish(SHORT).unwrap_err();
        assert!(matches!(err, PoolError::Timeout { .. }), "{err:?}");
        let dropped = pool
            .start_layer(jobs_over(&region, REAL, &weights), &hidden)
            .unwrap();
        drop(dropped);
        gate.open();
        let next = pool
            .run_layer(jobs_over(&region, REAL, &weights), &hidden, LONG)
            .unwrap()
            .unwrap();
        let jobs = jobs_over(&region, REAL, &weights);
        assert_same_bits(
            &next,
            &serial_sum(&jobs, &[0, 1, 2, 3, 4, 5, 6, 7], &hidden),
        );
    }
    /// The split-job lever at the pool level: two half-jobs per expert through
    /// `start_side_layer`, the down pass on the joining thread, the same weighted
    /// sum in job order — BIT-IDENTICAL to `run_layer`'s whole-expert partial on a
    /// Q8_G pool (the halves compute the same rows; the down pass is the same
    /// arithmetic on the same assembled act).
    #[test]
    fn side_layer_halves_plus_down_match_run_layer_bitwise() {
        use super::{DownJob, PendingSides, SideJob};
        use crate::kernels::expert_cpu_q8g::{Q8gRow, expert_down_q8g_with_policy};

        let mut rng = Lcg(0x5B17C0DE);
        let shape = REAL;
        let region = Arc::new(expert_region(&mut rng, shape, 3));
        let jobs = jobs_over(&region, shape, &[0.25, 0.5, 0.125]);
        let hidden: Vec<f32> = (0..shape.hidden)
            .map(|_| rng.f32_between(-0.5, 0.5))
            .collect();
        for policy in [
            Q8QuantPolicy::LegacyFp32Scale,
            Q8QuantPolicy::RoundedFp16Scale,
        ] {
            let pool =
                CpuPool::with_kernel(4, shape, ExpertKernel::Q8g(DotBackend::scalar(), policy))
                    .unwrap();

            let whole = pool
                .run_layer(
                    jobs_over(&region, shape, &[0.25, 0.5, 0.125]),
                    &hidden,
                    LONG,
                )
                .unwrap()
                .expect("three jobs");

            let side = slice_len(shape.inter, shape.hidden);
            let mid = shape.inter / 2;
            let mut sides = Vec::with_capacity(jobs.len() * 2);
            for job in &jobs {
                let half = |rows: std::ops::Range<usize>| SideJob {
                    region: job.region.clone(),
                    gate: job.gate.clone(),
                    up: job.up.clone(),
                    rows,
                };
                sides.push(half(0..mid));
                sides.push(half(mid..shape.inter));
            }
            let pending: PendingSides = pool
                .start_side_layer(sides, &hidden)
                .unwrap()
                .expect("six halves");
            let halves = pending.finish(LONG).unwrap();

            let backend = DotBackend::scalar();
            let mut qh = Q8gRow::zeros(shape.inter).unwrap();
            let mut split = vec![0.0f32; shape.hidden];
            let mut out = vec![0.0f32; shape.hidden];
            for (at, job) in jobs.iter().enumerate() {
                let mut act = halves[2 * at].clone();
                act.extend_from_slice(&halves[2 * at + 1]);
                let bytes = job.region.bytes();
                let down_only = ExpertSlices {
                    gate: &[],
                    up: &[],
                    down: &bytes[job.down.clone()],
                };
                expert_down_q8g_with_policy(
                    backend, shape, &down_only, &act, policy, &mut qh, &mut out,
                )
                .unwrap();
                for (s, &v) in split.iter_mut().zip(out.iter()) {
                    *s += job.weight * v;
                }
            }
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                split.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let _ = side; // the slice length is the same `side` the side jobs validated against

            // The SECOND round: the down halves as pool jobs, the caller only assembles —
            // bit-identical again (each half computes the same rows as `expert_down_q8g`).
            let mid_h = shape.hidden / 2;
            let mut split2 = vec![0.0f32; shape.hidden];
            let mut downs = Vec::with_capacity(jobs.len() * 2);
            for (at, job) in jobs.iter().enumerate() {
                let mut act = halves[2 * at].clone();
                act.extend_from_slice(&halves[2 * at + 1]);
                let act: Arc<[f32]> = Arc::from(act);
                let half = |rows: std::ops::Range<usize>| DownJob {
                    region: job.region.clone(),
                    down: job.down.clone(),
                    rows,
                    act: Arc::clone(&act),
                };
                downs.push(half(0..mid_h));
                downs.push(half(mid_h..shape.hidden));
            }
            let out_halves = pool
                .start_down_layer(downs)
                .unwrap()
                .expect("six down halves")
                .finish(LONG)
                .unwrap();
            for (at, job) in jobs.iter().enumerate() {
                let mut out = out_halves[2 * at].clone();
                out.extend_from_slice(&out_halves[2 * at + 1]);
                for (s, &v) in split2.iter_mut().zip(out.iter()) {
                    *s += job.weight * v;
                }
            }
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                split2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    /// A grouped job over a region slice: expert `j`'s [gate | up | down], serving
    /// `rows` with per-row weights.
    fn grouped_jobs_over(
        region: &Arc<Vec<u8>>,
        shape: ExpertShape,
        groups: &[(Vec<usize>, Vec<f32>)],
    ) -> Vec<super::GroupedExpertJob> {
        let region: Arc<dyn MappedRegion> = region.clone();
        let side = slice_len(shape.inter, shape.hidden);
        let stride = 3 * side;
        groups
            .iter()
            .enumerate()
            .map(|(j, (rows, weights))| super::GroupedExpertJob {
                region: region.clone(),
                gate: j * stride..j * stride + side,
                up: j * stride + side..j * stride + 2 * side,
                down: j * stride + 2 * side..j * stride + stride,
                quant: [GgufType::Q4K; 3],
                rows: rows.clone(),
                row_weights: weights.clone(),
            })
            .collect()
    }

    /// Serial chunk reference: the finish contract on the calling thread — jobs in
    /// job order, a job's rows in its own order, `weight * forward` accumulated into
    /// the row's slot, f32 from +0.0.
    fn serial_chunk_sum(jobs: &[super::GroupedExpertJob], block: &[f32], m: usize) -> Vec<f32> {
        let mut scratch = ExpertScratch::new(REAL);
        let mut fwd = vec![0.0; REAL.hidden];
        let mut out = vec![0.0; m * REAL.hidden];
        for job in jobs {
            let bytes = job.region.bytes();
            let slices = ExpertSlices {
                gate: &bytes[job.gate.clone()],
                up: &bytes[job.up.clone()],
                down: &bytes[job.down.clone()],
            };
            for (&row, &weight) in job.rows.iter().zip(&job.row_weights) {
                let act = &block[row * REAL.hidden..(row + 1) * REAL.hidden];
                expert_forward(REAL, &slices, act, &mut scratch, &mut fwd).unwrap();
                let slot = &mut out[row * REAL.hidden..(row + 1) * REAL.hidden];
                for (acc, value) in slot.iter_mut().zip(&fwd) {
                    *acc += weight * value;
                }
            }
        }
        out
    }

    /// A grouped job over experts the file stores in another type than Q4_K runs the typed CPU
    /// kernel, sized by its own slices, and the pool's sum equals the typed reference bit for bit.
    #[test]
    fn a_grouped_job_in_another_type_equals_the_typed_reference() {
        use crate::kernels::expert_cpu_any::{
            ExpertScratchAny, expert_forward_typed, expert_slice_bytes,
        };
        let mut rng = Lcg(0x7A11_C0DE_0000_0031);
        let quant = [GgufType::Q80; 3];
        let [gate, up, down] = expert_slice_bytes(REAL, quant).expect("the shape is on the grid");
        let stride = gate + up + down;
        // Q8_0 blocks: a finite half scale (0.0625) and arbitrary quants.
        let mut bytes = Vec::with_capacity(2 * stride);
        let mut at = 0usize;
        while bytes.len() < 2 * stride {
            if at.is_multiple_of(34) {
                bytes.extend_from_slice(&[0x00, 0x2c]);
                at += 2;
            } else {
                bytes.push((rng.f32_between(0.0, 255.0)) as u8);
                at += 1;
            }
        }
        let region: Arc<dyn MappedRegion> = Arc::new(bytes);
        let m = 3usize;
        let block: Vec<f32> = (0..m * REAL.hidden)
            .map(|_| rng.f32_between(-1.0, 1.0))
            .collect();
        let groups = [
            (vec![0usize, 2], vec![0.5f32, -0.25]),
            (vec![1, 2], vec![0.75, 0.125]),
        ];
        let jobs: Vec<super::GroupedExpertJob> = groups
            .iter()
            .enumerate()
            .map(|(j, (rows, weights))| super::GroupedExpertJob {
                region: region.clone(),
                gate: j * stride..j * stride + gate,
                up: j * stride + gate..j * stride + gate + up,
                down: j * stride + gate + up..(j + 1) * stride,
                quant,
                rows: rows.clone(),
                row_weights: weights.clone(),
            })
            .collect();
        let pool = CpuPool::new(3, REAL).unwrap();
        let got = pool
            .start_chunk_layer(jobs, &block, m)
            .unwrap()
            .unwrap()
            .finish(LONG)
            .unwrap();
        let all = region.bytes();
        let mut scratch = None::<ExpertScratchAny>;
        let mut want = vec![0.0f32; m * REAL.hidden];
        for (j, (rows, weights)) in groups.iter().enumerate() {
            let base = j * stride;
            let raw = [
                &all[base..base + gate],
                &all[base + gate..base + gate + up],
                &all[base + gate + up..base + stride],
            ];
            for (&row, &weight) in rows.iter().zip(weights) {
                let act = &block[row * REAL.hidden..(row + 1) * REAL.hidden];
                let mut fwd = vec![0.0f32; REAL.hidden];
                expert_forward_typed(REAL, quant, raw, act, &mut scratch, &mut fwd).unwrap();
                for (acc, value) in want[row * REAL.hidden..(row + 1) * REAL.hidden]
                    .iter_mut()
                    .zip(&fwd)
                {
                    *acc += weight * value;
                }
            }
        }
        assert_same_bits(&got, &want);
        // A slice of the wrong length for its own type is refused, as a Q4_K slice would be.
        let mut wrong = vec![super::GroupedExpertJob {
            region: region.clone(),
            gate: 0..gate + 1,
            up: gate..gate + up,
            down: gate + up..stride,
            quant,
            rows: vec![0],
            row_weights: vec![1.0],
        }];
        assert!(matches!(
            pool.start_chunk_layer(std::mem::take(&mut wrong), &block, m),
            Err(PoolError::BadInput(_))
        ));
    }

    /// M3.1 pin: three grouped jobs over four rows, rows 1 and 3 shared by two
    /// experts, finish BIT-IDENTICAL to the serial job-order reference whatever
    /// order the workers answer in.
    #[test]
    fn chunk_layer_matches_the_job_order_serial_reference_bitwise() {
        let mut rng = Lcg(0x1D2C_3B4A_0000_0029);
        let (region, _, _) = setup(&mut rng, 3, -0.4, 0.4);
        let m = 4usize;
        let block: Vec<f32> = (0..m * REAL.hidden)
            .map(|_| rng.f32_between(-1.0, 1.0))
            .collect();
        let groups = vec![
            (
                vec![0, 1],
                vec![rng.f32_between(-0.4, 0.4), rng.f32_between(-0.4, 0.4)],
            ),
            (
                vec![1, 3],
                vec![rng.f32_between(-0.4, 0.4), rng.f32_between(-0.4, 0.4)],
            ),
            (
                vec![3, 2],
                vec![rng.f32_between(-0.4, 0.4), rng.f32_between(-0.4, 0.4)],
            ),
        ];
        let jobs = grouped_jobs_over(&region, REAL, &groups);
        let pool = CpuPool::new(4, REAL).unwrap();
        let pending = pool.start_chunk_layer(jobs, &block, m).unwrap().unwrap();
        let got = pending.finish(LONG).unwrap();
        let want = serial_chunk_sum(&grouped_jobs_over(&region, REAL, &groups), &block, m);
        assert_eq!(got.len(), want.len());
        assert_same_bits(&got, &want);
    }

    /// M3.1 pin: start_chunk_layer's own refusals — empty jobs answer None, a
    /// short block, an out-of-range row and a non-finite weight are BadInput, and
    /// a refusal queues nothing (a clean run follows).
    #[test]
    fn start_chunk_layer_refuses_bad_shape_and_queues_nothing() {
        let mut rng = Lcg(0x2E3D_4C5B_0000_002A);
        let (region, _, _) = setup(&mut rng, 2, -0.3, 0.3);
        let m = 2usize;
        let block: Vec<f32> = (0..m * REAL.hidden)
            .map(|_| rng.f32_between(-1.0, 1.0))
            .collect();
        let pool = CpuPool::new(2, REAL).unwrap();
        assert!(
            pool.start_chunk_layer(Vec::new(), &block, m)
                .unwrap()
                .is_none()
        );
        let one_group = || grouped_jobs_over(&region, REAL, &[(vec![0, 1], vec![0.25, 0.5])]);
        let short_block: Vec<f32> = block[..REAL.hidden].to_vec();
        assert!(matches!(
            pool.start_chunk_layer(one_group(), &short_block, m),
            Err(PoolError::BadInput(_))
        ));
        let mut bad_row = one_group();
        bad_row[0].rows[1] = m;
        assert!(matches!(
            pool.start_chunk_layer(bad_row, &block, m),
            Err(PoolError::BadInput(_))
        ));
        let mut bad_weight = one_group();
        bad_weight[0].row_weights[0] = f32::NAN;
        assert!(matches!(
            pool.start_chunk_layer(bad_weight, &block, m),
            Err(PoolError::BadInput(_))
        ));
        // The refusals queued nothing: a valid run still answers.
        let pending = pool
            .start_chunk_layer(one_group(), &block, m)
            .unwrap()
            .unwrap();
        let got = pending.finish(LONG).unwrap();
        assert!(got.iter().any(|&v| v != 0.0));
    }

    /// A fake slow source: the answers of a layer arrive one by one, each within the window, the
    /// whole run far past it, as a cold first token reading its pages does.
    fn paced_layer(
        answers: usize,
        pace: Duration,
        stall_after: Option<(usize, Duration)>,
    ) -> super::PendingLayer {
        use super::{JobOutcome, PendingLayer};
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for index in 0..answers {
                if let Some((after, hang)) = stall_after
                    && index == after
                {
                    std::thread::sleep(hang);
                }
                std::thread::sleep(pace);
                if tx.send(JobOutcome::Done(index, vec![1.0, 2.0])).is_err() {
                    return;
                }
            }
        });
        PendingLayer {
            rx,
            weights: vec![1.0; answers],
            hidden: 2,
        }
    }

    #[test]
    fn a_source_that_keeps_answering_never_trips_the_watchdog() {
        // Eight answers, 100 ms apart: 800 ms in all against a 600 ms window.
        let started = Instant::now();
        let sum = paced_layer(8, Duration::from_millis(100), None)
            .finish(Duration::from_millis(600))
            .expect("every answer renews the window");
        assert!(started.elapsed() > Duration::from_millis(700));
        assert_eq!(sum, vec![8.0, 16.0]);
    }

    #[test]
    fn a_source_that_stops_answering_fails_after_the_window_by_name() {
        // Two answers, then nothing for 2.5 s against a 400 ms window.
        let started = Instant::now();
        let err = paced_layer(
            5,
            Duration::from_millis(20),
            Some((2, Duration::from_millis(2500))),
        )
        .finish(Duration::from_millis(400))
        .unwrap_err();
        let PoolError::Timeout { waited_ms, pending } = err else {
            panic!("expected Timeout, got {err:?}")
        };
        assert_eq!(pending, 3);
        assert!((390..1500).contains(&waited_ms), "waited {waited_ms} ms");
        assert!(started.elapsed() < Duration::from_millis(2000));
    }

    #[test]
    fn a_slow_chunk_that_keeps_answering_is_served_and_a_stalled_one_fails() {
        use super::{ChunkJobOutcome, PendingChunk};
        let chunk = |stall: bool| {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for index in 0..6 {
                    std::thread::sleep(Duration::from_millis(100));
                    if stall && index == 3 {
                        std::thread::sleep(Duration::from_millis(2500));
                    }
                    if tx
                        .send(ChunkJobOutcome::Done(index, vec![(0, vec![1.0, 1.0])]))
                        .is_err()
                    {
                        return;
                    }
                }
            });
            PendingChunk {
                rx,
                row_weights: vec![vec![0.5]; 6],
                m: 1,
                hidden: 2,
            }
        };
        let out = chunk(false)
            .finish(Duration::from_millis(600))
            .expect("a slow chunk that keeps answering");
        assert_eq!(out, vec![3.0, 3.0]);
        let err = chunk(true).finish(Duration::from_millis(400)).unwrap_err();
        assert!(
            matches!(err, PoolError::Timeout { pending: 3, .. }),
            "{err:?}"
        );
    }

    /// The split gate/up join: its answers arrive slowly, and a stalled one fails as a stall.
    #[test]
    fn a_slow_split_side_run_is_served_and_a_stalled_one_fails_as_a_timeout() {
        use super::{PendingSides, SideOutcome};
        let sides = |stall: bool| {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for index in 0..6 {
                    std::thread::sleep(Duration::from_millis(100));
                    if stall && index == 3 {
                        std::thread::sleep(Duration::from_millis(2500));
                    }
                    if tx
                        .send(SideOutcome::Done(index, vec![index as f32]))
                        .is_err()
                    {
                        return;
                    }
                }
            });
            PendingSides { rx, count: 6 }
        };
        let halves = sides(false)
            .finish(Duration::from_millis(600))
            .expect("a slow run that keeps answering");
        assert_eq!(halves.len(), 6);
        assert_eq!(halves[5], vec![5.0]);
        let err = sides(true).finish(Duration::from_millis(400)).unwrap_err();
        assert!(
            matches!(err, PoolError::Timeout { pending: 3, .. }),
            "a hung worker on the split path is a stall, not a lost worker: {err:?}"
        );
    }

    /// A worker that dropped its sender without answering is a lost worker, whatever the window.
    #[test]
    fn a_split_side_run_whose_senders_are_gone_is_a_lost_worker() {
        use super::PendingSides;
        let (tx, rx) = std::sync::mpsc::channel();
        drop(tx);
        let err = PendingSides { rx, count: 2 }
            .finish(Duration::from_secs(5))
            .unwrap_err();
        assert_eq!(err, PoolError::WorkerLost);
    }

    #[test]
    fn the_watchdog_counts_from_the_last_answer() {
        // Fabricated clock: no sleeping, so a loaded host cannot move it.
        let start = Instant::now();
        let mut stall = super::Stall::new(Duration::from_millis(80));
        stall.progress_at(start);
        assert_eq!(
            stall.left_at(start + Duration::from_millis(50)),
            Duration::from_millis(30)
        );
        stall.progress_at(start + Duration::from_millis(50));
        assert_eq!(
            stall.left_at(start + Duration::from_millis(100)),
            Duration::from_millis(30),
            "an answer renewed the window"
        );
        assert!(stall.left_at(start + Duration::from_millis(131)).is_zero());
    }
}
