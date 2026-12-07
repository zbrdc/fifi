//! The MiniCPM5 step over the shared walk (`family::step`).
//!
//! Every layer is a plain site. Its mixer is rotary attention with an output gate, cached as
//! f16 key and value planes. Its feed-forward is SwiGLU: dense in the leading layers, routed
//! under the biased sigmoid router with one shared expert in the rest. The step holds the
//! widths, the rows and the weights; the walk runs the shared attention, dense and routed code
//! over them.
//!
//! Every chunk runs on the attention that reads its position from the step's device words and
//! scores in f32, so a chunk takes at most [`CHUNK`] rows.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::{MiniCPM5Spec, recipe};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::project::cuda::CudaWeights;
use crate::family::step::attend::{self, At, AttendRows, ROW_ATTENTION_ROWS};
use crate::family::step::ffn;
use crate::family::step::head::{Head, HeadWeight};
use crate::family::step::layout::{AttentionSpec, StepStateLayout};
use crate::family::step::moe;
use crate::family::step::recipe::{Layer, Model, Stage, Walk};
use crate::family::step::rows::{Cuda, Device, Out, Rows, StepIo, q8};
use crate::family::step::scratch::{Alloc, Core, OnDevice, Widths};
use crate::family::step::state::State;
use crate::family::step::tail::{f32_bytes, f32_values};
use crate::family::step::walk::{self, Half};
use crate::kernels::cuda::resident::step_params::{
    OFFSET_KV_LEN, OFFSET_POS, OFFSET_STATUS, STEP_PARAMS_BYTES, StepParams, read_status,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::weights::GgufWeights;

pub(crate) const FAMILY: &str = "minicpm5";

/// The rows of one chunk: the most the f32 attention scores in one launch. The tensor-core
/// chunk attention is not wired; a prompt is fed in pieces of this many rows.
pub(crate) const CHUNK: usize = ROW_ATTENTION_ROWS;

/// The most key splits of one attention row. The decode kernel sizes its partials for it.
const MAX_SPLITS: usize = 128;

/// A recorded chunk: each stage's name with the chunk's values under it.
pub(crate) type Trace = Vec<(String, Vec<f32>)>;

/// The inverse rotary frequencies of `head_dim` under `theta`, one per turned pair, as the
/// host reference tables them.
fn rotary_freqs(theta: f32, head_dim: usize) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// The device load of `spec`: every tensor its layers name plus the output head, in the blocks
/// of the file, with each layer's query and gate merged per head. The embedding table stays
/// where the caller reads it.
pub(crate) fn load(
    ctx: &Rc<CudaContext>,
    file: &GgufWeights,
    spec: MiniCPM5Spec,
) -> Result<CudaWeights, EngError> {
    let layers = recipe::layers(spec);
    let mut names: Vec<String> = layers.iter().flat_map(Layer::tensors).collect();
    names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
    let dense = crate::family::step::recipe::dense_tensors(&layers, Some("output.weight"));
    let fuses = crate::family::step::recipe::gate_fuses(&layers, spec.head_dim as usize);
    let kv_per_cell = 2u64 * (spec.layers as u64) * spec.kv_heads * spec.head_dim * 2;
    let reserve = crate::family::step::expert_store::kv_device_reserve(
        "minicpm5",
        crate::family::mem::DEVICE.runtime_overhead_floor,
        kv_per_cell,
        spec.context.clamp(1, 2048),
    )?;
    crate::family::step::expert_store::load_planned_native_dense(
        "minicpm5",
        ctx,
        file,
        &layers,
        &names,
        &dense,
        &fuses,
        reserve,
        &["FIFI_HOST_EXPERT_BYTES"],
    )
    .map(|(loaded, _)| loaded)
}

/// The MiniCPM5 step: its weights, scratch and position-addressed cache on one CUDA stream.
pub(crate) struct MiniCPM5Step {
    spec: MiniCPM5Spec,
    layers: Vec<Layer>,
    ctx: Rc<CudaContext>,
    stream: DeviceStream,
    weights: CudaWeights,
    core: Core,
    state: State,
    attn: attend::Dims,
    inv_freq: DeviceBuffer,
    /// The widths and the scratch of the routed layers, absent for a dense-only member.
    moe: Option<(moe::Dims, moe::Scratch)>,
    /// The step's device words: position, KV length and status.
    params: DeviceBuffer,
    /// Whether the projections take their f32 routes.
    exact: Cell<bool>,
    /// Rows of the chunk in flight.
    rows: Cell<usize>,
    /// The gate and up rows of the widest feed-forward, one strided row per position, and
    /// their activation rows.
    gate_up: DeviceBuffer,
    act: DeviceBuffer,
    act_q8: DeviceBuffer,
    /// The query rows after the rotary positions.
    query: DeviceBuffer,
    /// The attention context rows before the output projection, and their q8_1 rows.
    attended: DeviceBuffer,
    attended_q8: DeviceBuffer,
    /// The attention partials of a chunk.
    part: DeviceBuffer,
    /// The stages of the chunks since [`Self::trace_next`], by the reference's stage names.
    trace: RefCell<Option<Trace>>,
}

impl MiniCPM5Step {
    /// Admits `spec` over `cells` positions on `weights` from [`load`].
    pub(crate) fn new(
        ctx: Rc<CudaContext>,
        weights: CudaWeights,
        spec: MiniCPM5Spec,
        cells: usize,
    ) -> Result<Self, EngError> {
        let layers = recipe::layers(spec);
        let (h, q) = (spec.hidden as usize, spec.q_width() as usize);
        let kv = spec.kv_width() as usize;
        let (dense, shared) = (spec.dense_inter as usize, spec.shared_inter() as usize);
        let row_shape = KvRowShape {
            heads_kv: spec.kv_heads,
            head_dim: spec.head_dim,
        };
        let layout = StepStateLayout::from_step_layers(cells, &layers, None, |_, _| {
            Ok(AttentionSpec::uniform(KvFormat::F16, row_shape, None))
        })?;
        let stream = ctx.stream()?;
        let a = OnDevice(&ctx);
        let core = Core::new(
            &a,
            Widths {
                rows: CHUNK,
                hidden: h,
                streams: 1,
                proj: 2 * q + 2 * kv,
                // No layer convolves; the placeholder keeps the plane nonzero.
                conv: h,
                read: q,
                product: [h, dense.max(shared), q].into_iter().max().unwrap_or(0),
                vocab: spec.vocab as usize,
                fixup: ctx.gemm_q_fixup_bytes()?,
            },
        )?;
        let state = State::from_layout(&a, &layout)?;
        let attn = attend::Dims {
            heads: spec.heads as usize,
            kv_heads: spec.kv_heads as usize,
            head_dim: spec.head_dim as usize,
            scale: 1.0 / (spec.head_dim as f32).sqrt(),
            eps: spec.rms_eps,
            rot_dims: spec.head_dim as usize,
            freq_base: spec.rope_theta,
            row_splits: MAX_SPLITS,
        };
        let inv_freq = ctx.upload(&f32_bytes(&rotary_freqs(
            spec.rope_theta,
            spec.head_dim as usize,
        )))?;
        let moe = (spec.leading_dense < spec.layers)
            .then(|| -> Result<_, EngError> {
                let dims = moe::Dims {
                    hidden: h,
                    inner: spec.moe_inter as usize,
                    experts: spec.experts as usize,
                    used: spec.experts_used as usize,
                    gated_shared: false,
                };
                Ok((dims, moe::Scratch::new(&a, dims, CHUNK)?))
            })
            .transpose()?;
        let floats = |count: usize| a.floats(count);
        Ok(Self {
            spec,
            layers,
            ctx: Rc::clone(&ctx),
            stream,
            weights,
            core,
            state,
            attn,
            inv_freq,
            moe,
            params: ctx.upload(&[0u8; STEP_PARAMS_BYTES])?,
            exact: Cell::new(false),
            rows: Cell::new(0),
            gate_up: floats(CHUNK * 2 * dense.max(shared))?,
            act: floats(CHUNK * dense.max(shared))?,
            act_q8: a.zeroed(q8(dense.max(shared), CHUNK))?,
            query: floats(CHUNK * q)?,
            attended: floats(CHUNK * q)?,
            attended_q8: a.zeroed(q8(q, CHUNK))?,
            part: a.zeroed(attn.row_part_bytes(CHUNK)?)?,
            trace: RefCell::new(None),
        })
    }

    /// Selects the f32 routes (`exact`) of every projection, or its quantized routes.
    #[cfg(test)]
    pub(crate) fn set_exact(&self, exact: bool) {
        self.exact.set(exact);
    }

    /// Records the stages of the chunks until [`Self::take_trace`]: the normed rows after each
    /// read, the mixer's context and output and the feed-forward's output after each branch,
    /// the residual once the mixer rows have landed in it and after the feed-forward's apply,
    /// under the host reference's stage names.
    #[cfg(test)]
    pub(crate) fn trace_next(&self) {
        self.trace.replace(Some(Vec::new()));
    }

    #[cfg(test)]
    pub(crate) fn take_trace(&self) -> Option<Trace> {
        self.trace.borrow_mut().take()
    }

    fn step_io(&self, exact: bool) -> StepIo<'_, Cuda> {
        StepIo {
            family: FAMILY,
            ctx: &self.ctx,
            stream: &self.stream,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn params_word(&self, offset: usize) -> Result<DeviceRange<'_>, EngError> {
        self.params.range(offset, 4)
    }

    fn tracing(&self) -> bool {
        self.trace.borrow().is_some()
    }

    fn record(&self, name: &str, values: Vec<f32>) {
        if let Some(stages) = self.trace.borrow_mut().as_mut() {
            stages.push((name.to_owned(), values));
        }
    }

    /// The first `count` values of `buffer`, once the stream drained.
    fn read(&self, buffer: &DeviceBuffer, count: usize) -> Result<Vec<f32>, EngError> {
        self.stream.synchronize()?;
        let mut bytes = vec![0u8; count * 4];
        buffer.read_at(&self.stream, 0, &mut bytes)?;
        Ok(f32_values(&bytes))
    }

    fn snap(&self, name: &str, buffer: &DeviceBuffer, count: usize) -> Result<(), EngError> {
        let values = self.read(buffer, count)?;
        self.record(name, values);
        Ok(())
    }

    /// [`Self::snap`] of `width` columns of each of the first `n` rows of stride `ld`.
    fn snap_columns(
        &self,
        name: &str,
        buffer: &DeviceBuffer,
        n: usize,
        ld: usize,
        col: usize,
        width: usize,
    ) -> Result<(), EngError> {
        let rows = self.read(buffer, n * ld)?;
        let values: Vec<f32> = (0..n)
            .flat_map(|r| rows[r * ld + col..r * ld + col + width].iter().copied())
            .collect();
        self.record(name, values);
        Ok(())
    }

    /// The gate and up rows of `n` rows of a feed-forward of `width`: one row of `gate | up`
    /// each, the layout the swiglu kernels read.
    fn gate_up(&self, n: usize, width: usize) -> Result<ffn::Scratch<'_, Cuda>, EngError> {
        let gu = Cuda::buffer_range(&self.gate_up, 0, n * 2 * width * 4)?;
        let half = |col_off| Out {
            dst: gu,
            ld: 2 * width,
            col_off,
        };
        let act = Rows::both(&self.act_q8, &self.act);
        Ok(ffn::Scratch {
            gate: half(0),
            up: half(width),
            act,
        })
    }

    /// Runs the f32 embedding rows of one chunk, whose first row sits at `pos0`, through every
    /// layer: 1..=[`CHUNK`] rows, each cached in every attention slot.
    pub(crate) fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError> {
        let h = self.hidden();
        if rows.is_empty() || !rows.len().is_multiple_of(h) || rows.len() / h > CHUNK {
            return Err(EngError::BadRequest(format!(
                "{FAMILY}: a chunk takes 1..={CHUNK} rows of {h} values"
            )));
        }
        let n = rows.len() / h;
        walk::check_span(FAMILY, pos0, n, self.state.rows())?;
        self.rows.set(n);
        // Enqueued behind the previous chunk's kernels: a blocking copy lands at once, and
        // that chunk's last residual write would run over it.
        self.core.resid[0].write_at_enqueue(&self.stream, 0, &f32_bytes(rows))?;
        let params = StepParams::new(0, pos0 as i32)?;
        self.params
            .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
        if self.tracing() {
            let values = self.read(&self.core.resid[0], n * h)?;
            self.record("embd", values);
        }
        walk::visits(&mut Walk(&*self), n, pos0, |_, _| Ok(()))
    }

    /// The logits of residual row `row` of the last chunk (its last row is the newest position).
    pub(crate) fn head_row(&self, row: usize) -> Result<(), EngError> {
        walk::check_head_row(FAMILY, row, self.rows.get())?;
        let io = self.step_io(self.exact.get());
        let h = self.hidden();
        let resid = self.core.resid[self.core.cur.get()].range(0, (row + 1) * h * 4)?;
        let head = Head {
            norm: Some(io.raw("output_norm.weight")?),
            eps: self.spec.rms_eps,
            weight: HeadWeight::Native(io.native("output.weight")?),
            softcap: None,
            normed: Rows::both(&self.core.normed_q8, &self.core.normed),
            logits: &self.core.logits,
        };
        head.logits(&io, resid.slice(row * h * 4, h * 4)?)
    }

    /// [`Self::head_row`], read back; a trace takes the normed row and the logits.
    #[cfg(test)]
    pub(crate) fn logits_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        self.head_row(row)?;
        if self.tracing() {
            let normed = self.read(&self.core.normed, self.hidden())?;
            self.record("final_norm", normed);
        }
        let logits = self.read(&self.core.logits, self.spec.vocab as usize)?;
        if self.tracing() {
            self.record("logits", logits.clone());
        }
        Ok(logits)
    }
}

/// What the shared device step needs from this step: the walk bounds a feed by the rows the
/// state holds and reads the status word after every chunk.
impl crate::family::step::device_step::RowsStep for MiniCPM5Step {
    const OPERATION: &'static str = "minicpm5 step";

    fn family(&self) -> &'static str {
        FAMILY
    }

    fn chunk_rows(&self) -> usize {
        CHUNK
    }

    fn hidden(&self) -> usize {
        self.spec.hidden as usize
    }

    fn vocab(&self) -> usize {
        self.spec.vocab as usize
    }

    fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError> {
        MiniCPM5Step::run(self, rows, pos0)
    }

    fn head_row(&self, row: usize) -> Result<(), EngError> {
        MiniCPM5Step::head_row(self, row)
    }

    /// The kernels of a chunk OR their faults into the step's status word, and the router into
    /// the MoE scratch's own word; a fault is the chunk's error, in the words of the status masks.
    /// The router's word is read first: every read of it clears it, so an error of the other word
    /// cannot leave a router fault latched for the next chunk. When both hold a fault, the
    /// parameter block's is the chunk's error.
    fn check_status(&self) -> Result<(), EngError> {
        let router = self.moe.as_ref().map_or(Ok(()), |(_, scratch)| {
            scratch.take_router_fault(&self.stream)
        });
        read_status(&self.stream, &self.params)?
            .error()
            .map_or(Ok(()), Err)?;
        router
    }

    fn ctx(&self) -> &Rc<CudaContext> {
        &self.ctx
    }

    fn stream(&self) -> &DeviceStream {
        &self.stream
    }

    fn core(&self) -> &Core {
        &self.core
    }

    fn state(&self) -> &State {
        &self.state
    }
}

impl Model for MiniCPM5Step {
    fn family(&self) -> &'static str {
        FAMILY
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Cuda> {
        self.step_io(exact)
    }

    fn exact(&self, _n: usize) -> bool {
        self.exact.get()
    }

    fn core(&self) -> &Core {
        &self.core
    }

    fn state(&self) -> &State {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.spec.hidden as usize
    }

    fn eps(&self) -> f32 {
        self.spec.rms_eps
    }

    fn begin(&self, _n: usize) -> Result<(), EngError> {
        self.ctx
            .step_begin(&self.stream, self.params.range(0, STEP_PARAMS_BYTES)?)
    }

    /// Every chunk reads its position and key count from the step's device words.
    fn attend(
        &self,
        _n: usize,
        _p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, Cuda>, At<'_, Cuda>), EngError> {
        let rows = AttendRows {
            input: self.core.normed_rows(),
            proj: &self.core.proj,
            query: &self.query,
            attended: Rows::both(&self.attended_q8, &self.attended),
            part: &self.part,
            inv_freq: &self.inv_freq,
            indexer: None,
            out: &self.core.mix_out,
            q8: None,
        };
        let at = At::Row {
            pos: self.params_word(OFFSET_POS)?,
            kv_len: self.params_word(OFFSET_KV_LEN)?,
            status: self.params_word(OFFSET_STATUS)?,
        };
        Ok((self.attn, rows, at))
    }

    /// The dense feed-forward of the leading layers.
    fn dense(&self, n: usize) -> Result<(ffn::Join, ffn::Scratch<'_, Cuda>), EngError> {
        Ok((
            ffn::Join::Swiglu,
            self.gate_up(n, self.spec.dense_inter as usize)?,
        ))
    }

    /// The shared expert works in the rows of the dense feed-forward.
    fn routed(
        &self,
        n: usize,
    ) -> Result<
        (
            (moe::Dims, ffn::Join),
            &moe::Scratch,
            ffn::Scratch<'_, Cuda>,
        ),
        EngError,
    > {
        let Some((dims, scratch)) = &self.moe else {
            return Err(EngError::BadRequest(format!(
                "{FAMILY}: this member has no routed layer"
            )));
        };
        let width = self.spec.shared_inter() as usize;
        let shared = self.gate_up(n, width)?;
        Ok(((*dims, ffn::Join::Swiglu), scratch, shared))
    }

    /// A trace reads the rows the stage leaves, under the reference's stage names.
    fn tap(&self, visit: usize, half: Half, stage: Stage) -> Result<(), EngError> {
        if !self.tracing() {
            return Ok(());
        }
        let (h, n) = (self.hidden(), self.rows.get());
        let layer = format!("l{visit}.");
        match stage {
            Stage::Read => {
                // A plain site adds the mixer rows inside this read's norm, in place.
                if half == Half::Forward {
                    let resid = &self.core.resid[self.core.cur.get()];
                    self.snap(&format!("{layer}resid_attn"), resid, n * h)?;
                }
                let name = match half {
                    Half::Mixer => "attn_norm",
                    Half::Forward => "ffn_norm",
                };
                self.snap(&format!("{layer}{name}"), &self.core.normed, n * h)?;
            }
            Stage::Branch => match half {
                Half::Mixer => {
                    // The projection rows still hold the query and gate per head, then k and v,
                    // as the reference emits them before the rotary positions.
                    let (q, kv) = (self.spec.q_width() as usize, self.spec.kv_width() as usize);
                    let ld = 2 * q + 2 * kv;
                    self.snap_columns(&format!("{layer}q_gate"), &self.core.proj, n, ld, 0, 2 * q)?;
                    self.snap_columns(&format!("{layer}k"), &self.core.proj, n, ld, 2 * q, kv)?;
                    self.snap_columns(
                        &format!("{layer}v"),
                        &self.core.proj,
                        n,
                        ld,
                        2 * q + kv,
                        kv,
                    )?;
                    self.snap(&format!("{layer}attn_out"), &self.attended, n * q)?;
                    self.snap(&format!("{layer}attn_proj"), &self.core.mix_out, n * h)?;
                }
                Half::Forward => {
                    self.snap(&format!("{layer}ffn_out"), &self.core.forward_out, n * h)?;
                }
            },
            Stage::Apply => {
                // A plain site's mixer apply adds nothing; its rows landed in the forward read.
                if half == Half::Forward {
                    let resid = &self.core.resid[self.core.cur.get()];
                    self.snap(&format!("{layer}out"), resid, n * h)?;
                }
            }
        }
        Ok(())
    }
}
