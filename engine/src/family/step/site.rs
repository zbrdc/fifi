//! The residual sites of a visit: how a branch reads its input rows and how its output returns
//! to the residual.
//!
//! A plain site adds the branch to the residual rows ([`add`]). A routed site keeps two streams per
//! row, `[a || b]`. A router reads both streams and writes the branch input and a route cell
//! ([`Routed::route`]). The branch output merges back into both streams by that cell
//! ([`Routed::merge`]). The residual row is their mean ([`Routed::mean`]). A mixed site keeps four
//! streams per row as the residual itself. The read mixes them into the branch input
//! ([`Mixed::read`]). The apply mixes the streams and adds the branch output to each
//! ([`Mixed::apply`]). Every call takes the row count of the chunk. One row is a decode step.

use super::rows::{DefaultDevice, Device, StepIo};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::rows::{HyperDtype, HyperSiteRead, HyperSiteShape};
#[cfg(feature = "native-cuda")]
use super::rows::{Norm, q8};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::block_ops::BlockOp;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::hyper::{HyperMixApplyCall, HyperShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::mhc_route::{MhcAverageCall, MhcMergeCall, MhcRouteCall};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::pack_rows::{PackRowsCall, PackSegment};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::router::{RouterLogitsCall, RouterShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{DeviceBuffer, DeviceRange};

const F32: usize = size_of::<f32>();

/// Rows of one `pack_rows` launch.
#[cfg(feature = "native-cuda")]
const PACK_ROWS: usize = 16;

/// Logits of one router row.
#[cfg(feature = "native-cuda")]
const ROUTER_LOGITS: usize = 8;

/// Floats of one route cell.
#[cfg(feature = "native-cuda")]
const ROUTE_CELL: usize = 6;

/// Streams of one mixed-site row.
pub(crate) const MIXED: usize = 4;

#[cfg(feature = "native-cuda")]
fn floats(buffer: &DeviceBuffer, at: usize, len: usize) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(at * F32, len * F32)
}

/// `out = x + y` over `len` floats: the plain residual add. `out` is not `x`.
pub(crate) fn add<D: Device>(
    io: &StepIo<'_, D>,
    out: D::Range<'_>,
    x: D::Range<'_>,
    y: D::Range<'_>,
    len: usize,
) -> Result<(), EngError> {
    D::row_add(io, out, x, y, len)
}

/// The two-stream routed site of a model and the buffers it works in.
#[cfg(feature = "native-cuda")]
pub(crate) struct Routed<'a> {
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    pub(crate) pre_scale: f32,
    pub(crate) iterations: usize,
    pub(crate) fixed_identity: bool,
    /// Unit norm weights, two `hidden` wide.
    pub(crate) ones: &'a DeviceBuffer,
    /// The `[a || b]` rows.
    pub(crate) streams: &'a DeviceBuffer,
    /// Scratch: the unit-RMS `[a || b]` rows and their q8_1 rows.
    pub(crate) normed: &'a DeviceBuffer,
    pub(crate) normed_q8: &'a DeviceBuffer,
    pub(crate) logits: &'a DeviceBuffer,
    /// The branch input rows a route writes. It may be `normed`: the router reads those
    /// rows by the time the input lands.
    pub(crate) input: &'a DeviceBuffer,
    pub(crate) cell: &'a DeviceBuffer,
}

#[cfg(feature = "native-cuda")]
impl Routed<'_> {
    /// The a and b halves of `n` stream rows.
    fn halves(&self, n: usize) -> Result<(DeviceRange<'_>, DeviceRange<'_>), EngError> {
        let h = self.hidden;
        let tail = (n - 1) * 2 * h + h;
        Ok((
            floats(self.streams, 0, tail)?,
            floats(self.streams, h, tail)?,
        ))
    }

    /// Both streams of `n` rows initially equal the residual rows `cur`.
    pub(crate) fn fork(
        &self,
        io: &StepIo<'_>,
        cur: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        let h = self.hidden;
        for at in (0..n).step_by(PACK_ROWS) {
            let rows = (n - at).min(PACK_ROWS);
            let src = floats(cur, at * h, rows * h)?;
            let segment = |dst_off| PackSegment { src, n: h, dst_off };
            io.ctx.pack_rows(
                io.stream,
                PackRowsCall {
                    m: rows,
                    ld: 2 * h,
                    dst: floats(self.streams, at * 2 * h, rows * 2 * h)?,
                    segments: vec![segment(0), segment(h)],
                },
            )?;
        }
        Ok(())
    }

    /// One router pass over `n` rows. It computes the unit-RMS norm of every `[a || b]` row
    /// and the router logits from the raw f32 matrix `weight`. It then runs the routing kernel,
    /// which folds `bias` into the logits. The branch input lands in `input`.
    pub(crate) fn route(
        &self,
        io: &StepIo<'_>,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        let h = self.hidden;
        io.norm(
            n,
            Norm {
                d: 2 * h,
                eps: self.eps,
                x: floats(self.streams, 0, n * 2 * h)?,
                delta: None,
                weight: floats(self.ones, 0, 2 * h)?,
            },
            floats(self.normed, 0, n * 2 * h)?,
            self.normed_q8.range(0, q8(2 * h, n))?,
        )?;
        io.ctx.router_logits_rows(
            io.stream,
            RouterLogitsCall {
                shape: RouterShape {
                    m: n,
                    hidden: 2 * h,
                    n_expert: ROUTER_LOGITS,
                    top_k: 1,
                },
                x: floats(self.normed, 0, n * 2 * h)?,
                w: floats(weight, 0, ROUTER_LOGITS * 2 * h)?,
                logits: floats(self.logits, 0, n * ROUTER_LOGITS)?,
            },
        )?;
        let (a, b) = self.halves(n)?;
        io.ctx.mhc_route(
            io.stream,
            MhcRouteCall {
                hidden: h,
                rows: n,
                ld_ab: 2 * h,
                pre_scale: self.pre_scale,
                iterations: self.iterations,
                fixed_identity: self.fixed_identity,
                logits: floats(self.logits, 0, n * ROUTER_LOGITS)?,
                bias: Some(floats(bias, 0, ROUTER_LOGITS)?),
                a,
                b,
                input: floats(self.input, 0, n * h)?,
                route: floats(self.cell, 0, n * ROUTE_CELL)?,
            },
        )
    }

    /// The `n` branch output rows of `branch` merge into both streams by the last route.
    pub(crate) fn merge(
        &self,
        io: &StepIo<'_>,
        branch: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        let (a, b) = self.halves(n)?;
        io.ctx.mhc_merge(
            io.stream,
            MhcMergeCall {
                hidden: self.hidden,
                rows: n,
                ld_ab: 2 * self.hidden,
                a,
                b,
                branch: floats(branch, 0, n * self.hidden)?,
                route: floats(self.cell, 0, n * ROUTE_CELL)?,
            },
        )
    }

    /// The residual rows `out` become the mean of both streams.
    pub(crate) fn mean(
        &self,
        io: &StepIo<'_>,
        out: DeviceRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        let (a, b) = self.halves(n)?;
        io.ctx.mhc_average(
            io.stream,
            MhcAverageCall {
                hidden: self.hidden,
                rows: n,
                ld_ab: 2 * self.hidden,
                a,
                b,
                out,
            },
        )
    }
}

/// The mixed site of a model: its constants and the rows a read leaves for the branch and for
/// the matching apply.
pub(crate) struct Mixed<'a, D: Device = DefaultDevice> {
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    pub(crate) magnitude: f32,
    /// The branch input rows a read writes.
    pub(crate) input: &'a D::Buffer,
    /// The post weights and the stream-mixing matrix of every row.
    pub(crate) post: &'a D::Buffer,
    pub(crate) comb: &'a D::Buffer,
}

/// The raw tensors of one mixed site.
pub(crate) struct MixWeights<'a, D: Device = DefaultDevice> {
    pub(crate) mix: D::Range<'a>,
    pub(crate) mix_dtype: super::rows::HalfDtype,
    pub(crate) base: D::Range<'a>,
    pub(crate) scale: D::Range<'a>,
}

impl<D: Device> Mixed<'_, D> {
    /// The read of `n` rows of the four-stream residual `resid`.
    pub(crate) fn read(
        &self,
        io: &StepIo<'_, D>,
        weights: MixWeights<'_, D>,
        resid: &D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        D::hc_read(
            io,
            n,
            self.hidden,
            self.eps,
            self.magnitude,
            weights.mix_dtype,
            D::buffer_range(resid, 0, n * MIXED * self.hidden * F32)?,
            weights.mix,
            weights.base,
            weights.scale,
            D::buffer_range(self.input, 0, n * self.hidden * F32)?,
            D::buffer_range(self.post, 0, n * MIXED * F32)?,
            D::buffer_range(self.comb, 0, n * MIXED * MIXED * F32)?,
        )
    }

    /// The stream update after the branch: `out = comb * resid + post * branch`.
    pub(crate) fn apply(
        &self,
        io: &StepIo<'_, D>,
        resid: &D::Buffer,
        out: &D::Buffer,
        branch: &D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        D::hyper_mix_apply(
            io,
            n,
            MIXED,
            self.hidden,
            D::buffer_range(resid, 0, n * MIXED * self.hidden * F32)?,
            D::buffer_range(out, 0, n * MIXED * self.hidden * F32)?,
            D::buffer_range(self.comb, 0, n * MIXED * MIXED * F32)?,
            D::buffer_range(self.post, 0, n * MIXED * F32)?,
            D::buffer_range(branch, 0, n * self.hidden * F32)?,
        )
    }
}

/// Collapses the four streams of residual row `row` into their mean row in `out`.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "called by macOS native-metal MetalStepRunner and metal_tests; CUDA head collapse uses hc_mean_rows directly"
    )
)]
pub(crate) fn hc_mean_row<D: Device>(
    io: &StepIo<'_, D>,
    row: usize,
    hidden: usize,
    resid: &D::Buffer,
    out: &D::Buffer,
) -> Result<(), EngError> {
    D::hc_mean_row(io, row, hidden, resid, out)
}

/// Quantizes `n` `h`-wide `f32` site-input rows into `q8_out` with checked byte math.
#[cfg(feature = "native-cuda")]
pub(crate) fn quantize_site_input(
    io: &StepIo<'_>,
    input: &DeviceBuffer,
    q8_out: &DeviceBuffer,
    h: usize,
    n: usize,
) -> Result<(), EngError> {
    let f32_bytes = n
        .checked_mul(h)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| {
            EngError::BadRequest(format!("{}: site input byte count overflows", io.family))
        })?;
    let q8_bytes = q8_1_bytes(h, n).ok_or_else(|| {
        EngError::BadRequest(format!("{}: site q8_1 byte count overflows", io.family))
    })?;
    io.ctx.quantize_q8_1_rows(
        io.stream,
        QuantizeCall {
            x: input.range(0, f32_bytes)?,
            y: q8_out.range(0, q8_bytes)?,
            k: h,
            ncols: n,
        },
    )
}

/// Static specification of a gated multi-stream residual site and its final head read.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Debug)]
pub(crate) struct GatedSpec {
    pub(crate) branches: usize,
    pub(crate) rank: usize,
    /// `[norm, down, up]` tensor names for the final head site read (`inject: None`).
    pub(crate) head_names: [String; 3],
    /// Weight encoding for `[Mixer, Forward, Head]`.
    pub(crate) dtypes: [HyperDtype; 3],
    /// Optional per-visit `[Mixer, Forward]` overrides. Empty falls back to `dtypes[half]`.
    pub(crate) layer_dtypes: Vec<[HyperDtype; 2]>,
}

#[cfg(feature = "native-cuda")]
impl GatedSpec {
    /// Checks non-zero geometry and returns `branches * hidden`.
    pub(crate) fn validate(&self, hidden: usize) -> Result<usize, EngError> {
        if hidden == 0 || self.branches == 0 || self.rank == 0 {
            return Err(EngError::BadRequest(format!(
                "gated site requires positive hidden ({hidden}), branches ({}), and rank ({})",
                self.branches, self.rank
            )));
        }
        self.branches
            .checked_mul(hidden)
            .ok_or_else(|| EngError::BadRequest("gated site width overflows".to_owned()))
    }

    /// Checks geometry and non-empty `layer_dtypes` length against `layer_count`.
    pub(crate) fn validate_for_layers(
        &self,
        hidden: usize,
        layer_count: usize,
    ) -> Result<usize, EngError> {
        let width = self.validate(hidden)?;
        if !self.layer_dtypes.is_empty() && self.layer_dtypes.len() != layer_count {
            return Err(EngError::BadRequest(format!(
                "gated site layer_dtypes length {} does not match {layer_count} visits",
                self.layer_dtypes.len()
            )));
        }
        Ok(width)
    }

    /// Builds a [`Gated`] view over `core.normed` and `rows`.
    pub(crate) fn site<'a>(
        &self,
        family: &str,
        hidden: usize,
        eps: f32,
        core: &'a super::scratch::Core,
        rows: Option<&'a super::scratch::LoopStepGatedRows>,
    ) -> Result<Gated<'a>, EngError> {
        let rows = rows
            .ok_or_else(|| EngError::BadRequest(format!("{family}: missing gated site scratch")))?;
        Ok(Gated {
            branches: self.branches,
            hidden,
            rank: self.rank,
            eps,
            input: &core.normed,
            gate: &rows.gate,
            normed: &rows.normed,
            low: &rows.low,
            mix: &rows.mix,
        })
    }

    /// Weight encoding for `half` using the uniform fallback table.
    pub(crate) fn dtype(&self, half: super::walk::Half) -> HyperDtype {
        self.dtypes[half as usize]
    }

    /// Weight encoding for `half` at logical visit `visit`.
    pub(crate) fn dtype_at(
        &self,
        visit: usize,
        half: super::walk::Half,
    ) -> Result<HyperDtype, EngError> {
        if self.layer_dtypes.is_empty() {
            return Ok(self.dtypes[half as usize]);
        }
        self.layer_dtypes
            .get(visit)
            .map(|pair| pair[half as usize])
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "gated site layer_dtypes length {} has no entry for visit {visit}",
                    self.layer_dtypes.len()
                ))
            })
    }
}

/// Resolves an optional [`StaticHyperSpec`] into a [`StaticHyper`] view and rejects an absent spec.
#[cfg(feature = "native-cuda")]
pub(crate) fn static_hyper_site_opt<'a>(
    spec: Option<&StaticHyperSpec>,
    family: &str,
    hidden: usize,
    eps: f32,
    core: &'a super::scratch::Core,
) -> Result<StaticHyper<'a>, EngError> {
    let spec = spec
        .ok_or_else(|| EngError::BadRequest(format!("{family}: missing static-hyper site spec")))?;
    Ok(spec.site(hidden, eps, core))
}

/// Reads a pre-mixer static-hyper shortcut row into `shortcut_dst`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_static_hyper_shortcut_opt(
    io: &StepIo<'_>,
    spec: Option<&StaticHyperSpec>,
    shortcut_dst: Option<&DeviceBuffer>,
    hidden: usize,
    eps: f32,
    read_w: &str,
    norm_w: &str,
    cur: &DeviceBuffer,
    n: usize,
) -> Result<(), EngError> {
    let spec = spec.ok_or_else(|| {
        EngError::BadRequest(format!("{}: missing static-hyper site spec", io.family))
    })?;
    let dst = shortcut_dst.ok_or_else(|| {
        EngError::BadRequest(format!("{}: missing static-hyper shortcut", io.family))
    })?;
    let sh = StaticHyper {
        branches: spec.branches,
        hidden,
        eps,
        input: dst,
    };
    sh.read(io, io.raw(read_w)?, Some(io.raw(norm_w)?), cur, n)
}

/// Resolves an optional [`GatedSpec`] into a [`Gated`] view and rejects an absent spec.
#[cfg(feature = "native-cuda")]
pub(crate) fn gated_site_opt<'a>(
    spec: Option<&GatedSpec>,
    family: &str,
    hidden: usize,
    eps: f32,
    core: &'a super::scratch::Core,
    rows: Option<&'a super::scratch::LoopStepGatedRows>,
) -> Result<Gated<'a>, EngError> {
    let spec = spec.ok_or_else(|| {
        EngError::BadRequest(format!("{family}: this step has no gated residual site"))
    })?;
    spec.site(family, hidden, eps, core, rows)
}

/// Resolves the [`HyperDtype`] for `half` on an optional [`GatedSpec`] and rejects an absent spec.
#[cfg(feature = "native-cuda")]
pub(crate) fn gated_dtype_opt(
    spec: Option<&GatedSpec>,
    family: &str,
    half: super::walk::Half,
) -> Result<HyperDtype, EngError> {
    spec.map(|s| s.dtype(half)).ok_or_else(|| {
        EngError::BadRequest(format!("{family}: this step has no gated residual site"))
    })
}

/// Resolves the [`HyperDtype`] for `half` at `visit` on an optional [`GatedSpec`].
#[cfg(feature = "native-cuda")]
pub(crate) fn gated_dtype_at_opt(
    spec: Option<&GatedSpec>,
    family: &str,
    visit: usize,
    half: super::walk::Half,
) -> Result<HyperDtype, EngError> {
    let spec = spec.ok_or_else(|| {
        EngError::BadRequest(format!("{family}: this step has no gated residual site"))
    })?;
    spec.dtype_at(visit, half)
}

/// Static specification of a constant-weight multi-stream hyper-connection site and its final
/// head read (`head_read` collapses `branches` streams into one hidden row before `output_norm`).
#[cfg(feature = "native-cuda")]
#[derive(Clone, Debug)]
pub(crate) struct StaticHyperSpec {
    pub(crate) branches: usize,
    pub(crate) head_read: String,
}

#[cfg(feature = "native-cuda")]
impl StaticHyperSpec {
    /// Checks `hidden in 1..=16_384`, `branches in 1..=16`, and non-empty `head_read`, returning
    /// `branches * hidden`.
    pub(crate) fn validate(&self, hidden: usize) -> Result<usize, EngError> {
        if !(1..=16_384).contains(&hidden) || self.branches == 0 || self.branches > 16 {
            return Err(EngError::BadRequest(format!(
                "static-hyper site requires hidden in 1..=16_384 ({hidden}) and branches in 1..=16 ({})",
                self.branches
            )));
        }
        if self.head_read.is_empty() {
            return Err(EngError::BadRequest(
                "static-hyper site requires a non-empty head_read tensor name".to_owned(),
            ));
        }
        self.branches
            .checked_mul(hidden)
            .ok_or_else(|| EngError::BadRequest("static-hyper site width overflows".to_owned()))
    }

    /// Builds a [`StaticHyper`] view aliasing `core.normed`.
    pub(crate) fn site<'a>(
        &self,
        hidden: usize,
        eps: f32,
        core: &'a super::scratch::Core,
    ) -> StaticHyper<'a> {
        StaticHyper {
            branches: self.branches,
            hidden,
            eps,
            input: &core.normed,
        }
    }
}

/// Dispatches a mixed-stream head collapse, gated head read, static-hyper head read, or standard
/// `output_norm.weight` head row.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_native_head_row(
    io: &StepIo<'_>,
    mixed_rows: Option<&super::scratch::LoopStepMixedSiteRows>,
    gated_spec: Option<&GatedSpec>,
    static_hyper_spec: Option<&StaticHyperSpec>,
    output_norm: Option<&DeviceBuffer>,
    gated_rows: Option<&super::scratch::LoopStepGatedRows>,
    hidden: usize,
    eps: f32,
    head: &crate::kernels::cuda::NativeWeight,
    softcap: Option<f32>,
    core: &super::scratch::Core,
    row: usize,
) -> Result<(), EngError> {
    if let Some(ms) = mixed_rows {
        let output_norm = output_norm.ok_or_else(|| {
            EngError::BadRequest(format!("{}: missing output_norm.weight", io.family))
        })?;
        let resid = floats(&core.resid[core.cur.get()], 0, (row + 1) * MIXED * hidden)?;
        let collapsed = floats(&ms.head, 0, hidden)?;
        io.run(BlockOp::hc_mean(row, hidden, resid, collapsed)?)?;
        let head_op = super::head::Head {
            norm: Some(StepIo::whole(output_norm)?),
            eps,
            weight: super::head::HeadWeight::Native(head),
            softcap,
            normed: core.normed_rows(),
            logits: &core.logits,
        };
        return head_op.logits(io, collapsed);
    }
    if let Some(spec) = gated_spec {
        let gated = spec.site(io.family, hidden, eps, core, gated_rows)?;
        return gated_native_head_row(io, &gated, spec, head, softcap, core, row);
    }
    let output_norm = output_norm.ok_or_else(|| {
        EngError::BadRequest(format!("{}: missing output_norm.weight", io.family))
    })?;
    if let Some(spec) = static_hyper_spec {
        return static_hyper_native_head_row(
            io,
            spec,
            output_norm,
            hidden,
            eps,
            head,
            softcap,
            core,
            row,
        );
    }
    super::dormant_exec::step_native_head_row(
        io,
        output_norm,
        eps,
        head,
        softcap,
        core,
        row,
        hidden,
    )
}

/// The gated site of a model: `branches` streams of `hidden` values per row, the residual itself.
/// The read norms the streams and mixes them through the low rank into the branch input. It also
/// writes the gate of every stream. The apply adds the branch output to each stream under
/// that gate, in place. Every call takes the row count of the chunk. One row is a decode step.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) struct Gated<'a, D: Device = DefaultDevice> {
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) rank: usize,
    pub(crate) eps: f32,
    /// The branch input rows a read writes.
    pub(crate) input: &'a D::Buffer,
    /// The gate of every stream of every row.
    pub(crate) gate: &'a D::Buffer,
    /// The f32 scratch of a read: the normed streams, the low rank and the mix.
    pub(crate) normed: &'a D::Buffer,
    pub(crate) low: &'a D::Buffer,
    pub(crate) mix: &'a D::Buffer,
}

/// The raw tensors of one gated site: `norm` `[width]`, `down` `[rank][width]`, `up`
/// `[width][rank]` and, for a layer half, `inject` `[branches][width]`.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) struct GatedWeights<'a, D: Device = DefaultDevice> {
    pub(crate) dtype: HyperDtype,
    pub(crate) norm: D::Range<'a>,
    pub(crate) down: D::Range<'a>,
    pub(crate) up: D::Range<'a>,
    /// `None` for the final read of a head, which writes no gate.
    pub(crate) inject: Option<D::Range<'a>>,
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl<D: Device> Gated<'_, D> {
    fn shape(&self, n: usize) -> HyperSiteShape {
        HyperSiteShape {
            m: n,
            branches: self.branches,
            hidden: self.hidden,
            rank: self.rank,
        }
    }

    /// The read of `n` rows of the stream residual `resid`: the branch input and, with an inject
    /// projection, the gate of every stream.
    pub(crate) fn read<'r>(
        &'r self,
        io: &StepIo<'_, D>,
        weights: GatedWeights<'r, D>,
        resid: &'r D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        self.read_at(io, weights, resid, 0, n)
    }

    /// Reads `n` rows from `row_offset` in `resid`.
    pub(crate) fn read_at<'r>(
        &'r self,
        io: &StepIo<'_, D>,
        weights: GatedWeights<'r, D>,
        resid: &'r D::Buffer,
        row_offset: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let width = self
            .branches
            .checked_mul(self.hidden)
            .ok_or_else(|| EngError::BadRequest("gated site width overflows".to_owned()))?;
        let row_bytes = width
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("gated site row bytes overflow".to_owned()))?;
        let start = row_offset
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::BadRequest("gated site row offset overflows".to_owned()))?;
        let len = n
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::BadRequest("gated site input bytes overflow".to_owned()))?;
        let gated = weights.inject.is_some();
        D::hyper_read(
            io,
            HyperSiteRead {
                shape: self.shape(n),
                eps: self.eps,
                x: D::buffer_range(resid, start, len)?,
                dtype: weights.dtype,
                norm: weights.norm,
                down: weights.down,
                up: weights.up,
                inject: weights.inject,
                normed: D::buffer_range(self.normed, 0, n * width * F32)?,
                low: D::buffer_range(self.low, 0, n * self.rank * F32)?,
                mix: D::buffer_range(self.mix, 0, n * width * F32)?,
                mixed: D::buffer_range(self.input, 0, n * self.hidden * F32)?,
                gate: if gated {
                    Some(D::buffer_range(self.gate, 0, n * self.branches * F32)?)
                } else {
                    None
                },
            },
        )
    }

    /// The stream update after the branch: `stream += gate * branch`, in place.
    pub(crate) fn apply(
        &self,
        io: &StepIo<'_, D>,
        resid: &D::Buffer,
        branch: &D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        D::hyper_apply(
            io,
            self.shape(n),
            D::buffer_range(resid, 0, n * self.branches * self.hidden * F32)?,
            D::buffer_range(self.gate, 0, n * self.branches * F32)?,
            D::buffer_range(branch, 0, n * self.hidden * F32)?,
        )
    }
}

/// Runs a gated head read (`inject: None`) on residual row `row`, projects via native `head`,
/// and applies optional logit `softcap` into `core.logits`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_native_head_row(
    io: &StepIo<'_>,
    gated: &Gated<'_>,
    spec: &GatedSpec,
    head: &crate::kernels::cuda::NativeWeight,
    softcap: Option<f32>,
    core: &super::scratch::Core,
    row: usize,
) -> Result<(), EngError> {
    use super::rows::{Cuda, Device};
    if !std::ptr::eq(gated.input, &core.normed) {
        return Err(EngError::BadRequest(format!(
            "{}: gated head input must alias core.normed",
            io.family
        )));
    }
    let weights = GatedWeights {
        dtype: spec.dtypes[2],
        norm: io.raw(&spec.head_names[0])?,
        down: io.raw(&spec.head_names[1])?,
        up: io.raw(&spec.head_names[2])?,
        inject: None,
    };
    gated.read_at(io, weights, &core.resid[core.cur.get()], row, 1)?;
    if !io.exact {
        quantize_site_input(io, gated.input, &core.normed_q8, gated.hidden, 1)?;
    }
    io.project(head, core.normed_rows(), &core.logits, 1)?;
    if let Some(cap) = softcap {
        let vocab = Cuda::weight_rows(head);
        let logits = floats(&core.logits, 0, vocab)?;
        Cuda::softcap_in_place(io, logits, vocab, cap)?;
    }
    Ok(())
}

/// Static multi-stream hyper-connection site for arbitrary `branches` in `1..=16`. It collapses
/// streams with constant `read` weights (optionally applying exact `f64` RMSNorm) via
/// `BlockOp::hc_static_read_rows`. It returns branch outputs via the existing `hyper_mix_apply`
/// kernel using row-broadcast transposed `mix_t[src * branches + dst]` and `write` weights.
#[cfg(feature = "native-cuda")]
pub(crate) struct StaticHyper<'a> {
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    /// Branch input rows written by [`Self::read`] (`n * hidden` floats).
    pub(crate) input: &'a DeviceBuffer,
}

/// Runs a static-hyper head read on residual row `row`, projects via native `head`, and applies
/// optional logit `softcap` into `core.logits`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn static_hyper_native_head_row(
    io: &StepIo<'_>,
    spec: &StaticHyperSpec,
    output_norm: &DeviceBuffer,
    hidden: usize,
    eps: f32,
    head: &crate::kernels::cuda::NativeWeight,
    softcap: Option<f32>,
    core: &super::scratch::Core,
    row: usize,
) -> Result<(), EngError> {
    use super::rows::{Cuda, Device};
    let sh = spec.site(hidden, eps, core);
    sh.read_at(
        io,
        io.raw(&spec.head_read)?,
        Some(output_norm.range(0, hidden * F32)?),
        &core.resid[core.cur.get()],
        row,
        1,
    )?;
    if !io.exact {
        quantize_site_input(io, sh.input, &core.normed_q8, hidden, 1)?;
    }
    io.project(head, core.normed_rows(), &core.logits, 1)?;
    if let Some(cap) = softcap {
        let vocab = Cuda::weight_rows(head);
        let logits = floats(&core.logits, 0, vocab)?;
        Cuda::softcap_in_place(io, logits, vocab, cap)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
impl StaticHyper<'_> {
    /// Collapses `n` stream rows into `self.input` in one batched launch (`norm_w` optional).
    pub(crate) fn read(
        &self,
        io: &StepIo<'_>,
        read_w: DeviceRange<'_>,
        norm_w: Option<DeviceRange<'_>>,
        resid: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        self.read_at(io, read_w, norm_w, resid, 0, n)
    }

    /// Collapses `n` stream rows from `row_offset` into `self.input` in one batched launch.
    pub(crate) fn read_at(
        &self,
        io: &StepIo<'_>,
        read_w: DeviceRange<'_>,
        norm_w: Option<DeviceRange<'_>>,
        resid: &DeviceBuffer,
        row_offset: usize,
        n: usize,
    ) -> Result<(), EngError> {
        if n == 0 {
            return Err(EngError::BadRequest(
                "hc_static_read requires n >= 1".into(),
            ));
        }
        let width = self.branches * self.hidden;
        let start = row_offset.checked_mul(width).ok_or_else(|| {
            EngError::BadRequest("hc_static_read row_offset overflows".to_owned())
        })?;
        let elems = n
            .checked_mul(width)
            .ok_or_else(|| EngError::BadRequest("hc_static_read element count overflows".into()))?;
        let read_s = read_w.slice(0, self.branches * F32)?;
        let norm_s = match norm_w {
            Some(w) => Some(w.slice(0, self.hidden * F32)?),
            None => None,
        };
        io.run(BlockOp::hc_static_read_rows(
            n,
            self.branches,
            self.hidden,
            self.eps,
            floats(resid, start, elems)?,
            read_s,
            norm_s,
            floats(self.input, 0, n * self.hidden)?,
        )?)?;
        Ok(())
    }

    /// Mixes `n` stream rows and adds `write * branch` in one `hyper_mix_apply` launch. `mix_t`
    /// holds row-broadcast `n * branches * branches` weights (`mix_t[src * branches + dst]`).
    /// `write` holds row-broadcast `n * branches` weights. `resid` and `out` must be distinct.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &self,
        io: &StepIo<'_>,
        mix_t: DeviceRange<'_>,
        write: DeviceRange<'_>,
        resid: &DeviceBuffer,
        out: &DeviceBuffer,
        branch: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        let width = self.branches * self.hidden;
        io.ctx.hyper_mix_apply(
            io.stream,
            HyperMixApplyCall {
                shape: HyperShape {
                    m: n,
                    branches: self.branches,
                    hidden: self.hidden,
                    rank: 1,
                },
                x: floats(resid, 0, n * width)?,
                out: floats(out, 0, n * width)?,
                mix: mix_t.slice(0, n * self.branches * self.branches * F32)?,
                gate: write.slice(0, n * self.branches * F32)?,
                block: floats(branch, 0, n * self.hidden)?,
            },
        )
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::family::step::walk::Half;

    fn sample_spec(layer_dtypes: Vec<[HyperDtype; 2]>) -> GatedSpec {
        GatedSpec {
            branches: 4,
            rank: 8,
            head_names: [
                "output_hc_norm.weight".to_owned(),
                "output_hc_down.weight".to_owned(),
                "output_hc_up.weight".to_owned(),
            ],
            dtypes: [HyperDtype::F16, HyperDtype::Q80AndF16, HyperDtype::Bf16],
            layer_dtypes,
        }
    }

    #[test]
    fn gated_spec_uniform_fallback_and_per_layer_overrides() {
        let uniform = sample_spec(Vec::new());
        assert_eq!(uniform.validate_for_layers(16, 3).unwrap(), 64);
        assert_eq!(uniform.dtype_at(0, Half::Mixer).unwrap(), HyperDtype::F16);
        assert_eq!(
            uniform.dtype_at(2, Half::Forward).unwrap(),
            HyperDtype::Q80AndF16
        );
        assert_eq!(
            gated_dtype_at_opt(Some(&uniform), "qwen4", 9, Half::Mixer).unwrap(),
            HyperDtype::F16
        );

        let mixed = sample_spec(vec![
            [HyperDtype::Bf16, HyperDtype::Q80AndF16],
            [HyperDtype::F16, HyperDtype::Bf16],
        ]);
        assert_eq!(mixed.validate_for_layers(16, 2).unwrap(), 64);
        assert_eq!(mixed.dtype_at(0, Half::Mixer).unwrap(), HyperDtype::Bf16);
        assert_eq!(
            mixed.dtype_at(0, Half::Forward).unwrap(),
            HyperDtype::Q80AndF16
        );
        assert_eq!(mixed.dtype_at(1, Half::Mixer).unwrap(), HyperDtype::F16);
        assert_eq!(mixed.dtype_at(1, Half::Forward).unwrap(), HyperDtype::Bf16);
        assert_eq!(mixed.dtypes[2], HyperDtype::Bf16);
        assert!(mixed.dtype_at(2, Half::Mixer).is_err());
        assert!(mixed.validate_for_layers(16, 3).is_err());
        assert!(gated_dtype_at_opt(None, "qwen4", 0, Half::Mixer).is_err());
    }
}
