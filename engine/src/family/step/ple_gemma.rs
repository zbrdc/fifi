//! Shared Gemma-family per-layer input (PLE) block over existing CUDA kernels.
//!
//! Computes the token-conditioned per-layer residual block used by Bolt E4B (and any future Gemma 4
//! checkpoint with `hidden_size_per_layer_input > 0`):
//! - Before layer 0 ([`GemmaPle::begin_chunk`]): projects the scaled embedding rows `h1` through
//!   `per_layer_model_proj` into `[n, layers * dim]` and scales by `hidden^-0.5`.
//! - After each layer's post-normed feed-forward sum `r2` ([`GemmaPle::apply_layer`]): norms
//!   that layer's strided slice and gathers the per-layer token embedding row via `embed_native`.
//!   The block mixes `(ple_norm + sqrt(dim) * ple_tbl) * 2^-0.5`, gates by
//!   `gelu_tanh(r2 @ inp_gate)`, projects back to `hidden`, post-norms, adds to `r2`,
//!   and multiplies by `layer_output_scale`.
//!
//! All arithmetic reuses existing `add_rmsnorm_q8_strided`, `embed_native`, `row_scale`,
//! `row_add`, `gelu_ffn_quantized`, and `StepIo` projections with zero new kernels.

use crate::EngError;
use crate::family::step::rows::{Cuda, Norm, Out, Rows, StepIo, q8};
use crate::family::step::scratch::{Alloc, Core, OnDevice};
use crate::kernels::cuda::resident::add_rmsnorm_q8::AddNormQ8Call;
use crate::kernels::cuda::resident::embed::EmbedNativeCall;
use crate::kernels::cuda::resident::gelu_ffn::GeluFfnQ8Call;
use crate::kernels::cuda::resident::row_add::RowAddCall;
use crate::kernels::cuda::resident::row_scale::RowScaleCall;
use crate::kernels::cuda::{DeviceBuffer, DeviceRange, DeviceStream};

const PLE_GROUP: usize = 32;
/// Matches `add_rmsnorm_q8::MAX_WIDTH` and `embed::EMBED_MAX_K`.
const MAX_PLE_DIM: usize = 32_768;
/// Matches `row_scale` column limit (`1 << 22`).
const MAX_PLE_STRIDE: usize = 1 << 22;

/// Per-layer tensor names for one layer's PLE block.
#[derive(Clone, Debug)]
pub(crate) struct GemmaPleLayerNames {
    pub(crate) gate: String,
    pub(crate) proj: String,
    pub(crate) post_norm: String,
    pub(crate) table: String,
}

/// Geometry and tensor names for [`GemmaPle`].
#[derive(Clone, Debug)]
pub(crate) struct GemmaPleConfig {
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) dim: usize,
    pub(crate) vocab: usize,
    pub(crate) max_rows: usize,
    pub(crate) eps: f32,
    pub(crate) model_proj: String,
    pub(crate) model_norm: String,
    pub(crate) layer_tensors: Vec<GemmaPleLayerNames>,
}

impl GemmaPleConfig {
    /// Canonical GGUF tensor names for `layers` blocks (`blk.{i}.inp_gate/proj/post_norm/ple_token_embd`).
    pub(crate) fn canonical(
        layers: usize,
        hidden: usize,
        dim: usize,
        vocab: usize,
        max_rows: usize,
        eps: f32,
    ) -> Self {
        let layer_tensors = (0..layers)
            .map(|i| GemmaPleLayerNames {
                gate: format!("blk.{i}.inp_gate.weight"),
                proj: format!("blk.{i}.proj.weight"),
                post_norm: format!("blk.{i}.post_norm.weight"),
                table: format!("blk.{i}.ple_token_embd.weight"),
            })
            .collect();
        Self {
            layers,
            hidden,
            dim,
            vocab,
            max_rows,
            eps,
            model_proj: "per_layer_model_proj.weight".to_owned(),
            model_norm: "per_layer_proj_norm.weight".to_owned(),
            layer_tensors,
        }
    }

    pub(crate) fn check(&self, family: &str) -> Result<usize, EngError> {
        let refuse = |what: &str| EngError::BadRequest(format!("{family}: {what}"));
        if self.layers == 0 || self.hidden == 0 || self.vocab == 0 || self.max_rows == 0 {
            return Err(refuse(
                "PLE requires nonzero layers, hidden width, vocab, and max_rows",
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(refuse("PLE eps must be finite and positive"));
        }
        if !(PLE_GROUP..=MAX_PLE_DIM).contains(&self.dim) || !self.dim.is_multiple_of(PLE_GROUP) {
            return Err(refuse(&format!(
                "PLE width {} must be a multiple of {PLE_GROUP} in {PLE_GROUP}..={MAX_PLE_DIM}",
                self.dim
            )));
        }
        if self.layer_tensors.len() != self.layers {
            return Err(refuse(&format!(
                "PLE expected {} layer tensor entries, got {}",
                self.layers,
                self.layer_tensors.len()
            )));
        }
        let stride = self
            .layers
            .checked_mul(self.dim)
            .ok_or_else(|| refuse("PLE stride overflows"))?;
        if stride > MAX_PLE_STRIDE {
            return Err(refuse(&format!(
                "PLE stride {stride} exceeds row_scale limit {MAX_PLE_STRIDE}"
            )));
        }
        Ok(stride)
    }
}

/// Reusable CUDA scratch and validated config for Gemma-family per-layer inputs.
pub(crate) struct GemmaPle {
    family: &'static str,
    cfg: GemmaPleConfig,
    stride: usize,
    all: DeviceBuffer,
    scaled: DeviceBuffer,
    nrm: DeviceBuffer,
    tbl: DeviceBuffer,
    mixed: DeviceBuffer,
    proj_out: DeviceBuffer,
    q8_norm: DeviceBuffer,
    q8_mixed: DeviceBuffer,
    ids: DeviceBuffer,
}

impl GemmaPle {
    /// Validates every tensor name and shape via `io`, then allocates chunk scratch.
    pub(crate) fn new(
        family: &'static str,
        io: &StepIo<'_, Cuda>,
        cfg: GemmaPleConfig,
    ) -> Result<Self, EngError> {
        let stride = cfg.check(family)?;
        let refuse = |msg: String| EngError::BadRequest(format!("{family}: {msg}"));
        let check_native = |name: &str, k: usize, n_rows: usize| -> Result<(), EngError> {
            let w = io.native(name)?;
            if w.experts().is_some() || w.k() != k || w.n_rows() != n_rows {
                return Err(refuse(format!(
                    "PLE matrix {name} has shape ({} x {}, experts={:?}), expected ({k} x {n_rows})",
                    w.k(),
                    w.n_rows(),
                    w.experts()
                )));
            }
            Ok(())
        };
        let check_raw = |name: &str, elems: usize| -> Result<(), EngError> {
            let buf = io.raw(name)?;
            let need = elems
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| refuse(format!("PLE norm {name} size overflows")))?;
            if buf.bytes() < need {
                return Err(refuse(format!(
                    "PLE norm {name} has {} bytes, expected at least {need}",
                    buf.bytes()
                )));
            }
            Ok(())
        };

        check_native(&cfg.model_proj, cfg.hidden, stride)?;
        check_raw(&cfg.model_norm, cfg.dim)?;
        for names in &cfg.layer_tensors {
            check_native(&names.gate, cfg.hidden, cfg.dim)?;
            check_native(&names.proj, cfg.dim, cfg.hidden)?;
            check_raw(&names.post_norm, cfg.hidden)?;
            check_native(&names.table, cfg.dim, cfg.vocab)?;
            let table = io.native(&names.table)?;
            let block = table.quant().block_size();
            if !cfg.dim.is_multiple_of(block) {
                return Err(refuse(format!(
                    "PLE table {} width {} is not a multiple of {:?} block size {block}",
                    names.table,
                    cfg.dim,
                    table.quant()
                )));
            }
        }

        let max_stride = cfg
            .max_rows
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| refuse("PLE plane scratch overflows".to_owned()))?;
        let max_dim = cfg
            .max_rows
            .checked_mul(cfg.dim)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| refuse("PLE row scratch overflows".to_owned()))?;
        let max_hidden = cfg
            .max_rows
            .checked_mul(cfg.hidden)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| refuse("PLE hidden scratch overflows".to_owned()))?;
        let max_ids = cfg
            .max_rows
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| refuse("PLE id buffer overflows".to_owned()))?;
        let a = OnDevice(io.ctx);
        Ok(Self {
            family,
            stride,
            all: a.zeroed(max_stride)?,
            scaled: a.zeroed(max_stride)?,
            nrm: a.zeroed(max_dim)?,
            tbl: a.zeroed(max_dim)?,
            mixed: a.zeroed(max_dim)?,
            proj_out: a.zeroed(max_hidden)?,
            q8_norm: a.zeroed(q8(cfg.dim, cfg.max_rows))?,
            q8_mixed: a.zeroed(q8(cfg.dim, cfg.max_rows))?,
            ids: a.zeroed(max_ids)?,
            cfg,
        })
    }

    /// Validates and uploads token ids (`1..=max_rows`) for the next chunk's `embed_native` gather.
    pub(crate) fn upload_tokens(
        &self,
        stream: &DeviceStream,
        tokens: &[u32],
    ) -> Result<(), EngError> {
        if tokens.is_empty() || tokens.len() > self.cfg.max_rows {
            return Err(EngError::BadRequest(format!(
                "{}: PLE expects 1..={} token ids, got {}",
                self.family,
                self.cfg.max_rows,
                tokens.len()
            )));
        }
        let mut bytes = Vec::with_capacity(tokens.len() * size_of::<i32>());
        for &id in tokens {
            if (id as usize) >= self.cfg.vocab || i32::try_from(id).is_err() {
                return Err(EngError::BadRequest(format!(
                    "{}: PLE token id {id} is outside 0..{}",
                    self.family, self.cfg.vocab
                )));
            }
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        self.ids.write_at(stream, 0, &bytes)
    }

    /// Validated device range of the `n` uploaded `i32` token ids for `embed_native`.
    pub(crate) fn ids_range(&self, n: usize) -> Result<DeviceRange<'_>, EngError> {
        self.check_rows(n)?;
        self.ids.range(0, n * size_of::<i32>())
    }

    fn check_rows(&self, n: usize) -> Result<(), EngError> {
        if !(1..=self.cfg.max_rows).contains(&n) {
            return Err(EngError::BadRequest(format!(
                "{}: PLE row count {n} is outside 1..={}",
                self.family, self.cfg.max_rows
            )));
        }
        Ok(())
    }

    /// Projects the scaled embeddings `resid` (`[n, hidden]`) into per-layer planes and scales by
    /// `hidden^-0.5`. Called before layer 0 so every layer reads its strided slice.
    pub(crate) fn begin_chunk(
        &self,
        io: &StepIo<'_, Cuda>,
        resid: &DeviceBuffer,
        normed_q8: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        self.check_rows(n)?;
        let model_proj = io.native(&self.cfg.model_proj)?;
        let h_rows = Rows::both(normed_q8, resid);
        if io.reads_q8(model_proj, h_rows, n)
            && io.role_reads_q8("per_layer_model_proj", model_proj, n)
        {
            io.quantize(n, self.cfg.hidden, resid, None, Rows::q8(normed_q8))?;
        }
        io.project_role_into(
            "per_layer_model_proj",
            model_proj,
            h_rows,
            n,
            Out::packed(&self.all, n, self.stride)?,
        )?;
        let len = n * self.stride * size_of::<f32>();
        io.ctx.row_scale(
            io.stream,
            RowScaleCall {
                out: self.scaled.range(0, len)?,
                x: self.all.range(0, len)?,
                scale: (self.cfg.hidden as f32).recip().sqrt(),
                m: n,
                n: self.stride,
            },
        )
    }

    /// Folds layer `layer`'s PLE block onto the unscaled post-FFN residual in `core.resid[cur]`
    /// and writes the `output_scale`-multiplied layer output back into `core.resid[cur]`.
    pub(crate) fn apply_layer(
        &self,
        io: &StepIo<'_, Cuda>,
        layer: usize,
        n: usize,
        core: &Core,
        status: DeviceRange<'_>,
        output_scale: f32,
    ) -> Result<(), EngError> {
        self.check_rows(n)?;
        let names = self.cfg.layer_tensors.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("{}: PLE layer {layer} out of range", self.family))
        })?;
        let d = self.cfg.dim;
        let h = self.cfg.hidden;
        let row_bytes = n * d * size_of::<f32>();
        let hid_bytes = n * h * size_of::<f32>();
        let strided_bytes = ((n - 1) * self.stride + d) * size_of::<f32>();
        io.ctx.add_rmsnorm_q8_strided(
            io.stream,
            AddNormQ8Call {
                n: d,
                eps: self.cfg.eps,
                h: self
                    .scaled
                    .range(layer * d * size_of::<f32>(), strided_bytes)?,
                delta: None,
                weight: io
                    .raw(&self.cfg.model_norm)?
                    .slice(0, d * size_of::<f32>())?,
                norm_out: self.nrm.range(0, row_bytes)?,
                q8: self.q8_norm.range(0, q8(d, n))?,
                rows: n,
            },
            self.stride,
        )?;
        io.ctx.embed_native(
            io.stream,
            EmbedNativeCall {
                weight: io.native(&names.table)?,
                ids: self.ids.range(0, n * size_of::<i32>())?,
                x: self.tbl.range(0, row_bytes)?,
                status,
                m: n,
            },
        )?;
        io.ctx.row_scale(
            io.stream,
            RowScaleCall {
                out: self.mixed.range(0, row_bytes)?,
                x: self.tbl.range(0, row_bytes)?,
                scale: (d as f32).sqrt(),
                m: n,
                n: d,
            },
        )?;
        io.ctx.row_add(
            io.stream,
            RowAddCall {
                out: self.tbl.range(0, row_bytes)?,
                x: self.nrm.range(0, row_bytes)?,
                y: self.mixed.range(0, row_bytes)?,
                n: n * d,
                flag: None,
                fused: false,
            },
        )?;
        io.ctx.row_scale(
            io.stream,
            RowScaleCall {
                out: self.mixed.range(0, row_bytes)?,
                x: self.tbl.range(0, row_bytes)?,
                scale: std::f32::consts::SQRT_2.recip(),
                m: n,
                n: d,
            },
        )?;
        let cur = core.cur.get();
        let r2 = &core.resid[cur];
        let tmp = &core.resid[1 - cur];
        let r2_rows = Rows::both(&core.normed_q8, r2);
        let gate = io.native(&names.gate)?;
        if io.reads_q8(gate, r2_rows, n) && io.role_reads_q8("inp_gate", gate, n) {
            io.quantize(n, h, r2, None, Rows::q8(&core.normed_q8))?;
        }
        io.project_role_into("inp_gate", gate, r2_rows, n, Out::packed(&self.nrm, n, d)?)?;
        let proj = io.native(&names.proj)?;
        let mixed_rows = Rows::both(&self.q8_mixed, &self.tbl);
        // Gate `fused` on `role_reads_q8` as well as `reads_q8`: when `FIFI_CUDA_DECODE_DQ_ROLES`
        // selects `proj`, `project_role_into` reads `self.tbl` f32 rows, which `fused = true` skips.
        let fused =
            n <= 64 && io.reads_q8(proj, mixed_rows, n) && io.role_reads_q8("proj", proj, n);
        io.ctx.gelu_ffn_quantized(
            io.stream,
            GeluFfnQ8Call {
                mixed: self.tbl.range(0, row_bytes)?,
                q8: self.q8_mixed.range(0, q8(d, n))?,
                gate: self.nrm.range(0, row_bytes)?,
                up: self.mixed.range(0, row_bytes)?,
                m: n,
                n: d,
                fused,
            },
        )?;
        let proj_rows = if fused {
            Rows::q8(&self.q8_mixed)
        } else {
            mixed_rows
        };
        io.project_role_into(
            "proj",
            proj,
            proj_rows,
            n,
            Out::packed(&self.proj_out, n, h)?,
        )?;
        io.norm_f32(
            n,
            Norm {
                d: h,
                eps: self.cfg.eps,
                x: self.proj_out.range(0, hid_bytes)?,
                delta: None,
                weight: io.raw(&names.post_norm)?.slice(0, h * size_of::<f32>())?,
            },
            core.normed.range(0, hid_bytes)?,
            core.normed_q8.range(0, q8(h, n))?,
        )?;
        io.ctx.row_add(
            io.stream,
            RowAddCall {
                out: tmp.range(0, hid_bytes)?,
                x: r2.range(0, hid_bytes)?,
                y: core.normed.range(0, hid_bytes)?,
                n: n * h,
                flag: None,
                fused: false,
            },
        )?;
        io.ctx.row_scale(
            io.stream,
            RowScaleCall {
                out: r2.range(0, hid_bytes)?,
                x: tmp.range(0, hid_bytes)?,
                scale: output_scale,
                m: n,
                n: h,
            },
        )
    }
}
