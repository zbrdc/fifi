//! The gated full-attention mixer of a visit.
//!
//! Three projections write the query with its gate, the key and the value of every row into one
//! strided row. The prep norms every head, turns the rotary positions and appends the keys and
//! values to the layer's cache; the attention reads the cache and applies the gate; an output
//! projection returns to the hidden width. One row reads its position from the device words of
//! the step, so its launches are the same for every token; a chunk takes the position of its
//! first row as a launch argument.

#[cfg(feature = "native-cuda")]
use super::rows::{Map, Out, Rows, StepIo, q8};
#[cfg(feature = "native-cuda")]
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::attn_prefill::{
    AttnKvStorage, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_Q_TILE, CpfAttnGeometry,
    CpfAttnSpan, CpfAttnSplit, cpf_attn_launch_plan,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::attn_prep_chunk::{
    AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode::{
    AttnDecodeCall, AttnShape, AttnSpan, AttnSplit, attn_part_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode_loop::{
    AttnDecodeLoopCall, AttnLoopShape, attn_loop_part_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_prep::{
    AttnPrepCall, AttnPrepShape, RopeParams, SlotMode,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{DeviceBuffer, DeviceRange, NativeWeight};

#[cfg(feature = "native-cuda")]
pub(crate) mod latent;
pub(crate) mod relative;

#[cfg(feature = "native-cuda")]
pub(crate) use super::recipe::Scoring;

#[cfg(feature = "native-cuda")]
mod rotary_impl {
    use super::*;

    impl Scoring {
        /// Resolves every tensor the scoring names, so a missing one stops a load and not a step.
        pub(crate) fn check(&self, map: &Map<'_>, dims: Option<Dims>) -> Result<(), EngError> {
            match (self, dims) {
                (Self::Rotary { stem }, Some(dims)) => resolve(map, stem, dims).map(drop),
                (Self::Rotary { .. }, None) => Err(EngError::BadRequest(format!(
                    "{}: an attention layer needs the attention widths",
                    map.family
                ))),
                (Self::Latent(names), _) => names.check(map),
                (Self::Relative, _) => Ok(()),
            }
        }
    }

    const F32: usize = size_of::<f32>();

    fn floats(buffer: &DeviceBuffer, len: usize) -> Result<DeviceRange<'_>, EngError> {
        buffer.range(0, len * F32)
    }

    fn whole(buffer: &DeviceBuffer) -> Result<DeviceRange<'_>, EngError> {
        buffer.range(0, buffer.bytes())
    }

    /// The weights and the widths of one attention layer.
    #[derive(Clone, Copy)]
    pub(crate) struct Attend<'a> {
        pub(crate) q: &'a NativeWeight,
        pub(crate) k: &'a NativeWeight,
        pub(crate) v: &'a NativeWeight,
        pub(crate) o: &'a NativeWeight,
        pub(crate) q_norm: DeviceRange<'a>,
        pub(crate) k_norm: DeviceRange<'a>,
        pub(crate) heads: usize,
        pub(crate) kv_heads: usize,
        pub(crate) head_dim: usize,
        pub(crate) scale: f32,
        pub(crate) eps: f32,
        /// The rotary positions: the turned dimensions, the base and the inverse frequencies.
        pub(crate) rot_dims: usize,
        pub(crate) freq_base: f32,
        /// The most key splits of a one-row step.
        pub(crate) row_splits: usize,
    }

    /// The widths of an attention layer and its rotary positions.
    #[derive(Clone, Copy)]
    pub(crate) struct Dims {
        pub(crate) heads: usize,
        pub(crate) kv_heads: usize,
        pub(crate) head_dim: usize,
        pub(crate) scale: f32,
        pub(crate) eps: f32,
        pub(crate) rot_dims: usize,
        pub(crate) freq_base: f32,
        pub(crate) row_splits: usize,
    }

    /// The most rows a visit takes on the attention that reads its position from the step's device
    /// words: what either of its kernels scores in one launch.
    pub(crate) const ROW_ATTENTION_ROWS: usize = {
        let (group, looped) = (
            crate::kernels::cuda::resident::attn_decode::MAX_TOKENS,
            crate::kernels::cuda::resident::attn_decode_loop::MAX_TOKENS,
        );
        if group < looped { group } else { looped }
    };

    impl Dims {
        /// The bytes of partial rows `n` rows take on the attention that reads its position from
        /// the step's device words.
        pub(crate) fn row_part_bytes(&self, n: usize) -> Result<usize, EngError> {
            match self.heads / self.kv_heads {
                4 if self.head_dim == 256 => {
                    attn_loop_part_bytes(n, self.kv_heads, self.row_splits)
                }
                _ => attn_part_bytes(n, self.kv_heads, self.head_dim, self.row_splits),
            }
        }
    }

    /// The layer of block `stem` over the tensors of `map`, under the names a GGUF gives them.
    /// The tensors of the attention layer of block `stem`, by name.
    pub(crate) fn tensors(stem: &str) -> impl Iterator<Item = String> + '_ {
        [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_q_norm",
            "attn_k_norm",
        ]
        .into_iter()
        .map(move |name| format!("{stem}.{name}.weight"))
    }

    pub(crate) fn resolve<'a>(
        map: &Map<'a>,
        stem: &str,
        dims: Dims,
    ) -> Result<Attend<'a>, EngError> {
        let native = |name: &str| map.native(&format!("{stem}.{name}.weight"));
        let raw = |name: &str| map.raw(&format!("{stem}.{name}.weight"));
        Ok(Attend {
            q: native("attn_q")?,
            k: native("attn_k")?,
            v: native("attn_v")?,
            o: native("attn_output")?,
            q_norm: raw("attn_q_norm")?,
            k_norm: raw("attn_k_norm")?,
            heads: dims.heads,
            kv_heads: dims.kv_heads,
            head_dim: dims.head_dim,
            scale: dims.scale,
            eps: dims.eps,
            rot_dims: dims.rot_dims,
            freq_base: dims.freq_base,
            row_splits: dims.row_splits,
        })
    }

    impl<'a> Attend<'a> {
        /// The quantized projections of the layer, the output last.
        #[cfg(test)]
        pub(crate) fn projections(&self) -> [&'a NativeWeight; 4] {
            [self.q, self.k, self.v, self.o]
        }
    }

    /// The rows an attention visit works in.
    #[derive(Clone, Copy)]
    pub(crate) struct AttendRows<'a> {
        /// The normed input rows.
        pub(crate) input: Rows<'a>,
        /// The strided `[query and gate | key | value]` rows.
        pub(crate) proj: &'a DeviceBuffer,
        pub(crate) query: &'a DeviceBuffer,
        /// The attention output rows before the output projection, and their q8_1 rows.
        pub(crate) attended: Rows<'a>,
        pub(crate) part: &'a DeviceBuffer,
        /// The inverse frequencies of the rotary positions, one per turned pair.
        pub(crate) inv_freq: &'a DeviceBuffer,
        /// The mixer output rows, hidden wide.
        pub(crate) out: &'a DeviceBuffer,
    }

    /// The key and value planes of one visit, `rows` rows deep.
    #[derive(Clone, Copy)]
    pub(crate) struct Cache<'a> {
        pub(crate) k: &'a DeviceBuffer,
        pub(crate) v: &'a DeviceBuffer,
        pub(crate) rows: usize,
    }

    /// Where the rows of a visit sit in the context.
    #[derive(Clone, Copy)]
    pub(crate) enum At<'a> {
        /// A few rows starting at one position: the kernels read that position and the key count
        /// from the device words of the step and report into its status word. Row `t` sits at the
        /// position plus `t` and sees the keys up to itself, so each row has the bits of a one-row
        /// step.
        Row {
            pos: DeviceRange<'a>,
            kv_len: DeviceRange<'a>,
            status: DeviceRange<'a>,
        },
        /// A chunk whose first row sits at `p0`; `sm_count` sizes its key splits.
        Chunk { p0: usize, sm_count: usize },
    }

    /// One attention visit over `n` rows.
    pub(crate) fn mix(
        io: &StepIo<'_>,
        layer: &Attend<'_>,
        rows: &AttendRows<'_>,
        cache: Cache<'_>,
        n: usize,
        at: At<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (layer.heads, layer.kv_heads, layer.head_dim);
        let (q_rows, kv_rows) = (layer.q.n_rows(), layer.k.n_rows());
        let (ld, hidden, width) = (q_rows + 2 * kv_rows, layer.o.n_rows(), hq * hd);
        let Some(attended_f32) = rows.attended.f32 else {
            return Err(EngError::BadRequest(format!(
                "{}: the attention needs f32 rows for its output",
                io.family
            )));
        };
        let proj = floats(rows.proj, n * ld)?;
        for (role, weight, col_off) in [
            ("attn_q", layer.q, 0),
            ("attn_k", layer.k, q_rows),
            ("attn_v", layer.v, q_rows + kv_rows),
        ] {
            let out = Out {
                dst: proj,
                ld,
                col_off,
            };
            io.project_role_into(role, weight, rows.input, n, out)?;
        }
        let rope = RopeParams {
            eps: layer.eps,
            rope_base: layer.freq_base,
        };
        let (q_norm, k_norm) = (
            layer.q_norm.slice(0, hd * F32)?,
            layer.k_norm.slice(0, hd * F32)?,
        );
        let inv_freq = Some(floats(rows.inv_freq, layer.rot_dims / 2)?);
        let (query, attended) = (
            floats(rows.query, n * width)?,
            floats(attended_f32, n * width)?,
        );
        let (k_cache, v_cache) = (whole(cache.k)?, whole(cache.v)?);
        match at {
            At::Row {
                pos,
                kv_len,
                status,
            } => {
                io.ctx.attn_prep(
                    io.stream,
                    AttnPrepCall {
                        shape: AttnPrepShape {
                            m: n,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                            n_rot: layer.rot_dims,
                            has_gate: true,
                            slot: SlotMode::Position,
                            rows: cache.rows,
                            ld,
                        },
                        rope,
                        admit_pos: 0,
                        proj,
                        q_norm,
                        k_norm,
                        k_cache,
                        v_cache,
                        q: query,
                        pos,
                        status,
                        inv_freq,
                    },
                )?;
                // The kernel is chosen by the query heads that share a kv head.
                match hq / hkv {
                    4 if hd == 256 => io.ctx.attn_decode_loop(
                        io.stream,
                        AttnDecodeLoopCall {
                            shape: AttnLoopShape {
                                m: n,
                                n_head: hq,
                                n_kv_head: hkv,
                                cache_rows: cache.rows,
                                ld,
                            },
                            split: AttnSplit::STAGE1,
                            scale: layer.scale,
                            q: query,
                            proj: Some(proj),
                            k_cache,
                            v_cache,
                            kv_len,
                            part: rows
                                .part
                                .range(0, attn_loop_part_bytes(n, hkv, layer.row_splits)?)?,
                            out: attended,
                        },
                    )?,
                    8 => io.ctx.attn_decode(
                        io.stream,
                        AttnDecodeCall {
                            shape: AttnShape {
                                m: n,
                                n_head: hq,
                                n_kv_head: hkv,
                                head_dim: hd,
                                cache_rows: cache.rows,
                                ld,
                            },
                            span: AttnSpan::FULL,
                            split: AttnSplit::STAGE1,
                            scale: layer.scale,
                            q: query,
                            proj: Some(proj),
                            k_cache,
                            v_cache,
                            kv_len,
                            part: rows
                                .part
                                .range(0, attn_part_bytes(n, hkv, hd, layer.row_splits)?)?,
                            out: attended,
                        },
                    )?,
                    group => {
                        return Err(EngError::BadRequest(format!(
                            "{}: no one-row attention for {group} query heads per kv head of {hd} dims",
                            io.family
                        )));
                    }
                }
            }
            At::Chunk { p0, sm_count } => {
                io.ctx.attn_prep_chunk(
                    io.stream,
                    AttnPrepChunkCall {
                        shape: AttnPrepChunkShape {
                            m: n,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                            n_rot: layer.rot_dims,
                            rows: cache.rows,
                            ld,
                            p0: p0 as i64,
                        },
                        rope,
                        proj,
                        q_norm,
                        k_norm,
                        q: query,
                        mode: PrepChunkMode::AppendFp16 { k_cache, v_cache },
                        status: None,
                        inv_freq,
                    },
                )?;
                let plan = cpf_attn_launch_plan(
                    CpfAttnGeometry {
                        m: n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                    },
                    p0 + n,
                    0,
                    sm_count,
                )?;
                io.ctx.attn_prefill(
                    io.stream,
                    AttnPrefillCall {
                        storage: AttnKvStorage::F16,
                        kv_views: None,
                        shape: AttnPrefillShape {
                            m: n,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                            cache_rows: cache.rows,
                            ld,
                            p0: p0 as i64,
                        },
                        span: CpfAttnSpan::FULL,
                        split: CpfAttnSplit {
                            max_splits: plan.max_splits,
                            min_keys: plan.min_keys,
                        },
                        q_tile: CPF_ATTN_Q_TILE,
                        scale: layer.scale,
                        q: query,
                        proj: Some(proj),
                        sinks: None,
                        k_cache,
                        v_cache,
                        part: whole(rows.part)?,
                        out: attended,
                        status: None,
                    },
                )?;
            }
        }
        if io.reads_q8(layer.o, rows.attended, n) {
            io.ctx.quantize_q8_1(
                io.stream,
                QuantizeCall {
                    x: attended,
                    y: rows.attended.q8.range(0, q8(width, n))?,
                    k: width,
                    ncols: n,
                },
            )?;
        }
        io.project_role_into(
            "attn_output",
            layer.o,
            rows.attended,
            n,
            Out::packed(rows.out, n, hidden)?,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn scoring_tensors_cover_rotary_latent_and_relative() {
            let rotary = Scoring::Rotary {
                stem: "blk.3".into(),
            };
            assert_eq!(
                rotary.tensors(),
                [
                    "blk.3.attn_q.weight",
                    "blk.3.attn_k.weight",
                    "blk.3.attn_v.weight",
                    "blk.3.attn_output.weight",
                    "blk.3.attn_q_norm.weight",
                    "blk.3.attn_k_norm.weight",
                ]
            );
            let latent = Scoring::Latent(Box::new(latent::Names {
                query_low: "ql".into(),
                query_norm: "qn".into(),
                query: "q".into(),
                latent: "kv".into(),
                latent_norm: "kvn".into(),
                gate: "g".into(),
                out: "o".into(),
            }));
            assert_eq!(latent.tensors(), ["ql", "qn", "q", "kv", "kvn", "g", "o"]);
            assert!(Scoring::Relative.tensors().is_empty());
        }
    }
}

#[cfg(feature = "native-cuda")]
pub(crate) use rotary_impl::*;
