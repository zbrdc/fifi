//! Column layout of the fused projection rows, the scalar arguments of the mixer kernels, and the
//! shapes of the mixer weights. Pure host arithmetic, derived from `StepDims`. No model number is
//! written here.
//!
//! One row of `DeltaProj` is `[qkv | z | beta | alpha]`, and one row of `AttnProj` is
//! `[per q head (q | gate) | k | v]`. The projections are separate matmuls, each writing its own
//! `rows` columns of the SAME row. That is only possible for ONE row, because a matmul writes `y`
//! as `[m][rows]`. Stage 1 therefore runs the mixers at one row. A verification window or chunked
//! prefill needs a matmul with a row stride or one concatenated weight.

use crate::family::decode_step::dense_spec::{DenseSpec, check_dense};
use crate::family::decode_step::shard::ShardTable;
use crate::family::project::cuda::WeightLayout;
use crate::family::step_dims::StepDims;
use crate::family::yarn_policy::YarnPolicy;
use crate::{
    EngError,
    family::{AttentionKind, gguf_model::Role},
};

/// Columns of `DeltaProj` and the arguments of `gdn_conv` and `gdn_delta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family) struct DeltaGeometry {
    pub(in crate::family) key_heads: usize,
    pub(in crate::family) value_heads: usize,
    /// Conv channels = q, k and v columns = rows of `attn_qkv`.
    pub(in crate::family) channels: usize,
    pub(in crate::family) z_rows: usize,
    pub(in crate::family) beta_rows: usize,
    pub(in crate::family) alpha_rows: usize,
    pub(in crate::family) z_off: usize,
    pub(in crate::family) beta_off: usize,
    pub(in crate::family) alpha_off: usize,
    /// Row length of `DeltaProj`.
    pub(in crate::family) ld: usize,
    /// Columns of the delta-rule output = k of the `ssm_out` projection.
    pub(in crate::family) value_width: usize,
    /// Length of `ssm_norm`.
    pub(in crate::family) value_dim: usize,
    /// Taps of the conv weights per channel (the causal conv kernel is fixed at 4).
    pub(in crate::family) conv_kernel: usize,
}

/// Columns of `AttnProj` and the arguments of `attn_prep` and `attn_decode`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::family) struct AttnGeometry {
    pub(in crate::family) heads_q: usize,
    pub(in crate::family) heads_kv: usize,
    pub(in crate::family) head_dim: usize,
    pub(in crate::family) n_rot: usize,
    pub(in crate::family) rope_base: f32,
    pub(in crate::family) scale: f32,
    pub(in crate::family) q_rows: usize,
    pub(in crate::family) kv_rows: usize,
    pub(in crate::family) k_off: usize,
    pub(in crate::family) v_off: usize,
    /// Row length of `AttnProj`.
    pub(in crate::family) ld: usize,
    /// Columns of the attention output = k of the `attn_output` projection.
    pub(in crate::family) q_width: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::family) struct MixerGeometry {
    pub(in crate::family) hidden: usize,
    pub(in crate::family) eps: f32,
    pub(in crate::family) delta: DeltaGeometry,
    pub(in crate::family) attn: AttnGeometry,
}

/// Taps of the causal conv kernel (`gdn_conv.h`: weights `[channels][4]`).
const CONV_TAPS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family) struct RawSpec {
    pub(in crate::family) role: Role,
    pub(in crate::family) values: usize,
}

impl MixerGeometry {
    pub(in crate::family) fn new(dims: &StepDims) -> Result<Self, EngError> {
        let shape = &dims.shape;
        let (d, a) = (&shape.delta, &shape.attn);
        if d.conv_kernel != CONV_TAPS {
            return Err(EngError::Checkpoint(format!(
                "mixer geometry: conv_kernel is {}, the causal conv kernel takes {CONV_TAPS}",
                d.conv_kernel
            )));
        }
        let channels = d.conv_dim();
        let z_rows = d.value_heads * d.value_dim;
        let z_off = channels;
        let beta_off = z_off + z_rows;
        let alpha_off = beta_off + d.value_heads;
        let delta = DeltaGeometry {
            key_heads: d.key_heads,
            value_heads: d.value_heads,
            channels,
            z_rows,
            beta_rows: d.value_heads,
            alpha_rows: d.value_heads,
            z_off,
            beta_off,
            alpha_off,
            ld: alpha_off + d.value_heads,
            value_width: z_rows,
            value_dim: d.value_dim,
            conv_kernel: d.conv_kernel,
        };
        let q_width = a.heads_q * a.head_dim;
        let q_rows = 2 * q_width;
        let kv_rows = a.heads_kv * a.head_dim;
        let attn = AttnGeometry {
            heads_q: a.heads_q,
            heads_kv: a.heads_kv,
            head_dim: a.head_dim,
            n_rot: a.rotary_dim,
            rope_base: a.theta,
            scale: (a.head_dim as f32).sqrt().recip(),
            q_rows,
            kv_rows,
            k_off: q_rows,
            v_off: q_rows + kv_rows,
            ld: q_rows + 2 * kv_rows,
            q_width,
        };
        // The fused widths of `StepPlan` come from the inventory roles; both must agree.
        if delta.ld != dims.delta_proj || attn.ld != dims.attn_proj {
            return Err(EngError::Checkpoint(format!(
                "mixer geometry: projection row lengths {} and {} differ from the plan's {} and {}",
                delta.ld, attn.ld, dims.delta_proj, dims.attn_proj
            )));
        }
        Ok(Self {
            hidden: shape.hidden,
            eps: shape.eps,
            delta,
            attn,
        })
    }

    /// The geometry of `card` of a `table`-sharded model holds every field of [`Self::new`] with
    /// the sharded widths replaced by the card's run. That run covers its key/value-head runs, its
    /// channel segments of `AttnQkv`, its query-head run, and its K/V projection rows. The
    /// replicated widths stay full: `hidden` (the residual row every card holds), `value_dim`,
    /// `head_dim`, and the RoPE facts. `heads_kv` is the CARD's own K/V head groups, because the
    /// card receives sliced cache planes. Only the gathered full row (`Slot::KRows`/`VRows`) keeps
    /// the whole shape's width. A card's projection rows (`ld`) are therefore narrower than the
    /// single-device row. Thus the plan-width check of `new` does not apply. The two
    /// table-consistency checks below replace it.
    ///
    /// The card's K/V projection rows are its slice of the full row, not a head multiple. Ops
    /// that need the absolute row index (the RoPE phase of a K row) read `table.kv_rows(card)`, not
    /// this geometry's slice length. The full new K/V row still reappears on every card through the
    /// ring gather. However, the append writes only the card's heads into its sliced cache planes.
    pub(in crate::family) fn for_card(
        dims: &StepDims,
        table: &ShardTable,
        card: usize,
    ) -> Result<Self, EngError> {
        let shape = &dims.shape;
        let (d, a) = (&shape.delta, &shape.attn);
        if d.conv_kernel != CONV_TAPS {
            return Err(EngError::Checkpoint(format!(
                "mixer geometry: conv_kernel is {}, the causal conv kernel takes {CONV_TAPS}",
                d.conv_kernel
            )));
        }
        let key_heads = table.key_heads(card)?.len();
        let value_heads = table.value_heads(card)?.len();
        let segments = table.delta_qkv_segments(card)?;
        let channels = segments.iter().map(|seg| seg.len()).sum::<usize>();
        let z_rows = value_heads * d.value_dim;
        let z_off = channels;
        let beta_off = z_off + z_rows;
        let alpha_off = beta_off + value_heads;
        let value_width = z_rows;
        if table.delta_out_cols(card)?.len() != value_width {
            return Err(EngError::Checkpoint(format!(
                "shard table: card {card} holds {} out columns for {} value-head columns",
                table.delta_out_cols(card)?.len(),
                value_width
            )));
        }
        let delta = DeltaGeometry {
            key_heads,
            value_heads,
            channels,
            z_rows,
            beta_rows: value_heads,
            alpha_rows: value_heads,
            z_off,
            beta_off,
            alpha_off,
            ld: alpha_off + value_heads,
            value_width,
            value_dim: d.value_dim,
            conv_kernel: d.conv_kernel,
        };
        let heads_q = table.query_heads(card)?.len();
        let q_width = heads_q * a.head_dim;
        if table.attn_o_cols(card)?.len() != q_width {
            return Err(EngError::Checkpoint(format!(
                "shard table: card {card} holds {} output columns for {} query-head columns",
                table.attn_o_cols(card)?.len(),
                q_width
            )));
        }
        let q_rows = 2 * q_width;
        let kv_rows = table.kv_rows(card)?.len();
        if !kv_rows.is_multiple_of(a.head_dim) {
            return Err(EngError::Checkpoint(format!(
                "mixer geometry: card {card} kv rows {kv_rows} are not whole {}-dim heads",
                a.head_dim
            )));
        }
        let attn = AttnGeometry {
            heads_q,
            // The card's own K/V head groups: the cache planes are SLICED to
            // the card (each card stores, appends and decodes only its heads;
            // see ResidentState::allocate_with_kv_heads). The whole-row
            // gather buffers stay at the full shape's width.
            heads_kv: kv_rows / a.head_dim,
            head_dim: a.head_dim,
            n_rot: a.rotary_dim,
            rope_base: a.theta,
            scale: (a.head_dim as f32).sqrt().recip(),
            q_rows,
            kv_rows,
            k_off: q_rows,
            v_off: q_rows + kv_rows,
            ld: q_rows + 2 * kv_rows,
            q_width,
        };
        Ok(Self {
            hidden: shape.hidden,
            eps: shape.eps,
            delta,
            attn,
        })
    }

    /// Applies optional YaRN attention temperature scaling (`mscale^2 / sqrt(head_dim)`).
    pub(in crate::family) fn apply_yarn(&mut self, policy: Option<&YarnPolicy>) {
        if let Some(p) = policy {
            self.attn.scale = p.attn_scale(self.attn.head_dim);
        }
    }

    /// The dense weights of one layer of `kind`, in launch order. With the GDN input-projection
    /// fusion (default OFF), the four same-input siblings of a DeltaNet layer become ONE spec of
    /// their summed rows under `AttnQkv`. The fused upload of `project::cuda` resolves that name to
    /// the row-concatenated matrix. The single launch writes the same DeltaProj columns. They are
    /// contiguous by construction: `ld` is exactly the sum, re-checked here.
    pub(in crate::family) fn dense_specs(
        &self,
        layout: WeightLayout,
        kind: AttentionKind,
    ) -> Result<Vec<DenseSpec>, EngError> {
        // Same decision as the loader: fusion exists for Native weights only, so the specs never
        // describe a wide qkv another layout's weights cannot satisfy.
        let fused =
            crate::family::project::cuda::gdn_fuse_inproj() && layout == WeightLayout::Native;
        self.dense_specs_with(fused, kind)
    }

    /// The `dense_specs` twin with an explicit fusion flag, so the CPU tests pin both arms
    /// without touching the environment.
    pub(in crate::family) fn dense_specs_with(
        &self,
        fuse_inproj: bool,
        kind: AttentionKind,
    ) -> Result<Vec<DenseSpec>, EngError> {
        let (h, d, a) = (self.hidden, &self.delta, &self.attn);
        let spec = |role, rows, k| DenseSpec { role, rows, k };
        match kind {
            AttentionKind::DeltaNet if fuse_inproj => {
                let fused_rows = d.channels + d.z_rows + d.beta_rows + d.alpha_rows;
                if fused_rows != d.ld {
                    return Err(EngError::Checkpoint(format!(
                        "mixer geometry: the fused input projection needs contiguous \
                         columns, but {fused_rows} rows do not fill the fused row of {}",
                        d.ld
                    )));
                }
                Ok(vec![
                    spec(Role::AttnQkv, fused_rows, h),
                    spec(Role::SsmOut, h, d.value_width),
                ])
            }
            AttentionKind::DeltaNet => Ok(vec![
                spec(Role::AttnQkv, d.channels, h),
                spec(Role::AttnGate, d.z_rows, h),
                spec(Role::SsmBeta, d.beta_rows, h),
                spec(Role::SsmAlpha, d.alpha_rows, h),
                spec(Role::SsmOut, h, d.value_width),
            ]),
            AttentionKind::Full => Ok(vec![
                spec(Role::AttnQ, a.q_rows, h),
                spec(Role::AttnK, a.kv_rows, h),
                spec(Role::AttnV, a.kv_rows, h),
                spec(Role::AttnOutput, h, a.q_width),
            ]),
            other => Err(no_mixer(other)),
        }
    }

    pub(in crate::family) fn raw_specs(
        &self,
        kind: AttentionKind,
    ) -> Result<Vec<RawSpec>, EngError> {
        let (h, d, a) = (self.hidden, &self.delta, &self.attn);
        let spec = |role, values| RawSpec { role, values };
        let mut specs = vec![spec(Role::AttnNorm, h), spec(Role::PostAttentionNorm, h)];
        match kind {
            AttentionKind::DeltaNet => specs.extend([
                spec(Role::SsmConv1d, d.channels * d.conv_kernel),
                spec(Role::SsmA, d.value_heads),
                spec(Role::SsmDtBias, d.value_heads),
                spec(Role::SsmNorm, d.value_dim),
            ]),
            AttentionKind::Full => specs.extend([
                spec(Role::AttnQNorm, a.head_dim),
                spec(Role::AttnKNorm, a.head_dim),
            ]),
            other => return Err(no_mixer(other)),
        }
        Ok(specs)
    }
}

fn no_mixer(kind: AttentionKind) -> EngError {
    EngError::Checkpoint(format!(
        "mixer geometry: attention kind {kind:?} has no resident mixer"
    ))
}

/// Refuses a NATIVE dense weight that is not the launch's shape. The required shape combines the
/// rule of [`check_dense`] and the MMVQ row-group rule of `matvec_q` (`ROWS_MULTIPLE`),
/// `rows % 4 == 0`. The native loader accepts any row count, so the refusal belongs to the
/// step's construction.
pub(in crate::family) fn check_native_dense(
    name: &str,
    have: (usize, usize),
    want: &DenseSpec,
) -> Result<(), EngError> {
    let (rows, k) = have;
    check_dense(name, (rows, k, None), want)?;
    if !rows.is_multiple_of(4) {
        return Err(EngError::Checkpoint(format!(
            "mixer weights: {name} has {rows} rows, the native matvec needs a multiple of 4"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_yarn_updates_attn_scale() {
        let mut geom = MixerGeometry {
            hidden: 2048,
            eps: 1e-6,
            delta: DeltaGeometry {
                key_heads: 16,
                value_heads: 32,
                channels: 8192,
                z_rows: 4096,
                beta_rows: 32,
                alpha_rows: 32,
                z_off: 8192,
                beta_off: 12288,
                alpha_off: 12320,
                ld: 12352,
                value_width: 4096,
                value_dim: 128,
                conv_kernel: 4,
            },
            attn: AttnGeometry {
                heads_q: 16,
                heads_kv: 2,
                head_dim: 256,
                n_rot: 64,
                rope_base: 10_000_000.0,
                scale: 0.0625,
                q_rows: 8192,
                kv_rows: 512,
                k_off: 8192,
                v_off: 8704,
                ld: 9216,
                q_width: 4096,
            },
        };
        geom.apply_yarn(None);
        assert_eq!(geom.attn.scale, 0.0625);
        let policy =
            YarnPolicy::yarn("qwen35moe", 64, 10_000_000.0, 2.0, 262_144, 32.0, 1.0, 1.0).unwrap();
        geom.apply_yarn(Some(&policy));
        let expected = ((0.1 * 2.0_f64.ln() + 1.0).powi(2) / 16.0) as f32;
        assert!((geom.attn.scale - expected).abs() <= 1e-7);
    }
}
