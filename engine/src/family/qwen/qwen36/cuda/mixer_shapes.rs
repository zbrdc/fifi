//! Pure builders of the shape arguments of the mixer wrappers: plain structs, and the epsilon rule
//! of the DeltaNet kernels. The structs have no device ranges, so a CPU test pins every scalar
//! argument of a launch. The executor calls these and nothing else for the non-slot arguments of
//! the wrapper calls.

use super::mixer_ops::BLOCK_ROWS;
use crate::family::decode_step::mixer_geometry::MixerGeometry;
use crate::{
    EngError,
    family::gguf_model::Role,
    kernels::cuda::resident::{
        attn_decode::AttnShape,
        attn_decode_q8::AttnQ8Shape,
        attn_prep::{AttnPrepShape, SlotMode},
        gdn_conv::ConvShape,
        gdn_delta::{DeltaShape, GDN_EPS},
        kv8_append::{Kv8CodeScale, Kv8Shape},
        router::RouterShape,
    },
};

/// The shape of the plain F32 projection of `role`, a DeltaNet gate: the dot products of the
/// row against `rows` rows of the gate's raw matrix. Only the logits kernel of the router runs,
/// so `top_k` is the smallest value the shape allows.
pub(super) fn plain_shape(g: &MixerGeometry, role: Role) -> Result<RouterShape, EngError> {
    let rows = match role {
        Role::SsmBeta => g.delta.beta_rows,
        Role::SsmAlpha => g.delta.alpha_rows,
        other => {
            return Err(EngError::BadRequest(format!(
                "mixer: {other:?} is not a plain projection"
            )));
        }
    };
    Ok(RouterShape {
        m: BLOCK_ROWS,
        hidden: g.hidden,
        n_expert: rows,
        top_k: 1,
    })
}

/// The DeltaNet kernels take exactly this epsilon for the q/k norm and the output norm.
pub(super) fn check_delta_eps(eps: f32) -> Result<(), EngError> {
    if eps.to_bits() != GDN_EPS.to_bits() {
        return Err(EngError::Checkpoint(format!(
            "mixer: the layer norm epsilon is {eps}, the DeltaNet kernels take {GDN_EPS}"
        )));
    }
    Ok(())
}

pub(super) fn conv_shape(g: &MixerGeometry) -> ConvShape {
    ConvShape {
        m: BLOCK_ROWS,
        channels: g.delta.channels,
        ld: g.delta.ld,
    }
}

pub(super) fn delta_shape(g: &MixerGeometry) -> DeltaShape {
    let d = &g.delta;
    DeltaShape {
        m: BLOCK_ROWS,
        n_k_heads: d.key_heads,
        n_v_heads: d.value_heads,
        conv_ld: d.channels,
        ld: d.ld,
        z_off: d.z_off,
        beta_off: d.beta_off,
        alpha_off: d.alpha_off,
    }
}

/// `rows` is the KV capacity of the state.
pub(super) fn attn_prep_shape(g: &MixerGeometry, rows: usize) -> AttnPrepShape {
    let a = &g.attn;
    AttnPrepShape {
        m: BLOCK_ROWS,
        n_head: a.heads_q,
        n_kv_head: a.heads_kv,
        head_dim: a.head_dim,
        n_rot: a.n_rot,
        has_gate: true,
        slot: SlotMode::Position,
        rows,
        ld: a.ld,
    }
}

/// `rows` is the KV capacity of the state.
pub(super) fn attn_decode_shape(g: &MixerGeometry, rows: usize) -> AttnShape {
    let a = &g.attn;
    AttnShape {
        m: BLOCK_ROWS,
        n_head: a.heads_q,
        n_kv_head: a.heads_kv,
        head_dim: a.head_dim,
        cache_rows: rows,
        ld: a.ld,
    }
}

/// The KV8 append of the Int8G32 step: `cells` is the plane cell count (the KV capacity of the
/// state), which bounds the device pos word.
pub(super) fn kv8_shape(g: &MixerGeometry, cells: usize) -> Kv8Shape {
    Kv8Shape::linear(
        BLOCK_ROWS,
        g.attn.heads_kv,
        g.attn.head_dim,
        cells,
        Kv8CodeScale::StoredHalf,
    )
}

/// The KV8 decode attention of the Int8G32 step: `cells` is the plane cell count.
pub(super) fn attn_q8_shape(g: &MixerGeometry, cells: usize) -> AttnQ8Shape {
    let a = &g.attn;
    AttnQ8Shape {
        m: BLOCK_ROWS,
        n_head: a.heads_q,
        n_kv_head: a.heads_kv,
        head_dim: a.head_dim,
        cells,
        ld: a.ld,
    }
}
