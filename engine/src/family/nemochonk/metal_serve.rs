//! Opt-in native Metal serving adapter for NemoChonk GGUF checkpoints over the shared
//! `crate::family::step::metal_hybrid_step::MetalHybridStep`.
//!
//! Keeps `FIFI_NEMOCHONK_METAL` explicit opt-in (`qualified_default_context: 0`) until real
//! `>= 64 GiB` Apple Silicon hardware qualifies the 49.71 GiB 95B preview checkpoint. Unset and
//! `0` select the host CPU fallback cleanly.

use crate::EngError;
use crate::family::step::metal_profile::{MetalSelectionPolicy, resolve_metal_selection};

#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::FAMILY;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use super::weights::{ACTIVATION_CLAMP, CONV_KERNEL, Geometry, HOUSEHOLDERS};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use super::{FfnKind, MixerKind};

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_hybrid_step::{
    DenseFfnNames, DsaNames, GdpNames, HybridBlockSpec, HybridFfnSpec, HybridMetalStepSpec,
    HybridMixerSpec, LatentMoeNames,
};

/// Environment switch opting NemoChonk GGUF serving into native Metal.
pub(crate) const METAL_ENV: &str = "FIFI_NEMOCHONK_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: 0,
    require_native_for_opt_in: true,
    non_metal: "engine config: NemoChonk Metal serving requires --features native-metal on Apple Silicon",
    over_context: "engine config: NemoChonk native Metal serving requires FIFI_NEMOCHONK_METAL=1",
    no_device: "engine config: NemoChonk native Metal serving requires FIFI_NEMOCHONK_METAL=1",
    outside_profile: "engine config: NemoChonk native Metal serving requires FIFI_NEMOCHONK_METAL=1",
    rollback: "engine config: NemoChonk native Metal serving disabled by FIFI_NEMOCHONK_METAL=0",
};

/// Resolves whether NemoChonk GGUF serving enables native Metal.
///
/// Unset, empty, and `0` keep the host CPU fallback. `1` opts in on Apple Silicon `native-metal`
/// builds and returns `BadRequest` on other builds. Invalid values fail closed with `BadRequest`.
pub(crate) fn resolve_metal_enabled(
    env_override: Option<&str>,
    native_metal: bool,
) -> Result<bool, EngError> {
    let selection =
        resolve_metal_selection(&METAL_POLICY, native_metal, env_override, 0, None, None)?;
    Ok(selection.use_metal())
}

/// Reads `FIFI_NEMOCHONK_METAL` for the current build target.
pub(crate) fn metal_enabled_for_gguf() -> Result<bool, EngError> {
    let raw = std::env::var(METAL_ENV).ok();
    resolve_metal_enabled(
        raw.as_deref(),
        cfg!(all(
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        )),
    )
}

/// Builds the model-agnostic [`HybridMetalStepSpec`] for a validated NemoChonk [`Geometry`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn hybrid_spec_for(geometry: &Geometry) -> HybridMetalStepSpec {
    let blocks = geometry
        .blocks
        .iter()
        .enumerate()
        .map(|(b, plan)| {
            let p = |suffix: &str| format!("blk.{b}.{suffix}");
            let mixer = match plan.mixer {
                MixerKind::Gdp => HybridMixerSpec::Gdp(GdpNames {
                    q: p("attn_q.weight"),
                    k: p("attn_k.weight"),
                    v: p("attn_v.weight"),
                    out: p("attn_output.weight"),
                    gate: p("attn_gate.weight"),
                    alpha: p("ssm_alpha.weight"),
                    beta: p("ssm_beta.weight"),
                    conv: p("ssm_conv1d.weight"),
                    a: p("ssm_a.weight"),
                    dt_bias: p("ssm_dt.bias"),
                    norm: p("ssm_norm.weight"),
                }),
                MixerKind::SparseAttention => HybridMixerSpec::Dsa(DsaNames {
                    q: p("attn_q.weight"),
                    k: p("attn_k.weight"),
                    v: p("attn_v.weight"),
                    out: p("attn_output.weight"),
                    idx_k: p("indexer.attn_k.weight"),
                    idx_q_b: p("indexer.attn_q_b.weight"),
                    idx_proj: p("indexer.proj.weight"),
                    idx_q_norm_w: p("indexer.q_norm.weight"),
                    idx_q_norm_b: p("indexer.q_norm.bias"),
                    idx_k_norm_w: p("indexer.k_norm.weight"),
                    idx_k_norm_b: p("indexer.k_norm.bias"),
                }),
            };
            let ffn = match plan.ffn {
                FfnKind::None => HybridFfnSpec::None,
                FfnKind::Dense => HybridFfnSpec::Dense(DenseFfnNames {
                    norm: p("ffn_norm.weight"),
                    read: p("hc_ffn_read.weight"),
                    mix: p("hc_ffn_mix.weight"),
                    write: p("hc_ffn_write.weight"),
                    up: p("ffn_up.weight"),
                    down: p("ffn_down.weight"),
                }),
                FfnKind::Moe => HybridFfnSpec::LatentMoe(Box::new(LatentMoeNames {
                    norm: p("ffn_norm.weight"),
                    read: p("hc_ffn_read.weight"),
                    mix: p("hc_ffn_mix.weight"),
                    write: p("hc_ffn_write.weight"),
                    shortcut_read: p("hc_moe_read.weight"),
                    shortcut_norm: p("ffn_pre_exp_norm.weight"),
                    gate: p("ffn_gate_inp.weight"),
                    exp_bias: p("exp_probs_b.bias"),
                    latent_down: p("ffn_latent_down.weight"),
                    latent_up: p("ffn_latent_up.weight"),
                    routed_norm: p("ffn_routed_norm.weight"),
                    shared_up: p("ffn_up_shexp.weight"),
                    shared_down: p("ffn_down_shexp.weight"),
                    exp_up: p("ffn_up_exps.weight"),
                    exp_down: p("ffn_down_exps.weight"),
                })),
            };
            HybridBlockSpec {
                attn_norm: p("attn_norm.weight"),
                attn_read: p("hc_attn_read.weight"),
                attn_mix: p("hc_attn_mix.weight"),
                attn_write: p("hc_attn_write.weight"),
                mixer,
                ffn,
            }
        })
        .collect();
    HybridMetalStepSpec {
        family: FAMILY,
        dim: geometry.dim,
        dense_ff: geometry.dense_ff,
        expert_ff: geometry.expert_ff,
        latent: geometry.latent,
        vocab: geometry.vocab,
        heads: geometry.heads,
        head_dim: geometry.head_dim,
        kv_heads: geometry.kv_heads,
        experts: geometry.experts,
        top_k: geometry.top_k,
        routed_scale: geometry.routed_scale,
        router_bias_on_logits: geometry.router_bias_on_logits,
        eps: geometry.eps,
        dsa_eps: geometry.dsa_eps,
        dsa_heads: geometry.dsa_heads,
        dsa_head_dim: geometry.dsa_head_dim,
        dsa_topk: geometry.dsa_topk,
        qk_heads: geometry.qk_heads,
        qk_head_dim: geometry.qk_head_dim,
        v_heads: geometry.v_heads,
        v_head_dim: geometry.v_head_dim,
        householders: HOUSEHOLDERS,
        conv_kernel: CONV_KERNEL,
        hyper: geometry.hyper,
        activation_clamp: ACTIVATION_CLAMP,
        decay_min: geometry.decay_min,
        token_embd: "token_embd.weight".to_owned(),
        head_read: "hc_head_read.weight".to_owned(),
        output_norm: "output_norm.weight".to_owned(),
        output: "output.weight".to_owned(),
        blocks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::metal_serve::check_metal_working_set_admission;

    #[test]
    fn metal_switch_stays_opt_in_and_rejects_invalid_values() {
        assert!(!resolve_metal_enabled(None, true).unwrap());
        assert!(!resolve_metal_enabled(Some(""), true).unwrap());
        assert!(!resolve_metal_enabled(Some("0"), true).unwrap());
        assert!(resolve_metal_enabled(Some("1"), true).unwrap());
        assert!(!resolve_metal_enabled(None, false).unwrap());
        assert!(!resolve_metal_enabled(Some("0"), false).unwrap());
        assert!(resolve_metal_enabled(Some("1"), false).is_err());
        assert!(resolve_metal_enabled(Some("true"), true).is_err());
        assert!(resolve_metal_enabled(Some("2"), true).is_err());
    }

    #[test]
    fn working_set_admission_refuses_95b_gguf_on_31gib_mac() {
        let weights_95b_bytes = 53_380_000_000usize;
        let kv_and_state = 256usize << 20;
        let m4_max_31gib = 31usize << 30;
        let big_mac_128gib = 128usize << 30;

        let err = check_metal_working_set_admission(
            FAMILY,
            weights_95b_bytes,
            kv_and_state,
            64usize << 20,
            4096,
            m4_max_31gib,
        )
        .expect_err("49.71 GiB 95B GGUF must be refused on 31 GiB working set");
        assert!(
            matches!(err, EngError::MemoryPlan(ref msg) if msg.contains("recommendedMaxWorkingSetSize")),
            "unexpected error: {err:?}"
        );
        check_metal_working_set_admission(
            FAMILY,
            weights_95b_bytes,
            kv_and_state,
            64usize << 20,
            4096,
            big_mac_128gib,
        )
        .expect("49.71 GiB 95B GGUF fits on 128 GiB working set");
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    mod gpu {
        use std::fs::File;
        use std::io::{Seek, Write};
        use std::path::Path;
        use std::sync::Arc;

        use half::f16;

        use super::super::*;
        use crate::family::nemochonk::step::Step;
        use crate::family::nemochonk::weights::{LIMITS, Weights};
        use crate::family::session::TokenStepper;
        use crate::family::step::metal_hybrid_step::MetalHybridStep;
        use crate::weights::{GgufType, GgufWeights};

        const ALIGN: usize = 32;

        struct SynthTensor {
            name: String,
            dims: Vec<u64>,
            ty: GgufType,
            data: Vec<u8>,
        }

        fn align_up(v: usize) -> usize {
            v.div_ceil(ALIGN) * ALIGN
        }

        fn push_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }

        fn kv_u32(m: &mut Vec<(String, Vec<u8>)>, k: &str, v: u32) {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            m.push((k.into(), b));
        }

        fn kv_f32(m: &mut Vec<(String, Vec<u8>)>, k: &str, v: f32) {
            let mut b = Vec::new();
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            m.push((k.into(), b));
        }

        fn kv_bool(m: &mut Vec<(String, Vec<u8>)>, k: &str, v: bool) {
            let mut b = Vec::new();
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(u8::from(v));
            m.push((k.into(), b));
        }

        fn kv_str(m: &mut Vec<(String, Vec<u8>)>, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, v);
            m.push((k.into(), b));
        }

        fn kv_i32s(m: &mut Vec<(String, Vec<u8>)>, k: &str, vals: &[i32]) {
            let mut b = Vec::new();
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            m.push((k.into(), b));
        }

        fn det_vals(seed: u64, len: usize, scale: f32, bias: f32) -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let raw = ((i as u64 * 37 + seed * 101 + 11) % 19) as f32;
                    bias + scale * (raw - 9.0) / 9.0
                })
                .collect()
        }

        fn f32_t(name: &str, dims: &[u64], vals: &[f32]) -> SynthTensor {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            SynthTensor {
                name: name.into(),
                dims: dims.to_vec(),
                ty: GgufType::F32,
                data,
            }
        }

        fn f16_mat(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> SynthTensor {
            let vals = det_vals(seed, rows * cols, scale, 0.0);
            let mut data = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                data.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            SynthTensor {
                name: name.into(),
                dims: vec![cols as u64, rows as u64],
                ty: GgufType::F16,
                data,
            }
        }

        fn vec_f32(name: &str, len: usize, seed: u64, scale: f32, bias: f32) -> SynthTensor {
            f32_t(name, &[len as u64], &det_vals(seed, len, scale, bias))
        }

        fn norm_t(name: &str, len: usize, seed: u64) -> SynthTensor {
            vec_f32(name, len, seed, 0.1, 1.0)
        }

        fn mxfp4_stack(
            name: &str,
            experts: usize,
            rows: usize,
            cols: usize,
            code: impl Fn(usize, usize, usize) -> u8,
        ) -> SynthTensor {
            let blocks = cols / 32;
            let mut data = Vec::new();
            for e in 0..experts {
                for r in 0..rows {
                    for b in 0..blocks {
                        data.push(127u8); // E8M0 scale = 1.0
                        let mut packed = [0u8; 16];
                        for (j, slot) in packed.iter_mut().enumerate() {
                            let col = b * 32 + j;
                            *slot = code(e, r, col) | (code(e, r, col + 16) << 4);
                        }
                        data.extend_from_slice(&packed);
                    }
                }
            }
            SynthTensor {
                name: name.into(),
                dims: vec![cols as u64, rows as u64, experts as u64],
                ty: GgufType::Mxfp4,
                data,
            }
        }

        fn add_conn(t: &mut Vec<SynthTensor>, prefix: &str, with_ffn: bool) {
            t.push(f32_t(
                &format!("{prefix}.hc_attn_mix.weight"),
                &[3, 3],
                &[0.9, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.95],
            ));
            t.push(f32_t(
                &format!("{prefix}.hc_attn_read.weight"),
                &[3],
                &[0.4, 0.3, 0.3],
            ));
            t.push(f32_t(
                &format!("{prefix}.hc_attn_write.weight"),
                &[3],
                &[0.8, 1.0, 0.9],
            ));
            if with_ffn {
                t.push(f32_t(
                    &format!("{prefix}.hc_ffn_mix.weight"),
                    &[3, 3],
                    &[0.88, 0.0, 0.0, 0.0, 0.84, 0.0, 0.0, 0.0, 0.93],
                ));
                t.push(f32_t(
                    &format!("{prefix}.hc_ffn_read.weight"),
                    &[3],
                    &[0.35, 0.35, 0.3],
                ));
                t.push(f32_t(
                    &format!("{prefix}.hc_ffn_write.weight"),
                    &[3],
                    &[0.9, 0.85, 1.0],
                ));
            }
        }

        fn write_synth_gguf(path: &Path) {
            let mut m = Vec::new();
            kv_str(&mut m, "general.architecture", "nemochonk");
            kv_u32(&mut m, "nemochonk.block_count", 2);
            kv_u32(&mut m, "nemochonk.context_length", 16);
            kv_u32(&mut m, "nemochonk.embedding_length", 8);
            kv_u32(&mut m, "nemochonk.vocab_size", 8);
            kv_u32(&mut m, "nemochonk.attention.head_count", 2);
            kv_u32(&mut m, "nemochonk.attention.key_length", 4);
            kv_u32(&mut m, "nemochonk.attention.value_length", 4);
            kv_f32(&mut m, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
            kv_f32(&mut m, "nemochonk.attention.layer_norm_epsilon", 1e-6);
            kv_u32(&mut m, "nemochonk.attention.indexer.head_count", 2);
            kv_u32(&mut m, "nemochonk.attention.indexer.key_length", 4);
            kv_u32(&mut m, "nemochonk.attention.indexer.top_k", 2);
            kv_u32(&mut m, "nemochonk.expert_count", 4);
            kv_u32(&mut m, "nemochonk.expert_used_count", 2);
            kv_u32(&mut m, "nemochonk.expert_shared_count", 1);
            kv_f32(&mut m, "nemochonk.expert_weights_scale", 2.0);
            kv_bool(&mut m, "nemochonk.expert_weights_norm", true);
            kv_u32(&mut m, "nemochonk.expert_gating_func", 2);
            kv_str(&mut m, "nemochonk.router_bias_space", "score");
            kv_u32(&mut m, "nemochonk.moe_latent_size", 32);
            kv_u32(&mut m, "nemochonk.ssm.group_count", 2);
            kv_u32(&mut m, "nemochonk.ssm.state_size", 4);
            kv_u32(&mut m, "nemochonk.ssm.time_step_rank", 2);
            kv_u32(&mut m, "nemochonk.ssm.inner_size", 4);
            kv_u32(&mut m, "nemochonk.ssm.conv_kernel", 4);
            kv_u32(&mut m, "nemochonk.hyper_connection.count", 3);
            kv_f32(&mut m, "nemochonk.rope.freq_base", 10_000.0);
            kv_i32s(&mut m, "nemochonk.feed_forward_length", &[0, 8]);
            kv_i32s(&mut m, "nemochonk.expert_feed_forward_length", &[32, 0]);
            kv_i32s(&mut m, "nemochonk.attention.head_count_kv", &[1, 0]);

            let mut t = vec![
                f16_mat("token_embd.weight", 8, 8, 1, 0.2),
                f16_mat("output.weight", 8, 8, 2, 0.2),
                norm_t("output_norm.weight", 8, 3),
                f32_t("hc_head_read.weight", &[3], &[0.5, 0.3, 0.2]),
            ];
            t.push(norm_t("blk.0.attn_norm.weight", 8, 4));
            add_conn(&mut t, "blk.0", true);
            t.push(f16_mat("blk.0.attn_q.weight", 8, 8, 5, 0.08));
            t.push(f16_mat("blk.0.attn_k.weight", 4, 8, 6, 0.08));
            t.push(f16_mat("blk.0.attn_v.weight", 4, 8, 7, 0.08));
            t.push(f16_mat("blk.0.attn_output.weight", 8, 8, 8, 0.08));
            t.push(f16_mat("blk.0.indexer.attn_k.weight", 4, 8, 9, 0.08));
            t.push(f16_mat("blk.0.indexer.attn_q_b.weight", 8, 8, 10, 0.08));
            t.push(f16_mat("blk.0.indexer.proj.weight", 2, 8, 11, 0.08));
            t.push(norm_t("blk.0.indexer.q_norm.weight", 8, 12));
            t.push(vec_f32("blk.0.indexer.q_norm.bias", 8, 13, 0.02, 0.0));
            t.push(norm_t("blk.0.indexer.k_norm.weight", 4, 14));
            t.push(vec_f32("blk.0.indexer.k_norm.bias", 4, 15, 0.02, 0.0));
            t.push(norm_t("blk.0.ffn_norm.weight", 8, 16));
            t.push(norm_t("blk.0.ffn_pre_exp_norm.weight", 8, 17));
            t.push(f32_t("blk.0.hc_moe_read.weight", &[3], &[0.35, 0.35, 0.3]));
            t.push(f32_t(
                "blk.0.ffn_gate_inp.weight",
                &[8, 4],
                &det_vals(18, 32, 0.08, 0.0),
            ));
            t.push(vec_f32("blk.0.exp_probs_b.bias", 4, 19, 0.02, 0.0));
            t.push(f16_mat("blk.0.ffn_latent_down.weight", 32, 8, 20, 0.05));
            t.push(f16_mat("blk.0.ffn_latent_up.weight", 8, 32, 21, 0.05));
            t.push(norm_t("blk.0.ffn_routed_norm.weight", 32, 22));
            t.push(f16_mat("blk.0.ffn_up_shexp.weight", 32, 8, 23, 0.05));
            t.push(f16_mat("blk.0.ffn_down_shexp.weight", 8, 32, 24, 0.05));
            t.push(mxfp4_stack(
                "blk.0.ffn_up_exps.weight",
                4,
                32,
                32,
                |e, _r, c| match e {
                    1 => 2,
                    2 => 9,
                    3 => u8::from(c % 2 == 0),
                    _ => u8::from(c % 3 == 0),
                },
            ));
            t.push(mxfp4_stack(
                "blk.0.ffn_down_exps.weight",
                4,
                32,
                32,
                |e, r, c| {
                    if (e + r + c) % 5 == 0 {
                        2
                    } else if e == 0 && r == 0 {
                        0
                    } else {
                        1
                    }
                },
            ));

            t.push(norm_t("blk.1.attn_norm.weight", 8, 25));
            add_conn(&mut t, "blk.1", true);
            t.push(f16_mat("blk.1.attn_q.weight", 8, 8, 26, 0.06));
            t.push(f16_mat("blk.1.attn_k.weight", 24, 8, 27, 0.06));
            t.push(f16_mat("blk.1.attn_v.weight", 12, 8, 28, 0.06));
            t.push(f16_mat("blk.1.attn_output.weight", 8, 4, 29, 0.06));
            t.push(f16_mat("blk.1.attn_gate.weight", 4, 8, 30, 0.06));
            t.push(f16_mat("blk.1.ssm_alpha.weight", 2, 8, 31, 0.05));
            t.push(f16_mat("blk.1.ssm_beta.weight", 6, 8, 32, 0.05));
            t.push(f32_t("blk.1.ssm_a.weight", &[2], &[-0.6, -0.8]));
            t.push(f32_t("blk.1.ssm_dt.bias", &[2], &[0.1, -0.1]));
            t.push(norm_t("blk.1.ssm_norm.weight", 4, 33));
            t.push(f32_t(
                "blk.1.ssm_conv1d.weight",
                &[4, 44],
                &det_vals(34, 4 * 44, 0.03, 0.0),
            ));
            t.push(norm_t("blk.1.ffn_norm.weight", 8, 35));
            t.push(f16_mat("blk.1.ffn_up.weight", 8, 8, 36, 0.05));
            t.push(f16_mat("blk.1.ffn_down.weight", 8, 8, 37, 0.05));

            let mut head = b"GGUF".to_vec();
            head.extend_from_slice(&3u32.to_le_bytes());
            head.extend_from_slice(&(t.len() as u64).to_le_bytes());
            head.extend_from_slice(&(m.len() as u64).to_le_bytes());
            for (k, v) in &m {
                push_str(&mut head, k);
                head.extend_from_slice(v);
            }
            let mut off = 0usize;
            let mut offs = Vec::with_capacity(t.len());
            for tensor in &t {
                push_str(&mut head, &tensor.name);
                head.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
                for d in &tensor.dims {
                    head.extend_from_slice(&d.to_le_bytes());
                }
                head.extend_from_slice(&tensor.ty.id().to_le_bytes());
                head.extend_from_slice(&(off as u64).to_le_bytes());
                offs.push(off);
                off = align_up(off + tensor.data.len());
            }
            let data_start = align_up(head.len());
            head.resize(data_start, 0);
            let mut file = File::create(path).expect("create synth gguf");
            file.write_all(&head).expect("write header");
            for (tensor, o) in t.iter().zip(offs) {
                file.seek(std::io::SeekFrom::Start((data_start + o) as u64))
                    .expect("seek");
                file.write_all(&tensor.data).expect("write tensor");
            }
            let end = file.stream_position().expect("stream position");
            let padded = end.max(16_384).div_ceil(16_384) * 16_384;
            file.set_len(padded).expect("pad synth gguf to 16 KiB page");
        }

        fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        }

        #[test]
        fn metal_hybrid_nemochonk_matches_host_oracle_and_snapshot() {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("synth-nemochonk-metal.gguf");
            write_synth_gguf(&path);

            let gguf =
                Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
            let weights = Weights::open(gguf).expect("open weights");
            let geometry = weights.geometry().clone();
            let mut oracle = Step::open(weights);

            let spec = hybrid_spec_for(&geometry);
            let mut metal = MetalHybridStep::open_gguf(&path, LIMITS.max_header_bytes, spec, 16, 4)
                .expect("open metal hybrid");

            let tokens = [1u32, 3, 2, 5, 0, 7];
            let mut saved_metal = None;
            let mut worst = 0.0f32;
            for (step_idx, &tok) in tokens.iter().enumerate() {
                let want = oracle.logits(tok).expect("oracle logits");
                let got = metal.logits(tok).expect("metal logits");
                let diff = max_abs_diff(&want, &got);
                worst = worst.max(diff);
                assert!(
                    diff < 5e-3,
                    "step {step_idx} token {tok} max_abs_diff={diff} (want={want:?}, got={got:?})"
                );
                if step_idx == 2 {
                    saved_metal = Some(metal.keep().expect("keep metal state"));
                }
            }

            // Reset + chunked prefill parity against single-token decode.
            let full_last = metal.logits(4).expect("single-token tail");
            metal.reset().expect("reset");
            metal.feed_rows(&tokens).expect("chunked feed_rows");
            let chunked_last = metal.logits(4).expect("chunked tail");
            let chunk_diff = max_abs_diff(&full_last, &chunked_last);
            assert!(
                chunk_diff < 5e-3,
                "chunked vs single-token max_abs_diff={chunk_diff}"
            );

            // Snapshot restore parity at step 2 -> replay tokens 3..6.
            let kept = saved_metal.expect("saved state");
            oracle.reset().expect("oracle reset");
            for &tok in &tokens[..3] {
                oracle.feed(tok).expect("oracle replay prefix");
            }
            metal.put_back(&kept).expect("metal put_back");
            for &tok in &tokens[3..] {
                let want = oracle.logits(tok).expect("oracle after restore");
                let got = metal.logits(tok).expect("metal after restore");
                let diff = max_abs_diff(&want, &got);
                assert!(diff < 5e-3, "post-restore max_abs_diff={diff}");
            }
            println!(
                "NEMOCHONK_METAL_HYBRID_PARITY_OK worst_diff={worst:.6e} chunk_diff={chunk_diff:.6e}"
            );
        }

        fn build_down_exps_cassette(
            metal: &MetalHybridStep,
            file_bytes: &[u8],
            tensor_name: &str,
            experts: usize,
        ) -> (
            u64,
            std::sync::Arc<std::sync::Mutex<crate::family::step::cassette::CassetteRegistry>>,
        ) {
            use crate::family::step::cassette;
            use sha2::{Digest, Sha256};
            use std::sync::Mutex;

            let sha_hex = |data: &[u8]| -> String {
                Sha256::digest(data)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect()
            };
            let mut cur = std::io::Cursor::new(file_bytes);
            let hdr = crate::weights::GgufHeader::parse(
                &mut cur,
                file_bytes.len() as u64,
                LIMITS.max_header_bytes,
            )
            .expect("parse header");
            let meta = hdr.tensor(tensor_name).expect("down exps meta");
            let expected_bytes = meta.byte_len();
            let slot_len = (expected_bytes as usize) / experts;
            assert_eq!(slot_len * experts, expected_bytes as usize);
            assert_eq!(slot_len % 17, 0, "MXFP4 block stride");
            let w = metal
                .weights()
                .native(FAMILY, tensor_name)
                .expect("native down exps");
            let orig_all = metal
                .weights()
                .weight_range(w)
                .expect("weight range")
                .read()
                .expect("read original weights");
            let mut payload = Vec::new();
            let mut entries = Vec::with_capacity(experts);
            for slot in 0..experts {
                let orig = &orig_all[slot * slot_len..(slot + 1) * slot_len];
                let mut patched = orig.to_vec();
                for blk in patched.as_chunks_mut::<17>().0 {
                    for b in &mut blk[1..17] {
                        *b ^= 0xff;
                    }
                }
                let orig_off = payload.len() as u64;
                payload.extend_from_slice(orig);
                let new_off = payload.len() as u64;
                payload.extend_from_slice(&patched);
                entries.push(cassette::CassetteEntry {
                    layer: 0,
                    slot,
                    tensor: tensor_name.to_owned(),
                    tensor_type: "MXFP4".to_owned(),
                    abs_offset: meta.abs_offset() + (slot * slot_len) as u64,
                    byte_len: slot_len,
                    orig_sha256: sha_hex(orig),
                    new_sha256: sha_hex(&patched),
                    orig_payload_offset: orig_off,
                    new_payload_offset: new_off,
                });
            }
            let manifest = cassette::CassetteManifest {
                schema: 1,
                kind: "patch".to_owned(),
                arch: FAMILY.to_owned(),
                source_file_size: file_bytes.len() as u64,
                expert_count: experts,
                payload_file: "p.bin".to_owned(),
                payload_bytes: payload.len() as u64,
                entries,
            };
            let bundle = cassette::CassetteBundle::from_parts(manifest, payload).expect("bundle");
            let reg = Arc::new(Mutex::new(cassette::CassetteRegistry::default()));
            reg.lock()
                .unwrap()
                .register("c1", bundle)
                .expect("register");
            (expected_bytes, reg)
        }

        #[test]
        fn metal_hybrid_nemochonk_cassette_swaps_reverts_bit_exact_and_records_moe_heat() {
            use crate::family::mem::moe_heat::MoeHeatConfig;
            use crate::family::step::cassette;

            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("synth-nemochonk-cassette.gguf");
            write_synth_gguf(&path);
            let file_bytes = std::fs::read(&path).expect("read synth gguf");
            let tensor_name = "blk.0.ffn_down_exps.weight";
            let experts = 4usize;

            let gguf =
                Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
            let weights = Weights::open(gguf).expect("open weights");
            let geometry = weights.geometry().clone();
            let spec = hybrid_spec_for(&geometry);
            let mut metal = MetalHybridStep::open_gguf(&path, LIMITS.max_header_bytes, spec, 16, 4)
                .expect("open metal hybrid");
            assert!(metal.moe_heat_counts().is_none());
            metal
                .enable_moe_heat_for_test(MoeHeatConfig::default())
                .expect("enable moe heat");

            metal.feed_rows(&[1, 2, 3]).expect("prefill");
            let _ = metal.logits(4).expect("decode 1");
            let _ = metal.logits(5).expect("decode 2");
            let snap = metal.moe_heat_counts().expect("moe heat snapshot");
            assert_eq!(snap.layer_map, vec![0]);
            assert_eq!(snap.experts_per_layer, experts);
            assert_eq!(snap.prefill_counts.iter().sum::<u64>(), 6);
            assert_eq!(snap.decode_counts.iter().sum::<u64>(), 4);

            metal.reset().expect("reset before baseline");
            let base_logits = metal.logits(3).expect("baseline logits");
            let gen0 = metal.kept_generation();
            assert_eq!(metal.weights().cassette_copy_bytes(), 0);

            let (expected_bytes, reg) =
                build_down_exps_cassette(&metal, &file_bytes, tensor_name, experts);
            let select = cassette::CassetteSelectOp {
                registry: Arc::clone(&reg),
                target_id: Some("c1".to_owned()),
            };
            let applied = metal.apply_cassette_op(&select);
            assert!(applied.result.is_ok(), "apply failed: {:?}", applied.result);
            assert!(applied.invalidated && applied.active_after);
            assert!(metal.kept_generation() > gen0);
            let gen1 = metal.kept_generation();
            assert_eq!(metal.weights().cassette_copy_bytes(), expected_bytes);
            metal.reset().expect("reset swapped");
            let swapped_logits = metal.logits(3).expect("swapped logits");
            assert!(swapped_logits.iter().all(|v| v.is_finite()));
            let diff = max_abs_diff(&base_logits, &swapped_logits);
            assert!(diff > 1e-4, "expected MXFP4 swap divergence, got {diff}");

            let revert = cassette::CassetteSelectOp {
                registry: Arc::clone(&reg),
                target_id: None,
            };
            let reverted = metal.apply_cassette_op(&revert);
            assert!(
                reverted.result.is_ok(),
                "revert failed: {:?}",
                reverted.result
            );
            assert!(reverted.invalidated && !reverted.active_after);
            assert!(metal.kept_generation() > gen1);
            assert_eq!(metal.weights().cassette_copy_bytes(), 0);
            metal.reset().expect("reset reverted");
            let reverted_logits = metal.logits(3).expect("reverted logits");
            assert_eq!(
                reverted_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "revert must restore exact logits bit-for-bit"
            );
        }

        #[test]
        fn serve_step_metal_forwards_cassette_and_moe_heat() {
            use crate::family::mem::moe_heat::MoeHeatConfig;
            use crate::family::nemochonk::step::ServeStep;
            use crate::family::step::cassette;

            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("synth-nemochonk-serve-metal-cassette.gguf");
            write_synth_gguf(&path);
            let file_bytes = std::fs::read(&path).expect("read synth gguf");
            let tensor_name = "blk.0.ffn_down_exps.weight";
            let experts = 4usize;

            let gguf =
                Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
            let weights = Weights::open(gguf).expect("open weights");
            let geometry = weights.geometry().clone();
            let spec = hybrid_spec_for(&geometry);
            let mut metal = MetalHybridStep::open_gguf(&path, LIMITS.max_header_bytes, spec, 16, 4)
                .expect("open metal hybrid");
            metal
                .enable_moe_heat_for_test(MoeHeatConfig::default())
                .expect("enable moe heat");
            let (_meta, reg) = build_down_exps_cassette(&metal, &file_bytes, tensor_name, experts);
            let mut serve = ServeStep::Metal {
                step: Box::new(metal),
                geometry: Box::new(geometry),
            };

            serve.feed_rows(&[1, 2, 3]).expect("prefill");
            let _ = serve.logits(4).expect("decode 1");
            let _ = serve.logits(5).expect("decode 2");
            let snap = serve.moe_heat_counts().expect("moe heat snapshot");
            assert_eq!(snap.layer_map, vec![0]);
            assert_eq!(snap.experts_per_layer, experts);
            assert_eq!(snap.prefill_counts.iter().sum::<u64>(), 6);
            assert_eq!(snap.decode_counts.iter().sum::<u64>(), 4);

            serve.reset().expect("reset before baseline");
            let base_logits = serve.logits(3).expect("baseline logits");
            let gen0 = serve.kept_generation();

            let select = cassette::CassetteSelectOp {
                registry: Arc::clone(&reg),
                target_id: Some("c1".to_owned()),
            };
            let applied = serve.apply_cassette_op(&select);
            assert!(applied.result.is_ok(), "apply failed: {:?}", applied.result);
            assert!(applied.invalidated && applied.active_after);
            assert!(serve.kept_generation() > gen0);
            let gen1 = serve.kept_generation();
            serve.reset().expect("reset swapped");
            let swapped_logits = serve.logits(3).expect("swapped logits");
            assert!(swapped_logits.iter().all(|v| v.is_finite()));
            let diff = max_abs_diff(&base_logits, &swapped_logits);
            assert!(diff > 1e-4, "expected MXFP4 swap divergence, got {diff}");

            let revert = cassette::CassetteSelectOp {
                registry: Arc::clone(&reg),
                target_id: None,
            };
            let reverted = serve.apply_cassette_op(&revert);
            assert!(
                reverted.result.is_ok(),
                "revert failed: {:?}",
                reverted.result
            );
            assert!(reverted.invalidated && !reverted.active_after);
            assert!(serve.kept_generation() > gen1);
            serve.reset().expect("reset reverted");
            let reverted_logits = serve.logits(3).expect("reverted logits");
            assert_eq!(
                reverted_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "revert must restore exact logits bit-for-bit"
            );
        }
    }
}
