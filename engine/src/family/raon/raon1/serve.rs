//! The serving entry of the Raon-1 family: the engine start that `fifisrv` calls for a `raon1`
//! entry. The weights are one GGUF file. The tokenizer bundle comes from the same file.
//!
//! One session per engine, driven by the shared [`SerialDecode`] or [`PooledSessions`] executor
//! with prompt reuse over [`DecodeSession`]. Production CUDA serving uses the shared
//! [`CardDevice`] over [`LoopStep`]. Prompt rows run as chunks without the head. Greedy decode
//! picks tokens on the device for a resident embedding table. Non-greedy requests with
//! `top_k <= 20` or open vocabulary draw via the host-equal device shortlist and softmax-mass
//! certificate. Other requests read the logits row back to the host sampler.

use std::path::Path;

#[cfg(feature = "native-cuda")]
use crate::family::step::progressive_kv as prog_kv;
use crate::{
    EngError, family::executor::StartedEngine, sched::worker::ReadyNote, tokenizer::TokenizerBundle,
};

/// The server-family key a config names to select this family.
pub(crate) const FAMILY: &str = "raon1";

/// Switch for multi-session [`PooledSessions`] serving on Raon-1.
///
/// For an unset switch (or `auto`), Raon-1 applies the scoped hardware + post-weight VRAM admission
/// check. The check requires a discrete Ampere+ GPU with `>= 20 GiB` allocatable VRAM. The check
/// also requires sufficient post-weight headroom to preserve the full single-session ceiling plus
/// `>= 2` concurrent sessions. On qualified cards (e.g. RTX 3090), the family enables
/// `Pooled + Auto + R5`. On constrained cards (e.g. RTX 4050), the family falls back cleanly to
/// serial/`Off`. Explicit `0|false|off|no` always rolls back to serial, and explicit
/// `1|true|on|yes` forces pooled serving.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) const RAON_POOLED_SESSIONS_VAR: &str = "FIFI_RAON_POOLED_SESSIONS";

/// Optional session ceiling for active pooled serving. The default is the global memory-funded
/// target. Only the device/context plan caps an explicit value.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) const RAON_MAX_SEQS_VAR: &str = "FIFI_RAON_MAX_SEQS";

#[cfg(any(test, feature = "native-cuda"))]
const DEFAULT_POOLED_MAX_SEQS: usize = crate::family::seq_plan::GLOBAL_SESSION_TARGET;
#[cfg(any(test, feature = "native-cuda"))]
const MAX_POOLED_SEQS: usize = crate::family::seq_plan::GLOBAL_SESSION_TARGET;

/// The start line of the pooled path. `max_seqs` is a session target: the sentinel prints as
/// `unbounded`, as in the session-count messages of the other families.
#[cfg(any(test, feature = "native-cuda"))]
fn pooled_start_line(
    max_seqs: usize,
    ceiling: impl std::fmt::Display,
    prefix_reuse: bool,
) -> String {
    format!(
        "raon1 cuda: pooled sessions active (max_seqs={}, ceiling={ceiling} cells, prefix_reuse={prefix_reuse})",
        crate::family::seq_plan::format_session_target(max_seqs, "unbounded")
    )
}

#[cfg(feature = "native-cuda")]
fn raon_pool_preference_from_env() -> Result<crate::family::session_park::PoolPreference, EngError>
{
    crate::family::session_park::parse_pool_preference(
        RAON_POOLED_SESSIONS_VAR,
        std::env::var(RAON_POOLED_SESSIONS_VAR).ok().as_deref(),
        RAON_MAX_SEQS_VAR,
        std::env::var(RAON_MAX_SEQS_VAR).ok().as_deref(),
        DEFAULT_POOLED_MAX_SEQS,
        MAX_POOLED_SEQS,
    )
}

/// Switch for opt-in native Metal serving of Raon-1 (`MetalStepRunner` + `open_gguf_mixed_latent`).
///
/// Unset, empty, or `0` keeps Raon-1 Metal disabled. Real GGUF parity and performance
/// qualification on Apple Silicon remain pending. Serving requires `--features native-metal` on
/// macOS aarch64 and explicit `FIFI_RAON_METAL=1`.
pub(crate) const RAON_METAL_ENV: &str = "FIFI_RAON_METAL";

/// Reports whether the caller opts in with `FIFI_RAON_METAL=1`.
pub(crate) fn raon_metal_enabled() -> Result<bool, EngError> {
    crate::family::step::metal_serve::parse_opt_in_flag(
        RAON_METAL_ENV,
        std::env::var(RAON_METAL_ENV).ok().as_deref(),
    )
}

/// Reports true only on macOS aarch64 `native-metal` builds with `FIFI_RAON_METAL=1`.
pub(crate) fn raon_metal_active() -> bool {
    cfg!(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) && raon_metal_enabled().unwrap_or(false)
}

/// Starts the engine thread for the GGUF at `model_path` (the file, or a directory with one Raon-1
/// GGUF). `context_limit` is the configured limit. `None` derives it from device memory.
#[cfg(not(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
)))]
pub fn start_raon1_engine(
    model_path: &Path,
    context_limit: Option<u32>,
    bundle: TokenizerBundle,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let _ = (
        model_path,
        context_limit,
        bundle,
        kv_cache,
        prefix_reuse,
        ready_note,
    );
    Err(EngError::BadRequest(
        "engine config: Raon-1 serves on CUDA (--features native-cuda) or opt-in Apple Silicon Metal (--features native-metal with FIFI_RAON_METAL=1)".into(),
    ))
}

#[cfg(feature = "native-cuda")]
pub use device::start_raon1_engine;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use device::{RaonStep, start_raon1_pooled_engine};
#[cfg(all(
    not(feature = "native-cuda"),
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub use metal_device::start_raon1_engine;

#[cfg(all(
    not(feature = "native-cuda"),
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod metal_device {
    use super::*;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::raon::raon1::recipe::{CONV, CONVS, TIME_RANK, build_loop_layers};
    use crate::family::raon::raon1::{open_raon_1_mini_preview, planned_loop_passes, reference};
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::metal_runner::{MetalStepRunner, MixedLatentMetalSpec};
    use crate::family::step::metal_serve::{
        MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, spawn_metal_step_engine,
    };
    use crate::family::step::{attend::latent, delta, ffn, moe};

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    const DEFAULT_METAL_CONTEXT: u32 = 8_192;
    const MAX_METAL_CONTEXT: u32 = 262_144;

    pub fn start_raon1_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        if !raon_metal_enabled()? {
            return Err(EngError::BadRequest(
                "engine config: Raon-1 native Metal serving requires explicit FIFI_RAON_METAL=1 (opt-in pending real GGUF qualification on Apple Silicon)".into(),
            ));
        }
        let (_, files) = crate::family::gguf_select::candidates(model_path)?;
        let path = files
            .first()
            .map(|file| file.path.clone())
            .ok_or_else(|| EngError::Checkpoint("raon1 metal: no GGUF file found".into()))?;
        let context_limit = context_limit.unwrap_or(DEFAULT_METAL_CONTEXT);
        if !(2..=MAX_METAL_CONTEXT).contains(&context_limit) {
            return Err(EngError::BadRequest(format!(
                "engine config: raon1 Metal context_limit must be between 2 and {MAX_METAL_CONTEXT}, found {context_limit}"
            )));
        }
        let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(None, context_limit)?;
        let (engine, context_limit) = spawn_metal_step_engine(
            MetalLaunchSpec {
                label: "raon1 metal",
                open_stage: "opening Raon-1 Metal GGUF",
                family_dir: "raon1",
                adapter: "step.raon1.metal",
                selection_note: format!("selection=opt_in({RAON_METAL_ENV}=1)"),
                gguf_path: path,
                context_limit,
                max_chunk,
                max_seqs: 1,
                chunk_source,
                bundle: &bundle,
                kv_cache,
                reuse_limits: prefix_reuse.then_some(KEPT_LIMITS),
                numeric_path: format!("raon1-metal-mixed-mla;prefill={max_chunk}"),
                default_on: false,
                ready_note,
            },
            |path, cache_rows, max_chunk| {
                MetalStepRunner::open_gguf_mixed_latent(
                    path,
                    cache_rows,
                    max_chunk,
                    build_raon1_metal_spec,
                )
            },
        )?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit,
        })
    }

    pub(super) fn check_mla_slots(slots: Vec<usize>, len: usize) -> Result<Vec<usize>, EngError> {
        for (slot, &idx) in slots.iter().enumerate() {
            if idx >= len {
                return Err(EngError::Checkpoint(format!(
                    "raon1 metal: attention slot {slot} references out-of-range MLA factor {idx} (factors len {len})"
                )));
            }
        }
        Ok(slots)
    }

    fn build_raon1_metal_spec(
        path: &Path,
        ctx: &crate::kernels::metal::MetalContext,
        weights: &mut crate::kernels::metal::MetalWeights,
        _cache_rows: usize,
        _max_chunk: usize,
    ) -> Result<MixedLatentMetalSpec, EngError> {
        let model = open_raon_1_mini_preview(path, None)?;
        let spec = model.spec();
        let hy = reference::hyper(&model, spec)?;
        if !hy.weights_norm {
            return Err(EngError::Checkpoint(
                "raon1 metal: expert_weights_norm must be true for the shared sigmoid router"
                    .into(),
            ));
        }
        let passes = planned_loop_passes()?;
        let (layers, mla_of_slot) = build_loop_layers(spec, &hy, passes)?;
        let heads = spec.heads as usize;
        let head_dim = spec.head_dim as usize;
        let width = heads * head_dim;
        let rank = spec.kv_latent as usize;
        let rope = (spec.kv_a_width - spec.kv_latent) as usize;
        let conv_kernel = spec.conv_kernel as usize;

        for layer in (0..spec.layers).filter(|l| !spec.mla_layers.contains(l)) {
            let mut taps = Vec::with_capacity(3 * width * conv_kernel);
            for name in CONVS {
                taps.extend(model.read_f32(&format!("blk.{layer}.{name}.weight"))?);
            }
            weights.insert_raw(
                format!("blk.{layer}.{CONV}"),
                ctx.upload(&f32_bytes(&taps))?,
            );
        }

        let mut factors = Vec::with_capacity(spec.mla_layers.len());
        for &layer in spec.mla_layers {
            let wk_b = ctx.upload(&f32_bytes(
                &model.read_f32(&format!("blk.{layer}.attn_k_b.weight"))?,
            ))?;
            let wv_b = ctx.upload(&f32_bytes(
                &model.read_f32(&format!("blk.{layer}.attn_v_b.weight"))?,
            ))?;
            factors.push((wk_b, wv_b));
        }
        let slot_to_factor = check_mla_slots(mla_of_slot, factors.len())?;

        let dense_inter = spec.dense_inter as usize;
        let moe_inter = spec.moe_inter as usize;
        Ok(MixedLatentMetalSpec {
            family: FAMILY,
            hidden: spec.hidden as usize,
            vocab: spec.vocab as usize,
            context: MAX_METAL_CONTEXT as usize,
            eps: hy.norm_eps,
            ffn_join: ffn::Join::Situ {
                beta: hy.situ_beta,
                linear_beta: hy.situ_linear_beta,
            },
            forward_steer: crate::family::raon::raon1::forward_steer_for_passes(
                model.effort(),
                spec,
                passes,
            )?,
            layers,
            delta_dims: delta::Dims {
                key_heads: heads,
                key_dim: head_dim,
                value_heads: heads,
                value_dim: head_dim,
                conv_kernel,
                conv_dim: 3 * width,
            },
            channel_time_rank: TIME_RANK,
            latent_dims: latent::Dims {
                heads,
                head_dim: spec.v_head as usize,
                key_dim: spec.k_head as usize,
                rank,
                rot_dims: rope,
                query_rank: spec.q_lora as usize,
                scale: 1.0 / ((spec.k_head as usize + rope) as f32).sqrt(),
                eps: hy.latent_eps,
            },
            slot_to_factor,
            factors,
            hc_eps: hy.hc_eps,
            hc_magnitude: hy.hc_magnitude,
            moe: Some(moe::Dims {
                hidden: spec.hidden as usize,
                inner: moe_inter,
                experts: spec.experts as usize,
                used: hy.used_experts,
                gated_shared: false,
            }),
            dense_ff: Some(dense_inter),
            shared_ff: Some(moe_inter),
            max_ff: dense_inter.max(moe_inter),
            position_encoding: PositionEncoding::rotary(
                hy.rope_dim,
                10_000.0,
                1.0,
                0,
                [0, 0, 0],
                None,
            ),
        })
    }
}

#[cfg(feature = "native-cuda")]
mod device {
    use super::*;
    use crate::family::engine_announce::spawn_planned_either;
    #[cfg(test)]
    use crate::family::raon::raon1::cuda::Raon1Device;
    use crate::family::raon::raon1::cuda::{CHUNK, RaonLoadMode, open_raon1_card};
    use crate::family::step::pooled_host::pooled_reuse_gguf_disk;
    #[cfg(test)]
    use crate::family::step::stepper::DeviceStepper;
    use crate::family::step::stepper::serial_reuse_gguf_disk;
    use crate::sched::worker::BuiltExecutor;

    /// Test-only served stepper wrapper over [`Raon1Device`].
    #[cfg(test)]
    pub(crate) type RaonStep = DeviceStepper<Raon1Device>;

    fn validate_vocab(model_vocab: usize, eos: &[u32], vocab: usize) -> Result<(), EngError> {
        if eos.is_empty() || eos.iter().any(|&id| id as usize >= model_vocab) {
            return Err(EngError::Checkpoint(
                "raon1 serve: EOS ids must be non-empty and within the vocabulary".into(),
            ));
        }
        if vocab > model_vocab {
            return Err(EngError::Checkpoint(
                "raon1 serve: the tokenizer vocabulary exceeds the checkpoint's".into(),
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn start_raon1_pooled_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        max_seqs: usize,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        start_raon1_with_mode(
            model_path,
            context_limit,
            bundle,
            kv_cache,
            prefix_reuse,
            RaonLoadMode::ForcePooled,
            max_seqs,
            ready_note,
        )
    }

    pub fn start_raon1_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        use crate::family::session_park::PoolPreference;
        let (load_mode, max_seqs) = match raon_pool_preference_from_env()? {
            PoolPreference::ForceSerial => (RaonLoadMode::ForceSerial, 1),
            PoolPreference::ForcePooled(n) => (RaonLoadMode::ForcePooled, n),
            PoolPreference::Auto(n) => (RaonLoadMode::Auto, n),
        };
        start_raon1_with_mode(
            model_path,
            context_limit,
            bundle,
            kv_cache,
            prefix_reuse,
            load_mode,
            max_seqs,
            ready_note,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_raon1_with_mode(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        load_mode: RaonLoadMode,
        max_seqs: usize,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        let (_, files) = crate::family::gguf_select::candidates(model_path)?;
        let path = files
            .first()
            .map(|file| file.path.clone())
            .ok_or_else(|| EngError::Checkpoint("raon1 serve: no GGUF file found".into()))?;
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("raon1 serve: the vocabulary exceeds usize".into())
        })?;
        let wanted = context_limit.map(|limit| limit as usize);
        let (engine, context) =
            spawn_planned_either(CHUNK, ready_note, "raon1", move |_, announce| {
                let t_all = std::time::Instant::now();
                let opened = open_raon1_card(&path, wanted, load_mode, &mut |_| {})?;
                validate_vocab(opened.card.step.vocab(), &eos, vocab)?;
                let (ceiling, trained_ceiling, header, pos_enc, is_pooled) = (
                    opened.ceiling,
                    opened.trained_ceiling,
                    opened.header,
                    opened.pos_enc,
                    opened.pooled,
                );
                let advertised =
                    prog_kv::advertised_context_cells(ceiling, trained_ceiling, is_pooled)?;
                announce(u32::try_from(advertised).unwrap_or(u32::MAX));
                let numeric = format!(
                    "raon1-cuda-f16-mla; {}",
                    crate::kernels::cuda::numeric_switches()
                );
                let t_disk = std::time::Instant::now();
                let built = if is_pooled {
                    let (pooled, session) = pooled_reuse_gguf_disk(
                        opened.card,
                        eos,
                        vocab,
                        CHUNK,
                        max_seqs,
                        false,
                        FAMILY,
                        "step.raon1",
                        kv_cache.as_ref(),
                        prefix_reuse,
                        &path,
                        &header,
                        &text_identity,
                        &pos_enc,
                        numeric,
                    )?;
                    eprintln!("{}", pooled_start_line(max_seqs, ceiling, prefix_reuse));
                    BuiltExecutor::Second(pooled, session)
                } else {
                    let (serial, session) = serial_reuse_gguf_disk(
                        opened.card,
                        eos,
                        vocab,
                        ceiling,
                        CHUNK,
                        FAMILY,
                        "step.raon1",
                        kv_cache.as_ref(),
                        prefix_reuse,
                        &path,
                        &header,
                        &text_identity,
                        &pos_enc,
                        numeric,
                    )?;
                    BuiltExecutor::First(serial, session)
                };
                if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
                    let r = |v: f64| (v * 10.0).round() / 10.0;
                    eprintln!(
                        "fifi: load_profile {}",
                        serde_json::json!({
                            "family": "raon1",
                            "phase": "serve_ready",
                            "pooled": is_pooled,
                            "device_load_ms": r(opened.device_load_ms),
                            "kv_disk_open_ms": r(t_disk.elapsed().as_secs_f64() * 1e3),
                            "total_ms": r(t_all.elapsed().as_secs_f64() * 1e3),
                        })
                    );
                }
                Ok(built)
            })?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit: context,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::session_park::{PoolPreference, parse_pool_preference};

    #[test]
    fn raon_pooled_sessions_preference_uses_shared_parser() {
        let parse = |flag| {
            parse_pool_preference(
                RAON_POOLED_SESSIONS_VAR,
                flag,
                RAON_MAX_SEQS_VAR,
                None,
                DEFAULT_POOLED_MAX_SEQS,
                MAX_POOLED_SEQS,
            )
            .unwrap()
        };
        assert_eq!(parse(None), PoolPreference::Auto(DEFAULT_POOLED_MAX_SEQS));
        assert_eq!(parse(Some("0")), PoolPreference::ForceSerial);
    }

    #[test]
    fn raon_pooled_start_line_names_the_session_target() {
        assert_eq!(
            pooled_start_line(DEFAULT_POOLED_MAX_SEQS, 4096, true),
            "raon1 cuda: pooled sessions active (max_seqs=unbounded, ceiling=4096 cells, prefix_reuse=true)"
        );
        assert_eq!(
            pooled_start_line(8, 4096, false),
            "raon1 cuda: pooled sessions active (max_seqs=8, ceiling=4096 cells, prefix_reuse=false)"
        );
    }

    #[test]
    fn raon_metal_opt_in_flag_defaults_off_and_checks_values() {
        use crate::family::step::metal_serve::parse_opt_in_flag;
        assert!(!parse_opt_in_flag(RAON_METAL_ENV, None).unwrap());
        assert!(!parse_opt_in_flag(RAON_METAL_ENV, Some("")).unwrap());
        assert!(!parse_opt_in_flag(RAON_METAL_ENV, Some("0")).unwrap());
        assert!(parse_opt_in_flag(RAON_METAL_ENV, Some("1")).unwrap());
        assert!(matches!(
            parse_opt_in_flag(RAON_METAL_ENV, Some("yes")),
            Err(EngError::BadRequest(_))
        ));
    }

    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    #[test]
    fn raon_metal_mla_slot_factors_match_recipe_indices() {
        use crate::family::raon::raon1::{
            RAON_1_MINI_PREVIEW, recipe::build_loop_layers, reference::Hyper,
        };
        use crate::family::step::recipe::Mixer;

        let hy = Hyper::default();
        let factor_count = RAON_1_MINI_PREVIEW.mla_layers.len();
        assert_eq!(factor_count, 7);
        assert!(!RAON_1_MINI_PREVIEW.mla_layers.contains(&0));

        let (one_layers, one_pass) = build_loop_layers(RAON_1_MINI_PREVIEW, &hy, 1).unwrap();
        let one_attend = one_layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attend { .. }))
            .count();
        assert_eq!(one_pass, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(one_attend, one_pass.len());
        assert_eq!(
            metal_device::check_mla_slots(one_pass.clone(), factor_count).unwrap(),
            one_pass
        );

        let (two_layers, two_pass) = build_loop_layers(RAON_1_MINI_PREVIEW, &hy, 2).unwrap();
        let two_attend = two_layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attend { .. }))
            .count();
        assert_eq!(two_pass, vec![0, 1, 2, 3, 4, 3, 4, 5, 6]);
        assert_eq!(two_attend, two_pass.len());
        assert_eq!(
            metal_device::check_mla_slots(two_pass.clone(), factor_count).unwrap(),
            two_pass
        );
    }

    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    #[test]
    fn raon_metal_mla_slot_factors_reject_out_of_range_index() {
        let factor_count = 7;
        let bad_idx = 9;
        let err = metal_device::check_mla_slots(vec![0, bad_idx], factor_count).unwrap_err();
        let EngError::Checkpoint(msg) = err else {
            panic!("expected EngError::Checkpoint, got {err:?}");
        };
        assert!(msg.contains("slot 1"), "unexpected error: {msg}");
        assert!(
            msg.contains(&bad_idx.to_string()),
            "unexpected error: {msg}"
        );
        assert!(
            msg.contains(&factor_count.to_string()),
            "unexpected error: {msg}"
        );
    }
}
