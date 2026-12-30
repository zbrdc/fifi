//! Opt-in native Metal serving adapter for Flash-Next / Qwen4 GGUF (`qwen4exp`) checkpoints.
//!
//! Translates a validated [`GgufModel`] and its shared [`crate::family::recipe::StepPlan`] into a
//! model-agnostic [`GatedSparseModelSpec`] and launches it through [`MetalStepRunner`] and the
//! shared [`spawn_metal_step_engine`] worker.
//!
//! Stays default-off until live Apple Silicon checkpoint qualification completes. Set
//! `FIFI_FLASH_NEXT_METAL=1` to opt in. Set `FIFI_FLASH_NEXT_METAL=0` to roll back.

use crate::{EngError, family::step::metal_profile::MetalSelection};

/// Environment switch opting into native Metal GGUF serving for `qwen4exp`.
pub(crate) const METAL_ENV: &str = "FIFI_FLASH_NEXT_METAL";

fn bad_cfg(msg: impl std::fmt::Display) -> EngError {
    EngError::BadRequest(format!("engine config: {msg}"))
}

/// Reads the live value of `FIFI_FLASH_NEXT_METAL`, failing closed on non-UTF-8 bytes.
pub(crate) fn read_metal_env() -> Result<Option<String>, EngError> {
    std::env::var_os(METAL_ENV)
        .map(|raw| {
            raw.into_string()
                .map_err(|_| bad_cfg(format!("{METAL_ENV} is not valid UTF-8")))
        })
        .transpose()
}

/// Default context limit for `qwen4exp` on native Metal without an explicit `context`.
pub(crate) const METAL_FLASH_NEXT_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum admitted context limit for `qwen4exp` on native Metal.
pub(crate) const METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT: u32 = super::factory::CONTEXT_LIMIT;

/// Resolves `MetalLaunchSpec::max_seqs` from an optional `flash_next.max_seqs` setting.
#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn resolve_metal_max_seqs(requested: Option<u32>) -> Result<usize, EngError> {
    match requested.unwrap_or(1) {
        0 => Err(bad_cfg("max_seqs must be at least 1, found 0")),
        n => usize::try_from(n).map_err(|_| bad_cfg("max_seqs exceeds the host limit")),
    }
}

/// Pure tri-state selection policy for `FIFI_FLASH_NEXT_METAL`:
/// - `1`: explicit opt-in. Needs `native-metal` on Apple Silicon and a `qwen4exp` GGUF within
///   `METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT`.
/// - `0`: explicit rollback/disable.
/// - unset or empty: default-off during qualification.
/// - any other value: fail closed with `BadRequest`.
pub(crate) fn resolve_flash_next_metal_selection(
    env_flag: Option<&str>,
    has_qwen4_gguf: bool,
    effective_context_limit: u32,
) -> Result<MetalSelection, EngError> {
    match env_flag.map(str::trim) {
        None | Some("") => Ok(MetalSelection::Unavailable(
            "FIFI_FLASH_NEXT_METAL is default-off during qualification",
        )),
        Some("0") => Ok(MetalSelection::ExplicitRollback),
        Some("1") => {
            if !cfg!(all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            )) {
                return Err(bad_cfg(
                    "FIFI_FLASH_NEXT_METAL=1 requires a build with --features native-metal on Apple Silicon",
                ));
            }
            if !has_qwen4_gguf {
                return Err(bad_cfg(
                    "FIFI_FLASH_NEXT_METAL=1 requires a qwen4exp GGUF checkpoint",
                ));
            }
            if effective_context_limit > METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT {
                return Err(bad_cfg(format_args!(
                    "FIFI_FLASH_NEXT_METAL=1 supports context up to {METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT}, found {effective_context_limit}"
                )));
            }
            Ok(MetalSelection::ExplicitOptIn)
        }
        Some(other) => Err(bad_cfg(format_args!(
            "{METAL_ENV} must be 0 or 1, found {other:?}"
        ))),
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
mod launch {
    use super::super::{
        artifact::tokenizer_pin,
        load::gguf::{
            GgufModel, qwen4_step_plan,
            tensors::{Convention, Form, Place, Slot},
        },
        ple::PleDims,
        settings::FlashOptions,
    };
    use super::{METAL_FLASH_NEXT_DEFAULT_CONTEXT_LIMIT, METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT};
    use crate::{
        EngError,
        family::{
            executor::StartedEngine,
            kv_disk::KvCacheSettings,
            recipe::{Global, Role as Wanted, SiteTensor},
            step::{
                attend, delta,
                gated_cuda_load::{RawStageEntry, rewrite_fused_down_inject_half},
                layout::{PositionEncoding, QsaIndexFormat, QsaIndexerSpec},
                metal_runner::{
                    GatedSiteSpec, GatedSparseModelSpec, MetalStepRunner, NgramSpec,
                    SparseIndexerSpec,
                },
                metal_serve::{
                    MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, spawn_metal_step_engine,
                },
                recipe::{Layer, Site},
                rows::HyperDtype,
            },
        },
        kernels::metal::DenseDtype,
        sched::worker::ReadyNote,
        tokenizer::TokenizerBundle,
        weights::{GgufHeader, GgufType},
    };
    use std::path::Path;

    const FAMILY_LABEL: &str = "qwen4exp";
    const QSA_ROW_SPLITS: usize = 16;

    fn tensor_type(header: &GgufHeader, name: &str) -> Result<GgufType, EngError> {
        header
            .tensor(name)
            .map(|t| t.ggml_type())
            .ok_or_else(|| EngError::Checkpoint(format!("{FAMILY_LABEL}: missing tensor {name}")))
    }

    fn push_unique(list: &mut Vec<String>, name: &str) {
        if !list.iter().any(|existing| existing == name) {
            list.push(name.to_owned());
        }
    }

    fn resolve_hyper_dtype(
        header: &GgufHeader,
        layers: &mut [Layer],
        head: &[String; 3],
        (rank, branches): (u64, u64),
        f16_cast: &mut Vec<String>,
        raw_overrides: &mut Vec<RawStageEntry>,
    ) -> Result<HyperDtype, EngError> {
        let mut dtype: Option<HyperDtype> = None;
        let mut check_matrix = |name: &str| -> Result<(), EngError> {
            let ty = tensor_type(header, name)?;
            let mapped = match ty {
                GgufType::F16 => HyperDtype::F16,
                GgufType::Bf16 => HyperDtype::Bf16,
                GgufType::Q80 => HyperDtype::Q80AndF16,
                GgufType::F32 => {
                    push_unique(f16_cast, name);
                    HyperDtype::F16
                }
                other => {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: hyper tensor {name} has unsupported dtype {other:?}"
                    )));
                }
            };
            if let Some(prev) = dtype
                && prev != mapped
            {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: mixed hyper matrix dtypes ({prev:?} vs {mapped:?} at {name})"
                )));
            }
            dtype = Some(mapped);
            Ok(())
        };
        check_matrix(&head[1])?;
        check_matrix(&head[2])?;
        for layer in layers.iter() {
            if let Site::Gated { halves } = &layer.site {
                for half in halves {
                    check_matrix(&half[1])?;
                    check_matrix(&half[2])?;
                }
            }
        }
        let dtype = dtype.ok_or_else(|| {
            EngError::Checkpoint(format!("{FAMILY_LABEL}: no hyper-connection matrices"))
        })?;
        let want_inject = match dtype {
            HyperDtype::Bf16 => GgufType::Bf16,
            HyperDtype::F16 | HyperDtype::Q80AndF16 => GgufType::F16,
        };
        for layer in layers.iter_mut() {
            if let Site::Gated { halves } = &mut layer.site {
                for half in halves {
                    if half[1] == half[3] {
                        let (_, entries) = rewrite_fused_down_inject_half(
                            FAMILY_LABEL,
                            header,
                            half,
                            rank,
                            branches,
                            Some(f16_cast),
                        )?;
                        raw_overrides.extend(entries);
                        continue;
                    }
                    let ty = tensor_type(header, &half[3])?;
                    if ty == GgufType::F32 && want_inject == GgufType::F16 {
                        push_unique(f16_cast, &half[3]);
                    } else if ty != want_inject {
                        return Err(EngError::Checkpoint(format!(
                            "{FAMILY_LABEL}: hyper inject {} has dtype {ty:?}, expected {want_inject:?}",
                            half[3]
                        )));
                    }
                }
            }
        }
        Ok(dtype)
    }

    fn resolve_ple_dtype(
        header: &GgufHeader,
        key: &str,
        value: &str,
        f16_cast: &mut Vec<String>,
    ) -> Result<DenseDtype, EngError> {
        let mut out: Option<DenseDtype> = None;
        for name in [key, value] {
            let ty = tensor_type(header, name)?;
            let mapped = match ty {
                GgufType::F16 => DenseDtype::F16,
                GgufType::Bf16 => DenseDtype::Bf16,
                GgufType::F32 => {
                    f16_cast.push(name.to_owned());
                    DenseDtype::F16
                }
                other => {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: PLE tensor {name} has unsupported dtype {other:?}"
                    )));
                }
            };
            if let Some(prev) = out
                && prev != mapped
            {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: mixed PLE projection dtypes ({prev:?} vs {mapped:?} at {name})"
                )));
            }
            out = Some(mapped);
        }
        out.ok_or_else(|| EngError::Checkpoint(format!("{FAMILY_LABEL}: missing PLE projections")))
    }

    fn classify_tensors(model: &GgufModel) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
        let (mut exclude, mut gamma_f16, mut gamma_f32, mut f16_cast) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for entry in model.map().entries() {
            if entry.place == Place::Ngram {
                exclude.push(entry.name.clone());
            } else if entry.convention == Convention::GammaOnePlusW {
                if matches!(
                    entry.role,
                    Slot::Layer(Wanted::Hyper(_, SiteTensor::Norm))
                        | Slot::Global(Global::HeadSite(SiteTensor::Norm))
                ) {
                    gamma_f16.push(entry.name.clone());
                } else if entry.form != Form::NormPlusOne {
                    gamma_f32.push(entry.name.clone());
                }
            } else if entry.form == Form::Half && entry.convention == Convention::AsStored {
                f16_cast.push(entry.name.clone());
            }
        }
        (exclude, gamma_f16, gamma_f32, f16_cast)
    }

    pub(super) fn sparse_spec(
        dims: attend::IndexerDims,
        format: QsaIndexFormat,
    ) -> Result<SparseIndexerSpec, EngError> {
        QsaIndexerSpec::with_format(dims.ratio, dims.head_dim, format)?;
        Ok(SparseIndexerSpec { dims, format })
    }

    /// Converts a validated [`GgufModel`] into a model-agnostic [`GatedSparseModelSpec`].
    pub(crate) fn gated_sparse_spec_from_gguf(
        model: &GgufModel,
    ) -> Result<GatedSparseModelSpec, EngError> {
        let mut plan = qwen4_step_plan(model)?;
        let cfg = model.config();
        let d = &cfg.dims;
        let head_tensors = ["norm", "down", "up"].map(|s| format!("output_hc_{s}.weight"));
        let (exclude_tensors, gamma_hyper, gamma_one_plus_w_f32, mut f16_cast_raw) =
            classify_tensors(model);
        let header = model.weights.header();
        let mut raw_overrides = Vec::new();
        let hyper_dtype = resolve_hyper_dtype(
            header,
            &mut plan.layers,
            &head_tensors,
            (u64::from(d.rank), u64::from(d.branches)),
            &mut f16_cast_raw,
            &mut raw_overrides,
        )?;
        let (gamma_one_plus_w_f16, gamma_one_plus_w_bf16) = match hyper_dtype {
            HyperDtype::Bf16 => (Vec::new(), gamma_hyper),
            _ => (gamma_hyper, Vec::new()),
        };
        let ngram = match plan.input_rows {
            Some(ir) => {
                let table = header.tensor(&ir.table).ok_or_else(|| {
                    EngError::Checkpoint(format!("{FAMILY_LABEL}: missing {}", ir.table))
                })?;
                let row_dim = table.dims()[0] as usize;
                if table.ggml_type() != GgufType::Iq4Nl || !row_dim.is_multiple_of(32) {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: Metal PLE requires IQ4_NL table rows aligned to 32, found {:?} dim {row_dim}",
                        table.ggml_type()
                    )));
                }
                let ple_dtype = resolve_ple_dtype(header, &ir.key, &ir.value, &mut f16_cast_raw)?;
                let conv_ty = tensor_type(header, &ir.conv)?;
                if conv_ty != GgufType::F32 {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: PLE conv tensor {} must be F32, found {conv_ty:?}",
                        ir.conv
                    )));
                }
                let ple_dims = PleDims {
                    branches: d.branches,
                    hidden: d.hidden,
                    ngram: d.ngram,
                    heads_per_ngram: d.heads_per_ngram,
                    head_dim: d.ple_head_dim,
                    conv_kernel: d.ple_conv,
                    eos: d.eos,
                    eps: d.eps,
                };
                let rows = model.ngram()?;
                Some(NgramSpec {
                    layer: ir.layer as usize,
                    branches: d.branches as usize,
                    hidden: d.hidden as usize,
                    embed: d.ple_embed as usize,
                    rows_per_token: d.ple_heads as usize,
                    row_dim,
                    row_bytes: rows.row_bytes(),
                    conv_kernel: d.ple_conv as usize,
                    ngram: d.ngram as usize,
                    eps: d.eps,
                    scale: 1.0,
                    dtype: ple_dtype,
                    key: ir.key,
                    value: ir.value,
                    norm_key: ir.norm_key,
                    norm_query: ir.norm_query,
                    norm_conv: ir.norm_conv,
                    conv: ir.conv,
                    source: Box::new(rows.source(ple_dims)),
                })
            }
            None => None,
        };
        let half_rot = (d.rotary_dim as usize) / 2;
        let inv_freqs: Vec<f32> = (0..half_rot)
            .map(|i| f64::from(d.theta).powf(-(2.0 * i as f64) / d.rotary_dim as f64) as f32)
            .collect();
        let format = QsaIndexFormat::from_env()?;
        let dims = attend::IndexerDims::new(
            d.idx_heads,
            d.idx_dim,
            d.ratio,
            d.budget,
            d.rotary_dim,
            d.theta,
            d.eps,
        )?;
        let sparse = sparse_spec(dims, format)?;
        Ok(GatedSparseModelSpec {
            family: FAMILY_LABEL,
            layers: plan.layers,
            hidden: d.hidden as usize,
            vocab: d.vocab as usize,
            eps: d.eps,
            delta_dims: Some(delta::Dims {
                key_heads: d.key_heads as usize,
                key_dim: d.key_dim as usize,
                value_heads: d.value_heads as usize,
                value_dim: d.value_dim as usize,
                conv_kernel: d.conv_kernel as usize,
                conv_dim: (2 * d.key_heads * d.key_dim + d.value_heads * d.value_dim) as usize,
            }),
            delta_heads_form: delta::GdnHeadsForm::AddEpsSigmoid,
            attn_dims: attend::Dims {
                heads: d.heads_q as usize,
                kv_heads: d.heads_kv as usize,
                head_dim: d.head_dim as usize,
                rot_dims: d.rotary_dim as usize,
                freq_base: d.theta,
                eps: d.eps,
                scale: 1.0 / (d.head_dim as f32).sqrt(),
                row_splits: QSA_ROW_SPLITS,
            },
            moe_dims: Some((
                d.experts as usize,
                d.top_k as usize,
                d.moe_inter as usize,
                d.shared_inter as usize,
            )),
            inv_freqs,
            position_encoding: PositionEncoding::Rotary {
                rot_dims: d.rotary_dim as usize,
                freq_base_bits: d.theta.to_bits(),
                scaling_factor_bits: 1.0f32.to_bits(),
                original_context: cfg.max_positions as usize,
                sections: [
                    cfg.rope_sections[0],
                    cfg.rope_sections[1],
                    cfg.rope_sections[2],
                ],
                local_freq_base_bits: None,
            },
            gated: GatedSiteSpec {
                branches: d.branches as usize,
                rank: d.rank as usize,
                head_tensors,
                head_dtype: hyper_dtype,
                half_dtypes: [hyper_dtype, hyper_dtype],
            },
            sparse,
            ngram,
            exclude_tensors,
            gamma_one_plus_w_f16,
            gamma_one_plus_w_bf16,
            gamma_one_plus_w_f32,
            f16_cast_raw,
            raw_overrides,
        })
    }

    fn load_tokenizer(
        gguf_path: &Path,
        tokenizer_dir: &Path,
        model: &GgufModel,
    ) -> Result<TokenizerBundle, EngError> {
        let protocol = crate::family::qwen::identity::protocol_of_dims(&model.config().dims)?;
        if tokenizer_dir.as_os_str().is_empty() || !tokenizer_dir.join("tokenizer.json").exists() {
            return crate::tokenizer::gguf::bundle_from_lone_gguf_for(gguf_path, protocol);
        }
        let manifest_path = tokenizer_dir.join("download-manifest.json");
        let pin = if manifest_path.exists() {
            let manifest = std::fs::read(&manifest_path)
                .map_err(|e| EngError::Checkpoint(format!("{FAMILY_LABEL}: read manifest: {e}")))?;
            tokenizer_pin(&manifest, model.config().dims.vocab)?
        } else {
            super::super::load::gguf::admission::observed_pin(
                tokenizer_dir,
                model.config().dims.vocab,
            )?
        };
        TokenizerBundle::load_for(tokenizer_dir, &pin, protocol)
    }

    /// Launches a `qwen4exp` GGUF checkpoint on native Metal (`MetalStepRunner`).
    pub(crate) fn start_metal_gguf(
        model: GgufModel,
        tokenizer_dir: &Path,
        options: Option<&FlashOptions>,
        prefix_reuse: bool,
        kv_cache: Option<&KvCacheSettings>,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        let context_limit = options
            .and_then(|o| o.context)
            .unwrap_or(METAL_FLASH_NEXT_DEFAULT_CONTEXT_LIMIT);
        if !(2..=METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT).contains(&context_limit) {
            return Err(super::bad_cfg(format_args!(
                "context must be between 2 and {METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT}, found {context_limit}"
            )));
        }
        let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(
            options.and_then(|o| o.prefill_chunk),
            context_limit,
        )?;
        let max_seqs = super::resolve_metal_max_seqs(options.and_then(|o| o.max_seqs))?;
        let gguf_path = model.first_path().to_path_buf();
        let bundle = load_tokenizer(&gguf_path, tokenizer_dir, &model)?;
        // Validate the spec synchronously so dtype/layout mismatches fail before spawning.
        let _ = gated_sparse_spec_from_gguf(&model)?;
        let (engine, context_limit) = spawn_metal_step_engine(
            MetalLaunchSpec {
                label: "flash-next metal",
                open_stage: "opening Flash-Next GGUF on Metal",
                family_dir: "flash_next",
                adapter: "flash_next.metal",
                selection_note: "selection=FIFI_FLASH_NEXT_METAL=1".to_owned(),
                gguf_path,
                context_limit,
                max_chunk,
                max_seqs,
                chunk_source,
                bundle: &bundle,
                kv_cache: kv_cache.cloned(),
                reuse_limits: prefix_reuse.then_some(crate::family::executor::KEPT_LIMITS),
                numeric_path: "MetalStepRunner(Gated,QSA,PLE)".to_owned(),
                default_on: false,
                ready_note,
            },
            move |path, cache_rows, max_chunk| {
                // Rebuild inside the worker thread because `NgramRowSource` is `Sync` without `Send`.
                let spec = gated_sparse_spec_from_gguf(&model)?;
                MetalStepRunner::open_gguf_gated_sparse(path, cache_rows, max_chunk, |_| Ok(spec))
            },
        )?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit,
        })
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use launch::start_metal_gguf;

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    use super::launch::{gated_sparse_spec_from_gguf, sparse_spec};
    use super::*;

    #[test]
    fn flash_next_metal_selection_is_default_off_and_fails_closed() {
        assert_eq!(
            resolve_flash_next_metal_selection(None, true, 32_768).unwrap(),
            MetalSelection::Unavailable(
                "FIFI_FLASH_NEXT_METAL is default-off during qualification"
            )
        );
        assert_eq!(
            resolve_flash_next_metal_selection(Some(""), true, 32_768).unwrap(),
            MetalSelection::Unavailable(
                "FIFI_FLASH_NEXT_METAL is default-off during qualification"
            )
        );
        assert_eq!(
            resolve_flash_next_metal_selection(Some("0"), true, 32_768).unwrap(),
            MetalSelection::ExplicitRollback
        );
        let bogus = resolve_flash_next_metal_selection(Some("yes"), true, 32_768)
            .expect_err("invalid value must fail closed");
        assert!(matches!(bogus, EngError::BadRequest(msg) if msg.contains(METAL_ENV)));

        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            assert_eq!(
                resolve_flash_next_metal_selection(Some("1"), true, 32_768).unwrap(),
                MetalSelection::ExplicitOptIn
            );
            let missing = resolve_flash_next_metal_selection(Some("1"), false, 32_768)
                .expect_err("missing gguf must fail");
            assert!(matches!(missing, EngError::BadRequest(msg) if msg.contains("qwen4exp")));
            let over = resolve_flash_next_metal_selection(
                Some("1"),
                true,
                METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT + 1,
            )
            .expect_err("over context must fail");
            assert!(matches!(over, EngError::BadRequest(msg) if msg.contains("context")));
        }

        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        {
            let non_metal = resolve_flash_next_metal_selection(Some("1"), true, 32_768)
                .expect_err("non-metal build must refuse =1");
            assert!(matches!(non_metal, EngError::BadRequest(msg) if msg.contains("native-metal")));
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn flash_next_metal_adapter_refuses_non_qwen4_layer_count() {
        let small = super::super::load::gguf::smallmodel::write_small(7);
        let model = super::super::load::gguf::GgufModel::open(&small.first)
            .expect("open")
            .expect("qwen4exp model");
        let err = match gated_sparse_spec_from_gguf(&model) {
            Err(e) => e,
            Ok(_) => panic!("4-layer small model must be refused"),
        };
        assert!(
            matches!(err, EngError::Checkpoint(ref msg) if msg.contains("matches no model of the family")),
            "expected unmatched model refusal, got {err:?}"
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn assert_non_iq4_nl_ple_refusal(
        geom: super::super::load::gguf::testkit::Geometry,
        retype_fused_q80: bool,
    ) {
        use super::super::load::gguf::testkit::{Spec, write_full};
        use crate::weights::GgufType;
        let mut spec = Spec::for_geometry(&geom);
        spec.retype
            .push(("per_layer_token_embd.weight".to_owned(), GgufType::F16));
        if retype_fused_q80 {
            for layer in 0..geom.layers {
                spec.retype.push((
                    format!("blk.{layer}.hc_attn_down_inject.weight"),
                    GgufType::Q80,
                ));
                spec.retype.push((
                    format!("blk.{layer}.hc_ffn_down_inject.weight"),
                    GgufType::Q80,
                ));
            }
        }
        let written = write_full(&spec, &geom);
        let model = super::super::load::gguf::GgufModel::open(&written.first)
            .expect("open")
            .expect("qwen4exp model");
        let Err(err) = gated_sparse_spec_from_gguf(&model) else {
            panic!("expected PLE refusal")
        };
        assert!(
            matches!(err, EngError::Checkpoint(ref m) if m.contains("IQ4_NL table")),
            "{err:?}"
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn flash_next_metal_sparse_spec_honors_qsa_index_format_and_alignment() {
        use crate::family::step::{attend::IndexerDims, layout::QsaIndexFormat};

        let aligned = IndexerDims::new(4, 128, 4, 2048, 64, 10_000.0, 1e-6).unwrap();
        let default_fmt = QsaIndexFormat::parse_env(None).unwrap();
        assert_eq!(
            sparse_spec(aligned, default_fmt).unwrap().format,
            QsaIndexFormat::F32
        );
        let rollback_fmt = QsaIndexFormat::parse_env(Some("0")).unwrap();
        assert_eq!(
            sparse_spec(aligned, rollback_fmt).unwrap().format,
            QsaIndexFormat::F32
        );
        let opt_in_fmt = QsaIndexFormat::parse_env(Some("1")).unwrap();
        assert_eq!(
            sparse_spec(aligned, opt_in_fmt).unwrap().format,
            QsaIndexFormat::Int8G32
        );
        let unaligned = IndexerDims::new(4, 30, 4, 2048, 30, 10_000.0, 1e-6).unwrap();
        let err = match sparse_spec(unaligned, QsaIndexFormat::Int8G32) {
            Err(e) => e,
            Ok(_) => panic!("unaligned Int8G32 idx_dim must be refused"),
        };
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("multiple of the group 32")),
            "expected alignment refusal, got {err:?}"
        );
        assert_eq!(
            sparse_spec(unaligned, QsaIndexFormat::F32).unwrap().format,
            QsaIndexFormat::F32
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn flash_next_metal_adapter_refuses_non_iq4_nl_ple_table() {
        assert_non_iq4_nl_ple_refusal(
            super::super::load::gguf::testkit::Geometry::flash_next(),
            false,
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn flash_next_metal_adapter_splits_fused_q8_0_down_inject_tensors() {
        assert_non_iq4_nl_ple_refusal(super::super::load::gguf::testkit::Geometry::qwen4(), true);
    }

    #[test]
    fn flash_next_metal_max_seqs_defaults_to_one_and_rejects_zero() {
        assert_eq!(resolve_metal_max_seqs(None).unwrap(), 1);
        assert_eq!(resolve_metal_max_seqs(Some(1)).unwrap(), 1);
        assert_eq!(resolve_metal_max_seqs(Some(4)).unwrap(), 4);
        let err = resolve_metal_max_seqs(Some(0)).expect_err("zero max_seqs must fail");
        assert!(
            matches!(err, EngError::BadRequest(msg) if msg.contains("max_seqs must be at least 1"))
        );
    }
}
