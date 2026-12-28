//! Opt-in shared CUDA [`LoopStep`] serving adapter for Flash-Next / Qwen4 GGUF (`qwen4exp`)
//! checkpoints.
//!
//! Translates a validated [`GgufModel`] and its shared [`StepPlan`] into raw override staging
//! entries (`gated_cuda_load`), native dense/routed weights (`load_planned_native_dense`), a
//! streaming n-gram table (`GgufNgramRows::source`), and a [`LoopStep`] wrapped by
//! [`CardDevice`] and [`serial_reuse_gguf_disk_with_lattice`].
//!
//! Stays default-off until live CUDA checkpoint qualification completes. Set
//! `FIFI_QWEN4_LOOP_STEP=1` to opt in. Set `FIFI_QWEN4_LOOP_STEP=0` to roll back.

use crate::{EngError, family::step::gated_cuda_load::resolve_gated_loop_step_selection};

/// Environment switch opting into shared CUDA `LoopStep` serving for `qwen4exp`.
pub(crate) const LOOP_STEP_ENV: &str = "FIFI_QWEN4_LOOP_STEP";

/// Reads the live value of `FIFI_QWEN4_LOOP_STEP`, failing closed on non-UTF-8 bytes.
pub(crate) fn read_loop_step_env() -> Result<Option<String>, EngError> {
    let Some(raw) = std::env::var_os(LOOP_STEP_ENV) else {
        return Ok(None);
    };
    raw.into_string().map(Some).map_err(|_| {
        EngError::BadRequest(format!("engine config: {LOOP_STEP_ENV} is not valid UTF-8"))
    })
}

/// Pure tri-state opt-in resolver for `FIFI_QWEN4_LOOP_STEP`.
pub(crate) fn resolve_loop_step_selection(
    env_flag: Option<&str>,
    has_qwen4_gguf: bool,
) -> Result<bool, EngError> {
    resolve_gated_loop_step_selection(
        LOOP_STEP_ENV,
        env_flag,
        cfg!(all(feature = "native-cuda", target_os = "linux")),
        has_qwen4_gguf,
    )
}

#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod plan {
    use crate::{
        EngError,
        family::{
            recipe::NgramInput,
            step::{
                gated_cuda_load::{
                    RawStageEntry, RawStageKind, RawTargetDtype, plan_fused_down_inject_entries,
                    planned_raw_stage_bytes,
                },
                recipe::{Layer, Mixer, Scoring, Site},
                rows::HyperDtype,
            },
        },
        weights::{GgufHeader, GgufType},
    };

    pub(super) const FAMILY_LABEL: &str = "qwen4exp";

    pub(super) struct Qwen4RawPlan {
        pub(super) head_dtype: HyperDtype,
        pub(super) layer_dtypes: Vec<[HyperDtype; 2]>,
        pub(super) raw_entries: Vec<RawStageEntry>,
        pub(super) dense_promote: Vec<String>,
        pub(super) ple_dtypes: Option<(GgufType, GgufType)>,
    }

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

    fn hyper_matrix_entry(
        name: &str,
        ty: GgufType,
    ) -> Result<(HyperDtype, RawStageEntry), EngError> {
        match ty {
            GgufType::F16 => Ok((
                HyperDtype::F16,
                RawStageEntry::whole(name, RawStageKind::AsStored, RawTargetDtype::AsStored),
            )),
            GgufType::Bf16 => Ok((
                HyperDtype::Bf16,
                RawStageEntry::whole(name, RawStageKind::AsStored, RawTargetDtype::AsStored),
            )),
            GgufType::Q80 => Ok((
                HyperDtype::Q80AndF16,
                RawStageEntry::whole(name, RawStageKind::AsStored, RawTargetDtype::AsStored),
            )),
            GgufType::F32 => Ok((
                HyperDtype::F16,
                RawStageEntry::whole(name, RawStageKind::CastF16, RawTargetDtype::F16),
            )),
            other => Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: hyper tensor {name} has unsupported dtype {other:?}"
            ))),
        }
    }

    fn hyper_norm_target(dtype: HyperDtype) -> RawTargetDtype {
        match dtype {
            HyperDtype::Bf16 => RawTargetDtype::Bf16,
            HyperDtype::F16 | HyperDtype::Q80AndF16 => RawTargetDtype::F16,
        }
    }

    fn plan_gated_half(
        header: &GgufHeader,
        half: &mut [String; 4],
        rank: u64,
        branches: u64,
        raw_entries: &mut Vec<RawStageEntry>,
    ) -> Result<HyperDtype, EngError> {
        let want_rows = rank.checked_add(branches).ok_or_else(|| {
            EngError::MemoryPlan(format!("{FAMILY_LABEL}: hyper rank + branches overflows"))
        })?;
        let up_ty = tensor_type(header, &half[2])?;
        let (up_dtype, up_entry) = hyper_matrix_entry(&half[2], up_ty)?;
        let (down_dtype, mut half_entries) = if half[1] == half[3] {
            let src = half[1].clone();
            let tensor = header.tensor(&src).ok_or_else(|| {
                EngError::Checkpoint(format!("{FAMILY_LABEL}: missing tensor {src}"))
            })?;
            let dims = tensor.dims();
            if dims.len() != 2 || dims[1] != want_rows {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: fused hyper tensor {src} must be 2D with {want_rows} rows, found {dims:?}"
                )));
            }
            let src_ty = tensor.ggml_type();
            let mapped = match src_ty {
                GgufType::F16 | GgufType::F32 => HyperDtype::F16,
                GgufType::Bf16 => HyperDtype::Bf16,
                GgufType::Q80 => HyperDtype::Q80AndF16,
                other => {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: fused hyper tensor {src} has unsupported dtype {other:?}"
                    )));
                }
            };
            let down_name = format!("{src}::down");
            let inject_name = format!("{src}::inject");
            let entries = plan_fused_down_inject_entries(
                &src,
                src_ty,
                rank,
                branches,
                &down_name,
                &inject_name,
            )?;
            half[1] = down_name;
            half[3] = inject_name;
            (mapped, entries)
        } else {
            let down_ty = tensor_type(header, &half[1])?;
            let (down_dtype, down_entry) = hyper_matrix_entry(&half[1], down_ty)?;
            let inj_ty = tensor_type(header, &half[3])?;
            let want_inj = hyper_norm_target(down_dtype);
            let inj_entry = match (inj_ty, want_inj) {
                (GgufType::F16, RawTargetDtype::F16) | (GgufType::Bf16, RawTargetDtype::Bf16) => {
                    RawStageEntry::whole(&half[3], RawStageKind::AsStored, RawTargetDtype::AsStored)
                }
                (GgufType::F32, RawTargetDtype::F16) => {
                    RawStageEntry::whole(&half[3], RawStageKind::CastF16, RawTargetDtype::F16)
                }
                _ => {
                    return Err(EngError::Checkpoint(format!(
                        "{FAMILY_LABEL}: hyper inject {} has dtype {inj_ty:?}, expected {want_inj:?}",
                        half[3]
                    )));
                }
            };
            (down_dtype, vec![down_entry, inj_entry])
        };
        if down_dtype != up_dtype {
            return Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: mixed hyper site dtypes ({down_dtype:?} vs {up_dtype:?} at {})",
                half[2]
            )));
        }
        let norm_ty = tensor_type(header, &half[0])?;
        if !norm_ty.is_plain_float() {
            return Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: hyper norm {} must be plain float, found {norm_ty:?}",
                half[0]
            )));
        }
        raw_entries.push(RawStageEntry::whole(
            &half[0],
            RawStageKind::GammaOnePlusWShift,
            hyper_norm_target(down_dtype),
        ));
        raw_entries.append(&mut half_entries);
        raw_entries.push(up_entry);
        Ok(down_dtype)
    }

    fn plan_indexer_entries(
        header: &GgufHeader,
        layer: &Layer,
        raw_entries: &mut Vec<RawStageEntry>,
        dense_promote: &mut Vec<String>,
    ) -> Result<(), EngError> {
        let Mixer::Attend {
            scoring: Scoring::Sparse { indexer, .. },
            ..
        } = &layer.mixer
        else {
            return Ok(());
        };
        for proj in [&indexer.names.query, &indexer.names.key] {
            if tensor_type(header, proj)? == GgufType::Bf16 {
                push_unique(dense_promote, proj);
            }
        }
        for norm in [&indexer.names.q_norm, &indexer.names.k_norm] {
            let ty = tensor_type(header, norm)?;
            if !ty.is_plain_float() {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: indexer norm {norm} must be plain float, found {ty:?}"
                )));
            }
            raw_entries.push(RawStageEntry::whole(
                norm,
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::F32,
            ));
        }
        Ok(())
    }

    fn plan_ngram_entries(
        header: &GgufHeader,
        ir: &NgramInput,
        raw_entries: &mut Vec<RawStageEntry>,
    ) -> Result<(GgufType, GgufType), EngError> {
        let key_ty = tensor_type(header, &ir.key)?;
        let value_ty = tensor_type(header, &ir.value)?;
        let conv_ty = tensor_type(header, &ir.conv)?;
        if conv_ty != GgufType::F32 {
            return Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: PLE conv tensor {} must be F32, found {conv_ty:?}",
                ir.conv
            )));
        }
        for name in [&ir.key, &ir.value, &ir.conv] {
            raw_entries.push(RawStageEntry::whole(
                name,
                RawStageKind::AsStored,
                RawTargetDtype::AsStored,
            ));
        }
        for norm in [&ir.norm_key, &ir.norm_query, &ir.norm_conv] {
            let ty = tensor_type(header, norm)?;
            if !ty.is_plain_float() {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: PLE norm {norm} must be plain float, found {ty:?}"
                )));
            }
            raw_entries.push(RawStageEntry::whole(
                norm,
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::F32,
            ));
        }
        Ok((key_ty, value_ty))
    }

    /// Plans raw override entries, derived fused hyper names, per-layer hyper dtypes, and BF16
    /// dense promotion targets for a `qwen4exp` checkpoint.
    pub(super) fn plan_qwen4_raw_overrides(
        header: &GgufHeader,
        layers: &mut [Layer],
        head: &[String; 3],
        (rank, branches): (u64, u64),
        input_rows: Option<&NgramInput>,
    ) -> Result<Qwen4RawPlan, EngError> {
        let mut raw_entries = Vec::new();
        let mut dense_promote = Vec::new();
        let (head_down_ty, head_down) =
            hyper_matrix_entry(&head[1], tensor_type(header, &head[1])?)?;
        let (head_up_ty, head_up) = hyper_matrix_entry(&head[2], tensor_type(header, &head[2])?)?;
        if head_down_ty != head_up_ty {
            return Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: mixed head hyper dtypes ({head_down_ty:?} vs {head_up_ty:?})"
            )));
        }
        let head_norm_ty = tensor_type(header, &head[0])?;
        if !head_norm_ty.is_plain_float() {
            return Err(EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: head hyper norm {} must be plain float, found {head_norm_ty:?}",
                head[0]
            )));
        }
        raw_entries.push(RawStageEntry::whole(
            &head[0],
            RawStageKind::GammaOnePlusWShift,
            hyper_norm_target(head_down_ty),
        ));
        raw_entries.push(head_down);
        raw_entries.push(head_up);

        let mut layer_dtypes = Vec::with_capacity(layers.len());
        for layer in layers.iter_mut() {
            let Site::Gated { halves } = &mut layer.site else {
                return Err(EngError::Checkpoint(format!(
                    "{FAMILY_LABEL}: expected Site::Gated on every layer"
                )));
            };
            let d0 = plan_gated_half(header, &mut halves[0], rank, branches, &mut raw_entries)?;
            let d1 = plan_gated_half(header, &mut halves[1], rank, branches, &mut raw_entries)?;
            layer_dtypes.push([d0, d1]);
            plan_indexer_entries(header, layer, &mut raw_entries, &mut dense_promote)?;
        }

        let ple_dtypes = match input_rows {
            Some(ir) => Some(plan_ngram_entries(header, ir, &mut raw_entries)?),
            None => None,
        };
        Ok(Qwen4RawPlan {
            head_dtype: head_down_ty,
            layer_dtypes,
            raw_entries,
            dense_promote,
            ple_dtypes,
        })
    }

    /// Computes exact device byte reserve required for `entries` before loading model weights.
    pub(super) fn planned_override_bytes(
        header: &GgufHeader,
        entries: &[RawStageEntry],
    ) -> Result<u64, EngError> {
        let mut total = 0u64;
        for entry in entries {
            let src = entry.source_name();
            let info = header.tensor(src).ok_or_else(|| {
                EngError::Checkpoint(format!("{FAMILY_LABEL}: missing tensor {src}"))
            })?;
            let bytes = planned_raw_stage_bytes(
                &entry.name,
                info.ggml_type(),
                info.dims(),
                entry.kind,
                entry.target,
                entry.rows,
            )?;
            total = total.checked_add(bytes).ok_or_else(|| {
                EngError::MemoryPlan(format!("{FAMILY_LABEL}: raw override byte total overflows"))
            })?;
        }
        Ok(total)
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod launch {
    use super::super::{
        artifact::tokenizer_pin,
        load::gguf::{GgufModel, qwen4_step_plan},
        ple::PleDims,
        settings::FlashOptions,
    };
    use super::plan::{FAMILY_LABEL, plan_qwen4_raw_overrides, planned_override_bytes};
    use crate::{
        EngError,
        family::{
            engine_announce::spawn_planned_engine,
            executor::StartedEngine,
            kv_disk::KvCacheSettings,
            mem::{ResourceCategory, ResourceLedger},
            project::cuda::{CudaWeights, served_admission},
            step::{
                attend,
                card_device::{CardDevice, acquire_card_guard, embed_table_keep_free},
                delta::{self, GdnHeadsForm},
                dormant_exec::StepPlanSpec,
                expert_store::load_planned_native_dense,
                gated_cuda_load::{partition_raw_overrides, stage_raw_cuda_weights},
                input_rows::LoopStepNgramSpec,
                layout::{PositionEncoding, QsaIndexFormat, QsaIndexerSpec},
                loop_shape::LoopShape,
                loop_step::step::{LoopStep, MAX_SPLITS, Routing, StepExtensions, StepSpec},
                prefill_geometry::PrefillGeometry,
                recipe::{Layer, gate_fuses, tensors as recipe_tensors},
                site::GatedSpec,
                stepper::serial_reuse_gguf_disk_with_lattice,
            },
        },
        kernels::cuda::{CudaContext, resident::dense_gemv::DenseDtype},
        sched::worker::ReadyNote,
        tokenizer::TokenizerBundle,
        weights::GgufType,
    };
    use std::{path::Path, rc::Rc, sync::Arc, time::Instant};

    fn ple_dense_dtype(name: &str, ty: GgufType) -> Result<DenseDtype, EngError> {
        if ty == GgufType::F32 {
            return Ok(DenseDtype::F32);
        }
        DenseDtype::from_gguf(ty).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "{FAMILY_LABEL}: PLE tensor {name} has unsupported dtype {ty:?}"
            ))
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

    fn build_step_spec(
        model: &GgufModel,
        layers: &[Layer],
        head_names: &[String; 3],
        head_dtype: crate::family::step::rows::HyperDtype,
        layer_dtypes: &[[crate::family::step::rows::HyperDtype; 2]],
        ngram: Option<LoopStepNgramSpec>,
        cache_rows: usize,
        q8_kv: bool,
    ) -> Result<StepSpec, EngError> {
        let cfg = model.config();
        let d = &cfg.dims;
        let hidden = d.hidden as usize;
        let heads_q = d.heads_q as usize;
        let heads_kv = d.heads_kv as usize;
        let head_dim = d.head_dim as usize;
        let key_heads = d.key_heads as usize;
        let key_dim = d.key_dim as usize;
        let value_heads = d.value_heads as usize;
        let value_dim = d.value_dim as usize;
        let conv_kernel = d.conv_kernel as usize;
        let conv_dim = (2 * key_heads * key_dim) + (value_heads * value_dim);
        let rot_dims = d.rotary_dim as usize;
        let row_splits = if q8_kv {
            crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
        } else {
            MAX_SPLITS
        };
        let attn_dims = attend::Dims {
            heads: heads_q,
            kv_heads: heads_kv,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            eps: d.eps,
            rot_dims,
            freq_base: d.theta,
            row_splits,
        };
        let delta_dims = delta::Dims {
            key_heads,
            key_dim,
            value_heads,
            value_dim,
            conv_kernel,
            conv_dim,
        };
        let format = QsaIndexFormat::from_env()?;
        let idx_spec = QsaIndexerSpec::with_format(d.ratio, d.idx_dim, format)?;
        let delta_slots = layers
            .iter()
            .filter(|l| matches!(l.mixer, crate::family::step::recipe::Mixer::Delta { .. }))
            .count();
        let attend_slots = layers
            .iter()
            .filter(|l| matches!(l.mixer, crate::family::step::recipe::Mixer::Attend { .. }))
            .count();
        let plan_spec = StepPlanSpec::from_parts(
            FAMILY_LABEL,
            [
                delta_slots,
                conv_dim * conv_kernel.saturating_sub(1),
                value_heads * key_dim * value_dim,
                attend_slots,
            ],
            [heads_q, heads_kv, head_dim],
            false,
            (
                rot_dims,
                [
                    cfg.rope_sections[0] as usize,
                    cfg.rope_sections[1] as usize,
                    cfg.rope_sections[2] as usize,
                    0,
                ],
                d.theta,
                1.0,
                cfg.max_positions as usize,
            ),
        )
        .with_layers_of(layers)?
        .with_indexer(idx_spec);
        let inv_freq: Vec<f32> = (0..(rot_dims / 2))
            .map(|i| f64::from(d.theta).powf(-(2.0 * i as f64) / d.rotary_dim as f64) as f32)
            .collect();
        let first_half = layer_dtypes
            .first()
            .copied()
            .unwrap_or([head_dtype, head_dtype]);
        Ok(StepSpec {
            family: FAMILY_LABEL,
            shape: LoopShape {
                hidden,
                feed_forward: d.moe_inter as usize,
                heads_q,
                heads_kv,
                head_dim,
                delta_key_heads: key_heads,
                delta_key_dim: key_dim,
                delta_value_heads: value_heads,
                delta_value_dim: value_dim,
                conv_kernel,
                vocab: d.vocab as usize,
                context: cache_rows,
                eps: d.eps,
            },
            routing: Routing::PLAIN,
            layers: layers.to_vec(),
            experts: Some((d.experts as usize, d.top_k as usize)),
            gated_shared: true,
            dense_ff: d.moe_inter as usize,
            shared_ff: d.shared_inter as usize,
            has_gate: true,
            delta_dims,
            attn_dims,
            attn_slot_dims: vec![attn_dims; attend_slots],
            attn_slot_window: vec![None; attend_slots],
            inv_freq,
            softcap: None,
            embed_norm_eps: None,
            mamba_dims: None,
            ungated_moe_rule: None,
            extensions: StepExtensions {
                streams: d.branches as usize,
                gated_site: Some(GatedSpec {
                    branches: d.branches as usize,
                    rank: d.rank as usize,
                    head_names: head_names.clone(),
                    dtypes: [first_half[0], first_half[1], head_dtype],
                    layer_dtypes: layer_dtypes.to_vec(),
                }),
                gdn_form: GdnHeadsForm::AddEpsSigmoid,
                ngram,
                ..Default::default()
            },
            plan_spec,
        })
    }

    /// Launches a `qwen4exp` GGUF checkpoint through the shared CUDA [`LoopStep`] stack.
    pub(crate) fn start_qwen4_loop_step(
        model: GgufModel,
        tokenizer_dir: &Path,
        options: Option<&FlashOptions>,
        prefix_reuse: bool,
        kv_cache: Option<&KvCacheSettings>,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        if kv_cache.is_some() {
            return Err(EngError::BadRequest(
                "engine config: kv_cache disk persistence is not yet supported on FIFI_QWEN4_LOOP_STEP=1"
                    .to_owned(),
            ));
        }
        let mut plan = qwen4_step_plan(&model)?;
        let cfg = model.config();
        let d = &cfg.dims;
        let head_names = ["norm", "down", "up"].map(|s| format!("output_hc_{s}.weight"));
        let raw_plan = plan_qwen4_raw_overrides(
            model.weights.header(),
            &mut plan.layers,
            &head_names,
            (u64::from(d.rank), u64::from(d.branches)),
            plan.input_rows.as_ref(),
        )?;
        let override_bytes = planned_override_bytes(model.weights.header(), &raw_plan.raw_entries)?;
        let mut all_names = recipe_tensors(&plan.layers);
        all_names.extend(head_names.iter().cloned());
        all_names.push("output.weight".to_owned());
        if let Some(ir) = &plan.input_rows {
            all_names.extend([
                ir.key.clone(),
                ir.value.clone(),
                ir.norm_key.clone(),
                ir.norm_query.clone(),
                ir.norm_conv.clone(),
                ir.conv.clone(),
            ]);
        }
        let (loader_names, deduped_overrides) =
            partition_raw_overrides(&all_names, &raw_plan.raw_entries)?;
        let ngram_spec = match (plan.input_rows, raw_plan.ple_dtypes) {
            (Some(ir), Some((key_ty, value_ty))) => {
                let table = model.weights.header().tensor(&ir.table).ok_or_else(|| {
                    EngError::Checkpoint(format!("{FAMILY_LABEL}: missing {}", ir.table))
                })?;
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
                let row_bytes = rows.row_bytes();
                Some(LoopStepNgramSpec {
                    layer: ir.layer as usize,
                    branches: d.branches as usize,
                    hidden: d.hidden as usize,
                    embed: d.ple_embed as usize,
                    rows_per_token: d.ple_heads as usize,
                    row_dim: table.dims()[0] as usize,
                    row_bytes,
                    conv_kernel: d.ple_conv as usize,
                    ngram: d.ngram as usize,
                    scale: 1.0,
                    key_dtype: ple_dense_dtype(&ir.key, key_ty)?,
                    value_dtype: ple_dense_dtype(&ir.value, value_ty)?,
                    names: [
                        ir.key,
                        ir.value,
                        ir.norm_key,
                        ir.norm_query,
                        ir.norm_conv,
                        ir.conv,
                    ],
                    source: Arc::new(rows.source(ple_dims)),
                })
            }
            _ => None,
        };
        let has_ngram = ngram_spec.is_some();
        if prefix_reuse && has_ngram {
            eprintln!(
                "qwen4 loop_step: prefix reuse disabled for n-gram PLE checkpoint (keep/put_back unsupported)"
            );
        }
        let gguf_path = model.first_path().to_path_buf();
        let bundle = load_tokenizer(&gguf_path, tokenizer_dir, &model)?;
        let eos = bundle.eos_ids().to_vec();
        let vocab = d.vocab as usize;
        let hidden = d.hidden as usize;
        let text_identity = *bundle.identity();
        let requested = options.and_then(|o| o.context).map(|v| v as usize);
        let trained = cfg.max_positions.min(super::super::factory::CONTEXT_LIMIT) as usize;
        let piece_rows = options
            .and_then(|o| o.prefill_chunk)
            .map_or_else(|| PrefillGeometry::default().piece_rows, |v| v as usize);
        let geometry = PrefillGeometry {
            piece_rows,
            flag: "flash_next.prefill_chunk",
        };
        geometry.check_capacity(hidden)?;
        let mut dense_list = raw_plan.dense_promote;
        if let Some(out) = model.weights.header().tensor("output.weight")
            && out.ggml_type().is_plain_float()
        {
            dense_list.push("output.weight".to_owned());
        }
        let pos_enc = PositionEncoding::rotary(
            d.rotary_dim as usize,
            d.theta,
            1.0,
            cfg.max_positions as usize,
            [
                cfg.rope_sections[0],
                cfg.rope_sections[1],
                cfg.rope_sections[2],
            ],
            None,
        );
        let mut guard = acquire_card_guard()?;
        let (engine, context_limit) =
            spawn_planned_engine(piece_rows, ready_note, "the card", move |_, announce| {
                let began = Instant::now();
                let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
                let gguf = Arc::clone(&model.weights);
                let (keep_free, _) = embed_table_keep_free(&gguf, true);
                let fuses = gate_fuses(&plan.layers, d.head_dim as usize);
                let reserve = keep_free.saturating_add(override_bytes);
                let (mut loaded, _spill_plan) = load_planned_native_dense(
                    FAMILY_LABEL,
                    &ctx,
                    &gguf,
                    &plan.layers,
                    &loader_names,
                    &dense_list,
                    &fuses,
                    reserve,
                    &["FIFI_HOST_EXPERT_BYTES"],
                )?;
                let raw_weights = stage_raw_cuda_weights(&ctx, &gguf, &deduped_overrides)?;
                if let Some(ledger) =
                    ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(&ctx))?
                {
                    loaded.merge_raw_funded(
                        raw_weights,
                        &ledger,
                        ResourceCategory::DenseWeights,
                    )?;
                } else {
                    loaded.merge_raw(raw_weights)?;
                }
                guard.commit();
                let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
                let init_spec = build_step_spec(
                    &model,
                    &plan.layers,
                    &head_names,
                    raw_plan.head_dtype,
                    &raw_plan.layer_dtypes,
                    ngram_spec.clone(),
                    requested.unwrap_or(trained),
                    false,
                )?;
                let mut expert_store = None;
                let mut step = LoopStep::open_spec_planned(
                    ctx,
                    loaded,
                    init_spec.plan_spec,
                    trained,
                    requested,
                    keep_free,
                    1,
                    true,
                    &mut expert_store,
                    piece_rows,
                    |q8| {
                        build_step_spec(
                            &model,
                            &plan.layers,
                            &head_names,
                            raw_plan.head_dtype,
                            &raw_plan.layer_dtypes,
                            ngram_spec.clone(),
                            requested.unwrap_or(trained),
                            q8,
                        )
                    },
                )?;
                step.configure_dormant_identity(gguf.header(), true)?;
                let numeric_path = step.numeric_path();
                let rows = step.cache_rows();
                let device = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0)?;
                announce(u32::try_from(rows).unwrap_or(u32::MAX));
                let (plain, session) = serial_reuse_gguf_disk_with_lattice(
                    device,
                    eos,
                    vocab,
                    rows,
                    piece_rows,
                    piece_rows,
                    "flash_next",
                    "flash_next.loop_step",
                    None,
                    prefix_reuse && !has_ngram,
                    &gguf_path,
                    gguf.header(),
                    &text_identity,
                    &pos_enc,
                    numeric_path,
                )?;
                eprintln!(
                    "qwen4 loop_step cuda: ready in {:.1} s; serves {rows} positions",
                    began.elapsed().as_secs_f64()
                );
                Ok((plain, session))
            })?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit,
        })
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use launch::start_qwen4_loop_step;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifi_qwen4_loop_step_selection_is_default_off_and_fails_closed() {
        assert!(!resolve_loop_step_selection(None, true).unwrap());
        assert!(!resolve_loop_step_selection(Some(""), true).unwrap());
        assert!(!resolve_loop_step_selection(Some("0"), true).unwrap());
        let bogus = resolve_loop_step_selection(Some("yes"), true)
            .expect_err("invalid value must fail closed");
        assert!(matches!(bogus, EngError::BadRequest(msg) if msg.contains(LOOP_STEP_ENV)));

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            assert!(resolve_loop_step_selection(Some("1"), true).unwrap());
            let missing =
                resolve_loop_step_selection(Some("1"), false).expect_err("missing gguf must fail");
            assert!(matches!(missing, EngError::BadRequest(msg) if msg.contains("GGUF")));
        }

        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            let non_cuda = resolve_loop_step_selection(Some("1"), true)
                .expect_err("non-cuda build must refuse =1");
            assert!(matches!(non_cuda, EngError::BadRequest(msg) if msg.contains("native-cuda")));
        }
    }

    #[cfg(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    fn plan_qwen4_raw_overrides_handles_fused_q80_and_split_f32_geometries() {
        use super::plan::{plan_qwen4_raw_overrides, planned_override_bytes};
        use crate::family::qwen::flash_next::load::gguf::{GgufModel, qwen4_step_plan, testkit};
        use crate::family::step::{
            gated_cuda_load::partition_raw_overrides, recipe::tensors as recipe_tensors,
            rows::HyperDtype,
        };
        use crate::weights::GgufType;

        // 1. Fused Q8_0 Qwen4-35B-A3B checkpoint.
        let qwen4_geom = testkit::Geometry::qwen4();
        let qwen4_file =
            testkit::write_full(&testkit::Spec::for_geometry(&qwen4_geom), &qwen4_geom);
        let qwen4 = GgufModel::open(&qwen4_file.first)
            .expect("open qwen4")
            .expect("qwen4exp");
        let mut plan = qwen4_step_plan(&qwen4).expect("qwen4_step_plan");
        let head = ["norm", "down", "up"].map(|s| format!("output_hc_{s}.weight"));
        let raw_plan = plan_qwen4_raw_overrides(
            qwen4.weights.header(),
            &mut plan.layers,
            &head,
            (
                u64::from(qwen4.config().dims.rank),
                u64::from(qwen4.config().dims.branches),
            ),
            plan.input_rows.as_ref(),
        )
        .expect("plan fused qwen4");
        assert_eq!(raw_plan.head_dtype, HyperDtype::Q80AndF16);
        assert_eq!(raw_plan.layer_dtypes.len(), 40);
        assert!(
            raw_plan
                .layer_dtypes
                .iter()
                .all(|&d| d == [HyperDtype::Q80AndF16, HyperDtype::Q80AndF16])
        );
        assert!(
            raw_plan
                .raw_entries
                .iter()
                .any(|e| e.name.ends_with("::down"))
        );
        assert!(
            raw_plan
                .raw_entries
                .iter()
                .any(|e| e.name.ends_with("::inject"))
        );
        assert!(
            raw_plan
                .dense_promote
                .iter()
                .any(|n| n == "blk.3.indexer.q_proj.weight")
        );
        assert!(
            planned_override_bytes(qwen4.weights.header(), &raw_plan.raw_entries).expect("bytes")
                > 0
        );
        assert_eq!(raw_plan.ple_dtypes, Some((GgufType::Q80, GgufType::Q80)));

        let all_names = recipe_tensors(&plan.layers);
        let (loader_names, deduped) =
            partition_raw_overrides(&all_names, &raw_plan.raw_entries).expect("partition");
        assert!(!loader_names.iter().any(|n| n.contains("hc_attn_")));
        assert!(!loader_names.iter().any(|n| n.contains("ple_key")));
        assert!(!deduped.is_empty());

        // 2. Split F32 hyper-connection checkpoint arm (down/up/inject F32 -> CastF16, norm -> F16).
        let split_header = {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("split-f32.gguf");
            let tensors: Vec<(&str, GgufType, &[u64])> = vec![
                ("output_hc_norm.weight", GgufType::F32, &[32]),
                ("output_hc_down.weight", GgufType::F32, &[32, 4]),
                ("output_hc_up.weight", GgufType::F32, &[4, 32]),
                ("blk.0.hc_attn_norm.weight", GgufType::F32, &[32]),
                ("blk.0.hc_attn_down.weight", GgufType::F32, &[32, 4]),
                ("blk.0.hc_attn_up.weight", GgufType::F32, &[4, 32]),
                ("blk.0.hc_attn_inject.weight", GgufType::F32, &[32, 2]),
                ("blk.0.hc_ffn_norm.weight", GgufType::F32, &[32]),
                ("blk.0.hc_ffn_down.weight", GgufType::F32, &[32, 4]),
                ("blk.0.hc_ffn_up.weight", GgufType::F32, &[4, 32]),
                ("blk.0.hc_ffn_inject.weight", GgufType::F32, &[32, 2]),
            ];
            let mut buf = b"GGUF".to_vec();
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            let mut at = 0u64;
            for (name, ty, dims) in &tensors {
                buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in *dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&ty.id().to_le_bytes());
                buf.extend_from_slice(&at.to_le_bytes());
                let elems: u64 = dims.iter().product();
                at = (at + elems * 4 + 31) & !31;
            }
            let data_start = (buf.len() + 31) & !31;
            buf.resize(data_start + at as usize, 0);
            std::fs::write(&path, &buf).expect("write split gguf");
            let mut file = std::fs::File::open(&path).expect("open split gguf");
            crate::weights::GgufHeader::parse(&mut file, buf.len() as u64, 1 << 20)
                .expect("parse split gguf")
        };
        let mut split_layers = vec![crate::family::step::recipe::Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Gated {
                halves: [
                    [
                        "blk.0.hc_attn_norm.weight".to_owned(),
                        "blk.0.hc_attn_down.weight".to_owned(),
                        "blk.0.hc_attn_up.weight".to_owned(),
                        "blk.0.hc_attn_inject.weight".to_owned(),
                    ],
                    [
                        "blk.0.hc_ffn_norm.weight".to_owned(),
                        "blk.0.hc_ffn_down.weight".to_owned(),
                        "blk.0.hc_ffn_up.weight".to_owned(),
                        "blk.0.hc_ffn_inject.weight".to_owned(),
                    ],
                ],
            },
            mixer: crate::family::step::recipe::Mixer::None,
            forward: crate::family::step::recipe::Forward::None,
        }];
        let split_plan =
            plan_qwen4_raw_overrides(&split_header, &mut split_layers, &head, (4, 2), None)
                .expect("plan split f32");
        assert_eq!(split_plan.head_dtype, HyperDtype::F16);
        assert_eq!(
            split_plan.layer_dtypes,
            vec![[HyperDtype::F16, HyperDtype::F16]]
        );
        assert!(
            split_plan
                .raw_entries
                .iter()
                .all(|e| !e.name.contains("::"))
        );
        assert!(
            planned_override_bytes(&split_header, &split_plan.raw_entries).expect("split bytes")
                > 0
        );
    }
}
