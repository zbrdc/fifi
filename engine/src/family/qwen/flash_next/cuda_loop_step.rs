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

/// Validates a captured `FIFI_QWEN4_LOOP_STEP` value, failing closed on non-UTF-8 bytes.
pub(crate) fn parse_loop_step_env(raw: Option<&std::ffi::OsStr>) -> Result<Option<&str>, EngError> {
    let Some(raw) = raw else { return Ok(None) };
    raw.to_str().map(Some).ok_or_else(|| {
        EngError::BadRequest(format!("engine config: {LOOP_STEP_ENV} is not valid UTF-8"))
    })
}

/// Reads the live value of `FIFI_QWEN4_LOOP_STEP`, failing closed on non-UTF-8 bytes.
pub(crate) fn read_loop_step_env() -> Result<Option<String>, EngError> {
    let raw = std::env::var_os(LOOP_STEP_ENV);
    Ok(parse_loop_step_env(raw.as_deref())?.map(str::to_owned))
}

/// Validates `flash_next.max_seqs` for the serial single-session `FIFI_QWEN4_LOOP_STEP` path.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code)
)]
pub(crate) fn check_max_seqs(max_seqs: Option<u32>) -> Result<(), EngError> {
    match max_seqs {
        None | Some(1) => Ok(()),
        Some(0) => Err(EngError::BadRequest(
            "engine config: flash_next.max_seqs must be at least 1, found 0".to_owned(),
        )),
        Some(n) => Err(EngError::BadRequest(format!(
            "engine config: flash_next.max_seqs={n} is not supported under {LOOP_STEP_ENV}=1 (serial single-session scope only; see #604)"
        ))),
    }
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
const FAMILY_LABEL: &str = "qwen4exp";

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod launch {
    use super::super::{
        artifact::tokenizer_pin,
        load::gguf::{GgufModel, qwen4_step_plan},
        ple::PleDims,
        settings::FlashOptions,
    };
    use super::FAMILY_LABEL;
    use crate::{
        EngError,
        family::{
            engine_announce::spawn_planned_engine,
            executor::StartedEngine,
            kv_disk::KvCacheSettings,
            mem::{ResourceCategory, ResourceLedger},
            project::cuda::served_admission,
            step::{
                attend,
                card_device::{CardDevice, embed_table_keep_free},
                delta::{self, GdnHeadsForm},
                dormant_exec::{
                    StepPlanSpec, step_bytes_per_position, step_indexer_fixed_bytes,
                    step_session_fixed_bytes,
                },
                expert_store::{
                    DirectCompactedOpenSpec, direct_compacted_step_reserve_bytes,
                    load_planned_native_dense_or_compacted_store,
                },
                ffn,
                gated_cuda_load::{
                    partition_raw_overrides, plan_gated_raw_overrides, planned_raw_overrides_bytes,
                    stage_raw_cuda_weights,
                },
                input_rows::LoopStepNgramSpec,
                layout::{PositionEncoding, QsaIndexFormat, QsaIndexerSpec},
                loop_shape::LoopShape,
                loop_step::step::{LoopStep, MAX_SPLITS, Routing, StepExtensions, StepSpec},
                moe,
                prefill_geometry::PrefillGeometry,
                recipe::{
                    Layer, dense_tensors as recipe_dense_tensors, gate_fuses,
                    tensors as recipe_tensors,
                },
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

    fn rewrite_planned_layers(
        model: &GgufModel,
        head_names: &[String; 3],
    ) -> Result<Vec<Layer>, EngError> {
        let d = &model.config().dims;
        let mut plan = qwen4_step_plan(model)?;
        plan_gated_raw_overrides(
            FAMILY_LABEL,
            model.weights.header(),
            &mut plan.layers,
            head_names,
            (u64::from(d.rank), u64::from(d.branches)),
            plan.input_rows.as_ref(),
        )?;
        Ok(plan.layers)
    }

    struct HyperSpec<'a> {
        head_names: &'a [String; 3],
        head_dtype: crate::family::step::rows::HyperDtype,
        layer_dtypes: &'a [[crate::family::step::rows::HyperDtype; 2]],
    }

    fn build_step_spec(
        model: &GgufModel,
        layers: Vec<Layer>,
        hyper: HyperSpec<'_>,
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
        .with_layers_of(&layers)?
        .with_indexer(idx_spec);
        let inv_freq: Vec<f32> = (0..(rot_dims / 2))
            .map(|i| f64::from(d.theta).powf(-(2.0 * i as f64) / d.rotary_dim as f64) as f32)
            .collect();
        let first_half = hyper
            .layer_dtypes
            .first()
            .copied()
            .unwrap_or([hyper.head_dtype, hyper.head_dtype]);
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
            layers,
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
                    head_names: hyper.head_names.clone(),
                    dtypes: [first_half[0], first_half[1], hyper.head_dtype],
                    layer_dtypes: hyper.layer_dtypes.to_vec(),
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
        super::check_max_seqs(options.and_then(|o| o.max_seqs))?;
        let mut plan = qwen4_step_plan(&model)?;
        let cfg = model.config();
        let d = &cfg.dims;
        let head_names = ["norm", "down", "up"].map(|s| format!("output_hc_{s}.weight"));
        let raw_plan = plan_gated_raw_overrides(
            FAMILY_LABEL,
            model.weights.header(),
            &mut plan.layers,
            &head_names,
            (u64::from(d.rank), u64::from(d.branches)),
            plan.input_rows.as_ref(),
        )?;
        let override_bytes = planned_raw_overrides_bytes(
            FAMILY_LABEL,
            model.weights.header(),
            &raw_plan.raw_entries,
        )?;
        let mut all_names = recipe_tensors(&plan.layers);
        all_names.extend(head_names.iter().cloned());
        let ngram_meta = match (plan.input_rows, raw_plan.ple_dtypes) {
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
                let key_dtype = ple_dense_dtype(&ir.key, key_ty)?;
                let value_dtype = ple_dense_dtype(&ir.value, value_ty)?;
                let names = [
                    ir.key,
                    ir.value,
                    ir.norm_key,
                    ir.norm_query,
                    ir.norm_conv,
                    ir.conv,
                ];
                all_names.extend(names.iter().cloned());
                Some((
                    ir.layer as usize,
                    table.dims()[0] as usize,
                    key_dtype,
                    value_dtype,
                    names,
                    ple_dims,
                ))
            }
            _ => None,
        };
        let (loader_names, deduped_overrides) =
            partition_raw_overrides(&all_names, &raw_plan.raw_entries)?;
        let gguf_path = model.first_path().to_path_buf();
        let bundle = load_tokenizer(&gguf_path, tokenizer_dir, &model)?;
        let eos = bundle.eos_token_ids().to_vec();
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
        let mut dense_list = recipe_dense_tensors(&plan.layers, Some("output.weight"));
        for name in raw_plan.dense_promote {
            if !dense_list.contains(&name) {
                dense_list.push(name);
            }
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
        let kv_cache = kv_cache.cloned();
        let (engine, context_limit) =
            spawn_planned_engine(piece_rows, ready_note, "the card", move |_, announce| {
                let began = Instant::now();
                let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
                let gguf = Arc::clone(&model.weights);
                let d = &model.config().dims;
                let ngram_spec = match ngram_meta {
                    Some((layer, row_dim, key_dtype, value_dtype, names, ple_dims)) => {
                        let rows = model.ngram()?;
                        let row_bytes = rows.row_bytes();
                        Some(LoopStepNgramSpec {
                            layer,
                            branches: ple_dims.branches as usize,
                            hidden: ple_dims.hidden as usize,
                            embed: d.ple_embed as usize,
                            rows_per_token: d.ple_heads as usize,
                            row_dim,
                            row_bytes,
                            conv_kernel: ple_dims.conv_kernel as usize,
                            ngram: ple_dims.ngram as usize,
                            scale: 1.0,
                            key_dtype,
                            value_dtype,
                            names,
                            source: Arc::new(rows.source(ple_dims)),
                        })
                    }
                    None => None,
                };
                let (keep_free, _) = embed_table_keep_free(&gguf, false);
                let fuses = gate_fuses(&plan.layers, d.head_dim as usize);
                let make_spec = |q8| {
                    build_step_spec(
                        &model,
                        rewrite_planned_layers(&model, &head_names)?,
                        HyperSpec {
                            head_names: &head_names,
                            head_dtype: raw_plan.head_dtype,
                            layer_dtypes: &raw_plan.layer_dtypes,
                        },
                        ngram_spec.clone(),
                        requested.unwrap_or(trained),
                        q8,
                    )
                };
                let init_spec = make_spec(false)?;
                let kv_per_pos = step_bytes_per_position(&init_spec.plan_spec)?;
                let q8_kv = init_spec.plan_spec.q8_kv()?;
                let fixed_state = step_session_fixed_bytes(&init_spec.plan_spec, q8_kv)?;
                let indexer_fixed = step_indexer_fixed_bytes(&init_spec.plan_spec, q8_kv)?;
                let floor_rows = trained.min(piece_rows);
                let reserve_rows = requested.map_or(floor_rows, |r| r.min(trained).max(floor_rows));
                let max_ceiling = requested.map_or(trained, |r| r.min(trained));
                let scratch_bytes =
                    init_spec.plan_scratch_bytes(&ctx, piece_rows, max_ceiling, q8_kv)?;
                let workspace_floor =
                    scratch_bytes.saturating_add(crate::family::mem::DEVICE.admission_margin);
                let step_floor_reserve_bytes = direct_compacted_step_reserve_bytes(
                    keep_free,
                    indexer_fixed,
                    fixed_state,
                    kv_per_pos,
                    reserve_rows,
                    workspace_floor,
                );
                let open_spec = DirectCompactedOpenSpec {
                    label: FAMILY_LABEL,
                    gguf_path: &gguf_path,
                    layers: &plan.layers,
                    loader_names: &loader_names,
                    dense_list: &dense_list,
                    fuses: &fuses,
                    dims: moe::Dims {
                        hidden,
                        inner: d.moe_inter as usize,
                        experts: d.experts as usize,
                        used: d.top_k as usize,
                        gated_shared: true,
                    },
                    join: ffn::Join::Swiglu,
                    piece_rows,
                    keep_free,
                    override_bytes,
                    step_floor_reserve_bytes,
                    kv_bytes_per_cell: kv_per_pos.max(1),
                    override_env_vars: &["FIFI_HOST_EXPERT_BYTES"],
                };
                let (loaded, mut expert_store) =
                    load_planned_native_dense_or_compacted_store(&ctx, &gguf, &open_spec, |dst| {
                        let raw_weights = stage_raw_cuda_weights(&ctx, &gguf, &deduped_overrides)?;
                        if let Some(ledger) =
                            ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(&ctx))?
                        {
                            dst.merge_raw_funded(
                                raw_weights,
                                &ledger,
                                ResourceCategory::DenseWeights,
                            )
                        } else if let Some(admission) = dst.step_admission(None) {
                            dst.merge_raw_step_funded(
                                raw_weights,
                                &admission,
                                ResourceCategory::DenseWeights,
                            )
                        } else {
                            dst.merge_raw(raw_weights)
                        }
                    })?;
                let loaded = Rc::new(loaded);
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
                    make_spec,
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
                    kv_cache.as_ref(),
                    prefix_reuse,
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
    fn fifi_qwen4_loop_step_max_seqs_allows_only_one() {
        check_max_seqs(None).expect("None defaults to single session");
        check_max_seqs(Some(1)).expect("Some(1) fits serial single-session scope");

        let zero = check_max_seqs(Some(0)).expect_err("Some(0) must fail closed");
        assert!(matches!(
            zero,
            EngError::BadRequest(msg)
                if msg.contains("flash_next.max_seqs") && msg.contains("at least 1")
        ));

        for n in [2, 8] {
            let err = check_max_seqs(Some(n)).expect_err("max_seqs > 1 must fail closed");
            assert!(matches!(
                err,
                EngError::BadRequest(msg)
                    if msg.contains(&format!("flash_next.max_seqs={n}"))
                        && msg.contains(LOOP_STEP_ENV)
                        && msg.contains("#604")
            ));
        }
    }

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
        use crate::family::qwen::flash_next::load::gguf::{GgufModel, qwen4_step_plan, testkit};
        use crate::family::step::{
            gated_cuda_load::{
                partition_raw_overrides, plan_gated_raw_overrides, planned_raw_overrides_bytes,
            },
            recipe::{dense_tensors as recipe_dense_tensors, tensors as recipe_tensors},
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
        let raw_plan = plan_gated_raw_overrides(
            FAMILY_LABEL,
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
            planned_raw_overrides_bytes(
                FAMILY_LABEL,
                qwen4.weights.header(),
                &raw_plan.raw_entries
            )
            .expect("bytes")
                > 0
        );
        assert_eq!(raw_plan.ple_dtypes, Some((GgufType::Q80, GgufType::Q80)));

        let dense_list = recipe_dense_tensors(&plan.layers, Some("output.weight"));
        assert!(dense_list.iter().any(|n| n == "output.weight"));
        assert!(
            dense_list
                .iter()
                .any(|n| n == "blk.0.ssm_beta_alpha.weight")
        );
        assert!(
            dense_list
                .iter()
                .any(|n| n == "blk.3.indexer.q_proj.weight")
        );
        assert!(!dense_list.iter().any(|n| n == "blk.0.ffn_gate_inp.weight"));
        assert!(!dense_list.iter().any(|n| n == "blk.0.hc_attn_norm.weight"));
        let all_names = recipe_tensors(&plan.layers);
        assert!(!all_names.iter().any(|n| n == "output_norm.weight"));
        assert_eq!(
            all_names
                .iter()
                .filter(|n| n.as_str() == "output.weight")
                .count(),
            1
        );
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
        let split_plan = plan_gated_raw_overrides(
            FAMILY_LABEL,
            &split_header,
            &mut split_layers,
            &head,
            (4, 2),
            None,
        )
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
            planned_raw_overrides_bytes(FAMILY_LABEL, &split_header, &split_plan.raw_entries)
                .expect("split bytes")
                > 0
        );
    }
}
