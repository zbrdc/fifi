//! Nemotron Bolt E4B loader over the shared [`GemmaStep`] and [`IdsDeviceStep`].
//!
//! Opens validated Bolt E4B GGUF files via [`super::open_bolt_weights`], normalizes legacy or
//! canonical PLE tensor spellings (slicing merged `per_layer_token_embd.weight` via
//! [`super::gguf::ple_rows_from_merged`]), uploads weights with shared `project::cuda::matrix`,
//! and drives inference directly on GPU through `embed_native` + `LoopStep`/`Walk` +
//! `family::step::device_step::IdsDeviceStep`. Zero new kernels and zero duplicate serving code.

use std::path::Path;
use std::rc::Rc;

use super::FAMILY;
use super::gguf::ple_rows_from_merged;
use super::step::{Attention, GemmaStep, Geometry};
use crate::EngError;
use crate::family::project::cuda::matrix::{upload_matrix, upload_matrix_bytes};
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::spec::{AttentionKind, NEMOTRON_BOLT_E4B};
use crate::family::step::device_step::IdsDeviceStep;
use crate::kernels::cuda::CudaContext;
use crate::weights::{GgufType, GgufWeights, MetaValue};

const BOLT_PLE: usize = 256;
const BOLT_SOFTCAP: f32 = 30.0;
const BOLT_ROPE_FREQS_LEN: usize = 256;

/// [`DeviceStep`] over a Bolt E4B checkpoint running on the shared [`GemmaStep`].
pub(crate) type BoltGemmaStep = IdsDeviceStep<GemmaStep>;

/// Builds the Bolt E4B [`Geometry`] from [`NEMOTRON_BOLT_E4B`], with `k_eq_v = false` on all
/// layers (Bolt carries distinct `attn_v.weight` on global layers 5, 11, 17, 23).
pub(crate) fn bolt_geometry(eps: f32) -> Result<Geometry, EngError> {
    let ffn = NEMOTRON_BOLT_E4B
        .feed_forward
        .map(|ff| ff.intermediate as usize)
        .ok_or_else(|| EngError::BadRequest(format!("{FAMILY}: Bolt spec lacks dense MLP")))?;
    let layers_total = NEMOTRON_BOLT_E4B.layers as usize;
    let physical = layers_total - NEMOTRON_BOLT_E4B.kv_shared_layers as usize;
    let mut layers = Vec::with_capacity(layers_total);
    for layer in 0..layers_total {
        let global = NEMOTRON_BOLT_E4B.layers_attention[layer] == AttentionKind::Full;
        let head_dim = if global {
            NEMOTRON_BOLT_E4B.full_head_dim() as usize
        } else {
            NEMOTRON_BOLT_E4B.head_dim as usize
        };
        let kv_source = (layer >= physical)
            .then(|| NEMOTRON_BOLT_E4B.shared_kv_source(layer as u32))
            .transpose()?
            .map(|src| src as usize);
        layers.push(Attention {
            heads: NEMOTRON_BOLT_E4B.heads_q as usize,
            kv_heads: NEMOTRON_BOLT_E4B.heads_kv as usize,
            head_dim,
            window: (!global).then_some(NEMOTRON_BOLT_E4B.sliding_window as usize),
            kv_source,
            k_eq_v: false,
        });
    }
    Ok(Geometry {
        hidden: NEMOTRON_BOLT_E4B.hidden as usize,
        ffn,
        vocab: NEMOTRON_BOLT_E4B.vocab as usize,
        eps,
        logit_softcap: Some(BOLT_SOFTCAP),
        ple_dim: Some(BOLT_PLE),
        layers,
    })
}

fn read_eps(weights: &GgufWeights) -> Result<f32, EngError> {
    match weights
        .header()
        .meta("gemma4.attention.layer_norm_rms_epsilon")
    {
        Some(MetaValue::F32(v)) => Ok(*v),
        Some(MetaValue::F64(v)) => Ok(*v as f32),
        _ => Err(EngError::Checkpoint(
            "gguf model: the normalization epsilon is missing".to_owned(),
        )),
    }
}

fn push_raw(
    out: &mut Vec<CudaWeight>,
    weights: &GgufWeights,
    ctx: &CudaContext,
    src_name: &str,
    dst_name: String,
    len: usize,
) -> Result<(), EngError> {
    let (ty, bytes) = weights.read_tensor(src_name)?;
    if ty != GgufType::F32 || bytes.len() != len * size_of::<f32>() {
        return Err(EngError::Checkpoint(format!(
            "gguf model: tensor {src_name} is {} of {} bytes, expected F32 of {} bytes",
            ty.name(),
            bytes.len(),
            len * size_of::<f32>()
        )));
    }
    out.push(CudaWeight::Raw {
        name: dst_name,
        ty,
        buffer: ctx.upload(&bytes)?,
    });
    Ok(())
}

fn push_matrix(
    out: &mut Vec<CudaWeight>,
    weights: &GgufWeights,
    ctx: &CudaContext,
    src_name: &str,
    dst_name: String,
    k: usize,
    rows: usize,
) -> Result<(), EngError> {
    let weight = upload_matrix(weights, ctx, src_name, k, rows)?;
    out.push(CudaWeight::Native {
        name: dst_name,
        weight,
    });
    Ok(())
}

/// Opens a Bolt E4B GGUF checkpoint onto [`BoltGemmaStep`] with `cells` cached positions.
pub(crate) fn open_bolt_step(
    path: &Path,
    cells: usize,
    ctx: Rc<CudaContext>,
) -> Result<BoltGemmaStep, EngError> {
    let max_cells = NEMOTRON_BOLT_E4B
        .feed_forward
        .map(|ff| ff.context_limit as usize)
        .unwrap_or(65_536);
    if cells == 0 || cells > max_cells {
        return Err(EngError::BadRequest(format!(
            "{FAMILY}: Bolt context cells {cells} must be in 1..={max_cells}"
        )));
    }
    let (file, spelling) = super::open_bolt_weights(path)?;
    let eps = read_eps(&file)?;
    let geom = bolt_geometry(eps)?;
    let (hidden, ffn, vocab, layers_total) = (geom.hidden, geom.ffn, geom.vocab, geom.layers.len());
    let mut tensors = Vec::with_capacity(layers_total * 16 + 6);

    push_matrix(
        &mut tensors,
        &file,
        &ctx,
        "token_embd.weight",
        "token_embd.weight".to_owned(),
        hidden,
        vocab,
    )?;
    push_raw(
        &mut tensors,
        &file,
        &ctx,
        "output_norm.weight",
        "output_norm.weight".to_owned(),
        hidden,
    )?;
    push_raw(
        &mut tensors,
        &file,
        &ctx,
        "rope_freqs.weight",
        "rope_freqs.weight".to_owned(),
        BOLT_ROPE_FREQS_LEN,
    )?;
    push_matrix(
        &mut tensors,
        &file,
        &ctx,
        spelling.ple_model_proj(),
        "per_layer_model_proj.weight".to_owned(),
        hidden,
        layers_total * BOLT_PLE,
    )?;
    push_raw(
        &mut tensors,
        &file,
        &ctx,
        spelling.ple_proj_norm(),
        "per_layer_proj_norm.weight".to_owned(),
        BOLT_PLE,
    )?;

    let merged = match spelling.ple_table(0) {
        Some(_) => None,
        None => {
            let name = spelling.per_layer_token_embd().ok_or_else(|| {
                EngError::Checkpoint(
                    "gguf model: canonical Bolt spelling requires per_layer_token_embd.weight"
                        .to_owned(),
                )
            })?;
            let (ty, bytes) = file.read_tensor(name)?;
            Some((bytes, ty))
        }
    };

    for (layer, attn) in geom.layers.iter().enumerate() {
        let base = format!("blk.{layer}.");
        let q_w = attn.heads * attn.head_dim;
        let kv_w = attn.kv_heads * attn.head_dim;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}attn_norm.weight"),
            format!("{base}attn_norm.weight"),
            hidden,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}attn_q.weight"),
            format!("{base}attn_q.weight"),
            hidden,
            q_w,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}attn_q_norm.weight"),
            format!("{base}attn_q_norm.weight"),
            attn.head_dim,
        )?;
        if attn.kv_source.is_none() {
            push_matrix(
                &mut tensors,
                &file,
                &ctx,
                &format!("{base}attn_k.weight"),
                format!("{base}attn_k.weight"),
                hidden,
                kv_w,
            )?;
            push_raw(
                &mut tensors,
                &file,
                &ctx,
                &format!("{base}attn_k_norm.weight"),
                format!("{base}attn_k_norm.weight"),
                attn.head_dim,
            )?;
            push_matrix(
                &mut tensors,
                &file,
                &ctx,
                &format!("{base}attn_v.weight"),
                format!("{base}attn_v.weight"),
                hidden,
                kv_w,
            )?;
        }
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}attn_output.weight"),
            format!("{base}attn_output.weight"),
            q_w,
            hidden,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}post_attention_norm.weight"),
            format!("{base}post_attention_norm.weight"),
            hidden,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}ffn_norm.weight"),
            format!("{base}ffn_norm.weight"),
            hidden,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}ffn_gate.weight"),
            format!("{base}ffn_gate.weight"),
            hidden,
            ffn,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}ffn_up.weight"),
            format!("{base}ffn_up.weight"),
            hidden,
            ffn,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}ffn_down.weight"),
            format!("{base}ffn_down.weight"),
            ffn,
            hidden,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}post_ffw_norm.weight"),
            format!("{base}post_ffw_norm.weight"),
            hidden,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}layer_output_scale.weight"),
            format!("{base}layer_output_scale.weight"),
            1,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}{}", spelling.ple_gate()),
            format!("{base}inp_gate.weight"),
            hidden,
            BOLT_PLE,
        )?;
        push_matrix(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}{}", spelling.ple_proj()),
            format!("{base}proj.weight"),
            BOLT_PLE,
            hidden,
        )?;
        push_raw(
            &mut tensors,
            &file,
            &ctx,
            &format!("{base}{}", spelling.ple_post_norm()),
            format!("{base}post_norm.weight"),
            hidden,
        )?;
        let table = match spelling.ple_table(layer) {
            Some(src_name) => upload_matrix(&file, &ctx, &src_name, BOLT_PLE, vocab)?,
            None => {
                let (bytes, ty) = merged.as_ref().expect("merged payload read above");
                let slice = ple_rows_from_merged(bytes, *ty, layer, BOLT_PLE, layers_total, vocab)?;
                upload_matrix_bytes(
                    &ctx,
                    &format!("{base}ple_token_embd.weight"),
                    *ty,
                    BOLT_PLE,
                    vocab,
                    &slice,
                )?
            }
        };
        tensors.push(CudaWeight::Native {
            name: format!("{base}ple_token_embd.weight"),
            weight: table,
        });
    }
    drop(merged);
    let weights = CudaWeights::from_weights(tensors)?;
    let step = GemmaStep::new(FAMILY, ctx, weights, geom, cells)?;
    Ok(IdsDeviceStep::new(step))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::recipe::{Mixer, state_writing_prefix};
    use crate::family::step::stepper::DeviceStep;
    use crate::family::step::tail::read_logits_row;

    #[test]
    fn bolt_geometry_matches_spec_and_checks_out() {
        let geom = bolt_geometry(1e-6).expect("bolt geometry");
        assert_eq!(geom.layers.len(), 42);
        assert_eq!(geom.ple_dim, Some(256));
        assert_eq!(geom.logit_softcap, Some(30.0));
        let globals: Vec<usize> = geom
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.window.is_none().then_some(i))
            .collect();
        assert_eq!(globals, vec![5, 11, 17, 23, 29, 35, 41]);
        for (i, a) in geom.layers.iter().enumerate() {
            assert!(!a.k_eq_v, "layer {i} must keep k_eq_v == false");
            if i < 24 {
                assert_eq!(a.kv_source, None);
            } else {
                let expected = if a.window.is_none() { 23 } else { 22 };
                assert_eq!(a.kv_source, Some(expected), "shared layer {i}");
            }
        }
        geom.check(2048).expect("valid Bolt geometry");
        let recipe = geom.recipe();
        assert_eq!(state_writing_prefix(&recipe), 24);
        let layout = geom.layout(&recipe, 2048).expect("Bolt shared-KV layout");
        assert_eq!(layout.attention().len(), 24);
        assert_eq!(layout.attention()[0].physical_rows, 575);
        assert_eq!(layout.attention()[5].physical_rows, 2048);
        let linear_layout = geom
            .layout(&recipe, 512)
            .expect("Bolt linear-plane layout at cells == window");
        assert_eq!(linear_layout.attention()[0].physical_rows, 512);
        let boundary_layout = geom
            .layout(&recipe, 575)
            .expect("Bolt linear-plane layout at cells == ring");
        assert_eq!(boundary_layout.attention()[0].physical_rows, 575);
        let ring_start = geom
            .layout(&recipe, 576)
            .expect("Bolt ring layout at cells == ring + 1");
        assert_eq!(ring_start.attention()[0].physical_rows, 575);
        for (layer, item) in recipe.iter().enumerate() {
            let tensors = item.tensors();
            assert!(
                matches!(item.mixer, Mixer::Attend { .. }),
                "layer {layer} must be attention"
            );
            if layer < 24 {
                assert!(
                    tensors.iter().any(|t| t.ends_with(".attn_v.weight")),
                    "physical layer {layer} (including global) must carry attn_v.weight"
                );
            } else {
                assert!(!tensors.iter().any(|t| t.ends_with(".attn_k.weight")));
                assert!(!tensors.iter().any(|t| t.ends_with(".attn_v.weight")));
            }
        }
    }

    fn argmax(xs: &[f32]) -> (usize, f32) {
        xs.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i, v))
            .expect("non-empty logits")
    }

    fn kl_div(a: &[f32], b: &[f32]) -> f64 {
        let softmax = |xs: &[f32]| -> Vec<f64> {
            let top = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = xs.iter().map(|&x| f64::from(x - top).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        };
        let (p, q) = (softmax(a), softmax(b));
        p.iter()
            .zip(&q)
            .filter(|(p, _)| **p > 0.0)
            .map(|(p, q)| p * (p / q.max(1e-300)).ln())
            .sum()
    }

    #[test]
    #[ignore = "requires leased CUDA and Nemotron Bolt E4B GGUF"]
    fn bolt_gemma_step_matches_bolt_and_benchmarks_sm86() {
        use std::time::Instant;

        let path = std::env::var_os("FIFI_BOLT_GGUF").expect("set FIFI_BOLT_GGUF");
        let path = Path::new(&path);
        let cells: usize = match std::env::var("FIFI_BOLT_CELLS") {
            Ok(v) => v.parse().expect("FIFI_BOLT_CELLS must be a usize"),
            Err(std::env::VarError::NotPresent) => 2048,
            Err(err) => panic!("invalid FIFI_BOLT_CELLS: {err}"),
        };
        let single_row = std::env::var("FIFI_BOLT_SINGLE_ROW").as_deref() == Ok("1");
        let prompt: Vec<u32> = (0..if single_row { 8 } else { 64 })
            .map(|i| 2 + ((i * 37) % 1000) as u32)
            .collect();
        let steps = if single_row { 4usize } else { 16usize };

        let (bolt_prefill_ms, bolt_dec_ms, bolt_free_after, bolt_cow, bolt_logits, bolt_picks) = {
            let mut bolt = if single_row {
                super::super::resident::bolt::load_with_gpu_cow(path, false).expect("load Bolt")
            } else {
                super::super::resident::bolt::load(path).expect("load Bolt")
            };
            if single_row {
                bolt.use_wide_prefill(false);
                bolt.use_attn_split(false).expect("disable attn split");
                bolt.use_decode_graph(false);
            }
            let seq = bolt.new_seq_cells(cells).expect("BoltSeq");
            let chunk_cap = bolt.rows.max(1);
            let t0 = Instant::now();
            let prefix = &prompt[..prompt.len() - 1];
            if single_row {
                for (pos, &tok) in prefix.iter().enumerate() {
                    bolt.decode_hidden(&seq, tok, pos)
                        .expect("Bolt single-row prefill");
                }
            } else {
                let mut pos = 0usize;
                while pos < prefix.len() {
                    let end = (pos + chunk_cap).min(prefix.len());
                    bolt.prefill_batch(&seq, &prefix[pos..end], pos, false)
                        .expect("Bolt prefill chunk");
                    pos = end;
                }
            }
            bolt.decode(&seq, *prompt.last().unwrap(), prompt.len() - 1)
                .expect("Bolt last prompt");
            bolt.stream.synchronize().expect("sync Bolt prefill");
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut all_logits = vec![bolt.capped_logits().expect("Bolt prefill logits")];
            let mut picks = Vec::with_capacity(steps);
            let mut next = argmax(&all_logits[0]).0 as u32;
            let t1 = Instant::now();
            for s in 0..steps {
                picks.push(next);
                bolt.decode(&seq, next, prompt.len() + s)
                    .expect("Bolt decode");
                let row = bolt.capped_logits().expect("Bolt decode logits");
                next = argmax(&row).0 as u32;
                all_logits.push(row);
            }
            let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let free = bolt.free_vram().unwrap_or(0);
            (
                prefill_ms,
                dec_ms,
                free,
                bolt.gpu_cow_enabled(),
                all_logits,
                picks,
            )
        };

        let ctx = Rc::new(CudaContext::new().expect("CUDA context"));
        let mut step = open_bolt_step(path, cells, Rc::clone(&ctx)).expect("open BoltGemmaStep");
        if single_row {
            step.step.set_attn_split(false);
        }
        let t0 = Instant::now();
        if single_row {
            for (pos, &tok) in prompt[..prompt.len() - 1].iter().enumerate() {
                step.feed_rows(&[tok], pos)
                    .expect("GemmaStep single-row prefill");
            }
        } else {
            step.feed_rows(&prompt[..prompt.len() - 1], 0)
                .expect("GemmaStep prefill");
        }
        step.decode_to_logits(*prompt.last().unwrap(), prompt.len() - 1)
            .expect("GemmaStep last prompt");
        step.step
            .stream()
            .synchronize()
            .expect("sync GemmaStep prefill");
        let step_prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let read = |s: &BoltGemmaStep| {
            read_logits_row(s.step.stream(), &s.step.core().logits, s.step.vocab())
                .expect("read logits")
        };
        let mut step_logits = vec![read(&step)];
        let t1 = Instant::now();
        for (s, &next) in bolt_picks.iter().enumerate() {
            // Teacher-force Bolt's chosen token so close logit ties measure step-level
            // numerical parity rather than diverging onto different input sequences.
            step.decode_to_logits(next, prompt.len() + s)
                .expect("GemmaStep decode");
            step_logits.push(read(&step));
        }
        let step_dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let step_free_after = ctx.memory_info().map(|m| m.free).unwrap_or(0);

        println!(
            "BOLT_BENCH_PAIR path={} cells={cells} prompt={} steps={steps} bolt_cow={bolt_cow} \
             bolt_prefill_ms={bolt_prefill_ms:.2} bolt_dec_ms_tok={:.2} bolt_free_mib={} \
             step_prefill_ms={step_prefill_ms:.2} step_dec_ms_tok={:.2} step_free_mib={} \
             note=decode_includes_full_logits_d2h_and_step_check_status",
            path.display(),
            prompt.len(),
            bolt_dec_ms / steps as f64,
            bolt_free_after >> 20,
            step_dec_ms / steps as f64,
            step_free_after >> 20,
        );

        let mut worst_kl = 0.0f64;
        let mut worst_abs = 0.0f64;
        let mut worst_rel = 0.0f64;
        let mut top_match = 0usize;
        let kl_limit = if single_row { 1e-3 } else { 0.1 };
        for (idx, (a, b)) in bolt_logits.iter().zip(&step_logits).enumerate() {
            assert_eq!(a.len(), b.len());
            let mut max_abs = 0.0f64;
            let mut diff2 = 0.0f64;
            let mut norm2 = 0.0f64;
            for (&x, &y) in a.iter().zip(b) {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite logit at step {idx}"
                );
                let d = f64::from(x) - f64::from(y);
                max_abs = max_abs.max(d.abs());
                diff2 += d * d;
                norm2 += f64::from(x) * f64::from(x);
            }
            let rel = (diff2 / norm2.max(1e-30)).sqrt();
            let kl = kl_div(a, b);
            let (ta, va) = argmax(a);
            let (tb, vb) = argmax(b);
            if ta == tb {
                top_match += 1;
            }
            println!(
                "step={idx:02} top={ta}({va:.4})/{tb}({vb:.4}) kl={kl:.4e} max_abs={max_abs:.4e} rel_l2={rel:.4e}"
            );
            if single_row {
                assert_eq!(ta, tb, "single-row top-1 mismatch at step {idx}");
            }
            worst_kl = worst_kl.max(kl);
            worst_abs = worst_abs.max(max_abs);
            worst_rel = worst_rel.max(rel);
        }
        println!(
            "BOLT_PARITY_SUMMARY single_row={single_row} top_match={top_match}/{} \
             worst_kl={worst_kl:.4e} worst_abs={worst_abs:.4e} worst_rel={worst_rel:.4e}",
            bolt_logits.len()
        );
        assert!(
            worst_kl < kl_limit,
            "BoltGemmaStep KL drifted from Bolt (single_row={single_row}): worst_kl={worst_kl} worst_abs={worst_abs} worst_rel={worst_rel}"
        );
    }

    #[test]
    #[ignore = "requires leased CUDA and Nemotron Bolt E4B GGUF"]
    fn bolt_gemma_step_attn_splits_speedup_sm86() {
        use std::time::Instant;

        let path = std::env::var_os("FIFI_BOLT_GGUF").expect("set FIFI_BOLT_GGUF");
        let path = Path::new(&path);
        let cells: usize = match std::env::var("FIFI_BOLT_CELLS") {
            Ok(v) => v.parse().expect("FIFI_BOLT_CELLS must be a usize"),
            Err(std::env::VarError::NotPresent) => 8192,
            Err(err) => panic!("invalid FIFI_BOLT_CELLS: {err}"),
        };
        assert!(cells >= 512, "FIFI_BOLT_CELLS must be >= 512");
        let prompt_len = (cells / 2).clamp(256, 4096);
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| 2 + ((i * 37) % 1000) as u32)
            .collect();
        let probe_tok = 2 + ((prompt_len * 37) % 1000) as u32;
        let iters = 16usize;

        let ctx = Rc::new(CudaContext::new().expect("CUDA context"));
        let mut step = open_bolt_step(path, cells, ctx).expect("open BoltGemmaStep");
        let splits = step.step.attn_splits();
        assert!(
            splits > 1,
            "expected split-KV active at cells={cells}, got splits={splits}"
        );
        step.feed_rows(&prompt, 0).expect("prefill prompt");
        let read = |s: &BoltGemmaStep| {
            read_logits_row(s.step.stream(), &s.step.core().logits, s.step.vocab())
                .expect("read logits")
        };

        // Warm both kernel routes and compare logits at the exact same KV position.
        step.step.set_attn_split(false);
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("warmup unsplit");
        let unsplit = read(&step);
        step.step.set_attn_split(true);
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("warmup split");
        let split = read(&step);

        let mut max_abs = 0.0f64;
        for (&x, &y) in unsplit.iter().zip(&split) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit");
            max_abs = max_abs.max((f64::from(x) - f64::from(y)).abs());
        }
        let kl = kl_div(&unsplit, &split);
        let (ta, va) = argmax(&unsplit);
        let (tb, vb) = argmax(&split);

        step.step.set_attn_split(false);
        let t0 = Instant::now();
        for _ in 0..iters {
            step.decode_to_logits(probe_tok, prompt_len)
                .expect("timed unsplit");
        }
        step.step.stream().synchronize().expect("sync unsplit");
        let unsplit_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        step.step.set_attn_split(true);
        let t1 = Instant::now();
        for _ in 0..iters {
            step.decode_to_logits(probe_tok, prompt_len)
                .expect("timed split");
        }
        step.step.stream().synchronize().expect("sync split");
        let split_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!(
            "BOLT_SPLIT_BENCH path={} cells={cells} prompt={prompt_len} splits={splits} \
             unsplit_ms_tok={unsplit_ms:.2} split_ms_tok={split_ms:.2} \
             top={ta}({va:.4})/{tb}({vb:.4}) kl={kl:.4e} max_abs={max_abs:.4e} \
             note=on_device_logits_no_d2h_includes_check_status",
            path.display()
        );
        assert!(kl < 1e-2, "split-KV KL drifted: kl={kl} max_abs={max_abs}");
    }

    #[test]
    #[ignore = "requires leased CUDA and Nemotron Bolt E4B GGUF"]
    fn bolt_gemma_step_wide_prefill_speedup_sm86() {
        use std::time::Instant;

        let path = std::env::var_os("FIFI_BOLT_GGUF").expect("set FIFI_BOLT_GGUF");
        let path = Path::new(&path);
        let cells: usize = match std::env::var("FIFI_BOLT_CELLS") {
            Ok(v) => v.parse().expect("FIFI_BOLT_CELLS must be a usize"),
            Err(std::env::VarError::NotPresent) => 4224,
            Err(err) => panic!("invalid FIFI_BOLT_CELLS: {err}"),
        };
        assert!(cells >= 640, "FIFI_BOLT_CELLS must be >= 640");
        let prompt_len = (cells - 128).clamp(512, 4096);
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| 2 + ((i * 37) % 1000) as u32)
            .collect();

        let ctx = Rc::new(CudaContext::new().expect("CUDA context"));
        let mut step = open_bolt_step(path, cells, ctx).expect("open BoltGemmaStep");
        let read = |s: &BoltGemmaStep| {
            read_logits_row(s.step.stream(), &s.step.core().logits, s.step.vocab())
                .expect("read logits")
        };
        let prefill_len = prompt_len - 1;
        let physical_global = NEMOTRON_BOLT_E4B.layers_attention[..24]
            .iter()
            .filter(|&&k| k == AttentionKind::Full)
            .count() as u64;
        let expected_tiles: u64 = (0..prefill_len)
            .step_by(super::super::step::CHUNK)
            .map(|start| {
                (prefill_len - start)
                    .min(super::super::step::CHUNK)
                    .div_ceil(8) as u64
            })
            .sum();
        let expected_launches = expected_tiles * physical_global;

        // Warm past ATTN_SPLIT_MIN_KEYS (128) on both routes so split-KV kernels compile/load
        // before timing begins.
        step.step.set_wide_prefill(false);
        step.feed_rows(&prompt[..192], 0).expect("warm row attn");
        step.step.stream().synchronize().expect("sync warm row");
        step.step.set_wide_prefill(true);
        let warm_before = step.step.wide_prefill_launches();
        step.feed_rows(&prompt[..192], 0).expect("warm wide attn");
        step.step.stream().synchronize().expect("sync warm wide");
        assert!(
            step.step.wide_prefill_launches() > warm_before,
            "expected wide prefill launches on warm slice"
        );

        let mut run_leg = |wide: bool| -> (f64, Vec<f32>) {
            let before = step.step.wide_prefill_launches();
            step.step.set_wide_prefill(wide);
            let t0 = Instant::now();
            step.feed_rows(&prompt[..prefill_len], 0)
                .expect("prefill prompt");
            step.decode_to_logits(prompt[prefill_len], prefill_len)
                .expect("last token");
            step.step.stream().synchronize().expect("sync prefill");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let got_launches = step.step.wide_prefill_launches() - before;
            let want_launches = if wide { expected_launches } else { 0 };
            assert_eq!(
                got_launches, want_launches,
                "wide={wide} launch count mismatch"
            );
            (ms, read(&step))
        };

        // Interleave three A/B pairs (row/wide, wide/row, row/wide) and report medians.
        let mut row_samples = Vec::with_capacity(3);
        let mut wide_samples = Vec::with_capacity(3);
        let mut row_logits = Vec::new();
        let mut wide_logits = Vec::new();
        for (pair, row_first) in [true, false, true].into_iter().enumerate() {
            let (r_ms, w_ms, r_log, w_log) = if row_first {
                let (r_ms, r_log) = run_leg(false);
                let (w_ms, w_log) = run_leg(true);
                (r_ms, w_ms, r_log, w_log)
            } else {
                let (w_ms, w_log) = run_leg(true);
                let (r_ms, r_log) = run_leg(false);
                (r_ms, w_ms, r_log, w_log)
            };
            println!("pair={pair} row_ms={r_ms:.2} wide_ms={w_ms:.2}");
            row_samples.push(r_ms);
            wide_samples.push(w_ms);
            row_logits = r_log;
            wide_logits = w_log;
        }
        row_samples.sort_by(f64::total_cmp);
        wide_samples.sort_by(f64::total_cmp);
        let row_ms = row_samples[1];
        let wide_ms = wide_samples[1];

        let mut max_abs = 0.0f64;
        for (&x, &y) in row_logits.iter().zip(&wide_logits) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit");
            max_abs = max_abs.max((f64::from(x) - f64::from(y)).abs());
        }
        let kl = kl_div(&row_logits, &wide_logits);
        let (ta, va) = argmax(&row_logits);
        let (tb, vb) = argmax(&wide_logits);

        println!(
            "BOLT_WIDE_BENCH path={} cells={cells} prompt={prompt_len} \
             wide_launches={expected_launches} row_prefill_ms={row_ms:.2} wide_prefill_ms={wide_ms:.2} \
             row_tok_s={:.2} wide_tok_s={:.2} top={ta}({va:.4})/{tb}({vb:.4}) \
             kl={kl:.4e} max_abs={max_abs:.4e} \
             note=median_of_3_interleaved_pairs_whole_prompt_plus_last_token_on_device_logits_no_d2h",
            path.display(),
            prompt_len as f64 / (row_ms / 1000.0),
            prompt_len as f64 / (wide_ms / 1000.0),
        );
        assert!(
            kl < 1e-2,
            "wide prefill KL drifted: kl={kl} max_abs={max_abs}"
        );
    }

    #[test]
    #[ignore = "requires leased CUDA and Nemotron Bolt E4B GGUF"]
    fn bolt_gemma_step_decode_graph_speedup_sm86() {
        use std::time::Instant;

        let path = std::env::var_os("FIFI_BOLT_GGUF").expect("set FIFI_BOLT_GGUF");
        let path = Path::new(&path);
        let cells: usize = match std::env::var("FIFI_BOLT_CELLS") {
            Ok(v) => v.parse().expect("FIFI_BOLT_CELLS must be a usize"),
            Err(std::env::VarError::NotPresent) => 8192,
            Err(err) => panic!("invalid FIFI_BOLT_CELLS: {err}"),
        };
        assert!(cells >= 512, "FIFI_BOLT_CELLS must be >= 512");
        let prompt_len = (cells / 2).clamp(256, 4096);
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| 2 + ((i * 37) % 1000) as u32)
            .collect();
        let probe_tok = 2 + ((prompt_len * 37) % 1000) as u32;
        let iters = 32usize;

        let ctx = Rc::new(CudaContext::new().expect("CUDA context"));
        let mut step = open_bolt_step(path, cells, ctx).expect("open BoltGemmaStep");
        step.feed_rows(&prompt, 0).expect("prefill prompt");
        let read = |s: &BoltGemmaStep| {
            read_logits_row(s.step.stream(), &s.step.core().logits, s.step.vocab())
                .expect("read logits")
        };

        // Warm eager and capture the graph at prompt_len (> ATTN_SPLIT_MIN_KEYS) before timing.
        step.step.set_decode_graph(false);
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("warm eager");
        let eager_ref = read(&step);
        step.step.set_decode_graph(true);
        let warm_replays = step.step.decode_graph_replays();
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("warm graph");
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("capture graph");
        assert_eq!(
            step.step.decode_graph_replays(),
            warm_replays,
            "warm+capture must not yet report a replay"
        );
        assert_eq!(
            step.step.decode_graph_recorded(),
            1,
            "expected exactly one captured decode graph"
        );
        // Execute one replay launch and validate parity against the actual replay output.
        step.decode_to_logits(probe_tok, prompt_len)
            .expect("replay verify");
        assert_eq!(
            step.step.decode_graph_replays(),
            warm_replays + 1,
            "expected one replay launch"
        );
        let graph_ref = read(&step);

        let mut max_abs = 0.0f64;
        for (&x, &y) in eager_ref.iter().zip(&graph_ref) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit");
            max_abs = max_abs.max((f64::from(x) - f64::from(y)).abs());
        }
        let kl = kl_div(&eager_ref, &graph_ref);
        let (ta, va) = argmax(&eager_ref);
        let (tb, vb) = argmax(&graph_ref);

        let mut run_leg = |graphed: bool| -> f64 {
            let before = step.step.decode_graph_replays();
            step.step.set_decode_graph(graphed);
            let t0 = Instant::now();
            for _ in 0..iters {
                step.decode_to_logits(probe_tok, prompt_len)
                    .expect("timed decode");
            }
            step.step.stream().synchronize().expect("sync timed decode");
            let ms_tok = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let got_replays = step.step.decode_graph_replays() - before;
            let want_replays = if graphed { iters as u64 } else { 0 };
            assert_eq!(
                got_replays, want_replays,
                "graphed={graphed} replay count mismatch"
            );
            ms_tok
        };

        let mut eager_samples = Vec::with_capacity(3);
        let mut graph_samples = Vec::with_capacity(3);
        for (pair, eager_first) in [true, false, true].into_iter().enumerate() {
            let (e_ms, g_ms) = if eager_first {
                let e = run_leg(false);
                let g = run_leg(true);
                (e, g)
            } else {
                let g = run_leg(true);
                let e = run_leg(false);
                (e, g)
            };
            println!("pair={pair} eager_ms_tok={e_ms:.2} graph_ms_tok={g_ms:.2}");
            eager_samples.push(e_ms);
            graph_samples.push(g_ms);
        }
        eager_samples.sort_by(f64::total_cmp);
        graph_samples.sort_by(f64::total_cmp);
        let eager_ms = eager_samples[1];
        let graph_ms = graph_samples[1];

        println!(
            "BOLT_GRAPH_BENCH path={} cells={cells} prompt={prompt_len} iters={iters} \
             eager_ms_tok={eager_ms:.2} graph_ms_tok={graph_ms:.2} \
             eager_tok_s={:.2} graph_tok_s={:.2} top={ta}({va:.4})/{tb}({vb:.4}) \
             kl={kl:.4e} max_abs={max_abs:.4e} \
             note=median_of_3_interleaved_pairs_no_logits_d2h_includes_head_row_and_4b_check_status",
            path.display(),
            1000.0 / eager_ms,
            1000.0 / graph_ms,
        );
        assert_eq!(max_abs, 0.0, "decode graph logits must be bit-exact");
    }
}
