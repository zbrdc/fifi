//! CUDA device verification for idle-session parking, VRAM/CellPool reclamation,
//! block-deduplicated KV transfer, NVMe spill fallback, and budgeted semantic GDN anchors.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::step::{LoopPart, LoopStep, Routing, le_f32};
use crate::EngError;
use crate::family::executor::{ExecutorOps, GenerationState};
use crate::family::pooled_sessions::{PartHost, PooledSessions};
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::session::{DecodeSession, Kept, Limits, TokenStepper};
use crate::family::session_park::{
    AnchorKind, ParkReason, SessionParkConfig, SessionParkStore, SessionParkTelemetry,
};
use crate::family::step::dormant_exec::{
    DormantExecConfig, DormantGpuBackingMode, DormantPhysicalPlan, StepPlanSpec,
};
use crate::family::step::loop_shape::{LoopShape, RopePlan};
use crate::family::step::stepper::{DeviceStep, DeviceStepper, ShortlistIo};
use crate::family::step::trunk_recipe::{Blocks, Model, Visit, every_nth_attends, layers};
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::tokenizer::{IncrementalDecoder, Tokenizer};
use crate::weights::GgufType;

const HIDDEN: usize = 256;
const FF: usize = 512;
const HQ: usize = 16;
const HKV: usize = 2;
const HD: usize = 256;
pub(in crate::family::step) const VOCAB: usize = 256;
const EOS: u32 = 9999;

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn q8_0_weight(
    ctx: &CudaContext,
    name: &str,
    rows: usize,
    k: usize,
    seed: u64,
    scale: f32,
) -> CudaWeight {
    let blocks_per_row = k / 32;
    let row_bytes = blocks_per_row * 34;
    let source_len = rows * row_bytes;
    let mut data = vec![0u8; source_len];
    let mut rng = seed;
    let scale_bits = half::f16::from_f32(scale).to_le_bytes();
    for row in 0..rows {
        for blk in 0..blocks_per_row {
            let off = row * row_bytes + blk * 34;
            data[off..off + 2].copy_from_slice(&scale_bits);
            for j in 0..32 {
                let q = (lcg_f32(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                data[off + 2 + j] = q as u8;
            }
        }
    }
    let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
        dst.copy_from_slice(&data[at..at + dst.len()]);
        Ok(())
    };
    let weight = ctx
        .upload_native(
            QuantTensor {
                name: "synth",
                ty: GgufType::Q80,
                n_rows: rows,
                k,
                source_len,
            },
            1 << 20,
            &mut read,
        )
        .expect("upload q8_0");
    CudaWeight::Native {
        name: name.to_owned(),
        weight,
    }
}

fn raw_f32(ctx: &CudaContext, name: &str, vals: &[f32]) -> CudaWeight {
    CudaWeight::Raw {
        name: name.to_owned(),
        ty: GgufType::F32,
        buffer: ctx.upload(&le_f32(vals)).expect("upload raw f32"),
    }
}

pub(in crate::family::step) fn build_synthetic_model(
    ctx: &Rc<CudaContext>,
    cache_rows: usize,
) -> (Model, Routing, CudaWeights, Arc<Vec<f32>>) {
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        heads_q: HQ,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: 2,
        delta_key_dim: 128,
        delta_value_heads: 4,
        delta_value_dim: 128,
        conv_kernel: 4,
        vocab: VOCAB,
        context: cache_rows,
        eps: 1e-6,
    };
    let visits: Vec<Visit> = every_nth_attends(4, 4);
    let model = Model {
        family: "sensenova",
        identity: crate::family::kv_format::policy::CheckpointIdentity::fixture(),
        shape,
        visits,
        blocks: Blocks {
            split_delta_inputs: false,
            experts: false,
        },
        experts: None,
        rope: RopePlan {
            dims: 64,
            sections: [32, 0, 0, 0],
            freq_base: 10000.0,
            factor: 1.0,
            original_context: cache_rows,
        },
    };
    let routing = Routing {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: false,
    };

    let mut weights_vec = Vec::new();
    let ones_h = vec![1.0_f32; HIDDEN];
    let ones_hd = vec![1.0_f32; HD];
    let ones_vd = vec![1.0_f32; shape.delta_value_dim];
    weights_vec.push(q8_0_weight(ctx, "output.weight", VOCAB, HIDDEN, 101, 0.01));
    weights_vec.push(raw_f32(ctx, "output_norm.weight", &ones_h));
    for b in 0..4usize {
        let stem = format!("blk.{b}");
        weights_vec.push(raw_f32(ctx, &format!("{stem}.attn_norm.weight"), &ones_h));
        weights_vec.push(raw_f32(
            ctx,
            &format!("{stem}.post_attention_norm.weight"),
            &ones_h,
        ));
        weights_vec.push(q8_0_weight(
            ctx,
            &format!("{stem}.ffn_gate.weight"),
            FF,
            HIDDEN,
            200 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            ctx,
            &format!("{stem}.ffn_up.weight"),
            FF,
            HIDDEN,
            300 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            ctx,
            &format!("{stem}.ffn_down.weight"),
            HIDDEN,
            FF,
            400 + b as u64,
            0.002,
        ));
        if b < 3 {
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.attn_qkv_gate.weight"),
                shape.qkvz_dim(),
                HIDDEN,
                500 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.ssm_beta_alpha.weight"),
                2 * shape.delta_value_heads,
                HIDDEN,
                600 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.ssm_out.weight"),
                HIDDEN,
                shape.delta_inner(),
                700 + b as u64,
                0.002,
            ));
            weights_vec.push(raw_f32(
                ctx,
                &format!("{stem}.ssm_conv1d.weight"),
                &vec![0.1_f32; shape.conv_dim() * shape.conv_kernel],
            ));
            weights_vec.push(raw_f32(
                ctx,
                &format!("{stem}.ssm_a"),
                &vec![-0.2_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(
                ctx,
                &format!("{stem}.ssm_dt.bias"),
                &vec![0.05_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(ctx, &format!("{stem}.ssm_norm.weight"), &ones_vd));
        } else {
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.attn_q.weight"),
                2 * HQ * HD,
                HIDDEN,
                801,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.attn_k.weight"),
                HKV * HD,
                HIDDEN,
                802,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.attn_v.weight"),
                HKV * HD,
                HIDDEN,
                803,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                ctx,
                &format!("{stem}.attn_output.weight"),
                HIDDEN,
                HQ * HD,
                804,
                0.001,
            ));
            weights_vec.push(raw_f32(
                ctx,
                &format!("{stem}.attn_q_norm.weight"),
                &ones_hd,
            ));
            weights_vec.push(raw_f32(
                ctx,
                &format!("{stem}.attn_k_norm.weight"),
                &ones_hd,
            ));
        }
    }
    let loaded = CudaWeights::from_weights(weights_vec).expect("weights");
    let mut rng = 0x51a7_3311_9922_7744_u64;
    let embeds: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|_| 0.25 * lcg_f32(&mut rng))
        .collect();
    (model, routing, loaded, Arc::new(embeds))
}

fn test_tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..VOCAB).map(|id| format!("\"t{id}\":{id}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer")
}

pub(in crate::family::step) fn gather_rows(embeds: &[f32], tokens: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * HIDDEN);
    for &tok in tokens {
        let idx = (tok as usize) % VOCAB;
        out.extend_from_slice(&embeds[idx * HIDDEN..(idx + 1) * HIDDEN]);
    }
    out
}

struct SynthDevice<'a> {
    step: LoopStep<'a>,
    embeds: Arc<Vec<f32>>,
}

impl DeviceStep for SynthDevice<'_> {
    const OPERATION: &'static str = "synth_park";

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        let mut cursor = pos;
        for chunk in tokens.chunks(64) {
            let rows = gather_rows(&self.embeds, chunk);
            self.step.prefill(&rows, cursor)?;
            cursor += chunk.len();
        }
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        let row = gather_rows(&self.embeds, &[token]);
        self.step.decode(&row, pos)
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(self.step.shortlist_io())
    }

    fn takes_tokens(&self) -> bool {
        self.step.takes_tokens()
    }

    fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.step.decode_token(token, pos, sampler_vocab)
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.step.reset()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        self.step.reset_running()
    }

    fn kept_bytes(&self) -> u64 {
        self.step.kept_bytes()
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        self.step.keep(rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.step.put_back(kept)
    }
}

struct SynthHost<'a> {
    stepper: DeviceStepper<SynthDevice<'a>>,
    eos: Arc<[u32]>,
    park: Option<SessionParkStore>,
}

impl TokenStepper for SynthHost<'_> {
    const OPERATION: &'static str = "synth_park_host";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.stepper.feed(token)
    }
    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.stepper.feed_rows(tokens)
    }
    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }
    fn fed(&self) -> usize {
        self.stepper.fed()
    }
    fn reset(&mut self) -> Result<(), EngError> {
        self.stepper.reset()
    }
}

impl ExecutorOps for SynthHost<'_> {
    type Session = DecodeSession;

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }
    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        st.reset(self)
    }
    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        let rows = self.stepper.device().step.cache_rows();
        st.prefill(self, toks, rows)
    }
    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<crate::tokenizer::DecodeBatch, EngError> {
        let eos = Arc::clone(&self.eos);
        let limits = Limits {
            eos: &eos,
            sampler_vocab: VOCAB,
            context_limit: self.stepper.device().step.cache_rows(),
        };
        st.decode(self, generation, &limits)
    }
    fn boundary(&mut self, _st: &mut DecodeSession) {}

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        let mut out = Vec::new();
        crate::family::session_park::merge_park_catalog(&mut out, self.park.as_ref());
        out
    }
}

impl<'a> PartHost for SynthHost<'a> {
    type Part = LoopPart;
    const LABEL: &'static str = "synth cuda";

    fn check_sessions(&self) -> Result<(), EngError> {
        self.stepper.device().step.check_sessions()
    }
    fn context_cells(&self) -> usize {
        self.stepper.device().step.cache_rows()
    }
    fn ceiling_cells(&self) -> usize {
        self.stepper.device().step.ceiling_cells()
    }
    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        self.stepper.device().step.new_part(cells)
    }
    fn swap_part(&mut self, part: &mut Self::Part) {
        self.stepper
            .swap_part_cursor(&mut part.fed, &mut part.failed);
        self.stepper.device_mut().step.swap_part(part);
    }
    fn check_dormant_latch(&self) -> Result<(), EngError> {
        self.stepper.device().step.check_dormant_latch()
    }
    fn swap_part_checked(&mut self, part: &mut Self::Part) -> Result<(), EngError> {
        self.stepper
            .swap_part_cursor(&mut part.fed, &mut part.failed);
        match self.stepper.device_mut().step.swap_part_checked(part) {
            Ok(()) => Ok(()),
            Err(err) => {
                self.stepper
                    .swap_part_cursor(&mut part.fed, &mut part.failed);
                Err(err)
            }
        }
    }
    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        self.stepper.device_mut().step.grow_part(part, cells)
    }
    fn part_cells(part: &Self::Part) -> usize {
        part.cells()
    }
    fn part_fed(part: &Self::Part) -> usize {
        part.fed()
    }
    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.stepper.device().step.part_bytes_at(cells)
    }
    fn free_device_bytes(&self) -> Option<u64> {
        self.stepper.device().step.free_device_bytes()
    }
    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }
    fn sampler_vocab(&self) -> usize {
        VOCAB
    }
    fn embedding_rows(&self) -> usize {
        VOCAB
    }
    fn session_parking_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::session_parking_armed)
    }
    fn semantic_anchors_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::semantic_anchors_armed)
    }
    fn supports_exact_length_anchor_swap(&self) -> bool {
        PartHost::semantic_anchors_armed(self)
    }
    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len(prompt, limit))
    }
    fn peek_semantic_anchor_len_exact(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len_exact(prompt, limit))
    }
    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.stepper.device().step.sync_for_reclaim()
    }
    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        match self.park.as_mut() {
            Some(park) => self
                .stepper
                .device()
                .step
                .park_save_anchor(park, key, kind, cancel),
            None => Ok(false),
        }
    }
    fn restore_semantic_anchor(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let Some(park) = self.park.as_mut() else {
            return Ok(0);
        };
        let n = self
            .stepper
            .device_mut()
            .step
            .park_restore_anchor(park, prompt, limit)?;
        if n > 0 {
            self.stepper.set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }
    fn restore_semantic_anchor_exact(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let Some(park) = self.park.as_mut() else {
            return Ok(0);
        };
        let n = self
            .stepper
            .device_mut()
            .step
            .park_restore_anchor_exact(park, prompt, limit)?;
        if n > 0 {
            self.stepper.set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }
    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(SessionParkStore::telemetry_arc)
    }
}

fn greedy_gen(tok: &Tokenizer, max_tokens: u32) -> GenerationState {
    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(max_tokens)
}

fn cold_greedy_walk(
    step: &mut LoopStep<'_>,
    embeds: &[f32],
    prompt: &[u32],
    decode_tokens: usize,
) -> (Vec<u32>, Vec<u8>) {
    step.reset().expect("reset");
    let fed = prompt.len() - 1;
    step.prefill(&gather_rows(embeds, &prompt[..fed]), 0)
        .expect("cold prefill");
    let mut cur = prompt[fed];
    let mut drawn = Vec::with_capacity(decode_tokens);
    let mut last_logits = Vec::new();
    for step_idx in 0..decode_tokens {
        let pos = fed + step_idx;
        step.decode(&gather_rows(embeds, &[cur]), pos)
            .expect("cold decode");
        let logits_buf = step.logits_row();
        let mut bytes = vec![0u8; logits_buf.bytes()];
        logits_buf.read_at(step.stream(), 0, &mut bytes).unwrap();
        let floats: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let next = floats[..VOCAB]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap();
        drawn.push(next);
        cur = next;
        last_logits = bytes;
    }
    (drawn, last_logits)
}

#[test]
fn cuda_session_parking_exact_resume_think_strip_vram_reclaim_dedup_and_nvme_fallback() {
    const NAME: &str =
        "cuda_session_parking_exact_resume_think_strip_vram_reclaim_dedup_and_nvme_fallback";
    if !device_present(NAME) {
        return;
    }
    for spill_live_only in [false, true] {
        check_session_parking(spill_live_only);
    }
}

fn check_session_parking(spill_live_only: bool) {
    const CACHE_ROWS: usize = 4096;
    let ctx = Rc::new(CudaContext::new().unwrap());
    let (model, routing, loaded, embeds) = build_synthetic_model(&ctx, CACHE_ROWS);
    let spec = {
        let (s, r) = (&model.shape, &model.rope);
        let (_, sl) = layers(&model.visits, model.blocks);
        let rp = (
            r.dims,
            r.sections,
            r.freq_base,
            r.factor,
            r.original_context,
        );
        let rec = s.delta_value_heads * s.delta_key_dim * s.delta_value_dim;
        let a = [sl.delta, s.conv_dim() * (s.conv_kernel - 1), rec, sl.attend];
        StepPlanSpec::from_parts(
            model.family,
            a,
            [s.heads_q, s.heads_kv, s.head_dim],
            true,
            rp,
        )
    };
    let tok = test_tokenizer();

    let spill_dir = tempfile::tempdir().unwrap();
    let blk_bytes = spec.heads_kv * 128 * (spec.head_dim + 16) * 2;
    let cfg = SessionParkConfig {
        session_park: true,
        semantic_anchors: true,
        max_entries: 8,
        gdn_budget_bytes: 512 * 1024 * 1024,
        // Small RAM cap so older blocks cascade to NVMe freelist.
        park_budget_bytes: 4 * (blk_bytes as u64 + 512),
        nvme_dir: Some(spill_dir.path().join("spill")),
        nvme_max_bytes: Some(32 * 1024 * 1024),
        spill_live_only,
        ..SessionParkConfig::default()
    };

    let park = SessionParkStore::from_loop_step_config(
        &ctx,
        &spec,
        crate::family::session_park::ParkKvFormat::Int8G32,
        cfg,
    )
    .unwrap();
    let step = LoopStep::open_model_with_dormant(
        Rc::clone(&ctx),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        true,
        None,
    )
    .unwrap();
    let baseline_free = step.free_device_bytes().unwrap();

    let host = SynthHost {
        stepper: DeviceStepper::over(SynthDevice {
            step,
            embeds: Arc::clone(&embeds),
        })
        .unwrap(),
        eos: Arc::from(vec![EOS]),
        park: Some(park),
    };
    let (mut pooled, mut s1) =
        PooledSessions::new(host, DecodeSession::default(), 4, false).expect("pooled");

    // SeedIdle parking leaves 0 leased cells and reclaims VRAM.
    let tel_arc = pooled.session_park_telemetry_arc().expect("telemetry");
    assert_eq!(tel_arc.snapshot().park_seed_idle, 1);
    assert_eq!(tel_arc.snapshot().live_allocated_cells, 0);

    let cancel = AtomicBool::new(false);

    // 1. Multi-turn parent: prefill 512-tok Root, save AnchorKind::Root, then 513th tok -> TurnPreThink, decode 4, park IdleTurnEnd.
    let turn1_pre: Vec<u32> = (0..513u32)
        .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
        .collect();
    pooled
        .reset_for_request(&mut s1, turn1_pre.len() + 16, Some(8), true)
        .unwrap();
    pooled.prefill(&mut s1, &turn1_pre[..512]).unwrap();
    assert!(
        pooled
            .save_semantic_anchor(&s1, &turn1_pre[..512], AnchorKind::Root, &cancel)
            .unwrap()
    );
    pooled.prefill(&mut s1, &turn1_pre[512..513]).unwrap();
    assert!(
        pooled
            .save_semantic_anchor(&s1, &turn1_pre, AnchorKind::TurnPreThink, &cancel)
            .unwrap()
    );
    assert!(
        pooled
            .prefix_catalog()
            .iter()
            .any(|e| e.pinned && e.restore_ms_hint.is_some())
    );
    let mut g1 = greedy_gen(&tok, 4);
    let mut t1_out = Vec::new();
    for _ in 0..4 {
        t1_out.extend(pooled.decode(&mut s1, &mut g1).unwrap().tokens);
    }
    pooled
        .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
        .unwrap();

    let after_park_free = ctx.memory_info().unwrap().free as u64;
    assert!(
        after_park_free * 100 >= baseline_free * 80,
        "free VRAM after park ({after_park_free}) must be >= 80% of baseline ({baseline_free})"
    );

    // 2. <think>-stripped continuation: resume from TurnPreThink + 1 new user suffix -> bit-exact vs cold baseline!
    let mut turn2_strip = turn1_pre.clone();
    turn2_strip.extend((0..16u32).map(|i| (i * 11 + 19) % (VOCAB as u32 - 1)));
    pooled
        .reset_for_request(&mut s1, turn2_strip.len() + 16, Some(8), true)
        .unwrap();
    let restored = pooled.restore_prefix(&mut s1, &turn2_strip).unwrap();
    assert_eq!(restored, turn1_pre.len());
    pooled.prefill(&mut s1, &turn2_strip[restored..]).unwrap();
    let mut g2 = greedy_gen(&tok, 4);
    let mut resumed_out = Vec::new();
    for _ in 0..4 {
        resumed_out.extend(pooled.decode(&mut s1, &mut g2).unwrap().tokens);
    }

    let mut oracle = LoopStep::open_model_with_dormant(
        Rc::clone(&ctx),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        true,
        None,
    )
    .unwrap();
    let (cold_out, _) = cold_greedy_walk(&mut oracle, &embeds, &turn2_strip, 4);
    assert_eq!(
        resumed_out, cold_out,
        "resumed <think>-stripped decode must equal cold baseline"
    );

    // 3. Block dedup check across 512->640->768->896 and Session 2 sharing prefix.
    for len in [641usize, 769, 897] {
        let grow: Vec<u32> = (0..len as u32)
            .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
            .collect();
        pooled
            .reset_for_request(&mut s1, len + 8, Some(4), true)
            .unwrap();
        let r = pooled.restore_prefix(&mut s1, &grow).unwrap();
        pooled.prefill(&mut s1, &grow[r..]).unwrap();
        pooled
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .unwrap();
    }
    let snap = tel_arc.snapshot();
    assert!(
        snap.block_dedup_reused_total >= 4,
        "expected block dedup reuse across growing turns, got {:?}",
        snap
    );
    assert!(snap.restore_count_host_ram + snap.restore_count_nvme > 0);
    assert_eq!(snap.alloc_deferrals_total, 0);

    // 4. 4 concurrent branching subagent sessions share 512-token prefix while parent s1 stays parked.
    let mut subs = Vec::new();
    for branch in 0..4u32 {
        let mut sub = pooled.new_session().unwrap();
        let mut sub_prompt: Vec<u32> = (0..512u32)
            .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
            .collect();
        sub_prompt.extend((0..32u32).map(|i| (i * 13 + branch * 17 + 5) % (VOCAB as u32 - 1)));
        pooled
            .reset_for_request(&mut sub, sub_prompt.len() + 8, Some(4), true)
            .unwrap();
        let r = pooled.restore_prefix(&mut sub, &sub_prompt).unwrap();
        assert!(r >= 512);
        pooled.prefill(&mut sub, &sub_prompt[r..]).unwrap();
        let mut gs = greedy_gen(&tok, 3);
        let mut got = Vec::new();
        for _ in 0..3 {
            got.extend(pooled.decode(&mut sub, &mut gs).unwrap().tokens);
        }
        let (want, _) = cold_greedy_walk(&mut oracle, &embeds, &sub_prompt, 3);
        assert_eq!(got, want, "subagent {branch} must match cold decode");
        subs.push(sub);
    }
    for mut sub in subs {
        pooled
            .park_idle_session(&mut sub, ParkReason::IdleTurnEnd, &cancel)
            .unwrap();
    }

    // Check cancelled session releases resources without saving partial anchor.
    pooled
        .reset_for_request(&mut s1, 32, Some(4), false)
        .unwrap();
    pooled.prefill(&mut s1, &[1, 2, 3, 4]).unwrap();
    let c_flag = AtomicBool::new(true);
    pooled
        .park_idle_session(&mut s1, ParkReason::Cancelled, &c_flag)
        .unwrap();
    let final_snap = tel_arc.snapshot();
    assert_eq!(final_snap.park_cancelled, 1);
    assert_eq!(final_snap.live_allocated_cells, 0);
    assert!(final_snap.reclaimed_vram_bytes_total > 0);
}

fn chunked_greedy_walk(
    step: &mut LoopStep<'_>,
    embeds: &[f32],
    prompt: &[u32],
    prefill_chunk: usize,
    decode_tokens: usize,
) -> Vec<u32> {
    step.reset().expect("reset");
    let mut pending: Option<u32> = None;
    let mut pos = 0usize;
    for piece in prompt.chunks(prefill_chunk) {
        let (&last, head) = piece.split_last().expect("non-empty chunk");
        let mut rows = Vec::with_capacity(piece.len());
        if let Some(prev) = pending.take() {
            rows.push(prev);
        }
        rows.extend_from_slice(head);
        if !rows.is_empty() {
            step.prefill(&gather_rows(embeds, &rows), pos)
                .expect("chunked prefill");
            pos += rows.len();
        }
        pending = Some(last);
    }
    let mut cur = pending.expect("prompt non-empty");
    let mut drawn = Vec::with_capacity(decode_tokens);
    for _ in 0..decode_tokens {
        step.decode(&gather_rows(embeds, &[cur]), pos)
            .expect("chunked decode");
        pos += 1;
        let logits_buf = step.logits_row();
        let mut bytes = vec![0u8; logits_buf.bytes()];
        logits_buf.read_at(step.stream(), 0, &mut bytes).unwrap();
        let floats: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let next = floats[..VOCAB]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap();
        drawn.push(next);
        cur = next;
    }
    drawn
}

#[test]
fn batch_worker_preemption_and_step_mix_preserve_parity_on_cuda_loop_step() {
    use crate::family::pooled_sessions::PooledSession;
    use crate::sched::admission::StepMixPolicy;
    use crate::sched::job::{Job, JobEvent, JobHandle, JobUsage};
    use crate::sched::worker::with_scoped_worker;
    use crate::tokenizer::DecodeBatch;
    use std::cell::Cell;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    const NAME: &str = "batch_worker_preemption_and_step_mix_preserve_parity_on_cuda_loop_step";
    if !device_present(NAME) {
        return;
    }

    struct CappedSession {
        inner: PooledSession<LoopPart>,
        live: Rc<Cell<usize>>,
    }

    impl Drop for CappedSession {
        fn drop(&mut self) {
            self.live.set(self.live.get().saturating_sub(1));
        }
    }

    struct CappedPooled<'a> {
        inner: PooledSessions<SynthHost<'a>>,
        live: Rc<Cell<usize>>,
        max_live: usize,
        window_calls: usize,
        hold_window_on: Option<(usize, mpsc::SyncSender<()>, mpsc::Receiver<()>)>,
    }

    impl ExecutorOps for CappedPooled<'_> {
        type Session = CappedSession;

        fn max_seqs(&self) -> usize {
            self.inner.max_seqs()
        }

        fn new_session(&mut self) -> Result<Self::Session, EngError> {
            if self.live.get() >= self.max_live {
                return Err(EngError::MemoryPlan("capped to 1 live session".to_string()));
            }
            let inner = self.inner.new_session()?;
            self.live.set(self.live.get() + 1);
            Ok(CappedSession {
                inner,
                live: Rc::clone(&self.live),
            })
        }

        fn decode_window(
            &mut self,
            sessions: &mut [&mut Self::Session],
            generations: &mut [&mut GenerationState],
        ) -> Result<Vec<Result<DecodeBatch, EngError>>, EngError> {
            let call = self.window_calls;
            self.window_calls += 1;
            if self
                .hold_window_on
                .as_ref()
                .is_some_and(|(target, _, _)| *target == call)
                && let Some((_, entered, release)) = self.hold_window_on.take()
            {
                let _ = entered.send(());
                release
                    .recv_timeout(Duration::from_secs(30))
                    .expect("release cuda window gate");
            }
            let mut inner_sessions: Vec<&mut PooledSession<LoopPart>> =
                sessions.iter_mut().map(|s| &mut s.inner).collect();
            self.inner.decode_window(&mut inner_sessions, generations)
        }

        fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
            self.inner.history(&st.inner)
        }

        fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
            self.inner.reset(&mut st.inner)
        }

        fn reset_for_request(
            &mut self,
            st: &mut Self::Session,
            prompt_tokens: usize,
            completion_limit: Option<u32>,
            has_prefix_boundary: bool,
        ) -> Result<(), EngError> {
            self.inner.reset_for_request(
                &mut st.inner,
                prompt_tokens,
                completion_limit,
                has_prefix_boundary,
            )
        }

        fn set_tenant_scope(&mut self, scope: Option<&str>) {
            self.inner.set_tenant_scope(scope);
        }

        fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
            self.inner.prefill(&mut st.inner, toks)
        }

        fn decode(
            &mut self,
            st: &mut Self::Session,
            generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            self.inner.decode(&mut st.inner, generation)
        }

        fn boundary(&mut self, st: &mut Self::Session) {
            self.inner.boundary(&mut st.inner);
        }

        fn restore_prefix(
            &mut self,
            st: &mut Self::Session,
            prompt: &[u32],
        ) -> Result<usize, EngError> {
            self.inner.restore_prefix(&mut st.inner, prompt)
        }

        fn restore_prefix_under(
            &mut self,
            st: &mut Self::Session,
            prompt: &[u32],
            tip: usize,
        ) -> Result<usize, EngError> {
            self.inner.restore_prefix_under(&mut st.inner, prompt, tip)
        }

        fn session_parking_armed(&self) -> bool {
            self.inner.session_parking_armed()
        }

        fn semantic_anchors_armed(&self) -> bool {
            self.inner.semantic_anchors_armed()
        }

        fn supports_exact_length_anchor_swap(&self) -> bool {
            self.inner.supports_exact_length_anchor_swap()
        }

        fn restore_prefix_exact_or_under(
            &mut self,
            st: &mut Self::Session,
            prompt: &[u32],
        ) -> Result<usize, EngError> {
            self.inner
                .restore_prefix_exact_or_under(&mut st.inner, prompt)
        }

        fn save_semantic_anchor(
            &mut self,
            st: &Self::Session,
            key: &[u32],
            kind: AnchorKind,
            cancel: &AtomicBool,
        ) -> Result<bool, EngError> {
            self.inner
                .save_semantic_anchor(&st.inner, key, kind, cancel)
        }

        fn park_idle_session(
            &mut self,
            st: &mut Self::Session,
            reason: ParkReason,
            cancel: &AtomicBool,
        ) -> Result<(), EngError> {
            self.inner.park_idle_session(&mut st.inner, reason, cancel)
        }

        fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
            self.inner.prefix_catalog()
        }

        fn session_park_telemetry_arc(&self) -> Option<Arc<SessionParkTelemetry>> {
            self.inner.session_park_telemetry_arc()
        }
    }

    fn collect_job(mut handle: JobHandle, mut tokens: Vec<u32>) -> (Vec<u32>, JobUsage) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match handle.events.try_recv() {
                Ok(JobEvent::Started) => {}
                Ok(JobEvent::Batch(b)) => tokens.extend(b.tokens),
                Ok(JobEvent::Finished(usage)) => return (tokens, usage),
                Ok(JobEvent::Error(err)) => panic!("unexpected job error: {err:?}"),
                Ok(JobEvent::Overloaded { message, .. }) => {
                    panic!("unexpected overload: {message}")
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    assert!(Instant::now() < deadline, "timed out waiting for CUDA job");
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                    panic!("job event channel disconnected before Finished")
                }
            }
        }
    }

    const CACHE_ROWS: usize = 4096;
    let prompt_j1: Vec<u32> = (0..32u32)
        .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
        .collect();
    let prompt_j2: Vec<u32> = (0..16u32)
        .map(|i| (i * 11 + 5) % (VOCAB as u32 - 1))
        .collect();

    // Chunked (prefill_chunk=8) CUDA baselines matching batch_worker's prefill slice size.
    // Default routes split at MATVEC_ROWS=8 (m<=8: FIFI_CUDA_DECODE_DQ_ROLES FP32 mixer inputs
    // plus FP16-scale block_q8_1; m>8: gemm_q with FP32-scale Q8_1). Exact chunk invariance is
    // pinned by `cuda_loop_step_prefill_chunk_invariance_and_q8_dispatch_bounds`.
    let oracle_ctx = Rc::new(CudaContext::new().unwrap());
    let (oracle_model, oracle_routing, oracle_loaded, oracle_embeds) =
        build_synthetic_model(&oracle_ctx, CACHE_ROWS);
    let mut oracle = LoopStep::open_model_with_dormant(
        Rc::clone(&oracle_ctx),
        &oracle_loaded,
        &oracle_model,
        oracle_routing,
        CACHE_ROWS,
        true,
        None,
    )
    .unwrap();
    let want_j1_chunked = chunked_greedy_walk(&mut oracle, &oracle_embeds, &prompt_j1, 8, 8);
    let want_j2_chunked = chunked_greedy_walk(&mut oracle, &oracle_embeds, &prompt_j2, 8, 4);
    drop(oracle);
    drop(oracle_loaded);
    drop(oracle_ctx);

    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let tel_holder = Arc::new(std::sync::Mutex::new(None));
    let tel_for_worker = Arc::clone(&tel_holder);
    let tok = test_tokenizer();

    with_scoped_worker(
        8,
        move |worker_ctx| {
            let ctx = Rc::new(CudaContext::new().unwrap());
            let (model, routing, loaded, embeds) = build_synthetic_model(&ctx, CACHE_ROWS);
            let spec = {
                let (s, r) = (&model.shape, &model.rope);
                let (_, sl) = layers(&model.visits, model.blocks);
                let rp = (
                    r.dims,
                    r.sections,
                    r.freq_base,
                    r.factor,
                    r.original_context,
                );
                let rec = s.delta_value_heads * s.delta_key_dim * s.delta_value_dim;
                let a = [sl.delta, s.conv_dim() * (s.conv_kernel - 1), rec, sl.attend];
                StepPlanSpec::from_parts(
                    model.family,
                    a,
                    [s.heads_q, s.heads_kv, s.head_dim],
                    true,
                    rp,
                )
            };
            let cfg = SessionParkConfig {
                session_park: true,
                semantic_anchors: true,
                max_entries: 4,
                gdn_budget_bytes: 64 * 1024 * 1024,
                park_budget_bytes: 64 * 1024 * 1024,
                ..SessionParkConfig::default()
            };
            let park = SessionParkStore::from_loop_step_config(
                &ctx,
                &spec,
                crate::family::session_park::ParkKvFormat::Int8G32,
                cfg,
            )
            .unwrap();
            let step = LoopStep::open_model_with_dormant(
                Rc::clone(&ctx),
                &loaded,
                &model,
                routing,
                CACHE_ROWS,
                true,
                None,
            )
            .unwrap();
            let host = SynthHost {
                stepper: DeviceStepper::over(SynthDevice { step, embeds }).unwrap(),
                eos: Arc::from(vec![EOS]),
                park: Some(park),
            };
            let (pooled, s0) =
                PooledSessions::new(host, DecodeSession::default(), 2, false).expect("pooled");
            assert_eq!(
                pooled.max_seqs(),
                2,
                "CUDA test must enter batch_worker (max_seqs > 1)"
            );
            *tel_for_worker.lock().unwrap() = pooled.session_park_telemetry_arc();
            let live = Rc::new(Cell::new(1));
            let session = CappedSession {
                inner: s0,
                live: Rc::clone(&live),
            };
            let exec = CappedPooled {
                inner: pooled,
                live,
                max_live: 1,
                window_calls: 0,
                hold_window_on: Some((1, entered_tx, release_rx)),
            };
            worker_ctx.run(exec, session);
        },
        |handle| {
            handle.set_preemption_enabled(true);
            handle.set_step_mix_policy(Some(StepMixPolicy {
                max_tick_rows: 16,
                min_prefill_rows: 4,
                max_prefill_rows_with_decode: 8,
                decode_row_weight: 8,
            }));

            let (j1, mut h1) = Job::new(prompt_j1.clone(), greedy_gen(&tok, 8)).unwrap();
            handle.try_submit(j1).expect("submit j1");
            let mut j1_tokens = Vec::new();
            let enter_deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match entered_rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(()) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        while let Ok(ev) = h1.events.try_recv() {
                            match ev {
                                JobEvent::Started => {}
                                JobEvent::Batch(b) => j1_tokens.extend(b.tokens),
                                other => panic!("j1 ended before window 1: {other:?}"),
                            }
                        }
                        assert!(
                            Instant::now() < enter_deadline,
                            "j1 reached window 1: Timeout (tokens={j1_tokens:?})"
                        );
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        panic!("worker disconnected before window 1")
                    }
                }
            }

            let deadline = Instant::now() + Duration::from_secs(10);
            while j1_tokens.is_empty() {
                match h1.events.try_recv() {
                    Ok(JobEvent::Started) => {}
                    Ok(JobEvent::Batch(b)) => j1_tokens.extend(b.tokens),
                    other => {
                        assert!(Instant::now() < deadline, "unexpected event: {other:?}");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            }

            let (j2, h2) = Job::new(prompt_j2.clone(), greedy_gen(&tok, 4)).unwrap();
            handle.try_submit(j2).expect("submit j2");
            release_tx.send(()).expect("release window 1");

            let (j1_out, u1) = collect_job(h1, j1_tokens);
            let (j2_out, u2) = collect_job(h2, Vec::new());

            assert_eq!(u1.prompt_tokens, 32);
            assert_eq!(u1.completion_tokens, 8);
            assert_eq!(
                u1.prefill_pieces.count, 0,
                "mid-decode exact-length swap must resume decode without re-prefill"
            );
            assert_eq!(u2.prompt_tokens, 16);
            assert_eq!(u2.completion_tokens, 4);
            assert_eq!(
                j1_out, want_j1_chunked,
                "preempted CUDA LoopStep j1 must match chunked greedy baseline"
            );
            assert_eq!(
                j2_out, want_j2_chunked,
                "preempting CUDA LoopStep j2 must match chunked greedy baseline"
            );

            let snap = handle.metrics_snapshot();
            assert!(
                snap.admission.preempted_swap >= 1,
                "expected at least 1 live CUDA mid-decode swap preemption, got {:?}",
                snap.admission
            );
            assert_eq!(
                snap.admission.preempted_recompute, 0,
                "expected zero recompute preemptions with exact-length swap enabled, got {:?}",
                snap.admission
            );
        },
    );

    let tel = tel_holder
        .lock()
        .unwrap()
        .clone()
        .expect("telemetry recorded");
    assert_eq!(
        tel.snapshot().live_allocated_cells,
        0,
        "all session cells must be released on shutdown"
    );
}

pub(in crate::family::step) fn read_f32_buf(
    buf: &crate::kernels::cuda::DeviceBuffer,
    stream: &crate::kernels::cuda::DeviceStream,
    floats: usize,
) -> Vec<f32> {
    let mut bytes = vec![0u8; floats * 4];
    buf.read_at(stream, 0, &mut bytes).expect("read_at f32");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .enumerate()
        .map(|(i, (&x, &y))| {
            assert!(x.is_finite(), "non-finite lhs at index {i}: {x}");
            assert!(y.is_finite(), "non-finite rhs at index {i}: {y}");
            (x - y).abs()
        })
        .fold(0.0_f32, f32::max)
}

fn max_abs_val(a: &[f32]) -> f32 {
    a.iter()
        .enumerate()
        .map(|(i, &v)| {
            assert!(v.is_finite(), "non-finite value at index {i}: {v}");
            v.abs()
        })
        .fold(0.0_f32, f32::max)
}

fn unit_rms_rows(rows: usize, k: usize, rng: &mut u64) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * k];
    for row in out.chunks_exact_mut(k) {
        let mut ss = 0.0_f64;
        for v in row.iter_mut() {
            let s = lcg_f32(rng);
            *v = s;
            ss += f64::from(s) * f64::from(s);
        }
        let inv_rms = (1.0 / (ss / k as f64).sqrt()) as f32;
        for v in row.iter_mut() {
            *v *= inv_rms;
        }
    }
    out
}

fn run_prefill_schedule(
    step: &mut LoopStep<'_>,
    embeds: &[f32],
    prompt: &[u32],
    schedule: &[usize],
    exact_rows: bool,
    exact_chunks: bool,
) -> (Vec<f32>, usize) {
    step.reset().expect("reset");
    step.set_exact_routes(exact_rows, exact_chunks);
    let mut pos = 0usize;
    for &len in schedule {
        let rows = gather_rows(embeds, &prompt[pos..pos + len]);
        step.prefill(&rows, pos).expect("prefill chunk");
        pos += len;
    }
    assert_eq!(pos, prompt.len() - 1);
    let last_row = gather_rows(embeds, &prompt[pos..pos + 1]);
    step.decode(&last_row, pos).expect("decode last token");
    let logits = read_f32_buf(step.logits_row(), step.stream(), VOCAB);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logits in schedule {schedule:?}"
    );
    let argmax = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0;
    (logits, argmax)
}

fn verify_one_q8_projection(
    ctx: &CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    fixup: &crate::kernels::cuda::DeviceBuffer,
    wname: &str,
    w: &crate::kernels::cuda::NativeWeight,
    (col_off, ld): (usize, usize),
    rng: &mut u64,
) {
    use crate::kernels::cuda::prefill::gemm_q::{
        GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
    };
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

    let (k, rows, m) = (w.k(), w.n_rows(), 9usize);
    let x_host = unit_rms_rows(m, k, rng);
    let x_f32 = ctx.upload(&le_f32(&x_host)).expect("upload x");

    let y_one = ctx.allocate(rows * 4).expect("alloc y_one");
    let q8_one_bytes = q8_1_bytes(k, 1).expect("q8_1 one");
    let x_q8_one = ctx.allocate(q8_one_bytes).expect("alloc q8_1 one");
    let mut exact_out = vec![0.0_f32; m * rows];
    let mut mv1_out = vec![0.0_f32; m * rows];
    for t in 0..m {
        let xt = x_f32.range(t * k * 4, k * 4).expect("xt");
        let yr = y_one.range(0, rows * 4).expect("yr");
        ctx.matvec_dq_native(stream, w, xt, yr)
            .expect("matvec_dq_native");
        exact_out[t * rows..(t + 1) * rows].copy_from_slice(&read_f32_buf(&y_one, stream, rows));

        let q8r = x_q8_one.range(0, q8_one_bytes).expect("q8r");
        ctx.quantize_q8_1(
            stream,
            QuantizeCall {
                x: xt,
                y: q8r,
                k,
                ncols: 1,
            },
        )
        .expect("quantize_q8_1 ncols=1");
        ctx.matvec_native_invariant(stream, w, q8r, yr, 1)
            .expect("matvec_native_invariant ncols=1");
        mv1_out[t * rows..(t + 1) * rows].copy_from_slice(&read_f32_buf(&y_one, stream, rows));
    }

    let q8_8_bytes = q8_1_bytes(k, 8).expect("q8_1 8");
    let x_q8_8 = ctx.allocate(q8_8_bytes).expect("alloc q8_1 8");
    let y_mv8 = ctx.allocate(8 * rows * 4).expect("alloc y_mv8");
    ctx.quantize_q8_1(
        stream,
        QuantizeCall {
            x: x_f32.range(0, 8 * k * 4).expect("x8"),
            y: x_q8_8.range(0, q8_8_bytes).expect("q8_8"),
            k,
            ncols: 8,
        },
    )
    .expect("quantize_q8_1 ncols=8");
    ctx.matvec_native_invariant(
        stream,
        w,
        x_q8_8.range(0, q8_8_bytes).expect("q8_8"),
        y_mv8.range(0, 8 * rows * 4).expect("y_mv8"),
        8,
    )
    .expect("matvec_native_invariant ncols=8");
    let mv8_out = read_f32_buf(&y_mv8, stream, 8 * rows);

    let gq_q8_bytes = gemm_q_act_bytes(k, m).expect("gemm_q act");
    let gq_q8 = ctx.allocate(gq_q8_bytes).expect("alloc gq_q8");
    let y_gq = ctx.allocate(m * ld * 4).expect("alloc y_gq");
    ctx.gemm_q_quantize(
        stream,
        GemmQQuantizeCall {
            k,
            row_stride: k,
            m,
            x: x_f32.range(0, m * k * 4).expect("xm"),
            y: gq_q8.range(0, gq_q8_bytes).expect("gq_q8"),
        },
    )
    .expect("gemm_q_quantize");
    ctx.gemm_q_dense_native(
        stream,
        GemmQDenseNativeCall {
            weight: w,
            w_seg: None,
            m,
            q8_1: gq_q8.range(0, gq_q8_bytes).expect("gq_q8"),
            dst: y_gq.range(0, m * ld * 4).expect("y_gq"),
            ld,
            col_off,
            fixup: fixup.range(0, fixup.bytes()).expect("fixup"),
        },
    )
    .expect("gemm_q_dense_native");
    let gq_full = read_f32_buf(&y_gq, stream, m * ld);
    let mut gq9_out = vec![0.0_f32; m * rows];
    for t in 0..m {
        gq9_out[t * rows..(t + 1) * rows]
            .copy_from_slice(&gq_full[t * ld + col_off..t * ld + col_off + rows]);
    }

    let ex_max = max_abs_val(&exact_out);
    assert!(ex_max > 0.0, "{wname}: exact_max must be positive");
    let d_mv1_ex = max_abs_diff(&mv1_out, &exact_out);
    let d_mv8_mv1 = max_abs_diff(&mv8_out, &mv1_out[..8 * rows]);
    let d_gq9_ex = max_abs_diff(&gq9_out, &exact_out);
    let d_gq9_mv1 = max_abs_diff(&gq9_out, &mv1_out);
    eprintln!(
        "  {wname:28} ({rows:4}x{k:3}, off={col_off:4}, ld={ld:4}): exact_max={ex_max:.4e} |mv1-ex|/max={:.4e} |mv8-mv1|={d_mv8_mv1:.4e} |gq9-ex|/max={:.4e} |gq9-mv1|/max={:.4e}",
        d_mv1_ex / ex_max,
        d_gq9_ex / ex_max,
        d_gq9_mv1 / ex_max
    );
    assert_eq!(
        d_mv8_mv1, 0.0,
        "{wname}: matvec_q80 ncols=8 must match ncols=1"
    );
    assert!(
        d_mv1_ex <= 0.015 * ex_max,
        "{wname}: |mv1-ex|={d_mv1_ex:.4e} exceeds 1.5% of {ex_max:.4e}"
    );
    assert!(
        d_gq9_ex <= 0.015 * ex_max,
        "{wname}: |gq9-ex|={d_gq9_ex:.4e} exceeds 1.5% of {ex_max:.4e}"
    );
    assert!(
        d_gq9_mv1 <= 0.005 * ex_max,
        "{wname}: |gq9-mv1|={d_gq9_mv1:.4e} exceeds 0.5% of {ex_max:.4e}"
    );
}

fn verify_swiglu_q8_vs_rows(
    ctx: &CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    fixup: &crate::kernels::cuda::DeviceBuffer,
    down_w: &crate::kernels::cuda::NativeWeight,
    rng: &mut u64,
) {
    use crate::kernels::cuda::prefill::gemm_q::{
        GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
    };
    use crate::kernels::cuda::prefill::swiglu_rows::{SwigluRowsCall, SwigluRowsShape};
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
    use crate::kernels::cuda::resident::swiglu_q8::SwigluQ8Call;

    let (m, n_ff, rows) = (9usize, FF, down_w.n_rows());
    let ld_in = 2 * n_ff;
    let gu_host = unit_rms_rows(m, ld_in, rng);
    let mut act_ref = vec![0.0_f32; m * n_ff];
    for t in 0..m {
        for i in 0..n_ff {
            let g = gu_host[t * ld_in + i];
            let u = gu_host[t * ld_in + n_ff + i];
            act_ref[t * n_ff + i] = (g / (1.0 + (-g).exp())) * u;
        }
    }
    let gu_buf = ctx.upload(&le_f32(&gu_host)).expect("upload gu");
    let act_ref_buf = ctx.upload(&le_f32(&act_ref)).expect("upload act_ref");
    let y_one = ctx.allocate(rows * 4).expect("alloc y_one");
    let q8_one_bytes = q8_1_bytes(n_ff, 1).expect("q8_1 one");
    let q8_one = ctx.allocate(q8_one_bytes).expect("alloc q8_1 one");
    let mut ex_down = vec![0.0_f32; m * rows];
    let mut mv1_down = vec![0.0_f32; m * rows];
    for t in 0..m {
        let yr = y_one.range(0, rows * 4).expect("yr");
        ctx.matvec_dq_native(
            stream,
            down_w,
            act_ref_buf.range(t * n_ff * 4, n_ff * 4).expect("act_t"),
            yr,
        )
        .expect("matvec_dq down");
        ex_down[t * rows..(t + 1) * rows].copy_from_slice(&read_f32_buf(&y_one, stream, rows));

        let q8r = q8_one.range(0, q8_one_bytes).expect("q8r");
        ctx.swiglu_q8(
            stream,
            SwigluQ8Call {
                gu: gu_buf.range(t * ld_in * 4, ld_in * 4).expect("gu_t"),
                q8: q8r,
                n_ff,
                y_slot_stride: ld_in,
                slots: 1,
                glu_done: false,
            },
        )
        .expect("swiglu_q8 slots=1");
        ctx.matvec_native(stream, down_w, q8r, yr, 1)
            .expect("matvec_native down");
        mv1_down[t * rows..(t + 1) * rows].copy_from_slice(&read_f32_buf(&y_one, stream, rows));
    }

    let act_gpu = ctx.allocate(m * n_ff * 4).expect("alloc act_gpu");
    ctx.swiglu_rows(
        stream,
        SwigluRowsCall {
            shape: SwigluRowsShape {
                rows: m,
                n_ff,
                up_off: n_ff,
                ld_in,
                ld_out: n_ff,
            },
            gu: gu_buf.range(0, m * ld_in * 4).expect("gu"),
            act: act_gpu.range(0, m * n_ff * 4).expect("act_gpu"),
        },
    )
    .expect("swiglu_rows");
    let gq_q8_bytes = gemm_q_act_bytes(n_ff, m).expect("gq act bytes");
    let gq_q8 = ctx.allocate(gq_q8_bytes).expect("alloc gq_q8");
    let y_gq = ctx.allocate(m * rows * 4).expect("alloc y_gq");
    ctx.gemm_q_quantize(
        stream,
        GemmQQuantizeCall {
            k: n_ff,
            row_stride: n_ff,
            m,
            x: act_gpu.range(0, m * n_ff * 4).expect("act_gpu"),
            y: gq_q8.range(0, gq_q8_bytes).expect("gq_q8"),
        },
    )
    .expect("gemm_q_quantize down");
    ctx.gemm_q_dense_native(
        stream,
        GemmQDenseNativeCall {
            weight: down_w,
            w_seg: None,
            m,
            q8_1: gq_q8.range(0, gq_q8_bytes).expect("gq_q8"),
            dst: y_gq.range(0, m * rows * 4).expect("y_gq"),
            ld: rows,
            col_off: 0,
            fixup: fixup.range(0, fixup.bytes()).expect("fixup"),
        },
    )
    .expect("gemm_q_dense_native down");
    let gq9_down = read_f32_buf(&y_gq, stream, m * rows);

    let ex_max = max_abs_val(&ex_down);
    assert!(ex_max > 0.0, "swiglu+down: ex_down_max must be positive");
    let d_mv1_ex = max_abs_diff(&mv1_down, &ex_down);
    let d_gq9_ex = max_abs_diff(&gq9_down, &ex_down);
    let d_gq9_mv1 = max_abs_diff(&gq9_down, &mv1_down);
    eprintln!(
        "  swiglu+down ({rows}x{n_ff}): ex_down_max={ex_max:.4e} |mv1_down-ex_down|/max={:.4e} |gq9_down-ex_down|/max={:.4e} |gq9_down-mv1_down|/max={:.4e}",
        d_mv1_ex / ex_max,
        d_gq9_ex / ex_max,
        d_gq9_mv1 / ex_max
    );
    assert!(
        d_mv1_ex <= 0.015 * ex_max,
        "swiglu+down: |mv1_down-ex_down|={d_mv1_ex:.4e} exceeds 1.5% of {ex_max:.4e}"
    );
    assert!(
        d_gq9_ex <= 0.015 * ex_max,
        "swiglu+down: |gq9_down-ex_down|={d_gq9_ex:.4e} exceeds 1.5% of {ex_max:.4e}"
    );
    assert!(
        d_gq9_mv1 <= 0.01 * ex_max,
        "swiglu+down: |gq9_down-mv1_down|={d_gq9_mv1:.4e} exceeds 1% of {ex_max:.4e}"
    );
}

fn verify_q8_single_projection_and_swiglu_parity(ctx: &CudaContext, loaded: &CudaWeights) {
    let stream = ctx.stream().expect("stream");
    let fixup = ctx
        .allocate(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
        .expect("alloc fixup");
    let cases: &[(&str, usize, usize)] = &[
        ("blk.0.ffn_gate.weight", 0, 1024),
        ("blk.0.ffn_up.weight", 512, 1024),
        ("blk.0.ffn_down.weight", 0, 256),
        ("blk.0.attn_qkv_gate.weight", 0, 1544),
        ("blk.0.ssm_beta_alpha.weight", 1536, 1544),
    ];
    let mut rng = 0xfeed_face_1234_5678_u64;
    for &(wname, col_off, ld) in cases {
        let w = match loaded.get(wname).expect("weight exists") {
            CudaWeight::Native { weight, .. } => weight,
            _ => panic!("{wname} is not Native"),
        };
        verify_one_q8_projection(ctx, &stream, &fixup, wname, w, (col_off, ld), &mut rng);
    }
    let down_w = match loaded.get("blk.0.ffn_down.weight").expect("down weight") {
        CudaWeight::Native { weight, .. } => weight,
        _ => panic!("blk.0.ffn_down.weight is not Native"),
    };
    verify_swiglu_q8_vs_rows(ctx, &stream, &fixup, down_w, &mut rng);
}

#[test]
fn cuda_loop_step_prefill_chunk_invariance_and_q8_dispatch_bounds() {
    if !device_present("cuda_loop_step_prefill_chunk_invariance_and_q8_dispatch_bounds") {
        return;
    }

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let (model, routing, loaded, embeds) = build_synthetic_model(&ctx, 128);
    let is_ampere = ctx.is_ampere().unwrap_or(false);
    if is_ampere {
        verify_q8_single_projection_and_swiglu_parity(&ctx, &loaded);
    } else {
        eprintln!(
            "cuda_loop_step_prefill_chunk_invariance_and_q8_dispatch_bounds: skipped gemm_q micro-checks (requires Ampere+)"
        );
    }

    // Pins default CUDA switches (FIFI_CUDA_EXACT_TRANSCENDENTALS=1, FIFI_CUDA_Q8_1_ROUNDED=1,
    // default FIFI_CUDA_DECODE_DQ_ROLES) across MATVEC_ROWS=8.
    let mut step = LoopStep::open_model_with_dormant(
        Rc::clone(&ctx),
        &loaded,
        &model,
        routing,
        128,
        true,
        None,
    )
    .expect("open step");
    let prompt: Vec<u32> = (0..32u32)
        .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
        .collect();
    let seq1 = [1usize; 31];
    let c4 = [4usize, 4, 4, 4, 4, 4, 4, 3];
    let c7888 = [7usize, 8, 8, 8];
    let c9913 = [9usize, 9, 13];
    let c1516 = [15usize, 16];
    let c1615 = [16usize, 15];
    let c1714 = [17usize, 14];
    let u31 = [31usize];

    let (gt, gt_arg) = run_prefill_schedule(&mut step, &embeds, &prompt, &seq1, true, true);
    for (name, sched) in [
        ("chunks_7_8_8_8", &c7888[..]),
        ("chunks_15_16", &c1516[..]),
        ("unchunked_31", &u31[..]),
    ] {
        let (got, arg) = run_prefill_schedule(&mut step, &embeds, &prompt, sched, true, true);
        let diff = max_abs_diff(&got, &gt);
        assert_eq!(arg, gt_arg, "exact {name}: argmax diverged");
        assert!(diff <= 5e-4, "exact {name}: diff={diff:.6e} > 5e-4");
    }

    let (def_seq, def_seq_arg) =
        run_prefill_schedule(&mut step, &embeds, &prompt, &seq1, false, false);
    assert_eq!(def_seq_arg, gt_arg, "default seq_1x31: argmax diverged");
    for (name, sched) in [("chunks_4", &c4[..]), ("chunks_7_8_8_8", &c7888[..])] {
        let (got, arg) = run_prefill_schedule(&mut step, &embeds, &prompt, sched, false, false);
        assert_eq!(arg, gt_arg, "default {name}: argmax diverged");
        assert_eq!(
            max_abs_diff(&got, &def_seq),
            0.0,
            "default {name}: m<=8 schedule must match seq_1x31 bit-for-bit"
        );
    }

    if is_ampere {
        let (def_u31, def_u31_arg) =
            run_prefill_schedule(&mut step, &embeds, &prompt, &u31, false, false);
        assert_eq!(def_u31_arg, gt_arg, "default unchunked_31: argmax diverged");
        for (name, sched) in [
            ("chunks_9_9_13", &c9913[..]),
            ("chunks_15_16", &c1516[..]),
            ("chunks_16_15", &c1615[..]),
            ("chunks_17_14", &c1714[..]),
        ] {
            let (got, arg) = run_prefill_schedule(&mut step, &embeds, &prompt, sched, false, false);
            assert_eq!(arg, gt_arg, "default {name}: argmax diverged");
            assert_eq!(
                max_abs_diff(&got, &def_u31),
                0.0,
                "default {name}: m>=9 schedule must match unchunked_31 bit-for-bit"
            );
        }
    }
}

/// Swaps a real part between two real dormant sessions through `swap_part_checked`.
///
/// The executor-level test in `dormant_exec` drives `select_session` directly and pins the
/// mapping swap. This test drives the swap a host performs. It queues outgoing main-stream work
/// before the swap. The incoming session then writes the same staging plane behind the fence.
/// It also pins the refusal of a failed settle.
#[test]
fn cuda_part_swap_orders_staging_behind_the_fence_and_refuses_a_failed_settle() {
    const NAME: &str = "cuda_part_swap_orders_staging_behind_the_fence_and_refuses_a_failed_settle";
    if !device_present(NAME) {
        return;
    }
    const CACHE_ROWS: usize = 1024;
    // The rows of the second part: fewer than the pool's own part, so the two parts' cell counts
    // differ from the start and no part grows past the ceiling.
    const FRESH_ROWS: usize = CACHE_ROWS - BLOCK_TOKENS;
    const BLOCK_TOKENS: usize = 64;
    const HOT_BLOCKS: usize = 8;
    const HOT_ROWS: usize = HOT_BLOCKS * BLOCK_TOKENS;
    /// Copies in the main-stream chain. The queued device traffic is `CHAIN_COPIES * READ_BYTES`
    /// bytes of device-to-device copies, and every one of them reads the staging plane, so the
    /// chain is still queued when the swap enqueues the next session's staging write.
    const CHAIN_COPIES: usize = 4096;
    const READ_BYTES: usize = 64;

    let ctx = Rc::new(CudaContext::new().unwrap());
    let (model, routing, loaded, embeds) = build_synthetic_model(&ctx, CACHE_ROWS);
    let cfg = DormantExecConfig {
        block_tokens: BLOCK_TOKENS,
        compact_vram: true,
        ..DormantExecConfig::for_test()
    };
    let plan = DormantPhysicalPlan {
        logical_rows: CACHE_ROWS,
        logical_blocks: CACHE_ROWS.div_ceil(BLOCK_TOKENS),
        logical_kv_bytes: 0,
        backing: DormantGpuBackingMode::BoundedHotPool {
            hot_pool_blocks: HOT_BLOCKS,
            hot_pool_rows: HOT_ROWS,
            page_cells: BLOCK_TOKENS,
            wave_q_batch: 1,
        },
        gpu_kv_bytes: 0,
        gpu_recall_working_set_bytes: 0,
        gpu_simultaneous_bytes: 0,
        gpu_sparse_bytes: 0,
        gpu_total_bytes: 0,
        host_pinned_staging_bytes: 0,
        host_park_commitment_bytes: 0,
        required_cold_bytes: 0,
        effective_ram_cold_bytes: 0,
        nvme_required_bytes: 0,
        nvme_usable_bytes: 0,
        device_kv_budget_bytes: None,
        sessions: 2,
    };
    let step = LoopStep::open_model_with_dormant_plan(
        Rc::clone(&ctx),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        true,
        Some(cfg),
        plan,
    )
    .expect("bounded dormant step");
    let host = SynthHost {
        stepper: DeviceStepper::over(SynthDevice {
            step,
            embeds: Arc::clone(&embeds),
        })
        .expect("stepper"),
        eos: Arc::from(vec![EOS]),
        park: None,
    };
    // Two pooled sessions, each holding a part of its own: the pool allocates one part per
    // session, and `new_part` attaches one dormant session guard to each part.
    let (mut pooled, _first_session) =
        PooledSessions::new(host, DecodeSession::default(), 4, false).expect("pooled");
    let mut second_session = pooled.new_session().expect("second pooled session");

    let first_bytes: Vec<u8> = (0..READ_BYTES).map(|i| i as u8).collect();
    let second_bytes: Vec<u8> = first_bytes.iter().map(|b| b ^ 0xFF).collect();
    let result = ctx.allocate(READ_BYTES).expect("result buffer");

    // Arm 1: the outgoing session's main-stream reads of the staging plane are queued, the part
    // swaps to the other session, and the incoming session's write of the same plane is enqueued
    // on the staging copy stream afterwards.
    let (waits_before, active_before) = {
        let host_ref = pooled.step_ref();
        let step = &host_ref.stepper.device().step;
        let exec = step.dormant_executor().expect("bounded executor");
        assert!(
            exec.is_bounded_hot_pool(),
            "the fixture opened a bounded hot pool"
        );
        let plane = exec.test_stage_plane(0).expect("staging plane");
        assert!(
            plane.bytes() >= READ_BYTES,
            "the staging plane holds the bytes this test reads"
        );
        plane
            .write_at(step.stream(), 0, &first_bytes)
            .expect("seed the staging plane");
        for _ in 0..CHAIN_COPIES {
            ctx.copy_device(
                step.stream(),
                plane.range(0, READ_BYTES).expect("plane range"),
                result.range(0, READ_BYTES).expect("result range"),
            )
            .expect("chain copy");
        }
        (exec.test_switch_fence_waits(), exec.active_session_id())
    };
    let mut part = PartHost::new_part(pooled.step_mut(), FRESH_ROWS).expect("a second part");
    PartHost::swap_part_checked(pooled.step_mut(), &mut part).expect("the first swap runs");
    let mut out = vec![0u8; READ_BYTES];
    {
        let host_ref = pooled.step_ref();
        let step = &host_ref.stepper.device().step;
        let exec = step.dormant_executor().expect("bounded executor");
        assert_eq!(
            exec.test_switch_fence_waits(),
            waits_before + 1,
            "the staging copy stream waits on the session-switch fence of a real part swap"
        );
        assert_ne!(
            exec.active_session_id(),
            active_before,
            "the swap installs the other session"
        );
        let copy_stream = exec
            .test_stage_copy_stream()
            .expect("the staging copy stream");
        let plane = exec.test_stage_plane(0).expect("staging plane");
        plane
            .write_at_enqueue(copy_stream, 0, &second_bytes)
            .expect("the incoming session's staging write");
        step.stream().synchronize().expect("main stream");
        copy_stream.synchronize().expect("staging copy stream");
        result
            .read_at(step.stream(), 0, &mut out)
            .expect("read the result buffer");
    }
    assert_eq!(
        out, first_bytes,
        "the queued main-stream reads see the outgoing session's bytes, never the later staging write"
    );

    // Arm 2: an armed drain failure refuses the swap, and the session arm 1 installed stays
    // installed. `active_before` is the id before arm 1, so it cannot be the id a refusal keeps:
    // the id captured immediately before the refused swap is the one the refusal preserves.
    //
    // The second part was built with fewer rows than the pool's own part, and arm 1's successful
    // exchange gave each part the other's rows: the step runs the smaller part and `part` carries
    // the pool's larger one. `exchange_part_state` swaps `cache_rows`, which `cells()` reports, so
    // a successful exchange here would replace the part's rows with the installed part's and the
    // assertions below would fail. The fed count is not exchanged and cannot tell a successful
    // swap from a refused one.
    let installed_rows = pooled.step_ref().stepper.device().step.cache_rows();
    assert_ne!(
        part.cells(),
        installed_rows,
        "the part's rows differ from the installed part's rows"
    );
    let rows_before = part.cells();
    let installed_before = {
        let host_ref = pooled.step_ref();
        let exec = host_ref
            .stepper
            .device()
            .step
            .dormant_executor()
            .expect("bounded executor");
        let installed = exec.active_session_id();
        assert_ne!(
            installed, active_before,
            "arm 1 installed the other session"
        );
        exec.test_arm_fail_next_drain("first");
        installed
    };
    let first = PartHost::swap_part_checked(pooled.step_mut(), &mut part)
        .expect_err("a failed settle refuses the swap");
    assert_eq!(
        part.cells(),
        rows_before,
        "a refused swap exchanges nothing: the part keeps the rows arm 2 gave it"
    );
    assert_ne!(
        part.cells(),
        installed_rows,
        "a refused swap never takes the installed part's rows"
    );
    {
        let host_ref = pooled.step_ref();
        let exec = host_ref
            .stepper
            .device()
            .step
            .dormant_executor()
            .expect("bounded executor");
        assert_eq!(
            exec.active_session_id(),
            installed_before,
            "a refused swap leaves the session arm 1 installed in place"
        );
        let latched = exec.check_latched().expect_err("the latch holds the fault");
        assert_eq!(latched, first, "the latch holds the settle's error");
    }
    // The pooled path may report the latched fault itself or wrap it, so this pins the reason
    // the armed drain appended; the latch's own equality is pinned above.
    let pooled_err = pooled
        .prefill(&mut second_session, &[0u32])
        .expect_err("a latched executor refuses the next pooled operation");
    let pooled_text = format!("{pooled_err:?}");
    assert!(
        pooled_text.contains("dormant settle drain failed") && pooled_text.contains("first"),
        "the next pooled operation reports the armed drain's reason: {pooled_text}"
    );
    {
        let host_ref = pooled.step_ref();
        let step = &host_ref.stepper.device().step;
        let exec = step.dormant_executor().expect("bounded executor");
        exec.test_arm_fail_next_drain("second");
        let second = exec
            .settle_for_session_switch(step.stream())
            .expect_err("the armed drain fails again");
        assert_ne!(second, first, "the second failure is a distinct error");
        assert_eq!(
            exec.check_latched().expect_err("the latch is kept"),
            first,
            "the first error survives a second failure"
        );
    }
}
