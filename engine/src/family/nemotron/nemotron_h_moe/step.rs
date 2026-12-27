//! Unified host `TokenStepper` for `nemotron_h_moe` GGUF models.
//!
//! Reuses Fifi's shared `nemotron35::forward` primitives verbatim:
//! - `rms_norm`
//! - `mamba::mamba_block_forward_with_projector` (with `ssm_a = -exp(A_log)` converted via
//!   `Weights::read_ssm_a_as_log`)
//! - `attention_block_step_with_projector` (NoPE GQA, two-plane F32 K/V)
//! - `moe::{route_with_projector, apply_routed_experts_with_projector, expert_forward_with_projector}`
//!   (non-gated 2-matrix ReLU² MoE with sigmoid + `exp_probs_b.bias`, `routed_scaling_factor`,
//!   and shared expert)
//!
//! State layout is derived from the canonical `StepStateLayout` (`host_state::mamba_f32_layout`
//! with `RecurrentKind::Mamba` and `PositionEncoding::None`).

use crate::{
    EngError,
    family::{
        nemotron::nemotron35::{
            forward::{
                attention_block_step_with_projector,
                mamba::{MambaConfig, mamba_block_forward_with_projector},
                moe::{
                    ExpertWeights, MlpWeights, MoeConfig, apply_routed_experts_with_projector,
                    expert_forward_with_projector, route_with_projector,
                },
                rms_norm,
            },
            projection::{HostProjector, project_rows},
        },
        session::{Kept, TokenStepper},
    },
    tensor::{Dtype, Tensor},
};

use super::{BlockKind, FAMILY, weights::Weights};

#[derive(Clone)]
enum BlockState {
    Mamba { conv: Tensor, ssm: Tensor },
    Attention { keys: Vec<f32>, values: Vec<f32> },
    Moe,
}

/// Per-sequence recurrent and KV state for `nemotron_h_moe`.
#[derive(Clone)]
pub(crate) struct ModelState {
    blocks: Vec<BlockState>,
    pos: usize,
    capacity: usize,
    generation: u64,
}

impl ModelState {
    pub(crate) fn new(weights: &Weights, capacity: usize) -> Result<Self, EngError> {
        let s = weights.spec();
        let conv_dim = s.conv_dim();
        let mut blocks = Vec::with_capacity(s.blocks.len());
        for kind in &s.blocks {
            blocks.push(match kind {
                BlockKind::Mamba => BlockState::Mamba {
                    conv: zeros_f32(&[conv_dim as u32, s.ssm_conv_kernel as u32])?,
                    ssm: zeros_f32(&[
                        s.ssm_num_heads as u32,
                        s.ssm_head_dim() as u32,
                        s.ssm_state_size as u32,
                    ])?,
                },
                BlockKind::Attention => {
                    let kv_len = capacity
                        .checked_mul(s.kv_heads * s.head_dim)
                        .ok_or_else(|| err("KV cache size overflow"))?;
                    BlockState::Attention {
                        keys: vec![0.0; kv_len],
                        values: vec![0.0; kv_len],
                    }
                }
                BlockKind::Moe => BlockState::Moe,
            });
        }
        Ok(Self {
            blocks,
            pos: 0,
            capacity,
            generation: 1,
        })
    }

    pub(crate) fn clear(&mut self, weights: &Weights) -> Result<(), EngError> {
        let next_gen = self.generation.wrapping_add(1).max(1);
        *self = Self::new(weights, self.capacity)?;
        self.generation = next_gen;
        Ok(())
    }

    fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.pos as u64).to_le_bytes());
        for block in &self.blocks {
            match block {
                BlockState::Mamba { conv, ssm } => {
                    if let Some(b) = conv.host_bytes() {
                        out.extend_from_slice(b);
                    }
                    if let Some(b) = ssm.host_bytes() {
                        out.extend_from_slice(b);
                    }
                }
                BlockState::Attention { keys, values } => {
                    let width = keys.len() / self.capacity.max(1);
                    let used = self.pos.min(self.capacity) * width;
                    for v in &keys[..used] {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    for v in &values[..used] {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                BlockState::Moe => {}
            }
        }
        out
    }

    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<(), EngError> {
        let mut cursor = 0usize;
        fn read<'a>(src: &'a [u8], cur: &mut usize, len: usize) -> Result<&'a [u8], EngError> {
            let end = cur
                .checked_add(len)
                .filter(|&e| e <= src.len())
                .ok_or_else(|| err("truncated snapshot bytes"))?;
            let slice = &src[*cur..end];
            *cur = end;
            Ok(slice)
        }
        let pos_bytes = read(bytes, &mut cursor, 8)?;
        let pos = u64::from_le_bytes(pos_bytes.try_into().unwrap()) as usize;
        if pos > self.capacity {
            return Err(err(format!(
                "snapshot position {pos} exceeds capacity {}",
                self.capacity
            )));
        }
        for block in &mut self.blocks {
            match block {
                BlockState::Mamba { conv, ssm } => {
                    let conv_shape = conv.shape().to_vec();
                    let ssm_shape = ssm.shape().to_vec();
                    let conv_len = conv.host_bytes().map(|b| b.len()).unwrap_or(0);
                    let ssm_len = ssm.host_bytes().map(|b| b.len()).unwrap_or(0);
                    let cb = read(bytes, &mut cursor, conv_len)?.to_vec();
                    let sb = read(bytes, &mut cursor, ssm_len)?.to_vec();
                    *conv = Tensor::try_from_host(Dtype::F32, conv_shape, cb)?;
                    *ssm = Tensor::try_from_host(Dtype::F32, ssm_shape, sb)?;
                }
                BlockState::Attention { keys, values } => {
                    let width = keys.len() / self.capacity.max(1);
                    let used = pos * width;
                    let kbytes = read(bytes, &mut cursor, used * 4)?;
                    let vbytes = read(bytes, &mut cursor, used * 4)?;
                    for (dst, chunk) in keys[..used].iter_mut().zip(kbytes.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(*chunk);
                    }
                    for (dst, chunk) in values[..used].iter_mut().zip(vbytes.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(*chunk);
                    }
                }
                BlockState::Moe => {}
            }
        }
        if cursor != bytes.len() {
            return Err(err("unexpected trailing bytes in snapshot"));
        }
        self.pos = pos;
        Ok(())
    }
}

/// Releases any cross-process `HostLedger` stage claimed for expert staging/workspace on drop.
struct HostLedgerStageGuard {
    key: String,
    active: bool,
}

impl Drop for HostLedgerStageGuard {
    fn drop(&mut self) {
        if self.active {
            crate::family::mem::host_ledger::HostLedger::unstage(&self.key);
        }
    }
}

/// Unified host stepper for `nemotron_h_moe` GGUF models.
pub(crate) struct Step {
    weights: Weights,
    projector: HostProjector,
    state: ModelState,
    /// Canonical `step-state-v2` hybrid state mirror (Mamba slots + two-plane F32 NoPE KV)
    /// used for atomic `HostSnapshotReuse` / `HostStoreDisk` export and import.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by snapshot/state tests outside CUDA Linux builds"
        )
    )]
    kv_state: crate::family::step::host_state::HostStepState,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by snapshot/state tests outside CUDA Linux builds"
        )
    )]
    ledger: std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    _expert_staging: Option<crate::family::mem::resource_ledger::CommittedAllocation>,
    _workspace: Option<crate::family::mem::resource_ledger::CommittedAllocation>,
    _host_stage: HostLedgerStageGuard,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by snapshot/state tests outside CUDA Linux builds"
        )
    )]
    layout: crate::family::step::layout::StepStateLayout,
    kept_bytes: u64,
}

impl Step {
    pub(crate) fn open(weights: Weights, capacity: usize) -> Result<Self, EngError> {
        Self::open_with_ledger(
            weights,
            capacity,
            crate::family::mem::resource_ledger::ResourceLedger::host_arc(),
        )
    }

    pub(crate) fn open_with_ledger(
        weights: Weights,
        capacity: usize,
        ledger: std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) -> Result<Self, EngError> {
        let layout = weights.spec().canonical_state_layout(
            u32::try_from(capacity).map_err(|_| err("context capacity overflow"))?,
        )?;
        let kept_bytes = layout.standalone_bytes()?;
        let domain = ledger.canonical_host_domain();
        let kv_state = crate::family::step::host_state::HostStepState::try_new_with_ledger(
            layout.clone(),
            &ledger,
            domain,
        )?;
        let (expert_staging_bytes, workspace_bytes) = {
            let s = weights.spec();
            let expert_bytes = if s.moe_count() > 0 {
                (s.expert_used_count as u64)
                    .saturating_mul(2)
                    .saturating_mul(s.hidden_size as u64)
                    .saturating_mul(s.moe_intermediate_size as u64)
                    .saturating_mul(4)
            } else {
                0
            };
            let ws_elems = (s.ssm_in_dim() as u64)
                .saturating_add(s.conv_dim() as u64)
                .saturating_add(s.ssm_inner_size as u64)
                .saturating_add(s.shared_expert_intermediate_size as u64)
                .saturating_add(s.vocab_size as u64);
            (expert_bytes, ws_elems.saturating_mul(4))
        };
        static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let stage_id = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stage_key = format!("{FAMILY}:staging:{:p}:{stage_id}", ledger.as_ref());
        let total_staged = expert_staging_bytes.saturating_add(workspace_bytes);
        let stage_active = if crate::family::mem::host_ledger::HostLedger::is_active()
            && total_staged > 0
        {
            if !crate::family::mem::host_ledger::HostLedger::try_stage_strict(
                &stage_key,
                total_staged,
            )? {
                return Err(EngError::MemoryPlan(format!(
                    "{FAMILY}: HostLedger denied {total_staged} B for expert staging and workspace"
                )));
            }
            true
        } else {
            false
        };
        // Guard immediately so subsequent reservation or state-allocation errors unstage cleanly.
        let host_stage = HostLedgerStageGuard {
            key: stage_key,
            active: stage_active,
        };
        let expert_owner = ledger.register_owner(
            crate::family::mem::resource_ledger::ResourceOwnerKind::ExpertPool,
            "nemotron_h_moe_experts",
        );
        let expert_staging = if expert_staging_bytes > 0 {
            Some(
                ledger
                    .try_reserve(
                        expert_owner,
                        domain,
                        crate::family::mem::resource_ledger::ResourceCategory::StagingBuffers,
                        expert_staging_bytes,
                    )
                    .map_err(|e| {
                        EngError::MemoryPlan(format!(
                            "{FAMILY}: expert staging reservation denied: {e}"
                        ))
                    })?
                    .commit(),
            )
        } else {
            None
        };
        let ws_owner = ledger.register_owner(
            crate::family::mem::resource_ledger::ResourceOwnerKind::Engine,
            "nemotron_h_moe_workspace",
        );
        let workspace = if workspace_bytes > 0 {
            Some(
                ledger
                    .try_reserve(
                        ws_owner,
                        domain,
                        crate::family::mem::resource_ledger::ResourceCategory::ExecutionWorkspace,
                        workspace_bytes,
                    )
                    .map_err(|e| {
                        EngError::MemoryPlan(format!("{FAMILY}: workspace reservation denied: {e}"))
                    })?
                    .commit(),
            )
        } else {
            None
        };
        let state = ModelState::new(&weights, capacity)?;
        Ok(Self {
            weights,
            projector: HostProjector,
            state,
            kv_state,
            ledger,
            _expert_staging: expert_staging,
            _workspace: workspace,
            _host_stage: host_stage,
            layout,
            kept_bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn resource_ledger_arc(
        &self,
    ) -> std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger> {
        std::sync::Arc::clone(&self.ledger)
    }

    #[cfg(test)]
    pub(crate) fn state_layout(&self) -> &crate::family::step::layout::StepStateLayout {
        &self.layout
    }

    /// Exports the hybrid state (all Mamba conv/SSM slots + all NoPE attention K/V planes at
    /// `self.state.pos`) into a canonical `step-state-v2` [`StateSnapshot`].
    #[cfg(test)]
    pub(crate) fn export_state_snapshot(
        &mut self,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        let mut rings = Vec::new();
        let mut records = Vec::new();
        let mut attn_visit = 0usize;
        let pos = self.state.pos;
        for block in &self.state.blocks {
            match block {
                BlockState::Mamba { conv, ssm } => {
                    rings.push(
                        conv.host_bytes()
                            .ok_or_else(|| err("Mamba conv state is not host-backed"))?,
                    );
                    records.push(
                        ssm.host_bytes()
                            .ok_or_else(|| err("Mamba ssm state is not host-backed"))?,
                    );
                }
                BlockState::Attention { keys, values } => {
                    let width = keys.len() / self.state.capacity.max(1);
                    let used = pos.min(self.state.capacity) * width;
                    let (k_dst, v_dst) = self
                        .kv_state
                        .visit_kv_mut(attn_visit)
                        .ok_or_else(|| err("missing attention KV plane"))?;
                    k_dst[..used].copy_from_slice(&keys[..used]);
                    if let Some(v_dst) = v_dst {
                        v_dst[..used].copy_from_slice(&values[..used]);
                    }
                    attn_visit += 1;
                }
                BlockState::Moe => {}
            }
        }
        self.kv_state
            .export_snapshot_at(pos, Some(&rings), Some(&records))
    }

    /// Validates and imports a canonical `step-state-v2` [`StateSnapshot`] atomically into both
    /// Mamba recurrent slots and NoPE attention K/V planes before updating live state.
    #[cfg(test)]
    pub(crate) fn import_state_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        let mut staged = self.kv_state.clone();
        staged.import_snapshot(snap)?;
        let pos = staged.fed();
        if pos > self.state.capacity {
            return Err(err(format!(
                "snapshot position {pos} exceeds capacity {}",
                self.state.capacity
            )));
        }
        let s = self.weights.spec();
        let conv_dim = s.conv_dim() as u32;
        let kernel = s.ssm_conv_kernel as u32;
        let heads = s.ssm_num_heads as u32;
        let head_dim = s.ssm_head_dim() as u32;
        let state_size = s.ssm_state_size as u32;
        let mut next_state = ModelState::new(&self.weights, self.state.capacity)?;
        next_state.generation = self.state.generation;
        let mut slot = 0usize;
        let mut attn_visit = 0usize;
        for block in &mut next_state.blocks {
            match block {
                BlockState::Mamba { conv, ssm } => {
                    let (ring, rec) = staged
                        .recurrent_slot(slot)
                        .ok_or_else(|| err("missing Mamba recurrent slot in snapshot"))?;
                    *conv = f32_tensor(&[conv_dim, kernel], ring)?;
                    *ssm = f32_tensor(&[heads, head_dim, state_size], rec)?;
                    slot += 1;
                }
                BlockState::Attention { keys, values } => {
                    let width = keys.len() / self.state.capacity.max(1);
                    let used = pos * width;
                    let (k_src, v_src) = staged
                        .visit_kv_mut(attn_visit)
                        .ok_or_else(|| err("missing attention KV prefix in snapshot"))?;
                    keys[..used].copy_from_slice(&k_src[..used]);
                    if let Some(v_src) = v_src {
                        values[..used].copy_from_slice(&v_src[..used]);
                    }
                    attn_visit += 1;
                }
                BlockState::Moe => {}
            }
        }
        next_state.pos = pos;
        self.kv_state = staged;
        self.state = next_state;
        Ok(())
    }

    fn advance(&mut self, token: u32) -> Result<Tensor, EngError> {
        let (vocab_size, hidden_size, blocks) = {
            let s = self.weights.spec();
            (s.vocab_size, s.hidden_size, s.blocks.clone())
        };
        if self.state.pos >= self.state.capacity {
            return Err(EngError::ContextLimit(format!(
                "{FAMILY}: position {} reached context limit {}",
                self.state.pos, self.state.capacity
            )));
        }
        if (token as usize) >= vocab_size {
            return Err(EngError::BadRequest(format!(
                "{FAMILY}: token {token} is outside vocabulary size {vocab_size}"
            )));
        }

        let embed =
            self.weights
                .read_slice_f32("token_embd.weight", token as usize, hidden_size, 1)?;
        let mut hidden = f32_tensor(&[1, hidden_size as u32], &embed)?;
        let pos = self.state.pos;

        for (i, kind) in blocks.iter().enumerate() {
            let norm_w = self
                .weights
                .read_f32_tensor(&format!("blk.{i}.attn_norm.weight"), &[hidden_size as u32])?;
            hidden = match kind {
                BlockKind::Mamba => self.run_mamba_block(i, &norm_w, &hidden)?,
                BlockKind::Attention => self.run_attention_block(i, &norm_w, &hidden, pos)?,
                BlockKind::Moe => self.run_moe_block(i, &norm_w, &hidden)?,
            };
        }

        self.state.pos = pos + 1;
        Ok(hidden)
    }

    fn run_mamba_block(
        &mut self,
        layer: usize,
        norm_w: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor, EngError> {
        let s = self.weights.spec();
        let conv_dim = s.conv_dim() as u32;
        let in_dim = s.ssm_in_dim() as u32;
        let inner = s.ssm_inner_size as u32;
        let width = s.hidden_size as u32;
        let heads = s.ssm_num_heads as u32;
        let kernel = s.ssm_conv_kernel as u32;

        let ssm_norm = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_norm.weight"), &[inner])?;
        let in_proj = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_in.weight"), &[in_dim, width])?;
        let out_proj = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_out.weight"), &[width, inner])?;
        let conv_w = self.weights.read_f32_tensor(
            &format!("blk.{layer}.ssm_conv1d.weight"),
            &[conv_dim, 1, kernel],
        )?;
        let conv_b = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_conv1d.bias"), &[conv_dim])?;
        let dt_bias = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_dt.bias"), &[heads])?;
        let a_log = self
            .weights
            .read_ssm_a_as_log(&format!("blk.{layer}.ssm_a"), heads)?;
        let d = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.ssm_d"), &[heads])?;

        let cfg = MambaConfig {
            num_heads: heads,
            head_dim: s.ssm_head_dim() as u32,
            state_size: s.ssm_state_size as u32,
            n_groups: s.ssm_group_count as u32,
            conv_kernel: kernel,
            eps: s.rms_eps,
            time_step_min: s.time_step_min,
        };

        let BlockState::Mamba { conv, ssm } = &mut self.state.blocks[layer] else {
            return Err(err(format!(
                "block {layer} state kind mismatch (expected Mamba)"
            )));
        };
        let (out, next_conv, next_ssm) = mamba_block_forward_with_projector(
            norm_w,
            &ssm_norm,
            hidden,
            &in_proj,
            &out_proj,
            &conv_w,
            &conv_b,
            &dt_bias,
            &a_log,
            &d,
            conv,
            ssm,
            cfg,
            &mut self.projector,
            None,
            None,
        )?;
        *conv = next_conv;
        *ssm = next_ssm;
        Ok(out)
    }

    fn run_attention_block(
        &mut self,
        layer: usize,
        norm_w: &Tensor,
        hidden: &Tensor,
        pos: usize,
    ) -> Result<Tensor, EngError> {
        let s = self.weights.spec();
        let width = s.hidden_size as u32;
        let q_dim = (s.attention_heads * s.head_dim) as u32;
        let kv_dim = (s.kv_heads * s.head_dim) as u32;

        let q_w = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.attn_q.weight"), &[q_dim, width])?;
        let k_w = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.attn_k.weight"), &[kv_dim, width])?;
        let v_w = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.attn_v.weight"), &[kv_dim, width])?;
        let o_w = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.attn_output.weight"), &[width, q_dim])?;

        let hidden_row = tensor_to_f32(hidden)?;
        let BlockState::Attention { keys, values } = &mut self.state.blocks[layer] else {
            return Err(err(format!(
                "block {layer} state kind mismatch (expected Attention)"
            )));
        };
        let out = attention_block_step_with_projector(
            norm_w,
            &hidden_row,
            &q_w,
            &k_w,
            &v_w,
            &o_w,
            keys,
            values,
            pos,
            s.attention_heads as u32,
            s.kv_heads as u32,
            s.head_dim as u32,
            s.rms_eps,
            &mut self.projector,
            None,
            None,
            None,
            None,
        )?;
        f32_tensor(&[1, width], &out)
    }

    fn run_moe_block(
        &mut self,
        layer: usize,
        norm_w: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor, EngError> {
        let s = self.weights.spec();
        let width = s.hidden_size;
        let experts = s.expert_count;
        let inter = s.moe_intermediate_size;
        let sh_inter = s.shared_expert_intermediate_size;

        let normalized = rms_norm(hidden, norm_w, s.rms_eps)?;
        let router_w = self.weights.read_f32_tensor(
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            &[experts as u32, width as u32],
        )?;
        let bias = self
            .weights
            .read_f32_tensor(&format!("blk.{layer}.exp_probs_b.bias"), &[experts as u32])?;
        let cfg = MoeConfig {
            n_group: s.expert_group_count as u32,
            topk_group: s.expert_group_used_count as u32,
            experts_per_token: s.expert_used_count as u32,
            norm_topk_prob: s.norm_topk_prob,
            routed_scaling_factor: s.routed_scaling_factor,
            eps: s.rms_eps,
        };
        let selected =
            route_with_projector(&normalized, &router_w, &bias, cfg, &mut self.projector)?;

        // Read only the selected routed experts (never dequantizes unselected experts).
        let mut loaded = Vec::with_capacity(selected[0].len());
        for pick in &selected[0] {
            let up = self.weights.read_expert_tensor(
                &format!("blk.{layer}.ffn_up_exps.weight"),
                pick.index as usize,
                inter,
                width,
            )?;
            let down = self.weights.read_expert_tensor(
                &format!("blk.{layer}.ffn_down_exps.weight"),
                pick.index as usize,
                width,
                inter,
            )?;
            loaded.push((pick.index, up, down));
        }
        let expert_refs: Vec<ExpertWeights<'_>> = loaded
            .iter()
            .map(|(index, up, down)| ExpertWeights {
                index: *index,
                weights: MlpWeights { up, down },
            })
            .collect();

        let routed = apply_routed_experts_with_projector(
            &normalized,
            &selected,
            &expert_refs,
            &mut self.projector,
        )?;
        let sh_up = self.weights.read_f32_tensor(
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            &[sh_inter as u32, width as u32],
        )?;
        let sh_down = self.weights.read_f32_tensor(
            &format!("blk.{layer}.ffn_down_shexp.weight"),
            &[width as u32, sh_inter as u32],
        )?;
        let shared = expert_forward_with_projector(
            &normalized,
            MlpWeights {
                up: &sh_up,
                down: &sh_down,
            },
            &mut self.projector,
        )?;

        let h = tensor_to_f32(hidden)?;
        let r = tensor_to_f32(&routed)?;
        let sh = tensor_to_f32(&shared)?;
        let sum: Vec<f32> = h
            .iter()
            .zip(&r)
            .zip(&sh)
            .map(|((&hv, &rv), &sv)| hv + rv + sv)
            .collect();
        f32_tensor(&[1, width as u32], &sum)
    }

    fn head_logits(&mut self, hidden: &Tensor) -> Result<Vec<f32>, EngError> {
        let s = self.weights.spec();
        let out_norm = self
            .weights
            .read_f32_tensor("output_norm.weight", &[s.hidden_size as u32])?;
        let normed = rms_norm(hidden, &out_norm, s.rms_eps)?;
        let normed_vals = tensor_to_f32(&normed)?;
        let lm_head = self.weights.read_f32_tensor(
            "output.weight",
            &[s.vocab_size as u32, s.hidden_size as u32],
        )?;
        project_rows(
            &mut self.projector,
            &lm_head,
            &normed_vals,
            s.hidden_size,
            s.vocab_size,
            FAMILY,
            "output.weight",
            None,
        )
    }
}

impl TokenStepper for Step {
    const OPERATION: &'static str = "nemotron_h_moe";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        let _ = self.advance(token)?;
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let hidden = self.advance(token)?;
        self.head_logits(&hidden)
    }

    fn fed(&self) -> usize {
        self.state.pos
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.state.clear(&self.weights)
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.kept_bytes)
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        Ok(Kept {
            rows: self.state.pos,
            parts: vec![self.state.snapshot_bytes()],
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let [bytes] = kept.parts.as_slice() else {
            return Err(err("kept state must carry exactly one snapshot part"));
        };
        self.state.restore_bytes(bytes)
    }
}

fn zeros_f32(shape: &[u32]) -> Result<Tensor, EngError> {
    let elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| err("tensor shape overflow"))?;
    Tensor::try_from_host(Dtype::F32, shape.to_vec(), vec![0u8; elems * 4])
}

fn f32_tensor(shape: &[u32], vals: &[f32]) -> Result<Tensor, EngError> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::try_from_host(Dtype::F32, shape.to_vec(), bytes)
}

fn tensor_to_f32(t: &Tensor) -> Result<Vec<f32>, EngError> {
    let bytes = t
        .host_bytes()
        .ok_or_else(|| err("tensor is not host-backed"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn err(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("{FAMILY} step: {}", msg.into()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::family::step::snapshot::StateSnapshot;

    fn kv_str(k: &str, v: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend((v.len() as u64).to_le_bytes());
        b.extend(v.as_bytes());
        b
    }

    fn kv_u32(k: &str, v: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
        b
    }

    fn kv_f32(k: &str, v: f32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(6u32.to_le_bytes());
        b.extend(v.to_le_bytes());
        b
    }

    fn kv_bool(k: &str, v: bool) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(7u32.to_le_bytes());
        b.push(u8::from(v));
        b
    }

    fn kv_u32_arr(k: &str, vals: &[u32]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend((vals.len() as u64).to_le_bytes());
        for v in vals {
            b.extend(v.to_le_bytes());
        }
        b
    }

    pub(crate) fn write_tiny_gguf_with_ctx(
        path: &std::path::Path,
        ssm_a_val: f32,
        context_length: u32,
    ) {
        let width = 32usize;
        let vocab = 16usize;
        let attn_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let q_dim = attn_heads * head_dim; // 32
        let kv_dim = kv_heads * head_dim; // 16
        let ssm_heads = 4usize;
        let ssm_head_dim = 4usize;
        let ssm_inner = ssm_heads * ssm_head_dim; // 16
        let ssm_state = 4usize;
        let ssm_groups = 2usize;
        let ssm_kernel = 4usize;
        let conv_dim = ssm_inner + 2 * ssm_groups * ssm_state; // 32
        let ssm_in_dim = ssm_inner + conv_dim + ssm_heads; // 52
        let experts = 4usize;
        let moe_inter = 16usize;
        let sh_inter = 32usize;

        let kvs = [
            kv_str("general.architecture", "nemotron_h_moe"),
            kv_u32("nemotron_h_moe.block_count", 3),
            kv_u32("nemotron_h_moe.context_length", context_length),
            kv_u32("nemotron_h_moe.embedding_length", width as u32),
            kv_u32("nemotron_h_moe.vocab_size", vocab as u32),
            kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5),
            kv_u32("nemotron_h_moe.attention.head_count", attn_heads as u32),
            kv_u32("nemotron_h_moe.attention.key_length", head_dim as u32),
            kv_u32("nemotron_h_moe.attention.value_length", head_dim as u32),
            kv_u32("nemotron_h_moe.ssm.conv_kernel", ssm_kernel as u32),
            kv_u32("nemotron_h_moe.ssm.state_size", ssm_state as u32),
            kv_u32("nemotron_h_moe.ssm.group_count", ssm_groups as u32),
            kv_u32("nemotron_h_moe.ssm.inner_size", ssm_inner as u32),
            kv_u32("nemotron_h_moe.ssm.time_step_rank", ssm_heads as u32),
            kv_u32("nemotron_h_moe.expert_count", experts as u32),
            kv_u32("nemotron_h_moe.expert_used_count", 2),
            kv_u32("nemotron_h_moe.expert_group_count", 1),
            kv_u32("nemotron_h_moe.expert_group_used_count", 1),
            kv_u32(
                "nemotron_h_moe.expert_feed_forward_length",
                moe_inter as u32,
            ),
            kv_u32(
                "nemotron_h_moe.expert_shared_feed_forward_length",
                sh_inter as u32,
            ),
            kv_u32("nemotron_h_moe.expert_shared_count", 1),
            kv_bool("nemotron_h_moe.expert_weights_norm", true),
            kv_f32("nemotron_h_moe.expert_weights_scale", 2.5),
            kv_u32_arr(
                "nemotron_h_moe.feed_forward_length",
                &[0, moe_inter as u32, 0],
            ),
            kv_u32_arr(
                "nemotron_h_moe.attention.head_count_kv",
                &[0, 0, kv_heads as u32],
            ),
        ];

        let mut tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut add = |name: &'static str, dims: Vec<u64>, seed: f32, val_override: Option<f32>| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = val_override.unwrap_or_else(|| (((i as f32 + seed) * 0.137).sin()) * 0.05);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push((name, dims, bytes));
        };

        add(
            "token_embd.weight",
            vec![width as u64, vocab as u64],
            1.0,
            None,
        );
        add("output_norm.weight", vec![width as u64], 0.0, Some(1.0));
        add("output.weight", vec![width as u64, vocab as u64], 2.0, None);

        // Block 0: Mamba
        add("blk.0.attn_norm.weight", vec![width as u64], 0.0, Some(1.0));
        add(
            "blk.0.ssm_in.weight",
            vec![width as u64, ssm_in_dim as u64],
            3.0,
            None,
        );
        add(
            "blk.0.ssm_out.weight",
            vec![ssm_inner as u64, width as u64],
            4.0,
            None,
        );
        add(
            "blk.0.ssm_conv1d.weight",
            vec![ssm_kernel as u64, conv_dim as u64],
            5.0,
            None,
        );
        add(
            "blk.0.ssm_conv1d.bias",
            vec![conv_dim as u64],
            0.0,
            Some(0.01),
        );
        add(
            "blk.0.ssm_a",
            vec![1, ssm_heads as u64],
            0.0,
            Some(ssm_a_val),
        );
        add("blk.0.ssm_d", vec![1, ssm_heads as u64], 0.0, Some(0.5));
        add("blk.0.ssm_dt.bias", vec![ssm_heads as u64], 0.0, Some(0.1));
        add(
            "blk.0.ssm_norm.weight",
            vec![(ssm_inner / ssm_groups) as u64, ssm_groups as u64],
            0.0,
            Some(1.0),
        );

        // Block 1: MoE
        add("blk.1.attn_norm.weight", vec![width as u64], 0.0, Some(1.0));
        add(
            "blk.1.ffn_gate_inp.weight",
            vec![width as u64, experts as u64],
            6.0,
            None,
        );
        add(
            "blk.1.exp_probs_b.bias",
            vec![experts as u64],
            0.0,
            Some(0.0),
        );
        add(
            "blk.1.ffn_up_exps.weight",
            vec![width as u64, moe_inter as u64, experts as u64],
            7.0,
            None,
        );
        add(
            "blk.1.ffn_down_exps.weight",
            vec![moe_inter as u64, width as u64, experts as u64],
            8.0,
            None,
        );
        add(
            "blk.1.ffn_up_shexp.weight",
            vec![width as u64, sh_inter as u64],
            9.0,
            None,
        );
        add(
            "blk.1.ffn_down_shexp.weight",
            vec![sh_inter as u64, width as u64],
            10.0,
            None,
        );

        // Block 2: Attention (NoPE GQA)
        add("blk.2.attn_norm.weight", vec![width as u64], 0.0, Some(1.0));
        add(
            "blk.2.attn_q.weight",
            vec![width as u64, q_dim as u64],
            11.0,
            None,
        );
        add(
            "blk.2.attn_k.weight",
            vec![width as u64, kv_dim as u64],
            12.0,
            None,
        );
        add(
            "blk.2.attn_v.weight",
            vec![width as u64, kv_dim as u64],
            13.0,
            None,
        );
        add(
            "blk.2.attn_output.weight",
            vec![q_dim as u64, width as u64],
            14.0,
            None,
        );

        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend(kv);
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            out.extend((name.len() as u64).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(0u32.to_le_bytes()); // F32
            out.extend(offset.to_le_bytes());
            let padded = (data.len() as u64).div_ceil(32) * 32;
            offset += padded;
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        for (_, _, data) in &tensors {
            out.extend(data);
            let pad = (data.len().div_ceil(32) * 32) - data.len();
            out.resize(out.len() + pad, 0);
        }
        std::fs::write(path, out).unwrap();
    }

    fn write_tiny_gguf(path: &std::path::Path, ssm_a_val: f32) {
        write_tiny_gguf_with_ctx(path, ssm_a_val, 32);
    }

    #[test]
    fn hybrid_forward_and_atomic_snapshot_roundtrip_match_exactly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        write_tiny_gguf(&path, -0.5);

        let weights = Weights::open(&path).unwrap();
        let mut step = Step::open(weights, 16).unwrap();

        // Advance two tokens across Mamba -> MoE -> NoPE Attention.
        step.feed(1).unwrap();
        step.feed(3).unwrap();
        assert_eq!(step.fed(), 2);

        // Export hybrid snapshot (Mamba conv/SSM + NoPE KV at position 2).
        let snap: StateSnapshot = step.export_state_snapshot().unwrap();
        assert_eq!(snap.fed(), 2);

        // Reference next-token logits straight from live state.
        let expected_logits = step.logits(5).unwrap();
        assert_eq!(expected_logits.len(), 16);
        assert!(expected_logits.iter().all(|v| v.is_finite()));

        // Reset, verify position is 0, restore snapshot, and confirm exact parity.
        step.reset().unwrap();
        assert_eq!(step.fed(), 0);
        step.import_state_snapshot(&snap).unwrap();
        assert_eq!(step.fed(), 2);

        let restored_logits = step.logits(5).unwrap();
        assert_eq!(restored_logits, expected_logits);
    }

    #[test]
    fn rejects_non_negative_ssm_a() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad_ssm_a.gguf");
        write_tiny_gguf(&path, 0.25);

        let weights = Weights::open(&path).unwrap();
        let err = weights.read_ssm_a_as_log("blk.0.ssm_a", 4).unwrap_err();
        assert!(format!("{err:?}").contains("strictly negative"), "{err:?}");
    }

    #[test]
    fn resource_ledger_tracks_state_expert_staging_and_workspace() {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.gguf");
        write_tiny_gguf(&path, -0.5);

        let weights = Weights::open(&path).unwrap();
        let step = Step::open(weights, 16).unwrap();
        let ledger = step.resource_ledger_arc();
        let snap = ledger.snapshot();
        let dom = ledger.canonical_host_domain().index();

        assert!(snap.categories[dom][ResourceCategory::RecurrentState.index()].backed_bytes > 0);
        assert!(snap.categories[dom][ResourceCategory::StagingBuffers.index()].backed_bytes > 0);
        assert!(
            snap.categories[dom][ResourceCategory::ExecutionWorkspace.index()].backed_bytes > 0
        );
    }

    #[test]
    fn resource_ledger_opens_cleanly_on_unified_topology() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unified_ledger.gguf");
        write_tiny_gguf(&path, -0.5);

        let ledger = std::sync::Arc::new(ResourceLedger::unified(256 << 20, Some(128 << 20)));
        let weights = Weights::open(&path).unwrap();
        let step = Step::open_with_ledger(weights, 16, std::sync::Arc::clone(&ledger)).unwrap();
        let snap = step.resource_ledger_arc().snapshot();
        let uma = PhysicalMemoryDomain::UnifiedMemory.index();
        let host = PhysicalMemoryDomain::HostRam.index();

        assert!(snap.categories[uma][ResourceCategory::RecurrentState.index()].backed_bytes > 0);
        assert!(snap.categories[uma][ResourceCategory::StagingBuffers.index()].backed_bytes > 0);
        assert!(
            snap.categories[uma][ResourceCategory::ExecutionWorkspace.index()].backed_bytes > 0
        );
        assert_eq!(snap.domain(PhysicalMemoryDomain::HostRam).backed_bytes, 0);
        assert_eq!(
            snap.categories[host][ResourceCategory::RecurrentState.index()].backed_bytes,
            0
        );

        let tight = std::sync::Arc::new(ResourceLedger::unified(1, Some(1)));
        let weights_tight = Weights::open(&path).unwrap();
        assert!(matches!(
            Step::open_with_ledger(weights_tight, 16, tight),
            Err(EngError::MemoryPlan(_))
        ));
    }
}
