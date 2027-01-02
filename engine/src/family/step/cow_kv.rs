//! Shared GPU Copy-on-Write (`CoW`) KV8 physical block-pool adapter for `family::step` (`LoopStep`).
//!
//! Extends [`crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool`] beyond Gemma-4 Bolt
//! onto `LoopStep` global attention layers (starting with Qwen3.6 `10` global layers:
//! `n_head=16, n_kv_head=2, G=8, D=256, Int8G32`, SenseNova `G=4, D=256`, plus
//! `G in {4,8,16}, D=128`, and `G=4, D=512`),
//! preserving:
//! - Independent opt-in selection (`FIFI_HONEYCOMB_GPU_COW=1`) separated from P1 compute
//!   coalescing (`FIFI_HONEYCOMB_COALESCE`) and session parking (`FIFI_HONEYCOMB_SESSION_PARK`).
//! - Exact Walsh-Hadamard KV invariance (`KvTransformMeta::FWHT_Q8_D256`) alongside untransformed
//!   `Int8G32` KV (`KvTransformMeta::NONE`).
//! - Fixed-address per-sequence block tables and 24-byte `Kv8BtRow` descriptors so captured
//!   single-token decode CUDA Graphs remain valid across block allocations, attaches, and forks.
//! - Explicit separation between logical sequence commitments and physical GPU block allocation,
//!   with pre-mutation CoW reservation and transient peak accounting.

use crate::family::kv_format::{
    DEFAULT_PLANE_ALIGN, KvBlockReprDesc, KvFormat, KvPlanePair, KvRowShape, KvTransformMeta,
};

/// Fixed tokens per physical KV8 block (`128`, matching `SessionParkStore::BLOCK_TOKENS`).
pub(crate) const COW_KV_BLOCK_TOKENS: usize = 128;

/// Capability-scoped switch for two-stage shared-prefix cascade decode attention on GPU CoW pools.
/// `FIFI_HONEYCOMB_CASCADE_ATTN` is automatic on discrete `sm_86`/`sm_89` for long shared prefixes.
/// `=1` opts in from 128 shared tokens, and `=0` rolls back cleanly.
pub(crate) const CASCADE_ATTN_VAR: &str = "FIFI_HONEYCOMB_CASCADE_ATTN";

/// Minimum shared prefix tokens for automatic cascade dispatch at `B >= 4` on discrete `sm_86`/`sm_89`
/// (dual-GPU RTX 3090 + RTX 4050 crossover receipt: 100% wins `1.10x–2.23x`, `0.00e+00` diff).
pub(crate) const CASCADE_AUTO_MIN_PREFIX_B4: usize = 32_768;

/// Minimum shared prefix tokens for automatic cascade dispatch at `B >= 2` on discrete `sm_86`/`sm_89`
/// (dual-GPU RTX 3090 + RTX 4050 crossover receipt: 100% wins `1.05x–1.72x`, `0.00e+00` diff).
pub(crate) const CASCADE_AUTO_MIN_PREFIX_B2: usize = 65_536;

/// Resolved dispatch policy for two-stage shared-prefix cascade decode attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CascadeAttnPolicy {
    /// Disabled (explicit `=0`/`false`/`off` rollback, or unset/`auto` on an unqualified GPU).
    Disabled,
    /// Explicit operator opt-in (`=1`/`true`/`on`): dispatches from `n >= 2` and `>= 128` shared tokens.
    ExplicitOptIn,
    /// Capability-scoped automatic mode on qualified discrete `sm_86`/`sm_89`: dispatches only
    /// above the measured no-regression crossover (`(n >= 4 && P >= 32K) || (n >= 2 && P >= 64K)`).
    QualifiedAuto,
}

impl CascadeAttnPolicy {
    #[cfg(feature = "native-cuda")]
    pub(crate) fn is_active(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub(crate) fn should_dispatch(self, n: usize, shared_prefix_tokens: usize) -> bool {
        self.should_dispatch_for(n, shared_prefix_tokens, COW_KV_BLOCK_TOKENS)
    }

    pub(crate) fn should_dispatch_for(
        self,
        n: usize,
        shared_prefix_tokens: usize,
        block_tokens: usize,
    ) -> bool {
        match self {
            Self::Disabled => false,
            Self::ExplicitOptIn => {
                block_tokens > 0 && n >= 2 && shared_prefix_tokens >= block_tokens
            }
            Self::QualifiedAuto => {
                (n >= 4 && shared_prefix_tokens >= CASCADE_AUTO_MIN_PREFIX_B4)
                    || (n >= 2 && shared_prefix_tokens >= CASCADE_AUTO_MIN_PREFIX_B2)
            }
        }
    }
}

/// Returns `true` for `(cc, integrated)` inside the qualified discrete `sm_86`/`sm_89`
/// cascade scope.
pub(crate) fn is_cascade_qualified_device(cc: (u32, u32), integrated: bool) -> bool {
    !integrated && crate::family::session_park::is_honeycomb_gpu_cow_qualified_cc(cc)
}

/// Returns `true` for `(cc, integrated, [hq, hkv, hd])` inside the served-qualified discrete
/// `sm_86` `(D=256, G=8)` automatic FA2 Tensor-Core cascade scope. `sm_89` and `D=128` remain
/// opt-in via `FIFI_HONEYCOMB_CASCADE_TC=1` pending served A/B qualification.
pub(crate) fn is_cascade_tc_qualified_device(
    cc: (u32, u32),
    integrated: bool,
    [hq, hkv, hd]: [usize; 3],
) -> bool {
    !integrated && cc == (8, 6) && hkv > 0 && hd == 256 && hq == 8 * hkv
}

/// Tri-state switch selecting the FA2 Tensor-Core shared-prefix cascade backend
/// (`FIFI_HONEYCOMB_CASCADE_TC`). Automatic on qualified discrete `sm_86` for `(D=256, G=8)`
/// `HeadMajor` slabs on active cascade attention. `=0` rolls back cleanly to scalar
/// `kv8_bt_cascade_decode_multi`. `=1` opts in on other supported `(D=256, G=8)`
/// or `(D=128, G in {4, 8, 16})` paths.
pub(crate) const CASCADE_TC_VAR: &str = "FIFI_HONEYCOMB_CASCADE_TC";

/// Default `min_keys` granularity passed to the FA2 Tensor-Core cascade prefix producer.
#[cfg(feature = "native-cuda")]
const CASCADE_TC_PREFIX_MIN_KEYS: usize = 32;

/// Returns `true` for `(hq, hkv, hd)` supported by the paged Q8 FA2 Tensor-Core cascade prefix
/// producer (`(D=256, G=8)` or `(D=128, G in {4, 8, 16})`).
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn is_cascade_tc_geom([hq, hkv, hd]: [usize; 3]) -> bool {
    hkv > 0
        && ((hd == 256 && hq == 8 * hkv)
            || (hd == 128 && (hq == 4 * hkv || hq == 8 * hkv || hq == 16 * hkv)))
}

/// Computes the `WindowGraphKey` cascade slot. Returns `None` for an experimental FA2 Tensor-Core
/// cascade path that would bake a per-sequence `block_table` pointer into a graph.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn window_graph_cascade_key_for(
    policy: CascadeAttnPolicy,
    tc_active: bool,
    m: usize,
    shared_prefix: usize,
) -> Option<usize> {
    if shared_prefix > 0 && policy.should_dispatch(m, shared_prefix) {
        if tc_active { None } else { Some(shared_prefix) }
    } else {
        Some(0)
    }
}

/// Resolves `FIFI_HONEYCOMB_CASCADE_TC` via shared tri-state `env_switch`
/// (`env_override.unwrap_or(qualified_default)`, preserving `=0` rollback everywhere).
pub(crate) fn cascade_tc_enabled_from_raw(
    raw: Option<&str>,
    qualified_default: bool,
) -> Result<(bool, &'static str), crate::EngError> {
    let parsed = crate::env_switch::parse_auto_or_bool(CASCADE_TC_VAR, raw)
        .map_err(crate::EngError::BadRequest)?;
    let source = if parsed.is_some() { "env" } else { "auto" };
    Ok((parsed.unwrap_or(qualified_default), source))
}

/// Computes the single-wave prefix split count for FA2 Tensor-Core cascade decode,
/// bounded below `row_splits` so the suffix stage always receives at least one split.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn cascade_tc_prefix_splits(row_splits: usize, sm_count: usize, hkv: usize) -> usize {
    let cap = (sm_count / hkv.max(1)).max(1);
    (row_splits / 2)
        .min(cap)
        .clamp(1, row_splits.saturating_sub(1).max(1))
}

/// Computes the `prefix_part` scratch size (bytes) matching `kv8_bt_cascade_suffix_combine`.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn cascade_tc_prefix_part_bytes(
    n: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    n_prefix_splits: usize,
) -> Option<usize> {
    let g = hq.checked_div(hkv.max(1))?;
    n.div_ceil(8)
        .checked_mul(8)?
        .checked_mul(hkv)?
        .checked_mul(n_prefix_splits)?
        .checked_mul(g)?
        .checked_mul(2 + hd)?
        .checked_mul(4)
}

/// Resolves `FIFI_HONEYCOMB_CASCADE_ATTN` via shared tri-state `env_switch`
/// (`env_override.unwrap_or(qualified_default)`).
pub(crate) fn cascade_attn_policy_from_raw(
    raw: Option<&str>,
    qualified_device: bool,
) -> Result<CascadeAttnPolicy, crate::EngError> {
    match crate::env_switch::parse_auto_or_bool(CASCADE_ATTN_VAR, raw)
        .map_err(crate::EngError::BadRequest)?
    {
        Some(true) => Ok(CascadeAttnPolicy::ExplicitOptIn),
        Some(false) => Ok(CascadeAttnPolicy::Disabled),
        None if qualified_device => Ok(CascadeAttnPolicy::QualifiedAuto),
        None => Ok(CascadeAttnPolicy::Disabled),
    }
}

/// Opt-in switch for active-host snapshot KV waves staged through
/// [`crate::kernels::cuda::resident::gpu_kv_pool::ActiveHostKvStagePool`]
/// (`FIFI_ACTIVE_HOST_KV_STAGE=1`, default-off until qualified and measured).
pub(crate) const ACTIVE_HOST_KV_STAGE_VAR: &str = "FIFI_ACTIVE_HOST_KV_STAGE";

/// Physical blocks reserved per double-buffer slot by the active-host snapshot stager
/// (`8 * 128 = 1024` tokens per staged wave, reserving `16` blocks total in the shared pool).
#[cfg(any(feature = "native-cuda", test))]
pub(crate) const ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS: usize = 8;

/// Parses `FIFI_ACTIVE_HOST_KV_STAGE` via the shared tri-state switch parser (default-off).
pub(crate) fn active_host_kv_stage_wanted_from_raw(
    raw: Option<&str>,
) -> Result<bool, crate::EngError> {
    Ok(
        crate::env_switch::parse_auto_or_bool(ACTIVE_HOST_KV_STAGE_VAR, raw)
            .map_err(crate::EngError::BadRequest)?
            .unwrap_or(false),
    )
}

#[cfg(feature = "native-cuda")]
fn active_host_kv_stage_wanted_from_env() -> Result<bool, crate::EngError> {
    let raw = crate::env_switch::read_env_opt(
        ACTIVE_HOST_KV_STAGE_VAR,
        std::env::var(ACTIVE_HOST_KV_STAGE_VAR),
    )
    .map_err(crate::EngError::BadRequest)?;
    active_host_kv_stage_wanted_from_raw(raw.as_deref())
}

/// Byte length of one layer slice in the canonical host [`StateSnapshot`] layout for `fed`
/// positions (`[k_codes, k_scales, v_codes, v_scales]`, each `[kv_head][0..fed][unit]`).
pub(crate) fn staged_layer_snapshot_bytes(
    fed: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<usize, crate::EngError> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        return Err(crate::EngError::BadRequest(format!(
            "active_host_kv_stage: invalid head_dim {head_dim}"
        )));
    }
    let scale_unit = (head_dim / 32) * 2;
    fed.checked_mul(n_kv_head)
        .and_then(|v| v.checked_mul(2 * (head_dim + scale_unit)))
        .ok_or_else(|| {
            crate::EngError::BadRequest(
                "active_host_kv_stage: layer snapshot byte length overflows".into(),
            )
        })
}

/// Repacks block `block_idx` of one canonical host layer snapshot into the per-block payload
/// layout expected by `ActiveHostKvStagePool::stage_wave_async`:
/// `[plane][kv_head][128 tokens][unit]` with unused tail tokens zero-padded.
#[cfg(test)]
pub(crate) fn pack_staged_layer_block_payload(
    layer_snapshot: &[u8],
    fed: usize,
    block_idx: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Vec<u8>, crate::EngError> {
    pack_staged_layer_block_payload_for(
        layer_snapshot,
        fed,
        block_idx,
        n_kv_head,
        head_dim,
        COW_KV_BLOCK_TOKENS,
    )
}

/// Repacks block `block_idx` of one canonical host layer snapshot for `block_tokens` tokens per
/// block (`[plane][kv_head][block_tokens][unit]`, tail zero-padded).
pub(crate) fn pack_staged_layer_block_payload_for(
    layer_snapshot: &[u8],
    fed: usize,
    block_idx: usize,
    n_kv_head: usize,
    head_dim: usize,
    block_tokens: usize,
) -> Result<Vec<u8>, crate::EngError> {
    if block_tokens == 0 {
        return Err(crate::EngError::BadRequest(
            "active_host_kv_stage: block_tokens must be >= 1".into(),
        ));
    }
    let layer_bytes = staged_layer_snapshot_bytes(fed, n_kv_head, head_dim)?;
    if layer_snapshot.len() != layer_bytes {
        return Err(crate::EngError::BadRequest(format!(
            "active_host_kv_stage: layer slice {} B != expected {layer_bytes} B",
            layer_snapshot.len()
        )));
    }
    let block_start = block_idx.checked_mul(block_tokens).ok_or_else(|| {
        crate::EngError::BadRequest("active_host_kv_stage: block offset overflows".into())
    })?;
    if block_start >= fed {
        return Err(crate::EngError::BadRequest(format!(
            "active_host_kv_stage: block {block_idx} starts at {block_start} >= fed {fed}"
        )));
    }
    let valid_tokens = (fed - block_start).min(block_tokens);
    let scale_unit = (head_dim / 32) * 2;
    let units = [head_dim, scale_unit, head_dim, scale_unit];
    let block_bytes = units
        .iter()
        .try_fold(0usize, |acc, &unit| {
            n_kv_head
                .checked_mul(block_tokens)
                .and_then(|v| v.checked_mul(unit))
                .and_then(|v| acc.checked_add(v))
        })
        .ok_or_else(|| {
            crate::EngError::BadRequest("active_host_kv_stage: block payload overflows".into())
        })?;
    let mut payload = crate::alloc_zeroed_bytes("active_host_kv_stage block", block_bytes)?;
    let mut plane_base = 0usize;
    let mut out_off = 0usize;
    for &unit in &units {
        let full_slice = block_tokens * unit;
        let valid_slice = valid_tokens * unit;
        for kv_head in 0..n_kv_head {
            let head_base = plane_base
                .checked_add(kv_head * fed * unit)
                .ok_or_else(|| {
                    crate::EngError::BadRequest(
                        "active_host_kv_stage: snapshot offset overflows".into(),
                    )
                })?;
            let src = head_base.checked_add(block_start * unit).ok_or_else(|| {
                crate::EngError::BadRequest(
                    "active_host_kv_stage: snapshot block offset overflows".into(),
                )
            })?;
            let src_end = src + valid_slice;
            if src_end > layer_snapshot.len() {
                return Err(crate::EngError::BadRequest(format!(
                    "active_host_kv_stage: snapshot slice {src}..{src_end} outside {} B",
                    layer_snapshot.len()
                )));
            }
            payload[out_off..out_off + valid_slice].copy_from_slice(&layer_snapshot[src..src_end]);
            out_off += full_slice;
        }
        plane_base += n_kv_head * fed * unit;
    }
    Ok(payload)
}

/// Computes the exact number of common leading non-null physical blocks shared by all
/// `tables.len() >= 2` sequences strictly below each sequence's current append position `pos`
/// (so every sequence has `kv_len = pos + 1 > shared_blocks * block_tokens`).
#[cfg(test)]
pub(crate) fn common_shared_prefix_blocks_from_tables(tables: &[(&[u32], usize)]) -> usize {
    common_shared_prefix_blocks_from_tables_for(tables, COW_KV_BLOCK_TOKENS)
}

/// Like [`common_shared_prefix_blocks_from_tables`], parameterized by `block_tokens`.
pub(crate) fn common_shared_prefix_blocks_from_tables_for(
    tables: &[(&[u32], usize)],
    block_tokens: usize,
) -> usize {
    if tables.len() < 2 || block_tokens == 0 {
        return 0;
    }
    let min_full = tables
        .iter()
        .map(|(bt, pos)| (*pos / block_tokens).min(bt.len()))
        .min()
        .unwrap_or(0);
    let mut shared = 0usize;
    for b in 0..min_full {
        let p0 = tables[0].0[b];
        if p0 == 0 || !tables[1..].iter().all(|(bt, _)| bt[b] == p0) {
            break;
        }
        shared += 1;
    }
    shared
}

/// Structural attention geometry checked before arming `StepCowPool` on a `LoopStep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CowKvGeometry {
    pub(crate) attend_slots: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) q8_kv: bool,
    pub(crate) kv_transform: KvTransformMeta,
}

impl CowKvGeometry {
    /// Returns `true` for geometries mapped directly to `kv8_block_table.cu`.
    /// Supports `G in {4, 8, 16}` at `D = 128`, `G in {4, 8}` at `D = 256`, and `G = 4` at `D = 512`.
    /// Requires `Int8G32`, `heads_kv in 1..=64`, and transform `NONE` (`FWHT_Q8_D256` at `D = 256`).
    /// Locked to `kv8_bt_supports_attn_geom` by contract test.
    pub(crate) fn is_supported(&self) -> bool {
        let tx_ok = match self.kv_transform {
            KvTransformMeta::NONE => true,
            KvTransformMeta::FWHT_Q8_D256 => self.head_dim == 256,
            _ => false,
        };
        if self.heads_kv == 0 || self.heads_kv > 64 {
            return false;
        }
        let geom_ok = (self.head_dim == 128
            && (self.heads_q == 4 * self.heads_kv
                || self.heads_q == 8 * self.heads_kv
                || self.heads_q == 16 * self.heads_kv))
            || (self.head_dim == 256
                && (self.heads_q == 4 * self.heads_kv || self.heads_q == 8 * self.heads_kv))
            || (self.head_dim == 512 && self.heads_q == 4 * self.heads_kv);
        self.q8_kv && self.attend_slots > 0 && geom_ok && tx_ok
    }

    /// Authoritative [`KvBlockReprDesc`] derived from [`KvFormat`] and this pool's geometry
    /// (Group C physical backing contract — replaces fixed Int8G32 stride math).
    #[allow(
        dead_code,
        reason = "Group C physical backing descriptor projection for StepCowPool"
    )]
    pub(crate) fn block_repr_desc(&self) -> Result<KvBlockReprDesc, crate::EngError> {
        self.block_repr_desc_for(COW_KV_BLOCK_TOKENS)
    }

    /// Authoritative [`KvBlockReprDesc`] parameterized by `block_tokens`.
    pub(crate) fn block_repr_desc_for(
        &self,
        block_tokens: usize,
    ) -> Result<KvBlockReprDesc, crate::EngError> {
        let fmt = if self.q8_kv {
            KvFormat::INT8_G32
        } else {
            KvFormat::F16
        };
        KvBlockReprDesc::derive(
            KvPlanePair::uniform(fmt, self.kv_transform),
            KvRowShape {
                heads_kv: self.heads_kv as u64,
                head_dim: self.head_dim as u64,
            },
            self.attend_slots,
            block_tokens,
            DEFAULT_PLANE_ALIGN,
        )
    }

    /// Physical VRAM bytes of one `block_tokens`-wide block across all attention visits.
    pub(crate) fn bytes_per_block_for(&self, block_tokens: usize) -> usize {
        self.block_repr_desc_for(block_tokens)
            .and_then(|d| d.numerical_bytes_per_block())
            .unwrap_or(0)
    }

    /// Physical VRAM bytes of one 128-token block across all attention visits, derived from the
    /// authoritative shared [`KvBlockReprDesc`] / [`KvFormat`] contract.
    #[cfg(test)]
    pub(crate) fn bytes_per_block(&self) -> usize {
        self.bytes_per_block_for(COW_KV_BLOCK_TOKENS)
    }
}

/// Separate logical-commitment and physical-allocation accounting receipt for a shared GPU CoW
/// KV8 block pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CowBlockAccounting {
    /// Total physical slab blocks (including reserved `NULL_BLOCK = 0`).
    pub(crate) total_blocks: usize,
    /// Usable physical blocks (`total_blocks - 1`).
    pub(crate) usable_blocks: usize,
    /// Sum of logical blocks across active sequences (shared prefixes counted once per sequence).
    pub(crate) logical_committed_blocks: usize,
    /// Unique physical blocks currently pinned by active sequences or prefix cache.
    pub(crate) physical_in_use_blocks: usize,
    /// Private blocks reserved for live sequences' unshared suffix growth.
    pub(crate) reserved_private_blocks: usize,
    /// Transient blocks required during CoW partial-tail copy (`1` block per concurrent CoW copy).
    pub(crate) cow_transient_peak_blocks: usize,
    /// Physical VRAM bytes per 128-token block across all attention visits.
    pub(crate) bytes_per_block: usize,
}

impl CowBlockAccounting {
    /// Logical blocks avoided in physical VRAM via CoW prefix sharing.
    pub(crate) fn deduplicated_blocks(&self) -> usize {
        self.logical_committed_blocks
            .saturating_sub(self.physical_in_use_blocks)
    }

    /// Physical VRAM bytes saved relative to allocating private KV blocks per logical sequence.
    pub(crate) fn physical_vram_saved_bytes(&self) -> u64 {
        (self.deduplicated_blocks() as u64).saturating_mul(self.bytes_per_block as u64)
    }

    /// Returns `true` iff `extra_private_blocks` plus the CoW transient peak fits inside
    /// `usable_blocks` without over-committing the shared slab.
    pub(crate) fn can_admit_cow_mutation(&self, extra_private_blocks: usize) -> bool {
        self.physical_in_use_blocks
            .saturating_add(extra_private_blocks)
            .saturating_add(self.cow_transient_peak_blocks)
            <= self.usable_blocks
    }
}

/// Sizes the shared `GpuKvBlockPool` (`total_blocks`, including reserved block `0`) from
/// post-weight free VRAM. Reserves `keep_free` and `sessions * delta_per_session` for per-session
/// recurrent state. Caps at `sessions * max_blocks_per_seq + 1` to stay within the logical ceiling.
#[cfg(test)]
pub(crate) fn plan_cow_pool_blocks(
    free_bytes: u64,
    keep_free: u64,
    delta_per_session: u64,
    sessions: usize,
    ceiling_cells: usize,
    bytes_per_block: usize,
) -> usize {
    plan_cow_pool_blocks_with_reserved(
        free_bytes,
        keep_free,
        delta_per_session,
        sessions,
        ceiling_cells,
        bytes_per_block,
        0,
    )
}

/// Like [`plan_cow_pool_blocks`], but adds `reserved_blocks` beyond the sequence ceiling's logical
/// cap (for example, fixed active-host staging slots). A bounded reservation thus never steals
/// capacity from the model's configured context.
#[cfg(test)]
pub(crate) fn plan_cow_pool_blocks_with_reserved(
    free_bytes: u64,
    keep_free: u64,
    delta_per_session: u64,
    sessions: usize,
    ceiling_cells: usize,
    bytes_per_block: usize,
    reserved_blocks: usize,
) -> usize {
    plan_cow_pool_blocks_with_reserved_for(
        free_bytes,
        keep_free,
        delta_per_session,
        sessions,
        ceiling_cells,
        bytes_per_block,
        reserved_blocks,
        COW_KV_BLOCK_TOKENS,
    )
}

/// Like [`plan_cow_pool_blocks_with_reserved`], parameterized by `block_tokens`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cow_pool_blocks_with_reserved_for(
    free_bytes: u64,
    keep_free: u64,
    delta_per_session: u64,
    sessions: usize,
    ceiling_cells: usize,
    bytes_per_block: usize,
    reserved_blocks: usize,
    block_tokens: usize,
) -> usize {
    if ceiling_cells == 0 || block_tokens == 0 {
        return 0;
    }
    let sessions = sessions.max(1);
    let max_blocks_per_seq = ceiling_cells.div_ceil(block_tokens).max(1);
    let logical_cap_blocks = sessions
        .saturating_mul(max_blocks_per_seq)
        .saturating_add(1)
        .saturating_add(reserved_blocks);
    let delta_reserve = delta_per_session.saturating_mul(sessions as u64);
    let avail = free_bytes.saturating_sub(keep_free.saturating_add(delta_reserve));
    let Some(quot) = avail.checked_div(bytes_per_block as u64) else {
        return 0;
    };
    let affordable = usize::try_from(quot).unwrap_or(usize::MAX);
    let total = affordable.min(logical_cap_blocks);
    let min_blocks = 2usize.saturating_add(reserved_blocks);
    if total < min_blocks { 0 } else { total }
}

/// Returns `true` for a conventional non-VMM GPU CoW pool that has no dormant executor
/// and already owns all physical global KV blocks. Bypass per-session linear `progressive_kv`
/// in that case.
pub(crate) fn cow_bypasses_progressive_kv(conventional_cow: bool, has_dormant: bool) -> bool {
    conventional_cow && !has_dormant
}

#[cfg(feature = "native-cuda")]
mod cuda {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        ACTIVE_HOST_KV_STAGE_VAR, ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS, CASCADE_ATTN_VAR,
        CASCADE_AUTO_MIN_PREFIX_B2, CASCADE_AUTO_MIN_PREFIX_B4, CASCADE_TC_PREFIX_MIN_KEYS,
        CASCADE_TC_VAR, COW_KV_BLOCK_TOKENS, CascadeAttnPolicy, CowBlockAccounting, CowKvGeometry,
        active_host_kv_stage_wanted_from_env, cascade_attn_policy_from_raw,
        cascade_tc_enabled_from_raw, cascade_tc_prefix_part_bytes, cascade_tc_prefix_splits,
        common_shared_prefix_blocks_from_tables_for, is_cascade_qualified_device,
        is_cascade_tc_geom, is_cascade_tc_qualified_device, pack_staged_layer_block_payload_for,
        plan_cow_pool_blocks_with_reserved_for, staged_layer_snapshot_bytes,
        window_graph_cascade_key_for,
    };
    use crate::EngError;
    use crate::family::decode_step::draw::route;
    use crate::family::decode_step::hadamard;
    use crate::family::decode_step::window::WindowScratch;
    use crate::family::kv_format::{KvFormat, KvTransformMeta};
    use crate::family::mem::resource_ledger::{
        PooledKvVmmTelemetryInput, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::family::sampler::Sampler;
    use crate::family::session_park::{
        AnchorKind, GPU_COW_VAR, PingPongStaging, SessionParkStore, gpu_cow_plan_decision,
        gpu_cow_wanted_with_default,
    };
    use crate::family::step::attend;
    use crate::family::step::chunk_identity::{
        GpuCowLayoutTerms, ScopedCausalNamespace, gpu_cow_scoped_namespace,
    };
    use crate::family::step::dormant_exec::{
        DormantExecConfig, DormantGpuBackingMode, DormantMode, DormantPhysicalPlan,
        DormantSessionGuard, StepDormantExecutor, StepPlanSpec,
        open_step_state_and_dormant_with_plan,
    };
    use crate::family::step::layout::StepStateLayout;
    use crate::family::step::progressive_kv::DEFAULT_INITIAL_PHYSICAL_TOKENS;
    use crate::family::step::rows::{Cuda, StepIo};
    use crate::family::step::scratch::{OnDevice, Zeroed};
    use crate::family::step::snapshot::StateSnapshot;
    use crate::family::step::state::{
        AsyncStageOwner, SnapshotSpanSink, SnapshotStage, State, try_alloc_zeroed,
    };
    use crate::kernels::cuda::prefill::attn_prefill::{
        AttnBlockTable, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_PART_CAP, CPF_ATTN_Q_TILE,
        CpfAttnGeometry, CpfAttnSpan, CpfAttnSplit, cpf_attn_launch_plan, cpf_attn_part_bytes,
        kv8_slab_views,
    };
    use crate::kernels::cuda::prefill::attn_prep_chunk::{
        AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode,
    };
    use crate::kernels::cuda::resident::add_rmsnorm_q8::AddNormQ8Call;
    use crate::kernels::cuda::resident::attn_decode::AttnSplit;
    use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
    use crate::kernels::cuda::resident::attn_prep::{
        AttnPrepRowsCall, AttnPrepShape, RopeParams, SlotMode,
    };
    use crate::kernels::cuda::resident::gpu_kv_pool::{
        ActiveHostKvStagePool, GpuKvBlockPool, GpuKvPoolStats, GpuKvSequenceHandle,
        GpuKvShrinkReport, GpuKvSlabBackingMode, GpuKvVmmConfig,
    };
    use crate::kernels::cuda::resident::kv8_append::Kv8CodeScale;
    use crate::kernels::cuda::resident::kv8_block_table::{
        KV8_BT_BLOCK_TOKENS, KV8_BT_ROW_BYTES, Kv8BtAppendMultiCall, Kv8BtChunkCall,
        Kv8BtCopyBlockCall, Kv8BtDecodeMultiCall, Kv8BtPrefillCall, Kv8BtRow, Kv8BtRows, Kv8BtSlab,
        Kv8BtSlabLayout, kv8_bt_valid_block_tokens,
    };
    use crate::kernels::cuda::resident::multi_row::{KvRow, KvRows, StateRows};
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
    use crate::kernels::cuda::resident::shortlist;
    use crate::kernels::cuda::resident::step_params::{
        OFFSET_STATUS, STEP_PARAMS_BYTES, StepParams,
    };
    use crate::kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream, L2AccessProperty, L2PersistGuard,
        NativeWeight,
    };
    use crate::kernels::vmm_core::{VmmBackingLease, VmmSwitchConfig};
    use crate::tokenizer::TokenizerIdentity;
    use crate::weights::GgufHeader;

    const _: () = assert!(COW_KV_BLOCK_TOKENS == KV8_BT_BLOCK_TOKENS);
    const ACTIVE_HOST_STAGE_PINNED_SLOT_BYTES: usize = 2 * 1024 * 1024;

    /// Acquires the optional persisting-L2 carveout for a pool and logs its geometry once.
    fn open_l2_persist_guard(
        ctx: &CudaContext,
        family: &'static str,
        k_code_bytes: usize,
    ) -> Result<Option<L2PersistGuard>, EngError> {
        let guard = ctx.acquire_l2_persist_carveout(k_code_bytes)?;
        if let Some(ref g) = guard {
            let (caps, plan) = (g.caps(), g.plan());
            eprintln!(
                "{family} cuda: step cow persisting_l2 = on (l2={:.2} MiB, max_persist={:.2} MiB, carve={:.2} MiB, init_window={:.2} MiB, hit_ratio={:.3})",
                caps.l2_bytes as f64 / (1024.0 * 1024.0),
                caps.max_persist_bytes as f64 / (1024.0 * 1024.0),
                plan.carve_bytes as f64 / (1024.0 * 1024.0),
                plan.window_bytes as f64 / (1024.0 * 1024.0),
                plan.hit_ratio,
            );
        }
        Ok(guard)
    }

    struct StepCowCascadeConfig {
        policy: CascadeAttnPolicy,
        tc_enabled: bool,
        tc_supported: bool,
        tc_sm_count: usize,
    }

    pub(super) fn validate_cow_dormant_reserve(
        family: &'static str,
        geom: CowKvGeometry,
        logical_cells: usize,
        dormant_cfg: Option<&DormantExecConfig>,
        dormant_hot_blocks: Option<usize>,
    ) -> Result<u64, EngError> {
        let Some(cfg) = dormant_cfg else {
            return Ok(0);
        };
        if cfg.mode != DormantMode::Exact {
            return Err(EngError::BadRequest(format!(
                "{family}: {GPU_COW_VAR}=1 with FIFI_KV_DORMANT_RECALL=1 requires FIFI_KV_DORMANT_MODE=exact"
            )));
        }
        if geom.heads_q != 8 * geom.heads_kv {
            return Err(EngError::BadRequest(format!(
                "{family}: {GPU_COW_VAR}=1 with FIFI_KV_DORMANT_RECALL=1 currently requires G=8 (got hq={}, hkv={})",
                geom.heads_q, geom.heads_kv
            )));
        }
        if !kv8_bt_valid_block_tokens(cfg.block_tokens) {
            return Err(EngError::BadRequest(format!(
                "{family}: {GPU_COW_VAR}=1 with FIFI_KV_DORMANT_RECALL=1 requires block_tokens in {{16, 32, 64, 128, 256}} (got {})",
                cfg.block_tokens
            )));
        }
        if cfg.peer.is_some() {
            return Err(EngError::BadRequest(format!(
                "{family}: {GPU_COW_VAR}=1 with FIFI_KV_DORMANT_RECALL=1 does not support PeerKvTier"
            )));
        }
        let reserve_hot = dormant_hot_blocks.unwrap_or_else(|| cfg.high_watermark_blocks.max(2));
        StepDormantExecutor::cow_dormant_working_set_bytes(
            logical_cells,
            reserve_hot,
            geom.heads_q,
            geom.heads_kv,
            geom.head_dim,
            cfg.block_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_backing_gpu_pool(
        ctx: &CudaContext,
        family: &'static str,
        geom: CowKvGeometry,
        ceiling_cells: usize,
        logical_cells: usize,
        total_blocks: usize,
        staging_reserved_blocks: usize,
        dormant_backed: bool,
        block_tokens: usize,
        vmm_ledger: Option<&Arc<ResourceLedger>>,
        vmm_switch_cfg: VmmSwitchConfig,
    ) -> Result<GpuKvBlockPool, EngError> {
        if let Some(ledger) = vmm_ledger
            && vmm_switch_cfg.enabled
        {
            let owner_label = format!("{family}.step_cow_pool");
            let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, &owner_label);
            let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::GlobalKv);
            let max_va_blocks = if dormant_backed {
                total_blocks
            } else {
                logical_cells
                    .div_ceil(block_tokens)
                    .saturating_add(1)
                    .saturating_add(staging_reserved_blocks)
                    .max(total_blocks)
            };
            let min_initial_blocks = 2usize.saturating_add(staging_reserved_blocks);
            let initial_blocks = ceiling_cells
                .min(DEFAULT_INITIAL_PHYSICAL_TOKENS)
                .div_ceil(block_tokens)
                .saturating_add(1)
                .saturating_add(staging_reserved_blocks)
                .clamp(min_initial_blocks, max_va_blocks);
            GpuKvBlockPool::new_elastic_vmm_with_block_tokens(
                ctx,
                hooks,
                geom.attend_slots,
                geom.heads_kv,
                geom.head_dim,
                initial_blocks,
                block_tokens,
                GpuKvVmmConfig {
                    mode: GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
                    max_blocks: max_va_blocks,
                    switch_cfg: vmm_switch_cfg,
                    tenant_epoch: 1,
                },
            )
        } else {
            GpuKvBlockPool::new_with_block_tokens(
                ctx,
                geom.attend_slots,
                geom.heads_kv,
                geom.head_dim,
                total_blocks,
                block_tokens,
            )
        }
    }

    fn resolve_cascade_config(
        ctx: &CudaContext,
        family: &'static str,
        geom: CowKvGeometry,
        block_tokens: usize,
    ) -> Result<StepCowCascadeConfig, EngError> {
        let cascade_raw =
            crate::env_switch::read_env_opt(CASCADE_ATTN_VAR, std::env::var(CASCADE_ATTN_VAR))
                .map_err(EngError::BadRequest)?;
        let cascade_qualified = ctx
            .device_attributes_cached()
            .ok()
            .zip(ctx.is_integrated().ok())
            .is_some_and(|(attrs, integrated)| {
                is_cascade_qualified_device(attrs.compute_capability, integrated)
            });
        let policy = cascade_attn_policy_from_raw(cascade_raw.as_deref(), cascade_qualified)?;
        match policy {
            CascadeAttnPolicy::ExplicitOptIn => {
                eprintln!(
                    "{family} cuda: step cow cascade_attn = on ({CASCADE_ATTN_VAR}=1, layers={}, hq={}, hkv={}, d={}, tx={})",
                    geom.attend_slots,
                    geom.heads_q,
                    geom.heads_kv,
                    geom.head_dim,
                    geom.kv_transform.tag(),
                );
            }
            CascadeAttnPolicy::QualifiedAuto => {
                eprintln!(
                    "{family} cuda: step cow cascade_attn = auto (discrete sm_86/sm_89, min_prefix_b4={CASCADE_AUTO_MIN_PREFIX_B4}, min_prefix_b2={CASCADE_AUTO_MIN_PREFIX_B2}, layers={}, hq={}, hkv={}, d={}, tx={})",
                    geom.attend_slots,
                    geom.heads_q,
                    geom.heads_kv,
                    geom.head_dim,
                    geom.kv_transform.tag(),
                );
            }
            CascadeAttnPolicy::Disabled => {}
        }
        let tc_qualified_default = ctx
            .device_attributes_cached()
            .ok()
            .zip(ctx.is_integrated().ok())
            .is_some_and(|(attrs, integrated)| {
                is_cascade_tc_qualified_device(
                    attrs.compute_capability,
                    integrated,
                    [geom.heads_q, geom.heads_kv, geom.head_dim],
                )
            });
        let tc_raw = crate::env_switch::read_env_opt(CASCADE_TC_VAR, std::env::var(CASCADE_TC_VAR))
            .map_err(EngError::BadRequest)?;
        let (tc_enabled, tc_source) =
            cascade_tc_enabled_from_raw(tc_raw.as_deref(), tc_qualified_default)?;
        let tc_supported = if tc_enabled
            && block_tokens == KV8_BT_BLOCK_TOKENS
            && is_cascade_tc_geom([geom.heads_q, geom.heads_kv, geom.head_dim])
        {
            if geom.head_dim == 256 {
                ctx.attn_prefill_q8_d256_fa2_paged_supported()
                    .unwrap_or(false)
            } else {
                ctx.attn_prefill_d128_paged_supported(geom.heads_q / geom.heads_kv, true)
                    .unwrap_or(false)
            }
        } else {
            false
        };
        let tc_sm_count = ctx
            .device_attributes_cached()
            .ok()
            .map_or(0, |a| a.sm_count as usize);
        if tc_enabled {
            eprintln!(
                "{family} cuda: step cow cascade_tc = {} ({CASCADE_TC_VAR} source={tc_source}, supported={tc_supported}, sm={tc_sm_count}, block_tokens={block_tokens}, hq={}, hkv={}, d={})",
                if tc_supported {
                    "on"
                } else {
                    "fallback-scalar"
                },
                geom.heads_q,
                geom.heads_kv,
                geom.head_dim,
            );
        }
        Ok(StepCowCascadeConfig {
            policy,
            tc_enabled,
            tc_supported,
            tc_sm_count,
        })
    }

    fn open_active_host_stage(
        ctx: &CudaContext,
        family: &'static str,
        pool: &Rc<RefCell<GpuKvBlockPool>>,
        wanted: bool,
    ) -> Result<Option<Rc<RefCell<ActiveHostSnapshotStage>>>, EngError> {
        if !wanted {
            return Ok(None);
        }
        let copy_stream = ctx.stream()?;
        let staging = PingPongStaging::new(ctx, ACTIVE_HOST_STAGE_PINNED_SLOT_BYTES)?;
        let stage = ActiveHostKvStagePool::open(
            ctx,
            &copy_stream,
            &mut pool.borrow_mut(),
            ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS,
        )?;
        eprintln!(
            "{family} cuda: active_host_kv_stage = on ({ACTIVE_HOST_KV_STAGE_VAR}=1, wave_blocks={ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS}, reserved_blocks={}, pools={}/{})",
            ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS * 2,
            pool.borrow().in_use_blocks(),
            pool.borrow().usable_blocks(),
        );
        Ok(Some(Rc::new(RefCell::new(ActiveHostSnapshotStage {
            pool: Rc::clone(pool),
            stage: Some(stage),
            staging,
            copy_stream,
        }))))
    }

    /// Pool-owned active-host snapshot stager. Reserves `2 * wave_blocks` physical blocks through
    /// the shared [`GpuKvBlockPool`]. Stages coalesced host snapshot waves on its own copy stream
    /// with hardware compute fences. Returns every staged block to the pool on drop.
    struct ActiveHostSnapshotStage {
        pool: Rc<RefCell<GpuKvBlockPool>>,
        stage: Option<ActiveHostKvStagePool>,
        staging: PingPongStaging,
        copy_stream: DeviceStream,
    }

    impl Drop for ActiveHostSnapshotStage {
        fn drop(&mut self) {
            if let Some(stage) = self.stage.take()
                && let Ok(mut pool) = self.pool.try_borrow_mut()
            {
                let _ = stage.release_into(&mut pool, &self.copy_stream, &self.copy_stream);
            }
        }
    }

    /// Shared GPU CoW KV8 block pool state owned by a [`crate::family::step::loop_step::step::LoopStep`].
    pub(crate) struct StepCowPool {
        pool: Rc<RefCell<GpuKvBlockPool>>,
        ns: RefCell<ScopedCausalNamespace>,
        geom: CowKvGeometry,
        family: &'static str,
        block_tokens: usize,
        max_blocks_per_seq: usize,
        dormant_backed: bool,
        window_rows_buf: RefCell<Option<DeviceBuffer>>,
        cascade_policy: CascadeAttnPolicy,
        cascade_tc_enabled: bool,
        cascade_tc_supported: bool,
        cascade_tc_sm_count: usize,
        cascade_dispatches: Cell<u64>,
        cascade_tc_dispatches: Cell<u64>,
        cascade_shared_tokens_total: Cell<u64>,
        cascade_hbm_bytes_saved_total: Cell<u64>,
        cascade_prefix_part: RefCell<Option<DeviceBuffer>>,
        active_host_stage: Option<Rc<RefCell<ActiveHostSnapshotStage>>>,
        /// Reusable physical-block list of the active-host stager's transient owners.
        stage_blocks_scratch: RefCell<Vec<u32>>,
        l2_persist_guard: Option<L2PersistGuard>,
        l2_window_applied: Cell<Option<(u64, u64)>>,
        l2_window_sets: Cell<u64>,
    }

    impl Drop for StepCowPool {
        fn drop(&mut self) {
            let dispatches = self.cascade_dispatches.get();
            if dispatches > 0 {
                eprintln!(
                    "step cow: cascade_attn summary (dispatches={dispatches}, tc_dispatches={}, shared_tokens_total={}, hbm_bytes_saved={:.2} MiB)",
                    self.cascade_tc_dispatches.get(),
                    self.cascade_shared_tokens_total.get(),
                    self.cascade_hbm_bytes_saved_total.get() as f64 / (1024.0 * 1024.0),
                );
            }
            if self.l2_persist_guard.is_some() {
                eprintln!(
                    "step cow: persisting_l2 summary (window_sets={})",
                    self.l2_window_sets.get(),
                );
            }
        }
    }

    impl StepCowPool {
        /// Opens a shared GPU CoW KV8 block pool with `FIFI_HONEYCOMB_GPU_COW=1` opted in. Fails
        /// closed on an explicit request for an unsupported geometry or unsupported dormant mode.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn open(
            ctx: &CudaContext,
            family: &'static str,
            geom: CowKvGeometry,
            ceiling_cells: usize,
            trained_ceiling_cells: usize,
            sessions: usize,
            keep_free: u64,
            delta_per_session: u64,
            dormant_cfg: Option<&DormantExecConfig>,
            dormant_hot_blocks: Option<usize>,
            vmm_ledger: Option<&Arc<ResourceLedger>>,
            vmm_switch_cfg: VmmSwitchConfig,
        ) -> Result<Option<Self>, EngError> {
            let env_set = std::env::var_os(GPU_COW_VAR).is_some();
            let wanted = gpu_cow_wanted_with_default(false)?;
            if !wanted {
                return Ok(None);
            }
            let active_host_stage_wanted = active_host_kv_stage_wanted_from_env()?;
            if active_host_stage_wanted && (dormant_cfg.is_some() || dormant_hot_blocks.is_some()) {
                return Err(EngError::BadRequest(format!(
                    "{family}: {ACTIVE_HOST_KV_STAGE_VAR}=1 cannot be combined with FIFI_KV_DORMANT_RECALL=1"
                )));
            }
            if !geom.is_supported() {
                return Err(EngError::BadRequest(format!(
                    "{family}: {GPU_COW_VAR}=1 requires Int8G32 KV with G in {{4,8,16}} at D=128, \
                     G in {{4,8}} at D=256, or G=4 at D=512, and transform NONE \
                     (or FWHT_Q8_D256 at D=256) \
                     (got q8={}, slots={}, hq={}, hkv={}, d={}, tx={})",
                    geom.q8_kv,
                    geom.attend_slots,
                    geom.heads_q,
                    geom.heads_kv,
                    geom.head_dim,
                    geom.kv_transform.tag()
                )));
            }
            let logical_cells = trained_ceiling_cells.max(ceiling_cells);
            let dormant_backed = dormant_cfg.is_some();
            let working_set_reserve = validate_cow_dormant_reserve(
                family,
                geom,
                logical_cells,
                dormant_cfg,
                dormant_hot_blocks,
            )?;
            let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
            let pool_bt = dormant_cfg.map_or(KV8_BT_BLOCK_TOKENS, |c| c.block_tokens);
            let bytes_per_block = geom.bytes_per_block_for(pool_bt);
            let staging_reserved_blocks = if active_host_stage_wanted {
                ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS.saturating_mul(2)
            } else {
                0
            };
            let effective_keep_free = keep_free.saturating_add(working_set_reserve);
            let mut total_blocks = plan_cow_pool_blocks_with_reserved_for(
                free,
                effective_keep_free,
                delta_per_session,
                sessions,
                logical_cells,
                bytes_per_block,
                staging_reserved_blocks,
                pool_bt,
            );
            if let Some(hot_b) = dormant_hot_blocks {
                total_blocks =
                    total_blocks.min(hot_b.saturating_mul(sessions.max(1)).saturating_add(1));
            }
            let min_blocks = 2usize.saturating_add(staging_reserved_blocks);
            if total_blocks < min_blocks {
                return Err(EngError::MemoryPlan(format!(
                    "{family}: {GPU_COW_VAR}=1 insufficient post-weight VRAM ({:.1} MiB free, \
                     need >= {:.1} MiB for {min_blocks} blocks beside {:.1} MiB keep_free + {:.1} MiB recurrent)",
                    free as f64 / (1024.0 * 1024.0),
                    (bytes_per_block.saturating_mul(min_blocks)) as f64 / (1024.0 * 1024.0),
                    effective_keep_free as f64 / (1024.0 * 1024.0),
                    (delta_per_session.saturating_mul(sessions.max(1) as u64)) as f64
                        / (1024.0 * 1024.0),
                )));
            }
            let gpu_pool = open_backing_gpu_pool(
                ctx,
                family,
                geom,
                ceiling_cells,
                logical_cells,
                total_blocks,
                staging_reserved_blocks,
                dormant_backed,
                pool_bt,
                vmm_ledger,
                vmm_switch_cfg,
            )?;
            let repr = gpu_pool.repr_desc(geom.kv_transform)?;
            let repr_bytes = repr.allocated_bytes_per_block()?;
            if repr_bytes != bytes_per_block {
                return Err(EngError::BadRequest(format!(
                    "{family}: StepCowPool Contract B KvBlockReprDesc bytes/block ({repr_bytes}) != geometry ({bytes_per_block})"
                )));
            }
            let cc = ctx
                .device_attributes()
                .map(|a| a.compute_capability)
                .unwrap_or((0, 0));
            let vram_bytes = gpu_pool.total_vram_bytes() as u64;
            let decision =
                gpu_cow_plan_decision(cc, env_set.then_some(true), false, Some(vram_bytes));
            let block_tokens = gpu_pool.block_tokens();
            eprintln!(
                "{family} cuda: {} = {} (layers={}, usable_blocks={}/{}, max_blocks={}, backing={}, block_tokens={}, slab={:.1} MiB, tx={})",
                decision.name,
                decision.chosen,
                geom.attend_slots,
                gpu_pool.usable_blocks(),
                gpu_pool.total_blocks(),
                gpu_pool.max_blocks(),
                gpu_pool.backing_mode().label(),
                block_tokens,
                vram_bytes as f64 / (1024.0 * 1024.0),
                geom.kv_transform.tag(),
            );
            let max_blocks_per_seq = if dormant_backed {
                logical_cells.div_ceil(block_tokens).max(1)
            } else {
                logical_cells
                    .div_ceil(block_tokens)
                    .min(gpu_pool.max_blocks().saturating_sub(1))
                    .max(1)
            };
            let domain = format!("{family}.loop_step:{}", geom.kv_transform.tag());
            let ns = gpu_cow_scoped_namespace(
                &domain,
                "unbound",
                None,
                GpuCowLayoutTerms {
                    global_layers: geom.attend_slots,
                    kv_heads: geom.heads_kv,
                    head_dim: geom.head_dim,
                    block_tokens,
                    attn_split: true,
                    attn_splits: 0,
                    wide_prefill: false,
                    fp_tc: false,
                    codebook_prefill: false,
                    sub256_prefill: false,
                    kv_format: KvFormat::INT8_G32,
                    kv_transform: geom.kv_transform,
                },
                None,
            );
            let cascade = resolve_cascade_config(ctx, family, geom, block_tokens)?;
            let pool = Rc::new(RefCell::new(gpu_pool));
            let active_host_stage =
                open_active_host_stage(ctx, family, &pool, active_host_stage_wanted)?;
            let l2_persist_guard =
                open_l2_persist_guard(ctx, family, pool.borrow().shape().code_span_bytes())?;
            let mut this = Self::from_pool_parts(
                pool,
                ns,
                geom,
                family,
                max_blocks_per_seq,
                dormant_backed,
                l2_persist_guard,
            );
            this.cascade_policy = cascade.policy;
            this.cascade_tc_enabled = cascade.tc_enabled;
            this.cascade_tc_supported = cascade.tc_supported;
            this.cascade_tc_sm_count = cascade.tc_sm_count;
            this.active_host_stage = active_host_stage;
            Ok(Some(this))
        }

        fn from_pool_parts(
            pool: Rc<RefCell<GpuKvBlockPool>>,
            ns: ScopedCausalNamespace,
            geom: CowKvGeometry,
            family: &'static str,
            max_blocks_per_seq: usize,
            dormant_backed: bool,
            l2_persist_guard: Option<L2PersistGuard>,
        ) -> Self {
            let block_tokens = pool.borrow().block_tokens();
            Self {
                pool,
                ns: RefCell::new(ns),
                geom,
                family,
                block_tokens,
                max_blocks_per_seq,
                dormant_backed,
                window_rows_buf: RefCell::new(None),
                cascade_policy: CascadeAttnPolicy::Disabled,
                cascade_tc_enabled: false,
                cascade_tc_supported: false,
                cascade_tc_sm_count: 0,
                cascade_dispatches: Cell::new(0),
                cascade_tc_dispatches: Cell::new(0),
                cascade_shared_tokens_total: Cell::new(0),
                cascade_hbm_bytes_saved_total: Cell::new(0),
                cascade_prefix_part: RefCell::new(None),
                active_host_stage: None,
                stage_blocks_scratch: RefCell::new(Vec::new()),
                l2_persist_guard,
                l2_window_applied: Cell::new(None),
                l2_window_sets: Cell::new(0),
            }
        }

        /// Opens a conventional `StepCowPool` with caller-supplied namespace terms. Checks
        /// `geom.is_supported()` and acquires the optional persisting-L2 carveout.
        pub(crate) fn open_with_namespace(
            ctx: &CudaContext,
            geom: CowKvGeometry,
            family: &'static str,
            total_blocks: usize,
            max_blocks_per_seq: usize,
            ns: ScopedCausalNamespace,
        ) -> Result<Self, EngError> {
            if !geom.is_supported() {
                return Err(EngError::BadRequest(format!(
                    "{family}: {GPU_COW_VAR}=1 requires Int8G32 KV with G in {{4,8,16}} at D=128, \
                     G in {{4,8}} at D=256, or G=4 at D=512, and transform NONE \
                     (or FWHT_Q8_D256 at D=256) \
                     (got q8={}, slots={}, hq={}, hkv={}, d={}, tx={})",
                    geom.q8_kv,
                    geom.attend_slots,
                    geom.heads_q,
                    geom.heads_kv,
                    geom.head_dim,
                    geom.kv_transform.tag()
                )));
            }
            let gpu_pool = GpuKvBlockPool::new(
                ctx,
                geom.attend_slots,
                geom.heads_kv,
                geom.head_dim,
                total_blocks,
            )?;
            let max_blocks_per_seq = max_blocks_per_seq
                .min(gpu_pool.max_blocks().saturating_sub(1))
                .max(1);
            let l2_persist_guard =
                open_l2_persist_guard(ctx, family, gpu_pool.shape().code_span_bytes())?;
            Ok(Self::from_pool_parts(
                Rc::new(RefCell::new(gpu_pool)),
                ns,
                geom,
                family,
                max_blocks_per_seq,
                false,
                l2_persist_guard,
            ))
        }

        pub(crate) fn pool_rc(&self) -> Rc<RefCell<GpuKvBlockPool>> {
            Rc::clone(&self.pool)
        }

        pub(crate) fn stats(&self) -> GpuKvPoolStats {
            self.pool.borrow().stats()
        }

        pub(crate) fn total_vram_bytes(&self) -> usize {
            self.pool.borrow().total_vram_bytes()
        }

        pub(crate) fn with_leased_layer_slab<R>(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            slot: usize,
            f: impl FnOnce(Kv8BtSlab<'_>) -> Result<R, EngError>,
        ) -> Result<R, EngError> {
            self.pool
                .borrow()
                .with_leased_layer_slab(ctx, stream, slot, f)
        }

        pub(crate) fn with_layer_plane_buffers<R>(
            &self,
            slot: usize,
            f: impl FnOnce([&DeviceBuffer; 4], usize) -> Result<R, EngError>,
        ) -> Result<R, EngError> {
            let pool = self.pool.borrow();
            let planes = pool.layer_plane_buffers(slot)?;
            f(planes, pool.shape().cells())
        }

        #[cfg(test)]
        pub(super) fn active_host_stage_enabled(&self) -> bool {
            self.active_host_stage.is_some()
        }

        #[cfg(test)]
        pub(super) fn l2_window_sets(&self) -> u64 {
            self.l2_window_sets.get()
        }

        #[cfg(test)]
        pub(super) fn has_l2_persist_guard(&self) -> bool {
            self.l2_persist_guard.is_some()
        }

        pub(crate) fn delta_bytes(&self, state: &State) -> u64 {
            state
                .delta_buffers_opt()
                .map_or(0, |(r, rec)| (r.bytes() + rec.bytes()) as u64)
        }

        /// Builds a batched [`Kv8BtRows`] table for `parts` into the pool's reusable device buffer.
        pub(crate) fn build_window_bt_rows<'a>(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            table_buf: &'a DeviceBuffer,
            items: &[(&'a StepCowPart, &'a DeviceBuffer)],
        ) -> Result<Kv8BtRows<'a>, EngError> {
            let mut rows = Vec::with_capacity(items.len());
            for &(cow, params) in items {
                rows.push(Kv8BtRow {
                    block_table: cow.handle.device_table_range()?,
                    step: params.range(0, STEP_PARAMS_BYTES)?,
                    max_blocks: cow.handle.max_blocks(),
                });
            }
            ctx.kv8_bt_rows_in(stream, table_buf, &rows)
        }

        pub(crate) fn active_namespace(&self) -> [u8; 32] {
            self.ns.borrow().digest()
        }

        pub(crate) fn block_tokens(&self) -> usize {
            self.block_tokens
        }

        /// Maximum logical cells reachable through elastic VMM growth. Returns current usable cells
        /// for conventional fixed slabs, and the full logical ceiling with tiered dormant recall.
        pub(crate) fn max_usable_cells(&self) -> usize {
            if self.dormant_backed {
                return self.max_blocks_per_seq.saturating_mul(self.block_tokens);
            }
            let p = self.pool.borrow();
            p.max_blocks()
                .saturating_sub(1)
                .saturating_mul(self.block_tokens)
        }

        pub(crate) fn is_vmm(&self) -> bool {
            self.pool.borrow().is_vmm()
        }

        pub(crate) fn backing_generation(&self) -> u64 {
            self.pool.borrow().backing_generation()
        }

        /// Elastically maps additional VMM chunks for a VMM-backed pool whose `target_blocks`
        /// exceeds currently mapped `total_blocks`. Returns `Ok(true)` on growth.
        pub(crate) fn ensure_mapped_for_blocks(
            &self,
            target_blocks: usize,
        ) -> Result<bool, EngError> {
            let mut pool = self.pool.borrow_mut();
            if !pool.is_vmm() {
                return Ok(false);
            }
            let capped = target_blocks.min(pool.max_blocks());
            if capped <= pool.total_blocks() {
                return Ok(false);
            }
            let added = pool.grow_blocks(capped, 1, &|| false)?;
            Ok(added > 0)
        }

        /// Pins layer 0's `k_codes` window once per `(stream, backing_generation)` under `FIFI_CUDA_PERSISTING_L2`.
        /// Skips CUDA calls off-mode, on later layers, or during graph capture.
        pub(crate) fn ensure_l2_window(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            slot: usize,
        ) -> Result<(), EngError> {
            let Some(ref guard) = self.l2_persist_guard else {
                return Ok(());
            };
            if slot != 0 || crate::kernels::cuda::graph_window_open() {
                return Ok(());
            }
            let pool = self.pool.borrow();
            let key = (stream.id(), pool.backing_generation());
            if self.l2_window_applied.get() == Some(key) {
                return Ok(());
            }
            if stream.is_capturing().unwrap_or(true) {
                return Ok(());
            }
            let applied = pool.with_leased_layer_slab(ctx, stream, 0, |slab| {
                stream.set_kv_l2_window(
                    ctx,
                    &slab.k_codes,
                    guard.caps(),
                    L2AccessProperty::Streaming,
                )
            })?;
            if applied {
                self.l2_window_applied.set(Some(key));
                self.l2_window_sets.set(self.l2_window_sets.get() + 1);
            }
            Ok(())
        }

        /// Clears the active stream L2 window outside graph capture.
        pub(crate) fn clear_l2_window(&self, stream: &DeviceStream) {
            if self.l2_persist_guard.is_none() {
                return;
            }
            if !self
                .l2_window_applied
                .get()
                .is_some_and(|(id, _)| id == stream.id())
            {
                return;
            }
            if stream.clear_l2_window_if_idle() {
                self.l2_window_applied.set(None);
            }
        }

        pub(crate) fn ensure_l2_window_opt(
            pool: Option<&Self>,
            active: bool,
            ctx: &CudaContext,
            stream: &DeviceStream,
            slot: usize,
        ) -> Result<(), EngError> {
            match pool.filter(|_| active) {
                Some(p) => p.ensure_l2_window(ctx, stream, slot),
                None => Ok(()),
            }
        }

        pub(crate) fn clear_l2_window_opt(pool: Option<&Self>, stream: &DeviceStream) {
            if let Some(p) = pool {
                p.clear_l2_window(stream);
            }
        }

        /// Elastically contracts VMM tail chunks down to the aligned boundary covering
        /// `target_blocks`. Evacuates any live/shared blocks while preserving prefix cache
        /// identities. Updates every live sequence's device block table.
        pub(crate) fn shrink_vmm_blocks(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            target_blocks: usize,
            live_parts: &mut [&mut StepCowPart],
        ) -> Result<GpuKvShrinkReport, EngError> {
            self.clear_l2_window(stream);
            let transient = self.collect_stage_blocks();
            let mut pool = self.pool.borrow_mut();
            let mut handles: Vec<&mut GpuKvSequenceHandle> =
                live_parts.iter_mut().map(|p| &mut p.handle).collect();
            pool.shrink_blocks_with_transient(
                ctx,
                stream,
                target_blocks,
                &mut handles,
                &transient,
                &|| false,
            )
        }

        pub(crate) fn record_graph_replay_fences(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
        ) -> Result<(), EngError> {
            self.pool.borrow().record_graph_replay_fences(ctx, stream)
        }

        pub(crate) fn vmm_telemetry_input(
            &self,
            recurrent_backed_bytes: u64,
            recurrent_logical_bytes: u64,
            recurrent_reclaimable_bytes: u64,
        ) -> Option<PooledKvVmmTelemetryInput> {
            self.pool.borrow().vmm_telemetry_input(
                recurrent_backed_bytes,
                recurrent_logical_bytes,
                recurrent_reclaimable_bytes,
            )
        }

        pub(crate) fn per_part_overhead_bytes(&self) -> u64 {
            (self.max_blocks_per_seq.saturating_mul(4) + KV8_BT_ROW_BYTES) as u64
        }

        pub(crate) fn bind_identity(
            &self,
            weights_identity: &str,
            text: Option<&TokenizerIdentity>,
            tenant_scope: Option<&str>,
            row_splits: usize,
            dq: bool,
            exact_chunks: bool,
        ) {
            let domain = format!("{}.loop_step:{}", self.family, self.geom.kv_transform.tag());
            let ns = gpu_cow_scoped_namespace(
                &domain,
                weights_identity,
                text,
                GpuCowLayoutTerms {
                    global_layers: self.geom.attend_slots,
                    kv_heads: self.geom.heads_kv,
                    head_dim: self.geom.head_dim,
                    block_tokens: self.block_tokens,
                    attn_split: true,
                    attn_splits: row_splits,
                    wide_prefill: false,
                    fp_tc: !dq,
                    codebook_prefill: !exact_chunks,
                    sub256_prefill: false,
                    kv_format: KvFormat::INT8_G32,
                    kv_transform: self.geom.kv_transform,
                },
                tenant_scope,
            );
            *self.ns.borrow_mut() = ns;
        }

        pub(crate) fn bind_gguf_identity(
            &self,
            hidden: usize,
            vocab: usize,
            h: &GgufHeader,
            row_splits: usize,
            dq: bool,
            exact_chunks: bool,
        ) {
            let id = format!("{}:{hidden}:{vocab}:{}", self.family, h.tensors().len());
            self.bind_identity(&id, None, None, row_splits, dq, exact_chunks);
        }

        pub(crate) fn bind_text_identity(&self, text: &TokenizerIdentity) {
            self.ns.borrow_mut().bind_text(text);
        }

        pub(crate) fn set_tenant_scope(&self, scope: Option<&str>) {
            self.ns.borrow_mut().set_tenant_scope(scope);
        }

        pub(crate) fn set_cassette_generation(&self, generation: u64) {
            self.ns.borrow_mut().set_cassette_generation(generation);
        }

        pub(crate) fn new_part(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            params: &DeviceBuffer,
        ) -> Result<StepCowPart, EngError> {
            let ns = self.active_namespace();
            let handle =
                self.pool
                    .borrow()
                    .new_empty_handle(ctx, stream, ns, self.max_blocks_per_seq)?;
            let row_buf = ctx.allocate(KV8_BT_ROW_BYTES)?;
            let bt_range = handle.device_table_range()?;
            let step_range = params.range(0, STEP_PARAMS_BYTES)?;
            let _ = ctx.kv8_bt_rows_in(
                stream,
                &row_buf,
                &[Kv8BtRow {
                    block_table: bt_range,
                    step: step_range,
                    max_blocks: handle.max_blocks(),
                }],
            )?;
            Ok(StepCowPart {
                pool: Rc::clone(&self.pool),
                handle,
                row_buf,
                host_stage: self.active_host_stage.as_ref().map(Rc::clone),
            })
        }

        /// Builds a batched [`Kv8BtRows`] device descriptor table for `m` concurrent parts into
        /// a reusable device buffer (zero per-step allocations).
        pub(crate) fn ensure_window_rows_buf(
            &self,
            ctx: &CudaContext,
            m: usize,
        ) -> Result<(), EngError> {
            let need = m.saturating_mul(KV8_BT_ROW_BYTES).max(KV8_BT_ROW_BYTES);
            let mut guard = self.window_rows_buf.borrow_mut();
            if guard.as_ref().is_none_or(|b| b.bytes() < need) {
                *guard = Some(ctx.allocate(need)?);
            }
            Ok(())
        }

        pub(crate) fn window_rows_buf(&self) -> &RefCell<Option<DeviceBuffer>> {
            &self.window_rows_buf
        }

        pub(crate) fn cascade_policy(&self) -> CascadeAttnPolicy {
            self.cascade_policy
        }

        #[cfg(test)]
        pub(super) fn cascade_tc_enabled(&self) -> bool {
            self.cascade_tc_enabled
        }

        pub(crate) fn window_graph_cascade_key(
            &self,
            m: usize,
            shared_prefix: usize,
        ) -> Option<usize> {
            window_graph_cascade_key_for(
                self.cascade_policy,
                self.cascade_tc_enabled && self.cascade_tc_supported,
                m,
                shared_prefix,
            )
        }

        pub(crate) fn cascade_tc_eligible(
            &self,
            layout: Kv8BtSlabLayout,
            total_blocks: usize,
            [hq, hkv, hd]: [usize; 3],
            shared_prefix_tokens: usize,
            n: usize,
        ) -> bool {
            let bt = self.block_tokens;
            self.cascade_tc_enabled
                && self.cascade_tc_supported
                && bt == KV8_BT_BLOCK_TOKENS
                && self.cascade_tc_sm_count > 0
                && layout == Kv8BtSlabLayout::HeadMajor
                && is_cascade_tc_geom([hq, hkv, hd])
                && shared_prefix_tokens >= bt
                && shared_prefix_tokens.is_multiple_of(bt)
                && (shared_prefix_tokens / bt) < total_blocks
                && n <= shared_prefix_tokens
        }

        /// Lazily pre-allocates the reusable FA2 Tensor-Core prefix partial buffer outside CUDA
        /// Graph capture for active `FIFI_HONEYCOMB_CASCADE_TC`.
        pub(crate) fn ensure_cascade_prefix_part(
            &self,
            ctx: &CudaContext,
            m: usize,
        ) -> Result<(), EngError> {
            if !self.cascade_tc_enabled
                || !self.cascade_tc_supported
                || !self.cascade_policy.is_active()
                || self.cascade_tc_sm_count == 0
                || !is_cascade_tc_geom([self.geom.heads_q, self.geom.heads_kv, self.geom.head_dim])
                || m < 2
            {
                return Ok(());
            }
            let n_pre_cap = (self.cascade_tc_sm_count / self.geom.heads_kv.max(1)).clamp(1, 64);
            let Some(need) = cascade_tc_prefix_part_bytes(
                m,
                self.geom.heads_q,
                self.geom.heads_kv,
                self.geom.head_dim,
                n_pre_cap,
            ) else {
                return Ok(());
            };
            if need > CPF_ATTN_PART_CAP {
                return Ok(());
            }
            let mut guard = self.cascade_prefix_part.borrow_mut();
            if guard.as_ref().is_none_or(|b| b.bytes() < need) {
                *guard = Some(ctx.allocate(need)?);
            }
            Ok(())
        }

        pub(crate) fn record_cascade_tc_dispatch(&self, n: usize, shared_prefix_tokens: usize) {
            self.cascade_tc_dispatches
                .set(self.cascade_tc_dispatches.get().saturating_add(1));
            self.record_cascade_dispatch(n, shared_prefix_tokens);
        }

        #[cfg(test)]
        pub(super) fn set_cascade_for_test(
            &mut self,
            policy: CascadeAttnPolicy,
            tc_enabled: bool,
            tc_supported: bool,
            sm_count: usize,
        ) {
            self.cascade_policy = policy;
            self.cascade_tc_enabled = tc_enabled;
            self.cascade_tc_supported = tc_supported;
            self.cascade_tc_sm_count = sm_count;
        }

        #[cfg(test)]
        pub(super) fn take_cascade_counts(&self) -> (u64, u64) {
            let counts = (
                self.cascade_dispatches.get(),
                self.cascade_tc_dispatches.get(),
            );
            self.cascade_dispatches.set(0);
            self.cascade_tc_dispatches.set(0);
            counts
        }

        #[cfg(test)]
        pub(super) fn has_cascade_prefix_part(&self) -> bool {
            self.cascade_prefix_part.borrow().is_some()
        }

        pub(crate) fn common_shared_prefix_tokens(&self, parts: &[(&StepCowPart, usize)]) -> usize {
            if !self.cascade_policy.is_active() || parts.len() < 2 {
                return 0;
            }
            let tables: Vec<(&[u32], usize)> = parts
                .iter()
                .map(|&(p, pos)| (p.handle.host_blocks(), pos))
                .collect();
            common_shared_prefix_blocks_from_tables_for(&tables, self.block_tokens)
                .saturating_mul(self.block_tokens)
        }

        pub(crate) fn record_cascade_dispatch(&self, n: usize, shared_prefix_tokens: usize) {
            let prev = self.cascade_dispatches.get();
            self.cascade_dispatches.set(prev.saturating_add(1));
            self.cascade_shared_tokens_total.set(
                self.cascade_shared_tokens_total
                    .get()
                    .saturating_add(shared_prefix_tokens as u64),
            );
            // Each CTA group of up to 4 sequences reads the shared prefix once instead of `n` times.
            let per_tok_layer =
                self.geom.heads_kv * 2 * (self.geom.head_dim + (self.geom.head_dim / 32) * 2);
            let groups = n.div_ceil(4);
            let saved_reads = n.saturating_sub(groups);
            let saved_bytes = (saved_reads as u64)
                .saturating_mul(shared_prefix_tokens as u64)
                .saturating_mul(per_tok_layer as u64);
            self.cascade_hbm_bytes_saved_total.set(
                self.cascade_hbm_bytes_saved_total
                    .get()
                    .saturating_add(saved_bytes),
            );
            if prev == 0 {
                eprintln!(
                    "step cow: cascade_attn active (n={n}, shared_prefix_tokens={shared_prefix_tokens}, layer_hbm_saved={:.2} MiB)",
                    saved_bytes as f64 / (1024.0 * 1024.0),
                );
            }
        }

        pub(crate) fn ledger_summary(
            &self,
            delta_bytes: u64,
        ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
            let fixed = delta_bytes
                .saturating_add(self.per_part_overhead_bytes())
                .saturating_add(STEP_PARAMS_BYTES as u64);
            self.pool.borrow().ledger_summary(fixed)
        }

        /// Authoritative shared-slab summary with checked active/dormant owner handles and any
        /// reserved active-host staging blocks, deduplicating physical blocks across owners.
        fn collect_stage_blocks(&self) -> std::cell::RefMut<'_, Vec<u32>> {
            let mut blocks = self.stage_blocks_scratch.borrow_mut();
            blocks.clear();
            if let Some(stage) = self.active_host_stage.as_ref() {
                let guard = stage.borrow();
                if let Some(active) = guard.stage.as_ref() {
                    active.for_each_phys_block(&mut |block| blocks.push(block));
                }
            }
            blocks
        }

        pub(crate) fn ledger_summary_with_owner_blocks(
            &self,
            delta_bytes: u64,
            active_blocks: &[u32],
            dormant_blocks: &[u32],
        ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
            let fixed = delta_bytes
                .saturating_add(self.per_part_overhead_bytes())
                .saturating_add(STEP_PARAMS_BYTES as u64);
            let transient = self.collect_stage_blocks();
            self.pool.borrow().ledger_summary_with_owner_blocks(
                fixed,
                active_blocks,
                dormant_blocks,
                &transient,
            )
        }

        pub(crate) fn accounting(&self, logical_tokens_total: usize) -> CowBlockAccounting {
            let st = self.pool.borrow().stats();
            let bytes_per_block = self.pool.borrow().bytes_per_block();
            CowBlockAccounting {
                total_blocks: st.total_blocks,
                usable_blocks: st.usable_blocks,
                logical_committed_blocks: logical_tokens_total.div_ceil(self.block_tokens),
                physical_in_use_blocks: st.in_use_blocks,
                reserved_private_blocks: 0,
                cow_transient_peak_blocks: 1,
                bytes_per_block,
            }
        }

        #[cfg(test)]
        pub(super) fn open_for_test(
            ctx: &CudaContext,
            geom: CowKvGeometry,
            total_blocks: usize,
            max_blocks_per_seq: usize,
        ) -> Result<Self, EngError> {
            let gpu_pool = GpuKvBlockPool::new(
                ctx,
                geom.attend_slots,
                geom.heads_kv,
                geom.head_dim,
                total_blocks,
            )?;
            let ns = gpu_cow_scoped_namespace(
                "test.loop_step:none",
                "unit-weights-v1",
                None,
                GpuCowLayoutTerms {
                    global_layers: geom.attend_slots,
                    kv_heads: geom.heads_kv,
                    head_dim: geom.head_dim,
                    block_tokens: KV8_BT_BLOCK_TOKENS,
                    attn_split: true,
                    attn_splits: 1,
                    wide_prefill: false,
                    fp_tc: true,
                    codebook_prefill: true,
                    sub256_prefill: false,
                    kv_format: KvFormat::INT8_G32,
                    kv_transform: geom.kv_transform,
                },
                None,
            );
            Ok(Self {
                pool: Rc::new(RefCell::new(gpu_pool)),
                ns: RefCell::new(ns),
                geom,
                family: "qwen36-test",
                block_tokens: KV8_BT_BLOCK_TOKENS,
                max_blocks_per_seq,
                dormant_backed: false,
                window_rows_buf: RefCell::new(None),
                cascade_policy: CascadeAttnPolicy::Disabled,
                cascade_tc_enabled: false,
                cascade_tc_supported: false,
                cascade_tc_sm_count: 0,
                cascade_dispatches: Cell::new(0),
                cascade_tc_dispatches: Cell::new(0),
                cascade_shared_tokens_total: Cell::new(0),
                cascade_hbm_bytes_saved_total: Cell::new(0),
                cascade_prefix_part: RefCell::new(None),
                active_host_stage: None,
                stage_blocks_scratch: RefCell::new(Vec::new()),
                l2_persist_guard: None,
                l2_window_applied: Cell::new(None),
                l2_window_sets: Cell::new(0),
            })
        }

        /// Test-only constructor that arms the same pool-reserved active-host snapshot stager
        /// used by the default-off `FIFI_ACTIVE_HOST_KV_STAGE=1` open path.
        #[cfg(test)]
        pub(super) fn open_for_test_with_active_host_stage(
            ctx: &CudaContext,
            geom: CowKvGeometry,
            total_blocks: usize,
            max_blocks_per_seq: usize,
        ) -> Result<Self, EngError> {
            let mut pool = Self::open_for_test(ctx, geom, total_blocks, max_blocks_per_seq)?;
            let copy_stream = ctx.stream()?;
            let staging = PingPongStaging::new(ctx, ACTIVE_HOST_STAGE_PINNED_SLOT_BYTES)?;
            let stage = {
                let mut gpu_pool = pool.pool.borrow_mut();
                ActiveHostKvStagePool::open(
                    ctx,
                    &copy_stream,
                    &mut gpu_pool,
                    ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS,
                )?
            };
            pool.active_host_stage = Some(Rc::new(RefCell::new(ActiveHostSnapshotStage {
                pool: Rc::clone(&pool.pool),
                stage: Some(stage),
                staging,
                copy_stream,
            })));
            Ok(pool)
        }
    }

    /// Per-sequence GPU CoW handle paired with its fixed-address 24-byte `Kv8BtRow` descriptor.
    pub(crate) struct StepCowPart {
        pool: Rc<RefCell<GpuKvBlockPool>>,
        handle: GpuKvSequenceHandle,
        row_buf: DeviceBuffer,
        host_stage: Option<Rc<RefCell<ActiveHostSnapshotStage>>>,
    }

    impl Drop for StepCowPart {
        fn drop(&mut self) {
            if let Ok(mut pool) = self.pool.try_borrow_mut() {
                let _ = pool.release_handle_blocks(&mut self.handle);
            }
        }
    }

    impl StepCowPart {
        pub(crate) fn handle(&self) -> &GpuKvSequenceHandle {
            &self.handle
        }

        /// Visits every physical GPU block pinned by this part's sequence handle, excluding cold
        /// `NULL_BLOCK` entries. Callers can thus name this part as an active or dormant owner of
        /// the shared slab without exposing its private handle table.
        pub(crate) fn for_each_pinned_block(&self, f: &mut dyn FnMut(u32)) {
            for &block in self.handle.host_blocks() {
                if block != crate::sched::paged_pool::NULL_BLOCK {
                    f(block);
                }
            }
        }

        pub(crate) fn pool(&self) -> &RefCell<GpuKvBlockPool> {
            &self.pool
        }

        pub(crate) fn row_buf(&self) -> &DeviceBuffer {
            &self.row_buf
        }

        pub(crate) fn max_blocks(&self) -> usize {
            self.handle.max_blocks()
        }

        pub(crate) fn device_table_range(&self) -> Result<DeviceRange<'_>, EngError> {
            self.handle.device_table_range()
        }

        pub(crate) fn reachable_blocks(&self) -> usize {
            self.pool.borrow().reachable_blocks_for(&self.handle)
        }

        pub(crate) fn publish_full_blocks_if_namespace(
            &self,
            active_ns: [u8; 32],
            tokens: &[u32],
        ) -> Result<usize, EngError> {
            if *self.handle.namespace() != active_ns {
                return Ok(0);
            }
            self.publish_full_blocks(tokens)
        }

        pub(crate) fn reserve_private_blocks_after_reset(
            &mut self,
            stream: &DeviceStream,
            need_blocks: usize,
        ) -> Result<(), EngError> {
            let mut pool = self.pool.borrow_mut();
            pool.reset_handle_in_place(stream, &mut self.handle)?;
            pool.reserve_private_blocks(&mut self.handle, need_blocks)
        }

        pub(crate) fn attach_prefix_for_restore(
            &mut self,
            stream: &DeviceStream,
            active_ns: [u8; 32],
            prompt_probe: &[u32],
            fed: usize,
        ) -> Result<usize, EngError> {
            let mut pool = self.pool.borrow_mut();
            if !self.handle.host_blocks().is_empty() && *self.handle.namespace() != active_ns {
                pool.release_handle_blocks(&mut self.handle)?;
            }
            if self.handle.host_blocks().is_empty() {
                self.handle.set_namespace(active_ns)?;
            }
            pool.attach_prefix_in_place(stream, &mut self.handle, prompt_probe, fed)
        }

        pub(crate) fn read_layer_snapshot(
            &self,
            stream: &DeviceStream,
            slot: usize,
            fed: usize,
            dst: &mut [u8],
        ) -> Result<usize, EngError> {
            self.pool
                .borrow()
                .read_layer_snapshot(stream, slot, &self.handle, fed, dst)
        }

        pub(crate) fn write_layer_snapshot(
            &self,
            stream: &DeviceStream,
            slot: usize,
            fed: usize,
            gpu_matched: usize,
            src: &[u8],
        ) -> Result<usize, EngError> {
            self.pool.borrow().write_layer_snapshot(
                stream,
                slot,
                &self.handle,
                fed,
                gpu_matched,
                src,
            )
        }

        pub(crate) fn ensure_writable(
            &mut self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            start_pos: usize,
            end_pos: usize,
            active_ns: [u8; 32],
        ) -> Result<(), EngError> {
            let _ = self
                .ensure_writable_with_dormant(ctx, stream, start_pos, end_pos, active_ns, None)?;
            Ok(())
        }

        /// Ensures `[start_pos..end_pos)` is writable in `GpuKvBlockPool`. First evicts eligible
        /// older full blocks to `dormant` (RAM/NVMe) on low free physical blocks or a high
        /// watermark. Returns `Ok(true)` iff any block was evicted to cold tiers. A latched dormant
        /// executor is refused before any eviction (the latch convention at `check_latched`).
        pub(crate) fn ensure_writable_with_dormant(
            &mut self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            start_pos: usize,
            end_pos: usize,
            active_ns: [u8; 32],
            dormant: Option<&StepDormantExecutor>,
        ) -> Result<bool, EngError> {
            let mut pool = self.pool.borrow_mut();
            if self.handle.host_blocks().is_empty() && *self.handle.namespace() != active_ns {
                self.handle.set_namespace(active_ns)?;
            }
            let mut evicted_any = false;
            if let Some(d) = dormant
                && d.is_cow_backed()
                && end_pos > start_pos
            {
                // A decode step reaches the eviction through `ensure_cow_writable` before its first
                // asking entry (`record_decode_token`), so the latch is asked here, ahead of the
                // block count and the eviction.
                d.check_latched()?;
                let bt = pool.block_tokens();
                let first_blk = start_pos / bt;
                let last_blk = (end_pos - 1) / bt;
                let mut need_blocks = 0usize;
                let hb = self.handle.host_blocks();
                for b in first_blk..=last_blk {
                    match hb.get(b).copied() {
                        None | Some(crate::sched::paged_pool::NULL_BLOCK) => {
                            need_blocks += 1;
                        }
                        Some(phys) => {
                            if pool.refcount(phys).unwrap_or(1) > 1 {
                                need_blocks += 1;
                            }
                        }
                    }
                }
                if need_blocks > 0 || self.handle.hot_block_count() > 0 {
                    let evicted = d.evict_cow_blocks_if_needed(
                        ctx,
                        stream,
                        &mut pool,
                        &mut self.handle,
                        start_pos,
                        Some((first_blk, last_blk)),
                        need_blocks,
                    )?;
                    evicted_any = evicted > 0;
                }
            }
            pool.ensure_writable_range(ctx, stream, &mut self.handle, start_pos, end_pos)?;
            Ok(evicted_any)
        }

        /// Enforces the dormant high-to-low watermark on this CoW handle after prefill or decode
        /// block completion. Returns `Ok(true)` iff any block was evicted to cold tiers.
        pub(crate) fn evict_watermark_if_needed(
            &mut self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            visible_end: usize,
            dormant: Option<&StepDormantExecutor>,
        ) -> Result<bool, EngError> {
            let Some(d) = dormant.filter(|d| d.is_cow_backed()) else {
                return Ok(false);
            };
            let mut pool = self.pool.borrow_mut();
            let evicted = d.evict_cow_blocks_if_needed(
                ctx,
                stream,
                &mut pool,
                &mut self.handle,
                visible_end,
                None,
                0,
            )?;
            Ok(evicted > 0)
        }

        pub(crate) fn reset_in_place(
            &mut self,
            stream: &DeviceStream,
            active_ns: [u8; 32],
        ) -> Result<(), EngError> {
            let mut pool = self.pool.borrow_mut();
            pool.reset_handle_in_place(stream, &mut self.handle)?;
            if *self.handle.namespace() != active_ns {
                self.handle.set_namespace(active_ns)?;
            }
            Ok(())
        }

        pub(crate) fn publish_full_blocks(&self, tokens: &[u32]) -> Result<usize, EngError> {
            let mut pool = self.pool.borrow_mut();
            let usable_len = tokens.len().min(self.handle.token_len());
            if usable_len < pool.block_tokens() {
                return Ok(0);
            }
            pool.publish_full_blocks(&self.handle, &tokens[..usable_len])
        }

        /// Exports DeltaNet recurrent+conv state from `state` plus `0..fed` KV8 planes directly
        /// from `GpuKvBlockPool` (and any cold `StepDormantExecutor` blocks) into the canonical
        /// [`SessionParkStore`] anchor format.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn save_park_anchor(
            &self,
            park: &mut crate::family::session_park::SessionParkStore,
            ctx: &CudaContext,
            stream: &DeviceStream,
            state: &State,
            dormant: Option<&StepDormantExecutor>,
            key: &[u32],
            kind: crate::family::session_park::AnchorKind,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<bool, EngError> {
            // Ask before the park store reads a block, so a latched executor saves no anchor.
            if let Some(d) = dormant {
                d.check_latched()?;
            }
            let mut pool = self.pool.borrow_mut();
            if pool.block_tokens() != crate::family::session_park::BLOCK_TOKENS {
                return Err(EngError::BadRequest(format!(
                    "save_park_anchor requires block_tokens={} (got {})",
                    crate::family::session_park::BLOCK_TOKENS,
                    pool.block_tokens()
                )));
            }
            park.save_loop_step_cow_anchor_with_cold(
                ctx,
                stream,
                state,
                &mut pool,
                &self.handle,
                key,
                kind,
                cancel,
                |slot, block_idx| {
                    let d = dormant.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "save_park_anchor encountered cold block {block_idx} without dormant executor"
                        ))
                    })?;
                    d.read_cow_cold_block(slot, block_idx)
                },
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn restore_park_anchor(
            &mut self,
            park: &mut crate::family::session_park::SessionParkStore,
            ctx: &CudaContext,
            stream: &DeviceStream,
            state: &State,
            dormant: Option<&StepDormantExecutor>,
            active_ns: [u8; 32],
            prompt: &[u32],
            limit: usize,
        ) -> Result<usize, EngError> {
            // Ask before the park store writes a block, so a latched executor restores no anchor.
            if let Some(d) = dormant {
                d.check_latched()?;
            }
            let mut pool = self.pool.borrow_mut();
            if pool.block_tokens() != crate::family::session_park::BLOCK_TOKENS {
                return Err(EngError::BadRequest(format!(
                    "restore_park_anchor requires block_tokens={} (got {})",
                    crate::family::session_park::BLOCK_TOKENS,
                    pool.block_tokens()
                )));
            }
            let cow_dormant = dormant.filter(|d| d.is_cow_backed());
            park.restore_loop_step_cow_anchor_with_cold(
                ctx,
                stream,
                state,
                &mut pool,
                &mut self.handle,
                active_ns,
                prompt,
                limit,
                cow_dormant.is_some(),
                |restored_tokens, fed| {
                    if let Some(d) = cow_dormant {
                        d.note_cow_restored_tokens(restored_tokens, fed)?;
                    }
                    Ok(())
                },
                |slot, block_idx, valid_tokens, raw_bytes: &[u8]| {
                    let d = cow_dormant.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "restore_park_anchor cold park block {block_idx} without dormant executor"
                        ))
                    })?;
                    d.park_cow_cold_block(slot, block_idx, valid_tokens, raw_bytes)
                },
            )
        }

        pub(crate) fn export_snapshot(
            &self,
            stream: &DeviceStream,
            state: &State,
            dormant: Option<&StepDormantExecutor>,
            fed: usize,
        ) -> Result<StateSnapshot, EngError> {
            let shape = state.snapshot_shape();
            let mut data = crate::alloc_zeroed_bytes("cow_kv export_snapshot", shape.bytes(fed)?)?;
            let mut at = state.export_cuda_fixed_into(stream, &mut data)?;
            let pool = self.pool.borrow();
            for slot in 0..state.attention_slots() {
                let consumed = pool.read_layer_snapshot_tiered(
                    stream,
                    slot,
                    &self.handle,
                    fed,
                    &mut data[at..],
                    |block_idx| Self::cold_block_bytes(dormant, slot, block_idx),
                )?;
                at += consumed;
            }
            Self::check_export_len(&data, at)?;
            StateSnapshot::from_parts(shape, fed, data)
        }

        /// [`Self::export_snapshot`] through the page-locked slots of `stage`. Queues the runs on
        /// `stream` and copies them back in chunks while queueing later runs. Thus the host waits
        /// at the end of the export instead of once per run. The bytes are the same.
        pub(crate) fn export_snapshot_staged(
            &self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            stage: &mut SnapshotStage,
            state: &State,
            dormant: Option<&StepDormantExecutor>,
            fed: usize,
        ) -> Result<StateSnapshot, EngError> {
            let shape = state.snapshot_shape();
            let mut data = try_alloc_zeroed(shape.bytes(fed)?)?;
            let mut spans = state.fixed_snapshot_spans();
            let mut at = spans.iter().map(|span| span.len()).sum::<usize>();
            let pool = self.pool.borrow();
            for slot in 0..state.attention_slots() {
                let mut sink = SnapshotSpanSink {
                    spans: &mut spans,
                    data: &mut data,
                    base: at,
                };
                at += pool.read_layer_snapshot_tiered_with(
                    &mut sink,
                    slot,
                    &self.handle,
                    fed,
                    |block_idx| Self::cold_block_bytes(dormant, slot, block_idx),
                )?;
            }
            Self::check_export_len(&data, at)?;
            stage.export_spans(ctx, stream, &spans, &mut data)?;
            StateSnapshot::from_parts(shape, fed, data)
        }

        /// The packed bytes of evicted logical block `block_idx` of `slot`, for a snapshot export.
        fn cold_block_bytes(
            dormant: Option<&StepDormantExecutor>,
            slot: usize,
            block_idx: usize,
        ) -> Result<Vec<u8>, EngError> {
            let d = dormant.ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step cow export_snapshot encountered cold block {block_idx} without dormant executor"
                ))
            })?;
            d.read_cow_cold_block(slot, block_idx)
        }

        /// Fails for any export that did not place bytes in exactly all of `data`.
        fn check_export_len(data: &[u8], at: usize) -> Result<(), EngError> {
            if at != data.len() {
                return Err(EngError::Checkpoint(format!(
                    "step cow snapshot export byte mismatch: wrote {at} B, expected {} B",
                    data.len()
                )));
            }
            Ok(())
        }

        /// Restores a canonical [`StateSnapshot`] into DeltaNet `state` and `GpuKvBlockPool`. Pins
        /// matching full 128-token prefix blocks directly in GPU VRAM (zero H2D transfer, zero
        /// duplicate physical VRAM). Uploads ONLY DeltaNet + uncached KV suffix blocks. Publishes
        /// newly restored full blocks for subsequent followers.
        pub(crate) fn import_snapshot(
            &mut self,
            stream: &DeviceStream,
            state: &State,
            snap: &StateSnapshot,
            prompt_tokens: Option<&[u32]>,
            active_ns: [u8; 32],
        ) -> Result<usize, EngError> {
            let fed = snap.fed();
            if fed > state.rows() {
                return Err(EngError::ContextLimit(format!(
                    "step cow restore fed {fed} exceeds sequence capacity {}",
                    state.rows()
                )));
            }
            if snap.shape() != &state.snapshot_shape() {
                return Err(EngError::Checkpoint(
                    "step cow restore snapshot shape mismatch".into(),
                ));
            }
            let gpu_matched = self.attach_prefix_for_restore(
                stream,
                active_ns,
                prompt_tokens.unwrap_or(&[]),
                fed,
            )?;
            let mut at = state.import_cuda_fixed_from(stream, snap.buffer())?;
            {
                let pool = self.pool.borrow();
                for slot in 0..state.attention_slots() {
                    let consumed = pool.write_layer_snapshot(
                        stream,
                        slot,
                        &self.handle,
                        fed,
                        gpu_matched,
                        &snap.buffer()[at..],
                    )?;
                    at += consumed;
                }
            }
            if at != snap.buffer().len() {
                return Err(EngError::Checkpoint(format!(
                    "step cow snapshot import byte mismatch: read {at} B, snapshot {} B",
                    snap.buffer().len()
                )));
            }
            let pool_bt = self.pool.borrow().block_tokens();
            let full_fed = (fed / pool_bt) * pool_bt;
            if gpu_matched < full_fed
                && let Some(tokens) = prompt_tokens
                && tokens.len() >= fed
            {
                let _ = self
                    .pool
                    .borrow_mut()
                    .publish_full_blocks(&self.handle, &tokens[..fed]);
            }
            Ok(gpu_matched)
        }

        /// Restores a host snapshot through the active-host wave stager
        /// (`FIFI_ACTIVE_HOST_KV_STAGE=1`, default-off). Preserves the same prefix attach and block
        /// accounting as [`Self::import_snapshot`]. Stages each `<= 8`-block wave of the host
        /// snapshot payload through [`ActiveHostKvStagePool::stage_wave_async`] on the copy stream.
        /// Orders compute behind the wave with [`ActiveHostKvStagePool::begin_wave_compute`] /
        /// `end_wave_compute`. Copies the staged physical blocks into the sequence's private blocks
        /// with the existing `kv8_bt_copy_block` kernel. Batch-publishes the fixed-address block
        /// table (clearing stale tail entries) and fences the copy stream before returning.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn import_snapshot_staged(
            &mut self,
            ctx: &CudaContext,
            stream: &DeviceStream,
            state: &State,
            snap: &StateSnapshot,
            prompt_tokens: Option<&[u32]>,
            active_ns: [u8; 32],
        ) -> Result<usize, EngError> {
            let fed = snap.fed();
            if fed > state.rows() {
                return Err(EngError::ContextLimit(format!(
                    "step cow restore fed {fed} exceeds sequence capacity {}",
                    state.rows()
                )));
            }
            if snap.shape() != &state.snapshot_shape() {
                return Err(EngError::Checkpoint(
                    "step cow restore snapshot shape mismatch".into(),
                ));
            }
            let stage_rc = self.host_stage.as_ref().cloned().ok_or_else(|| {
                EngError::BadRequest("active_host_kv_stage: stager not armed".into())
            })?;
            let gpu_matched = self.attach_prefix_for_restore(
                stream,
                active_ns,
                prompt_tokens.unwrap_or(&[]),
                fed,
            )?;
            let at = state.import_cuda_fixed_from(stream, snap.buffer())?;
            if fed > 0 {
                let (num_layers, n_kv_head, head_dim, pool_bt) = {
                    let pool = self.pool.borrow();
                    let shape = pool.shape();
                    (
                        pool.num_layers(),
                        shape.n_kv_head,
                        shape.head_dim,
                        pool.block_tokens(),
                    )
                };
                let layer_bytes = staged_layer_snapshot_bytes(fed, n_kv_head, head_dim)?;
                let layers_bytes = num_layers.checked_mul(layer_bytes).ok_or_else(|| {
                    EngError::BadRequest(
                        "active_host_kv_stage: total snapshot bytes overflow".into(),
                    )
                })?;
                if at.checked_add(layers_bytes) != Some(snap.buffer().len()) {
                    return Err(EngError::Checkpoint(format!(
                        "step cow staged snapshot byte mismatch: at {at} + {layers_bytes} B, snapshot {} B",
                        snap.buffer().len()
                    )));
                }
                let skip_blocks = gpu_matched / pool_bt;
                let need_blocks = fed.div_ceil(pool_bt);
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let mut wave_start = skip_blocks;
                while wave_start < need_blocks {
                    let wave_end = (wave_start + ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS).min(need_blocks);
                    let target_blocks: Vec<u32> = {
                        let blocks = self.handle.host_blocks();
                        if wave_end > blocks.len() {
                            return Err(EngError::BadRequest(format!(
                                "active_host_kv_stage: wave {wave_start}..{wave_end} exceeds mapped blocks {}",
                                blocks.len()
                            )));
                        }
                        blocks[wave_start..wave_end].to_vec()
                    };
                    let wave_valid_tokens = (wave_end * pool_bt).min(fed) - wave_start * pool_bt;
                    let mut payloads: Vec<Vec<Vec<u8>>> = Vec::with_capacity(num_layers);
                    for layer_idx in 0..num_layers {
                        let layer_off = at + layer_idx * layer_bytes;
                        let layer_slice = &snap.buffer()[layer_off..layer_off + layer_bytes];
                        let mut blocks = Vec::with_capacity(wave_end - wave_start);
                        for b in wave_start..wave_end {
                            blocks.push(pack_staged_layer_block_payload_for(
                                layer_slice,
                                fed,
                                b,
                                n_kv_head,
                                head_dim,
                                pool_bt,
                            )?);
                        }
                        payloads.push(blocks);
                    }
                    let layer_views: Vec<Vec<&[u8]>> = payloads
                        .iter()
                        .map(|layer| layer.iter().map(Vec::as_slice).collect())
                        .collect();
                    let layer_refs: Vec<&[&[u8]]> = layer_views.iter().map(Vec::as_slice).collect();
                    let pool = self.pool.borrow();
                    let mut stage_guard = stage_rc.borrow_mut();
                    let stage_guard = &mut *stage_guard;
                    let stage = stage_guard.stage.as_mut().ok_or_else(|| {
                        EngError::BadRequest("active_host_kv_stage: stager released".into())
                    })?;
                    let wave = stage
                        .stage_wave_async(
                            ctx,
                            &stage_guard.copy_stream,
                            &pool,
                            &mut stage_guard.staging,
                            &layer_refs,
                            wave_valid_tokens,
                            &cancel,
                        )?
                        .ok_or_else(|| {
                            EngError::BadRequest("active_host_kv_stage: staging cancelled".into())
                        })?;
                    let copy_res = {
                        {
                            let _table = stage.begin_wave_compute(stream, wave)?;
                        }
                        let mut res = Ok(());
                        for (i, &dst_phys) in target_blocks.iter().enumerate() {
                            let src_phys = match stage.staged_phys_block(wave.slot_idx, i) {
                                Ok(p) => p,
                                Err(err) => {
                                    res = Err(err);
                                    break;
                                }
                            };
                            // Copy the whole staged block: its unused tail tokens are
                            // zero-padded by `pack_staged_layer_block_payload`, so a full
                            // 128-token copy clears stale destination tail data.
                            for layer_idx in 0..num_layers {
                                let copied = pool.layer_slab(layer_idx).and_then(|slab| {
                                    ctx.kv8_bt_copy_block(
                                        stream,
                                        Kv8BtCopyBlockCall {
                                            slab,
                                            src_block: src_phys,
                                            dst_block: dst_phys,
                                            valid_tokens: pool_bt,
                                        },
                                    )
                                });
                                if let Err(err) = copied {
                                    res = Err(err);
                                    break;
                                }
                            }
                            if res.is_err() {
                                break;
                            }
                        }
                        res
                    };
                    stage.end_wave_compute(stream, wave)?;
                    copy_res?;
                    wave_start = wave_end;
                }
            }
            GpuKvBlockPool::upload_dirty_tables_batched(stream, &mut [(&mut self.handle, 0)])?;
            let pool_bt = self.pool.borrow().block_tokens();
            let full_fed = (fed / pool_bt) * pool_bt;
            if gpu_matched < full_fed
                && let Some(tokens) = prompt_tokens
                && tokens.len() >= fed
            {
                let _ = self
                    .pool
                    .borrow_mut()
                    .publish_full_blocks(&self.handle, &tokens[..fed]);
            }
            // The D2D publication reads the staged slot physical blocks; ensure it completed
            // before the stager can reuse or release those blocks.
            stream.synchronize()?;
            Ok(gpu_matched)
        }
    }

    /// Machine-readable reason why `StepCowAttend::attend_hot_paged_or_fallback` fell back from
    /// tensor-core `attn_prefill_paged` to scalar `kv8_bt_prefill`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(usize)]
    pub(super) enum PagedTcFallbackReason {
        ExactMode = 0,
        UnsupportedSlabLayout = 1,
        UnsupportedGeom = 2,
        D128DeviceUnsupported = 3,
        PlanOrOverflow = 4,
        PartWorkspaceTooSmall = 5,
    }

    const PAGED_TC_FALLBACK_REASONS: usize = 6;
    static PAGED_TC_ROUTES: AtomicU64 = AtomicU64::new(0);
    static PAGED_TC_FALLBACKS: [AtomicU64; PAGED_TC_FALLBACK_REASONS] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];

    #[cfg(test)]
    pub(super) fn paged_tc_route_count() -> u64 {
        PAGED_TC_ROUTES.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn paged_tc_fallback_count(reason: PagedTcFallbackReason) -> u64 {
        PAGED_TC_FALLBACKS[reason as usize].load(Ordering::Relaxed)
    }

    /// Borrowed per-visit GPU CoW dispatch view carried inside [`attend::Q8Attend`].
    #[derive(Clone, Copy)]
    pub(crate) struct StepCowAttend<'a> {
        pub(crate) pool: &'a RefCell<GpuKvBlockPool>,
        pub(crate) handle: &'a GpuKvSequenceHandle,
        pub(crate) row_buf: &'a DeviceBuffer,
        pub(crate) params: &'a DeviceBuffer,
        pub(crate) p0: usize,
    }

    impl StepCowAttend<'_> {
        /// Single-row (graph-safe) or small-row rotary attention over `GpuKvBlockPool`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn rotary_row(
            self,
            io: &StepIo<'_, Cuda>,
            dims: attend::Dims,
            cache_slot: usize,
            cache_rows: usize,
            q8_cfg: attend::Q8Attend<'_, Cuda>,
            ld: usize,
            n: usize,
            has_gate: bool,
            proj: DeviceRange<'_>,
            norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
            inv_freq: Option<DeviceRange<'_>>,
            query: DeviceRange<'_>,
            part: &DeviceBuffer,
            attended: DeviceRange<'_>,
            pos: DeviceRange<'_>,
            status: DeviceRange<'_>,
        ) -> Result<(), EngError> {
            let tx = q8_cfg.kv_transform;
            if !has_gate && tx.uses_hadamard() {
                return Err(EngError::BadRequest(
                    "step cow hadamard KV transform requires gated attention projections".into(),
                ));
            }
            let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
            let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
            let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
            io.ctx.attn_prep_rows(
                io.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        n_rot: dims.rot_dims,
                        has_gate,
                        slot: SlotMode::Position,
                        rows: cache_rows,
                        ld,
                    },
                    rope: RopeParams {
                        eps: dims.eps,
                        rope_base: dims.freq_base,
                    },
                    admit_pos: 0,
                    proj,
                    norms,
                    k_rows,
                    v_rows,
                    q: query,
                    pos,
                    status,
                    inv_freq,
                },
            )?;
            hadamard::rotate_qkv_rows(
                io.ctx, io.stream, tx, cache_slot, n, hq, hkv, hd, query, k_rows, v_rows,
            )?;
            let pool = self.pool.borrow();
            let gated_proj = (has_gate && !tx.uses_hadamard()).then_some(proj);
            let has_cold = self.handle.has_cold_blocks();
            let sm_count = if n != 1 && !has_cold {
                io.ctx.device_multiprocessors()?
            } else {
                0
            };
            pool.with_leased_layer_slab(io.ctx, io.stream, cache_slot, |slab| {
                if n == 1 {
                    let bt_rows = io.ctx.kv8_bt_rows_prepopulated(
                        self.row_buf.range(0, KV8_BT_ROW_BYTES)?,
                        &[Kv8BtRow {
                            block_table: self.handle.device_table_range()?,
                            step: self.params.range(0, STEP_PARAMS_BYTES)?,
                            max_blocks: self.handle.max_blocks(),
                        }],
                    )?;
                    io.ctx.kv8_bt_append_multi(
                        io.stream,
                        Kv8BtAppendMultiCall {
                            slab,
                            k: k_rows,
                            v: v_rows,
                            rows: &bt_rows,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )?;
                    if !has_cold {
                        let split = AttnSplit {
                            max_splits: dims.row_splits,
                            min_keys: AttnSplit::Q8.min_keys,
                        };
                        io.ctx.kv8_bt_decode_multi(
                            io.stream,
                            Kv8BtDecodeMultiCall {
                                slab,
                                n_head: hq,
                                ld: if gated_proj.is_some() { ld } else { 0 },
                                split,
                                window: 0,
                                scale: dims.scale,
                                q: query,
                                proj: gated_proj,
                                rows: &bt_rows,
                                part: part.range(
                                    0,
                                    attn_q8_part_bytes_for(1, hq, hd, dims.row_splits)?,
                                )?,
                                out: attended,
                            },
                        )?;
                    }
                    Ok(())
                } else {
                    let bt = self.handle.device_table_range()?;
                    io.ctx.kv8_bt_chunk(
                        io.stream,
                        Kv8BtChunkCall {
                            slab,
                            k: k_rows,
                            v: v_rows,
                            block_table: bt,
                            status,
                            pos0: self.p0,
                            rows: n,
                            max_blocks: self.handle.max_blocks(),
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )?;
                    if !has_cold {
                        self.attend_hot_paged_or_fallback(
                            io, dims, slab, bt, status, gated_proj, ld, self.p0, n, query, part,
                            attended, sm_count,
                        )?;
                    }
                    Ok(())
                }
            })?;
            if has_cold {
                let (exec, _) = q8_cfg.dormant.ok_or_else(|| {
                    EngError::BadRequest(
                        "step cow rotary_row encountered cold blocks without dormant executor"
                            .into(),
                    )
                })?;
                exec.run_cow_tiered_attention(
                    io,
                    dims,
                    cache_slot,
                    &pool,
                    self.handle,
                    ld,
                    n,
                    self.p0,
                    gated_proj.is_some(),
                    proj,
                    query,
                    part,
                    attended,
                )?;
            }
            hadamard::finish_attn_out(
                io.ctx, io.stream, tx, cache_slot, n, hq, hd, ld, attended, proj,
            )
        }

        /// Shared hot-slab causal attention helper for `rotary_row` (`n >= 2`) and `rotary_chunk`
        /// (`n >= 1`). On admission, dispatches tensor-core MMA `attn_prefill_paged` supporting
        /// strided `HeadMajor` VMM slabs via `kv8_slab_views`. Supports `G in {4,8,16}` at `D=128`
        /// and `G in {4,8}` at `D=256`. Records every route and fallback reason.
        #[allow(clippy::too_many_arguments)]
        fn attend_hot_paged_or_fallback(
            &self,
            io: &StepIo<'_, Cuda>,
            dims: attend::Dims,
            slab: Kv8BtSlab<'_>,
            bt: DeviceRange<'_>,
            status: DeviceRange<'_>,
            gated_proj: Option<DeviceRange<'_>>,
            ld: usize,
            p0: usize,
            n: usize,
            query: DeviceRange<'_>,
            part: &DeviceBuffer,
            attended: DeviceRange<'_>,
            sm_count: usize,
        ) -> Result<(), EngError> {
            let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
            let fallback_reason = if io.exact {
                Some(PagedTcFallbackReason::ExactMode)
            } else if slab.shape.layout != Kv8BtSlabLayout::HeadMajor {
                Some(PagedTcFallbackReason::UnsupportedSlabLayout)
            } else if slab.shape.block_tokens != KV8_BT_BLOCK_TOKENS
                || !((hd == 128 || hd == 256)
                    && crate::kernels::cuda::resident::kv8_block_table::kv8_bt_supports_attn_geom(
                        hq, hkv, hd,
                    ))
            {
                Some(PagedTcFallbackReason::UnsupportedGeom)
            } else if hd == 128
                && !io
                    .ctx
                    .attn_prefill_d128_paged_supported(hq / hkv, true)
                    .unwrap_or(false)
            {
                Some(PagedTcFallbackReason::D128DeviceUnsupported)
            } else {
                None
            };
            if fallback_reason.is_none() && n >= 1 {
                let geom = CpfAttnGeometry {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                };
                match p0
                    .checked_add(n)
                    .and_then(|kv_end| cpf_attn_launch_plan(geom, kv_end, 0, sm_count).ok())
                    .and_then(|plan| cpf_attn_part_bytes(geom, plan).ok().map(|b| (plan, b)))
                {
                    None => {
                        PAGED_TC_FALLBACKS[PagedTcFallbackReason::PlanOrOverflow as usize]
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Some((_, part_bytes)) if part_bytes > part.bytes() => {
                        PAGED_TC_FALLBACKS[PagedTcFallbackReason::PartWorkspaceTooSmall as usize]
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Some((plan, part_bytes)) => {
                        let views = kv8_slab_views(slab)?;
                        let cells = slab.shape.total_blocks * slab.shape.block_tokens;
                        io.ctx.attn_prefill_paged(
                            io.stream,
                            AttnPrefillCall {
                                storage: views[0].layout.storage,
                                kv_views: Some(views),
                                shape: AttnPrefillShape {
                                    m: n,
                                    n_head: hq,
                                    n_kv_head: hkv,
                                    head_dim: hd,
                                    cache_rows: cells,
                                    ld: if gated_proj.is_some() { ld } else { 0 },
                                    p0: i64::try_from(p0).map_err(|_| {
                                        EngError::BadRequest(
                                            "step cow paged prefill p0 overflows".to_owned(),
                                        )
                                    })?,
                                },
                                span: CpfAttnSpan::FULL,
                                split: CpfAttnSplit {
                                    max_splits: plan.max_splits,
                                    min_keys: plan.min_keys,
                                },
                                q_tile: CPF_ATTN_Q_TILE,
                                scale: dims.scale,
                                q: query,
                                proj: gated_proj,
                                sinks: None,
                                k_cache: views[0].payload,
                                v_cache: views[1].payload,
                                part: part.range(0, part_bytes)?,
                                out: attended,
                                status: Some(status),
                            },
                            AttnBlockTable {
                                block_table: bt,
                                max_blocks: self.handle.max_blocks(),
                            },
                        )?;
                        PAGED_TC_ROUTES.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                }
            } else if let Some(reason) = fallback_reason {
                PAGED_TC_FALLBACKS[reason as usize].fetch_add(1, Ordering::Relaxed);
            }
            io.ctx.kv8_bt_prefill(
                io.stream,
                Kv8BtPrefillCall {
                    slab,
                    n_head: hq,
                    ld: if gated_proj.is_some() { ld } else { 0 },
                    pos0: p0,
                    rows: n,
                    max_blocks: self.handle.max_blocks(),
                    window: 0,
                    scale: dims.scale,
                    q: query,
                    proj: gated_proj,
                    block_table: bt,
                    out: attended,
                },
            )
        }

        /// Multi-row causal prefill attention over `GpuKvBlockPool`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn rotary_chunk(
            self,
            io: &StepIo<'_, Cuda>,
            dims: attend::Dims,
            cache_slot: usize,
            cache_rows: usize,
            q8_cfg: attend::Q8Attend<'_, Cuda>,
            ld: usize,
            n: usize,
            p0: usize,
            has_gate: bool,
            proj: DeviceRange<'_>,
            norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
            inv_freq: Option<DeviceRange<'_>>,
            query: DeviceRange<'_>,
            part: &DeviceBuffer,
            attended: DeviceRange<'_>,
            sm_count: usize,
        ) -> Result<(), EngError> {
            let tx = q8_cfg.kv_transform;
            if !has_gate && tx.uses_hadamard() {
                return Err(EngError::BadRequest(
                    "step cow hadamard KV transform requires gated attention projections".into(),
                ));
            }
            let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
            let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
            let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
            io.ctx.attn_prep_chunk(
                io.stream,
                AttnPrepChunkCall {
                    shape: AttnPrepChunkShape {
                        m: n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        n_rot: dims.rot_dims,
                        has_gate,
                        slot: SlotMode::Position,
                        rows: cache_rows,
                        ld,
                        p0: p0 as i64,
                    },
                    rope: RopeParams {
                        eps: dims.eps,
                        rope_base: dims.freq_base,
                    },
                    proj,
                    norms,
                    q: query,
                    mode: PrepChunkMode::RowsOut { k_rows, v_rows },
                    status: None,
                    inv_freq,
                },
            )?;
            hadamard::rotate_qkv_rows(
                io.ctx, io.stream, tx, cache_slot, n, hq, hkv, hd, query, k_rows, v_rows,
            )?;
            let pool = self.pool.borrow();
            let bt = self.handle.device_table_range()?;
            let status = self.params.range(OFFSET_STATUS, 4)?;
            let gated_proj = (has_gate && !tx.uses_hadamard()).then_some(proj);
            let has_cold = self.handle.has_cold_blocks();
            pool.with_leased_layer_slab(io.ctx, io.stream, cache_slot, |slab| {
                io.ctx.kv8_bt_chunk(
                    io.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: k_rows,
                        v: v_rows,
                        block_table: bt,
                        status,
                        pos0: p0,
                        rows: n,
                        max_blocks: self.handle.max_blocks(),
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )?;
                if !has_cold {
                    self.attend_hot_paged_or_fallback(
                        io, dims, slab, bt, status, gated_proj, ld, p0, n, query, part, attended,
                        sm_count,
                    )?;
                }
                Ok(())
            })?;
            if has_cold {
                let (exec, _) = q8_cfg.dormant.ok_or_else(|| {
                    EngError::BadRequest(
                        "step cow rotary_chunk encountered cold blocks without dormant executor"
                            .into(),
                    )
                })?;
                exec.run_cow_tiered_attention(
                    io,
                    dims,
                    cache_slot,
                    &pool,
                    self.handle,
                    ld,
                    n,
                    p0,
                    gated_proj.is_some(),
                    proj,
                    query,
                    part,
                    attended,
                )?;
            }
            hadamard::finish_attn_out(
                io.ctx, io.stream, tx, cache_slot, n, hq, hd, ld, attended, proj,
            )
        }
    }

    /// Dispatches batched multi-row decode append + attention over a shared [`GpuKvBlockPool`] slab
    /// for `n` concurrent `LoopPart`s, preserving exact Hadamard KV invariance. Routes to two-stage
    /// shared-prefix cascade attention for active [`StepCowPool::cascade_policy`] on
    /// `(n, cascade_shared_prefix)` with a common physical block prefix. That policy is automatic
    /// on discrete `sm_86`/`sm_89` above the measured crossover, or opt-in via
    /// `FIFI_HONEYCOMB_CASCADE_ATTN=1`. Uses the FA2 Tensor-Core prefix producer for active
    /// `FIFI_HONEYCOMB_CASCADE_TC` on a supported `(D=256, G=8)` or `(D=128, G in {4, 8, 16})`
    /// `HeadMajor` slab. That producer is automatic on discrete `sm_86` for `(D=256, G=8)`
    /// and opt-in elsewhere.
    #[allow(clippy::too_many_arguments)]
    fn multi_row_attend_cow(
        ctx: &CudaContext,
        stream: &DeviceStream,
        cow_pool: &StepCowPool,
        tx: KvTransformMeta,
        slot: usize,
        n: usize,
        row_splits: usize,
        scale: f32,
        [hq, hkv, hd, ld]: [usize; 4],
        [query, k_rows, v_rows, proj, attended]: [DeviceRange<'_>; 5],
        part: &DeviceBuffer,
        bt_rows: &Kv8BtRows<'_>,
        cascade_shared_prefix: usize,
        cascade_prefix_bt: Option<AttnBlockTable<'_>>,
    ) -> Result<(), EngError> {
        hadamard::rotate_qkv_rows(ctx, stream, tx, slot, n, hq, hkv, hd, query, k_rows, v_rows)?;
        cow_pool.ensure_l2_window(ctx, stream, slot)?;
        let pool_rc = cow_pool.pool_rc();
        let pool_guard = pool_rc.borrow();
        let gated_proj = (!tx.uses_hadamard()).then_some(proj);
        let pre_buf_guard = cow_pool.cascade_prefix_part.borrow();
        let mut used_tc = false;
        let used_cascade = pool_guard.with_leased_layer_slab(ctx, stream, slot, |slab| {
            ctx.kv8_bt_append_multi(
                stream,
                Kv8BtAppendMultiCall {
                    slab,
                    k: k_rows,
                    v: v_rows,
                    rows: bt_rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )?;
            let call = Kv8BtDecodeMultiCall {
                slab,
                n_head: hq,
                ld: if gated_proj.is_some() { ld } else { 0 },
                split: AttnSplit {
                    max_splits: row_splits,
                    min_keys: AttnSplit::Q8.min_keys,
                },
                window: 0,
                scale,
                q: query,
                proj: gated_proj,
                rows: bt_rows,
                part: part.range(0, attn_q8_part_bytes_for(n, hq, hd, row_splits)?)?,
                out: attended,
            };
            if row_splits >= 2
                && cow_pool.cascade_policy().should_dispatch_for(
                    n,
                    cascade_shared_prefix,
                    cow_pool.block_tokens(),
                )
            {
                if let (Some(prefix_bt), Some(pre_buf)) =
                    (cascade_prefix_bt, pre_buf_guard.as_ref())
                    && cow_pool.cascade_tc_eligible(
                        slab.shape.layout,
                        slab.shape.total_blocks,
                        [hq, hkv, hd],
                        cascade_shared_prefix,
                        n,
                    )
                {
                    let n_pre =
                        cascade_tc_prefix_splits(row_splits, cow_pool.cascade_tc_sm_count, hkv);
                    if let Some(pre_bytes) = cascade_tc_prefix_part_bytes(n, hq, hkv, hd, n_pre)
                        && pre_bytes <= CPF_ATTN_PART_CAP
                        && pre_bytes <= pre_buf.bytes()
                    {
                        let views = kv8_slab_views(slab)?;
                        let pre_range = pre_buf.range(0, pre_bytes)?;
                        ctx.attn_prefill_cascade_prefix_paged(
                            stream,
                            AttnPrefillCall {
                                storage: views[0].layout.storage,
                                kv_views: Some(views),
                                shape: AttnPrefillShape {
                                    p0: 0,
                                    m: n,
                                    n_head: hq,
                                    n_kv_head: hkv,
                                    head_dim: hd,
                                    cache_rows: slab.shape.total_blocks * slab.shape.block_tokens,
                                    ld: 0,
                                },
                                span: CpfAttnSpan::FULL,
                                split: CpfAttnSplit {
                                    max_splits: n_pre,
                                    min_keys: CASCADE_TC_PREFIX_MIN_KEYS,
                                },
                                q_tile: CPF_ATTN_Q_TILE,
                                scale,
                                q: query,
                                proj: None,
                                sinks: None,
                                k_cache: views[0].payload,
                                v_cache: views[1].payload,
                                part: pre_range,
                                out: attended,
                                status: None,
                            },
                            prefix_bt,
                            cascade_shared_prefix,
                        )?;
                        ctx.kv8_bt_cascade_suffix_combine(
                            stream,
                            call,
                            cascade_shared_prefix,
                            pre_range,
                            n_pre,
                            CASCADE_TC_PREFIX_MIN_KEYS,
                        )?;
                        used_tc = true;
                        return Ok(true);
                    }
                }
                ctx.kv8_bt_cascade_decode_multi(stream, call, cascade_shared_prefix)?;
                Ok(true)
            } else {
                ctx.kv8_bt_decode_multi(stream, call)?;
                Ok(false)
            }
        })?;
        drop(pre_buf_guard);
        if used_tc {
            cow_pool.record_cascade_tc_dispatch(n, cascade_shared_prefix);
        } else if used_cascade {
            cow_pool.record_cascade_dispatch(n, cascade_shared_prefix);
        }
        hadamard::finish_attn_out(ctx, stream, tx, slot, n, hq, hd, ld, attended, proj)
    }

    /// Dispatches batched multi-row decode append + attention over either the shared GPU CoW
    /// [`GpuKvBlockPool`] slab or contiguous per-part KV tables.
    /// Batched pooled-window decode over genuine packed KV caches via `slot_table`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multi_row_attend_packed_slots(
        ctx: &CudaContext,
        stream: &DeviceStream,
        kv_pair: crate::family::kv_format::KvPlanePair,
        tx: KvTransformMeta,
        slot: usize,
        n: usize,
        row_splits: usize,
        scale: f32,
        dims: [usize; 4],
        bufs: [DeviceRange<'_>; 5],
        part: &DeviceBuffer,
        slot_table: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::kv_packed_attn::{
            AttnPackedDecodeSlotsCall, HADAMARD_SKIP_SEED, KvPackedPackSlotsCall,
            attn_packed_part_bytes_for, pair_modes,
        };
        let [hq, hkv, hd, ld] = dims;
        let [query, k_rows, v_rows, proj, attended_f32] = bufs;
        let (k_mode, v_mode) = pair_modes(kv_pair)?;
        let sign_seed = if tx.uses_hadamard() {
            tx.layer_seed(slot)
        } else {
            HADAMARD_SKIP_SEED
        };
        let sink_tokens = if tx.preserves_f16_sinks() {
            tx.sink_tokens()
        } else {
            0
        };
        ctx.kv_packed_pack_slots(
            stream,
            KvPackedPackSlotsCall {
                k: k_rows,
                v: v_rows,
                slot_table,
                k_mode,
                v_mode,
                sign_seed,
                rows: n,
                n_kv_head: hkv,
                head_dim: hd,
                sink_tokens,
            },
        )?;
        let per_split = attn_packed_part_bytes_for(n, hq, 1, hd)?;
        let fits = part.bytes().checked_div(per_split).unwrap_or(1).max(1);
        let splits = row_splits.min(fits).clamp(1, 128);
        let part_bytes = attn_packed_part_bytes_for(n, hq, splits, hd)?;
        ctx.attn_packed_decode_slots(
            stream,
            AttnPackedDecodeSlotsCall {
                q: query,
                slot_table,
                part: part.range(0, part_bytes)?,
                out: attended_f32,
                proj: Some(proj),
                learned_sinks: None,
                k_mode,
                v_mode,
                sign_seed,
                scale,
                m: n,
                ld,
                n_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                splits,
                sink_tokens,
                apply_inverse_out: true,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multi_row_attend_dispatch(
        ctx: &CudaContext,
        stream: &DeviceStream,
        visit_spec: Option<super::super::state::VisitStateSpec>,
        q8_kv: bool,
        kv_pair: Option<crate::family::kv_format::KvPlanePair>,
        packed_slots: Option<&[DeviceRange<'_>]>,
        cow_pool: Option<&StepCowPool>,
        bt_rows: Option<&Kv8BtRows<'_>>,
        cascade_shared_prefix: usize,
        cascade_prefix_bt: Option<AttnBlockTable<'_>>,
        tx: KvTransformMeta,
        slot: usize,
        window: usize,
        ring: usize,
        n: usize,
        row_splits: usize,
        short_rows: bool,
        scale: f32,
        dims: [usize; 4],
        bufs: [DeviceRange<'_>; 5],
        part: &DeviceBuffer,
        kv_table: &KvRows<'_>,
    ) -> Result<(), EngError> {
        let (q8_kv, kv_pair, tx) = super::resolve_window_visit_kv(visit_spec, q8_kv, kv_pair, tx);
        if window != 0 && (packed_slots.is_some() || cow_pool.is_some()) {
            return Err(EngError::BadRequest(
                "batched window sliding attention requires the conventional cache".into(),
            ));
        }
        if let (Some(pair), Some(tables)) = (
            kv_pair.filter(|&p| crate::family::step::is_packed_kv_pair(p)),
            packed_slots,
        ) {
            let slot_table = *tables.get(slot).ok_or_else(|| {
                EngError::BadRequest(format!("missing packed slot table for slot {slot}"))
            })?;
            return multi_row_attend_packed_slots(
                ctx, stream, pair, tx, slot, n, row_splits, scale, dims, bufs, part, slot_table,
            );
        }
        if let (Some(pool), Some(bt)) = (cow_pool, bt_rows) {
            multi_row_attend_cow(
                ctx,
                stream,
                pool,
                tx,
                slot,
                n,
                row_splits,
                scale,
                dims,
                bufs,
                part,
                bt,
                cascade_shared_prefix,
                cascade_prefix_bt,
            )
        } else {
            hadamard::multi_row_attend(
                ctx, stream, q8_kv, tx, slot, window, ring, n, row_splits, short_rows, scale, dims,
                bufs, part, kv_table,
            )
        }
    }

    /// Allocates one sequence part's [`State`] paired with its optional [`StepCowPart`]. Uses
    /// external-KV for active `cow_pool`, bounded planes for `bounded_kv_rows`, elastic VMM F16 for
    /// provided `vmm_f16`, or owned conventional planes otherwise.
    pub(crate) fn alloc_step_part_state(
        cow_pool: Option<&StepCowPool>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layout: &StepStateLayout,
        params: &DeviceBuffer,
        vmm_f16: Option<(&Arc<ResourceLedger>, &'static str, usize, VmmSwitchConfig)>,
        bounded_kv_rows: Option<usize>,
    ) -> Result<(State, Option<StepCowPart>), EngError> {
        if let Some(pool) = cow_pool {
            Ok((
                State::from_layout_external_kv(&Zeroed(OnDevice(ctx)), layout)?,
                Some(pool.new_part(ctx, stream, params)?),
            ))
        } else if let Some(rows) = bounded_kv_rows {
            Ok((
                State::from_layout_bounded_kv(&Zeroed(OnDevice(ctx)), layout, rows)?,
                None,
            ))
        } else if let Some((ledger, family, max_rows, switch_cfg)) = vmm_f16
            && switch_cfg.enabled
        {
            let owner_label = format!("{family}.vmm_f16_part");
            let owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, &owner_label);
            let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::GlobalKv);
            let (state, _decision) =
                State::from_layout_vmm_f16(ctx, hooks, layout, max_rows, switch_cfg, 1)?;
            Ok((state, None))
        } else {
            Ok((State::from_layout(&Zeroed(OnDevice(ctx)), layout)?, None))
        }
    }

    /// Exports one `LoopStep` sequence's snapshot via GPU CoW, dormant-aware staged DMA, or direct
    /// synchronous DMA. A dormant executor that latched a fault refuses the export ahead of every
    /// read.
    pub(crate) fn export_step_snapshot(
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        dormant: Option<&StepDormantExecutor>,
        active_cow: Option<&StepCowPart>,
        stage_owner: &AsyncStageOwner,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        // Ask ahead of the cold-block reads and of the `ensure_hot_through_state` promotion, so
        // a latched executor exports no snapshot.
        if let Some(d) = dormant {
            d.check_latched()?;
        }
        if state.is_derived_ring() {
            return Err(EngError::BadRequest(
                "prefix snapshot export is not yet supported for derived-ring KV backing".into(),
            ));
        }
        // A bounded plane pair holds the pool's rows only, so a dense export of `fed` rows reads
        // past the plane.
        if state.bounded_kv_rows().is_some() {
            return Err(EngError::BadRequest(
                "prefix snapshot export is not supported for bounded hot-pool KV planes".into(),
            ));
        }
        if let Some(cow) = active_cow {
            if let Some(res) = stage_owner.with_stage(ctx, |stage| {
                cow.export_snapshot_staged(ctx, stream, stage, state, dormant, fed)
            }) {
                return res;
            }
            return cow.export_snapshot(stream, state, dormant, fed);
        }
        if let Some(d) = dormant {
            if d.is_compacted() {
                return Err(EngError::BadRequest(
                    "prefix snapshot export is not supported while dormant KV pool is compacted"
                        .into(),
                ));
            }
            if fed > 0 {
                d.ensure_hot_through_state(ctx, stream, state, fed)?;
            }
        }
        if let Some(res) = stage_owner.with_stage(ctx, |stage| {
            state.export_cuda_snapshot_staged(ctx, stream, stage, fed)
        }) {
            return res;
        }
        state.export_cuda_snapshot(stream, fed)
    }

    /// Restores one `LoopStep` sequence's snapshot via GPU CoW, dormant-aware staged DMA,
    /// or direct synchronous DMA. Returns `true` for snapshots requiring the caller to forget
    /// dormant causal records. A dormant executor that latched a fault refuses the import ahead
    /// of every write.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn import_step_snapshot(
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        dormant: Option<&StepDormantExecutor>,
        cow_pool: Option<&StepCowPool>,
        active_cow: Option<&mut StepCowPart>,
        stage_owner: &AsyncStageOwner,
        snap: &StateSnapshot,
        tokens: Option<&[u32]>,
    ) -> Result<bool, EngError> {
        // Ask ahead of the block table, plane and chain-atom writes, so a latched executor
        // imports no snapshot.
        if let Some(d) = dormant {
            d.check_latched()?;
        }
        if state.is_derived_ring() {
            return Err(EngError::BadRequest(
                "prefix snapshot import is not yet supported for derived-ring KV backing".into(),
            ));
        }
        // A bounded plane pair holds the pool's rows only, so a dense import writes past the plane.
        if state.bounded_kv_rows().is_some() {
            return Err(EngError::BadRequest(
                "prefix snapshot import is not supported for bounded hot-pool KV planes".into(),
            ));
        }
        if let (Some(pool), Some(cow)) = (cow_pool, active_cow) {
            if let Some(d) = dormant
                && d.is_cow_backed()
            {
                if snap.fed() > 0 && !tokens.is_some_and(|t| t.len() >= snap.fed()) {
                    return Err(EngError::BadRequest(
                        "step cow snapshot import with dormant recall requires prompt_tokens covering fed".into(),
                    ));
                }
                let need_blocks = snap.fed().div_ceil(pool.block_tokens());
                let max_usable = pool.pool_rc().borrow().max_blocks().saturating_sub(1);
                if need_blocks > max_usable {
                    return Err(EngError::ContextLimit(format!(
                        "step cow snapshot import requires {need_blocks} hot blocks > max usable {max_usable}"
                    )));
                }
            }
            let gpu_matched = if cow.host_stage.is_some() {
                cow.import_snapshot_staged(
                    ctx,
                    stream,
                    state,
                    snap,
                    tokens,
                    pool.active_namespace(),
                )?
            } else {
                cow.import_snapshot(stream, state, snap, tokens, pool.active_namespace())?
            };
            if let Some(d) = dormant
                && d.is_cow_backed()
            {
                d.note_imported_snapshot(ctx, stream, state, tokens, snap.fed())?;
                let _ = cow.evict_watermark_if_needed(ctx, stream, snap.fed(), Some(d))?;
            }
            if gpu_matched > 0 {
                let st = pool.pool_rc().borrow().stats();
                let acct = pool.accounting(
                    st.in_use_blocks
                        .saturating_mul(pool.block_tokens())
                        .saturating_add(gpu_matched),
                );
                let _ = acct.can_admit_cow_mutation(0);
                eprintln!(
                    "step cow: pinned {gpu_matched} tok in VRAM (dedup_blocks={}, vram_saved={:.2} MiB, in_use={}/{}, hits={}, h2d_saved={:.2} MiB, cow_copies={})",
                    acct.deduplicated_blocks(),
                    acct.physical_vram_saved_bytes() as f64 / (1024.0 * 1024.0),
                    acct.physical_in_use_blocks,
                    acct.usable_blocks,
                    st.attach_hits,
                    st.h2d_bytes_saved_total as f64 / (1024.0 * 1024.0),
                    st.cow_copies_total,
                );
            }
            return Ok(dormant.is_some_and(StepDormantExecutor::is_cow_backed));
        }
        if let Some(d) = dormant
            && d.is_compacted()
        {
            d.reset(ctx, stream, state)?;
        }
        if let Some(res) = stage_owner.with_stage(ctx, |stage| {
            state.import_cuda_snapshot_staged(ctx, stream, stage, snap)
        }) {
            res?;
        } else {
            state.import_cuda_snapshot(stream, snap)?;
        }
        if let Some(d) = dormant {
            d.note_imported_snapshot(ctx, stream, state, tokens, snap.fed())?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Ensures `[start..end)` is writable on an optional `StepCowPart` with dormant eviction,
    /// returning `Ok(true)` iff any block was evicted to cold tiers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_cow_writable_opt(
        pool: Option<&StepCowPool>,
        cow: Option<&mut StepCowPart>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        start: usize,
        end: usize,
        dormant: Option<&StepDormantExecutor>,
    ) -> Result<bool, EngError> {
        let (Some(pool), Some(cow)) = (pool, cow) else {
            return Ok(false);
        };
        cow.ensure_writable_with_dormant(ctx, stream, start, end, pool.active_namespace(), dormant)
    }

    /// Returns `(reclaimable_blocks, per_session_target_blocks, block_tokens)` for an active
    /// `StepCowPool`. `PooledSessions` uses this to reclaim `warm_idle` sessions into Honeycomb
    /// RAM/NVMe before physical CoW pool exhaustion. Idle `PrefixBlockCache` chains or unmapped
    /// elastic VMM capacity satisfying the allocation prevent over-eviction.
    pub(crate) fn step_cow_block_headroom(
        cow_pool: Option<&StepCowPool>,
        dormant: Option<&StepDormantExecutor>,
    ) -> Option<(usize, usize, usize)> {
        let pool = cow_pool?;
        let inner = pool.pool.borrow();
        let avail = inner.reclaimable_blocks();
        let usable = inner.effective_usable_blocks();
        let target = dormant
            .filter(|d| d.is_cow_backed())
            .and_then(StepDormantExecutor::hot_pool_blocks)
            .map_or(usable, |hot| hot.min(usable));
        Some((avail, target, pool.block_tokens()))
    }

    /// Enforces the dormant high-to-low watermark on an optional `StepCowPart`, returning
    /// `Ok(true)` iff any block was evicted to cold tiers.
    pub(crate) fn evict_cow_watermark_opt(
        cow: Option<&mut StepCowPart>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        visible_end: usize,
        dormant: Option<&StepDormantExecutor>,
    ) -> Result<bool, EngError> {
        let Some(cow) = cow else {
            return Ok(false);
        };
        cow.evict_watermark_if_needed(ctx, stream, visible_end, dormant)
    }

    fn window_batch_layers_ok(
        layers: &[crate::family::step::recipe::Layer],
        allow_unnormed: bool,
    ) -> bool {
        use crate::family::step::attend;
        use crate::family::step::recipe::{Mixer, Site};
        layers.iter().all(|l| {
            matches!(l.site, Site::Plain | Site::PostNorm { .. })
                && match &l.mixer {
                    Mixer::Attend {
                        scoring: attend::Scoring::Rotary { norms, sinks, .. },
                        ..
                    } => (*norms || allow_unnormed) && sinks.is_none(),
                    Mixer::Attend {
                        scoring: attend::Scoring::Sparse { attend, .. },
                        ..
                    } => matches!(
                        attend.as_ref(),
                        attend::Scoring::Rotary {
                            norms: true,
                            sinks: None,
                            ..
                        }
                    ),
                    Mixer::Delta { .. } | Mixer::None => true,
                    Mixer::Mamba { .. } | Mixer::Attend { .. } => false,
                }
        })
    }

    fn sparse_window_geometry_ok(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
        use crate::kernels::cuda::resident::qsa_attn::{
            QSA_ATTN_HEAD, QSA_ATTN_MAX_GROUP, QSA_ATTN_MAX_KV_HEADS,
        };
        head_dim == QSA_ATTN_HEAD
            && (1..=QSA_ATTN_MAX_KV_HEADS).contains(&kv_heads)
            && heads >= kv_heads
            && heads.is_multiple_of(kv_heads)
            && heads / kv_heads <= QSA_ATTN_MAX_GROUP
    }

    fn window_batch_layer_kinds(layers: &[crate::family::step::recipe::Layer]) -> (bool, bool) {
        use crate::family::step::attend;
        use crate::family::step::recipe::Mixer;
        let mut has_dense = false;
        let mut has_sparse = false;
        for layer in layers {
            match &layer.mixer {
                Mixer::Attend {
                    scoring: attend::Scoring::Rotary { .. },
                    ..
                } => has_dense = true,
                Mixer::Attend {
                    scoring: attend::Scoring::Sparse { .. },
                    ..
                } => has_sparse = true,
                _ => {}
            }
        }
        (has_dense, has_sparse)
    }

    fn sparse_window_caps_ok(
        spec: &StepPlanSpec,
        dims: [usize; 5],
        q8_kv: bool,
        packed: bool,
        kv_transform: KvTransformMeta,
        cow_pool: Option<&StepCowPool>,
        dormant: Option<&StepDormantExecutor>,
    ) -> bool {
        let [heads, kv_heads, head_dim, _, _] = dims;
        sparse_window_geometry_ok(heads, kv_heads, head_dim)
            && !q8_kv
            && !packed
            && !spec.has_sliding_windows()
            && cow_pool.is_none()
            && dormant.is_none()
            && kv_transform.is_none()
            && spec.indexer.is_some()
    }

    fn window_batch_geometry_ok(
        spec: &StepPlanSpec,
        dims: [usize; 5],
        q8_kv: bool,
        packed: bool,
    ) -> bool {
        let [heads, kv_heads, head_dim, delta_k_dim, delta_v_dim] = dims;
        let gqa_ok = heads == kv_heads * 8
            || (heads == kv_heads * 16 && head_dim == 128)
            || ((q8_kv || packed) && heads == kv_heads * 4);
        (head_dim == 128 || head_dim == 256)
            && gqa_ok
            && (spec.delta_slots == 0 || (delta_k_dim == 128 && delta_v_dim == 128))
    }

    /// Shared batched-window eligibility predicate for `LoopStep` across layer mixers, geometry,
    /// KV format, transform, GPU CoW, and dormant KV recall capabilities.
    /// `dims = [heads, kv_heads, head_dim, delta_k_dim, delta_v_dim]`,
    /// `flags = [q8_kv, batched_window, dq, exact_chunks, has_gate, allow_unnormed]`.
    pub(crate) fn step_can_batch_window_caps(
        spec: &StepPlanSpec,
        layers: &[crate::family::step::recipe::Layer],
        dims: [usize; 5],
        flags: [bool; 6],
        kv_transform: KvTransformMeta,
        cow_pool: Option<&StepCowPool>,
        dormant: Option<&StepDormantExecutor>,
    ) -> bool {
        let [
            q8_kv,
            batched_window,
            dq,
            exact_chunks,
            has_gate,
            allow_unnormed,
        ] = flags;
        let [_, _, _, delta_k_dim, delta_v_dim] = dims;
        let (has_dense_rotary, has_sparse) = window_batch_layer_kinds(layers);
        let packed = spec
            .kv_pair
            .is_some_and(crate::family::step::is_packed_kv_pair);
        let delta_ok = spec.delta_slots == 0 || (delta_k_dim == 128 && delta_v_dim == 128);
        let dense_ok = !has_dense_rotary || window_batch_geometry_ok(spec, dims, q8_kv, packed);
        let sparse_ok = !has_sparse
            || sparse_window_caps_ok(spec, dims, q8_kv, packed, kv_transform, cow_pool, dormant);
        let tx_ok = if packed {
            cow_pool.is_none() && dormant.is_none()
        } else {
            kv_transform.is_none() || kv_transform.uses_fused_kv8()
        };
        let sliding = spec.has_sliding_windows();
        has_gate
            && window_batch_layers_ok(layers, allow_unnormed)
            && batched_window
            && !dormant.is_some_and(StepDormantExecutor::is_cow_backed)
            && (!sliding || (cow_pool.is_none() && !packed && dormant.is_none()))
            && spec.visit_kv_pairs.is_none()
            && !dq
            && !exact_chunks
            && tx_ok
            && delta_ok
            && dense_ok
            && sparse_ok
    }

    /// Binds GGUF identity into optional GPU CoW pool and dormant recall executor.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_step_gguf_identity(
        cow_pool: Option<&StepCowPool>,
        dormant: Option<&StepDormantExecutor>,
        spec: &mut StepPlanSpec,
        hidden: usize,
        vocab: usize,
        h: &crate::weights::GgufHeader,
        row_splits: usize,
        dq: bool,
        exact_chunks: bool,
        card: bool,
    ) -> Result<(), EngError> {
        if let Some(cow) = cow_pool {
            cow.bind_gguf_identity(hidden, vocab, h, row_splits, dq, exact_chunks);
        }
        spec.sync_gguf_identity(dormant, h, card)
    }

    /// Runs post-decode dormant bookkeeping. For unified GPU CoW + dormant with `pos + 1`
    /// completing a block boundary, evicts excess hot blocks above the watermark. Returns `true`
    /// to signal that CUDA graph records should be invalidated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn after_decode_cow_dormant_opt(
        cow: Option<&mut StepCowPart>,
        dormant: Option<&StepDormantExecutor>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        pos: usize,
    ) -> Result<bool, EngError> {
        let Some(d) = dormant else {
            return Ok(false);
        };
        d.after_decode_step(ctx, stream, state, pos)?;
        if d.is_cow_backed() && (pos + 1).is_multiple_of(d.block_tokens()) {
            return evict_cow_watermark_opt(cow, ctx, stream, pos + 1, Some(d));
        }
        Ok(false)
    }

    /// Seals a prefill range in dormant tracking. For unified GPU CoW + dormant, evicts excess
    /// hot blocks above the watermark. Returns `true` to signal that CUDA graph records should
    /// be invalidated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seal_prefill_cow_dormant_opt(
        cow: Option<&mut StepCowPart>,
        dormant: Option<&StepDormantExecutor>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        rows: usize,
    ) -> Result<bool, EngError> {
        let Some(d) = dormant else {
            return Ok(false);
        };
        d.seal_prefill(ctx, stream, state, p0, rows)?;
        if d.is_cow_backed() {
            return evict_cow_watermark_opt(cow, ctx, stream, p0 + rows, Some(d));
        }
        Ok(false)
    }

    /// Returns `true` iff CUDA Graph capture/replay is eligible for `pos` given optional dormant
    /// and GPU CoW executors (reused by both decode and pooled-step hosts).
    pub(crate) fn step_can_capture_graph(
        dormant: Option<&StepDormantExecutor>,
        active_cow: Option<&StepCowPart>,
        pos: usize,
    ) -> bool {
        let cow_has_cold = active_cow.map(|c| c.handle().has_cold_blocks());
        dormant.is_none_or(|d| d.can_capture_graph_with_cow(pos, cow_has_cold))
    }

    /// Rolls back `state` and optional `dormant` to `kept_rows`. For unified `cow` + `dormant`,
    /// first recalls any evicted partial tail block back into `GpuKvBlockPool`. Returns `true` iff
    /// `dormant` was armed (caller should invalidate CUDA graph records).
    pub(crate) fn put_back_with_cow_dormant(
        cow: Option<&mut StepCowPart>,
        dormant: Option<&StepDormantExecutor>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        kept_rows: usize,
    ) -> Result<bool, EngError> {
        let Some(dormant) = dormant else {
            return Ok(false);
        };
        // Ask before the cow pre-work, so a latched executor evicts no block before `put_back`
        // refuses.
        dormant.check_latched()?;
        if let Some(cow) = cow
            && dormant.is_cow_backed()
            && kept_rows > 0
            && !kept_rows.is_multiple_of(cow.pool.borrow().block_tokens())
        {
            let tail_blk = kept_rows / cow.pool.borrow().block_tokens();
            if tail_blk < cow.handle.host_blocks().len() && !cow.handle.is_block_hot(tail_blk) {
                let mut pool = cow.pool.borrow_mut();
                if pool.available_blocks() == 0 {
                    let _ = dormant.evict_cow_blocks_if_needed(
                        ctx,
                        stream,
                        &mut pool,
                        &mut cow.handle,
                        kept_rows,
                        Some((tail_blk, tail_blk)),
                        1,
                    )?;
                }
                let phys =
                    pool.recall_logical_block_into_handle(stream, &mut cow.handle, tail_blk)?;
                let num_layers = pool.num_layers();
                for slot in 0..num_layers {
                    let packed = dormant.read_cow_cold_block(slot, tail_blk)?;
                    pool.write_phys_block_packed(stream, slot, phys, &packed)?;
                }
                stream.synchronize()?;
            }
        }
        dormant.put_back(ctx, stream, state, kept_rows)?;
        Ok(true)
    }

    /// Saves a `SessionParkStore` anchor for armed `active_cow`. Returns `Ok(false)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_cow_park_anchor_opt(
        active_cow: Option<&StepCowPart>,
        park: &mut SessionParkStore,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        dormant: Option<&StepDormantExecutor>,
        key: &[u32],
        kind: AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        let Some(cow) = active_cow else {
            return Ok(false);
        };
        cow.save_park_anchor(park, ctx, stream, state, dormant, key, kind, cancel)
    }

    /// Restores a `SessionParkStore` anchor for armed `cow_pool` + `active_cow`. Returns
    /// `Ok(0)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_cow_park_anchor_opt(
        cow_pool: Option<&StepCowPool>,
        active_cow: Option<&mut StepCowPart>,
        park: &mut SessionParkStore,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        dormant: Option<&StepDormantExecutor>,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let (Some(pool), Some(cow)) = (cow_pool, active_cow) else {
            return Ok(0);
        };
        let pinned_before = pool.pool_rc().borrow().stats().shared_blocks_pinned_total;
        let restored = cow.restore_park_anchor(
            park,
            ctx,
            stream,
            state,
            dormant,
            pool.active_namespace(),
            prompt,
            limit,
        )?;
        let st = pool.pool_rc().borrow().stats();
        let newly_pinned_blocks = st.shared_blocks_pinned_total.saturating_sub(pinned_before);
        if newly_pinned_blocks > 0 {
            let pool_bt = pool.block_tokens();
            let gpu_matched = (newly_pinned_blocks as usize).saturating_mul(pool_bt);
            let acct = pool.accounting(
                st.in_use_blocks
                    .saturating_mul(pool_bt)
                    .saturating_add(gpu_matched),
            );
            let _ = acct.can_admit_cow_mutation(0);
            eprintln!(
                "step cow: park pinned {gpu_matched} tok in VRAM (dedup_blocks={}, vram_saved={:.2} MiB, in_use={}/{}, hits={}, h2d_saved={:.2} MiB, cow_copies={})",
                acct.deduplicated_blocks(),
                acct.physical_vram_saved_bytes() as f64 / (1024.0 * 1024.0),
                acct.physical_in_use_blocks,
                acct.usable_blocks,
                st.attach_hits,
                st.h2d_bytes_saved_total as f64 / (1024.0 * 1024.0),
                st.cow_copies_total,
            );
        }
        Ok(restored)
    }

    /// Derives authoritative [`PooledKvBackingSummary`] for any `LoopStep` (shared CoW slab vs
    /// per-part linear/fixed state).
    pub(crate) fn step_kv_backing_summary(
        state: &State,
        cow_pool: Option<&StepCowPool>,
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        let (_, _, recurrent) = state.category_backed_bytes();
        if let Some(cow) = cow_pool {
            return cow.ledger_summary(recurrent);
        }
        crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
            fixed_bytes_per_part: recurrent.saturating_add(STEP_PARAMS_BYTES as u64),
            bytes_per_cell: state.global_kv_bytes_per_position(),
        }
    }

    /// Only a post-allocation snapshot can reclassify startup backing. For a ledger
    /// opened first, charge conventional state to the stepper's own overlay instead.
    pub(crate) fn adopt_step_initial_ledger(
        state: &State,
        cow_pool: Option<&StepCowPool>,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        prebound_owner: Option<crate::family::mem::resource_ledger::ResourceOwnerId>,
    ) {
        let (global_kv, swa_kv, recurrent) = state.category_backed_bytes();
        let dom = ledger.canonical_device_domain();
        if let Some(cow) = cow_pool {
            let fixed = recurrent
                .saturating_add(cow.per_part_overhead_bytes())
                .saturating_add(STEP_PARAMS_BYTES as u64);
            if cow.is_vmm() {
                // Both VMM physical slab backing and initial `fixed` state were allocated AFTER
                // `vmm_ledger` snapshotted `ctx.memory_info()`; publish telemetry directly without
                // subtracting post-snapshot allocations from `snapshot_unattributed_external`.
                if let Some(tel) = cow.vmm_telemetry_input(fixed, fixed, 0) {
                    ledger.record_pooled_kv_vmm_telemetry(tel);
                }
            } else {
                let slab = cow.pool_rc().borrow().total_vram_bytes() as u64;
                ledger.adopt_preallocated_categories_for_owner(
                    prebound_owner,
                    dom,
                    slab,
                    0,
                    fixed,
                    prebound_owner.is_none(),
                );
            }
        } else if state.is_vmm_f16() {
            // VMM F16 global KV backing and initial recurrent state were allocated AFTER
            // `vmm_ledger` snapshotted `ctx.memory_info()`; avoid deducting post-snapshot
            // allocations from `snapshot_unattributed_external`.
            let fixed = recurrent
                .saturating_add(swa_kv)
                .saturating_add(STEP_PARAMS_BYTES as u64);
            let tel = crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput {
                domain: dom,
                owner: state.vmm_f16_owner(),
                logical_ceiling_bytes: (state.vmm_f16_max_rows() as u64)
                    .saturating_mul(state.global_kv_bytes_per_position()),
                occupied_bytes: global_kv,
                sidecar_bytes: 0,
                padding_bytes: 0,
                shared_bytes: 0,
                reclaimable_bytes: 0,
                live_bytes: None,
                transient_peak_bytes: 0,
                recurrent_backed_bytes: fixed,
                recurrent_logical_bytes: fixed,
                recurrent_reclaimable_bytes: 0,
            };
            ledger.record_pooled_kv_vmm_telemetry(tel);
        } else {
            ledger.adopt_preallocated_categories_for_owner(
                prebound_owner,
                dom,
                global_kv,
                swa_kv,
                recurrent.saturating_add(STEP_PARAMS_BYTES as u64),
                prebound_owner.is_none(),
            );
        }
    }

    /// Scoped VMM backing lifetime leases acquired across all VMM-backed F16 parts participating
    /// in one batched multi-sequence decode window. Empty (zero overhead) for conventional and
    /// CoW pools.
    #[must_use = "call finish_on(ctx, stream) after the batched decode window completes"]
    pub(crate) struct StepWindowVmmLeases<'a> {
        entries: Vec<(&'a DeviceBuffer, VmmBackingLease)>,
        /// Maps `(slot, part_idx)` -> `(k_entry_idx, v_entry_idx)` into `entries`.
        lookup: std::collections::BTreeMap<(usize, usize), (usize, usize)>,
    }

    impl<'a> StepWindowVmmLeases<'a> {
        pub(crate) fn acquire(
            spec: &StepPlanSpec,
            q8_kv: bool,
            parts: &[(&'a State, &'a DeviceBuffer, Option<&'a StepCowPart>)],
        ) -> Result<Self, EngError> {
            let mut entries = Vec::new();
            let mut lookup = std::collections::BTreeMap::new();
            for slot in 0..spec.attend_slots {
                for (part_idx, &(state, _, _)) in parts.iter().enumerate() {
                    if state.is_external_kv() {
                        continue;
                    }
                    let cache = state.cache(slot)?;
                    let vspec = state.visit_spec(slot)?;
                    if q8_kv && vspec.is_quantized() {
                        continue;
                    }
                    if let (Some(k_vmm), Some(v_vmm)) = (cache.k.vmm(), cache.v.vmm()) {
                        let f16_bytes = vspec
                            .physical_rows
                            .checked_mul(spec.heads_kv)
                            .and_then(|v| v.checked_mul(spec.head_dim))
                            .and_then(|v| v.checked_mul(2))
                            .ok_or_else(|| {
                                EngError::BadRequest(format!(
                                    "{}: window f16 VMM byte size overflow",
                                    spec.family
                                ))
                            })?;
                        let kl = k_vmm.acquire_lease(0..f16_bytes, k_vmm.backing_generation())?;
                        let vl = v_vmm.acquire_lease(0..f16_bytes, v_vmm.backing_generation())?;
                        let k_idx = entries.len();
                        entries.push((cache.k, kl));
                        let v_idx = entries.len();
                        entries.push((cache.v, vl));
                        lookup.insert((slot, part_idx), (k_idx, v_idx));
                    }
                }
            }
            Ok(Self { entries, lookup })
        }

        fn leases_for(
            &self,
            slot: usize,
            part_idx: usize,
        ) -> Option<(&VmmBackingLease, &VmmBackingLease)> {
            let &(ki, vi) = self.lookup.get(&(slot, part_idx))?;
            Some((&self.entries[ki].1, &self.entries[vi].1))
        }

        pub(crate) fn finish_on(
            self,
            ctx: &CudaContext,
            stream: &DeviceStream,
        ) -> Result<(), EngError> {
            let mut first_err = None;
            for (buf, lease) in &self.entries {
                if let Some(vmm) = buf.vmm()
                    && let Err(err) = vmm.record_lease_fence_if_not_capturing(ctx, lease, stream)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
            drop(self);
            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(())
        }
    }

    /// Device pointer tables built once per batched multi-sequence decode window sub-batch.
    pub(crate) struct StepWindowTables<'b> {
        pub(crate) conv: Vec<StateRows<'b>>,
        pub(crate) rec: Vec<StateRows<'b>>,
        pub(crate) kv: Vec<KvRows<'b>>,
        pub(crate) packed_slots: Option<Vec<DeviceRange<'b>>>,
        pub(crate) cow_bt: Option<Kv8BtRows<'b>>,
        pub(crate) cascade_shared_prefix: usize,
        pub(crate) cascade_prefix_bt: Option<AttnBlockTable<'b>>,
        pub(crate) k_rows: DeviceRange<'b>,
        pub(crate) v_rows: DeviceRange<'b>,
    }

    /// Prepares GPU CoW writable ranges and window descriptor scratch for a batched decode window.
    pub(crate) fn prepare_window_cow<'a>(
        cow_pool: Option<&StepCowPool>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        parts: impl Iterator<Item = (Option<&'a mut StepCowPart>, usize)>,
        m: usize,
    ) -> Result<(), EngError> {
        let Some(pool) = cow_pool else {
            return Ok(());
        };
        let ns = pool.active_namespace();
        for (cow_opt, pos) in parts {
            if let Some(cow) = cow_opt {
                cow.ensure_writable(ctx, stream, pos, pos + 1, ns)?;
            }
        }
        pool.ensure_window_rows_buf(ctx, m)?;
        pool.ensure_cascade_prefix_part(ctx, m)
    }

    /// Ensures every part in a batched window has hot dormant KV blocks before stepping.
    pub(crate) fn dormant_window_before_step<'a>(
        dormant: Option<&StepDormantExecutor>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        parts: impl Iterator<Item = (&'a mut State, Option<&'a DormantSessionGuard>, u32, usize)>,
    ) -> Result<(), EngError> {
        let Some(d) = dormant else {
            return Ok(());
        };
        let prev_sid = d.active_session_id();
        let mut recall_err = None;
        for (state, guard, tok, pos) in parts {
            let sid = guard.map_or(0, DormantSessionGuard::session_id);
            if let Err(err) = d
                .select_session(sid, stream)
                .and_then(|()| d.note_tokens(ctx, stream, state, pos, &[tok]))
                .and_then(|()| d.ensure_hot_through_state(ctx, stream, state, pos + 1))
            {
                recall_err = Some(err);
                break;
            }
        }
        let restore_res = d.select_session(prev_sid, stream);
        if let Some(err) = recall_err {
            return Err(err);
        }
        restore_res
    }

    /// Notifies dormant KV recall after a batched decode step completes.
    pub(crate) fn dormant_window_after_step<'a>(
        dormant: Option<&StepDormantExecutor>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        parts: impl Iterator<Item = (&'a mut State, Option<&'a DormantSessionGuard>, usize)>,
    ) -> Result<(), EngError> {
        let Some(d) = dormant else {
            return Ok(());
        };
        let prev_sid = d.active_session_id();
        let mut step_err = None;
        for (state, guard, pos) in parts {
            let sid = guard.map_or(0, DormantSessionGuard::session_id);
            if let Err(err) = d
                .select_session(sid, stream)
                .and_then(|()| d.after_decode_step(ctx, stream, state, pos))
            {
                step_err = Some(err);
                break;
            }
        }
        let restore_res = d.select_session(prev_sid, stream);
        if let Some(err) = step_err {
            return Err(err);
        }
        restore_res
    }

    /// Builds DeltaNet, KV, and optional GPU CoW block-table device pointer arrays for a batched
    /// decode window of `parts`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_step_window_tables<'b>(
        ctx: &CudaContext,
        stream: &DeviceStream,
        window: &'b WindowScratch,
        packed_kv_buf: Option<&'b DeviceBuffer>,
        spec: &StepPlanSpec,
        q8_kv: bool,
        parts: &[(&'b State, &'b DeviceBuffer, Option<&'b StepCowPart>)],
        window_leases: &'b StepWindowVmmLeases<'b>,
        positions: &[usize],
        cow_pool: Option<&StepCowPool>,
        cow_buf: Option<&'b DeviceBuffer>,
        k_buf: &'b DeviceBuffer,
        v_buf: &'b DeviceBuffer,
    ) -> Result<StepWindowTables<'b>, EngError> {
        let m = parts.len();
        let delta_slots = spec.delta_slots;
        let attend_slots = spec.attend_slots;
        let ring_bytes = spec.ring_floats * 4;
        let record_bytes = spec.record_floats * 4;
        let mut state_layers = Vec::with_capacity(delta_slots * 2);
        for slot in 0..delta_slots {
            let mut row_ranges = Vec::with_capacity(m);
            for &(state, _, _) in parts {
                let (rings, _) = state.delta_buffers_opt().ok_or_else(|| {
                    EngError::BadRequest(format!("{}: missing delta ring buffers", spec.family))
                })?;
                row_ranges.push(rings.range(slot * ring_bytes, ring_bytes)?);
            }
            state_layers.push(row_ranges);
        }
        for slot in 0..delta_slots {
            let mut row_ranges = Vec::with_capacity(m);
            for &(state, _, _) in parts {
                let (_, records) = state.delta_buffers_opt().ok_or_else(|| {
                    EngError::BadRequest(format!("{}: missing delta record buffers", spec.family))
                })?;
                row_ranges.push(records.range(slot * record_bytes, record_bytes)?);
            }
            state_layers.push(row_ranges);
        }
        let mut state_built = window.state_rows_layers(ctx, stream, &state_layers)?;
        let rec = state_built.split_off(delta_slots);
        let conv = state_built;

        let mut kv_layers = Vec::with_capacity(attend_slots);
        for slot in 0..attend_slots {
            let mut rows = Vec::with_capacity(m);
            for (part_idx, &(state, params, _)) in parts.iter().enumerate() {
                let cache = state.cache(slot)?;
                let vspec = state.visit_spec(slot)?;
                let (k_codes, k_scales, v_codes, v_scales) =
                    if q8_kv && vspec.is_quantized() && !state.is_external_kv() {
                        let k_so = vspec.k_scales_offset;
                        let v_so = vspec.v_scales_offset;
                        (
                            cache.k.range(0, k_so)?,
                            cache.k.range(k_so, cache.k.bytes() - k_so)?,
                            cache.v.range(0, v_so)?,
                            cache.v.range(v_so, cache.v.bytes() - v_so)?,
                        )
                    } else if let Some((kl, vl)) = window_leases.leases_for(slot, part_idx) {
                        let f16_bytes = vspec.physical_rows * spec.heads_kv * spec.head_dim * 2;
                        let k = cache.k.leased_range(kl, 0, f16_bytes)?;
                        let v = cache.v.leased_range(vl, 0, f16_bytes)?;
                        (k, k, v, v)
                    } else {
                        let k = cache.k.range(0, cache.k.bytes())?;
                        let v = cache.v.range(0, cache.v.bytes())?;
                        (k, k, v, v)
                    };
                rows.push(KvRow {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    step: params.range(0, STEP_PARAMS_BYTES)?,
                    cells: vspec.physical_rows,
                });
            }
            kv_layers.push(rows);
        }
        let kv = window.kv_rows_layers(ctx, stream, &kv_layers)?;

        let packed_slots = if let Some(kv_pair) = spec
            .kv_pair
            .filter(|&p| crate::family::step::is_packed_kv_pair(p))
        {
            use crate::kernels::cuda::resident::kv_packed_attn::{
                KvPackedPlane, KvPackedSlotEntry, kv_packed_slot_table_bytes, pair_modes,
                sink_sidecar_plane_bytes,
            };
            let packed_buf = packed_kv_buf.ok_or_else(|| {
                EngError::BadRequest(
                    "packed window decode missing persistent packed_kv_tables".into(),
                )
            })?;
            let (k_mode, v_mode) = pair_modes(kv_pair)?;
            let slot_stride = kv_packed_slot_table_bytes(window.cap);
            let table_bytes = kv_packed_slot_table_bytes(m);
            let expected_tx = spec.kv_transform;
            let expected_sinks = if expected_tx.preserves_f16_sinks() {
                expected_tx.sink_tokens()
            } else {
                0
            };
            let mut tables = Vec::with_capacity(attend_slots);
            for slot in 0..attend_slots {
                let mut entries = Vec::with_capacity(m);
                for (pidx, &(state, params, _)) in parts.iter().enumerate() {
                    let cache = state.cache(slot)?;
                    let vspec = state.visit_spec(slot)?;
                    if vspec.k_format != kv_pair.k
                        || vspec.v_format != Some(kv_pair.v)
                        || vspec.transform != expected_tx
                    {
                        return Err(EngError::BadRequest(format!(
                            "packed window decode: part {pidx} slot {slot} format/transform mismatch against step spec"
                        )));
                    }
                    let hkv = vspec.row_shape.heads_kv as usize;
                    let hd = vspec.row_shape.head_dim as usize;
                    let (k_lo_b, k_hi_b, k_sc_b) =
                        k_mode.plane_buffer_bytes(hkv, vspec.physical_rows, hd)?;
                    let (v_lo_b, v_hi_b, v_sc_b) =
                        v_mode.plane_buffer_bytes(hkv, vspec.physical_rows, hd)?;
                    let (k_sink, v_sink) = if expected_sinks > 0 {
                        let sb = sink_sidecar_plane_bytes(hkv, expected_sinks, hd)?;
                        (
                            Some(cache.k.range(vspec.k_sink_offset, sb)?),
                            Some(cache.v.range(vspec.v_sink_offset, sb)?),
                        )
                    } else {
                        (None, None)
                    };
                    entries.push(KvPackedSlotEntry {
                        k_plane: KvPackedPlane {
                            mode: k_mode,
                            lo: cache.k.range(0, k_lo_b)?,
                            hi: (k_hi_b > 0)
                                .then(|| cache.k.range(vspec.k_hi_offset, k_hi_b))
                                .transpose()?,
                            scales: cache.k.range(vspec.k_scales_offset, k_sc_b)?,
                        },
                        v_plane: KvPackedPlane {
                            mode: v_mode,
                            lo: cache.v.range(0, v_lo_b)?,
                            hi: (v_hi_b > 0)
                                .then(|| cache.v.range(vspec.v_hi_offset, v_hi_b))
                                .transpose()?,
                            scales: cache.v.range(vspec.v_scales_offset, v_sc_b)?,
                        },
                        k_sink,
                        v_sink,
                        params: params.range(0, STEP_PARAMS_BYTES)?,
                        cells: vspec.physical_rows,
                    });
                }
                let off = slot * slot_stride;
                ctx.upload_kv_packed_slot_table_at(
                    stream,
                    packed_buf,
                    off,
                    &entries,
                    spec.heads_kv,
                    spec.head_dim,
                    expected_sinks,
                )?;
                tables.push(packed_buf.range(off, table_bytes)?);
            }
            Some(tables)
        } else {
            None
        };

        let (cow_bt, cascade_shared_prefix, cascade_prefix_bt) = match (cow_pool, cow_buf) {
            (Some(pool), Some(buf)) => {
                let items: Vec<_> = parts
                    .iter()
                    .map(|&(_, params, cow)| {
                        Ok((
                            cow.ok_or_else(|| EngError::BadRequest("missing cow part".into()))?,
                            params,
                        ))
                    })
                    .collect::<Result<_, EngError>>()?;
                let pos_pairs: Vec<_> = items
                    .iter()
                    .zip(positions.iter().copied())
                    .map(|(&(cow, _), pos)| (cow, pos))
                    .collect();
                let shared = pool.common_shared_prefix_tokens(&pos_pairs);
                let prefix_bt =
                    if shared > 0 && pool.cascade_tc_enabled && pool.cascade_tc_supported {
                        let first = items[0].0;
                        Some(AttnBlockTable {
                            block_table: first.handle.device_table_range()?,
                            max_blocks: first.handle.max_blocks(),
                        })
                    } else {
                        None
                    };
                (
                    Some(pool.build_window_bt_rows(ctx, stream, buf, &items)?),
                    shared,
                    prefix_bt,
                )
            }
            _ => (None, 0, None),
        };
        let kv_row_bytes = m * spec.heads_kv * spec.head_dim * 4;
        Ok(StepWindowTables {
            conv,
            rec,
            kv,
            packed_slots,
            cow_bt,
            cascade_shared_prefix,
            cascade_prefix_bt,
            k_rows: k_buf.range(0, kv_row_bytes)?,
            v_rows: v_buf.range(0, kv_row_bytes)?,
        })
    }

    /// Checks batched decode inputs and builds per-part `(positions, StepParams)`.
    pub(crate) fn prepare_window_step_params(
        family: &str,
        vocab: usize,
        parts_fed_rows: &[(usize, usize)],
        tokens: &[u32],
        samplers_len: usize,
    ) -> Result<(Vec<usize>, Vec<StepParams>), EngError> {
        let total = parts_fed_rows.len();
        if total < 2 || total != tokens.len() || total != samplers_len {
            return Err(EngError::BadRequest(
                "window decode requires at least 2 parts with matching tokens and samplers"
                    .to_owned(),
            ));
        }
        let mut positions = Vec::with_capacity(total);
        let mut step_params = Vec::with_capacity(total);
        for (&(pos, cache_rows), &tok) in parts_fed_rows.iter().zip(tokens) {
            if tok as usize >= vocab {
                return Err(EngError::BadRequest(format!(
                    "{family}: window decode token {tok} is outside vocabulary {vocab}"
                )));
            }
            if pos >= cache_rows {
                return Err(EngError::ContextLimit(format!(
                    "{family}: window decode position {pos} reaches {cache_rows} cells"
                )));
            }
            let tok_i = i32::try_from(tok).map_err(|_| {
                EngError::BadRequest(format!("window decode: token {tok} overflows i32"))
            })?;
            let pos_i = i32::try_from(pos).map_err(|_| {
                EngError::BadRequest(format!("window decode: position {pos} overflows i32"))
            })?;
            step_params.push(StepParams::new(tok_i, pos_i)?);
            positions.push(pos);
        }
        Ok((positions, step_params))
    }

    /// Runs final RMSNorm + LM head matvec + batched token draw + per-part status fault check for
    /// a multi-sequence decode window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_window_draw_and_status<'a>(
        ctx: &CudaContext,
        stream: &DeviceStream,
        window: &WindowScratch,
        head: &NativeWeight,
        output_norm: &DeviceBuffer,
        final_resid: &DeviceBuffer,
        normed: &DeviceBuffer,
        normed_q8: &DeviceBuffer,
        h: usize,
        eps: f32,
        softcap: Option<f32>,
        positions: &[usize],
        samplers: &[&Sampler],
        sampler_vocab: usize,
        part_params: impl Iterator<Item = &'a DeviceBuffer>,
    ) -> Result<Vec<u32>, EngError> {
        let m = positions.len();
        let norm_w = output_norm.range(0, h * 4)?;
        let q8_bytes = q8_1_bytes(h, m)
            .ok_or_else(|| EngError::BadRequest("window decode: q8 norm bytes overflow".into()))?;
        crate::family::step::rows::launch_rmsnorm_q8(
            ctx,
            stream,
            AddNormQ8Call {
                rows: m,
                n: h,
                eps,
                h: final_resid.range(0, m * h * 4)?,
                delta: None,
                weight: norm_w,
                norm_out: normed.range(0, m * h * 4)?,
                q8: normed_q8.range(0, q8_bytes)?,
            },
        )?;
        let logits_range = window.logits.range(0, m * window.head_rows * 4)?;
        ctx.matvec_native_invariant(stream, head, normed_q8.range(0, q8_bytes)?, logits_range, m)?;
        if let Some(cap) = softcap {
            crate::family::step::stepper::apply_softcap_batched(
                ctx,
                stream,
                window.logits.range(0, m * window.head_rows * 4)?,
                m * window.head_rows,
                cap,
            )?;
        }
        let routes: Vec<_> = positions
            .iter()
            .zip(samplers)
            .map(|(&pos, sampler)| route(sampler, pos as u64, shortlist::WIDE_K, sampler_vocab))
            .collect();
        let mut status_ranges = Vec::with_capacity(m);
        for (i, params) in part_params.enumerate() {
            if i >= window.cap {
                return Err(EngError::BadRequest(format!(
                    "window decode: status slot {i} exceeds window capacity {}",
                    window.cap
                )));
            }
            status_ranges.push(params.range(OFFSET_STATUS, size_of::<i32>())?);
        }
        let (drawn, fault) = window.draw.draw_checking_statuses(
            ctx,
            stream,
            &window.logits,
            &routes,
            &status_ranges,
        )?;
        if let Some(status) = fault {
            return Err(crate::family::graph_state::book::status_error(status));
        }
        Ok(drawn)
    }

    /// Caps a trained context ceiling against an active GPU CoW slab's reachable usable cells.
    pub(crate) fn cow_cap_ceiling(cow_pool: Option<&StepCowPool>, trained_ceiling: usize) -> usize {
        cow_pool.map_or(trained_ceiling, |p| {
            trained_ceiling.min(p.max_usable_cells())
        })
    }

    /// Returns the initial `LoopStep::ceiling_cells`: lifts to `cow_cap_ceiling` for conventional
    /// non-VMM CoW pools without a dormant executor so `PooledSessions` uses the slab ceiling.
    pub(crate) fn cow_cap(
        cow_pool: Option<&StepCowPool>,
        has_dormant: bool,
        cache_rows: usize,
        trained_ceiling: usize,
    ) -> usize {
        let conventional = cow_pool.is_some_and(|p| !p.is_vmm());
        if super::cow_bypasses_progressive_kv(conventional, has_dormant) {
            cow_cap_ceiling(cow_pool, trained_ceiling.max(cache_rows))
        } else {
            cache_rows
        }
    }

    /// Opens progressive KV for a `LoopStep`. Bypasses progressive KV for a conventional non-VMM
    /// GPU CoW pool that lacks dormant recall and already owns all physical global KV blocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cow_prog_kv(
        (family, cow_pool, has_dormant): (&str, Option<&StepCowPool>, bool),
        (trained_ceiling, experts_per_layer, header): (usize, usize, &crate::weights::GgufHeader),
        make_layout: impl FnMut(usize) -> Result<StepStateLayout, EngError>,
        (layers, expert_store, free_device_bytes, headroom_bytes): (
            &[super::super::recipe::Layer],
            Option<&super::super::expert_store::CompactedExpertStore>,
            Option<u64>,
            u64,
        ),
    ) -> Result<Option<super::super::progressive_kv::StepProgressiveKvCoordinator>, EngError> {
        if let Some(pool) = cow_pool
            && super::cow_bypasses_progressive_kv(!pool.is_vmm(), has_dormant)
        {
            let explicit_override = super::super::progressive_kv::StepProgressiveKvEnv::from_env()
                .ok()
                .and_then(|e| e.override_enabled)
                == Some(true);
            eprintln!(
                "{family}: progressive_kv bypassed (conventional GPU CoW pool owns {} usable blocks = {} physical tokens, explicit_override={explicit_override})",
                pool.pool_rc().borrow().usable_blocks(),
                pool.max_usable_cells(),
            );
            return Ok(None);
        }
        let cap = cow_cap_ceiling(cow_pool, trained_ceiling);
        super::super::progressive_kv::open_cuda_step_progressive_kv_from_env(
            family,
            make_layout,
            layers,
            experts_per_layer,
            |name| Ok(header.tensor(name).map_or(0, |t| t.byte_len())),
            expert_store,
            cap,
            free_device_bytes,
            headroom_bytes,
        )
    }

    /// Opens the KV backend for a step. With `FIFI_HONEYCOMB_GPU_COW=1` and `cache_rows > 1`,
    /// opens a GPU-CoW-backed external-KV [`State`] + [`StepCowPool`] + [`StepCowPart`]. With
    /// `!q8_kv`, no dormant KV, and `derived_ring_rows` below `cache_rows`, opens a derived-ring
    /// F16 [`State`]. With `vmm_switch_cfg.enabled`, `vmm_ledger`, `cache_rows > 1`, and `!q8_kv`
    /// without dormant KV, opens an elastic VMM F16 [`State`]. Otherwise, opens the standard
    /// contiguous/dormant [`State`] via [`open_step_state_and_dormant_with_plan`].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn open_step_state_cow_or_dormant(
        ctx: &CudaContext,
        stream: &DeviceStream,
        params: &DeviceBuffer,
        spec: &StepPlanSpec,
        dg: [usize; 6],
        (cache_rows, trained_ceiling_cells): (usize, usize),
        q8_kv: bool,
        dormant_cfg: Option<DormantExecConfig>,
        dormant_plan: Option<DormantPhysicalPlan>,
        (sessions, keep_free): (usize, u64),
        cow_eligible: bool,
        derived_ring_rows: Option<usize>,
        vmm_ledger: Option<&Arc<ResourceLedger>>,
        vmm_switch_cfg: VmmSwitchConfig,
    ) -> Result<
        (
            State,
            Option<StepDormantExecutor>,
            Option<StepCowPool>,
            Option<StepCowPart>,
            usize,
        ),
        EngError,
    > {
        let geom = CowKvGeometry {
            attend_slots: spec.attend_slots,
            heads_q: spec.heads_q,
            heads_kv: spec.heads_kv,
            head_dim: spec.head_dim,
            q8_kv,
            kv_transform: spec.kv_transform,
        };
        let delta_per_session = (spec.delta_slots as u64)
            .saturating_mul((spec.ring_floats + spec.record_floats) as u64)
            .saturating_mul(4);
        if dormant_cfg.is_some() {
            spec.check_dormant_topology_support()?;
        }
        let dormant_hot_blocks = dormant_plan.and_then(|plan| match plan.backing {
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks, ..
            } => Some(hot_pool_blocks),
            DormantGpuBackingMode::Dense => None,
        });
        let cow_pool = if cow_eligible {
            StepCowPool::open(
                ctx,
                spec.family,
                geom,
                cache_rows,
                trained_ceiling_cells,
                sessions,
                keep_free,
                delta_per_session,
                dormant_cfg.as_ref(),
                dormant_hot_blocks,
                vmm_ledger,
                vmm_switch_cfg,
            )?
        } else {
            None
        };
        if let Some(pool) = cow_pool {
            let eff_rows = cache_rows.min(pool.max_usable_cells());
            let logical_cap = trained_ceiling_cells
                .max(cache_rows)
                .min(pool.max_usable_cells());
            let layout = spec.state_layout(eff_rows, q8_kv)?;
            let state = State::from_layout_external_kv(&Zeroed(OnDevice(ctx)), &layout)?;
            let part = pool.new_part(ctx, stream, params)?;
            let dormant = if let Some(cfg) = dormant_cfg {
                let hot_blocks = pool.pool_rc().borrow().max_blocks().saturating_sub(1);
                let ns = spec.causal_namespace(cfg.block_tokens);
                Some(StepDormantExecutor::new_cow_backed(
                    ctx,
                    spec.attend_slots,
                    spec.heads_q,
                    spec.heads_kv,
                    spec.head_dim,
                    logical_cap,
                    hot_blocks,
                    spec.delta_slots,
                    cfg,
                    ns,
                )?)
            } else {
                None
            };
            let ceiling_cells = cow_cap(
                Some(&pool),
                dormant.is_some(),
                cache_rows,
                trained_ceiling_cells,
            );
            return Ok((state, dormant, Some(pool), Some(part), ceiling_cells));
        }
        let uniform_f16_kv = !q8_kv
            && spec.visit_kv_pairs.is_none()
            && spec.resolved_kv_pair().is_ok_and(|pair| {
                pair.k == crate::family::kv_format::KvFormat::F16
                    && pair.v == crate::family::kv_format::KvFormat::F16
            });
        if uniform_f16_kv
            && dormant_cfg.is_none()
            && let Some(ring_rows) = derived_ring_rows
            && cache_rows > ring_rows
        {
            let layout = spec.state_layout(cache_rows, false)?;
            let state =
                State::from_layout_derived_ring_kv(&Zeroed(OnDevice(ctx)), &layout, ring_rows)?;
            eprintln!(
                "{} cuda: f16 kv backing = derived_ring (logical_rows={}, ring_rows={}, f16_reduction={:.2}x)",
                spec.family,
                cache_rows,
                ring_rows,
                cache_rows as f64 / ring_rows as f64,
            );
            return Ok((state, None, None, None, cache_rows));
        }
        if uniform_f16_kv
            && dormant_cfg.is_none()
            && cache_rows > 1
            && let Some(ledger) = vmm_ledger
            && vmm_switch_cfg.enabled
        {
            let layout = spec.state_layout(cache_rows, false)?;
            let max_rows = trained_ceiling_cells.max(cache_rows);
            let owner_label = format!("{}.vmm_f16_state", spec.family);
            let owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, &owner_label);
            let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::GlobalKv);
            let (state, decision) =
                State::from_layout_vmm_f16(ctx, hooks, &layout, max_rows, vmm_switch_cfg, 1)?;
            eprintln!(
                "{} cuda: f16 kv backing = {} (initial_rows={}, max_rows={}, reason={})",
                spec.family,
                if state.is_vmm_f16() {
                    "vmm"
                } else {
                    "conventional"
                },
                cache_rows,
                max_rows,
                decision.reason_str(),
            );
            return Ok((state, None, None, None, cache_rows));
        }
        let (state, dormant) = open_step_state_and_dormant_with_plan(
            ctx,
            spec,
            dg,
            cache_rows,
            q8_kv,
            dormant_cfg,
            dormant_plan,
        )?;
        Ok((state, dormant, None, None, cache_rows))
    }
}

/// Resolves per-visit quantized KV dispatch flags for batched window attention.
///
/// A floating-point visit clears the plane pair and transform metadata so hybrid sliding-window
/// rings keep their native F16 layout alongside quantized global visits.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "called by CUDA batched window attention dispatch")
)]
pub(crate) fn resolve_window_visit_kv(
    visit_spec: Option<super::state::VisitStateSpec>,
    default_q8: bool,
    default_pair: Option<KvPlanePair>,
    default_tx: KvTransformMeta,
) -> (bool, Option<KvPlanePair>, KvTransformMeta) {
    let visit_q8 = visit_spec.map_or(default_q8, |s| s.is_quantized());
    if !visit_q8 {
        return (false, None, KvTransformMeta::NONE);
    }
    let visit_tx = visit_spec.map_or(default_tx, |s| s.transform);
    (true, default_pair, visit_tx)
}

#[cfg(feature = "native-cuda")]
pub(crate) use crate::kernels::cuda::resident::gpu_kv_pool::GpuKvPoolStats;
#[cfg(feature = "native-cuda")]
pub(crate) use cuda::{
    StepCowAttend, StepCowPart, StepCowPool, StepWindowTables, StepWindowVmmLeases,
    adopt_step_initial_ledger, after_decode_cow_dormant_opt, alloc_step_part_state,
    bind_step_gguf_identity, build_step_window_tables, cow_prog_kv, dormant_window_after_step,
    dormant_window_before_step, ensure_cow_writable_opt, export_step_snapshot,
    finish_window_draw_and_status, import_step_snapshot, multi_row_attend_dispatch,
    open_step_state_cow_or_dormant, prepare_window_cow, prepare_window_step_params,
    put_back_with_cow_dormant, restore_cow_park_anchor_opt, save_cow_park_anchor_opt,
    seal_prefill_cow_dormant_opt, step_can_batch_window_caps, step_can_capture_graph,
    step_cow_block_headroom, step_kv_backing_summary,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn visit_spec_with(
        k_format: KvFormat,
        v_format: Option<KvFormat>,
        sliding: Option<super::super::layout::SlidingWindow>,
        transform: KvTransformMeta,
    ) -> super::super::state::VisitStateSpec {
        super::super::state::VisitStateSpec {
            row_shape: KvRowShape {
                heads_kv: 2,
                head_dim: 128,
            },
            physical_rows: 2064,
            k_format,
            v_format,
            k_hi_offset: 0,
            k_scales_offset: 0,
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: 0,
            v_sink_offset: 0,
            sliding,
            indexer: None,
            transform,
        }
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    fn resolve_window_visit_kv_keeps_hybrid_swa_f16_and_global_q8() {
        let q8_pair = Some(KvPlanePair::uniform(
            KvFormat::INT8_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ));
        let swa = super::super::layout::SlidingWindow::new(2048, 16, 2064).expect("swa");
        let f16_swa = visit_spec_with(KvFormat::F16, None, Some(swa), KvTransformMeta::NONE);
        assert_eq!(
            resolve_window_visit_kv(Some(f16_swa), true, q8_pair, KvTransformMeta::FWHT_Q8_D256),
            (false, None, KvTransformMeta::NONE)
        );

        let q8_global = visit_spec_with(
            KvFormat::INT8_G32,
            Some(KvFormat::INT8_G32),
            None,
            KvTransformMeta::FWHT_Q8_D256,
        );
        assert_eq!(
            resolve_window_visit_kv(Some(q8_global), true, q8_pair, KvTransformMeta::NONE),
            (true, q8_pair, KvTransformMeta::FWHT_Q8_D256)
        );

        assert_eq!(
            resolve_window_visit_kv(None, true, q8_pair, KvTransformMeta::FWHT_Q8_D256),
            (true, q8_pair, KvTransformMeta::FWHT_Q8_D256)
        );
        assert_eq!(
            resolve_window_visit_kv(None, false, q8_pair, KvTransformMeta::FWHT_Q8_D256),
            (false, None, KvTransformMeta::NONE)
        );
    }

    #[test]
    fn variable_block_tokens_helpers_scale_without_fixed_128_assumptions() {
        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 128,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        for &bt in &[16usize, 32, 64, 128, 256] {
            assert!(CascadeAttnPolicy::ExplicitOptIn.should_dispatch_for(2, bt, bt));
            assert!(!CascadeAttnPolicy::ExplicitOptIn.should_dispatch_for(2, bt - 1, bt));
            let bpb = geom.bytes_per_block_for(bt);
            assert_eq!(
                bpb,
                geom.attend_slots
                    * geom.heads_kv
                    * bt
                    * 2
                    * (geom.head_dim + (geom.head_dim / 32) * 2)
            );
            assert_eq!(
                common_shared_prefix_blocks_from_tables_for(
                    &[(&[1, 2, 3][..], 2 * bt + 1), (&[1, 2, 9][..], 2 * bt + 1)],
                    bt,
                ),
                2
            );
            let planned =
                plan_cow_pool_blocks_with_reserved_for(u64::MAX, 0, 0, 2, 2 * bt + 1, bpb, 0, bt);
            assert_eq!(planned, 7);
            let fed = bt + 3;
            let layer_bytes = staged_layer_snapshot_bytes(fed, 2, 128).unwrap();
            let snap = vec![7u8; layer_bytes];
            let packed = pack_staged_layer_block_payload_for(&snap, fed, 1, 2, 128, bt).unwrap();
            assert_eq!(packed.len(), bpb / geom.attend_slots);
        }
        assert!(pack_staged_layer_block_payload_for(&[], 4, 0, 2, 128, 0).is_err());
        assert!(!CascadeAttnPolicy::ExplicitOptIn.should_dispatch_for(2, 0, 0));
        assert_eq!(
            common_shared_prefix_blocks_from_tables_for(&[(&[1, 2], 64), (&[1, 2], 64)], 0),
            0
        );
        assert_eq!(
            plan_cow_pool_blocks_with_reserved_for(1024, 0, 0, 1, 128, 16, 0, 0),
            0
        );
    }

    #[cfg(feature = "native-cuda")]
    fn test_exact_dormant_cfg(bt: usize) -> crate::family::step::dormant_exec::DormantExecConfig {
        crate::family::step::dormant_exec::DormantExecConfig {
            mode: crate::family::step::dormant_exec::DormantMode::Exact,
            block_tokens: bt,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 6,
            high_watermark_blocks: 8,
            top_k: bt,
            adaptive_every: 0,
            min_top_k: bt,
            max_top_k: bt,
            target_mass: 0.97,
            rank: 16,
            sink: bt,
            recent: bt,
            ema_decay: 0.75,
            stall_threshold: 0.10,
            zero_evicted: true,
            compact_vram: false,
            host_attn: false,
            sparse_prefill: false,
            block_sketch: false,
            block_only: false,
            block_sketch_sub_tokens: 0,
            prefill_cold_blocks: 4,
            park_budget_bytes: 16 * 1024 * 1024,
            nvme_dir: None,
            nvme_max_bytes: None,
            peer: None,
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cow_dormant_reserve_accepts_variable_block_tokens_and_rejects_invalid() {
        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 128,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        for bt in [16usize, 32, 64, 128, 256] {
            let cfg = test_exact_dormant_cfg(bt);
            let got = cuda::validate_cow_dormant_reserve("test", geom, 4_096, Some(&cfg), Some(8))
                .expect("supported bt");
            assert!(got > 0, "bt={bt}");
        }
        for bad in [0usize, 8, 24, 48, 512] {
            let cfg = test_exact_dormant_cfg(bad);
            assert!(
                cuda::validate_cow_dormant_reserve("test", geom, 4_096, Some(&cfg), Some(8))
                    .is_err(),
                "bad bt={bad} must be rejected"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cow_dormant_variable_block_tokens_pool_lifecycle() {
        if !crate::kernels::cuda::device_present("cow+dormant variable block_tokens") {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 128,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        for bt in [16usize, 32, 64] {
            let gpu_pool =
                crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool::new_with_block_tokens(
                    &ctx,
                    geom.attend_slots,
                    geom.heads_kv,
                    geom.head_dim,
                    16,
                    bt,
                )
                .expect("variable bt pool");
            assert_eq!(gpu_pool.block_tokens(), bt);
            let cfg = test_exact_dormant_cfg(bt);
            let ns = crate::family::step::chunk_identity::CausalChunkNamespace::from_spec(
                &crate::family::step::chunk_identity::CausalNamespaceSpec {
                    model_digest: [1; 32],
                    tokenizer_digest: [2; 32],
                    adapter_digest: [3; 32],
                    rope_and_layout_digest: [4; 32],
                    tenant_scope: [0; 32],
                },
            );
            let exec = crate::family::step::dormant_exec::StepDormantExecutor::new_cow_backed(
                &ctx,
                geom.attend_slots,
                geom.heads_q,
                geom.heads_kv,
                geom.head_dim,
                bt * 32,
                8,
                0,
                cfg,
                ns,
            )
            .expect("new_cow_backed variable bt");
            assert!(exec.is_cow_backed());
            assert!(!exec.is_bounded_hot_pool());
            assert_eq!(exec.hot_pool_blocks(), Some(8));
            assert!(exec.can_capture_graph_with_cow(0, Some(false)));
            assert!(!exec.can_capture_graph_with_cow(0, Some(true)));
            stream.synchronize().expect("sync");
        }
    }

    #[test]
    fn active_host_kv_stage_switch_is_default_off_and_strict() {
        assert!(!active_host_kv_stage_wanted_from_raw(None).unwrap());
        assert!(!active_host_kv_stage_wanted_from_raw(Some("auto")).unwrap());
        assert!(!active_host_kv_stage_wanted_from_raw(Some("0")).unwrap());
        assert!(!active_host_kv_stage_wanted_from_raw(Some("false")).unwrap());
        assert!(active_host_kv_stage_wanted_from_raw(Some("1")).unwrap());
        assert!(active_host_kv_stage_wanted_from_raw(Some("true")).unwrap());
        assert!(active_host_kv_stage_wanted_from_raw(Some("force")).is_err());
        let wave_blocks = ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS;
        assert!(wave_blocks >= 1);
    }

    #[test]
    fn staged_layer_block_payload_matches_canonical_snapshot_layout() {
        let n_kv_head = 2usize;
        let head_dim = 256usize;
        let scale_unit = (head_dim / 32) * 2;
        let fed = 2 * COW_KV_BLOCK_TOKENS + 37;
        let layer_bytes = staged_layer_snapshot_bytes(fed, n_kv_head, head_dim).unwrap();
        assert_eq!(layer_bytes, fed * n_kv_head * 2 * (head_dim + scale_unit));
        let layer: Vec<u8> = (0..layer_bytes)
            .map(|i| ((i * 73 + 19) & 0xff) as u8)
            .collect();
        let units = [head_dim, scale_unit, head_dim, scale_unit];
        let block_bytes: usize = units.iter().map(|u| n_kv_head * 128 * u).sum();
        for (block_idx, valid_tokens) in [(0usize, 128usize), (1, 128), (2, 37)] {
            let got = pack_staged_layer_block_payload(&layer, fed, block_idx, n_kv_head, head_dim)
                .unwrap();
            assert_eq!(got.len(), block_bytes);
            let mut expected = vec![0u8; block_bytes];
            let mut out_off = 0usize;
            let mut plane_base = 0usize;
            for &unit in &units {
                for kv_head in 0..n_kv_head {
                    let src = plane_base + kv_head * fed * unit + block_idx * 128 * unit;
                    let valid_slice = valid_tokens * unit;
                    expected[out_off..out_off + valid_slice]
                        .copy_from_slice(&layer[src..src + valid_slice]);
                    out_off += 128 * unit;
                }
                plane_base += n_kv_head * fed * unit;
            }
            assert_eq!(got, expected, "block {block_idx} payload");
            if valid_tokens < 128 {
                // Unused tail tokens stay zero-padded in every plane/head slice.
                let pad = 128 * head_dim - valid_tokens * head_dim;
                assert!(
                    got[valid_tokens * head_dim..128 * head_dim]
                        .iter()
                        .all(|&b| b == 0)
                );
                assert!(pad > 0);
            }
        }
        assert!(pack_staged_layer_block_payload(&layer, fed, 3, n_kv_head, head_dim).is_err());
        assert!(
            pack_staged_layer_block_payload(&layer[..layer_bytes - 1], fed, 0, n_kv_head, head_dim)
                .is_err()
        );
        assert!(staged_layer_snapshot_bytes(fed, n_kv_head, 0).is_err());
        assert!(staged_layer_snapshot_bytes(fed, n_kv_head, 250).is_err());
    }

    #[test]
    fn cow_bypasses_progressive_kv_only_for_conventional_non_dormant_cow() {
        assert!(cow_bypasses_progressive_kv(true, false));
        assert!(!cow_bypasses_progressive_kv(true, true));
        assert!(!cow_bypasses_progressive_kv(false, false));
        assert!(!cow_bypasses_progressive_kv(false, true));
    }

    #[test]
    fn cow_geometry_admits_qwen36_and_sensenova_and_refuses_unsupported_shapes() {
        let qwen36 = CowKvGeometry {
            attend_slots: 10,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        assert!(qwen36.is_supported());
        // 10 layers * 2 kv_heads * 128 tokens * 2 (K+V) * (256 codes + 16 scale bytes) = 1,392,640 B.
        assert_eq!(qwen36.bytes_per_block(), 1_392_640);

        let qwen36_hadamard = CowKvGeometry {
            kv_transform: KvTransformMeta::FWHT_Q8_D256,
            ..qwen36
        };
        assert!(qwen36_hadamard.is_supported());

        let sensenova = CowKvGeometry {
            attend_slots: 14,
            heads_q: 8,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        assert!(sensenova.is_supported());

        let d128_g8 = CowKvGeometry {
            head_dim: 128,
            ..qwen36
        };
        assert!(d128_g8.is_supported());
        // 10 layers * 2 kv_heads * 128 tokens * 2 (K+V) * (128 codes + 8 scale bytes) = 696,320 B.
        assert_eq!(d128_g8.bytes_per_block(), 696_320);

        let d128_g4 = CowKvGeometry {
            heads_q: 8,
            head_dim: 128,
            ..qwen36
        };
        assert!(d128_g4.is_supported());

        let d128_g16 = CowKvGeometry {
            heads_q: 32,
            head_dim: 128,
            ..qwen36
        };
        assert!(d128_g16.is_supported());

        let d512_g4 = CowKvGeometry {
            heads_q: 8,
            heads_kv: 2,
            head_dim: 512,
            attend_slots: 4,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        assert!(d512_g4.is_supported());
        assert_eq!(d512_g4.bytes_per_block(), 1_114_112);
        assert!(
            !CowKvGeometry {
                kv_transform: KvTransformMeta::FWHT_Q8_D256,
                ..d512_g4
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                heads_q: 16,
                ..d512_g4
            }
            .is_supported()
        );

        // Exhaustive contract parity with kv8_bt_supports_attn_geom across (D, G, heads_kv bounds).
        #[cfg(feature = "native-cuda")]
        for hkv in [0usize, 1, 2, 64, 65, usize::MAX] {
            for hd in [64usize, 128, 256, 512] {
                for g in [1usize, 2, 3, 4, 8, 12, 16, 32] {
                    let Some(hq) = hkv.checked_mul(g) else {
                        continue;
                    };
                    let geom = CowKvGeometry {
                        heads_q: hq,
                        heads_kv: hkv,
                        head_dim: hd,
                        q8_kv: true,
                        attend_slots: 1,
                        kv_transform: KvTransformMeta::NONE,
                    };
                    let want =
                        crate::kernels::cuda::resident::kv8_block_table::kv8_bt_supports_attn_geom(
                            hq, hkv, hd,
                        );
                    assert_eq!(
                        geom.is_supported(),
                        want,
                        "CowKvGeometry::is_supported drifted from kv8_bt_supports_attn_geom at hkv={hkv} hd={hd} g={g}"
                    );
                }
            }
        }

        // FP16 KV, D=128 FWHT_Q8_D256, and unsupported head_dim / GQA ratios are refused cleanly.
        assert!(
            !CowKvGeometry {
                q8_kv: false,
                ..qwen36
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                kv_transform: KvTransformMeta::FWHT_Q8_D256,
                ..d128_g8
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                kv_transform: KvTransformMeta::FWHT_Q8_D256,
                ..d128_g16
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                heads_q: 4,
                ..d128_g8
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                head_dim: 64,
                ..qwen36
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                heads_q: 12,
                ..qwen36
            }
            .is_supported()
        );
        assert!(
            !CowKvGeometry {
                attend_slots: 0,
                ..qwen36
            }
            .is_supported()
        );
    }

    #[test]
    fn cow_accounting_separates_logical_commitments_from_physical_allocation_and_transient_peak() {
        // 4 concurrent Qwen3.6 sessions sharing 30 blocks (3840 tok) + 2 private blocks each =
        // 128 logical blocks backed by 38 physical blocks (90 blocks deduplicated).
        let acct = CowBlockAccounting {
            total_blocks: 65,
            usable_blocks: 64,
            logical_committed_blocks: 128,
            physical_in_use_blocks: 38,
            reserved_private_blocks: 8,
            cow_transient_peak_blocks: 1,
            bytes_per_block: 1_392_640,
        };
        assert_eq!(acct.deduplicated_blocks(), 90);
        assert_eq!(acct.physical_vram_saved_bytes(), 90 * 1_392_640);
        assert!(acct.can_admit_cow_mutation(25));
        assert!(!acct.can_admit_cow_mutation(26)); // 38 + 26 + 1 transient = 65 > 64 usable
    }

    #[test]
    fn plan_cow_pool_blocks_reserves_recurrent_state_and_caps_at_logical_ceiling() {
        let bpb = 1_392_640usize; // Qwen3.6 10 layers
        let delta = 30 * 1024 * 1024u64; // ~30 MiB recurrent per session
        let keep_free = 1024 * 1024 * 1024u64; // 1 GiB headroom
        // Roomy card (8 GiB free) with 4 sessions @ 4096 ceiling (32 blocks each):
        // caps at 4 * 32 + 1 = 129 blocks instead of greedily consuming all 8 GiB.
        assert_eq!(
            plan_cow_pool_blocks(8 << 30, keep_free, delta, 4, 4096, bpb),
            129
        );
        assert_eq!(
            plan_cow_pool_blocks_with_reserved(8 << 30, keep_free, delta, 4, 4096, bpb, 16),
            145
        );
        // Tight card: leaves keep_free + 4 * delta untouched and allocates only remaining blocks.
        let tight_free = keep_free + 4 * delta + (bpb as u64) * 20;
        assert_eq!(
            plan_cow_pool_blocks(tight_free, keep_free, delta, 4, 4096, bpb),
            20
        );
        // Insufficient for even 2 blocks (NULL + 1 usable): returns 0.
        assert_eq!(
            plan_cow_pool_blocks(
                keep_free + 4 * delta + bpb as u64,
                keep_free,
                delta,
                4,
                4096,
                bpb
            ),
            0
        );
        // Reserved staging blocks count toward the minimum but not the sequence ceiling.
        let exact_min = keep_free + 4 * delta + (bpb as u64) * 18;
        assert_eq!(
            plan_cow_pool_blocks_with_reserved(exact_min, keep_free, delta, 4, 4096, bpb, 16),
            18
        );
        assert_eq!(
            plan_cow_pool_blocks_with_reserved(exact_min - 1, keep_free, delta, 4, 4096, bpb, 16),
            0
        );
    }

    #[test]
    fn cascade_tc_env_switch_splits_and_part_bytes() {
        assert_eq!(
            cascade_tc_enabled_from_raw(None, false).unwrap(),
            (false, "auto")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("auto"), false).unwrap(),
            (false, "auto")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("  "), false).unwrap(),
            (false, "auto")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("0"), false).unwrap(),
            (false, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("off"), false).unwrap(),
            (false, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("1"), false).unwrap(),
            (true, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("true"), false).unwrap(),
            (true, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("on"), false).unwrap(),
            (true, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(None, true).unwrap(),
            (true, "auto")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("auto"), true).unwrap(),
            (true, "auto")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("0"), true).unwrap(),
            (false, "env")
        );
        assert_eq!(
            cascade_tc_enabled_from_raw(Some("off"), true).unwrap(),
            (false, "env")
        );
        assert!(cascade_tc_enabled_from_raw(Some("maybe"), false).is_err());
        assert!(is_cascade_tc_qualified_device((8, 6), false, [16, 2, 256]));
        assert!(!is_cascade_tc_qualified_device((8, 6), true, [16, 2, 256]));
        assert!(!is_cascade_tc_qualified_device((8, 9), false, [16, 2, 256]));
        assert!(!is_cascade_tc_qualified_device((8, 6), false, [16, 2, 128]));
        assert!(!is_cascade_tc_qualified_device((8, 6), false, [16, 4, 256]));
        assert!(!is_cascade_tc_qualified_device((8, 6), false, [0, 0, 256]));

        assert_eq!(cascade_tc_prefix_splits(82, 82, 2), 41);
        assert_eq!(cascade_tc_prefix_splits(82, 20, 2), 10);
        assert_eq!(cascade_tc_prefix_splits(2, 82, 2), 1);
        assert_eq!(
            cascade_tc_prefix_part_bytes(4, 16, 2, 256, 41),
            Some(5_415_936)
        );
        assert_eq!(
            cascade_tc_prefix_part_bytes(8, 16, 2, 256, 41),
            Some(5_415_936)
        );
        // Active TC cascade excludes WindowGraph capture so per-sequence block tables cannot alias.
        assert_eq!(
            window_graph_cascade_key_for(CascadeAttnPolicy::ExplicitOptIn, true, 4, 8192),
            None
        );
        assert_eq!(
            window_graph_cascade_key_for(CascadeAttnPolicy::ExplicitOptIn, false, 4, 8192),
            Some(8192)
        );
        assert_eq!(
            window_graph_cascade_key_for(CascadeAttnPolicy::QualifiedAuto, true, 4, 8192),
            Some(0)
        );
        assert_eq!(
            window_graph_cascade_key_for(CascadeAttnPolicy::QualifiedAuto, true, 4, 32768),
            None
        );
        assert!(is_cascade_tc_geom([16, 2, 256]));
        assert!(is_cascade_tc_geom([16, 4, 128]));
        assert!(is_cascade_tc_geom([16, 2, 128]));
        assert!(is_cascade_tc_geom([16, 1, 128]));
        assert!(!is_cascade_tc_geom([16, 4, 256]));
        assert!(!is_cascade_tc_geom([16, 8, 128]));
        assert!(!is_cascade_tc_geom([16, 0, 128]));
    }

    #[test]
    fn cascade_attn_env_switch_is_default_off_and_common_prefix_detects_divergence() {
        // Unqualified GPUs stay off when unset/auto while preserving explicit =1 opt-in.
        assert_eq!(
            cascade_attn_policy_from_raw(None, false).unwrap(),
            CascadeAttnPolicy::Disabled
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some(""), false).unwrap(),
            CascadeAttnPolicy::Disabled
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("auto"), false).unwrap(),
            CascadeAttnPolicy::Disabled
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("0"), false).unwrap(),
            CascadeAttnPolicy::Disabled
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("1"), false).unwrap(),
            CascadeAttnPolicy::ExplicitOptIn
        );
        assert!(cascade_attn_policy_from_raw(Some("invalid-val"), false).is_err());

        // Qualified discrete sm_86/sm_89 GPUs resolve unset/auto to QualifiedAuto and keep =0 rollback.
        assert_eq!(
            cascade_attn_policy_from_raw(None, true).unwrap(),
            CascadeAttnPolicy::QualifiedAuto
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("auto"), true).unwrap(),
            CascadeAttnPolicy::QualifiedAuto
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("0"), true).unwrap(),
            CascadeAttnPolicy::Disabled
        );
        assert_eq!(
            cascade_attn_policy_from_raw(Some("1"), true).unwrap(),
            CascadeAttnPolicy::ExplicitOptIn
        );
        assert!(cascade_attn_policy_from_raw(Some("invalid-val"), true).is_err());

        // Hardware capability gate: discrete sm_86 and sm_89 only.
        assert!(is_cascade_qualified_device((8, 6), false));
        assert!(is_cascade_qualified_device((8, 9), false));
        assert!(!is_cascade_qualified_device((8, 6), true));
        assert!(!is_cascade_qualified_device((8, 9), true));
        assert!(!is_cascade_qualified_device((7, 5), false));
        assert!(!is_cascade_qualified_device((7, 2), true));

        // Crossover threshold boundaries for QualifiedAuto vs ExplicitOptIn vs Disabled.
        assert!(!CascadeAttnPolicy::Disabled.should_dispatch(8, 65_536));
        assert!(!CascadeAttnPolicy::ExplicitOptIn.should_dispatch(1, 65_536));
        assert!(CascadeAttnPolicy::ExplicitOptIn.should_dispatch(2, 128));
        assert!(!CascadeAttnPolicy::ExplicitOptIn.should_dispatch(2, 64));

        assert!(!CascadeAttnPolicy::QualifiedAuto.should_dispatch(1, 65_536));
        assert!(!CascadeAttnPolicy::QualifiedAuto.should_dispatch(2, 32_768));
        assert!(!CascadeAttnPolicy::QualifiedAuto.should_dispatch(3, 32_768));
        assert!(CascadeAttnPolicy::QualifiedAuto.should_dispatch(2, 65_536));
        assert!(!CascadeAttnPolicy::QualifiedAuto.should_dispatch(4, 16_384));
        assert!(CascadeAttnPolicy::QualifiedAuto.should_dispatch(4, 32_768));
        assert!(CascadeAttnPolicy::QualifiedAuto.should_dispatch(8, 32_768));
        assert!(CascadeAttnPolicy::QualifiedAuto.should_dispatch(8, 65_536));

        // Single sequence: never cascades.
        assert_eq!(
            common_shared_prefix_blocks_from_tables(&[(&[1, 2, 3], 300)]),
            0
        );
        // 3 sequences share blocks 1, 2, 3, diverge at block 3 (ids 4, 5, 6), all pos >= 384.
        assert_eq!(
            common_shared_prefix_blocks_from_tables(&[
                (&[1, 2, 3, 4], 400),
                (&[1, 2, 3, 5], 450),
                (&[1, 2, 3, 6], 384),
            ]),
            3
        );
        // If one sequence is at pos 255 (still inside block 1), shared full prefix caps at 1 block
        // so every sequence has strictly >= 1 suffix token beyond shared_prefix_tokens.
        assert_eq!(
            common_shared_prefix_blocks_from_tables(&[(&[1, 2, 3, 4], 400), (&[1, 2, 3, 5], 255),]),
            1
        );
        // NULL block (0) immediately stops prefix match.
        assert_eq!(
            common_shared_prefix_blocks_from_tables(&[(&[1, 0, 3], 400), (&[1, 0, 3], 400)]),
            1
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_pool_qwen36_geometry_dedup_snapshot_parity_and_tenant_isolation() {
        use crate::family::kv_format::KvRowShape;
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present(
            "cuda_step_cow_pool_qwen36_geometry_dedup_snapshot_parity_and_tenant_isolation",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");

        // Qwen3.6 global attention geometry: 10 global attention layers, G=8 (hq=16, hkv=2, D=256),
        // Int8G32, paired with 4 small recurrent DeltaNet slots to verify mixed snapshot round-trip.
        let geom = CowKvGeometry {
            attend_slots: 10,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let pool = StepCowPool::open_for_test(&ctx, geom, 17, 8).expect("open test cow pool");
        let layout = StepStateLayout::builder(512)
            .recurrent(4, 64, 128)
            .attention_uniform(
                10,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("qwen36 layout");

        let params_a = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params a");
        let params_b = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params b");
        let params_c = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params c");
        let state_a = State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout)
            .expect("external kv state a");
        let state_b = State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout)
            .expect("external kv state b");
        let state_c = State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout)
            .expect("external kv state c");
        assert!(state_a.is_external_kv());

        let mut cow_a = pool.new_part(&ctx, &stream, &params_a).expect("cow a");
        let mut cow_b = pool.new_part(&ctx, &stream, &params_b).expect("cow b");
        let mut cow_c = pool.new_part(&ctx, &stream, &params_c).expect("cow c");

        // Build a deterministic 256-token (2 full 128-token blocks) canonical snapshot.
        let shape = state_a.snapshot_shape();
        let fed = 256usize;
        let total_bytes = shape.bytes(fed).expect("snapshot bytes");
        assert_eq!(
            state_a
                .snapshot_bytes(fed)
                .expect("external-KV snapshot_bytes must succeed"),
            total_bytes
        );
        let payload: Vec<u8> = (0..total_bytes)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        let snap = StateSnapshot::from_parts(shape.clone(), fed, payload.clone()).expect("snap");
        // Production snapshot keys always have `fed + 1` tokens (1 pending token after `fed`).
        let tokens: Vec<u32> = (0..=fed as u32).map(|t| 1000 + t).collect();

        // Session A imports cold (0 GPU matches), populates 2 physical blocks, and publishes them.
        let matched_a = cow_a
            .import_snapshot(
                &stream,
                &state_a,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("import a");
        assert_eq!(matched_a, 0);
        let roundtrip_a = cow_a
            .export_snapshot(&stream, &state_a, None, fed)
            .expect("export a");
        assert_eq!(roundtrip_a.buffer(), payload.as_slice());

        // Session B imports the exact same prefix under the same tenant scope:
        // all 256 tokens pin in VRAM with ZERO duplicate physical blocks!
        let matched_b = cow_b
            .import_snapshot(
                &stream,
                &state_b,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("import b");
        assert_eq!(matched_b, 256);
        let acct = pool.accounting(fed * 2);
        assert_eq!(acct.logical_committed_blocks, 4);
        assert_eq!(acct.physical_in_use_blocks, 2);
        assert_eq!(acct.deduplicated_blocks(), 2);
        assert_eq!(acct.physical_vram_saved_bytes(), 2 * 1_392_640);
        assert!(acct.can_admit_cow_mutation(1));
        let roundtrip_b = cow_b
            .export_snapshot(&stream, &state_b, None, fed)
            .expect("export b");
        assert_eq!(roundtrip_b.buffer(), payload.as_slice());

        // Fork Session B at token 256 (block 2) and CoW-mutate block 1 (token 128):
        // physical blocks increase cleanly while Session A stays bit-identical!
        cow_b
            .ensure_writable(&ctx, &stream, 128, 257, pool.active_namespace())
            .expect("cow fork b");
        assert_eq!(pool.pool_rc().borrow().stats().in_use_blocks, 4);
        let roundtrip_a_after_fork = cow_a
            .export_snapshot(&stream, &state_a, None, fed)
            .expect("export a after fork");
        assert_eq!(roundtrip_a_after_fork.buffer(), payload.as_slice());

        // Switch tenant scope and verify ZERO cross-tenant GPU prefix hit for Session C.
        pool.set_tenant_scope(Some("tenant-isolated"));
        let matched_c = cow_c
            .import_snapshot(
                &stream,
                &state_c,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("import c under new tenant");
        assert_eq!(matched_c, 0);

        // Hadamard KV (`FWHT_Q8_D256`) binds a distinct representation namespace from `NONE`.
        let hadamard_pool = StepCowPool::open_for_test(
            &ctx,
            CowKvGeometry {
                kv_transform: KvTransformMeta::FWHT_Q8_D256,
                ..geom
            },
            5,
            4,
        )
        .expect("open hadamard test pool");
        hadamard_pool.bind_identity("unit-weights-v1", None, None, 1, false, false);
        pool.bind_identity("unit-weights-v1", None, None, 1, false, false);
        assert_ne!(
            hadamard_pool.active_namespace(),
            pool.active_namespace(),
            "FWHT_Q8_D256 must never collide with NONE in GPU CoW namespace"
        );

        drop(cow_a);
        drop(cow_b);
        drop(cow_c);
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_pool_active_host_staged_import_parity_and_release() {
        use crate::family::kv_format::KvRowShape;
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::{AsyncStageOwner, SnapshotStage, State};
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_pool_active_host_staged_import_parity_and_release") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let geom = CowKvGeometry {
            attend_slots: 10,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let plain = StepCowPool::open_for_test(&ctx, geom, 40, 12).expect("open plain cow pool");
        assert!(!plain.active_host_stage_enabled());
        assert_eq!(
            plain.pool_rc().borrow().in_use_blocks(),
            0,
            "default-off construction must not reserve staging blocks"
        );
        drop(plain);
        let pool = StepCowPool::open_for_test_with_active_host_stage(&ctx, geom, 40, 12)
            .expect("open staged cow pool");
        assert!(pool.active_host_stage_enabled());
        let pool_rc = pool.pool_rc();
        let reserved = pool_rc.borrow().in_use_blocks();
        assert_eq!(
            reserved,
            ACTIVE_HOST_KV_STAGE_WAVE_BLOCKS * 2,
            "active-host stage must reserve exactly 2 * wave_blocks from GpuKvBlockPool"
        );
        let layout = StepStateLayout::builder(1536)
            .recurrent(4, 64, 128)
            .attention_uniform(
                10,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("qwen36 layout");
        let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params");
        let state = State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout)
            .expect("external kv state");
        let mut cow = pool.new_part(&ctx, &stream, &params).expect("cow part");
        let shape = state.snapshot_shape();
        // 8 full blocks in wave 0, one full block plus a 37-token partial tail in wave 1.
        let fed = 9 * COW_KV_BLOCK_TOKENS + 37;
        let total_bytes = shape.bytes(fed).expect("snapshot bytes");
        let payload: Vec<u8> = (0..total_bytes)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let snap = StateSnapshot::from_parts(shape.clone(), fed, payload.clone()).expect("snap");
        let tokens: Vec<u32> = (0..=fed as u32).map(|t| 2000 + t).collect();
        let matched = cow
            .import_snapshot_staged(
                &ctx,
                &stream,
                &state,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("staged import");
        assert_eq!(matched, 0);
        let roundtrip = cow
            .export_snapshot(&stream, &state, None, fed)
            .expect("export staged snapshot");
        assert_eq!(roundtrip.buffer(), payload.as_slice());
        // The staged export returns the bytes of the direct export; a 4 KiB stage splits the
        // block runs across many chunks.
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 4096).expect("snapshot stage");
        let staged = cow
            .export_snapshot_staged(&ctx, &stream, &mut stage, &state, None, fed)
            .expect("staged export");
        assert_eq!(staged.buffer(), roundtrip.buffer());
        // Re-import a shorter snapshot on the same handle and verify that the full-block staged
        // copy clears stale tail tokens left by the previous longer restore.
        let shorter_fed = 2 * COW_KV_BLOCK_TOKENS + 7;
        let shorter_total = shape.bytes(shorter_fed).expect("shorter snapshot bytes");
        let shorter_payload: Vec<u8> = (0..shorter_total)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 2) ^ 0x5a) & 0xff) as u8)
            .collect();
        let shorter_snap =
            StateSnapshot::from_parts(shape.clone(), shorter_fed, shorter_payload.clone())
                .expect("snap");
        // Distinct prompt tokens so this import misses the prefix cache published by the first
        // import and stages every block (including the partial tail block).
        let shorter_tokens: Vec<u32> = (0..=shorter_fed as u32).map(|t| 9000 + t).collect();
        let shorter_matched = cow
            .import_snapshot_staged(
                &ctx,
                &stream,
                &state,
                &shorter_snap,
                Some(&shorter_tokens),
                pool.active_namespace(),
            )
            .expect("shorter staged import");
        assert_eq!(shorter_matched, 0);
        let shorter_roundtrip = cow
            .export_snapshot(&stream, &state, None, shorter_fed)
            .expect("export shorter snapshot");
        assert_eq!(shorter_roundtrip.buffer(), shorter_payload.as_slice());
        // The staged export of the shorter snapshot (a partial tail block) matches too. The step
        // dispatch through an enabled stage owner takes the staged path.
        let shorter_staged = cow
            .export_snapshot_staged(&ctx, &stream, &mut stage, &state, None, shorter_fed)
            .expect("staged export of the shorter snapshot");
        assert_eq!(shorter_staged.buffer(), shorter_roundtrip.buffer());
        let via_step = export_step_snapshot(
            &ctx,
            &stream,
            &state,
            None,
            Some(&cow),
            &AsyncStageOwner::new(true),
            shorter_fed,
        )
        .expect("export through the step dispatch");
        assert_eq!(via_step.buffer(), shorter_roundtrip.buffer());
        let padded_fed = 3 * COW_KV_BLOCK_TOKENS;
        let padded = cow
            .export_snapshot(&stream, &state, None, padded_fed)
            .expect("export padded snapshot");
        let padded_staged = cow
            .export_snapshot_staged(&ctx, &stream, &mut stage, &state, None, padded_fed)
            .expect("staged export of the padded snapshot");
        assert_eq!(padded_staged.buffer(), padded.buffer());
        let layer_bytes = staged_layer_snapshot_bytes(padded_fed, 2, 256).expect("layer bytes");
        let layer_total = layer_bytes * 10;
        let at = padded.buffer().len() - layer_total;
        let scale_unit = (256usize / 32) * 2;
        let units = [256usize, scale_unit, 256usize, scale_unit];
        let mut nonzero_stale = 0usize;
        for layer in 0..10 {
            let layer_base = at + layer * layer_bytes;
            let mut plane_base = layer_base;
            for &unit in &units {
                for head in 0..2 {
                    let head_base = plane_base + head * padded_fed * unit;
                    let tail = &padded.buffer()
                        [head_base + shorter_fed * unit..head_base + padded_fed * unit];
                    nonzero_stale += tail.iter().filter(|&&b| b != 0).count();
                }
                plane_base += 2 * padded_fed * unit;
            }
        }
        assert_eq!(
            nonzero_stale, 0,
            "staged restore must clear stale tail tokens"
        );
        drop(cow);
        drop(pool);
        // The two full-block publications leave 9 + 2 = 11 prefix-cache pins; all staging and
        // sequence pins must already be released before evicting those cache entries.
        let usable = pool_rc.borrow().usable_blocks();
        let evicted = pool_rc
            .borrow_mut()
            .evict_lru(usable)
            .expect("evict cached prefix blocks");
        assert_eq!(
            evicted, 11,
            "only the published prefix-cache blocks may remain"
        );
        assert_eq!(
            pool_rc.borrow().in_use_blocks(),
            0,
            "active-host staging and sequence blocks must all return to GpuKvBlockPool"
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_pool_pre_mutation_exhaustion_rollback_and_reclaim() {
        use crate::family::kv_format::KvRowShape;
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_pool_pre_mutation_exhaustion_rollback_and_reclaim") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");

        // Tight 3-block slab (block 0 NULL + 2 usable blocks): two sessions share both blocks,
        // leaving 0 free physical blocks so a pre-mutation CoW fork must fail atomically.
        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let pool = StepCowPool::open_for_test(&ctx, geom, 3, 4).expect("tight cow pool");
        let layout = StepStateLayout::builder(512)
            .recurrent(2, 32, 64)
            .attention_uniform(
                2,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("layout");
        let params_a = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params a");
        let params_b = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params b");
        let state_a =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state a");
        let state_b =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state b");
        let mut cow_a = pool.new_part(&ctx, &stream, &params_a).expect("cow a");
        let mut cow_b = pool.new_part(&ctx, &stream, &params_b).expect("cow b");

        let fed = 256usize;
        let shape = state_a.snapshot_shape();
        let payload: Vec<u8> = (0..shape.bytes(fed).expect("bytes"))
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let snap = StateSnapshot::from_parts(shape, fed, payload.clone()).expect("snap");
        // Production snapshot keys always have `fed + 1` tokens (1 pending token after `fed`).
        let tokens: Vec<u32> = (0..=fed as u32).map(|t| 2000 + t).collect();

        assert_eq!(
            cow_a
                .import_snapshot(
                    &stream,
                    &state_a,
                    &snap,
                    Some(&tokens),
                    pool.active_namespace()
                )
                .expect("import a"),
            0
        );
        assert_eq!(
            cow_b
                .import_snapshot(
                    &stream,
                    &state_b,
                    &snap,
                    Some(&tokens),
                    pool.active_namespace()
                )
                .expect("import b"),
            256
        );
        assert_eq!(pool.pool_rc().borrow().stats().in_use_blocks, 2);
        assert_eq!(pool.pool_rc().borrow().stats().available_blocks, 0);

        // Attempting to CoW-mutate shared block 1 with 0 free physical blocks fails cleanly
        // without corrupting Session A or leaking blocks.
        let err = cow_b.ensure_writable(&ctx, &stream, 128, 129, pool.active_namespace());
        assert!(err.is_err(), "exhausted CoW mutation must refuse cleanly");
        assert_eq!(pool.pool_rc().borrow().stats().in_use_blocks, 2);
        assert_eq!(pool.pool_rc().borrow().stats().alloc_failures_total, 1);
        let check_a = cow_a
            .export_snapshot(&stream, &state_a, None, fed)
            .expect("export a after refused cow");
        assert_eq!(check_a.buffer(), payload.as_slice());

        // Dropping Session B releases its shared pins; dropping Session A returns all blocks
        // cleanly to reclaimable cache (available via LRU eviction on next allocation).
        drop(cow_b);
        drop(cow_a);
        let mut cow_reuse = pool.new_part(&ctx, &stream, &params_a).expect("cow reuse");
        cow_reuse
            .ensure_writable(&ctx, &stream, 0, 256, pool.active_namespace())
            .expect("reclaimed blocks must be re-allocatable after drop");
        assert_eq!(pool.pool_rc().borrow().stats().in_use_blocks, 2);
        drop(cow_reuse);
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_pool_resource_ledger_conservation() {
        use crate::family::cell_pool::CellPool;
        use crate::family::kv_format::KvRowShape;
        use crate::family::mem::resource_ledger::{
            PooledKvLedgerInput, ResourceCategory, ResourceLedger,
        };
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_pool_resource_ledger_conservation") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let geom = CowKvGeometry {
            attend_slots: 4,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let pool = StepCowPool::open_for_test(&ctx, geom, 9, 4).expect("cow pool");
        let slab_bytes = pool.pool_rc().borrow().total_vram_bytes() as u64;
        let bpb = pool.pool_rc().borrow().bytes_per_block() as u64;
        let layout = StepStateLayout::builder(512)
            .recurrent(2, 32, 64)
            .attention_uniform(
                4,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("layout");
        let params_a = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params a");
        let params_b = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params b");
        let state_a =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state a");
        let state_b =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state b");

        let ledger = ResourceLedger::cuda_arc(&ctx).unwrap();
        let dom = ledger.canonical_device_domain();
        let before_adopted = ledger.snapshot().domain(dom);
        adopt_step_initial_ledger(&state_a, Some(&pool), &ledger, None);
        let after_adopted = ledger.snapshot().domain(dom);
        assert_eq!(
            after_adopted.committed_physical_bytes(),
            before_adopted.committed_physical_bytes(),
            "adopt_step_initial_ledger must conserve total committed device bytes"
        );

        let mut cow_a = pool.new_part(&ctx, &stream, &params_a).expect("cow a");
        let mut cow_b = pool.new_part(&ctx, &stream, &params_b).expect("cow b");
        let fed = 256usize;
        let shape = state_a.snapshot_shape();
        let payload = vec![0x2Au8; shape.bytes(fed).expect("bytes")];
        let snap = StateSnapshot::from_parts(shape, fed, payload).expect("snap");
        let tokens: Vec<u32> = (0..=fed as u32).map(|t| 5000 + t).collect();
        cow_a
            .import_snapshot(
                &stream,
                &state_a,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("import a");
        cow_b
            .import_snapshot(
                &stream,
                &state_b,
                &snap,
                Some(&tokens),
                pool.active_namespace(),
            )
            .expect("import b");

        let cpool = CellPool::new(512);
        let summary = step_kv_backing_summary(&state_a, Some(&pool));
        ledger.record_pooled_kv(PooledKvLedgerInput {
            domain: dom,
            pool: &cpool,
            summary,
            total_parts: 2,
            reclaimable_parts: 0,
            logical_parts_ceiling: 4,
            backed_linear_kv_bytes: 0,
            logical_kv_bytes: 0,
            active_occupied_tokens: 0,
            warm_idle_kv_bytes: 0,
            pending_credit_cells: 0,
            logical_ceiling_cells: 512,
            transient_resize_bytes: 0,
        });
        let kv_m = ledger.snapshot().category(dom, ResourceCategory::GlobalKv);
        assert_eq!(kv_m.backed_bytes, slab_bytes);
        assert_eq!(kv_m.occupied_bytes, 2 * bpb);
        assert_eq!(kv_m.shared_bytes, 2 * bpb);
        assert!(kv_m.logical_bytes >= slab_bytes);

        cow_b
            .ensure_writable(&ctx, &stream, 128, 257, pool.active_namespace())
            .expect("cow fork b");
        let summary_forked = step_kv_backing_summary(&state_a, Some(&pool));
        ledger.record_pooled_kv(PooledKvLedgerInput {
            domain: dom,
            pool: &cpool,
            summary: summary_forked,
            total_parts: 2,
            reclaimable_parts: 0,
            logical_parts_ceiling: 4,
            backed_linear_kv_bytes: 0,
            logical_kv_bytes: 0,
            active_occupied_tokens: 0,
            warm_idle_kv_bytes: 0,
            pending_credit_cells: 0,
            logical_ceiling_cells: 512,
            transient_resize_bytes: 0,
        });
        let kv_forked = ledger.snapshot().category(dom, ResourceCategory::GlobalKv);
        assert_eq!(kv_forked.occupied_bytes, 4 * bpb);
        drop(cow_b);
        drop(cow_a);
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_dormant_tiered_eviction_shared_prefix_and_snapshot_roundtrip() {
        use crate::family::kv_format::KvRowShape;
        use crate::family::step::chunk_identity::{
            CausalChunkNamespace, CausalNamespaceSpec, RopeAndLayoutSpec,
        };
        use crate::family::step::dormant_exec::{
            DormantExecConfig, DormantMode, StepDormantExecutor,
        };
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::{SnapshotStage, State};
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present(
            "cuda_step_cow_dormant_tiered_eviction_shared_prefix_and_snapshot_roundtrip",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");

        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        // 8 total blocks => 7 usable physical GPU blocks (896 tok), logical ceiling 12 blocks (1536 tok).
        let pool = StepCowPool::open_for_test(&ctx, geom, 8, 12).expect("tiered cow pool");
        let layout = StepStateLayout::builder(1536)
            .recurrent(2, 32, 64)
            .attention_uniform(
                2,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("layout");
        let rope_and_layout = RopeAndLayoutSpec {
            k_format: KV_INT8_G32,
            v_format: KV_INT8_G32,
            heads_kv: 2,
            head_dim: 256,
            block_tokens: 128,
            attend_slots: 2,
            delta_slots: 2,
            rot_dims: 64,
            rope_sections: [11, 11, 10, 0],
            freq_base: 1_000_000.0,
            rope_factor: 1.0,
            original_context: 1536,
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x11; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: rope_and_layout.digest(),
            tenant_scope: [0x44; 32],
        });
        let nvme_tmp = tempfile::tempdir().expect("nvme tempdir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(nvme_tmp.path(), std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 nvme tempdir");
        }
        let cfg = DormantExecConfig {
            mode: DormantMode::Exact,
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            top_k: 512,
            adaptive_every: 8,
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.97,
            rank: 16,
            sink: 128,
            recent: 128,
            ema_decay: 0.75,
            stall_threshold: 0.10,
            zero_evicted: true,
            compact_vram: false,
            host_attn: false,
            sparse_prefill: false,
            block_sketch: false,
            block_only: false,
            block_sketch_sub_tokens: 0,
            prefill_cold_blocks: 64,
            // Small RAM budget forces spill into local NVMe as well.
            park_budget_bytes: 512 * 1024,
            nvme_dir: Some(nvme_tmp.path().to_path_buf()),
            nvme_max_bytes: Some(64 * 1024 * 1024),
            peer: None,
        };

        // Negative control: Sparse mode must fail closed with GPU CoW.
        let mut sparse_cfg = cfg.clone();
        sparse_cfg.mode = DormantMode::Sparse;
        assert!(
            StepDormantExecutor::new_cow_backed(&ctx, 2, 16, 2, 256, 1536, 7, 2, sparse_cfg, ns)
                .is_err(),
            "Sparse + GPU CoW must fail closed"
        );

        let dormant = StepDormantExecutor::new_cow_backed(&ctx, 2, 16, 2, 256, 1536, 7, 2, cfg, ns)
            .expect("cow-backed dormant executor");
        assert!(dormant.is_cow_backed());
        assert!(!dormant.is_bounded_hot_pool());

        let params_a = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params a");
        let params_b = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params b");
        let state_a =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state a");
        let state_b =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state b");
        let mut cow_a = pool.new_part(&ctx, &stream, &params_a).expect("cow a");
        let mut cow_b = pool.new_part(&ctx, &stream, &params_b).expect("cow b");

        let fed = 896usize; // 7 full blocks == entire physical GPU slab!
        let shape = state_a.snapshot_shape();
        let payload: Vec<u8> = (0..shape.bytes(fed).expect("bytes"))
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 4)) & 0xff) as u8)
            .collect();
        let snap = StateSnapshot::from_parts(shape, fed, payload.clone()).expect("snap");
        let tokens: Vec<u32> = (0..=fed as u32).map(|t| 7000 + t).collect();

        assert_eq!(
            cow_a
                .import_snapshot(
                    &stream,
                    &state_a,
                    &snap,
                    Some(&tokens),
                    pool.active_namespace(),
                )
                .expect("import a"),
            0
        );
        dormant
            .note_cow_restored_tokens(&tokens, fed)
            .expect("sync chain a");
        assert_eq!(
            cow_b
                .import_snapshot(
                    &stream,
                    &state_b,
                    &snap,
                    Some(&tokens),
                    pool.active_namespace(),
                )
                .expect("import b"),
            896
        );
        assert!(dormant.can_capture_graph_with_cow(896, Some(cow_a.handle().has_cold_blocks())));

        // Watermark eviction on Session A parks middle blocks into RAM/NVMe and unmaps them from
        // Session A without zeroing Session B's shared physical blocks.
        let evicted = cow_a
            .evict_watermark_if_needed(&ctx, &stream, fed, Some(&dormant))
            .expect("evict watermark a");
        assert!(
            evicted,
            "expected watermark eviction on 7 hot blocks > high=6"
        );
        assert!(cow_a.handle().has_cold_blocks());
        assert!(!dormant.can_capture_graph_with_cow(896, Some(cow_a.handle().has_cold_blocks())));

        // Bit-identical tiered snapshot export on Session A (mixed hot GPU + cold RAM/NVMe)
        // AND unmodified hot export on Session B (shared blocks stayed intact!).
        let rt_a = cow_a
            .export_snapshot(&stream, &state_a, Some(&dormant), fed)
            .expect("tiered export a");
        assert_eq!(rt_a.buffer(), payload.as_slice());
        // The staged export takes the evicted blocks from host memory and the rest through the
        // page-locked slots; a 4 KiB stage interleaves evicted blocks with chunk-split runs.
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 4096).expect("snapshot stage");
        let staged_a = cow_a
            .export_snapshot_staged(&ctx, &stream, &mut stage, &state_a, Some(&dormant), fed)
            .expect("staged tiered export a");
        assert_eq!(staged_a.buffer(), rt_a.buffer());
        let rt_b = cow_b
            .export_snapshot(&stream, &state_b, None, fed)
            .expect("hot export b");
        assert_eq!(rt_b.buffer(), payload.as_slice());

        // Drop Session B (releasing its pins), then extend Session A beyond physical GPU slab
        // capacity (logical 1024 > physical 896): dormant eviction frees physical slots so growth
        // succeeds cleanly!
        drop(cow_b);
        let evicted_for_grow = cow_a
            .ensure_writable_with_dormant(
                &ctx,
                &stream,
                896,
                1024,
                pool.active_namespace(),
                Some(&dormant),
            )
            .expect("grow past physical slab");
        let _ = evicted_for_grow;
        assert_eq!(cow_a.handle().host_blocks().len(), 8);
        assert!(cow_a.handle().is_block_hot(7));
        let rt_a_prefix = cow_a
            .export_snapshot(&stream, &state_a, Some(&dormant), fed)
            .expect("tiered export a after grow");
        assert_eq!(rt_a_prefix.buffer(), payload.as_slice());

        // A latched executor refuses the writable check before any eviction: the ask sits in the
        // dormant branch, ahead of the block count (#653).
        dormant.test_latch("ensure writable");
        let hot_before = cow_a.handle().host_blocks().len();
        let refused = cow_a
            .ensure_writable_with_dormant(
                &ctx,
                &stream,
                896,
                1024,
                pool.active_namespace(),
                Some(&dormant),
            )
            .expect_err("a latched executor must refuse the writable check");
        assert!(
            format!("{refused:?}").contains("latched (test fault hook): ensure writable"),
            "{refused:?}"
        );
        assert_eq!(cow_a.handle().host_blocks().len(), hot_before);

        drop(cow_a);
        stream.synchronize().expect("sync");
    }

    /// The cow pool, the cow-backed dormant executor and the imported sequence that the
    /// snapshot and park entries read and write. The sequence holds 7 full blocks, more than the
    /// executor's high watermark of 6, so the import's watermark eviction parks a block in the
    /// cold tiers and an export or an anchor save reads it back.
    #[cfg(all(unix, feature = "native-cuda"))]
    mod latch_fixture {
        use super::*;
        use crate::family::kv_format::KvRowShape;
        use crate::family::parking::{PARK_FORMAT_VERSION, ParkIdentity, ParkProfile};
        use crate::family::session_park::{
            RecurrentKind, SessionParkConfig, SessionParkMode, SessionParkStore,
        };
        use crate::family::step::chunk_identity::{
            CausalChunkNamespace, CausalNamespaceSpec, RopeAndLayoutSpec,
        };
        use crate::family::step::dormant_exec::{
            DormantExecConfig, DormantMode, StepDormantExecutor,
        };
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::{AsyncStageOwner, State};
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};
        use std::os::unix::fs::PermissionsExt;
        use std::path::Path;

        /// The fixture's token count: 7 full blocks.
        pub(super) const FED: usize = 7 * COW_KV_BLOCK_TOKENS;

        /// The fields drop in this order: the part, then the executor, then the state and the
        /// pool they were built on, then the context.
        pub(super) struct LatchFixture {
            pub(super) cow: StepCowPart,
            pub(super) dormant: StepDormantExecutor,
            pub(super) state: State,
            pub(super) pool: StepCowPool,
            pub(super) params: DeviceBuffer,
            pub(super) layout: StepStateLayout,
            pub(super) ns: CausalChunkNamespace,
            /// `RopeAndLayoutSpec::digest` of the layout: the park identity's cache config.
            pub(super) layout_digest: [u8; 32],
            pub(super) snap: StateSnapshot,
            /// The prompt the snapshot holds: `FED + 1` tokens, an anchor key of `FED` fed.
            pub(super) tokens: Vec<u32>,
            /// Keeps the executor's NVMe spill directory alive.
            pub(super) nvme_tmp: tempfile::TempDir,
            pub(super) stream: DeviceStream,
            pub(super) ctx: CudaContext,
        }

        /// The exact-mode configuration of the tiered eviction test: 6 blocks is the high
        /// watermark, and a 512 KiB RAM budget lets the cold tiers spill into `nvme_dir`.
        fn latch_dormant_config(nvme_dir: std::path::PathBuf) -> DormantExecConfig {
            DormantExecConfig {
                mode: DormantMode::Exact,
                block_tokens: 128,
                sink_blocks: 1,
                recent_blocks: 1,
                low_watermark_blocks: 4,
                high_watermark_blocks: 6,
                top_k: 512,
                adaptive_every: 8,
                min_top_k: 128,
                max_top_k: 1024,
                target_mass: 0.97,
                rank: 16,
                sink: 128,
                recent: 128,
                ema_decay: 0.75,
                stall_threshold: 0.10,
                zero_evicted: true,
                compact_vram: false,
                host_attn: false,
                sparse_prefill: false,
                block_sketch: false,
                block_only: false,
                block_sketch_sub_tokens: 0,
                prefill_cold_blocks: 64,
                park_budget_bytes: 512 * 1024,
                nvme_dir: Some(nvme_dir),
                nvme_max_bytes: Some(64 * 1024 * 1024),
                peer: None,
            }
        }

        /// Builds the fixture, then imports `snap` through `import_step_snapshot` on the
        /// unlatched executor: the handle and the causal chain hold `FED` tokens and a block is
        /// cold.
        pub(super) fn new_latch_fixture() -> LatchFixture {
            let ctx = CudaContext::new().expect("cuda ctx");
            let stream = ctx.stream().expect("cuda stream");
            let geom = CowKvGeometry {
                attend_slots: 2,
                heads_q: 16,
                heads_kv: 2,
                head_dim: 256,
                q8_kv: true,
                kv_transform: KvTransformMeta::NONE,
            };
            // 16 blocks leave room for a second part next to the fixture's 7.
            let pool = StepCowPool::open_for_test(&ctx, geom, 16, 12).expect("cow pool");
            let layout = StepStateLayout::builder(1536)
                .recurrent(2, 32, 64)
                .attention_uniform(
                    2,
                    KV_INT8_G32,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    None,
                )
                .finalize()
                .expect("layout");
            let rope_and_layout = RopeAndLayoutSpec {
                k_format: KV_INT8_G32,
                v_format: KV_INT8_G32,
                heads_kv: 2,
                head_dim: 256,
                block_tokens: 128,
                attend_slots: 2,
                delta_slots: 2,
                rot_dims: 64,
                rope_sections: [11, 11, 10, 0],
                freq_base: 1_000_000.0,
                rope_factor: 1.0,
                original_context: 1536,
            };
            let layout_digest = rope_and_layout.digest();
            let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [0x11; 32],
                tokenizer_digest: [0x22; 32],
                adapter_digest: [0x33; 32],
                rope_and_layout_digest: layout_digest,
                tenant_scope: [0x44; 32],
            });
            let nvme_tmp = tempfile::tempdir().expect("nvme tempdir");
            std::fs::set_permissions(nvme_tmp.path(), std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 nvme tempdir");
            let config = latch_dormant_config(nvme_tmp.path().to_path_buf());
            let hot_blocks = pool.pool_rc().borrow().max_blocks().saturating_sub(1);
            let dormant = StepDormantExecutor::new_cow_backed(
                &ctx, 2, 16, 2, 256, 1536, hot_blocks, 2, config, ns,
            )
            .expect("cow-backed dormant executor");
            let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params");
            let mut state = State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout)
                .expect("external kv state");
            let mut cow = pool.new_part(&ctx, &stream, &params).expect("cow part");
            let bytes = state.snapshot_shape().bytes(FED).expect("snapshot bytes");
            let payload: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(73) ^ (i >> 4)) & 0xff) as u8)
                .collect();
            let snap =
                StateSnapshot::from_parts(state.snapshot_shape(), FED, payload).expect("snap");
            let tokens: Vec<u32> = (0..=FED as u32).map(|t| 7000 + t).collect();
            let forgot = import_step_snapshot(
                &ctx,
                &stream,
                &mut state,
                Some(&dormant),
                Some(&pool),
                Some(&mut cow),
                &AsyncStageOwner::new(false),
                &snap,
                Some(&tokens),
            )
            .expect("an executor that latched nothing imports the snapshot");
            assert!(
                forgot,
                "a cow-backed import asks the caller to forget dormant records"
            );
            assert_eq!(cow.handle().token_len(), FED);
            assert!(
                cow.handle().has_cold_blocks(),
                "the import's watermark eviction parked a cold block"
            );
            assert_eq!(dormant.committed_tokens(), FED);
            let fixture = LatchFixture {
                cow,
                dormant,
                state,
                pool,
                params,
                layout,
                ns,
                layout_digest,
                snap,
                tokens,
                nvme_tmp,
                stream,
                ctx,
            };
            // The executor spills into this directory for as long as the fixture lives.
            assert!(
                fixture.nvme_tmp.path().is_dir(),
                "the executor's spill directory stands"
            );
            fixture
        }

        /// A CUDA `SessionParkStore` for the fixture's geometry, with its NVMe spill under
        /// `park_dir`.
        pub(super) fn latch_park(fx: &LatchFixture, park_dir: &Path) -> SessionParkStore {
            let park_dir = park_dir.to_string_lossy().into_owned();
            std::fs::create_dir_all(&park_dir).expect("mkdir park");
            std::fs::set_permissions(&park_dir, std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 park");
            let mut config = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                Some("1"),
                Some("1"),
                None,
                Some("16"),
                Some("1"),
                Some(&park_dir),
                Some("16"),
                None,
            )
            .expect("park cfg");
            config.block_tokens = COW_KV_BLOCK_TOKENS;
            config.park_budget_bytes = 512 * 1024;
            config
                .apply_env_direct_io_policy(None, false, "cow_kv")
                .expect("park direct_io policy");
            SessionParkStore::new_cuda(
                &fx.ctx,
                config,
                fx.ns,
                ParkIdentity {
                    model: [0xA1; 32],
                    template: [0xB2; 32],
                    cache_config: fx.layout_digest,
                    format: PARK_FORMAT_VERSION,
                    profile: ParkProfile::Q8,
                    images: Vec::new(),
                },
                2,
                2,
                RecurrentKind::DeltaNet,
                2,
                256,
                true,
            )
            .expect("session park")
        }
    }

    #[cfg(all(unix, feature = "native-cuda"))]
    #[test]
    fn export_step_snapshot_asks_the_latch() {
        use crate::family::step::dormant_exec::StepDormantExecutor;
        use crate::family::step::state::AsyncStageOwner;
        use crate::kernels::cuda::device_present;
        use latch_fixture::{FED, new_latch_fixture};

        if !device_present("cow_kv::export_step_snapshot_asks_the_latch") {
            return;
        }
        let fx = new_latch_fixture();
        let stage_owner = AsyncStageOwner::new(false);
        let export = |dormant: Option<&StepDormantExecutor>| {
            export_step_snapshot(
                &fx.ctx,
                &fx.stream,
                &fx.state,
                dormant,
                Some(&fx.cow),
                &stage_owner,
                FED,
            )
        };
        let exported = export(Some(&fx.dormant))
            .expect("an executor that latched nothing exports the snapshot");
        assert_eq!(
            exported.buffer(),
            fx.snap.buffer(),
            "the export reads the cold block back"
        );
        let hot_before = fx.cow.handle().host_blocks().to_vec();
        let in_use_before = fx.pool.pool_rc().borrow().stats().in_use_blocks;
        fx.dormant.test_latch("export step snapshot");
        let Err(refused) = export(Some(&fx.dormant)) else {
            panic!("a latched executor exports no snapshot");
        };
        assert!(
            format!("{refused:?}").contains("latched (test fault hook): export step snapshot"),
            "{refused:?}"
        );
        assert_eq!(fx.cow.handle().host_blocks(), hot_before.as_slice());
        assert_eq!(
            fx.pool.pool_rc().borrow().stats().in_use_blocks,
            in_use_before
        );
    }

    #[cfg(all(unix, feature = "native-cuda"))]
    #[test]
    fn import_step_snapshot_asks_the_latch() {
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::{AsyncStageOwner, State};
        use crate::kernels::cuda::device_present;
        use latch_fixture::new_latch_fixture;

        if !device_present("cow_kv::import_step_snapshot_asks_the_latch") {
            return;
        }
        let fx = new_latch_fixture();
        let mut part = fx
            .pool
            .new_part(&fx.ctx, &fx.stream, &fx.params)
            .expect("the importing part");
        let mut state = State::from_layout_external_kv(&Zeroed(OnDevice(&fx.ctx)), &fx.layout)
            .expect("the importing state");
        // A shorter snapshot under other tokens: an import that ran would re-seed the causal
        // chain with them.
        let shorter = 2 * COW_KV_BLOCK_TOKENS + 37;
        let bytes = fx
            .snap
            .shape()
            .bytes(shorter)
            .expect("shorter snapshot bytes");
        let payload: Vec<u8> = (0..bytes)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 2)) & 0xff) as u8)
            .collect();
        let snap = StateSnapshot::from_parts(fx.snap.shape().clone(), shorter, payload)
            .expect("shorter snap");
        let tokens: Vec<u32> = (0..=shorter as u32).map(|t| 9000 + t).collect();
        let committed_before = fx.dormant.committed_tokens();
        assert_ne!(
            shorter, committed_before,
            "the chain tells the two snapshots apart"
        );
        fx.dormant.test_latch("import step snapshot");
        let refused = import_step_snapshot(
            &fx.ctx,
            &fx.stream,
            &mut state,
            Some(&fx.dormant),
            Some(&fx.pool),
            Some(&mut part),
            &AsyncStageOwner::new(false),
            &snap,
            Some(&tokens),
        )
        .expect_err("a latched executor imports no snapshot");
        assert!(
            format!("{refused:?}").contains("latched (test fault hook): import step snapshot"),
            "{refused:?}"
        );
        assert_eq!(
            part.handle().token_len(),
            0,
            "the refused call wrote no block table"
        );
        assert_eq!(
            fx.dormant.committed_tokens(),
            committed_before,
            "the refused call re-seeded no causal chain"
        );
    }

    #[cfg(all(unix, feature = "native-cuda"))]
    #[test]
    fn save_park_anchor_asks_the_latch() {
        use crate::family::session_park::{AnchorKind, SessionParkStore};
        use crate::kernels::cuda::device_present;
        use latch_fixture::{latch_park, new_latch_fixture};
        use std::sync::atomic::AtomicBool;

        if !device_present("cow_kv::save_park_anchor_asks_the_latch") {
            return;
        }
        let fx = new_latch_fixture();
        let park_tmp = tempfile::tempdir().expect("park tempdir");
        let mut park = latch_park(&fx, &park_tmp.path().join("park"));
        let cancel = AtomicBool::new(false);
        let save = |park: &mut SessionParkStore, key: &[u32]| {
            fx.cow.save_park_anchor(
                park,
                &fx.ctx,
                &fx.stream,
                &fx.state,
                Some(&fx.dormant),
                key,
                AnchorKind::PostDecode,
                &cancel,
            )
        };
        assert!(
            save(&mut park, &fx.tokens).expect("an executor that latched nothing saves the anchor")
        );
        assert_eq!(park.anchors().len(), 1);
        fx.dormant.test_latch("save park anchor");
        // A shorter key would be a second anchor if the save ran.
        let shorter_key = &fx.tokens[..3 * COW_KV_BLOCK_TOKENS + 1];
        let refused = save(&mut park, shorter_key).expect_err("a latched executor saves no anchor");
        assert!(
            format!("{refused:?}").contains("latched (test fault hook): save park anchor"),
            "{refused:?}"
        );
        assert_eq!(park.anchors().len(), 1, "the refused call stored no anchor");
    }

    #[cfg(all(unix, feature = "native-cuda"))]
    #[test]
    fn restore_park_anchor_asks_the_latch() {
        use crate::family::session_park::AnchorKind;
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::state::State;
        use crate::kernels::cuda::device_present;
        use latch_fixture::{FED, latch_park, new_latch_fixture};
        use std::sync::atomic::AtomicBool;

        if !device_present("cow_kv::restore_park_anchor_asks_the_latch") {
            return;
        }
        let fx = new_latch_fixture();
        let park_tmp = tempfile::tempdir().expect("park tempdir");
        let mut park = latch_park(&fx, &park_tmp.path().join("park"));
        let cancel = AtomicBool::new(false);
        assert!(
            fx.cow
                .save_park_anchor(
                    &mut park,
                    &fx.ctx,
                    &fx.stream,
                    &fx.state,
                    Some(&fx.dormant),
                    &fx.tokens,
                    AnchorKind::PostDecode,
                    &cancel,
                )
                .expect("the anchor both restores read")
        );
        // `restore_loop_step_cow_anchor_with_cold` requires one token past the anchor key.
        let mut prompt = fx.tokens.clone();
        prompt.push(99_999);
        // An unlatched executor restores the anchor into a second part.
        let mut control = fx
            .pool
            .new_part(&fx.ctx, &fx.stream, &fx.params)
            .expect("the control part");
        let control_state = State::from_layout_external_kv(&Zeroed(OnDevice(&fx.ctx)), &fx.layout)
            .expect("the control state");
        let restored = control
            .restore_park_anchor(
                &mut park,
                &fx.ctx,
                &fx.stream,
                &control_state,
                Some(&fx.dormant),
                fx.pool.active_namespace(),
                &prompt,
                prompt.len(),
            )
            .expect("an executor that latched nothing restores the anchor");
        assert_eq!(restored, fx.tokens.len());
        assert_eq!(control.handle().token_len(), FED);
        fx.dormant.test_latch("restore park anchor");
        let mut part = fx
            .pool
            .new_part(&fx.ctx, &fx.stream, &fx.params)
            .expect("the refusing part");
        let state = State::from_layout_external_kv(&Zeroed(OnDevice(&fx.ctx)), &fx.layout)
            .expect("the refusing state");
        let in_use_before = fx.pool.pool_rc().borrow().stats().in_use_blocks;
        let refused = part
            .restore_park_anchor(
                &mut park,
                &fx.ctx,
                &fx.stream,
                &state,
                Some(&fx.dormant),
                fx.pool.active_namespace(),
                &prompt,
                prompt.len(),
            )
            .expect_err("a latched executor restores no anchor");
        assert!(
            format!("{refused:?}").contains("latched (test fault hook): restore park anchor"),
            "{refused:?}"
        );
        assert_eq!(
            part.handle().token_len(),
            0,
            "the refused call restored no token"
        );
        assert_eq!(
            fx.pool.pool_rc().borrow().stats().in_use_blocks,
            in_use_before
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_dormant_tiered_prefill_waves_match_hot_and_oracle() {
        use crate::family::kv_format::KvRowShape;
        use crate::family::project::cuda::CudaWeights;
        use crate::family::step::attend::{self, Q8Attend};
        use crate::family::step::chunk_identity::{
            CausalChunkNamespace, CausalNamespaceSpec, RopeAndLayoutSpec,
        };
        use crate::family::step::dormant_exec::{
            DormantExecConfig, DormantMode, StepDormantExecutor,
        };
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::rows::StepIo;
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::prefill::attn_prefill::CPF_ATTN_PART_CAP;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_dormant_tiered_prefill_waves_match_hot_and_oracle") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");

        let (hq, hkv, hd) = (16usize, 2usize, 256usize);
        let ld = (2 * hq + 2 * hkv) * hd;
        let p0 = 896usize; // 7 full 128-token blocks -> exceeds high_watermark_blocks=6 on cold pool
        let n = 64usize;
        let total = p0 + n;
        let cache_rows = 1536usize;

        let geom = CowKvGeometry {
            attend_slots: 1,
            heads_q: hq,
            heads_kv: hkv,
            head_dim: hd,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let pool_hot = StepCowPool::open_for_test(&ctx, geom, 12, 12).expect("hot cow pool");
        let pool_cold = StepCowPool::open_for_test(&ctx, geom, 8, 12).expect("cold cow pool");
        let layout = StepStateLayout::builder(cache_rows)
            .recurrent(1, 32, 64)
            .attention_uniform(
                1,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: hkv as u64,
                    head_dim: hd as u64,
                },
                None,
            )
            .finalize()
            .expect("layout");
        let rope_and_layout = RopeAndLayoutSpec {
            k_format: KV_INT8_G32,
            v_format: KV_INT8_G32,
            heads_kv: hkv,
            head_dim: hd,
            block_tokens: 128,
            attend_slots: 1,
            delta_slots: 1,
            rot_dims: 64,
            rope_sections: [11, 11, 10, 0],
            freq_base: 1_000_000.0,
            rope_factor: 1.0,
            original_context: cache_rows,
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x61; 32],
            tokenizer_digest: [0x62; 32],
            adapter_digest: [0x63; 32],
            rope_and_layout_digest: rope_and_layout.digest(),
            tenant_scope: [0x64; 32],
        });
        let nvme_tmp = tempfile::tempdir().expect("nvme tempdir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(nvme_tmp.path(), std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 nvme tempdir");
        }
        let cfg = DormantExecConfig {
            mode: DormantMode::Exact,
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            top_k: 512,
            adaptive_every: 8,
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.97,
            rank: 16,
            sink: 128,
            recent: 128,
            ema_decay: 0.75,
            stall_threshold: 0.10,
            zero_evicted: true,
            compact_vram: false,
            host_attn: false,
            sparse_prefill: false,
            block_sketch: false,
            block_only: false,
            block_sketch_sub_tokens: 0,
            prefill_cold_blocks: 64,
            park_budget_bytes: 256 * 1024,
            nvme_dir: Some(nvme_tmp.path().to_path_buf()),
            nvme_max_bytes: Some(64 * 1024 * 1024),
            peer: None,
        };
        let dormant =
            StepDormantExecutor::new_cow_backed(&ctx, 1, hq, hkv, hd, cache_rows, 1, 2, cfg, ns)
                .expect("cow-backed dormant executor");

        let params_hot = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params hot");
        let params_cold = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params cold");
        let state_hot =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state hot");
        let state_cold =
            State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state cold");
        let mut cow_hot = pool_hot
            .new_part(&ctx, &stream, &params_hot)
            .expect("cow_hot");
        let mut cow_cold = pool_cold
            .new_part(&ctx, &stream, &params_cold)
            .expect("cow_cold");

        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io = StepIo {
            family: "cow_tiered_prefill_test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let dims = attend::Dims {
            heads: hq,
            kv_heads: hkv,
            head_dim: hd,
            scale: (hd as f32).sqrt().recip(),
            eps: 1e-6,
            rot_dims: 64,
            freq_base: 1_000_000.0,
            row_splits: 1,
        };
        let det_f32 = |seed: u64, len: usize, scale: f32| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &crate::kernels::cuda::DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };

        let proj_prefix = ctx
            .upload(&to_bytes(&det_f32(301, p0 * ld, 0.75)))
            .expect("proj_p");
        let proj_chunk = ctx
            .upload(&to_bytes(&det_f32(402, n * ld, 0.75)))
            .expect("proj_c");
        let q_norm = ctx.upload(&to_bytes(&vec![1.0f32; hd])).expect("q norm");
        let k_norm = ctx.upload(&to_bytes(&vec![1.0f32; hd])).expect("k norm");
        let query_pref = ctx.allocate(p0 * hq * hd * 4).expect("q pref");
        let query_chunk = ctx.allocate(n * hq * hd * 4).expect("q chunk");
        let k_rows = ctx.allocate(p0 * hkv * hd * 4).expect("k_rows");
        let v_rows = ctx.allocate(p0 * hkv * hd * 4).expect("v_rows");
        let part_full = ctx.allocate(CPF_ATTN_PART_CAP).expect("part_full");
        let out_pref = ctx.allocate(p0 * hq * hd * 4).expect("out_pref");
        let out_hot = ctx.allocate(n * hq * hd * 4).expect("out_hot");
        let out_cold = ctx.allocate(n * hq * hd * 4).expect("out_cold");
        let norms = Some((
            q_norm.range(0, hd * 4).unwrap(),
            k_norm.range(0, hd * 4).unwrap(),
        ));

        cow_hot
            .ensure_writable(&ctx, &stream, 0, total, pool_hot.active_namespace())
            .expect("grow hot");
        let view_hot = StepCowAttend {
            pool: cow_hot.pool(),
            handle: cow_hot.handle(),
            row_buf: cow_hot.row_buf(),
            params: &params_hot,
            p0: 0,
        };
        let q8_hot = Q8Attend {
            k_rows: &k_rows,
            v_rows: &v_rows,
            k_format: KvFormat::INT8_G32,
            v_format: KvFormat::INT8_G32,
            k_hi_offset: 0,
            scales_offset: 0,
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: 0,
            v_sink_offset: 0,
            kv_transform: KvTransformMeta::NONE,
            dormant: None,
            cow: Some(view_hot),
        };
        view_hot
            .rotary_chunk(
                &io,
                dims,
                0,
                cache_rows,
                q8_hot,
                ld,
                p0,
                0,
                true,
                proj_prefix.range(0, p0 * ld * 4).unwrap(),
                norms,
                None,
                query_pref.range(0, p0 * hq * hd * 4).unwrap(),
                &part_full,
                out_pref.range(0, p0 * hq * hd * 4).unwrap(),
                82,
            )
            .expect("hot prefix");
        let snap = cow_hot
            .export_snapshot(&stream, &state_hot, None, p0)
            .expect("export prefix snapshot");
        view_hot
            .rotary_chunk(
                &io,
                dims,
                0,
                cache_rows,
                q8_hot,
                ld,
                n,
                p0,
                true,
                proj_chunk.range(0, n * ld * 4).unwrap(),
                norms,
                None,
                query_chunk.range(0, n * hq * hd * 4).unwrap(),
                &part_full,
                out_hot.range(0, n * hq * hd * 4).unwrap(),
                82,
            )
            .expect("hot tail");

        // Import p0=896 tokens into cow_cold (only 7 physical GPU blocks total), sync chain, and grow to
        // total=960 -> forces eviction of middle blocks into RAM+NVMe so `has_cold_blocks() == true`.
        let tokens: Vec<u32> = (0..=p0 as u32).map(|t| 8100 + t).collect();
        let snap_rt = StateSnapshot::from_parts(snap.shape().clone(), p0, snap.buffer().to_vec())
            .expect("snap");
        assert_eq!(
            cow_cold
                .import_snapshot(
                    &stream,
                    &state_cold,
                    &snap_rt,
                    Some(&tokens),
                    pool_cold.active_namespace()
                )
                .expect("import cold"),
            0
        );
        dormant
            .note_cow_restored_tokens(&tokens, p0)
            .expect("sync chain");
        cow_cold
            .ensure_writable_with_dormant(
                &ctx,
                &stream,
                p0,
                total,
                pool_cold.active_namespace(),
                Some(&dormant),
            )
            .expect("grow cold + evict");
        assert!(
            cow_cold.handle().has_cold_blocks(),
            "expected middle blocks evicted to RAM/NVMe before tiered wave attention"
        );

        let view_cold = StepCowAttend {
            pool: cow_cold.pool(),
            handle: cow_cold.handle(),
            row_buf: cow_cold.row_buf(),
            params: &params_cold,
            p0: 0,
        };
        let q8_cold = Q8Attend {
            k_rows: &k_rows,
            v_rows: &v_rows,
            k_format: KvFormat::INT8_G32,
            v_format: KvFormat::INT8_G32,
            k_hi_offset: 0,
            scales_offset: 0,
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: 0,
            v_sink_offset: 0,
            kv_transform: KvTransformMeta::NONE,
            dormant: Some((&dormant, 0)),
            cow: Some(view_cold),
        };
        view_cold
            .rotary_chunk(
                &io,
                dims,
                0,
                cache_rows,
                q8_cold,
                ld,
                n,
                p0,
                true,
                proj_chunk.range(0, n * ld * 4).unwrap(),
                norms,
                None,
                query_chunk.range(0, n * hq * hd * 4).unwrap(),
                &part_full,
                out_cold.range(0, n * hq * hd * 4).unwrap(),
                82,
            )
            .expect("cow tiered tail");
        stream.synchronize().expect("sync");

        let want = read_f32(&out_hot, n * hq * hd);
        let got = read_f32(&out_cold, n * hq * hd);
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "non-finite cow tiered output at {i}");
            let diff = (g - w).abs();
            assert!(
                diff <= 3e-3,
                "cow tiered vs all-hot mismatch at {i}: got={g} want={w} diff={diff}"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_pool_open_cascade_policy_env_and_rollback() {
        use crate::EngError;
        use crate::family::session_park::GPU_COW_VAR;
        use crate::kernels::cuda::{CudaContext, device_present};
        use crate::kernels::vmm_core::VmmSwitchConfig;

        if !device_present("cuda_step_cow_pool_open_cascade_policy_env_and_rollback") {
            return;
        }
        const SUBPROC_VAR: &str = "FIFI_TEST_COW_CASCADE_OPEN_CASE";
        let geom = CowKvGeometry {
            attend_slots: 2,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        if let Ok(case) = std::env::var(SUBPROC_VAR) {
            let ctx = CudaContext::new().expect("cuda ctx");
            let qualified = ctx
                .device_attributes_cached()
                .ok()
                .zip(ctx.is_integrated().ok())
                .is_some_and(|(attrs, integrated)| {
                    is_cascade_qualified_device(attrs.compute_capability, integrated)
                });
            let tc_qualified = ctx
                .device_attributes_cached()
                .ok()
                .zip(ctx.is_integrated().ok())
                .is_some_and(|(attrs, integrated)| {
                    is_cascade_tc_qualified_device(
                        attrs.compute_capability,
                        integrated,
                        [geom.heads_q, geom.heads_kv, geom.head_dim],
                    )
                });
            let opened = StepCowPool::open(
                &ctx,
                "cow-cascade-test",
                geom,
                512,
                512,
                2,
                0,
                0,
                None,
                None,
                None,
                VmmSwitchConfig::disabled(),
            );
            match case.as_str() {
                "unset" | "auto" => {
                    let pool = opened
                        .expect("open unset/auto")
                        .expect("FIFI_HONEYCOMB_GPU_COW=1 opens StepCowPool");
                    let expected = if qualified {
                        CascadeAttnPolicy::QualifiedAuto
                    } else {
                        CascadeAttnPolicy::Disabled
                    };
                    assert_eq!(pool.cascade_policy(), expected);
                    assert_eq!(pool.cascade_tc_enabled(), tc_qualified);
                }
                "zero" => {
                    let pool = opened
                        .expect("open rollback=0")
                        .expect("FIFI_HONEYCOMB_GPU_COW=1 opens StepCowPool");
                    assert_eq!(pool.cascade_policy(), CascadeAttnPolicy::Disabled);
                    assert_eq!(pool.cascade_tc_enabled(), tc_qualified);
                }
                "one" => {
                    let pool = opened
                        .expect("open opt-in=1")
                        .expect("FIFI_HONEYCOMB_GPU_COW=1 opens StepCowPool");
                    assert_eq!(pool.cascade_policy(), CascadeAttnPolicy::ExplicitOptIn);
                    assert_eq!(pool.cascade_tc_enabled(), tc_qualified);
                }
                "invalid" => {
                    assert!(
                        matches!(opened, Err(EngError::BadRequest(_))),
                        "malformed FIFI_HONEYCOMB_CASCADE_ATTN must return BadRequest"
                    );
                }
                "tc_zero" => {
                    let pool = opened
                        .expect("open tc rollback=0")
                        .expect("FIFI_HONEYCOMB_GPU_COW=1 opens StepCowPool");
                    assert!(!pool.cascade_tc_enabled());
                }
                "tc_one" => {
                    let pool = opened
                        .expect("open tc opt-in=1")
                        .expect("FIFI_HONEYCOMB_GPU_COW=1 opens StepCowPool");
                    assert!(pool.cascade_tc_enabled());
                }
                "tc_invalid" => {
                    assert!(
                        matches!(opened, Err(EngError::BadRequest(_))),
                        "malformed FIFI_HONEYCOMB_CASCADE_TC must return BadRequest"
                    );
                }
                other => panic!("unexpected subproc case: {other}"),
            }
            return;
        }

        let exe = std::env::current_exe().expect("current test binary");
        let cases: &[(&str, Option<&str>, Option<&str>)] = &[
            ("unset", None, None),
            ("auto", Some("auto"), Some("auto")),
            ("zero", Some("0"), None),
            ("one", Some("1"), None),
            ("invalid", Some("invalid-cascade-val"), None),
            ("tc_zero", None, Some("0")),
            ("tc_one", None, Some("1")),
            ("tc_invalid", None, Some("invalid-tc-val")),
        ];
        for &(case, attn_val, tc_val) in cases {
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg("--exact")
                .arg("family::step::cow_kv::tests::cuda_step_cow_pool_open_cascade_policy_env_and_rollback")
                .arg("--nocapture")
                .env(SUBPROC_VAR, case)
                .env(GPU_COW_VAR, "1");
            match attn_val {
                Some(v) => {
                    cmd.env(CASCADE_ATTN_VAR, v);
                }
                None => {
                    cmd.env_remove(CASCADE_ATTN_VAR);
                }
            }
            match tc_val {
                Some(v) => {
                    cmd.env(CASCADE_TC_VAR, v);
                }
                None => {
                    cmd.env_remove(CASCADE_TC_VAR);
                }
            }
            let out = cmd.output().expect("spawn cascade policy subproc");
            assert!(
                out.status.success(),
                "case={case} failed: stdout={}\nstderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_rotary_chunk_d256_paged_tc_and_fallback_parity() {
        use crate::family::kv_format::{KvFormat, KvTransformMeta};
        use crate::family::project::cuda::CudaWeights;
        use crate::family::step::attend::{Dims, Q8Attend};
        use crate::family::step::rows::{Cuda, StepIo};
        use crate::kernels::cuda::prefill::attn_prefill::{
            CPF_ATTN_PART_CAP, CpfAttnGeometry, cpf_attn_launch_plan, cpf_attn_part_bytes,
        };
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_rotary_chunk_d256_paged_tc_and_fallback_parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let sm_count = ctx.device_multiprocessors().expect("sm_count");

        let hq = 16usize;
        let hkv = 2usize;
        let hd = 256usize;
        let rot_dims = 64usize;
        let p0 = 260usize;
        let n = 32usize; // exercises attn_prefill_paged (eligible for all n >= 1)
        let total = p0 + n;
        let max_blocks = 4usize;
        let total_blocks = 8usize;
        let cache_rows = max_blocks * 128;
        let ld = 2 * hq * hd + 2 * hkv * hd;
        let dims = Dims {
            heads: hq,
            kv_heads: hkv,
            head_dim: hd,
            scale: (hd as f32).sqrt().recip(),
            eps: 1e-6,
            rot_dims,
            freq_base: 10_000.0,
            row_splits: 16,
        };
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(64).expect("dummy");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "step-cow-rotary-chunk-test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };

        let det_f32 = |seed: u64, len: usize, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &crate::kernels::cuda::DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };

        let proj_prefix = ctx
            .upload(&to_bytes(&det_f32(1001, p0 * ld, 0.75)))
            .expect("proj prefix");
        let proj_chunk = ctx
            .upload(&to_bytes(&det_f32(2002, n * ld, 0.75)))
            .expect("proj chunk");
        let q_norm = ctx.upload(&to_bytes(&vec![1.0f32; hd])).expect("q norm");
        let k_norm = ctx.upload(&to_bytes(&vec![1.0f32; hd])).expect("k norm");
        let query_pref = ctx.allocate(p0 * hq * hd * 4).expect("q pref");
        let query_chunk = ctx.allocate(n * hq * hd * 4).expect("q chunk");
        let k_rows = ctx.allocate(p0.max(n) * hkv * hd * 4).expect("k_rows");
        let v_rows = ctx.allocate(p0.max(n) * hkv * hd * 4).expect("v_rows");
        let part_full = ctx.allocate(CPF_ATTN_PART_CAP).expect("part_full");
        // Intentionally undersized part buffer (64 B < cpf_attn_part_bytes) forces clean fallback
        // to kv8_bt_prefill without surfacing an error.
        let part_small = ctx.allocate(64).expect("part_small");
        let out_pref = ctx.allocate(p0 * hq * hd * 4).expect("out_pref");
        let out_fast = ctx.allocate(n * hq * hd * 4).expect("out_fast");
        let out_fallback = ctx.allocate(n * hq * hd * 4).expect("out_fallback");
        let out_zero_sm = ctx.allocate(n * hq * hd * 4).expect("out_zero_sm");

        for (label, kv_transform) in [
            ("gated_none", KvTransformMeta::NONE),
            ("hadamard_d256", KvTransformMeta::FWHT_Q8_D256),
        ] {
            let geom = CowKvGeometry {
                attend_slots: 1,
                heads_q: hq,
                heads_kv: hkv,
                head_dim: hd,
                q8_kv: true,
                kv_transform,
            };
            let pool =
                StepCowPool::open_for_test(&ctx, geom, total_blocks, max_blocks).expect("pool");
            let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params");
            let mut cow = pool.new_part(&ctx, &stream, &params).expect("cow part");
            cow.ensure_writable(&ctx, &stream, 0, total + 2 * 3, pool.active_namespace())
                .expect("ensure writable");

            let attend_view = StepCowAttend {
                pool: cow.pool(),
                handle: cow.handle(),
                row_buf: cow.row_buf(),
                params: &params,
                p0: 0,
            };
            let make_q8_cfg = || Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: 0,
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: 0,
                v_sink_offset: 0,
                kv_transform,
                dormant: None,
                cow: Some(attend_view),
            };
            let norms = Some((
                q_norm.range(0, hd * 4).unwrap(),
                k_norm.range(0, hd * 4).unwrap(),
            ));

            // 1. Seed positions 0..260 (crosses 2 full 128-token blocks + 4 tokens in block 2).
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    p0,
                    0,
                    true,
                    proj_prefix.range(0, p0 * ld * 4).unwrap(),
                    norms,
                    None,
                    query_pref.range(0, p0 * hq * hd * 4).unwrap(),
                    &part_full,
                    out_pref.range(0, p0 * hq * hd * 4).unwrap(),
                    sm_count,
                )
                .expect("prefix rotary_chunk");

            // 2. Run chunk p0=260, n=32 via fast Tensor-Core attn_prefill_paged path.
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    n,
                    p0,
                    true,
                    proj_chunk.range(0, n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, n * hq * hd * 4).unwrap(),
                    &part_full,
                    out_fast.range(0, n * hq * hd * 4).unwrap(),
                    sm_count,
                )
                .expect("fast paged tc rotary_chunk");

            // 3. Undersized part buffer (< cpf_attn_part_bytes) must fall back cleanly to kv8_bt_prefill.
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    n,
                    p0,
                    true,
                    proj_chunk.range(0, n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, n * hq * hd * 4).unwrap(),
                    &part_small,
                    out_fallback.range(0, n * hq * hd * 4).unwrap(),
                    sm_count,
                )
                .expect("small-part fallback rotary_chunk");

            // 4. sm_count == 0 (cpf_attn_launch_plan Err) must also fall back cleanly to kv8_bt_prefill.
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    n,
                    p0,
                    true,
                    proj_chunk.range(0, n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, n * hq * hd * 4).unwrap(),
                    &part_full,
                    out_zero_sm.range(0, n * hq * hd * 4).unwrap(),
                    0,
                )
                .expect("sm_count=0 fallback rotary_chunk");

            let fast = read_f32(&out_fast, n * hq * hd);
            let fallback = read_f32(&out_fallback, n * hq * hd);
            let zero_sm = read_f32(&out_zero_sm, n * hq * hd);
            assert_eq!(
                fallback.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                zero_sm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: small-part and sm_count=0 fallbacks must both execute identical kv8_bt_prefill"
            );
            let mut max_diff = 0.0f32;
            for (&a, &b) in fast.iter().zip(fallback.iter()) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}: non-finite output fast={a} fallback={b}"
                );
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff < 5e-3,
                "{label}: paged TC vs kv8_bt_prefill fallback max_diff={max_diff} exceeds 5e-3"
            );

            // 5. Sub-tile chunk (small_n = 3 < CPF_ATTN_Q_TILE = 8) must also take attn_prefill_paged
            // and match the kv8_bt_prefill fallback.
            let small_n = 3usize;
            let small_p0 = p0 + n;
            let small_geom = CpfAttnGeometry {
                m: small_n,
                n_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
            };
            let small_plan =
                cpf_attn_launch_plan(small_geom, small_p0 + small_n, 0, sm_count).expect("plan");
            let small_part_bytes = cpf_attn_part_bytes(small_geom, small_plan).expect("part bytes");
            assert!(
                small_part_bytes <= part_full.bytes(),
                "{label}: sub-tile fast path must fit part_full ({small_part_bytes} > {})",
                part_full.bytes()
            );
            let small_fast = ctx.allocate(small_n * hq * hd * 4).expect("small_fast");
            let small_fb = ctx.allocate(small_n * hq * hd * 4).expect("small_fb");
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    small_n,
                    small_p0,
                    true,
                    proj_chunk.range(0, small_n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, small_n * hq * hd * 4).unwrap(),
                    &part_full,
                    small_fast.range(0, small_n * hq * hd * 4).unwrap(),
                    sm_count,
                )
                .expect("sub-tile paged tc rotary_chunk");
            attend_view
                .rotary_chunk(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    small_n,
                    small_p0,
                    true,
                    proj_chunk.range(0, small_n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, small_n * hq * hd * 4).unwrap(),
                    &part_small,
                    small_fb.range(0, small_n * hq * hd * 4).unwrap(),
                    sm_count,
                )
                .expect("sub-tile fallback rotary_chunk");
            let sf = read_f32(&small_fast, small_n * hq * hd);
            let sb = read_f32(&small_fb, small_n * hq * hd);
            let mut small_diff = 0.0f32;
            for (&a, &b) in sf.iter().zip(sb.iter()) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}: non-finite sub-tile output fast={a} fallback={b}"
                );
                small_diff = small_diff.max((a - b).abs());
            }
            assert!(
                small_diff < 5e-3,
                "{label}: sub-tile paged TC vs fallback max_diff={small_diff} exceeds 5e-3"
            );

            // 6. rotary_row (small_n = 3): non-exact takes paged TC; io.exact = true stays on
            // FP32 kv8_bt_prefill (bit-identical to part_small fallback) and forwards caller status.
            let row_p0 = small_p0 + small_n;
            let row_attend = StepCowAttend {
                p0: row_p0,
                ..attend_view
            };
            let pos_bytes: Vec<u8> = (0..small_n)
                .flat_map(|i| ((row_p0 + i) as i32).to_le_bytes())
                .collect();
            let pos_buf = ctx.upload(&pos_bytes).expect("pos_buf");
            let caller_status = ctx.upload(&0u32.to_le_bytes()).expect("caller_status");
            let row_fast = ctx.allocate(small_n * hq * hd * 4).expect("row_fast");
            let row_exact = ctx.allocate(small_n * hq * hd * 4).expect("row_exact");
            let row_fb = ctx.allocate(small_n * hq * hd * 4).expect("row_fb");
            let io_exact = StepIo { exact: true, ..io };
            row_attend
                .rotary_row(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    small_n,
                    true,
                    proj_chunk.range(0, small_n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, small_n * hq * hd * 4).unwrap(),
                    &part_full,
                    row_fast.range(0, small_n * hq * hd * 4).unwrap(),
                    pos_buf.range(0, pos_bytes.len()).unwrap(),
                    caller_status.range(0, 4).unwrap(),
                )
                .expect("rotary_row paged tc");
            row_attend
                .rotary_row(
                    &io_exact,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    small_n,
                    true,
                    proj_chunk.range(0, small_n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, small_n * hq * hd * 4).unwrap(),
                    &part_full,
                    row_exact.range(0, small_n * hq * hd * 4).unwrap(),
                    pos_buf.range(0, pos_bytes.len()).unwrap(),
                    caller_status.range(0, 4).unwrap(),
                )
                .expect("rotary_row exact fallback");
            row_attend
                .rotary_row(
                    &io,
                    dims,
                    0,
                    cache_rows,
                    make_q8_cfg(),
                    ld,
                    small_n,
                    true,
                    proj_chunk.range(0, small_n * ld * 4).unwrap(),
                    norms,
                    None,
                    query_chunk.range(0, small_n * hq * hd * 4).unwrap(),
                    &part_small,
                    row_fb.range(0, small_n * hq * hd * 4).unwrap(),
                    pos_buf.range(0, pos_bytes.len()).unwrap(),
                    caller_status.range(0, 4).unwrap(),
                )
                .expect("rotary_row part_small fallback");
            assert_eq!(
                read_f32(&caller_status, 1)[0].to_bits(),
                0,
                "{label}: caller_status must remain 0 across rotary_row calls"
            );
            let rf = read_f32(&row_fast, small_n * hq * hd);
            let re = read_f32(&row_exact, small_n * hq * hd);
            let rb = read_f32(&row_fb, small_n * hq * hd);
            assert_eq!(
                re.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: io.exact=true rotary_row must stay on FP32 kv8_bt_prefill"
            );
            let mut row_diff = 0.0f32;
            for (&a, &b) in rf.iter().zip(re.iter()) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}: non-finite rotary_row"
                );
                row_diff = row_diff.max((a - b).abs());
            }
            assert!(
                row_diff < 5e-3,
                "{label}: rotary_row paged TC vs exact fallback max_diff={row_diff} exceeds 5e-3"
            );
        }

        // Also exercise D=128 G=4, G=8, and G=16 through StepCowAttend (both paged FA2 and fallback),
        // asserting exact route/fallback counter deltas so silent fallback cannot pass.
        for (label, g_hq) in [
            ("d128_g4_none", 8usize),
            ("d128_g8_none", 16usize),
            ("d128_g16_none", 32usize),
        ] {
            let d_hd = 128usize;
            let d_hkv = 2usize;
            let d_rot = 64usize;
            let d_ld = 2 * g_hq * d_hd + 2 * d_hkv * d_hd;
            let d_dims = Dims {
                heads: g_hq,
                kv_heads: d_hkv,
                head_dim: d_hd,
                scale: (d_hd as f32).sqrt().recip(),
                eps: 1e-6,
                rot_dims: d_rot,
                freq_base: 10_000.0,
                row_splits: 16,
            };
            let d_proj_pref = ctx
                .upload(&to_bytes(&det_f32(3003 + g_hq as u64, p0 * d_ld, 0.75)))
                .expect("d128 proj prefix");
            let d_proj_chunk = ctx
                .upload(&to_bytes(&det_f32(4004 + g_hq as u64, n * d_ld, 0.75)))
                .expect("d128 proj chunk");
            let d_q_norm = ctx.upload(&to_bytes(&vec![1.0f32; d_hd])).expect("d128 qn");
            let d_k_norm = ctx.upload(&to_bytes(&vec![1.0f32; d_hd])).expect("d128 kn");
            let d_q_pref = ctx.allocate(p0 * g_hq * d_hd * 4).expect("d128 q pref");
            let d_q_chunk = ctx.allocate(n * g_hq * d_hd * 4).expect("d128 q chunk");
            let d_k_rows = ctx
                .allocate(p0.max(n) * d_hkv * d_hd * 4)
                .expect("d128 k_rows");
            let d_v_rows = ctx
                .allocate(p0.max(n) * d_hkv * d_hd * 4)
                .expect("d128 v_rows");
            let d_out_pref = ctx.allocate(p0 * g_hq * d_hd * 4).expect("d128 out pref");
            let d_out_fast = ctx.allocate(n * g_hq * d_hd * 4).expect("d128 out fast");
            let d_out_fb = ctx.allocate(n * g_hq * d_hd * 4).expect("d128 out fb");
            let geom = CowKvGeometry {
                attend_slots: 1,
                heads_q: g_hq,
                heads_kv: d_hkv,
                head_dim: d_hd,
                q8_kv: true,
                kv_transform: KvTransformMeta::NONE,
            };
            let pool = StepCowPool::open_for_test(&ctx, geom, total_blocks, max_blocks)
                .expect("d128 pool");
            let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("d128 params");
            let mut cow = pool.new_part(&ctx, &stream, &params).expect("d128 cow");
            cow.ensure_writable(&ctx, &stream, 0, total, pool.active_namespace())
                .expect("d128 ensure writable");
            let view = StepCowAttend {
                pool: cow.pool(),
                handle: cow.handle(),
                row_buf: cow.row_buf(),
                params: &params,
                p0: 0,
            };
            let make_cfg = || Q8Attend {
                k_rows: &d_k_rows,
                v_rows: &d_v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: 0,
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: 0,
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: None,
                cow: Some(view),
            };
            let d_norms = Some((
                d_q_norm.range(0, d_hd * 4).unwrap(),
                d_k_norm.range(0, d_hd * 4).unwrap(),
            ));
            view.rotary_chunk(
                &io,
                d_dims,
                0,
                cache_rows,
                make_cfg(),
                d_ld,
                p0,
                0,
                true,
                d_proj_pref.range(0, p0 * d_ld * 4).unwrap(),
                d_norms,
                None,
                d_q_pref.range(0, p0 * g_hq * d_hd * 4).unwrap(),
                &part_full,
                d_out_pref.range(0, p0 * g_hq * d_hd * 4).unwrap(),
                sm_count,
            )
            .expect("d128 prefix rotary_chunk");
            let d_geom = CpfAttnGeometry {
                m: n,
                n_head: g_hq,
                n_kv_head: d_hkv,
                head_dim: d_hd,
            };
            let d_plan =
                cpf_attn_launch_plan(d_geom, p0 + n, 0, sm_count).expect("d128 launch plan");
            let d_part_bytes = cpf_attn_part_bytes(d_geom, d_plan).expect("d128 part bytes");
            assert!(
                d_part_bytes <= part_full.bytes(),
                "{label}: d128 part_bytes={d_part_bytes} exceeds part_full={}",
                part_full.bytes()
            );
            assert!(
                ctx.attn_prefill_d128_paged_supported(g_hq / d_hkv, true)
                    .expect("d128 paged supported query"),
                "{label}: expected D=128 paged FA2 support on CUDA test device"
            );
            // Exact delta assertions require serialized CUDA execution (`--test-threads=1`).
            let routes_before = cuda::paged_tc_route_count();
            let fb_small_before =
                cuda::paged_tc_fallback_count(cuda::PagedTcFallbackReason::PartWorkspaceTooSmall);
            view.rotary_chunk(
                &io,
                d_dims,
                0,
                cache_rows,
                make_cfg(),
                d_ld,
                n,
                p0,
                true,
                d_proj_chunk.range(0, n * d_ld * 4).unwrap(),
                d_norms,
                None,
                d_q_chunk.range(0, n * g_hq * d_hd * 4).unwrap(),
                &part_full,
                d_out_fast.range(0, n * g_hq * d_hd * 4).unwrap(),
                sm_count,
            )
            .expect("d128 fast rotary_chunk");
            assert_eq!(
                cuda::paged_tc_route_count(),
                routes_before + 1,
                "{label}: fast rotary_chunk must increment paged_tc_route_count (no silent fallback)"
            );
            view.rotary_chunk(
                &io,
                d_dims,
                0,
                cache_rows,
                make_cfg(),
                d_ld,
                n,
                p0,
                true,
                d_proj_chunk.range(0, n * d_ld * 4).unwrap(),
                d_norms,
                None,
                d_q_chunk.range(0, n * g_hq * d_hd * 4).unwrap(),
                &part_small,
                d_out_fb.range(0, n * g_hq * d_hd * 4).unwrap(),
                sm_count,
            )
            .expect("d128 fallback rotary_chunk");
            assert_eq!(
                cuda::paged_tc_fallback_count(cuda::PagedTcFallbackReason::PartWorkspaceTooSmall),
                fb_small_before + 1,
                "{label}: undersized part buffer must record PartWorkspaceTooSmall fallback"
            );
            let df = read_f32(&d_out_fast, n * g_hq * d_hd);
            let db = read_f32(&d_out_fb, n * g_hq * d_hd);
            let mut d_diff = 0.0f32;
            for (&a, &b) in df.iter().zip(db.iter()) {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output");
                d_diff = d_diff.max((a - b).abs());
            }
            assert!(
                d_diff < 5e-3,
                "{label}: rotary_chunk paged FA2 vs kv8_bt_prefill max_diff={d_diff} exceeds 5e-3"
            );
        }
    }

    #[cfg(all(unix, feature = "native-cuda"))]
    #[test]
    fn cuda_unified_kv_cow_dormant_honeycomb_direct_io_parity_and_metrics() {
        use crate::family::kv_disk::{SharedDiskBudget, read_proc_self_io_bytes};
        use crate::family::kv_format::KvRowShape;
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        use crate::family::parking::{PARK_FORMAT_VERSION, ParkIdentity, ParkProfile};
        use crate::family::session_park::{
            AnchorKind, RecurrentKind, SessionParkConfig, SessionParkMode, SessionParkStore,
        };
        use crate::family::step::chunk_identity::{
            CausalChunkNamespace, CausalNamespaceSpec, RopeAndLayoutSpec,
        };
        use crate::family::step::dormant_exec::{
            DormantExecConfig, DormantMode, StepDormantExecutor,
        };
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        use crate::kernels::cuda::{CudaContext, device_present};
        use std::os::unix::fs::PermissionsExt;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        if !device_present("cuda_unified_kv_cow_dormant_honeycomb_direct_io_parity_and_metrics") {
            return;
        }

        const UNIFIED_KV_SUBPROC_VAR: &str = "FIFI_TEST_UNIFIED_KV_COMBINED_MODE";
        const DIRECT_IO_VAR: &str = "FIFI_HONEYCOMB_NVME_DIRECT_IO";
        if let Ok(mode) = std::env::var(UNIFIED_KV_SUBPROC_VAR) {
            let want_direct = match mode.as_str() {
                "buffered" => false,
                "direct" => true,
                other => panic!("unexpected {UNIFIED_KV_SUBPROC_VAR}={other}"),
            };
            let ctx = CudaContext::new().expect("cuda ctx");
            let stream = ctx.stream().expect("cuda stream");

            for &(geom_label, attend_slots, heads_q, heads_kv, head_dim) in &[
                ("qwen36_gqa2_d256", 2usize, 16usize, 2usize, 256usize),
                (
                    "raon_inkling_flint_gqa4_d128",
                    2usize,
                    32usize,
                    4usize,
                    128usize,
                ),
            ] {
                let geom = CowKvGeometry {
                    attend_slots,
                    heads_q,
                    heads_kv,
                    head_dim,
                    q8_kv: true,
                    kv_transform: KvTransformMeta::NONE,
                };
                let rope_and_layout = RopeAndLayoutSpec {
                    k_format: KV_INT8_G32,
                    v_format: KV_INT8_G32,
                    heads_kv,
                    head_dim,
                    block_tokens: COW_KV_BLOCK_TOKENS,
                    attend_slots,
                    delta_slots: 2,
                    rot_dims: 64,
                    rope_sections: [11, 11, 10, 0],
                    freq_base: 1_000_000.0,
                    rope_factor: 1.0,
                    original_context: 1536,
                };
                let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                    model_digest: [0xA1; 32],
                    tokenizer_digest: [0xB2; 32],
                    adapter_digest: [0xC3; 32],
                    rope_and_layout_digest: rope_and_layout.digest(),
                    tenant_scope: [0xD4; 32],
                });
                let layout = StepStateLayout::builder(1536)
                    .recurrent(2, 32, 64)
                    .attention_uniform(
                        attend_slots,
                        KV_INT8_G32,
                        KvRowShape {
                            heads_kv: heads_kv as u64,
                            head_dim: head_dim as u64,
                        },
                        None,
                    )
                    .finalize()
                    .expect("layout");

                let tmp = tempfile::tempdir().expect("unified kv tempdir");
                let dormant_dir = tmp.path().join("dormant-spill");
                let park_dir = tmp.path().join("honeycomb-park");
                std::fs::create_dir_all(&dormant_dir).expect("mkdir dormant");
                std::fs::create_dir_all(&park_dir).expect("mkdir park");
                std::fs::set_permissions(&dormant_dir, std::fs::Permissions::from_mode(0o700))
                    .expect("chmod dormant");
                std::fs::set_permissions(&park_dir, std::fs::Permissions::from_mode(0o700))
                    .expect("chmod park");

                let shared_budget = SharedDiskBudget::partition(32 << 20, None, false);
                let ledger = ResourceLedger::cuda_arc(&ctx).unwrap();

                // Small HostRam park budget (300 KiB) forces cold blocks onto NVMe spill.
                let dormant_cfg = DormantExecConfig {
                    mode: DormantMode::Exact,
                    block_tokens: COW_KV_BLOCK_TOKENS,
                    sink_blocks: 1,
                    recent_blocks: 1,
                    low_watermark_blocks: 4,
                    high_watermark_blocks: 6,
                    top_k: 512,
                    adaptive_every: 8,
                    min_top_k: 128,
                    max_top_k: 1024,
                    target_mass: 0.97,
                    rank: 16,
                    sink: 128,
                    recent: 128,
                    ema_decay: 0.75,
                    stall_threshold: 0.10,
                    zero_evicted: false,
                    compact_vram: false,
                    host_attn: false,
                    sparse_prefill: false,
                    block_sketch: false,
                    block_only: false,
                    block_sketch_sub_tokens: 0,
                    prefill_cold_blocks: 64,
                    park_budget_bytes: 300 * 1024,
                    nvme_dir: Some(dormant_dir.clone()),
                    nvme_max_bytes: Some(16 << 20),
                    peer: None,
                };
                dormant_cfg.validate().expect("validate dormant cfg");

                let pool1 = StepCowPool::open_for_test(&ctx, geom, 14, 12).expect("cow pool1");
                let params1 = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params1");
                let mut state1 =
                    State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("st1");
                let mut cow1 = pool1.new_part(&ctx, &stream, &params1).expect("cow1");
                let dormant1 = StepDormantExecutor::new_cow_backed(
                    &ctx,
                    attend_slots,
                    heads_q,
                    heads_kv,
                    head_dim,
                    1536,
                    6,
                    2,
                    dormant_cfg.clone(),
                    ns,
                )
                .expect("dormant1");
                dormant1.attach_shared_disk_budget(&shared_budget);
                dormant1.attach_resource_ledger(&ledger);

                // 9 full blocks + 37 tail tokens = 10 blocks -> watermark=6 forces 5+ cold blocks.
                let fed = 9 * COW_KV_BLOCK_TOKENS + 37;
                let shape = state1.snapshot_shape();
                let payload_len = shape.bytes(fed).expect("shape bytes");
                let payload: Vec<u8> = (0..payload_len)
                    .map(|i| ((i.wrapping_mul(73) ^ (i >> 5) ^ heads_kv) & 0xff) as u8)
                    .collect();
                let snap =
                    StateSnapshot::from_parts(shape.clone(), fed, payload.clone()).expect("snap");
                let tokens: Vec<u32> = (0..=fed as u32).map(|t| 10_000 + t).collect();

                cow1.import_snapshot(
                    &stream,
                    &state1,
                    &snap,
                    Some(&tokens),
                    pool1.active_namespace(),
                )
                .expect("import1");
                dormant1
                    .note_imported_snapshot(&ctx, &stream, &mut state1, Some(&tokens), fed)
                    .expect("note imported");
                let _ = seal_prefill_cow_dormant_opt(
                    Some(&mut cow1),
                    Some(&dormant1),
                    &ctx,
                    &stream,
                    &mut state1,
                    0,
                    fed,
                )
                .expect("seal prefill cow+dormant");

                let d_acct = dormant1
                    .nvme_physical_accounting()
                    .expect("dormant nvme physical accounting");
                assert!(
                    d_acct.aligned_extent_bytes > 0 && d_acct.logical_payload_bytes > 0,
                    "{geom_label} {mode}: expected dormant cold spill to NVMe, got {d_acct:?}"
                );
                let ledger_nvme_before_save = ledger.snapshot().category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState,
                );
                assert!(ledger_nvme_before_save.backed_bytes >= d_acct.aligned_extent_bytes);

                let pre_drop_export = cow1
                    .export_snapshot(&stream, &state1, Some(&dormant1), fed)
                    .expect("export pre-drop");
                assert_eq!(
                    pre_drop_export.buffer(),
                    payload.as_slice(),
                    "{geom_label} {mode}: pre-drop unified export parity mismatch"
                );
                let (d_dir_bytes, d_cache_bytes, d_reqs_save, d_io_ns, d_verify_ns, d_dir_active) =
                    dormant1.nvme_read_telemetry();
                if want_direct && d_dir_active {
                    assert!(d_dir_bytes > 0);
                    assert_eq!(d_cache_bytes, 0);
                } else {
                    assert_eq!(d_dir_bytes, 0);
                    assert!(d_cache_bytes > 0);
                }
                assert!(d_reqs_save > 0 && d_io_ns > 0 && d_verify_ns > 0);

                // Persist into Honeycomb SessionParkStore (small 512 KiB RAM -> NVMe FreelistSpill).
                let park_dir_str = park_dir.to_string_lossy().into_owned();
                let mut park_cfg = SessionParkConfig::from_raw_with_options(
                    (SessionParkMode::Auto, true),
                    Some("1"),
                    Some("1"),
                    None,
                    Some("16"),
                    Some("1"),
                    Some(&park_dir_str),
                    Some("16"),
                    None,
                )
                .expect("park cfg");
                park_cfg.block_tokens = COW_KV_BLOCK_TOKENS;
                park_cfg.park_budget_bytes = 512 * 1024;
                park_cfg
                    .apply_env_direct_io_policy(None, false, "cow_kv")
                    .expect("park direct_io policy");
                let mut park = SessionParkStore::new_cuda(
                    &ctx,
                    park_cfg,
                    ns,
                    ParkIdentity {
                        model: [0xA1; 32],
                        template: [0xB2; 32],
                        cache_config: rope_and_layout.digest(),
                        format: PARK_FORMAT_VERSION,
                        profile: ParkProfile::Q8,
                        images: Vec::new(),
                    },
                    attend_slots,
                    2,
                    RecurrentKind::DeltaNet,
                    heads_kv,
                    head_dim,
                    crate::family::session_park::ParkKvFormat::from_q8_kv(true),
                )
                .expect("session park");
                park.attach_shared_disk_budget(Arc::clone(&shared_budget));
                park.telemetry_arc()
                    .attach_resource_ledger(Arc::clone(&ledger));

                let cancel_false = AtomicBool::new(false);
                assert!(
                    save_cow_park_anchor_opt(
                        Some(&cow1),
                        &mut park,
                        &ctx,
                        &stream,
                        &state1,
                        Some(&dormant1),
                        &tokens,
                        AnchorKind::PostDecode,
                        &cancel_false,
                    )
                    .expect("save cow park anchor")
                );

                // Drop Session 1 worker objects completely to simulate worker replacement.
                drop(cow1);
                drop(dormant1);
                drop(state1);
                drop(pool1);

                // Reopen fresh worker stack and restore via Honeycomb.
                let pool2 = StepCowPool::open_for_test(&ctx, geom, 22, 12).expect("cow pool2");
                let params2 = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params2");
                let state2 =
                    State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("st2");
                let mut cow2 = pool2.new_part(&ctx, &stream, &params2).expect("cow2");
                // `restore_loop_step_cow_anchor_with_cold` requires at least one token past `anchor.key.len()`.
                let mut restore_prompt = tokens.clone();
                restore_prompt.push(99_999);
                let io_before = read_proc_self_io_bytes();
                let restored_len = restore_cow_park_anchor_opt(
                    Some(&pool2),
                    Some(&mut cow2),
                    &mut park,
                    &ctx,
                    &stream,
                    &state2,
                    None,
                    &restore_prompt,
                    restore_prompt.len(),
                )
                .expect("restore cow park anchor");
                let io_after = read_proc_self_io_bytes();
                assert_eq!(restored_len, tokens.len());
                let restored_export = cow2
                    .export_snapshot(&stream, &state2, None, fed)
                    .expect("export post-restore");
                assert_eq!(
                    restored_export.buffer(),
                    payload.as_slice(),
                    "{geom_label} {mode}: post-worker-replacement restore must be bit-exact"
                );

                let stages = park.telemetry_arc().last_restore_stages();
                assert!(
                    stages.direct_nvme_read_bytes > 0
                        || stages.page_cache_read_bytes > 0
                        || stages.ram_bytes_restored > 0
                );
                if want_direct && park.nvme_direct_io_active() {
                    assert_eq!(stages.page_cache_read_bytes, 0);
                    assert!(stages.direct_nvme_read_bytes > 0);
                } else {
                    assert_eq!(stages.direct_nvme_read_bytes, 0);
                    assert!(
                        stages.page_cache_read_bytes > 0,
                        "{geom_label} {mode}: expected buffered NVMe page-cache read bytes > 0"
                    );
                }
                let p_acct = park
                    .nvme_physical_accounting()
                    .expect("park nvme physical accounting");

                // Verify CoW shared-prefix dedup + branch isolation on the restored pool Stack.
                let params3 = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params3");
                let state3 =
                    State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("st3");
                let mut cow3 = pool2.new_part(&ctx, &stream, &params3).expect("cow3");
                let _ = restore_cow_park_anchor_opt(
                    Some(&pool2),
                    Some(&mut cow3),
                    &mut park,
                    &ctx,
                    &stream,
                    &state3,
                    None,
                    &restore_prompt,
                    restore_prompt.len(),
                )
                .expect("restore sibling onto shared CoW pool");
                let cow_acct = pool2.accounting(fed * 2);
                assert!(
                    cow_acct.deduplicated_blocks() > 0,
                    "{geom_label} {mode}: second session must share restored prefix blocks in VRAM"
                );
                cow3.ensure_writable(&ctx, &stream, 128, 257, pool2.active_namespace())
                    .expect("cow3 fork isolated from cow2");
                let cow2_after_fork = cow2
                    .export_snapshot(&stream, &state2, None, fed)
                    .expect("export cow2 after cow3 fork");
                assert_eq!(
                    cow2_after_fork.buffer(),
                    payload.as_slice(),
                    "{geom_label} {mode}: CoW fork in cow3 must leave cow2 bit-exact"
                );
                let proc_delta = io_before
                    .zip(io_after)
                    .map_or(0, |((r0, _), (r1, _))| r1.saturating_sub(r0));
                let mib_s = ((stages.ram_bytes_restored
                    + stages.direct_nvme_read_bytes
                    + stages.page_cache_read_bytes) as f64
                    / (1024.0 * 1024.0))
                    / (stages.total_ns as f64 / 1e9).max(1e-9);
                println!(
                    "UNIFIED_KV_COMBINED_METRICS geom={geom_label} mode={mode} \
                     direct_active={} ram_b={} direct_nvme_b={} page_cache_b={} \
                     read_amp_b={} coalesced_reads={} io_ms={:.3} verify_ms={:.3} \
                     exposed_wait_ms={:.3} total_ms={:.3} proc_read_delta_b={} \
                     throughput_mib_s={mib_s:.2} cow_dedup_blocks={} cow_vram_saved_b={} \
                     nvme_logical_b={} nvme_aligned_b={} nvme_phys_b={} nvme_reclaimable_b={} \
                     bit_exact=true",
                    park.nvme_direct_io_active(),
                    stages.ram_bytes_restored,
                    stages.direct_nvme_read_bytes,
                    stages.page_cache_read_bytes,
                    stages.read_amplification_bytes,
                    stages.coalesced_reads,
                    stages.storage_io_ns as f64 / 1e6,
                    stages.sha256_verify_ns as f64 / 1e6,
                    stages.io_verify_ns as f64 / 1e6,
                    stages.total_ns as f64 / 1e6,
                    proc_delta,
                    cow_acct.deduplicated_blocks(),
                    cow_acct.physical_vram_saved_bytes(),
                    p_acct.logical_payload_bytes,
                    p_acct.aligned_extent_bytes,
                    p_acct.physical_allocated_bytes,
                    p_acct.reclaimable_bytes,
                );

                drop(cow3);
                drop(cow2);
                drop(park);
                drop(state3);
                drop(state2);
                drop(pool2);
                stream.synchronize().expect("sync cleanup");

                let end_snap = shared_budget.snapshot();
                assert_eq!(end_snap.honeycomb_used_bytes, 0);
                assert_eq!(end_snap.honeycomb_in_flight_bytes, 0);
                assert_eq!(end_snap.honeycomb_active_readers, 0);
            }
            return;
        }

        let exe = std::env::current_exe().expect("current test binary");
        for &(case, val) in &[("buffered", "0"), ("direct", "1")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg("--exact")
                .arg("family::step::cow_kv::tests::cuda_unified_kv_cow_dormant_honeycomb_direct_io_parity_and_metrics")
                .arg("--nocapture")
                .env(UNIFIED_KV_SUBPROC_VAR, case)
                .env(DIRECT_IO_VAR, val);
            let out = cmd.output().expect("spawn unified kv combined test");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            print!("{stdout}");
            assert!(
                out.status.success(),
                "unified kv combined case={case} failed:\nstdout={stdout}\nstderr={stderr}"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_multi_row_cascade_tc_parity_and_rollback() {
        use crate::family::kv_format::{KvRowShape, KvTransformMeta};
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::snapshot::StateSnapshot;
        use crate::family::step::state::State;
        use crate::kernels::cuda::prefill::attn_prefill::AttnBlockTable;
        use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
        use crate::kernels::cuda::resident::kv8_block_table::{
            KV8_BT_BLOCK_TOKENS, KV8_BT_ROW_BYTES,
        };
        use crate::kernels::cuda::resident::multi_row::KvRow;
        use crate::kernels::cuda::resident::step_params::{STEP_PARAMS_BYTES, StepParams};
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present("cuda_step_cow_multi_row_cascade_tc_parity_and_rollback") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let sm_count = ctx.device_multiprocessors().expect("sm_count");
        let d256_ok = ctx
            .attn_prefill_q8_d256_fa2_paged_supported()
            .expect("d256 support");

        let det_f32 = |seed: u64, len: usize, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (((s >> 32) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &crate::kernels::cuda::DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };

        let dummy_kv_buf = ctx.allocate(5 * STEP_PARAMS_BYTES).expect("dummy kv");
        let dummy_r = |i: usize| {
            dummy_kv_buf
                .range(i * STEP_PARAMS_BYTES, STEP_PARAMS_BYTES)
                .expect("dummy r")
        };
        let dummy_kv = ctx
            .kv_rows(&[KvRow {
                k_codes: dummy_r(0),
                k_scales: dummy_r(1),
                v_codes: dummy_r(2),
                v_scales: dummy_r(3),
                step: dummy_r(4),
                cells: 1,
            }])
            .expect("dummy kv_rows");

        const N_SEQ: usize = 4;
        const FED_PREFIX: usize = 256; // 2 shared 128-token CoW physical blocks
        const POSITIONS: [usize; N_SEQ] = [260, 261, 262, 263];
        const ROW_SPLITS: usize = 16;

        let cases: &[(&str, usize, usize, usize, KvTransformMeta, bool)] = &[
            ("d256_g8_none", 16, 2, 256, KvTransformMeta::NONE, d256_ok),
            (
                "d256_g8_fwht",
                16,
                2,
                256,
                KvTransformMeta::FWHT_Q8_D256,
                d256_ok,
            ),
            (
                "d128_g16_none",
                16,
                1,
                128,
                KvTransformMeta::NONE,
                ctx.attn_prefill_d128_paged_supported(16, true)
                    .expect("d128 g16 support"),
            ),
        ];

        let mut ran_cases = 0usize;
        for &(label, hq, hkv, hd, kv_transform, supported) in cases {
            if !supported {
                eprintln!("{label}: skipped (unsupported on device)");
                continue;
            }
            ran_cases += 1;
            let geom = CowKvGeometry {
                attend_slots: 1,
                heads_q: hq,
                heads_kv: hkv,
                head_dim: hd,
                q8_kv: true,
                kv_transform,
            };
            let mut pool =
                StepCowPool::open_for_test(&ctx, geom, 1 + 2 + N_SEQ * 2, 4).expect("pool");
            pool.set_cascade_for_test(CascadeAttnPolicy::ExplicitOptIn, true, true, sm_count);
            let layout = StepStateLayout::builder(512)
                .attention_uniform(
                    1,
                    KV_INT8_G32,
                    KvRowShape {
                        heads_kv: hkv as u64,
                        head_dim: hd as u64,
                    },
                    None,
                )
                .finalize()
                .expect("layout");
            let state0 =
                State::from_layout_external_kv(&Zeroed(OnDevice(&ctx)), &layout).expect("state0");
            let shape = state0.snapshot_shape();
            let snap_bytes = shape.bytes(FED_PREFIX).expect("snap bytes");
            let mut snap_payload = vec![0u8; snap_bytes];
            let scale_unit = (hd / 32) * 2;
            let units = [hd, scale_unit, hd, scale_unit];
            let mut off = 0usize;
            for (plane_idx, &unit) in units.iter().enumerate() {
                let len = hkv * FED_PREFIX * unit;
                if plane_idx % 2 == 0 {
                    for (j, byte) in snap_payload[off..off + len].iter_mut().enumerate() {
                        *byte = (((j.wrapping_mul(29) ^ (j >> 3)) % 193) as i32 - 96) as i8 as u8;
                    }
                } else {
                    const F16_SCALES: [u16; 4] = [0x2800, 0x2c00, 0x3000, 0x3400];
                    for (j, pair) in snap_payload[off..off + len]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        pair.copy_from_slice(&F16_SCALES[(j + plane_idx) % 4].to_le_bytes());
                    }
                }
                off += len;
            }
            assert_eq!(off, snap_bytes, "{label}: snapshot plane bytes");
            let snap =
                StateSnapshot::from_parts(shape, FED_PREFIX, snap_payload).expect("snapshot");
            let prefix_tokens: Vec<u32> = (0..=FED_PREFIX as u32).map(|t| 2000 + t).collect();

            let mut param_bufs = Vec::with_capacity(N_SEQ);
            let mut parts = Vec::with_capacity(N_SEQ);
            let ns = pool.active_namespace();
            for (i, &pos) in POSITIONS.iter().enumerate() {
                let sp = StepParams::new((10 + i) as i32, pos as i32)
                    .expect("step params")
                    .to_bytes();
                let pbuf = ctx.upload(&sp).expect("upload params");
                let mut part = pool.new_part(&ctx, &stream, &pbuf).expect("new part");
                let matched = part
                    .import_snapshot(&stream, &state0, &snap, Some(&prefix_tokens), ns)
                    .expect("import prefix");
                assert_eq!(
                    matched,
                    if i == 0 { 0 } else { FED_PREFIX },
                    "{label} i={i}"
                );
                param_bufs.push(pbuf);
                parts.push(part);
            }
            assert_eq!(
                pool.accounting(FED_PREFIX * N_SEQ).deduplicated_blocks(),
                (N_SEQ - 1) * (FED_PREFIX / KV8_BT_BLOCK_TOKENS),
                "{label}: all sessions must share 2 physical prefix blocks"
            );
            for (part, &pos) in parts.iter_mut().zip(&POSITIONS) {
                part.ensure_writable(&ctx, &stream, FED_PREFIX, pos + 1, ns)
                    .expect("suffix writable");
            }
            assert_eq!(
                pool.pool_rc().borrow().stats().in_use_blocks,
                FED_PREFIX / KV8_BT_BLOCK_TOKENS + N_SEQ,
                "{label}: 2 shared prefix blocks + 1 private suffix block per session"
            );

            // Seed distinct finite suffix KV rows at [FED_PREFIX..pos_i) before attending at pos_i.
            let suffix_bt_buf = ctx.allocate(KV8_BT_ROW_BYTES).expect("suffix bt");
            let pool_rc = pool.pool_rc();
            for (i, &pos) in POSITIONS.iter().enumerate() {
                for p in FED_PREFIX..pos {
                    let row_seed = (i as u64) * 100 + p as u64;
                    let suffix_k = ctx
                        .upload(&to_bytes(&det_f32(55 + row_seed, hkv * hd, 0.5)))
                        .expect("suffix k");
                    let suffix_v = ctx
                        .upload(&to_bytes(&det_f32(66 + row_seed, hkv * hd, 0.5)))
                        .expect("suffix v");
                    let sp = StepParams::new(0, p as i32).expect("suffix sp").to_bytes();
                    let sp_buf = ctx.upload(&sp).expect("suffix sp buf");
                    let srows = pool
                        .build_window_bt_rows(
                            &ctx,
                            &stream,
                            &suffix_bt_buf,
                            &[(&parts[i], &sp_buf)],
                        )
                        .expect("suffix bt rows");
                    pool_rc
                        .borrow()
                        .with_leased_layer_slab(&ctx, &stream, 0, |slab| {
                            ctx.kv8_bt_append_multi(
                                &stream,
                                crate::kernels::cuda::resident::kv8_block_table::Kv8BtAppendMultiCall {
                                    slab,
                                    k: suffix_k.range(0, suffix_k.bytes())?,
                                    v: suffix_v.range(0, suffix_v.bytes())?,
                                    rows: &srows,
                                    code_scale:
                                        crate::kernels::cuda::resident::kv8_append::Kv8CodeScale::StoredHalf,
                                },
                            )
                        })
                        .expect("seed suffix row");
                }
            }

            prepare_window_cow(
                Some(&pool),
                &ctx,
                &stream,
                parts
                    .iter_mut()
                    .zip(POSITIONS)
                    .map(|(p, pos)| (Some(p), pos)),
                N_SEQ,
            )
            .expect("prepare_window_cow");
            assert!(pool.has_cascade_prefix_part(), "{label}");

            let pos_pairs: Vec<_> = parts.iter().zip(POSITIONS).collect();
            let shared = pool.common_shared_prefix_tokens(&pos_pairs);
            assert_eq!(shared, FED_PREFIX, "{label}: common shared prefix");
            let bt_buf = ctx.allocate(N_SEQ * KV8_BT_ROW_BYTES).expect("bt buf");
            let bt_items: Vec<_> = parts.iter().zip(&param_bufs).collect();
            let bt_rows = pool
                .build_window_bt_rows(&ctx, &stream, &bt_buf, &bt_items)
                .expect("bt rows");
            let prefix_bt = AttnBlockTable {
                block_table: parts[0].handle().device_table_range().expect("bt0"),
                max_blocks: parts[0].handle().max_blocks(),
            };
            let ld = hq * 2 * hd;
            let q_host = to_bytes(&det_f32(11, N_SEQ * hq * hd, 0.5));
            let k_host = to_bytes(&det_f32(22, N_SEQ * hkv * hd, 0.5));
            let v_host = to_bytes(&det_f32(33, N_SEQ * hkv * hd, 0.5));
            let proj_host = to_bytes(&det_f32(44, N_SEQ * ld, 0.5));
            let part_buf = ctx
                .allocate(attn_q8_part_bytes_for(N_SEQ, hq, hd, ROW_SPLITS).expect("part bytes"))
                .expect("part buf");
            let scale = (hd as f32).sqrt().recip();

            let run_arm = |pool: &StepCowPool, pbt: Option<AttnBlockTable<'_>>| {
                let q_dev = ctx.upload(&q_host).expect("q");
                let k_dev = ctx.upload(&k_host).expect("k");
                let v_dev = ctx.upload(&v_host).expect("v");
                let proj_dev = ctx.upload(&proj_host).expect("proj");
                let out_dev = ctx.allocate(N_SEQ * hq * hd * 4).expect("out");
                multi_row_attend_dispatch(
                    &ctx,
                    &stream,
                    None,
                    true,
                    None,
                    None,
                    Some(pool),
                    Some(&bt_rows),
                    shared,
                    pbt,
                    kv_transform,
                    0,
                    0,
                    0,
                    N_SEQ,
                    ROW_SPLITS,
                    false,
                    scale,
                    [hq, hkv, hd, ld],
                    [
                        q_dev.range(0, q_dev.bytes()).expect("qr"),
                        k_dev.range(0, k_dev.bytes()).expect("kr"),
                        v_dev.range(0, v_dev.bytes()).expect("vr"),
                        proj_dev.range(0, proj_dev.bytes()).expect("pr"),
                        out_dev.range(0, out_dev.bytes()).expect("or"),
                    ],
                    &part_buf,
                    &dummy_kv,
                )
                .expect("multi_row_attend_dispatch");
                (
                    read_f32(&out_dev, N_SEQ * hq * hd),
                    pool.take_cascade_counts(),
                )
            };

            // Arm A: TC cascade enabled and eligible (graph key must bypass capture).
            assert!(
                pool.window_graph_cascade_key(N_SEQ, shared).is_none(),
                "{label}"
            );
            let (out_tc, counts_tc) = run_arm(&pool, Some(prefix_bt));
            assert_eq!(counts_tc, (1, 1), "{label}: expected 1 TC cascade dispatch");

            // Arm B: TC enabled but missing prefix_bt -> scalar cascade fallback.
            let (out_no_bt, counts_no_bt) = run_arm(&pool, None);
            assert_eq!(counts_no_bt, (1, 0), "{label}: expected scalar fallback");

            // Arm C: TC rolled back (=0) with valid prefix_bt -> graph key keeps shared prefix
            // and scalar cascade ignores prefix_bt, matching Arm B bit-for-bit.
            pool.set_cascade_for_test(CascadeAttnPolicy::ExplicitOptIn, false, true, sm_count);
            assert_eq!(
                pool.window_graph_cascade_key(N_SEQ, shared),
                Some(shared),
                "{label}"
            );
            let (out_scalar, counts_scalar) = run_arm(&pool, Some(prefix_bt));
            assert_eq!(counts_scalar, (1, 0), "{label}: expected scalar rollback");

            assert_eq!(
                out_no_bt.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: missing-bt fallback must match rollback=0 bit-for-bit"
            );
            let mut max_abs = 0.0f32;
            for (&a, &b) in out_tc.iter().zip(&out_scalar) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}: non-finite {a} vs {b}"
                );
                max_abs = max_abs.max((a - b).abs());
            }
            assert!(max_abs < 5e-3, "{label}: TC vs scalar max_abs={max_abs}");
        }
        assert!(
            ran_cases > 0,
            "at least one cascade TC geometry must be supported on this device"
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_persisting_l2_guard_and_step_cow_window_lifecycle() {
        use crate::family::mem::ResourceLedger;
        use crate::family::session_park::GPU_COW_VAR;
        use crate::kernels::cuda::{CudaContext, L2AccessProperty, device_present};
        use crate::kernels::vmm_core::VmmSwitchConfig;
        use std::sync::Arc;

        if !device_present("cuda_persisting_l2_guard_and_step_cow_window_lifecycle") {
            return;
        }
        const SUBPROC_VAR: &str = "FIFI_TEST_PERSISTING_L2_SUBPROC";
        if std::env::var(SUBPROC_VAR).as_deref() == Ok("1") {
            let ctx = CudaContext::new().expect("cuda ctx");
            let stream = ctx.stream().expect("stream");
            let geom = CowKvGeometry {
                attend_slots: 2,
                heads_q: 16,
                heads_kv: 2,
                head_dim: 256,
                q8_kv: true,
                kv_transform: KvTransformMeta::NONE,
            };

            // 1. Direct CudaContext carveout multi-guard non-shrink and last-release reset.
            assert_eq!(ctx.l2_persist_guard_state(), None);
            let big = ctx
                .acquire_l2_persist_carveout(64 * 1024 * 1024)
                .expect("acquire big")
                .expect("sm_80+ persisting L2 guard");
            let (big_count, big_carve) = ctx.l2_persist_guard_state().expect("big state");
            assert_eq!(big_count, 1);
            assert!(big_carve > 0);

            let small = ctx
                .acquire_l2_persist_carveout(256 * 1024)
                .expect("acquire small")
                .expect("small guard");
            assert_eq!(ctx.l2_persist_guard_state(), Some((2, big_carve)));
            drop(small);
            assert_eq!(ctx.l2_persist_guard_state(), Some((1, big_carve)));

            // 2. Direct stream window update and idle clear.
            let kv = ctx.allocate(512 * 1024).expect("kv buf");
            let range = kv.range(0, 512 * 1024).expect("kv range");
            assert!(
                stream
                    .set_kv_l2_window(&ctx, &range, big.caps(), L2AccessProperty::Streaming)
                    .expect("set_kv_l2_window")
            );
            assert!(stream.clear_l2_window_if_idle());
            drop(big);
            assert_eq!(ctx.l2_persist_guard_state(), None);

            // 3. Conventional StepCowPool window caching, slot!=0 skip, and clear re-arm.
            let pool = StepCowPool::open(
                &ctx,
                "l2-qual-conv",
                geom,
                512,
                512,
                2,
                0,
                0,
                None,
                None,
                None,
                VmmSwitchConfig::disabled(),
            )
            .expect("open conv")
            .expect("cow pool");
            assert!(pool.has_l2_persist_guard());
            assert_eq!(pool.l2_window_sets(), 0);
            pool.ensure_l2_window(&ctx, &stream, 1).expect("slot 1");
            assert_eq!(pool.l2_window_sets(), 0);
            pool.ensure_l2_window(&ctx, &stream, 0)
                .expect("slot 0 first");
            assert_eq!(pool.l2_window_sets(), 1);
            pool.ensure_l2_window(&ctx, &stream, 0)
                .expect("slot 0 cached");
            assert_eq!(pool.l2_window_sets(), 1);
            pool.clear_l2_window(&stream);
            pool.ensure_l2_window(&ctx, &stream, 0)
                .expect("slot 0 rearm");
            assert_eq!(pool.l2_window_sets(), 2);
            drop(pool);
            assert_eq!(ctx.l2_persist_guard_state(), None);

            // 4. VMM-backed StepCowPool window path (uses with_leased_layer_slab).
            let vmm_ledger = Arc::new(ResourceLedger::discrete(
                24 * 1024 * 1024 * 1024,
                24 * 1024 * 1024 * 1024,
            ));
            let vmm_pool = StepCowPool::open(
                &ctx,
                "l2-qual-vmm",
                geom,
                4096,
                4096,
                2,
                0,
                0,
                None,
                None,
                Some(&vmm_ledger),
                VmmSwitchConfig::resolve(Some("1")).expect("vmm cfg"),
            )
            .expect("open vmm")
            .expect("vmm cow pool");
            assert!(
                vmm_pool.pool_rc().borrow().is_vmm(),
                "expected VMM-backed StepCowPool (got {})",
                vmm_pool.pool_rc().borrow().backing_mode().label()
            );
            assert!(vmm_pool.has_l2_persist_guard());
            vmm_pool
                .ensure_l2_window(&ctx, &stream, 0)
                .expect("vmm slot 0");
            assert_eq!(vmm_pool.l2_window_sets(), 1);
            vmm_pool
                .ensure_l2_window(&ctx, &stream, 0)
                .expect("vmm slot 0 cached");
            assert_eq!(vmm_pool.l2_window_sets(), 1);
            vmm_pool.clear_l2_window(&stream);
            vmm_pool
                .ensure_l2_window(&ctx, &stream, 0)
                .expect("vmm slot 0 rearm");
            assert_eq!(vmm_pool.l2_window_sets(), 2);
            drop(vmm_pool);
            assert_eq!(ctx.l2_persist_guard_state(), None);
            return;
        }

        let exe = std::env::current_exe().expect("current test binary");
        let out = std::process::Command::new(&exe)
            .arg("--exact")
            .arg("family::step::cow_kv::tests::cuda_persisting_l2_guard_and_step_cow_window_lifecycle")
            .arg("--nocapture")
            .env(SUBPROC_VAR, "1")
            .env("FIFI_CUDA_PERSISTING_L2", "1")
            .env(GPU_COW_VAR, "1")
            .output()
            .expect("spawn persisting L2 subproc");
        assert!(
            out.status.success(),
            "persisting L2 subproc failed ({:?})\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn step_can_batch_window_caps_rejects_mamba_and_non_rotary_attend() {
        use crate::family::step::attend;
        use crate::family::step::dormant_exec::StepPlanSpec;
        use crate::family::step::recipe::{Forward, Layer, MambaNames, Mixer, Site};
        let rotary_spec = StepPlanSpec::with_geometry(
            "rotary-caps",
            0,
            0,
            0,
            1,
            32,
            2,
            128,
            true,
            (0, [0; 4], 10_000.0, 1.0, 4096),
        );
        let mamba_spec = StepPlanSpec::with_geometry(
            "mamba-caps",
            1,
            16,
            32,
            1,
            32,
            2,
            128,
            true,
            (0, [0; 4], 10_000.0, 1.0, 4096),
        );
        let dims = [32, 2, 128, 0, 0];
        let mamba_dims = [32, 2, 128, 128, 128];
        let flags = [true, true, false, false, true, false];
        let ungated_flags = [true, true, false, false, false, false];
        let rotary_layer = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::rotary("a".into(), None, true),
                slot: 0,
            },
            forward: Forward::None,
        };
        assert!(step_can_batch_window_caps(
            &rotary_spec,
            std::slice::from_ref(&rotary_layer),
            dims,
            flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &rotary_spec,
            std::slice::from_ref(&rotary_layer),
            dims,
            ungated_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        let mamba_layer = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Mamba {
                names: Box::new(MambaNames {
                    in_proj: "in".into(),
                    out_proj: "o".into(),
                    conv_weight: "c".into(),
                    conv_bias: "cb".into(),
                    dt_bias: "dt".into(),
                    a: "a".into(),
                    d: "d".into(),
                    norm: "nm".into(),
                }),
                slot: 0,
            },
            forward: Forward::None,
        };
        assert!(!step_can_batch_window_caps(
            &mamba_spec,
            &[mamba_layer, rotary_layer],
            mamba_dims,
            flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        let relative_layer = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::Relative,
                slot: 0,
            },
            forward: Forward::None,
        };
        assert!(!step_can_batch_window_caps(
            &rotary_spec,
            &[relative_layer],
            dims,
            flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn step_can_batch_window_caps_accepts_f16_sparse_and_rejects_invalid_configs() {
        use crate::family::spec::IndexerGeometry;
        use crate::family::step::attend;
        use crate::family::step::dormant_exec::StepPlanSpec;
        use crate::family::step::indexer::{Indexer, IndexerNames};
        use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
        use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
        let make_sparse_layer = |norms: bool, sinks: Option<String>| Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::Sparse {
                    attend: Box::new(attend::Scoring::Rotary {
                        stem: "a".into(),
                        gate: None,
                        norms,
                        sinks,
                    }),
                    indexer: Box::new(Indexer {
                        names: IndexerNames {
                            query: "iq".into(),
                            key: "ik".into(),
                            q_norm: "iqn".into(),
                            k_norm: "ikn".into(),
                        },
                        geometry: IndexerGeometry {
                            heads: 2,
                            key_heads: 1,
                            head_dim: 32,
                            ratio: 4,
                            budget: 4,
                        },
                    }),
                },
                slot: 0,
            },
            forward: Forward::None,
        };
        let idx_spec = QsaIndexerSpec::with_format(4, 32, QsaIndexFormat::Int8G32).unwrap();
        let base_spec = StepPlanSpec::with_geometry(
            "sparse-caps",
            0,
            0,
            0,
            1,
            4,
            1,
            256,
            false,
            (0, [0; 4], 10_000.0, 1.0, 64),
        );
        let sparse_spec = base_spec.clone().with_indexer(idx_spec);
        let sparse_layer = make_sparse_layer(true, None);
        let dims = [4, 1, 256, 0, 0];
        let f16_flags = [false, true, false, false, true, false];
        assert!(step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        // Reject Q8 KV, missing indexer spec, wrong head_dim, ungated, transform, norms=false, sinks=Some.
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            [true, true, false, false, true, false],
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &base_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_layer),
            [4, 1, 128, 0, 0],
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            [false, true, false, false, false, false],
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            f16_flags,
            KvTransformMeta::FWHT_D256_SINK4_F16,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&make_sparse_layer(false, None)),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&make_sparse_layer(true, Some("s".into()))),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        // Reject packed KV pair and sliding window on sparse layers.
        let packed_spec = sparse_spec
            .clone()
            .with_kv_pair(crate::family::kv_format::KvPlanePair::INT4_SYM_G32);
        assert!(!step_can_batch_window_caps(
            &packed_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        let sliding_spec = sparse_spec
            .clone()
            .with_sliding_per_slot(vec![Some(
                crate::family::step::layout::SlidingWindow::new(8, 0, 8).expect("sliding"),
            )])
            .expect("sliding_per_slot");
        assert!(!step_can_batch_window_caps(
            &sliding_spec,
            std::slice::from_ref(&sparse_layer),
            dims,
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        // Mixed dense rotary + sparse: G4 F16 fails dense_ok; G8 F16 d=256 succeeds.
        let dense_layer = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::rotary("d".into(), None, true),
                slot: 1,
            },
            forward: Forward::None,
        };
        let mixed_spec = StepPlanSpec::with_geometry(
            "mixed-caps",
            0,
            0,
            0,
            2,
            8,
            1,
            256,
            false,
            (0, [0; 4], 10_000.0, 1.0, 64),
        )
        .with_indexer(idx_spec);
        let mixed_layers = [sparse_layer, dense_layer];
        assert!(!step_can_batch_window_caps(
            &mixed_spec,
            &mixed_layers,
            [4, 1, 256, 0, 0],
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
        assert!(step_can_batch_window_caps(
            &mixed_spec,
            &mixed_layers,
            [8, 1, 256, 0, 0],
            f16_flags,
            KvTransformMeta::NONE,
            None,
            None,
        ));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn step_can_batch_window_caps_gates_unnormed_dense_rotary_only() {
        use crate::family::spec::IndexerGeometry;
        use crate::family::step::attend;
        use crate::family::step::dormant_exec::StepPlanSpec;
        use crate::family::step::indexer::{Indexer, IndexerNames};
        use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
        use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
        let dims = [32, 2, 128, 0, 0];
        let dense_unnormed = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::rotary("a".into(), Some("g".into()), false),
                slot: 0,
            },
            forward: Forward::None,
        };
        let dense_sinks = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::Rotary {
                    stem: "a".into(),
                    gate: Some("g".into()),
                    norms: false,
                    sinks: Some("s".into()),
                },
                slot: 0,
            },
            forward: Forward::None,
        };
        for q8_kv in [false, true] {
            let spec = StepPlanSpec::with_geometry(
                "unnormed-caps",
                0,
                0,
                0,
                1,
                32,
                2,
                128,
                q8_kv,
                (0, [0; 4], 10_000.0, 1.0, 4096),
            );
            assert!(!step_can_batch_window_caps(
                &spec,
                std::slice::from_ref(&dense_unnormed),
                dims,
                [q8_kv, true, false, false, true, false],
                KvTransformMeta::NONE,
                None,
                None,
            ));
            assert!(step_can_batch_window_caps(
                &spec,
                std::slice::from_ref(&dense_unnormed),
                dims,
                [q8_kv, true, false, false, true, true],
                KvTransformMeta::NONE,
                None,
                None,
            ));
            assert!(!step_can_batch_window_caps(
                &spec,
                std::slice::from_ref(&dense_sinks),
                dims,
                [q8_kv, true, false, false, true, true],
                KvTransformMeta::NONE,
                None,
                None,
            ));
            assert!(!step_can_batch_window_caps(
                &spec,
                std::slice::from_ref(&dense_unnormed),
                dims,
                [q8_kv, true, false, false, false, true],
                KvTransformMeta::NONE,
                None,
                None,
            ));
        }
        let sparse_unnormed = Layer {
            norms: [Some("n".into()), None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: attend::Scoring::Sparse {
                    attend: Box::new(attend::Scoring::Rotary {
                        stem: "a".into(),
                        gate: None,
                        norms: false,
                        sinks: None,
                    }),
                    indexer: Box::new(Indexer {
                        names: IndexerNames {
                            query: "iq".into(),
                            key: "ik".into(),
                            q_norm: "iqn".into(),
                            k_norm: "ikn".into(),
                        },
                        geometry: IndexerGeometry {
                            heads: 2,
                            key_heads: 1,
                            head_dim: 32,
                            ratio: 4,
                            budget: 4,
                        },
                    }),
                },
                slot: 0,
            },
            forward: Forward::None,
        };
        let sparse_spec = StepPlanSpec::with_geometry(
            "sparse-unnormed",
            0,
            0,
            0,
            1,
            4,
            1,
            256,
            false,
            (0, [0; 4], 10_000.0, 1.0, 64),
        )
        .with_indexer(QsaIndexerSpec::with_format(4, 32, QsaIndexFormat::Int8G32).unwrap());
        assert!(!step_can_batch_window_caps(
            &sparse_spec,
            std::slice::from_ref(&sparse_unnormed),
            [4, 1, 256, 0, 0],
            [false, true, false, false, true, true],
            KvTransformMeta::NONE,
            None,
            None,
        ));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_step_cow_ungated_nope_g16_d128_matches_fallback() {
        use crate::family::step::attend::{self, Q8Attend};
        use crate::family::step::rows::StepIo;
        use crate::kernels::cuda::CudaContext;
        use crate::kernels::cuda::prefill::attn_prefill::{
            CPF_ATTN_Q_TILE, CpfAttnGeometry, cpf_attn_launch_plan, cpf_attn_part_bytes,
        };
        use crate::kernels::cuda::resident::attn_decode::AttnSplit;
        use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;
        let Ok(ctx) = CudaContext::new() else {
            eprintln!("SKIPPED (no CUDA device)");
            return;
        };
        let stream = ctx.stream().expect("stream");
        let sm_count = ctx.device_multiprocessors().expect("sm count");
        let (hq, hkv, hd) = (32usize, 2usize, 128usize);
        let ld = (hq + 2 * hkv) * hd;
        let (p0, n, cache_rows) = (132usize, 4usize, 256usize);
        let total = p0 + n;
        let fill = |len: usize, seed: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 4);
            for i in 0..len {
                let v = (i as f32 * 0.017 + seed).sin() * 0.25;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let read_f32 = |buf: &crate::kernels::cuda::DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let dims = attend::Dims {
            heads: hq,
            kv_heads: hkv,
            head_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            eps: 1e-5,
            rot_dims: 0,
            freq_base: 10_000.0,
            row_splits: AttnSplit::Q8.max_splits,
        };
        let geom = CowKvGeometry {
            attend_slots: 1,
            heads_q: hq,
            heads_kv: hkv,
            head_dim: hd,
            q8_kv: true,
            kv_transform: KvTransformMeta::NONE,
        };
        let pool = StepCowPool::open_for_test(&ctx, geom, 4, 4).expect("open pool");
        let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES]).expect("params");
        let mut cow = pool.new_part(&ctx, &stream, &params).expect("part");
        cow.ensure_writable(&ctx, &stream, 0, total, pool.active_namespace())
            .expect("ensure writable");
        let proj_pref = ctx.upload(&fill(p0 * ld, 0.3)).expect("proj pref");
        let proj_tail = ctx.upload(&fill(n * ld, 1.1)).expect("proj tail");
        let k_rows = ctx.allocate(p0 * hkv * hd * 4).expect("k");
        let v_rows = ctx.allocate(p0 * hkv * hd * 4).expect("v");
        let q_pref = ctx.allocate(p0 * hq * hd * 4).expect("q pref");
        let q_tail = ctx.allocate(n * hq * hd * 4).expect("q tail");
        let out_pref = ctx.allocate(p0 * hq * hd * 4).expect("out pref");
        let out_tc = ctx.allocate(n * hq * hd * 4).expect("out tc");
        let out_fb = ctx.allocate(n * hq * hd * 4).expect("out fb");
        let out_row_tc = ctx.allocate(n * hq * hd * 4).expect("out row tc");
        let out_row_ex = ctx.allocate(n * hq * hd * 4).expect("out row ex");
        let cpf_geom = CpfAttnGeometry {
            m: p0.max(CPF_ATTN_Q_TILE),
            n_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
        };
        let plan = cpf_attn_launch_plan(cpf_geom, total, 0, sm_count).expect("plan");
        let part_full = ctx
            .allocate(cpf_attn_part_bytes(cpf_geom, plan).expect("part bytes"))
            .expect("part full");
        let part_small = ctx.allocate(4).expect("part small");
        let view = StepCowAttend {
            pool: cow.pool(),
            handle: cow.handle(),
            row_buf: cow.row_buf(),
            params: &params,
            p0: 0,
        };
        let make_cfg = |tx: KvTransformMeta| Q8Attend {
            k_rows: &k_rows,
            v_rows: &v_rows,
            k_format: KvFormat::INT8_G32,
            v_format: KvFormat::INT8_G32,
            k_hi_offset: 0,
            scales_offset: 0,
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: 0,
            v_sink_offset: 0,
            kv_transform: tx,
            dormant: None,
            cow: Some(view),
        };
        let empty_weights = crate::family::project::cuda::CudaWeights::from_weights(Vec::new())
            .expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io = StepIo {
            family: "nemotron_h_moe",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let io_exact = StepIo {
            family: "nemotron_h_moe",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: true,
        };
        // Reject hadamard KV transform on ungated projections before any device launch.
        assert!(
            view.rotary_chunk(
                &io,
                dims,
                0,
                cache_rows,
                make_cfg(KvTransformMeta::FWHT_Q8_D256),
                ld,
                n,
                p0,
                false,
                proj_tail.range(0, n * ld * 4).unwrap(),
                None,
                None,
                q_tail.range(0, n * hq * hd * 4).unwrap(),
                &part_full,
                out_tc.range(0, n * hq * hd * 4).unwrap(),
                sm_count,
            )
            .is_err()
        );
        view.rotary_chunk(
            &io,
            dims,
            0,
            cache_rows,
            make_cfg(KvTransformMeta::NONE),
            ld,
            p0,
            0,
            false,
            proj_pref.range(0, p0 * ld * 4).unwrap(),
            None,
            None,
            q_pref.range(0, p0 * hq * hd * 4).unwrap(),
            &part_full,
            out_pref.range(0, p0 * hq * hd * 4).unwrap(),
            sm_count,
        )
        .expect("ungated prefix rotary_chunk");
        view.rotary_chunk(
            &io,
            dims,
            0,
            cache_rows,
            make_cfg(KvTransformMeta::NONE),
            ld,
            n,
            p0,
            false,
            proj_tail.range(0, n * ld * 4).unwrap(),
            None,
            None,
            q_tail.range(0, n * hq * hd * 4).unwrap(),
            &part_full,
            out_tc.range(0, n * hq * hd * 4).unwrap(),
            sm_count,
        )
        .expect("ungated tc rotary_chunk");
        view.rotary_chunk(
            &io,
            dims,
            0,
            cache_rows,
            make_cfg(KvTransformMeta::NONE),
            ld,
            n,
            p0,
            false,
            proj_tail.range(0, n * ld * 4).unwrap(),
            None,
            None,
            q_tail.range(0, n * hq * hd * 4).unwrap(),
            &part_small,
            out_fb.range(0, n * hq * hd * 4).unwrap(),
            sm_count,
        )
        .expect("ungated fallback rotary_chunk");
        let a = read_f32(&out_tc, n * hq * hd);
        let b = read_f32(&out_fb, n * hq * hd);
        let max_chunk_diff = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_chunk_diff < 5e-3,
            "ungated NoPE G=16 D=128 rotary_chunk max_diff={max_chunk_diff}"
        );
        let mut pos_bytes = Vec::with_capacity(n * 4);
        for i in 0..n {
            pos_bytes.extend_from_slice(&((p0 + i) as i32).to_le_bytes());
        }
        let pos_buf = ctx.upload(&pos_bytes).expect("pos");
        let caller_status = ctx.upload(&[0u8; 4]).expect("status");
        let row_view = StepCowAttend { p0, ..view };
        let row_cfg = Q8Attend {
            cow: Some(row_view),
            ..make_cfg(KvTransformMeta::NONE)
        };
        row_view
            .rotary_row(
                &io,
                dims,
                0,
                cache_rows,
                row_cfg,
                ld,
                n,
                false,
                proj_tail.range(0, n * ld * 4).unwrap(),
                None,
                None,
                q_tail.range(0, n * hq * hd * 4).unwrap(),
                &part_full,
                out_row_tc.range(0, n * hq * hd * 4).unwrap(),
                pos_buf.range(0, pos_bytes.len()).unwrap(),
                caller_status.range(0, 4).unwrap(),
            )
            .expect("ungated rotary_row tc");
        row_view
            .rotary_row(
                &io_exact,
                dims,
                0,
                cache_rows,
                row_cfg,
                ld,
                n,
                false,
                proj_tail.range(0, n * ld * 4).unwrap(),
                None,
                None,
                q_tail.range(0, n * hq * hd * 4).unwrap(),
                &part_full,
                out_row_ex.range(0, n * hq * hd * 4).unwrap(),
                pos_buf.range(0, pos_bytes.len()).unwrap(),
                caller_status.range(0, 4).unwrap(),
            )
            .expect("ungated rotary_row exact");
        let ra = read_f32(&out_row_tc, n * hq * hd);
        let rb = read_f32(&out_row_ex, n * hq * hd);
        let max_row_diff = ra
            .iter()
            .zip(rb.iter())
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_row_diff < 5e-3,
            "ungated NoPE G=16 D=128 rotary_row max_diff={max_row_diff}"
        );
        // Exercise the n == 1 kv8_bt_append_multi + kv8_bt_decode_multi path (proj: None, ld: 0)
        // against rotary_chunk n == 1 at the same position.
        use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
        use crate::kernels::cuda::resident::step_params::StepParams;
        // Update `params` in place because `cow.row_buf()` caches its device pointer.
        stream.synchronize().expect("sync before row1 params");
        ctx.upload_at(
            &params,
            0,
            &StepParams {
                token_id: 0,
                pos: p0 as i32,
                kv_len: (p0 + 1) as i32,
                kv_slot: p0 as i32,
                status: 0,
                pad: [0; 3],
            }
            .to_bytes(),
        )
        .expect("row1 params");
        let row1_part_bytes = attn_q8_part_bytes_for(1, hq, hd, dims.row_splits).expect("r1 part");
        let row1_part = ctx
            .allocate(row1_part_bytes.max(part_full.bytes()))
            .expect("row1 part buf");
        let row1_view = StepCowAttend { p0, ..view };
        let row1_cfg = Q8Attend {
            cow: Some(row1_view),
            ..make_cfg(KvTransformMeta::NONE)
        };
        row1_view
            .rotary_row(
                &io,
                dims,
                0,
                cache_rows,
                row1_cfg,
                ld,
                1,
                false,
                proj_tail.range(0, ld * 4).unwrap(),
                None,
                None,
                q_tail.range(0, hq * hd * 4).unwrap(),
                &row1_part,
                out_row_tc.range(0, hq * hd * 4).unwrap(),
                pos_buf.range(0, 4).unwrap(),
                caller_status.range(0, 4).unwrap(),
            )
            .expect("ungated n=1 rotary_row");
        row1_view
            .rotary_chunk(
                &io_exact,
                dims,
                0,
                cache_rows,
                row1_cfg,
                ld,
                1,
                p0,
                false,
                proj_tail.range(0, ld * 4).unwrap(),
                None,
                None,
                q_tail.range(0, hq * hd * 4).unwrap(),
                &row1_part,
                out_row_ex.range(0, hq * hd * 4).unwrap(),
                sm_count,
            )
            .expect("ungated n=1 rotary_chunk exact");
        let r1a = read_f32(&out_row_tc, hq * hd);
        let r1b = read_f32(&out_row_ex, hq * hd);
        let max_r1_diff = r1a
            .iter()
            .zip(r1b.iter())
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_r1_diff < 5e-3,
            "ungated NoPE G=16 D=128 n=1 rotary_row max_diff={max_r1_diff}"
        );
    }
}
