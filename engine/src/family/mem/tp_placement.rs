//! Model-agnostic multi-GPU tensor-parallel placement planner, frozen at model load.
//!
//! Computes bandwidth-waterfilled or conservative-even shares across up to four peer-connected
//! cards, rounds across legal quantization and head-group grains, repairs per-card VRAM overruns,
//! and emits a structured [`PlacementReceipt`]. Family adapters supply exact per-card weight and
//! KV byte accounting via [`TpPlacementBackend`].

use std::ops::Range;

use crate::EngError;

const MIB: u64 = 1024 * 1024;
pub(crate) const VALUE_BLOCK: usize = 32;
const NATIVE_ROWS_MULTIPLE: usize = 4;

fn refuse(message: String) -> EngError {
    EngError::BadRequest(format!("multi-GPU placement: {message}"))
}

fn mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / MIB as f64)
}

/// Double-data-rate theoretical peak memory bandwidth (`bus_width_bits / 8 * 2 * memory_clock_hz`).
pub(crate) fn ddr_bandwidth_bytes(bus_width_bits: u32, memory_clock_hz: u64) -> u64 {
    u64::from(bus_width_bits) / 8 * 2 * memory_clock_hz
}

/// Hardware properties and peer-access row of one card at load time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeviceProfile {
    pub(crate) device: usize,
    pub(crate) name: String,
    pub(crate) total_bytes: u64,
    pub(crate) free_bytes: u64,
    pub(crate) multiprocessors: u32,
    pub(crate) memory_bandwidth_bytes: u64,
    pub(crate) can_access: Vec<bool>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl DeviceProfile {
    /// Builds one profile from probed CUDA [`DeviceFacts`](crate::kernels::cuda::peer::DeviceFacts).
    pub(crate) fn from_facts(facts: &crate::kernels::cuda::peer::DeviceFacts) -> Self {
        Self {
            device: facts.device,
            name: facts.name.clone(),
            total_bytes: facts.total_bytes,
            free_bytes: facts.free_bytes,
            multiprocessors: facts.multiprocessors,
            memory_bandwidth_bytes: ddr_bandwidth_bytes(
                facts.bus_width_bits,
                facts.memory_clock_hz,
            ),
            can_access: facts.can_access.clone(),
        }
    }
}

/// Builds profiles for every probed device in probe order.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn profiles_from_facts(
    facts: &[crate::kernels::cuda::peer::DeviceFacts],
) -> Vec<DeviceProfile> {
    facts.iter().map(DeviceProfile::from_facts).collect()
}

/// Per-card safety reserve and fixed CUDA context/mailbox overhead allowance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlacementPolicy {
    pub(crate) safety_reserve_bytes: u64,
    pub(crate) cuda_overhead_bytes: u64,
}

impl Default for PlacementPolicy {
    fn default() -> Self {
        Self {
            safety_reserve_bytes: 512 * MIB,
            cuda_overhead_bytes: 256 * MIB,
        }
    }
}

/// One card's committed bytes under the chosen plan (`planned_bytes` excludes `safety_reserve_bytes`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CardCommitment {
    pub(crate) device: usize,
    pub(crate) name: String,
    pub(crate) free_bytes: u64,
    pub(crate) sliced_weights_bytes: u64,
    pub(crate) replicated_weights_bytes: u64,
    pub(crate) embedding_bytes: u64,
    pub(crate) kv_cache_bytes: u64,
    pub(crate) delta_state_bytes: u64,
    pub(crate) cuda_overhead_bytes: u64,
    pub(crate) safety_reserve_bytes: u64,
    pub(crate) planned_bytes: u64,
    pub(crate) memory_bandwidth_bytes: u64,
    pub(crate) share: Option<f64>,
    pub(crate) clamped: bool,
    pub(crate) peer_access: Vec<bool>,
}

/// Machine-readable record of why the placement plan was chosen.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlacementReceipt {
    pub(crate) evidence: &'static str,
    pub(crate) model: &'static str,
    pub(crate) chosen: &'static str,
    pub(crate) reason: String,
    pub(crate) refusals: Vec<String>,
    pub(crate) geometry_capped: Vec<String>,
    pub(crate) policy_safety_reserve_bytes: u64,
    pub(crate) policy_cuda_overhead_bytes: u64,
    pub(crate) cards: Vec<CardCommitment>,
}

impl PlacementReceipt {
    pub(crate) fn to_json(&self) -> String {
        let mut out = String::from("{");
        let field = |out: &mut String, key: &str, value: String, first: &mut bool| {
            if !*first {
                out.push(',');
            }
            *first = false;
            out.push_str(&json_str(key));
            out.push(':');
            out.push_str(&value);
        };
        let mut first = true;
        field(&mut out, "evidence", json_str(self.evidence), &mut first);
        field(&mut out, "model", json_str(self.model), &mut first);
        field(&mut out, "chosen", json_str(self.chosen), &mut first);
        field(&mut out, "reason", json_str(&self.reason), &mut first);
        field(
            &mut out,
            "refusals",
            format!(
                "[{}]",
                self.refusals
                    .iter()
                    .map(|r| json_str(r))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            &mut first,
        );
        field(
            &mut out,
            "geometry_capped",
            format!(
                "[{}]",
                self.geometry_capped
                    .iter()
                    .map(|d| json_str(d))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            &mut first,
        );
        field(
            &mut out,
            "policy",
            format!(
                "{{\"safety_reserve_bytes\":{},\"cuda_overhead_bytes\":{}}}",
                self.policy_safety_reserve_bytes, self.policy_cuda_overhead_bytes
            ),
            &mut first,
        );
        let cards = self
            .cards
            .iter()
            .map(|c| {
                let mut s = String::from("{");
                let mut f = true;
                field(&mut s, "device", c.device.to_string(), &mut f);
                field(&mut s, "name", json_str(&c.name), &mut f);
                field(&mut s, "free_bytes", c.free_bytes.to_string(), &mut f);
                field(
                    &mut s,
                    "sliced_weights_bytes",
                    c.sliced_weights_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "replicated_weights_bytes",
                    c.replicated_weights_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "embedding_bytes",
                    c.embedding_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "kv_cache_bytes",
                    c.kv_cache_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "delta_state_bytes",
                    c.delta_state_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "cuda_overhead_bytes",
                    c.cuda_overhead_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "safety_reserve_bytes",
                    c.safety_reserve_bytes.to_string(),
                    &mut f,
                );
                field(&mut s, "planned_bytes", c.planned_bytes.to_string(), &mut f);
                field(
                    &mut s,
                    "memory_bandwidth_bytes",
                    c.memory_bandwidth_bytes.to_string(),
                    &mut f,
                );
                field(
                    &mut s,
                    "share",
                    c.share.map(json_f64).unwrap_or_else(|| "null".to_owned()),
                    &mut f,
                );
                field(&mut s, "clamped", c.clamped.to_string(), &mut f);
                field(
                    &mut s,
                    "peer_access",
                    format!(
                        "[{}]",
                        c.peer_access
                            .iter()
                            .map(|b| b.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    ),
                    &mut f,
                );
                s.push('}');
                s
            })
            .collect::<Vec<_>>()
            .join(",");
        field(&mut out, "cards", format!("[{cards}]"), &mut first);
        out.push('}');
        out
    }
}

fn json_str(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.4}")
    } else {
        "null".to_owned()
    }
}

/// Whole query groups and their K/V heads, independent of the execution kernel.
#[derive(Clone, Copy)]
pub(crate) struct AttentionGeometry {
    heads_q: usize,
    group: usize,
    head_dim: usize,
}

impl AttentionGeometry {
    pub(crate) fn new(heads_q: usize, heads_kv: usize, head_dim: usize) -> Result<Self, String> {
        if heads_q == 0 || heads_kv == 0 || head_dim == 0 || !heads_q.is_multiple_of(heads_kv) {
            return Err(format!(
                "invalid attention geometry: {heads_q} Q, {heads_kv} KV, D{head_dim}"
            ));
        }
        // The full query projection bounds every query and K/V range below.
        heads_q
            .checked_mul(head_dim)
            .ok_or("attention width overflow")?;
        Ok(Self {
            heads_q,
            group: heads_q / heads_kv,
            head_dim,
        })
    }

    /// Ungated Q and K/V projection rows for the same contiguous query heads.
    pub(crate) fn projection_ranges(
        self,
        q: Range<usize>,
    ) -> Result<(Range<usize>, Range<usize>), String> {
        if q.is_empty()
            || q.end > self.heads_q
            || !q.start.is_multiple_of(self.group)
            || !q.end.is_multiple_of(self.group)
        {
            return Err(format!(
                "invalid query run {q:?} for {} heads in groups of {}",
                self.heads_q, self.group
            ));
        }
        let kv = |head| head / self.group * self.head_dim;
        Ok((
            q.start * self.head_dim..q.end * self.head_dim,
            kv(q.start)..kv(q.end),
        ))
    }
}

/// Six dealt axis range lists: `[value_heads, query_heads, kv_rows, inter, shared_inter, vocab]`.
pub(crate) type TpRuns = [Vec<Range<usize>>; 6];

/// One sliceable model axis and its minimum legal sharding grain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DealDim {
    pub(crate) total: usize,
    pub(crate) block: usize,
    pub(crate) what: &'static str,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub(crate) struct TpDims {
    axes: [DealDim; 6],
    attention: AttentionGeometry,
}

fn lcm(a: usize, b: usize) -> Result<usize, String> {
    if a == 0 || b == 0 {
        return Err("zero sharding grain".into());
    }
    (a / gcd(a, b))
        .checked_mul(b)
        .ok_or_else(|| "sharding grain overflow".into())
}

/// Legal sharding grains across the six dealt hybrid-MoE axes given quantization K-block `k_align`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tp_dims(
    delta_value_heads: usize,
    delta_value_dim: usize,
    delta_key_heads: usize,
    attn_heads_q: usize,
    attn_heads_kv: usize,
    attn_head_dim: usize,
    moe_inter: usize,
    moe_shared_inter: usize,
    vocab: usize,
    k_align: usize,
) -> Result<TpDims, String> {
    let attention = AttentionGeometry::new(attn_heads_q, attn_heads_kv, attn_head_dim)?;
    let align = k_align.max(1);
    let head_grain = |width| align / gcd(align, width);
    let col_grain = lcm(VALUE_BLOCK, align)?;
    let q_block = lcm(head_grain(attn_head_dim), attention.group)?;
    let native = lcm(head_grain(delta_value_dim), NATIVE_ROWS_MULTIPLE)?;
    let v_head_block = lcm(native, delta_key_heads)?;
    let axes = [
        DealDim {
            total: delta_value_heads,
            block: v_head_block,
            what: "DeltaNet value heads",
        },
        DealDim {
            total: attn_heads_q,
            block: q_block,
            what: "attention query heads",
        },
        DealDim {
            total: attn_heads_kv * attn_head_dim,
            block: VALUE_BLOCK,
            what: "K/V rows (following their query groups)",
        },
        DealDim {
            total: moe_inter,
            block: col_grain,
            what: "expert intermediate",
        },
        DealDim {
            total: moe_shared_inter,
            block: col_grain,
            what: "shared intermediate",
        },
        DealDim {
            total: vocab,
            block: NATIVE_ROWS_MULTIPLE,
            what: "vocabulary",
        },
    ];
    Ok(TpDims { axes, attention })
}

fn runs_from_counts(
    counts: &[Vec<usize>; 6],
    attention: AttentionGeometry,
) -> Result<TpRuns, String> {
    let mut starts = [0usize; 6];
    let mut runs: TpRuns = Default::default();
    for (di, per_card) in counts.iter().enumerate() {
        for count in per_card.iter() {
            let end = starts[di] + count;
            runs[di].push(starts[di]..end);
            starts[di] = end;
        }
    }
    // Re-derive K/V from the current deal on every iteration, including budget repair.
    runs[2] = runs[1]
        .iter()
        .map(|q| attention.projection_ranges(q.clone()).map(|(_, kv)| kv))
        .collect::<Result<_, _>>()?;
    Ok(runs)
}

/// Largest-remainder deal of `blocks` over `shares`, with every card keeping at least one block.
pub(crate) fn deal_blocks(blocks: usize, shares: &[f64]) -> Option<Vec<usize>> {
    if blocks < shares.len() {
        return None;
    }
    let exact: Vec<f64> = shares.iter().map(|s| s * blocks as f64).collect();
    let mut counts: Vec<usize> = exact.iter().map(|x| x.floor() as usize).collect();
    let mut left = blocks - counts.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by(|&a, &b| {
        exact[b]
            .fract()
            .partial_cmp(&exact[a].fract())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut ring = 0;
    while left > 0 {
        counts[order[ring % order.len()]] += 1;
        left -= 1;
        ring += 1;
    }
    if counts.contains(&0) {
        counts = counts.into_iter().map(|c| c.max(1)).collect();
        let spent: usize = counts.iter().sum();
        if spent > blocks {
            return None;
        }
    }
    Some(counts)
}

/// Bandwidth-proportional shares clamped by per-card capacity `caps` over total `mass`.
pub(crate) fn waterfill(caps: &[u64], mass: u64, bw: &[u64]) -> Option<(Vec<f64>, Vec<bool>)> {
    let n = caps.len();
    let mut clamped = vec![false; n];
    let mut shares: Vec<f64> = {
        let total: u64 = bw.iter().sum();
        if total == 0 {
            return None;
        }
        bw.iter().map(|b| *b as f64 / total as f64).collect()
    };
    for _ in 0..n {
        let mut changed = false;
        for i in 0..n {
            if clamped[i] || shares[i] <= 0.0 {
                continue;
            }
            let budget = caps[i] as f64 / mass as f64;
            if shares[i] > budget {
                shares[i] = budget;
                clamped[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let free_bw: f64 = bw
            .iter()
            .zip(clamped.iter())
            .filter(|(_, c)| !**c)
            .map(|(b, _)| *b as f64)
            .sum();
        if free_bw <= 0.0 {
            break;
        }
        let held: f64 = shares
            .iter()
            .zip(clamped.iter())
            .filter(|(_, c)| **c)
            .map(|(s, _)| *s)
            .sum();
        let free: f64 = shares
            .iter()
            .zip(clamped.iter())
            .filter(|(_, c)| !**c)
            .map(|(s, _)| *s)
            .sum();
        if free <= 0.0 {
            break;
        }
        let scale = (1.0 - held) / free;
        for i in 0..n {
            if !clamped[i] {
                shares[i] *= scale;
            }
        }
    }
    let sum: f64 = shares.iter().sum();
    if sum > 1.0 + 1e-9 {
        return None;
    }
    Some((shares, clamped))
}

/// Decode makespan estimate: `max_i(sliced_i / bw_i)`.
pub(crate) fn makespan(sliced: &[u64], bw: &[u64]) -> f64 {
    sliced
        .iter()
        .zip(bw)
        .map(|(s, b)| {
            if *b == 0 {
                f64::INFINITY
            } else {
                *s as f64 / *b as f64
            }
        })
        .fold(0.0, f64::max)
}

const EVIDENCE_DEVICE_PROPERTIES: &str = "device-properties";
const MODEL_TEXT: &str = "decode makespan = max_i(sliced_bytes_i / memory_bandwidth_i); \
                          device properties only, no measured benchmark";

struct Candidate {
    name: &'static str,
    shares: Vec<f64>,
    clamped: Vec<bool>,
}

/// Family-supplied exact byte accounting and shard-table validator for [`plan_tp_placement`].
pub(crate) trait TpPlacementBackend<T> {
    fn has_layers(&self) -> bool;
    fn dims(&self) -> Result<TpDims, String>;
    fn delta_bytes(&self) -> Result<u64, EngError>;
    fn minimum_kv_bytes(&self) -> Result<u64, EngError>;
    fn dim_masses(&self) -> Result<[u64; 6], EngError>;
    fn even_table(&self, n_cards: usize) -> Result<T, EngError>;
    fn table_from_runs(&self, runs: &TpRuns) -> Result<T, String>;
    fn card_weight_bytes(&self, table: &T, card: usize) -> Result<(u64, u64, u64), EngError>;
    fn kv_bytes(&self, table: &T, card: usize) -> Result<u64, EngError>;
}

fn realize<T>(
    backend: &impl TpPlacementBackend<T>,
    cand: &Candidate,
    caps: &[u64],
    dim_masses: &[u64; 6],
) -> Result<(T, TpRuns, Vec<u64>), String> {
    let TpDims {
        axes: dims,
        attention,
    } = backend.dims()?;
    let mut counts: [Vec<usize>; 6] = Default::default();
    for (di, dim) in dims.iter().enumerate() {
        if di == 2 {
            continue;
        }
        let blocks = dim.total / dim.block;
        if !dim.total.is_multiple_of(dim.block) {
            return Err(format!(
                "{} width {} is not a whole number of {}-value blocks",
                dim.what, dim.total, dim.block
            ));
        }
        let per_card = deal_blocks(blocks, &cand.shares).ok_or_else(|| {
            format!(
                "{} has {blocks} blocks for {} cards; a card would hold none",
                dim.what,
                cand.shares.len()
            )
        })?;
        counts[di] = per_card.into_iter().map(|c| c * dim.block).collect();
    }
    for _ in 0..4096 {
        let runs = runs_from_counts(&counts, attention)?;
        let table = backend.table_from_runs(&runs)?;
        let sliced: Vec<u64> = (0..cand.shares.len())
            .map(|card| backend.card_weight_bytes(&table, card).map(|(s, _, _)| s))
            .collect::<Result<_, _>>()
            .map_err(|e| format!("accounting failed: {e:?}"))?;
        let used: Vec<u64> = sliced
            .iter()
            .enumerate()
            .map(|(card, bytes)| {
                let kv = backend.kv_bytes(&table, card)?;
                bytes
                    .checked_add(kv)
                    .ok_or_else(|| refuse("sliced weights and KV overflow".into()))
            })
            .collect::<Result<_, _>>()
            .map_err(|e| format!("accounting failed: {e:?}"))?;
        let over = (0..used.len())
            .filter(|&i| used[i] > caps[i])
            .max_by_key(|&i| used[i] - caps[i]);
        let Some(over) = over else {
            return Ok((table, runs, sliced));
        };
        let slack = |i: usize| caps[i].saturating_sub(used[i]);
        let recipient = (0..sliced.len())
            .filter(|&i| i != over)
            .max_by_key(|&i| slack(i));
        let Some(recipient) = recipient else {
            return Err(format!(
                "card {over} exceeds its budget by {} and no card has slack",
                mib(used[over] - caps[over])
            ));
        };
        let mut moved = false;
        let order = {
            let mut idx: Vec<usize> = (0..6).collect();
            idx.sort_by(|&a, &b| dim_masses[b].cmp(&dim_masses[a]));
            idx
        };
        for &di in &order {
            if di == 2 {
                continue;
            }
            if counts[di][over] > dims[di].block {
                counts[di][over] -= dims[di].block;
                counts[di][recipient] += dims[di].block;
                moved = true;
                break;
            }
        }
        if !moved {
            return Err(format!(
                "card {over} exceeds its budget by {} and every dim is at one grain",
                mib(used[over] - caps[over])
            ));
        }
    }
    Err("repair loop did not settle in 4096 moves".to_owned())
}

/// Plans multi-GPU TP placement across `profiles` under `policy` and `backend`
/// with strict direct peer access enabled by default.
pub(crate) fn plan_tp_placement<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
) -> Result<(TpRuns, T, PlacementReceipt), EngError> {
    plan_tp_placement_with_options(profiles, policy, backend, false)
}

/// Plans multi-GPU TP placement across `profiles`, optionally permitting
/// host-staged exchange fallback when direct peer access is unavailable.
pub(crate) fn plan_tp_placement_with_options<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
    allow_host_staged: bool,
) -> Result<(TpRuns, T, PlacementReceipt), EngError> {
    let n = profiles.len();
    if n == 0 {
        return Err(refuse("no devices given".to_owned()));
    }
    if n > 4 {
        return Err(refuse(format!(
            "{n} devices exceed the four-card exchange maximum"
        )));
    }
    for a in 0..n {
        if profiles[a].can_access.len() != n {
            return Err(refuse(format!(
                "device {} has a peer row of {} entries for {n} devices",
                profiles[a].device,
                profiles[a].can_access.len()
            )));
        }
        if !allow_host_staged {
            for b in 0..n {
                if a != b && !profiles[a].can_access[b] {
                    return Err(refuse(format!(
                        "devices {} and {} have no direct peer access; the qualified exchange needs it",
                        profiles[a].device, profiles[b].device
                    )));
                }
            }
        }
    }
    if !backend.has_layers() {
        return Err(refuse("the inventory holds no layers".to_owned()));
    }
    let delta = backend.delta_bytes()?;
    let minimum_kv = backend.minimum_kv_bytes()?;

    let even_table = backend.even_table(n)?;
    let per_card: Vec<(u64, u64, u64)> = (0..n)
        .map(|card| backend.card_weight_bytes(&even_table, card))
        .collect::<Result<_, EngError>>()?;
    let caps: Vec<u64> = (0..n)
        .map(|i| {
            let (_, replicated, embed) = per_card[i];
            profiles[i]
                .free_bytes
                .saturating_sub(replicated)
                .saturating_sub(if i == 0 { embed } else { 0 })
                .saturating_sub(delta)
                .saturating_sub(policy.cuda_overhead_bytes)
                .saturating_sub(policy.safety_reserve_bytes)
        })
        .collect();
    for i in 0..n {
        if caps[i] < minimum_kv {
            return Err(refuse(format!(
                "device {} ({}) has no room for sliced weights: free {} against replicated {} + minimum KV {} + delta {} + overhead {} + reserve {}{}",
                profiles[i].device,
                profiles[i].name,
                mib(profiles[i].free_bytes),
                mib(per_card[i].1),
                mib(minimum_kv),
                mib(delta),
                mib(policy.cuda_overhead_bytes),
                mib(policy.safety_reserve_bytes),
                if i == 0 {
                    " + embedding".to_owned()
                } else {
                    String::new()
                },
            )));
        }
    }

    let mass: u64 = per_card.iter().map(|(s, _, _)| *s).sum();
    let available: u128 = caps.iter().map(|&bytes| u128::from(bytes)).sum();
    if u128::from(mass) + n as u128 * u128::from(minimum_kv) > available {
        return Err(refuse("no feasible placement: sliced weights and the minimum KV caches exceed the combined device budgets".into()));
    }
    let dim_masses = backend.dim_masses()?;
    let weight_caps = caps
        .iter()
        .enumerate()
        .map(|(card, cap)| Ok(cap.saturating_sub(backend.kv_bytes(&even_table, card)?)))
        .collect::<Result<Vec<_>, EngError>>()?;
    let bw: Vec<u64> = profiles.iter().map(|p| p.memory_bandwidth_bytes).collect();
    let mut refusals: Vec<String> = Vec::new();
    let mut chosen: Option<(Candidate, T, TpRuns, Vec<u64>, String)> = None;

    if n == 1 {
        let cand = Candidate {
            name: "single-card",
            shares: vec![1.0],
            clamped: vec![false],
        };
        let (table, runs, sliced) = realize(backend, &cand, &caps, &dim_masses).map_err(refuse)?;
        let reason = "single card: whole ranges, no placement decision to make".to_owned();
        return finish(
            profiles, policy, backend, cand, table, runs, sliced, delta, reason, refusals,
        );
    }

    let indistinguishable = bw.iter().all(|b| *b == bw[0]);
    if !indistinguishable {
        if let Some((shares, clamped)) = waterfill(&weight_caps, mass, &bw) {
            let cand = Candidate {
                name: "bandwidth-waterfill",
                shares,
                clamped,
            };
            match realize(backend, &cand, &caps, &dim_masses) {
                Ok((table, runs, sliced)) => {
                    let even = Candidate {
                        name: "conservative-even",
                        shares: vec![1.0 / n as f64; n],
                        clamped: vec![false; n],
                    };
                    let even_ok = realize(backend, &even, &caps, &dim_masses).ok();
                    let a = makespan(&sliced, &bw);
                    let b = even_ok
                        .as_ref()
                        .map(|(_, _, s)| makespan(s, &bw))
                        .unwrap_or(f64::INFINITY);
                    if a < b * (1.0 - 1e-9) {
                        let reason = format!(
                            "bandwidth-waterfill wins the makespan model ({:.3} vs {:.3} relative); \
                             shares follow memory bandwidth, clamped by per-card budgets",
                            1.0,
                            b / a
                        );
                        chosen = Some((cand, table, runs, sliced, reason));
                    } else if let Some((t2, r2, s2)) = even_ok {
                        let reason = format!(
                            "conservative even deal chosen: the makespan model did not separate the \
                             candidates ({:.3} vs {:.3} relative); ties go to the conservative plan",
                            1.0,
                            b / a
                        );
                        refusals.push(format!(
                            "bandwidth-waterfill feasible but not separated ({} vs {} relative)",
                            json_f64(1.0),
                            json_f64(b / a)
                        ));
                        chosen = Some((even, t2, r2, s2, reason));
                    } else {
                        refusals.push(
                            "conservative-even deal does not fit; keeping bandwidth-waterfill"
                                .to_owned(),
                        );
                        let reason =
                            "bandwidth-waterfill: the even deal does not fit these capacities"
                                .to_owned();
                        chosen = Some((cand, table, runs, sliced, reason));
                    }
                }
                Err(why) => refusals.push(format!("bandwidth-waterfill refused: {why}")),
            }
        } else {
            refusals.push(
                "bandwidth-waterfill infeasible: the sliceable mass cannot fit the budgets"
                    .to_owned(),
            );
        }
    }

    if chosen.is_none() {
        let cand = Candidate {
            name: "conservative-even",
            shares: vec![1.0 / n as f64; n],
            clamped: vec![false; n],
        };
        match realize(backend, &cand, &caps, &dim_masses) {
            Ok((table, runs, sliced)) => {
                let reason = if indistinguishable {
                    "conservative even deal chosen: the devices report equal memory bandwidth, so \
                     the evidence cannot distinguish a better split"
                        .to_owned()
                } else {
                    "conservative even deal chosen: no faster candidate was feasible".to_owned()
                };
                chosen = Some((cand, table, runs, sliced, reason));
            }
            Err(why) => refusals.push(format!("conservative-even refused: {why}")),
        }
    }

    let Some((cand, table, runs, sliced, reason)) = chosen else {
        return Err(refuse(format!(
            "no feasible placement over {:?}: {}",
            profiles.iter().map(|p| p.name.clone()).collect::<Vec<_>>(),
            refusals.join(" | ")
        )));
    };
    finish(
        profiles, policy, backend, cand, table, runs, sliced, delta, reason, refusals,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
    cand: Candidate,
    table: T,
    runs: TpRuns,
    sliced: Vec<u64>,
    delta: u64,
    reason: String,
    refusals: Vec<String>,
) -> Result<(TpRuns, T, PlacementReceipt), EngError> {
    let total_sliced: u64 = sliced.iter().sum();
    let cards: Vec<CardCommitment> = (0..profiles.len())
        .map(|i| {
            let (s, r, e) = backend.card_weight_bytes(&table, i)?;
            let kv = backend.kv_bytes(&table, i)?;
            let planned = s + r + e + kv + delta + policy.cuda_overhead_bytes;
            let realized = if total_sliced > 0 {
                sliced[i] as f64 / total_sliced as f64
            } else {
                0.0
            };
            let clamped = cand.clamped.get(i).copied().unwrap_or(false)
                || (cand.shares.len() > 1 && realized < cand.shares[i] - 1e-9);
            Ok(CardCommitment {
                device: profiles[i].device,
                name: profiles[i].name.clone(),
                free_bytes: profiles[i].free_bytes,
                sliced_weights_bytes: s,
                replicated_weights_bytes: r,
                embedding_bytes: e,
                kv_cache_bytes: kv,
                delta_state_bytes: delta,
                cuda_overhead_bytes: policy.cuda_overhead_bytes,
                safety_reserve_bytes: policy.safety_reserve_bytes,
                planned_bytes: planned,
                memory_bandwidth_bytes: profiles[i].memory_bandwidth_bytes,
                share: if cand.shares.len() > 1 {
                    Some(realized)
                } else {
                    None
                },
                clamped,
                peer_access: profiles[i].can_access.clone(),
            })
        })
        .collect::<Result<_, EngError>>()?;

    let dims = backend.dims().map_err(refuse)?.axes;
    let run_lens: [Vec<usize>; 6] =
        std::array::from_fn(|di| runs[di].iter().map(|r| r.len()).collect());
    let mut geometry_capped: Vec<String> = Vec::new();
    if cand.shares.len() > 1 {
        for (di, dim) in dims.iter().enumerate() {
            if di == 2 || dim.total == 0 {
                continue;
            }
            let total: usize = run_lens[di].iter().sum();
            if total == 0 {
                continue;
            }
            let capped = (0..cand.shares.len()).any(|i| {
                let realized = run_lens[di][i] as f64 / total as f64;
                (realized - cand.shares[i]).abs() > 0.05
            });
            if capped {
                geometry_capped.push(dim.what.to_owned());
            }
        }
    }
    let reason = if geometry_capped.is_empty() {
        reason
    } else {
        format!(
            "{reason}; geometry-capped: {} (the legal grain cannot express the \
             bandwidth split)",
            geometry_capped.join(", ")
        )
    };
    let receipt = PlacementReceipt {
        evidence: if cand.name == "conservative-even" || cand.name == "single-card" {
            "conservative"
        } else {
            EVIDENCE_DEVICE_PROPERTIES
        },
        model: MODEL_TEXT,
        chosen: cand.name,
        reason,
        refusals,
        geometry_capped,
        policy_safety_reserve_bytes: policy.safety_reserve_bytes,
        policy_cuda_overhead_bytes: policy.cuda_overhead_bytes,
        cards,
    };
    Ok((runs, table, receipt))
}

/// Physical-domain shortfall and host-tier budget assessment for configurations
/// where full-resident weights and KV exceed pure VRAM, coordinated with
/// `TierPlan`, `PeerKvTier`, and `ResourceLedger`/`HostFacts` headroom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HierarchicalPlacementNeed {
    pub(crate) resident_feasible: bool,
    pub(crate) per_card_vram_deficit: Vec<u64>,
    pub(crate) total_vram_deficit_bytes: u64,
    pub(crate) required_host_bytes: u64,
    pub(crate) host_admissible: bool,
    pub(crate) recommended_embed_card: usize,
}

pub(crate) fn assess_hierarchical_headroom<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
    host_payload_spare: u64,
    staging_and_ledger_reserve_bytes: u64,
) -> Result<HierarchicalPlacementNeed, EngError> {
    let n = profiles.len();
    if n == 0 || !backend.has_layers() {
        return Err(refuse(
            "hierarchical headroom requires at least one device and model layers".to_owned(),
        ));
    }
    let delta = backend.delta_bytes()?;
    let minimum_kv = backend.minimum_kv_bytes()?;
    let even_table = backend.even_table(n)?;
    let mut per_card_vram_deficit = Vec::with_capacity(n);
    let mut total_needed = 0u128;
    let mut total_usable = 0u128;
    let mut best_embed_card = 0usize;
    let mut best_headroom = 0u64;
    for (i, profile) in profiles.iter().enumerate() {
        let (sliced, replicated, embed) = backend.card_weight_bytes(&even_table, i)?;
        let kv = backend.kv_bytes(&even_table, i)?.max(minimum_kv);
        let fixed = replicated
            .saturating_add(delta)
            .saturating_add(policy.cuda_overhead_bytes)
            .saturating_add(policy.safety_reserve_bytes);
        let headroom_no_embed = profile.free_bytes.saturating_sub(fixed);
        if headroom_no_embed > best_headroom {
            best_headroom = headroom_no_embed;
            best_embed_card = i;
        }
        let card_need = sliced
            .saturating_add(replicated)
            .saturating_add(if i == 0 { embed } else { 0 })
            .saturating_add(kv)
            .saturating_add(delta)
            .saturating_add(policy.cuda_overhead_bytes)
            .saturating_add(policy.safety_reserve_bytes);
        per_card_vram_deficit.push(card_need.saturating_sub(profile.free_bytes));
        total_needed += u128::from(card_need);
        total_usable += u128::from(profile.free_bytes);
    }
    let total_vram_deficit_bytes =
        u64::try_from(total_needed.saturating_sub(total_usable)).unwrap_or(u64::MAX);
    let resident_feasible =
        total_vram_deficit_bytes == 0 && per_card_vram_deficit.iter().all(|&d| d == 0);
    let required_host_bytes =
        total_vram_deficit_bytes.saturating_add(staging_and_ledger_reserve_bytes);
    let host_admissible = host_payload_spare >= required_host_bytes;
    Ok(HierarchicalPlacementNeed {
        resident_feasible,
        per_card_vram_deficit,
        total_vram_deficit_bytes,
        required_host_bytes,
        host_admissible,
        recommended_embed_card: best_embed_card,
    })
}

/// Logs physical-domain VRAM deficits and host-tier admissibility when full-resident
/// TP placement fails, using authoritative host room (`entry_room_bytes`).
pub(crate) fn report_hierarchical_headroom_on_refusal<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
    staging_and_ledger_reserve_bytes: u64,
) {
    if let Some(host_spare) = crate::family::mem::entry_room_bytes("multi-gpu headroom")
        && let Ok(need) = assess_hierarchical_headroom(
            profiles,
            policy,
            backend,
            host_spare,
            staging_and_ledger_reserve_bytes,
        )
    {
        eprintln!(
            "tp placement: resident placement refused (vram_deficit={} bytes, per_card={:?}, host_admissible={}, recommended_embed_card={})",
            need.total_vram_deficit_bytes,
            need.per_card_vram_deficit,
            need.host_admissible,
            need.recommended_embed_card
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_ranges_keep_whole_query_groups() {
        for (q, kv, d, group) in [(16, 4, 256, 4), (16, 2, 256, 8), (32, 2, 128, 16)] {
            let attention = AttentionGeometry::new(q, kv, d).unwrap();
            let rows = |range| attention.projection_ranges(range);
            assert_eq!(rows(0..q).unwrap(), (0..q * d, 0..kv * d));
            assert_eq!(rows(group..q).unwrap(), (group * d..q * d, d..kv * d));
            assert!(rows(group..group).is_err());
            assert!(rows(1..group).is_err());
            assert!(rows(0..group - 1).is_err());
            assert!(rows(q..q + group).is_err());
        }
        for (q, kv, d) in [
            (0, 1, 128),
            (4, 0, 128),
            (4, 1, 0),
            (5, 2, 128),
            (usize::MAX, 1, 2),
        ] {
            assert!(AttentionGeometry::new(q, kv, d).is_err());
        }
    }

    #[test]
    fn ddr_peak_bandwidth_and_zero_bus_facts_behave_as_documented() {
        assert_eq!(ddr_bandwidth_bytes(384, 9_500_000_000), 912_000_000_000);
        assert_eq!(ddr_bandwidth_bytes(0, 9_500_000_000), 0);
    }

    #[test]
    fn waterfill_and_deal_blocks_preserve_shares_and_clamp_small_cards() {
        let (shares, clamped) = waterfill(&[300, 900], 1_000, &[800, 400]).unwrap();
        assert_eq!(clamped, vec![true, false]);
        assert!((shares[0] - 0.3).abs() < 1e-9);
        assert!((shares[1] - 0.7).abs() < 1e-9);

        let dealt = deal_blocks(10, &shares).unwrap();
        assert_eq!(dealt, vec![3, 7]);
        assert_eq!(deal_blocks(1, &[0.5, 0.5]), None);
    }

    #[test]
    fn makespan_and_receipt_json_format_cleanly() {
        assert!((makespan(&[400, 200], &[800, 200]) - 1.0).abs() < 1e-9);
        assert_eq!(makespan(&[100], &[0]), f64::INFINITY);
        let receipt = PlacementReceipt {
            evidence: "conservative",
            model: MODEL_TEXT,
            chosen: "single-card",
            reason: "ok".into(),
            refusals: vec![],
            geometry_capped: vec![],
            policy_safety_reserve_bytes: 512 * MIB,
            policy_cuda_overhead_bytes: 256 * MIB,
            cards: vec![],
        };
        let json = receipt.to_json();
        assert!(json.contains("\"chosen\":\"single-card\""), "{json}");
    }

    struct StubBackend {
        sliced_per_card: u64,
        replicated: u64,
        embed: u64,
        kv_per_card: u64,
        delta: u64,
    }

    impl TpPlacementBackend<Vec<usize>> for StubBackend {
        fn has_layers(&self) -> bool {
            true
        }
        fn delta_bytes(&self) -> Result<u64, EngError> {
            Ok(self.delta)
        }
        fn minimum_kv_bytes(&self) -> Result<u64, EngError> {
            Ok(self.kv_per_card / 2)
        }
        fn dims(&self) -> Result<TpDims, String> {
            tp_dims(32, 128, 16, 16, 4, 256, 512, 512, 1024, 32)
        }
        fn dim_masses(&self) -> Result<[u64; 6], EngError> {
            let each = (self.sliced_per_card * 2) / 6;
            Ok([each; 6])
        }
        fn even_table(&self, n_cards: usize) -> Result<Vec<usize>, EngError> {
            assert_eq!(n_cards, 2);
            Ok(vec![2, 2])
        }
        fn table_from_runs(&self, runs: &TpRuns) -> Result<Vec<usize>, String> {
            Ok(runs[2].iter().map(|kv| kv.len() / 256).collect())
        }
        fn card_weight_bytes(
            &self,
            _: &Vec<usize>,
            card: usize,
        ) -> Result<(u64, u64, u64), EngError> {
            Ok((
                self.sliced_per_card,
                self.replicated,
                if card == 0 { self.embed } else { 0 },
            ))
        }
        fn kv_bytes(&self, heads: &Vec<usize>, card: usize) -> Result<u64, EngError> {
            Ok(self.kv_per_card / 2 * heads[card] as u64)
        }
    }

    #[test]
    fn attention_grain_respects_groups_and_column_alignment() {
        for (q, kv, d, block) in [
            (16, 4, 256, 4),
            (16, 2, 256, 8),
            (32, 2, 128, 16),
            (24, 8, 128, 6),
        ] {
            let dims = tp_dims(32, 128, 16, q, kv, d, 512, 512, 1024, 256).unwrap();
            assert_eq!(dims.axes[1].block, block);
        }
        assert!(lcm(usize::MAX, 2).is_err());
        assert!(lcm(0, 1).is_err());
    }

    #[test]
    fn budget_repair_moves_kv_with_the_query_group() {
        let backend = StubBackend {
            sliced_per_card: 0,
            replicated: 0,
            embed: 0,
            kv_per_card: 2,
            delta: 0,
        };
        let cand = Candidate {
            name: "even",
            shares: vec![0.5, 0.5],
            clamped: vec![false; 2],
        };
        let (heads, runs, _) = realize(&backend, &cand, &[1, 3], &[0, 1, 0, 0, 0, 0]).unwrap();
        assert_eq!(heads, [1, 3]);
        assert_eq!(runs[1], [0..4, 4..16]);
        assert_eq!(runs[2], [0..256, 256..1024]);
    }

    fn prof(device: usize, free_gib: u64, bw_gbps: u64, can_access: Vec<bool>) -> DeviceProfile {
        DeviceProfile {
            device,
            name: format!("gpu-{device}"),
            total_bytes: free_gib << 30,
            free_bytes: free_gib << 30,
            multiprocessors: 28,
            memory_bandwidth_bytes: bw_gbps * 1_000_000_000,
            can_access,
        }
    }

    #[test]
    fn host_staged_option_permits_blocked_peers_while_default_refuses() {
        let profiles = [
            prof(0, 16, 760, vec![true, false]),
            prof(1, 16, 360, vec![true, true]),
        ];
        let backend = StubBackend {
            sliced_per_card: 4 << 30,
            replicated: 1 << 30,
            embed: 512 << 20,
            kv_per_card: 512 << 20,
            delta: 128 << 20,
        };
        assert!(plan_tp_placement(&profiles, &PlacementPolicy::default(), &backend).is_err());
        let (_runs, _, receipt) =
            plan_tp_placement_with_options(&profiles, &PlacementPolicy::default(), &backend, true)
                .expect("host-staged opt-in allows blocked P2P");
        assert_eq!(receipt.cards.len(), 2);
    }

    #[test]
    fn hierarchical_headroom_quantifies_256k_overflow_and_host_admission() {
        let profiles = [
            prof(0, 10, 760, vec![true, true]),
            prof(1, 12, 360, vec![true, true]),
        ];
        let backend = StubBackend {
            sliced_per_card: 9 << 30,
            replicated: 1 << 30,
            embed: 600 << 20,
            kv_per_card: 1360 << 20,
            delta: 64 << 20,
        };
        let policy = PlacementPolicy::default();
        let tight = assess_hierarchical_headroom(&profiles, &policy, &backend, 1 << 30, 512 << 20)
            .expect("tight host");
        assert!(!tight.resident_feasible);
        assert!(tight.total_vram_deficit_bytes > 0);
        assert_eq!(tight.recommended_embed_card, 1);
        assert!(!tight.host_admissible);

        let roomy = assess_hierarchical_headroom(&profiles, &policy, &backend, 16 << 30, 512 << 20)
            .expect("roomy host");
        assert!(!roomy.resident_feasible);
        assert!(roomy.host_admissible);
        assert_eq!(
            roomy.required_host_bytes,
            roomy.total_vram_deficit_bytes + (512 << 20)
        );
    }
}
