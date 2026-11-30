//! Model-agnostic multi-GPU tensor-parallel placement planner, frozen at model load.
//!
//! Computes bandwidth-waterfilled or conservative-even shares across up to four peer-connected
//! cards, rounds across legal quantization and head-group grains, repairs per-card VRAM overruns,
//! and emits a structured [`PlacementReceipt`]. Family adapters supply exact per-card weight and
//! KV byte accounting via [`TpPlacementBackend`].

use std::ops::Range;

use crate::EngError;

const MIB: u64 = 1024 * 1024;
pub(crate) const ATTN_Q_PER_KV_HEAD: usize = 8;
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
) -> [DealDim; 6] {
    let head_grain = |width: usize| {
        if k_align <= 1 {
            1
        } else {
            (k_align / gcd(k_align, width)).max(1)
        }
    };
    let col_grain = if k_align <= 1 {
        VALUE_BLOCK
    } else {
        VALUE_BLOCK / gcd(VALUE_BLOCK, k_align) * k_align
    };
    let q_grain = head_grain(attn_head_dim);
    let q_block = q_grain * ATTN_Q_PER_KV_HEAD / gcd(q_grain, ATTN_Q_PER_KV_HEAD);
    let native_grain =
        |grain: usize| grain * NATIVE_ROWS_MULTIPLE / gcd(grain, NATIVE_ROWS_MULTIPLE);
    let v_head_block = {
        let g = native_grain(head_grain(delta_value_dim));
        g * delta_key_heads / gcd(g, delta_key_heads)
    };
    [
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
    ]
}

fn runs_from_counts(counts: [&[usize]; 6]) -> TpRuns {
    let mut starts = [0usize; 6];
    let mut runs: TpRuns = Default::default();
    for (di, per_card) in counts.iter().enumerate() {
        for count in per_card.iter() {
            let end = starts[di] + count;
            runs[di].push(starts[di]..end);
            starts[di] = end;
        }
    }
    runs
}

fn kv_counts_from_q(q: &[usize], head_dim: usize) -> Vec<usize> {
    q.iter()
        .map(|heads| heads / ATTN_Q_PER_KV_HEAD * head_dim)
        .collect()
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
    fn dims(&self) -> [DealDim; 6];
    fn head_dim(&self) -> usize;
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
    let dims = backend.dims();
    let head_dim = backend.head_dim();
    let mut counts: Vec<Vec<usize>> = Vec::with_capacity(dims.len());
    for (di, dim) in dims.iter().enumerate() {
        if di == 2 {
            counts.push(kv_counts_from_q(&counts[1], head_dim));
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
        counts.push(per_card.into_iter().map(|c| c * dim.block).collect());
    }
    for _ in 0..4096 {
        let refs: [&[usize]; 6] = [
            &counts[0], &counts[1], &counts[2], &counts[3], &counts[4], &counts[5],
        ];
        let runs = runs_from_counts(refs);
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
                if di == 1 {
                    counts[2] = kv_counts_from_q(&counts[1], head_dim);
                }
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

/// Plans multi-GPU TP placement across `profiles` under `policy` and `backend`.
pub(crate) fn plan_tp_placement<T>(
    profiles: &[DeviceProfile],
    policy: &PlacementPolicy,
    backend: &impl TpPlacementBackend<T>,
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
        for b in 0..n {
            if a != b && !profiles[a].can_access[b] {
                return Err(refuse(format!(
                    "devices {} and {} have no direct peer access; the qualified exchange needs it",
                    profiles[a].device, profiles[b].device
                )));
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

    let dims = backend.dims();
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
