//! Qwen3.6 shard-table and GGUF weight-inventory adapter over [`crate::family::mem::tp_placement`].

use super::card_load::ModelWeights;
use super::dims::{KvMode, StepDims};
use crate::EngError;
use crate::family::decode_step::shard::{
    ATTN_Q_PER_KV_HEAD as SHARD_Q_GROUP, ShardLoad, ShardRuns, ShardTable,
    VALUE_BLOCK as SHARD_VALUE_BLOCK, shard_loads,
};
use crate::family::decode_step::state_layout::{DeltaPool, KvPool};
use crate::family::gguf_model::Role;
use crate::family::mem::tp_placement::{ATTN_Q_PER_KV_HEAD, VALUE_BLOCK};
pub(crate) use crate::family::mem::tp_placement::{
    DealDim, DeviceProfile, PlacementPolicy, PlacementReceipt, TpPlacementBackend, TpRuns,
    plan_tp_placement_with_options, profiles_from_facts, report_hierarchical_headroom_on_refusal,
    tp_dims,
};

const _: () = assert!(VALUE_BLOCK == SHARD_VALUE_BLOCK);
const _: () = assert!(ATTN_Q_PER_KV_HEAD == SHARD_Q_GROUP);

/// Model geometry, per-tensor checkpoint sizes, and observed device profiles at load.
pub(crate) struct PlacementRequest<'a> {
    pub(crate) dims: &'a StepDims,
    pub(super) weights: &'a ModelWeights<'a>,
    pub(crate) kv_mode: KvMode,
    pub(crate) kv_capacity_rows: usize,
    pub(crate) delta_slots: usize,
    pub(crate) profiles: &'a [DeviceProfile],
    pub(crate) policy: &'a PlacementPolicy,
}

/// Chosen runs, validated shard table, and placement receipt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlacementPlan {
    pub(crate) runs: ShardRuns,
    pub(crate) table: ShardTable,
    pub(crate) receipt: PlacementReceipt,
}

fn to_shard_runs(runs: TpRuns) -> ShardRuns {
    let [
        value_heads,
        query_heads,
        kv_rows,
        inter,
        shared_inter,
        vocab,
    ] = runs;
    ShardRuns {
        value_heads,
        query_heads,
        kv_rows,
        inter,
        shared_inter,
        vocab,
    }
}

fn card_weight_bytes(
    table: &ShardTable,
    weights: &ModelWeights,
    card: usize,
) -> Result<(u64, u64, u64), EngError> {
    let mut sliced = 0u64;
    let mut replicated = 0u64;
    let mut embedding = 0u64;
    for (name, load) in shard_loads(table, weights.inventory, card)? {
        let weight = weights.get(&name)?;
        let bytes = weight.bytes;
        match load {
            ShardLoad::Whole => replicated += bytes,
            ShardLoad::CardZeroOnly => embedding += u64::from(card == 0) * bytes,
            ShardLoad::Sliced(spec) => {
                let cols = (spec.cols.end - spec.cols.start) as u128;
                let rows = spec
                    .rows
                    .iter()
                    .map(|r| (r.end - r.start) as u128)
                    .sum::<u128>();
                let full = u128::from(weight.cols) * u128::from(weight.rows);
                sliced += (bytes as u128 * cols * rows / full) as u64;
            }
        }
    }
    Ok((sliced, replicated, embedding))
}

impl PlacementRequest<'_> {
    pub(super) fn kv_bytes(&self, table: &ShardTable, card: usize) -> Result<u64, EngError> {
        let heads = table.kv_rows(card)?.len() / self.dims.shape.attn.head_dim;
        let pool = KvPool::new_with_heads(self.dims, self.kv_mode, self.kv_capacity_rows, heads)?;
        Ok(pool.total as u64)
    }
}

impl TpPlacementBackend<ShardTable> for PlacementRequest<'_> {
    fn has_layers(&self) -> bool {
        !self.dims.shape.kinds.is_empty()
    }

    fn dims(&self) -> [DealDim; 6] {
        let s = &self.dims.shape;
        tp_dims(
            s.delta.value_heads,
            s.delta.value_dim,
            s.delta.key_heads,
            s.attn.heads_q,
            s.attn.heads_kv,
            s.attn.head_dim,
            s.moe.inter,
            s.moe.shared_inter,
            s.vocab,
            self.weights.column_block,
        )
    }

    fn head_dim(&self) -> usize {
        self.dims.shape.attn.head_dim
    }

    fn delta_bytes(&self) -> Result<u64, EngError> {
        Ok(DeltaPool::new(self.dims, self.delta_slots)?.total as u64)
    }

    fn minimum_kv_bytes(&self) -> Result<u64, EngError> {
        Ok(KvPool::new_with_heads(self.dims, self.kv_mode, self.kv_capacity_rows, 1)?.total as u64)
    }

    fn dim_masses(&self) -> Result<[u64; 6], EngError> {
        let mut masses = [0u64; 6];
        for tensor in self.weights.inventory.tensors() {
            let bytes = self.weights.get(&tensor.name)?.bytes;
            let di = match tensor.role {
                Role::Output => 5,
                Role::AttnQ | Role::AttnOutput => 1,
                Role::AttnK | Role::AttnV => 2,
                Role::FfnGateExps | Role::FfnUpExps | Role::FfnDownExps => 3,
                Role::FfnGateShexp | Role::FfnUpShexp | Role::FfnDownShexp => 4,
                _ => 0,
            };
            masses[di] += bytes;
        }
        Ok(masses)
    }

    fn even_table(&self, n_cards: usize) -> Result<ShardTable, EngError> {
        ShardTable::new(&self.dims.shape, n_cards, self.weights.column_block)
    }

    fn table_from_runs(&self, runs: &TpRuns) -> Result<ShardTable, String> {
        let shard_runs = to_shard_runs(runs.clone());
        ShardTable::from_runs(&self.dims.shape, self.weights.column_block, &shard_runs)
            .map_err(|e| format!("runs rejected: {e:?}"))
    }

    fn card_weight_bytes(
        &self,
        table: &ShardTable,
        card: usize,
    ) -> Result<(u64, u64, u64), EngError> {
        card_weight_bytes(table, self.weights, card)
    }

    fn kv_bytes(&self, table: &ShardTable, card: usize) -> Result<u64, EngError> {
        PlacementRequest::kv_bytes(self, table, card)
    }
}

/// Chooses the multi-GPU placement for `req`.
pub(crate) fn plan_placement(req: &PlacementRequest) -> Result<PlacementPlan, EngError> {
    let topology = crate::kernels::cuda::peer::PeerTopologyPolicy::from_env();
    let (runs, table, receipt) = plan_tp_placement_with_options(
        req.profiles,
        req.policy,
        req,
        topology.allow_host_staged_fallback,
    )?;
    Ok(PlacementPlan {
        runs: to_shard_runs(runs),
        table,
        receipt,
    })
}

#[cfg(test)]
mod facts_tests {
    use super::*;
    use crate::kernels::cuda::peer::DeviceFacts;

    fn facts(device: usize) -> DeviceFacts {
        DeviceFacts {
            device,
            cc_major: 8,
            cc_minor: 6,
            can_access: vec![true, true],
            name: format!("probe {device}"),
            total_bytes: 24 * 1024 * 1024 * 1024,
            free_bytes: 20 * 1024 * 1024 * 1024,
            multiprocessors: 82,
            bus_width_bits: 384,
            memory_clock_hz: 9_500_000_000,
        }
    }

    #[test]
    fn a_profile_carries_the_probe_facts_and_derives_the_ddr_peak_bandwidth() {
        let profile = DeviceProfile::from_facts(&facts(0));
        assert_eq!(profile.name, "probe 0");
        assert_eq!(profile.free_bytes, 20 * 1024 * 1024 * 1024);
        assert_eq!(profile.memory_bandwidth_bytes, 912_000_000_000);
        assert_eq!(profile.can_access, vec![true, true]);
    }

    #[test]
    fn a_device_without_bus_facts_yields_zero_bandwidth_not_a_refusal() {
        let mut bare = facts(1);
        bare.bus_width_bits = 0;
        assert_eq!(DeviceProfile::from_facts(&bare).memory_bandwidth_bytes, 0);
    }

    #[test]
    fn profiles_keep_the_probe_order() {
        let profiles = profiles_from_facts(&[facts(0), facts(1)]);
        assert_eq!(
            profiles.iter().map(|p| p.device).collect::<Vec<_>>(),
            vec![0, 1]
        );
    }
}
