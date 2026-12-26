//! Standalone parity for sharded attention with replicated DeltaNet and resident FFNs.
//! No managed grants, graph replay, expert sharding, pooled or dormant sessions.
use super::*;
use crate::family::mem::HostLedger;
use crate::family::mem::tp_placement::AttentionGeometry;
use crate::family::project::cuda::{
    BorrowedLoader, CardUploadPlan, LoadOptions, SliceSpec, WeightLayout, served_admission,
};
use crate::family::step::recipe::{Scoring, Site, Walk, dense_tensors, tensors};
use crate::family::step::{spec_host::read_f32_rows, walk};
use crate::kernels::cuda::peer;
use crate::kernels::cuda::peer_ring::{PeerRing, PeerTransportGroup, RingMode};
use crate::weights::{GgufWeights, query_gate::GateFuse};

impl StepSpec {
    /// Split gated rotary attention by whole KV groups. Weights belong to physical
    /// blocks, not visits. Keep the recipe's per-visit cache slots.
    pub(crate) fn paired_upload(
        &self,
        rank: usize,
    ) -> Result<(CardUploadPlan, Vec<GateFuse>), EngError> {
        let s = &self.shape;
        if rank >= 2
            || !s.heads_kv.is_multiple_of(2)
            || !self.has_gate
            || !self.attn_slot_dims.is_empty()
            || !supported_forwards(&self.layers, self.experts)
        {
            return Err(EngError::BadRequest(
                "paired upload requires two equal gated attention shards and replicated FFNs"
                    .into(),
            ));
        }
        let width = s.heads_q / 2;
        let (q, kv) = AttentionGeometry::new(s.heads_q, s.heads_kv, s.head_dim)
            .and_then(|a| a.projection_ranges(rank * width..(rank + 1) * width))
            .map_err(EngError::BadRequest)?;
        let q = q.start as u64..q.end as u64;
        let kv = kv.start as u64..kv.end as u64;
        let hidden = 0..s.hidden as u64;
        let mut plan = CardUploadPlan {
            names: tensors(&self.layers),
            ..Default::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut fuses = Vec::new();
        for scoring in self.layers.iter().filter_map(|l| l.mixer.scoring()) {
            let Scoring::Rotary {
                stem,
                gate,
                sinks: None,
                ..
            } = scoring
            else {
                return Err(EngError::BadRequest(
                    "unsupported paired attention scoring".into(),
                ));
            };
            if let Some(previous) = seen.insert(stem, gate) {
                if previous != gate {
                    return Err(EngError::BadRequest(
                        "inconsistent repeated attention gate".into(),
                    ));
                }
                continue;
            }
            let mut cut = |name, cols, rows| {
                plan.slices.push((
                    name,
                    SliceSpec {
                        cols,
                        rows: std::iter::once(rows).collect(),
                    },
                ));
            };
            let query = if let Some(name) = gate {
                fuses.extend(scoring.fuses(s.head_dim));
                cut(name.clone(), hidden.clone(), q.clone());
                q.clone()
            } else {
                // Each stored head interleaves its query and its output gate.
                let end = q.end.checked_mul(2).ok_or_else(|| {
                    EngError::BadRequest("paired gated projection overflow".into())
                })?;
                2 * q.start..end
            };
            cut(format!("{stem}.attn_q.weight"), hidden.clone(), query);
            for role in ["k", "v"] {
                cut(
                    format!("{stem}.attn_{role}.weight"),
                    hidden.clone(),
                    kv.clone(),
                );
            }
            cut(
                format!("{stem}.attn_output.weight"),
                q.clone(),
                hidden.clone(),
            );
        }
        if seen.is_empty() {
            return Err(EngError::BadRequest("no attention to shard".into()));
        }
        Ok((plan, fuses))
    }

    pub(crate) fn load_rank(
        &self,
        ctx: &CudaContext,
        file: &GgufWeights,
        rank: usize,
    ) -> Result<CudaWeights, EngError> {
        let (plan, fuses) = self.paired_upload(rank)?;
        let (names, cuts) = plan.refs();
        let dense = dense_tensors(&self.layers, Some("output.weight"));
        BorrowedLoader::new(ctx)?.load_sliced_dense(
            file,
            &names,
            &dense.iter().map(String::as_str).collect::<Vec<_>>(),
            &fuses,
            LoadOptions {
                layout: WeightLayout::Native,
                ..Default::default()
            },
            &cuts,
            plan.host_expert_bytes,
        )
    }
}

pub(crate) fn open_pair(family: &str, hidden: usize) -> Result<PeerTransportGroup, EngError> {
    assert!(
        HostLedger::worker_grant_raw()?.is_none(),
        "standalone parity only"
    );
    let devices = [0, 1];
    let facts = peer::probe_device_set(&devices)?;
    let policy = peer::PeerTopologyPolicy {
        allow_mixed_compute_capability: false,
        allow_host_staged_fallback: true,
        min_cc: peer::ComputeCapability::new(7, 0),
    };
    let profiles = peer::probe_peer_link_profiles(&facts);
    let plan = peer::plan_peer_execution_with_links(&facts, policy, &profiles)
        .map_err(EngError::BadRequest)?;
    eprintln!(
        "{family}_pair transport={} reason={}",
        plan.transport.as_str(),
        plan.fallback_reason.as_str()
    );
    if plan.has_direct_p2p() {
        peer::enable_qualified_peer_links(&facts, &plan)?;
    }
    PeerTransportGroup::open(
        &devices,
        &served_admission(),
        hidden,
        plan.ring_routes(),
        false,
        false,
        false,
    )
}

pub(crate) struct MixerTrace {
    pub(crate) partials: [Vec<f32>; 2],
    pub(crate) merged: [Vec<f32>; 2],
}

fn check_words(words: [u32; 2]) -> Result<(), EngError> {
    if words != [0, 0] {
        return Err(EngError::ModelOutput(format!(
            "attention rank faults: {words:?}"
        )));
    }
    Ok(())
}

fn attends(layer: &Layer) -> bool {
    matches!(layer.mixer, Mixer::Attend { .. })
}

fn routed(layer: &Layer) -> bool {
    matches!(layer.forward, Forward::Routed(_))
}

fn supported_forwards(layers: &[Layer], experts: Option<(usize, usize)>) -> bool {
    layers
        .iter()
        .all(|l| matches!(l.forward, Forward::Dense(_) | Forward::Routed(_)))
        && match experts {
            None => !layers.iter().any(routed),
            Some((count, used)) => used > 0 && used <= count && layers.iter().any(routed),
        }
}

fn check_mixers(a: &[Layer], b: &[Layer]) -> Result<(), EngError> {
    let schedule = |l: &Layer| (attends(l), routed(l));
    if !a.iter().any(attends) || !a.iter().map(schedule).eq(b.iter().map(schedule)) {
        return Err(EngError::BadRequest(
            "mismatched visits or absent attention".into(),
        ));
    }
    Ok(())
}

impl LoopStep<'_> {
    pub(crate) fn rank_status(&self) -> Result<u32, EngError> {
        let mut word = [0; 4];
        self.params
            .read_at(&self.stream, OFFSET_STATUS, &mut word)?;
        Ok(u32::from_le_bytes(word))
    }

    fn experts_shape(&self) -> Option<(usize, usize)> {
        self.moe.as_ref().map(|(d, _)| (d.experts, d.used))
    }

    // MoE ids and weights can alias the next mixer's scratch. Read them here,
    // not after the walk. The router's sticky fault word is not the ring status.
    fn route(&self) -> Result<(Vec<u8>, Vec<f32>), EngError> {
        let (dims, sc) = self.moe.as_ref().expect("validated routed visit");
        let mut ids = vec![0u8; dims.used * size_of::<i32>()];
        sc.ids.read_at(&self.stream, 0, &mut ids)?;
        let weights = read_f32_rows(&self.stream, &sc.weights, dims.used)?;
        if ids
            .as_chunks::<4>()
            .0
            .iter()
            .any(|&id| u32::from_le_bytes(id) as usize >= dims.experts)
            || !weights.iter().all(|w| w.is_finite())
        {
            return Err(EngError::ModelOutput(
                "invalid replicated expert selection".into(),
            ));
        }
        Ok((ids, weights))
    }

    /// A rank-zero router fault must not leave rank one's sticky word for the next row.
    pub(crate) fn check_paired_router_faults(
        ranks: &mut [Self; 2],
        ring: &PeerRing,
        row: &[f32],
        pos: usize,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::step_params::STATUS_ROUTER_FAULT;
        for rank in ranks.iter() {
            let (_, scratch) = rank.moe.as_ref().expect("routed fixture");
            scratch
                .status
                .write_at_enqueue(&rank.stream, 0, &STATUS_ROUTER_FAULT.to_le_bytes())?;
        }
        assert!(matches!(
            Self::decode_pair_traced(ranks, ring, row, pos),
            Err(EngError::Backend {
                operation: "route_experts",
                ..
            })
        ));
        assert_eq!(
            ranks.each_ref().map(Self::take_router_fault),
            [Ok(()), Ok(())]
        );
        Ok(())
    }

    /// Use the steps' own leases and streams. No third context, host reduction
    /// or second stream to fence. Snapshots synchronize only for parity checks.
    pub(crate) fn decode_pair_traced(
        ranks: &mut [Self; 2],
        ring: &PeerRing,
        row: &[f32],
        pos: usize,
    ) -> Result<Vec<MixerTrace>, EngError> {
        let h = row.len();
        for step in ranks.iter() {
            if step.shape.hidden != h
                || !step.dq
                || step.q8_kv
                || step.dormant.is_some()
                || step.active_cow.is_some()
                || step.expert_store.is_some()
                || step.whole_stack_host_mapped_experts().is_some()
                || step.moe_heat.is_some()
                || step.experts_shape() != ranks[0].experts_shape()
                || !supported_forwards(&step.layers, step.experts_shape())
                || !step
                    .layers
                    .iter()
                    .all(|l| matches!(l.site, Site::Plain | Site::Routed { .. }))
            {
                return Err(EngError::BadRequest(
                    "paired parity needs matching resident FFNs and exact F16 KV".into(),
                ));
            }
            ensure_rows(pos, 1, step.cache_rows)?;
        }
        check_mixers(&ranks[0].layers, &ranks[1].layers)?;
        let embed = le_f32(row);
        for step in ranks.iter_mut() {
            step.ensure_cow_writable(pos, pos + 1)?;
            // Feed initializes both status words to zero. Attention and the
            // ring OR their faults into the same word; any bit fails the row.
            step.feed(&embed, 1, pos)?;
        }
        let [a, b] = &*ranks;
        let mut trace = Vec::new();
        // Match the traced oracle: don't defer a residual addition to the next visit.
        a.trace_active.set(true);
        b.trace_active.set(true);
        let walked = walk::paired_attention([&mut Walk(a), &mut Walk(b)], 1, pos, |visit, half| {
            if half == walk::Half::Forward {
                if routed(&a.layers[visit]) {
                    // Eagerly drain both, including when rank zero reports a fault.
                    a.take_router_fault().and(b.take_router_fault())?;
                    if a.route()? != b.route()? {
                        return Err(EngError::ModelOutput(
                            "replicated expert routes differ".into(),
                        ));
                    }
                }
                return Ok(());
            }
            if !attends(&a.layers[visit]) {
                // DeltaNet is replicated. Adding the two outputs would double it.
                return check_words([a.rank_status()?, b.rank_status()?]);
            }
            let snap = |s: &Self| read_f32_rows(&s.stream, &s.rows.core.mix_out, h);
            let partials = [snap(a)?, snap(b)?];
            let rows = [
                a.rows.core.mix_out.range(0, h * F32)?,
                b.rows.core.mix_out.range(0, h * F32)?,
            ];
            let statuses = [a.params_word(OFFSET_STATUS)?, b.params_word(OFFSET_STATUS)?];
            ring.exchange_sum(
                &[a.context(), b.context()],
                &[&a.stream, &b.stream],
                &rows,
                &rows,
                &statuses,
                h,
                RingMode::F32,
            )?;
            // A timeout may leave stale output. Read both words before either residual.
            check_words([a.rank_status()?, b.rank_status()?])?;
            trace.push(MixerTrace {
                partials,
                merged: [snap(a)?, snap(b)?],
            });
            Ok(())
        });
        a.trace_active.set(false);
        b.trace_active.set(false);
        walked?;
        a.head_of_row(0)?;
        b.head_of_row(0)?;
        check_words([a.rank_status()?, b.rank_status()?])?;
        Ok(trace)
    }
}

#[test]
fn ranks_must_agree_which_visits_reduce() {
    use crate::family::step::trunk_recipe::every_nth_attends;
    let blocks = Blocks {
        split_delta_inputs: false,
        experts: false,
    };
    let build = |interval| layers(&every_nth_attends(4, interval), blocks).0;
    let mut mixed = build(2);
    check_mixers(&mixed, &build(2)).unwrap();
    assert!(check_mixers(&mixed, &build(4)).is_err());
    assert!(check_mixers(&mixed, &mixed[..3]).is_err());
    assert!(check_mixers(&build(0), &build(0)).is_err());

    // Same attention schedule and routed count, different routed visits.
    let mut other = build(2);
    let mut experts = layers(
        &every_nth_attends(4, 2),
        Blocks {
            experts: true,
            ..blocks
        },
    )
    .0;
    std::mem::swap(&mut mixed[1].forward, &mut experts[1].forward);
    std::mem::swap(&mut other[3].forward, &mut experts[3].forward);
    assert!(check_mixers(&mixed, &other).is_err());
}

#[test]
fn either_rank_fault_invalidates_the_reduction() {
    check_words([0, 0]).unwrap();
    for words in [[1, 0], [0, 1], [0, u32::MAX], [2, 2]] {
        assert!(check_words(words).is_err());
    }
}
