//! Native companion to the isolated bank readback test. No scheduling race is
//! needed: inject arrived advice and inspect actual compute-stream operations.
use super::super::{
    native_device_rig::{DIMS, rig_weights, sources},
    prefill::group_tiered_picks,
    tiered_load::tier_pool,
};
use super::*;
use crate::family::project::cuda::WeightLayout;
use crate::family::qwen::qwen36::tiered::{
    PolicyMode, TieredConfig,
    locator::{
        ExpertLocator, ExpertTensorNames,
        tests::{Lcg, expert_file, parse},
    },
};
use crate::kernels::cuda::ExpertBankGeometry;
use crate::kernels::expert_cpu::ExpertShape;

pub(crate) fn exercise_readers(ctx: &CudaContext, compute: &DeviceStream) -> Result<(), EngError> {
    let shape = ExpertShape {
        hidden: DIMS.hidden,
        inter: DIMS.inter,
    };
    let cfg = TieredConfig {
        layers: 1,
        experts: DIMS.n_expert,
        top_k: DIMS.top_k,
        bank_slots_per_layer: DIMS.top_k,
        mode: PolicyMode::Adaptive,
        swaps_per_token: 0.25,
        decay: 0.999,
    };
    let ((bytes, _), _) = expert_file(&mut Lcg(717), 1, cfg.experts, shape);
    let locator = ExpertLocator::new(
        &parse(&bytes),
        &ExpertTensorNames::standard(),
        1,
        cfg.experts,
        shape,
    )
    .map_err(|e| EngError::BadRequest(format!("probe locator: {e:?}")))?;
    let pool =
        tier_pool(2, shape).map_err(|e| EngError::BadRequest(format!("probe pool: {e:?}")))?;
    let host = TieredHost::new(
        cfg,
        locator,
        Arc::new(bytes),
        pool,
        std::time::Duration::from_secs(5),
    )
    .map_err(host_error)?;
    let rig = rig_weights(ctx, &sources(711))?;
    let real = rig.moe(WeightLayout::Native)?;
    let parts = LayerParts {
        router: real.router,
        router_shared: real.router_shared,
        shared_gate: real.shared_gate,
        shared_up: real.shared_up,
        shared_down: real.shared_down,
    };
    let geometry = ExpertBankGeometry::q4k(DIMS.hidden, DIMS.inter, DIMS.top_k);
    let mut runtime = TieredRuntime::new(
        vec![parts],
        vec![ExpertBank::new(ctx, geometry, DIMS.top_k)?],
        TieredScratch::new(ctx, DIMS.hidden, DIMS.top_k)?,
        host,
        FillQueue::new(ctx)?,
        ColdSet::none(),
    )?;
    let route = RouteRead {
        ids: (0..8).collect(),
        weights: vec![0.125; 8],
        hidden: vec![0.25; DIMS.hidden],
        resid: vec![0.25; DIMS.hidden],
    };
    runtime.host.inject_arrived_advice(0, vec![9]);
    for _ in 0..2 {
        let start = compute.enqueued();
        let plan = HostAdapter {
            host: &mut runtime.host,
            compute,
            fills: BankFill {
                banks: &runtime.banks,
                queue: &mut runtime.fills,
            },
        }
        .begin_layer(0, &route)?;
        if plan.slot_ids != [0; 8]
            || plan.device_weights != [0.0; 8]
            || compute.enqueued() != start + 1
            || runtime.fills.pending != [(0, 0)]
            || runtime.host.is_resident(0, 9)
        {
            return Err(EngError::BadRequest(
                "decode advice fence or deferred publication missing".into(),
            ));
        }
        runtime.abort_token();
    }
    // Publish slot zero. Now the only pending fill is into a NONZERO slot.
    runtime.end_token()?;
    runtime
        .host
        .prefetch(
            &mut BankFill {
                banks: &runtime.banks,
                queue: &mut runtime.fills,
            },
            0,
            &[10],
        )
        .map_err(host_error)?;
    let groups = group_tiered_picks(
        &[0; 8],
        &[0.5, 0., 0., 0., 0., 0., 0., 0.],
        &[-1; 8],
        1,
        8,
        8,
    )?;
    let start = compute.enqueued();
    runtime.routed_chunk_weights(compute, 0)?;
    if groups.expert_bounds[1..=2] != [1, 2]
        || groups.ids_dst[1] != 1
        || runtime.fills.pending != [(0, 1)]
        || compute.enqueued() != start + 1
        || runtime.host.is_resident(0, 10)
    {
        return Err(EngError::BadRequest(
            "nonzero grouped dummy fence missing".into(),
        ));
    }
    compute.synchronize()?;
    runtime.end_token()?;
    if !runtime.host.is_resident(0, 10) || !runtime.fills.pending.is_empty() {
        return Err(EngError::BadRequest("bank not retired at boundary".into()));
    }
    eprintln!(
        "BANK_READER_CHECK advice=ordered abort=retry grouped=nonzero publication=boundary partial=drained"
    );
    Ok(())
}

impl FillQueue {
    pub(in super::super) fn partial_write_probe(
        &mut self,
        ctx: &CudaContext,
        compute: &DeviceStream,
    ) -> Result<(), EngError> {
        let source: Arc<dyn MappedRegion> = Arc::new(vec![37u8; 16]);
        let weak = Arc::downgrade(&source);
        let buffer = ctx.upload(&[0; 16])?;
        // Make a successful older event available. A later enqueue that fails
        // before record must not allow that event to stand in for its own DMA.
        self.enqueue(0, 0, &source, |stream| {
            buffer.write_at_enqueue(stream, 0, &source.bytes()[..8])
        })?;
        let failed = self.enqueue(0, 1, &source, |stream| {
            buffer.write_at_enqueue(stream, 8, &source.bytes()[8..])?;
            Err(EngError::BadRequest(
                "injected after partial enqueue".into(),
            ))
        });
        let blocked = self.order_reads(compute, 0, None).is_err()
            && self.enqueue(0, 2, &source, |_| Ok(())).is_err();
        drop(source);
        let held = weak.upgrade().is_some();
        self.wait()?;
        let mut bytes = [0; 16];
        ctx.download(&buffer, &mut bytes)?;
        if !matches!(failed, Err(EngError::BadRequest(ref msg)) if msg == "injected after partial enqueue")
            || !blocked
            || !held
            || weak.upgrade().is_some()
            || bytes != [37; 16]
        {
            return Err(EngError::BadRequest(
                "partial bank write escaped retirement guard".into(),
            ));
        }
        Ok(())
    }
}
