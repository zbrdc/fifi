//! Two-card accounting witness, not a model worker. Run only under a two-UUID lease.
use crate::EngError;
use crate::family::decode_step::{
    state::{
        ResidentState,
        grow_tests::{grant_fixture, grant_prefix},
    },
    state_layout::StateLayout,
};
use crate::family::mem::host_ledger::{
    CrossProcessTopologyKind, FAIL_PUBLICATION, HostLedger, HostPhysicalBridge,
};
use crate::family::mem::resource_ledger::worker_set::{
    DeviceSample, HostSample, StageDemand, stage,
};
use crate::family::mem::resource_ledger::{
    LedgerReservation,
    PhysicalMemoryDomain::{DiscreteDevice, HostRam},
    ResourceCategory::{ExecutionWorkspace, StagingBuffers},
    ResourceLedger, ResourceOwnerKind,
};
use crate::family::project::cuda::startup::RotaryTables;
use crate::family::step_dims::KvMode;
use crate::kernels::cuda::peer_ring::{MailboxLayout, PeerRing, RingTransport, uniform_routes};
use crate::kernels::cuda::{Admission, CapturePlan, Growth, WorkspaceShape, live_device_bytes};
use crate::kernels::cuda::{
    CudaContext, device_present, record_device_test_passed, resident::row_scale::RowScaleCall,
};
use crate::server::supervisor::{WorkerProcess, device_set::CudaWorkerSet};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;

const MIB: u64 = 1 << 20;
const PIN: u64 = 2 * MIB;
const PAGE: u64 = MIB;
const HOST: u64 = 8 * MIB;
const TEST: &str = "physical_worker_set_lifecycle";

const MODES: [KvMode; 2] = [KvMode::Fp16, KvMode::Int8G32];

fn state_peak(mode: KvMode) -> u64 {
    let (d, first, next) = grant_fixture(mode);
    [first, next]
        .iter()
        .map(|o| StateLayout::new(&d, o).unwrap().bytes().unwrap() as u64)
        .sum()
}

fn grow_under_grant(ctx: &CudaContext, mode: KvMode) -> (ResidentState, ResidentState) {
    let (d, first, next) = grant_fixture(mode);
    let ledger = ResourceLedger::cuda_arc(ctx).unwrap();
    let domain = ledger.canonical_device_domain();
    let budget = ledger.domain_headroom(domain);
    let stream = ctx.stream().unwrap();
    let initial = StateLayout::new(&d, &first).unwrap().bytes().unwrap() as u64;
    let before = ctx.buffer_requests().allocations;
    let owner = ledger.register_owner(ResourceOwnerKind::Engine, "state pressure");
    let pressure = ledger
        .try_reserve(owner, domain, ExecutionWorkspace, budget - initial + 1)
        .unwrap();
    assert!(matches!(
        ResidentState::allocate(ctx, &stream, &d, &first),
        Err(EngError::MemoryPlan(_))
    ));
    assert_eq!(ctx.buffer_requests().allocations, before);
    drop(pressure);
    let baseline = live_device_bytes();
    let pressure = ledger
        .try_reserve(owner, domain, ExecutionWorkspace, budget - initial)
        .unwrap();
    assert_eq!(ledger.domain_headroom(domain), initial);
    let plan = CapturePlan {
        pins: &[],
        holds: Vec::new(),
    };
    let result = ctx.capture(&stream, plan, || {
        let attempts = [0, 1].map(|_| {
            let err = ResidentState::allocate(ctx, &stream, &d, &first)
                .err()
                .expect("allocation during capture");
            (err, ledger.domain_headroom(domain), live_device_bytes())
        });
        assert!(
            attempts.iter().all(|(err, remaining, live)| {
                crate::kernels::cuda::is_capture_refusal(err)
                    && *remaining == initial
                    && *live == baseline
            }),
            "capture refusal changed state funding: initial={initial} live={baseline} attempts={attempts:?}"
        );
        Err::<(), _>(EngError::BadRequest("cancel construction".into()))
    });
    assert!(matches!(result, Err(EngError::BadRequest(msg)) if msg == "cancel construction"));
    assert_eq!(ctx.buffer_requests().allocations, before);
    assert_eq!(ledger.domain_headroom(domain), initial);
    drop(pressure);
    let mut old = ResidentState::allocate(ctx, &stream, &d, &first).unwrap();
    assert_eq!(ledger.domain_headroom(domain), budget - initial);
    assert_eq!((live_device_bytes() - baseline) as u64, initial);
    old.bind_post_allocation_ledger(&ledger);
    let prefix = grant_prefix(&old);
    old.import_state(&stream, &prefix).unwrap();
    let pressure = ledger
        .try_reserve(
            owner,
            domain,
            ExecutionWorkspace,
            budget - state_peak(mode) + 1,
        )
        .unwrap();
    let before = ctx.buffer_requests().allocations;
    let refused = old.grown(ctx, &stream, &d, &next);
    if let Ok(grown) = &refused {
        grown.bind_post_allocation_ledger(&ledger);
    }
    assert!(
        matches!(refused, Err(EngError::MemoryPlan(_))),
        "one-byte-short growth was accepted; before={before:?}, after={:?}",
        ctx.buffer_requests().allocations
    );
    assert_eq!(ctx.buffer_requests().allocations, before);
    assert_eq!(old.export_state(&stream).unwrap(), prefix);
    drop(pressure);
    let held = ledger.domain_headroom(domain);
    FAIL_PUBLICATION.set(2);
    assert!(matches!(
        old.grown(ctx, &stream, &d, &next),
        Err(EngError::MemoryPlan(_))
    ));
    assert_eq!(ledger.domain_headroom(domain), held);
    assert_eq!((live_device_bytes() - baseline) as u64, initial);
    assert_eq!(old.export_state(&stream).unwrap(), prefix);
    let grown = old.grown(ctx, &stream, &d, &next).unwrap();
    assert_eq!((live_device_bytes() - baseline) as u64, state_peak(mode));
    assert_eq!(ledger.domain_headroom(domain), budget - state_peak(mode));
    grown.bind_post_allocation_ledger(&ledger);
    assert_eq!(ledger.domain_headroom(domain), budget - state_peak(mode));
    assert_eq!(grown.export_state(&stream).unwrap(), prefix);
    assert_eq!(old.export_state(&stream).unwrap(), prefix);
    (old, grown)
}

const RING_VALUES: usize = 4096;
const RING_STAGE: usize = RING_VALUES * 4;
const RING_HOST: u64 = 8 * RING_STAGE as u64;

fn ring_device_bytes() -> u64 {
    (MailboxLayout::new(2, RING_VALUES).unwrap().total_bytes() + 2 * RING_STAGE) as u64
}

fn ring_under_grant(contexts: &mut [CudaContext; 2], ledgers: &[Arc<ResourceLedger>]) -> PeerRing {
    let device = ring_device_bytes();
    let before = contexts.each_ref().map(|c| c.buffer_requests().allocations);
    let baseline = live_device_bytes();
    let pinned = contexts[0].live_owners().pinned;
    let headroom = || [0, 1].map(|i| ledgers[i].domain_headroom(DiscreteDevice));
    let budget = headroom();
    let build = |ctx: &[CudaContext], lead| {
        PeerRing::new_with_routes_and_ledger(
            ctx,
            RING_VALUES,
            uniform_routes(ctx.len(), RingTransport::HostStaged),
            Some(&ledgers[lead]),
        )
    };
    for i in [1, 0] {
        let owner = ledgers[i].register_owner(ResourceOwnerKind::Engine, "ring pressure");
        let pressure = ledgers[i]
            .try_reserve(
                owner,
                DiscreteDevice,
                ExecutionWorkspace,
                budget[i] - device + 1,
            )
            .unwrap();
        assert!(
            matches!(build(contexts, 0), Err(EngError::MemoryPlan(_))),
            "ring bypassed destination grant {i}"
        );
        drop(pressure);
        assert_eq!(headroom(), budget);
    }
    let lead = &ledgers[0];
    let owner = lead.register_owner(ResourceOwnerKind::Engine, "host pressure");
    let pressure = lead
        .try_reserve(
            owner,
            HostRam,
            ExecutionWorkspace,
            PAGE + PIN - RING_HOST + 1,
        )
        .unwrap();
    assert!(matches!(build(contexts, 0), Err(EngError::MemoryPlan(_))));
    drop(pressure);
    let pressure = lead.try_pin_staging(PIN - RING_HOST + 1).unwrap();
    assert!(matches!(build(contexts, 0), Err(EngError::MemoryPlan(_))));
    drop(pressure);
    assert!(build(contexts, 1).is_err());
    assert!(build(&contexts[..1], 0).is_err());
    contexts.reverse();
    assert!(build(contexts, 1).is_err());
    contexts.reverse();
    assert!(PeerRing::new(contexts, RING_VALUES).is_err());
    assert_eq!(
        contexts.each_ref().map(|c| c.buffer_requests().allocations),
        before
    );
    // Host, two device reservations and pin, then the three commits.
    for publication in 1..=7 {
        FAIL_PUBLICATION.set(publication);
        assert!(build(contexts, 0).is_err(), "publication {publication}");
        assert_eq!(FAIL_PUBLICATION.get(), 0);
        assert_eq!(headroom(), budget);
        assert_eq!(lead.domain_headroom(HostRam), PAGE + PIN);
        assert_eq!(live_device_bytes(), baseline);
        assert_eq!(contexts[0].live_owners().pinned, pinned);
        drop(lead.try_pin_staging(PIN).unwrap());
    }
    let ring =
        PeerRing::new_with_transport(contexts, RING_VALUES, RingTransport::HostStaged).unwrap();
    assert_eq!(headroom(), budget.map(|n| n - device));
    assert_eq!(lead.domain_headroom(HostRam), PAGE + PIN - RING_HOST);
    assert_eq!(ring.host_reserved_bytes(), RING_HOST);
    assert_eq!((live_device_bytes() - baseline) as u64, 2 * device);
    assert_eq!(
        (contexts[0].live_owners().pinned - pinned) as u64,
        RING_HOST
    );
    ring
}

fn broadcast_and_retire(
    ring: PeerRing,
    contexts: &[CudaContext; 2],
    ledgers: &[Arc<ResourceLedger>],
) {
    let streams = contexts.each_ref().map(|c| c.stream().unwrap());
    let io = [0, 1].map(|i| {
        let owner = ledgers[i].register_owner(ResourceOwnerKind::Engine, "ring payload");
        let credit = ledgers[i]
            .try_reserve(owner, DiscreteDevice, ExecutionWorkspace, 48)
            .unwrap();
        let buf = contexts[i].allocate(48).unwrap();
        buf.zero_at(&streams[i], 0, 48).unwrap();
        (buf, credit.commit())
    });
    let payload = [42u8; 16];
    io[0].0.write_at(&streams[0], 0, &payload).unwrap();
    let outs = io.each_ref().map(|(buf, _)| buf.range(16, 16).unwrap());
    let statuses = io.each_ref().map(|(buf, _)| buf.range(32, 4).unwrap());
    ring.broadcast(
        contexts,
        &streams,
        0,
        io[0].0.range(0, 16).unwrap(),
        &outs,
        &statuses,
        4,
    )
    .unwrap();
    let held = [0, 1].map(|i| ledgers[i].domain_headroom(DiscreteDevice));
    let live = live_device_bytes();
    let pinned = contexts[0].live_owners().pinned;
    let plan = CapturePlan {
        pins: &[],
        holds: Vec::new(),
    };
    let stream = contexts[0].stream().unwrap();
    let result = contexts[0].capture(&stream, plan, || {
        drop(ring);
        assert_eq!(live_device_bytes(), live);
        assert_eq!(contexts[0].live_owners().pinned, pinned);
        assert_eq!(
            [0, 1].map(|i| ledgers[i].domain_headroom(DiscreteDevice)),
            held
        );
        assert_eq!(ledgers[0].domain_headroom(HostRam), PAGE + PIN - RING_HOST);
        Err::<(), _>(EngError::BadRequest("cancel ring capture".into()))
    });
    assert!(matches!(result, Err(EngError::BadRequest(msg)) if msg == "cancel ring capture"));
    assert_eq!(
        live_device_bytes() as u64,
        live as u64 - 2 * ring_device_bytes()
    );
    assert_eq!(
        contexts[0].live_owners().pinned as u64,
        pinned as u64 - RING_HOST
    );
    assert_eq!(ledgers[0].domain_headroom(HostRam), PAGE + PIN);
    for i in 0..2 {
        assert_eq!(
            ledgers[i].domain_headroom(DiscreteDevice),
            held[i] + ring_device_bytes()
        );
        let mut got = [0; 20];
        io[i].0.read_at(&streams[i], 16, &mut got).unwrap();
        assert_eq!(&got[..16], &payload);
        assert_eq!(&got[16..], &[0; 4]);
    }
}

fn transport_admission(n_rows: usize) -> Admission {
    Admission {
        shapes: vec![WorkspaceShape {
            n_rows,
            k: 256,
            tokens: 1,
        }],
        growth: Growth::Unbounded,
    }
}

fn check_workspace_growth(ctx: &CudaContext, ledger: &Arc<ResourceLedger>) {
    const ROWS: usize = 4096;
    let weight = 1f32.to_ne_bytes().repeat(ROWS);
    let owner = ledger.register_owner(ResourceOwnerKind::Engine, "workspace growth control");
    let reserve = |bytes| {
        ledger
            .try_reserve(owner, DiscreteDevice, ExecutionWorkspace, bytes)
            .unwrap()
    };
    let credit = reserve(weight.len() as u64);
    let weight = ctx.upload(&weight).unwrap();
    let charged = credit.commit();
    let grow = || ctx.linear_f32(&weight, [ROWS, 1], &[2.]);
    let old = ctx.workspace_bytes() as u64;
    let next = transport_admission(ROWS).workspace_bytes().unwrap();
    assert!(next > old);
    let budget = ledger.domain_headroom(DiscreteDevice);
    let live = live_device_bytes();
    let pressure = reserve(budget - next + 1);
    assert!(matches!(grow(), Err(EngError::MemoryPlan(_))));
    drop(pressure);
    FAIL_PUBLICATION.set(2);
    assert!(matches!(grow(), Err(EngError::MemoryPlan(_))));
    assert_eq!(FAIL_PUBLICATION.get(), 0);
    assert_eq!(ctx.workspace_bytes() as u64, old);
    assert_eq!(live_device_bytes(), live);
    assert_eq!(ledger.domain_headroom(DiscreteDevice), budget);
    let pressure = reserve(budget - next);
    assert_eq!(grow().unwrap(), vec![2.; ROWS]);
    assert_eq!(ctx.workspace_bytes() as u64, next);
    assert_eq!(ledger.domain_headroom(DiscreteDevice), old);
    assert_eq!(live_device_bytes() as u64, live as u64 - old + next);
    drop((pressure, weight, charged));
}

const WEIGHTS: u64 = 8 * 144 + (3 * 4 * 2 + 16) * 34;
const SLOTS: u64 = 2 * 8 * 144;
const PAIR_BYTES: [u64; 2] = [WEIGHTS + 512 + 128, WEIGHTS + 1536];
const PAIR_SLOTS: u64 = 2 * 1536;
const ARENAS: [u64; 2] = [4096, 8192];

fn shard_tensors(i: usize) -> Vec<crate::kernels::cuda::ArenaTensor> {
    use crate::kernels::cuda::ArenaTensor;
    vec![
        ArenaTensor {
            bytes: ARENAS[i] as usize,
            first: 0,
            last: 1,
        },
        ArenaTensor {
            bytes: 128,
            first: 2,
            last: 2,
        },
    ]
}

fn session_yarn(dim: usize) -> crate::family::yarn_policy::YarnPolicy {
    crate::family::yarn_policy::YarnPolicy::yarn("fixture", dim, 10_000., 2., 4096, 32., 1., 1.)
        .unwrap()
}

fn startup_child(input: &mut impl Iterator<Item = std::io::Result<String>>) {
    use crate::family::project::cuda::CudaWeight;
    use crate::kernels::cuda::{
        CardShard, allocation_probe::AllocationProbe, peer_ring::PeerTransportGroup,
    };
    let probe = AllocationProbe::start();
    let group = PeerTransportGroup::open(
        &[0, 1],
        &transport_admission(8),
        RING_VALUES,
        uniform_routes(2, RingTransport::HostStaged),
        true,
        false,
        false,
    )
    .unwrap();
    let shards = CardShard::group(
        &group.contexts,
        &group.streams,
        vec![shard_tensors(0), shard_tensors(1)],
    )
    .unwrap();
    let mut states = [0, 1].map(|i| {
        let (d, first, _) = grant_fixture(MODES[i]);
        ResidentState::allocate(&group.contexts[i], &group.streams[i], &d, &first).unwrap()
    });
    let rotary = RotaryTables::upload(&group.contexts, Some(session_yarn(1024))).unwrap();
    let expected = session_yarn(1024)
        .inv_freqs_f32()
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    for (i, context) in group.contexts.iter().enumerate() {
        let mut actual = [0; 2048];
        context
            .download(rotary.buffer(i).unwrap(), &mut actual)
            .unwrap();
        assert_eq!(actual.as_slice(), expected);
    }
    let weights = crate::family::project::cuda::startup_load(&group.contexts);
    let old = transport_admission(8).workspace_bytes().unwrap();
    let replacement = transport_admission(128).workspace_bytes().unwrap();
    for (i, book) in group.ledgers.iter().enumerate() {
        let next = state_peak(MODES[i]) - states[i].layout().bytes().unwrap() as u64;
        assert_eq!(book.domain_headroom(DiscreteDevice), next + replacement);
    }
    assert_eq!(group.ledgers[0].domain_headroom(HostRam), 2 * 2048);
    let startup = [0, 1].map(|i| probe.phase_peak(i) as u64);
    probe.assert_no_allocation_since_checkpoint();
    probe.checkpoint("startup");
    // A new thread can run with real backing present, but must not create
    // another process that could outlive the charged PID on cancellation.
    std::thread::spawn(|| {
        let denied = Command::new("/bin/true").status().unwrap_err();
        assert_eq!(denied.kind(), std::io::ErrorKind::PermissionDenied);
    })
    .join()
    .unwrap();
    println!("STARTUP_READY {}", live_device_bytes());
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "grow");
    let grown = [0, 1].map(|i| {
        let ctx = &group.contexts[i];
        let stream = &group.streams[i];
        let book = &group.ledgers[i];
        let (d, _, next) = grant_fixture(MODES[i]);
        let prefix = grant_prefix(&states[i]);
        states[i].import_state(stream, &prefix).unwrap();
        let grown = states[i].grown(ctx, stream, &d, &next).unwrap();
        assert_eq!(grown.export_state(stream).unwrap(), prefix);
        assert_eq!(book.domain_headroom(DiscreteDevice), replacement);
        let Some(CudaWeight::Raw { buffer, .. }) = weights[i].get("aux") else {
            panic!("missing native F32 slice")
        };
        let grow = || ctx.linear_f32(buffer, [128, 1], &[2.]);
        let owner = book.register_owner(ResourceOwnerKind::Engine, "replacement pressure");
        let hold = book
            .try_reserve(owner, DiscreteDevice, ExecutionWorkspace, 1)
            .unwrap();
        let before = ctx.successful_allocations();
        assert!(matches!(grow(), Err(EngError::MemoryPlan(_))));
        assert_eq!(ctx.successful_allocations(), before);
        assert_eq!(ctx.workspace_bytes() as u64, old);
        drop(hold);
        assert_eq!(
            grow().unwrap(),
            (320..448).map(|x| 2. * x as f32).collect::<Vec<_>>()
        );
        assert_eq!(ctx.workspace_bytes() as u64, replacement);
        assert_eq!(book.domain_headroom(DiscreteDevice), old);
        assert_eq!(
            probe.phase_peak(i as i32) as u64,
            startup[i] + grown.layout().bytes().unwrap() as u64 + replacement
        );
        assert_eq!(states[i].export_state(stream).unwrap(), prefix);
        grown
    });
    probe.checkpoint("replacement");
    println!("REPLACEMENT_READY {}", live_device_bytes());
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "release");
    drop((grown, weights, states, shards, rotary, group));
    assert_eq!(live_device_bytes(), 0);
}

fn check_startup(keys: &[String; 2], parent: &CudaWorkerSet) {
    use crate::family::project::cuda::{
        grant_manifest,
        startup::{StartupCard, StartupDemand},
    };
    use crate::kernels::cuda::plan_arena;
    let (_dir, weights, uploads) = grant_manifest();
    let arenas = [0, 1].map(|i| plan_arena(&shard_tensors(i)).unwrap());
    let cards = [0, 1].map(|i| {
        let (dims, first, next) = grant_fixture(MODES[i]);
        StartupCard {
            next_state: Some(StateLayout::new(&dims, &next).unwrap()),
            workspace_call: Some(transport_admission(128).shapes[0]),
            free_floor: (i as u64 + 1) * MIB,
            key: &keys[i],
            arena: &arenas[i],
            state: StateLayout::new(&dims, &first).unwrap(),
            upload: &uploads[i],
        }
    });
    let plan = |transport, cards: &[StartupCard<'_>]| {
        StartupDemand::plan(
            &transport_admission(8),
            RING_VALUES,
            &uniform_routes(2, transport),
            &weights,
            cards,
            Some(&session_yarn(1024)),
        )
    };
    assert!(plan(RingTransport::DirectP2P, &cards).is_err());
    let mut cards = cards;
    let next = cards[1].next_state;
    cards[1].next_state = cards[0].next_state;
    assert!(plan(RingTransport::HostStaged, &cards).is_err());
    cards[1].next_state = next;
    let floor = cards[1].free_floor;
    cards[1].free_floor = u64::MAX;
    assert!(plan(RingTransport::HostStaged, &cards).is_err());
    cards[1].free_floor = floor;
    let demand = plan(RingTransport::HostStaged, &cards).unwrap();
    let device = [0, 1].map(|i| {
        transport_admission(8).workspace_bytes().unwrap()
            + ring_device_bytes()
            + ARENAS[i]
            + 4
            + cards[i].state.bytes().unwrap() as u64
            + PAIR_BYTES[i]
            + 2048
            + 840
    });
    let pin = RING_HOST + 2 * 2048;
    assert_eq!(demand.pinned_bytes(), pin);
    let old = transport_admission(8).workspace_bytes().unwrap();
    let replacement = transport_admission(128).workspace_bytes().unwrap();
    let peak = [0, 1].map(|i| {
        let next = state_peak(MODES[i]) - cards[i].state.bytes().unwrap() as u64;
        let expected = device[i] + next + replacement;
        let planned = &demand.devices()[i];
        assert_eq!(planned.key, keys[i]);
        assert_eq!(planned.startup, device[i]);
        assert_eq!(planned.peak, expected);
        assert_eq!(planned.free_floor, cards[i].free_floor);
        expected
    });
    let dir = tempfile::tempdir().unwrap();
    let books = [0, 1].map(|i| {
        let s = stage(dir.path(), &keys[i], peak[i] + cards[i].free_floor, 0, pin);
        (s.ledger, s.owner)
    });
    let sample_host = || Ok(HostSample::empty(pin));
    let sample = || {
        Ok(books
            .iter()
            .zip(keys)
            .map(|((ledger, _), key)| {
                let total = ledger.domain_capacity(DiscreteDevice);
                DeviceSample {
                    key: key.clone(),
                    total,
                    free: total,
                }
            })
            .collect())
    };
    assert!(
        demand
            .reserve(&books[..1], pin, sample_host, sample)
            .is_err()
    );
    assert!(
        demand
            .reserve(
                &[books[1].clone(), books[0].clone()],
                pin,
                sample_host,
                sample
            )
            .is_err()
    );
    for (i, domain) in [(0, DiscreteDevice), (1, DiscreteDevice), (0, HostRam)] {
        let (book, owner) = &books[i];
        let hold = book
            .try_reserve(*owner, domain, ExecutionWorkspace, 1)
            .unwrap();
        let err = demand
            .reserve(&books, pin, sample_host, sample)
            .unwrap_err();
        assert!(err.describe().contains(domain.as_str()), "{err:?}");
        drop(hold);
    }
    assert!(
        demand
            .reserve(&books, pin - 1, sample_host, sample)
            .unwrap_err()
            .describe()
            .contains("pin headroom")
    );
    for (book, _) in &books {
        assert_eq!(book.next_grant_id(), 1);
    }
    let grants = demand.reserve(&books, pin, sample_host, sample).unwrap();
    for (i, grant) in grants.iter().enumerate() {
        assert_eq!(grant.worker_grant_spec().authorized_bytes[0], peak[i]);
        assert_eq!(books[i].0.domain_headroom(DiscreteDevice), 0);
    }
    drop(grants);
    // The exact-limit books above are synthetic. The worker below is funded
    // independently by the supervisor using a fresh locked hardware sample.
    let live = tempfile::tempdir().unwrap();
    let admit = || parent.reserve(&demand, live.path(), pin).unwrap();
    let assert_pin_refused = |limit| {
        let Err(err) = parent.reserve(&demand, live.path(), limit) else {
            panic!("unexpected admission above pin budget");
        };
        assert!(err.describe().contains("pin headroom"), "{err:?}");
    };
    assert_pin_refused(pin - 1);
    assert!(
        admit()
            .spawn(&mut Command::new(live.path().join("absent")))
            .is_err()
    );
    let failed = admit();
    FAIL_PUBLICATION.set(1);
    let result = failed.spawn(Command::new("sleep").arg("60"));
    assert_eq!(FAIL_PUBLICATION.replace(0), 0);
    assert!(matches!(result, Err(ref msg) if msg.contains("injected publication failure")));
    let command = || {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([TEST, "--ignored", "--test-threads=1", "--nocapture"])
            .env("CUDA_VISIBLE_DEVICES", "")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        cmd
    };
    // A running process without the matching publications must not escape.
    let mut false_ready = admit().spawn(Command::new("sleep").arg("60")).unwrap();
    let pid = false_ready.child().id();
    assert!(false_ready.publish().is_err());
    assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
    // Cancel after every real allocation but before the readiness transition.
    let mut cancelled = admit().spawn(&mut command()).unwrap();
    let pid = cancelled.child().id();
    writeln!(cancelled.child().stdin.as_mut().unwrap(), "startup").unwrap();
    assert!(
        BufReader::new(cancelled.child().stdout.take().unwrap())
            .lines()
            .map(Result::unwrap)
            .any(|line| line.contains("STARTUP_READY "))
    );
    assert_pin_refused(pin);
    drop(cancelled);
    assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
    let admitted = admit();
    // A second launch cannot spend the first launch's pin credit.
    assert_pin_refused(pin);
    let ids = admitted
        .grants()
        .iter()
        .map(|g| (g.parent_instance_id(), g.grant_id()))
        .collect::<Vec<_>>();
    let mut pending = admitted.spawn(&mut command()).unwrap();
    let mut stdin = pending.child().stdin.take().unwrap();
    writeln!(stdin, "startup").unwrap();
    let mut output = BufReader::new(pending.child().stdout.take().unwrap())
        .lines()
        .map(Result::unwrap);
    let startup = output
        .find(|line| line.contains("STARTUP_READY "))
        .expect("startup not ready");
    let mut process = pending.publish().unwrap();
    let worker = &mut process.child;
    for (marker, device) in [
        ("STARTUP_READY ", device),
        ("REPLACEMENT_READY ", peak.map(|v| v - old)),
    ] {
        if marker == "REPLACEMENT_READY " {
            writeln!(stdin, "grow").unwrap();
        }
        let ready = if marker == "STARTUP_READY " {
            startup.clone()
        } else {
            output
                .find(|line| line.contains(marker))
                .expect("worker phase failed")
        };
        assert_eq!(
            ready
                .split_whitespace()
                .last()
                .unwrap()
                .parse::<u64>()
                .unwrap(),
            device.iter().sum::<u64>()
        );
        let reader = HostPhysicalBridge::new(
            live.path().into(),
            std::process::id(),
            None,
            CrossProcessTopologyKind::Discrete,
        );
        let snapshot = reader
            .snapshot_peers_locked(&reader.lock_exclusive().unwrap())
            .unwrap();
        for i in 0..2 {
            let parent = snapshot
                .peers
                .iter()
                .find(|p| p.instance_id == ids[i].0)
                .unwrap();
            assert_eq!(parent.device_key.as_ref(), Some(&keys[i]));
            assert_eq!(parent.state.healthy_backed_bytes, [0; 4]);
            let parent_pin = if i == 0 { pin } else { 0 };
            assert_eq!(
                parent.state.outstanding_credits,
                [peak[i], parent_pin, 0, 0]
            );
            assert_eq!(parent.state.pinned_host_bytes, parent_pin);
            let record = snapshot
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            let host = if i == 0 { RING_HOST } else { 0 };
            assert_eq!(record.device_key.as_ref(), Some(&keys[i]));
            assert_eq!(record.state.healthy_backed_bytes, [device[i], host, 0, 0]);
            assert_eq!(record.state.claim_free_floor, cards[i].free_floor);
            assert_eq!(record.state.pinned_host_bytes, host);
            assert_eq!(record.state.outstanding_credits, [0; 4]);
        }
    }
    writeln!(stdin, "release").unwrap();
    assert!(worker.wait().unwrap().success());
    drop(process);
    drop(admit());
    println!(
        "RUNTIME_SETTLED keys={keys:?} false_ready_refused=true cancelled_reaped=true published=true descendant_refused=true"
    );
    println!(
        "PARENT_SETTLED keys={keys:?} locked_resample=true spawn_rollback=true keyed_publication=true"
    );
    drop(demand.reserve(&books, pin, sample_host, sample).unwrap());
    println!(
        "STARTUP_SETTLED keys={keys:?} device={device:?} peak={peak:?} workspace={replacement} old={old} floor=true pin={pin} short=4 q6k=true readmitted=true rotary_parity=true"
    );
}

fn check_loads(
    group: &crate::kernels::cuda::peer_ring::PeerTransportGroup,
    input: &mut impl Iterator<Item = std::io::Result<String>>,
) {
    use crate::family::project::cuda::{grant_group, grant_load};
    use crate::kernels::cuda::CardShard;
    let ctx = &group.contexts;
    let ledgers = &group.ledgers;
    let owner = ledgers
        .iter()
        .map(|l| l.register_owner(ResourceOwnerKind::Engine, "load pressure"))
        .collect::<Vec<_>>();
    let reserve = |i: usize, domain, bytes| {
        ledgers[i]
            .try_reserve(owner[i], domain, ExecutionWorkspace, bytes)
            .unwrap()
    };
    let allocations = || [0, 1].map(|i| ctx[i].successful_allocations());
    let headroom = || [0, 1].map(|i| ledgers[i].domain_headroom(DiscreteDevice));
    let budget = headroom();
    let host = ledgers[0].domain_headroom(HostRam);
    let pinned = ctx[0].live_owners().pinned;
    let base = live_device_bytes();
    let tensors = shard_tensors;
    let shards = || CardShard::group(ctx, &group.streams, vec![tensors(0), tensors(1)]);
    let settled = || {
        assert_eq!(headroom(), budget);
        assert_eq!(live_device_bytes(), base);
        assert_eq!(ctx[0].live_owners().pinned, pinned);
        assert_eq!(ledgers[0].domain_headroom(HostRam), host);
        drop(ledgers[0].try_pin_staging(PIN - RING_HOST).unwrap());
    };
    let before = allocations();
    FAIL_PUBLICATION.set(1);
    let empty = CardShard::group(ctx, &group.streams, vec![tensors(0), vec![]]);
    assert_eq!(
        FAIL_PUBLICATION.replace(0),
        1,
        "empty shard attempted a reservation"
    );
    assert!(matches!(empty, Err(EngError::BadRequest(_))));
    assert_eq!(allocations(), before);
    for context in ctx {
        context.ensure_usable().unwrap();
    }
    settled();
    let yarn = session_yarn(64);
    assert!(
        matches!(
            crate::family::yarn_policy::upload_opt_inv_freq(&ctx[1], Some(&yarn)),
            Err(EngError::MemoryPlan(_))
        ),
        "standalone YaRN upload bypassed the worker set"
    );
    assert_eq!(allocations(), before);
    let rotary = || RotaryTables::upload(ctx, Some(session_yarn(64)));
    assert!(RotaryTables::upload(&ctx[..1], Some(session_yarn(64))).is_err());
    assert!(RotaryTables::upload(ctx, None).unwrap().buffer(0).is_none());
    for i in [1, 0] {
        let pressure = reserve(i, DiscreteDevice, budget[i] - 128 + 1);
        assert!(
            matches!(rotary(), Err(EngError::MemoryPlan(msg)) if msg.contains("dense_weights"))
        );
        drop(pressure);
        settled();
    }
    let pressure = reserve(0, HostRam, host - 256 + 1);
    assert!(matches!(rotary(), Err(EngError::MemoryPlan(msg)) if msg.contains("upload staging")));
    drop(pressure);
    let pressure = ledgers[0]
        .try_pin_staging(PIN - RING_HOST - 256 + 1)
        .unwrap();
    assert!(matches!(rotary(), Err(EngError::MemoryPlan(msg)) if msg.contains("pin headroom")));
    drop(pressure);
    assert_eq!(allocations(), before);
    settled();
    let pair = || grant_group(ctx, 0);
    for i in [1, 0] {
        let pressure = reserve(i, DiscreteDevice, budget[i] - PAIR_BYTES[i] + 1);
        assert!(matches!(pair(), Err(EngError::MemoryPlan(msg)) if msg.contains("expert_weights")));
        drop(pressure);
        settled();
        assert_eq!(
            allocations(),
            before,
            "weight refusal on {i} allocated on a device"
        );
    }
    let pressure = reserve(0, HostRam, host - PAIR_SLOTS + 1);
    assert!(matches!(pair(), Err(EngError::MemoryPlan(msg)) if msg.contains("upload staging")));
    drop(pressure);
    let pressure = ledgers[0]
        .try_pin_staging(PIN - RING_HOST - PAIR_SLOTS + 1)
        .unwrap();
    assert!(matches!(pair(), Err(EngError::MemoryPlan(msg)) if msg.contains("pin headroom")));
    drop(pressure);
    assert!(
        matches!(grant_group(ctx, 816), Err(EngError::MemoryPlan(msg)) if msg.contains("device-native"))
    );
    assert!(grant_group(&ctx[..1], 0).is_err());
    assert_eq!(allocations(), before);
    settled();
    for n in 1..=9 {
        FAIL_PUBLICATION.set(n);
        assert!(rotary().is_err(), "rotary publication {n}");
        assert_eq!(FAIL_PUBLICATION.get(), 0);
        settled();
    }
    let tables = rotary().unwrap();
    assert_eq!(headroom(), budget.map(|v| v - 128));
    drop(tables);
    settled();
    eprintln!("ROTARY_SETTLED publication_rollbacks=9 shortages=4 standalone_refused=true");
    for n in 1..=13 {
        FAIL_PUBLICATION.set(n);
        assert!(pair().is_err(), "group publication {n}");
        assert_eq!(FAIL_PUBLICATION.get(), 0);
        settled();
    }
    for i in [1, 0] {
        let before = allocations();
        let pressure = reserve(i, DiscreteDevice, budget[i] - ARENAS[i] + 1);
        assert!(matches!(
            ctx[i].arena(&tensors(i)),
            Err(EngError::MemoryPlan(_))
        ));
        drop(pressure);
        let pressure = reserve(i, DiscreteDevice, budget[i] - ARENAS[i] - 3);
        assert!(matches!(shards(), Err(EngError::MemoryPlan(_))));
        drop(pressure);
        let pressure = reserve(i, DiscreteDevice, budget[i] - WEIGHTS + 1);
        assert!(
            matches!(grant_load(&ctx[i], 0), Err(EngError::MemoryPlan(msg)) if msg.contains("expert_weights"))
        );
        drop(pressure);
        let pressure = reserve(0, HostRam, host - SLOTS + 1);
        assert!(
            matches!(grant_load(&ctx[i], 0), Err(EngError::MemoryPlan(msg)) if msg.contains("upload staging"))
        );
        drop(pressure);
        let pressure = ledgers[0]
            .try_pin_staging(PIN - RING_HOST - SLOTS + 1)
            .unwrap();
        assert!(
            matches!(grant_load(&ctx[i], 0), Err(EngError::MemoryPlan(msg)) if msg.contains("pin headroom"))
        );
        drop(pressure);
        assert!(
            matches!(grant_load(&ctx[i], 816), Err(EngError::MemoryPlan(msg)) if msg.contains("device-native"))
        );
        assert!(ResourceLedger::adopt_cuda_tier_receipt(&ctx[i], None, None, 0, 0).is_err());
        assert_eq!(allocations(), before);
        settled();
        for n in 1..=7 {
            FAIL_PUBLICATION.set(n);
            assert!(grant_load(&ctx[i], 0).is_err(), "load publication {n}");
            assert_eq!(FAIL_PUBLICATION.get(), 0);
            settled();
        }
        let arena = ctx[i].arena(&tensors(i)).unwrap();
        assert_eq!(headroom()[i], budget[i] - ARENAS[i]);
        drop(arena);
        settled();
    }
    for n in 1..=4 {
        FAIL_PUBLICATION.set(n);
        assert!(shards().is_err(), "shard publication {n}");
        assert_eq!(FAIL_PUBLICATION.get(), 0);
        settled();
    }
    let cards = shards().unwrap();
    for (i, shard) in cards.iter().enumerate() {
        assert_eq!(shard.arena().bytes() as u64, ARENAS[i]);
        assert_eq!(
            shard.tensor(0).unwrap().offset(),
            shard.tensor(1).unwrap().offset()
        );
        let mut word = [255; 4];
        shard
            .ring_word()
            .read_at(&group.streams[i], 0, &mut word)
            .unwrap();
        assert_eq!(word, [0; 4]);
    }
    let pressure = [0, 1].map(|i| reserve(i, DiscreteDevice, headroom()[i] - PAIR_BYTES[i]));
    let pin = ledgers[0]
        .try_pin_staging(PIN - RING_HOST - PAIR_SLOTS)
        .unwrap();
    let host_pressure = reserve(0, HostRam, host - PAIR_SLOTS);
    let loads = pair().expect("exact group and shared upload peak");
    assert_eq!(headroom(), [0; 2]);
    assert_eq!(ctx[0].live_owners().pinned, pinned);
    assert_eq!(ledgers[0].domain_headroom(HostRam), PAIR_SLOTS);
    drop((pressure, pin, host_pressure));
    let existing = headroom();
    let old = live_device_bytes();
    FAIL_PUBLICATION.set(13);
    assert!(pair().is_err());
    assert_eq!(FAIL_PUBLICATION.get(), 0);
    assert_eq!(headroom(), existing);
    assert_eq!(live_device_bytes(), old);
    for (i, set) in loads.iter().enumerate() {
        assert_eq!(set.physical_device_bytes() as u64, PAIR_BYTES[i]);
    }
    println!("LOAD_LIVE");
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "retire");
    let held_tables = rotary().unwrap();
    let held = headroom();
    let live = live_device_bytes();
    let result = ctx[0].capture(
        &group.streams[0],
        CapturePlan {
            pins: &[],
            holds: Vec::new(),
        },
        || {
            assert!(matches!(shards(), Err(EngError::BadRequest(_))));
            assert!(matches!(
                grant_load(&ctx[1], 0),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(pair(), Err(EngError::BadRequest(_))));
            FAIL_PUBLICATION.set(1);
            assert!(matches!(rotary(), Err(EngError::BadRequest(_))));
            assert_eq!(FAIL_PUBLICATION.replace(0), 1);
            drop((cards, loads, held_tables));
            assert_eq!(headroom(), held);
            assert_eq!(live_device_bytes(), live);
            Err::<(), _>(EngError::BadRequest("cancel load capture".into()))
        },
    );
    assert!(matches!(result, Err(EngError::BadRequest(msg)) if msg == "cancel load capture"));
    settled();
    eprintln!(
        "LOAD_SETTLED pair_rollbacks=13 replacement_rollback=true shared_peak=3072 raw_parity=true shard_rollbacks=4 upload_rollbacks=14 exact_peak=true bytes_match=true capture_retired=true empty_shard_refused=true transient_allocations=0"
    );
}

fn transport_under_grant(input: &mut impl Iterator<Item = std::io::Result<String>>, short: bool) {
    use crate::kernels::cuda::{allocation_probe::AllocationProbe, peer_ring::PeerTransportGroup};
    let admission = transport_admission(8);
    let open = |devices: &[usize]| {
        PeerTransportGroup::open(
            devices,
            &admission,
            RING_VALUES,
            uniform_routes(devices.len(), RingTransport::HostStaged),
            true,
            false,
            false,
        )
    };
    let probe = AllocationProbe::start();
    assert!(open(&[1, 0]).is_err());
    assert!(open(&[0, 0]).is_err());
    assert!(open(&[0]).is_err());
    if short {
        let Err(EngError::MemoryPlan(msg)) = open(&[0, 1]) else {
            panic!("short transport grant not refused")
        };
        assert!(
            msg.contains("peer ring staging") || msg.contains("pin"),
            "{msg}"
        );
        assert_eq!(live_device_bytes(), 0);
        probe.assert_no_allocation_since_checkpoint();
        println!("TRANSPORT_REFUSED {msg}");
        return;
    }
    assert_eq!(live_device_bytes(), 0);
    probe.assert_no_allocation_since_checkpoint();
    // Two claims, two workspace credits, seven ring publications, two workspace commits.
    crate::family::qwen::qwen36::cuda::start::check_worker_stack_refusal(&admission);
    assert_eq!(live_device_bytes(), 0);
    probe.assert_no_allocation_since_checkpoint();
    for publication in 1..=13 {
        FAIL_PUBLICATION.set(publication);
        assert!(
            open(&[0, 1]).is_err(),
            "transport publication {publication}"
        );
        assert_eq!(FAIL_PUBLICATION.get(), 0);
        assert_eq!(live_device_bytes(), 0);
    }
    let mut group = open(&[0, 1]).expect("transport should claim the complete worker set");
    let workspace = group.contexts[0].workspace_bytes() as u64;
    assert_eq!(workspace, admission.workspace_bytes().unwrap());
    assert_eq!(group.ledgers.len(), 2);
    for (ctx, ledger) in group.contexts.iter().zip(&group.ledgers) {
        assert_eq!(ctx.workspace_bytes() as u64, workspace);
        assert!(Arc::ptr_eq(&ResourceLedger::cuda_arc(ctx).unwrap(), ledger));
    }
    assert_eq!(
        live_device_bytes() as u64,
        2 * (workspace + ring_device_bytes())
    );
    group.reset_ring().unwrap();
    println!("TRANSPORT_LIVE {workspace}");
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "close");
    check_loads(&group, input);
    for (ctx, ledger) in group.contexts.iter().zip(&group.ledgers) {
        check_workspace_growth(ctx, ledger);
    }
    let ledgers = group.ledgers.clone();
    let other = group.contexts.pop().unwrap();
    let bytes = other.workspace_bytes();
    let before = live_device_bytes();
    let held = ledgers[1].domain_headroom(DiscreteDevice);
    let result = group.contexts[0].capture(
        &group.streams[0],
        CapturePlan {
            pins: &[],
            holds: Vec::new(),
        },
        || {
            drop(other);
            assert_eq!(live_device_bytes(), before);
            assert_eq!(ledgers[1].domain_headroom(DiscreteDevice), held);
            Err::<(), _>(EngError::BadRequest("cancel workspace capture".into()))
        },
    );
    assert!(matches!(result, Err(EngError::BadRequest(msg)) if msg == "cancel workspace capture"));
    assert_eq!(live_device_bytes(), before - bytes);
    assert_eq!(
        ledgers[1].domain_headroom(DiscreteDevice),
        held + bytes as u64
    );
    drop(group);
    assert_eq!(live_device_bytes(), 0);
    for ledger in &ledgers {
        assert!(matches!(
            ledger.domain_headroom(DiscreteDevice),
            6_291_456 | 8_388_608
        ));
    }
    assert_eq!(ledgers[0].domain_headroom(HostRam), PAGE + PIN);
    drop(ledgers[0].try_pin_staging(PIN).unwrap());
}

fn child() {
    let mut input = std::io::stdin().lock().lines();
    assert!(
        HostLedger::worker_grant_from_env().is_err(),
        "a scalar reader must refuse the array"
    );
    let action = input.next().unwrap().unwrap();
    if action == "startup" {
        return startup_child(&mut input);
    }
    let short = action == "short";
    transport_under_grant(&mut input, short);
    if short {
        return;
    }
    let mut contexts = [0, 1].map(|i| CudaContext::peer_storage_on(i).unwrap());
    let keys = contexts.each_ref().map(CudaContext::physical_device_key);
    assert!(ResourceLedger::cuda_arc(&contexts[0]).is_err());
    contexts.reverse();
    assert!(ResourceLedger::claim_cuda_worker_set(&contexts, HOST).is_err());
    contexts.reverse();
    let (ledgers, pin) = ResourceLedger::claim_cuda_worker_set(&contexts, HOST).unwrap();
    assert!(
        ResourceLedger::claim_cuda_worker_set(&contexts, HOST).is_err(),
        "live claim replay"
    );
    assert!(ResourceLedger::cuda_contexts_arc(&contexts).is_err());
    for i in 0..2 {
        let from_load = ResourceLedger::cuda_arc(&contexts[i]).unwrap();
        assert!(Arc::ptr_eq(&ledgers[i], &from_load));
        let (from_stepper, created) =
            ResourceLedger::shared_or_insert_for_device(&keys[i], || unreachable!()).unwrap();
        assert!(!created && Arc::ptr_eq(&ledgers[i], &from_stepper));
        from_stepper.check_stepper_worker_grant(&keys[i]).unwrap();
        assert!(
            from_stepper
                .check_stepper_worker_grant(&keys[1 - i])
                .is_err()
        );
    }
    assert_eq!(pin, PIN);
    let baseline = live_device_bytes();
    let states = [0, 1].map(|i| grow_under_grant(&contexts[i], MODES[i]));
    println!("STATE_LIVE");
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "retire");
    for (i, (old, grown)) in states.into_iter().enumerate() {
        let ctx = &contexts[i];
        let stream = ctx.stream().unwrap();
        let held = ledgers[i].domain_headroom(DiscreteDevice);
        let live = live_device_bytes();
        let bytes = old.layout().bytes().unwrap();
        let result = ctx.capture(
            &stream,
            CapturePlan {
                pins: &[],
                holds: Vec::new(),
            },
            || {
                drop(old);
                assert_eq!(live_device_bytes(), live);
                assert_eq!(ledgers[i].domain_headroom(DiscreteDevice), held);
                Err::<(), _>(EngError::BadRequest("cancel state capture".into()))
            },
        );
        assert!(matches!(result,Err(EngError::BadRequest(msg)) if msg=="cancel state capture"));
        assert_eq!(live_device_bytes(), live - bytes);
        assert_eq!(
            ledgers[i].domain_headroom(DiscreteDevice),
            held + bytes as u64
        );
        drop(grown);
    }
    assert_eq!(live_device_bytes(), baseline);
    let ring = ring_under_grant(&mut contexts, &ledgers);
    println!("RING_LIVE");
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "broadcast");
    broadcast_and_retire(ring, &contexts, &ledgers);
    assert_eq!(live_device_bytes(), baseline);
    let owners = [0, 1].map(|i| ledgers[i].register_owner(ResourceOwnerKind::Engine, "set worker"));
    let credits = [0, 1].map(|i| {
        let bytes = ledgers[i].domain_headroom(DiscreteDevice);
        assert!(matches!(bytes, 6_291_456 | 8_388_608));
        assert!(
            ledgers[i]
                .try_reserve(owners[i], DiscreteDevice, ExecutionWorkspace, bytes + 1)
                .is_err()
        );
        ledgers[i]
            .try_reserve(owners[i], DiscreteDevice, ExecutionWorkspace, bytes)
            .unwrap()
    });
    assert_eq!(ledgers[1].domain_headroom(HostRam), 0);
    let host = ledgers[0]
        .try_reserve(owners[0], HostRam, StagingBuffers, PAGE + pin)
        .unwrap();
    assert!(ledgers[0].try_pin_staging(pin + 1).is_err());
    assert!(ledgers[1].try_pin_staging(1).is_err());
    let pin_guard = ledgers[0].try_pin_staging(pin).unwrap();
    assert!(ledgers[0].try_pin_staging(1).is_err());
    let mut pageable = vec![0u8; PAGE as usize];
    let mut bounce = contexts
        .each_ref()
        .map(|ctx| ctx.pinned_buf(pin as usize / 2).unwrap());
    let buffers = [0, 1].map(|i| {
        contexts[i]
            .allocate(credits[i].reserved_bytes() as usize)
            .unwrap()
    });
    let actual = buffers.each_ref().map(|b| b.physical_device_bytes() as u64);
    assert_eq!(
        actual,
        credits.each_ref().map(LedgerReservation::reserved_bytes)
    );
    assert_eq!(bounce.iter().map(|b| b.len() as u64).sum::<u64>(), pin);
    let device_alloc = credits.map(LedgerReservation::commit);
    let host_alloc = host.commit();
    let streams = contexts.each_ref().map(|ctx| ctx.stream().unwrap());
    for i in 0..2 {
        let len = bounce[i].len();
        let buf = &buffers[i];
        pageable
            .as_chunks_mut::<4>()
            .0
            .fill((i as f32 + 1.).to_ne_bytes());
        bounce[i].write(0, &pageable).unwrap();
        let stream = &streams[i];
        let ctx = &contexts[i];
        ctx.copy_from_pinned(stream, &mut bounce[i], 0, buf.range(0, len).unwrap())
            .unwrap();
        ctx.row_scale(
            stream,
            RowScaleCall {
                x: buf.range(0, len).unwrap(),
                out: buf.range(len, len).unwrap(),
                scale: 2.,
                m: 1,
                n: len / 4,
            },
        )
        .unwrap();
        ctx.copy_to_pinned(stream, buf.range(len, len).unwrap(), &mut bounce[i], 0)
            .unwrap();
        assert!(bounce[i].is_pending());
    }
    println!(
        "SET_READY keys={keys:?} physical={actual:?} pageable={PAGE} pinned={pin} cuda_load_and_stepper_reuse=true state_capture_retired=true capture_admission_unchanged=true ring_broadcast_retired=true transport_publication_rollbacks=13 workspace_growth=true workspace_capture_retired=true"
    );
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "drain");
    for i in 0..2 {
        bounce[i].synchronize(&streams[i]).unwrap();
        bounce[i].read(0, &mut pageable).unwrap();
        let expected = ((i as f32 + 1.) * 2.).to_ne_bytes();
        assert!(pageable.as_chunks::<4>().0.iter().all(|w| *w == expected));
    }
    drop((bounce, pageable, buffers));
    drop(pin_guard);
    drop((host_alloc, device_alloc));
    println!("SET_DRAINED");
    std::io::stdout().flush().unwrap();
    assert_eq!(input.next().unwrap().unwrap(), "exit");
}

#[test]
#[ignore = "requires exactly two leased discrete GPU UUIDs"]
fn physical_worker_set_lifecycle() {
    if HostLedger::worker_grant_raw().unwrap().is_some() {
        return child();
    }
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    let uuids: [&str; 2] = visible.split(',').collect::<Vec<_>>().try_into().unwrap();
    assert_ne!(uuids[0], uuids[1]);
    let parent = CudaWorkerSet::discover(&[0, 1]).unwrap();
    let reverse = CudaWorkerSet::discover(&[1, 0]).unwrap();
    let keys = [0, 1].map(|i| parent.devices()[i].key.clone());
    assert_ne!(keys[0], keys[1]);
    for i in [0, 1] {
        assert_eq!(reverse.devices()[1 - i].key, keys[i]);
    }
    let dir = tempfile::tempdir().unwrap();
    let mut stages = [
        stage(dir.path(), &keys[0], 12 * MIB, 8 * MIB, HOST),
        stage(dir.path(), &keys[1], 8 * MIB, 6 * MIB, HOST),
    ];
    for (a, b, page, pin) in [
        (8 * MIB, 8 * MIB + 1, PAGE, PIN),
        (12 * MIB + 1, 6 * MIB, PAGE, PIN),
        (8 * MIB, 6 * MIB, HOST - PIN + 1, PIN),
        (8 * MIB, 6 * MIB, PAGE, PIN + 1),
    ] {
        stages[0].bytes = a;
        stages[1].bytes = b;
        let err = ResourceLedger::try_reserve_worker_set(&stages, page, pin, PIN).unwrap_err();
        println!("SET_REFUSED {err:?}");
        assert_eq!(stages[0].ledger.domain_headroom(HostRam), HOST);
        for s in &stages {
            assert_eq!(s.ledger.next_grant_id(), 1);
        }
    }
    assert!(device_present(TEST));
    check_startup(&keys, &parent);
    check_startup(&[keys[1].clone(), keys[0].clone()], &reverse);
    let demand = transport_admission(8).workspace_bytes().unwrap() + ring_device_bytes();
    for (arm, a, b, page, pin) in [
        ("lead", demand - 1, 6 * MIB, PAGE, PIN),
        ("second", 8 * MIB, demand - 1, PAGE, PIN),
        ("pin", 8 * MIB, 6 * MIB, PAGE, RING_HOST - 1),
        ("host", 8 * MIB, 6 * MIB, 0, RING_HOST - 1),
    ] {
        stages[0].bytes = a;
        stages[1].bytes = b;
        let grants = ResourceLedger::try_reserve_worker_set(&stages, page, pin, PIN).unwrap();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([TEST, "--ignored", "--test-threads=1", "--nocapture"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut process = WorkerProcess::spawn(&mut cmd, grants).unwrap();
        let worker = &mut process.child;
        writeln!(worker.stdin.take().unwrap(), "short").unwrap();
        let output = BufReader::new(worker.stdout.take().unwrap())
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(worker.wait().unwrap().success());
        let reason = output
            .iter()
            .find(|l| l.contains("TRANSPORT_REFUSED"))
            .expect("missing transport refusal");
        let expected = match arm {
            "host" => "domain=host_ram",
            "pin" => "worker set pin headroom",
            _ => "domain=discrete_device",
        };
        assert!(reason.contains(expected), "{reason}");
        drop(process);
        println!("TRANSPORT_SHORT arm={arm} zero_allocations=true {reason}");
    }
    stages[0].bytes = 8 * MIB;
    stages[1].bytes = 6 * MIB;
    for mode in ["orphan", "terminate", "retry"] {
        if mode == "terminate" {
            stages.reverse();
        }
        let grants = ResourceLedger::try_reserve_worker_set(&stages, PAGE, PIN, PIN).unwrap();
        let ids = grants
            .iter()
            .map(|g| (g.parent_instance_id(), g.grant_id()))
            .collect::<Vec<_>>();
        let order = if mode == "orphan" {
            visible.clone()
        } else {
            format!("{},{}", uuids[1], uuids[0])
        };
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([TEST, "--ignored", "--test-threads=1", "--nocapture"])
            .env("CUDA_VISIBLE_DEVICES", &order)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut process = WorkerProcess::spawn(&mut cmd, grants).unwrap();
        let worker = &mut process.child;
        let mut stdin = worker.stdin.take().unwrap();
        writeln!(stdin, "full").unwrap();
        let mut lines = BufReader::new(worker.stdout.take().unwrap())
            .lines()
            .map(Result::unwrap);
        let reader = HostPhysicalBridge::new(
            dir.path().into(),
            std::process::id(),
            None,
            CrossProcessTopologyKind::Discrete,
        );
        let snapshot = || {
            reader
                .snapshot_peers_locked(&reader.lock_exclusive().unwrap())
                .unwrap()
        };
        let ready = lines
            .find(|l| l.contains("TRANSPORT_LIVE "))
            .expect("child did not open transport");
        let workspace: u64 = ready.split_whitespace().last().unwrap().parse().unwrap();
        let live = snapshot();
        for (i, s) in stages.iter().enumerate() {
            let record = live
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            let host = if i == 0 { RING_HOST } else { 0 };
            let device = workspace + ring_device_bytes();
            assert_eq!(record.device_key.as_ref(), Some(&s.key));
            assert_eq!(record.state.healthy_backed_bytes, [device, host, 0, 0]);
            assert_eq!(record.state.pinned_host_bytes, host);
            assert_eq!(record.state.outstanding_credits, [0; 4]);
            println!(
                "TRANSPORT_LIVE mode={mode} key={} workspace={workspace} device={device} host={host}",
                s.key
            );
        }
        writeln!(stdin, "close").unwrap();
        assert!(
            lines.any(|l| l.contains("LOAD_LIVE")),
            "missing funded loads"
        );
        let loaded = snapshot();
        for (i, s) in stages.iter().enumerate() {
            let record = loaded
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            let device = workspace + ring_device_bytes() + ARENAS[i] + 4 + PAIR_BYTES[i];
            let host = if i == 0 { RING_HOST } else { 0 };
            assert_eq!(record.device_key.as_ref(), Some(&s.key));
            assert_eq!(record.state.healthy_backed_bytes, [device, host, 0, 0]);
            assert_eq!(record.state.pinned_host_bytes, host);
            assert_eq!(record.state.outstanding_credits, [0; 4]);
            println!(
                "LOAD_LIVE mode={mode} key={} arena={} status=4 weights={} device={device} host={host}",
                s.key, ARENAS[i], PAIR_BYTES[i]
            );
        }
        writeln!(stdin, "retire").unwrap();
        assert!(
            lines.any(|l| l.contains("STATE_LIVE")),
            "child did not publish state"
        );
        let peak = snapshot();
        for (i, s) in stages.iter().enumerate() {
            let record = peak
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            let bytes = state_peak(MODES[i]);
            assert_eq!(record.device_key.as_ref(), Some(&s.key));
            assert_eq!(record.state.healthy_backed_bytes, [bytes, 0, 0, 0]);
            assert_eq!(record.state.outstanding_credits, [0; 4]);
            println!(
                "STATE_LIVE mode={mode} key={} kv={:?} backing={bytes} shortage_refused=true publish_rollback=true prefix_preserved=true",
                s.key, MODES[i]
            );
        }
        writeln!(stdin, "retire").unwrap();
        assert!(
            lines.any(|l| l.contains("RING_LIVE")),
            "child did not publish ring"
        );
        let live = snapshot();
        for (i, s) in stages.iter().enumerate() {
            let record = live
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            let host = if i == 0 { RING_HOST } else { 0 };
            let device = ring_device_bytes();
            assert_eq!(record.device_key.as_ref(), Some(&s.key));
            assert_eq!(record.state.healthy_backed_bytes, [device, host, 0, 0]);
            assert_eq!(record.state.pinned_host_bytes, host);
            assert_eq!(record.state.outstanding_credits, [0; 4]);
            println!(
                "RING_LIVE mode={mode} key={} device={device} host={host} pin={host} publication_rollbacks=7",
                s.key
            );
        }
        writeln!(stdin, "broadcast").unwrap();
        let ready = lines
            .find(|l| l.contains("SET_READY"))
            .expect("child did not publish");
        println!("mode={mode} pid={} order={order} {ready}", worker.id());
        let live = snapshot();
        for (i, s) in stages.iter().enumerate() {
            let record = live
                .peers
                .iter()
                .find(|p| p.pid == worker.id() && p.state.claim_grant == Some(ids[i]))
                .unwrap();
            assert_eq!(record.device_key.as_ref(), Some(&s.key));
            assert_eq!(
                record.state.healthy_backed_bytes,
                [s.bytes, if i == 0 { PAGE + PIN } else { 0 }, 0, 0]
            );
            assert_eq!(record.state.pinned_host_bytes, if i == 0 { PIN } else { 0 });
            assert_eq!(record.state.outstanding_credits, [0; 4]);
            assert_eq!(s.ledger.domain_headroom(HostRam), HOST - PAGE - PIN);
            assert_eq!(
                s.ledger.domain_headroom(DiscreteDevice),
                s.ledger.accelerator_budget_bytes() - s.bytes
            );
            println!("SET_LIVE {:?}", record);
        }
        if mode == "terminate" {
            worker.kill().unwrap();
            assert!(!worker.wait().unwrap().success());
            assert_eq!(snapshot().peers.len(), 2);
            assert_eq!(stages[0].ledger.domain_headroom(HostRam), HOST - PAGE - PIN);
        } else {
            if mode == "orphan" {
                process.detach_grants_for_orphan_test();
            }
            let worker = &mut process.child;
            assert_eq!(stages[1].ledger.domain_headroom(HostRam), HOST - PAGE - PIN);
            for s in &stages {
                assert_eq!(
                    s.ledger.domain_headroom(DiscreteDevice),
                    s.ledger.accelerator_budget_bytes() - s.bytes
                );
            }
            // The parent can disappear before its child drains. A new 1-byte pin
            // must still be refused even though both device and host pools have slack.
            let probe = stages.each_ref().map(|s| StageDemand {
                ledger: Arc::clone(&s.ledger),
                owner: s.owner,
                key: s.key.clone(),
                bytes: 1,
                free_floor: 0,
            });
            let denied = ResourceLedger::try_reserve_worker_set(&probe, 0, 1, PIN).unwrap_err();
            assert!(denied.describe().contains("pin headroom"));
            writeln!(stdin, "drain").unwrap();
            assert!(lines.any(|l| l.contains("SET_DRAINED")));
            let drained = snapshot();
            let child_records: Vec<_> = drained
                .peers
                .iter()
                .filter(|p| p.pid == worker.id())
                .collect();
            assert_eq!(child_records.len(), 2);
            for record in child_records {
                assert_eq!(record.state.healthy_backed_bytes, [0; 4]);
                assert_eq!(record.state.pinned_host_bytes, 0);
                assert_eq!(record.state.outstanding_credits, [0; 4]);
            }
            if mode == "orphan" {
                drop(ResourceLedger::try_reserve_worker_set(&probe, 0, PIN, PIN).unwrap());
            }
            println!("SET_DRAINED mode={mode} child_alive=true pin_refused_before_drain=true");
            writeln!(stdin, "exit").unwrap();
            assert!(worker.wait().unwrap().success());
        }
        drop(process);
        assert_eq!(snapshot().peers.len(), 2);
        for s in &stages {
            assert_eq!(s.ledger.domain_headroom(HostRam), HOST);
            assert_eq!(
                s.ledger.domain_headroom(DiscreteDevice),
                s.ledger.accelerator_budget_bytes()
            );
        }
        println!("SET_SETTLED mode={mode}");
    }
    record_device_test_passed(TEST);
}
