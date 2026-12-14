//! Development-only single-slot handoff. No HTTP route: an inherited pipe
//! drives the real scheduler before *and* after publication.
use super::*;
use crate::family::mem::{WorkerGrantSpec, resource_ledger::worker_set::assert_pair_records};
use crate::family::{executor::GenerationState, qwen::qwen36::cuda::paired_fixture as model};
use crate::kernels::cuda::{device_present, record_device_test_passed};
use crate::sched::{
    job::{Job, JobEvent},
    worker::{EngineNote, spawn_engine_noted},
};
use crate::server::supervisor::device_set::CudaWorkerSet;
use crate::tokenizer::{IncrementalDecoder, Tokenizer};
use std::io::{BufRead, BufReader, Write};
use std::sync::mpsc;

const TEST: &str = "physical_paired_residency_handoff";

// This executor has no disk tier. Only its exact zero-debt record is valid;
// never fill omitted fields with defaults to turn a partial write into success.
fn receipt_line(label: &str) -> String {
    let record = DrainOutcomeRecord {
        label: label.to_owned(),
        complete: true,
        ..Default::default()
    };
    format!(
        "{}{}",
        crate::family::kv_disk::DRAIN_OUTCOME_PREFIX,
        serde_json::to_string(&record).unwrap()
    )
}

pub(in crate::server::residency) fn read_receipt(
    path: &Path,
    instance: Option<&str>,
    exit_code: Option<i32>,
    forced_kill: bool,
) -> DrainOutcomeRecord {
    let mut record = instance
        .filter(|id| !id.is_empty())
        .and_then(|id| {
            let expected = receipt_line(id);
            let raw = std::fs::read_to_string(path).ok()?;
            if raw != expected {
                return None;
            }
            parse_drain_outcome_line(&raw)
        })
        .unwrap_or_default();
    record.exit_code = exit_code;
    record.forced_kill = forced_kill;
    record.timed_out = forced_kill;
    record.complete &= record.observed && exit_code == Some(0) && !forced_kill;
    record
}

#[test]
fn paired_drain_needs_exact_receipt_and_clean_exit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("receipt");
    let label = "123:plan";
    let id = Some(label);
    let clean = || read_receipt(&path, id, Some(0), false);
    assert!(!clean().complete);
    let line = receipt_line(label);
    for bad in [
        receipt_line("123:other"),
        line[..line.len() - 1].to_owned(),
        line.replace("\"unwritten\":0", "\"unwritten\":1"),
        format!(
            r#"{}{{"label":"123:plan","complete":true}}"#,
            crate::family::kv_disk::DRAIN_OUTCOME_PREFIX
        ),
    ] {
        std::fs::write(&path, bad).unwrap();
        assert!(!clean().complete);
    }
    std::fs::write(&path, line).unwrap();
    assert!(clean().complete);
    assert!(!read_receipt(&path, None, Some(0), false).complete);
    assert!(!read_receipt(&path, id, None, false).complete);
    assert!(!read_receipt(&path, id, Some(1), false).complete);
    assert!(!read_receipt(&path, id, Some(0), true).complete);
}

fn child() {
    let mut lines = std::io::stdin().lock().lines().map(Result::unwrap);
    let path = PathBuf::from(lines.next().unwrap());
    let hash = lines.next().unwrap();
    let expected = lines.next().unwrap();
    let receipt = PathBuf::from(lines.next().unwrap());
    let grants: Vec<WorkerGrantSpec> =
        serde_json::from_str(&HostLedger::worker_grant_raw().unwrap().unwrap()).unwrap();
    let (verified, loaded) = mpsc::channel();
    let (tx, rx) = mpsc::channel();
    let engine = spawn_engine_noted(
        8,
        Some(Box::new(move |note| tx.send(note).unwrap())),
        move |_| model::load(&path, (&hash, &expected), &grants, verified),
    )
    .unwrap();
    if let EngineNote::Failed(reason) = rx.recv().unwrap() {
        println!("PAIRED_JOB failed {reason}");
        std::io::stdout().flush().unwrap();
        let _ = engine.shutdown();
        return;
    }
    let identity = loaded.recv().unwrap();
    // The rig generates arbitrary token ids. Provide a valid byte-level
    // decoder over its whole vocabulary, without an external tokenizer.
    let vocab = (0..model::vocab())
        .map(|i| (format!("t{i}"), i))
        .collect::<std::collections::BTreeMap<_, _>>();
    let bytes = serde_json::to_vec(&json!({"version":"1.0","added_tokens":[],
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model":{"type":"BPE","vocab":vocab,"merges":[]}})).unwrap();
    let tokenizer = Tokenizer::from_bytes(&bytes).unwrap();
    while let Some(line) = lines.next() {
        if line == "drain" {
            let status = engine.shutdown();
            assert_eq!(status.state, crate::sched::worker::EngineState::Stopped);
            assert_eq!(status.failure, None);
            let record = receipt_line(&format!("{}:{identity}", std::process::id()));
            let dir = receipt.parent().unwrap();
            let mut temp = tempfile::NamedTempFile::new_in(dir).unwrap();
            temp.write_all(record.as_bytes()).unwrap();
            temp.as_file().sync_all().unwrap();
            temp.persist_noclobber(&receipt).unwrap();
            std::fs::File::open(dir).unwrap().sync_all().unwrap();
            return;
        }
        assert!(matches!(line.as_str(), "decode" | "cancel"));
        let gate = (line == "cancel").then(model::gate_next_decode);
        let generation =
            GenerationState::new(IncrementalDecoder::new(&tokenizer)).with_max_tokens(1);
        // Warmup stays within the initial physical rows. Only the leased
        // request crosses that boundary, before its held decode.
        let prompt = if gate.is_some() {
            vec![1, 2, 3, 4, 5, 6]
        } else {
            vec![1, 2, 3]
        };
        let (job, mut events) = Job::new(prompt, generation).unwrap();
        engine.handle().try_submit(job).unwrap();
        if let Some((reached, resume)) = gate {
            reached.recv_timeout(Duration::from_secs(30)).unwrap();
            println!("PAIRED_JOB active {identity}");
            std::io::stdout().flush().unwrap();
            assert_eq!(lines.next().as_deref(), Some("release"));
            events.cancel();
            resume.send(()).unwrap();
        }
        let mut cancelled = false;
        loop {
            match events.events.blocking_recv().expect("executor closed") {
                JobEvent::Started => (),
                JobEvent::Batch(batch) => {
                    cancelled |= matches!(
                        batch.finish,
                        Some(crate::tokenizer::DecodeFinish::Cancelled)
                    )
                }
                JobEvent::Finished(usage) => {
                    assert_eq!(cancelled, line == "cancel");
                    if cancelled {
                        assert_eq!(usage.completion_tokens, 0);
                        println!("PAIRED_JOB cancelled {identity}");
                        std::io::stdout().flush().unwrap();
                        break;
                    }
                    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (3, 1));
                    println!(
                        "PAIRED_JOB {} {} {identity} 3 1",
                        std::process::id(),
                        model::MODEL
                    );
                    std::io::stdout().flush().unwrap();
                    break;
                }
                error => panic!("paired job failed: {error:?}"),
            }
        }
    }
    let _ = engine.shutdown();
}

struct Candidate {
    identity: String,
    target: String,
    grants: Vec<WorkerGrantSpec>,
    worker: Arc<LiveWorker>,
    replies: mpsc::Receiver<String>,
}

fn decode(
    child: &mut std::process::Child,
    replies: &mpsc::Receiver<String>,
    model: &str,
    identity: &str,
) -> Result<(), String> {
    writeln!(child.stdin.as_mut().unwrap(), "decode").map_err(|e| e.to_string())?;
    let reply = replies
        .recv_timeout(Duration::from_secs(120))
        .map_err(|e| format!("no executor completion: {e}"))?;
    if reply != format!("PAIRED_JOB {} {} {identity} 3 1", child.id(), model::MODEL) {
        return Err(format!("invalid executor completion: {reply}"));
    }
    if model != model::MODEL {
        return Err("wrong model completion".into());
    }
    Ok(())
}

fn prepare(
    anchor: &str,
    spec: &ManagedSpec,
    directory: &Path,
    pin_limit: u64,
) -> Result<Candidate, String> {
    let order = spec
        .engine
        .qwen36
        .as_ref()
        .unwrap()
        .cuda_devices
        .as_ref()
        .unwrap()
        .iter()
        .map(|&v| v as usize)
        .collect::<Vec<_>>();
    let set = CudaWorkerSet::discover(&order).map_err(|e| e.describe())?;
    let keys = set
        .devices()
        .iter()
        .map(|v| v.key.clone())
        .collect::<Vec<_>>();
    let plan = model::plan(&spec.model_dir, &keys).map_err(|e| e.describe())?;
    eprintln!(
        "MODEL_PLAN keys={keys:?} peak={:?} pin={}",
        plan.devices().iter().map(|d| d.peak).collect::<Vec<_>>(),
        plan.pinned_bytes()
    );
    let admitted = set
        .reserve(&plan, directory, pin_limit)
        .map_err(|e| e.describe())?;
    let grants = admitted
        .grants()
        .iter()
        .map(|grant| grant.worker_grant_spec())
        .collect::<Vec<_>>();
    let identity = model::identity(anchor, &plan, &grants);
    let mut pending = admitted.spawn(
        Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--ignored", "--test-threads=1", "--nocapture"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped()),
    )?;
    let child = pending.child();
    let stdout = child.stdout.take().unwrap();
    let (tx, replies) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(pos) = line.find("PAIRED_JOB ")
                && tx.send(line[pos..].to_owned()).is_err()
            {
                break;
            }
        }
    });
    let receipt = directory.join(format!("drain-{identity}"));
    writeln!(
        child.stdin.as_mut().unwrap(),
        "{}\n{anchor}\n{identity}\n{}",
        spec.model_dir.display(),
        receipt.display()
    )
    .map_err(|e| e.to_string())?;
    let pid = child.id();
    let completion = decode(child, &replies, &spec.model, &identity);
    if let Err(error) = completion {
        drop(pending);
        assert_pair_records(&grants, pid, false);
        if error.contains("paired payload mismatch") {
            println!("SLOT_IDENTITY_REFUSED pid={pid} released=true reason={error}");
            return Err(error);
        }
        println!("SLOT_REJECTED pid={pid} both_grants_released=true");
        return Err(error);
    }
    assert_pair_records(&grants, pid, true);
    let process = pending.publish().map_err(|e| e.describe())?;
    let worker = Arc::new(LiveWorker {
        id: spec.id.clone(),
        model: spec.model.clone(),
        addr: String::new(),
        key: String::new(),
        context_limit: spec.context_limit,
        instance_id: Some(format!("{}:{identity}", process.child.id())),
        degradation: None,
        accounting: None,
        process: Mutex::new(Some(process)),
        config_path: PathBuf::new(),
        paired_receipt: Some(receipt),
        drain_outcome: Default::default(),
    });
    Ok(Candidate {
        identity,
        target: spec.worker_config_json.clone(),
        worker,
        replies,
        grants,
    })
}

// No speculative victim credit. Admission and model warmup happen while
// the original worker remains available. A lease can race either phase.
fn commit(
    manager: &Arc<ResidencyManager>,
    victim: &Arc<LiveWorker>,
    candidate: &Candidate,
    _switch: &tokio::sync::MutexGuard<'_, ()>,
) -> Result<ResidentLease, String> {
    let worker = &candidate.worker;
    let mut inner = manager.inner.lock().unwrap_or_else(poison);
    let target = inner
        .slots
        .iter()
        .position(|s| {
            s.spec.id == worker.id
                && s.spec.model == worker.model
                && s.spec.worker_config_json == candidate.target
                && matches!(s.phase, SlotPhase::Dormant)
                && s.inflight == 0
        })
        .ok_or("target changed")?;
    let old = inner
        .slots
        .iter()
        .position(|s| {
            matches!(&s.phase,SlotPhase::Resident(w) if Arc::ptr_eq(w,victim)) && s.inflight == 0
        })
        .ok_or("victim changed or leased")?;
    if !worker.instance_id.as_ref().is_some_and(|id| {
        id.split_once(':')
            .is_some_and(|(_, v)| v == candidate.identity)
    }) {
        return Err("candidate admission changed".into());
    }
    if !worker.is_alive() {
        return Err("candidate exited".into());
    }
    let slot = &mut inner.slots[old];
    slot.phase = SlotPhase::Dormant;
    let grants = slot.worker_grant.take();
    let backing = std::mem::take(&mut slot.resident_allocs);
    inner.use_seq += 1;
    let seq = inner.use_seq;
    let slot = &mut inner.slots[target];
    slot.phase = SlotPhase::Resident(worker.clone());
    slot.load_count += 1;
    slot.inflight = 1;
    slot.last_used_seq = seq;
    drop(inner);
    victim.graceful_stop(Duration::from_secs(manager.policy.drain_timeout_secs));
    drop((grants, backing));
    Ok(ResidentLease {
        manager: manager.clone(),
        engine_id: worker.id.clone(),
        worker: worker.clone(),
    })
}

#[test]
#[ignore = "needs a coordinated physical CUDA pair"]
fn physical_paired_residency_handoff() {
    if HostLedger::worker_grant_raw().unwrap().is_some() {
        return child();
    }
    assert!(device_present(TEST));
    let checkpoint = model::checkpoint().unwrap();
    let anchor = model::anchor(checkpoint.path()).unwrap();
    eprintln!("PAIRED_SHA256 {anchor}");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for order in [[0, 1], [1, 0]] {
        let dir = tempfile::tempdir().unwrap();
        let vram = dir.path().join("vram");
        let ledger = dir.path().join("ledger");
        let script =
            write_vram_tracked_mock_worker(dir.path(), &vram, r#"{"resident":512}"#, None, None);
        let path = dir.path().join("front.json");
        std::fs::write(&path,json!({"listen":"127.0.0.1:0","api_key_env":"ENGINESRV_KEY","residency":{"max_resident":1},"engines":[
            {"id":"resident","family":"fake","model_dir":dir.path(),"tokenizer_dir":dir.path()},
            {"id":"paired","model":model::MODEL,"family":"qwen3_6_35b_a3b","model_dir":checkpoint.path(),"tokenizer_dir":dir.path(),"qwen36":{"cuda_devices":order,"capture":false}}
        ]}).to_string()).unwrap();
        let config = Config::from_file(&path).unwrap();
        let manager = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &config,
                config.residency.clone().unwrap(),
                Some(script),
                make_vram_dir_probe(vram, 1000, 24576),
                ledger.clone(),
            )
            .unwrap(),
        );
        let victim = runtime
            .block_on(manager.ensure_resident("resident"))
            .unwrap()
            .worker
            .clone();
        let switch = manager.switch_lock.blocking_lock();
        let spec = manager
            .inner
            .lock()
            .unwrap()
            .slots
            .iter()
            .find(|s| s.spec.id == "paired")
            .unwrap()
            .spec
            .clone();
        let unchanged = || {
            assert!(Arc::ptr_eq(
                &manager.try_lease_resident("resident").unwrap().worker,
                &victim
            ));
            assert!(manager.try_lease_resident("paired").is_none());
        };
        let refusal = prepare(&anchor, &spec, &ledger, 0)
            .err()
            .expect("missing pin refusal");
        assert!(refusal.contains("pin headroom"), "{refusal}");
        unchanged();
        let limit = 192 << 20;
        // A valid header and unchanged model name must not authenticate a changed payload.
        if order == [0, 1] {
            use std::os::unix::fs::FileExt;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(checkpoint.path().join("session.gguf"))
                .unwrap();
            let at = file.metadata().unwrap().len() - 1;
            let mut byte = [0];
            file.read_exact_at(&mut byte, at).unwrap();
            file.write_all_at(&[byte[0] ^ 1], at).unwrap();
            let refusal = prepare(&anchor, &spec, &ledger, limit)
                .err()
                .expect("changed payload accepted");
            file.write_all_at(&byte, at).unwrap();
            assert!(refusal.contains("paired payload mismatch"), "{refusal}");
            unchanged();
        }
        let mut wrong = spec.clone();
        wrong.model.push_str("-wrong");
        let refusal = prepare(&anchor, &wrong, &ledger, limit)
            .err()
            .expect("wrong model accepted");
        assert_eq!(refusal, "wrong model completion");
        unchanged();
        let mut candidate = prepare(&anchor, &spec, &ledger, limit).unwrap();
        let admitted = std::mem::take(&mut candidate.identity);
        assert_eq!(
            commit(&manager, &victim, &candidate, &switch)
                .err()
                .unwrap(),
            "candidate admission changed"
        );
        candidate.identity = admitted;
        unchanged();
        println!("SLOT_PLAN_REFUSED victim_preserved=true");
        let concurrent = manager.try_lease_resident("resident").unwrap();
        assert_eq!(
            commit(&manager, &victim, &candidate, &switch)
                .err()
                .unwrap(),
            "victim changed or leased"
        );
        drop(concurrent);
        unchanged();
        let lease = commit(&manager, &victim, &candidate, &switch).unwrap();
        drop(switch);
        assert!(!victim.is_alive());
        assert!(manager.try_lease_resident("resident").is_none());
        let fresh = runtime.block_on(manager.ensure_resident("paired")).unwrap();
        assert!(Arc::ptr_eq(&lease.worker, &fresh.worker));
        let Candidate {
            worker,
            replies,
            grants,
            identity,
            ..
        } = candidate;
        let receipt = worker.paired_receipt.clone().unwrap();
        let result = worker.drain_outcome.clone();
        drop(worker);
        let pid = {
            let mut guard = fresh.worker.process.lock().unwrap();
            let child = &mut guard.as_mut().unwrap().child;
            assert_pair_records(&grants, child.id(), true);
            writeln!(child.stdin.as_mut().unwrap(), "cancel").unwrap();
            assert_eq!(
                replies.recv_timeout(Duration::from_secs(45)).unwrap(),
                format!("PAIRED_JOB active {identity}")
            );
            assert_pair_records(&grants, child.id(), true);
            writeln!(child.stdin.as_mut().unwrap(), "release").unwrap();
            assert_eq!(
                replies.recv_timeout(Duration::from_secs(45)).unwrap(),
                format!("PAIRED_JOB cancelled {identity}")
            );
            assert_pair_records(&grants, child.id(), true);
            decode(child, &replies, &fresh.worker.model, &identity).unwrap();
            assert_pair_records(&grants, child.id(), true);
            child.id()
        };
        drop((fresh, lease));
        assert_pair_records(&grants, pid, true);
        assert!(!receipt.exists());
        manager.stop_all();
        let record = result.lock().unwrap().clone().unwrap();
        assert!(
            record.observed && record.complete && !record.forced_kill,
            "{record:?}"
        );
        assert_eq!(record.exit_code, Some(0));
        assert_eq!(record.label, format!("{pid}:{identity}"));
        let raw = std::fs::read_to_string(receipt).unwrap();
        assert_eq!(parse_drain_outcome_line(&raw).unwrap().label, record.label);
        println!("SLOT_REAP {}", serde_json::to_string(&record).unwrap());
        println!("SLOT_DRAIN active=true cancelled=true resumed=true {raw}");
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
        assert_pair_records(&grants, pid, false);
        println!("SLOT_GRANTS pid={pid} lease=true idle=true released=true");
        println!(
            "SLOT_SETTLED order={order:?} pin_refused=true wrong_model_refused=true leased_refused=true decoded_after_lease=true reaped=true"
        );
    }
    record_device_test_passed(TEST);
}
