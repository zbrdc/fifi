//! Numerical qualification trace (Dan, 2026-12-05): one token sequence on the CPU serial
//! path or on the CUDA path, writing per-position logits and per-visit state fingerprints so
//! the comparator can place the earliest divergence between residency configurations. The
//! sequence is the same file for every path, so token ids, positions, weights and numerical
//! configuration are matched by construction. Test-only tooling.

use super::CpuForward;
use std::{env, fs, path::Path};

fn number(name: &str, default: &str) -> usize {
    env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .parse()
        .unwrap_or_else(|err| panic!("{name}: {err}"))
}

fn flag(name: &str) -> bool {
    env::var(name).as_deref() == Ok("1")
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index as u32)
        .unwrap()
}

fn read_ids(path: &std::ffi::OsStr) -> Vec<u32> {
    fs::read_to_string(path)
        .unwrap()
        .split(',')
        .map(|value| value.trim().parse().unwrap())
        .collect()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn enable_device(model: &mut CpuForward) -> bool {
    if !flag("FIFI_NUMERICAL_TRACE_CUDA") {
        return false;
    }
    model.enable_cuda(0).unwrap();
    assert!(model.supports_grouped_prefill());
    true
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn enable_device(_model: &mut CpuForward) -> bool {
    assert!(
        !flag("FIFI_NUMERICAL_TRACE_CUDA"),
        "this build has no native-cuda feature"
    );
    false
}

/// Feeds the rows before the first logits position: one grouped prefill in `grouped` mode on
/// the device, else token by token.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn feed_head(model: &mut CpuForward, head: &[u32], mode: &str, device: bool) {
    if mode == "grouped" && device {
        assert!(head.len() >= 2, "a grouped prefill needs two or more rows");
        model.prefill_grouped(head).unwrap();
    } else {
        for &token in head {
            model.token(token, false).unwrap();
        }
    }
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn feed_head(model: &mut CpuForward, head: &[u32], _mode: &str, _device: bool) {
    for &token in head {
        model.token(token, false).unwrap();
    }
}

/// The routings as u32: `count`, then `visit position k margin ids...` for each, in routing
/// order (the margin as f32 bits).
fn route_bytes(routed: &[super::Routed]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(routed.len() as u32).to_le_bytes());
    for (layer, position, selected, margin) in routed {
        for value in [layer, position, &selected.len()] {
            out.extend_from_slice(&(*value as u32).to_le_bytes());
        }
        out.extend_from_slice(&margin.to_bits().to_le_bytes());
        for id in selected {
            out.extend_from_slice(&(*id as u32).to_le_bytes());
        }
    }
    out
}

fn write_rows(path: &Path, rows: &[impl AsRef<[f32]>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|row| row.as_ref().iter().flat_map(|value| value.to_le_bytes()))
        .collect();
    fs::write(path, bytes).unwrap();
}

#[test]
#[ignore = "tooling: set FIFI_NUMERICAL_TRACE_IN, FIFI_NUMERICAL_TRACE_OUT and FIFI_INKLING_MODEL_DIR; minutes per sequence"]
fn numerical_trace() {
    let input = env::var_os("FIFI_NUMERICAL_TRACE_IN").expect("token id file");
    let output = env::var_os("FIFI_NUMERICAL_TRACE_OUT").expect("output path prefix");
    let directory = env::var_os("FIFI_INKLING_MODEL_DIR").expect("Inkling GGUF directory");
    let tokens = read_ids(&input);
    let teacher = env::var_os("FIFI_NUMERICAL_TRACE_TEACHER")
        .map(|path| read_ids(&path))
        .unwrap_or_default();
    let prefix = number("FIFI_NUMERICAL_TRACE_PREFIX", "1");
    let generate = number("FIFI_NUMERICAL_TRACE_GENERATE", "0");
    let mode = env::var("FIFI_NUMERICAL_TRACE_MODE").unwrap_or_else(|_| "serial".into());
    assert!(
        (1..=tokens.len()).contains(&prefix),
        "the prefix is 1..=the sequence length"
    );
    assert!(
        mode == "serial" || mode == "grouped",
        "mode is serial or grouped"
    );
    // `serial` feeds the head token by token on the device kernels; the default groups it.
    let head_mode = env::var("FIFI_NUMERICAL_TRACE_HEAD").unwrap_or_default();
    assert!(
        head_mode.is_empty() || head_mode == "serial",
        "head is grouped or serial"
    );
    assert!(
        generate == 0 || teacher.is_empty(),
        "a teacher sequence replaces generation"
    );

    let mut model = CpuForward::open(
        Path::new(&directory),
        tokens.len() + generate.max(teacher.len()),
    )
    .unwrap();
    let device = enable_device(&mut model);
    let visits = model.state.len();
    assert!(visits > 0, "the model keeps a state per visit");
    // Taps keep the residual stream entering every visit and the final hidden state. A device-only
    // resident token admits no taps, so a tapped arm runs the host-orchestrated visits instead.
    let slots: Vec<usize> = model.visits.iter().map(|visit| visit.state_slot).collect();
    assert!(
        slots.iter().enumerate().all(|(index, slot)| index == *slot),
        "the visits own dense state slots"
    );
    model.taps = (0..=visits).collect();
    let hidden = model.hidden();
    let (head, _) = tokens.split_at(prefix - 1);
    feed_head(&mut model, head, &mode, device && head_mode != "serial");
    model.features.clear();

    // `ids` grows by the greedy picks when the path generates its own continuation; every
    // row's logits are kept for the positions from the prefix's last token on.
    // With a teacher file the arm is fed the reference's whole sequence and its own picks are
    // only recorded (`argmax`), so a comparison never ends at the first disagreeing token.
    let mut ids = tokens.clone();
    ids.extend(teacher.iter().copied());
    let mut generated = Vec::new();
    let mut rows = Vec::new();
    let mut fingerprints = Vec::new();
    let mut next = prefix - 1;
    while next < ids.len() {
        let logits = model.token(ids[next], true).unwrap().unwrap();
        next += 1;
        assert_eq!(model.position(), next);
        fingerprints.push(
            model
                .state
                .iter()
                .map(|visit| visit.parity_fingerprint())
                .collect::<Vec<_>>(),
        );
        if next == ids.len() && generated.len() < generate {
            let picked = argmax(&logits);
            generated.push(picked);
            ids.push(picked);
        }
        rows.push(logits);
    }

    // A device arm keeps its K/V rows in the device ring; one readback after the last token
    // gives every visit's rows without touching what the run computed.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    if device {
        model.materialize_resident().unwrap();
    }
    assert!(
        model.features.len() == rows.len()
            && model
                .features
                .iter()
                .all(|row| row.len() == (visits + 1) * hidden),
        "every emitted position carries its taps"
    );
    let residual: Vec<&[f32]> = model.features.iter().map(|row| row.as_ref()).collect();
    let visit_rows: Vec<(usize, Vec<[f32; 4]>)> = model
        .state
        .iter()
        .map(|visit| visit.parity_row_stats())
        .collect();
    assert!(
        visit_rows
            .iter()
            .all(|(first, rows)| *first + rows.len() == next),
        "every visit's rows end at the last position"
    );

    let vocab = model.vocab_size() as usize;
    assert!(rows.iter().all(|row| row.len() == vocab));
    let output = Path::new(&output);
    write_rows(&output.with_extension("logits"), &rows);
    write_rows(&output.with_extension("residual"), &residual);
    // The f64 decisions of the run sit beside the f32 ones when it records them.
    let routed = super::routed_take();
    fs::write(output.with_extension("routes"), route_bytes(&routed)).unwrap();
    let routed_f64 = super::routed_f64_take();
    if !routed_f64.is_empty() {
        fs::write(output.with_extension("routes64"), route_bytes(&routed_f64)).unwrap();
    }
    // The device decisions whose selected set differs from the host rule's on the same logits.
    let differs = super::device_rule_differs_take();
    if !differs.is_empty() {
        let lines: Vec<String> = differs
            .iter()
            .map(|(layer, position, rule, device)| {
                format!("{layer} {position} {rule:?} {device:?}")
            })
            .collect();
        fs::write(
            output.with_extension("routes-device-differs"),
            lines.join("\n"),
        )
        .unwrap();
    }
    let switches: std::collections::BTreeMap<String, String> = env::vars()
        .filter(|(name, _)| name.starts_with("FIFI_"))
        .collect();
    let meta = serde_json::json!({
        "model_dir": directory.to_string_lossy(),
        "mode": mode,
        "head": if head_mode == "serial" { "serial" } else { mode.as_str() },
        "device": device,
        "vocab": vocab,
        "visits": visits,
        "ids": tokens,
        "generated": generated,
        "emitted_from": prefix - 1,
        "positions": rows.len(),
        // Per emitted position, oldest tap first: the residual entering each visit, then the
        // final hidden state; `residual_hidden` values per tap.
        "residual_hidden": hidden,
        "residual_taps": visits + 1,
        "routes": routed.len(),
        "argmax": rows.iter().map(|row| argmax(row)).collect::<Vec<_>>(),
        "fingerprints": fingerprints
            .iter()
            .map(|row| row.iter().map(|value| format!("{value:016x}")).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        "switches": switches,
        // Per visit: the position of the oldest kept row and, oldest first, the L2 norm and
        // the maximum magnitude of the K row and of the V row.
        "visit_rows": visit_rows
            .iter()
            .map(|(first, rows)| serde_json::json!([first, rows]))
            .collect::<Vec<_>>(),
    });
    fs::write(
        output.with_extension("json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .unwrap();
    eprintln!(
        "numerical trace: mode {mode}, device {device}, {} positions, {visits} visits, {} generated, vocab {vocab}, {} visit rows read back, {} residual taps of width {hidden}, {} routings recorded, {} device decisions differ from the host rule",
        rows.len(),
        generated.len(),
        visit_rows.iter().map(|(_, rows)| rows.len()).sum::<usize>(),
        residual.len(),
        routed.len(),
        differs.len()
    );
}
