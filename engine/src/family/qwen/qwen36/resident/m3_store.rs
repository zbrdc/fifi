//! Shared pure-host storage of the M3 harness (registration v5). It holds the frozen layout with
//! sha verification against the REGISTERED constants. It also holds the per-window sidecar chunk
//! and the compare step that feeds `m3_quality::Comparison::evaluate`.
//!
//! No device types live here. The CUDA leg (`cuda::m3_run`) writes sidecars through this module,
//! and `m3_compare` runs on any host from two sidecar sets. The sidecar chunk has three parts: a
//! 67-byte header, one record per scored position, and a trailing digest. The header holds magic
//! `M3R\x02`, window, lo, score_lo, hi, and n_rows as u64s. It also holds the 3-byte arm id (gguf,
//! kv-q8, chunked) and the 20-byte git build sha. Each scored position holds
//! `(logprob_true f32, top1_correct u8, top1_id u32)`. The trailing sha256 covers everything
//! before it, so every chunk self-describes the arm and build that produced it.

use super::m3_quality::{ArmRowsRef, PositionRow, Registration, SpanRow, score};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Proven constants of the pinned model (see cuda::m3_run): the bootstrap
/// seed and draw count are the frozen registration numbers.
const N_CLUSTERS: u32 = 1_526;
const DRAWS: usize = 10_000;
const SEED: u64 = 20_261_031;

/// Registered digests and counts of the frozen v5 layout (registration
/// §1). A layout whose digests differ aborts the harness: these are the
/// numbers the review signed off on.
const LAYOUT_SHA: &str = "86030447e2b4298e8eb383edeb4d58bfca2076663090f4c339dd8b4e7e268683";
const IDS_SHA: &str = "d904346c1c6fa5b91d48c441bada957f651394894bf152a33ea64df9c7f7b2a7";
const CLUSTERS_SHA: &str = "4a03ae50343c2072c43c3e880b548ca7f8bb574550d3f6457c146c5e8bb8030a";
const N_WINDOWS: usize = 58;
const N_RETRIEVAL: usize = 174;
const N_COPY: usize = 387;

/// Python `json.dumps(value, sort_keys=True)` byte-for-byte, for the
/// layout document: keys sorted, ", " item and ": " key separators, ints,
/// bools, null and ASCII-escaped strings only. A float aborts loudly (the
/// canonical writer covers the layout's int-only schema) instead of
/// hashing to a wrong recipe silently.
fn python_recipe(v: &Value) -> Result<String, String> {
    let esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{08}' => out.push_str("\\b"),
                '\t' => out.push_str("\\t"),
                '\n' => out.push_str("\\n"),
                '\u{0c}' => out.push_str("\\f"),
                '\r' => out.push_str("\\r"),
                c if (c as u32) < 0x20 || (c as u32) >= 0x7f => {
                    let cp = c as u32;
                    if cp <= 0xffff {
                        out.push_str(&format!("\\u{cp:04x}"));
                    } else {
                        let s = cp - 0x1_0000;
                        out.push_str(&format!(
                            "\\u{:04x}\\u{:04x}",
                            0xd800 + (s >> 10),
                            0xdc00 + (s & 0x3ff)
                        ));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };
    Ok(match v {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => {
            if n.as_u64().is_none() && n.as_i64().is_none() {
                return Err(err(
                    "the recipe carries a float; canonical writer covers ints",
                ));
            }
            n.to_string()
        }
        Value::String(s) => esc(s),
        Value::Array(a) => {
            let parts = a.iter().map(python_recipe).collect::<Result<Vec<_>, _>>()?;
            format!("[{}]", parts.join(", "))
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            let parts = keys
                .into_iter()
                .map(|k| Ok::<_, String>(format!("{}: {}", esc(k), python_recipe(&o[k])?)))
                .collect::<Result<Vec<_>, _>>()?;
            format!("{{{}}}", parts.join(", "))
        }
    })
}

fn err(text: &str) -> String {
    format!("m3 store: {text}")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The frozen layout: ids, per-id document cluster, window geometry, and
/// probe spans (kind-split: retrieval vs copy).
pub(in super::super) struct Layout {
    pub(in super::super) ids: Vec<u32>,
    pub(in super::super) clusters: Vec<u16>,
    /// (lo, score_lo, hi) per window.
    pub(in super::super) windows: Vec<(usize, usize, usize)>,
    /// (span_lo, span_hi, cluster, is_copy).
    pub(in super::super) probes: Vec<(usize, usize, u32, bool)>,
}

fn u64_of(v: &Value, key: &str) -> Result<u64, String> {
    v[key]
        .as_u64()
        .ok_or_else(|| err(&format!("{key} is not a u64")))
}

/// Loads the layout directory and re-verifies every registered digest the way check_v4.py does. It
/// verifies the layout sha recipe, and the ids and cluster bins against the layout's own fields.
pub(in super::super) fn load_layout(dir: &Path) -> Result<Layout, String> {
    let text = std::fs::read_to_string(dir.join("m3_layout_v5.json"))
        .map_err(|e| err(&format!("the layout json does not read: {e}")))?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| err(&format!("layout json: {e}")))?;
    let mut recipe = doc.clone();
    recipe
        .as_object_mut()
        .ok_or_else(|| err("layout is not an object"))?
        .remove("layout_sha256");
    let recipe = python_recipe(&recipe)?;
    if sha256_hex(recipe.as_bytes()) != doc["layout_sha256"].as_str().unwrap_or("") {
        return Err(err("the layout sha recipe does not reproduce"));
    }
    let ids_bin = std::fs::read(dir.join("m3_corpus_ids_v5.bin"))
        .map_err(|e| err(&format!("the ids bin does not read: {e}")))?;
    if sha256_hex(&ids_bin) != doc["ids_sha256"].as_str().unwrap_or("") {
        return Err(err("the ids bin sha does not match the layout"));
    }
    let cluster_bin = std::fs::read(dir.join("m3_pos_clusters_v5.bin"))
        .map_err(|e| err(&format!("the cluster bin does not read: {e}")))?;
    if sha256_hex(&cluster_bin) != doc["pos_clusters_sha256"].as_str().unwrap_or("") {
        return Err(err("the cluster bin sha does not match the layout"));
    }
    for (name, got, want) in [
        (
            "layout_sha256",
            doc["layout_sha256"].as_str().unwrap_or(""),
            LAYOUT_SHA,
        ),
        (
            "ids_sha256",
            doc["ids_sha256"].as_str().unwrap_or(""),
            IDS_SHA,
        ),
        (
            "pos_clusters_sha256",
            doc["pos_clusters_sha256"].as_str().unwrap_or(""),
            CLUSTERS_SHA,
        ),
    ] {
        if got != want {
            return Err(err(&format!(
                "{name} {got} is not the REGISTERED digest {want}"
            )));
        }
    }
    let n = u64_of(&doc, "n_ids")? as usize;
    if ids_bin.len() != n * 4 || cluster_bin.len() != n * 2 {
        return Err(err("a bin length disagrees with n_ids"));
    }
    let ids: Vec<u32> = ids_bin
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let clusters: Vec<u16> = cluster_bin
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let windows = doc["windows"]
        .as_array()
        .ok_or_else(|| err("windows is not an array"))?
        .iter()
        .map(|w| {
            Ok::<_, String>((
                u64_of(w, "lo")? as usize,
                u64_of(w, "score_lo")? as usize,
                u64_of(w, "hi")? as usize,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut probes = Vec::new();
    for (key, is_copy) in [("retrieval_probes", false), ("copy_probes", true)] {
        for p in doc[key].as_array().ok_or_else(|| err(key))? {
            let span = p["span_ids"]
                .as_array()
                .ok_or_else(|| err("span_ids is not an array"))?;
            probes.push((
                span.first()
                    .and_then(Value::as_u64)
                    .ok_or_else(|| err("span_ids[0] is not a u64"))? as usize,
                span.get(1)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| err("span_ids[1] is not a u64"))? as usize,
                u64_of(p, "doc")? as u32,
                is_copy,
            ));
        }
    }
    let counts = (
        probes.iter().filter(|p| !p.3).count(),
        probes.iter().filter(|p| p.3).count(),
    );
    if windows.len() != N_WINDOWS || counts != (N_RETRIEVAL, N_COPY) {
        return Err(err(&format!(
            "windows/retrieval/copy = {}/{}/{} are not the REGISTERED \
             {N_WINDOWS}/{N_RETRIEVAL}/{N_COPY}",
            windows.len(),
            counts.0,
            counts.1
        )));
    }
    Ok(Layout {
        ids,
        clusters,
        windows,
        probes,
    })
}

/// One scored row as stored: logprob f32, argmax-correct flag, argmax id.
pub(in super::super) type Row = (f32, bool, u32);

/// The registered digests, for the leg's arm manifest.
pub(in super::super) fn registered_layout_sha() -> &'static str {
    LAYOUT_SHA
}

pub(in super::super) fn registered_ids_sha() -> &'static str {
    IDS_SHA
}

/// The sidecar bytes of one window: header + rows + trailing sha256.
pub(in super::super) fn sidecar_bytes(
    window: usize,
    (lo, score_lo, hi): (usize, usize, usize),
    arm: [u8; 3],
    build_sha: [u8; 20],
    rows: &[Row],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(67 + rows.len() * 9 + 32);
    out.extend_from_slice(b"M3R\x02");
    for field in [
        window as u64,
        lo as u64,
        score_lo as u64,
        hi as u64,
        rows.len() as u64,
    ] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    out.extend_from_slice(&arm);
    out.extend_from_slice(&build_sha);
    for (logprob, correct, top1) in rows {
        out.extend_from_slice(&logprob.to_le_bytes());
        out.push(u8::from(*correct));
        out.extend_from_slice(&top1.to_le_bytes());
    }
    out.extend_from_slice(&Sha256::digest(&out));
    out
}

/// The chunk's arm identity: the 3-byte arm id and the 20-byte git build
/// sha it was produced from.
pub(in super::super) type ArmIdentity = ([u8; 3], [u8; 20]);

/// Reads and verifies one window chunk: sha over the body, header geometry
/// against the layout, then the arm id and build sha it carries. Returns
/// the rows in target order with the chunk's arm identity.
pub(in super::super) fn read_sidecar(
    path: &Path,
    window: usize,
    want: (usize, usize, usize),
) -> Result<(Vec<Row>, ArmIdentity), String> {
    let bytes = std::fs::read(path).map_err(|e| err(&format!("{}: {e}", path.display())))?;
    if bytes.len() < 67 + 32 {
        return Err(err(&format!("{}: too short", path.display())));
    }
    let (body, digest) = bytes.split_at(bytes.len() - 32);
    if &Sha256::digest(body)[..] != digest {
        return Err(err(&format!("{}: sha mismatch", path.display())));
    }
    if &body[..4] != b"M3R\x02" {
        return Err(err(&format!("{}: wrong magic", path.display())));
    }
    let fields: Vec<u64> = (0..5)
        .map(|i| u64::from_le_bytes(body[4 + i * 8..12 + i * 8].try_into().unwrap()))
        .collect();
    let got = (fields[1] as usize, fields[2] as usize, fields[3] as usize);
    if fields[0] as usize != window || got != want {
        return Err(err(&format!(
            "{}: header {got:?} disagrees with layout {want:?}",
            path.display()
        )));
    }
    let n = fields[4] as usize;
    // The row count must be the scored run of the layout window: a sidecar
    // with fewer rows (truncated leg) or more (wrong geometry) is refused
    // with its own message, not left to fail as a missing probe later.
    if n != want.2.saturating_sub(want.1) {
        return Err(err(&format!(
            "{}: header row count {n} is not hi - score_lo = {}",
            path.display(),
            want.2.saturating_sub(want.1)
        )));
    }
    if body.len() != 67 + n * 9 {
        return Err(err(&format!("{}: row count", path.display())));
    }
    let mut arm = [0u8; 3];
    arm.copy_from_slice(&body[44..47]);
    let mut build = [0u8; 20];
    build.copy_from_slice(&body[47..67]);
    let rows = body[67..]
        .as_chunks::<9>()
        .0
        .iter()
        .map(|c| {
            (
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                c[4] != 0,
                u32::from_le_bytes([c[5], c[6], c[7], c[8]]),
            )
        })
        .collect();
    Ok((rows, (arm, build)))
}

/// All position and probe rows of one arm, rebuilt from its sidecar set.
struct ArmRows {
    identity: ArmIdentity,
    positions: Vec<PositionRow>,
    retrieval: Vec<SpanRow>,
    copy: Vec<SpanRow>,
}

fn arm_rows(dir: &Path, layout: &Layout) -> Result<ArmRows, String> {
    let mut positions = Vec::new();
    // Per-window rows cached once; probe spans index into them by absolute
    // id (windows tile the stream, so score_lo..hi covers every target).
    // Every chunk must carry the SAME arm id and build sha: a sidecar set
    // mixed across arms or builds does not describe one arm.
    let mut window_rows = Vec::with_capacity(layout.windows.len());
    let mut identity: Option<ArmIdentity> = None;
    for (w, &(lo, score_lo, hi)) in layout.windows.iter().enumerate() {
        let (rows, (arm, build)) =
            read_sidecar(&dir.join(format!("w{w:03}.m3row")), w, (lo, score_lo, hi))?;
        match identity {
            None => identity = Some((arm, build)),
            Some((want_arm, want_build)) => {
                if (arm, build) != (want_arm, want_build) {
                    return Err(err(&format!(
                        "window {w}: sidecar arm/build {:?}/{:?} disagrees with {:?}/{:?}",
                        arm, build, want_arm, want_build
                    )));
                }
            }
        }
        for (i, (logprob, correct, _)) in rows.iter().enumerate() {
            let p = score_lo + i;
            if !logprob.is_finite() {
                return Err(err(&format!(
                    "window {w} position {p}: non-finite logprob (crash rule: the arm fails)"
                )));
            }
            positions.push(PositionRow {
                cluster: u32::from(layout.clusters[p]),
                logprob_true: *logprob,
                top1_correct: *correct,
            });
        }
        window_rows.push((score_lo, rows));
    }
    // A probe span id is exact iff the arm's argmax matched the true id at
    // that position; span ids always lie inside their window's scored run.
    // The row also carries the span's argmax share and mean NLL (v7); the
    // v6 exact flag is computed by the same all-token rule as before.
    let rows_at = |p: usize| -> Option<(f32, bool)> {
        window_rows
            .iter()
            .find(|(score_lo, rows)| p >= *score_lo && p - *score_lo < rows.len())
            .map(|(score_lo, rows)| (rows[p - score_lo].0, rows[p - score_lo].1))
    };
    let mut retrieval = Vec::new();
    let mut copy = Vec::new();
    for &(span_lo, span_hi, cluster, is_copy) in &layout.probes {
        let mut span = Vec::with_capacity(span_hi - span_lo);
        for p in span_lo..span_hi {
            span.push(
                rows_at(p)
                    .ok_or_else(|| err(&format!("probe position {p} lies in no scored window")))?,
            );
        }
        let row = SpanRow::from_span(cluster, &span).map_err(|e| err(&e))?;
        if is_copy {
            copy.push(row);
        } else {
            retrieval.push(row);
        }
    }
    let identity = identity.expect("the layout has at least one window");
    Ok(ArmRows {
        identity,
        positions,
        retrieval,
        copy,
    })
}

/// The frozen comparisons of two sidecar sets. Inputs are `M3_COMPARE=P1:cand:ref`
/// or `O1:cand:ref`, plus M3_LAYOUT_DIR and `M3_REGISTRATION=v6|v7`. The registration variable has
/// no default because every verdict names its registration version. The pair's expected sidecar
/// identities are registered HERE, so a swapped or mismatched pair aborts before any math. The two
/// arms must be scored on the SAME build. Writes the four margins and the verdict to stdout
/// and panics on any incomplete or mismatching arm (crash rule).
#[test]
#[ignore = "needs two complete arm sidecar sets: M3_COMPARE=P1|O1:cand_dir:ref_dir M3_REGISTRATION=v6|v7 M3_LAYOUT_DIR=dir"]
fn m3_compare() {
    let registration = std::env::var("M3_REGISTRATION").ok();
    let spec = std::env::var("M3_COMPARE").expect("M3_COMPARE=P1|O1:cand:ref");
    // The registration is resolved before the layout path or any sidecar is
    // touched: an unset or unknown version aborts first.
    let layout_dir = crate::test_paths::lookup("M3_LAYOUT_DIR");
    let (line, verdict) = run_compare(&spec, registration.as_deref(), layout_dir.as_deref())
        .unwrap_or_else(|e| panic!("{e}"));
    println!("{line}");
    assert!(verdict, "the registered margins failed: {line}");
}

/// The comparison behind `m3_compare`, with its inputs passed explicitly so the version rule is
/// testable. It resolves the registration version FIRST, with no default. An unset or unknown
/// version is an error naming the valid values. Nothing is read from disk before that succeeds.
fn run_compare(
    spec: &str,
    registration: Option<&str>,
    layout_dir: Option<&Path>,
) -> Result<(String, bool), String> {
    let registration = Registration::from_env_value(registration)?;
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() != 3 {
        return Err("spec is PAIR:cand_dir:ref_dir".to_string());
    }
    let (pair, cand_dir, ref_dir) = (parts[0], PathBuf::from(parts[1]), PathBuf::from(parts[2]));
    // [gguf, kv-q8, chunked]: P1 = arm3 vs arm2 (q8); O1 = arm2' vs arm1 (f16).
    let (want_cand, want_ref, label) = match pair {
        "P1" => (
            [0, 1, 1],
            [0, 1, 0],
            "P1: chunked prefill at q8 must not degrade quality",
        ),
        "O1" => (
            [0, 0, 1],
            [1, 0, 1],
            "O1: EXL3 f16 chunked vs GGUF f16 chunked",
        ),
        other => return Err(format!("unknown comparison {other}: P1 or O1")),
    };
    let layout_dir = layout_dir.ok_or_else(|| "M3_LAYOUT_DIR is not set".to_string())?;
    let layout = load_layout(layout_dir)?;
    let cand = arm_rows(&cand_dir, &layout)?;
    let reference = arm_rows(&ref_dir, &layout)?;
    if cand.identity.0 != want_cand {
        return Err("candidate sidecar carries the wrong arm".to_string());
    }
    if reference.identity.0 != want_ref {
        return Err("reference sidecar carries the wrong arm".to_string());
    }
    if cand.identity.1 != reference.identity.1 {
        return Err("the two arms were scored on different builds".to_string());
    }
    let scored = score(
        registration,
        &ArmRowsRef {
            positions: &cand.positions,
            retrieval: &cand.retrieval,
            copy: &cand.copy,
        },
        &ArmRowsRef {
            positions: &reference.positions,
            retrieval: &reference.retrieval,
            copy: &reference.copy,
        },
        N_CLUSTERS,
        DRAWS,
        SEED,
    );
    let verdict = scored.passes();
    Ok((
        format!(
            "m3 comparison {label}: registration={} cand arm {want_cand:?} ref arm {want_ref:?} build {:02x?}: {scored:?} verdict={verdict}",
            registration.label(),
            cand.identity.1
        ),
        verdict,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::m3_quality::{Comparison, Margins, ProbeRow};
    use super::*;

    /// The frozen v5 layout files load and match every REGISTERED digest and
    /// count. Runs whenever M3_LAYOUT_DIR resolves (env or
    /// ~/.config/fifi/test-paths.json); skips with a SKIPPING line when it
    /// does not, and FIFI_TEST_REQUIRE_DATA=1 turns the skip into a failure
    /// so a gate host cannot pass without loading the registered layout.
    #[test]
    fn frozen_layout_loads_with_registered_shas() {
        let Some(dir) = crate::test_paths::or_skip("M3_LAYOUT_DIR") else {
            return;
        };
        let layout = load_layout(&dir).expect("the frozen layout loads");
        assert_eq!(layout.windows.len(), N_WINDOWS);
        assert_eq!(layout.probes.iter().filter(|p| !p.3).count(), N_RETRIEVAL);
        assert_eq!(layout.probes.iter().filter(|p| p.3).count(), N_COPY);
    }

    /// Power statement (registration §power): the minimum uniform exactness
    /// loss each probe gate detects against a perfect reference, through the
    /// REAL frozen bootstrap on the REAL v5 cluster universe. A uniform loss
    /// of r marks each probe inexact independently with a deterministic LCG;
    /// the detection threshold is the smallest grid rate where the verdict
    /// flips. Must be monotone, and the smaller probe set (retrieval) cannot
    /// detect a finer loss than the larger (copy).
    #[test]
    fn power_statement_against_perfect_reference() {
        let Some(dir) = crate::test_paths::or_skip("M3_LAYOUT_DIR") else {
            return;
        };
        let layout = load_layout(&dir).expect("layout");
        let positions: Vec<PositionRow> = layout
            .windows
            .iter()
            .flat_map(|&(_, score_lo, hi)| {
                (score_lo..hi).map(|p| PositionRow {
                    cluster: u32::from(layout.clusters[p]),
                    logprob_true: -0.5,
                    top1_correct: true,
                })
            })
            .collect();
        let copy_ref = layout
            .probes
            .iter()
            .filter(|p| p.3)
            .map(|p| ProbeRow {
                cluster: p.2,
                exact: true,
            })
            .collect::<Vec<_>>();
        let retr_ref = layout
            .probes
            .iter()
            .filter(|p| !p.3)
            .map(|p| ProbeRow {
                cluster: p.2,
                exact: true,
            })
            .collect::<Vec<_>>();
        let flip = |rows: &[ProbeRow], rate: f64| -> Vec<ProbeRow> {
            let mut s = 0x853c_49e6_748f_ea9du64;
            rows.iter()
                .map(|r| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    // s>>33 spans [0, 2^31): dividing by 2^31 (NOT u32::MAX,
                    // which halves the span and doubles the flip rate) maps
                    // u onto [0,1) so `rate` is the true flip probability.
                    let u = (s >> 33) as f64 / f64::from(1u32 << 31);
                    ProbeRow {
                        exact: u >= rate,
                        ..*r
                    }
                })
                .collect()
        };
        let rates: Vec<f64> = (0..=40).map(|i| i as f64 * 0.0025).collect(); // 0% .. 10%
        let mut detection = [None, None]; // (copy, retrieval)
        for (gate, is_copy) in [(0, true), (1, false)] {
            let mut verdicts = Vec::with_capacity(rates.len());
            for &rate in &rates {
                let (cand_copy, cand_retr) = if is_copy {
                    (flip(&copy_ref, rate), retr_ref.clone())
                } else {
                    (copy_ref.clone(), flip(&retr_ref, rate))
                };
                let comparison = Comparison::evaluate(
                    &positions, &positions, &cand_copy, &copy_ref, &cand_retr, &retr_ref,
                    N_CLUSTERS, DRAWS, SEED,
                );
                verdicts.push(comparison.passes(&Margins::frozen()));
            }
            assert!(verdicts[0], "the gate fails at zero loss");
            assert!(
                verdicts.windows(2).all(|w| w[0] || !w[1]),
                "detection is not monotone: {verdicts:?}"
            );
            detection[gate] = rates
                .iter()
                .zip(&verdicts)
                .find(|&(_, p)| !*p)
                .map(|(r, _)| *r);
        }
        let (copy_det, retr_det) = (
            detection[0].expect("copy gate never failed"),
            detection[1].expect("retrieval gate never failed"),
        );
        assert!(
            copy_det <= retr_det,
            "copy ({}) coarser than retrieval ({copy_det} <= {retr_det} failed)",
            copy_det
        );
        assert!(copy_det <= 0.05, "the copy gate misses a 5% uniform loss");
        println!(
            "m3 power: copy n={} detects a uniform loss >= {:.2}%; retrieval n={} >= {:.2}% (n_clusters {N_CLUSTERS}, B {DRAWS})",
            copy_ref.len(),
            100.0 * copy_det,
            retr_ref.len(),
            100.0 * retr_det
        );
    }

    /// No default registration: an unset, empty or unknown version is refused
    /// by the compare step BEFORE the layout or any sidecar is read, with the
    /// valid values named; a valid version proceeds to the layout and fails
    /// there instead, which proves the order.
    #[test]
    fn compare_refuses_unset_or_unknown_registration_before_any_read() {
        let spec = "P1:/no/such/cand:/no/such/ref";
        let no_dir = Some(Path::new("/no/such/layout"));
        let unset = run_compare(spec, None, no_dir).expect_err("unset");
        assert!(
            unset.contains("M3_REGISTRATION") && unset.contains("v6 or v7"),
            "{unset}"
        );
        for bad in ["", "v5", "v8", "V7", "7", "latest", "v6,v7", " v7"] {
            let err = run_compare(spec, Some(bad), no_dir).expect_err(bad);
            assert!(
                err.contains("unknown registration version") && err.contains("v6 and v7"),
                "{bad:?}: {err}"
            );
            assert!(
                !err.contains("layout") && !err.contains("sidecar"),
                "{bad:?}: {err}"
            );
        }
        for good in ["v6", "v7"] {
            let err = run_compare(spec, Some(good), no_dir).expect_err(good);
            assert!(err.contains("layout json does not read"), "{good}: {err}");
            let err = run_compare(spec, Some(good), None).expect_err(good);
            assert!(err.contains("M3_LAYOUT_DIR is not set"), "{good}: {err}");
        }
    }

    /// The sidecar round-trips and read_sidecar rejects tampering, a wrong
    /// window, and wrong geometry.
    #[test]
    fn sidecar_round_trips_and_rejects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let geom = (100, 354, 356);
        let rows: Vec<Row> = vec![(-0.5, true, 7), (-1.25, false, 3)];
        let bytes = sidecar_bytes(9, geom, [0, 1, 0], [7u8; 20], &rows);
        let back = read_sidecar(&dir.path().join("does-not-exist"), 9, geom);
        assert!(back.is_err());
        let path = dir.path().join("w009.m3row");
        std::fs::write(&path, &bytes).unwrap();
        let (rows, (arm, build)) = read_sidecar(&path, 9, geom).unwrap();
        assert_eq!(rows, vec![(-0.5f32, true, 7u32), (-1.25, false, 3)]);
        assert_eq!((arm, build), ([0, 1, 0], [7u8; 20]));
        assert!(read_sidecar(&path, 8, geom).is_err());
        assert!(read_sidecar(&path, 9, (101, 354, 356)).is_err());
        let mut tampered = bytes.clone();
        tampered[67] ^= 1; // a row byte: the digest must reject it
        std::fs::write(&path, &tampered).unwrap();
        assert!(read_sidecar(&path, 9, geom).is_err());
        let mut wrong_arm = bytes.clone();
        wrong_arm[44] ^= 1; // the arm id byte, digest recomputed below
        let len = wrong_arm.len();
        let digest = Sha256::digest(&wrong_arm[..len - 32]);
        wrong_arm[len - 32..].copy_from_slice(&digest);
        std::fs::write(&path, &wrong_arm).unwrap();
        // the digest passes but the returned identity must say what it carries
        let (rows, (arm, build)) = read_sidecar(&path, 9, geom).unwrap();
        assert_eq!(rows.len(), 2);
        assert_ne!((arm, build), ([0, 1, 0], [7u8; 20]));
    }

    /// A sidecar whose header row count is not hi - score_lo is refused with
    /// the row-count message: a truncated one (fewer rows, digest valid) and
    /// an overlong one (more rows than the window's scored run).
    #[test]
    fn sidecar_row_count_must_match_the_window_geometry() {
        let dir = tempfile::tempdir().unwrap();
        let geom = (100, 354, 358); // 4 scored rows
        let row = |i: u32| (-0.5 - f32::from(i as u8) / 8.0, i.is_multiple_of(2), i);
        let write = |name: &str, n: u32| {
            let rows: Vec<Row> = (0..n).map(row).collect();
            let path = dir.path().join(name);
            std::fs::write(&path, sidecar_bytes(3, geom, [0, 0, 1], [1u8; 20], &rows)).unwrap();
            path
        };
        let (rows, _) = read_sidecar(&write("exact.m3row", 4), 3, geom).unwrap();
        assert_eq!(rows.len(), 4);
        for (name, n) in [("short.m3row", 3), ("empty.m3row", 0), ("long.m3row", 5)] {
            let err = read_sidecar(&write(name, n), 3, geom).expect_err(name);
            assert!(
                err.contains("header row count") && err.contains("hi - score_lo = 4"),
                "{name}: {err}"
            );
        }
    }

    /// The recorded v6 sidecars reproduce every REGISTERED v6 bound to the six
    /// printed digits through the version-dispatched scorer, and the v6 path
    /// still gives the registered verdicts (P1 FAIL on retrieval, O1 FAIL on
    /// three gates). `M3_V6_REPRO_ROOT` holds arm1, arm2, arm2p and arm3
    /// sidecar sets of the 82ca3d816 campaign (the registration's section 7
    /// numbers); `M3_LAYOUT_DIR` holds the frozen layout.
    #[test]
    #[ignore = "needs the recorded v6 sidecars: M3_V6_REPRO_ROOT=score-v6 dir, M3_LAYOUT_DIR=layout dir"]
    fn v6_registered_bounds_reproduce_on_recorded_sidecars() {
        // The run names its version explicitly (no default): v6 only.
        let registration =
            Registration::from_env_value(std::env::var("M3_REGISTRATION").ok().as_deref())
                .expect("M3_REGISTRATION=v6");
        assert_eq!(registration, Registration::V6, "this repro runs under v6");
        let layout = load_layout(&crate::test_paths::required("M3_LAYOUT_DIR")).expect("layout");
        let root = crate::test_paths::required("M3_V6_REPRO_ROOT");
        let arm = |name: &str| arm_rows(&root.join(name), &layout).expect("arm sidecars");
        let run = |cand: &ArmRows, reference: &ArmRows| {
            let r = |a: &ArmRows| (a.positions.clone(), a.retrieval.clone(), a.copy.clone());
            let ((cp, cr, cc), (rp, rr, rc)) = (r(cand), r(reference));
            match score(
                registration,
                &ArmRowsRef {
                    positions: &cp,
                    retrieval: &cr,
                    copy: &cc,
                },
                &ArmRowsRef {
                    positions: &rp,
                    retrieval: &rr,
                    copy: &rc,
                },
                N_CLUSTERS,
                DRAWS,
                SEED,
            ) {
                super::super::m3_quality::Scored::V6(c) => c,
                other => panic!("v6 dispatch returned {other:?}"),
            }
        };
        let six = |x: f64| (x * 1e6).round() / 1e6;
        let p1 = run(&arm("arm3"), &arm("arm2"));
        assert_eq!(
            (
                six(p1.nll_ub),
                six(p1.top1_lb),
                six(p1.probe_lb),
                six(p1.retrieval_lb)
            ),
            (0.000271, -0.000272, -0.005051, -0.034091)
        );
        assert!(!p1.passes(&Margins::frozen()));
        let o1 = run(&arm("arm2p"), &arm("arm1"));
        assert_eq!(
            (
                six(o1.nll_ub),
                six(o1.top1_lb),
                six(o1.probe_lb),
                six(o1.retrieval_lb)
            ),
            (0.028420, -0.002752, -0.012594, -0.062147)
        );
        assert!(!o1.passes(&Margins::frozen()));
    }
}
