//! Seed, case-budget, coverage, and replay receipts for property campaigns.

use std::time::{Duration, Instant};

pub(crate) const DEFAULT_BOUNDED_CASES: u32 = 256;
pub(crate) const DEFAULT_EXTENDED_CASES: u32 = 10_000;

#[derive(Debug, Clone)]
pub(crate) struct ShrinkReceipt {
    pub attempts: usize,
    pub minimal_len: usize,
    pub one_minimal: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PropertyRun {
    pub name: &'static str,
    pub seed: u64,
    pub cases: u32,
    pub elapsed: Duration,
    pub coverage: Vec<(&'static str, u64)>,
    pub transitions: Vec<(String, u64)>,
    pub categories: Vec<(String, u64)>,
    pub rejections: Vec<(&'static str, u64)>,
    pub sequence_digest: String,
    pub shrink: Option<ShrinkReceipt>,
    pub result: &'static str,
}

impl PropertyRun {
    pub(crate) fn new(
        name: &'static str,
        seed: u64,
        cases: u32,
        elapsed: Duration,
        coverage: Vec<(&'static str, u64)>,
    ) -> Self {
        Self {
            name,
            seed,
            cases,
            elapsed,
            coverage,
            transitions: Vec::new(),
            categories: Vec::new(),
            rejections: Vec::new(),
            sequence_digest: String::new(),
            shrink: None,
            result: "ok",
        }
    }
}

impl PropertyRun {
    pub(crate) fn finish(self) {
        let mut ops = String::new();
        for (name, count) in &self.coverage {
            if !ops.is_empty() {
                ops.push(' ');
            }
            ops.push_str(&format!("{name}={count}"));
        }
        let transitions = self
            .transitions
            .iter()
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(" ");
        let categories = self
            .categories
            .iter()
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(" ");
        let rejections = self
            .rejections
            .iter()
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(" ");
        let shrink = self
            .shrink
            .as_ref()
            .map(|shrink| {
                format!(
                    "attempts={} minimal_len={} one_minimal={}",
                    shrink.attempts, shrink.minimal_len, shrink.one_minimal
                )
            })
            .unwrap_or_default();
        eprintln!(
            "property {} seed={} cases={} elapsed_ms={} result={} digest={} ops=[{}] transitions=[{}] categories=[{}] rejections=[{}] shrink=[{}]",
            self.name,
            self.seed,
            self.cases,
            self.elapsed.as_millis(),
            self.result,
            self.sequence_digest,
            ops,
            transitions,
            categories,
            rejections,
            shrink
        );
        if let Ok(dir) = std::env::var("FIFI_PROPERTY_RECEIPT_DIR")
            && !dir.is_empty()
        {
            let _ = std::fs::create_dir_all(&dir);
            let path = std::path::Path::new(&dir).join("property-receipts.jsonl");
            let ops_json: serde_json::Map<String, serde_json::Value> = self
                .coverage
                .iter()
                .map(|(name, count)| ((*name).to_owned(), serde_json::json!(count)))
                .collect();
            let receipt = serde_json::json!({
                "property": self.name,
                "seed": self.seed,
                "cases": self.cases,
                "elapsed_ms": self.elapsed.as_millis() as u64,
                "result": self.result,
                "ops": ops_json,
            });
            if let Ok(line) = serde_json::to_string(&receipt) {
                use std::io::Write as _;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = writeln!(file, "{line}");
                }
            }
        }
    }
}

pub(crate) fn started() -> Instant {
    Instant::now()
}

/// Stable per-property seed. `FIFI_PROPERTY_SEED` overrides it for a focused replay.
pub(crate) fn seed_for(name: &str) -> u64 {
    if let Ok(raw) = std::env::var("FIFI_PROPERTY_SEED") {
        if let Ok(seed) = raw.trim().parse::<u64>() {
            return seed;
        }
        panic!("FIFI_PROPERTY_SEED must be a decimal u64, got {raw:?}");
    }
    stable_seed(name)
}

pub(crate) fn stable_seed(name: &str) -> u64 {
    let mut hash: u64 = 0x517c_c1b7_2722_0a95;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub(crate) fn rotating_seed(name: &str, index: u64) -> u64 {
    stable_seed(&format!("{name}#rotating={index}"))
}

pub(crate) fn rotating_seed_count() -> u32 {
    match std::env::var("FIFI_PROPERTY_ROTATE_SEEDS") {
        Ok(raw) => raw.trim().parse::<u32>().unwrap_or_else(|_| {
            panic!("FIFI_PROPERTY_ROTATE_SEEDS must be a decimal u32, got {raw:?}")
        }),
        Err(_) => 0,
    }
}

pub(crate) fn bounded_cases() -> u32 {
    match std::env::var("FIFI_PROPERTY_CASES") {
        Ok(raw) => parse_cases("FIFI_PROPERTY_CASES", &raw),
        Err(_) => DEFAULT_BOUNDED_CASES,
    }
    .max(1)
}

pub(crate) fn extended_cases() -> u32 {
    match std::env::var("FIFI_PROPERTY_EXTENDED_CASES") {
        Ok(raw) => parse_cases("FIFI_PROPERTY_EXTENDED_CASES", &raw),
        Err(_) => DEFAULT_EXTENDED_CASES,
    }
    .max(1)
}

fn parse_cases(name: &str, raw: &str) -> u32 {
    raw.trim()
        .parse::<u32>()
        .unwrap_or_else(|_| panic!("{name} must be a decimal u32, got {raw:?}"))
}

pub(crate) fn replay_hint(name: &str, seed: u64, minimal: &dyn std::fmt::Debug) -> String {
    format!(
        "FIFI_PROPERTY_SEED={seed} cargo test -p inference-engine --lib {name} -- --exact --nocapture\n\
         minimal sequence: {minimal:#?}"
    )
}
