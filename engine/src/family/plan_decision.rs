//! The planned-decision types the capability preflight renders and the
//! families' load plans fill: one row type, shared, so no second row
//! shape grows beside it.

use serde::Serialize;

/// When a planned decision is settled: at engine start (from the
/// configuration) or at load (from the measured device budget).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanFixity {
    /// Settled when the engine starts: changing it needs a new config.
    #[default]
    Start,
    /// Re-decided at load against the measured free device bytes.
    Load,
}

impl PlanFixity {
    pub fn name(self) -> &'static str {
        match self {
            PlanFixity::Start => "engine start",
            PlanFixity::Load => "load",
        }
    }
}

/// Where a planned decision applies. No scope keys on a live batch size,
/// a KV position or a prompt: a reused prefix and a full prefill resolve
/// the same way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanScope {
    #[default]
    Engine,
    Device,
    Model,
    ShapeClass,
    Topology,
}

impl PlanScope {
    pub fn name(self) -> &'static str {
        match self {
            PlanScope::Engine => "engine",
            PlanScope::Device => "device",
            PlanScope::Model => "model",
            PlanScope::ShapeClass => "shape class",
            PlanScope::Topology => "topology",
        }
    }
}

/// Where the chosen value came from. `Unclassified` is what a row says
/// until its family classifies it; it may not be an input to measured
/// selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanSource {
    #[default]
    Unclassified,
    Default,
    Env,
    Persisted,
    Measured,
    Verdict,
}

impl PlanSource {
    pub fn name(self) -> &'static str {
        match self {
            PlanSource::Unclassified => "unclassified",
            PlanSource::Default => "default",
            PlanSource::Env => "env",
            PlanSource::Persisted => "persisted",
            PlanSource::Measured => "measured",
            PlanSource::Verdict => "verdict",
        }
    }
}

/// What the decision does to the numbers, which decides whether it takes
/// part in the numerical identity. `Tolerance` and `Unclassified` must
/// contribute a term to the applicable numeric path; the other classes
/// never do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanNumerics {
    #[default]
    Unclassified,
    BitIdentical,
    TokenIdentical,
    Tolerance,
    Informational,
}

impl PlanNumerics {
    pub fn name(self) -> &'static str {
        match self {
            PlanNumerics::Unclassified => "unclassified",
            PlanNumerics::BitIdentical => "bit identical",
            PlanNumerics::TokenIdentical => "token identical",
            PlanNumerics::Tolerance => "tolerance",
            PlanNumerics::Informational => "informational",
        }
    }
}

/// One alternative a planned decision weighed.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlanAlternative {
    pub option: String,
    /// `chosen`, `fits`, `does not fit`, or `refused`.
    pub verdict: String,
    pub reason: String,
}

/// One planned decision the estimate embodies.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PlanDecision {
    pub name: String,
    pub chosen: String,
    pub alternatives: Vec<PlanAlternative>,
    pub fixed_at: PlanFixity,
    pub scope: PlanScope,
    pub source: PlanSource,
    /// The `FIFI_*` override that decided it, when one did.
    pub env: Option<String>,
    pub numerics: PlanNumerics,
    /// Declared device-memory cost, when the decision has one.
    pub vram_bytes: Option<u64>,
    /// Declared first-run cost of measuring, when the decision has one.
    pub tuning_ms: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unclassified_row_serializes_as_unclassified() {
        let decision = PlanDecision {
            name: "context".into(),
            chosen: "4096 positions".into(),
            fixed_at: PlanFixity::Start,
            ..Default::default()
        };
        assert_eq!(decision.scope, PlanScope::Engine);
        assert_eq!(decision.source, PlanSource::Unclassified);
        assert_eq!(decision.numerics, PlanNumerics::Unclassified);
        assert_eq!(decision.env, None);
        assert_eq!(decision.vram_bytes, None);
        assert_eq!(decision.tuning_ms, None);

        let json = serde_json::to_value(&decision).expect("a decision serializes");
        assert_eq!(json["scope"], "engine");
        assert_eq!(json["source"], "unclassified");
        assert_eq!(json["numerics"], "unclassified");
        assert_eq!(json["env"], serde_json::Value::Null);
        assert_eq!(json["fixed_at"], "start");
    }

    #[test]
    fn a_classified_row_keeps_its_scope_provenance_and_costs() {
        let decision = PlanDecision {
            name: "attn.split".into(),
            chosen: "2".into(),
            scope: PlanScope::ShapeClass,
            source: PlanSource::Env,
            env: Some("FIFI_ATTN_SPLIT".into()),
            numerics: PlanNumerics::BitIdentical,
            vram_bytes: Some(4096),
            tuning_ms: Some(12),
            ..Default::default()
        };
        let json = serde_json::to_value(&decision).expect("a decision serializes");
        assert_eq!(json["scope"], "shape_class");
        assert_eq!(json["source"], "env");
        assert_eq!(json["numerics"], "bit_identical");
        assert_eq!(json["env"], "FIFI_ATTN_SPLIT");
        assert_eq!(json["vram_bytes"], 4096);
        assert_eq!(json["tuning_ms"], 12);
    }
}
