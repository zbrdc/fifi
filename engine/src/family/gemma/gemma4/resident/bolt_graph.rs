//! The host rules of the Bolt decode graph, as pure code.
//!
//! The graph replays the one-token decode body as one captured CUDA graph instead of about a
//! thousand single launches per token. The body consists of the embed, the per-layer planes, every
//! layer, the output norm, the logits projection and the softcap. This file holds what needs no
//! device: whether the graph is wanted, the arming refusals, and the replay accounting. The eager
//! path stays the reference and the fallback. Every capture refusal or failure pins the mode
//! to eager.
//!
//! Arming refusals, all sticky:
//!
//! * `BOLT_TRACE_DIR` set. The trace hook reads device vectors back inside the body, and a capture
//!   refuses a synchronous copy. Thus a traced step and a graphed step are different bodies.
//! * A step with more than one token. Only the one-token decode body is captured: a prefill batch
//!   is bandwidth-bound GEMV work that gains nothing from graph launch. The batch's row count also
//!   changes the shape of the body.
//! * A hidden step (no logits). It skips the shared-KV layers, so it is a second body. It always
//!   runs eagerly.
//!
//! The per-step inputs (the token id, the position, the KV length) stay host-written words.
//! The body reads the inputs from fixed device buffers (`Scratch::ids`, `Scratch::pos`,
//! `Scratch::kv_len`). The step fills these buffers in place between replays and never reallocates
//! them. The kernels that depend on the position or the length read device words, so the captured
//! body needs no per-step kernel argument.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the receipt getters are not read outside tests yet"
    )
)]

use crate::EngError;

/// The environment variable that controls the decode graph. Qualified default-on for `sm_86`
/// single-active-session decode. `0`/`false`/`off`/`no` rolls back to eager. Explicit
/// `1`/`true`/`on` on `sm_86` also pins automatic session planning to one session. Unqualified
/// hardware always stays eager.
pub(crate) const DECODE_GRAPH_VAR: &str = "FIFI_BOLT_DECODE_GRAPH";

/// Physically qualified compute capability for Bolt decode-graph activation (`sm_86`).
pub(crate) const QUALIFIED_DECODE_GRAPH_CC: (u32, u32) = (8, 6);

/// Parses the arming value via shared `graph::parse_graph_override` (default `true` for tests).
pub(crate) fn parse_switch(value: Option<&str>, context: &str) -> Result<bool, EngError> {
    Ok(crate::kernels::cuda::parse_graph_override(value, context)?.unwrap_or(true))
}

/// Resolves the load-time Bolt decode-graph gate against the device compute capability.
pub(crate) fn decode_graph_gate(
    cc: Result<(u32, u32), String>,
) -> Result<crate::kernels::cuda::CudaGraphDeviceGate, EngError> {
    crate::kernels::cuda::resolve_graph_device_gate_env(
        DECODE_GRAPH_VAR,
        "bolt decode graph: FIFI_BOLT_DECODE_GRAPH",
        cc,
        QUALIFIED_DECODE_GRAPH_CC,
    )
}

fn refuse(why: &str) -> EngError {
    EngError::BadRequest(format!("bolt decode graph: {why}"))
}

/// Step-level arming facts checked per step. [`decode_graph_gate`] enforces the load-time hardware
/// qualification once, into [`DecodeGraphMode`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeGraphFacts {
    /// `BOLT_TRACE_DIR` is set: the body would read vectors back mid-step.
    pub(crate) trace_armed: bool,
    /// The step carries more than one token (a prefill batch).
    pub(crate) multi_token: bool,
    /// The step skips the output norm and the logits projection (a hidden decode).
    pub(crate) hidden: bool,
}

/// The step-level arming rules. `Ok` means this step's shape may run the captured body.
pub(crate) fn check_decode_graph(facts: DecodeGraphFacts) -> Result<(), EngError> {
    if facts.trace_armed {
        return Err(refuse(
            "unset BOLT_TRACE_DIR; a traced step reads back and cannot be captured",
        ));
    }
    if facts.multi_token {
        return Err(refuse(
            "the captured body is the one-token decode; a multi-token step runs eagerly",
        ));
    }
    if facts.hidden {
        return Err(refuse(
            "a hidden step skips the shared layers and runs eagerly",
        ));
    }
    Ok(())
}

/// The sticky mode of the decode graph: wanted, refused (with the reason), and the accounting the
/// pin tests and the receipt read. A refused mode never becomes armed again in this process.
/// The eager path is the reference and the fallback.
#[derive(Debug, Default)]
pub(crate) struct DecodeGraphMode {
    wanted: bool,
    refusal: Option<String>,
    warm: bool,
    replays: u64,
    eager_steps: u64,
}

impl DecodeGraphMode {
    /// A fresh mode for the process. `wanted` comes from the environment once.
    pub(crate) fn new(wanted: bool) -> Self {
        Self {
            wanted,
            ..Self::default()
        }
    }

    /// Whether the graph can still run.
    pub(crate) fn active(&self) -> bool {
        self.wanted && self.refusal.is_none()
    }

    /// Arms or disarms the graph (the environment sets the load-time default, and a sticky refusal
    /// survives a later arming attempt).
    pub(crate) fn set_on(&mut self, on: bool) {
        self.wanted = on;
    }

    /// The sticky refusal, or none.
    pub(crate) fn refusal(&self) -> Option<&str> {
        self.refusal.as_deref()
    }

    /// Pins the mode to eager with `why`. A second refusal keeps the first reason.
    pub(crate) fn refuse(&mut self, why: &str) {
        if self.refusal.is_none() {
            self.refusal = Some(why.to_owned());
        }
    }

    /// Whether one clean eager logits step has warmed the kernels the capture
    /// records: a first launch loads its module, which a capture forbids.
    pub(crate) fn warm(&self) -> bool {
        self.warm
    }

    /// One clean eager step ran. The next clean step may capture.
    pub(crate) fn note_warm(&mut self) {
        self.warm = true;
    }

    /// One replay ran.
    pub(crate) fn note_replay(&mut self) {
        self.replays = self.replays.saturating_add(1);
    }

    /// One step ran the eager body (before the capture, after a refusal, or unwanted).
    pub(crate) fn note_eager(&mut self) {
        self.eager_steps = self.eager_steps.saturating_add(1);
    }

    /// Replays since load. The receipt prints this with the refusal.
    pub(crate) fn replays(&self) -> u64 {
        self.replays
    }

    /// Eager steps since load.
    pub(crate) fn eager_steps(&self) -> u64 {
        self.eager_steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::{CudaGraphDeviceGate, resolve_graph_device_gate};

    fn facts(trace_armed: bool, multi_token: bool, hidden: bool) -> DecodeGraphFacts {
        DecodeGraphFacts {
            trace_armed,
            multi_token,
            hidden,
        }
    }

    #[test]
    fn a_clean_single_token_logits_step_is_admitted() {
        assert!(check_decode_graph(facts(false, false, false)).is_ok());
    }

    #[test]
    fn a_device_other_than_sm_86_runs_eagerly_with_a_named_reason() {
        for override_val in [None, Some(true)] {
            let gate =
                resolve_graph_device_gate(override_val, Ok((8, 9)), QUALIFIED_DECODE_GRAPH_CC);
            assert!(!gate.is_on());
            let desc = gate.describe(DECODE_GRAPH_VAR);
            assert!(desc.contains("sm_86"));
            assert!(desc.contains("sm_89"));
        }
    }

    #[test]
    fn every_refusal_names_its_cause() {
        let traced = format!(
            "{:?}",
            check_decode_graph(facts(true, false, false)).unwrap_err()
        );
        assert!(traced.contains("BOLT_TRACE_DIR"));
        assert!(traced.contains("unset"));
        let batch = format!(
            "{:?}",
            check_decode_graph(facts(false, true, false)).unwrap_err()
        );
        assert!(batch.contains("one-token"));
        let hidden = format!(
            "{:?}",
            check_decode_graph(facts(false, false, true)).unwrap_err()
        );
        assert!(hidden.contains("hidden"));
    }

    #[test]
    fn the_switch_defaults_on_and_accepts_explicit_flags() {
        let context = "bolt decode graph: FIFI_BOLT_DECODE_GRAPH";
        assert!(parse_switch(None, context).unwrap());
        assert!(!parse_switch(Some("0"), context).unwrap());
        assert!(!parse_switch(Some("off"), context).unwrap());
        assert!(parse_switch(Some("1"), context).unwrap());
        assert!(parse_switch(Some("on"), context).unwrap());
        assert!(parse_switch(Some("ON"), context).unwrap());
        for bad in ["", "yes", "flase", "2"] {
            let error = format!("{:?}", parse_switch(Some(bad), context).unwrap_err());
            assert!(
                error.contains("got"),
                "the refusal must quote the bad value {bad:?}"
            );
        }
    }

    #[test]
    fn warm_latches_after_one_clean_eager_step() {
        let mut mode = DecodeGraphMode::new(true);
        assert!(!mode.warm());
        mode.note_warm();
        mode.refuse("later");
        assert!(mode.warm(), "warmth outlives a refusal");
    }

    #[test]
    fn a_refusal_is_sticky_and_keeps_the_first_reason() {
        let mut mode = DecodeGraphMode::new(true);
        assert!(mode.active());
        mode.refuse("first");
        mode.refuse("second");
        assert!(!mode.active());
        assert_eq!(mode.refusal(), Some("first"));
    }

    /// Fields drop in declaration order, and the graph must be destroyed
    /// before every buffer whose address it baked. By NAME, never by line:
    /// the lines keep moving.
    #[test]
    fn the_graph_is_declared_before_every_buffer_it_bakes_in() {
        let source = include_str!("bolt.rs");
        let start = source
            .find("pub(crate) struct Bolt {")
            .expect("the Bolt struct");
        let end = source[start..].find("\n}").expect("the struct's end");
        let fields = &source[start..start + end];
        let at = |name: &str| {
            fields
                .find(&format!("{name}:"))
                .unwrap_or_else(|| panic!("field `{name}` missing from Bolt"))
        };
        let graph = at("graph");
        for buffer in ["ctx", "layers", "embed", "scratch", "logits", "rope_freqs"] {
            assert!(graph < at(buffer), "the graph must drop before `{buffer}`");
        }
    }

    #[test]
    fn an_unwanted_mode_is_never_active_but_counts_eager_steps() {
        let mut mode = DecodeGraphMode::new(false);
        assert!(!mode.active());
        mode.note_eager();
        assert_eq!(mode.eager_steps(), 1);
        assert_eq!(mode.replays(), 0);
    }

    #[test]
    fn replay_and_eager_counts_accumulate_saturating() {
        let mut mode = DecodeGraphMode::new(true);
        mode.note_replay();
        mode.note_replay();
        mode.note_eager();
        assert_eq!(mode.replays(), 2);
        assert_eq!(mode.eager_steps(), 1);
    }

    #[test]
    fn decode_graph_gate_arms_automatically_only_on_qualified_sm86() {
        let gate = resolve_graph_device_gate(
            None,
            Ok(QUALIFIED_DECODE_GRAPH_CC),
            QUALIFIED_DECODE_GRAPH_CC,
        );
        assert_eq!(gate, CudaGraphDeviceGate::On(8, 6));
        assert!(gate.is_on());
        assert!(gate.describe(DECODE_GRAPH_VAR).contains("sm_86"));
    }

    #[test]
    fn decode_graph_gate_stays_eager_with_named_reason_on_unsupported_or_unqueryable_device() {
        let unsup = resolve_graph_device_gate(None, Ok((8, 9)), QUALIFIED_DECODE_GRAPH_CC);
        assert!(!unsup.is_on());
        let udesc = unsup.describe(DECODE_GRAPH_VAR);
        assert!(udesc.contains("sm_89") && udesc.contains("sm_86"));
        assert!(!udesc.contains("opt in"));

        let unquery = resolve_graph_device_gate(
            None,
            Err("cudaDeviceGetAttribute failed".to_owned()),
            QUALIFIED_DECODE_GRAPH_CC,
        );
        assert!(!unquery.is_on());
        assert!(
            unquery
                .describe(DECODE_GRAPH_VAR)
                .contains("cudaDeviceGetAttribute failed")
        );

        // Direct production entrypoint smoke (uses QUALIFIED_DECODE_GRAPH_CC) when unset.
        if std::env::var_os(DECODE_GRAPH_VAR).is_none() {
            assert!(
                decode_graph_gate(Ok(QUALIFIED_DECODE_GRAPH_CC))
                    .unwrap()
                    .is_on()
            );
            assert!(!decode_graph_gate(Ok((7, 5))).unwrap().is_on());
            assert!(
                !decode_graph_gate(Err("query failed".to_owned()))
                    .unwrap()
                    .is_on()
            );
        }
    }

    #[test]
    fn explicit_opt_in_cannot_bypass_unqualified_or_unqueryable_hardware() {
        // Explicit 1/true/on arms only on the qualified device (sm_86).
        let qual_on = resolve_graph_device_gate(
            Some(true),
            Ok(QUALIFIED_DECODE_GRAPH_CC),
            QUALIFIED_DECODE_GRAPH_CC,
        );
        assert_eq!(qual_on, CudaGraphDeviceGate::EnvOn);
        assert!(qual_on.is_on());
        assert!(qual_on.is_explicit_on());

        // Unqualified capabilities stay eager even under explicit 1/true/on.
        for cc in [(6, 1), (7, 5), (8, 0), (8, 9), (9, 0)] {
            let refused = resolve_graph_device_gate(Some(true), Ok(cc), QUALIFIED_DECODE_GRAPH_CC);
            assert_eq!(
                refused,
                CudaGraphDeviceGate::DeviceCannot {
                    actual: cc,
                    qualified: QUALIFIED_DECODE_GRAPH_CC,
                    explicit_request: true,
                }
            );
            assert!(!refused.is_on());
            assert!(!refused.is_explicit_on());
            let desc = refused.describe(DECODE_GRAPH_VAR);
            assert!(desc.contains(&format!("sm_{}{}", cc.0, cc.1)));
            assert!(desc.contains("sm_86"));
        }

        // Failed capability query is never enabled under explicit 1/true/on.
        let qfail = resolve_graph_device_gate(
            Some(true),
            Err("cudaDeviceGetAttribute failed".to_owned()),
            QUALIFIED_DECODE_GRAPH_CC,
        );
        assert!(matches!(qfail, CudaGraphDeviceGate::QueryFailed(_)));
        assert!(!qfail.is_on());
    }
}
