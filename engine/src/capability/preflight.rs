//! The compatibility verdict for one model directory on this machine,
//! computed before anything is loaded.
//!
//! Qwen3.6 gets the deep path because its validators are reusable as-is. Its
//! reusable validators are these: option checking is `Q36Settings::new`, the
//! tokenizer verdict is `TokenizerBundle::load`, and the byte estimate uses
//! `settings::cache_growth_per_position` and `settings::delta_state_bytes`. The
//! option-checking validator is the exact function the factory runs at start.
//! The validator for the tokenizer verdict runs with the family's own pin. The
//! two settings functions are the authorities the session admission itself
//! charges by. Other servable families get an honest shallow path (inventory,
//! tokenizer presence, no invented estimate) until their validators are
//! composed the same way.

use serde::Serialize;
use std::path::{Path, PathBuf};

use super::{Probe, inspect::ModelInspection, probe::HardwareFacts};
use crate::family::qwen::qwen36::settings::Q36Options;
use crate::family::settings_types::Backend as Q36Backend;
use crate::memory::MemoryPolicy;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Supported, and the estimated plan fits the probed budget.
    Ready,
    /// Supported and fits, with warnings the user should read first.
    ReadyWithAdjustments,
    /// Supported, but the estimated plan exceeds the probed budget.
    ResourceConstrained,
    /// Implemented but not qualified end to end for this combination.
    Experimental,
    /// This build cannot serve this model directory.
    Unsupported,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Ready => "ready",
            Verdict::ReadyWithAdjustments => "ready with adjustments",
            Verdict::ResourceConstrained => "resource-constrained",
            Verdict::Experimental => "experimental",
            Verdict::Unsupported => "unsupported",
        }
    }

    /// Whether serving should be attempted with these settings. The CLI exit
    /// code follows this. Nothing is auto-adjusted either way.
    pub fn servable(self) -> bool {
        matches!(
            self,
            Verdict::Ready | Verdict::ReadyWithAdjustments | Verdict::Experimental
        )
    }
}

/// The three independent facts behind the summary verdict. A single
/// verdict alone conflates them: a model can be *compatible* but
/// *unqualified*, or qualified but *not fitting* this machine right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Compatibility {
    Supported,
    Unsupported,
    /// Inspection was not deep enough to decide (shallow path).
    Unverified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Qualification {
    /// Measured and gated for this combination (see doc/explanation/status.md).
    Qualified,
    /// Implemented, but the quality gate for this combination has not passed.
    Experimental,
    Unverified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceFit {
    Fits,
    DoesNotFit,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Dimensions {
    pub compatibility: Compatibility,
    pub qualification: Qualification,
    pub resource_fit: ResourceFit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
    Info,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Check {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

impl Check {
    fn new(name: &str, status: CheckStatus, detail: String) -> Self {
        Self {
            name: name.to_string(),
            status,
            detail,
        }
    }
}

/// The memory estimate: checkpoint **file** bytes plus closed-form cache and state bytes. File
/// bytes are not promised to equal runtime-resident weight allocations. Residency is each loader's
/// decision: the CUDA GGUF arm uploads the pinned file's tensors, and tiered and host-offload modes
/// deliberately do not. For that reason, the weight term is an upper-bound planning figure, labeled
/// as file bytes wherever rendered. Workspace, activations, and driver overhead are **not** in
/// `total_bytes`. On the CUDA path they enter through the runtime admission charges
/// ([`Estimate::admission_charges_bytes`], modeled on the load-time ledger). Load-time admission
/// remains the authority.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Estimate {
    pub weight_bytes: u64,
    pub kv_bytes_per_position: u64,
    pub context_limit: u32,
    pub kv_bytes: u64,
    pub fixed_state_bytes: u64,
    pub total_bytes: u64,
    /// What the estimate was compared against, in the budget's own words
    /// (for example "free VRAM of device 0, measured now").
    pub budget_kind: String,
    pub budget_free_bytes: Option<u64>,
    /// The admission ceiling the demand was compared against is:
    /// - on the CUDA path, the measured free bytes (the margin is inside the
    ///   demand),
    /// - on the MLX path, the `MemoryPolicy` share of them.
    pub budget_limit_bytes: Option<u64>,
    /// Whether `budget_limit_bytes` is the `MemoryPolicy` share of the free
    /// bytes (MLX) rather than the free bytes themselves (CUDA).
    pub budget_limit_is_policy_share: bool,
    /// This is the largest context whose estimate fits the budget, for a case
    /// where that context is smaller than the requested one. This value is a
    /// proposal, never applied.
    pub largest_fitting_context: Option<u32>,
    /// This is the number of sequences at the requested context that the budget could hold,
    /// for a case where that number is known. The budget for that count is what remains once
    /// the weights, the fixed state and the admission charges are paid. This value is a
    /// proposal in the same terms as `largest_fitting_context`, never applied: the family's
    /// own session capacity and load-time admission decide.
    pub largest_fitting_sequences: Option<u32>,
    /// This is the runtime admission demand charged after the weights on the
    /// CUDA path. Its terms are cache, fixed state, prefix device tip, staged
    /// KV8 rows, part charge, spare minimum, admission margin, and the measured
    /// runtime overhead floor. The value is zero on the MLX path, which the
    /// runtime budgets by the memory policy share instead.
    pub admission_charges_bytes: u64,
    /// These are the named terms behind `admission_charges_bytes`, for the
    /// rendered breakdown. An estimate that has no charge model leaves these
    /// empty.
    pub admission_charge_terms: Vec<(String, u64)>,
    /// The estimate's own fit call against the measured budget.
    pub fit: ResourceFit,
    /// The value is `true` where `fit` is `Unknown` because the demand lands inside the
    /// measurement band around the budget boundary (±`ADMISSION_UNCERTAINTY_BAND_BYTES`).
    /// In that case, load-time admission decides, not the estimate.
    pub borderline: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PreflightReport {
    pub model_dir: PathBuf,
    pub tokenizer_dir: PathBuf,
    pub family: Option<String>,
    pub verdict: Verdict,
    pub dimensions: Dimensions,
    pub checks: Vec<Check>,
    pub estimate: Option<Estimate>,
    /// These are the planned decisions behind the estimate. Each records what
    /// its choice landed on, the alternatives the plan weighed, and whether the
    /// choice is fixed at engine start or re-decided at load. Flint EXL3 fills
    /// these from the same pure functions its loader runs, and Qwen3.6 EXL3
    /// fills them from its pack walk. Estimates that compose no decisions leave
    /// these empty.
    pub decisions: Vec<PlanDecision>,
    /// The single most useful next action, in one sentence.
    pub next_step: String,
}

/// The candidate settings a preflight evaluates. `None` fields take the
/// family's own resolved defaults, exactly as a config file without the
/// key would.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Candidate {
    pub family: Option<String>,
    pub context_limit: Option<u32>,
    pub kv_dtype: Option<String>,
    /// This is the candidate's chunked-prefill width, for a candidate that
    /// names one. An unset value resolves to the family's default exactly as at
    /// startup. Only families whose settings resolve a prefill width read this.
    pub prefill_rows: Option<u32>,
}

pub use crate::family::plan_decision::{PlanAlternative, PlanDecision, PlanFixity};

/// Run a preflight. `facts` is probed by the caller so one probe can
/// serve a whole report. Inspection failures (not a directory, unreadable)
/// are the only `Err`: everything about a readable directory, however
/// wrong for serving, comes back as a verdict with reasons.
pub fn preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    candidate: &Candidate,
    facts: &HardwareFacts,
) -> Result<PreflightReport, crate::EngError> {
    preflight_with_q36_options(model_dir, tokenizer_dir, candidate, facts, None)
}

/// Configured Qwen GGUF entries carry the actual options. A standalone check has only overrides.
pub(crate) fn preflight_with_q36_options(
    model_dir: &Path,
    tokenizer_dir: &Path,
    candidate: &Candidate,
    facts: &HardwareFacts,
    q36_options: Option<&Q36Options>,
) -> Result<PreflightReport, crate::EngError> {
    let inspection = super::inspect::inspect(model_dir, tokenizer_dir)?;
    Ok(evaluate(
        model_dir,
        tokenizer_dir,
        &inspection,
        candidate,
        facts,
        q36_options,
    ))
}

fn evaluate(
    model_dir: &Path,
    tokenizer_dir: &Path,
    inspection: &ModelInspection,
    candidate: &Candidate,
    facts: &HardwareFacts,
    q36_options: Option<&Q36Options>,
) -> PreflightReport {
    let mut checks = Vec::new();
    inventory_checks(inspection, &mut checks);
    if let Some(note) = &facts.host.mem_provenance {
        checks.push(Check::new("host memory", CheckStatus::Info, note.clone()));
    }

    use crate::family::inkling::inkling2_mini;
    if candidate
        .family
        .as_deref()
        .is_none_or(|family| family == inkling2_mini::FAMILY)
        && !inspection.has_inkling_safetensors()
        && inspection.inkling_ggufs().next().is_some()
    {
        return inkling2_gguf_preflight(
            model_dir,
            tokenizer_dir,
            inspection,
            candidate,
            facts,
            checks,
        );
    }
    if candidate.family.as_deref() == Some(inkling2_mini::FAMILY)
        || (candidate.family.is_none()
            && inspection
                .config_model_types
                .iter()
                .any(|kind| kind == inkling2_mini::MODEL_TYPE))
    {
        return inkling2_mini_preflight(model_dir, tokenizer_dir, candidate, facts, checks);
    }

    let family = identify_family(inspection, candidate, &mut checks);
    let kind = family.as_deref().map_or(
        crate::family::registry::PreflightKind::Shallow,
        crate::family::registry::preflight_kind,
    );
    let ctx = PreflightCtx {
        model_dir,
        tokenizer_dir,
        inspection,
        family,
        candidate,
        facts,
        q36_options,
    };
    dispatch_family_preflight(kind, ctx, checks)
}

struct PreflightCtx<'a> {
    model_dir: &'a Path,
    tokenizer_dir: &'a Path,
    inspection: &'a ModelInspection,
    family: Option<String>,
    candidate: &'a Candidate,
    facts: &'a HardwareFacts,
    q36_options: Option<&'a Q36Options>,
}

fn dispatch_family_preflight(
    kind: crate::family::registry::PreflightKind,
    ctx: PreflightCtx<'_>,
    mut checks: Vec<Check>,
) -> PreflightReport {
    use crate::family::registry::PreflightKind;
    match kind {
        PreflightKind::SenseNova => {
            // The general inventory above read every .gguf file in the directory; this family
            // pins the one it serves (sensenova_checks below), so a sibling file's unreadable
            // header must not fail a check whose serve path selects first and starts.
            checks.retain(|check| check.name != "gguf header");
            sensenova_checks(ctx.model_dir, ctx.tokenizer_dir, ctx.candidate, &mut checks);
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
        PreflightKind::SenseNovaDecision => {
            checks.retain(|check| check.name != "gguf header");
            sensenova_decision_checks(ctx.model_dir, ctx.tokenizer_dir, ctx.candidate, &mut checks);
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
        PreflightKind::NemoChonk => {
            checks.retain(|check| check.name != "gguf header");
            nemochonk_checks(ctx.model_dir, ctx.tokenizer_dir, ctx.candidate, &mut checks);
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
        PreflightKind::Inkling2 => {
            inkling2_preflight(ctx.model_dir, ctx.tokenizer_dir, ctx.candidate, checks)
        }
        PreflightKind::Gemma4 => {
            if let Err(error) = crate::family::gemma::gemma4::serve::check_backend(
                ctx.model_dir,
                &ctx.facts.backends,
            ) {
                checks.push(Check::new("backend", CheckStatus::Fail, error.describe()));
                return shallow_preflight(
                    ctx.model_dir,
                    ctx.tokenizer_dir,
                    ctx.inspection,
                    ctx.family,
                    checks,
                );
            }
            // If tokenizer files are missing, read the vocabulary from the GGUF weights.
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            checks.push(
                match crate::family::gemma::gemma4::serve::check_checkpoint(ctx.model_dir) {
                    Ok(()) => Check::new(
                        "Bolt checkpoint",
                        CheckStatus::Pass,
                        "header and tensor inventory match the Bolt geometry; memory admission runs at load"
                            .to_string(),
                    ),
                    Err(error) => {
                        Check::new("Bolt checkpoint", CheckStatus::Fail, error.describe())
                    }
                },
            );
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
        PreflightKind::Raon1CudaOnly => {
            let metal_opt_in = if ctx.facts.backends.cuda {
                false
            } else {
                match crate::family::raon::raon1::serve::raon_metal_enabled() {
                    Ok(_) => crate::family::raon::raon1::serve::raon_metal_active(),
                    Err(error) => {
                        checks.push(Check::new("backend", CheckStatus::Fail, error.describe()));
                        true
                    }
                }
            };
            if !ctx.facts.backends.cuda && !metal_opt_in {
                checks.push(Check::new(
                    "backend",
                    CheckStatus::Fail,
                    "this family serves on CUDA, or on Apple Silicon native Metal with FIFI_RAON_METAL=1"
                        .to_string(),
                ));
            }
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
        PreflightKind::Qwen36 => {
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            let backend = if ctx.facts.backends.mlx {
                Some(Q36Backend::Mlx)
            } else {
                ctx.facts.backends.cuda.then_some(Q36Backend::Cuda)
            };
            q36_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                Q36Inputs {
                    candidate: ctx.candidate,
                    configured: ctx.q36_options,
                },
                ctx.facts,
                backend,
                checks,
            )
        }
        PreflightKind::FlashNext => {
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            rows_or_shallow(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                ctx.candidate,
                ctx.facts,
                checks,
                crate::family::qwen::flash_next::preflight_rows_entry(),
            )
        }
        PreflightKind::Flint => {
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            flint_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.candidate,
                ctx.facts,
                checks,
            )
        }
        PreflightKind::MuseGlimmer => muse_glimmer_preflight(ctx, checks),
        PreflightKind::Shallow => {
            gguf_tokenizer_check(ctx.inspection, &mut checks);
            shallow_preflight(
                ctx.model_dir,
                ctx.tokenizer_dir,
                ctx.inspection,
                ctx.family,
                checks,
            )
        }
    }
}

fn inkling2_gguf_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    inspection: &ModelInspection,
    candidate: &Candidate,
    facts: &HardwareFacts,
    mut checks: Vec<Check>,
) -> PreflightReport {
    use crate::family::inkling::inkling2_mini;
    for file in inspection.inkling_ggufs() {
        let geometry = file.inkling2_loop.as_ref().expect("Inkling GGUF geometry");
        let (status, detail) = match geometry {
            Ok(g) => (
                CheckStatus::Pass,
                format!(
                    "single-file checkpoint, {} physical layers, {} layer visits ({} global, {} sliding-window), loop {}..{} x{}, hidden {}, {} of {} experts, context {}, window {}",
                    g.physical_layers,
                    g.logical_layers,
                    g.global_layers,
                    g.local_layers,
                    g.core_start,
                    g.core_end,
                    g.passes,
                    g.hidden_size,
                    g.experts_per_token,
                    g.experts,
                    g.context_length,
                    g.sliding_window,
                ),
            ),
            Err(error) => (CheckStatus::Fail, error.clone()),
        };
        checks.push(Check::new(
            "Inkling 2 Mini GGUF layout",
            status,
            format!("{}: {detail}", file.file),
        ));
        if let Some(tensors) = &file.inkling2_tensors {
            let (status, detail) = match tensors {
                Ok(()) => (
                    CheckStatus::Pass,
                    "required tensor dimensions and encodings match",
                ),
                Err(error) => (CheckStatus::Fail, error.as_str()),
            };
            checks.push(Check::new(
                "Inkling 2 Mini GGUF tensors",
                status,
                format!("{}: {detail}", file.file),
            ));
        }
    }
    if inspection.inkling_ggufs().count() > 1 {
        let error = inspection.inkling_gguf().unwrap_err();
        checks.push(Check::new(
            "Inkling 2 Mini GGUF model",
            CheckStatus::Fail,
            error.describe(),
        ));
    }
    for sidecar in &inspection.gguf_files {
        if matches!(sidecar.architecture.as_deref(), Some("clip" | "dflash")) {
            checks.push(Check::new(
                "Inkling 2 Mini GGUF sidecar",
                CheckStatus::Info,
                format!("{} is outside text execution", sidecar.file),
            ));
        }
    }
    let plan = if candidate.kv_dtype.as_deref().is_some_and(|kv| kv != "bf16") {
        Err(crate::EngError::BadRequest(
            "Inkling 2 Mini GGUF text requires BF16 KV".into(),
        ))
    } else if candidate.prefill_rows.is_some_and(|rows| rows != 1) {
        Err(crate::EngError::BadRequest(
            "Inkling 2 Mini GGUF prefill uses one token per forward pass".into(),
        ))
    } else {
        inkling2_mini::gguf::preflight_plan(candidate.context_limit)
    };
    let backend = if facts.backends.mlx {
        inkling2_mini::factory::check_gguf_backend()
    } else {
        Err(crate::EngError::BadRequest(
            "Inkling 2 Mini GGUF requires --features native-mlx on Apple Silicon".into(),
        ))
    };
    inkling2_text_report(
        model_dir,
        tokenizer_dir,
        checks,
        plan,
        backend,
        "Inkling 2 Mini GGUF text plan",
        "experimental Apple Silicon GGUF expert projections on Metal with pinned publisher tokenizer sidecar",
    )
}

// Facts in, rows out: one function per family behind the dispatch, so the
// report grows by a dispatch line, not a hand-written arm per family. The
// shape itself lives with the shared trait, in family::plan_rows.
use crate::family::plan_rows::{RowsFit, RowsRequest, RowsSource};

/// The report every deep arm finishes with: the shared dimensions and verdict
/// over the arm's checks, qualification and decisions. `estimate` is what the
/// arm measured and the report stores. `fit_estimate` is where a rows family
/// restates its context fit as the fields the shared verdict reads. That
/// parameter feeds only the verdict and dimensions and is never stored.
#[allow(clippy::too_many_arguments)] // the report's identity, checks, estimate, rows and qualification are one composition, not a config object
fn finish_report(
    model_dir: &Path,
    tokenizer_dir: &Path,
    family: Option<String>,
    mut checks: Vec<Check>,
    estimate: Option<&Estimate>,
    fit_estimate: Option<&Estimate>,
    decisions: Vec<PlanDecision>,
    qualification: Qualification,
) -> PreflightReport {
    let fit = fit_estimate.or(estimate);
    // The window conformance record is informational: the verdict and dimensions read only
    // Fail/Warn, so appending it here changes no decision on any family arm.
    checks.push(Check::new(
        "window conformance",
        CheckStatus::Info,
        crate::family::step::window_conformance::window_conformance_summary(),
    ));
    let dimensions = q36_dimensions(&checks, fit, qualification);
    let (verdict, next_step) = q36_verdict(&checks, fit, qualification);
    PreflightReport {
        model_dir: model_dir.to_path_buf(),
        tokenizer_dir: tokenizer_dir.to_path_buf(),
        family,
        verdict,
        dimensions,
        checks,
        decisions,
        estimate: estimate.cloned(),
        next_step,
    }
}

/// This is the report a `RowsSource` family gets. No byte estimate is composed
/// for these families, and load-time admission stays authoritative. The report
/// holds:
/// - the source's rows as the decisions,
/// - its refusal as one failed check in the loader's own voice,
/// - a fact it could not probe as a warning (not the pack's fault),
/// - the configured context's fit as data, a constrained verdict with a
///   warning, not a pass.
#[allow(clippy::too_many_arguments)] // forwarding the arm's inputs; the family grouping lives in the source, not here
fn rows_arm(
    model_dir: &Path,
    tokenizer_dir: &Path,
    family: Option<String>,
    source: RowsSource,
    candidate: &Candidate,
    facts: &HardwareFacts,
    qualification: Qualification,
    mut checks: Vec<Check>,
) -> PreflightReport {
    let (rows, note, fit) = match source(&RowsRequest {
        model_dir,
        tokenizer_dir,
        context: candidate.context_limit,
        kv_dtype: candidate.kv_dtype.as_deref(),
        prefill_rows: candidate.prefill_rows,
        facts,
    }) {
        Ok(answer) => answer,
        Err(error) => {
            checks.push(Check::new(
                "load plan",
                CheckStatus::Fail,
                format!(
                    "the load would refuse this pack: {}",
                    super::describe_error(&error)
                ),
            ));
            return finish_report(
                model_dir,
                tokenizer_dir,
                family,
                checks,
                None,
                None,
                Vec::new(),
                qualification,
            );
        }
    };
    let (status, detail, constrained) = match fit {
        // Only the fields the shared verdict and dimensions read; the rest
        // stay empty because no byte estimate was measured.
        RowsFit::Constrained { requested, largest } => (
            CheckStatus::Warn,
            format!(
                "the requested {requested} positions do not fit; the largest fitting context is {largest}, a multiple of 1024 — a proposal, never applied; {note}"
            ),
            Some(Estimate {
                weight_bytes: 0,
                kv_bytes_per_position: 0,
                context_limit: requested,
                kv_bytes: 0,
                fixed_state_bytes: 0,
                total_bytes: 0,
                budget_kind: String::new(),
                budget_free_bytes: None,
                budget_limit_bytes: None,
                budget_limit_is_policy_share: false,
                largest_fitting_context: Some(largest),
                largest_fitting_sequences: None,
                admission_charges_bytes: 0,
                admission_charge_terms: Vec::new(),
                fit: ResourceFit::DoesNotFit,
                borderline: false,
            }),
        ),
        RowsFit::Fits if !rows.is_empty() => (
            CheckStatus::Pass,
            format!(
                "{} decision rows from the same open, walk and plan the loader runs; {note}",
                rows.len()
            ),
            None,
        ),
        // A grammar that answers Fits carries rows; Unknown never does.
        // The defensive arm keeps a stray empty answer a warning, not a
        // pass.
        RowsFit::Unknown | RowsFit::Fits => {
            (CheckStatus::Warn, format!("no decision rows: {note}"), None)
        }
    };
    checks.push(Check::new("load plan", status, detail));
    finish_report(
        model_dir,
        tokenizer_dir,
        family,
        checks,
        None,
        constrained.as_ref(),
        rows,
        qualification,
    )
}

/// The rows-or-shallow dispatch is the rows arm for a build that carries the
/// family's entry and the shallow report for a build without it. A build
/// without the load path must not call the family unsupported. The
/// qualification comes from this caller, not the arm.
#[allow(clippy::too_many_arguments)] // a router over the arm's inputs plus the build's entry
fn rows_or_shallow(
    model_dir: &Path,
    tokenizer_dir: &Path,
    inspection: &ModelInspection,
    family: Option<String>,
    candidate: &Candidate,
    facts: &HardwareFacts,
    checks: Vec<Check>,
    entry: Option<RowsSource>,
) -> PreflightReport {
    match entry {
        Some(source) => rows_arm(
            model_dir,
            tokenizer_dir,
            family,
            source,
            candidate,
            facts,
            Qualification::Experimental,
            checks,
        ),
        None => shallow_preflight(model_dir, tokenizer_dir, inspection, family, checks),
    }
}

fn inventory_checks(inspection: &ModelInspection, checks: &mut Vec<Check>) {
    for fact in &inspection.gguf_files {
        checks.push(Check::new(
            "gguf header",
            CheckStatus::Pass,
            format!(
                "{}: {} bytes, {} tensors{}",
                fact.file,
                fact.file_bytes,
                fact.tensor_count,
                fact.architecture
                    .as_deref()
                    .map_or(String::new(), |arch| format!(", architecture {arch}")),
            ),
        ));
    }
    for error in &inspection.gguf_errors {
        checks.push(Check::new("gguf header", CheckStatus::Fail, error.clone()));
    }
    if inspection.safetensors_files > 0 {
        checks.push(Check::new(
            "safetensors shards",
            CheckStatus::Info,
            format!(
                "{} files, {} bytes (contents are the loader's check, not inspected here)",
                inspection.safetensors_files, inspection.safetensors_bytes
            ),
        ));
    }
    if inspection.weight_bytes() == 0 {
        checks.push(Check::new(
            "weights",
            CheckStatus::Fail,
            "no .gguf or .safetensors weight files in the directory".to_string(),
        ));
    }
    if inspection.tokenizer_missing.is_empty() {
        checks.push(Check::new(
            "tokenizer files",
            CheckStatus::Pass,
            "all four tokenizer files are present".to_string(),
        ));
    } else {
        checks.push(Check::new(
            "tokenizer files",
            CheckStatus::Fail,
            format!(
                "missing {} in the tokenizer directory",
                inspection.tokenizer_missing.join(", ")
            ),
        ));
    }
}

fn identify_family(
    inspection: &ModelInspection,
    candidate: &Candidate,
    checks: &mut Vec<Check>,
) -> Option<String> {
    if let Some(family) = &candidate.family {
        if crate::family::registry::is_known_family(family) {
            checks.push(Check::new(
                "family",
                CheckStatus::Pass,
                format!("{family} (given) is recognized by this build"),
            ));
            return Some(family.clone());
        }
        checks.push(Check::new(
            "family",
            CheckStatus::Fail,
            format!(
                "family {family} is not recognized by this build (supported: {})",
                crate::family::registry::family_names_joined()
            ),
        ));
        return None;
    }
    // Inference, deliberately narrow: only an unambiguous `config.json`
    // model_type that exactly one registered family accepts. Conflicting
    // evidence asks the user to name the family rather than guessing.
    if let Some(family) = inspection.detected_family() {
        checks.push(Check::new(
            "family",
            CheckStatus::Pass,
            format!("config.json model_type matches {family}"),
        ));
        return Some(family.to_string());
    }
    let by_architecture = inspection.gguf_files.iter().find_map(|fact| {
        crate::family::registry::gguf_architecture_families()
            .find(|(architecture, _)| fact.architecture.as_deref() == Some(*architecture))
            .map(|(architecture, family)| (fact, architecture, family))
    });
    if let Some((fact, architecture, family)) = by_architecture {
        checks.push(Check::new(
            "family",
            CheckStatus::Pass,
            format!(
                "{} has architecture {architecture}, which is the {family} family",
                fact.file
            ),
        ));
        return Some(family.to_string());
    }
    if inspection.has_nemochonk_checkpoint() {
        checks.push(Check::new(
            "family",
            CheckStatus::Pass,
            format!(
                "{} carries the consolidated safetensors NemoChonk checkpoint (params.json and index)",
                inspection.weights_path.display()
            ),
        ));
        return Some(crate::family::nemochonk::FAMILY.to_string());
    }
    if inspection.gguf_files.iter().any(|fact| {
        fact.decision_type.as_deref() == Some(crate::family::qwen::sensenova::decision::KIND)
    }) {
        checks.push(Check::new(
            "family",
            CheckStatus::Pass,
            format!(
                "{} declares decision.type={}, which is the {} family",
                inspection.weights_path.display(),
                crate::family::qwen::sensenova::decision::KIND,
                crate::family::qwen::sensenova::decision::FAMILY,
            ),
        ));
        return Some(crate::family::qwen::sensenova::decision::FAMILY.to_string());
    }
    checks.push(Check::new(
        "family",
        CheckStatus::Fail,
        format!(
            "the family cannot be identified from this directory; pass --family (supported: {})",
            crate::family::registry::family_names_joined()
        ),
    ));
    None
}

fn sensenova_checks(
    model: &Path,
    tokenizer: &Path,
    candidate: &Candidate,
    checks: &mut Vec<Check>,
) {
    use crate::family::qwen::sensenova::serve::select_gguf;
    use crate::server::config::check_sensenova_tokenizer_path;
    use crate::tokenizer::gguf::GgufTokenizer;

    checks.retain(|check| check.name != "tokenizer files");
    if candidate.kv_dtype.is_some() || candidate.prefill_rows.is_some() {
        checks.push(Check::new(
            "options",
            CheckStatus::Fail,
            "SenseNova uses fixed KV storage and prefill width".to_string(),
        ));
    }
    let built = check_sensenova_tokenizer_path(model, tokenizer)
        .map_err(|error| error.0)
        .and_then(|()| select_gguf(model).map_err(|error| error.describe()))
        .and_then(|path| {
            GgufTokenizer::read_alone(&path)
                .and_then(|tokenizer| tokenizer.parts())
                .map(|_| path)
                .map_err(|error| error.describe())
        });
    let outcome = match built {
        Ok(path) => {
            checks.push(Check::new(
                "gguf header",
                CheckStatus::Pass,
                format!(
                    "{} is the one weights file this family reads; other .gguf files in the directory are ignored",
                    path.display()
                ),
            ));
            Check::new(
                "tokenizer files",
                CheckStatus::Pass,
                format!("the tokenizer is embedded in {}", path.display()),
            )
        }
        Err(error) => Check::new("weights and tokenizer", CheckStatus::Fail, error),
    };
    checks.push(outcome);
}

fn sensenova_decision_checks(
    model: &Path,
    tokenizer: &Path,
    candidate: &Candidate,
    checks: &mut Vec<Check>,
) {
    use crate::family::qwen::sensenova::decision::select_gguf;
    use crate::server::config::check_sensenova_tokenizer_path;
    use crate::tokenizer::gguf::GgufTokenizer;

    checks.retain(|check| check.name != "tokenizer files");
    if candidate.kv_dtype.is_some()
        || candidate.prefill_rows.is_some()
        || candidate.context_limit.is_some()
    {
        checks.push(Check::new(
            "options",
            CheckStatus::Fail,
            "SenseNova-Decision uses the model's fixed context and has no KV cache".to_string(),
        ));
    }
    let built = check_sensenova_tokenizer_path(model, tokenizer)
        .map_err(|error| error.0)
        .and_then(|()| select_gguf(model).map_err(|error| error.describe()))
        .and_then(|path| {
            GgufTokenizer::read_alone(&path)
                .and_then(|tokenizer| tokenizer.parts())
                .map(|_| path)
                .map_err(|error| error.describe())
        });
    let outcome = match built {
        Ok(path) => {
            checks.push(Check::new(
                "gguf header",
                CheckStatus::Pass,
                format!("{} is the SenseNova-Decision checkpoint", path.display()),
            ));
            Check::new(
                "tokenizer files",
                CheckStatus::Pass,
                format!("the tokenizer is embedded in {}", path.display()),
            )
        }
        Err(error) => Check::new("weights and tokenizer", CheckStatus::Fail, error),
    };
    checks.push(outcome);
}

fn nemochonk_checks(
    model: &Path,
    tokenizer: &Path,
    candidate: &Candidate,
    checks: &mut Vec<Check>,
) {
    use crate::family::NEMOCHONK_PROTOCOL;
    use crate::family::NEMOCHONK_TEMPLATE;
    use crate::family::nemochonk::checkpoint::CheckpointManifest;
    use crate::family::nemochonk::serve::{Backend, select_backend};
    use crate::server::config::check_nemochonk_tokenizer_path;
    use crate::tokenizer::tekken::{
        bundle_from_tekken_dir_with_template, bundle_from_tekken_for_gguf,
    };

    checks.retain(|check| check.name != "tokenizer files");
    if candidate.kv_dtype.is_some() || candidate.prefill_rows.is_some() {
        checks.push(Check::new(
            "options",
            CheckStatus::Fail,
            "NemoChonk uses fixed F32 KV storage and prefill width".to_string(),
        ));
    }
    let built = check_nemochonk_tokenizer_path(model, tokenizer)
        .map_err(|error| error.0)
        .and_then(|()| select_backend(model).map_err(|error| error.describe()))
        .and_then(|backend| match backend {
            Backend::Gguf(path) => bundle_from_tekken_for_gguf(
                &path,
                tokenizer,
                NEMOCHONK_PROTOCOL,
                NEMOCHONK_TEMPLATE,
            )
            .map(|_| (true, path))
            .map_err(|error| error.describe()),
            Backend::Checkpoint(directory) => bundle_from_tekken_dir_with_template(
                tokenizer,
                NEMOCHONK_PROTOCOL,
                NEMOCHONK_TEMPLATE,
            )
            .map_err(|error| error.describe())
            .and_then(|_| {
                CheckpointManifest::open(&directory)
                    .map(|_| (false, directory))
                    .map_err(|error| error.describe())
            }),
        });
    let outcome = match built {
        Ok((true, path)) => {
            checks.push(Check::new(
                "gguf header",
                CheckStatus::Pass,
                format!(
                    "{} selects the NemoChonk GGUF set this family reads; all declared shards load together",
                    path.display()
                ),
            ));
            Check::new(
                "tokenizer files",
                CheckStatus::Pass,
                format!(
                    "the official Tekken v15 asset in {} matches the tokenizer metadata of {} and its protocol markers validate",
                    tokenizer.display(),
                    path.display()
                ),
            )
        }
        Ok((false, directory)) => {
            checks.push(Check::new(
                "checkpoint header",
                CheckStatus::Pass,
                format!(
                    "{} is the consolidated safetensors checkpoint; params.json, the index, and every declared shard header validate",
                    directory.display()
                ),
            ));
            Check::new(
                "tokenizer files",
                CheckStatus::Pass,
                format!(
                    "the official Tekken v15 tokenizer of {} and its protocol markers validate",
                    tokenizer.display()
                ),
            )
        }
        Err(error) => Check::new("weights and tokenizer", CheckStatus::Fail, error),
    };
    checks.push(outcome);
}

/// Check embedded tokenizer metadata where side files are missing. An explicit GGUF supplies
/// its own metadata. A directory uses the vocabulary-bearing file that the loader would find.
fn gguf_tokenizer_check(inspection: &ModelInspection, checks: &mut Vec<Check>) {
    if inspection.tokenizer_missing.is_empty() {
        return;
    }
    let Ok(Some(path)) = crate::tokenizer::gguf::vocabulary_gguf(&inspection.weights_path) else {
        return;
    };
    checks.retain(|check| check.name != "tokenizer files");
    let reader = if crate::family::gguf_select::is_gguf_file(&inspection.weights_path) {
        crate::tokenizer::gguf::GgufTokenizer::read_alone
    } else {
        crate::tokenizer::gguf::GgufTokenizer::read
    };
    let built = reader(&path).and_then(|tokenizer| tokenizer.parts().map(|_| ()));
    let file = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    checks.push(match built {
        Ok(()) => Check::new(
            "tokenizer files",
            CheckStatus::Pass,
            format!("the tokenizer is read from {file}"),
        ),
        Err(error) => Check::new("tokenizer files", CheckStatus::Fail, error.describe()),
    });
}

fn any_failed(checks: &[Check]) -> bool {
    checks.iter().any(|c| c.status == CheckStatus::Fail)
}

fn any_warned(checks: &[Check]) -> bool {
    checks.iter().any(|c| c.status == CheckStatus::Warn)
}

/// Inkling's header plan is available independently of the serving opt-in.
fn inkling2_mini_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    candidate: &Candidate,
    facts: &HardwareFacts,
    mut checks: Vec<Check>,
) -> PreflightReport {
    use crate::family::inkling::inkling2_mini;
    let plan = if candidate.kv_dtype.as_deref().is_some_and(|kv| kv != "bf16") {
        Err(crate::EngError::BadRequest(
            "Inkling 2 Mini text requires BF16 KV".into(),
        ))
    } else {
        inkling2_mini::inspect(model_dir, candidate.context_limit, candidate.prefill_rows)
    };
    let plan = plan.inspect(|_| {
        checks.push(Check::new(
            "Inkling 2 Mini expert layout",
            CheckStatus::Pass,
            "fixed-loop config, shard inventory and mixed expert layout verified from headers"
                .into(),
        ));
    });
    let backend = if facts.backends.mlx {
        inkling2_mini::factory::check_backend()
    } else {
        Err(crate::EngError::BadRequest(
            "Inkling 2 Mini requires --features native-mlx on Apple Silicon".into(),
        ))
    };
    inkling2_text_report(
        model_dir,
        tokenizer_dir,
        checks,
        plan,
        backend,
        "Inkling 2 Mini expert layout",
        "experimental Apple Silicon safetensors text, one sequence with bounded prompt prefill and single-token decode",
    )
}

fn inkling2_text_report(
    model_dir: &Path,
    tokenizer_dir: &Path,
    mut checks: Vec<Check>,
    plan: Result<crate::family::inkling::inkling2_mini::HeaderPlan, crate::EngError>,
    backend: Result<(), crate::EngError>,
    plan_check: &str,
    execution: &str,
) -> PreflightReport {
    use crate::family::inkling::inkling2_mini;
    let (decisions, fit) = match plan {
        Ok(plan) => (plan.decisions, plan.budget_fit),
        Err(error) => {
            checks.push(Check::new(plan_check, CheckStatus::Fail, error.describe()));
            (Vec::new(), None)
        }
    };
    if let Err(error) = backend {
        return inkling2_mini_report(
            model_dir,
            tokenizer_dir,
            checks,
            decisions,
            &error.describe(),
            "Use the header plan to size an experimental single-sequence text worker.",
        );
    }

    if !any_failed(&checks) {
        let (status, detail) = match inkling2_mini::factory::load_tokenizer(tokenizer_dir) {
            Ok(_) => (
                CheckStatus::Pass,
                "Inkling tokenizer and template loaded".into(),
            ),
            Err(error) => (CheckStatus::Fail, error.describe()),
        };
        checks.push(Check::new("Inkling 2 Mini tokenizer", status, detail));
    }
    checks.push(Check::new(
        "text execution",
        CheckStatus::Info,
        execution.to_string(),
    ));
    let compatibility = if any_failed(&checks) {
        Compatibility::Unsupported
    } else {
        Compatibility::Supported
    };
    let (verdict, next_step) = match (compatibility, fit) {
        (Compatibility::Unsupported, _) => (
            Verdict::Unsupported,
            "Fix the failed checks before trying the Inkling text worker.",
        ),
        (_, Some(false)) => (
            Verdict::ResourceConstrained,
            "Reduce the requested context or raise the configured working-set ceiling within Metal's limit.",
        ),
        _ => (
            Verdict::Experimental,
            "The Apple Silicon text worker is available for this checkpoint.",
        ),
    };
    PreflightReport {
        model_dir: model_dir.to_path_buf(),
        tokenizer_dir: tokenizer_dir.to_path_buf(),
        family: Some(inkling2_mini::FAMILY.into()),
        verdict,
        dimensions: Dimensions {
            compatibility,
            qualification: Qualification::Experimental,
            resource_fit: match fit {
                Some(true) => ResourceFit::Fits,
                Some(false) => ResourceFit::DoesNotFit,
                None => ResourceFit::Unknown,
            },
        },
        checks,
        decisions,
        estimate: None,
        next_step: next_step.into(),
    }
}

fn inkling2_mini_report(
    model_dir: &Path,
    tokenizer_dir: &Path,
    mut checks: Vec<Check>,
    decisions: Vec<PlanDecision>,
    execution_detail: &str,
    next_step: &str,
) -> PreflightReport {
    checks.push(Check::new(
        "text execution",
        CheckStatus::Fail,
        execution_detail.into(),
    ));
    PreflightReport {
        model_dir: model_dir.to_path_buf(),
        tokenizer_dir: tokenizer_dir.to_path_buf(),
        family: Some(crate::family::inkling::inkling2_mini::FAMILY.into()),
        verdict: Verdict::Unsupported,
        dimensions: Dimensions {
            compatibility: Compatibility::Unsupported,
            qualification: Qualification::Unverified,
            resource_fit: ResourceFit::Unknown,
        },
        checks,
        decisions,
        estimate: None,
        next_step: next_step.into(),
    }
}

fn inkling2_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    candidate: &Candidate,
    mut checks: Vec<Check>,
) -> PreflightReport {
    use crate::family::inkling::inkling2::{
        self, DEFAULT_TEXT_CONTEXT, FAMILY, TextBackend, TextSpec,
    };

    let selection = TextBackend::from_env().map(|opt| opt.map(|(backend, _)| backend));
    let backend = selection.as_ref().ok().copied().flatten();
    let context = candidate.context_limit.unwrap_or_else(|| {
        if backend.is_none() {
            return 8192;
        }
        inkling2::text_context().unwrap_or_else(|error| {
            checks.push(Check::new(
                "Inkling context",
                CheckStatus::Fail,
                super::describe_error(&error),
            ));
            DEFAULT_TEXT_CONTEXT
        })
    });
    #[cfg(target_pointer_width = "64")]
    let gguf = inkling2::gguf_path(model_dir);
    #[cfg(not(target_pointer_width = "64"))]
    let gguf = Ok::<Option<PathBuf>, crate::EngError>(None);
    match gguf {
        #[cfg(target_pointer_width = "64")]
        Ok(Some(path)) => match inkling2::GgufPlan::open(&path) {
            Ok(plan) => {
                report_inkling2_plan(&mut checks, &plan.spec, context);
                checks.push(Check::new(
                    "Inkling checkpoint",
                    CheckStatus::Pass,
                    format!(
                        "{} GGUF text tensors validated",
                        plan.header.tensors().len()
                    ),
                ));
                if let Some(backend) = backend {
                    checks.push(inkling2_backend_check(
                        backend,
                        candidate.kv_dtype.as_deref(),
                        context,
                        || inkling2::inspect_gguf_config(&plan, context, tokenizer_dir),
                    ));
                }
            }
            Err(error) => checks.push(Check::new(
                "Inkling checkpoint",
                CheckStatus::Fail,
                super::describe_error(&error),
            )),
        },
        Ok(_) => {
            let config = std::fs::read(model_dir.join("config.json"))
                .map_err(|error| {
                    crate::EngError::Checkpoint(format!("read Inkling config.json: {error}"))
                })
                .and_then(|bytes| TextSpec::from_config(&bytes).map(|spec| (spec, bytes)));
            match config {
                Ok((spec, _bytes)) => {
                    report_inkling2_plan(&mut checks, &spec, context);
                    report_inkling2_checkpoint(&mut checks, model_dir, &spec);
                    #[cfg(target_pointer_width = "64")]
                    if let Some(backend) = backend
                        && !checks.iter().any(|check| check.status == CheckStatus::Fail)
                    {
                        checks.push(inkling2_backend_check(
                            backend,
                            candidate.kv_dtype.as_deref(),
                            context,
                            || inkling2::inspect_cpu_config(&_bytes, &spec, context, tokenizer_dir),
                        ));
                    }
                }
                Err(error) => checks.push(Check::new(
                    "Inkling config",
                    CheckStatus::Fail,
                    super::describe_error(&error),
                )),
            }
        }
        Err(error) => checks.push(Check::new(
            "Inkling checkpoint",
            CheckStatus::Fail,
            super::describe_error(&error),
        )),
    }

    let servable =
        backend.is_some() && !checks.iter().any(|check| check.status == CheckStatus::Fail);
    if backend.is_none() {
        let detail = match selection {
            Err(error) => super::describe_error(&error),
            _ => inkling2::enable_text_backend(),
        };
        checks.push(Check::new("generation backend", CheckStatus::Fail, detail));
    }
    PreflightReport {
        model_dir: model_dir.to_path_buf(),
        tokenizer_dir: tokenizer_dir.to_path_buf(),
        family: Some(FAMILY.to_string()),
        verdict: if servable {
            Verdict::Experimental
        } else {
            Verdict::Unsupported
        },
        dimensions: Dimensions {
            compatibility: if servable {
                Compatibility::Supported
            } else {
                Compatibility::Unsupported
            },
            qualification: if servable {
                Qualification::Experimental
            } else {
                Qualification::Unverified
            },
            resource_fit: ResourceFit::Unknown,
        },
        checks,
        decisions: Vec::new(),
        estimate: None,
        next_step: if servable {
            "Use the Inkling family in a fifisrv config to try text generation.".into()
        } else {
            "Address the failed Inkling checks above.".into()
        },
    }
}

fn report_inkling2_checkpoint(
    checks: &mut Vec<Check>,
    model_dir: &Path,
    spec: &crate::family::inkling::inkling2::TextSpec,
) {
    let (status, detail) =
        match crate::family::inkling::inkling2::inspect_checkpoint(model_dir, spec) {
            Ok(facts) => (
                CheckStatus::Pass,
                format!(
                    "{} tensors, {} payload bytes, {} NVFP4 and {} MXFP8 expert layers",
                    facts.tensors, facts.payload_bytes, facts.nvfp4_layers, facts.mxfp8_layers
                ),
            ),
            Err(error) => (CheckStatus::Fail, super::describe_error(&error)),
        };
    checks.push(Check::new("Inkling checkpoint", status, detail));
}

#[cfg(target_pointer_width = "64")]
fn inkling2_backend_check(
    backend: crate::family::inkling::inkling2::TextBackend,
    kv_dtype: Option<&str>,
    context: u32,
    validate: impl FnOnce() -> Result<(), crate::EngError>,
) -> Check {
    let (status, detail) = if kv_dtype.is_some_and(|dtype| dtype != "f32") {
        (
            CheckStatus::Fail,
            "Inkling text serving uses host F32 KV".into(),
        )
    } else {
        match validate() {
            Ok(()) => (
                CheckStatus::Warn,
                format!(
                    "experimental {} text backend, host F32 KV, one sequence, at most {} total tokens",
                    backend.name(),
                    context
                ),
            ),
            Err(error) => (CheckStatus::Fail, super::describe_error(&error)),
        }
    };
    Check::new("generation backend", status, detail)
}

fn report_inkling2_plan(
    checks: &mut Vec<Check>,
    spec: &crate::family::inkling::inkling2::TextSpec,
    context: u32,
) {
    match spec.kv_plan(context) {
        Ok(plan) => checks.push(Check::new(
            "Inkling text plan",
            CheckStatus::Pass,
            format!(
                "{} stored layers, {} local and {} global layer visits; BF16 KV at {} tokens is {} bytes with local windows or {} bytes with full caches",
                spec.stored_layers(), plan.local_visits, plan.global_visits, plan.context,
                plan.windowed_bytes, plan.all_full_bytes
            ),
        )),
        Err(error) => checks.push(Check::new("Inkling text plan", CheckStatus::Fail, super::describe_error(&error))),
    }
}

fn shallow_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    _inspection: &ModelInspection,
    family: Option<String>,
    mut checks: Vec<Check>,
) -> PreflightReport {
    let (verdict, next_step) = if any_failed(&checks) || family.is_none() {
        (
            Verdict::Unsupported,
            "Fix the failed checks above; nothing here is loaded until they pass.".to_string(),
        )
    } else {
        checks.push(Check::new(
            "memory estimate",
            CheckStatus::Warn,
            "no byte estimate is composed for this family yet; load-time admission will check the plan and refuse with byte counts if it does not fit".to_string(),
        ));
        (
            Verdict::Experimental,
            "The directory shape is plausible but this family is not qualified end to end from preflight; serve it and read the engine start lines for the admission result.".to_string(),
        )
    };
    let dimensions = Dimensions {
        compatibility: if verdict == Verdict::Unsupported {
            Compatibility::Unsupported
        } else {
            Compatibility::Unverified
        },
        qualification: Qualification::Unverified,
        resource_fit: ResourceFit::Unknown,
    };
    PreflightReport {
        model_dir: model_dir.to_path_buf(),
        tokenizer_dir: tokenizer_dir.to_path_buf(),
        family,
        verdict,
        dimensions,
        checks,
        decisions: Vec::new(),
        estimate: None,
        next_step,
    }
}

struct Q36Inputs<'a> {
    candidate: &'a Candidate,
    configured: Option<&'a Q36Options>,
}

/// The settings a CUDA start serves once the card has chosen the cache form and context the config
/// left open. The choice is the start's own (`cuda::start::planned_fit`), read from the card now.
/// The note names it. A choice that cannot be made here leaves the resolved defaults and says so.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn card_planned(
    settings: crate::family::qwen::qwen36::settings::Q36Settings,
    backend: crate::family::settings_types::Backend,
    facts: &HardwareFacts,
) -> (
    crate::family::qwen::qwen36::settings::Q36Settings,
    Option<String>,
) {
    use crate::family::qwen::qwen36::settings::Q36Settings;
    use crate::family::settings_types::Backend;
    let device_present = facts.cuda.device_count.as_ref().is_some_and(|n| *n > 0);
    if backend != Backend::Cuda || !(settings.kv_auto || settings.context_auto) || !device_present {
        return (settings, None);
    }
    match crate::family::qwen::qwen36::cuda::start::planned_fit(&settings) {
        Ok(Some((kv, context_limit))) => (
            Q36Settings {
                kv,
                context_limit,
                ..settings
            },
            Some("; chosen from the card as the start chooses it".to_string()),
        ),
        Ok(None) => (settings, None),
        Err(error) => (
            settings,
            Some(format!(
                "; the card choice could not be made here ({}), so these are the defaults",
                super::describe_error(&error)
            )),
        ),
    }
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn card_planned(
    settings: crate::family::qwen::qwen36::settings::Q36Settings,
    _backend: crate::family::settings_types::Backend,
    _facts: &HardwareFacts,
) -> (
    crate::family::qwen::qwen36::settings::Q36Settings,
    Option<String>,
) {
    (settings, None)
}

fn q36_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    inspection: &ModelInspection,
    inputs: Q36Inputs<'_>,
    facts: &HardwareFacts,
    backend: Option<Q36Backend>,
    mut checks: Vec<Check>,
) -> PreflightReport {
    use crate::family::qwen::qwen36::settings::{Q36Env, Q36Settings};
    use crate::family::settings_types::Backend;

    let family = Some(crate::family::qwen::qwen36::factory::FAMILY.to_string());
    let finish = |checks: Vec<Check>,
                  estimate: Option<Estimate>,
                  decisions: Vec<PlanDecision>,
                  qualification: Qualification| {
        finish_report(
            model_dir,
            tokenizer_dir,
            family.clone(),
            checks,
            estimate.as_ref(),
            None,
            decisions,
            qualification,
        )
    };

    let Some(backend) = backend else {
        checks.push(Check::new(
            "backend",
            CheckStatus::Fail,
            "no GPU backend is compiled into this build (build with --features native-cuda on Linux or native-mlx on Apple Silicon); this binary cannot serve this family".to_string(),
        ));
        return finish(checks, None, Vec::new(), Qualification::Unverified);
    };
    checks.push(Check::new(
        "backend",
        CheckStatus::Pass,
        format!(
            "{} backend is compiled in{}",
            match backend {
                Backend::Cuda => "CUDA",
                Backend::Mlx => "MLX",
            },
            match (backend, facts.cuda.device_count.as_ref()) {
                (Backend::Cuda, Some(n)) if *n == 0 => ", but no CUDA device is present",
                _ => "",
            }
        ),
    ));
    if backend == Backend::Cuda && facts.cuda.device_count.as_ref().is_some_and(|n| *n > 1) {
        checks.push(Check::new(
            "devices",
            CheckStatus::Info,
            "more than one CUDA device is present; this estimate is for device 0 alone (the default). A cuda_devices plan is admitted by its own placement planner at load, with per-device budgets this check does not reproduce".to_string(),
        ));
    }
    if backend == Backend::Cuda && facts.cuda.device_count.as_ref() == Some(&0) {
        checks.last_mut().expect("backend check").status = CheckStatus::Fail;
        return finish(checks, None, Vec::new(), Qualification::Unverified);
    }

    // The factory's own settings resolution applies the same range and combination rules.
    let candidate = inputs.candidate;
    let standalone;
    let options = if let Some(configured) = inputs.configured {
        configured
    } else {
        standalone = Q36Options {
            context_limit: candidate.context_limit,
            kv_dtype: candidate.kv_dtype.clone(),
            ..Q36Options::default()
        };
        &standalone
    };
    let env = Q36Env::from_process(model_dir);
    let settings = match Q36Settings::new(model_dir, tokenizer_dir, Some(options), &env, backend) {
        Ok(settings) => {
            let (settings, chosen) = card_planned(settings, backend, facts);
            checks.push(Check::new(
                "settings",
                CheckStatus::Pass,
                format!(
                    "context {}, kv_dtype {}, activation {} resolve under the {} rules{}",
                    settings.context_limit,
                    crate::family::settings_types::kv_dtype_name(settings.kv),
                    crate::family::settings_types::activation_name(settings.activation),
                    match backend {
                        Backend::Cuda => "CUDA",
                        Backend::Mlx => "MLX",
                    },
                    chosen.unwrap_or_default(),
                ),
            ));
            settings
        }
        Err(error) => {
            checks.push(Check::new(
                "settings",
                CheckStatus::Fail,
                format!(
                    "the engine would refuse these settings: {}",
                    super::describe_error(&error)
                ),
            ));
            return finish(checks, None, Vec::new(), Qualification::Unverified);
        }
    };

    // What a CUDA start refuses before it reads a weight (an EXL3 pack, the speculative window)
    // is refused here with the start's own message.
    if backend == Backend::Cuda
        && let Err(error) = crate::family::qwen::qwen36::settings::check_cuda_serves(&settings)
    {
        checks.push(Check::new(
            "settings",
            CheckStatus::Fail,
            format!(
                "the engine would refuse these settings: {}",
                super::describe_error(&error)
            ),
        ));
        return finish(checks, None, Vec::new(), Qualification::Unverified);
    }

    // The tokenizer verdict is the loader's: bundle load under the
    // family's pin refuses any file that differs from the tested release.
    match crate::family::qwen::qwen36::settings::tokenizer_pin()
        .and_then(|pin| crate::tokenizer::TokenizerBundle::load(tokenizer_dir, &pin))
    {
        Ok(_) => checks.push(Check::new(
            "tokenizer pin",
            CheckStatus::Pass,
            "all four tokenizer files match the tested release (SHA-256 pin)".to_string(),
        )),
        Err(error) => checks.push(Check::new(
            "tokenizer pin",
            CheckStatus::Fail,
            format!(
                "the tokenizer would be refused at load: {}",
                super::describe_error(&error)
            ),
        )),
    }

    // Qualification of this exact combination: the GGUF engine is the qualified one.
    let qualification = Qualification::Qualified;

    // Format vs. directory shape: the resolved weight format must have
    // its files here. Exact checkpoint identity stays the loader's check.
    let mut selected_gguf_bytes = None;
    if backend == Backend::Cuda {
        let (check, bytes) = cuda_gguf_check(model_dir, inspection);
        checks.push(check);
        selected_gguf_bytes = bytes;
    } else if inspection.gguf_files.is_empty() && inspection.safetensors_files > 0 {
        // The MLX arm reads an MLX safetensors pack.
        checks.push(Check::new(
            "weight format",
            CheckStatus::Pass,
            format!(
                "{} MLX safetensors shards are present; exact file identity is verified by the loader",
                inspection.safetensors_files
            ),
        ));
    } else {
        checks.push(Check::new(
            "weight format",
            CheckStatus::Fail,
            "no MLX safetensors pack is in the directory".to_string(),
        ));
    }

    if any_failed(&checks) {
        return finish(checks, None, Vec::new(), qualification);
    }

    let spec = settings.spec;
    let weight_bytes = selected_gguf_bytes.unwrap_or_else(|| inspection.weight_bytes());
    let estimate = match estimate_q36(&spec, &settings, weight_bytes, backend, facts) {
        Ok(estimate) => estimate,
        Err(error) => {
            checks.push(Check::new(
                "memory estimate",
                CheckStatus::Fail,
                format!(
                    "the estimate could not be computed: {}",
                    super::describe_error(&error)
                ),
            ));
            return finish(checks, None, Vec::new(), qualification);
        }
    };
    let demand = estimate
        .weight_bytes
        .saturating_add(estimate.admission_charges_bytes);
    match (estimate.fit, estimate.borderline) {
        (ResourceFit::Fits, _) => checks.push(Check::new(
            "memory estimate",
            CheckStatus::Pass,
            format!(
                "estimated demand {} bytes (weights {} + runtime admission charges {}) fits the {} budget",
                demand,
                estimate.weight_bytes,
                estimate.admission_charges_bytes,
                estimate.budget_kind
            ),
        )),
        (ResourceFit::DoesNotFit, _) => checks.push(Check::new(
            "memory estimate",
            CheckStatus::Fail,
            format!(
                "estimated demand {} bytes (weights {} + runtime admission charges {}) exceed the {} budget; load-time admission is authoritative",
                demand,
                estimate.weight_bytes,
                estimate.admission_charges_bytes,
                estimate.budget_kind
            ),
        )),
        (ResourceFit::Unknown, true) => checks.push(Check::new(
            "memory estimate",
            CheckStatus::Warn,
            format!(
                "estimated demand {} bytes lands inside the measurement band around the {} budget; load-time admission decides",
                demand, estimate.budget_kind
            ),
        )),
        (ResourceFit::Unknown, false) => checks.push(Check::new(
            "memory estimate",
            CheckStatus::Warn,
            format!(
                "estimated {} bytes; no budget could be probed ({}), so fit is unverified",
                estimate.total_bytes, estimate.budget_kind
            ),
        )),
    }
    finish(checks, Some(estimate), Vec::new(), qualification)
}

fn muse_glimmer_preflight(ctx: PreflightCtx<'_>, mut checks: Vec<Check>) -> PreflightReport {
    gguf_tokenizer_check(ctx.inspection, &mut checks);
    let backend_check = if ctx.facts.backends.metal {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            match crate::family::muse_glimmer::metal_serve::check_muse_metal_backend(
                ctx.candidate.context_limit,
            ) {
                Ok(()) => Check::new(
                    "backend",
                    CheckStatus::Pass,
                    "Muse Glimmer native Metal backend is enabled for this build; load-time admission checks unified memory".to_string(),
                ),
                Err(error) => Check::new("backend", CheckStatus::Fail, error.describe()),
            }
        }
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        {
            Check::new(
                "backend",
                CheckStatus::Pass,
                "Muse Glimmer native Metal backend is enabled for this build; load-time admission checks unified memory".to_string(),
            )
        }
    } else if ctx.facts.backends.cuda {
        Check::new(
            "backend",
            CheckStatus::Pass,
            "Muse Glimmer CUDA backend is available in this build; load-time admission checks device and host budgets".to_string(),
        )
    } else {
        Check::new(
            "backend",
            CheckStatus::Fail,
            "Muse Glimmer native backend is not compiled into this build; rebuild with --features native-cuda (Linux) or --features native-metal (Apple Silicon)".to_string(),
        )
    };
    checks.push(backend_check);

    let limits = crate::weights::GgufLimits {
        max_header_bytes: 128 << 20,
        max_tensor_bytes: 8 << 30,
    };
    let parsed =
        (|| -> Result<crate::family::muse_glimmer::MuseGlimmerGgufSpec, crate::EngError> {
            let candidates = crate::family::gguf_select::of_architecture(
                ctx.model_dir,
                crate::family::muse_glimmer::ARCH,
            )?;
            let selected = candidates.first().ok_or_else(|| {
                crate::EngError::Checkpoint(
                    "no valid Muse Glimmer GGUF checkpoint resolved".to_string(),
                )
            })?;
            let weights = crate::weights::GgufWeights::open_any_type(&selected.path, limits, None)?;
            crate::family::muse_glimmer::MuseGlimmerGgufSpec::from_weights(&weights)
        })();
    match parsed {
        Ok(spec) => {
            checks.push(Check::new(
                "Muse Glimmer checkpoint",
                CheckStatus::Pass,
                format!(
                    "{} blocks, hidden {}, {} Q / {} KV heads, head_dim {}, swa {}, context {}",
                    spec.block_count,
                    spec.hidden,
                    spec.heads_q,
                    spec.heads_kv,
                    spec.head_dim,
                    spec.sliding_window,
                    spec.context,
                ),
            ));
            if let Some(requested) = ctx.candidate.context_limit
                && (requested < 2 || u64::from(requested) > spec.context as u64)
            {
                checks.push(Check::new(
                    "context limit",
                    CheckStatus::Fail,
                    format!(
                        "requested context_limit {requested} must be in 2..={}",
                        spec.context
                    ),
                ));
            }
        }
        Err(error) => {
            checks.push(Check::new(
                "Muse Glimmer checkpoint",
                CheckStatus::Fail,
                error.describe(),
            ));
        }
    }
    finish_report(
        ctx.model_dir,
        ctx.tokenizer_dir,
        Some(crate::family::muse_glimmer::FAMILY.to_string()),
        checks,
        None,
        None,
        Vec::new(),
        Qualification::Experimental,
    )
}

/// Flint GGUF serves natively on Linux `native-cuda` and Apple Silicon `native-metal`.
/// Safetensors checkpoints require Apple Silicon `native-mlx` (outside this preflight).
fn flint_preflight(
    model_dir: &Path,
    tokenizer_dir: &Path,
    inspection: &ModelInspection,
    candidate: &Candidate,
    facts: &HardwareFacts,
    mut checks: Vec<Check>,
) -> PreflightReport {
    let native_gguf_backend = facts.backends.cuda || facts.backends.metal;
    if native_gguf_backend && !inspection.gguf_files.is_empty() {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if facts.backends.metal
            && let Err(error) =
                crate::family::flint::metal_serve::check_flint_backend(candidate.context_limit)
        {
            checks.push(Check::new("backend", CheckStatus::Fail, error.describe()));
            return finish_report(
                model_dir,
                tokenizer_dir,
                Some(crate::family::flint::FAMILY.to_string()),
                checks,
                None,
                None,
                Vec::new(),
                Qualification::Unverified,
            );
        }
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        let _ = candidate;
        checks.push(Check::new(
            "backend",
            CheckStatus::Pass,
            "Flint GGUF native backend is available in this build; load-time admission checks device and host budgets".to_string(),
        ));
        return shallow_preflight(
            model_dir,
            tokenizer_dir,
            inspection,
            Some(crate::family::flint::FAMILY.to_string()),
            checks,
        );
    }
    let detail = if !native_gguf_backend {
        "Flint GGUF native backend is not compiled into this build; rebuild with --features native-cuda (Linux) or --features native-metal (Apple Silicon)"
    } else {
        "Flint native CUDA/Metal preflight requires a GGUF checkpoint; safetensors checkpoints require --features native-mlx on Apple Silicon"
    };
    checks.push(Check::new("backend", CheckStatus::Fail, detail.to_string()));
    finish_report(
        model_dir,
        tokenizer_dir,
        Some(crate::family::flint::FAMILY.to_string()),
        checks,
        None,
        None,
        Vec::new(),
        Qualification::Unverified,
    )
}

/// Use the loader's own selection and lightweight identity check. Full content
/// verification and tensor validation still belong to model open.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_gguf_check(model_dir: &Path, _inspection: &ModelInspection) -> (Check, Option<u64>) {
    use crate::family::qwen::qwen36::cuda::start::ALLOW_UNPINNED_VAR;
    gguf_admission_check(model_dir, std::env::var(ALLOW_UNPINNED_VAR).ok().as_deref())
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn gguf_admission_check(model_dir: &Path, raw: Option<&str>) -> (Check, Option<u64>) {
    use crate::family::qwen::qwen36::cuda::start::{
        ALLOW_UNPINNED_VAR, allow_unpinned_wanted, check_gguf_identity, select_gguf,
    };
    let selection = (|| {
        let (path, pinned) = select_gguf(model_dir, allow_unpinned_wanted(raw)?)?;
        check_gguf_identity(&path, false, pinned)?;
        let (_, files) = crate::family::gguf_select::candidates(&path)?;
        Ok::<_, crate::EngError>((path, pinned, files[0].bytes))
    })();
    let (status, detail, bytes) = match selection {
        Ok((path, pinned, bytes)) => {
            let basis = if pinned {
                "preferred checkpoint name".to_string()
            } else {
                format!("unpinned checkpoint; {ALLOW_UNPINNED_VAR}=0 requires the preferred name")
            };
            (
                CheckStatus::Pass,
                format!(
                    "selected {} ({bytes} bytes; {basis}); model open validates it",
                    path.display()
                ),
                Some(bytes),
            )
        }
        Err(error) => (
            CheckStatus::Fail,
            format!(
                "the loader would refuse this checkpoint: {}",
                super::describe_error(&error)
            ),
            None,
        ),
    };
    (Check::new("weight format", status, detail), bytes)
}

/// Only tests can inject CUDA facts in a build without the native selector.
#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn cuda_gguf_check(_model_dir: &Path, inspection: &ModelInspection) -> (Check, Option<u64>) {
    let check = if inspection.gguf_files.is_empty() {
        Check::new(
            "weight format",
            CheckStatus::Fail,
            "weight_format is gguf but no readable .gguf file is in the directory".to_string(),
        )
    } else {
        Check::new(
            "weight format",
            CheckStatus::Warn,
            "the pinned-file identity check lives in the CUDA build; this binary cannot run it"
                .to_string(),
        )
    };
    (check, None)
}

fn q36_dimensions(
    checks: &[Check],
    estimate: Option<&Estimate>,
    qualification: Qualification,
) -> Dimensions {
    // A failed memory estimate is a resource fact, not a compatibility
    // one; every other failed check here means this build cannot serve
    // the directory as asked.
    let incompatible = checks
        .iter()
        .any(|c| c.status == CheckStatus::Fail && c.name != "memory estimate");
    let resource_fit = match estimate {
        Some(estimate) => estimate.fit,
        None => ResourceFit::Unknown,
    };
    Dimensions {
        compatibility: if incompatible {
            Compatibility::Unsupported
        } else {
            Compatibility::Supported
        },
        qualification,
        resource_fit,
    }
}

fn q36_verdict(
    checks: &[Check],
    estimate: Option<&Estimate>,
    qualification: Qualification,
) -> (Verdict, String) {
    if let Some(estimate) = estimate
        && estimate.fit == ResourceFit::DoesNotFit
    {
        let next = match estimate.largest_fitting_context {
            Some(fitting) if fitting >= 2 => format!(
                "Free memory, or serve with a smaller context: the largest estimated fitting context is {fitting} (requested {}). Nothing was changed for you.",
                estimate.context_limit
            ),
            _ => "Free memory or use a smaller checkpoint: even a minimal context does not fit the probed budget.".to_string(),
        };
        return (Verdict::ResourceConstrained, next);
    }
    if any_failed(checks) {
        return (
            Verdict::Unsupported,
            "Fix the failed checks above; preflight ran the same validators the loader runs, so it would refuse the same way.".to_string(),
        );
    }
    if let Some(estimate) = estimate
        && estimate.borderline
    {
        return (
            Verdict::ReadyWithAdjustments,
            "The estimate lands inside the measurement band around the budget, so load-time admission decides: try serving, or pick a smaller context for certainty.".to_string(),
        );
    }
    if qualification == Qualification::Experimental {
        return (
            Verdict::Experimental,
            "Servable, but this combination has not passed its quality gate; treat output quality as unmeasured against the qualified path.".to_string(),
        );
    }
    if any_warned(checks) {
        return (
            Verdict::ReadyWithAdjustments,
            "Read the warnings above, then serve; load-time admission re-checks the plan."
                .to_string(),
        );
    }
    (
        Verdict::Ready,
        "Serve it: fifisrv --config <file> with this directory as model_dir (load-time admission re-checks the plan).".to_string(),
    )
}

/// How many sequences a limit holds once `fixed_bytes` (the weights and the admission terms that do
/// not repeat per sequence) is paid. `sequence_bytes` is what one sequence costs beyond those
/// terms, so the answer is 1 exactly where one sequence's own fit holds.
fn sequences_within(limit: u64, fixed_bytes: u64, sequence_bytes: u64) -> Option<u32> {
    if sequence_bytes == 0 {
        return None;
    }
    let sequences = limit.saturating_sub(fixed_bytes) / sequence_bytes;
    (sequences >= 1).then_some(u32::try_from(sequences).unwrap_or(u32::MAX))
}

fn estimate_q36(
    spec: &crate::family::spec::FamilySpec,
    settings: &crate::family::qwen::qwen36::settings::Q36Settings,
    weight_bytes: u64,
    backend: crate::family::settings_types::Backend,
    facts: &HardwareFacts,
) -> Result<Estimate, crate::EngError> {
    use crate::family::admission_sketch::{
        ADMISSION_UNCERTAINTY_BAND_BYTES, cuda_verdict_and_proposal,
    };
    use crate::family::qwen::qwen36::settings as sketch;
    use crate::family::settings_types::Backend;

    // The one CUDA demand model: the same builder the family's preflight
    // rows call, so the estimate and the rows cannot drift apart.
    // The card start charges the cache form it builds (fp16 for `f32`), not the MLX figure.
    let (per_position, state_bytes, cuda_demand_at): (u64, u64, Box<dyn Fn(u32) -> _>) =
        if backend == Backend::Cuda {
            let (per_position, state, demand) = sketch::card_demand_model(spec, settings.kv)?;
            (per_position, state, Box::new(demand))
        } else {
            let (per_position, state, demand) =
                sketch::cuda_demand_model(spec, settings.kv, settings.activation)?;
            (per_position, state, Box::new(demand))
        };
    let kv_bytes = per_position
        .checked_mul(u64::from(settings.context_limit))
        .ok_or_else(|| {
            crate::EngError::MemoryPlan("preflight KV estimate overflows u64".to_string())
        })?;
    let weights = weight_bytes;
    let total = weights
        .checked_add(kv_bytes)
        .and_then(|sum| sum.checked_add(state_bytes))
        .ok_or_else(|| {
            crate::EngError::MemoryPlan("preflight total estimate overflows u64".to_string())
        })?;

    let (budget_kind, free, limit_is_policy_share) = match backend {
        Backend::Cuda => (
            "free VRAM of device 0, measured now, minus the runtime admission charges below (estimate; load-time admission is authoritative)".to_string(),
            facts.cuda.first_device_free_bytes.clone(),
            false,
        ),
        Backend::Mlx => (
            "available unified memory, measured now".to_string(),
            facts.host.mem_available_bytes.clone(),
            true,
        ),
    };
    let policy = MemoryPolicy::default_share();

    let (free_bytes, limit_bytes, charges, charge_terms, fit, borderline, cuda_proposal) =
        match (&free, backend) {
            (Probe::Measured(free), Backend::Cuda) => {
                let demand = cuda_demand_at(settings.context_limit)?;
                // The charge total is the whole demand (state included); the
                // receipt lists only the five admission terms, as it always has.
                let charges = demand.total_after_weights()?;
                let reserve = crate::family::device_budget::DeviceReserve::new(
                    ADMISSION_UNCERTAINTY_BAND_BYTES,
                )
                .push("staged kv8 rows", demand.staging_bytes)
                .push("part charge", demand.part_charge_bytes)
                .push("spare minimum", demand.spare_min_bytes)
                .push("admission margin", demand.margin_bytes)
                .push("runtime overhead floor", demand.overhead_floor_bytes);
                // The verdict and the proposal are the one shared call the
                // preflight rows also make; the receipt above is the estimate's
                // own composition of the same demand's terms.
                let (verdict, largest_fitting) = cuda_verdict_and_proposal(
                    *free,
                    weights,
                    &cuda_demand_at,
                    per_position,
                    settings.context_limit,
                )?;
                let (fit, borderline) = match verdict {
                    crate::family::admission_sketch::BandVerdict::Fits => {
                        (ResourceFit::Fits, false)
                    }
                    crate::family::admission_sketch::BandVerdict::Borderline => {
                        (ResourceFit::Unknown, true)
                    }
                    crate::family::admission_sketch::BandVerdict::DoesNotFit => {
                        (ResourceFit::DoesNotFit, false)
                    }
                };
                (
                    Some(*free),
                    Some(*free),
                    charges,
                    reserve
                        .charges()
                        .iter()
                        .map(|&(label, bytes)| (label.to_string(), bytes))
                        .collect(),
                    fit,
                    borderline,
                    largest_fitting,
                )
            }
            (Probe::Measured(free), Backend::Mlx) => {
                let limit = policy.limit(*free);
                let fit = if total <= limit {
                    ResourceFit::Fits
                } else {
                    ResourceFit::DoesNotFit
                };
                (Some(*free), Some(limit), 0, Vec::new(), fit, false, None)
            }
            (Probe::Unavailable(_), _) => {
                (None, None, 0, Vec::new(), ResourceFit::Unknown, false, None)
            }
        };

    // A proposal only when the requested context is not a confident fit; the
    // search charges the same paper demand the runtime ledger charges, band
    // included. Not even a minimal context fitting yields None, and the
    // verdict then says so in its own words.
    let proposal_needed = per_position > 0 && (fit == ResourceFit::DoesNotFit || borderline);
    let largest_fitting = if backend == Backend::Cuda {
        cuda_proposal
    } else if !proposal_needed {
        None
    } else {
        let for_kv = limit_bytes
            .unwrap_or(0)
            .saturating_sub(weights.saturating_add(state_bytes));
        let positions = for_kv / per_position;
        (positions >= 2).then_some(u32::try_from(positions).unwrap_or(u32::MAX))
    };
    // The same budget asked the other way: how many full-context sequences it could hold. One
    // sequence costs exactly what that backend's own fit charges for it, so the answer is 1 when
    // the verdict says it fits. The CUDA demand's `state_bytes` already carries the sequence's KV
    // and its state, and `charges` already includes it: subtracting the fixed state again would
    // double-count it and lose a sequence.
    let per_sequence = per_position.saturating_mul(u64::from(settings.context_limit));
    let largest_fitting_sequences = match (limit_bytes, backend) {
        (Some(limit), Backend::Cuda) if per_sequence > 0 => {
            let sequence_bytes = cuda_demand_at(settings.context_limit)?.state_bytes;
            let fixed_bytes = weights.saturating_add(charges.saturating_sub(sequence_bytes));
            sequences_within(limit, fixed_bytes, sequence_bytes)
        }
        (Some(limit), _) if per_sequence > 0 => {
            sequences_within(limit, weights, per_sequence.saturating_add(state_bytes))
        }
        _ => None,
    };
    Ok(Estimate {
        weight_bytes: weights,
        kv_bytes_per_position: per_position,
        context_limit: settings.context_limit,
        kv_bytes,
        fixed_state_bytes: state_bytes,
        total_bytes: total,
        budget_kind: match &free {
            Probe::Measured(_) => budget_kind,
            Probe::Unavailable(reason) => format!("{budget_kind}; unavailable: {reason}"),
        },
        budget_free_bytes: free_bytes,
        budget_limit_bytes: limit_bytes,
        budget_limit_is_policy_share: limit_is_policy_share,
        largest_fitting_context: largest_fitting,
        largest_fitting_sequences,
        admission_charges_bytes: charges,
        admission_charge_terms: charge_terms,
        fit,
        borderline,
    })
}

#[cfg(test)]
mod tests {
    use super::sequences_within;

    #[test]
    fn one_sequence_is_reported_exactly_when_it_fits() {
        assert_eq!(sequences_within(140, 100, 40), Some(1));
        assert_eq!(sequences_within(139, 100, 40), None);
    }

    #[test]
    fn several_sequences_divide_the_remaining_budget() {
        assert_eq!(sequences_within(100 + 3 * 40, 100, 40), Some(3));
        assert_eq!(sequences_within(100 + 3 * 40 - 1, 100, 40), Some(2));
    }

    #[test]
    fn the_cuda_composition_does_not_subtract_the_state_twice() {
        // One CUDA sequence: the demand's `state_bytes` is its KV plus its state plus the device-tip
        // copy, and `charges` already includes it. The fixed part is the weights and the admission
        // terms that do not repeat per sequence.
        let weights = 1_000u64;
        let sequence_bytes = 400 + 50 + 50;
        let terms = 120u64;
        let charges = sequence_bytes + terms;
        let fixed = weights + (charges - sequence_bytes);
        // The budget the verdict calls a fit for one sequence.
        let one = weights + charges;
        assert_eq!(sequences_within(one, fixed, sequence_bytes), Some(1));
        // A second sequence pays its own state as well as its own KV.
        assert_eq!(
            sequences_within(one + sequence_bytes, fixed, sequence_bytes),
            Some(2)
        );
        assert_eq!(
            sequences_within(one + sequence_bytes - 1, fixed, sequence_bytes),
            Some(1)
        );
    }

    #[test]
    fn a_zero_sequence_cost_is_not_a_capacity() {
        assert_eq!(sequences_within(1_000, 100, 0), None);
    }
    use std::path::Path;

    use super::{
        Candidate, Check, CheckStatus, Compatibility, Estimate, PlanAlternative, PlanDecision,
        PlanFixity, Qualification, ResourceFit, Verdict, q36_dimensions, q36_verdict,
    };

    fn estimate(total: u64, limit: Option<u64>, fitting: Option<u32>) -> Estimate {
        let fit = match limit {
            Some(limit) if total <= limit => ResourceFit::Fits,
            Some(_) => ResourceFit::DoesNotFit,
            None => ResourceFit::Unknown,
        };
        Estimate {
            weight_bytes: 100,
            kv_bytes_per_position: 10,
            context_limit: 1000,
            kv_bytes: total.saturating_sub(100),
            fixed_state_bytes: 0,
            total_bytes: total,
            budget_kind: "test budget".into(),
            budget_free_bytes: limit,
            budget_limit_bytes: limit,
            budget_limit_is_policy_share: true,
            largest_fitting_context: fitting,
            largest_fitting_sequences: None,
            admission_charges_bytes: 0,
            admission_charge_terms: Vec::new(),
            fit,
            borderline: false,
        }
    }

    #[test]
    fn an_over_budget_estimate_is_resource_constrained_with_a_proposal() {
        let (verdict, next) = q36_verdict(
            &[],
            Some(&estimate(2000, Some(1000), Some(90))),
            Qualification::Qualified,
        );
        assert_eq!(verdict, Verdict::ResourceConstrained);
        assert!(
            next.contains("largest estimated fitting context is 90"),
            "{next}"
        );
        assert!(next.contains("Nothing was changed"), "{next}");
    }

    #[test]
    fn failures_outrank_warnings_and_warnings_downgrade_ready() {
        let check = |status| Check::new("x", status, String::new());
        assert_eq!(
            q36_verdict(&[check(CheckStatus::Pass)], None, Qualification::Qualified).0,
            Verdict::Ready
        );
        assert_eq!(
            q36_verdict(
                &[check(CheckStatus::Pass), check(CheckStatus::Warn)],
                None,
                Qualification::Qualified
            )
            .0,
            Verdict::ReadyWithAdjustments
        );
        assert_eq!(
            q36_verdict(
                &[check(CheckStatus::Pass), check(CheckStatus::Fail)],
                None,
                Qualification::Qualified
            )
            .0,
            Verdict::Unsupported
        );
    }

    #[test]
    fn the_window_conformance_record_is_info_and_verdict_neutral() {
        let report = super::finish_report(
            Path::new("model"),
            Path::new("tokenizer"),
            None,
            vec![Check::new("x", CheckStatus::Pass, String::new())],
            None,
            None,
            Vec::new(),
            Qualification::Qualified,
        );
        let record = report
            .checks
            .iter()
            .find(|c| c.name == "window conformance")
            .expect("the shared report carries the window conformance record");
        assert_eq!(record.status, CheckStatus::Info);
        assert_eq!(
            record.detail,
            crate::family::step::window_conformance::window_conformance_summary()
        );
        // The verdict and dimensions the same checks reach without the Info record.
        let without: Vec<Check> = report
            .checks
            .iter()
            .filter(|c| c.name != "window conformance")
            .cloned()
            .collect();
        assert_eq!(report.verdict, Verdict::Ready);
        assert_eq!(
            q36_verdict(&without, None, Qualification::Qualified).0,
            report.verdict
        );
        assert_eq!(report.dimensions.compatibility, Compatibility::Supported);
    }

    // ----- the rows arm -----

    fn rows_stub_ok(
        _request: &super::RowsRequest,
    ) -> Result<(Vec<PlanDecision>, String, super::RowsFit), crate::EngError> {
        Ok((
            vec![PlanDecision {
                name: "context".to_string(),
                chosen: "4096 positions".to_string(),
                alternatives: Vec::new(),
                fixed_at: PlanFixity::Start,
                ..Default::default()
            }],
            "a stub note".to_string(),
            super::RowsFit::Fits,
        ))
    }

    fn rows_stub_refused(
        _request: &super::RowsRequest,
    ) -> Result<(Vec<PlanDecision>, String, super::RowsFit), crate::EngError> {
        Err(crate::EngError::BadRequest("the stub refuses".to_string()))
    }

    fn rows_stub_constrained(
        _request: &super::RowsRequest,
    ) -> Result<(Vec<PlanDecision>, String, super::RowsFit), crate::EngError> {
        Ok((
            vec![
                PlanDecision {
                    name: "context".to_string(),
                    chosen: "262144 positions".to_string(),
                    alternatives: vec![PlanAlternative {
                        option: "97280 positions".to_string(),
                        verdict: "fits".to_string(),
                        reason: "largest multiple of 1024 the same plan admits".to_string(),
                    }],
                    fixed_at: PlanFixity::Start,
                    ..Default::default()
                },
                PlanDecision {
                    name: "K/V".to_string(),
                    chosen: "F16 0.05 GiB".to_string(),
                    alternatives: Vec::new(),
                    fixed_at: PlanFixity::Start,
                    ..Default::default()
                },
            ],
            "a stub note".to_string(),
            super::RowsFit::Constrained {
                requested: 262_144,
                largest: 97_280,
            },
        ))
    }

    fn rows_stub_no_facts(
        _request: &super::RowsRequest,
    ) -> Result<(Vec<PlanDecision>, String, super::RowsFit), crate::EngError> {
        Ok((
            Vec::new(),
            "the device's free memory could not be probed: no driver".to_string(),
            super::RowsFit::Unknown,
        ))
    }

    #[test]
    fn the_rows_arm_renders_the_source_rows_as_the_decisions() {
        let report = super::rows_arm(
            Path::new("/m"),
            Path::new("/t"),
            Some("a family".to_string()),
            rows_stub_ok,
            &Candidate::default(),
            &cuda_facts(24 << 30),
            Qualification::Experimental,
            Vec::new(),
        );
        assert_eq!(report.family.as_deref(), Some("a family"));
        assert_eq!(report.decisions.len(), 1);
        assert_eq!(report.decisions[0].chosen, "4096 positions");
        assert_eq!(check_named(&report, "load plan").status, CheckStatus::Pass);
        assert_eq!(report.verdict, Verdict::Experimental);
        assert_eq!(report.dimensions.qualification, Qualification::Experimental);
    }

    #[test]
    fn the_rows_arm_renders_a_source_refusal_as_one_failed_check() {
        let report = super::rows_arm(
            Path::new("/m"),
            Path::new("/t"),
            None,
            rows_stub_refused,
            &Candidate::default(),
            &cuda_facts(24 << 30),
            Qualification::Experimental,
            Vec::new(),
        );
        assert!(report.decisions.is_empty());
        let check = check_named(&report, "load plan");
        assert_eq!(check.status, CheckStatus::Fail);
        assert_eq!(
            check.detail,
            "the load would refuse this pack: the stub refuses"
        );
        assert_eq!(report.verdict, Verdict::Unsupported);
    }

    #[test]
    fn the_flash_family_routes_to_the_rows_arm() {
        let dir = tempfile::tempdir().unwrap();
        let tok = tempfile::tempdir().unwrap();
        let candidate = Candidate {
            family: Some(crate::family::qwen::flash_next::factory::FAMILY.to_string()),
            ..Candidate::default()
        };
        let mut facts = cuda_facts(24 << 30);
        facts.host.mem_total_bytes = crate::capability::Probe::Measured(64 << 30);
        facts.host.mem_available_bytes = crate::capability::Probe::Measured(32 << 30);
        let report = super::preflight(dir.path(), tok.path(), &candidate, &facts)
            .expect("an empty directory is inspectable");
        let check = check_named(&report, "load plan");
        assert_eq!(check.status, CheckStatus::Fail);
        assert!(
            check.detail.contains("the load would refuse this pack:"),
            "{}",
            check.detail
        );
        assert!(report.decisions.is_empty());
        assert_eq!(report.verdict, Verdict::Unsupported);
    }

    #[test]
    fn the_rows_arm_warns_when_the_fit_is_constrained() {
        let report = super::rows_arm(
            Path::new("/m"),
            Path::new("/t"),
            Some("a family".to_string()),
            rows_stub_constrained,
            &Candidate::default(),
            &cuda_facts(24 << 30),
            Qualification::Experimental,
            Vec::new(),
        );
        let check = check_named(&report, "load plan");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(
            check
                .detail
                .contains("the requested 262144 positions do not fit")
                && check.detail.contains("largest fitting context is 97280")
                && check.detail.contains("a multiple of 1024")
                && check.detail.contains("a stub note"),
            "{}",
            check.detail
        );
        assert_eq!(report.verdict, Verdict::ResourceConstrained);
        assert_eq!(
            report.dimensions.resource_fit,
            super::ResourceFit::DoesNotFit
        );
        assert!(report.next_step.contains("97280"), "{}", report.next_step);
        // The constrained verdict is restated, never stored as an estimate.
        assert!(report.estimate.is_none());
    }

    #[test]
    fn the_rows_arm_warns_instead_of_failing_when_the_probe_missed_a_fact() {
        let report = super::rows_arm(
            Path::new("/m"),
            Path::new("/t"),
            Some("a family".to_string()),
            rows_stub_no_facts,
            &Candidate::default(),
            &cuda_facts(24 << 30),
            Qualification::Experimental,
            Vec::new(),
        );
        let check = check_named(&report, "load plan");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(
            check
                .detail
                .contains("no decision rows: the device's free memory could not be probed"),
            "{}",
            check.detail
        );
        // A fact the probe could not read is not the pack's fault.
        // A fact the probe could not read leaves the pack experimental,
        // not unsupported: nothing about the pack failed.
        assert_eq!(report.verdict, Verdict::Experimental);
        assert!(report.decisions.is_empty());
        assert_eq!(report.dimensions.resource_fit, super::ResourceFit::Unknown);
    }

    #[test]
    fn a_flash_build_without_the_rows_entry_keeps_the_shallow_report() {
        let dir = tempfile::tempdir().unwrap();
        let tok = tempfile::tempdir().unwrap();
        let inspection =
            crate::capability::inspect::inspect(dir.path(), tok.path()).expect("inspectable");
        let report = super::rows_or_shallow(
            dir.path(),
            tok.path(),
            &inspection,
            Some(crate::family::qwen::flash_next::factory::FAMILY.to_string()),
            &Candidate::default(),
            &cuda_facts(24 << 30),
            Vec::new(),
            // The entry a build without the Flash-Next CUDA load path
            // carries: `None`, and the dispatch answers with the shallow
            // report.
            None,
        );
        // With no entry, the shallow report.
        assert!(
            report.checks.iter().any(|c| c.name == "memory estimate"),
            "{:?}",
            report.checks
        );
        assert!(
            report.checks.iter().all(|c| c.name != "load plan"),
            "{:?}",
            report.checks
        );
        assert!(report.decisions.is_empty());
    }

    /// A directory holding one GGUF of architecture `qwen35moe` with its own tokenizer and no
    /// other file.
    fn gguf_only_directory() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("model.gguf"),
            crate::tokenizer::gguf::tests::tiny_gguf("qwen35moe", "gpt2", "raon"),
        )
        .expect("write the weights file");
        dir
    }

    #[test]
    fn a_gguf_only_directory_is_identified_by_its_architecture_and_needs_no_tokenizer_files() {
        let dir = gguf_only_directory();
        let candidate = super::Candidate {
            family: None,
            context_limit: None,
            kv_dtype: None,
            prefill_rows: None,
        };
        let report = super::preflight(dir.path(), dir.path(), &candidate, &cuda_facts(22 << 30))
            .expect("report");
        assert_eq!(
            report.family.as_deref(),
            Some(crate::family::qwen::qwen36::factory::FAMILY)
        );
        let check = check_named(&report, "tokenizer files");
        assert_eq!(check.status, super::CheckStatus::Pass, "{}", check.detail);
        assert!(check.detail.contains("model.gguf"), "{}", check.detail);
    }

    /// A GGUF header of `architecture` that also declares `<architecture>.decision.type`.
    fn decision_gguf(architecture: &str, decision_type: &str) -> Vec<u8> {
        use crate::tokenizer::gguf::tests::{gguf_file, kv_string};
        gguf_file(&[
            kv_string("general.architecture", architecture),
            kv_string(&format!("{architecture}.decision.type"), decision_type),
        ])
    }

    #[test]
    fn a_decision_checkpoint_is_detected_and_unknown_types_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("decision.gguf"),
            decision_gguf("qwen35", "sensenova-decision"),
        )
        .expect("write the weights file");
        let candidate = super::Candidate {
            family: None,
            context_limit: None,
            kv_dtype: None,
            prefill_rows: None,
        };
        let report = super::preflight(dir.path(), dir.path(), &candidate, &cuda_facts(22 << 30))
            .expect("report");
        assert_eq!(
            report.family.as_deref(),
            Some(crate::family::qwen::sensenova::decision::FAMILY)
        );
        let check = check_named(&report, "family");
        assert_eq!(check.status, super::CheckStatus::Pass, "{}", check.detail);
        assert!(
            check.detail.contains("sensenova_decision"),
            "{}",
            check.detail
        );

        // Any other decision type keeps the generic message.
        std::fs::write(
            dir.path().join("decision.gguf"),
            decision_gguf("qwen35", "other"),
        )
        .expect("rewrite the weights file");
        let report = super::preflight(dir.path(), dir.path(), &candidate, &cuda_facts(22 << 30))
            .expect("report");
        assert!(
            check_named(&report, "family")
                .detail
                .starts_with("the family cannot be identified"),
            "{}",
            check_named(&report, "family").detail
        );
    }

    #[test]
    fn an_explicit_gguf_reports_its_own_embedded_tokenizer() {
        let dir = gguf_only_directory();
        let selected = dir.path().join("model.gguf");
        std::fs::write(dir.path().join("a-other.gguf"), b"not a GGUF").expect("write sibling");
        // A tokenizer file beside the weights belongs to whoever named the directory.
        std::fs::write(dir.path().join("tokenizer.json"), "{}").expect("write sibling tokenizer");
        let report = super::preflight(
            &selected,
            &selected,
            &Candidate::default(),
            &cuda_facts(22 << 30),
        )
        .expect("report");
        assert_eq!(report.model_dir, selected);
        assert_eq!(
            report.tokenizer_dir, selected,
            "the header supplies the tokenizer"
        );
        assert_eq!(
            report.family.as_deref(),
            Some(crate::family::qwen::qwen36::factory::FAMILY)
        );
        let tokenizer = check_named(&report, "tokenizer files");
        assert_eq!(tokenizer.status, CheckStatus::Pass, "{}", tokenizer.detail);
        assert!(tokenizer.detail.contains("model.gguf"));
        assert!(
            report
                .checks
                .iter()
                .all(|check| !check.detail.contains("a-other.gguf"))
        );
    }

    #[test]
    fn check_reads_the_tokenizer_file_that_serve_builds_from() {
        use crate::tokenizer::gguf::{tests::tiny_gguf, vocabulary_gguf};
        let dir = tempfile::tempdir().expect("tempdir");
        let first = dir.path().join("a-qwen.gguf");
        let second = dir.path().join("b-model.gguf");
        for file in [&first, &second] {
            std::fs::write(file, tiny_gguf("qwen35moe", "gpt2", "raon")).expect("write");
        }
        // Serve builds the tokenizer from `vocabulary_gguf` of its tokenizer source: the named file
        // itself, or the first valid file of the directory.
        for (model, expected) in [
            (&second, &second),
            (&first, &first),
            (&dir.path().to_path_buf(), &first),
        ] {
            assert_eq!(
                vocabulary_gguf(model).expect("scan").as_deref(),
                Some(expected.as_path())
            );
            crate::tokenizer::TokenizerBundle::load_observed(model)
                .expect("serve builds the tokenizer from the same source");
            let report =
                super::preflight(model, model, &Candidate::default(), &cuda_facts(22 << 30))
                    .expect("report");
            let tokenizer = check_named(&report, "tokenizer files");
            assert_eq!(tokenizer.status, CheckStatus::Pass, "{}", tokenizer.detail);
            let named = expected.file_name().unwrap().to_string_lossy();
            assert!(
                tokenizer.detail.contains(named.as_ref()),
                "{}",
                tokenizer.detail
            );
            let other = if expected == &first {
                "b-model.gguf"
            } else {
                "a-qwen.gguf"
            };
            assert!(!tokenizer.detail.contains(other), "{}", tokenizer.detail);
        }
    }

    #[test]
    fn gemma4_preflight_requires_cuda_and_bolt_identity() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("model.gguf"),
            crate::tokenizer::gguf::tests::tiny_gguf("gemma4", "gpt2", "raon"),
        )
        .expect("write the weights file");

        let cuda = cuda_facts(22 << 30);
        let mut without_cuda = cuda.clone();
        without_cuda.backends.cuda = false;
        for family in [Some(crate::family::gemma::gemma4::FAMILY.to_owned()), None] {
            let candidate = Candidate {
                family,
                ..Candidate::default()
            };
            let check = |facts| {
                super::preflight(dir.path(), dir.path(), &candidate, facts).expect("report")
            };
            let refused = check(&without_cuda);
            assert_eq!(
                refused.family.as_deref(),
                Some(crate::family::gemma::gemma4::FAMILY)
            );
            assert_eq!(refused.verdict, Verdict::Unsupported);
            assert!(!refused.verdict.servable());
            let backend = check_named(&refused, "backend");
            assert_eq!(backend.status, CheckStatus::Fail);
            assert!(backend.detail.contains("this build has no CUDA engine"));

            let other_gemma = check(&cuda);
            assert_eq!(other_gemma.verdict, Verdict::Unsupported);
            let identity = check_named(&other_gemma, "Bolt checkpoint");
            assert_eq!(identity.status, CheckStatus::Fail);
            assert!(
                identity.detail.contains("Bolt geometry"),
                "{}",
                identity.detail
            );
        }

        // The pass arm: the canonical Bolt inventory in the one file the load opens, beside
        // the tokenizer files the directory check wants.
        crate::family::gemma::gemma4::tests::write_canonical_bolt(&dir.path().join("model.gguf"));
        for name in crate::capability::inspect::TOKENIZER_FILES {
            std::fs::write(dir.path().join(name), "{}").expect("write a tokenizer file");
        }
        let candidate = Candidate {
            family: Some(crate::family::gemma::gemma4::FAMILY.to_owned()),
            ..Candidate::default()
        };
        let bolt = super::preflight(dir.path(), dir.path(), &candidate, &cuda).expect("report");
        assert_eq!(
            check_named(&bolt, "Bolt checkpoint").status,
            CheckStatus::Pass,
            "{:?}",
            bolt.checks
        );
        assert_eq!(bolt.verdict, Verdict::Experimental, "{:?}", bolt.checks);
        assert_eq!(bolt.dimensions.qualification, Qualification::Unverified);
    }

    #[test]
    #[ignore = "needs SENSENOVA_GGUF, the released SenseNova-Loop-9B checkpoint"]
    fn a_sensenova_check_ignores_unrelated_gguf_files_beside_the_pinned_one() {
        let path = std::env::var("SENSENOVA_GGUF").expect("set SENSENOVA_GGUF");
        let dir = tempfile::tempdir().expect("tempdir");
        std::os::unix::fs::symlink(&path, dir.path().join("SenseNova-Loop-9B.gguf"))
            .expect("symlink the checkpoint");
        std::fs::write(dir.path().join("sibling.gguf"), b"not a GGUF file").expect("sibling");
        let report = super::preflight(
            dir.path(),
            dir.path(),
            &Candidate {
                family: Some(crate::family::qwen::sensenova::FAMILY.to_string()),
                ..Candidate::default()
            },
            &cuda_facts(1 << 30),
        )
        .expect("preflight runs");
        assert_eq!(report.verdict, Verdict::Experimental);
        let headers: Vec<&Check> = report
            .checks
            .iter()
            .filter(|check| check.name == "gguf header")
            .collect();
        assert_eq!(headers.len(), 1, "{:?}", report.checks);
        assert!(matches!(headers[0].status, CheckStatus::Pass));
        assert!(headers[0].detail.contains("SenseNova-Loop-9B.gguf"));
    }

    fn cuda_facts(free_vram: u64) -> super::super::probe::HardwareFacts {
        use crate::capability::Probe;
        use crate::capability::probe::{CompiledBackends, CudaFacts, HardwareFacts, HostFacts};
        HardwareFacts {
            backends: CompiledBackends {
                cuda: true,
                metal: false,
                mlx: false,
                vulkan: false,
            },
            cuda: CudaFacts {
                device_count: Probe::Measured(1),
                first_device_integrated: Probe::Measured(false),
                first_device_free_bytes: Probe::Measured(free_vram),
                first_device_total_bytes: Probe::Measured(24u64 << 30),
            },
            host: HostFacts {
                mem_total_bytes: Probe::Unavailable("test".into()),
                mem_available_bytes: Probe::Unavailable("test".into()),
                mem_floor_bytes: None,
                mem_provenance: None,
                cpu_threads: 1,
            },
        }
    }

    fn no_backend_facts() -> super::super::probe::HardwareFacts {
        let mut facts = cuda_facts(0);
        facts.backends.cuda = false;
        facts.backends.metal = false;
        facts.backends.mlx = false;
        facts.backends.vulkan = false;
        facts
    }

    fn metal_facts() -> super::super::probe::HardwareFacts {
        let mut facts = no_backend_facts();
        facts.backends.metal = true;
        facts
    }

    fn check_named<'a>(report: &'a super::PreflightReport, name: &str) -> &'a super::Check {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("no check named {name} in {:?}", report.checks))
    }

    #[test]
    fn inkling_gguf_reports_fixed_loop_without_safetensors() {
        fn key(bytes: &mut Vec<u8>, name: &str, kind: u32) {
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend(kind.to_le_bytes());
        }

        for (architecture, extension, blocks, loop_keys) in [
            (
                "inkling2_loop",
                "gguf_file",
                24u32,
                ["loop.start", "loop.end", "loop.count"],
            ),
            (
                "inkling2",
                "gguf",
                48u32,
                ["loop.core_start", "loop.core_end", "num_loops"],
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(format!("Inkling-2-Mini.{extension}"));
            let numbers = [
                ("block_count", blocks),
                (loop_keys[0], 6),
                (loop_keys[1], 18),
                (loop_keys[2], 3),
                ("loop.gate_rank", 64),
                ("embedding_length", 2304),
                ("context_length", 1_048_576),
                ("expert_feed_forward_length", 1152),
                ("expert_count", 128),
                ("expert_used_count", 8),
                ("attention.key_length", 128),
                ("attention.value_length", 128),
                ("attention.key_length_swa", 128),
                ("attention.value_length_swa", 128),
                ("attention.sliding_window", 1024),
            ];
            let mut header = b"GGUF".to_vec();
            header.extend(3u32.to_le_bytes());
            header.extend(1u64.to_le_bytes());
            header.extend((numbers.len() as u64 + 4).to_le_bytes());
            key(&mut header, "general.architecture", 8);
            header.extend((architecture.len() as u64).to_le_bytes());
            header.extend(architecture.as_bytes());

            for (name, value) in numbers {
                key(&mut header, &format!("{architecture}.{name}"), 4);
                header.extend(value.to_le_bytes());
            }
            for (name, count) in [("head_count", 24i32), ("head_count_kv", 8i32)] {
                key(&mut header, &format!("{architecture}.attention.{name}"), 9);
                header.extend(5u32.to_le_bytes());
                header.extend(u64::from(blocks).to_le_bytes());
                for _ in 0..blocks {
                    header.extend(count.to_le_bytes());
                }
            }
            key(
                &mut header,
                &format!("{architecture}.attention.sliding_window_pattern"),
                9,
            );
            header.extend(7u32.to_le_bytes());
            header.extend(u64::from(blocks).to_le_bytes());
            let pattern_start = header.len();
            header.extend((0..blocks).map(|layer| u8::from(layer % 6 != 5)));

            // A single F32 tensor suffices to exercise inventory and range validation.
            let tensor = b"output_norm.weight";
            header.extend((tensor.len() as u64).to_le_bytes());
            header.extend(tensor);
            header.extend(1u32.to_le_bytes());
            header.extend(1u64.to_le_bytes());
            header.extend(0u32.to_le_bytes());
            header.extend(0u64.to_le_bytes());
            header.resize(header.len().next_multiple_of(32) + 4, 0);
            std::fs::write(&path, &header).unwrap();

            let run = || {
                super::preflight(
                    dir.path(),
                    dir.path(),
                    &super::Candidate::default(),
                    &cuda_facts(24u64 << 30),
                )
                .unwrap()
            };
            let report = run();
            assert_eq!(report.family.as_deref(), Some("inkling2_mini"));
            assert_eq!(report.verdict, Verdict::Unsupported);
            let inventory = check_named(&report, "gguf header");
            assert_eq!(inventory.status, CheckStatus::Pass);
            assert!(
                inventory
                    .detail
                    .contains(&format!("1 tensors, architecture {architecture}"))
            );
            let layout = check_named(&report, "Inkling 2 Mini GGUF layout");
            assert_eq!(layout.status, CheckStatus::Pass);
            assert!(
                layout
                    .detail
                    .contains("24 physical layers, 48 layer visits (8 global, 40 sliding-window)")
            );
            assert_eq!(
                check_named(&report, "text execution").detail,
                "Inkling 2 Mini GGUF requires --features native-mlx on Apple Silicon"
            );
            assert!(
                !report
                    .checks
                    .iter()
                    .any(|check| check.name == "Inkling 2 Mini expert layout")
            );

            let tensors = check_named(&report, "Inkling 2 Mini GGUF tensors");
            assert_eq!(tensors.status, CheckStatus::Fail);
            assert!(
                tensors
                    .detail
                    .contains("missing GGUF tensor token_embd.weight")
            );

            header[pattern_start] = 0;
            std::fs::write(&path, &header).unwrap();
            let invalid = run();
            let layout = check_named(&invalid, "Inkling 2 Mini GGUF layout");
            assert_eq!(layout.status, CheckStatus::Fail);
            assert!(layout.detail.contains("sliding_window_pattern[0]"));
        }
    }

    #[test]
    fn a_wrong_tokenizer_fails_the_pin_check() {
        use crate::family::settings_types::Backend;
        let dir = tempfile::tempdir().unwrap().keep();
        std::fs::write(dir.join("weights.safetensors"), vec![0u8; 8]).unwrap();
        for name in crate::capability::inspect::TOKENIZER_FILES {
            std::fs::write(dir.join(name), "{}").unwrap();
        }
        let inspection = crate::capability::inspect::inspect(&dir, &dir).unwrap();
        let report = super::q36_preflight(
            &dir,
            &dir,
            &inspection,
            super::Q36Inputs {
                candidate: &Candidate::default(),
                configured: None,
            },
            &cuda_facts(24u64 << 30),
            Some(Backend::Cuda),
            Vec::new(),
        );
        assert_eq!(
            check_named(&report, "tokenizer pin").status,
            CheckStatus::Fail
        );
        assert_eq!(report.verdict, Verdict::Unsupported);
        assert_eq!(report.dimensions.compatibility, Compatibility::Unsupported);
    }

    /// The MLX arm reads a safetensors pack: the unset `weight_format` (`gguf`) must not demand a
    /// `.gguf` file there, and a directory without any weight file still fails the start.
    #[test]
    fn an_mlx_pack_passes_the_weight_format_check_without_a_gguf_file() {
        use crate::family::settings_types::Backend;
        let candidate = Candidate {
            context_limit: Some(4096),
            ..Candidate::default()
        };
        let report_for = |with_shard: bool| {
            let dir = tempfile::tempdir().unwrap().keep();
            if with_shard {
                std::fs::write(dir.join("model-00001-of-00001.safetensors"), vec![0u8; 8]).unwrap();
            }
            for name in crate::capability::inspect::TOKENIZER_FILES {
                std::fs::write(dir.join(name), "{}").unwrap();
            }
            let inspection = crate::capability::inspect::inspect(&dir, &dir).unwrap();
            super::q36_preflight(
                &dir,
                &dir,
                &inspection,
                super::Q36Inputs {
                    candidate: &candidate,
                    configured: None,
                },
                &cuda_facts(24u64 << 30),
                Some(Backend::Mlx),
                Vec::new(),
            )
        };
        let with = report_for(true);
        let check = check_named(&with, "weight format");
        assert_eq!(check.status, CheckStatus::Pass, "{}", check.detail);
        assert!(
            check.detail.contains("1 MLX safetensors shards"),
            "{}",
            check.detail
        );
        // No weight file: the host facts need the shard bytes, so the settings refuse first.
        let without = report_for(false);
        let check = check_named(&without, "settings");
        assert_eq!(check.status, CheckStatus::Fail, "{}", check.detail);
    }

    #[test]
    fn a_refused_setting_fails_before_any_estimate() {
        use crate::family::settings_types::Backend;
        let dir = tempfile::tempdir().unwrap().keep();
        let inspection = crate::capability::inspect::inspect(&dir, &dir).unwrap();
        let candidate = Candidate {
            kv_dtype: Some("q4".to_string()),
            ..Candidate::default()
        };
        let report = super::q36_preflight(
            &dir,
            &dir,
            &inspection,
            super::Q36Inputs {
                candidate: &candidate,
                configured: None,
            },
            &cuda_facts(24u64 << 30),
            Some(Backend::Cuda),
            Vec::new(),
        );
        assert_eq!(check_named(&report, "settings").status, CheckStatus::Fail);
        assert!(report.estimate.is_none());
        assert_eq!(report.dimensions.resource_fit, ResourceFit::Unknown);
    }

    #[test]
    fn flint_without_a_cuda_build_is_unsupported() {
        let dir = tempfile::tempdir().unwrap().keep();
        let inspection = crate::capability::inspect::inspect(&dir, &dir).unwrap();
        let report = super::flint_preflight(
            &dir,
            &dir,
            &inspection,
            &super::Candidate::default(),
            &no_backend_facts(),
            Vec::new(),
        );
        assert_eq!(report.verdict, Verdict::Unsupported);
        assert_eq!(report.dimensions.qualification, Qualification::Unverified);
        assert!(report.decisions.is_empty());
    }

    #[test]
    fn flint_gguf_with_native_backend_passes_preflight_backend_check() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("flint.gguf");
        std::fs::write(
            &gguf,
            crate::tokenizer::gguf::tests::tiny_gguf("flint", "gpt2", "flint"),
        )
        .unwrap();
        let inspection = crate::capability::inspect::inspect(&gguf, dir.path()).unwrap();
        assert!(!inspection.gguf_files.is_empty());
        let report = super::flint_preflight(
            &gguf,
            dir.path(),
            &inspection,
            &super::Candidate::default(),
            &cuda_facts(24 << 30),
            Vec::new(),
        );
        assert_ne!(
            report.verdict,
            Verdict::Unsupported,
            "Flint GGUF on a native CUDA build must pass preflight backend check"
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.name == "backend" && c.status == CheckStatus::Pass)
        );

        let metal_report = super::flint_preflight(
            &gguf,
            dir.path(),
            &inspection,
            &super::Candidate::default(),
            &metal_facts(),
            Vec::new(),
        );
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        assert!(
            metal_report
                .checks
                .iter()
                .any(|c| c.name == "backend" && c.status == CheckStatus::Pass)
        );
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        assert!(metal_report.checks.iter().any(|c| c.name == "backend"));
    }

    #[test]
    fn no_compiled_backend_is_unsupported_not_unverified() {
        let dir = tempfile::tempdir().unwrap().keep();
        let inspection = crate::capability::inspect::inspect(&dir, &dir).unwrap();
        let report = super::q36_preflight(
            &dir,
            &dir,
            &inspection,
            super::Q36Inputs {
                candidate: &Candidate::default(),
                configured: None,
            },
            &cuda_facts(0),
            None,
            Vec::new(),
        );
        assert_eq!(report.verdict, Verdict::Unsupported);
        assert_eq!(report.dimensions.qualification, Qualification::Unverified);
    }

    #[test]
    fn dimensions_keep_resource_failure_out_of_compatibility() {
        let dims = q36_dimensions(
            &[Check::new(
                "memory estimate",
                CheckStatus::Fail,
                String::new(),
            )],
            Some(&estimate(2000, Some(1000), Some(90))),
            Qualification::Qualified,
        );
        assert_eq!(dims.compatibility, Compatibility::Supported);
        assert_eq!(dims.resource_fit, ResourceFit::DoesNotFit);
        let dims = q36_dimensions(
            &[Check::new(
                "tokenizer pin",
                CheckStatus::Fail,
                String::new(),
            )],
            None,
            Qualification::Unverified,
        );
        assert_eq!(dims.compatibility, Compatibility::Unsupported);
        assert_eq!(dims.resource_fit, ResourceFit::Unknown);
    }

    #[test]
    fn q36_estimate_uses_the_admission_authorities() {
        use crate::family::qwen::qwen36::settings::{Q36Env, Q36Settings};
        use crate::family::settings_types::Backend;
        use std::path::Path;

        // Resolved exactly as the factory resolves a bare entry on CUDA.
        let settings = Q36Settings::new(
            Path::new("m"),
            Path::new("t"),
            None,
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("default CUDA settings resolve");
        let facts = cuda_facts(24u64 << 30);
        let est = super::estimate_q36(
            &settings.spec,
            &settings,
            20_000_000_000,
            Backend::Cuda,
            &facts,
        )
        .expect("estimate");
        // The CUDA default cache is the fp16 control: 20,480 B/position (the F32
        // form of the spec, stored in two bytes), and the DeltaNet state of the
        // real spec is 65,863,680 bytes — the figures the card start charges by.
        assert_eq!(est.kv_bytes_per_position, 20_480);
        assert_eq!(est.fixed_state_bytes, 65_863_680);
        assert_eq!(est.context_limit, 32_768);
        assert_eq!(
            est.total_bytes,
            20_000_000_000 + 20_480 * 32_768 + 65_863_680
        );
        // 24 GiB free against the full runtime charge model is a confident
        // fit for the 32K F32 default — the case the 850-permille share rule
        // used to refuse even though load-time admission serves it.
        assert_eq!(est.fit, ResourceFit::Fits);
        assert!(!est.borderline);
        assert_eq!(est.largest_fitting_context, None);
    }

    #[test]
    fn the_estimate_matches_the_gpu_qualification_receipts() {
        use crate::family::qwen::qwen36::settings::{Q36Env, Q36Options, Q36Settings};
        use crate::family::settings_types::Backend;
        use std::path::Path;

        // The 2026-11-03 qualification host: a display-attached RTX 3090,
        // probe free 22.35 GiB, the pinned 19.02 GiB Q4_K_M checkpoint.
        let free = 23_997_186_988u64;
        let weights = 20_419_565_568u64;
        let facts = cuda_facts(free);
        let at = |context: u32, kv: &str| {
            let options: Q36Options = serde_json::from_value(serde_json::json!({
                "context_limit": context,
                "kv_dtype": kv,
            }))
            .expect("options");
            let settings = Q36Settings::new(
                Path::new("m"),
                Path::new("t"),
                Some(&options),
                &Q36Env::default(),
                Backend::Cuda,
            )
            .expect("settings");
            super::estimate_q36(&settings.spec, &settings, weights, Backend::Cuda, &facts)
                .expect("estimate")
        };

        // The 32K F32 default is servable: the old rule called it
        // resource-constrained; the runtime ledger admits it.
        let est = at(32_768, "f32");
        assert_eq!(est.fit, ResourceFit::Fits);
        assert!(!est.borderline);
        assert_eq!(est.largest_fitting_context, None);

        // The shipped 262K Q8 profile on this host: the runtime refused with
        // a 223 MiB shortfall and the estimate must agree, with a real
        // proposal (never the old 0) inside the model's context bound.
        let est = at(262_144, "q8");
        assert_eq!(est.fit, ResourceFit::DoesNotFit);
        assert!(!est.borderline);
        let fitting = est.largest_fitting_context.expect("a proposal");
        assert!(fitting >= 131_072, "{fitting}");
        assert!(fitting < 262_144, "{fitting}");
        assert_eq!(fitting % 1024, 0);
        // The proposal must itself be a confident fit under the same rule.
        let proposed = at(fitting, "q8");
        assert_eq!(proposed.fit, ResourceFit::Fits);

        // An oversized 1M F32 request: refused, but with a usable proposal
        // instead of the degenerate 0 the old division rule produced.
        let est = at(1_048_576, "f32");
        assert_eq!(est.fit, ResourceFit::DoesNotFit);
        let fitting = est.largest_fitting_context.expect("a proposal");
        assert!(fitting >= 60_000, "{fitting}");

        // A free figure landing the 262K Q8 demand inside the measurement
        // band is borderline, not a claim either way.
        let demand_262k_q8 = 3_855_868_032u64;
        let facts = cuda_facts(weights + demand_262k_q8 - (64 << 20));
        let options: Q36Options = serde_json::from_value(serde_json::json!({
            "context_limit": 262_144,
            "kv_dtype": "q8",
        }))
        .expect("options");
        let settings = Q36Settings::new(
            Path::new("m"),
            Path::new("t"),
            Some(&options),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("settings");
        let est = super::estimate_q36(&settings.spec, &settings, weights, Backend::Cuda, &facts)
            .expect("estimate");
        assert_eq!(est.fit, ResourceFit::Unknown);
        assert!(est.borderline);
        let (verdict, next) = q36_verdict(&[], Some(&est), Qualification::Qualified);
        assert_eq!(verdict, Verdict::ReadyWithAdjustments);
        assert!(next.contains("measurement band"), "{next}");
    }

    #[test]
    fn servable_excludes_constrained_and_unsupported() {
        assert!(Verdict::Ready.servable());
        assert!(Verdict::Experimental.servable());
        assert!(!Verdict::ResourceConstrained.servable());
        assert!(!Verdict::Unsupported.servable());
    }

    // The preflight mirror of the loader's GGUF admission: every branch of
    // `gguf_admission_check` without touching process-global state.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn gguf_admission_check_mirrors_the_loader_branches() {
        use super::gguf_admission_check;
        let dir = tempfile::tempdir().expect("temp dir");
        let foreign = dir.path().join("Qwen3.6-35B-A3B-Q5_K_M.gguf");
        std::fs::write(&foreign, b"small").expect("write");
        // Switch off, pinned file absent: Fail naming the pinned identity and the switch.
        let (off, bytes) = gguf_admission_check(dir.path(), Some("0"));
        assert_eq!(bytes, None);
        assert_eq!(off.name, "weight format");
        assert_eq!(off.status, super::CheckStatus::Fail);
        assert!(
            off.detail.contains("Qwen3.6-35B-A3B-Q4_K_M.gguf")
                && off.detail.contains("Q36_ALLOW_UNPINNED_GGUF"),
            "{}",
            off.detail
        );
        // Switch unset or on, one foreign file: Pass with the admitted-checkpoint note.
        for raw in [None, Some("1")] {
            let (on, bytes) = gguf_admission_check(dir.path(), raw);
            assert_eq!(bytes, Some(5));
            assert_eq!(on.status, super::CheckStatus::Pass);
            assert!(
                on.detail.contains("Q5_K_M") && on.detail.contains("Q36_ALLOW_UNPINNED_GGUF=0"),
                "{}",
                on.detail
            );
        }
        // A bad spelling: Fail before any selection, naming the refusal.
        let (bad, bytes) = gguf_admission_check(dir.path(), Some("yes"));
        assert_eq!(bytes, None);
        assert_eq!(bad.status, super::CheckStatus::Fail);
        assert!(bad.detail.contains("must be 0 or 1"), "{}", bad.detail);
        // Two candidates: the larger file is the one the loader serves.
        std::fs::write(dir.path().join("Qwen3.6-35B-A3B-Q8_0.gguf"), b"larger").expect("write");
        let (many, bytes) = gguf_admission_check(dir.path(), Some("1"));
        assert_eq!(many.status, super::CheckStatus::Pass);
        assert_eq!(bytes, Some(6));
        assert!(many.detail.contains("Q8_0"), "{}", many.detail);

        let preferred = dir
            .path()
            .join(crate::family::qwen::qwen36::cuda::start::GGUF_NAME);
        std::fs::write(preferred, b"p").expect("write preferred file");
        assert_eq!(gguf_admission_check(dir.path(), Some("1")).1, Some(1));
        assert_eq!(gguf_admission_check(&foreign, Some("1")).1, Some(5));
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn a_selected_split_gguf_counts_only_its_shards() {
        let dir = tempfile::tempdir().expect("temp dir");
        let first = dir.path().join("model-00001-of-00002.gguf");
        std::fs::write(&first, b"abc").expect("first shard");
        std::fs::write(dir.path().join("model-00002-of-00002.gguf"), b"defg")
            .expect("second shard");
        std::fs::write(dir.path().join("other.gguf"), b"unrelated").expect("unrelated checkpoint");
        let (check, bytes) = super::gguf_admission_check(&first, None);
        assert_eq!(check.status, CheckStatus::Pass);
        assert_eq!(bytes, Some(7));
    }

    #[test]
    fn preflight_identifies_each_real_registered_family_without_claiming_device_fit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for name in crate::capability::inspect::TOKENIZER_FILES {
            std::fs::write(root.join(name), "{}").unwrap();
        }
        std::fs::write(root.join("model.safetensors"), b"fixture").unwrap();
        for (kind, family) in [
            ("flint", "flint"),
            ("nemotron_h_omni", "nemotron35"),
            ("qwen3_5_text", "qwen3_8_27b_dense"),
            ("qwen3_5_moe", "qwen3_6_35b_a3b"),
            ("qwen4_exp", "qwen3_8_flash_next"),
            ("gemma4_unified", "gemma4"),
            ("inkling2_loop", "inkling2_mini"),
        ] {
            std::fs::write(
                root.join("config.json"),
                serde_json::json!({"model_type": kind}).to_string(),
            )
            .unwrap();
            let report = super::preflight(
                root,
                root,
                &super::Candidate::default(),
                &cuda_facts(1 << 30),
            )
            .unwrap();
            assert_eq!(report.family.as_deref(), Some(family));
        }
        std::fs::write(
            root.join("config.json"),
            r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen4_exp"}}"#,
        )
        .unwrap();
        let report = super::preflight(
            root,
            root,
            &super::Candidate::default(),
            &cuda_facts(1 << 30),
        )
        .unwrap();
        assert!(report.family.is_none());
        assert_eq!(report.verdict, Verdict::Unsupported);
    }

    fn write_test_muse_gguf(path: &std::path::Path, include_gate: bool) {
        let mut buf = Vec::new();
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let w_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let w_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            w_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let swa_pattern = [true, false];
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![256, 2], 12),
            ("output.weight".into(), vec![256, 2], 12),
            ("output_norm.weight".into(), vec![256], 0),
        ];
        for i in 0..swa_pattern.len() {
            for (tail, dims, ty) in [
                ("attn_norm.weight", vec![256], 0),
                ("attn_q.weight", vec![256, 4096], 12),
                ("attn_k.weight", vec![256, 256], 12),
                ("attn_v.weight", vec![256, 256], 12),
                ("attn_gate.weight", vec![256, 4096], 12),
                ("attn_output.weight", vec![4096, 256], 12),
                ("attn_q_norm.weight", vec![128], 0),
                ("attn_k_norm.weight", vec![128], 0),
                ("post_attention_norm.weight", vec![256], 0),
                ("ffn_norm.weight", vec![256], 0),
                ("ffn_gate.weight", vec![256, 256], 12),
                ("ffn_up.weight", vec![256, 256], 12),
                ("ffn_down.weight", vec![256, 256], 12),
                ("post_ffw_norm.weight", vec![256], 0),
            ] {
                if !include_gate && tail == "attn_gate.weight" {
                    continue;
                }
                tensors.push((format!("blk.{i}.{tail}"), dims, ty));
            }
        }
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());
        w_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        w_str(&mut buf, crate::family::muse_glimmer::ARCH);
        w_u32(
            &mut buf,
            "muse-glimmer.block_count",
            swa_pattern.len() as u32,
        );
        w_u32(&mut buf, "muse-glimmer.context_length", 1_048_576);
        w_u32(&mut buf, "muse-glimmer.embedding_length", 256);
        w_u32(&mut buf, "muse-glimmer.feed_forward_length", 256);
        w_u32(&mut buf, "muse-glimmer.attention.head_count", 32);
        w_u32(&mut buf, "muse-glimmer.attention.head_count_kv", 2);
        w_u32(&mut buf, "muse-glimmer.attention.key_length", 128);
        w_u32(&mut buf, "muse-glimmer.attention.value_length", 128);
        w_f32(
            &mut buf,
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            1e-5,
        );
        w_u32(&mut buf, "muse-glimmer.attention.sliding_window", 2048);
        w_str(&mut buf, "muse-glimmer.attention.sliding_window_pattern");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(swa_pattern.len() as u64).to_le_bytes());
        for b in swa_pattern {
            buf.push(u8::from(b));
        }
        w_u32(&mut buf, "muse-glimmer.vocab_size", 2);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        w_str(&mut buf, "a");
        w_str(&mut buf, "b");
        let mut off = 0u64;
        for (name, dims, ty) in &tensors {
            w_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            let elems: u64 = dims.iter().product();
            let byte_len = match *ty {
                0 => elems * 4,
                12 => (elems / 256) * 144,
                other => panic!("unexpected ggml type {other}"),
            };
            off += byte_len.next_multiple_of(32);
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        let data_start = buf.len() as u64;
        let mut file = std::fs::File::create(path).expect("create test muse gguf");
        std::io::Write::write_all(&mut file, &buf).expect("write test muse gguf header");
        file.set_len(data_start + off)
            .expect("extend test muse gguf payload");
    }

    #[test]
    fn muse_glimmer_preflight_validates_checkpoint_and_context_limit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for name in crate::capability::inspect::TOKENIZER_FILES {
            std::fs::write(root.join(name), "{}").unwrap();
        }
        write_test_muse_gguf(&root.join("muse.gguf"), true);

        let facts = cuda_facts(1 << 30);
        let ok = super::preflight(root, root, &super::Candidate::default(), &facts).unwrap();
        assert_eq!(ok.family.as_deref(), Some("muse_glimmer"));
        assert!(
            ok.checks
                .iter()
                .any(|c| c.name == "Muse Glimmer checkpoint" && c.status == CheckStatus::Pass)
        );
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        assert_eq!(ok.verdict, Verdict::Experimental);

        let too_small = super::preflight(
            root,
            root,
            &super::Candidate {
                context_limit: Some(1),
                ..super::Candidate::default()
            },
            &facts,
        )
        .unwrap();
        assert_eq!(too_small.verdict, Verdict::Unsupported);
        assert!(
            too_small
                .checks
                .iter()
                .any(|c| c.name == "context limit" && c.status == CheckStatus::Fail)
        );

        let too_long = super::preflight(
            root,
            root,
            &super::Candidate {
                context_limit: Some(2_097_152),
                ..super::Candidate::default()
            },
            &facts,
        )
        .unwrap();
        assert_eq!(too_long.verdict, Verdict::Unsupported);
        assert!(
            too_long
                .checks
                .iter()
                .any(|c| c.name == "context limit" && c.status == CheckStatus::Fail)
        );

        let bad_dir = tempfile::tempdir().unwrap();
        let bad_root = bad_dir.path();
        for name in crate::capability::inspect::TOKENIZER_FILES {
            std::fs::write(bad_root.join(name), "{}").unwrap();
        }
        write_test_muse_gguf(&bad_root.join("muse.gguf"), false);
        let bad =
            super::preflight(bad_root, bad_root, &super::Candidate::default(), &facts).unwrap();
        assert_eq!(bad.verdict, Verdict::Unsupported);
        assert!(
            bad.checks
                .iter()
                .any(|c| c.name == "Muse Glimmer checkpoint" && c.status == CheckStatus::Fail)
        );

        let no_backend = super::preflight(
            root,
            root,
            &super::Candidate::default(),
            &no_backend_facts(),
        )
        .unwrap();
        assert_eq!(no_backend.verdict, Verdict::Unsupported);
        assert!(
            no_backend
                .checks
                .iter()
                .any(|c| c.name == "backend" && c.status == CheckStatus::Fail)
        );

        let metal =
            super::preflight(root, root, &super::Candidate::default(), &metal_facts()).unwrap();
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        {
            assert_eq!(metal.verdict, Verdict::Experimental);
            assert!(
                metal
                    .checks
                    .iter()
                    .any(|c| c.name == "backend" && c.status == CheckStatus::Pass)
            );
        }
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        assert!(metal.checks.iter().any(|c| c.name == "backend"));
    }
}
