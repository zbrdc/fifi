//! Per-domain scorecards and quality/performance/memory/energy Pareto frontiers.
//!
//! A scorecard is the equal-weight domain summary of one run, labelled with the run identity. A
//! Pareto point adds serving cost to quality: bpb, tokens per second, peak VRAM bytes and energy
//! per token. Lower is better for bpb, peak VRAM bytes and energy per token, and higher is
//! better for tokens per second. The frontier keeps every point that no other point dominates on
//! the objectives both report. A point with a missing objective is kept apart from the frontier
//! and counted, never silently treated as good or bad on the missing axis.

use serde::{Deserialize, Serialize};

use super::metrics::{CorpusSummary, DocumentMetrics};
use super::types::EvalResult;

/// The scorecard of one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    /// The model label recorded by the run.
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_version: Option<String>,
    pub summary: CorpusSummary,
}

impl Scorecard {
    /// Builds a scorecard from a run's documents.
    pub fn new(
        model: impl Into<String>,
        run_id: Option<String>,
        corpus_id: Option<String>,
        corpus_version: Option<String>,
        documents: &[DocumentMetrics],
    ) -> EvalResult<Self> {
        let summary = super::metrics::summarize(documents)?;
        Ok(Self {
            model: model.into(),
            run_id,
            corpus_id,
            corpus_version,
            summary,
        })
    }

    /// Renders the scorecard as a Markdown table, one row per domain plus the overall row.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# Scorecard: {}\n\nCorpus: {} {}\n\nOverall bpb: {:.6} (equal domain weight), pooled bpb: {:.6}, perplexity: {:.4}\n\n",
            self.model,
            self.corpus_id.as_deref().unwrap_or("-"),
            self.corpus_version.as_deref().unwrap_or("-"),
            self.summary.overall_bpb,
            self.summary.pooled_bpb,
            self.summary.overall_perplexity
        ));
        out.push_str("| Domain | Documents | Mean bpb | Mean NLL (nats) | Perplexity | Pooled bpb | Bits | Bytes |\n");
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for domain in &self.summary.domain_summaries {
            out.push_str(&format!(
                "| {} | {} | {:.6} | {:.6} | {:.4} | {:.6} | {:.1} | {} |\n",
                domain.domain,
                domain.documents,
                domain.mean_bpb,
                domain.mean_nll_nats,
                domain.perplexity,
                domain.pooled_bpb,
                domain.bits,
                domain.document_bytes
            ));
        }
        out.push_str(&format!(
            "| **Overall** | {} | {:.6} | {:.6} | {:.4} | {:.6} | {:.1} | {} |\n",
            self.summary.documents,
            self.summary.overall_bpb,
            self.summary.overall_mean_nll_nats,
            self.summary.overall_perplexity,
            self.summary.pooled_bpb,
            self.summary.bits,
            self.summary.document_bytes
        ));
        out
    }
}

/// One point of a quality/cost trade-off.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub label: String,
    /// This field holds bits per byte. Lower is better.
    pub quality_bpb: f64,
    /// This field holds scored tokens per second. Higher is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f64>,
    /// This field holds peak device memory in bytes. Lower is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<u64>,
    /// This field holds Joules per scored token. Lower is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_joules_per_token: Option<f64>,
}

/// The result of a Pareto analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoResult {
    /// Indices of the frontier points, in input order.
    pub frontier: Vec<usize>,
    /// Indices of points excluded because an objective is missing.
    pub ineligible: Vec<usize>,
}

/// Returns the indices of the points that no other fully-specified point dominates.
///
/// A point dominates another under this condition: it is at least as good on every shared
/// objective and strictly better on at least one. Points with a missing objective are
/// ineligible: comparing them on the remaining axes would invent a ranking on the missing axis.
pub fn pareto_frontier(points: &[ParetoPoint]) -> ParetoResult {
    let complete = |point: &ParetoPoint| {
        point.tokens_per_second.is_some()
            && point.peak_memory_bytes.is_some()
            && point.energy_joules_per_token.is_some()
    };
    let mut frontier = Vec::new();
    let mut ineligible = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if !complete(point) {
            ineligible.push(index);
            continue;
        }
        let dominated = points.iter().enumerate().any(|(other_index, other)| {
            other_index != index
                && complete(other)
                && other.quality_bpb <= point.quality_bpb
                && other.tokens_per_second.unwrap_or(f64::NAN)
                    >= point.tokens_per_second.unwrap_or(f64::NAN)
                && other.peak_memory_bytes.unwrap_or(u64::MAX)
                    <= point.peak_memory_bytes.unwrap_or(u64::MAX)
                && other.energy_joules_per_token.unwrap_or(f64::INFINITY)
                    <= point.energy_joules_per_token.unwrap_or(f64::INFINITY)
                && (other.quality_bpb < point.quality_bpb
                    || other.tokens_per_second.unwrap_or(f64::NAN)
                        > point.tokens_per_second.unwrap_or(f64::NAN)
                    || other.peak_memory_bytes.unwrap_or(u64::MAX)
                        < point.peak_memory_bytes.unwrap_or(u64::MAX)
                    || other.energy_joules_per_token.unwrap_or(f64::INFINITY)
                        < point.energy_joules_per_token.unwrap_or(f64::INFINITY))
        });
        if !dominated {
            frontier.push(index);
        }
    }
    ParetoResult {
        frontier,
        ineligible,
    }
}

/// Scope of an energy measurement. GPU-only telemetry from `nvidia-smi` must never be
/// represented as whole-system wall power.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnergyScope {
    #[serde(rename = "gpu_only_not_whole_system")]
    GpuOnly,
}

/// One time-stamped GPU power and memory reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSample {
    /// Monotonic seconds elapsed since sampling started.
    pub elapsed_secs: f64,
    /// Instantaneous GPU board power draw in Watts (`nvidia-smi power.draw`).
    pub power_watts: f64,
    /// Instantaneous GPU memory used in bytes (`nvidia-smi memory.used`).
    pub memory_used_bytes: u64,
}

/// Summarized GPU-only power, energy and memory telemetry over an evaluation run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuTelemetrySummary {
    pub energy_scope: EnergyScope,
    /// This is the trapezoidal integral of GPU board power over the sampling window, in Joules.
    /// The value is `None` for fewer than two captured monotonic samples with positive elapsed
    /// duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_joules: Option<f64>,
    /// GPU-only Joules divided by scored tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joules_per_scored_token: Option<f64>,
    /// Mean sampled GPU board power in Watts.
    pub mean_power_watts: f64,
    /// Maximum sampled GPU board power in Watts.
    pub peak_power_watts: f64,
    /// First sampled GPU memory footprint in bytes.
    pub initial_memory_bytes: u64,
    /// Peak sampled GPU memory footprint in bytes.
    pub peak_memory_bytes: u64,
    /// Last sampled GPU memory footprint in bytes (captures retained post-run footprint).
    pub final_memory_bytes: u64,
    /// Number of valid samples retained.
    pub sample_count: u64,
    /// Total elapsed seconds between the first and last sample.
    pub duration_seconds: f64,
    /// Explicit disclosure of measurement boundaries and sampling limitations.
    pub measurement_limitations: String,
}

/// Default disclosure attached to `nvidia-smi` GPU-only telemetry records.
pub const GPU_ONLY_MEASUREMENT_LIMITATIONS: &str = "GPU-only board power via nvidia-smi power.draw (excludes CPU, RAM, NVMe, fans and PSU losses); discrete polling interval may miss sub-interval spikes.";

/// Parses one `nvidia-smi --query-gpu=power.draw,memory.used --format=csv,noheader,nounits` line
/// into `(power_watts, memory_used_bytes)`. Rejects non-finite, negative or `N/A` readings.
pub fn parse_nvidia_smi_csv_line(line: &str) -> Option<(f64, u64)> {
    let (power_raw, mem_raw) = line.trim().split_once(',')?;
    let watts: f64 = power_raw.trim().parse().ok()?;
    if !watts.is_finite() || watts < 0.0 {
        return None;
    }
    let mib_raw = mem_raw.trim();
    let bytes = if let Ok(mib_int) = mib_raw.parse::<u64>() {
        mib_int.checked_mul(1024 * 1024)?
    } else {
        let mib_f: f64 = mib_raw.parse().ok()?;
        if !mib_f.is_finite() || mib_f < 0.0 {
            return None;
        }
        let scaled = (mib_f * (1024.0 * 1024.0)).round();
        // `u64::MAX as f64` rounds up to 2^64, so `>=` rejects values outside `u64`.
        if !scaled.is_finite() || scaled < 0.0 || scaled >= u64::MAX as f64 {
            return None;
        }
        scaled as u64
    };
    Some((watts, bytes))
}

/// Integrates a monotonic sequence of GPU power/memory samples using the trapezoidal rule.
///
/// Rejects empty inputs, non-finite or negative power/timestamps, and non-monotonic timestamps.
/// A single sample still reports peak/initial/final memory and power, leaving `energy_joules`
/// and `joules_per_scored_token` as `None` rather than fabricating an integral over zero duration.
pub fn integrate_gpu_samples(
    samples: &[GpuSample],
    scored_tokens: u64,
) -> Option<GpuTelemetrySummary> {
    if samples.is_empty() {
        return None;
    }
    let mut power_sum = 0.0_f64;
    let mut peak_power = 0.0_f64;
    let mut peak_mem = 0_u64;
    let mut energy = 0.0_f64;
    for (idx, sample) in samples.iter().enumerate() {
        if !sample.elapsed_secs.is_finite()
            || sample.elapsed_secs < 0.0
            || !sample.power_watts.is_finite()
            || sample.power_watts < 0.0
        {
            return None;
        }
        power_sum += sample.power_watts;
        peak_power = peak_power.max(sample.power_watts);
        peak_mem = peak_mem.max(sample.memory_used_bytes);
        if idx > 0 {
            let prev = samples[idx - 1];
            let dt = sample.elapsed_secs - prev.elapsed_secs;
            if dt < 0.0 {
                return None;
            }
            energy += 0.5 * (prev.power_watts + sample.power_watts) * dt;
        }
    }
    let duration_seconds = samples.last()?.elapsed_secs - samples.first()?.elapsed_secs;
    let mean_power_watts = power_sum / samples.len() as f64;
    if !energy.is_finite() || !mean_power_watts.is_finite() || !duration_seconds.is_finite() {
        return None;
    }
    let (energy_joules, joules_per_scored_token) = if samples.len() >= 2 && duration_seconds > 0.0 {
        let j_per_tok = (scored_tokens > 0)
            .then(|| energy / scored_tokens as f64)
            .filter(|j| j.is_finite() && *j >= 0.0);
        (Some(energy), j_per_tok)
    } else {
        (None, None)
    };
    Some(GpuTelemetrySummary {
        energy_scope: EnergyScope::GpuOnly,
        energy_joules,
        joules_per_scored_token,
        mean_power_watts,
        peak_power_watts: peak_power,
        initial_memory_bytes: samples.first()?.memory_used_bytes,
        peak_memory_bytes: peak_mem,
        final_memory_bytes: samples.last()?.memory_used_bytes,
        sample_count: samples.len() as u64,
        duration_seconds,
        measurement_limitations: GPU_ONLY_MEASUREMENT_LIMITATIONS.to_string(),
    })
}

/// Summary of per-request `/v1/score` latencies in milliseconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub requests: u64,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

/// Computes exact min, nearest-rank p50/p95, max and arithmetic mean over finite non-negative
/// millisecond latencies.
pub fn summarize_latencies_ms(samples_ms: &[f64]) -> Option<LatencySummary> {
    if samples_ms.is_empty() || samples_ms.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return None;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let quantile = |num: usize, den: usize| -> f64 {
        let rank = (n * num).div_ceil(den).saturating_sub(1).min(n - 1);
        sorted[rank]
    };
    let mean_ms = sorted.iter().sum::<f64>() / n as f64;
    if !mean_ms.is_finite() {
        return None;
    }
    Some(LatencySummary {
        requests: n as u64,
        min_ms: sorted[0],
        p50_ms: quantile(50, 100),
        p95_ms: quantile(95, 100),
        max_ms: sorted[n - 1],
        mean_ms,
    })
}

/// End-to-end performance and optional GPU-only energy telemetry recorded by `fifieval run`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunPerformance {
    pub schema_version: u32,
    pub run_id: String,
    pub scored_tokens: u64,
    pub wall_seconds: f64,
    /// This field holds full-corpus scored tokens per second. The value is `None` for a run that
    /// resumed prior partial documents or had zero elapsed duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_tokens_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_latency: Option<LatencySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_telemetry: Option<GpuTelemetrySummary>,
    /// This is true for a run that resumed partial prior documents. Resumed runs omit
    /// throughput and energy-per-token from Pareto points, so partial wall time is never
    /// misrepresented as full-corpus performance.
    #[serde(default)]
    pub resumed: bool,
}

impl RunPerformance {
    /// Converts this run's quality and measured performance into a [`ParetoPoint`].
    pub fn to_pareto_point(&self, label: impl Into<String>, quality_bpb: f64) -> ParetoPoint {
        let tokens_per_second = (!self.resumed
            && self.scored_tokens > 0
            && self.wall_seconds.is_finite()
            && self.wall_seconds > 0.0)
            .then_some(self.scored_tokens_per_second)
            .flatten()
            .filter(|tps| tps.is_finite() && *tps > 0.0);
        let peak_memory_bytes = self.gpu_telemetry.as_ref().map(|gpu| gpu.peak_memory_bytes);
        let energy_joules_per_token = (!self.resumed)
            .then(|| {
                self.gpu_telemetry
                    .as_ref()
                    .and_then(|gpu| gpu.joules_per_scored_token)
                    .filter(|j| j.is_finite() && *j >= 0.0)
            })
            .flatten();
        ParetoPoint {
            label: label.into(),
            quality_bpb,
            tokens_per_second,
            peak_memory_bytes,
            energy_joules_per_token,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(domain: &str, bpb: f64, bytes: u64) -> DocumentMetrics {
        DocumentMetrics::new(
            format!("{domain}-doc"),
            domain,
            "qualification",
            Some("en".to_string()),
            bytes,
            bytes - 1,
            bytes,
            bytes - 1,
            bpb * bytes as f64,
            None,
            1,
        )
        .expect("document")
    }

    #[test]
    fn a_scorecard_reports_every_domain_and_the_overall_row() {
        let documents = vec![
            document("code", 0.4, 100),
            document("code", 0.6, 100),
            document("prose", 0.8, 100),
        ];
        let scorecard = Scorecard::new(
            "model-a",
            Some("run-1".to_string()),
            Some("corpus".to_string()),
            Some("1.0.0".to_string()),
            &documents,
        )
        .expect("scorecard");
        assert_eq!(scorecard.summary.domain_summaries.len(), 2);
        assert!((scorecard.summary.overall_bpb - 0.65).abs() < 1e-12);
        let markdown = scorecard.to_markdown();
        assert!(markdown.contains("| code |"));
        assert!(markdown.contains("| prose |"));
        assert!(markdown.contains("**Overall**"));
        assert!(markdown.contains("0.650000"));
    }

    #[test]
    fn the_frontier_keeps_only_undominated_points() {
        let points = vec![
            ParetoPoint {
                label: "fast".to_string(),
                quality_bpb: 0.8,
                tokens_per_second: Some(100.0),
                peak_memory_bytes: Some(1_000),
                energy_joules_per_token: Some(0.01),
            },
            ParetoPoint {
                label: "good".to_string(),
                quality_bpb: 0.5,
                tokens_per_second: Some(40.0),
                peak_memory_bytes: Some(1_000),
                energy_joules_per_token: Some(0.02),
            },
            ParetoPoint {
                label: "dominated".to_string(),
                quality_bpb: 0.9,
                tokens_per_second: Some(50.0),
                peak_memory_bytes: Some(2_000),
                energy_joules_per_token: Some(0.03),
            },
            ParetoPoint {
                label: "missing".to_string(),
                quality_bpb: 0.1,
                tokens_per_second: Some(200.0),
                peak_memory_bytes: None,
                energy_joules_per_token: Some(0.01),
            },
        ];
        let result = pareto_frontier(&points);
        assert_eq!(result.frontier, vec![0, 1]);
        assert_eq!(result.ineligible, vec![3]);
    }

    #[test]
    fn a_scorecard_needs_documents() {
        assert!(Scorecard::new("model", None, None, None, &[]).is_err());
    }

    #[test]
    fn integrate_gpu_samples_computes_exact_trapezoidal_energy_and_memory() {
        let samples = [
            GpuSample {
                elapsed_secs: 0.0,
                power_watts: 100.0,
                memory_used_bytes: 10 << 30,
            },
            GpuSample {
                elapsed_secs: 1.0,
                power_watts: 200.0,
                memory_used_bytes: 15 << 30,
            },
            GpuSample {
                elapsed_secs: 3.0,
                power_watts: 300.0,
                memory_used_bytes: 12 << 30,
            },
        ];
        let summary = integrate_gpu_samples(&samples, 1_000).expect("valid summary");
        assert_eq!(summary.energy_scope, EnergyScope::GpuOnly);
        assert!((summary.energy_joules.unwrap() - 650.0).abs() < 1e-12);
        assert!((summary.joules_per_scored_token.unwrap() - 0.65).abs() < 1e-12);
        assert!((summary.mean_power_watts - 200.0).abs() < 1e-12);
        assert!((summary.peak_power_watts - 300.0).abs() < 1e-12);
        assert_eq!(summary.initial_memory_bytes, 10 << 30);
        assert_eq!(summary.peak_memory_bytes, 15 << 30);
        assert_eq!(summary.final_memory_bytes, 12 << 30);
        assert_eq!(summary.sample_count, 3);
        assert!((summary.duration_seconds - 3.0).abs() < 1e-12);
    }

    #[test]
    fn integrate_gpu_samples_refuses_bad_inputs_and_never_fabricates_single_sample_energy() {
        assert!(integrate_gpu_samples(&[], 100).is_none());
        let single = [GpuSample {
            elapsed_secs: 0.0,
            power_watts: 120.0,
            memory_used_bytes: 8 << 30,
        }];
        let s = integrate_gpu_samples(&single, 100).expect("single sample");
        assert!(s.energy_joules.is_none());
        assert!(s.joules_per_scored_token.is_none());
        assert_eq!(s.peak_memory_bytes, 8 << 30);

        let non_monotonic = [
            GpuSample {
                elapsed_secs: 2.0,
                power_watts: 100.0,
                memory_used_bytes: 1,
            },
            GpuSample {
                elapsed_secs: 1.0,
                power_watts: 100.0,
                memory_used_bytes: 1,
            },
        ];
        assert!(integrate_gpu_samples(&non_monotonic, 100).is_none());
        let negative_power = [GpuSample {
            elapsed_secs: 0.0,
            power_watts: -1.0,
            memory_used_bytes: 1,
        }];
        assert!(integrate_gpu_samples(&negative_power, 100).is_none());
    }

    #[test]
    fn parse_nvidia_smi_csv_line_parses_valid_and_rejects_na() {
        let (watts, bytes) = parse_nvidia_smi_csv_line(" 247.85, 15495 \n").expect("valid line");
        assert!((watts - 247.85).abs() < 1e-12);
        assert_eq!(bytes, 16_247_685_120);
        assert!(parse_nvidia_smi_csv_line("[N/A], 15495").is_none());
        assert!(parse_nvidia_smi_csv_line("100.0, [Not Supported]").is_none());
        assert!(parse_nvidia_smi_csv_line("-5.0, 1024").is_none());
        assert!(parse_nvidia_smi_csv_line("malformed").is_none());
        // 17_592_186_044_416 MiB == 2^64 bytes: must overflow cleanly in both integer and float paths.
        assert!(parse_nvidia_smi_csv_line("100.0, 17592186044416").is_none());
        assert!(parse_nvidia_smi_csv_line("100.0, 17592186044416.0").is_none());
    }

    #[test]
    fn summarize_latencies_ms_and_resumed_pareto_safety() {
        let lat = summarize_latencies_ms(&[50.0, 10.0, 20.0, 40.0, 30.0]).expect("latencies");
        assert_eq!(lat.requests, 5);
        assert!((lat.min_ms - 10.0).abs() < 1e-12);
        assert!((lat.p50_ms - 30.0).abs() < 1e-12);
        assert!((lat.p95_ms - 50.0).abs() < 1e-12);
        assert!((lat.max_ms - 50.0).abs() < 1e-12);
        assert!((lat.mean_ms - 30.0).abs() < 1e-12);
        assert!(summarize_latencies_ms(&[f64::NAN]).is_none());

        let gpu = integrate_gpu_samples(
            &[
                GpuSample {
                    elapsed_secs: 0.0,
                    power_watts: 100.0,
                    memory_used_bytes: 4 << 30,
                },
                GpuSample {
                    elapsed_secs: 2.0,
                    power_watts: 100.0,
                    memory_used_bytes: 6 << 30,
                },
            ],
            200,
        );
        let full = RunPerformance {
            schema_version: 1,
            run_id: "r1".to_string(),
            scored_tokens: 200,
            wall_seconds: 2.0,
            scored_tokens_per_second: Some(100.0),
            request_latency: Some(lat.clone()),
            gpu_telemetry: gpu.clone(),
            resumed: false,
        };
        let pt_full = full.to_pareto_point("full", 0.6);
        assert_eq!(pt_full.tokens_per_second, Some(100.0));
        assert_eq!(pt_full.peak_memory_bytes, Some(6 << 30));
        assert_eq!(pt_full.energy_joules_per_token, Some(1.0));

        let resumed = RunPerformance {
            resumed: true,
            ..full.clone()
        };
        let pt_resumed = resumed.to_pareto_point("resumed", 0.6);
        assert!(pt_resumed.tokens_per_second.is_none());
        assert!(pt_resumed.energy_joules_per_token.is_none());
        assert_eq!(pt_resumed.peak_memory_bytes, Some(6 << 30));

        let zero_tps = RunPerformance {
            scored_tokens_per_second: Some(0.0),
            ..full
        };
        assert!(
            zero_tps
                .to_pareto_point("zero", 0.6)
                .tokens_per_second
                .is_none()
        );
    }
}
