//! Shared opt-in multi-row batched decode window helpers for [`MetalStepRunner`].
//!
//! Batches RMSNorm, QKV/O, GDN, FFN, and output-head projections across active sessions in one
//! Metal frame. Each session reads its own KV cache or recurrent state slice. Default stays off
//! (`FIFI_METAL_BATCHED_WINDOW=1` opts in, `=0` rolls back).

use super::{
    EXACT_BATCH_ROWS, attend, delta,
    metal_runner::MetalStepRunner,
    metal_serve::parse_opt_in_flag,
    recipe::{DeviceWalk, Forward, Layer, Mixer, Model, Site},
    rows::Metal,
    state::State,
    walk::{self, Half, Visits},
};
use crate::EngError;
use crate::kernels::metal::DeviceBuffer as MetalBuffer;

/// Environment switch opting into multi-row batched Metal decode windows.
pub(crate) const METAL_BATCHED_WINDOW_ENV: &str = "FIFI_METAL_BATCHED_WINDOW";

/// Parses `FIFI_METAL_BATCHED_WINDOW` (`0`, empty, or unset returns `false`, `1` returns `true`).
pub(crate) fn parse_metal_batched_window(raw: Option<&str>) -> Result<bool, EngError> {
    parse_opt_in_flag(METAL_BATCHED_WINDOW_ENV, raw)
}

/// Reads `FIFI_METAL_BATCHED_WINDOW` from the process environment.
pub(crate) fn metal_batched_window_from_env() -> Result<bool, EngError> {
    match std::env::var(METAL_BATCHED_WINDOW_ENV) {
        Ok(val) => parse_metal_batched_window(Some(&val)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(format!(
            "{METAL_BATCHED_WINDOW_ENV} must be valid UTF-8"
        ))),
    }
}

/// Reports whether a runner configuration supports batched multi-row Metal decode windows.
pub(super) fn supports_batched_window(
    max_chunk: usize,
    derived_enabled: bool,
    plain_sites_only: bool,
    layers: &[Layer],
) -> bool {
    if max_chunk < 2 || derived_enabled || !plain_sites_only || layers.is_empty() {
        return false;
    }
    layers.iter().all(|layer| {
        matches!(
            layer.site,
            Site::Plain
                | Site::PostNorm { scale: None, .. }
                | Site::Mixed { .. }
                | Site::Gated { .. }
        ) && match &layer.mixer {
            Mixer::Attend {
                scoring: attend::Scoring::Rotary { .. } | attend::Scoring::Latent(_),
                ..
            }
            | Mixer::None => true,
            Mixer::Attend {
                scoring: attend::Scoring::Sparse { attend, .. },
                ..
            } => matches!(attend.as_ref(), attend::Scoring::Rotary { .. }),
            Mixer::Delta { names, .. } => matches!(
                names.rule,
                delta::RuleNames::Heads { .. } | delta::RuleNames::Channels { .. }
            ),
            _ => false,
        } && matches!(
            layer.forward,
            Forward::Dense(_) | Forward::DenseUngated { .. } | Forward::Routed(_) | Forward::None
        )
    })
}

/// Returns the maximum direct multi-row Metal decode width clamped to [`EXACT_BATCH_ROWS`].
pub(super) fn direct_window_rows(max_chunk: usize) -> usize {
    max_chunk.min(EXACT_BATCH_ROWS)
}

/// Validates batched Metal window inputs before dispatching any GPU work.
pub(super) fn validate_window(
    family: &str,
    eligible: bool,
    direct_limit: usize,
    vocab: usize,
    states: &[&State<MetalBuffer>],
    positions: &[usize],
    tokens: &[u32],
) -> Result<(), EngError> {
    if !eligible {
        return Err(EngError::BadRequest(format!(
            "{family}: Metal batched window is unsupported for this runner"
        )));
    }
    let n = states.len();
    if n < 2 || n != positions.len() || n != tokens.len() {
        return Err(EngError::BadRequest(format!(
            "{family}: Metal batched window requires >= 2 matching states, positions, and tokens"
        )));
    }
    if n > direct_limit {
        return Err(EngError::BadRequest(format!(
            "{family}: Metal batched window width {n} exceeds direct limit {direct_limit}"
        )));
    }
    for (slot, ((&state, &pos), &tok)) in states.iter().zip(positions).zip(tokens).enumerate() {
        if tok as usize >= vocab {
            return Err(EngError::BadRequest(format!(
                "{family}: window slot {slot} token {tok} exceeds vocab {vocab}"
            )));
        }
        if pos >= state.rows() {
            return Err(EngError::ContextLimit(format!(
                "{family}: window slot {slot} position {pos} exceeds state rows {}",
                state.rows()
            )));
        }
    }
    Ok(())
}

/// Runs the shared multi-session trunk walk over `states` at `positions`.
pub(super) fn run_window_walk(
    runner: &MetalStepRunner,
    states: &[&State<MetalBuffer>],
    positions: &[usize],
    n: usize,
    ngram_rings: Option<&[&MetalBuffer]>,
) -> Result<(), EngError> {
    let mut walker = MetalWindowWalk {
        runner,
        states,
        positions,
    };
    walker.begin(n)?;
    if runner.ngram_layer() == Some(0) {
        runner.fold_ngram_parts(n, ngram_rings)?;
    }
    let range = walker.range();
    walk::visits_in(&mut walker, range, n, 0, |visit, half| {
        if half == Half::Forward && runner.ngram_layer() == Some(visit + 1) {
            runner.fold_ngram_parts(n, ngram_rings)?;
        }
        Ok(())
    })
}

/// Copies finite rows from `[tile_n, vocab]` logits into `out`.
pub(super) fn push_checked_logit_rows(
    family: &str,
    flat: &[f32],
    vocab: usize,
    out: &mut Vec<Vec<f32>>,
) -> Result<(), EngError> {
    if vocab == 0 || !flat.len().is_multiple_of(vocab) {
        return Err(EngError::Backend {
            operation: "metal window logits",
            message: format!(
                "{family}: flat logits len {} is not a multiple of vocab {vocab}",
                flat.len()
            ),
        });
    }
    for (row_idx, row) in flat.chunks_exact(vocab).enumerate() {
        if let Some((idx, &val)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::Backend {
                operation: "metal window logits",
                message: format!("{family}: non-finite logit {val} at row {row_idx} id {idx}"),
            });
        }
        out.push(row.to_vec());
    }
    Ok(())
}

struct MetalWindowWalk<'a> {
    runner: &'a MetalStepRunner,
    states: &'a [&'a State<MetalBuffer>],
    positions: &'a [usize],
}

impl Visits for MetalWindowWalk<'_> {
    fn input_rows(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).input_rows(visit, n, p0)
    }

    fn range(&self) -> std::ops::Range<usize> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).range()
    }

    fn begin(&mut self, n: usize) -> Result<(), EngError> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).begin(n)
    }

    fn enter(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).enter(visit, n, p0)
    }

    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).read(visit, half, n)
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        if half == Half::Forward {
            return DeviceWalk::<MetalStepRunner, Metal>::new(self.runner)
                .branch(visit, half, n, p0);
        }
        let layer = self.runner.layers().get(visit).ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: no layer for visit {visit}",
                self.runner.family()
            ))
        })?;
        let io = self.runner.io(false);
        match &layer.mixer {
            Mixer::Attend {
                scoring:
                    attend::Scoring::Rotary {
                        stem,
                        gate,
                        norms,
                        sinks,
                    },
                slot,
            } => {
                let (dims, rows, _at) = self.runner.attend_slot(*slot, 1, 0)?;
                let resolved = attend::resolve_on(
                    &io.map(),
                    stem,
                    dims,
                    gate.is_some(),
                    *norms,
                    sinks.as_deref(),
                )?;
                let win = self.runner.attend_window(*slot);
                let mut caches = Vec::with_capacity(self.states.len());
                for state in self.states {
                    let mut cache = state.cache_for::<Metal>(*slot)?;
                    if let Some(window) = win {
                        cache.window = Some(window);
                    }
                    caches.push(cache);
                }
                attend::mix_multi_cache(&io, &resolved, &rows, &caches, self.positions)
            }
            Mixer::Attend {
                scoring: attend::Scoring::Latent(names),
                slot,
            } => {
                let (dims, rows) = self.runner.latent(*slot, n)?;
                let row = dims.rank + dims.rot_dims;
                let mut caches = Vec::with_capacity(self.states.len());
                for state in self.states {
                    let cells = state.rows();
                    let cache_bytes = cells
                        .checked_mul(row)
                        .and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| {
                            EngError::BadRequest(format!(
                                "{}: latent cache bytes overflow for slot {slot}",
                                self.runner.family()
                            ))
                        })?;
                    let cache = state.key_buffer(*slot)?.range(0, cache_bytes)?;
                    caches.push(attend::latent::LatentCache { cache, cells });
                }
                attend::latent::mix_multi_cache(&io, names, dims, &rows, &caches, self.positions)
            }
            Mixer::Attend {
                scoring: attend::Scoring::Sparse { attend, indexer },
                slot,
            } => {
                let attend::Scoring::Rotary {
                    stem,
                    gate,
                    norms,
                    sinks,
                } = attend.as_ref()
                else {
                    return Err(EngError::BadRequest(format!(
                        "{}: Metal batched window requires rotary sparse attention at visit {visit}",
                        self.runner.family()
                    )));
                };
                let (dims, rows, _at) = self.runner.attend_slot(*slot, 1, 0)?;
                let resolved = attend::resolve_on(
                    &io.map(),
                    stem,
                    dims,
                    gate.is_some(),
                    *norms,
                    sinks.as_deref(),
                )?;
                let indexer_dims = super::indexer::IndexerDims::of(&indexer.geometry, dims)?;
                let resolved_indexer =
                    attend::resolve_indexer_on(&io.map(), indexer, indexer_dims)?;
                let win = self.runner.attend_window(*slot);
                let mut parts = Vec::with_capacity(self.states.len());
                for (&state, &pos) in self.states.iter().zip(self.positions.iter()) {
                    let mut cache = state.cache_for::<Metal>(*slot)?;
                    if let Some(window) = win {
                        cache.window = Some(window);
                    }
                    let keys = state.indexer_cache_for::<Metal>(*slot)?;
                    parts.push((
                        cache,
                        keys,
                        attend::At::Chunk {
                            p0: pos,
                            sm_count: 1,
                        },
                    ));
                }
                attend::mix_sparse_parts(
                    &io,
                    &resolved,
                    &resolved_indexer,
                    indexer_dims,
                    &rows,
                    parts,
                )
            }
            Mixer::Delta { names, slot } => {
                let (dims, channel) = self.runner.delta()?;
                let resolved = names.resolve_on(&io.map(), dims)?;
                let rows = delta::DeltaRows {
                    channel,
                    ..self.runner.core().delta_rows_for::<Metal>()
                };
                let mut delta_states = Vec::with_capacity(self.states.len());
                for state in self.states {
                    delta_states.push(state.delta_for::<Metal>(*slot, &resolved)?);
                }
                delta::mix_multi_state(
                    &io,
                    &resolved,
                    &rows,
                    &delta_states,
                    self.positions,
                    self.runner.delta_heads_form(),
                )
            }
            Mixer::None => Ok(()),
            _ => Err(EngError::BadRequest(format!(
                "{}: Metal batched window does not support mixer at visit {visit}",
                self.runner.family()
            ))),
        }
    }

    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        DeviceWalk::<MetalStepRunner, Metal>::new(self.runner).apply(visit, half, n)
    }
}
