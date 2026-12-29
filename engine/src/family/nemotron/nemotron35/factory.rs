//! Engine factory for one nemotron35 entry of the fifisrv config.
//!
//! It follows the interface of the Flash-Next and Q36 factories and returns the
//! same StartedEngine. Options are checked before any file is read. The engine
//! thread then loads the pinned tokenizer bundle, the checkpoint metadata, and
//! the serving admission before it constructs the stack.
//!
//! The cuda backend runs the LM head argmax on the device without vocabulary row
//! readback for unconstrained and pre-trigger greedy steps, and reads back the
//! logits row into the shared `Sampler` when non-greedy sampling, logit modifiers,
//! logprobs, capture, or active grammar masking require it.

use super::{
    NemotronTextSpec, admission,
    exec::{NemotronExecSpec, NemotronStack, NemotronState},
    executor::NemotronExecutor,
    runner::LoaderWeightSource,
};
use crate::{
    EngError,
    family::{engine_announce::spawn_planned_engine, executor::StartedEngine},
    memory::MemoryPolicy,
    sched::worker::ReadyNote,
};
use serde::Deserialize;
use std::{fs, path::Path};

pub(crate) const FAMILY: &str = "nemotron35";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronOptions {
    pub backend: String,
    context_limit: u32,
    /// Omitted means the host cache is fitted to the measured budget at load.
    #[serde(default)]
    cache_entries: Option<usize>,
    prefill_chunk: u32,
    /// Explicit concurrent sessions; omitted means one. Decode windows up to eight rows
    /// share one exact pass (Mamba and attention per row, routed MoE batched), with larger
    /// windows chunked at eight rows; hybrid stacks fall back to sequential rows.
    #[serde(default)]
    pub max_seqs: Option<u32>,
}

impl NemotronOptions {
    /// The explicit entry count, or None when the fit is selected by omission.
    pub fn cache_entries(&self) -> Option<usize> {
        self.cache_entries
    }

    /// Rejects every unsupported setting before a file or a device is touched.
    fn check(&self) -> Result<(), EngError> {
        match self.backend.as_str() {
            "cpu_reference" => {}
            "cuda" if cuda_build() => {}
            "cuda" => {
                return Err(config_error(
                    "the cuda backend needs a Linux build with the native-cuda feature",
                ));
            }
            other => {
                return Err(config_error(format!(
                    "backend {other:?} is unsupported; use cpu_reference or cuda"
                )));
            }
        }
        if self.context_limit == 0 {
            return Err(config_error("context_limit must be positive"));
        }
        if self.cache_entries == Some(0) {
            return Err(config_error(
                "cache_entries must be positive when given; omit it to fit the host cache",
            ));
        }
        if self.prefill_chunk == 0 || self.prefill_chunk > self.context_limit {
            return Err(config_error(
                "prefill_chunk must be positive and at most context_limit",
            ));
        }
        if self.max_seqs == Some(0) {
            return Err(config_error("max_seqs must be positive when given"));
        }
        Ok(())
    }
}

const fn cuda_build() -> bool {
    cfg!(all(feature = "native-cuda", target_os = "linux"))
}

enum StackAdmission {
    Cpu,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    Cuda(admission::cuda::CudaAdmission),
}

pub fn start_engine(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&NemotronOptions>,
    prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, bool), EngError> {
    let options = options.ok_or_else(|| config_error("this entry needs options"))?;
    options.check()?;
    let bundle = crate::family::chat_protocols::load_nemotron35_tokenizer(tokenizer_dir)?;
    let eos = bundle.eos_token_ids().to_vec();
    let bundle_vocab = bundle.vocab_size();
    let text_identity = *bundle.identity();
    let piece = usize::try_from(options.prefill_chunk)
        .map_err(|_| config_error("prefill_chunk exceeds host limits"))?;
    let owned = options.clone();
    let kv_cache_owned = kv_cache.cloned();
    let kv_disk_armed = if prefix_reuse {
        crate::family::kv_disk::plan_explicit_origin(kv_cache_owned.as_ref(), FAMILY)?.is_some()
    } else {
        false
    };
    let model = model_dir.to_path_buf();
    let (engine, context_limit) = spawn_planned_engine::<NemotronExecutor<LoaderWeightSource>, _>(
        piece,
        ready_note,
        "nemotron35",
        move |_, announce| {
            let config = fs::read(model.join("config.json")).map_err(|error| {
                EngError::Checkpoint(format!("nemotron35 config.json: {error}"))
            })?;
            let descriptor = NemotronTextSpec::from_config(&config)?;
            if descriptor.geometry().vocab_size != bundle_vocab {
                return Err(config_error(
                    "the tokenizer vocabulary differs from the checkpoint vocabulary",
                ));
            }
            let spec = NemotronExecSpec::from_descriptor(&descriptor)?;
            let available = admission::host_available_bytes().ok_or_else(|| {
                EngError::MemoryPlan(
                    "nemotron35 admission: available host memory is unavailable".to_string(),
                )
            })?;
            let auto_cache;
            let cache_entries;
            let admitted = match owned.backend.as_str() {
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                "cuda" => {
                    let (mut ticket, entries) = admission::cuda::admit_cuda_serving(
                        &model,
                        &descriptor,
                        &spec,
                        owned.context_limit,
                        owned.cache_entries,
                        MemoryPolicy::default_share(),
                        available,
                    )?;
                    auto_cache = owned.cache_entries.is_none();
                    if auto_cache {
                        ticket.enable_auto_cache();
                    }
                    cache_entries = entries;
                    StackAdmission::Cuda(ticket)
                }
                _ => {
                    cache_entries = admission::admit_serving(
                        &model,
                        &descriptor,
                        &spec,
                        owned.context_limit,
                        owned.cache_entries,
                        MemoryPolicy::default_share(),
                        available,
                    )?;
                    auto_cache = owned.cache_entries.is_none();
                    StackAdmission::Cpu
                }
            };
            if auto_cache {
                eprintln!(
                    "nemotron35: admitted {cache_entries} host expert cache entries at context {}",
                    owned.context_limit
                );
            }
            let state = NemotronState::new(&spec, owned.context_limit)?;
            let source = LoaderWeightSource::open(&model, cache_entries)?;
            let stack = build_stack(admitted, spec, source, state)?;
            let max_seqs = usize::try_from(owned.max_seqs.unwrap_or(1))
                .map_err(|_| config_error("max_seqs exceeds host limits"))?;
            let weights_hex =
                if prefix_reuse || crate::family::engine_identity::EngineIdentity::Enabled.on() {
                    Some(crate::weights::sha256_hex(&crate::weights::pack_digest(
                        &model,
                        crate::weights::Hidden::Skipped,
                    )?))
                } else {
                    None
                };
            let reuse = if prefix_reuse {
                let backend_tag = if owned.backend == "cuda" {
                    "cuda.single-card"
                } else {
                    "cpu.reference"
                };
                let hex = weights_hex
                    .clone()
                    .ok_or_else(|| config_error("prefix reuse requires a pack digest"))?;
                Some(
                    crate::family::step::state_disk::HostSnapshotReuse::open_explicit(
                        "nemotron35",
                        FAMILY,
                        "step.nemotron35",
                        backend_tag,
                        kv_cache_owned.as_ref(),
                        true,
                        hex,
                        &text_identity,
                        stack.state_layout(),
                        stack.numeric_path(),
                        crate::family::session::POOLED_PREFIX_LIMITS,
                    )?,
                )
            } else {
                None
            };
            let (executor, session) =
                NemotronExecutor::new_with_reuse(stack, eos, max_seqs, reuse)?;
            let executor = match weights_hex {
                Some(hex) => executor.with_load_identity(session.stack(), hex),
                None => executor,
            };
            announce(owned.context_limit);
            Ok((executor, session))
        },
    )?;
    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit,
        },
        kv_disk_armed,
    ))
}

fn build_stack(
    admitted: StackAdmission,
    spec: NemotronExecSpec,
    source: LoaderWeightSource,
    state: NemotronState,
) -> Result<NemotronStack<LoaderWeightSource>, EngError> {
    match admitted {
        StackAdmission::Cpu => NemotronStack::new(spec, source, state),
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        StackAdmission::Cuda(admission) => cuda_stack(spec, source, state, admission),
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_stack(
    spec: NemotronExecSpec,
    source: LoaderWeightSource,
    state: NemotronState,
    admission: admission::cuda::CudaAdmission,
) -> Result<NemotronStack<LoaderWeightSource>, EngError> {
    NemotronStack::new_cuda(spec, source, state, admission)
}

fn config_error(message: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("nemotron35 config: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::{FAMILY, NemotronOptions, start_engine};
    use crate::EngError;
    use std::path::Path;

    fn options(json: &str) -> NemotronOptions {
        serde_json::from_str(json).expect("valid options")
    }

    fn check(json: &str) -> String {
        match options(json).check() {
            Err(EngError::BadRequest(text)) => text,
            Err(other) => panic!("expected BadRequest, got {other:?}"),
            Ok(()) => panic!("expected the options to be rejected"),
        }
    }

    #[test]
    fn family_name_is_stable() {
        assert_eq!(FAMILY, "nemotron35");
    }

    #[test]
    fn valid_options_pass_and_unknown_or_missing_fields_fail_to_parse() {
        let json =
            r#"{"backend":"cpu_reference","context_limit":64,"cache_entries":1,"prefill_chunk":1}"#;
        let parsed = options(json);
        parsed.check().expect("valid options pass");
        let unknown = r#"{"backend":"cpu_reference","context_limit":64,"cache_entries":1,"prefill_chunk":1,"extra":2}"#;
        assert!(serde_json::from_str::<NemotronOptions>(unknown).is_err());
        let missing = r#"{"backend":"cpu_reference","context_limit":64}"#;
        assert!(serde_json::from_str::<NemotronOptions>(missing).is_err());
    }

    #[test]
    fn an_omitted_cache_entries_selects_the_fit_and_zero_stays_refused() {
        // Omission means the fit; an explicit count stays an exact override.
        let json = r#"{"backend":"cpu_reference","context_limit":64,"prefill_chunk":1}"#;
        let parsed = options(json);
        parsed.check().expect("omission selects the fit");
    }

    #[test]
    fn unknown_backends_name_the_supported_choices() {
        let text =
            check(r#"{"backend":"host","context_limit":64,"cache_entries":1,"prefill_chunk":1}"#);
        assert!(text.contains("unsupported"), "{text}");
        assert!(text.contains("cpu_reference"), "{text}");
    }

    #[test]
    fn the_cuda_backend_needs_a_native_build() {
        let json = r#"{"backend":"cuda","context_limit":64,"cache_entries":1,"prefill_chunk":1}"#;
        let parsed = options(json);
        if cfg!(all(feature = "native-cuda", target_os = "linux")) {
            parsed.check().expect("a native build accepts cuda");
        } else {
            assert!(check(json).contains("native-cuda"));
        }
    }

    #[test]
    fn zero_and_inverted_bounds_are_rejected() {
        let zero_context =
            r#"{"backend":"cpu_reference","context_limit":0,"cache_entries":1,"prefill_chunk":1}"#;
        assert!(check(zero_context).contains("context_limit"));
        let zero_cache =
            r#"{"backend":"cpu_reference","context_limit":64,"cache_entries":0,"prefill_chunk":1}"#;
        assert!(check(zero_cache).contains("cache_entries"));
        let zero_chunk =
            r#"{"backend":"cpu_reference","context_limit":64,"cache_entries":1,"prefill_chunk":0}"#;
        assert!(check(zero_chunk).contains("prefill_chunk"));
        let over_chunk = r#"{"backend":"cpu_reference","context_limit":64,"cache_entries":1,"prefill_chunk":65}"#;
        assert!(check(over_chunk).contains("prefill_chunk"));
    }

    #[test]
    fn max_seqs_is_positive_and_defaults_to_one() {
        let default =
            options(r#"{"backend":"cpu_reference","context_limit":64,"prefill_chunk":1}"#);
        assert_eq!(default.max_seqs, None);
        default
            .check()
            .expect("omitting max_seqs accepts the single-session default");
        let over = options(
            r#"{"backend":"cpu_reference","context_limit":64,"prefill_chunk":1,"max_seqs":2}"#,
        );
        assert_eq!(over.max_seqs, Some(2));
        over.check()
            .expect("an explicit positive max_seqs is accepted");
        let zero =
            r#"{"backend":"cpu_reference","context_limit":64,"prefill_chunk":1,"max_seqs":0}"#;
        assert!(check(zero).contains("max_seqs"));
    }

    #[test]
    fn missing_options_and_bad_options_stop_before_any_file_read() {
        let absent = Path::new("/nonexistent/model");
        let tokenizer = Path::new("/nonexistent/tokenizer");
        let error = match start_engine(absent, tokenizer, None, false, None, None) {
            Err(error) => error,
            Ok(_) => panic!("options are required"),
        };
        assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
        let json =
            r#"{"backend":"cpu_reference","context_limit":0,"cache_entries":1,"prefill_chunk":1}"#;
        let parsed = options(json);
        let error = match start_engine(absent, tokenizer, Some(&parsed), false, None, None) {
            Err(error) => error,
            Ok(_) => panic!("bounds are checked first"),
        };
        assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
    }
}
