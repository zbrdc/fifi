//! Nemotron 3.5 safetensors shard-header scanner over [`crate::family::mem::streamed_admission`].

use std::{collections::BTreeMap, fs, path::Path};

#[allow(unused_imports)]
pub(super) use crate::family::mem::streamed_admission::ACTIVATION_WORKSPACE_BYTES;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) use crate::family::mem::streamed_admission::ChunkStreamPlan;
use crate::{
    EngError,
    family::mem::streamed_admission::{
        ServingComponents, StreamedPayloads, admission_ceiling, admit_checkpoint_payloads,
        check_serving_memory, fit_cache_entries, host_available_bytes_for, memory_error as mem_err,
        serving_components_from_payloads,
    },
    memory::MemoryPolicy,
    weights::safetensors_shards::SafetensorsShardReader,
};

use super::{
    NemotronTextSpec,
    exec::{NemotronExecSpec, NemotronState},
    index::NemotronIndex,
    keys::{NemotronKeyClass, NemotronTensorPart},
};

const LABEL: &str = "Nemotron admission";

fn memory_error(message: impl Into<String>) -> EngError {
    mem_err(LABEL, message)
}

fn checkpoint_error(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("{LABEL}: {}", message.into()))
}

pub(super) fn admit_checkpoint(
    directory: &Path,
    descriptor: &NemotronTextSpec,
    spec: &NemotronExecSpec,
    capacity: u32,
    cache_entries: usize,
    policy: MemoryPolicy,
    available_bytes: u64,
) -> Result<(), EngError> {
    let payloads = checkpoint_payloads(directory, descriptor)?;
    let state_bytes = NemotronState::planned_bytes(spec, capacity)?;
    admit_checkpoint_payloads(
        LABEL,
        &payloads,
        state_bytes,
        cache_entries,
        policy,
        available_bytes,
    )
}

fn checkpoint_payloads(
    directory: &Path,
    descriptor: &NemotronTextSpec,
) -> Result<StreamedPayloads, EngError> {
    let index_path = directory.join("model.safetensors.index.json");
    let index_bytes = fs::read(&index_path)
        .map_err(|error| checkpoint_error(format!("read model.safetensors.index.json: {error}")))?;
    let index = NemotronIndex::from_json(&index_bytes)?;
    let root: serde_json::Value = serde_json::from_slice(&index_bytes)
        .map_err(|error| checkpoint_error(format!("parse index: {error}")))?;
    let weight_map = root
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| checkpoint_error("index has no weight_map object"))?;

    let mut names_by_shard: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for name in weight_map.keys() {
        if !name.starts_with("language_model.backbone.")
            && !name.starts_with("language_model.lm_head.")
        {
            continue;
        }
        let shard_name = index
            .shard_for_tensor(name)
            .ok_or_else(|| checkpoint_error(format!("index has no shard for tensor {name:?}")))?;
        names_by_shard.entry(shard_name).or_default().push(name);
    }

    let mut payloads = StreamedPayloads {
        expert_entries: 0,
        dense_payload_bytes: 0,
        largest_dense_tensor_bytes: 0,
        largest_routed_entry_bytes: 0,
        largest_shared_entry_bytes: 0,
        largest_expert_entry_bytes: 0,
        cache_index_entry_bytes: super::loader::NemotronLoader::CACHE_INDEX_ENTRY_BYTES as u64,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        cuda: crate::family::mem::streamed_admission::CudaPayloads::default(),
    };
    for (shard_name, names) in names_by_shard {
        let shard = SafetensorsShardReader::open(directory.join(shard_name))?;
        for name in names {
            let plan = descriptor.key_plan(name)?;
            let metadata = shard
                .tensor(name)
                .ok_or_else(|| checkpoint_error(format!("shard header has no tensor {name:?}")))?;
            if is_expert_class(plan.class) {
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                if plan.part == NemotronTensorPart::WeightScale {
                    payloads.cuda.largest_scale_bytes =
                        payloads.cuda.largest_scale_bytes.max(metadata.byte_len());
                }
                if plan.part != NemotronTensorPart::Weight {
                    continue;
                }
                payloads.expert_entries += 1;
                let entry = expert_entry_payload_bytes(name, metadata.dtype(), metadata.shape())?;
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                {
                    let rows = metadata.shape()[0];
                    payloads.cuda.observe_matrix([rows, entry / rows / 4]);
                    payloads.cuda.largest_packed_bytes =
                        payloads.cuda.largest_packed_bytes.max(metadata.byte_len());
                }
                payloads.largest_expert_entry_bytes =
                    payloads.largest_expert_entry_bytes.max(entry);
                let class_max = match plan.class {
                    NemotronKeyClass::MoeExpertUp | NemotronKeyClass::MoeExpertDown => {
                        &mut payloads.largest_routed_entry_bytes
                    }
                    _ => &mut payloads.largest_shared_entry_bytes,
                };
                *class_max = (*class_max).max(entry);
            } else if matches!(
                plan.part,
                NemotronTensorPart::Weight | NemotronTensorPart::Bias | NemotronTensorPart::Value
            ) {
                let bytes = dense_tensor_payload_bytes(name, metadata.dtype(), metadata.shape())?;
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                if let &[rows, columns] = metadata.shape()
                    && rows > 0
                    && columns > 0
                {
                    payloads.cuda.observe_matrix([rows, columns]);
                }
                payloads.dense_payload_bytes = payloads
                    .dense_payload_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| memory_error("dense payload bytes overflow u64"))?;
                payloads.largest_dense_tensor_bytes =
                    payloads.largest_dense_tensor_bytes.max(bytes);
            }
        }
    }
    if payloads.largest_expert_entry_bytes == 0 {
        return Err(checkpoint_error(
            "index has no nonempty expert weight entries",
        ));
    }
    Ok(payloads)
}

fn is_expert_class(class: NemotronKeyClass) -> bool {
    matches!(
        class,
        NemotronKeyClass::MoeExpertUp
            | NemotronKeyClass::MoeExpertDown
            | NemotronKeyClass::MoeSharedUp
            | NemotronKeyClass::MoeSharedDown
    )
}

fn dense_tensor_payload_bytes(name: &str, dtype: &str, shape: &[u64]) -> Result<u64, EngError> {
    if !matches!(dtype, "BF16" | "F32" | "F8_E4M3") {
        return Err(checkpoint_error(format!(
            "dense tensor {name:?} has unsupported dtype {dtype}"
        )));
    }
    tensor_elements(name, shape)?
        .checked_mul(4)
        .ok_or_else(|| memory_error(format!("dense tensor {name:?} payload overflows u64")))
}

fn expert_entry_payload_bytes(name: &str, dtype: &str, shape: &[u64]) -> Result<u64, EngError> {
    let [rows, packed_columns] = shape else {
        return Err(checkpoint_error(format!(
            "expert tensor {name:?} must be a rank-two matrix"
        )));
    };
    if dtype != "U8" || *rows == 0 || *packed_columns == 0 {
        return Err(checkpoint_error(format!(
            "expert tensor {name:?} must be a nonempty U8 matrix"
        )));
    }
    let columns = packed_columns
        .checked_mul(2)
        .ok_or_else(|| memory_error(format!("expert tensor {name:?} columns overflow u64")))?;
    if !columns.is_multiple_of(16) {
        return Err(checkpoint_error(format!(
            "expert tensor {name:?} columns must be a multiple of 16"
        )));
    }
    rows.checked_mul(columns)
        .and_then(|elements| elements.checked_mul(4))
        .ok_or_else(|| memory_error(format!("expert tensor {name:?} payload overflows u64")))
}

fn tensor_elements(name: &str, shape: &[u64]) -> Result<u64, EngError> {
    shape.iter().try_fold(1u64, |elements, &dimension| {
        elements
            .checked_mul(dimension)
            .ok_or_else(|| memory_error(format!("tensor {name:?} element count overflows u64")))
    })
}

pub(super) fn admit_serving(
    directory: &Path,
    descriptor: &NemotronTextSpec,
    spec: &NemotronExecSpec,
    capacity: u32,
    cache_entries: Option<usize>,
    policy: MemoryPolicy,
    available: u64,
) -> Result<usize, EngError> {
    let (components, payloads) = serving_plan(
        directory,
        descriptor,
        spec,
        capacity,
        cache_entries.unwrap_or(0),
    )?;
    let fixed = check_serving_memory(LABEL, components, policy, available)?;
    match cache_entries {
        Some(entries) => Ok(entries),
        None => fit_cache_entries(
            LABEL,
            &payloads,
            admission_ceiling(policy, available).saturating_sub(fixed),
        ),
    }
}

fn serving_plan(
    directory: &Path,
    descriptor: &NemotronTextSpec,
    spec: &NemotronExecSpec,
    capacity: u32,
    cache_entries: usize,
) -> Result<(ServingComponents, StreamedPayloads), EngError> {
    let state_bytes = NemotronState::planned_bytes(spec, capacity)?;
    let payloads = checkpoint_payloads(directory, descriptor)?;
    if payloads.largest_routed_entry_bytes == 0 || payloads.largest_shared_entry_bytes == 0 {
        return Err(checkpoint_error(
            "serving admission needs routed and shared expert entry maxima",
        ));
    }
    let components = serving_components_from_payloads(
        LABEL,
        &payloads,
        state_bytes,
        u64::from(descriptor.geometry().hidden_size),
        capacity,
        descriptor.moe_geometry().experts_per_token,
        cache_entries,
    )?;
    Ok((components, payloads))
}

pub(super) fn host_available_bytes() -> Option<u64> {
    host_available_bytes_for("Nemotron admission", "Nemotron35")
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) mod cuda {
    use super::{LABEL, NemotronExecSpec, NemotronTextSpec, serving_plan};
    pub(crate) use crate::family::mem::streamed_admission::cuda::{
        CudaAdmission, CudaTransferLimits,
    };
    #[cfg(test)]
    pub(crate) use crate::family::mem::streamed_admission::cuda::{CudaPlanInput, admit_cuda_plan};
    use crate::{
        EngError, family::mem::streamed_admission::cuda::admit_cuda_serving_payloads,
        memory::MemoryPolicy,
    };

    pub(crate) fn admit_cuda_serving(
        directory: &std::path::Path,
        descriptor: &NemotronTextSpec,
        spec: &NemotronExecSpec,
        capacity: u32,
        cache_entries: Option<usize>,
        policy: MemoryPolicy,
        available_host: u64,
    ) -> Result<(CudaAdmission, usize), EngError> {
        let (components, payloads) = serving_plan(
            directory,
            descriptor,
            spec,
            capacity,
            cache_entries.unwrap_or(0),
        )?;
        admit_cuda_serving_payloads(
            LABEL,
            components,
            &payloads,
            cache_entries,
            policy,
            available_host,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::family::mem::streamed_admission::cuda::held_for_test;
        use crate::kernels::cuda::MemoryInfo;
        use std::process::Command;

        const CARD_CASE: &str = "INFERENCE_TEST_NEM35_CARD_ADMISSION_CASE";
        const CARD_NAME: &str = "family::nemotron::nemotron35::admission::cuda::tests::the_card_admits_the_expert_cache_explicit_then_fitted";

        fn card_memory() -> MemoryInfo {
            let (free, total) = crate::kernels::cuda::memory_info_first_device().unwrap();
            MemoryInfo { free, total }
        }

        fn card_admission_case(mode: &str) {
            let (dir, descriptor, spec) = super::super::tests::cpu_entrypoints::fixture();
            let available = super::super::host_available_bytes()
                .expect("admission requires measurable host memory");
            let policy = MemoryPolicy::default_share();
            let cache_entries = (mode == "explicit").then_some(2usize);
            let (mut ticket, entries) = admit_cuda_serving(
                dir.path(),
                &descriptor,
                &spec,
                16,
                cache_entries,
                policy,
                available,
            )
            .unwrap();
            match cache_entries {
                Some(wanted) => {
                    assert_eq!(entries, wanted, "an explicit count is admitted verbatim")
                }
                None => assert!(entries >= 1, "the fitted cache admits at least one entry"),
            }
            if cache_entries.is_none() {
                ticket.enable_auto_cache();
            }
            let memory = match mode {
                "fitted-small-card" => MemoryInfo {
                    free: 2 << 30,
                    total: 24 << 30,
                },
                _ => card_memory(),
            };
            let mut budget = 0;
            let release = ticket
                .into_cleanup_with_cache(memory, false, &mut budget)
                .unwrap();
            if mode == "fitted-small-card" {
                assert!(
                    budget < 12 << 30,
                    "a measured card below the request must trim the weight cache (budget={budget})"
                );
            }
            release();
            let (host, device) = held_for_test();
            assert_eq!(device, 0, "the device ledger is clean after release");
            println!(
                "card_admission mode={mode} entries={entries} weight_cache={budget} \
                 host_credit_retained={host}"
            );
        }

        #[test]
        fn the_card_admits_the_expert_cache_explicit_then_fitted() {
            if !crate::kernels::cuda::device_present(CARD_NAME) {
                eprintln!("{CARD_NAME}: no CUDA device, skipped");
                return;
            }
            if let Ok(case) = std::env::var(CARD_CASE) {
                card_admission_case(&case);
                return;
            }
            for case in ["explicit", "fitted", "fitted-small-card"] {
                let output = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", CARD_NAME, "--nocapture"])
                    .env(CARD_CASE, case)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "case={case} status={} stdout={} stderr={}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                print!("{}", String::from_utf8_lossy(&output.stdout));
                eprint!("{}", String::from_utf8_lossy(&output.stderr));
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) mod cpu_entrypoints {
        use std::{collections::BTreeMap, fs, path::Path};

        use serde_json::{Value, json};
        use tempfile::TempDir;

        #[cfg(target_os = "linux")]
        use super::super::LABEL;
        use super::super::{
            ACTIVATION_WORKSPACE_BYTES, admit_checkpoint, admit_serving, checkpoint_payloads,
            serving_plan,
        };
        #[cfg(target_os = "linux")]
        use crate::family::mem::streamed_admission::check_serving_memory;
        use crate::family::nemotron::nemotron35::loader::NemotronLoader;
        use crate::{
            EngError,
            family::nemotron::nemotron35::NemotronTextSpec,
            family::nemotron::nemotron35::exec::{NemotronExecSpec, NemotronState},
            memory::MemoryPolicy,
        };

        const NORM: &str = "language_model.backbone.norm_f.weight";
        const PROJ: &str = "language_model.backbone.layers.0.mixer.in_proj.weight";
        const EXPERT: &str = "language_model.backbone.layers.1.mixer.experts.0";
        const SHARED: &str = "language_model.backbone.layers.1.mixer.shared_experts";

        struct Shard {
            header: BTreeMap<String, Value>,
            bytes: Vec<u8>,
        }

        impl Shard {
            fn new() -> Self {
                Self {
                    header: BTreeMap::new(),
                    bytes: Vec::new(),
                }
            }

            fn add(&mut self, name: &str, dtype: &str, shape: &[u32], bytes: &[u8]) {
                let start = self.bytes.len();
                self.bytes.extend_from_slice(bytes);
                self.header.insert(
                    name.into(),
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.bytes.len()]}),
                );
            }

            fn write(&self, dir: &Path, name: &str, index: &mut BTreeMap<String, String>) {
                let header = serde_json::to_vec(&self.header).unwrap();
                let mut file = (header.len() as u64).to_le_bytes().to_vec();
                file.extend(header);
                file.extend(&self.bytes);
                fs::write(dir.join(name), file).unwrap();
                for key in self.header.keys() {
                    index.insert(key.clone(), name.into());
                }
            }
        }

        pub(crate) fn fixture() -> (TempDir, NemotronTextSpec, NemotronExecSpec) {
            let dir = tempfile::tempdir().unwrap();
            fs::write(
                dir.path().join("config.json"),
                include_bytes!("../../../../tests/fixtures/nemotron35/config.json"),
            )
            .unwrap();
            let mut dense = Shard::new();
            dense.add(NORM, "BF16", &[2], &[0x80, 0x3f, 0x00, 0xc0]);
            dense.add(PROJ, "F8_E4M3", &[1, 4], &[0x38, 0x40, 0xb8, 0x30]);
            dense.add(
                &PROJ.replace(".weight", ".weight_scale"),
                "F32",
                &[1],
                &2.0f32.to_le_bytes(),
            );
            dense.add(
                &PROJ.replace(".weight", ".input_scale"),
                "F32",
                &[],
                &0.25f32.to_le_bytes(),
            );
            let mut experts = Shard::new();
            for base in [EXPERT, SHARED] {
                for which in ["up_proj", "down_proj"] {
                    let base = format!("{base}.{which}");
                    experts.add(&format!("{base}.weight"), "U8", &[1, 8], &[0u8; 8]);
                    experts.add(&format!("{base}.weight_scale"), "F8_E4M3", &[1, 1], &[0x40]);
                    experts.add(
                        &format!("{base}.weight_scale_2"),
                        "F32",
                        &[],
                        &0.5f32.to_le_bytes(),
                    );
                    experts.add(
                        &format!("{base}.input_scale"),
                        "F32",
                        &[1],
                        &0.125f32.to_le_bytes(),
                    );
                }
            }
            let mut index = BTreeMap::new();
            dense.write(dir.path(), "dense.safetensors", &mut index);
            experts.write(dir.path(), "experts.safetensors", &mut index);
            fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::to_vec(&json!({"weight_map": index})).unwrap(),
            )
            .unwrap();
            let config = fs::read(dir.path().join("config.json")).unwrap();
            let descriptor = NemotronTextSpec::from_config(&config).unwrap();
            let spec = NemotronExecSpec::from_descriptor(&descriptor).unwrap();
            (dir, descriptor, spec)
        }

        fn checkpoint_total(
            dir: &Path,
            descriptor: &NemotronTextSpec,
            spec: &NemotronExecSpec,
        ) -> u64 {
            let payloads = checkpoint_payloads(dir, descriptor).unwrap();
            let state = NemotronState::planned_bytes(spec, 16).unwrap();
            let cache = 4u64
                * (payloads.largest_expert_entry_bytes
                    + NemotronLoader::CACHE_INDEX_ENTRY_BYTES as u64);
            let transient = payloads.largest_expert_entry_bytes + ACTIVATION_WORKSPACE_BYTES;
            payloads.dense_payload_bytes + state + cache + transient
        }

        #[test]
        fn admit_checkpoint_accepts_the_exact_total_and_refuses_one_byte_less() {
            let (dir, descriptor, spec) = fixture();
            let total = checkpoint_total(dir.path(), &descriptor, &spec);
            assert!(total > 0 && total < 20 * 1024 * 1024 * 1024);
            admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                4,
                MemoryPolicy::default_share(),
                total,
            )
            .expect("the exact total fits the measured ceiling");
            let error = admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                4,
                MemoryPolicy::default_share(),
                total - 1,
            )
            .expect_err("one byte below the total exceeds the ceiling");
            assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
        }

        #[test]
        fn admit_checkpoint_reports_checkpoint_errors_for_a_missing_index() {
            let (dir, descriptor, spec) = fixture();
            fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
            let error = admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                4,
                MemoryPolicy::default_share(),
                u64::MAX,
            )
            .expect_err("a missing index cannot admit a checkpoint");
            let EngError::Checkpoint(message) = &error else {
                panic!("expected a checkpoint rejection, got {error:?}");
            };
            assert!(
                message.contains("model.safetensors.index.json"),
                "{message}"
            );
        }

        #[test]
        fn admit_checkpoint_refuses_overflowing_cache_entries() {
            let (dir, descriptor, spec) = fixture();
            let error = admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                usize::MAX,
                MemoryPolicy::default_share(),
                u64::MAX,
            )
            .expect_err("the expert cache product must refuse overflow");
            assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
        }

        #[test]
        fn admission_counts_the_index_slots_that_the_loader_reserves() {
            let (dir, descriptor, spec) = fixture();
            let total = checkpoint_total(dir.path(), &descriptor, &spec);
            admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                4,
                MemoryPolicy::default_share(),
                total,
            )
            .expect("the corrected total includes the index charge");
            let under = total - 4 * u64::try_from(NemotronLoader::CACHE_INDEX_ENTRY_BYTES).unwrap();
            let error = admit_checkpoint(
                dir.path(),
                &descriptor,
                &spec,
                16,
                4,
                MemoryPolicy::default_share(),
                under,
            )
            .expect_err("dropping the index charge must refuse");
            assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
        }

        #[cfg(target_os = "linux")]
        #[test]
        #[ignore = "requires a Linux process with a 512 MiB memory cgroup"]
        fn process_memory_limit_512_mib() {
            let (dir, descriptor, spec) = fixture();
            let available = super::super::host_available_bytes().unwrap();
            assert!((1..=512 << 20).contains(&available), "{available}");
            let policy = MemoryPolicy::default_share();
            let payload = checkpoint_payloads(dir.path(), &descriptor).unwrap();
            let entries =
                usize::try_from((512u64 << 20) / payload.largest_expert_entry_bytes + 1).unwrap();
            let (components, _) =
                serving_plan(dir.path(), &descriptor, &spec, 16, entries).unwrap();
            let required = check_serving_memory(LABEL, components, policy, 20 << 30).unwrap();
            let admit = |limit| {
                admit_serving(
                    dir.path(),
                    &descriptor,
                    &spec,
                    16,
                    Some(entries),
                    policy,
                    limit,
                )
            };
            assert_eq!(admit(required).unwrap(), entries);
            assert!(admit(required - 1).is_err());
            let error = admit(available).unwrap_err();
            assert!(error.describe().contains("ceiling"), "{error:?}");
            assert!(
                admit_serving(dir.path(), &descriptor, &spec, 16, None, policy, available).is_err()
            );
            eprintln!("Nemotron serving needs {required} bytes, process has {available}: refused");
        }

        #[cfg(target_os = "linux")]
        #[test]
        #[ignore = "requires a Linux process with a 2 GiB memory cgroup"]
        fn process_memory_limit_2_gib_auto_cache() {
            let (dir, descriptor, spec) = fixture();
            let available = super::super::host_available_bytes().unwrap();
            assert!((1 << 30..=2 << 30).contains(&available), "{available}");
            let policy = MemoryPolicy::default_share();
            let payload = checkpoint_payloads(dir.path(), &descriptor).unwrap();
            let admit = |entries| {
                admit_serving(
                    dir.path(),
                    &descriptor,
                    &spec,
                    16,
                    entries,
                    policy,
                    available,
                )
            };
            let automatic = admit(None).unwrap();
            assert!(automatic > 0);
            assert_eq!(automatic, payload.expert_entries);
            assert_eq!(admit(Some(1)).unwrap(), 1);
            let oversized =
                usize::try_from(available / payload.cache_entry_bytes(LABEL).unwrap() + 1).unwrap();
            assert!(admit(Some(oversized)).is_err());
            eprintln!(
                "Nemotron auto admitted {automatic} checkpoint entries at {available} available bytes; explicit one-entry cache admitted"
            );
        }

        #[test]
        fn admit_serving_accepts_the_exact_total_and_refuses_one_byte_less() {
            let (dir, descriptor, spec) = fixture();
            let (components, _) = serving_plan(dir.path(), &descriptor, &spec, 16, 4).unwrap();
            let total = components.dense_payload_bytes
                + components.state_bytes
                + components.expert_cache_bytes
                + components.retained_experts_bytes
                + components.dense_copy_bytes
                + components.attention_scratch_bytes
                + components.miss_peak_bytes
                + components.fixed_workspace_bytes;
            assert!(total > 0 && total < 20 * 1024 * 1024 * 1024);
            admit_serving(
                dir.path(),
                &descriptor,
                &spec,
                16,
                Some(4),
                MemoryPolicy::default_share(),
                total,
            )
            .expect("the exact serving total fits the measured ceiling");
            let stride = components.expert_cache_bytes / 4;
            let one_entry = total - 3 * stride;
            assert_eq!(
                admit_serving(
                    dir.path(),
                    &descriptor,
                    &spec,
                    16,
                    None,
                    MemoryPolicy::default_share(),
                    one_entry
                )
                .unwrap(),
                1
            );
            assert!(
                admit_serving(
                    dir.path(),
                    &descriptor,
                    &spec,
                    16,
                    None,
                    MemoryPolicy::default_share(),
                    one_entry - 1
                )
                .is_err()
            );
            let (_, payloads) = serving_plan(dir.path(), &descriptor, &spec, 16, 0).unwrap();
            assert_eq!(
                admit_serving(
                    dir.path(),
                    &descriptor,
                    &spec,
                    16,
                    None,
                    MemoryPolicy::default_share(),
                    u64::MAX
                )
                .unwrap(),
                payloads.expert_entries
            );
            let error = admit_serving(
                dir.path(),
                &descriptor,
                &spec,
                16,
                Some(4),
                MemoryPolicy::default_share(),
                total - 1,
            )
            .expect_err("one byte below the serving total exceeds the ceiling");
            assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
        }
    }
}
