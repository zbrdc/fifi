//! Shared host and CUDA reservation admission for streamed-expert safetensors checkpoints.
//!
//! Computes policy-share + 20 GiB-floor host ceilings, checkpoint and serving component ledgers,
//! automatic loader expert-cache fitting, and atomic process-wide CUDA host/device staging and
//! weight-cache reservation tickets. Family adapters scan their checkpoint shard headers into
//! [`StreamedPayloads`].

use crate::{EngError, memory::MemoryPolicy};

/// Minimum policy budget floor (capped at measured available RAM).
pub(crate) const AVAILABLE_RAM_FLOOR_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// Fixed activation and logits workspace allowance.
pub(crate) const ACTIVATION_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;

/// Transport and projection storage plan for a bounded streamed-expert chunk.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkStreamPlan {
    pub(crate) banks: crate::expert_tier::StreamBankPlan,
    pub(crate) max_pairs: usize,
    pub(crate) up_shape: [usize; 2],
}

/// Checkpoint-runner memory components.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MemoryComponents {
    pub(crate) dense_payload_bytes: u64,
    pub(crate) state_bytes: u64,
    pub(crate) expert_cache_bytes: u64,
    pub(crate) transient_margin_bytes: u64,
}

/// Retained CPU-serving memory components.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ServingComponents {
    pub(crate) dense_payload_bytes: u64,
    pub(crate) state_bytes: u64,
    pub(crate) expert_cache_bytes: u64,
    pub(crate) retained_experts_bytes: u64,
    pub(crate) dense_copy_bytes: u64,
    pub(crate) attention_scratch_bytes: u64,
    pub(crate) miss_peak_bytes: u64,
    pub(crate) fixed_workspace_bytes: u64,
}

/// CUDA-specific matrix and packed-scale maxima observed during shard header scanning.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CudaPayloads {
    pub(crate) largest_packed_bytes: u64,
    pub(crate) largest_scale_bytes: u64,
    pub(crate) max_shape: [u64; 2],
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl CudaPayloads {
    pub(crate) fn observe_matrix(&mut self, [rows, columns]: [u64; 2]) {
        self.max_shape[0] = self.max_shape[0].max(rows);
        self.max_shape[1] = self.max_shape[1].max(columns);
    }
}

/// Decoded payload maxima collected from one safetensors shard-header scan.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamedPayloads {
    pub(crate) expert_entries: usize,
    pub(crate) dense_payload_bytes: u64,
    pub(crate) largest_dense_tensor_bytes: u64,
    pub(crate) largest_routed_entry_bytes: u64,
    pub(crate) largest_shared_entry_bytes: u64,
    pub(crate) largest_expert_entry_bytes: u64,
    pub(crate) cache_index_entry_bytes: u64,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) cuda: CudaPayloads,
}

impl StreamedPayloads {
    pub(crate) fn cache_entry_bytes(&self, label: &str) -> Result<u64, EngError> {
        self.largest_expert_entry_bytes
            .checked_add(self.cache_index_entry_bytes)
            .ok_or_else(|| memory_error(label, "expert cache payload and index bytes overflow u64"))
    }
}

pub(crate) fn memory_error(label: &str, message: impl Into<String>) -> EngError {
    EngError::MemoryPlan(format!("{label}: {}", message.into()))
}

/// Effective host ceiling: `min(available, max(policy.limit(available), 20 GiB))`.
pub(crate) fn admission_ceiling(policy: MemoryPolicy, available_bytes: u64) -> u64 {
    available_bytes.min(policy.limit(available_bytes).max(AVAILABLE_RAM_FLOOR_BYTES))
}

pub(crate) fn check_memory(
    label: &str,
    components: MemoryComponents,
    policy: MemoryPolicy,
    available_bytes: u64,
) -> Result<(), EngError> {
    let ceiling = admission_ceiling(policy, available_bytes);
    let mut planned = 0u64;
    for (name, bytes) in [
        ("dense payload", components.dense_payload_bytes),
        ("state", components.state_bytes),
        ("expert cache", components.expert_cache_bytes),
        ("transient margin", components.transient_margin_bytes),
    ] {
        planned = planned.checked_add(bytes).ok_or_else(|| {
            memory_error(label, format!("{name} bytes overflow total planned bytes"))
        })?;
        if planned > ceiling {
            return Err(memory_error(
                label,
                format!(
                    "{name} exceeds the memory ceiling: planned {planned} bytes, ceiling {ceiling} bytes"
                ),
            ));
        }
    }
    Ok(())
}

/// Admits a single-run checkpoint load against `policy` and `available_bytes`.
pub(crate) fn admit_checkpoint_payloads(
    label: &str,
    payloads: &StreamedPayloads,
    state_bytes: u64,
    cache_entries: usize,
    policy: MemoryPolicy,
    available_bytes: u64,
) -> Result<(), EngError> {
    let cache_entries = u64::try_from(cache_entries)
        .map_err(|_| memory_error(label, "expert cache entry count exceeds u64"))?;
    let expert_cache_bytes = cache_entries
        .checked_mul(payloads.cache_entry_bytes(label)?)
        .ok_or_else(|| memory_error(label, "expert cache bytes overflow u64"))?;
    let transient_margin_bytes = payloads
        .largest_expert_entry_bytes
        .checked_add(ACTIVATION_WORKSPACE_BYTES)
        .ok_or_else(|| memory_error(label, "transient margin bytes overflow u64"))?;
    check_memory(
        label,
        MemoryComponents {
            dense_payload_bytes: payloads.dense_payload_bytes,
            state_bytes,
            expert_cache_bytes,
            transient_margin_bytes,
        },
        policy,
        available_bytes,
    )
}

/// Bytes of routed and shared experts retained outside the expert cache in one MoE layer.
pub(crate) fn retained_selected_bytes(
    routed_pairs: u64,
    routed_max: u64,
    shared_max: u64,
) -> Option<u64> {
    routed_pairs.checked_mul(routed_max).and_then(|routed| {
        shared_max
            .checked_mul(2)
            .and_then(|shared| routed.checked_add(shared))
    })
}

pub(crate) fn check_serving_memory(
    label: &str,
    components: ServingComponents,
    policy: MemoryPolicy,
    available_bytes: u64,
) -> Result<u64, EngError> {
    let ceiling = admission_ceiling(policy, available_bytes);
    let mut planned = 0u64;
    for (name, bytes) in [
        ("dense payload", components.dense_payload_bytes),
        ("three state payloads", components.state_bytes),
        ("expert cache", components.expert_cache_bytes),
        (
            "retained selected experts",
            components.retained_experts_bytes,
        ),
        ("dense copies", components.dense_copy_bytes),
        (
            "attention replay scratch",
            components.attention_scratch_bytes,
        ),
        ("expert miss peak", components.miss_peak_bytes),
        ("fixed workspace", components.fixed_workspace_bytes),
    ] {
        planned = planned.checked_add(bytes).ok_or_else(|| {
            memory_error(label, format!("{name} bytes overflow total planned bytes"))
        })?;
        if planned > ceiling {
            return Err(memory_error(
                label,
                format!(
                    "{name} exceeds the memory ceiling: planned {planned} bytes, ceiling {ceiling} bytes"
                ),
            ));
        }
    }
    Ok(planned)
}

/// Fits automatic expert-cache entry count into `bytes`.
pub(crate) fn fit_cache_entries(
    label: &str,
    payloads: &StreamedPayloads,
    bytes: u64,
) -> Result<usize, EngError> {
    let entry_bytes = payloads.cache_entry_bytes(label)?;
    let count = bytes
        .checked_div(entry_bytes)
        .ok_or_else(|| memory_error(label, "automatic expert cache needs a nonempty expert"))?;
    let entries = payloads
        .expert_entries
        .min(usize::try_from(count).unwrap_or(usize::MAX));
    if entries == 0 {
        return Err(memory_error(
            label,
            format!(
                "automatic expert cache needs {} bytes for one entry, {bytes} available",
                entry_bytes
            ),
        ));
    }
    Ok(entries)
}

/// Builds [`ServingComponents`] from scanned [`StreamedPayloads`] and model dimensions.
pub(crate) fn serving_components_from_payloads(
    label: &str,
    payloads: &StreamedPayloads,
    state_bytes: u64,
    hidden: u64,
    capacity: u32,
    experts_per_token: u32,
    cache_entries: usize,
) -> Result<ServingComponents, EngError> {
    let capacity = u64::from(capacity);
    let cache_entries = u64::try_from(cache_entries)
        .map_err(|_| memory_error(label, "expert cache entry count exceeds u64"))?;
    let routed_pairs = u64::from(experts_per_token)
        .checked_mul(2)
        .ok_or_else(|| memory_error(label, "routed retention pairs overflow u64"))?;
    let three_states = state_bytes
        .checked_mul(3)
        .ok_or_else(|| memory_error(label, "three state payloads overflow u64"))?;
    let expert_cache = cache_entries
        .checked_mul(payloads.cache_entry_bytes(label)?)
        .ok_or_else(|| memory_error(label, "expert cache bytes overflow u64"))?;
    let retained = retained_selected_bytes(
        routed_pairs,
        payloads.largest_routed_entry_bytes,
        payloads.largest_shared_entry_bytes,
    )
    .ok_or_else(|| memory_error(label, "retained selected experts overflow u64"))?;
    let dense_copies = payloads
        .largest_dense_tensor_bytes
        .checked_mul(2)
        .ok_or_else(|| memory_error(label, "dense copies overflow u64"))?;
    let attention = capacity
        .checked_mul(hidden)
        .and_then(|elements| elements.checked_mul(4))
        .and_then(|bytes| bytes.checked_mul(12))
        .ok_or_else(|| memory_error(label, "attention replay scratch overflow u64"))?;
    Ok(ServingComponents {
        dense_payload_bytes: payloads.dense_payload_bytes,
        state_bytes: three_states,
        expert_cache_bytes: expert_cache,
        retained_experts_bytes: retained,
        dense_copy_bytes: dense_copies,
        attention_scratch_bytes: attention,
        miss_peak_bytes: payloads.largest_expert_entry_bytes,
        fixed_workspace_bytes: ACTIVATION_WORKSPACE_BYTES,
    })
}

/// The return value is the cgroup-aware host budget from [`crate::family::mem::HostFacts`],
/// less the bytes the other live fifisrv processes promised inside their load window. A
/// streamed host check takes this figure. Thus the budget subtracts the promises that the one
/// admission check subtracts.
pub(crate) fn host_available_bytes_for(
    label: &'static str,
    root_label: &'static str,
) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        crate::family::mem::HostFacts::read(label, root_label)
            .and_then(|host| host.try_unreserved_budget())
            .ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (label, root_label);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const FLOOR: u64 = 20 * GIB;
    const LABEL: &str = "Nemotron admission";

    fn plan(total_bytes: u64) -> MemoryComponents {
        let quarter = total_bytes / 4;
        MemoryComponents {
            dense_payload_bytes: quarter,
            state_bytes: quarter,
            expert_cache_bytes: quarter,
            transient_margin_bytes: total_bytes - 3 * quarter,
        }
    }

    #[test]
    fn low_headroom_caps_the_floor_at_the_measured_available_bytes() {
        let available = 10 * GIB;
        let default = MemoryPolicy::default_share();
        assert!(default.limit(available) < FLOOR);
        assert_eq!(admission_ceiling(default, available), available);

        check_memory(LABEL, plan(9 * GIB), default, available)
            .expect("the floor widens the ceiling above the share");
        let error = check_memory(LABEL, plan(15 * GIB), default, available)
            .expect_err("the headroom caps the floor");
        let EngError::MemoryPlan(message) = error else {
            panic!("expected a memory-plan rejection, got {error:?}");
        };
        assert!(message.contains("expert cache"), "{message}");
    }

    #[test]
    fn a_twenty_gib_plan_is_refused_at_ten_gib_of_headroom() {
        let error = check_memory(
            LABEL,
            plan(20 * GIB),
            MemoryPolicy::default_share(),
            10 * GIB,
        )
        .expect_err("the floor cannot exceed the measured headroom");
        assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
    }

    #[test]
    fn far_above_the_floor_the_share_decides_and_tightens_below_the_headroom() {
        let available = 200 * GIB;
        let policy = MemoryPolicy::default_share();
        assert_eq!(admission_ceiling(policy, available), 170 * GIB);
        assert!(
            policy.limit(available) > FLOOR,
            "the share, not the floor, supplies the ceiling"
        );

        check_memory(LABEL, plan(165 * GIB), policy, available)
            .expect("the plan fits under the share ceiling");
        let error = check_memory(LABEL, plan(171 * GIB), policy, available)
            .expect_err("the share refuses above its own ceiling");
        let EngError::MemoryPlan(message) = error else {
            panic!("expected a memory-plan rejection, got {error:?}");
        };
        assert!(message.contains("transient margin"), "{message}");
    }

    #[test]
    fn a_half_share_refuses_earlier_than_the_default_share() {
        let available = 200 * GIB;
        let total = 120 * GIB;
        check_memory(LABEL, plan(total), MemoryPolicy::default_share(), available)
            .expect("the 170 GiB default-share ceiling admits this plan");
        let error = check_memory(
            LABEL,
            plan(total),
            MemoryPolicy::from_permille(500).expect("valid share"),
            available,
        )
        .expect_err("the 100 GiB half-share ceiling refuses this plan");
        assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod cuda {
    use std::sync::Mutex;

    use super::{
        ChunkStreamPlan, ServingComponents, StreamedPayloads, admission_ceiling,
        check_serving_memory, fit_cache_entries, memory_error,
    };
    use crate::{
        EngError,
        kernels::cuda::{Admission, CudaContext, MemoryInfo, PINNED_STAGE_LIMIT_BYTES},
        memory::MemoryPolicy,
    };

    const DEFAULT_LABEL: &str = "Nemotron admission";
    const DEFAULT_LOG_PREFIX: &str = "nemotron35";

    /// Requested ceiling for the device-resident weight cache (capped by host headroom).
    pub(crate) const DEVICE_WEIGHT_CACHE_REQUEST_BYTES: u64 = 12 * 1024 * 1024 * 1024;

    /// Bounded planning data for [`admit_cuda_plan`].
    pub(crate) struct CudaPlanInput {
        pub(crate) host_base_bytes: u64,
        pub(crate) largest_tensor_bytes: u64,
        pub(crate) packed_pair_bytes: u64,
        pub(crate) max_shape: [u64; 2],
        pub(crate) device_weight_cache_bytes: u64,
    }

    #[derive(Debug, Clone, Copy)]
    pub(crate) struct CudaTransferLimits {
        max_shape: [usize; 2],
        pageable: u64,
        packed_pair: u64,
    }

    impl CudaTransferLimits {
        pub(crate) fn check_shape(self, [rows, columns]: [usize; 2]) -> Result<(), EngError> {
            if rows == 0 || columns == 0 {
                return Err(EngError::BadRequest(
                    "CUDA projection dimensions must be positive".to_owned(),
                ));
            }
            if rows > self.max_shape[0] || columns > self.max_shape[1] {
                return Err(memory_error(
                    DEFAULT_LABEL,
                    format!(
                        "CUDA projection shape [{rows}, {columns}] exceeds admitted maximum {:?}",
                        self.max_shape
                    ),
                ));
            }
            Ok(())
        }

        pub(crate) fn check_pageable(self, bytes: usize) -> Result<(), EngError> {
            let bytes = u64::try_from(bytes)
                .map_err(|_| memory_error(DEFAULT_LABEL, "pageable transfer bytes exceed u64"))?;
            self.check(bytes, self.pageable, "pageable transfer")
        }

        pub(crate) fn check_packed(self, packed: usize, scale: usize) -> Result<(), EngError> {
            let bytes = packed
                .checked_add(scale)
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| memory_error(DEFAULT_LABEL, "packed transfer bytes overflow"))?;
            self.check(bytes, self.packed_pair, "packed transfer")
        }

        fn check(self, bytes: u64, maximum: u64, kind: &str) -> Result<(), EngError> {
            if bytes > maximum {
                return Err(memory_error(
                    DEFAULT_LABEL,
                    format!("{kind} needs {bytes} bytes, admitted maximum {maximum} bytes"),
                ));
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    struct CudaPlan {
        host_total: u64,
        pinned_peak: u64,
        device_peak: u64,
        weight_cache: u64,
        max_payload: usize,
        workspace: Admission,
        transfers: CudaTransferLimits,
    }

    impl CudaPlan {
        fn new(label: &str, input: CudaPlanInput, cache_ceiling: u64) -> Result<Self, EngError> {
            let limit = u64::try_from(PINNED_STAGE_LIMIT_BYTES)
                .map_err(|_| memory_error(label, "stage limit exceeds u64"))?;
            let max_payload = usize::try_from(input.largest_tensor_bytes.min(limit))
                .map_err(|_| memory_error(label, "staging payload exceeds host limits"))?;
            if max_payload == 0 {
                return Err(memory_error(
                    label,
                    "CUDA admission needs a nonempty matrix payload",
                ));
            }
            let rows = usize::try_from(input.max_shape[0])
                .map_err(|_| memory_error(label, "projection rows exceed host limits"))?;
            let columns = usize::try_from(input.max_shape[1])
                .map_err(|_| memory_error(label, "projection columns exceed host limits"))?;
            let (workspace, work_bytes) = CudaContext::fixed_projection_plan([rows, columns])?;
            let pinned_peak = u64::try_from(max_payload)
                .ok()
                .and_then(|bytes| bytes.checked_mul(2))
                .ok_or_else(|| memory_error(label, "staging replacement envelope overflows u64"))?;
            let pageable = if input.largest_tensor_bytes > limit {
                input.largest_tensor_bytes
            } else {
                0
            };
            let host_base_total = input
                .host_base_bytes
                .checked_add(pinned_peak)
                .ok_or_else(|| memory_error(label, "CUDA host plan overflows u64"))?;
            let weight_cache = input
                .device_weight_cache_bytes
                .min(cache_ceiling.saturating_sub(host_base_total));
            let pageable = if weight_cache > 0 {
                pageable.max(input.largest_tensor_bytes)
            } else {
                pageable
            };
            let host_total = host_base_total
                .checked_add(weight_cache)
                .ok_or_else(|| memory_error(label, "CUDA host plan overflows u64"))?;
            let device_peak = pinned_peak
                .checked_add(work_bytes)
                .and_then(|bytes| bytes.checked_add(pageable))
                .and_then(|bytes| bytes.checked_add(input.packed_pair_bytes))
                .and_then(|bytes| bytes.checked_add(weight_cache))
                .ok_or_else(|| memory_error(label, "CUDA device plan overflows u64"))?;
            Ok(Self {
                host_total,
                pinned_peak,
                device_peak,
                weight_cache,
                max_payload,
                workspace,
                transfers: CudaTransferLimits {
                    max_shape: [rows, columns],
                    pageable,
                    packed_pair: input.packed_pair_bytes,
                },
            })
        }
    }

    struct Reservations {
        host: u64,
        device: u64,
        failed: bool,
    }

    static HELD: Mutex<Reservations> = Mutex::new(Reservations {
        host: 0,
        device: 0,
        failed: false,
    });

    #[cfg(test)]
    pub(crate) fn held_for_test() -> (u64, u64) {
        let held = HELD.lock().unwrap_or_else(|error| error.into_inner());
        (held.host, held.device)
    }

    /// This type is a process-wide CUDA reservation ticket. Ordinary `Drop` retains the credit
    /// until cleanup is proven.
    #[derive(Debug)]
    pub(crate) struct CudaAdmission {
        plan: CudaPlan,
        policy: MemoryPolicy,
        available_host: u64,
        resize_device_cache: bool,
        charged_device: u64,
        shared_device_host: u64,
        stream_plan: Option<ChunkStreamPlan>,
    }

    pub(crate) fn admit_cuda_plan(
        input: CudaPlanInput,
        policy: MemoryPolicy,
        available_host: u64,
    ) -> Result<CudaAdmission, EngError> {
        admit_cuda_plan_labeled(DEFAULT_LABEL, input, policy, available_host)
    }

    pub(crate) fn admit_cuda_plan_labeled(
        label: &str,
        input: CudaPlanInput,
        policy: MemoryPolicy,
        available_host: u64,
    ) -> Result<CudaAdmission, EngError> {
        let ceiling = admission_ceiling(policy, available_host);
        let plan = CudaPlan::new(label, input, ceiling)?;
        let mut held = HELD
            .lock()
            .map_err(|_| memory_error(label, "CUDA reservation ledger is poisoned"))?;
        if held.failed {
            return Err(memory_error(
                label,
                "CUDA reservation ledger is unavailable",
            ));
        }
        let host = held
            .host
            .checked_add(plan.host_total)
            .ok_or_else(|| memory_error(label, "aggregate CUDA host reservation overflows u64"))?;
        if host > ceiling {
            return Err(memory_error(
                label,
                format!(
                    "aggregate CUDA host reservation needs {host} bytes, ceiling {ceiling} bytes"
                ),
            ));
        }
        held.host = host;
        Ok(CudaAdmission {
            plan,
            policy,
            available_host,
            resize_device_cache: false,
            charged_device: 0,
            shared_device_host: 0,
            stream_plan: None,
        })
    }

    impl CudaAdmission {
        pub(crate) fn max_payload(&self) -> usize {
            self.plan.max_payload
        }

        pub(crate) fn workspace(&self) -> &Admission {
            &self.plan.workspace
        }

        pub(crate) fn transfer_limits(&self) -> CudaTransferLimits {
            self.plan.transfers
        }

        pub(crate) fn enable_auto_cache(&mut self) {
            self.resize_device_cache = true;
        }

        pub(crate) fn device_weight_cache_bytes(&self) -> u64 {
            self.plan.weight_cache
        }

        pub(crate) fn reserve_streaming(&mut self, plan: ChunkStreamPlan) -> Result<(), EngError> {
            let label = DEFAULT_LABEL;
            if self.stream_plan.is_some() {
                return Err(memory_error(label, "chunk streaming is already reserved"));
            }
            let cache = self
                .plan
                .weight_cache
                .min(plan.banks.host_bytes().max(plan.banks.device_bytes()));
            let host_total = self
                .plan
                .host_total
                .checked_sub(cache)
                .and_then(|bytes| bytes.checked_add(plan.banks.host_bytes()))
                .ok_or_else(|| memory_error(label, "stream host reservation overflows u64"))?;
            let device_peak = self
                .plan
                .device_peak
                .checked_sub(cache)
                .and_then(|bytes| bytes.checked_add(plan.banks.device_bytes()))
                .ok_or_else(|| memory_error(label, "stream device reservation overflows u64"))?;
            let mut held = HELD
                .lock()
                .map_err(|_| memory_error(label, "CUDA reservation ledger is poisoned"))?;
            if held.failed {
                return Err(memory_error(
                    label,
                    "CUDA reservation ledger is unavailable",
                ));
            }
            let host = held
                .host
                .checked_sub(self.plan.host_total)
                .and_then(|bytes| bytes.checked_add(host_total))
                .ok_or_else(|| {
                    memory_error(label, "aggregate stream host reservation overflows u64")
                })?;
            if host > admission_ceiling(self.policy, self.available_host) {
                return Err(memory_error(
                    label,
                    "chunk streaming exceeds the host ceiling",
                ));
            }
            held.host = host;
            self.plan.host_total = host_total;
            self.plan.device_peak = device_peak;
            self.plan.weight_cache -= cache;
            self.stream_plan = Some(plan);
            Ok(())
        }

        pub(crate) fn stream_plan(&self) -> Option<ChunkStreamPlan> {
            self.stream_plan
        }

        #[cfg(test)]
        fn into_cleanup(
            self,
            memory: MemoryInfo,
            integrated: bool,
        ) -> Result<Box<dyn FnOnce()>, EngError> {
            self.into_cleanup_with_cache(memory, integrated, &mut 0)
        }

        pub(crate) fn into_cleanup_with_cache(
            mut self,
            memory: MemoryInfo,
            integrated: bool,
            cache_budget: &mut u64,
        ) -> Result<Box<dyn FnOnce()>, EngError> {
            let label = DEFAULT_LABEL;
            if memory.free > memory.total {
                return Err(memory_error(
                    label,
                    "CUDA free memory exceeds reported total",
                ));
            }
            let free = u64::try_from(memory.free)
                .map_err(|_| memory_error(label, "CUDA free memory exceeds u64"))?;
            {
                let mut held = HELD
                    .lock()
                    .map_err(|_| memory_error(label, "CUDA reservation ledger is poisoned"))?;
                if held.failed {
                    return Err(memory_error(
                        label,
                        "CUDA reservation ledger is unavailable",
                    ));
                }
                let trim = if self.resize_device_cache {
                    let host_total = u128::from(held.host)
                        + if integrated {
                            u128::from(self.plan.device_peak)
                        } else {
                            0
                        };
                    let host_excess = host_total.saturating_sub(u128::from(admission_ceiling(
                        self.policy,
                        self.available_host,
                    )));
                    let host_trim = host_excess.div_ceil(if integrated { 2 } else { 1 });
                    let device_total = u128::from(held.device) + u128::from(self.plan.device_peak);
                    let device_trim =
                        device_total.saturating_sub(u128::from(self.policy.limit(free)));
                    host_trim
                        .max(device_trim)
                        .min(u128::from(self.plan.weight_cache)) as u64
                } else {
                    0
                };
                let peak = self.plan.device_peak - trim;
                let shared = if integrated { peak } else { 0 };
                let host = held
                    .host
                    .checked_sub(trim)
                    .and_then(|h| h.checked_add(shared))
                    .ok_or_else(|| {
                        memory_error(label, "shared CUDA host reservation overflows u64")
                    })?;
                let device = held.device.checked_add(peak).ok_or_else(|| {
                    memory_error(label, "aggregate CUDA device reservation overflows u64")
                })?;
                if host > admission_ceiling(self.policy, self.available_host) {
                    return Err(memory_error(
                        label,
                        "shared CUDA device reservation exceeds host ceiling",
                    ));
                }
                if device > self.policy.limit(free) {
                    return Err(memory_error(
                        label,
                        format!(
                            "aggregate CUDA device reservation needs {device} bytes, ceiling {} bytes",
                            self.policy.limit(free)
                        ),
                    ));
                }
                held.host = host;
                held.device = device;
                self.plan.weight_cache -= trim;
                self.plan.host_total -= trim;
                self.plan.device_peak = peak;
                self.charged_device = peak;
                self.shared_device_host = shared;
            }
            *cache_budget = self.device_weight_cache_bytes();
            if self.resize_device_cache {
                eprintln!(
                    "{DEFAULT_LOG_PREFIX}: admitted {} bytes of CUDA weight cache with {free} free device bytes",
                    *cache_budget
                );
            }
            Ok(Box::new(move || self.release_native_after_cleanup()))
        }

        fn release_native_after_cleanup(self) {
            let Ok(mut held) = HELD.lock() else {
                return;
            };
            if held.failed {
                return;
            }
            let stream_host = self.stream_plan.map_or(0, |plan| plan.banks.host_bytes());
            let refund_host = self
                .plan
                .pinned_peak
                .checked_add(stream_host)
                .and_then(|bytes| bytes.checked_add(self.shared_device_host));
            let host = refund_host.and_then(|bytes| held.host.checked_sub(bytes));
            let device = held.device.checked_sub(self.charged_device);
            let (Some(host), Some(device)) = (host, device) else {
                held.failed = true;
                return;
            };
            held.host = host;
            held.device = device;
        }
    }

    /// Complete retained CUDA serving admission from scanned [`StreamedPayloads`].
    pub(crate) fn admit_cuda_serving_payloads(
        label: &str,
        components: ServingComponents,
        payloads: &StreamedPayloads,
        cache_entries: Option<usize>,
        policy: MemoryPolicy,
        available_host: u64,
    ) -> Result<(CudaAdmission, usize), EngError> {
        let host_base_bytes = check_serving_memory(label, components, policy, available_host)?;
        let packed_pair_bytes = payloads
            .cuda
            .largest_packed_bytes
            .checked_add(payloads.cuda.largest_scale_bytes)
            .ok_or_else(|| memory_error(label, "packed weight/scale peak overflows u64"))?;
        let mut input = CudaPlanInput {
            host_base_bytes,
            largest_tensor_bytes: payloads
                .largest_dense_tensor_bytes
                .max(payloads.largest_expert_entry_bytes),
            packed_pair_bytes,
            max_shape: payloads.cuda.max_shape,
            device_weight_cache_bytes: DEVICE_WEIGHT_CACHE_REQUEST_BYTES,
        };
        let entries = if let Some(entries) = cache_entries {
            entries
        } else {
            let held = HELD
                .lock()
                .map_err(|_| memory_error(label, "CUDA reservation ledger is poisoned"))?
                .host;
            let ceiling = admission_ceiling(policy, available_host).saturating_sub(held);
            fit_loader_cache(label, &mut input, payloads, ceiling)?
        };
        Ok((
            admit_cuda_plan_labeled(label, input, policy, available_host)?,
            entries,
        ))
    }

    pub(crate) fn fit_loader_cache(
        label: &str,
        input: &mut CudaPlanInput,
        payloads: &StreamedPayloads,
        ceiling: u64,
    ) -> Result<usize, EngError> {
        let mandatory = CudaPlan::new(
            label,
            CudaPlanInput {
                device_weight_cache_bytes: 0,
                ..*input
            },
            ceiling,
        )?
        .host_total;
        let entry_bytes = payloads.cache_entry_bytes(label)?;
        let available = ceiling.saturating_sub(mandatory);
        input.device_weight_cache_bytes = input
            .device_weight_cache_bytes
            .min(available.saturating_sub(entry_bytes));
        let entries =
            fit_cache_entries(label, payloads, available - input.device_weight_cache_bytes)?;
        let bytes = (entries as u64)
            .checked_mul(entry_bytes)
            .ok_or_else(|| memory_error(label, "automatic cache bytes overflow"))?;
        input.host_base_bytes = input
            .host_base_bytes
            .checked_add(bytes)
            .ok_or_else(|| memory_error(label, "automatic CUDA host plan overflows"))?;
        Ok(entries)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{process::Command, sync::Barrier};

        const CASE: &str = "INFERENCE_TEST_NEM35_RESERVATION_CASE";
        const NAME: &str =
            "family::mem::streamed_admission::cuda::tests::owned_reservation_contract";

        fn small(base: u64) -> CudaPlanInput {
            CudaPlanInput {
                host_base_bytes: base,
                largest_tensor_bytes: 64,
                packed_pair_bytes: 0,
                max_shape: [1, 16],
                device_weight_cache_bytes: 0,
            }
        }

        #[test]
        fn weight_cache_request_is_capped_by_host_headroom() {
            let mut input = small(100);
            input.device_weight_cache_bytes = u64::MAX;
            let ceiling = admission_ceiling(MemoryPolicy::default_share(), 10_000);
            let plan = CudaPlan::new(DEFAULT_LABEL, input, ceiling).unwrap();
            assert_eq!(plan.host_total, ceiling);
            assert_eq!(plan.weight_cache, ceiling - 228);
            assert_eq!(plan.transfers.pageable, 64);
            let legacy = CudaPlan::new(DEFAULT_LABEL, small(100), ceiling).unwrap();
            assert_eq!(legacy.weight_cache, 0);
            assert_eq!(legacy.host_total, 228);
            assert_eq!(legacy.transfers.pageable, 0);
            assert_eq!(
                plan.device_peak - legacy.device_peak,
                plan.weight_cache + 64
            );
        }

        fn reserve(base: u64, available: u64) -> Result<CudaAdmission, EngError> {
            admit_cuda_plan(small(base), MemoryPolicy::default_share(), available)
        }

        fn memory(free: u64) -> MemoryInfo {
            let free = usize::try_from(free).unwrap();
            MemoryInfo { free, total: free }
        }

        fn held() -> (u64, u64) {
            held_for_test()
        }

        fn reservation_snapshot(ticket: &CudaAdmission) -> (String, (u64, u64, bool)) {
            let held = HELD.lock().unwrap_or_else(|error| error.into_inner());
            (format!("{ticket:?}"), (held.host, held.device, held.failed))
        }

        #[test]
        fn automatic_loader_cache_protects_staging_and_one_entry_before_device_caching() {
            let payloads = StreamedPayloads {
                dense_payload_bytes: 100,
                largest_dense_tensor_bytes: 10,
                largest_routed_entry_bytes: 20,
                largest_shared_entry_bytes: 12,
                largest_expert_entry_bytes: 20,
                expert_entries: 5,
                cache_index_entry_bytes: 8,
                cuda: Default::default(),
            };
            let mut initial = small(100);
            initial.device_weight_cache_bytes = 50;
            let fixed = CudaPlan::new(DEFAULT_LABEL, small(100), u64::MAX)
                .unwrap()
                .host_total;
            let entry = payloads.cache_entry_bytes(DEFAULT_LABEL).unwrap();
            assert!(
                fit_loader_cache(DEFAULT_LABEL, &mut initial, &payloads, fixed + entry - 1)
                    .is_err()
            );
            let mut one = small(100);
            one.device_weight_cache_bytes = 50;
            assert_eq!(
                fit_loader_cache(DEFAULT_LABEL, &mut one, &payloads, fixed + entry).unwrap(),
                1
            );
            assert_eq!(one.device_weight_cache_bytes, 0);
            assert_eq!(one.host_base_bytes, 100 + entry);
            let mut many = small(100);
            many.device_weight_cache_bytes = 50;
            assert_eq!(
                fit_loader_cache(DEFAULT_LABEL, &mut many, &payloads, fixed + 5 * entry + 50)
                    .unwrap(),
                5
            );
            assert_eq!(many.device_weight_cache_bytes, 50);
            assert_eq!(many.host_base_bytes, 100 + 5 * entry);
        }

        fn auto_device_cache_uses_the_measured_card_budget() {
            let mut input = small(100);
            input.device_weight_cache_bytes = 1000;
            let mut ticket = admit_cuda_plan(input, MemoryPolicy::default_share(), 10_000).unwrap();
            let required = ticket.plan.device_peak - ticket.plan.weight_cache;
            ticket.enable_auto_cache();
            let free = (required + 50) * 1000 / 850 + 1;
            let expected = MemoryPolicy::default_share().limit(free) - required;
            let before = held();
            let mut budget = 0;
            let cleanup = ticket
                .into_cleanup_with_cache(memory(free), false, &mut budget)
                .unwrap();
            assert_eq!(budget, expected);
            assert_eq!(held(), (before.0 - (1000 - expected), required + expected));
            cleanup();
        }

        fn auto_cache_counts_both_copies_on_integrated_hardware() {
            let bare = CudaPlan::new(DEFAULT_LABEL, small(100), u64::MAX).unwrap();
            let wanted = 17;
            let mut input = small(100);
            input.device_weight_cache_bytes = 64;
            let fixed_device = bare.device_peak + input.largest_tensor_bytes;
            let ceiling = bare.host_total + fixed_device + 2 * wanted + 1;
            let mut ticket =
                admit_cuda_plan(input, MemoryPolicy::default_share(), ceiling).unwrap();
            ticket.enable_auto_cache();
            let mut budget = 0;
            let device_free = ticket.plan.device_peak * 2;
            let cleanup = ticket
                .into_cleanup_with_cache(memory(device_free), true, &mut budget)
                .unwrap();
            assert_eq!(budget, wanted);
            assert_eq!(held(), (ceiling - 1, fixed_device + wanted));
            cleanup();
        }

        fn host_boundaries() {
            assert!(matches!(reserve(100, 227), Err(EngError::MemoryPlan(_))));
            assert_eq!(held(), (0, 0));
            let ticket = reserve(100, 228).unwrap();
            assert_eq!(held(), (228, 0));
            assert!(matches!(reserve(0, 228), Err(EngError::MemoryPlan(_))));
            assert_eq!(held(), (228, 0));
            drop(ticket);
            assert_eq!(held(), (228, 0), "ordinary Drop cannot return credit");
        }

        fn cleanup_and_reload() {
            let ticket = reserve(100, 1_000).unwrap();
            let peak = ticket.plan.device_peak;
            let cleanup = ticket.into_cleanup(memory(peak * 2), false).unwrap();
            assert_eq!(held(), (228, peak));
            cleanup();
            assert_eq!(held(), (100, 0), "CPU aliases retain their baseline");
            assert!(matches!(reserve(100, 327), Err(EngError::MemoryPlan(_))));
            let second = reserve(100, 328).unwrap();
            let cleanup = second.into_cleanup(memory(peak * 2), false).unwrap();
            cleanup();
            assert_eq!(held(), (200, 0));
        }

        fn discarded_obligation() {
            let ticket = reserve(100, 1_000).unwrap();
            let peak = ticket.plan.device_peak;
            let cleanup = ticket.into_cleanup(memory(peak * 2), false).unwrap();
            drop(cleanup);
            assert_eq!(held(), (228, peak));
            let second = reserve(100, 1_000).unwrap();
            assert!(matches!(
                second.into_cleanup(memory(peak * 2), false),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(held(), (456, peak), "failed activation retains host credit");
        }

        fn integrated_atomicity() {
            let peak = CudaPlan::new(DEFAULT_LABEL, small(100), u64::MAX)
                .unwrap()
                .device_peak;
            let first = reserve(100, 228 + peak - 1).unwrap();
            assert!(matches!(
                first.into_cleanup(memory(peak * 2), true),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(
                held(),
                (228, 0),
                "refusal must not charge either extra tier"
            );
            let second = reserve(100, 456 + peak).unwrap();
            let cleanup = second.into_cleanup(memory(peak * 2), true).unwrap();
            assert_eq!(held(), (456 + peak, peak));
            cleanup();
            assert_eq!(held(), (328, 0));
        }

        fn concurrent_same_snapshot() {
            let barrier = std::sync::Arc::new(Barrier::new(16));
            let workers: Vec<_> = (0..16)
                .map(|_| {
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        barrier.wait();
                        match reserve(100, 912) {
                            Ok(ticket) => {
                                drop(ticket);
                                true
                            }
                            Err(EngError::MemoryPlan(_)) => false,
                            Err(error) => panic!("unexpected admission error: {error:?}"),
                        }
                    })
                })
                .collect();
            let accepted = workers
                .into_iter()
                .map(|worker| usize::from(worker.join().unwrap()))
                .sum::<usize>();
            assert_eq!(accepted, 4);
            assert_eq!(held(), (912, 0));
        }

        fn invalid_and_overflow() {
            for input in [
                CudaPlanInput {
                    max_shape: [0, 16],
                    ..small(0)
                },
                CudaPlanInput {
                    max_shape: [1, 0],
                    ..small(0)
                },
                small(u64::MAX),
                CudaPlanInput {
                    largest_tensor_bytes: 0,
                    ..small(0)
                },
                CudaPlanInput {
                    packed_pair_bytes: u64::MAX,
                    ..small(0)
                },
                CudaPlanInput {
                    largest_tensor_bytes: u64::MAX,
                    ..small(0)
                },
                CudaPlanInput {
                    max_shape: [1, 32769],
                    ..small(0)
                },
                CudaPlanInput {
                    max_shape: [u64::MAX, 16],
                    ..small(0)
                },
            ] {
                assert!(admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).is_err());
            }
            assert_eq!(held(), (0, 0));
            drop(reserve(0, 128).unwrap());
            assert_eq!(
                held(),
                (128, 0),
                "invalid metadata must not poison later planning"
            );
        }

        fn aggregate_overflows() {
            let large = 10_000_000_000_000_000_000;
            let first = reserve(large, u64::MAX).unwrap();
            assert!(matches!(
                reserve(large, u64::MAX),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(held(), (large + 128, 0));
            drop(first);
        }

        fn device_overflow() {
            let large = 10_000_000_000_000_000_000;
            let input = || CudaPlanInput {
                largest_tensor_bytes: large,
                ..small(0)
            };
            let first = admit_cuda_plan(input(), MemoryPolicy::default_share(), u64::MAX).unwrap();
            let peak = first.plan.device_peak;
            let first = first.into_cleanup(memory(u64::MAX), false).unwrap();
            let before = held();
            assert_eq!(before.1, peak);
            let second = admit_cuda_plan(input(), MemoryPolicy::default_share(), u64::MAX).unwrap();
            let host_after_issuance = held().0;
            assert!(matches!(
                second.into_cleanup(memory(u64::MAX), false),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(held(), (host_after_issuance, peak));
            drop(first);
            assert_eq!(held(), (host_after_issuance, peak));
        }

        fn transfer_and_peak_plan() {
            let limit = u64::try_from(PINNED_STAGE_LIMIT_BYTES).unwrap();
            let input = CudaPlanInput {
                host_base_bytes: 100,
                largest_tensor_bytes: limit + 4,
                packed_pair_bytes: 48,
                max_shape: [131072, 8192],
                device_weight_cache_bytes: 0,
            };
            let ticket = admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).unwrap();
            let (_, work) = CudaContext::fixed_projection_plan([131072, 8192]).unwrap();
            assert_eq!(ticket.plan.pinned_peak, 2 * limit);
            assert_eq!(ticket.plan.host_total, 100 + 2 * limit);
            assert_eq!(ticket.plan.device_peak, 2 * limit + work + limit + 4 + 48);
            let limits = ticket.transfer_limits();
            limits.check_shape([131072, 8192]).unwrap();
            assert!(limits.check_shape([131073, 8192]).is_err());
            assert!(limits.check_shape([1, 8193]).is_err());
            assert!(matches!(
                limits.check_shape([0, 1]),
                Err(EngError::BadRequest(_))
            ));
            limits
                .check_pageable(usize::try_from(limit + 4).unwrap())
                .unwrap();
            assert!(
                limits
                    .check_pageable(usize::try_from(limit + 5).unwrap())
                    .is_err()
            );
            limits.check_packed(32, 16).unwrap();
            assert!(limits.check_packed(32, 17).is_err());
            assert!(limits.check_packed(usize::MAX, 1).is_err());
        }

        fn stream_host_scratch_refunds_cache_at_exact_ceiling() {
            let input = CudaPlanInput {
                device_weight_cache_bytes: 772,
                ..small(100)
            };
            let mut ticket = admit_cuda_plan(input, MemoryPolicy::default_share(), 1_000).unwrap();
            let peak = ticket.plan.device_peak;
            assert_eq!(held(), (1_000, 0));
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            ticket.reserve_streaming(stream).unwrap();
            assert_eq!(ticket.device_weight_cache_bytes(), 132);
            assert_eq!(ticket.plan.host_total, 1_000);
            assert_eq!(ticket.plan.device_peak, peak - 64);
            assert_eq!(held(), (1_000, 0));
            ticket.into_cleanup(memory((peak - 64) * 4), false).unwrap()();
            assert_eq!(held(), (232, 0));
        }

        fn stream_real_shortage_keeps_reservation_unchanged() {
            let input = CudaPlanInput {
                device_weight_cache_bytes: 64,
                ..small(100)
            };
            let mut ticket = admit_cuda_plan(input, MemoryPolicy::default_share(), 867).unwrap();
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("host ceiling")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);
            let peak = ticket.plan.device_peak;
            ticket.into_cleanup(memory(peak * 4), false).unwrap()();
            assert_eq!(held(), (164, 0));
        }

        fn stream_refund_uses_larger_of_host_and_device() {
            for (device_aux, host_scratch, cache, remaining_cache, host_total, extra_device) in [
                (128, 128, 4096, 3456, 4224, 0),
                (128, 64, 4096, 3456, 4160, 0),
                (64, 128, 64, 0, 768, 512),
                (64, 128, 0, 0, 768, 576),
            ] {
                let before = held();
                let input = CudaPlanInput {
                    device_weight_cache_bytes: cache,
                    ..small(0)
                };
                let mut ticket =
                    admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).unwrap();
                let peak = ticket.plan.device_peak;
                let stream = ChunkStreamPlan {
                    banks: crate::expert_tier::StreamBankPlan::new(256, device_aux, host_scratch)
                        .unwrap(),
                    max_pairs: 16,
                    up_shape: [32, 32],
                };
                ticket.reserve_streaming(stream).unwrap();
                assert_eq!(ticket.device_weight_cache_bytes(), remaining_cache);
                assert_eq!(ticket.plan.host_total, host_total);
                assert_eq!(ticket.plan.device_peak, peak + extra_device);
                assert_eq!(held(), (before.0 + host_total, before.1));
                let peak = ticket.plan.device_peak;
                ticket.into_cleanup(memory(peak * 4), true).unwrap()();
                assert_eq!(held(), (before.0 + remaining_cache, before.1));
            }
        }

        fn stream_refund_checks_overflow_before_mutation() {
            let mut ticket = reserve(0, u64::MAX).unwrap();
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(u64::MAX / 2, 0, 0).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("stream host reservation overflows")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);

            let base = CudaPlan::new(
                DEFAULT_LABEL,
                CudaPlanInput {
                    packed_pair_bytes: 0,
                    ..small(0)
                },
                u64::MAX,
            )
            .unwrap()
            .device_peak;
            let input = CudaPlanInput {
                packed_pair_bytes: u64::MAX - base,
                ..small(0)
            };
            let mut ticket =
                admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).unwrap();
            assert_eq!(ticket.plan.device_peak, u64::MAX);
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                ..stream
            };
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("stream device reservation overflows")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);
        }

        fn stream_repeat_reservation_is_rejected() {
            let input = CudaPlanInput {
                device_weight_cache_bytes: 1_000,
                ..small(0)
            };
            let mut ticket =
                admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).unwrap();
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            ticket.reserve_streaming(stream).unwrap();
            assert_eq!(ticket.device_weight_cache_bytes(), 360);
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("already reserved")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);
            let peak = ticket.plan.device_peak;
            ticket.into_cleanup(memory(peak * 4), false).unwrap()();
            assert_eq!(held(), (360, 0));
        }

        fn stream_aggregate_host_ceiling_is_preserved() {
            let first = reserve(100, 1_000).unwrap();
            let input = CudaPlanInput {
                device_weight_cache_bytes: 64,
                ..small(100)
            };
            let mut ticket = admit_cuda_plan(input, MemoryPolicy::default_share(), 1_000).unwrap();
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("host ceiling")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);
            let peak = ticket.plan.device_peak;
            ticket.into_cleanup(memory(peak * 4), false).unwrap()();
            let peak = first.plan.device_peak;
            first.into_cleanup(memory(peak * 4), false).unwrap()();
            assert_eq!(held(), (264, 0));

            let other = reserve(10_000_000_000_000_000_000, u64::MAX).unwrap();
            let mut ticket = reserve(0, u64::MAX).unwrap();
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(4_500_000_000_000_000_000, 0, 0)
                    .unwrap(),
                ..stream
            };
            let before = reservation_snapshot(&ticket);
            assert!(matches!(
                ticket.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("aggregate stream host reservation overflows")
            ));
            assert_eq!(reservation_snapshot(&ticket), before);
            drop(other);
        }

        fn stream_reservation() {
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            let mut refused = reserve(100, 867).unwrap();
            assert!(matches!(
                refused.reserve_streaming(stream),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(held(), (228, 0), "stream refusal must be atomic");
            assert!(refused.stream_plan.is_none());
            drop(refused);

            let mut ticket = reserve(100, u64::MAX).unwrap();
            let old_device = ticket.plan.device_peak;
            ticket.reserve_streaming(stream).unwrap();
            assert_eq!(held(), (1096, 0));
            assert_eq!(ticket.plan.device_peak, old_device + 576);
            let before = held();
            assert!(ticket.reserve_streaming(stream).is_err());
            assert_eq!(held(), before, "a second reservation must not charge twice");
            let peak = ticket.plan.device_peak;
            let cleanup = ticket.into_cleanup(memory(peak * 4), true).unwrap();
            assert_eq!(held(), (1096 + peak, peak));
            cleanup();
            assert_eq!(
                held(),
                (328, 0),
                "native cleanup returns stream host credit"
            );

            let input = CudaPlanInput {
                device_weight_cache_bytes: 4096,
                ..small(0)
            };
            let mut ticket =
                admit_cuda_plan(input, MemoryPolicy::default_share(), u64::MAX).unwrap();
            let before = held();
            let peak = ticket.plan.device_peak;
            ticket.reserve_streaming(stream).unwrap();
            assert_eq!(ticket.device_weight_cache_bytes(), 4096 - 640);
            assert_eq!(
                ticket.plan.device_peak,
                peak - 64,
                "banks partition optional cache credit"
            );
            assert_eq!(held(), before);
            let cleanup = ticket.into_cleanup(memory(peak * 4), false).unwrap();
            cleanup();
            assert_eq!(held(), (328 + 4096 - 640, 0));
            let before_overflow = held();
            let mut overflow = reserve(0, u64::MAX).unwrap();
            let huge = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(u64::MAX / 2, 0, 0).unwrap(),
                ..stream
            };
            assert!(matches!(overflow.reserve_streaming(huge),
                Err(EngError::MemoryPlan(message)) if message.contains("stream host reservation overflows")));
            assert_eq!(held(), (before_overflow.0 + 128, 0));
            assert!(overflow.stream_plan.is_none());
            let peak = overflow.plan.device_peak;
            overflow.into_cleanup(memory(peak * 4), false).unwrap()();
            assert_eq!(held(), before_overflow);
        }

        fn poisoned_ledger() {
            let ticket = reserve(100, 1_000).unwrap();
            let peak = ticket.plan.device_peak;
            let cleanup = ticket.into_cleanup(memory(peak * 2), false).unwrap();
            let mut streaming = reserve(0, 1_000).unwrap();
            let before = held();
            let poisoned = std::thread::spawn(|| {
                let _held = HELD.lock().unwrap();
                panic!("intentional reservation-ledger poison");
            });
            assert!(poisoned.join().is_err());
            let snapshot = reservation_snapshot(&streaming);
            let stream = ChunkStreamPlan {
                banks: crate::expert_tier::StreamBankPlan::new(256, 64, 128).unwrap(),
                max_pairs: 16,
                up_shape: [32, 32],
            };
            assert!(matches!(
                streaming.reserve_streaming(stream),
                Err(EngError::MemoryPlan(message)) if message.contains("ledger is poisoned")
            ));
            assert_eq!(reservation_snapshot(&streaming), snapshot);
            cleanup();
            assert_eq!(held(), before);
            assert!(matches!(reserve(0, 1_000), Err(EngError::MemoryPlan(_))));
            assert_eq!(held(), before);
        }

        #[test]
        fn owned_reservation_contract() {
            let cases: [(&str, fn()); 18] = [
                (
                    "auto-cache-integrated",
                    auto_cache_counts_both_copies_on_integrated_hardware,
                ),
                (
                    "auto-cache",
                    auto_device_cache_uses_the_measured_card_budget,
                ),
                ("host", host_boundaries),
                ("cleanup", cleanup_and_reload),
                ("discard", discarded_obligation),
                ("integrated", integrated_atomicity),
                ("concurrent", concurrent_same_snapshot),
                ("invalid", invalid_and_overflow),
                ("host-overflow", aggregate_overflows),
                ("device-overflow", device_overflow),
                ("limits", transfer_and_peak_plan),
                ("stream", stream_reservation),
                (
                    "stream_host_scratch_refunds_cache_at_exact_ceiling",
                    stream_host_scratch_refunds_cache_at_exact_ceiling,
                ),
                (
                    "stream_real_shortage_keeps_reservation_unchanged",
                    stream_real_shortage_keeps_reservation_unchanged,
                ),
                (
                    "stream_refund_uses_larger_of_host_and_device",
                    stream_refund_uses_larger_of_host_and_device,
                ),
                (
                    "stream_refund_checks_overflow_before_mutation",
                    stream_refund_checks_overflow_before_mutation,
                ),
                (
                    "stream_repeat_reservation_is_rejected",
                    stream_repeat_reservation_is_rejected,
                ),
                (
                    "stream_aggregate_host_ceiling_is_preserved",
                    stream_aggregate_host_ceiling_is_preserved,
                ),
            ];
            if let Ok(case) = std::env::var(CASE) {
                if case == "poison" {
                    poisoned_ledger();
                } else {
                    (cases.iter().find(|entry| entry.0 == case).unwrap().1)();
                }
                return;
            }
            for case in cases.iter().map(|entry| entry.0).chain(["poison"]) {
                let output = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", NAME, "--nocapture"])
                    .env(CASE, case)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "case={case} status={} stdout={} stderr={}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                println!("reservation case={case} passed");
            }
        }
    }
}
