pub(crate) mod admission;
pub(crate) mod admission_sketch;
pub(crate) mod card_fit;
pub(crate) mod cell_pool;
pub mod chat_protocols;
mod config;
pub(crate) mod pooled_sessions;
pub(in crate::family) mod prefill_rows;
pub(crate) mod prefix_index;
pub(crate) mod prompt_feed;
// Gated with the CUDA families: the step's result pair and kernels are device types.
pub(crate) mod decision;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(
    dead_code,
    reason = "report and cache-form helpers that the CUDA step reaches only under test or tracing"
)]
pub(crate) mod decode_step;
pub(crate) mod engine_announce;
pub(crate) mod engine_identity;
pub(crate) mod execution_identity;
#[allow(
    dead_code,
    reason = "the worker and the server jobs run the seam and every family executor implements it; the allow covers the members only tests still reach"
)]
pub(crate) mod executor;
pub(crate) mod hardware_capability;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(in crate::family) mod hf_names;

pub(crate) mod device_budget;
#[allow(
    dead_code,
    reason = "ungated so plain host gates run its order test; the card families that build their step on it are native-cuda"
)]
pub(crate) mod engine_owner;
/// The shared host half of the expert-bank seam: the slot-policy contract, the host places,
/// the copy plan of a pass, the counters. Ungated on purpose so plain host gates compile and
/// run the seam's tests without the card feature.
#[allow(
    dead_code,
    reason = "ungated so plain host gates compile the seam; the Flash-Next bank reaches it everywhere, the flint resident cache under test or native-cuda; the allow covers the members only tests still reach"
)]
pub(crate) mod expert_bank;
#[allow(
    dead_code,
    reason = "ungated backend-neutral MoE grouping planner shared by Metal, CUDA, and MLX callers; individual feature sets reach subsets of its helpers"
)]
pub(crate) mod expert_group_plan;
pub(crate) mod expert_placement;
pub mod flint;
pub mod gemma;
pub(crate) mod gguf_inventory;
pub mod gguf_model;
pub(crate) mod gguf_select;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
// Gated with the CUDA families because the book reads the kernels' resident step params
// (kernels::cuda::resident::step_params), even though the bookkeeping itself is pure.
pub(in crate::family) mod graph_state;
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "the CUDA prompt paths are the callers")
)]
pub(crate) mod host_rows;
pub(crate) mod host_shape;
/// The shared plan of a prefix store whose entries live in host memory, plus the MLX host copy handle.
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(
        dead_code,
        reason = "the CUDA starts are the callers; host builds test the plan; MLX reads HostCopy"
    )
)]
pub(crate) mod host_store;
pub mod inkling;
pub mod keys;
#[allow(
    dead_code,
    reason = "the CUDA families are the callers today; helpers kept for the start path and the tests"
)]
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(
        unused_imports,
        reason = "the re-exports are used by the CUDA families only"
    )
)]
pub(crate) mod kv_disk;
pub(crate) mod kv_format;
pub(crate) mod kv_ring;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: S0 reference codec, S1 wires it as a derived plane"
    )
)]
pub(crate) mod kvq_codec;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #174 Slice 2A pure-Rust media input and preprocessing contract"
    )
)]
pub(crate) mod media_input;
pub(crate) mod mellum;
pub(crate) mod mem;
pub mod minicpm;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod mlx_budget;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod mlx_kv;
pub(crate) mod mlx_report;
#[cfg(all(
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod mlx_stream_stats;
#[allow(
    dead_code,
    reason = "staged shared GGUF mmproj vision and video contract (#174)"
)]
pub(crate) mod mmproj;
pub(crate) mod muse_glimmer;
pub mod nemochonk;
pub mod nemotron;
pub mod qwen;
pub mod raon;
#[allow(
    dead_code,
    reason = "the recipe types are live in the Flash-Next GGUF loader (qwen4_recipe and the native step module); StepStateLayout::from_recipe is test-only until S5.4 opens a model from the recipe"
)]
pub(crate) mod recipe;
pub(crate) mod registry;
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "CUDA decode step is the active producer")
)]
pub(crate) mod route_stage;
pub(crate) mod serve_config;
pub(crate) mod session_park;
pub(crate) mod settings_types;
pub(crate) mod slot_request;
pub(crate) mod step;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod step_dims;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "test-only staged step session pool; no family executor adopts it on main"
)]
pub(crate) mod step_sessions;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(in crate::family) mod tensor_bytes;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #174 Slice 2B pure-Rust ViT f64-accumulated reference oracle"
    )
)]
pub(crate) mod vit_ref;
#[allow(
    dead_code,
    reason = "shared YaRN RoPE validation and scaling policy compiled and tested on host builds; family loaders adopt it incrementally"
)]
pub(crate) mod yarn_policy;

pub mod layer_weights;
pub mod mapped_file;
pub(in crate::family) mod math;
pub(crate) use math::sigmoid;
#[allow(
    dead_code,
    reason = "no engine path calls the store yet; only its tests do"
)]
pub(crate) mod parking;
pub(crate) mod plan_decision;
pub(crate) mod plan_rows;
/// The shared prefill core promoted from the first chunked family: the admission arithmetic
/// (device-free) and the CUDA arena-fill and chunk-driver primitives. Family plans stay with their
/// families. Nothing here names a family.
pub(crate) mod prefill;
#[allow(
    dead_code,
    reason = "the Qwen3.6 host and CUDA loads, the Flash-Next MoE/PLE blocks and the Nemotron host projector run the seam; the allow covers the adapters only tests still reach"
)]
pub(crate) mod project;
pub mod quantization;
pub mod recurrent;
pub mod route;
#[allow(
    dead_code,
    reason = "the server jobs and the family executors build samplers through the seam; the allow covers the members only tests still reach"
)]
pub(crate) mod sampler;
pub(crate) mod scoring;
#[allow(
    dead_code,
    reason = "the Bolt start plans its sequence count with it; the allow covers host builds, where only the tests call it"
)]
pub(crate) mod seq_plan;
#[allow(
    dead_code,
    reason = "the worker and the Qwen3.6, Flint and Flash-Next executors use the session; the allow covers the members only tests still call"
)]
pub(crate) mod session;
pub mod spec;
#[allow(
    dead_code,
    reason = "the CUDA n-gram step reaches the repeat index, the accept rule, the window and the driver; the MTP chain, the calibrator and the hybrid and dynamic settings are reached only from tests until the MTP draft step exists"
)]
pub(crate) mod speculate;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod state_words;
#[allow(
    dead_code,
    reason = "the MLX and CUDA executor paths and their tests reach these weights; the plain host build does not until the trunk is qualified"
)]
pub(in crate::family) mod stored;
pub(crate) mod switch_table;
/// Qualification only: the quality legs of every family score a fixed stream through it.
#[cfg(test)]
pub(crate) mod teacher_forced;
pub mod tier_budget;
pub(crate) mod tiered_classify;
/// Qualification only: the device harnesses and the offline verdict are tests.
#[cfg(test)]
pub(crate) mod token_forcing;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #174 Slice 3A GGUF ViT weight loader; Slice 3B wires into MmprojEncoder"
    )
)]
pub(crate) mod vit_gguf;
pub mod weight_plan;
#[allow(
    dead_code,
    reason = "the Bolt executor runs its windows through the driver; the allow covers host builds, where only the tests call it"
)]
pub(crate) mod window;

pub use chat_protocols::{
    FLASH_NEXT_PROTOCOL, FLINT_PROTOCOL, GEMMA4_PROTOCOL, INKLING_LOOP_PROTOCOL,
    INKLING_MINI_PROTOCOL, MELLUM_PROTOCOL, MINICPM5_PROTOCOL, MUSE_GLIMMER_PROTOCOL,
    NEMOCHONK_PROTOCOL, NEMOCHONK_TEMPLATE, NEMOTRON_35_PROTOCOL, QWEN_PROTOCOL, QWEN4_PROTOCOL,
    RAON1_PROTOCOL, protocol_for_family, protocols_for_family,
};
pub use keys::{KeyTier, TierAssignment};
pub use layer_weights::{
    AttentionWeights, DeltaWeights, ExpertStack, FeedForwardWeights, LayerWeights, MixerWeights,
    ProjectionWeights, SharedExpertWeights,
};
pub use recurrent::RecurrentLayout;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub use recurrent::RecurrentState;
pub use route::{Routed, route_experts};
pub use spec::{
    Act, AttentionKind, DenseMlp, FamilySpec, HyperConnection, LinearAttention, NEMOTRON_BOLT_E4B,
    QWEN_FAMILY, QWEN_VARIANTS, QWEN3_6_35B_A3B, QWEN3_8_27B_DENSE, QWEN3_8_FLASH_NEXT,
    QWEN4_35B_A3B, Router, qwen3_8_flash_next,
};
pub use weight_plan::{PlanEntry, WeightPlan};

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::{
    EngError,
    cache::{KvPartsRef, KvStore, LayerStateKind},
    kernels::MlxKernels,
    tensor::{Dtype, ExecutionTensor},
};

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub fn attend_preprojected(
    kernels: &mut MlxKernels,
    query: &ExecutionTensor,
    cache: &KvStore,
    upto: u32,
) -> Result<ExecutionTensor, EngError> {
    let LayerStateKind::DenseKv { heads: 1, dim } = cache.kind() else {
        return Err(EngError::BadRequest(
            "attention requires a single-head dense cache".into(),
        ));
    };
    if upto == 0 || query.dtype() != Dtype::F32 || query.shape() != [1, 1, dim] {
        return Err(EngError::BadRequest(
            "attention query or prefix is invalid".into(),
        ));
    }
    let KvPartsRef::Dense(parts) = cache.parts(upto)? else {
        return Err(EngError::BadRequest(
            "attention requires a dense cache".into(),
        ));
    };
    kernels.attend_dense(query, parts)
}

#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod resident_tests {

    use crate::{
        EngError,
        cache::{DenseParts, KvParts, KvStore, LayerStateKind, QuantLayout},
        kernels::MlxKernels,
        sched::SessionBudget,
        tensor::{Dtype, ExecutionTensor, Tensor},
    };

    use super::attend_preprojected;

    const KEYS: [f32; 16] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    const VALUES: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    fn tensor(shape: Vec<u32>, values: &[f32]) -> Tensor {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Tensor::try_from_host(Dtype::F32, shape, bytes).unwrap()
    }

    fn read_values(kernels: &mut MlxKernels, output: &ExecutionTensor) -> Vec<f32> {
        let host = kernels.readback(output).unwrap();
        host.host_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }

    fn assert_two_token_oracle(values: &[f32]) {
        assert!((values[0] - 0.412_521).abs() <= 0.00001);
        assert!((values[1] - 0.587_479).abs() <= 0.00001);
        assert!(values[2..].iter().all(|value| value.abs() <= 0.00001));
    }

    struct Fixture {
        kernels: MlxKernels,
        budget: SessionBudget,
        cache: KvStore,
        query: ExecutionTensor,
    }

    impl Fixture {
        fn new() -> Self {
            let mut kernels = MlxKernels::try_new().unwrap();
            let query = kernels
                .import_tensor(&tensor(vec![1, 1, 8], &VALUES[..8]))
                .unwrap();
            let cache = KvStore::try_new(
                LayerStateKind::DenseKv { heads: 1, dim: 8 },
                Dtype::F32,
                kernels.owner_key(),
                128,
            )
            .unwrap();
            Self {
                kernels,
                budget: SessionBudget::new(128),
                cache,
                query,
            }
        }

        fn append(&mut self, keys: &[f32], values: &[f32]) {
            assert_eq!(keys.len(), values.len());
            let steps = u32::try_from(keys.len() / 8).unwrap();
            let shape = vec![1, steps, 8];
            let key = self
                .kernels
                .import_tensor(&tensor(shape.clone(), keys))
                .unwrap();
            let value = self.kernels.import_tensor(&tensor(shape, values)).unwrap();
            let growth = self.budget.acquire_growth(u64::from(steps) * 64).unwrap();
            self.cache
                .append(KvParts::Dense(DenseParts { key, value, steps }), growth)
                .unwrap();
        }

        fn two_tokens(split: bool) -> Self {
            let mut fixture = Self::new();
            if split {
                fixture.append(&KEYS[..8], &VALUES[..8]);
                fixture.append(&KEYS[8..], &VALUES[8..]);
            } else {
                fixture.append(&KEYS, &VALUES);
            }
            fixture
        }
    }

    #[test]
    fn dense_attention_uses_only_visible_resident_prefix() {
        let _serial = crate::native_test_lock();
        let mut fixture = Fixture::two_tokens(false);
        let first =
            attend_preprojected(&mut fixture.kernels, &fixture.query, &fixture.cache, 1).unwrap();
        let second =
            attend_preprojected(&mut fixture.kernels, &fixture.query, &fixture.cache, 2).unwrap();
        assert_eq!(first.shape(), [1, 1, 8]);
        assert_eq!(first.dtype(), Dtype::F32);
        assert_eq!(second.shape(), [1, 1, 8]);
        assert_eq!(fixture.cache.len(), 2);
        assert_eq!(fixture.cache.bytes(), 128);
        assert_eq!(fixture.budget.used(), 128);
        drop(fixture.cache);
        drop(fixture.query);
        assert_eq!(fixture.budget.used(), 0);
        assert_eq!(
            read_values(&mut fixture.kernels, &first),
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_two_token_oracle(&read_values(&mut fixture.kernels, &second));
    }

    #[test]
    fn dense_attention_joins_visible_chunks_in_order() {
        let _serial = crate::native_test_lock();
        let mut fixture = Fixture::two_tokens(true);
        let result =
            attend_preprojected(&mut fixture.kernels, &fixture.query, &fixture.cache, 2).unwrap();
        assert_two_token_oracle(&read_values(&mut fixture.kernels, &result));
        assert_eq!(fixture.cache.len(), 2);
        assert_eq!(fixture.cache.bytes(), 128);
    }

    #[test]
    fn invalid_attention_inputs_leave_the_cache_and_owner_ready() {
        let _serial = crate::native_test_lock();
        let mut fixture = Fixture::two_tokens(false);
        let bad = fixture
            .kernels
            .import_tensor(&tensor(vec![1, 2, 8], &[0.0; 16]))
            .unwrap();
        let quant = KvStore::try_new(
            LayerStateKind::QuantKv(QuantLayout {
                heads: 1,
                key_dim: 32,
                value_dim: 32,
                rope_cols: 0,
                bits: 8,
                group_size: 32,
                src_dtype: Dtype::F32,
                meta_dtype: Dtype::F32,
            }),
            Dtype::F32,
            fixture.kernels.owner_key(),
            0,
        )
        .unwrap();
        assert!(matches!(
            attend_preprojected(&mut fixture.kernels, &bad, &fixture.cache, 1),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            attend_preprojected(&mut fixture.kernels, &fixture.query, &quant, 1),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            attend_preprojected(&mut fixture.kernels, &fixture.query, &fixture.cache, 0),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(fixture.cache.len(), 2);
        assert_eq!(fixture.cache.bytes(), 128);
        assert_eq!(fixture.budget.used(), 128);
        let result =
            attend_preprojected(&mut fixture.kernels, &fixture.query, &fixture.cache, 1).unwrap();
        assert_eq!(read_values(&mut fixture.kernels, &result)[0], 1.0);
    }
}
