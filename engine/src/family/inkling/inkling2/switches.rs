//! The optional CUDA paths of Inkling 2 text serving, each with its environment name and default
//! (see [`crate::family::switch_table`] for how a value is read). The defaults are the set
//! measured fastest on the RTX 3090 with both published GGUF layouts (UD-IQ1_M and an IQ4_NL
//! fine-tune), with the same greedy text as the baseline paths. The diagnostic paths stay off.
//! So does `DECODE_Q8_EXPERTS`, although it measured faster: its q8_1 input window adds numerical
//! divergence for a 1.57 % served gain, which does not pay in the standard configuration (Dan,
//! 2026-12-05); `1` selects it.
//! `LoadPolicy`, `BatchStreamedExperts`, and `PartialResidentAttention` default to `auto`: the
//! host figures or partial-fit policy choose each path at load time while honoring explicit
//! `0`/`1` overrides.
crate::family::switch_table::switch_table! {
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code, reason = "most paths exist only in CUDA builds")
    )]
    pub(crate) enum Switch {
        AllowSlowFallback = "FIFI_INKLING_CUDA_ALLOW_SLOW_FALLBACK", false;
        AllocCache = "FIFI_INKLING_CUDA_ALLOC_CACHE", true;
        BatchAttentionProjections = "FIFI_INKLING_CUDA_BATCH_ATTENTION_PROJECTIONS", true;
        BatchControllers = "FIFI_INKLING_CUDA_BATCH_CONTROLLERS", true;
        BatchExperts = "FIFI_INKLING_CUDA_BATCH_EXPERTS", true;
        BatchRelativeAttention = "FIFI_INKLING_CUDA_BATCH_RELATIVE_ATTENTION", true;
        BatchRouter = "FIFI_INKLING_CUDA_BATCH_ROUTER", true;
        BatchStreamedExperts = "FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS", auto;
        CacheExperts = "FIFI_INKLING_CUDA_CACHE_EXPERTS", true;
        ChainAttentionInput = "FIFI_INKLING_CUDA_CHAIN_ATTENTION_INPUT", true;
        ChainAttentionOutput = "FIFI_INKLING_CUDA_CHAIN_ATTENTION_OUTPUT", true;
        ChainLocalDecode = "FIFI_INKLING_CUDA_CHAIN_LOCAL_DECODE", true;
        ChainMlpExperts = "FIFI_INKLING_CUDA_CHAIN_MLP_EXPERTS", true;
        CudaDeviceOnlyKv = "FIFI_INKLING_CUDA_DEVICE_ONLY_KV", false;
        DecodeExactQ2Down = "FIFI_INKLING_CUDA_DECODE_EXACT_Q2_DOWN", false;
        DecodeQ8Experts = "FIFI_INKLING_CUDA_DECODE_Q8_EXPERTS", false;
        DecodeSplit = "FIFI_INKLING_CUDA_DECODE_SPLIT", true;
        DenseStream = "FIFI_INKLING_CUDA_DENSE_STREAM", true;
        DeviceExpertPrefill = "FIFI_INKLING_CUDA_DEVICE_EXPERT_PREFILL", true;
        DeviceExpertPrefillExactTile = "FIFI_INKLING_CUDA_DEVICE_EXPERT_PREFILL_EXACT_TILE", true;
        DeviceExpertPrefillGroupedDq = "FIFI_INKLING_CUDA_DEVICE_EXPERT_PREFILL_GROUPED_DQ", true;
        DeviceExpertPrefillWmma = "FIFI_INKLING_CUDA_DEVICE_EXPERT_PREFILL_WMMA", true;
        DeviceRouting = "FIFI_INKLING_CUDA_DEVICE_ROUTING", true;
        DirectResident = "FIFI_INKLING_CUDA_DIRECT_RESIDENT", true;
        GateDot = "FIFI_INKLING_CUDA_GATE_DOT", true;
        GroupAttention = "FIFI_INKLING_CUDA_GROUP_ATTENTION", true;
        GroupProjections = "FIFI_INKLING_CUDA_GROUP_PROJECTIONS", true;
        GroupedChainAttention = "FIFI_INKLING_CUDA_GROUPED_CHAIN_ATTENTION", true;
        GroupedVerify = "FIFI_INKLING_CUDA_GROUPED_VERIFY", false;
        Iq2Gate = "FIFI_INKLING_CUDA_IQ2_GATE", false;
        LoadPolicy = "FIFI_INKLING_CUDA_LOAD_POLICY", auto;
        MultirowControllers = "FIFI_INKLING_CUDA_MULTIROW_CONTROLLERS", true;
        Nvfp4DownCoop = "FIFI_INKLING_CUDA_NVFP4_DOWN_COOP", true;
        PackedGguf = "FIFI_INKLING_CUDA_PACKED_GGUF", true;
        PartialResidentAttention = "FIFI_INKLING_CUDA_PARTIAL_RESIDENT_ATTENTION", auto;
        PrefillAttentionSide = "FIFI_INKLING_CUDA_PREFILL_ATTENTION_SIDE", true;
        PrefillTensorCoreProjections = "FIFI_INKLING_CUDA_PREFILL_TENSOR_CORE_PROJECTIONS", true;
        PrefillTensorCoreExperts = "FIFI_INKLING_CUDA_PREFILL_TENSOR_CORE_EXPERTS", true;
        PrefillDeviceOnlyExperts = "FIFI_INKLING_CUDA_PREFILL_DEVICE_ONLY_EXPERTS", true;
        PrefillControllerWorkspace = "FIFI_INKLING_CUDA_PREFILL_CONTROLLER_WORKSPACE", true;
        PrefillOutputConv = "FIFI_INKLING_CUDA_PREFILL_OUTPUT_CONV", true;
        PrefillQ6RowReuse = "FIFI_INKLING_CUDA_PREFILL_Q6_ROW_REUSE", true;
        PrefillQ8OutputExact4 = "FIFI_INKLING_CUDA_PREFILL_Q8_OUTPUT_EXACT4", true;
        PrefillQ8RowReuse = "FIFI_INKLING_CUDA_PREFILL_Q8_ROW_REUSE", true;
        PrefillQ8RowReuseReport = "FIFI_INKLING_CUDA_PREFILL_Q8_ROW_REUSE_REPORT", false;
        PrefillQ8Visit = "FIFI_INKLING_CUDA_PREFILL_Q8_VISIT", true;
        PrefillQueryTiles = "FIFI_INKLING_CUDA_PREFILL_QUERY_TILES", true;
        PrefillRebuildGates = "FIFI_INKLING_CUDA_PREFILL_REBUILD_GATES", true;
        PrefillResidentExpertConv = "FIFI_INKLING_CUDA_PREFILL_RESIDENT_EXPERT_CONV", true;
        PrefillKvPrep = "FIFI_INKLING_CUDA_PREFILL_KV_PREP", true;
        PrefillDeviceEmbed = "FIFI_INKLING_CUDA_PREFILL_DEVICE_EMBED", true;
        PrefillUnifiedWalk = "FIFI_INKLING_CUDA_PREFILL_UNIFIED_WALK", true;
        PrefillDeviceConv = "FIFI_INKLING_CUDA_PREFILL_DEVICE_CONV", true;
        PrefillResidentQuery = "FIFI_INKLING_CUDA_PREFILL_RESIDENT_QUERY", true;
        PrefillReuseExpertStage = "FIFI_INKLING_CUDA_PREFILL_REUSE_EXPERT_STAGE", true;
        PrefillRouterInputReuse = "FIFI_INKLING_CUDA_PREFILL_ROUTER_INPUT_REUSE", true;
        PrefillWeightMlp = "FIFI_INKLING_CUDA_PREFILL_WEIGHT_MLP", true;
        PrefillWeightPanels = "FIFI_INKLING_CUDA_PREFILL_WEIGHT_PANELS", true;
        PrefillWeightWide = "FIFI_INKLING_CUDA_PREFILL_WEIGHT_WIDE", true;
        PrefillWorkspacePool = "FIFI_INKLING_CUDA_PREFILL_WORKSPACE_POOL", true;
        Profile = "FIFI_INKLING_CUDA_PROFILE", false;
        Q8Activations = "FIFI_INKLING_CUDA_Q8_ACTIVATIONS", false;
        RequireResidentProjections = "FIFI_INKLING_CUDA_REQUIRE_RESIDENT_PROJECTIONS", false;
        ResidentAttention = "FIFI_INKLING_CUDA_RESIDENT_ATTENTION", true;
        ResidentAttentionReserve = "FIFI_INKLING_CUDA_RESIDENT_ATTENTION_RESERVE", false;
        ResidentControllers = "FIFI_INKLING_CUDA_RESIDENT_CONTROLLERS", true;
        ResidentPrefill = "FIFI_INKLING_CUDA_RESIDENT_PREFILL", true;
        ResidentPrefillMlp = "FIFI_INKLING_CUDA_RESIDENT_PREFILL_MLP", true;
        ResidentToken = "FIFI_INKLING_CUDA_RESIDENT_TOKEN", true;
        ResidentTokenGraph = "FIFI_INKLING_CUDA_RESIDENT_TOKEN_GRAPH", true;
        ResidentVisit = "FIFI_INKLING_CUDA_RESIDENT_VISIT", true;
        StagePrefillControllers = "FIFI_INKLING_CUDA_STAGE_PREFILL_CONTROLLERS", true;
        StreamExperts = "FIFI_INKLING_CUDA_STREAM_EXPERTS", true;
        VocabSoftcap = "FIFI_INKLING_CUDA_VOCAB_SOFTCAP", true;
        WaitForProjections = "FIFI_INKLING_CUDA_WAIT_FOR_PROJECTIONS", true;
    }
}

/// Snapshots the 12 numerical Inkling CUDA switches together with shared CUDA kernel and GEMM
/// policies for load-time numerical identity reporting.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn numerical_switch_snapshot(
    ctx: Option<&crate::kernels::cuda::CudaContext>,
) -> Vec<String> {
    let mut out = vec![
        format!("allow_slow_fallback={}", Switch::AllowSlowFallback.on()),
        format!("decode_q8_experts={}", Switch::DecodeQ8Experts.on()),
        format!("decode_split={}", Switch::DecodeSplit.on()),
        format!(
            "device_expert_prefill_wmma={}",
            Switch::DeviceExpertPrefillWmma.on()
        ),
        format!("gate_dot={}", Switch::GateDot.on()),
        format!("group_projections={}", Switch::GroupProjections.on()),
        format!("iq2_gate={}", Switch::Iq2Gate.on()),
        format!("packed_gguf={}", Switch::PackedGguf.on()),
        format!(
            "prefill_tensor_core_projections={}",
            Switch::PrefillTensorCoreProjections.on()
        ),
        format!(
            "prefill_tensor_core_experts={}",
            Switch::PrefillTensorCoreExperts.on()
        ),
        format!("q8_activations={}", Switch::Q8Activations.on()),
        format!("vocab_softcap={}", Switch::VocabSoftcap.on()),
        crate::kernels::cuda::numeric_switches(),
        format!(
            "fp_tc={}",
            crate::kernels::cuda::resident::dense_gemv::fp_tc_enabled()
        ),
    ];
    if let Some(ctx) = ctx {
        out.push(format!(
            "fp_wmma={}",
            crate::kernels::cuda::resident::dense_gemv::fp_wmma_enabled(ctx)
        ));
        out.push(format!(
            "sub256={}",
            crate::kernels::cuda::prefill::gemm_q::sub256_prefill_enabled(ctx)
        ));
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::{Switch, TABLE};

    #[test]
    fn every_switch_has_its_own_row_and_name() {
        for (index, &(switch, name, _)) in TABLE.iter().enumerate() {
            assert_eq!(switch as usize, index, "{switch:?} is out of order");
            assert_eq!(switch.name(), name);
            assert!(name.starts_with("FIFI_INKLING_CUDA_"), "{name}");
        }
        let mut names: Vec<_> = TABLE.iter().map(|row| row.1).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TABLE.len());
    }

    #[test]
    fn the_diagnostic_paths_are_off_by_default() {
        for switch in [Switch::Profile, Switch::PrefillQ8RowReuseReport] {
            assert_eq!(TABLE[switch as usize].2, Some(false), "{switch:?}");
        }
    }

    #[test]
    fn the_nvfp4_down_coop_is_on_by_default() {
        // On: three interleaved off/on serving rounds on the RTX 3090 measured +1.40 %, +1.44 % and
        // +1.62 % at short context with identical text, and the device test shows identical result
        // bits on the served shape (2026-12-12). `0` rolls back to the per-warp kernel.
        assert_eq!(TABLE[Switch::Nvfp4DownCoop as usize].2, Some(true));
    }

    #[test]
    fn the_q8_decode_window_is_off_by_default() {
        // Off although qualified: a 1.57 % served gain does not pay for the window's added
        // numerical divergence in the standard configuration (Dan, 2026-12-05); `1` selects it.
        assert_eq!(TABLE[Switch::DecodeQ8Experts as usize].2, Some(false));
    }

    #[test]
    fn a_load_waits_for_the_projections_by_default_and_refuses_only_on_request() {
        assert_eq!(TABLE[Switch::WaitForProjections as usize].2, Some(true));
        assert_eq!(
            TABLE[Switch::RequireResidentProjections as usize].2,
            Some(false)
        );
    }

    #[test]
    fn the_load_policy_defaults_to_auto() {
        assert_eq!(TABLE[Switch::LoadPolicy as usize].2, None);
        assert_eq!(TABLE[Switch::BatchStreamedExperts as usize].2, None);
        assert_eq!(TABLE[Switch::PartialResidentAttention as usize].2, None);
        let automatic: Vec<_> = TABLE
            .iter()
            .filter(|row| row.2.is_none())
            .map(|row| row.1)
            .collect();
        assert_eq!(
            automatic,
            vec![
                "FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS",
                "FIFI_INKLING_CUDA_LOAD_POLICY",
                "FIFI_INKLING_CUDA_PARTIAL_RESIDENT_ATTENTION",
            ]
        );
    }

    #[test]
    fn retired_five_stream_prefill_switches_are_removed() {
        let names: Vec<_> = TABLE.iter().map(|row| row.1).collect();
        for retired in [
            "FIFI_INKLING_CUDA_PREFILL_DEVICE_PROMPT",
            "FIFI_INKLING_CUDA_PREFILL_DEVICE_BANKED",
            "FIFI_INKLING_CUDA_PREFILL_EVENT_SYNC",
        ] {
            assert!(
                !names.contains(&retired),
                "retired switch still present: {retired}"
            );
        }
    }
}
