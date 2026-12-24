/// The function runs `git` in the package directory and returns the trimmed
/// output of a successful command.
fn git(args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The commit, the working-tree state and the compiler this binary is built from, as
/// `rustc-env` facts for `family::execution_identity`. `FIFI_BUILD_COMMIT` and
/// `FIFI_BUILD_DIRTY` override the git reading.
fn emit_build_identity() {
    println!("cargo:rerun-if-env-changed=FIFI_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=FIFI_BUILD_DIRTY");
    let commit = std::env::var("FIFI_BUILD_COMMIT")
        .ok()
        .or_else(|| git(&["rev-parse", "HEAD"]));
    let dirty = match std::env::var("FIFI_BUILD_DIRTY") {
        Ok(value) => value == "1",
        Err(_) => git(&["status", "--porcelain", "--untracked-files=no"])
            .is_some_and(|status| !status.is_empty()),
    };
    println!(
        "cargo:rustc-env=FIFI_BUILD_COMMIT={}",
        commit.unwrap_or_default()
    );
    println!("cargo:rustc-env=FIFI_BUILD_DIRTY={}", u8::from(dirty));
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    if let Ok(output) = std::process::Command::new(rustc).arg("--version").output()
        && output.status.success()
    {
        println!(
            "cargo:rustc-env=FIFI_BUILD_RUSTC={}",
            String::from_utf8_lossy(&output.stdout).trim()
        );
    }
    // A new commit, branch ref move, or changed index rebuilds the facts.
    if let Some(dir) = git(&["rev-parse", "--git-dir"]) {
        println!("cargo:rerun-if-changed={dir}/HEAD");
        println!("cargo:rerun-if-changed={dir}/index");
        if let Some(symref) = git(&["symbolic-ref", "-q", "HEAD"]) {
            let common = git(&["rev-parse", "--git-common-dir"]).unwrap_or_else(|| dir.clone());
            let ref_path = std::path::Path::new(&common).join(&symref);
            if ref_path.is_file() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
            let packed = std::path::Path::new(&common).join("packed-refs");
            if packed.is_file() {
                println!("cargo:rerun-if-changed={}", packed.display());
            }
        }
    }
}

fn main() {
    emit_build_identity();
    println!("cargo:rerun-if-env-changed=FIFI_BUILD_FORCE_NATIVE_REBUILD");
    println!("cargo:rerun-if-env-changed=FIFI_BUILD_NATIVE_FINGERPRINT");
    println!("cargo:rerun-if-env-changed=CXXSTDLIB");
    println!("cargo:rerun-if-env-changed=NVCC_PREPEND_FLAGS");
    println!("cargo:rerun-if-env-changed=NVCC_APPEND_FLAGS");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=CFLAGS");
    println!("cargo:rerun-if-env-changed=CXXFLAGS");
    println!("cargo:rerun-if-env-changed=NVCCFLAGS");
    println!("cargo:rerun-if-env-changed=CRATE_CC_NO_DEFAULTS");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rustc-check-cfg=cfg(fifi_gdn_partition_qualification)");
    println!("cargo:rerun-if-env-changed=FIFI_GDN_PARTITION_QUALIFY");
    if std::env::var("FIFI_GDN_PARTITION_QUALIFY").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=fifi_gdn_partition_qualification");
    }
    println!("cargo:rerun-if-changed=src/kernels/mlx/native/guard.cpp");
    println!("cargo:rerun-if-changed=src/kernels/mlx/native/device_caps.mm");
    println!("cargo:rerun-if-changed=src/kernels/decision/anebridge.mm");
    println!("cargo:rerun-if-changed=src/kernels/ane/native/ane_runtime.mm");
    println!("cargo:rerun-if-changed=src/kernels/metal/bridge.mm");
    println!("cargo:rerun-if-env-changed=INFERENCE_NATIVE_COVERAGE");
    build_cuda();
    build_vulkan();
    let macos_arm = matches!(
        (
            std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
            std::env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
        ),
        (Ok("macos"), Ok("aarch64"))
    );
    if macos_arm && std::env::var("CARGO_FEATURE_NATIVE_ANE").is_ok() {
        let fp = macos_native_fingerprint(
            "ane",
            &[
                "src/kernels/decision/anebridge.mm",
                "src/kernels/ane/native/ane_runtime.mm",
            ],
            &[],
            &["INFERENCE_NATIVE_COVERAGE"],
        );
        if let Some(ref fp) = fp
            && try_reuse_native_archives("fifi_ane_bridge", &["inference_ane_bridge"], fp, "c++")
        {
            write_native_mode("fifi_ane_bridge", "skipped");
        } else {
            clear_native_manifest("fifi_ane_bridge");
            let mut ane = cc::Build::new();
            ane.cpp(true)
                .std("c++17")
                .compiler("/usr/bin/clang++")
                .file("src/kernels/decision/anebridge.mm")
                .file("src/kernels/ane/native/ane_runtime.mm")
                .flag("-fobjc-arc")
                .flag("-Wno-deprecated-declarations")
                .warnings_into_errors(true);
            if std::env::var("INFERENCE_NATIVE_COVERAGE").as_deref() == Ok("1") {
                ane.flag("-fprofile-instr-generate")
                    .flag("-fcoverage-mapping");
            }
            ane.compile("inference_ane_bridge");
            if let Some(ref fp) = fp {
                record_native_archives("fifi_ane_bridge", &["inference_ane_bridge"], fp);
            }
            write_native_mode("fifi_ane_bridge", "compiled");
        }
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=IOSurface");
    }
    if macos_arm && std::env::var("CARGO_FEATURE_NATIVE_METAL").is_ok() {
        let fp = macos_native_fingerprint("metal", &["src/kernels/metal/bridge.mm"], &[], &[]);
        if let Some(ref fp) = fp
            && try_reuse_native_archives(
                "fifi_metal_bridge",
                &["inference_metal_bridge"],
                fp,
                "c++",
            )
        {
            write_native_mode("fifi_metal_bridge", "skipped");
        } else {
            clear_native_manifest("fifi_metal_bridge");
            let mut metal = cc::Build::new();
            metal
                .cpp(true)
                .std("c++17")
                .compiler("/usr/bin/clang++")
                .file("src/kernels/metal/bridge.mm")
                .flag("-fobjc-arc")
                .flag("-Wno-deprecated-declarations")
                .warnings_into_errors(true);
            metal.compile("inference_metal_bridge");
            if let Some(ref fp) = fp {
                record_native_archives("fifi_metal_bridge", &["inference_metal_bridge"], fp);
            }
            write_native_mode("fifi_metal_bridge", "compiled");
        }
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=IOSurface");
    }
    if !macos_arm || std::env::var_os("CARGO_FEATURE_NATIVE_MLX").is_none() {
        return;
    }
    let fp = macos_native_fingerprint(
        "mlx",
        &[
            "src/kernels/mlx/native/guard.cpp",
            "src/kernels/mlx/native/device_caps.mm",
        ],
        &["vendor/mlx-sys/src/mlx-c"],
        &[
            "CARGO_FEATURE_NATIVE_FAULT_QUALIFICATION",
            "INFERENCE_NATIVE_COVERAGE",
        ],
    );
    if let Some(ref fp) = fp
        && try_reuse_native_archives("fifi_mlx_guard", &["inference_mlx_guard"], fp, "c++")
    {
        if std::env::var("INFERENCE_NATIVE_COVERAGE").as_deref() == Ok("1") {
            println!("cargo:rustc-link-arg=-fprofile-instr-generate");
        }
        write_native_mode("fifi_mlx_guard", "skipped");
    } else {
        clear_native_manifest("fifi_mlx_guard");
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++17")
            .compiler("/usr/bin/clang++")
            .include("vendor/mlx-sys/src/mlx-c")
            .file("src/kernels/mlx/native/guard.cpp")
            .file("src/kernels/mlx/native/device_caps.mm")
            .warnings_into_errors(true);
        if std::env::var_os("CARGO_FEATURE_NATIVE_FAULT_QUALIFICATION").is_some() {
            build.define("INFERENCE_NATIVE_FAULT_QUALIFICATION", None);
        }
        if std::env::var("INFERENCE_NATIVE_COVERAGE").as_deref() == Ok("1") {
            build
                .flag("-fprofile-instr-generate")
                .flag("-fcoverage-mapping");
            println!("cargo:rustc-link-arg=-fprofile-instr-generate");
        }
        build.compile("inference_mlx_guard");
        if let Some(ref fp) = fp {
            record_native_archives("fifi_mlx_guard", &["inference_mlx_guard"], fp);
        }
        write_native_mode("fifi_mlx_guard", "compiled");
    }
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=objc");
}

/// CUDA sources of the adapter, one path per line. The order is the member order of the archive, so
/// a new entry goes at the end. A new resident kernel adds its `native/resident/<n>.cu` here
/// (recipe: the doc of `kernels::cuda::resident`).
const CUDA_SOURCES: &[&str] = &[
    "src/kernels/cuda/native/smoke.cu",
    "src/kernels/cuda/native/projector.cu",
    "src/kernels/cuda/native/stream.cu",
    "vendor/xavier-qwen/src/kernels.cu",
    "vendor/xavier-qwen/src/ops.cu",
    "vendor/xavier-qwen/src/repack.cu",
    "src/kernels/cuda/native/device_info.cu",
    "src/kernels/cuda/native/resident/matmul_expert.cu",
    "src/kernels/cuda/native/resident/attn_decode.cu",
    "src/kernels/cuda/native/resident/step_params.cu",
    "src/kernels/cuda/native/resident/router.cu",
    "src/kernels/cuda/native/resident/attn_prep.cu",
    "src/kernels/cuda/native/resident/matmul_q5_0.cu",
    "src/kernels/cuda/native/resident/graph.cu",
    "src/kernels/cuda/native/resident/gdn_delta.cu",
    "src/kernels/cuda/native/resident/gdn_conv.cu",
    "src/kernels/cuda/native/resident/multi_row.cu",
    "src/kernels/cuda/native/resident/embed.cu",
    "src/kernels/cuda/native/resident/moe_combine.cu",
    "src/kernels/cuda/native/resident/moe_heat_tally.cu",
    "src/kernels/cuda/native/resident/swiglu_pack.cu",
    "src/kernels/cuda/native/resident/add_norm_pack.cu",
    "src/kernels/cuda/native/resident/quantize_q8_1.cu",
    "src/kernels/cuda/native/resident/add_rmsnorm_q8.cu",
    "src/kernels/cuda/native/resident/swiglu_q8.cu",
    "src/kernels/cuda/native/resident/kv8_append.cu",
    "src/kernels/cuda/native/resident/hadamard_kv.cu",
    "src/kernels/cuda/native/resident/kv_packed_attn.cu",
    "src/kernels/cuda/native/resident/kv_f16_append.cu",
    "src/kernels/cuda/native/resident/attn_decode_q8.cu",
    "src/kernels/cuda/native/prefill/attn_prep_chunk.cu",
    "src/kernels/cuda/native/prefill/attn_prefill.cu",
    "src/kernels/cuda/native/prefill/gdn_scan_seq.cu",
    "src/kernels/cuda/native/resident/tiered_classify.cu",
    "src/kernels/cuda/native/resident/attn_decode_gemma.cu",
    "src/kernels/cuda/native/resident/attn_decode_loop.cu",
    "src/kernels/cuda/native/resident/mhc_route.cu",
    "src/kernels/cuda/native/resident/gelu_ffn.cu",
    "src/kernels/cuda/native/resident/mailbox.cu",
    "src/kernels/cuda/native/resident/rope_gemma.cu",
    "src/kernels/cuda/native/resident/expert_activation.cu",
    "src/kernels/cuda/native/resident/row_scale.cu",
    "src/kernels/cuda/native/resident/softcap.cu",
    "src/kernels/cuda/native/resident/row_add.cu",
    "src/kernels/cuda/native/resident/sample.cu",
    "src/kernels/cuda/native/resident/tiered_wait_add.cu",
    "src/kernels/cuda/native/resident/paged_position.cu",
    "src/kernels/cuda/native/resident/matvec_q5k.cu",
    "src/kernels/cuda/native/resident/matvec_q40.cu",
    "src/kernels/cuda/native/resident/matvec_q80.cu",
    "src/kernels/cuda/native/resident/matvec_q4k.cu",
    "src/kernels/cuda/native/resident/matvec_q50.cu",
    "src/kernels/cuda/native/resident/matvec_q6k.cu",
    "src/kernels/cuda/native/resident/matvec_q3k.cu",
    "src/kernels/cuda/native/resident/matvec_gguf.cu",
    "src/kernels/cuda/native/prefill/gemm_dq.cu",
    "src/kernels/cuda/native/resident/top_logits.cu",
    "src/kernels/cuda/native/prefill/kv8_dequant.cu",
    "src/kernels/cuda/native/resident/shortlist.cu",
    "src/kernels/cuda/native/resident/attn_decode_q8_paged.cu",
    "src/kernels/cuda/native/nemotron_gemv.cu",
    "src/kernels/cuda/native/nvfp4_gemv.cu",
    "src/kernels/cuda/native/nvfp4_gemv_batch.cu",
    "src/kernels/cuda/native/f8_gemv.cu",
    "src/kernels/cuda/native/bf16_gemv.cu",
    "src/kernels/cuda/native/mamba_step.cu",
    "src/kernels/cuda/native/nvfp4_grouped_gemm.cu",
    "src/kernels/cuda/native/prefill/row_ops.cu",
    "src/kernels/cuda/native/prefill/flint_qk.cu",
    "src/kernels/cuda/native/prefill/swiglu_rows.cu",
    "src/kernels/cuda/native/peer_probe.cu",
    "src/kernels/cuda/native/peer_ring.cu",
    "src/kernels/cuda/native/resident/hyper.cu",
    "src/kernels/cuda/native/resident/l2_policy.cu",
    "src/kernels/cuda/native/resident/qsa_attn.cu",
    "src/kernels/cuda/native/resident/qsa_index.cu",
    "src/kernels/cuda/native/resident/qsa_select.cu",
    "src/kernels/cuda/native/resident/pack_rows.cu",
    "src/kernels/cuda/native/resident/dense_gemv.cu",
    "src/kernels/cuda/native/resident/block_ops.cu",
    "src/kernels/cuda/native/resident/ple_block.cu",
    "src/kernels/cuda/native/resident/matvec_dq.cu",
    "src/kernels/cuda/native/resident/relative_attention.cu",
    "src/kernels/cuda/native/resident/inkling_controller.cu",
    "src/kernels/cuda/native/resident/relative_prep.cu",
    "src/kernels/cuda/native/resident/effective_taps.cu",
    "src/kernels/cuda/native/resident/draft_attention_bf16.cu",
    "src/kernels/cuda/native/resident/correct_draft_logits_bf16.cu",
    "src/kernels/cuda/native/resident/depth_attention.cu",
    "src/kernels/cuda/native/resident/word_rows.cu",
    "src/kernels/cuda/native/resident/short_conv.cu",
    "src/kernels/cuda/native/resident/head_tile.cu",
    "src/kernels/cuda/native/resident/q6_f32.cu",
    "src/kernels/cuda/native/resident/matvec_expert_q.cu",
    "src/kernels/cuda/native/prefill/gemm_q.cu",
    "src/kernels/cuda/native/prefill/gemm_q_mmid.cu",
    "src/kernels/cuda/native/resident/cert_head_screen.cu",
    "src/kernels/cuda/native/resident/logit_mask.cu",
    "src/kernels/cuda/native/resident/dflash2_ops.cu",
    "src/kernels/cuda/native/resident/kv8_block_table.cu",
    "src/kernels/cuda/native/vmm.cu",
    "src/kernels/cuda/native/resident/sparse_block_sketch.cu",
    "src/kernels/cuda/native/resident/derived_k2v1_attn.cu",
    "src/kernels/cuda/native/prefill/attn_full_rows.cu",
];

/// Sparse decode kernels compiled with `-use_fast_math --extended-lambda` and warnings as errors.
/// `swiglu_rows`, `router_tiled` and `moe_combine_rows` stay in `CUDA_SOURCES` without fast math.
const SPARSE_FAST_MATH_SOURCES: &[&str] = &[
    "src/kernels/cuda/native/resident/sparse_sketch.cu",
    "src/kernels/cuda/native/resident/sparse_score.cu",
    "src/kernels/cuda/native/resident/sparse_topk.cu",
    "src/kernels/cuda/native/resident/sparse_decode.cu",
];
/// Headers whose change reruns the build, one path per line, alphabetical. A resident kernel
/// adds its `native/resident/<n>.h` here.
const CUDA_HEADERS: &[&str] = &[
    "src/kernels/cuda/native/abi.h",
    "src/kernels/cuda/native/abi_device.h",
    "src/kernels/cuda/native/abi_peer.h",
    "src/kernels/cuda/native/abi_ring.h",
    "src/kernels/cuda/native/abi_resident.h",
    "src/kernels/cuda/native/bf16_gemv.h",
    "src/kernels/cuda/native/device.h",
    "src/kernels/cuda/native/f8_gemv.h",
    "src/kernels/cuda/native/mamba_step.h",
    "src/kernels/cuda/native/mma_f16.cuh",
    "src/kernels/cuda/native/nvfp4_gemv_batch.h",
    "src/kernels/cuda/native/nvfp4_grouped_gemm.h",
    "src/kernels/cuda/native/peer_ring_policy.h",
    "src/kernels/cuda/native/prefill/attn_full_rows.h",
    "src/kernels/cuda/native/prefill/attn_prep_chunk.h",
    "src/kernels/cuda/native/prefill/attn_prefill.h",
    "src/kernels/cuda/native/prefill/attn_prefill_d128.cuh",
    "src/kernels/cuda/native/prefill/attn_prefill_d512.cuh",
    "src/kernels/cuda/native/prefill/attn_prefill_plan.h",
    "src/kernels/cuda/native/prefill/attn_prefill_q8_d256.cuh",
    "src/kernels/cuda/native/prefill/gdn_scan_seq.h",
    "src/kernels/cuda/native/prefill/gemm_dq.h",
    "src/kernels/cuda/native/prefill/gemm_dq_decoders.cuh",
    "src/kernels/cuda/native/prefill/gemm_q.h",
    "src/kernels/cuda/native/prefill/gemm_fp_tc.cuh",
    "src/kernels/cuda/native/prefill/gemm_q4k.cuh",
    "src/kernels/cuda/native/prefill/gemm_q_common.cuh",
    "src/kernels/cuda/native/prefill/gemm_q_codebook.cuh",
    "src/kernels/cuda/native/prefill/gemm_q_types.cuh",
    "src/kernels/cuda/native/prefill/kv8_dequant.h",
    "src/kernels/cuda/native/prefill/row_ops.h",
    "src/kernels/cuda/native/expert_math.cuh",
    "src/kernels/cuda/native/l2_policy.cuh",
    "src/kernels/cuda/native/prefill/status.h",
    "src/kernels/cuda/native/prefill/swiglu_rows.h",
    "src/kernels/cuda/native/resident/add_norm_pack.h",
    "src/kernels/cuda/native/resident/add_rmsnorm_q8.h",
    "src/kernels/cuda/native/resident/attn_decode.h",
    "src/kernels/cuda/native/resident/attn_decode_q8.h",
    "src/kernels/cuda/native/resident/attn_prep.h",
    "src/kernels/cuda/native/resident/attn_split_reduce.cuh",
    "src/kernels/cuda/native/resident/env_switch.cuh",
    "src/kernels/cuda/native/resident/kv_decode_primitives.cuh",
    "src/kernels/cuda/native/resident/hadamard_fwht.cuh",
    "src/kernels/cuda/native/resident/block_ops.h",
    "src/kernels/cuda/native/resident/block_gemm.cuh",
    "src/kernels/cuda/native/resident/mla_attn_chunk.cuh",
    "src/kernels/cuda/native/resident/mla_unabsorbed.cuh",
    "src/kernels/cuda/native/resident/cert_head_screen.h",
    "src/kernels/cuda/native/resident/correct_draft_logits_bf16.h",
    "src/kernels/cuda/native/resident/derived_k2v1_attn.h",
    "src/kernels/cuda/native/resident/dflash2_ops.h",
    "src/kernels/cuda/native/resident/draft_attention_bf16.h",
    "src/kernels/cuda/native/resident/embed.h",
    "src/kernels/cuda/native/resident/gdn_conv.h",
    "src/kernels/cuda/native/resident/multi_row.h",
    "src/kernels/cuda/native/resident/gdn_delta.h",
    "src/kernels/cuda/native/resident/gdn_delta_ieee.cuh",
    "src/kernels/cuda/native/resident/gdn_delta_partition.cuh",
    "src/kernels/cuda/native/resident/gdn_mutants.h",
    "src/kernels/cuda/native/resident/gguf_decode.cuh",
    "src/kernels/cuda/native/resident/k4_scales.cuh",
    "src/kernels/cuda/native/resident/matvec_common.cuh",
    "src/kernels/cuda/native/resident/graph.h",
    "src/kernels/cuda/native/resident/head_tile.h",
    "src/kernels/cuda/native/resident/kv8_append.h",
    "src/kernels/cuda/native/resident/hadamard_kv.h",
    "src/kernels/cuda/native/resident/kv_packed_attn.h",
    "src/kernels/cuda/native/resident/kv8_block_table.h",
    "src/kernels/cuda/native/resident/kv_f16_append.h",
    "src/kernels/cuda/native/resident/logit_mask.h",
    "src/kernels/cuda/native/resident/mailbox.h",
    "src/kernels/cuda/native/resident/matmul_expert.h",
    "src/kernels/cuda/native/resident/matmul_q5_0.h",
    "src/kernels/cuda/native/resident/matvec_dq.h",
    "src/kernels/cuda/native/resident/matvec_expert_q.h",
    "src/kernels/cuda/native/resident/matvec_gguf.h",
    "src/kernels/cuda/native/resident/matvec_q3k.h",
    "src/kernels/cuda/native/resident/matvec_q5k.h",
    "src/kernels/cuda/native/resident/matvec_q40.h",
    "src/kernels/cuda/native/resident/matvec_q80.h",
    "src/kernels/cuda/native/resident/matvec_q4k.h",
    "src/kernels/cuda/native/resident/matvec_q50.h",
    "src/kernels/cuda/native/resident/matvec_q6k.h",
    "src/kernels/cuda/native/resident/moe_combine.h",
    "src/kernels/cuda/native/resident/moe_heat_tally.h",
    "src/kernels/cuda/native/resident/pack_rows.h",
    "src/kernels/cuda/native/resident/paged_position.h",
    "src/kernels/cuda/native/resident/ple_block.h",
    "src/kernels/cuda/native/resident/q6_f32.h",
    "src/kernels/cuda/native/resident/quantize_q8_1.h",
    "src/kernels/cuda/native/resident/row_add.h",
    "src/kernels/cuda/native/resident/sample.h",
    "src/kernels/cuda/native/resident/router.h",
    "src/kernels/cuda/native/resident/shortlist.h",
    "src/kernels/cuda/native/resident/softcap.h",
    "src/kernels/cuda/native/resident/sparse_block_sketch.h",
    "src/kernels/cuda/native/resident/sparse_score.h",
    "src/kernels/cuda/native/resident/sparse_sketch.h",
    "src/kernels/cuda/native/resident/sparse_topk.h",
    "src/kernels/cuda/native/resident/sparse_decode.h",
    "src/kernels/cuda/native/resident/step_params.h",
    "src/kernels/cuda/native/resident/swiglu_pack.h",
    "src/kernels/cuda/native/resident/swiglu_q8.h",
    "src/kernels/cuda/native/resident/tiered_classify.h",
    "src/kernels/cuda/native/resident/tiered_wait_add.h",
    "src/kernels/cuda/native/resident/top_logits.h",
    "vendor/xavier-qwen/src/frag_layout.cuh",
    "vendor/xavier-qwen/src/gemm.cuh",
    "vendor/xavier-qwen/src/kernels.h",
    "vendor/xavier-qwen/src/mma884.cuh",
    "vendor/xavier-qwen/src/ops.h",
    "vendor/xavier-qwen/src/repack.h",
    "src/kernels/cuda/native/resident/attn_decode_gemma.h",
    "src/kernels/cuda/native/resident/attn_decode_loop.h",
    "src/kernels/cuda/native/resident/mhc_route.h",
    "src/kernels/cuda/native/resident/gelu_ffn.h",
    "src/kernels/cuda/native/resident/rope_gemma.h",
    "src/kernels/cuda/native/resident/expert_activation.h",
    "src/kernels/cuda/native/resident/row_scale.h",
    "src/kernels/cuda/native/nemotron_gemv.h",
    "src/kernels/cuda/native/nvfp4_gemv.h",
    "src/kernels/cuda/native/prefill/flint_qk.h",
    "src/kernels/cuda/native/resident/dense_gemv.h",
    "src/kernels/cuda/native/resident/inkling_q8_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_exact_visit_tile.cuh",
    "src/kernels/cuda/native/resident/inkling_split_visit_tile.cuh",
    "src/kernels/cuda/native/resident/inkling_iq2_visit_tile.cuh",
    "src/kernels/cuda/native/resident/inkling_controller_pair.cuh",
    "src/kernels/cuda/native/resident/lane_sum.cuh",
    "src/kernels/cuda/native/resident/log_query_scale.cuh",
    "src/kernels/cuda/native/resident/dense_gemv_panel_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_splitn_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_grid_split.cuh",
    "src/kernels/cuda/native/resident/inkling_warp_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_quartet.cuh",
    "src/kernels/cuda/native/resident/inkling_panel_mma.cuh",
    "src/kernels/cuda/native/resident/inkling_qkv_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_q8_residual_imma.cuh",
    "src/kernels/cuda/native/resident/inkling_expert_octet.cuh",
    "src/kernels/cuda/native/resident/inkling_interleave_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_expert_group.cuh",
    "src/kernels/cuda/native/resident/inkling_token_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_simt_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_group64.cuh",
    "src/kernels/cuda/native/resident/inkling_occupancy_tile.cuh",
    "src/kernels/cuda/native/resident/inkling_shared_codes.cuh",
    "src/kernels/cuda/native/resident/inkling_prefetch.cuh",
    "src/kernels/cuda/native/resident/inkling_prefetch_select.cuh",
    "src/kernels/cuda/native/resident/inkling_prefetch_large.cuh",
    "src/kernels/cuda/native/resident/inkling_prefetch_staged.cuh",
    "src/kernels/cuda/native/resident/inkling_f32_visit.cuh",
    "src/kernels/cuda/native/resident/inkling_q6_imma.cuh",
    "src/kernels/cuda/native/resident/inkling_panel_wide.cuh",
    "src/kernels/cuda/native/resident/inkling_weight_panel.cuh",
    "src/kernels/cuda/native/resident/gguf_gemv.cuh",
    "src/kernels/cuda/native/resident/short_conv.h",
    "src/kernels/cuda/native/resident/inkling_decode_experts.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_control_pair.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_attention_group.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_exact_dense.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_iq3.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_q8_word.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_kwindow.cuh",
    "src/kernels/cuda/native/resident/inkling_decode_weights.cuh",
    "src/kernels/cuda/native/resident/inkling_vocab_iq4.cuh",
    "src/kernels/cuda/native/resident/inkling_gate_dot.cuh",
    "src/kernels/cuda/native/resident/inkling_gate_cached.cuh",
    "src/kernels/cuda/native/resident/inkling_q2_down.cuh",
    "src/kernels/cuda/native/resident/depth_attention.h",
    "src/kernels/cuda/native/resident/word_rows.h",
    "src/kernels/cuda/native/resident/hyper.h",
    "src/kernels/cuda/native/resident/l2_policy.h",
    "src/kernels/cuda/native/resident/q8_1_store.cuh",
    "src/kernels/cuda/native/resident/qsa_attn.h",
    "src/kernels/cuda/native/resident/qsa_index.h",
    "src/kernels/cuda/native/resident/relative_attention.h",
    "src/kernels/cuda/native/resident/relative_attention_tile.h",
    "src/kernels/cuda/native/resident/qsa_select.h",
    "src/kernels/cuda/native/quant_blocks.h",
    "src/kernels/cuda/native/iq4_nl_values.cuh",
    "src/kernels/cuda/native/resident/iq_tables.cuh",
    "src/kernels/cuda/native/vmm.h",
];

/// Compiles the CUDA adapter for the `native-cuda` feature on Linux.
///
/// Other targets return early, so the feature leaves macOS builds unchanged.
/// `nvcc` and `cudart` come from one toolkit root, so a 12.x compiler can never
/// link an older runtime. `cc` runs the `nvcc` named by `NVCC` (or a
/// target-prefixed form), else the one on `PATH`. The build stops for a
/// compiler that is not the selected toolkit's compiler.
fn build_cuda() {
    if std::env::var_os("CARGO_FEATURE_NATIVE_CUDA").is_none() {
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    for name in [
        "CUDA_PATH",
        "CXX",
        "FIFI_CUDA_DEVICE_DEBUG",
        "FIFI_CUDA_LINEINFO",
        "FIFI_CUDA_RDC",
        "INFERENCE_CUDA_ARCHS",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    for name in nvcc_env_names() {
        println!("cargo:rerun-if-env-changed={name}");
    }
    for path in CUDA_SOURCES
        .iter()
        .chain(SPARSE_FAST_MATH_SOURCES.iter())
        .chain(CUDA_HEADERS.iter())
    {
        println!("cargo:rerun-if-changed={path}");
    }
    let archs = cuda_archs();
    let toolkit = CudaToolkit::locate();
    let (cuda_major, cuda_minor) = toolkit.check_nvcc_compatibility(&archs);
    println!("cargo:rustc-env=FIFI_BUILD_CUDA_RELEASE={cuda_major}.{cuda_minor}");
    toolkit.check_cc_runs_this_nvcc();
    let mut build = cc::Build::new();
    build
        .cuda(true)
        // cc would otherwise emit its own cudart link line. link_static_cudart emits it instead.
        .cudart("none")
        // The in-house quantized GEMM kernels require C++17 (`if constexpr`).
        .flag("-std=c++17")
        .include("src/kernels/cuda/native")
        .include("vendor/xavier-qwen/src")
        .warnings_into_errors(true);
    device_code_profile(&mut build);
    // The fault entry points exist only in builds that qualify fault handling.
    if std::env::var_os("CARGO_FEATURE_CUDA_FAULT_QUALIFICATION").is_some() {
        build.define("INFERENCE_CUDA_FAULT_QUALIFICATION", None);
    }
    // Sanitizer and profiler source attribution (compute-sanitizer, nsight) needs
    // -lineinfo; default off so standard builds keep their usual artifacts.
    // Strict switch words, like the poison alloc: FIFI_CUDA_LINEINFO=0 must stay off.
    if matches!(
        std::env::var("FIFI_CUDA_LINEINFO").as_deref(),
        Ok("1" | "true" | "on")
    ) {
        build.flag("-lineinfo");
    }
    // The q8 reference instantiation exists only in fixture builds.
    if std::env::var_os("CARGO_FEATURE_CUDA_Q8_REFERENCE").is_some() {
        build.define("INFERENCE_CUDA_Q8_REFERENCE", None);
    }
    // The register-V arm qualification machinery (receipt, forced arms, dispatch tag,
    // test FFIs) compiles when this feature is on. The feature is in neither the default
    // nor the release feature set and exists for test targets; a non-test build that
    // turns it on DOES contain the arm and its receipt.
    if std::env::var_os("CARGO_FEATURE_CUDA_ARMS_QUALIFICATION").is_some() {
        build.define("INFERENCE_CUDA_ARMS_QUALIFICATION", None);
    }
    // The deliberately wrong variants of the conv prefill and narrow-block scan kernels of the GDN mutation
    // tests (resident/gdn_mutants.h). Without the feature no kernel contains a mutant branch.
    if std::env::var_os("CARGO_FEATURE_CUDA_GDN_MUTANTS").is_some() {
        build.define("INFERENCE_CUDA_GDN_MUTANTS", None);
    }
    let cuda_archives = ["inference_cuda_sparse_fast_math", "inference_cuda_native"];
    let cuda_fp = cuda_native_fingerprint(&toolkit, &archs);
    if let Some(ref fp) = cuda_fp
        && try_reuse_native_archives("fifi_cuda_native", &cuda_archives, fp, "stdc++")
    {
        write_native_mode("fifi_cuda_native", "skipped");
        toolkit.link_static_cudart();
        return;
    }
    // Invalidate any stale manifest BEFORE invoking cc::Build so an interrupted
    // compile can never leave an old manifest paired with partially written archives.
    clear_native_manifest("fifi_cuda_native");
    gencode(&mut build, &archs);
    // Static archives resolve left to right, and each compile() emits its archive's link line, so
    // the call order is the link order: the sparse fast-math archive, the main native archive,
    // then the runtime; the Xavier lib-test link failed with undefined cudart symbols when the
    // runtime came first.
    build_sparse_fast_math(&archs);
    compile_cuda_archive(&mut build, CUDA_SOURCES, "inference_cuda_native");
    if let Some(ref fp) = cuda_fp {
        record_native_archives("fifi_cuda_native", &cuda_archives, fp);
    }
    write_native_mode("fifi_cuda_native", "compiled");
    toolkit.link_static_cudart();
}

/// Compiles the Vulkan compute shaders to bytecode modules in `OUT_DIR`.
///
/// The tree is gated on the `native-vulkan` feature alone. The compiler is the one named by
/// `FIFI_GLSLANG_VALIDATOR`, else `glslangValidator` on `PATH`. The build stops without either.
/// Every `.comp` file under `src/kernels/vulkan/shaders` becomes
/// `$OUT_DIR/vulkan-spirv/<name>.spv`, and the crate reads it through Cargo's own `OUT_DIR`.
// TODO(vulkan-shader-build-compiler): the build stops without glslangValidator, and a packaged
// shader set would remove the tool dependency.
fn build_vulkan() {
    std::env::var_os("CARGO_FEATURE_NATIVE_VULKAN")
        .is_some()
        .then(build_vulkan_shaders);
}

fn build_vulkan_shaders() {
    println!("cargo:rerun-if-env-changed=FIFI_GLSLANG_VALIDATOR");
    println!("cargo:rerun-if-env-changed=PATH");
    let shader_dir = std::path::Path::new("src/kernels/vulkan/shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    let tool =
        std::env::var("FIFI_GLSLANG_VALIDATOR").unwrap_or_else(|_| "glslangValidator".to_owned());
    let out_dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"))
        .join("vulkan-spirv");
    std::fs::create_dir_all(&out_dir).expect("create the shader module directory");
    let mut shaders: Vec<std::path::PathBuf> = std::fs::read_dir(shader_dir)
        .expect("read the shader directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "comp")
        })
        .collect();
    shaders.sort();
    for shader in shaders {
        println!("cargo:rerun-if-changed={}", shader.display());
        let name = shader
            .file_stem()
            .expect("shader name")
            .to_string_lossy()
            .into_owned();
        let output = out_dir.join(format!("{name}.spv"));
        let status = std::process::Command::new(&tool)
            .args(["-V", "--target-env", "vulkan1.3", "-o"])
            .arg(&output)
            .arg(&shader)
            .status()
            .unwrap_or_else(|error| {
                panic!("{tool} is required for the native-vulkan feature: {error}")
            });
        assert!(status.success(), "{tool} failed on {}", shader.display());
    }
}

/// Whether to force legacy relocatable device code (`--device-c` + `--device-link`).
///
/// Default off: every CUDA translation unit in this crate is self-contained, with zero
/// cross-TU `__device__` calls or symbols. Whole-program `nvcc -c` therefore lets `ptxas`
/// inline and optimize across the full TU without RDC register caps or spills. It also skips
/// the archive-wide `--device-link` pass. Set `FIFI_CUDA_RDC=1` (or `true`/`on`) to roll back
/// to `cc`'s default multi-file `--device-c` + `--device-link` path.
fn cuda_rdc_enabled() -> bool {
    matches!(
        std::env::var("FIFI_CUDA_RDC").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Compiles `sources` into static archive `lib<lib_name>.a`.
///
/// An unset or off `FIFI_CUDA_RDC` selects whole-program mode for each `.cu` translation unit. In
/// this mode the function compiles each unit with `nvcc -c`, without `cc`'s automatic `--device-c`
/// for multi-file builds. Each compile uses the exact compiler, flags, defines, includes, and
/// environment resolved by `cc::Build`, and Cargo's `NUM_JOBS` bounds the number of concurrent
/// compiles. Then the function archives the resulting objects in exact `sources` order through
/// `cc::Build`, without invoking `--device-link`.
fn compile_cuda_archive(build: &mut cc::Build, sources: &[&str], lib_name: &str) {
    if cuda_rdc_enabled() {
        build.files(sources);
        build.compile(lib_name);
        return;
    }
    let tool = build.get_compiler();
    let out_dir = out_dir_path().expect("cargo sets OUT_DIR");
    let wp_dir = out_dir.join("cuda_wp").join(lib_name);
    std::fs::create_dir_all(&wp_dir)
        .unwrap_or_else(|error| panic!("native-cuda: cannot create {}: {error}", wp_dir.display()));

    let objs: Vec<std::path::PathBuf> = sources
        .iter()
        .map(|src| {
            let mut h = Sha256::new();
            h.update(src.as_bytes());
            let digest = h.finish_hex();
            let stem = std::path::Path::new(src)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unit");
            wp_dir.join(format!("{}-{stem}.o", &digest[..16]))
        })
        .collect();

    let expected_objs: std::collections::BTreeSet<std::ffi::OsString> = objs
        .iter()
        .filter_map(|p| p.file_name().map(std::ffi::OsStr::to_os_string))
        .collect();
    if let Ok(entries) = std::fs::read_dir(&wp_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("o")
                && !expected_objs.contains(&entry.file_name())
            {
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, sources.len().max(1));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let warn_lock: std::sync::Mutex<()> = std::sync::Mutex::new(());

    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                loop {
                    if failed.load(std::sync::atomic::Ordering::Acquire) {
                        return;
                    }
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= sources.len() {
                        return;
                    }
                    let src = sources[idx];
                    let obj = &objs[idx];
                    let mut cmd = tool.to_command();
                    cmd.arg("-c").arg("-o").arg(obj).arg(src);
                    match cmd.output() {
                        Ok(out) if out.status.success() => {
                            if !out.stderr.is_empty() {
                                let _guard = warn_lock.lock().unwrap_or_else(|e| e.into_inner());
                                for line in String::from_utf8_lossy(&out.stderr).lines() {
                                    if !line.is_empty() {
                                        println!("cargo:warning={line}");
                                    }
                                }
                            }
                        }
                        Ok(out) => {
                            failed.store(true, std::sync::atomic::Ordering::Release);
                            let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(format!(
                                    "native-cuda: whole-program compile failed for `{src}` ({}):\nstdout:\n{}\nstderr:\n{}",
                                    out.status,
                                    String::from_utf8_lossy(&out.stdout),
                                    String::from_utf8_lossy(&out.stderr),
                                ));
                            }
                            return;
                        }
                        Err(error) => {
                            failed.store(true, std::sync::atomic::Ordering::Release);
                            let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(format!(
                                    "native-cuda: cannot spawn nvcc for `{src}`: {error}"
                                ));
                            }
                            return;
                        }
                    }
                }
            });
        }
    });

    if let Some(msg) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        panic!("{msg}");
    }

    let mut archive = cc::Build::new();
    archive.cuda(true).cudart("none").objects(&objs);
    archive.compile(lib_name);
}

/// Device code is compiled the same way in every cargo profile. `cc` adds nvcc's `-G` to a debug
/// profile, which turns the device optimizer off. The kernels then run without the fused
/// multiply-adds the optimizer forms. Two kernels that agree bit for bit in a release build
/// therefore differ in the last place in a test build. `FIFI_CUDA_DEVICE_DEBUG=1` keeps `-G` for
/// a debugger session. The numerics of such a build are not those of a served build.
fn device_code_profile(build: &mut cc::Build) {
    let debugger = matches!(
        std::env::var("FIFI_CUDA_DEVICE_DEBUG").as_deref(),
        Ok("1" | "true" | "on")
    );
    build.debug(debugger);
}

/// One `-gencode` per listed arch, plus PTX for the newest one, which lets a newer GPU JIT the
/// kernels instead of failing with cudaErrorNoKernelImageForDevice.
fn gencode(build: &mut cc::Build, archs: &[String]) {
    for arch in archs {
        build
            .flag("-gencode")
            .flag(format!("arch=compute_{arch},code=sm_{arch}"));
    }
    if let Some(newest) = archs
        .iter()
        .max_by_key(|arch| arch.parse::<u32>().unwrap_or(0))
    {
        build
            .flag("-gencode")
            .flag(format!("arch=compute_{newest},code=compute_{newest}"));
    }
}

/// Builds the sparse decode fast-math archive (`-use_fast_math --extended-lambda`), warnings as
/// errors.
fn build_sparse_fast_math(archs: &[String]) {
    let mut sparse = cc::Build::new();
    sparse
        .cuda(true)
        .cudart("none")
        .flag("-std=c++17")
        .include("src/kernels/cuda/native")
        .flag("-use_fast_math")
        .flag("--extended-lambda")
        .warnings_into_errors(true);
    device_code_profile(&mut sparse);
    gencode(&mut sparse, archs);
    compile_cuda_archive(
        &mut sparse,
        SPARSE_FAST_MATH_SOURCES,
        "inference_cuda_sparse_fast_math",
    );
}

/// One CUDA toolkit: the `nvcc` that compiles and the root whose runtime links.
struct CudaToolkit {
    root: std::path::PathBuf,
    nvcc: std::path::PathBuf,
}

impl CudaToolkit {
    /// `CUDA_PATH` names the root, or `/usr/local/cuda` for an unset variable.
    /// `NVCC` overrides the compiler. Without `CUDA_PATH`, its `bin/..` is the
    /// root.
    fn locate() -> Self {
        let cuda_path = std::env::var_os("CUDA_PATH").map(std::path::PathBuf::from);
        let nvcc = nvcc_override();
        let root = match (&cuda_path, &nvcc) {
            (Some(root), _) => root.clone(),
            (None, Some(nvcc)) => nvcc
                .parent()
                .and_then(std::path::Path::parent)
                .unwrap_or_else(|| {
                    panic!("NVCC {} has no bin/.. root; set CUDA_PATH", nvcc.display())
                })
                .to_path_buf(),
            (None, None) => std::path::PathBuf::from("/usr/local/cuda"),
        };
        let nvcc = nvcc.unwrap_or_else(|| root.join("bin").join("nvcc"));
        Self { root, nvcc }
    }

    /// Only `cc` running this toolkit's `nvcc` keeps the build running.
    ///
    /// With no `NVCC` override `cc` runs the `nvcc` on `PATH`, which on the
    /// Xavier is CUDA 11.4 while the 12.2 runtime would link.
    fn check_cc_runs_this_nvcc(&self) {
        if nvcc_override().is_some() {
            return;
        }
        let on_path = path_nvcc().unwrap_or_else(|| {
            panic!(
                "native-cuda: no nvcc on PATH; set NVCC to {}",
                self.nvcc.display()
            )
        });
        if canonical(&on_path) != canonical(&self.nvcc) {
            panic!(
                "native-cuda: cc would run {} from PATH, not {}; set NVCC to {}",
                on_path.display(),
                self.nvcc.display(),
                self.nvcc.display()
            );
        }
    }

    /// Validates that `nvcc` satisfies the minimum CUDA toolkit requirement (`>= 12.1`) and
    /// supports every requested target architecture in `archs`.
    ///
    /// Active modern targets (`sm_75`, `sm_86`, `sm_89`, and newer) build on both CUDA 12.1+
    /// (rollback) and CUDA 13.x+. Legacy pre-Turing targets (`< sm_75`, such as Jetson Xavier
    /// `sm_72`) remain gated to CUDA 12.x because CUDA 13 dropped pre-Turing code generation.
    fn check_nvcc_compatibility(&self, archs: &[String]) -> (u32, u32) {
        let nvcc = self.nvcc.display();
        let output = std::process::Command::new(&self.nvcc)
            .arg("--version")
            .output()
            .unwrap_or_else(|error| {
                panic!("native-cuda: cannot run `{nvcc} --version`: {error}; set CUDA_PATH or NVCC")
            });
        assert!(
            output.status.success(),
            "native-cuda: `{nvcc} --version` failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        let release = text.lines().find_map(|line| line.split("release ").nth(1));
        let (major, minor) = parse_nvcc_release(&text).unwrap_or_else(|| {
            panic!(
                "native-cuda: cannot parse CUDA release from `{nvcc} --version` output ({})",
                release.unwrap_or("unknown")
            )
        });
        let supported = self.query_supported_gpu_archs();
        if let Err(msg) = validate_cuda_toolkit_for_archs(
            major,
            minor,
            archs,
            supported.as_deref(),
            &nvcc.to_string(),
        ) {
            panic!("{msg}");
        }
        (major, minor)
    }

    /// Queries `nvcc --list-gpu-arch` for the exact `compute_XX` architectures this toolkit emits.
    fn query_supported_gpu_archs(&self) -> Option<Vec<String>> {
        let output = std::process::Command::new(&self.nvcc)
            .arg("--list-gpu-arch")
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let archs: Vec<String> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.trim().strip_prefix("compute_"))
            .filter(|sm| !sm.is_empty() && sm.bytes().all(|b| b.is_ascii_digit()))
            .map(str::to_owned)
            .collect();
        (!archs.is_empty()).then_some(archs)
    }

    /// Links the static CUDA runtime from this toolkit.
    ///
    /// Static linking keeps the runtime version equal to the compiler version
    /// and needs no loader path for `libcudart`. Only the driver library
    /// `libcuda` is loaded at run time. Jetson boards with a CUDA 12 compat
    /// package need its `compat` directory on `LD_LIBRARY_PATH`.
    fn link_static_cudart(&self) {
        let arch =
            std::env::var("CARGO_CFG_TARGET_ARCH").expect("cargo sets CARGO_CFG_TARGET_ARCH");
        let candidates = [
            self.root
                .join("targets")
                .join(format!("{arch}-linux"))
                .join("lib"),
            self.root.join("lib64"),
            self.root.join("lib"),
        ];
        let dir = candidates
            .iter()
            .find(|dir| dir.join("libcudart_static.a").exists())
            .unwrap_or_else(|| {
                panic!(
                    "native-cuda: no libcudart_static.a under {}; set CUDA_PATH",
                    self.root.display()
                )
            });
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=cudart_static");
        for system in ["dl", "rt", "pthread"] {
            println!("cargo:rustc-link-lib={system}");
        }
    }
}

/// Returns the SM numbers to compile for.
///
/// `INFERENCE_CUDA_ARCHS` is a comma-separated list such as `86` or `72,86`, an override. The
/// default follows the target: aarch64 builds for Jetson Xavier (sm_72). Other targets build for
/// every card the engine runs on: the RTX 20 (sm_75), RTX 30 (sm_86) and RTX 40 (sm_89) series.
/// These targets also include PTX for the newest, so a newer card compiles the kernels at load.
/// Each kernel chooses its path from the card it runs on, not from the build.
fn cuda_archs() -> Vec<String> {
    let requested = match std::env::var("INFERENCE_CUDA_ARCHS") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => {
            let arch =
                std::env::var("CARGO_CFG_TARGET_ARCH").expect("cargo sets CARGO_CFG_TARGET_ARCH");
            let sms: &[&str] = if arch == "aarch64" {
                &["72"]
            } else {
                &["75", "86", "89"]
            };
            return sms.iter().map(|sm| (*sm).to_owned()).collect();
        }
        Err(error) => panic!("INFERENCE_CUDA_ARCHS: {error}"),
    };
    let mut seen = std::collections::BTreeSet::new();
    requested
        .split(',')
        .map(|entry| {
            let arch = entry.trim();
            assert!(
                !arch.is_empty() && arch.bytes().all(|byte| byte.is_ascii_digit()),
                "INFERENCE_CUDA_ARCHS entry {arch:?} must be a decimal SM number such as 86"
            );
            // Kernel arguments above 4 KiB (the codebook lookup tables) exist on Volta (sm_70)
            // and newer with CUDA 12.1+.
            let sm = arch.parse::<u32>().expect("checked as digits above");
            assert!(
                sm >= 70,
                "INFERENCE_CUDA_ARCHS entry {arch} is below sm_70: the codebook matvec passes its \
                 lookup tables as kernel arguments of up to 16 KiB, which need Volta or newer"
            );
            assert!(
                seen.insert(arch.to_owned()),
                "INFERENCE_CUDA_ARCHS contains duplicate architecture sm_{arch}"
            );
            arch.to_owned()
        })
        .collect()
}

/// Parses `(major, minor)` from `nvcc --version` output.
fn parse_nvcc_release(text: &str) -> Option<(u32, u32)> {
    let release = text
        .lines()
        .find_map(|line| line.split("release ").nth(1))?;
    let mut parts = release.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_digits: String = parts
        .next()?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    let minor = minor_digits.parse::<u32>().ok()?;
    Some((major, minor))
}

/// Pure architecture-aware CUDA toolkit compatibility rule shared by `build.rs`.
fn validate_cuda_toolkit_for_archs(
    major: u32,
    minor: u32,
    archs: &[String],
    supported_archs: Option<&[String]>,
    nvcc_display: &str,
) -> Result<(), String> {
    if major < 12 || (major == 12 && minor < 1) {
        return Err(format!(
            "native-cuda requires CUDA 12.1 or newer (kernel arguments up to 32764 bytes carry \
             quantization lookup tables); `{nvcc_display}` reports release {major}.{minor}"
        ));
    }
    let legacy_pre_turing: Vec<&str> = archs
        .iter()
        .map(String::as_str)
        .filter(|sm| sm.parse::<u32>().is_ok_and(|n| n < 75))
        .collect();
    if major >= 13 && !legacy_pre_turing.is_empty() {
        return Err(format!(
            "native-cuda: `{nvcc_display}` reports CUDA {major}.{minor}, which dropped pre-Turing \
             architectures ({}); use CUDA 12.x for legacy sm_72/sm_70 builds, or set \
             INFERENCE_CUDA_ARCHS=86,89 (or 75,86,89) for modern CUDA 13+ targets",
            legacy_pre_turing
                .iter()
                .map(|sm| format!("sm_{sm}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(supported) = supported_archs {
        let unsupported: Vec<&str> = archs
            .iter()
            .map(String::as_str)
            .filter(|sm| !supported.iter().any(|s| s == *sm))
            .collect();
        if !unsupported.is_empty() {
            return Err(format!(
                "native-cuda: requested architecture(s) {} are not supported by `{nvcc_display}` \
                 (CUDA {major}.{minor}; supported: {})",
                unsupported
                    .iter()
                    .map(|sm| format!("sm_{sm}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                supported
                    .iter()
                    .map(|sm| format!("sm_{sm}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    Ok(())
}

/// The variables `cc` reads for `nvcc`, in its lookup order.
fn nvcc_env_names() -> [String; 4] {
    let target = std::env::var("TARGET").expect("cargo sets TARGET");
    let host = std::env::var("HOST").expect("cargo sets HOST");
    let kind = if target == host { "HOST" } else { "TARGET" };
    let target_u = target.replace(['-', '.'], "_");
    [
        format!("NVCC_{target}"),
        format!("NVCC_{target_u}"),
        format!("{kind}_NVCC"),
        "NVCC".to_string(),
    ]
}

/// The `nvcc` named by the first set variable `cc` would read.
fn nvcc_override() -> Option<std::path::PathBuf> {
    nvcc_env_names()
        .iter()
        .find_map(std::env::var_os)
        .map(std::path::PathBuf::from)
}

/// The first `nvcc` file on `PATH`, as process spawning would find it.
fn path_nvcc() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("nvcc"))
        .find(|candidate| candidate.is_file())
}

fn canonical(path: &std::path::Path) -> std::path::PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Content-addressed reuse of compiled native static archives inside `OUT_DIR`.
///
/// `emit_build_identity()` watches Git `HEAD`, its symbolic ref, and `index` so every binary
/// records accurate commit provenance. Without a native-input fingerprint, Cargo re-running
/// `build.rs` on an unrelated commit or rebase forces `cc::Build` to recompile all 104+ `.cu`
/// sources. This recompile happens even though zero native sources, headers, toolkits, or
/// flags changed.
///
/// The fingerprint hashes every declared source/header and every file under the native include
/// roots (protecting against unlisted transitive headers). It also hashes the compiler/toolkit
/// version strings, target architectures, feature flags, and compilation environment. Before
/// skipping `cc::Build`, the existing static archives in `OUT_DIR` are verified by SHA-256
/// against the stored manifest. Set `FIFI_BUILD_FORCE_NATIVE_REBUILD=1` or
/// `FIFI_BUILD_NATIVE_FINGERPRINT=0` to force full native recompilation.
fn native_fingerprint_skip_enabled() -> bool {
    let forced = matches!(
        std::env::var("FIFI_BUILD_FORCE_NATIVE_REBUILD").as_deref(),
        Ok("1" | "true" | "on")
    );
    let disabled = matches!(
        std::env::var("FIFI_BUILD_NATIVE_FINGERPRINT").as_deref(),
        Ok("0" | "false" | "off")
    );
    !forced && !disabled
}

fn out_dir_path() -> Option<std::path::PathBuf> {
    std::env::var_os("OUT_DIR").map(std::path::PathBuf::from)
}

fn write_native_mode(tag: &str, mode: &str) {
    if let Some(out_dir) = out_dir_path() {
        let _ = std::fs::write(
            out_dir.join(format!("{tag}.last_mode")),
            format!("{mode}\n"),
        );
    }
}

fn cpp_stdlib_name(default_stdlib: &str) -> String {
    match std::env::var("CXXSTDLIB") {
        Ok(val) if !val.is_empty() => val,
        _ => default_stdlib.to_owned(),
    }
}

fn try_reuse_native_archives(
    tag: &str,
    archive_names: &[&str],
    expected_input_sha: &str,
    default_cpp_stdlib: &str,
) -> bool {
    if !native_fingerprint_skip_enabled() {
        return false;
    }
    let Some(out_dir) = out_dir_path() else {
        return false;
    };
    let manifest_path = out_dir.join(format!("{tag}.fingerprint.v1"));
    let Ok(text) = std::fs::read_to_string(&manifest_path) else {
        return false;
    };
    let mut stored_input: Option<String> = None;
    let mut stored_archives: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "schema" => {
                    if v != "1" {
                        return false;
                    }
                }
                "input_sha256" => stored_input = Some(v.to_owned()),
                _ if k.starts_with("archive:") => {
                    stored_archives.insert(k["archive:".len()..].to_owned(), v.to_owned());
                }
                _ => {}
            }
        }
    }
    if stored_input.as_deref() != Some(expected_input_sha) {
        return false;
    }
    if stored_archives.len() != archive_names.len() {
        return false;
    }
    for name in archive_names {
        let Some(expected_arc_sha) = stored_archives.get(*name) else {
            return false;
        };
        let arc_path = out_dir.join(format!("lib{name}.a"));
        let Ok(meta) = std::fs::metadata(&arc_path) else {
            return false;
        };
        if !meta.is_file() || meta.len() == 0 {
            return false;
        }
        let Some(actual_sha) = sha256_file(&arc_path) else {
            return false;
        };
        if actual_sha != *expected_arc_sha {
            return false;
        }
    }
    // Emit the exact linker directives `cc::Build::compile` emits for each static archive.
    let stdlib = cpp_stdlib_name(default_cpp_stdlib);
    for name in archive_names {
        println!("cargo:rustc-link-lib=static={name}");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib={stdlib}");
    }
    true
}

fn clear_native_manifest(tag: &str) {
    if let Some(out_dir) = out_dir_path() {
        let _ = std::fs::remove_file(out_dir.join(format!("{tag}.fingerprint.v1")));
    }
}

fn record_native_archives(tag: &str, archive_names: &[&str], input_sha: &str) {
    let Some(out_dir) = out_dir_path() else {
        return;
    };
    let mut body = format!("schema=1\ninput_sha256={input_sha}\n");
    for name in archive_names {
        let arc_path = out_dir.join(format!("lib{name}.a"));
        let Some(arc_sha) = sha256_file(&arc_path) else {
            return;
        };
        body.push_str(&format!("archive:{name}={arc_sha}\n"));
    }
    let tmp = out_dir.join(format!("{tag}.fingerprint.v1.tmp.{}", std::process::id()));
    let dst = out_dir.join(format!("{tag}.fingerprint.v1"));
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, &dst);
    }
}

fn cuda_native_fingerprint(toolkit: &CudaToolkit, archs: &[String]) -> Option<String> {
    let mut h = Sha256::new();
    h.update_tagged("schema", b"fifi-cuda-native-v1");
    h.update_tagged("toolkit_root", toolkit.root.to_string_lossy().as_bytes());
    let real_nvcc = std::env::var_os("FIFI_NVCC_REAL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| canonical(&toolkit.nvcc));
    h.update_tagged("nvcc_real", real_nvcc.to_string_lossy().as_bytes());
    let nvcc_ver = std::process::Command::new(&toolkit.nvcc)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    h.update_tagged("nvcc_version", &nvcc_ver.stdout);
    let cxx_cmd = std::env::var("CXX").unwrap_or_else(|_| "c++".to_owned());
    h.update_tagged("cxx_cmd", cxx_cmd.as_bytes());
    if let Ok(cxx_ver) = std::process::Command::new(&cxx_cmd)
        .arg("--version")
        .output()
        && cxx_ver.status.success()
    {
        h.update_tagged("cxx_version", &cxx_ver.stdout);
    }
    for arch in archs {
        h.update_tagged("arch", arch.as_bytes());
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let target_u = target.replace(['-', '.'], "_");
    let env_keys = [
        "TARGET",
        "HOST",
        "OPT_LEVEL",
        "DEBUG",
        "PROFILE",
        "CARGO_CFG_TARGET_OS",
        "CARGO_CFG_TARGET_ARCH",
        "CARGO_CFG_TARGET_ENV",
        "CARGO_CFG_TARGET_ABI",
        "CARGO_CFG_TARGET_FEATURE",
        "CUDA_PATH",
        "CXX",
        "CXXSTDLIB",
        "CC",
        "AR",
        "CFLAGS",
        "CXXFLAGS",
        "NVCCFLAGS",
        "CUDA_NVCC_FLAGS",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "NVCC_CCBIN",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CRATE_CC_NO_DEFAULTS",
        "FIFI_CUDA_DEVICE_DEBUG",
        "FIFI_CUDA_LINEINFO",
        "FIFI_CUDA_RDC",
        "INFERENCE_NATIVE_COVERAGE",
        "CARGO_FEATURE_CUDA_FAULT_QUALIFICATION",
        "CARGO_FEATURE_CUDA_Q8_REFERENCE",
        "CARGO_FEATURE_CUDA_ARMS_QUALIFICATION",
        "CARGO_FEATURE_CUDA_GDN_MUTANTS",
    ];
    for key in env_keys {
        hash_env(&mut h, key);
    }
    for prefix in ["CC", "CXX", "AR", "CFLAGS", "CXXFLAGS", "NVCCFLAGS"] {
        hash_env(&mut h, &format!("{prefix}_{target}"));
        hash_env(&mut h, &format!("{prefix}_{target_u}"));
        hash_env(&mut h, &format!("TARGET_{prefix}"));
    }
    // Hash build.rs itself so any change to compilation flags or build script logic invalidates.
    hash_file_tagged(&mut h, "build_rs", std::path::Path::new("build.rs"))?;
    // Hash declared sources/headers in exact archive order.
    for path in CUDA_SOURCES
        .iter()
        .chain(SPARSE_FAST_MATH_SOURCES.iter())
        .chain(CUDA_HEADERS.iter())
    {
        hash_file_tagged(&mut h, "declared", std::path::Path::new(path))?;
    }
    // Walk native include roots lexicographically to catch any unlisted transitive header.
    for root in ["src/kernels/cuda/native", "vendor/xavier-qwen/src"] {
        let mut files = Vec::new();
        collect_native_files(std::path::Path::new(root), &mut files);
        files.sort();
        for path in files {
            println!("cargo:rerun-if-changed={}", path.display());
            hash_file_tagged(&mut h, "tree", &path)?;
        }
    }
    Some(h.finish_hex())
}

fn macos_native_fingerprint(
    tag: &str,
    sources: &[&str],
    include_roots: &[&str],
    extra_env: &[&str],
) -> Option<String> {
    let mut h = Sha256::new();
    h.update_tagged("schema", b"fifi-macos-native-v1");
    h.update_tagged("tag", tag.as_bytes());
    let ver = std::process::Command::new("/usr/bin/clang++")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    h.update_tagged("clang_version", &ver.stdout);
    let target = std::env::var("TARGET").unwrap_or_default();
    let target_u = target.replace(['-', '.'], "_");
    for key in [
        "TARGET",
        "HOST",
        "OPT_LEVEL",
        "DEBUG",
        "PROFILE",
        "CARGO_CFG_TARGET_OS",
        "CARGO_CFG_TARGET_ARCH",
        "CARGO_CFG_TARGET_ENV",
        "CARGO_CFG_TARGET_ABI",
        "CARGO_CFG_TARGET_FEATURE",
        "SDKROOT",
        "MACOSX_DEPLOYMENT_TARGET",
        "AR",
        "CXXSTDLIB",
        "CXXFLAGS",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CRATE_CC_NO_DEFAULTS",
    ]
    .iter()
    .chain(extra_env.iter())
    {
        hash_env(&mut h, key);
    }
    for prefix in ["CXX", "CXXFLAGS", "AR"] {
        hash_env(&mut h, &format!("{prefix}_{target}"));
        hash_env(&mut h, &format!("{prefix}_{target_u}"));
        hash_env(&mut h, &format!("TARGET_{prefix}"));
    }
    hash_file_tagged(&mut h, "build_rs", std::path::Path::new("build.rs"))?;
    for src in sources {
        hash_file_tagged(&mut h, "src", std::path::Path::new(src))?;
    }
    for root in include_roots {
        let mut files = Vec::new();
        collect_native_files(std::path::Path::new(root), &mut files);
        files.sort();
        for path in files {
            println!("cargo:rerun-if-changed={}", path.display());
            hash_file_tagged(&mut h, "tree", &path)?;
        }
    }
    Some(h.finish_hex())
}

fn hash_env(h: &mut Sha256, key: &str) {
    h.update_tagged("env_key", key.as_bytes());
    match std::env::var_os(key) {
        Some(v) => {
            h.update_tagged("env_set", v.to_string_lossy().as_bytes());
        }
        None => {
            h.update_tagged("env_unset", b"");
        }
    }
}

fn hash_file_tagged(h: &mut Sha256, kind: &str, path: &std::path::Path) -> Option<()> {
    let bytes = std::fs::read(path).ok()?;
    h.update_tagged(kind, path.to_string_lossy().as_bytes());
    h.update_tagged("content", &bytes);
    Some(())
}

fn collect_native_files(root: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_native_files(&path, out);
        } else if ft.is_file() {
            out.push(path);
        }
    }
}

fn sha256_file(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(h.finish_hex())
}

/// Minimal FIPS 180-4 SHA-256 for build-script native-input fingerprinting (zero crate deps).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn update_tagged(&mut self, tag: &str, data: &[u8]) {
        self.update(&(tag.len() as u64).to_le_bytes());
        self.update(tag.as_bytes());
        self.update(&(data.len() as u64).to_le_bytes());
        self.update(data);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0.iter()) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &word) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for (s, d) in self.state.iter_mut().zip(delta) {
            *s = s.wrapping_add(d);
        }
    }

    fn finish_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.update(&[0x80]);
        let zero = [0u8; 64];
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&zero[..pad]);
        }
        let pad = 56 - self.buf_len;
        if pad > 0 {
            self.update(&zero[..pad]);
        }
        self.update(&total_bits.to_be_bytes());
        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}
