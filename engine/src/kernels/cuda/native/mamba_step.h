/* Mamba-2 decode-step and prefill kernels (`conv1d_step_fast`, `ssm_step_fast`,
 * `gated_norm_fast`, plus batched prefill and SSD). The math mirrors forward/mamba.rs:
 * sequential F32 accumulation, threshold-20 softplus, two-branch SiLU, and lower dt clamp. */
#ifndef INFERENCE_CUDA_MAMBA_STEP_H
#define INFERENCE_CUDA_MAMBA_STEP_H

#include "abi.h"

extern "C" {

/* Fast zero-memset Mamba-2 decode-step kernels: the caller clears the shared
 * 4-byte nonfinite device flag once per step instead of per kernel launch.
 *
 * - conv1d_step_fast: unrolled conv_kernel == 4 path, general fallback.
 * - ssm_step_fast: 1 warp per (h, dim), coalesced float4 loads/stores when
 *   state_size % 4 == 0 and 16-byte aligned, lane-0 per-head expf/softplus
 *   precompute + warp-shuffle reduction. If gate != NULL, fuses
 *   out[i] = (y + D[h]*x[i]) * silu(gate[i]) before storing out.
 * - gated_norm_fast: 1 CTA (128 threads) per group with warp-shuffle RMS
 *   reduction. If gate == NULL, assumes scan already carries the SiLU gate.
 *
 * All fast entries enforce identical alignment and non-overlap rules as the
 * Rust host wrapper and never call cudaMemsetAsync. */
int inference_cuda_mamba_conv1d_step_fast_launch(
    float *conv_state, size_t conv_state_bytes,
    const float *xbc, size_t xbc_bytes,
    const float *weight, size_t weight_bytes,
    const float *bias, size_t bias_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t conv_dim, size_t conv_kernel,
    void *stream, int *out_stage);

int inference_cuda_mamba_ssm_step_fast_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *x, size_t x_bytes,
    const float *b, size_t b_bytes,
    const float *c, size_t c_bytes,
    const float *dt, size_t dt_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    const float *gate, size_t gate_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t num_heads, size_t head_dim, size_t state_size, size_t n_groups,
    float time_step_min,
    void *stream, int *out_stage);

int inference_cuda_mamba_gated_norm_fast_launch(
    const float *scan, size_t scan_bytes,
    const float *gate, size_t gate_bytes,
    const float *weight, size_t weight_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t total, size_t group_size, float eps,
    void *stream, int *out_stage);

/* Zero-memset batched Mamba-2 prefill kernels (n_rows >= 1, pure GPU HBM/SRAM,
 * zero disk I/O). Caller clears the shared 4-byte nonfinite device word once per step.
 *
 * - conv1d_prefill: 1 thread per channel across all n_rows; shifts conv_state in
 *   registers and reads xBC directly from proj[t, inner_size + ch]. Unrolled
 *   conv_kernel == 4 fast path plus general fallback.
 * - ssm_prefill_reg: 1 warp per (head, head_dim) row holding ssm_state[state_size]
 *   in float4 registers across all n_rows (state_size == 128 or 256, 16-byte aligned,
 *   conv_dim % 4 == 0, inner_size % 4 == 0). Reads/writes ssm_state once per prefill
 *   (n_rows x HBM state reduction) and precomputes a = -expf(a_log[h]) once.
 *   When fuse_gate != 0, fuses silu(proj[t, row]) into out[t, row].
 * - gated_norm_prefill: 1 CTA (128 threads) per (group, row) across all n_rows. */
int inference_cuda_mamba_conv1d_prefill_launch(
    float *conv_state, size_t conv_state_bytes,
    const float *proj, size_t proj_bytes,
    const float *weight, size_t weight_bytes,
    const float *bias, size_t bias_bytes,
    float *conv_out, size_t conv_out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t conv_dim, size_t conv_kernel,
    size_t inner_size, size_t proj_dim,
    void *stream, int *out_stage);

int inference_cuda_mamba_ssm_prefill_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *conv_out, size_t conv_out_bytes,
    const float *proj, size_t proj_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim,
    size_t state_size, size_t n_groups,
    size_t conv_dim, size_t proj_dim,
    float time_step_min, int fuse_gate,
    void *stream, int *out_stage);

int inference_cuda_mamba_gated_norm_prefill_launch(
    const float *scan, size_t scan_bytes,
    const float *proj, size_t proj_bytes,
    const float *weight, size_t weight_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t inner_size, size_t group_size, size_t proj_dim,
    float eps, int apply_gate,
    void *stream, int *out_stage);

/* Chunked TF32 Tensor Core Mamba-2 SSD prefill (arXiv:2405.21060, sm_80+).
 *
 * Requires head_dim == 64, state_size in {128, 256}, n_rows >= 1,
 * inner_size % 4 == 0, conv_dim % 4 == 0, and 16-byte aligned ssm_state,
 * conv_out, s_scratch, and g_scratch. Processes chunks of Q=64 rows in
 * batches of up to 8 chunks (512 rows), so scratch sizes are strictly bounded
 * for arbitrary n_rows:
 *   s_scratch: 8 * num_heads * 64 * state_size * sizeof(float) bytes
 *   g_scratch: 8 * num_heads * 64 * sizeof(float) bytes
 *
 * Returns INFERENCE_CUDA_INVALID_ARGUMENT on pre-Ampere devices (< sm_80) or
 * invalid alignment/bounds/aliasing without launching. */
int inference_cuda_mamba_ssd_prefill_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *conv_out, size_t conv_out_bytes,
    const float *proj, size_t proj_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    float *out, size_t out_bytes,
    float *s_scratch, size_t s_scratch_bytes,
    float *g_scratch, size_t g_scratch_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim,
    size_t state_size, size_t n_groups,
    size_t conv_dim, size_t proj_dim,
    float time_step_min, int fuse_gate,
    void *stream, int *out_stage);
}

#endif /* INFERENCE_CUDA_MAMBA_STEP_H */
