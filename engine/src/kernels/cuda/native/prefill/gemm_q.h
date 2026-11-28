/*
 * C ABI for the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
 * and its universal Q8_1 activation quantizer (native/prefill/gemm_q.cu).
 *
 * Supported weight types (native GGUF block layouts, no repacking):
 *   - Q5_0  (6):  32 values / 22 bytes  (256 values = 176 bytes)
 *   - Q8_0  (8):  32 values / 34 bytes  (256 values = 272 bytes)
 *   - Q4_K  (12): 256 values / 144 bytes
 *   - Q6_K  (14): 256 values / 210 bytes
 *   - NVFP4 (40): 64 values / 36 bytes  (256 values = 144 bytes)
 *
 * All five weight types share ONE packed Q8_1 activation buffer produced by
 * inference_cuda_gemm_q_quantize:
 *   [0 .. k * m):                                    int8_t x_qs[k / 128][m][128]
 *   [k * m .. k * m + (k / 128) * 8 * pad16(m) * 4): float  x_ds[k / 128][8][pad16(m)]
 *
 * Both launch entries only enqueue work on stream; they allocate no device
 * memory, hold no mutable global device state, and are safe under CUDA Graph
 * capture. Stream-K synchronization flags are carved from the caller-owned
 * fixup scratch buffer and cleared on stream via cudaMemsetAsync.
 */
#ifndef INFERENCE_CUDA_PREFILL_GEMM_Q_H
#define INFERENCE_CUDA_PREFILL_GEMM_Q_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef INFERENCE_CUDA_TYPE_NVFP4
#define INFERENCE_CUDA_TYPE_NVFP4 40
#endif

typedef struct inference_cuda_gemm_q_quantize_args {
    /* [m][row_stride] f32 input activations (16-byte aligned). */
    const void *x;
    /* Packed [x_qs][x_ds] output buffer (16-byte aligned, sized by act_bytes). */
    void *y;
    /* Reduction dimension: multiple of 256 in [256, 32768]. */
    int k;
    /* Floats between columns of x: multiple of 4, in [k, 1 << 30]. */
    int row_stride;
    /* Number of columns (tokens), in [1, 4096]. */
    int m;
    /* Reserved padding; must be 0. */
    int pad_;
} inference_cuda_gemm_q_quantize_args;

typedef struct inference_cuda_gemm_q_dense_args {
    /* [n][k / qk] native GGUF weight blocks (16-byte aligned). */
    const void *w;
    /* Packed [x_qs][x_ds] activations from gemm_q_quantize (16-byte aligned). */
    const void *y;
    /* [m][ld] f32 destination base (4-byte aligned). */
    void *dst;
    /* Caller-owned Stream-K / Split-K scratch (16-byte aligned, or NULL with fixup_bytes == 0). */
    void *fixup;
    /* Optional per-column f32 scale [m] for NVFP4 (4-byte aligned; NULL for all other types). */
    const float *y_scale;
    /* Capacity of fixup in bytes. */
    size_t fixup_bytes;
    /* GGML type code: 6 (Q5_0), 8 (Q8_0), 12 (Q4_K), 14 (Q6_K), 40 (NVFP4). */
    int type;
    /* Reduction dimension: multiple of 256 in [256, 32768]. */
    int k;
    /* Output rows, >= 1. */
    int n;
    /* Columns (tokens), in [1, 4096]. */
    int m;
    /* Floats between columns of dst, >= col_off + n. */
    int ld;
    /* Row offset into each column of dst, >= 0. */
    int col_off;
} inference_cuda_gemm_q_dense_args;

/* Exact packed activation buffer size in bytes for (k, m), or 0 if invalid. */
size_t inference_cuda_gemm_q_act_bytes(int k, int m);

/* Maximum caller-owned fixup scratch size in bytes for any dense launch on an
 * nsm-SM device, including the 256-byte-aligned Stream-K sync flag prefix.
 * Returns 0 if nsm <= 0. */
size_t inference_cuda_gemm_q_fixup_bytes(int nsm);

/* Enqueues the universal Q8_1 activation quantizer on stream. */
int inference_cuda_gemm_q_quantize(const inference_cuda_gemm_q_quantize_args *args,
                                   void *stream, int *out_stage);

/* Enqueues the in-house Ampere INT8 Tensor Core dense quantized GEMM on stream.
 * Returns cudaErrorNotSupported on devices below compute capability 8.0. */
int inference_cuda_gemm_q_dense(const inference_cuda_gemm_q_dense_args *args,
                                void *stream, int *out_stage);

#ifdef __cplusplus
}

static_assert(sizeof(inference_cuda_gemm_q_quantize_args) == 32,
              "inference_cuda_gemm_q_quantize_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, x) == 0,
              "quantize_args.x offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, y) == 8,
              "quantize_args.y offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, k) == 16,
              "quantize_args.k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, row_stride) == 20,
              "quantize_args.row_stride offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, m) == 24,
              "quantize_args.m offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_args, pad_) == 28,
              "quantize_args.pad_ offset changed");

static_assert(sizeof(inference_cuda_gemm_q_dense_args) == 72,
              "inference_cuda_gemm_q_dense_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, w) == 0,
              "dense_args.w offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, y) == 8,
              "dense_args.y offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, dst) == 16,
              "dense_args.dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, fixup) == 24,
              "dense_args.fixup offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, y_scale) == 32,
              "dense_args.y_scale offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, fixup_bytes) == 40,
              "dense_args.fixup_bytes offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, type) == 48,
              "dense_args.type offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, k) == 52,
              "dense_args.k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, n) == 56,
              "dense_args.n offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, m) == 60,
              "dense_args.m offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, ld) == 64,
              "dense_args.ld offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, col_off) == 68,
              "dense_args.col_off offset changed");
#endif

#endif /* INFERENCE_CUDA_PREFILL_GEMM_Q_H */
