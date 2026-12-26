/*
 * C ABI for the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
 * and its universal Q8_1 activation quantizer (native/prefill/gemm_q.cu).
 *
 * Supported weight types (native GGUF block layouts, no repacking):
 *   - Q5_0  (6):  32 values / 22 bytes  (256 values = 176 bytes)
 *   - Q8_0  (8):  32 values / 34 bytes  (256 values = 272 bytes)
 *   - Q4_K  (12): 256 values / 144 bytes
 *   - Q5_K  (13): 256 values / 176 bytes
 *   - Q6_K  (14): 256 values / 210 bytes
 *   - NVFP4 (40): 64 values / 36 bytes  (256 values = 144 bytes)
 *   - K=256 codebook/window types: Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
 *     IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29)
 *   - K=128 codebook/2-bit/block types: Q4_0 (2), IQ4_NL (20), MXFP4 (39), Q2_0 (42)
 *
 * All supported weight types share ONE packed Q8_1 activation buffer produced by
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

#define INFERENCE_CUDA_GEMM_Q_MAX_EXPERTS 65535
#define INFERENCE_CUDA_GEMM_Q_MAX_TOKENS 4096
#define INFERENCE_CUDA_GEMM_Q_MAX_TOP_K 32
/* Mask 1 of the prefill status word: a router fault row (every slot -1). */
#define INFERENCE_CUDA_GEMM_Q_IDS_ROUTER_FAULT 0x1
/* Mask 8 of the prefill status word: any other flagged router id row. */
#define INFERENCE_CUDA_GEMM_Q_IDS_BAD_ROW 0x8

typedef struct inference_cuda_gemm_q_quantize_args {
    /* [m][row_stride] f32 input activations (16-byte aligned). */
    const void *x;
    /* Packed [x_qs][x_ds] output buffer (16-byte aligned, sized by act_bytes). */
    void *y;
    /* Reduction dimension: multiple of 128 in [128, 32768]. */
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
    /* Host lookup table for codebook types (NULL when table_bytes == 0). */
    const void *table;
    /* Byte length of host lookup table (0 for non-codebook types). */
    size_t table_bytes;
    /* GGML type code: 6 (Q5_0), 8 (Q8_0), 12 (Q4_K), 13 (Q5_K), 14 (Q6_K), 40 (NVFP4),
     * K=256 codebook/window types 11 (Q3_K), 16 (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 19 (IQ1_S),
     * 21 (IQ3_S), 22 (IQ2_S), 23 (IQ4_XS), 29 (IQ1_M), or K=64 codebook types 2 (Q4_0), 20 (IQ4_NL),
     * 39 (MXFP4), 42 (Q2_0). */
    int type;
    /* Reduction dimension: multiple of type's k-grid (64 for Q5_0/Q8_0/Q4_0/IQ4_NL/MXFP4/Q2_0, 128 for NVFP4, 256 otherwise) in [k_grid, 32768]. */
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

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
/* Same guards and packing; each output tile reduces its entire K in one CTA.
 * Mutually exclusive with a nonzero partition_sms override. */
int inference_cuda_gemm_q_dense_full_k(const inference_cuda_gemm_q_dense_args *args,
                                       void *stream, int *out_stage);
#endif

/* Q4_K qualification control. 0 keeps the device plan; a positive width no
 * larger than the physical SM count fixes the reduction schedule across cards.
 * Mutually exclusive with inference_cuda_gemm_q_dense_full_k. */
int inference_cuda_gemm_q_dense_partitioned(const inference_cuda_gemm_q_dense_args *args,
                                            void *stream, int *out_stage, int partition_sms);

typedef struct inference_cuda_gemm_q_build_ids_args {
    /* Router ids [m][top_k], read-only (4-byte aligned). */
    const int *ids;
    /* Guarded copy [m][top_k] (4-byte aligned). */
    int *ids_g;
    /* Inverse map [m * top_k]: token slot -> compact column (4-byte aligned). */
    int *ids_src1;
    /* Forward map [m * top_k]: compact column -> token slot (4-byte aligned). */
    int *ids_dst;
    /* Expert column bounds [n_experts + 1] (4-byte aligned). */
    int *expert_bounds;
    /* Optional prefill status word (NULL or 4-byte aligned). */
    int *status;
    /* Optional router weights [m][top_k] (NULL or 4-byte aligned). When non-NULL,
     * slots with weight == 0.0f are marked inactive (-1) and excluded from range,
     * duplicate, and expert-bounds grouping. */
    const float *weights;
    /* Number of experts, in [1, 65535]. */
    int n_experts;
    /* Token count, in [1, 4096]. */
    int m;
    /* Routed experts per token, in [1, min(n_experts, 32)]. */
    int top_k;
    /* Reserved padding; must be 0. */
    int pad_;
} inference_cuda_gemm_q_build_ids_args;

typedef struct inference_cuda_gemm_q_zero_inactive_args {
    /* Guarded router ids [total_cols], read-only (4-byte aligned); slots < 0 are zeroed. */
    const int *ids_g;
    /* [total_cols][ld] f32 destination base (4-byte aligned). */
    void *dst;
    /* Total slots (= m * top_k), in [1, 4096 * 32]. */
    int total_cols;
    /* Floats to zero per inactive slot row, >= 1. */
    int rows;
    /* Floats between slot rows in dst, >= rows. */
    int ld;
    /* Reserved padding; must be 0. */
    int pad_;
} inference_cuda_gemm_q_zero_inactive_args;

typedef struct inference_cuda_gemm_q_quantize_gather_args {
    /* [src_rows][row_stride] f32 input activations (16-byte aligned). */
    const void *x;
    /* [total_cols] compact column -> token slot map (4-byte aligned). */
    const int *ids_dst;
    /* Packed [x_qs][x_ds] output buffer (16-byte aligned, sized by grouped_act_bytes). */
    void *y;
    /* Reduction dimension: multiple of 128 in [128, 32768]. */
    int k;
    /* Floats between rows of x: multiple of 4, in [k, 1 << 30]. */
    int row_stride;
    /* Compact columns (= m * top_k), in [1, 4096 * 32]. */
    int total_cols;
    /* Divisor applied to ids_dst[col]: top_k for gate/up, 1 for down. */
    int x_div;
    /* Logical rows in x, >= total_cols / x_div. */
    int src_rows;
    /* Reserved padding; must be 0. */
    int pad_;
} inference_cuda_gemm_q_quantize_gather_args;

typedef struct inference_cuda_gemm_q_mmid_args {
    /* Weight stack base for expert 0 (16-byte aligned). */
    const void *w;
    /* Packed [x_qs][x_ds] compact expert-ordered activations (16-byte aligned). */
    const void *y;
    /* [total_cols] compact column -> output column map (4-byte aligned). */
    const int *ids_dst;
    /* [n_experts + 1] expert column bounds (4-byte aligned). */
    const int *expert_bounds;
    /* [total_cols][ld] f32 destination base (4-byte aligned). */
    void *dst;
    /* Optional per-output-column f32 scale [total_cols] for NVFP4 (NULL otherwise). */
    const float *y_scale;
    /* Byte stride between consecutive experts in w (>= expert weight bytes, 16-byte aligned). */
    size_t expert_stride;
    /* Host lookup table for codebook types (NULL when table_bytes == 0). */
    const void *table;
    /* Byte length of host lookup table (0 for non-codebook types). */
    size_t table_bytes;
    /* GGML type code: 6 (Q5_0), 8 (Q8_0), 12 (Q4_K), 13 (Q5_K), 14 (Q6_K), 40 (NVFP4),
     * K=256 codebook/window types 11 (Q3_K), 16 (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 19 (IQ1_S),
     * 21 (IQ3_S), 22 (IQ2_S), 23 (IQ4_XS), 29 (IQ1_M), or K=64 codebook types 2 (Q4_0), 20 (IQ4_NL),
     * 39 (MXFP4), 42 (Q2_0). */
    int type;
    /* Reduction dimension: multiple of type's k-grid (64 for Q5_0/Q8_0/Q4_0/IQ4_NL/MXFP4/Q2_0, 128 for NVFP4, 256 otherwise) in [k_grid, 32768]. */
    int k;
    /* Output rows per expert, >= 1. */
    int n;
    /* Number of experts, in [1, 65535]. */
    int n_experts;
    /* Compact columns (= m * top_k), in [1, 4096 * 32]. */
    int total_cols;
    /* Token count (upper bound on columns per expert), in [1, 4096]. */
    int m;
    /* Floats between columns of dst, >= col_off + n. */
    int ld;
    /* Row offset into each column of dst, >= 0. */
    int col_off;
} inference_cuda_gemm_q_mmid_args;

/* Exact packed activation buffer size in bytes for grouped (k, total_cols), or 0 if invalid. */
size_t inference_cuda_gemm_q_grouped_act_bytes(int k, int total_cols);

/* Guards router ids into ids_g and builds compact expert_bounds, ids_dst, and ids_src1. */
int inference_cuda_gemm_q_build_ids(const inference_cuda_gemm_q_build_ids_args *args,
                                    void *stream, int *out_stage);

/* Zeroes dst rows whose guarded id in ids_g is negative (inactive zero-weight dummy slots). */
int inference_cuda_gemm_q_zero_inactive(const inference_cuda_gemm_q_zero_inactive_args *args,
                                        void *stream, int *out_stage);

/* Gather-quantizes f32 rows indexed by ids_dst[col] / x_div into expert-contiguous Q8_1. */
int inference_cuda_gemm_q_quantize_gather(
    const inference_cuda_gemm_q_quantize_gather_args *args, void *stream, int *out_stage);

/* Enqueues the in-house Ampere INT8 Tensor Core grouped routed-expert GEMM on stream.
 * Returns cudaErrorNotSupported on devices below compute capability 8.0. */
int inference_cuda_gemm_q_mmid(const inference_cuda_gemm_q_mmid_args *args,
                               void *stream, int *out_stage);

/* Read-only effective tile query for grouped codebook MMID dispatch tests.
 * Returns one of INFERENCE_CUDA_GEMM_Q_CB_TILE_* (0 if type is not a codebook format). */
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_INVALID 0
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_64X16 1
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_64X32 2
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_64X64 3
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_128X128 4
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_128X32_COMPACT 5
#define INFERENCE_CUDA_GEMM_Q_CB_TILE_128X64_COMPACT 6

int inference_cuda_gemm_q_codebook_mmid_tile(int type, int rows, int n_experts,
                                             int total_cols, int m, int device);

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

static_assert(sizeof(inference_cuda_gemm_q_dense_args) == 88,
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
static_assert(offsetof(inference_cuda_gemm_q_dense_args, table) == 48,
              "dense_args.table offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, table_bytes) == 56,
              "dense_args.table_bytes offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, type) == 64,
              "dense_args.type offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, k) == 68,
              "dense_args.k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, n) == 72,
              "dense_args.n offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, m) == 76,
              "dense_args.m offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, ld) == 80,
              "dense_args.ld offset changed");
static_assert(offsetof(inference_cuda_gemm_q_dense_args, col_off) == 84,
              "dense_args.col_off offset changed");

static_assert(sizeof(inference_cuda_gemm_q_build_ids_args) == 72,
              "inference_cuda_gemm_q_build_ids_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, ids) == 0,
              "build_ids_args.ids offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, ids_g) == 8,
              "build_ids_args.ids_g offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, ids_src1) == 16,
              "build_ids_args.ids_src1 offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, ids_dst) == 24,
              "build_ids_args.ids_dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, expert_bounds) == 32,
              "build_ids_args.expert_bounds offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, status) == 40,
              "build_ids_args.status offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, weights) == 48,
              "build_ids_args.weights offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, n_experts) == 56,
              "build_ids_args.n_experts offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, m) == 60,
              "build_ids_args.m offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, top_k) == 64,
              "build_ids_args.top_k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_build_ids_args, pad_) == 68,
              "build_ids_args.pad_ offset changed");

static_assert(sizeof(inference_cuda_gemm_q_zero_inactive_args) == 32,
              "inference_cuda_gemm_q_zero_inactive_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, ids_g) == 0,
              "zero_inactive_args.ids_g offset changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, dst) == 8,
              "zero_inactive_args.dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, total_cols) == 16,
              "zero_inactive_args.total_cols offset changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, rows) == 20,
              "zero_inactive_args.rows offset changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, ld) == 24,
              "zero_inactive_args.ld offset changed");
static_assert(offsetof(inference_cuda_gemm_q_zero_inactive_args, pad_) == 28,
              "zero_inactive_args.pad_ offset changed");

static_assert(sizeof(inference_cuda_gemm_q_quantize_gather_args) == 48,
              "inference_cuda_gemm_q_quantize_gather_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, x) == 0,
              "quantize_gather_args.x offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, ids_dst) == 8,
              "quantize_gather_args.ids_dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, y) == 16,
              "quantize_gather_args.y offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, k) == 24,
              "quantize_gather_args.k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, row_stride) == 28,
              "quantize_gather_args.row_stride offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, total_cols) == 32,
              "quantize_gather_args.total_cols offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, x_div) == 36,
              "quantize_gather_args.x_div offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, src_rows) == 40,
              "quantize_gather_args.src_rows offset changed");
static_assert(offsetof(inference_cuda_gemm_q_quantize_gather_args, pad_) == 44,
              "quantize_gather_args.pad_ offset changed");

static_assert(sizeof(inference_cuda_gemm_q_mmid_args) == 104,
              "inference_cuda_gemm_q_mmid_args size changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, w) == 0,
              "mmid_args.w offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, y) == 8,
              "mmid_args.y offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, ids_dst) == 16,
              "mmid_args.ids_dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, expert_bounds) == 24,
              "mmid_args.expert_bounds offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, dst) == 32,
              "mmid_args.dst offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, y_scale) == 40,
              "mmid_args.y_scale offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, expert_stride) == 48,
              "mmid_args.expert_stride offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, table) == 56,
              "mmid_args.table offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, table_bytes) == 64,
              "mmid_args.table_bytes offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, type) == 72,
              "mmid_args.type offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, k) == 76,
              "mmid_args.k offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, n) == 80,
              "mmid_args.n offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, n_experts) == 84,
              "mmid_args.n_experts offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, total_cols) == 88,
              "mmid_args.total_cols offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, m) == 92,
              "mmid_args.m offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, ld) == 96,
              "mmid_args.ld offset changed");
static_assert(offsetof(inference_cuda_gemm_q_mmid_args, col_off) == 100,
              "mmid_args.col_off offset changed");
#endif

#endif /* INFERENCE_CUDA_PREFILL_GEMM_Q_H */
