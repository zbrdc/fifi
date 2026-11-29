/*
 * GPU-resident elementwise, normalization, RoPE, convolution, ring-KV append, and f32 GQA
 * attention kernels for the shared DFlash2 block drafter.
 *
 * Launch-only: nothing here allocates, copies, or synchronizes. Every entry validates arguments
 * and returns INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call on failure.
 */
#ifndef INFERENCE_CUDA_RESIDENT_DFLASH2_OPS_H
#define INFERENCE_CUDA_RESIDENT_DFLASH2_OPS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_dflash2_rmsnorm_args {
    const float *x; /* [rows, width] */
    const float *w; /* [group_len] */
    float *y;       /* [rows, width], may equal x for in-place norm */
    int rows;
    int width;
    int group_len;
    float eps;
} inference_cuda_dflash2_rmsnorm_args;

typedef struct inference_cuda_dflash2_rope_args {
    float *x; /* [rows, n_heads, head_dim], modified in-place */
    int rows;
    int n_heads;
    int head_dim;
    int pos_start;
    float theta;
} inference_cuda_dflash2_rope_args;

typedef struct inference_cuda_dflash2_conv_args {
    const float *x;    /* [rows, hidden] */
    const float *d;    /* [rows, 2 * ck * groups] */
    const float *base; /* [2 * ck * hidden] */
    float *out;        /* [rows, hidden], disjoint from x, d, base */
    int rows;
    int hidden;
    int ck;
    int group_size;
    int side;       /* 0 or 1 */
    int accumulate; /* 0 = overwrite out, 1 = out += conv */
} inference_cuda_dflash2_conv_args;

typedef struct inference_cuda_dflash2_kv_append_args {
    const float *src; /* [n_new, kv_width] */
    float *ring;      /* [cap, kv_width] */
    int n_new;
    int kv_width;
    int cap;
    int write_pos; /* 0..cap */
} inference_cuda_dflash2_kv_append_args;

typedef struct inference_cuda_dflash2_attend_args {
    const float *q;       /* [m, heads_q * head_dim] */
    const float *ctx_k;   /* [cap, heads_kv * head_dim] */
    const float *ctx_v;   /* [cap, heads_kv * head_dim] */
    const float *draft_k; /* [m, heads_kv * head_dim] */
    const float *draft_v; /* [m, heads_kv * head_dim] */
    float *out;           /* [m, heads_q * head_dim] */
    int m;
    int ctx_len;
    int ring_start;
    int cap;
    int heads_q;
    int heads_kv;
    int head_dim;
    int causal;
    int sliding;
    int sliding_window;
} inference_cuda_dflash2_attend_args;

typedef struct inference_cuda_dflash2_swiglu_args {
    float *gate;     /* [n], modified in-place: gate = silu(gate) * up */
    const float *up; /* [n], disjoint from gate */
    int n;
} inference_cuda_dflash2_swiglu_args;

typedef struct inference_cuda_dflash2_slice_cols_args {
    const float *src; /* [rows, full_cols] */
    float *dst;       /* [rows, chunk_cols] */
    int rows;
    int full_cols;
    int col_start;
    int chunk_cols;
} inference_cuda_dflash2_slice_cols_args;

typedef struct inference_cuda_dflash2_add_inplace_args {
    float *dst;       /* [n] */
    const float *src; /* [n], disjoint from dst */
    int n;
} inference_cuda_dflash2_add_inplace_args;

int inference_cuda_dflash2_rmsnorm_launch(const inference_cuda_dflash2_rmsnorm_args *args,
                                          void *stream, int *out_stage);
int inference_cuda_dflash2_rope_launch(const inference_cuda_dflash2_rope_args *args, void *stream,
                                       int *out_stage);
int inference_cuda_dflash2_conv_launch(const inference_cuda_dflash2_conv_args *args, void *stream,
                                       int *out_stage);
int inference_cuda_dflash2_kv_append_launch(const inference_cuda_dflash2_kv_append_args *args,
                                            void *stream, int *out_stage);
int inference_cuda_dflash2_attend_launch(const inference_cuda_dflash2_attend_args *args,
                                         void *stream, int *out_stage);
int inference_cuda_dflash2_swiglu_launch(const inference_cuda_dflash2_swiglu_args *args,
                                         void *stream, int *out_stage);
int inference_cuda_dflash2_slice_cols_launch(const inference_cuda_dflash2_slice_cols_args *args,
                                             void *stream, int *out_stage);
int inference_cuda_dflash2_add_inplace_launch(const inference_cuda_dflash2_add_inplace_args *args,
                                              void *stream, int *out_stage);

#ifdef __cplusplus
}
static_assert(sizeof(inference_cuda_dflash2_rmsnorm_args) == 40 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, x) == 0 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, w) == 8 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, y) == 16 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, rows) == 24 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, width) == 28 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, group_len) == 32 &&
                  offsetof(inference_cuda_dflash2_rmsnorm_args, eps) == 36,
              "dflash2_rmsnorm_args layout");
static_assert(sizeof(inference_cuda_dflash2_rope_args) == 32 &&
                  offsetof(inference_cuda_dflash2_rope_args, x) == 0 &&
                  offsetof(inference_cuda_dflash2_rope_args, rows) == 8 &&
                  offsetof(inference_cuda_dflash2_rope_args, n_heads) == 12 &&
                  offsetof(inference_cuda_dflash2_rope_args, head_dim) == 16 &&
                  offsetof(inference_cuda_dflash2_rope_args, pos_start) == 20 &&
                  offsetof(inference_cuda_dflash2_rope_args, theta) == 24,
              "dflash2_rope_args layout");
static_assert(sizeof(inference_cuda_dflash2_conv_args) == 56 &&
                  offsetof(inference_cuda_dflash2_conv_args, x) == 0 &&
                  offsetof(inference_cuda_dflash2_conv_args, d) == 8 &&
                  offsetof(inference_cuda_dflash2_conv_args, base) == 16 &&
                  offsetof(inference_cuda_dflash2_conv_args, out) == 24 &&
                  offsetof(inference_cuda_dflash2_conv_args, rows) == 32 &&
                  offsetof(inference_cuda_dflash2_conv_args, hidden) == 36 &&
                  offsetof(inference_cuda_dflash2_conv_args, ck) == 40 &&
                  offsetof(inference_cuda_dflash2_conv_args, group_size) == 44 &&
                  offsetof(inference_cuda_dflash2_conv_args, side) == 48 &&
                  offsetof(inference_cuda_dflash2_conv_args, accumulate) == 52,
              "dflash2_conv_args layout");
static_assert(sizeof(inference_cuda_dflash2_kv_append_args) == 32 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, src) == 0 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, ring) == 8 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, n_new) == 16 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, kv_width) == 20 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, cap) == 24 &&
                  offsetof(inference_cuda_dflash2_kv_append_args, write_pos) == 28,
              "dflash2_kv_append_args layout");
static_assert(sizeof(inference_cuda_dflash2_attend_args) == 88 &&
                  offsetof(inference_cuda_dflash2_attend_args, q) == 0 &&
                  offsetof(inference_cuda_dflash2_attend_args, ctx_k) == 8 &&
                  offsetof(inference_cuda_dflash2_attend_args, ctx_v) == 16 &&
                  offsetof(inference_cuda_dflash2_attend_args, draft_k) == 24 &&
                  offsetof(inference_cuda_dflash2_attend_args, draft_v) == 32 &&
                  offsetof(inference_cuda_dflash2_attend_args, out) == 40 &&
                  offsetof(inference_cuda_dflash2_attend_args, m) == 48 &&
                  offsetof(inference_cuda_dflash2_attend_args, ctx_len) == 52 &&
                  offsetof(inference_cuda_dflash2_attend_args, ring_start) == 56 &&
                  offsetof(inference_cuda_dflash2_attend_args, cap) == 60 &&
                  offsetof(inference_cuda_dflash2_attend_args, heads_q) == 64 &&
                  offsetof(inference_cuda_dflash2_attend_args, heads_kv) == 68 &&
                  offsetof(inference_cuda_dflash2_attend_args, head_dim) == 72 &&
                  offsetof(inference_cuda_dflash2_attend_args, causal) == 76 &&
                  offsetof(inference_cuda_dflash2_attend_args, sliding) == 80 &&
                  offsetof(inference_cuda_dflash2_attend_args, sliding_window) == 84,
              "dflash2_attend_args layout");
static_assert(sizeof(inference_cuda_dflash2_swiglu_args) == 24 &&
                  offsetof(inference_cuda_dflash2_swiglu_args, gate) == 0 &&
                  offsetof(inference_cuda_dflash2_swiglu_args, up) == 8 &&
                  offsetof(inference_cuda_dflash2_swiglu_args, n) == 16,
              "dflash2_swiglu_args layout");
static_assert(sizeof(inference_cuda_dflash2_slice_cols_args) == 32 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, src) == 0 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, dst) == 8 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, rows) == 16 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, full_cols) == 20 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, col_start) == 24 &&
                  offsetof(inference_cuda_dflash2_slice_cols_args, chunk_cols) == 28,
              "dflash2_slice_cols_args layout");
static_assert(sizeof(inference_cuda_dflash2_add_inplace_args) == 24 &&
                  offsetof(inference_cuda_dflash2_add_inplace_args, dst) == 0 &&
                  offsetof(inference_cuda_dflash2_add_inplace_args, src) == 8 &&
                  offsetof(inference_cuda_dflash2_add_inplace_args, n) == 16,
              "dflash2_add_inplace_args layout");
#endif

#endif /* INFERENCE_CUDA_RESIDENT_DFLASH2_OPS_H */
