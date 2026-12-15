/*
 * Launch entry of the in-house Q4_K decode matvec: y = x_q8 . W^T over the file's native
 * 144-byte Q4_K super-blocks (no repack, no vendored code). One, two, or four warps per weight
 * row (reusing activations across two rows at ncols >= 4), up to 16 columns; f32 arithmetic
 * throughout. Launch-only: nothing here allocates, copies or synchronizes. Per-kernel layout
 * notes in kernels/cuda/resident/matvec_q.rs.
 *
 * Every includer is a C++ TU of the native adapter, so the layout is pinned with a C++
 * static_assert here and with the same numbers by the Rust mirror
 * (native/resident/matvec_q4k.rs).
 */
#ifndef INFERENCE_CUDA_RESIDENT_MATVEC_Q4K_H
#define INFERENCE_CUDA_RESIDENT_MATVEC_Q4K_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_matvec_q4k_args {
    const void *w;    /* native Q4_K blocks [rows][k / 256], 144 bytes each */
    const void *x_q8; /* block_q8_1 [ncols][pad(k, 512) / 32], 36 bytes each */
    float *y;         /* f32 out [ncols][rows], column j at y + j * rows */
    int k;            /* a positive multiple of 256 */
    int rows;         /* any positive count (the kernel owns whole rows) */
    int ncols;        /* 1..16 */
} inference_cuda_matvec_q4k_args;

/* One launch on stream (must not be NULL). The weights are read in the file's native block
 * layout; x_q8 is the padded quantize_q8_1 output of ncols activation rows, whose per-row
 * stride (padded blocks x 36) the caller passes in x_row_bytes. Returns
 * INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call for a bad argument, else the launch
 * status. Column j comes from x_q8 row j alone with lane arithmetics that do not depend on
 * ncols: column j of an ncols launch is bit-identical to a 1-column launch over the same
 * bytes. */
int inference_cuda_matvec_q4k_launch(const inference_cuda_matvec_q4k_args *args,
                                     size_t x_row_bytes, void *stream, int *out_stage);

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
/* Same contract, with an optional aligned 8-column specialization. */
int inference_cuda_matvec_q4k_tile_launch(const inference_cuda_matvec_q4k_args *args,
                                          size_t x_row_bytes, void *stream, int *out_stage);
/* As above, also admit M=8, K=12288, N=4096 with its own tight stride. */
int inference_cuda_matvec_q4k_tiles_launch(const inference_cuda_matvec_q4k_args *args,
                                           size_t x_row_bytes, void *stream, int *out_stage);
#endif

#ifdef __cplusplus
}
static_assert(sizeof(inference_cuda_matvec_q4k_args) == 40 &&
                  offsetof(inference_cuda_matvec_q4k_args, w) == 0 &&
                  offsetof(inference_cuda_matvec_q4k_args, x_q8) == 8 &&
                  offsetof(inference_cuda_matvec_q4k_args, y) == 16 &&
                  offsetof(inference_cuda_matvec_q4k_args, k) == 24 &&
                  offsetof(inference_cuda_matvec_q4k_args, rows) == 28 &&
                  offsetof(inference_cuda_matvec_q4k_args, ncols) == 32, "");
#endif

#endif /* INFERENCE_CUDA_RESIDENT_MATVEC_Q4K_H */
