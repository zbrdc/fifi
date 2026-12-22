/*
 * Launch entry of the engine's quantize of f32 activation rows into block_q8_1 (d = amax/127,
 * codes, unused ds.y = +0.0h), in the MATRIX_ROW_PADDING (512) layout MMVQ reads.
 * Launch-only, like the other resident headers: nothing here allocates,
 * copies or synchronizes; a fault in queued work surfaces at the next synchronize. Per-kernel
 * header of the layout in kernels/cuda/resident/mod.rs; abi_resident.h stays closed.
 */
#ifndef INFERENCE_CUDA_RESIDENT_QUANTIZE_Q8_1_H
#define INFERENCE_CUDA_RESIDENT_QUANTIZE_Q8_1_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_quantize_q8_1_args {
    const void *x; /* f32 [ncols][k], rows of k values back to back */
    void *y;       /* block_q8_1 out: q8_1_bytes(k, ncols) bytes */
    int k;         /* values per row, a multiple of 32 */
    int ncols;     /* rows, 1..64 */
} inference_cuda_quantize_q8_1_args;

#ifdef __cplusplus
static_assert(sizeof(inference_cuda_quantize_q8_1_args) == 24 && offsetof(inference_cuda_quantize_q8_1_args, x) == 0 && offsetof(inference_cuda_quantize_q8_1_args, y) == 8 && offsetof(inference_cuda_quantize_q8_1_args, k) == 16 && offsetof(inference_cuda_quantize_q8_1_args, ncols) == 20,
              "inference_cuda_quantize_q8_1_args layout");
#else
_Static_assert(sizeof(inference_cuda_quantize_q8_1_args) == 24 && offsetof(inference_cuda_quantize_q8_1_args, x) == 0 && offsetof(inference_cuda_quantize_q8_1_args, y) == 8 && offsetof(inference_cuda_quantize_q8_1_args, k) == 16 && offsetof(inference_cuda_quantize_q8_1_args, ncols) == 20,
               "inference_cuda_quantize_q8_1_args layout");
#endif

/* One launch on stream (must not be NULL: no default-stream fallback). y holds
 * ncols * pad(k, 512)/32 blocks of 36 bytes; the kernel writes the padded tail of each row as
 * zeros (xi = 0 gives d = 0, q = 0, s = 0). x is read as k values per row, unpadded. Returns
 * INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call for a bad argument, else the launch status.
 * Built in IEEE arithmetic (no -use_fast_math) over resident/q8_1_store.cuh: the legacy entry
 * uses IEEE f32 d (FIFI_CUDA_Q8_1_ROUNDED=0), and the rounded entry (default) rounds d to fp16
 * before quantizing with ties-to-even codes; both write +0.0h to unused ds.y. */
int inference_cuda_quantize_q8_1_launch(const inference_cuda_quantize_q8_1_args *args, void *stream,
                                        int *out_stage);

/* In-house IEEE scale-consistent q8_1 quantizer (FIFI_CUDA_Q8_1_ROUNDED=1; ds.y = +0.0h). */
int inference_cuda_quantize_q8_1_rounded_launch(const inference_cuda_quantize_q8_1_args *args,
                                                void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_QUANTIZE_Q8_1_H */
