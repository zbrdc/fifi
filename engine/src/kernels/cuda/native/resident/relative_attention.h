/* One queued F32 relative-attention decode step on an explicit stream. */
#ifndef INFERENCE_CUDA_RESIDENT_RELATIVE_ATTENTION_H
#define INFERENCE_CUDA_RESIDENT_RELATIVE_ATTENTION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INFERENCE_CUDA_RELATIVE_KV_F32 0
#define INFERENCE_CUDA_RELATIVE_KV_F16 1
#define INFERENCE_CUDA_RELATIVE_KV_INT8 2
#define INFERENCE_CUDA_RELATIVE_MAX_SPLITS 128
/* Host-side capacity threshold above which callers dispatch split-K decode. */
#define INFERENCE_CUDA_RELATIVE_SPLIT_MIN_COUNT 128
#define INFERENCE_CUDA_RELATIVE_SPLIT_FLOATS (2 + 128)

typedef struct inference_cuda_relative_attention_args {
    /* The first four ranges are written and must be disjoint from every
     * other range. The step position is read on the device. */
    float *out;
    void *keys;
    void *values;
    int *status;
    const float *q;
    const float *k;
    const float *v;
    const float *relative;
    const float *table;
    const float *sinks;
    const float *gates;
    const int *pos;
    int query_heads;
    int kv_heads;
    int relative_dims;
    int relative_extent;
    int capacity;
    int kv_format;
    uint64_t hadamard_sign_seed;
} inference_cuda_relative_attention_args;

int inference_cuda_relative_attention_launch(
    const inference_cuda_relative_attention_args *args, void *stream, int *out_stage);

/* Split-K decode launch: uses `split_scratch` (`query_heads * splits * 130 * 4` bytes)
 * to parallelize K/V scans across SMs for both local-window and long-context rings,
 * then merges partials into `out`. */
int inference_cuda_relative_attention_split_launch(
    const inference_cuda_relative_attention_args *args, float *split_scratch,
    int splits, void *stream, int *out_stage);

/* Reads one certified, immutable pre-tile ring, then commits on the same stream.
 * Output and status are packed. Initialize status before optional query prep;
 * either prep or attention can mark the tile invalid. Strides are in 32-bit
 * words: input for K/V/position, query for Q/relative, side for sinks/gates;
 * zero means tightly packed per plane. Positions must match first + row.
 * No graph replay. */
int inference_cuda_relative_attention_tile_launch(
    const inference_cuda_relative_attention_args *args, int first, int count,
    int input_stride, int query_stride, int side_stride, void *stream, int *out_stage);

/* Each side row packs raw Q, relative coefficients, sinks, then gates. Scale
 * and clip the first two planes in place; OR errors into the per-row status.
 * With a positive log_floor, row r sits at position first + r and its clipped
 * planes take log_query_scale (resident/log_query_scale.cuh). */
int inference_cuda_relative_attention_clip_queries(
    float *side, const float *scales, uint32_t *status, int rows, int heads,
    int dims, int gap, float q_limit, float rel_limit, int first, int log_floor,
    float log_alpha, void *stream, int *out_stage);

#ifdef __cplusplus
}
static_assert(sizeof(inference_cuda_relative_attention_args) == 128 &&
                  offsetof(inference_cuda_relative_attention_args, query_heads) == 96 &&
                  offsetof(inference_cuda_relative_attention_args, capacity) == 112 &&
                  offsetof(inference_cuda_relative_attention_args, kv_format) == 116 &&
                  offsetof(inference_cuda_relative_attention_args, hadamard_sign_seed) == 120,
              "relative attention ABI");
#endif

#endif /* INFERENCE_CUDA_RESIDENT_RELATIVE_ATTENTION_H */
