/* Qualification only: five ids, five log probabilities, and a status word. */
#ifndef INFERENCE_CUDA_TOP_LOGITS_H
#define INFERENCE_CUDA_TOP_LOGITS_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct inference_cuda_top_logits_args {
    void *out; /* 44 bytes: u32 ids[5], f32 logprobs[5], u32 status */
    const void *x; /* f32 [n] */
    int n;
} inference_cuda_top_logits_args;
#ifdef __cplusplus
static_assert(sizeof(inference_cuda_top_logits_args) == 24 &&
              offsetof(inference_cuda_top_logits_args, n) == 16, "layout");
#endif
int inference_cuda_top_logits_launch(const inference_cuda_top_logits_args *args,
                                    void *stream, int *out_stage);

/* Compact row score: u32 top_id[5], f32 top_logprob[5], f32 summary[3] (selected, entropy,
 * margin), u32 count, u32 status. 60 bytes. */
typedef struct inference_cuda_row_score_args {
    void *out;
    const void *x;
    int n;
    int selected;
} inference_cuda_row_score_args;
#ifdef __cplusplus
static_assert(sizeof(inference_cuda_row_score_args) == 24 &&
              offsetof(inference_cuda_row_score_args, selected) == 20, "row score layout");
#endif
int inference_cuda_row_score_launch(const inference_cuda_row_score_args *args,
                                    void *stream, int *out_stage);

#define INFERENCE_CUDA_ROW_SCORE_BATCH_MAX 64

/* Batched compact row score: `count` contiguous rows (stride `row_stride >= n` floats) reduced in
 * parallel (one CTA per row) into `count` contiguous 60-byte records. Selected ids ride by value
 * in CUDA kernel constant memory, avoiding any H2D upload or extra device buffer. */
typedef struct inference_cuda_row_score_batch_args {
    void *out;
    const void *x;
    int n;
    int row_stride;
    int count;
    int pad;
    unsigned selected[INFERENCE_CUDA_ROW_SCORE_BATCH_MAX];
} inference_cuda_row_score_batch_args;
#ifdef __cplusplus
static_assert(sizeof(inference_cuda_row_score_batch_args) == 32 + 4 * INFERENCE_CUDA_ROW_SCORE_BATCH_MAX &&
              offsetof(inference_cuda_row_score_batch_args, selected) == 32,
              "row score batch layout");
#endif
int inference_cuda_row_score_batch_launch(const inference_cuda_row_score_batch_args *args,
                                          void *stream, int *out_stage);

#define INFERENCE_CUDA_ROW_SCORE_ACCUM_BYTES 80
#define INFERENCE_CUDA_ROW_SCORE_TILE_FIRST 1u
#define INFERENCE_CUDA_ROW_SCORE_TILE_LAST 2u

/* Vocab-tiled online batched compact row score: reduces one `[count, tile_n]` vocabulary slice at
 * global column `vocab_offset` into `count * 80` bytes of FP64 running statistics (`accum`), and
 * writes the final `count * 60`-byte `RowScore` records to `out` when `TILE_LAST` is set. */
typedef struct inference_cuda_row_score_batch_tile_args {
    void *out;
    void *accum;
    const void *x;
    int tile_n;
    int row_stride;
    int count;
    int vocab_offset;
    int total_vocab;
    unsigned flags;
    unsigned selected[INFERENCE_CUDA_ROW_SCORE_BATCH_MAX];
} inference_cuda_row_score_batch_tile_args;
#ifdef __cplusplus
static_assert(sizeof(inference_cuda_row_score_batch_tile_args) ==
                      48 + 4 * INFERENCE_CUDA_ROW_SCORE_BATCH_MAX &&
                  offsetof(inference_cuda_row_score_batch_tile_args, selected) == 48,
              "row score batch tile layout");
#endif
int inference_cuda_row_score_batch_tile_launch(
    const inference_cuda_row_score_batch_tile_args *args, void *stream, int *out_stage);
#ifdef __cplusplus
}
#endif
#endif
