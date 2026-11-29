/* Shared F32 row operations. Launch-only on an explicit non-NULL stream.
 * All pointers are four-byte aligned and sized for the active contiguous extents.
 * Output and flag share no bytes with each other or any input; read-only inputs
 * may overlap. Caller initializes flag once and retains owners until completion.
 * Numeric failures write zero and OR mask1; invalid gather IDs write a zero row
 * and OR PREFILL_STATUS_BOUND_VIOLATION. Neither operation clears earlier bits.
 * Unfused, no BF16 conversion occurs here: use the shared row_scale publication entry.
 * The multiply alone rounds to BF16 when fused_publish is set.
 */
#ifndef INFERENCE_CUDA_PREFILL_ROW_OPS_H
#define INFERENCE_CUDA_PREFILL_ROW_OPS_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_row_unary_args {
    const float *x;
    size_t x_bytes;
    float *out;
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t columns;
} inference_cuda_row_unary_args;

typedef struct inference_cuda_row_mul_args {
    const float *x;
    size_t x_bytes;
    const float *rhs;
    size_t rhs_bytes;
    float *out;
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t columns;
    size_t rhs_columns;  /* exactly1 (per-row broadcast) or columns */
    /* Producer-fusion arm: 1 stores the bf16 roundtrip of each product the
     * separate publish kernel would apply; 0 stores the product as before. */
    uint32_t fused_publish;
} inference_cuda_row_mul_args;

typedef struct inference_cuda_row_gather_args {
    const float *x;
    size_t x_bytes;
    const int32_t *indices;
    size_t indices_bytes;
    float *out;
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t columns;
    size_t source_rows;
} inference_cuda_row_gather_args;

typedef struct inference_cuda_row_rank_sum_args {
    const float *x;  /* [rows][rank][columns], original selected-rank order */
    size_t x_bytes;
    float *out;     /* [rows][columns] */
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t columns;
    size_t rank;    /* 1..32; ONE F32 sum, no intermediate BF16 rounding */
} inference_cuda_row_rank_sum_args;

/* Gate and up are concatenated per routed row. When expert_ids is non-NULL,
 * scales holds n_experts per-expert values indexed by expert_ids[row]. */
typedef struct inference_cuda_row_clipped_expert_args {
    const float *x;
    size_t x_bytes;
    const float *scales;
    size_t scales_bytes;
    float *out;
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t middle;
    float gate_cap;
    float up_cap;
    const int32_t *expert_ids;
    size_t expert_ids_bytes;
    size_t n_experts;
} inference_cuda_row_clipped_expert_args;

/* The inverse IDs (optional; NULL reads x in contiguous token-slot order) and
 * weights are indexed by original token and route rank. When expert_ids is
 * non-NULL, scales holds n_experts per-expert values indexed by expert_ids[slot]. */
typedef struct inference_cuda_row_indexed_rank_sum_args {
    const float *x;
    size_t x_bytes;
    const int32_t *inverse_ids;
    size_t inverse_ids_bytes;
    const float *scales;
    size_t scales_bytes;
    const float *weights;
    size_t weights_bytes;
    float *out;
    size_t out_bytes;
    unsigned *flag;
    size_t flag_bytes;
    size_t rows;
    size_t columns;
    size_t rank;
    const int32_t *expert_ids;
    size_t expert_ids_bytes;
    size_t n_experts;
} inference_cuda_row_indexed_rank_sum_args;

int inference_cuda_row_clipped_expert_launch(const inference_cuda_row_clipped_expert_args *args,
                                             void *stream, int *out_stage);
int inference_cuda_row_indexed_rank_sum_launch(const inference_cuda_row_indexed_rank_sum_args *args,
                                               void *stream, int *out_stage);

int inference_cuda_row_sigmoid_launch(const inference_cuda_row_unary_args *args,
                                      void *stream, int *out_stage);
int inference_cuda_row_mul_launch(const inference_cuda_row_mul_args *args,
                                  void *stream, int *out_stage);
int inference_cuda_row_gather_launch(const inference_cuda_row_gather_args *args,
                                     void *stream, int *out_stage);
int inference_cuda_row_rank_sum_launch(const inference_cuda_row_rank_sum_args *args,
                                       void *stream, int *out_stage);

#ifdef __cplusplus
}
#define ROW_OPS_ASSERT static_assert
#else
#define ROW_OPS_ASSERT _Static_assert
#endif
ROW_OPS_ASSERT(sizeof(inference_cuda_row_unary_args) == 64 &&
               offsetof(inference_cuda_row_unary_args, flag) == 32 &&
               offsetof(inference_cuda_row_unary_args, columns) == 56, "row unary layout");
ROW_OPS_ASSERT(sizeof(inference_cuda_row_mul_args) == 96 &&
               offsetof(inference_cuda_row_mul_args, flag) == 48 &&
               offsetof(inference_cuda_row_mul_args, rhs_columns) == 80 &&
               offsetof(inference_cuda_row_mul_args, fused_publish) == 88, "row multiply layout");
ROW_OPS_ASSERT(sizeof(inference_cuda_row_gather_args) == 88 &&
               offsetof(inference_cuda_row_gather_args, indices) == 16 &&
               offsetof(inference_cuda_row_gather_args, source_rows) == 80, "row gather layout");
ROW_OPS_ASSERT(sizeof(inference_cuda_row_rank_sum_args) == 72 &&
               offsetof(inference_cuda_row_rank_sum_args, rank) == 64, "row rank sum layout");
ROW_OPS_ASSERT(sizeof(inference_cuda_row_clipped_expert_args) == 112 &&
               offsetof(inference_cuda_row_clipped_expert_args, gate_cap) == 80 &&
               offsetof(inference_cuda_row_clipped_expert_args, expert_ids) == 88 &&
               offsetof(inference_cuda_row_clipped_expert_args, n_experts) == 104,
               "clipped expert activation layout");
ROW_OPS_ASSERT(sizeof(inference_cuda_row_indexed_rank_sum_args) == 144 &&
               offsetof(inference_cuda_row_indexed_rank_sum_args, rank) == 112 &&
               offsetof(inference_cuda_row_indexed_rank_sum_args, expert_ids) == 120 &&
               offsetof(inference_cuda_row_indexed_rank_sum_args, n_experts) == 136,
               "indexed rank sum layout");
#undef ROW_OPS_ASSERT
#endif
