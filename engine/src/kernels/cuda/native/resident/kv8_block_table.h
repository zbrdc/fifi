/*
 * Honeycomb block-table KV8 kernels (native/resident/kv8_block_table.h).
 *
 * Separate translation unit from attn_decode_q8.cu and kv8_append.cu so resident
 * contiguous kernels keep their exact register allocation and ABI untouched.
 *
 * Physical KV8 slab layout (shared across all sequences for one layer):
 *   k_codes, v_codes     int8 [n_kv_head][total_blocks * block_tokens][head_dim]
 *   k_scales, v_scales   fp16 [n_kv_head][total_blocks * block_tokens][head_dim / 32]
 *
 * Block size defaults to INFERENCE_CUDA_KV8_BT_BLOCK_TOKENS = 128 (aligned with
 * SessionParkStore::BLOCK_TOKENS and an exact multiple of the 64-key decode tile).
 * Callers may pass block_tokens in {16, 32, 64, 128, 256} in every launch struct.
 * Block 0 (INFERENCE_CUDA_KV8_BT_NULL_BLOCK) is permanently reserved as unmapped;
 * any read or write resolving block 0 or block >= total_blocks is refused on device:
 *   - append/chunk writes nothing for that row and ORs mask 4 into its status word
 *   - decode poisons that row's output with NaN without affecting other rows.
 *
 * Every entry enqueues on stream (never NULL), never synchronizes, and returns
 * INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call on malformed host arguments.
 * All multi-row entries read pos / kv_len / block_table entries on device, so a
 * single captured CUDA Graph serves across steps and in-place block_table updates.
 */
#ifndef INFERENCE_CUDA_RESIDENT_KV8_BLOCK_TABLE_H
#define INFERENCE_CUDA_RESIDENT_KV8_BLOCK_TABLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INFERENCE_CUDA_KV8_BT_BLOCK_TOKENS 128
#define INFERENCE_CUDA_KV8_BT_MIN_BLOCK_TOKENS 16
#define INFERENCE_CUDA_KV8_BT_MAX_BLOCK_TOKENS 256
#define INFERENCE_CUDA_KV8_BT_NULL_BLOCK 0u
#define INFERENCE_CUDA_KV8_BT_MAX_ROWS 256
#define INFERENCE_CUDA_KV8_BT_LAYOUT_HEAD_MAJOR 0
#define INFERENCE_CUDA_KV8_BT_LAYOUT_BLOCK_MAJOR 1

/* Per-sequence descriptor for batched block-table operations (32 bytes, 8-aligned). */
typedef struct inference_cuda_kv8_bt_row {
    const void *block_table; /* device uint32_t[max_blocks], 4-aligned */
    void *step;              /* 32-byte StepParams (pos @ 4, kv_len @ 8, status @ 16) */
    int max_blocks;          /* entries in block_table (>= 1) */
    int reserved;            /* must be 0 */
} inference_cuda_kv8_bt_row;

/* Prefill chunk append: t rows at host base logical position pos0 via device block_table. */
typedef struct inference_cuda_kv8_bt_chunk_args {
    const void *k;           /* f32 [t][n_kv_head][head_dim] */
    const void *v;           /* f32 [t][n_kv_head][head_dim] */
    void *k_codes;           /* int8 [n_kv_head][total_blocks * block_tokens][head_dim] */
    void *k_scales;          /* fp16 [n_kv_head][total_blocks * block_tokens][head_dim / 32] */
    void *v_codes;
    void *v_scales;
    const void *block_table; /* device uint32_t[max_blocks], 4-aligned */
    void *status;            /* device i32: receives mask 4 on unmapped/OOB block */
    int pos0;                /* logical position of token 0 (>= 0) */
    int t;                   /* rows, 1..65535 */
    int n_kv_head;           /* 1..64 */
    int head_dim;            /* multiple of 32, 32..1024 */
    int total_blocks;        /* mapped physical pool blocks including reserved block 0 (>= 2) */
    int max_blocks;          /* entries in block_table (>= 1) */
    int code_scale;          /* 1 = stored half, 2 = unrounded f32 */
    int layout_mode;         /* 0 = HeadMajor, 1 = BlockMajor */
    int code_stride_blocks;  /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int scale_stride_blocks; /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int block_tokens;        /* 16, 32, 64, 128, or 256 */
    int reserved;            /* must be 0 */
} inference_cuda_kv8_bt_chunk_args;

/* Batched multi-row decode append: n sequences sharing one physical layer slab. */
typedef struct inference_cuda_kv8_bt_append_multi_args {
    const void *k;           /* f32 [n][n_kv_head][head_dim] */
    const void *v;           /* f32 [n][n_kv_head][head_dim] */
    void *k_codes;           /* int8 slab plane */
    void *k_scales;          /* fp16 slab plane */
    void *v_codes;
    void *v_scales;
    const inference_cuda_kv8_bt_row *rows; /* device [n], 8-aligned */
    int n;                   /* sequences, 1..256 */
    int n_kv_head;           /* 1..64 */
    int head_dim;            /* multiple of 32, 32..1024 */
    int total_blocks;        /* mapped physical pool blocks including reserved block 0 (>= 2) */
    int code_scale;          /* 1 = stored half, 2 = unrounded f32 */
    int layout_mode;         /* 0 = HeadMajor, 1 = BlockMajor */
    int code_stride_blocks;  /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int scale_stride_blocks; /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int block_tokens;        /* 16, 32, 64, 128, or 256 */
    int reserved;            /* must be 0 */
} inference_cuda_kv8_bt_append_multi_args;

/* Batched multi-row split-KV decode attention over a shared physical layer slab. */
typedef struct inference_cuda_kv8_bt_decode_multi_args {
    const void *q;           /* f32 [n][n_head][head_dim], 16-aligned */
    const void *proj;        /* NULL or f32 [n][ld], 4-aligned */
    const void *k_codes;     /* int8 slab plane */
    const void *k_scales;    /* fp16 slab plane */
    const void *v_codes;
    const void *v_scales;
    const inference_cuda_kv8_bt_row *rows; /* device [n], 8-aligned */
    void *part;              /* f32 scratch: n * n_head * max_splits * (2 + head_dim), 16-aligned */
    void *out;               /* f32 [n][n_head * head_dim], 4-aligned */
    int n;                   /* sequences, 1..256 */
    int ld;                  /* proj row stride (>= n_head * 2 * head_dim when proj != NULL) */
    int n_head;              /* 4 * n_kv_head, 8 * n_kv_head, or 16 * n_kv_head (D=128) */
    int n_kv_head;           /* 1..64 */
    int head_dim;            /* 128 (G=4,8,16); 256 (G=4,8); 512 (G=4) */
    int total_blocks;        /* mapped physical pool blocks including reserved block 0 (>= 2) */
    int max_splits;          /* 1..128 */
    int min_keys;            /* multiple of 64, 64..2^20 */
    int window;              /* 0 = full linear prefix, >0 = last window keys */
    float scale;             /* finite, (0, 1e30) */
    int layout_mode;         /* 0 = HeadMajor, 1 = BlockMajor */
    int code_stride_blocks;  /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int scale_stride_blocks; /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int block_tokens;        /* 16, 32, 64, 128, or 256 */
} inference_cuda_kv8_bt_decode_multi_args;

/* Two-stage shared-prefix cascade decode attention over a shared physical layer slab.
 * Reads the shared prefix [0, shared_prefix_tokens) once per CTA group of up to 4 sequences
 * via reused SMEM KV8 tiles, then scores private suffixes [shared_prefix_tokens, kv_len)
 * and combines all splits using the exact same attn_split_reduce path. */
typedef struct inference_cuda_kv8_bt_cascade_decode_multi_args {
    inference_cuda_kv8_bt_decode_multi_args base;
    int shared_prefix_tokens; /* >= block_tokens, multiple of block_tokens */
    int reserved;             /* must be 0 */
} inference_cuda_kv8_bt_cascade_decode_multi_args;

/* Device-to-device copy of a partial or full physical block across all heads and 4 planes. */
typedef struct inference_cuda_kv8_bt_copy_block_args {
    void *k_codes;
    void *k_scales;
    void *v_codes;
    void *v_scales;
    int n_kv_head;           /* 1..64 */
    int head_dim;            /* multiple of 32, 32..1024 */
    int total_blocks;        /* mapped physical pool blocks including reserved block 0 (>= 3) */
    int src_block;           /* 1..total_blocks - 1 */
    int dst_block;           /* 1..total_blocks - 1, != src_block */
    int valid_tokens;        /* 1..block_tokens */
    int layout_mode;         /* 0 = HeadMajor, 1 = BlockMajor */
    int code_stride_blocks;  /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int scale_stride_blocks; /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int block_tokens;        /* 16, 32, 64, 128, or 256 */
} inference_cuda_kv8_bt_copy_block_args;

/* Causal multi-row prefill attention over a shared physical block pool via device block_table. */
typedef struct inference_cuda_kv8_bt_prefill_args {
    const void *q;           /* f32 [m][n_head][head_dim], 16-aligned */
    const void *proj;        /* NULL or f32 [m][ld], 4-aligned (sigmoid gate on output) */
    const void *k_codes;     /* int8 slab plane */
    const void *k_scales;    /* fp16 slab plane */
    const void *v_codes;
    const void *v_scales;
    const void *block_table; /* device uint32_t[max_blocks], 4-aligned */
    void *out;               /* f32 [m][n_head * head_dim], 4-aligned */
    int pos0;                /* logical position of query row 0 (>= 0); row r sees 0..pos0+r+1 */
    int m;                   /* query rows, 1..65535 */
    int ld;                  /* proj row stride (>= n_head * 2 * head_dim when proj != NULL) */
    int n_head;              /* 4 * n_kv_head, 8 * n_kv_head, or 16 * n_kv_head (D=128) */
    int n_kv_head;           /* 1..64 */
    int head_dim;            /* 128 (G=4,8,16); 256 (G=4,8); 512 (G=4) */
    int total_blocks;        /* mapped physical pool blocks including reserved block 0 (>= 2) */
    int max_blocks;          /* entries in block_table (>= 1) */
    int window;              /* 0 = full causal prefix, >0 = last window keys */
    float scale;             /* finite, (0, 1e30) */
    int layout_mode;         /* 0 = HeadMajor, 1 = BlockMajor */
    int code_stride_blocks;  /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int scale_stride_blocks; /* HeadMajor: >= total_blocks; BlockMajor: == total_blocks */
    int block_tokens;        /* 16, 32, 64, 128, or 256 */
} inference_cuda_kv8_bt_prefill_args;

#ifdef __cplusplus
static_assert(sizeof(inference_cuda_kv8_bt_row) == 24 &&
                  offsetof(inference_cuda_kv8_bt_row, step) == 8 &&
                  offsetof(inference_cuda_kv8_bt_row, max_blocks) == 16,
              "inference_cuda_kv8_bt_row layout");
static_assert(sizeof(inference_cuda_kv8_bt_chunk_args) == 112 &&
                  offsetof(inference_cuda_kv8_bt_chunk_args, block_table) == 48 &&
                  offsetof(inference_cuda_kv8_bt_chunk_args, pos0) == 64 &&
                  offsetof(inference_cuda_kv8_bt_chunk_args, layout_mode) == 92 &&
                  offsetof(inference_cuda_kv8_bt_chunk_args, block_tokens) == 104,
              "inference_cuda_kv8_bt_chunk_args layout");
static_assert(sizeof(inference_cuda_kv8_bt_append_multi_args) == 96 &&
                  offsetof(inference_cuda_kv8_bt_append_multi_args, rows) == 48 &&
                  offsetof(inference_cuda_kv8_bt_append_multi_args, n) == 56 &&
                  offsetof(inference_cuda_kv8_bt_append_multi_args, layout_mode) == 76 &&
                  offsetof(inference_cuda_kv8_bt_append_multi_args, block_tokens) == 88,
              "inference_cuda_kv8_bt_append_multi_args layout");
static_assert(sizeof(inference_cuda_kv8_bt_decode_multi_args) == 128 &&
                  offsetof(inference_cuda_kv8_bt_decode_multi_args, rows) == 48 &&
                  offsetof(inference_cuda_kv8_bt_decode_multi_args, n) == 72 &&
                  offsetof(inference_cuda_kv8_bt_decode_multi_args, scale) == 108 &&
                  offsetof(inference_cuda_kv8_bt_decode_multi_args, layout_mode) == 112 &&
                  offsetof(inference_cuda_kv8_bt_decode_multi_args, block_tokens) == 124,
              "inference_cuda_kv8_bt_decode_multi_args layout");
static_assert(sizeof(inference_cuda_kv8_bt_cascade_decode_multi_args) == 136 &&
                  offsetof(inference_cuda_kv8_bt_cascade_decode_multi_args, shared_prefix_tokens) ==
                      128,
              "inference_cuda_kv8_bt_cascade_decode_multi_args layout");
static_assert(sizeof(inference_cuda_kv8_bt_copy_block_args) == 72 &&
                  offsetof(inference_cuda_kv8_bt_copy_block_args, n_kv_head) == 32 &&
                  offsetof(inference_cuda_kv8_bt_copy_block_args, valid_tokens) == 52 &&
                  offsetof(inference_cuda_kv8_bt_copy_block_args, layout_mode) == 56 &&
                  offsetof(inference_cuda_kv8_bt_copy_block_args, block_tokens) == 68,
              "inference_cuda_kv8_bt_copy_block_args layout");
static_assert(sizeof(inference_cuda_kv8_bt_prefill_args) == 120 &&
                  offsetof(inference_cuda_kv8_bt_prefill_args, block_table) == 48 &&
                  offsetof(inference_cuda_kv8_bt_prefill_args, pos0) == 64 &&
                  offsetof(inference_cuda_kv8_bt_prefill_args, scale) == 100 &&
                  offsetof(inference_cuda_kv8_bt_prefill_args, layout_mode) == 104 &&
                  offsetof(inference_cuda_kv8_bt_prefill_args, block_tokens) == 116,
              "inference_cuda_kv8_bt_prefill_args layout");
#else
_Static_assert(sizeof(inference_cuda_kv8_bt_row) == 24 &&
                   offsetof(inference_cuda_kv8_bt_row, step) == 8 &&
                   offsetof(inference_cuda_kv8_bt_row, max_blocks) == 16,
               "inference_cuda_kv8_bt_row layout");
_Static_assert(sizeof(inference_cuda_kv8_bt_chunk_args) == 112 &&
                   offsetof(inference_cuda_kv8_bt_chunk_args, block_table) == 48 &&
                   offsetof(inference_cuda_kv8_bt_chunk_args, pos0) == 64 &&
                   offsetof(inference_cuda_kv8_bt_chunk_args, layout_mode) == 92 &&
                   offsetof(inference_cuda_kv8_bt_chunk_args, block_tokens) == 104,
               "inference_cuda_kv8_bt_chunk_args layout");
_Static_assert(sizeof(inference_cuda_kv8_bt_append_multi_args) == 96 &&
                   offsetof(inference_cuda_kv8_bt_append_multi_args, rows) == 48 &&
                   offsetof(inference_cuda_kv8_bt_append_multi_args, n) == 56 &&
                   offsetof(inference_cuda_kv8_bt_append_multi_args, layout_mode) == 76 &&
                   offsetof(inference_cuda_kv8_bt_append_multi_args, block_tokens) == 88,
               "inference_cuda_kv8_bt_append_multi_args layout");
_Static_assert(sizeof(inference_cuda_kv8_bt_decode_multi_args) == 128 &&
                   offsetof(inference_cuda_kv8_bt_decode_multi_args, rows) == 48 &&
                   offsetof(inference_cuda_kv8_bt_decode_multi_args, n) == 72 &&
                   offsetof(inference_cuda_kv8_bt_decode_multi_args, scale) == 108 &&
                   offsetof(inference_cuda_kv8_bt_decode_multi_args, layout_mode) == 112 &&
                   offsetof(inference_cuda_kv8_bt_decode_multi_args, block_tokens) == 124,
               "inference_cuda_kv8_bt_decode_multi_args layout");
_Static_assert(
    sizeof(inference_cuda_kv8_bt_cascade_decode_multi_args) == 136 &&
        offsetof(inference_cuda_kv8_bt_cascade_decode_multi_args, shared_prefix_tokens) == 128,
    "inference_cuda_kv8_bt_cascade_decode_multi_args layout");
_Static_assert(sizeof(inference_cuda_kv8_bt_copy_block_args) == 72 &&
                   offsetof(inference_cuda_kv8_bt_copy_block_args, n_kv_head) == 32 &&
                   offsetof(inference_cuda_kv8_bt_copy_block_args, valid_tokens) == 52 &&
                   offsetof(inference_cuda_kv8_bt_copy_block_args, layout_mode) == 56 &&
                   offsetof(inference_cuda_kv8_bt_copy_block_args, block_tokens) == 68,
               "inference_cuda_kv8_bt_copy_block_args layout");
_Static_assert(sizeof(inference_cuda_kv8_bt_prefill_args) == 120 &&
                   offsetof(inference_cuda_kv8_bt_prefill_args, block_table) == 48 &&
                   offsetof(inference_cuda_kv8_bt_prefill_args, pos0) == 64 &&
                   offsetof(inference_cuda_kv8_bt_prefill_args, scale) == 100 &&
                   offsetof(inference_cuda_kv8_bt_prefill_args, layout_mode) == 104 &&
                   offsetof(inference_cuda_kv8_bt_prefill_args, block_tokens) == 116,
               "inference_cuda_kv8_bt_prefill_args layout");
#endif

int inference_cuda_kv8_bt_chunk_launch(const inference_cuda_kv8_bt_chunk_args *args,
                                       void *stream, int *out_stage);
int inference_cuda_kv8_bt_append_multi_launch(
    const inference_cuda_kv8_bt_append_multi_args *args, void *stream, int *out_stage);
int inference_cuda_kv8_bt_decode_multi_launch(
    const inference_cuda_kv8_bt_decode_multi_args *args, void *stream, int *out_stage);
int inference_cuda_kv8_bt_cascade_decode_multi_launch(
    const inference_cuda_kv8_bt_cascade_decode_multi_args *args, void *stream, int *out_stage);
/* Runs the private-suffix stage and merges FA2-layout prefix partials with suffix partials. */
int inference_cuda_kv8_bt_cascade_suffix_combine_launch(
    const inference_cuda_kv8_bt_cascade_decode_multi_args *args, const void *prefix_part,
    int n_prefix_splits, int prefix_min_keys, void *stream, int *out_stage);
int inference_cuda_kv8_bt_copy_block_launch(
    const inference_cuda_kv8_bt_copy_block_args *args, void *stream, int *out_stage);
int inference_cuda_kv8_bt_prefill_launch(
    const inference_cuda_kv8_bt_prefill_args *args, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_KV8_BLOCK_TABLE_H */
