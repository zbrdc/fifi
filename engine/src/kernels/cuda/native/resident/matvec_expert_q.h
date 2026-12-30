/*
 * Launch entry of the in-house routed-expert q8_1 matvec for fifteen native GGUF weight formats:
 * Q3_K (11), Q4_K (12), Q5_0 (6), Q6_K (14), Q8_0 (8), IQ4_NL (20), Q2_0 (42), IQ1_S (19),
 * IQ1_M (29), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18), IQ3_S (21), and IQ4_XS (23).
 * One launch covers 1..32 active expert slots; per-slot expert ids are read on the device when the
 * kernel runs, and an out-of-range id writes the quiet NaN 0x7fc00000 to that slot's rows without
 * reading weights. Launch-only: nothing here allocates, copies, or synchronizes.
 *
 * The seven codebook formats that need device lookup tables (IQ1_S and IQ1_M sharing one 8 KiB
 * grid, plus IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) read a caller-owned read-only device table
 * buffer passed through `args->table` (no constant-bank or per-TU static device arrays). The
 * remaining eight formats (including Q3_K and IQ4_XS) expect `table == NULL` and
 * `table_bytes == 0`.
 */
#ifndef INFERENCE_CUDA_RESIDENT_MATVEC_EXPERT_Q_H
#define INFERENCE_CUDA_RESIDENT_MATVEC_EXPERT_Q_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_matvec_expert_q_args {
    int type;            /* GGUF type id: 6, 8, 11, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42 */
    int k;               /* positive multiple of the type's block size */
    int rows;            /* any positive row count */
    int n_expert;        /* >= 1 */
    int n_used;          /* 1..32, <= n_expert */
    int x_per_slot;      /* 0: one shared activation row, 1: one row per used slot */
    int y_slot_stride;   /* elements between slots, >= rows */
    int reserved;        /* must be zero */
    const void *w_stack; /* native blocks [n_expert][rows][k / block_size], 4-byte aligned */
    const void *ids;     /* device i32 [n_used], 4-byte aligned */
    const void *x_q8;    /* block_q8_1 rows (36 B per 32 values), 4-byte aligned */
    float *y;            /* f32 out [n_used][y_slot_stride], 4-byte aligned */
    const void *glu_gate;/* NULL, or gate stack (same layout as w_stack; x_per_slot must be 0) */
    const void *table;   /* device lookup table for IQ1_S / IQ1_M / IQ2_* / IQ3_*; NULL otherwise */
    const void *out_slots; /* NULL (slot s -> rank s), or device i32 [n_used] mapping each
                              launched slot s to its output/input rank in [0, y_slots) */
    size_t y_slots;        /* 0 when out_slots is NULL; else total rank capacity in y/x */
} inference_cuda_matvec_expert_q_args;

#ifdef __cplusplus
static_assert(
    sizeof(inference_cuda_matvec_expert_q_args) == 96 &&
        offsetof(inference_cuda_matvec_expert_q_args, type) == 0 &&
        offsetof(inference_cuda_matvec_expert_q_args, k) == 4 &&
        offsetof(inference_cuda_matvec_expert_q_args, rows) == 8 &&
        offsetof(inference_cuda_matvec_expert_q_args, n_expert) == 12 &&
        offsetof(inference_cuda_matvec_expert_q_args, n_used) == 16 &&
        offsetof(inference_cuda_matvec_expert_q_args, x_per_slot) == 20 &&
        offsetof(inference_cuda_matvec_expert_q_args, y_slot_stride) == 24 &&
        offsetof(inference_cuda_matvec_expert_q_args, reserved) == 28 &&
        offsetof(inference_cuda_matvec_expert_q_args, w_stack) == 32 &&
        offsetof(inference_cuda_matvec_expert_q_args, ids) == 40 &&
        offsetof(inference_cuda_matvec_expert_q_args, x_q8) == 48 &&
        offsetof(inference_cuda_matvec_expert_q_args, y) == 56 &&
        offsetof(inference_cuda_matvec_expert_q_args, glu_gate) == 64 &&
        offsetof(inference_cuda_matvec_expert_q_args, table) == 72 &&
        offsetof(inference_cuda_matvec_expert_q_args, out_slots) == 80 &&
        offsetof(inference_cuda_matvec_expert_q_args, y_slots) == 88,
    "inference_cuda_matvec_expert_q_args layout");
#else
_Static_assert(
    sizeof(inference_cuda_matvec_expert_q_args) == 96 &&
        offsetof(inference_cuda_matvec_expert_q_args, type) == 0 &&
        offsetof(inference_cuda_matvec_expert_q_args, k) == 4 &&
        offsetof(inference_cuda_matvec_expert_q_args, rows) == 8 &&
        offsetof(inference_cuda_matvec_expert_q_args, n_expert) == 12 &&
        offsetof(inference_cuda_matvec_expert_q_args, n_used) == 16 &&
        offsetof(inference_cuda_matvec_expert_q_args, x_per_slot) == 20 &&
        offsetof(inference_cuda_matvec_expert_q_args, y_slot_stride) == 24 &&
        offsetof(inference_cuda_matvec_expert_q_args, reserved) == 28 &&
        offsetof(inference_cuda_matvec_expert_q_args, w_stack) == 32 &&
        offsetof(inference_cuda_matvec_expert_q_args, ids) == 40 &&
        offsetof(inference_cuda_matvec_expert_q_args, x_q8) == 48 &&
        offsetof(inference_cuda_matvec_expert_q_args, y) == 56 &&
        offsetof(inference_cuda_matvec_expert_q_args, glu_gate) == 64 &&
        offsetof(inference_cuda_matvec_expert_q_args, table) == 72 &&
        offsetof(inference_cuda_matvec_expert_q_args, out_slots) == 80 &&
        offsetof(inference_cuda_matvec_expert_q_args, y_slots) == 88,
    "inference_cuda_matvec_expert_q_args layout");
#endif

/* One launch on stream (must not be NULL): slot s writes y[s * y_slot_stride .. + rows) from
 * expert ids[s] and activation row (s if x_per_slot else 0). With glu_gate non-NULL (x_per_slot 0
 * only), each output is up * silu(gate) with w_stack as the up stack. `x_row_bytes` is the byte
 * stride between activation rows (4-byte aligned, >= (k / 32) * 36). Returns
 * INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call on a bad argument, else the launch status. */
int inference_cuda_matvec_expert_q_launch(const inference_cuda_matvec_expert_q_args *args,
                                          size_t table_bytes, size_t x_row_bytes,
                                          void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_MATVEC_EXPERT_Q_H */
