/* The sparse attention of Qwen3.8 Flash-Next QSA, per-kernel header
 * (native/resident/qsa_attn.h). Included by qsa_attn.cu and read by the Rust FFI mirror; nothing
 * else.
 *
 * m tokens at positions p0 .. p0 + m - 1 (decode: m = 1; a prefill chunk after its cache rows
 * are written). Token t at position p attends to the positions its selection names: with
 * blocks = (p + 1) / ratio and take = min(blocks, budget_blocks), the ratio positions of each of
 * chosen[t][0 .. take) (qsa_select's output), then the open tail blocks * ratio .. p. Head h
 * (n_head query heads, group = n_head / n_kv_head per kv head) reads kv head h / group:
 *
 *   s_j       = scale * (q[t][h] . k_cache[j][h / group])
 *   out[t][h] = sigmoid(gate_th) * sum_j softmax(s)_j * v_cache[j][h / group]
 *
 * q is f32 [m][n_head][256] (attn_prep's normed and rotated q), proj f32 [m][ld], projection
 * rows whose head h gate is at column h * 512 + 256 + d (attn_prep's layout), the caches fp16
 * [rows][n_kv_head][256] with position j at row j (f32 of the same shape when kv_f32 is set), out
 * f32 [m][n_head][256]. Each token's
 * positions are split over max_splits blocks per kv head; part is f32 scratch of
 * m * n_head * max_splits * 258 floats (per split a max, a sum and 256 partial values), no
 * initialization needed.
 *
 * The position of token 0 is read from the device word `pos` when it is given (a decode graph
 * replays it), else it is the launch argument pos0. Poison rule (attn_prep's): if it is negative
 * or p0 + m > rows, every output is NaN, and if a chosen block of token t is not below its
 * `blocks`, token t's output is NaN; either raises status bits 4 (OR-ed into *status when status
 * is given). No cache row outside [0, p] is read for token t.
 *
 * kv_f32 selects f32 caches: the same attention on keys and values stored in f32, so nothing is
 * rounded at the store. It stages 16 rows at a time instead of 32, to keep the same shared memory.
 * It is off (0) or on (1); any other value is refused.
 *
 * Limits: m in [1, 32768]; head size 256; n_kv_head in [1, 64] dividing n_head, group in
 * [1, 32]; rows in [1, 2^30 - 1]; ratio in [1, 64]; budget_blocks in [1, 2^24]; max_splits in
 * [1, 128]; ld >= n_head * 512; scale finite. q and the caches 16-byte aligned, the rest
 * 4-byte aligned; the written ranges (part, out, status) overlap no other range. The entry
 * enqueues two kernels on stream (not NULL) and returns INFERENCE_CUDA_INVALID_ARGUMENT
 * before any launch for a bad argument. */
#ifndef INFERENCE_CUDA_RESIDENT_QSA_ATTN_H
#define INFERENCE_CUDA_RESIDENT_QSA_ATTN_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_qsa_attn_args {
    const void *q;       /* f32 [m][n_head][256] */
    const void *proj;    /* f32 [m][ld], the gates */
    const void *k_cache; /* fp16 [rows][n_kv_head][256], f32 when kv_f32 */
    const void *v_cache; /* fp16 [rows][n_kv_head][256], f32 when kv_f32 */
    const void *chosen;  /* i32 [m][budget_blocks] */
    const void *pos;     /* device i32 position of token 0, or NULL for pos0 */
    void *part;          /* f32 [m][n_head][max_splits][258] */
    void *out;           /* f32 [m][n_head][256] */
    void *status;        /* device i32, or NULL */
    int ld;
    int n_head;
    int n_kv_head;
    int rows;
    int ratio;
    int budget_blocks;
    int max_splits;
    int pos0;
    float scale;
    int m;
    int kv_f32; /* 1: the caches are f32 */
} inference_cuda_qsa_attn_args;

int inference_cuda_qsa_attn_launch(const inference_cuda_qsa_attn_args *args, void *stream,
                                   int *out_stage);

/* The two-zone donor/consumer variant (#644, S3). A consumer query row reads its own K/V from
 * `k_own`/`v_own` [own_rows][n_kv_head][256] with its `sink` leading rows pinned and a ring of
 * `ring` cells at rows sink + (p - sink) % ring, and long-range K/V from `k_donor`/`v_donor`
 * [donor_rows][n_kv_head][256] at the positions named by `chosen` [m][budget_blocks]. The own
 * zone covers [0, pinned) and [first, row] with pinned = min(sink, row + 1) and
 * first = max(row + 1 - window, pinned); the donor zone covers [sink, row - window].
 * part and part_donor hold the split partials in [0]=max, [1]=l, [2..258)=acc format; donor_out
 * [m][n_head][258] holds [0..256)=normalized donor output, [256]=log-sum-exp, [257]=sum.
 *
 * m_k [N][N] and m_v_packed [n_kv_head][N][256] (N = n_kv_head * 256) are the adapter's
 * cross-head maps. The six residual weight arrays follow the shapes of the stage-2 host
 * reference Adapter: dynq_w1, dynq_w3, dyno_w1, dyno_wq are [n_head][256][rank], and dynq_w2,
 * dyno_w2 are [n_head][rank][256]. rank == 0 leaves the residual out. use_adapter == 0 scores
 * the donor zone with raw q and skips the output map and residual; use_adapter == 1 applies
 * them once S3d lands, and poisons in the staged S3b/S3c kernel.
 *
 * The limits of inference_cuda_qsa_attn_args apply. q, k_own, v_own, k_donor and v_donor are
 * 16-byte aligned, as are m_k, m_v_packed and the six residual weights. part, part_donor,
 * donor_out and out are written ranges, and status is written when present; none may overlap
 * another written range or any read range. The poison rule differs: a negative first position,
 * or a chosen block not below donor_rows / ratio, makes that token's output NaN and raises
 * status bits 4. The consumer plane is a ring, so there is no own-plane row bound
 * p0 + m <= rows. `qsa_donor_launch` refuses `use_adapter != 0` until S3d and has no executor
 * caller yet. */
typedef struct inference_cuda_qsa_donor_args {
    const void *q;         /* f32 [m][n_head][256] */
    const void *proj;      /* f32 [m][ld], the gates */
    const void *k_own;     /* consumer plane [sink + ring][n_kv_head][256] */
    const void *v_own;     /* consumer plane [sink + ring][n_kv_head][256] */
    const void *k_donor;   /* donor plane [donor_rows][n_kv_head][256] */
    const void *v_donor;   /* donor plane [donor_rows][n_kv_head][256] */
    const void *chosen;    /* i32 [m][budget_blocks] over the donor cache */
    const void *pos;       /* device i32 position of token 0, or NULL for pos0 */
    void *part;            /* f32 [m][n_head][max_splits][258] */
    void *part_donor;      /* f32 [m][n_head][max_splits][258] */
    void *donor_out;       /* f32 [m][n_head][258] */
    void *out;             /* f32 [m][n_head][256] */
    void *status;          /* device i32, or NULL */
    const void *m_k;       /* f32 [N][N] */
    const void *m_v_packed;/* f32 [n_kv_head][N][256], packed per kv head */
    const void *dynq_w1;   /* f32 [n_head][256][rank] */
    const void *dynq_w3;   /* f32 [n_head][256][rank] */
    const void *dynq_w2;   /* f32 [n_head][rank][256] */
    const void *dyno_w1;   /* f32 [n_head][256][rank] */
    const void *dyno_wq;   /* f32 [n_head][256][rank] */
    const void *dyno_w2;   /* f32 [n_head][rank][256] */
    int ld;
    int n_head;
    int n_kv_head;
    int own_rows;
    int donor_rows;
    int ratio;
    int budget_blocks;
    int max_splits;
    int pos0;
    int window;
    int sink;
    int ring;
    int rank;
    int m;
    int kv_f32;
    float scale;
    int use_adapter;
} inference_cuda_qsa_donor_args;

int inference_cuda_qsa_donor_launch(const inference_cuda_qsa_donor_args *args, void *stream,
                                    int *out_stage);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <cstddef>
static_assert(sizeof(inference_cuda_qsa_attn_args) == 120 &&
                  offsetof(inference_cuda_qsa_attn_args, status) == 64 &&
                  offsetof(inference_cuda_qsa_attn_args, ld) == 72 &&
                  offsetof(inference_cuda_qsa_attn_args, pos0) == 100 &&
                  offsetof(inference_cuda_qsa_attn_args, scale) == 104 &&
                  offsetof(inference_cuda_qsa_attn_args, m) == 108 &&
                  offsetof(inference_cuda_qsa_attn_args, kv_f32) == 112,
              "inference_cuda_qsa_attn_args layout");
static_assert(sizeof(inference_cuda_qsa_donor_args) == 240 &&
                  offsetof(inference_cuda_qsa_donor_args, status) == 96 &&
                  offsetof(inference_cuda_qsa_donor_args, ld) == 168 &&
                  offsetof(inference_cuda_qsa_donor_args, pos0) == 200 &&
                  offsetof(inference_cuda_qsa_donor_args, scale) == 228 &&
                  offsetof(inference_cuda_qsa_donor_args, use_adapter) == 232,
              "inference_cuda_qsa_donor_args layout");
#endif

#endif
