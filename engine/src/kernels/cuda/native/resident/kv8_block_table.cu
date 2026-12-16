/*
 * Honeycomb block-table KV8 kernels: prefill chunk append, batched multi-row decode append,
 * batched multi-row split-KV decode attention (G=4/8, D=128/256, plus G=4 D=512 for Bolt),
 * and single-launch D2D CoW tail-block copy across all KV heads and planes.
 *
 * Uses the exact frozen KV8 quantization and split-KV reduction order of kv8_append.cu and
 * attn_decode_q8.cu so block-table indirection preserves bit-exact parity while enabling
 * physical prefix sharing, CoW forks, and zero-recapture CUDA Graph replay.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/attn_split_reduce.cuh"
#include "resident/kv8_block_table.h"
#include "resident/kv_decode_primitives.cuh"
#include "resident/multi_row.h"

namespace {

using kv_decode::h2f;
using kv_decode::reduce4;
using kv_decode::reduce8;
using kv_decode::warp_max_a;
using kv_decode::warp_sum_a;

constexpr int kBlockTokens = INFERENCE_CUDA_KV8_BT_BLOCK_TOKENS;  // 128
constexpr int kBlockShift = 7;                                     // log2(128)
constexpr int kBlockMask = kBlockTokens - 1;                       // 127
constexpr uint32_t kNullBlock = INFERENCE_CUDA_KV8_BT_NULL_BLOCK;  // 0
constexpr int kStoredHalf = 1;
constexpr int kUnroundedF32 = 2;
constexpr int kQuant = 32;
constexpr int kTile = 64;
constexpr int kMaxChunk = 65535;
constexpr int kMaxKvHeads = 64;
constexpr int kMinHead = 32;
constexpr int kMaxHead = 1024;
constexpr int kMaxBlocks = (1 << 23) - 1;  // total_blocks * 128 < 2^30
constexpr int kMaxSplits = 128;
constexpr int kStatusInvalidStepState = 4;

__device__ inline float fmax_nan(float a, float b) {
    const float m = fmaxf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ inline float warp_max_nan(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ inline unsigned short quant_scale(float d) {
    return __half_as_ushort(__float2half_rn(d));
}

__device__ inline int quant_code(float x, float s) {
    if (s == 0.f) {
        return 0;
    }
    return max(-127, min(127, __float2int_rn(__fdiv_rn(x, s))));
}

__device__ inline float nan_f32() { return __int_as_float(0x7fc00000); }

__host__ __device__ inline void split_plan(int n_keys, int max_splits, int min_keys, int &chunk,
                                           int &n_active) {
    const int want = (n_keys + min_keys - 1) / min_keys;
    const int n_split = want < 1 ? 1 : (want > max_splits ? max_splits : want);
    chunk = (((n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    n_active = (n_keys + chunk - 1) / chunk;
}

// ---- Quantize + append kernels --------------------------------------------------------------

struct ChunkArgs {
    const float *k;
    const float *v;
    signed char *k_codes;
    unsigned short *k_scales;
    signed char *v_codes;
    unsigned short *v_scales;
    const uint32_t *block_table;
    int *status;
    size_t code_head_cells;
    size_t scale_head_cells;
    size_t block_stride_cells;
    int pos0, t, n_kv_head, head_dim, total_blocks, max_blocks, code_scale;
};

__global__ void kv8_bt_chunk_k(ChunkArgs a) {
    const int kvh = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const long long pos = (long long)a.pos0 + row;
    const long long lb = pos >> kBlockShift;
    const uint32_t pb =
        (pos >= 0 && lb < (long long)a.max_blocks) ? a.block_table[lb] : kNullBlock;
    if (pos < 0 || lb >= (long long)a.max_blocks || pb == kNullBlock ||
        pb >= (uint32_t)a.total_blocks) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
        }
        return;
    }
    const size_t cell = (size_t)pb * a.block_stride_cells + (size_t)(pos & kBlockMask);
    const int groups = a.head_dim / kQuant;
    const size_t in_at = ((size_t)row * a.n_kv_head + kvh) * a.head_dim + d;
    const size_t code_at = (size_t)kvh * a.code_head_cells * a.head_dim + cell * a.head_dim + d;
    const size_t scale_at = (size_t)kvh * a.scale_head_cells * groups + cell * groups + d / kQuant;
    const float kx = a.k[in_at], vx = a.v[in_at];
    const float kmax = warp_max_nan(fabsf(kx));
    const float vmax = warp_max_nan(fabsf(vx));
    const float kd = __fdiv_rn(kmax, 127.f);
    const float vd = __fdiv_rn(vmax, 127.f);
    const unsigned short ks = quant_scale(kd);
    const unsigned short vs = quant_scale(vd);
    const float kden = a.code_scale == kStoredHalf ? h2f(ks) : kd;
    const float vden = a.code_scale == kStoredHalf ? h2f(vs) : vd;
    a.k_codes[code_at] = (signed char)(ks == 0 ? 0 : quant_code(kx, kden));
    a.v_codes[code_at] = (signed char)(vs == 0 ? 0 : quant_code(vx, vden));
    if ((d & (kQuant - 1)) == 0) {
        a.k_scales[scale_at] = ks;
        a.v_scales[scale_at] = vs;
    }
}

struct AppendMultiArgs {
    const float *k;
    const float *v;
    signed char *k_codes;
    unsigned short *k_scales;
    signed char *v_codes;
    unsigned short *v_scales;
    const inference_cuda_kv8_bt_row *rows;
    size_t code_head_cells;
    size_t scale_head_cells;
    size_t block_stride_cells;
    int n, n_kv_head, head_dim, total_blocks, code_scale;
};

__global__ void kv8_bt_append_multi_k(AppendMultiArgs a) {
    const int kvh = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const inference_cuda_kv8_bt_row &row = a.rows[r];
    int *status = (int *)((char *)row.step + INFERENCE_CUDA_STEP_STATUS_OFFSET);
    const long long pos = *(const int *)((const char *)row.step + INFERENCE_CUDA_STEP_POS_OFFSET);
    const long long lb = pos >> kBlockShift;
    const uint32_t *bt = (const uint32_t *)row.block_table;
    const uint32_t pb =
        (pos >= 0 && row.max_blocks > 0 && lb < (long long)row.max_blocks && bt != nullptr)
            ? bt[lb]
            : kNullBlock;
    if (pos < 0 || row.max_blocks <= 0 || lb >= (long long)row.max_blocks || pb == kNullBlock ||
        pb >= (uint32_t)a.total_blocks) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicOr(status, kStatusInvalidStepState);
        }
        return;
    }
    const size_t cell = (size_t)pb * a.block_stride_cells + (size_t)(pos & kBlockMask);
    const int groups = a.head_dim / kQuant;
    const size_t in_at = ((size_t)r * a.n_kv_head + kvh) * a.head_dim + d;
    const size_t code_at = (size_t)kvh * a.code_head_cells * a.head_dim + cell * a.head_dim + d;
    const size_t scale_at = (size_t)kvh * a.scale_head_cells * groups + cell * groups + d / kQuant;
    const float kx = a.k[in_at], vx = a.v[in_at];
    const float kmax = warp_max_nan(fabsf(kx));
    const float vmax = warp_max_nan(fabsf(vx));
    const float kd = __fdiv_rn(kmax, 127.f);
    const float vd = __fdiv_rn(vmax, 127.f);
    const unsigned short ks = quant_scale(kd);
    const unsigned short vs = quant_scale(vd);
    const float kden = a.code_scale == kStoredHalf ? h2f(ks) : kd;
    const float vden = a.code_scale == kStoredHalf ? h2f(vs) : vd;
    a.k_codes[code_at] = (signed char)(ks == 0 ? 0 : quant_code(kx, kden));
    a.v_codes[code_at] = (signed char)(vs == 0 ? 0 : quant_code(vx, vden));
    if ((d & (kQuant - 1)) == 0) {
        a.k_scales[scale_at] = ks;
        a.v_scales[scale_at] = vs;
    }
}

// ---- CoW D2D block copy kernel --------------------------------------------------------------

struct CopyBlockArgs {
    signed char *k_codes;
    unsigned short *k_scales;
    signed char *v_codes;
    unsigned short *v_scales;
    size_t code_head_cells;
    size_t scale_head_cells;
    size_t block_stride_cells;
    int n_kv_head, head_dim, total_blocks, src_block, dst_block, valid_tokens;
};

__global__ void kv8_bt_copy_block_k(CopyBlockArgs a) {
    const int kvh = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    const size_t src_cell = (size_t)a.src_block * a.block_stride_cells + tok;
    const size_t dst_cell = (size_t)a.dst_block * a.block_stride_cells + tok;
    const size_t code_base = (size_t)kvh * a.code_head_cells * a.head_dim + d;
    a.k_codes[code_base + dst_cell * a.head_dim] = a.k_codes[code_base + src_cell * a.head_dim];
    a.v_codes[code_base + dst_cell * a.head_dim] = a.v_codes[code_base + src_cell * a.head_dim];
    if ((d & (kQuant - 1)) == 0) {
        const int groups = a.head_dim / kQuant;
        const size_t scale_base = (size_t)kvh * a.scale_head_cells * groups + (d / kQuant);
        a.k_scales[scale_base + dst_cell * groups] = a.k_scales[scale_base + src_cell * groups];
        a.v_scales[scale_base + dst_cell * groups] = a.v_scales[scale_base + src_cell * groups];
    }
}

// ---- Multi-row split-KV block-table decode attention ----------------------------------------

struct DecodeMultiArgs {
    const float *q;
    const float *proj;
    const signed char *k_codes;
    const unsigned short *k_scales;
    const signed char *v_codes;
    const unsigned short *v_scales;
    const inference_cuda_kv8_bt_row *rows;
    float *part;
    float *out;
    size_t code_head_cells;
    size_t scale_head_cells;
    size_t block_stride_cells;
    int n, ld, n_head, n_kv_head, total_blocks, max_splits, min_keys, window;
    float scale;
};

template <int D, int G>
__device__ __forceinline__ void kv8_bt_accum_v_span(const signed char *vc,
                                                    const unsigned short *vs,
                                                    const float (&s_p)[kTile][G], int j0,
                                                    int count, float (&acc_vd)[G]) {
    constexpr int kGroups = D / kQuant;
    int k = 0;
#pragma unroll 1
    for (; k + 3 < count; k += 4) {
        // Stage 4 consecutive HBM scale+code pairs before dequantizing so ptxas keeps 4x
        // memory-level parallelism in flight even when capped at 128 registers (2 blocks/SM).
        const unsigned short s0 = vs[0];
        const unsigned short s1 = vs[kGroups];
        const unsigned short s2 = vs[2 * kGroups];
        const unsigned short s3 = vs[3 * kGroups];
        const signed char c0 = vc[0];
        const signed char c1 = vc[D];
        const signed char c2 = vc[2 * D];
        const signed char c3 = vc[3 * D];
        vs += 4 * kGroups;
        vc += 4 * D;
        const float v0 = h2f(s0) * (float)c0;
        const float v1 = h2f(s1) * (float)c1;
        const float v2 = h2f(s2) * (float)c2;
        const float v3 = h2f(s3) * (float)c3;
        auto accum_one = [&](float v, int jj) {
            const float4 pa = *reinterpret_cast<const float4 *>(&s_p[jj][0]);
            acc_vd[0] = fmaf(pa.x, v, acc_vd[0]);
            acc_vd[1] = fmaf(pa.y, v, acc_vd[1]);
            acc_vd[2] = fmaf(pa.z, v, acc_vd[2]);
            acc_vd[3] = fmaf(pa.w, v, acc_vd[3]);
            if constexpr (G == 8) {
                const float4 pb = *reinterpret_cast<const float4 *>(&s_p[jj][4]);
                acc_vd[4] = fmaf(pb.x, v, acc_vd[4]);
                acc_vd[5] = fmaf(pb.y, v, acc_vd[5]);
                acc_vd[6] = fmaf(pb.z, v, acc_vd[6]);
                acc_vd[7] = fmaf(pb.w, v, acc_vd[7]);
            }
        };
        accum_one(v0, j0 + k);
        accum_one(v1, j0 + k + 1);
        accum_one(v2, j0 + k + 2);
        accum_one(v3, j0 + k + 3);
    }
    for (; k < count; ++k) {
        const float v = h2f(vs[0]) * (float)vc[0];
        vs += kGroups;
        vc += D;
        const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j0 + k][0]);
        acc_vd[0] = fmaf(pa.x, v, acc_vd[0]);
        acc_vd[1] = fmaf(pa.y, v, acc_vd[1]);
        acc_vd[2] = fmaf(pa.z, v, acc_vd[2]);
        acc_vd[3] = fmaf(pa.w, v, acc_vd[3]);
        if constexpr (G == 8) {
            const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j0 + k][4]);
            acc_vd[4] = fmaf(pb.x, v, acc_vd[4]);
            acc_vd[5] = fmaf(pb.y, v, acc_vd[5]);
            acc_vd[6] = fmaf(pb.z, v, acc_vd[6]);
            acc_vd[7] = fmaf(pb.w, v, acc_vd[7]);
        }
    }
}

template <int D, int G>
__global__ void __launch_bounds__(256) kv8_bt_decode_part_k(DecodeMultiArgs a) {
    constexpr int NCH = D / 128;              // 1 (D=128), 2 (D=256), 4 (D=512)
    constexpr int VDIMS = (D + 255) / 256;    // 1 (D=128,256), 2 (D=512)
    static_assert((G == 8 && (D == 128 || D == 256)) ||
                      (G == 4 && (D == 128 || D == 256 || D == 512)),
                  "unsupported (D, G) specialization");
    __shared__ float s_sc[G][kTile + 1];
    __shared__ __align__(16) float s_p[kTile][G];
    __shared__ float s_corr[G];

    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const inference_cuda_kv8_bt_row &rw = a.rows[t];
    const int kv_len = *(const int *)((const char *)rw.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET);
    const uint32_t *bt = (const uint32_t *)rw.block_table;
    const long long max_tokens = (long long)rw.max_blocks * kBlockTokens;
    if (kv_len < 1 || rw.max_blocks <= 0 || bt == nullptr || (long long)kv_len > max_tokens) {
        return;
    }
    const int count = a.window > 0 ? min(kv_len, a.window) : kv_len;
    const int first = kv_len - count;
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    // Scalar per-head pointers directly (avoid struct return/shared offset locals so ptxas keeps
    // 0B stack on D=128, G=8 under CUDA 13.0).
    const signed char *const k_codes_h = a.k_codes + (size_t)kvh * (a.code_head_cells * D);
    const unsigned short *const k_scales_h =
        a.k_scales + (size_t)kvh * (a.scale_head_cells * groups);
    const signed char *const v_codes_h = a.v_codes + (size_t)kvh * (a.code_head_cells * D);
    const unsigned short *const v_scales_h =
        a.v_scales + (size_t)kvh * (a.scale_head_cells * groups);

    float4 qv[G][NCH];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.scale;
            qv[g][c].y *= a.scale;
            qv[g][c].z *= a.scale;
            qv[g][c].w *= a.scale;
        }
    }

    float acc[VDIMS][G];
#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[vd][g] = 0.f;
        }
    }
    float m_run = -INFINITY, l_run = 0.f;
    bool poisoned = false;

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        const int pos0 = first + base;
        const int lb0 = pos0 >> kBlockShift;
        const int off0 = pos0 & kBlockMask;
        // Fast path: 64-key tile lies inside one 128-token physical block (100% of linear tiles).
        const bool single_block = (off0 + nvalid) <= kBlockTokens;
        const uint32_t pb0 = (lb0 < rw.max_blocks) ? bt[lb0] : kNullBlock;
        const uint32_t pb1 =
            single_block ? pb0 : ((lb0 + 1 < rw.max_blocks) ? bt[lb0 + 1] : kNullBlock);
        if (pb0 == kNullBlock || pb0 >= (uint32_t)a.total_blocks || pb1 == kNullBlock ||
            pb1 >= (uint32_t)a.total_blocks) {
            poisoned = true;
            break;
        }
        const size_t phys0 = (size_t)pb0 * a.block_stride_cells + off0;
        const size_t phys1 = (size_t)pb1 * a.block_stride_cells;
        const int split_j = kBlockTokens - off0;

        // Phase 1: scores. Each warp scores 8 keys of the tile.
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                const signed char *kc = k_codes_h + phys_cell * D;
                const unsigned short *ks = k_scales_h + phys_cell * groups;
                float dots[G];
#pragma unroll
                for (int c = 0; c < NCH; ++c) {
                    const float sv = h2f(ks[4 * c + (lane >> 3)]);
                    const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                    const float k0 = sv * (float)(signed char)(word & 0xff);
                    const float k1 = sv * (float)(signed char)((word >> 8) & 0xff);
                    const float k2 = sv * (float)(signed char)((word >> 16) & 0xff);
                    const float k3 = sv * (float)(signed char)((word >> 24) & 0xff);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = (c == 0) ? (qv[g][0].x * k0) : fmaf(qv[g][c].x, k0, dots[g]);
                        p = fmaf(qv[g][c].y, k1, p);
                        p = fmaf(qv[g][c].z, k2, p);
                        p = fmaf(qv[g][c].w, k3, p);
                        dots[g] = p;
                    }
                }
                int head;
                if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_sc[head][j] = sum;
                    }
                } else {
                    const float sum = reduce4(dots, lane, head);
                    if ((lane & 7) == 0) {
                        s_sc[head][j] = sum;
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: online softmax over the 64-key tile (warps 0..G-1 own heads 0..G-1).
        if (warp < G) {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();

        // Phase 3: accumulate p[g][j] * V[phys_cell][d] over contiguous physical block spans.
#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
            const int d = tid + 256 * vd;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[vd][g] *= s_corr[g];
            }
            if (d < D) {
                const signed char *vcol = v_codes_h + d;
                const unsigned short *vrow = v_scales_h + (d / kQuant);
                const int n0 = single_block ? nvalid : min(nvalid, split_j);
                kv8_bt_accum_v_span<D, G>(vcol + phys0 * D, vrow + phys0 * groups, s_p, 0, n0,
                                          acc[vd]);
                if (n0 < nvalid) {
                    kv8_bt_accum_v_span<D, G>(vcol + phys1 * D, vrow + phys1 * groups, s_p, n0,
                                              nvalid - n0, acc[vd]);
                }
            }
        }
        __syncthreads();
    }

    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.n * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (warp < G && lane == 0) {
        ml[warp * 2] = poisoned ? nan_f32() : m_run;
        ml[warp * 2 + 1] = poisoned ? nan_f32() : l_run;
    }
#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
        const int d = tid + 256 * vd;
        if (d < D) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                ac[(size_t)g * D + d] = poisoned ? nan_f32() : acc[vd][g];
            }
        }
    }
}

template <int D, int G>
__global__ void __launch_bounds__(D) kv8_bt_decode_combine_k(DecodeMultiArgs a) {
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    const inference_cuda_kv8_bt_row &rw = a.rows[t];
    const int kv_len = *(const int *)((const char *)rw.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET);
    const long long max_tokens = (long long)rw.max_blocks * kBlockTokens;
    if (kv_len < 1 || rw.max_blocks <= 0 || rw.block_table == nullptr ||
        (long long)kv_len > max_tokens) {
        *o = nan_f32();
        return;
    }
    const int count = a.window > 0 ? min(kv_len, a.window) : kv_len;
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    const size_t n_cells = (size_t)a.n * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)t * a.n_kv_head + kvh) * a.max_splits;
    const float *ml = a.part + (cell0 * G + g) * 2;
    const float *ac = a.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    const float M = inference::attn_split_max<D>(d, n_active, ml, ml_step, s_l, s_red);
    if (d < n_active) {
        s_w[d] = expf(ml[d * ml_step] - M);
    }
    __syncthreads();
    float L, A;
    inference::attn_split_sum(n_active, 0.f, s_w, s_l, ac, ac_step, L, A);
    const float sig =
        a.proj == nullptr
            ? 1.f
            : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
    *o = (A / L) * sig;
}

bool aligned_to(const void *p, size_t n) { return ((uintptr_t)p % n) == 0; }

bool valid_planes(const void *kc, const void *ks, const void *vc, const void *vs) {
    return kc != nullptr && ks != nullptr && vc != nullptr && vs != nullptr &&
           aligned_to(kc, 4) && aligned_to(ks, 4) && aligned_to(vc, 4) && aligned_to(vs, 4);
}

bool valid_append_geom(int n_kv_head, int head_dim, int total_blocks, int code_scale) {
    return n_kv_head >= 1 && n_kv_head <= kMaxKvHeads && head_dim >= kMinHead &&
           head_dim <= kMaxHead && head_dim % kQuant == 0 && total_blocks >= 2 &&
           total_blocks <= kMaxBlocks &&
           (code_scale == kStoredHalf || code_scale == kUnroundedF32);
}

bool valid_layout_strides(int layout_mode, int total_blocks, int code_stride_blocks,
                          int scale_stride_blocks) {
    if (layout_mode == INFERENCE_CUDA_KV8_BT_LAYOUT_HEAD_MAJOR) {
        return code_stride_blocks >= total_blocks && code_stride_blocks <= kMaxBlocks &&
               scale_stride_blocks >= total_blocks && scale_stride_blocks <= kMaxBlocks;
    }
    if (layout_mode == INFERENCE_CUDA_KV8_BT_LAYOUT_BLOCK_MAJOR) {
        return code_stride_blocks == total_blocks && scale_stride_blocks == total_blocks;
    }
    return false;
}

void compute_layout_strides(int layout_mode, int n_kv_head, int code_stride_blocks,
                            int scale_stride_blocks, size_t &code_head_cells,
                            size_t &scale_head_cells, size_t &block_stride_cells) {
    if (layout_mode == INFERENCE_CUDA_KV8_BT_LAYOUT_HEAD_MAJOR) {
        code_head_cells = (size_t)code_stride_blocks * kBlockTokens;
        scale_head_cells = (size_t)scale_stride_blocks * kBlockTokens;
        block_stride_cells = (size_t)kBlockTokens;
    } else {
        code_head_cells = (size_t)kBlockTokens;
        scale_head_cells = (size_t)kBlockTokens;
        block_stride_cells = (size_t)n_kv_head * kBlockTokens;
    }
}

template <int D, int G>
Failure launch_decode_spec(const DecodeMultiArgs &a, cudaStream_t s) {
    Failure failure;
    kv8_bt_decode_part_k<D, G><<<dim3(a.max_splits, a.n_kv_head, a.n), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        kv8_bt_decode_combine_k<D, G><<<dim3(a.n_head, a.n), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

// ---- Two-stage shared-prefix cascade decode attention ---------------------------------------

constexpr int kCascadeM = 4;

struct CascadeDecodeArgs {
    DecodeMultiArgs base;
    int shared_prefix_tokens;
    int n_prefix_splits;
    int p_chunk;
};

template <int D, int G>
__global__ void __launch_bounds__(256) kv8_bt_cascade_prefix_k(CascadeDecodeArgs a) {
    constexpr int NCH = D / 128;
    constexpr int VDIMS = (D + 255) / 256;
    constexpr int kGroups = D / kQuant;
    constexpr int kVecPerKey = D / 16;
    constexpr int kScaleVecsPerKey = kGroups / 4;
    static_assert((G == 8 && (D == 128 || D == 256)) ||
                      (G == 4 && (D == 128 || D == 256 || D == 512)),
                  "unsupported (D, G) specialization");
    static_assert(kTile == 64 && (D % 16) == 0 && (kGroups % 4) == 0,
                  "cascade tile/vector alignment invariant");
    __shared__ __align__(16) signed char s_kv_codes[kTile][D];
    __shared__ __align__(16) unsigned short s_kv_scales[kTile][kGroups];
    __shared__ float s_sc[kCascadeM][G][kTile + 1];
    __shared__ __align__(16) float s_p[kCascadeM][kTile][G];
    __shared__ float s_corr[kCascadeM][G];
    __shared__ float s_m_run[kCascadeM][G];
    __shared__ float s_l_run[kCascadeM][G];

    const int s = blockIdx.x, kvh = blockIdx.y, g0 = blockIdx.z * kCascadeM;
    const int m_seq = min(kCascadeM, a.base.n - g0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (s >= a.n_prefix_splits || m_seq <= 0) {
        return;
    }
    const int k_begin = s * a.p_chunk;
    const int k_end = min(a.shared_prefix_tokens, k_begin + a.p_chunk);
    const inference_cuda_kv8_bt_row &rw0 = a.base.rows[g0];
    const uint32_t *bt0 = (const uint32_t *)rw0.block_table;
    const int shared_blocks = a.shared_prefix_tokens >> kBlockShift;

    const size_t code_stride = a.base.code_head_cells * D;
    const size_t scale_stride = a.base.scale_head_cells * kGroups;

    float acc[kCascadeM][VDIMS][G];
#pragma unroll
    for (int mi = 0; mi < kCascadeM; ++mi) {
        if (warp < G && lane == 0) {
            s_m_run[mi][warp] = -INFINITY;
            s_l_run[mi][warp] = 0.f;
        }
#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[mi][vd][g] = 0.f;
            }
        }
    }
    __syncthreads();

    bool poisoned = (bt0 == nullptr || rw0.max_blocks < shared_blocks);
    for (int base = k_begin; !poisoned && base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        const int lb0 = base >> kBlockShift;
        const int off0 = base & kBlockMask;
        const bool single_block = (off0 + nvalid) <= kBlockTokens;
        const uint32_t pb0 = (lb0 < rw0.max_blocks) ? bt0[lb0] : kNullBlock;
        const uint32_t pb1 =
            single_block ? pb0 : ((lb0 + 1 < rw0.max_blocks) ? bt0[lb0 + 1] : kNullBlock);
        if (pb0 == kNullBlock || pb0 >= (uint32_t)a.base.total_blocks || pb1 == kNullBlock ||
            pb1 >= (uint32_t)a.base.total_blocks) {
            poisoned = true;
            break;
        }
        const size_t phys0 = (size_t)pb0 * a.base.block_stride_cells + off0;
        const size_t phys1 = (size_t)pb1 * a.base.block_stride_cells;
        const int split_j = kBlockTokens - off0;

        // Cooperative 128-bit HBM load of K tile ONCE for all m_seq sequences in this CTA group.
        {
            const signed char *kc_base = a.base.k_codes + (size_t)kvh * code_stride;
            const unsigned short *ks_base = a.base.k_scales + (size_t)kvh * scale_stride;
            for (int idx = tid; idx < nvalid * kVecPerKey; idx += 256) {
                const int j = idx / kVecPerKey;
                const int v_off = (idx % kVecPerKey) * 16;
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                *reinterpret_cast<int4 *>(&s_kv_codes[j][v_off]) =
                    *reinterpret_cast<const int4 *>(kc_base + phys_cell * D + v_off);
            }
            for (int idx = tid; idx < nvalid * kScaleVecsPerKey; idx += 256) {
                const int j = idx / kScaleVecsPerKey;
                const int g_off = (idx % kScaleVecsPerKey) * 4;
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                *reinterpret_cast<uint2 *>(&s_kv_scales[j][g_off]) =
                    *reinterpret_cast<const uint2 *>(ks_base + phys_cell * kGroups + g_off);
            }
        }
        __syncthreads();

        // Phase 1: score all m_seq sequences from SMEM K tile via L1-cached q without a 64-reg
        // qv[G][NCH] array or 32-reg dots[M][G] array, keeping register pressure <= 128 for 2x
        // CTA occupancy while eliminating all per-sequence barriers.
#pragma unroll 1
        for (int mi = 0; mi < m_seq; ++mi) {
            const float *q_seq =
                a.base.q + ((size_t)(g0 + mi) * a.base.n_head + (size_t)kvh * G) * D;
#pragma unroll 1
            for (int i = 0; i < kTile / 8; ++i) {
                const int j = warp + 8 * i;
                if (j < nvalid) {
                    const signed char *kc = &s_kv_codes[j][0];
                    const unsigned short *ks = &s_kv_scales[j][0];
                    float dots[G];
#pragma unroll
                    for (int c = 0; c < NCH; ++c) {
                        const float sv = h2f(ks[4 * c + (lane >> 3)]) * a.base.scale;
                        const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                        const float k0 = sv * (float)(signed char)(word & 0xff);
                        const float k1 = sv * (float)(signed char)((word >> 8) & 0xff);
                        const float k2 = sv * (float)(signed char)((word >> 16) & 0xff);
                        const float k3 = sv * (float)(signed char)((word >> 24) & 0xff);
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            const float4 qv = __ldg(reinterpret_cast<const float4 *>(
                                q_seq + (size_t)g * D + 128 * c + 4 * lane));
                            float p = (c == 0) ? (qv.x * k0) : fmaf(qv.x, k0, dots[g]);
                            p = fmaf(qv.y, k1, p);
                            p = fmaf(qv.z, k2, p);
                            p = fmaf(qv.w, k3, p);
                            dots[g] = p;
                        }
                    }
                    int head;
                    if constexpr (G == 8) {
                        const float sum = reduce8(dots, lane, head);
                        if ((lane & 3) == 0) {
                            s_sc[mi][head][j] = sum;
                        }
                    } else {
                        const float sum = reduce4(dots, lane, head);
                        if ((lane & 7) == 0) {
                            s_sc[mi][head][j] = sum;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2 (disjoint SMEM: s_sc -> s_p/s_corr/s_m_run/s_l_run) + V HBM load (s_kv_codes /
        // s_kv_scales) share a single barrier window with all 8 warps active on online softmax.
        const int total_pairs = m_seq * G;
        for (int pair = warp; pair < total_pairs; pair += 8) {
            const int mi = pair / G;
            const int g = pair % G;
            const float m_old = __shfl_sync(0xffffffffu, lane == 0 ? s_m_run[mi][g] : 0.f, 0);
            const float sc0 = (lane < nvalid) ? s_sc[mi][g][lane] : -INFINITY;
            const float sc1 = (lane + 32 < nvalid) ? s_sc[mi][g][lane + 32] : -INFINITY;
            const float m_new = fmaxf(m_old, warp_max_a(fmaxf(sc0, sc1)));
            const float corr = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);
            const float p0 = (lane < nvalid) ? expf(sc0 - m_new) : 0.f;
            const float p1 = (lane + 32 < nvalid) ? expf(sc1 - m_new) : 0.f;
            s_p[mi][lane][g] = p0;
            s_p[mi][lane + 32][g] = p1;
            const float psum_warp = warp_sum_a(p0 + p1);
            if (lane == 0) {
                s_l_run[mi][g] = s_l_run[mi][g] * corr + psum_warp;
                s_m_run[mi][g] = m_new;
                s_corr[mi][g] = corr;
            }
        }

        // Cooperative 128-bit HBM load of V tile ONCE into reused s_kv_codes / s_kv_scales.
        {
            const signed char *vc_base = a.base.v_codes + (size_t)kvh * code_stride;
            const unsigned short *vs_base = a.base.v_scales + (size_t)kvh * scale_stride;
            for (int idx = tid; idx < nvalid * kVecPerKey; idx += 256) {
                const int j = idx / kVecPerKey;
                const int v_off = (idx % kVecPerKey) * 16;
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                *reinterpret_cast<int4 *>(&s_kv_codes[j][v_off]) =
                    *reinterpret_cast<const int4 *>(vc_base + phys_cell * D + v_off);
            }
            for (int idx = tid; idx < nvalid * kScaleVecsPerKey; idx += 256) {
                const int j = idx / kScaleVecsPerKey;
                const int g_off = (idx % kScaleVecsPerKey) * 4;
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                *reinterpret_cast<uint2 *>(&s_kv_scales[j][g_off]) =
                    *reinterpret_cast<const uint2 *>(vs_base + phys_cell * kGroups + g_off);
            }
        }
        __syncthreads();

        // Phase 3: accumulate p[mi][j][g] * V[j][d] for all m_seq sequences from SMEM.
#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
            const int d = tid + 256 * vd;
#pragma unroll
            for (int mi = 0; mi < kCascadeM; ++mi) {
                if (mi < m_seq) {
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        acc[mi][vd][g] *= s_corr[mi][g];
                    }
                }
            }
            if (d < D) {
                const int gr = d / kQuant;
#pragma unroll 2
                for (int j = 0; j < nvalid; ++j) {
                    const float v = h2f(s_kv_scales[j][gr]) * (float)s_kv_codes[j][d];
#pragma unroll
                    for (int mi = 0; mi < kCascadeM; ++mi) {
                        if (mi < m_seq) {
                            const float4 pa = *reinterpret_cast<const float4 *>(&s_p[mi][j][0]);
                            acc[mi][vd][0] = fmaf(pa.x, v, acc[mi][vd][0]);
                            acc[mi][vd][1] = fmaf(pa.y, v, acc[mi][vd][1]);
                            acc[mi][vd][2] = fmaf(pa.z, v, acc[mi][vd][2]);
                            acc[mi][vd][3] = fmaf(pa.w, v, acc[mi][vd][3]);
                            if constexpr (G == 8) {
                                const float4 pb =
                                    *reinterpret_cast<const float4 *>(&s_p[mi][j][4]);
                                acc[mi][vd][4] = fmaf(pb.x, v, acc[mi][vd][4]);
                                acc[mi][vd][5] = fmaf(pb.y, v, acc[mi][vd][5]);
                                acc[mi][vd][6] = fmaf(pb.z, v, acc[mi][vd][6]);
                                acc[mi][vd][7] = fmaf(pb.w, v, acc[mi][vd][7]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const size_t n_cells = (size_t)a.base.n * a.base.n_kv_head * a.base.max_splits;
#pragma unroll
    for (int mi = 0; mi < kCascadeM; ++mi) {
        if (mi < m_seq) {
            const int t = g0 + mi;
            const size_t cell = ((size_t)t * a.base.n_kv_head + kvh) * a.base.max_splits + s;
            float *ml = a.base.part + cell * G * 2;
            float *ac = a.base.part + n_cells * G * 2 + cell * G * D;
            if (warp < G && lane == 0) {
                ml[warp * 2] = poisoned ? nan_f32() : s_m_run[mi][warp];
                ml[warp * 2 + 1] = poisoned ? nan_f32() : s_l_run[mi][warp];
            }
#pragma unroll
            for (int vd = 0; vd < VDIMS; ++vd) {
                const int d = tid + 256 * vd;
                if (d < D) {
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        ac[(size_t)g * D + d] = poisoned ? nan_f32() : acc[mi][vd][g];
                    }
                }
            }
        }
    }
}

template <int D, int G>
__global__ void __launch_bounds__(256) kv8_bt_cascade_suffix_k(CascadeDecodeArgs a) {
    constexpr int NCH = D / 128;
    constexpr int VDIMS = (D + 255) / 256;
    static_assert((G == 8 && (D == 128 || D == 256)) ||
                      (G == 4 && (D == 128 || D == 256 || D == 512)),
                  "unsupported (D, G) specialization");
    __shared__ float s_sc[G][kTile + 1];
    __shared__ __align__(16) float s_p[kTile][G];
    __shared__ float s_corr[G];

    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const inference_cuda_kv8_bt_row &rw = a.base.rows[t];
    const int kv_len = *(const int *)((const char *)rw.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET);
    const uint32_t *bt = (const uint32_t *)rw.block_table;
    const long long max_tokens = (long long)rw.max_blocks * kBlockTokens;
    if (kv_len <= a.shared_prefix_tokens || rw.max_blocks <= 0 || bt == nullptr ||
        (long long)kv_len > max_tokens) {
        return;
    }
    const int first = a.shared_prefix_tokens;
    const int count = kv_len - first;
    const int rem_splits = a.base.max_splits - a.n_prefix_splits;
    int chunk, n_suf_active;
    split_plan(count, rem_splits, a.base.min_keys, chunk, n_suf_active);
    if (s >= n_suf_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const signed char *const k_codes_h =
        a.base.k_codes + (size_t)kvh * (a.base.code_head_cells * D);
    const unsigned short *const k_scales_h =
        a.base.k_scales + (size_t)kvh * (a.base.scale_head_cells * groups);
    const signed char *const v_codes_h =
        a.base.v_codes + (size_t)kvh * (a.base.code_head_cells * D);
    const unsigned short *const v_scales_h =
        a.base.v_scales + (size_t)kvh * (a.base.scale_head_cells * groups);

    float4 qv[G][NCH];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qh = a.base.q + ((size_t)t * a.base.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.base.scale;
            qv[g][c].y *= a.base.scale;
            qv[g][c].z *= a.base.scale;
            qv[g][c].w *= a.base.scale;
        }
    }

    float acc[VDIMS][G];
#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[vd][g] = 0.f;
        }
    }
    float m_run = -INFINITY, l_run = 0.f;
    bool poisoned = false;

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        const int pos0 = first + base;
        const int lb0 = pos0 >> kBlockShift;
        const int off0 = pos0 & kBlockMask;
        const bool single_block = (off0 + nvalid) <= kBlockTokens;
        const uint32_t pb0 = (lb0 < rw.max_blocks) ? bt[lb0] : kNullBlock;
        const uint32_t pb1 =
            single_block ? pb0 : ((lb0 + 1 < rw.max_blocks) ? bt[lb0 + 1] : kNullBlock);
        if (pb0 == kNullBlock || pb0 >= (uint32_t)a.base.total_blocks || pb1 == kNullBlock ||
            pb1 >= (uint32_t)a.base.total_blocks) {
            poisoned = true;
            break;
        }
        const size_t phys0 = (size_t)pb0 * a.base.block_stride_cells + off0;
        const size_t phys1 = (size_t)pb1 * a.base.block_stride_cells;
        const int split_j = kBlockTokens - off0;

#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                const signed char *kc = k_codes_h + phys_cell * D;
                const unsigned short *ks = k_scales_h + phys_cell * groups;
                float dots[G];
#pragma unroll
                for (int c = 0; c < NCH; ++c) {
                    const float sv = h2f(ks[4 * c + (lane >> 3)]);
                    const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                    const float k0 = sv * (float)(signed char)(word & 0xff);
                    const float k1 = sv * (float)(signed char)((word >> 8) & 0xff);
                    const float k2 = sv * (float)(signed char)((word >> 16) & 0xff);
                    const float k3 = sv * (float)(signed char)((word >> 24) & 0xff);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = (c == 0) ? (qv[g][0].x * k0) : fmaf(qv[g][c].x, k0, dots[g]);
                        p = fmaf(qv[g][c].y, k1, p);
                        p = fmaf(qv[g][c].z, k2, p);
                        p = fmaf(qv[g][c].w, k3, p);
                        dots[g] = p;
                    }
                }
                int head;
                if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_sc[head][j] = sum;
                    }
                } else {
                    const float sum = reduce4(dots, lane, head);
                    if ((lane & 7) == 0) {
                        s_sc[head][j] = sum;
                    }
                }
            }
        }
        __syncthreads();

        if (warp < G) {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
            const int d = tid + 256 * vd;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[vd][g] *= s_corr[g];
            }
            if (d < D) {
                const signed char *vcol = v_codes_h + d;
                const unsigned short *vrow = v_scales_h + (d / kQuant);
                const int n0 = single_block ? nvalid : min(nvalid, split_j);
                kv8_bt_accum_v_span<D, G>(vcol + phys0 * D, vrow + phys0 * groups, s_p, 0, n0,
                                          acc[vd]);
                if (n0 < nvalid) {
                    kv8_bt_accum_v_span<D, G>(vcol + phys1 * D, vrow + phys1 * groups, s_p, n0,
                                              nvalid - n0, acc[vd]);
                }
            }
        }
        __syncthreads();
    }

    const int out_s = a.n_prefix_splits + s;
    const size_t cell = ((size_t)t * a.base.n_kv_head + kvh) * a.base.max_splits + out_s;
    const size_t n_cells = (size_t)a.base.n * a.base.n_kv_head * a.base.max_splits;
    float *ml = a.base.part + cell * G * 2;
    float *ac = a.base.part + n_cells * G * 2 + cell * G * D;
    if (warp < G && lane == 0) {
        ml[warp * 2] = poisoned ? nan_f32() : m_run;
        ml[warp * 2 + 1] = poisoned ? nan_f32() : l_run;
    }
#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
        const int d = tid + 256 * vd;
        if (d < D) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                ac[(size_t)g * D + d] = poisoned ? nan_f32() : acc[vd][g];
            }
        }
    }
}

template <int D, int G>
__global__ void __launch_bounds__(D) kv8_bt_cascade_combine_k(CascadeDecodeArgs a) {
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.base.out + ((size_t)t * a.base.n_head + h) * D + d;
    const inference_cuda_kv8_bt_row &rw = a.base.rows[t];
    const int kv_len = *(const int *)((const char *)rw.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET);
    const long long max_tokens = (long long)rw.max_blocks * kBlockTokens;
    if (kv_len <= a.shared_prefix_tokens || rw.max_blocks <= 0 || rw.block_table == nullptr ||
        (long long)kv_len > max_tokens) {
        *o = nan_f32();
        return;
    }
    const int count = kv_len - a.shared_prefix_tokens;
    const int rem_splits = a.base.max_splits - a.n_prefix_splits;
    int s_chunk, n_suf_active;
    split_plan(count, rem_splits, a.base.min_keys, s_chunk, n_suf_active);
    const int n_active = a.n_prefix_splits + n_suf_active;
    const size_t n_cells = (size_t)a.base.n * a.base.n_kv_head * a.base.max_splits;
    const size_t cell0 = ((size_t)t * a.base.n_kv_head + kvh) * a.base.max_splits;
    const float *ml = a.base.part + (cell0 * G + g) * 2;
    const float *ac = a.base.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    const float M = inference::attn_split_max<D>(d, n_active, ml, ml_step, s_l, s_red);
    if (d < n_active) {
        s_w[d] = expf(ml[d * ml_step] - M);
    }
    __syncthreads();
    float L, A;
    inference::attn_split_sum(n_active, 0.f, s_w, s_l, ac, ac_step, L, A);
    const float sig =
        a.base.proj == nullptr
            ? 1.f
            : 1.f / (1.f + expf(-a.base.proj[(size_t)t * a.base.ld + (size_t)h * 2 * D + D + d]));
    *o = (A / L) * sig;
}

template <int D, int G>
Failure launch_cascade_decode_spec(const CascadeDecodeArgs &a, cudaStream_t s) {
    Failure failure;
    const int n_groups = (a.base.n + kCascadeM - 1) / kCascadeM;
    const int rem_splits = a.base.max_splits - a.n_prefix_splits;
    kv8_bt_cascade_prefix_k<D, G>
        <<<dim3(a.n_prefix_splits, a.base.n_kv_head, n_groups), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        kv8_bt_cascade_suffix_k<D, G><<<dim3(rem_splits, a.base.n_kv_head, a.base.n), 256, 0, s>>>(
            a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    if (failure.ok()) {
        kv8_bt_cascade_combine_k<D, G><<<dim3(a.base.n_head, a.base.n), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

// ---- Causal multi-row prefill attention over shared block-table pool ------------------------

struct PrefillArgs {
    const float *q;
    const float *proj;
    const signed char *k_codes;
    const unsigned short *k_scales;
    const signed char *v_codes;
    const unsigned short *v_scales;
    const uint32_t *block_table;
    float *out;
    size_t code_head_cells;
    size_t scale_head_cells;
    size_t block_stride_cells;
    int pos0, m, ld, n_head, n_kv_head, total_blocks, max_blocks, window;
    float scale;
};

template <int D, int G>
__global__ void __launch_bounds__(256) kv8_bt_prefill_k(PrefillArgs a) {
    constexpr int NCH = D / 128;
    constexpr int VDIMS = (D + 255) / 256;
    static_assert((G == 8 && (D == 128 || D == 256)) ||
                      (G == 4 && (D == 128 || D == 256 || D == 512)),
                  "unsupported (D, G) specialization");
    __shared__ float s_sc[G][kTile + 1];
    __shared__ __align__(16) float s_p[kTile][G];
    __shared__ float s_corr[G];
    __shared__ float s_l[G];

    const int kvh = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = a.pos0 + t + 1;
    const long long max_tokens = (long long)a.max_blocks * kBlockTokens;
    if (kv_len < 1 || (long long)kv_len > max_tokens) {
#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
            const int d = tid + 256 * vd;
            if (d < D) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    a.out[((size_t)t * a.n_head + (size_t)kvh * G + g) * D + d] = nan_f32();
                }
            }
        }
        return;
    }

    const int count = a.window > 0 ? min(kv_len, a.window) : kv_len;
    const int first = kv_len - count;
    const int groups = D / kQuant;
    // Scalar per-head pointers directly (avoid struct return/shared offset locals so ptxas keeps
    // 0B stack on D=128, G=8 under CUDA 13.0).
    const signed char *const k_codes_h = a.k_codes + (size_t)kvh * (a.code_head_cells * D);
    const unsigned short *const k_scales_h =
        a.k_scales + (size_t)kvh * (a.scale_head_cells * groups);
    const signed char *const v_codes_h = a.v_codes + (size_t)kvh * (a.code_head_cells * D);
    const unsigned short *const v_scales_h =
        a.v_scales + (size_t)kvh * (a.scale_head_cells * groups);

    float4 qv[G][NCH];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.scale;
            qv[g][c].y *= a.scale;
            qv[g][c].z *= a.scale;
            qv[g][c].w *= a.scale;
        }
    }

    float acc[VDIMS][G];
#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[vd][g] = 0.f;
        }
    }
    float m_run = -INFINITY, l_run = 0.f;
    bool poisoned = false;

    for (int base = 0; base < count; base += kTile) {
        const int nvalid = min(kTile, count - base);
        const int pos_b = first + base;
        const int lb0 = pos_b >> kBlockShift;
        const int off0 = pos_b & kBlockMask;
        const bool single_block = (off0 + nvalid) <= kBlockTokens;
        const uint32_t pb0 = (lb0 < a.max_blocks) ? a.block_table[lb0] : kNullBlock;
        const uint32_t pb1 =
            single_block ? pb0 : ((lb0 + 1 < a.max_blocks) ? a.block_table[lb0 + 1] : kNullBlock);
        if (pb0 == kNullBlock || pb0 >= (uint32_t)a.total_blocks || pb1 == kNullBlock ||
            pb1 >= (uint32_t)a.total_blocks) {
            poisoned = true;
            break;
        }
        const size_t phys0 = (size_t)pb0 * a.block_stride_cells + off0;
        const size_t phys1 = (size_t)pb1 * a.block_stride_cells;
        const int split_j = kBlockTokens - off0;

#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const size_t phys_cell =
                    (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                const signed char *kc = k_codes_h + phys_cell * D;
                const unsigned short *ks = k_scales_h + phys_cell * groups;
                float dots[G];
#pragma unroll
                for (int c = 0; c < NCH; ++c) {
                    const float sv = h2f(ks[4 * c + (lane >> 3)]);
                    const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                    const float k0 = sv * (float)(signed char)(word & 0xff);
                    const float k1 = sv * (float)(signed char)((word >> 8) & 0xff);
                    const float k2 = sv * (float)(signed char)((word >> 16) & 0xff);
                    const float k3 = sv * (float)(signed char)((word >> 24) & 0xff);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = (c == 0) ? (qv[g][0].x * k0) : fmaf(qv[g][c].x, k0, dots[g]);
                        p = fmaf(qv[g][c].y, k1, p);
                        p = fmaf(qv[g][c].z, k2, p);
                        p = fmaf(qv[g][c].w, k3, p);
                        dots[g] = p;
                    }
                }
                int head;
                if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_sc[head][j] = sum;
                    }
                } else {
                    const float sum = reduce4(dots, lane, head);
                    if ((lane & 7) == 0) {
                        s_sc[head][j] = sum;
                    }
                }
            }
        }
        __syncthreads();

        if (warp < G) {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int vd = 0; vd < VDIMS; ++vd) {
            const int d = tid + 256 * vd;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[vd][g] *= s_corr[g];
            }
            if (d < D) {
                const signed char *vcol = v_codes_h + d;
                const unsigned short *vrow = v_scales_h + (d / kQuant);
#pragma unroll 4
                for (int j = 0; j < nvalid; ++j) {
                    const size_t phys_cell =
                        (single_block || j < split_j) ? (phys0 + j) : (phys1 + (j - split_j));
                    const float v = h2f(vrow[phys_cell * groups]) * (float)vcol[phys_cell * D];
                    const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                    acc[vd][0] = fmaf(pa.x, v, acc[vd][0]);
                    acc[vd][1] = fmaf(pa.y, v, acc[vd][1]);
                    acc[vd][2] = fmaf(pa.z, v, acc[vd][2]);
                    acc[vd][3] = fmaf(pa.w, v, acc[vd][3]);
                    if constexpr (G == 8) {
                        const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                        acc[vd][4] = fmaf(pb.x, v, acc[vd][4]);
                        acc[vd][5] = fmaf(pb.y, v, acc[vd][5]);
                        acc[vd][6] = fmaf(pb.z, v, acc[vd][6]);
                        acc[vd][7] = fmaf(pb.w, v, acc[vd][7]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp < G && lane == 0) {
        s_l[warp] = poisoned ? nan_f32() : l_run;
    }
    __syncthreads();

#pragma unroll
    for (int vd = 0; vd < VDIMS; ++vd) {
        const int d = tid + 256 * vd;
        if (d < D) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int h = kvh * G + g;
                const float sig =
                    (poisoned || a.proj == nullptr)
                        ? 1.f
                        : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
                a.out[((size_t)t * a.n_head + h) * D + d] =
                    poisoned ? nan_f32() : ((acc[vd][g] / s_l[g]) * sig);
            }
        }
    }
}

template <int D, int G>
Failure launch_prefill_spec(const PrefillArgs &a, cudaStream_t s) {
    Failure failure;
    kv8_bt_prefill_k<D, G><<<dim3(a.n_kv_head, a.m), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

}  // namespace

extern "C" int inference_cuda_kv8_bt_chunk_launch(const inference_cuda_kv8_bt_chunk_args *in,
                                                  void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || in->k == nullptr || in->v == nullptr ||
            in->block_table == nullptr || in->status == nullptr || !aligned_to(in->k, 4) ||
            !aligned_to(in->v, 4) || !aligned_to(in->block_table, 4) ||
            !aligned_to(in->status, 4) ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales) ||
            in->pos0 < 0 || in->t < 1 || in->t > kMaxChunk || in->max_blocks < 1 ||
            !valid_append_geom(in->n_kv_head, in->head_dim, in->total_blocks, in->code_scale) ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        ChunkArgs a = {};
        a.k = (const float *)in->k;
        a.v = (const float *)in->v;
        a.k_codes = (signed char *)in->k_codes;
        a.k_scales = (unsigned short *)in->k_scales;
        a.v_codes = (signed char *)in->v_codes;
        a.v_scales = (unsigned short *)in->v_scales;
        a.block_table = (const uint32_t *)in->block_table;
        a.status = (int *)in->status;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, a.code_head_cells, a.scale_head_cells,
                               a.block_stride_cells);
        a.pos0 = in->pos0;
        a.t = in->t;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.total_blocks = in->total_blocks;
        a.max_blocks = in->max_blocks;
        a.code_scale = in->code_scale;
        Failure failure;
        kv8_bt_chunk_k<<<dim3(a.n_kv_head, a.t), a.head_dim, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv8_bt_append_multi_launch(
    const inference_cuda_kv8_bt_append_multi_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || in->k == nullptr || in->v == nullptr ||
            in->rows == nullptr || !aligned_to(in->k, 4) || !aligned_to(in->v, 4) ||
            !aligned_to(in->rows, 8) ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales) || in->n < 1 ||
            in->n > INFERENCE_CUDA_KV8_BT_MAX_ROWS ||
            !valid_append_geom(in->n_kv_head, in->head_dim, in->total_blocks, in->code_scale) ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        AppendMultiArgs a = {};
        a.k = (const float *)in->k;
        a.v = (const float *)in->v;
        a.k_codes = (signed char *)in->k_codes;
        a.k_scales = (unsigned short *)in->k_scales;
        a.v_codes = (signed char *)in->v_codes;
        a.v_scales = (unsigned short *)in->v_scales;
        a.rows = in->rows;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, a.code_head_cells, a.scale_head_cells,
                               a.block_stride_cells);
        a.n = in->n;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.total_blocks = in->total_blocks;
        a.code_scale = in->code_scale;
        Failure failure;
        kv8_bt_append_multi_k<<<dim3(a.n_kv_head, a.n), a.head_dim, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv8_bt_decode_multi_launch(
    const inference_cuda_kv8_bt_decode_multi_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || in->q == nullptr || in->rows == nullptr ||
            in->part == nullptr || in->out == nullptr || !aligned_to(in->q, 16) ||
            !aligned_to(in->rows, 8) || !aligned_to(in->part, 16) || !aligned_to(in->out, 4) ||
            (in->proj != nullptr && !aligned_to(in->proj, 4)) ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const bool g8 = in->n_head == 8 * in->n_kv_head;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const bool dim_ok =
            (g8 && (in->head_dim == 128 || in->head_dim == 256)) ||
            (g4 && (in->head_dim == 128 || in->head_dim == 256 || in->head_dim == 512));
        const bool gate_ok = in->proj == nullptr || in->ld >= in->n_head * 2 * in->head_dim;
        const bool scale_ok = in->scale > 0.f && in->scale < 1e30f;
        if (!dim_ok || !gate_ok || !scale_ok || in->n < 1 ||
            in->n > INFERENCE_CUDA_KV8_BT_MAX_ROWS || in->n_kv_head < 1 ||
            in->n_kv_head > kMaxKvHeads || in->total_blocks < 2 || in->total_blocks > kMaxBlocks ||
            in->max_splits < 1 || in->max_splits > kMaxSplits || in->min_keys < kTile ||
            in->min_keys % kTile != 0 || in->min_keys > (1 << 20) || in->window < 0 ||
            in->reserved != 0 ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        DecodeMultiArgs a = {};
        a.q = (const float *)in->q;
        a.proj = (const float *)in->proj;
        a.k_codes = (const signed char *)in->k_codes;
        a.k_scales = (const unsigned short *)in->k_scales;
        a.v_codes = (const signed char *)in->v_codes;
        a.v_scales = (const unsigned short *)in->v_scales;
        a.rows = in->rows;
        a.part = (float *)in->part;
        a.out = (float *)in->out;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, a.code_head_cells, a.scale_head_cells,
                               a.block_stride_cells);
        a.n = in->n;
        a.ld = in->ld;
        a.n_head = in->n_head;
        a.n_kv_head = in->n_kv_head;
        a.total_blocks = in->total_blocks;
        a.max_splits = in->max_splits;
        a.min_keys = in->min_keys;
        a.window = in->window;
        a.scale = in->scale;

        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        if (g8) {
            failure = in->head_dim == 128 ? launch_decode_spec<128, 8>(a, s)
                                          : launch_decode_spec<256, 8>(a, s);
        } else if (in->head_dim == 128) {
            failure = launch_decode_spec<128, 4>(a, s);
        } else if (in->head_dim == 256) {
            failure = launch_decode_spec<256, 4>(a, s);
        } else {
            failure = launch_decode_spec<512, 4>(a, s);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv8_bt_cascade_decode_multi_launch(
    const inference_cuda_kv8_bt_cascade_decode_multi_args *cin, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (cin == nullptr || stream == nullptr || cin->reserved != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_kv8_bt_decode_multi_args *in = &cin->base;
        if (in->q == nullptr || in->rows == nullptr || in->part == nullptr || in->out == nullptr ||
            !aligned_to(in->q, 16) || !aligned_to(in->rows, 8) || !aligned_to(in->part, 16) ||
            !aligned_to(in->out, 4) || (in->proj != nullptr && !aligned_to(in->proj, 4)) ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales) ||
            !aligned_to(in->k_codes, 16) || !aligned_to(in->v_codes, 16) ||
            !aligned_to(in->k_scales, 8) || !aligned_to(in->v_scales, 8)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const bool g8 = in->n_head == 8 * in->n_kv_head;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const bool dim_ok =
            (g8 && (in->head_dim == 128 || in->head_dim == 256)) ||
            (g4 && (in->head_dim == 128 || in->head_dim == 256 || in->head_dim == 512));
        const bool gate_ok = in->proj == nullptr || in->ld >= in->n_head * 2 * in->head_dim;
        const bool scale_ok = in->scale > 0.f && in->scale < 1e30f;
        const bool prefix_ok = cin->shared_prefix_tokens >= kBlockTokens &&
                               (cin->shared_prefix_tokens % kBlockTokens) == 0 &&
                               (cin->shared_prefix_tokens / kBlockTokens) < in->total_blocks;
        if (!dim_ok || !gate_ok || !scale_ok || !prefix_ok || in->n < 2 ||
            in->n > INFERENCE_CUDA_KV8_BT_MAX_ROWS || in->n_kv_head < 1 ||
            in->n_kv_head > kMaxKvHeads || in->total_blocks < 2 || in->total_blocks > kMaxBlocks ||
            in->max_splits < 2 || in->max_splits > kMaxSplits || in->min_keys < kTile ||
            in->min_keys % kTile != 0 || in->min_keys > (1 << 20) || in->window != 0 ||
            in->reserved != 0 ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        CascadeDecodeArgs ca = {};
        ca.base.q = (const float *)in->q;
        ca.base.proj = (const float *)in->proj;
        ca.base.k_codes = (const signed char *)in->k_codes;
        ca.base.k_scales = (const unsigned short *)in->k_scales;
        ca.base.v_codes = (const signed char *)in->v_codes;
        ca.base.v_scales = (const unsigned short *)in->v_scales;
        ca.base.rows = in->rows;
        ca.base.part = (float *)in->part;
        ca.base.out = (float *)in->out;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, ca.base.code_head_cells,
                               ca.base.scale_head_cells, ca.base.block_stride_cells);
        ca.base.n = in->n;
        ca.base.ld = in->ld;
        ca.base.n_head = in->n_head;
        ca.base.n_kv_head = in->n_kv_head;
        ca.base.total_blocks = in->total_blocks;
        ca.base.max_splits = in->max_splits;
        ca.base.min_keys = in->min_keys;
        ca.base.window = 0;
        ca.base.scale = in->scale;
        ca.shared_prefix_tokens = cin->shared_prefix_tokens;
        split_plan(ca.shared_prefix_tokens, ca.base.max_splits - 1, ca.base.min_keys, ca.p_chunk,
                   ca.n_prefix_splits);

        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        if (g8) {
            failure = in->head_dim == 128 ? launch_cascade_decode_spec<128, 8>(ca, s)
                                          : launch_cascade_decode_spec<256, 8>(ca, s);
        } else if (in->head_dim == 128) {
            failure = launch_cascade_decode_spec<128, 4>(ca, s);
        } else if (in->head_dim == 256) {
            failure = launch_cascade_decode_spec<256, 4>(ca, s);
        } else {
            failure = launch_cascade_decode_spec<512, 4>(ca, s);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv8_bt_copy_block_launch(
    const inference_cuda_kv8_bt_copy_block_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales) ||
            in->n_kv_head < 1 || in->n_kv_head > kMaxKvHeads || in->head_dim < kMinHead ||
            in->head_dim > kMaxHead || in->head_dim % kQuant != 0 || in->total_blocks < 3 ||
            in->total_blocks > kMaxBlocks || in->src_block < 1 ||
            in->src_block >= in->total_blocks || in->dst_block < 1 ||
            in->dst_block >= in->total_blocks || in->src_block == in->dst_block ||
            in->valid_tokens < 1 || in->valid_tokens > kBlockTokens || in->reserved != 0 ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        CopyBlockArgs a = {};
        a.k_codes = (signed char *)in->k_codes;
        a.k_scales = (unsigned short *)in->k_scales;
        a.v_codes = (signed char *)in->v_codes;
        a.v_scales = (unsigned short *)in->v_scales;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, a.code_head_cells, a.scale_head_cells,
                               a.block_stride_cells);
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.total_blocks = in->total_blocks;
        a.src_block = in->src_block;
        a.dst_block = in->dst_block;
        a.valid_tokens = in->valid_tokens;
        Failure failure;
        kv8_bt_copy_block_k<<<dim3(a.n_kv_head, a.valid_tokens), a.head_dim, 0,
                              (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv8_bt_prefill_launch(
    const inference_cuda_kv8_bt_prefill_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || in->q == nullptr || in->block_table == nullptr ||
            in->out == nullptr || !aligned_to(in->q, 16) || !aligned_to(in->block_table, 4) ||
            !aligned_to(in->out, 4) || (in->proj != nullptr && !aligned_to(in->proj, 4)) ||
            !valid_planes(in->k_codes, in->k_scales, in->v_codes, in->v_scales) ||
            !aligned_to(in->k_codes, 16) || !aligned_to(in->v_codes, 16) ||
            !aligned_to(in->k_scales, 8) || !aligned_to(in->v_scales, 8)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const bool g8 = in->n_head == 8 * in->n_kv_head;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const bool dim_ok =
            (g8 && (in->head_dim == 128 || in->head_dim == 256)) ||
            (g4 && (in->head_dim == 128 || in->head_dim == 256 || in->head_dim == 512));
        const bool scale_ok = in->scale > 0.f && in->scale < 1e30f;
        const bool gate_ok = in->proj == nullptr || in->ld >= in->n_head * 2 * in->head_dim;
        if (!dim_ok || !scale_ok || !gate_ok || in->pos0 < 0 || in->m < 1 || in->m > kMaxChunk ||
            in->n_kv_head < 1 || in->n_kv_head > kMaxKvHeads || in->total_blocks < 2 ||
            in->total_blocks > kMaxBlocks || in->max_blocks < 1 || in->window < 0 ||
            in->reserved != 0 ||
            !valid_layout_strides(in->layout_mode, in->total_blocks, in->code_stride_blocks,
                                  in->scale_stride_blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        PrefillArgs a = {};
        a.q = (const float *)in->q;
        a.proj = (const float *)in->proj;
        a.k_codes = (const signed char *)in->k_codes;
        a.k_scales = (const unsigned short *)in->k_scales;
        a.v_codes = (const signed char *)in->v_codes;
        a.v_scales = (const unsigned short *)in->v_scales;
        a.block_table = (const uint32_t *)in->block_table;
        a.out = (float *)in->out;
        compute_layout_strides(in->layout_mode, in->n_kv_head, in->code_stride_blocks,
                               in->scale_stride_blocks, a.code_head_cells, a.scale_head_cells,
                               a.block_stride_cells);
        a.pos0 = in->pos0;
        a.m = in->m;
        a.ld = in->ld;
        a.n_head = in->n_head;
        a.n_kv_head = in->n_kv_head;
        a.total_blocks = in->total_blocks;
        a.max_blocks = in->max_blocks;
        a.window = in->window;
        a.scale = in->scale;

        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        if (g8) {
            failure = in->head_dim == 128 ? launch_prefill_spec<128, 8>(a, s)
                                          : launch_prefill_spec<256, 8>(a, s);
        } else if (in->head_dim == 128) {
            failure = launch_prefill_spec<128, 4>(a, s);
        } else if (in->head_dim == 256) {
            failure = launch_prefill_spec<256, 4>(a, s);
        } else {
            failure = launch_prefill_spec<512, 4>(a, s);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
