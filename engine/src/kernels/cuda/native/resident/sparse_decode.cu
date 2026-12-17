/* Sparse-attention decode: attn_decode_q8.cu's arithmetic over the SELECTED cells only.
 * The contract is in resident/sparse_decode.h; the numerics deliberately mirror
 * attn_q8_part_k of attn_decode_q8.cu line for line (same dequant, same fmaf chains, same
 * reduce8 order, same 64-tile online softmax) so that subset-exactness against the
 * independent reference of family/qwen/qwen36/sparse_reference.rs is a property of the SELECTION,
 * not of a second attention arithmetic. Grid is n_kv_head for single-split decode or
 * n_kv_head * splits for split-K part/combine decode.
 */
#include "sparse_decode.h"

#include <cuda_fp16.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"

namespace {

constexpr int kTile = 64;    // the tile of attn_decode_q8.cu; counts need not be multiples
constexpr int kQuant = 32;   // values per fp16 scale: the frozen group of the Q8 layout
constexpr int kThreads = 256;
constexpr int kMaxSplits = 128;
// Mask 4 of StepParams.status (invalid step state), as sparse_topk.cu and the poison rule of
// attn_prep / kv8_append.
constexpr int kStatusInvalidStepState = 4;

struct Args {
    const float *q;                // [n_head][D] f32, one decode token, unscaled
    const signed char *k_codes;    // [n_kv_head][cells][D]
    const unsigned short *k_scales;  // [n_kv_head][cells][D / 32]
    const signed char *v_codes;
    const unsigned short *v_scales;
    const unsigned *indices;       // [n_kv_head][row]
    const unsigned *counts;        // [n_kv_head]
    float *part;                   // NULL (single-block) or [n_head][splits][D + 2] f32
    float *out;                    // [n_head * D]
    const float *proj;             // NULL (no gate) or [n_head][2D] f32: sigmoid of the D half gates out
    int *status;
    int n_kv_head, n_head, head_dim, cells, row, splits;
    float scale;
};

__device__ inline float h2f(unsigned short bits) { return __half2float(__ushort_as_half(bits)); }

// Reduces eight per-lane partial sums (one per query head) over the 32 lanes with 9
// shuffles, verbatim from attn_decode_q8.cu: lane l with (l & 3) == 0 holds the full sum of
// head ((l >> 4) & 1) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1); the order is fixed.
// Wave hw handles query heads hw*8 .. min(hw*8 + 8, G) using kHeadWaves = GMax / 8 passes.
__device__ inline float reduce8(const float (&a)[8], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    float b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = h16 ? a[i + 4] : a[i], give = h16 ? a[i] : a[i + 4];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h8 ? b[i + 2] : b[i], give = h8 ? b[i] : b[i + 2];
        c[i] = keep + __shfl_xor_sync(full, give, 8);
    }
    const float keep = h4 ? c[1] : c[0], give = h4 ? c[0] : c[1];
    float d = keep + __shfl_xor_sync(full, give, 4);
    d += __shfl_xor_sync(full, d, 2);
    d += __shfl_xor_sync(full, d, 1);
    head = (h16 ? 4 : 0) + (h8 ? 2 : 0) + (h4 ? 1 : 0);
    return d;
}

__device__ inline float warp_max_a(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ inline float warp_sum_a(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

template <int GMax, bool Split>
__device__ void sparse_decode_run(Args a, int lo, int hi, int split) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D = a.head_dim, G = a.n_head / a.n_kv_head;
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)a.cells * D;
    const size_t scale_stride = (size_t)a.cells * groups;
    const unsigned *sel = a.indices + (size_t)kvh * a.row;
    const bool own = tid < D;

    constexpr int kHeadWaves = GMax / 8;
    // GMax=16 runs only with head_dim=128 (nch=1), keeping qv within register budget.
    constexpr int kMaxChunks = (GMax == 16) ? 1 : 2;
    __shared__ float s_sc[GMax][kTile + 1];          // scores, head-major, padded like production
    __shared__ __align__(16) float s_p[kTile][GMax]; // probabilities, key-major (float4 reads)
    __shared__ float s_corr[GMax];
    __shared__ float s_inv_l[GMax];                  // 1 / l per head for non-split normalize

    float4 qv[GMax][kMaxChunks];
    const int nch = D / 128;
    for (int g = 0; g < G; ++g) {
        const float *qh = a.q + ((size_t)(kvh * G + g)) * D;
        for (int c = 0; c < nch; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.scale; qv[g][c].y *= a.scale;
            qv[g][c].z *= a.scale; qv[g][c].w *= a.scale;
        }
    }
    float acc[GMax] = {};
    float m_run[kHeadWaves], l_run[kHeadWaves];
    for (int hw = 0; hw < kHeadWaves; ++hw) { m_run[hw] = -INFINITY; l_run[hw] = 0.f; }

    for (int base = lo; base < hi; base += kTile) {
        const int nvalid = min(kTile, hi - base);
        signed char vc[kTile];
        unsigned short vs[kTile];
        if (own) {
            const signed char *vcol = a.v_codes + (size_t)kvh * code_stride + tid;
            const unsigned short *vrow =
                a.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);
#pragma unroll 8
            for (int j = 0; j < kTile; ++j) {
                vc[j] = j < nvalid ? vcol[(size_t)sel[base + j] * D] : (signed char)0;
                vs[j] = j < nvalid ? vrow[(size_t)sel[base + j] * groups] : (unsigned short)0;
            }
        }
        // Phase 1: scores. Warp w scores selected keys w, w + 8, ...; dequantize K once per wave.
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const int cell = (int)sel[base + j];
                const signed char *kc = a.k_codes + (size_t)kvh * code_stride + (size_t)cell * D;
                const unsigned short *ks =
                    a.k_scales + (size_t)kvh * scale_stride + (size_t)cell * groups;
                float kf[4 * kMaxChunks];
                for (int c = 0; c < nch; ++c) {
                    const float sv = h2f(ks[4 * c + (lane >> 3)]);
                    const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                    kf[4 * c] = sv * (float)(signed char)(word & 0xff);
                    kf[4 * c + 1] = sv * (float)(signed char)((word >> 8) & 0xff);
                    kf[4 * c + 2] = sv * (float)(signed char)((word >> 16) & 0xff);
                    kf[4 * c + 3] = sv * (float)(signed char)((word >> 24) & 0xff);
                }
                for (int hw = 0; hw < kHeadWaves; ++hw) {
                    const int g_base = hw * 8;
                    float dots[8] = {};
                    for (int k = 0; k < 8 && g_base + k < G; ++k) {
                        const int g = g_base + k;
                        float p = qv[g][0].x * kf[0];
                        p = fmaf(qv[g][0].y, kf[1], p); p = fmaf(qv[g][0].z, kf[2], p);
                        p = fmaf(qv[g][0].w, kf[3], p);
                        for (int c = 1; c < nch; ++c) {
                            p = fmaf(qv[g][c].x, kf[4 * c], p);
                            p = fmaf(qv[g][c].y, kf[4 * c + 1], p);
                            p = fmaf(qv[g][c].z, kf[4 * c + 2], p);
                            p = fmaf(qv[g][c].w, kf[4 * c + 3], p);
                        }
                        dots[k] = p;
                    }
                    int head;
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0 && g_base + head < G) s_sc[g_base + head][j] = sum;
                }
            }
        }
        __syncthreads();
        // Phase 2: online softmax per query head wave in the fixed order of attn_q8_part_k.
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = hw * 8 + warp;
            if (head < G) {
                float m_new = m_run[hw];
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid ? s_sc[head][j] : -INFINITY;
                    m_new = fmaxf(m_new, warp_max_a(sc));
                }
                const float corr = expf(m_run[hw] - m_new);
                float psum = 0.f;
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid ? s_sc[head][j] : -INFINITY;
                    const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                    psum += p;
                    s_p[j][head] = p;
                }
                l_run[hw] = l_run[hw] * corr + warp_sum_a(psum);
                m_run[hw] = m_new;
                if (lane == 0) s_corr[head] = corr;
            }
        }
        __syncthreads();
        // Phase 3: acc[g] += p[g][j] * V[j][tid] across all G query heads.
        for (int g = 0; g < G; ++g) acc[g] *= s_corr[g];
        if (own) {
#pragma unroll 4
            for (int j = 0; j < kTile; ++j) {
                const float v = h2f(vs[j]) * (float)vc[j];
                for (int hw = 0; hw < kHeadWaves; ++hw) {
                    const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][hw * 8]);
                    const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][hw * 8 + 4]);
                    acc[hw * 8 + 0] = fmaf(pa.x, v, acc[hw * 8 + 0]);
                    acc[hw * 8 + 1] = fmaf(pa.y, v, acc[hw * 8 + 1]);
                    acc[hw * 8 + 2] = fmaf(pa.z, v, acc[hw * 8 + 2]);
                    acc[hw * 8 + 3] = fmaf(pa.w, v, acc[hw * 8 + 3]);
                    acc[hw * 8 + 4] = fmaf(pb.x, v, acc[hw * 8 + 4]);
                    acc[hw * 8 + 5] = fmaf(pb.y, v, acc[hw * 8 + 5]);
                    acc[hw * 8 + 6] = fmaf(pb.z, v, acc[hw * 8 + 6]);
                    acc[hw * 8 + 7] = fmaf(pb.w, v, acc[hw * 8 + 7]);
                }
            }
        }
    }

    if constexpr (!Split) {
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = hw * 8 + warp;
            if (head < G && lane == 0) s_inv_l[head] = l_run[hw] > 0.f ? 1.f / l_run[hw] : 0.f;
        }
        __syncthreads();
        if (own) {
            for (int g = 0; g < G; ++g) {
                const float sig =
                    a.proj == NULL
                        ? 1.f
                        : 1.f / (1.f + expf(-a.proj[(size_t)(kvh * G + g) * 2 * D + D + tid]));
                a.out[(size_t)(kvh * G + g) * D + tid] = acc[g] * s_inv_l[g] * sig;
            }
        }
    } else {
        const size_t part_stride = (size_t)D + 2;
        if (own) {
            for (int g = 0; g < G; ++g) {
                const size_t h = (size_t)(kvh * G + g);
                a.part[(h * (size_t)a.splits + (size_t)split) * part_stride + (size_t)tid] = acc[g];
            }
        }
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = hw * 8 + warp;
            if (head < G && lane == 0) {
                const size_t h = (size_t)(kvh * G + head);
                float *p = a.part + (h * (size_t)a.splits + (size_t)split) * part_stride;
                p[D] = m_run[hw];
                p[D + 1] = l_run[hw];
            }
        }
    }
}

// Validates the KV head's index range before any output/partial write.
__device__ bool validate_sparse_selection(const Args &a, int kvh, int lo, int hi, unsigned count) {
    const int tid = threadIdx.x;
    const unsigned *sel = a.indices + (size_t)kvh * a.row;
    __shared__ int s_bad;
    if (tid == 0) s_bad = (*a.status & kStatusInvalidStepState) ? 1 : 0;
    __syncthreads();
    if (count > (unsigned)a.row) {
        if (tid == 0) s_bad = 1;
    } else if (!s_bad) {
        bool bad = false;
        for (int i = lo + tid; i < hi; i += kThreads) {
            if (sel[i] >= (unsigned)a.cells) bad = true;
        }
        if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return false;
    }
    return true;
}

template <int GMax>
__global__ void __launch_bounds__(kThreads) sparse_decode_k(Args a) {
    const int kvh = blockIdx.x;
    const unsigned count = a.counts[kvh];
    const int n_keys = count <= (unsigned)a.row ? (int)count : 0;
    if (!validate_sparse_selection(a, kvh, 0, n_keys, count)) return;
    sparse_decode_run<GMax, false>(a, 0, n_keys, 0);
}

template <int GMax>
__global__ void __launch_bounds__(kThreads) sparse_decode_part_k(Args a) {
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D = a.head_dim, G = a.n_head / a.n_kv_head;
    const unsigned count = a.counts[kvh];
    const int n_keys = count <= (unsigned)a.row ? (int)count : 0;
    const int n_tiles = (n_keys + kTile - 1) / kTile;
    const int t_per = n_tiles > 0 ? (n_tiles + a.splits - 1) / a.splits : 0;
    const int t0 = split * t_per;
    const int t1 = min(t0 + t_per, n_tiles);
    const int lo = t0 * kTile;
    const int hi = min(t1 * kTile, n_keys);
    if (!validate_sparse_selection(a, kvh, lo, hi, count)) return;
    if (lo >= hi) {
        const size_t part_stride = (size_t)D + 2;
        if (tid < D) {
            for (int g = 0; g < G; ++g) {
                const size_t h = (size_t)(kvh * G + g);
                a.part[(h * (size_t)a.splits + (size_t)split) * part_stride + (size_t)tid] = 0.f;
            }
        }
        for (int head = warp; head < G; head += 8) {
            if (lane == 0) {
                const size_t h = (size_t)(kvh * G + head);
                float *p = a.part + (h * (size_t)a.splits + (size_t)split) * part_stride;
                p[D] = -INFINITY;
                p[D + 1] = 0.f;
            }
        }
        return;
    }
    sparse_decode_run<GMax, true>(a, lo, hi, split);
}

// Deterministic fixed-order split-K combine: grid n_head, head_dim threads.
// Refuses cleanly without touching `out` if any upstream/partial launch set mask 4 in *status.
__global__ void __launch_bounds__(256) sparse_decode_combine_k(Args a) {
    if (*a.status & kStatusInvalidStepState) return;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int D = a.head_dim;
    const int S = a.splits;
    const size_t part_stride = (size_t)D + 2;
    const float *hpart = a.part + (size_t)h * (size_t)S * part_stride;

    __shared__ float s_m[kMaxSplits];
    __shared__ float s_l[kMaxSplits];
    __shared__ float s_w[kMaxSplits];
    __shared__ float s_inv_l;

    if (d < S) {
        s_m[d] = hpart[(size_t)d * part_stride + (size_t)D];
        s_l[d] = hpart[(size_t)d * part_stride + (size_t)D + 1];
    }
    __syncthreads();
    if (d == 0) {
        bool has_nan = false;
        float m_max = -INFINITY;
        for (int s = 0; s < S; ++s) {
            if (isnan(s_l[s]) || isnan(s_m[s])) {
                has_nan = true;
            } else if (s_l[s] > 0.f) {
                m_max = fmaxf(m_max, s_m[s]);
            }
        }
        float l_sum = 0.f;
        for (int s = 0; s < S; ++s) {
            const float w = (s_l[s] > 0.f) ? expf(s_m[s] - m_max) : 0.f;
            s_w[s] = w;
            l_sum += s_l[s] * w;
        }
        s_inv_l = (has_nan || isnan(l_sum)) ? NAN : (l_sum > 0.f ? (1.f / l_sum) : 0.f);
    }
    __syncthreads();

    float acc = 0.f;
    const float *col = hpart + (size_t)d;
    for (int s = 0; s < S; ++s) {
        const float w = s_w[s];
        if (w != 0.f) acc = fmaf(w, col[(size_t)s * part_stride], acc);
    }
    const float sig =
        a.proj == NULL ? 1.f : 1.f / (1.f + expf(-a.proj[(size_t)h * 2 * D + D + d]));
    a.out[(size_t)h * D + d] = acc * s_inv_l * sig;
}

bool aligned_to(const void *p, uintptr_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

bool valid_common_geometry(int n_kv_head, int n_head, int head_dim, int cells, int row,
                           const void *proj) {
    if (!(n_kv_head >= 1 && n_kv_head <= 64)) return false;
    if (n_head % n_kv_head != 0) return false;
    const int g = n_head / n_kv_head;
    if (head_dim != 128 && head_dim != 256) return false;
    const int max_g = head_dim == 128 ? 16 : 8;
    if (!(g >= 1 && g <= max_g)) return false;
    if (!(cells >= 1 && (long long)cells <= 0x3fffffffLL)) return false;
    if (!(row >= 1 && row <= (1 << 24))) return false;
    return !proj || aligned_to(proj, 4);
}

bool valid_args(const inference_cuda_sparse_decode_args *in) {
    if (!in->q || !in->k_codes || !in->k_scales || !in->v_codes || !in->v_scales ||
        !in->indices || !in->counts || !in->out || !in->status) {
        return false;
    }
    if (!valid_common_geometry(in->n_kv_head, in->n_head, in->head_dim, in->cells, in->row,
                               in->proj)) {
        return false;
    }
    return aligned_to(in->q, 16) && aligned_to(in->out, 16) &&
           aligned_to(in->k_codes, 4) && aligned_to(in->v_codes, 4) &&
           aligned_to(in->k_scales, 2) && aligned_to(in->v_scales, 2) &&
           aligned_to(in->indices, 4) && aligned_to(in->counts, 4) &&
           aligned_to(in->status, 4);
}

bool valid_split_args(const inference_cuda_sparse_decode_split_args *in) {
    if (!in->q || !in->k_codes || !in->k_scales || !in->v_codes || !in->v_scales ||
        !in->indices || !in->counts || !in->part || !in->out || !in->status) {
        return false;
    }
    if (!valid_common_geometry(in->n_kv_head, in->n_head, in->head_dim, in->cells, in->row,
                               in->proj)) {
        return false;
    }
    if (!(in->splits >= 1 && in->splits <= kMaxSplits)) return false;
    return aligned_to(in->q, 16) && aligned_to(in->part, 4) && aligned_to(in->out, 16) &&
           aligned_to(in->k_codes, 4) && aligned_to(in->v_codes, 4) &&
           aligned_to(in->k_scales, 2) && aligned_to(in->v_scales, 2) &&
           aligned_to(in->indices, 4) && aligned_to(in->counts, 4) &&
           aligned_to(in->status, 4);
}

}  // namespace

extern "C" int inference_cuda_sparse_decode_launch(const inference_cuda_sparse_decode_args *in,
                                                   void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!in || !valid_args(in)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Args a{};
        a.q = (const float *)in->q;
        a.k_codes = (const signed char *)in->k_codes;
        a.k_scales = (const unsigned short *)in->k_scales;
        a.v_codes = (const signed char *)in->v_codes;
        a.v_scales = (const unsigned short *)in->v_scales;
        a.indices = (const unsigned *)in->indices;
        a.counts = (const unsigned *)in->counts;
        a.part = NULL;
        a.out = (float *)in->out;
        a.proj = (const float *)in->proj;
        a.status = (int *)in->status;
        a.n_kv_head = in->n_kv_head;
        a.n_head = in->n_head;
        a.head_dim = in->head_dim;
        a.cells = in->cells;
        a.row = in->row;
        a.splits = 1;
        a.scale = in->scale;
        if (in->n_head / in->n_kv_head <= 8) {
            sparse_decode_k<8><<<in->n_kv_head, kThreads, 0, (cudaStream_t)stream>>>(a);
        } else {
            sparse_decode_k<16><<<in->n_kv_head, kThreads, 0, (cudaStream_t)stream>>>(a);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_decode_split_launch(
    const inference_cuda_sparse_decode_split_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!in || !valid_split_args(in)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Args a{};
        a.q = (const float *)in->q;
        a.k_codes = (const signed char *)in->k_codes;
        a.k_scales = (const unsigned short *)in->k_scales;
        a.v_codes = (const signed char *)in->v_codes;
        a.v_scales = (const unsigned short *)in->v_scales;
        a.indices = (const unsigned *)in->indices;
        a.counts = (const unsigned *)in->counts;
        a.part = (float *)in->part;
        a.out = (float *)in->out;
        a.proj = (const float *)in->proj;
        a.status = (int *)in->status;
        a.n_kv_head = in->n_kv_head;
        a.n_head = in->n_head;
        a.head_dim = in->head_dim;
        a.cells = in->cells;
        a.row = in->row;
        a.splits = in->splits;
        a.scale = in->scale;
        dim3 grid((unsigned)in->n_kv_head, (unsigned)in->splits, 1u);
        if (in->n_head / in->n_kv_head <= 8) {
            sparse_decode_part_k<8><<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        } else {
            sparse_decode_part_k<16><<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err != INFERENCE_CUDA_OK) {
            report_stage(out_stage, failure.stage);
            return (int)failure.err;
        }
        sparse_decode_combine_k<<<in->n_head, in->head_dim, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
