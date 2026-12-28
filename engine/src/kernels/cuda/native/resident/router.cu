/*
 * The device router of the resident Qwen3.6 decode step.
 *
 * Routing runs on the device so that the expert ids never reach the host. The code is original
 * CUDA C for
 * sm_86 (sm_72 compiles), written from the shapes of this repository.
 *
 * Rule (the same as family/route.rs::route_experts with Router::SoftmaxTopK { renorm: true } and
 * as the qwen35moe graph of the pinned llama.cpp): p = softmax(x . W^T) over n_expert logits,
 * with the max, the exp, the sum and the divide all done in f32 here (the CPU path of
 * qwen36/host.rs takes the max in f32, the exp and the sum in f64, and rounds each p to f32);
 * take the top_k probabilities, larger first and the lower expert index first on a tie;
 * weight_i = p_i / (p_0 + ... + p_{k-1}), the sum taken sequentially in rank order. The
 * shared-expert gate is sigmoid(x . w_shared); it is optional (w_shared and shared_gate both NULL
 * for a family without a shared expert). n_expert (up to 512) and top_k (up to 32) are
 * run-time values.
 *
 * Two launches on one stream:
 *   router_logits_k  grid ((rows + 1) / 2, m) with rows = n_expert + (w_shared ? 1 : 0), 64
 *                    threads. One warp per row of W; the extra row n_expert is w_shared. This is
 *                    the bandwidth part (2.1 MB of f32 weights per layer), and it is the decode
 *                    kernel: every token re-reads W.
 *   router_logits_tiled_k  the same logits, bit for bit (see there for one sign of zero), for
 *                    a launch `tiled` admits (a prefill chunk): a warp takes 4 rows of W against 8 tokens, so each load of W serves 8
 *                    tokens and each load of x serves 4 rows of W.
 *   router_select_k  grid m, 32 threads. One warp per row: softmax, top_k rounds of a warp-wide
 *                    best-of, renormalization, gate, fault check. No shared memory, no barrier.
 *                    Lane l holds experts l, l + 32, ...: 8 of them up to 256 experts (the
 *                    Qwen3.6 instance, unchanged), 16 up to 512 (Flash-Next).
 * Every reduction has a fixed order and there is no float atomic. The only atomic is an integer
 * OR of one status bit, which is order independent. Both logits kernels keep the order of
 * router_logits_k (see there), so a row's logits do not depend on the kernel or on the other rows
 * of the launch; a different order would move the logits by rounding and could flip an expert.
 *
 * A row is faulty when a logit is not finite, when the softmax denominator or the sum of the
 * selected probabilities is not a finite positive number, or when the gate is not finite. A
 * faulty row gets ids -1 (the expert kernels write NaN for an id outside [0, count) and read no
 * weight), weights 0, gate 0, and kRouterStatusBit is OR-ed into *status.
 * Differences from the CPU path, on purpose and on rows no healthy model produces: a -inf logit
 * is valid on the CPU (exp(-inf) = 0) and faulty here; a non-finite shared-gate dot is faulty
 * here, while the CPU computes sigmoid of it and returns NaN without an error.
 */
#include <cuda_runtime.h>
#include <stdint.h>

#include "../abi.h"
#include "../device.h"
#include "router.h"


namespace {

constexpr int kRouterMaxExperts = 512;  // lane l owns experts l, l + 32, ... (16 per lane)
constexpr int kNarrowExperts = 256;     // up to here a lane holds 8 (router_select_k<.., 8>)
constexpr int kRouterMaxTop = 32;       // lane r keeps the winner of round r
constexpr int kRouterMaxRows = 4096;
constexpr int kRouterStatusBit = 1;     // OR-ed into *status for a faulty row
constexpr int kLogitChunk = 16;         // float4 loads in flight per operand and lane
constexpr int kLogitWarps = 2;          // rows of W per block; 2 was the fastest of 2, 4, 8
// router_logits_tiled_k: a warp tile is kTileExperts rows of W by kTileTokens rows of x, so the 32
// lanes end with one output each; a block is kTileWarpsE by kTileWarpsT warp tiles. A step does 12
// float4 loads for 128 fmaf, so the load pipe rather than the fma rate sets the speed, and the
// tile is as large as the registers of a lane allow (128 running sums and 12 float4 operands).
// Of the 4 x 4, 4 x 8 and 8 x 4 tiles in 1 to 8 warps per block, 4 x 8 with 2 x 2 warps was within
// 5% of the best (8 x 4 with 2 x 4 warps, which fills the register file with one block).
constexpr int kTileExperts = 4;
constexpr int kTileTokens = 8;
constexpr int kTileWarpsE = 2;
constexpr int kTileWarpsT = 2;
constexpr int kTileThreads = kTileWarpsE * kTileWarpsT * 32;
// Below one tile of tokens the tiled kernel has too little to share: it was slower than
// router_logits_k at 2 to 4 rows and equal at 5, so decode-sized launches keep the decode kernel.
constexpr int kTiledMinRows = 8;
// A tiled launch of fewer blocks than this leaves the card idle: 8 rows of W against 8 to 16
// tokens is one block, which took 23 to 29 us where router_logits_k's 32 to 64 blocks take a few.
constexpr int kTiledMinBlocks = 4;

// Whether `m` tokens against `rows` rows of W take the tiled kernel.
inline bool tiled(int rows, int m) {
    const int blocks = ((rows + kTileExperts * kTileWarpsE - 1) / (kTileExperts * kTileWarpsE)) *
                       ((m + kTileTokens * kTileWarpsT - 1) / (kTileTokens * kTileWarpsT));
    return m >= kTiledMinRows && blocks >= kTiledMinBlocks;
}

__device__ inline float warp_sum_r(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max_r(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// One warp per row of w; row n_expert is w_shared. Lane l sums the float4 columns l, l + 32, ...
// with four running sums in column order, then the 32 lanes combine by an xor tree.
// logits is [m][n_expert + 1]; the last column is the shared-gate dot.
template <int Chunk = kLogitChunk>
__global__ void __launch_bounds__(kLogitWarps * 32)
router_logits_k(const float *x, const float *w, const float *w_shared, float *logits, int hidden,
                int n_expert, int logit_stride) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = blockIdx.x * kLogitWarps + warp, t = blockIdx.y;
    // Row n_expert is w_shared; without a shared gate it does not exist (w_shared is NULL), and the
    // whole warp returns, so the shuffles below always run with all 32 lanes.
    if (e > n_expert || (e == n_expert && w_shared == NULL)) {
        return;
    }
    const float4 *wr =
        reinterpret_cast<const float4 *>(e < n_expert ? w + (size_t)e * hidden : w_shared);
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)t * hidden);
    const int n4 = hidden / 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int base = 0; base < n4; base += 32 * Chunk) {
        float4 wv[Chunk], xv[Chunk];
#pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            const int i = base + j * 32 + lane;
            const bool in = i < n4;
            wv[j] = in ? __ldg(wr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
            xv[j] = in ? __ldg(xr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            acc.x = fmaf(wv[j].x, xv[j].x, acc.x);
            acc.y = fmaf(wv[j].y, xv[j].y, acc.y);
            acc.z = fmaf(wv[j].z, xv[j].z, acc.z);
            acc.w = fmaf(wv[j].w, xv[j].w, acc.w);
        }
    }
    const float s = warp_sum_r((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0) {
        logits[(size_t)t * logit_stride + e] = s;
    }
}

void launch_router_logits(dim3 grid, cudaStream_t s, const float *x, const float *w,
                          const float *w_shared, float *logits, int hidden, int n_expert,
                          int logit_stride) {
    if ((hidden % (4 * 32 * 4)) == 0) {
        // Hidden divides 512 float4 columns cleanly (0 trailing pad cols): Chunk=4 quarters
        // register pressure (~48 regs vs 150) while preserving exact sequential fmaf order.
        router_logits_k<4><<<grid, kLogitWarps * 32, 0, s>>>(
            x, w, w_shared, logits, hidden, n_expert, logit_stride);
    } else {
        router_logits_k<kLogitChunk><<<grid, kLogitWarps * 32, 0, s>>>(
            x, w, w_shared, logits, hidden, n_expert, logit_stride);
    }
}

// Every lane holds a partial sum of each of 32 values, v[j] being its partial of value j. Returns
// the total of value `lane` for the lane `lane`, summed over the 32 lanes in the order of
// warp_sum_r: at each step o = 16, 8, 4, 2, 1 a lane adds its partner's copy (lane ^ o) to its own,
// but a lane keeps and adds only one half of the values (the upper half when it has bit o set) and
// sends the other half, so a step costs half the shuffles of the step before it and the 32 values
// take 31 shuffles instead of the 160 of 32 calls of warp_sum_r. An addition commutes, so the lane
// that keeps a value gets the same bits as either lane of the pair would in the butterfly.
__device__ inline float lane_sums32(float (&v)[32], int lane) {
    int kept = 32;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        kept >>= 1;
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < kept) {
                const float sent = upper ? v[j] : v[j + kept];
                const float own = upper ? v[j + kept] : v[j];
                v[j] = own + __shfl_xor_sync(0xffffffffu, sent, o);
            }
        }
    }
    return v[0];
}

// One step of router_logits_tiled_k: float4 column i of kTileExperts rows of W and of kTileTokens
// rows of x, into the running sums of every pair. A column past the row (in false) adds the exact
// zero product the decode kernel adds there.
__device__ inline void tile_step(float4 (&acc)[kTileExperts][kTileTokens],
                                 const float4 *const (&wr)[kTileExperts],
                                 const float4 *const (&xr)[kTileTokens], int i, bool in) {
    float4 wv[kTileExperts], xv[kTileTokens];
#pragma unroll
    for (int r = 0; r < kTileExperts; ++r) {
        wv[r] = in ? __ldg(wr[r] + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int s = 0; s < kTileTokens; ++s) {
        xv[s] = in ? __ldg(xr[s] + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int r = 0; r < kTileExperts; ++r) {
#pragma unroll
        for (int s = 0; s < kTileTokens; ++s) {
            acc[r][s].x = fmaf(wv[r].x, xv[s].x, acc[r][s].x);
            acc[r][s].y = fmaf(wv[r].y, xv[s].y, acc[r][s].y);
            acc[r][s].z = fmaf(wv[r].z, xv[s].z, acc[r][s].z);
            acc[r][s].w = fmaf(wv[r].w, xv[s].w, acc[r][s].w);
        }
    }
}

// The prefill logits: the dot products of router_logits_k with the same bits, for m rows at once.
// A warp takes a tile of kTileExperts rows of W (row n_expert is w_shared) by kTileTokens rows of
// x, so W is read once per tile of tokens instead of once per token. The order of every dot
// product is the one of router_logits_k and must stay so: lane l keeps four running sums over the
// float4 columns l, l + 32, ... in column order with fmaf, adds them as (x + y) + (z + w), and the
// 32 lanes combine by the xor tree of warp_sum_r (lane_sums32 does 32 of these trees at once).
// A tile past the last row of W or x reads a valid row instead (the first row of W, the last of x)
// and stores nothing. logits is [m][n_expert + 1], as for router_logits_k.
// The logits equal those of router_logits_k bit for bit, with one theoretical exception. A running
// sum is -0 only when its first product underflows to -0, and the decode kernel adds a +0 product
// for every column past the row in its last chunk of 512 columns, which turns a -0 into +0, while
// this kernel adds them only in its last step of 32 columns. So when hidden / 4 is not a multiple
// of 512, a logit that is exactly zero can differ in the sign of its zero. At hidden 2048 neither
// kernel adds a padded column and they cannot differ.
__global__ void __launch_bounds__(kTileThreads)
router_logits_tiled_k(const float *x, const float *w, const float *w_shared, float *logits,
                      int hidden, int n_expert, int m, int logit_stride) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e0 = (blockIdx.x * kTileWarpsE + warp % kTileWarpsE) * kTileExperts;
    const int t0 = (blockIdx.y * kTileWarpsT + warp / kTileWarpsE) * kTileTokens;
    const int rows = n_expert + (w_shared != NULL ? 1 : 0);
    if (e0 >= rows || t0 >= m) {
        return;  // the whole warp, so the shuffles below always run with all 32 lanes
    }
    const float4 *wr[kTileExperts], *xr[kTileTokens];
#pragma unroll
    for (int r = 0; r < kTileExperts; ++r) {
        const int e = e0 + r;
        const bool shared_row = e == n_expert && w_shared != NULL;
        wr[r] = reinterpret_cast<const float4 *>(
            e < n_expert ? w + (size_t)e * hidden : (shared_row ? w_shared : w));
    }
#pragma unroll
    for (int s = 0; s < kTileTokens; ++s) {
        xr[s] = reinterpret_cast<const float4 *>(x + (size_t)min(t0 + s, m - 1) * hidden);
    }
    float4 acc[kTileExperts][kTileTokens];
#pragma unroll
    for (int r = 0; r < kTileExperts; ++r) {
#pragma unroll
        for (int s = 0; s < kTileTokens; ++s) {
            acc[r][s] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const int n4 = hidden / 4;
    const int full = n4 / 32;  // columns 0 .. 32 * full - 1 have all 32 lanes inside the row
#pragma unroll 2
    for (int k = 0; k < full; ++k) {
        tile_step(acc, wr, xr, k * 32 + lane, true);
    }
    if (n4 % 32 != 0) {
        const int i = full * 32 + lane;
        tile_step(acc, wr, xr, i, i < n4);
    }
    float part[32];  // output s * kTileExperts + r: token t0 + s against row e0 + r
#pragma unroll
    for (int r = 0; r < kTileExperts; ++r) {
#pragma unroll
        for (int s = 0; s < kTileTokens; ++s) {
            part[s * kTileExperts + r] =
                (acc[r][s].x + acc[r][s].y) + (acc[r][s].z + acc[r][s].w);
        }
    }
    const float sum = lane_sums32(part, lane);
    const int e = e0 + lane % kTileExperts, t = t0 + lane / kTileExperts;
    if (e < rows && t < m) {
        logits[(size_t)t * logit_stride + e] = sum;
    }
}

// True when (pa, ia) ranks before (pb, ib): larger probability first, then the lower index.
__device__ inline bool before(float pa, int ia, float pb, int ib) {
    return pa > pb || (pa == pb && ia < ib);
}

// The host rounds exp to F32 before the addition and reciprocal. A double
// exponential narrows CUDA's expf approximation error before that F32 rounding.
__device__ inline float host_rounded_sigmoid(float logit) {
    const float exponential = __double2float_rn(exp(-double(logit)));
    return __fdiv_rn(1.f, __fadd_rn(1.f, exponential));
}

/* Per is the experts a lane holds: n_expert <= Per * 32. With Biased, the experts are ranked by
 * score + bias[e] while the weights stay the unbiased scores; router.h states the two profiles
 * and HostRounded selects the host-rounded one. Without a bias the kernel is the original one. */
template <bool Sigmoid, bool Biased, int Per, bool HostRounded = false>
__global__ void __launch_bounds__(32)
router_select_k(const float *logits, int *ids, float *weights, float *shared_gate, int *status,
                int n_expert, int top_k, int logit_stride, const float *bias, float floor,
                float scale) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float *lg = logits + (size_t)t * logit_stride;
    float p[Per];
    bool bad = false;
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        const int e = k * 32 + lane;
        p[k] = e < n_expert ? lg[e] : -INFINITY;
        bad |= e < n_expert && !isfinite(p[k]);
        mx = fmaxf(mx, p[k]);
    }
    mx = warp_max_r(mx);
    float zsum = 0.f;
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        if ((k * 32 + lane) >= n_expert) {
            p[k] = 0.f;
        } else if constexpr (Biased && HostRounded) {
            p[k] = host_rounded_sigmoid(p[k]);
        } else {
            p[k] = Sigmoid ? 1.f / (1.f + expf(-p[k])) : expf(p[k] - mx);
        }
        zsum += p[k];
    }
    const float z = warp_sum_r(zsum);
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        // Sigmoid scores stay F32 and unnormalized until the selected-rank sum below.
        // Normalizing all scores here can create extra ties through F32 rounding.
        p[k] = (k * 32 + lane) < n_expert ? (Sigmoid ? p[k] : p[k] / z) : -1.f;
    }
    float rank[Per];
    if constexpr (Biased) {
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const int expert = k * 32 + lane;
            rank[k] = expert < n_expert ? __fadd_rn(p[k], bias[expert]) : -INFINITY;
            // Raon-1's kernel-rounded profile keeps mainline behaviour for a non-finite bias.
            if constexpr (HostRounded) {
                bad |= expert < n_expert && !isfinite(rank[k]);
            }
        }
    }
    const auto ranks_before = [](float a, int ia, float b, int ib) {
        if constexpr (Biased && HostRounded) {
            // Match Rust total_cmp for finite signed zeros.
            if (a == b && signbit(a) != signbit(b)) return !signbit(a);
        }
        return before(a, ia, b, ib);
    };
    float my_p = 0.f, sum = 0.f;
    int my_i = -1;
    for (int r = 0; r < top_k; ++r) {
        float bp = Biased ? -INFINITY : -2.f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const float candidate = Biased ? rank[k] : p[k];
            if (ranks_before(candidate, k * 32 + lane, bp, bi)) {
                bp = candidate;
                bi = k * 32 + lane;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ranks_before(op, oi, bp, bi)) {
                bp = op;
                bi = oi;
            }
        }
        float selected = Biased ? 0.f : bp;
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            if (bi == k * 32 + lane) {
                if constexpr (Biased) {
                    rank[k] = -INFINITY;
                    selected = p[k];
                } else {
                    p[k] = -1.f;
                }
            }
        }
        if constexpr (Biased) {
            // Broadcast the unbiased score from the winning lane.
            selected = __shfl_sync(0xffffffffu, selected, bi % 32);
        }
        sum = Biased ? __fadd_rn(sum, selected) : sum + selected;
        if (lane == r) {
            my_p = selected;
            my_i = bi;
        }
    }
    const float g = shared_gate != NULL ? lg[n_expert] : 0.f;
    // Only the host-rounded profile has a floor to normalize an empty sum by: every other
    // instantiation faults on it.
    const bool fault = __any_sync(0xffffffffu, bad) || !isfinite(sum) || !isfinite(g) ||
                       (!(Biased && HostRounded) &&
                        (!isfinite(z) || z <= 0.f || sum <= 0.f));
    const float denominator = Biased ? fmaxf(sum, floor) : sum;
    if (lane < top_k) {
        ids[(size_t)t * top_k + lane] = fault ? -1 : my_i;
        const float weight = Biased
            ? __fmul_rn(scale, __fdiv_rn(my_p, denominator)) : my_p / denominator;
        weights[(size_t)t * top_k + lane] = fault ? 0.f : weight;
    }
    if (lane == 0) {
        if (shared_gate != NULL) {
            shared_gate[t] = fault ? 0.f : 1.f / (1.f + expf(-g));
        }
        if (fault) {
            atomicOr(status, kRouterStatusBit);  // idempotent: the order of faulty rows is moot
        }
    }
}

/* The selection kernel's operands. */
struct SelectArgs {
    const float *logits;
    int *ids;
    float *weights;
    float *shared_gate;
    int *status;
    int m, n_expert, top_k, logit_stride;
    const float *bias = NULL;
    float floor = 0.f;
    float scale = 1.f;
    int bias_profile = INFERENCE_CUDA_ROUTER_BIAS_KERNEL_ROUNDED;
};

/* Multi-warp biased-sigmoid selector: computes sigmoid(logit) (including 1:64 f64 exp under
 * HostRounded) and logit+bias in parallel across all active threads (1 expert/thread up to 256),
 * then runs exact warp-0 top_k selection in registers over MaxPer*32 slots. */
__device__ __forceinline__ bool router_ranks_before(bool host_rounded, float a, int ia, float b, int ib) {
    if (host_rounded && a == b && signbit(a) != signbit(b)) {
        return !signbit(a);
    }
    return before(a, ia, b, ib);
}

/* Parallel multi-warp selector for Sigmoid+Biased with 32 < n_expert <= 256 and nwarps * top_k
 * <= 128: evaluates sigmoid+bias in 1 expert/thread (HostRounded uses host_rounded_sigmoid(l) and
 * rank-ordered __fadd_rn summation for host f32 bit parity; KernelRounded keeps expf(-l) and
 * warp_sum_r), bitonic-sorts each 32-expert warp in registers, writes top_k candidates per warp
 * via a single __syncthreads_or barrier, and extracts the global top_k in warp 0 using per-lane
 * pre-sorted MaxPer stacks and 5-step butterfly reductions (1 barrier total per token, 0 SMEM
 * merge passes). */
template <bool HostRounded, int MaxPer>
__global__ void __launch_bounds__(256)
router_select_sigmoid_biased_fast_k(const float *logits, int *ids, float *weights, float *shared_gate,
                                    int *status, int n_expert, int top_k, int logit_stride,
                                    const float *bias, float floor, float scale) {
    static_assert(MaxPer >= 1 && MaxPer <= 4, "MaxPer must be 1..4 (up to 128 candidates)");
    __shared__ float s_p[32 * MaxPer];
    __shared__ float s_rank[32 * MaxPer];
    __shared__ int s_idx[32 * MaxPer];
    __shared__ float s_wsum[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    const float *lg = logits + (size_t)t * logit_stride;
    bool bad = false;
    float my_p = 0.f;
    float my_r = -INFINITY;
    float zsum = 0.f;
    if (tid < n_expert) {
        const float l = lg[tid];
        bad = !isfinite(l);
        if constexpr (HostRounded) {
            my_p = host_rounded_sigmoid(l);
            my_r = __fadd_rn(my_p, bias[tid]);
            bad |= !isfinite(my_r);
        } else {
            my_p = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-l)));
            my_r = __fadd_rn(my_p, bias[tid]);
        }
        zsum = my_p;
    }
    int my_i = tid;
    if constexpr (!HostRounded) {
        const float ws = warp_sum_r(zsum);
        if (lane == 0) {
            s_wsum[warp] = ws;
        }
    }
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = (k == 32) ? true : ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float or_v = __shfl_xor_sync(0xffffffffu, my_r, j);
            const float op_v = __shfl_xor_sync(0xffffffffu, my_p, j);
            const int oi_v = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool partner_hi = ((lane & j) != 0);
            const bool swap_needed = partner_hi
                ? (asc ? router_ranks_before(HostRounded, my_r, my_i, or_v, oi_v)
                       : router_ranks_before(HostRounded, or_v, oi_v, my_r, my_i))
                : (asc ? router_ranks_before(HostRounded, or_v, oi_v, my_r, my_i)
                       : router_ranks_before(HostRounded, my_r, my_i, or_v, oi_v));
            if (swap_needed) {
                my_r = or_v;
                my_p = op_v;
                my_i = oi_v;
            }
        }
    }
    if (lane < top_k) {
        const int dst = warp * top_k + lane;
        s_rank[dst] = my_r;
        s_p[dst] = my_p;
        s_idx[dst] = my_i;
    }
    const bool any_bad = __syncthreads_or(bad);
    if (tid >= 32) {
        return;
    }

    const int total = nwarps * top_k;
    float cr[MaxPer];
    float cp[MaxPer];
    int ci[MaxPer];
#pragma unroll
    for (int s = 0; s < MaxPer; ++s) {
        const int pos = lane + s * 32;
        if (pos < total) {
            cr[s] = s_rank[pos];
            cp[s] = s_p[pos];
            ci[s] = s_idx[pos];
        } else {
            cr[s] = -INFINITY;
            cp[s] = 0.f;
            ci[s] = 0x7fffffff;
        }
    }
    if constexpr (MaxPer >= 2) {
        auto swap_cand = [&](int a, int b) {
            if (router_ranks_before(HostRounded, cr[b], ci[b], cr[a], ci[a])) {
                const float tr = cr[a];
                const float tp = cp[a];
                const int ti = ci[a];
                cr[a] = cr[b];
                cp[a] = cp[b];
                ci[a] = ci[b];
                cr[b] = tr;
                cp[b] = tp;
                ci[b] = ti;
            }
        };
        if constexpr (MaxPer == 2) {
            swap_cand(0, 1);
        } else if constexpr (MaxPer == 3) {
            swap_cand(0, 1);
            swap_cand(1, 2);
            swap_cand(0, 1);
        } else if constexpr (MaxPer == 4) {
            swap_cand(0, 1);
            swap_cand(2, 3);
            swap_cand(0, 2);
            swap_cand(1, 3);
            swap_cand(1, 2);
        }
    }

    float out_p = 0.f;
    int out_i = 0;
    float sum = 0.f;
    for (int k = 0; k < top_k; ++k) {
        float br = cr[0];
        int bi = ci[0];
        int blane = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float or_v = __shfl_xor_sync(0xffffffffu, br, off);
            const int oi_v = __shfl_xor_sync(0xffffffffu, bi, off);
            const int olane = __shfl_xor_sync(0xffffffffu, blane, off);
            if (router_ranks_before(HostRounded, or_v, oi_v, br, bi)) {
                br = or_v;
                bi = oi_v;
                blane = olane;
            }
        }
        const float win_p = __shfl_sync(0xffffffffu, cp[0], blane);
        if constexpr (HostRounded) {
            sum = __fadd_rn(sum, win_p);
        }
        if (lane == k) {
            out_p = win_p;
            out_i = bi;
        }
        if (lane == blane) {
            if constexpr (MaxPer > 1) {
#pragma unroll
                for (int s = 0; s < MaxPer - 1; ++s) {
                    cr[s] = cr[s + 1];
                    cp[s] = cp[s + 1];
                    ci[s] = ci[s + 1];
                }
            }
            cr[MaxPer - 1] = -INFINITY;
            cp[MaxPer - 1] = 0.f;
            ci[MaxPer - 1] = 0x7fffffff;
        }
    }

    float z = 0.f;
    if constexpr (!HostRounded) {
        z = warp_sum_r(lane < nwarps ? s_wsum[lane] : 0.f);
        sum = warp_sum_r(lane < top_k ? out_p : 0.f);
    }
    const float g = shared_gate != NULL ? lg[n_expert] : 0.f;
    const bool fault = any_bad || !isfinite(sum) || !isfinite(g) ||
                       (!HostRounded && (!isfinite(z) || z <= 0.f || sum <= 0.f));
    const float denominator = fmaxf(sum, floor);
    if (lane < top_k) {
        ids[(size_t)t * top_k + lane] = fault ? -1 : out_i;
        const float weight = __fmul_rn(scale, __fdiv_rn(out_p, denominator));
        weights[(size_t)t * top_k + lane] = fault ? 0.f : weight;
    }
    if (lane == 0) {
        if (shared_gate != NULL) {
            shared_gate[t] = fault ? 0.f : 1.f / (1.f + expf(-g));
        }
        if (fault) {
            atomicOr(status, kRouterStatusBit);
        }
    }
}

/* Parallel 256-thread selector for Sigmoid+Biased with n_expert <= 256 and top_k <= 32:
 * evaluates sigmoid+bias in 1 expert/thread (HostRounded uses host_rounded_sigmoid(l) and
 * rank-ordered __fadd_rn summation for host f32 bit parity; KernelRounded keeps expf(-l) and
 * warp_sum_r), then sorts all 256 padded entries via intra-warp register bitonic sort + 3
 * inter-warp SMEM stages, matching the sequential selector bit-for-bit on tie breaking. */
template <bool HostRounded>
__global__ void __launch_bounds__(256)
router_select_sigmoid_biased_256_k(const float *logits, int *ids, float *weights, float *shared_gate,
                                   int *status, int n_expert, int top_k, int logit_stride,
                                   const float *bias, float floor, float scale) {
    __shared__ float s_p[256];
    __shared__ float s_rank[256];
    __shared__ int s_idx[256];
    __shared__ float s_wsum[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *lg = logits + (size_t)t * logit_stride;
    bool bad = false;
    float my_p = 0.f;
    float my_r = -INFINITY;
    float zsum = 0.f;
    if (tid < n_expert) {
        const float l = lg[tid];
        bad = !isfinite(l);
        if constexpr (HostRounded) {
            my_p = host_rounded_sigmoid(l);
            my_r = __fadd_rn(my_p, bias[tid]);
            bad |= !isfinite(my_r);
        } else {
            my_p = 1.f / (1.f + expf(-l));
            my_r = __fadd_rn(my_p, bias[tid]);
        }
        zsum = my_p;
    }
    int my_i = tid;
    if constexpr (!HostRounded) {
        const float ws = warp_sum_r(zsum);
        if ((tid & 31) == 0) {
            s_wsum[tid >> 5] = ws;
        }
    }
    const auto ranks_before = [](float a, int ia, float b, int ib) {
        if constexpr (HostRounded) {
            if (a == b && signbit(a) != signbit(b)) return !signbit(a);
        }
        return before(a, ia, b, ib);
    };
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float or_v = __shfl_xor_sync(0xffffffffu, my_r, j);
            const float op_v = __shfl_xor_sync(0xffffffffu, my_p, j);
            const int oi_v = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool partner_hi = ((tid & j) != 0);
            const bool swap_needed = partner_hi
                ? (asc ? ranks_before(my_r, my_i, or_v, oi_v)
                       : ranks_before(or_v, oi_v, my_r, my_i))
                : (asc ? ranks_before(or_v, oi_v, my_r, my_i)
                       : ranks_before(my_r, my_i, or_v, oi_v));
            if (swap_needed) {
                my_r = or_v;
                my_p = op_v;
                my_i = oi_v;
            }
        }
    }
    s_rank[tid] = my_r;
    s_p[tid] = my_p;
    s_idx[tid] = my_i;
    const bool any_bad = __syncthreads_or(bad);
#pragma unroll
    for (int k = 64; k <= 256; k <<= 1) {
        const bool asc = ((tid & k) == 0);
#pragma unroll
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int ixj = tid ^ j;
            const float or_v = s_rank[ixj];
            const float op_v = s_p[ixj];
            const int oi_v = s_idx[ixj];
            const bool partner_hi = ((tid & j) != 0);
            const bool swap_needed = partner_hi
                ? (asc ? ranks_before(my_r, my_i, or_v, oi_v)
                       : ranks_before(or_v, oi_v, my_r, my_i))
                : (asc ? ranks_before(or_v, oi_v, my_r, my_i)
                       : ranks_before(my_r, my_i, or_v, oi_v));
            if (swap_needed) {
                my_r = or_v;
                my_p = op_v;
                my_i = oi_v;
            }
            __syncthreads();
            s_rank[tid] = my_r;
            s_p[tid] = my_p;
            s_idx[tid] = my_i;
            __syncthreads();
        }
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const float or_v = __shfl_xor_sync(0xffffffffu, my_r, j);
            const float op_v = __shfl_xor_sync(0xffffffffu, my_p, j);
            const int oi_v = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool partner_hi = ((tid & j) != 0);
            const bool swap_needed = partner_hi
                ? (asc ? ranks_before(my_r, my_i, or_v, oi_v)
                       : ranks_before(or_v, oi_v, my_r, my_i))
                : (asc ? ranks_before(or_v, oi_v, my_r, my_i)
                       : ranks_before(my_r, my_i, or_v, oi_v));
            if (swap_needed) {
                my_r = or_v;
                my_p = op_v;
                my_i = oi_v;
            }
        }
        if (k < 256) {
            s_rank[tid] = my_r;
            s_p[tid] = my_p;
            s_idx[tid] = my_i;
            __syncthreads();
        }
    }
    if (tid >= 32) {
        return;
    }
    const int lane = tid;
    float z = 0.f;
    float sum = 0.f;
    if constexpr (HostRounded) {
        for (int k = 0; k < top_k; ++k) {
            sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, my_p, k));
        }
    } else {
        z = warp_sum_r(lane < 8 ? s_wsum[lane] : 0.f);
        sum = warp_sum_r(lane < top_k ? my_p : 0.f);
    }
    const float g = shared_gate != NULL ? lg[n_expert] : 0.f;
    const bool fault = any_bad || !isfinite(sum) || !isfinite(g) ||
                       (!HostRounded && (!isfinite(z) || z <= 0.f || sum <= 0.f));
    const float denominator = fmaxf(sum, floor);
    if (lane < top_k) {
        ids[(size_t)t * top_k + lane] = fault ? -1 : my_i;
        const float weight = __fmul_rn(scale, __fdiv_rn(my_p, denominator));
        weights[(size_t)t * top_k + lane] = fault ? 0.f : weight;
    }
    if (lane == 0) {
        if (shared_gate != NULL) {
            shared_gate[t] = fault ? 0.f : 1.f / (1.f + expf(-g));
        }
        if (fault) {
            atomicOr(status, kRouterStatusBit);
        }
    }
}

template <bool HostRounded, int MaxPer>
__global__ void __launch_bounds__(256)
router_select_sigmoid_biased_k(const float *logits, int *ids, float *weights, float *shared_gate,
                               int *status, int n_expert, int top_k, int logit_stride,
                               const float *bias, float floor, float scale) {
    __shared__ float s_p[kRouterMaxExperts];
    __shared__ float s_rank[kRouterMaxExperts];
    __shared__ float s_wsum[16];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *lg = logits + (size_t)t * logit_stride;
    bool bad = false;
    float zsum = 0.f;
    for (int e = tid; e < n_expert; e += (int)blockDim.x) {
        const float l = lg[e];
        bad |= !isfinite(l);
        const float p = HostRounded ? host_rounded_sigmoid(l) : (1.f / (1.f + expf(-l)));
        const float r = __fadd_rn(p, bias[e]);
        if constexpr (HostRounded) {
            bad |= !isfinite(r);
        }
        s_p[e] = p;
        s_rank[e] = r;
        zsum += p;
    }
    if constexpr (!HostRounded) {
        const int lane = tid & 31, warp = tid >> 5;
        const float ws = warp_sum_r(zsum);
        if (lane == 0) {
            s_wsum[warp] = ws;
        }
    }
    const bool any_bad = __syncthreads_or(bad);
    if (tid >= 32) {
        return;
    }
    const int lane = tid;
    float z = 0.f;
    if constexpr (!HostRounded) {
        const int nwarps = (int)blockDim.x >> 5;
        z = warp_sum_r(lane < nwarps ? s_wsum[lane] : 0.f);
    }
    float p[MaxPer];
    float rank[MaxPer];
#pragma unroll
    for (int k = 0; k < MaxPer; ++k) {
        const int expert = k * 32 + lane;
        p[k] = expert < n_expert ? s_p[expert] : -1.f;
        rank[k] = expert < n_expert ? s_rank[expert] : -INFINITY;
    }
    const auto ranks_before = [](float a, int ia, float b, int ib) {
        if constexpr (HostRounded) {
            if (a == b && signbit(a) != signbit(b)) return !signbit(a);
        }
        return before(a, ia, b, ib);
    };
    float my_p = 0.f, sum = 0.f;
    int my_i = -1;
    for (int r = 0; r < top_k; ++r) {
        float bp = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < MaxPer; ++k) {
            const float candidate = rank[k];
            if (ranks_before(candidate, k * 32 + lane, bp, bi)) {
                bp = candidate;
                bi = k * 32 + lane;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ranks_before(op, oi, bp, bi)) {
                bp = op;
                bi = oi;
            }
        }
        float selected = 0.f;
#pragma unroll
        for (int k = 0; k < MaxPer; ++k) {
            if (bi == k * 32 + lane) {
                rank[k] = -INFINITY;
                selected = p[k];
            }
        }
        selected = __shfl_sync(0xffffffffu, selected, bi % 32);
        sum = __fadd_rn(sum, selected);
        if (lane == r) {
            my_p = selected;
            my_i = bi;
        }
    }
    const float g = shared_gate != NULL ? lg[n_expert] : 0.f;
    const bool fault = any_bad || !isfinite(sum) || !isfinite(g) ||
                       (!HostRounded && (!isfinite(z) || z <= 0.f || sum <= 0.f));
    const float denominator = fmaxf(sum, floor);
    if (lane < top_k) {
        ids[(size_t)t * top_k + lane] = fault ? -1 : my_i;
        const float weight = __fmul_rn(scale, __fdiv_rn(my_p, denominator));
        weights[(size_t)t * top_k + lane] = fault ? 0.f : weight;
    }
    if (lane == 0) {
        if (shared_gate != NULL) {
            shared_gate[t] = fault ? 0.f : 1.f / (1.f + expf(-g));
        }
        if (fault) {
            atomicOr(status, kRouterStatusBit);
        }
    }
}

/* Parallel 8-warp softmax top-k selector for n_expert in (32, 512] and top_k <= 32.
 * Computes expf across 256 threads (2 per thread vs 16), forms z in the exact lane order of
 * router_select_k, selects per-warp top_k in parallel, then merges 8 * top_k candidates in warp 0.
 * Matches single-warp router_select_k<false, false, Per, false> bit for bit. */
template <int MergePer>
__global__ void __launch_bounds__(256)
router_select_softmax_fast_k(const float *logits, int *ids, float *weights, float *shared_gate,
                             int *status, int n_expert, int top_k, int logit_stride) {
    constexpr int kWarps = 8;
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float *lg = logits + (size_t)t * logit_stride;

    __shared__ float sm_mx[kWarps];
    __shared__ int sm_bad[kWarps];
    __shared__ float sm_e[512];
    __shared__ float sm_z;
    __shared__ float sm_cp[kWarps * kRouterMaxTop];
    __shared__ int sm_ci[kWarps * kRouterMaxTop];

    const int e0 = (2 * warp) * 32 + lane;
    const int e1 = (2 * warp + 1) * 32 + lane;
    const float v0 = e0 < n_expert ? lg[e0] : -INFINITY;
    const float v1 = e1 < n_expert ? lg[e1] : -INFINITY;
    const bool bad = (e0 < n_expert && !isfinite(v0)) || (e1 < n_expert && !isfinite(v1));
    const float wmx = warp_max_r(fmaxf(v0, v1));
    const int wbad = __any_sync(0xffffffffu, bad) ? 1 : 0;
    if (lane == 0) {
        sm_mx[warp] = wmx;
        sm_bad[warp] = wbad;
    }
    __syncthreads();

    float mx = sm_mx[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm_mx[w]);

    sm_e[e0] = e0 < n_expert ? expf(v0 - mx) : 0.f;
    sm_e[e1] = e1 < n_expert ? expf(v1 - mx) : 0.f;
    __syncthreads();

    if (warp == 0) {
        float zsum = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) zsum += sm_e[k * 32 + lane];
        const float z = warp_sum_r(zsum);
        if (lane == 0) sm_z = z;
    }
    __syncthreads();

    const float z = sm_z;
    float p0 = e0 < n_expert ? sm_e[e0] / z : -1.f;
    float p1 = e1 < n_expert ? sm_e[e1] / z : -1.f;
    for (int r = 0; r < top_k; ++r) {
        float bp = -2.f;
        int bi = 0x7fffffff;
        if (before(p0, e0, bp, bi)) {
            bp = p0;
            bi = e0;
        }
        if (before(p1, e1, bp, bi)) {
            bp = p1;
            bi = e1;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (before(op, oi, bp, bi)) {
                bp = op;
                bi = oi;
            }
        }
        if (bi == e0) p0 = -1.f;
        if (bi == e1) p1 = -1.f;
        if (lane == 0) {
            sm_cp[warp * top_k + r] = bp;
            sm_ci[warp * top_k + r] = bi;
        }
    }
    __syncthreads();

    if (warp != 0) return;

    const int total = kWarps * top_k;
    float cp[MergePer];
    int ci[MergePer];
#pragma unroll
    for (int k = 0; k < MergePer; ++k) {
        const int idx = k * 32 + lane;
        cp[k] = idx < total ? sm_cp[idx] : -2.f;
        ci[k] = idx < total ? sm_ci[idx] : 0x7fffffff;
    }
    float my_p = 0.f, sum = 0.f;
    int my_i = -1;
    for (int r = 0; r < top_k; ++r) {
        float bp = -2.f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < MergePer; ++k) {
            if (before(cp[k], ci[k], bp, bi)) {
                bp = cp[k];
                bi = ci[k];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (before(op, oi, bp, bi)) {
                bp = op;
                bi = oi;
            }
        }
#pragma unroll
        for (int k = 0; k < MergePer; ++k) {
            if (bi == ci[k] && cp[k] == bp) {
                cp[k] = -2.f;
            }
        }
        sum = sum + bp;
        if (lane == r) {
            my_p = bp;
            my_i = bi;
        }
    }

    int any_bad = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) any_bad |= sm_bad[w];
    const float g = shared_gate != NULL ? lg[n_expert] : 0.f;
    const bool fault = (any_bad != 0) || !isfinite(sum) || !isfinite(g) || !isfinite(z) ||
                       z <= 0.f || sum <= 0.f;
    if (lane < top_k) {
        ids[(size_t)t * top_k + lane] = fault ? -1 : my_i;
        weights[(size_t)t * top_k + lane] = fault ? 0.f : my_p / sum;
    }
    if (lane == 0) {
        if (shared_gate != NULL) {
            shared_gate[t] = fault ? 0.f : 1.f / (1.f + expf(-g));
        }
        if (fault) {
            atomicOr(status, kRouterStatusBit);
        }
    }
}

/* Launches router_select_k (or parallel multi-warp selector for Sigmoid+Biased / Softmax)
 * matching single-warp ranking bit-for-bit. */
template <bool Sigmoid, bool Biased = false, bool HostRounded = false>
void launch_select(const SelectArgs &k, cudaStream_t s) {
    if constexpr (!Sigmoid && !Biased && !HostRounded) {
        if (k.n_expert > 32 && k.n_expert <= 512 && k.top_k <= kRouterMaxTop) {
            const int total = 8 * k.top_k;
            if (total <= 96) {
                router_select_softmax_fast_k<3><<<k.m, 256, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride);
            } else {
                router_select_softmax_fast_k<8><<<k.m, 256, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride);
            }
            return;
        }
    }
    if constexpr (Sigmoid && Biased) {
        if (k.n_expert > 32 && k.n_expert <= 256 && k.top_k <= 32) {
            const int nwarps = (k.n_expert + 31) / 32;
            const int total = nwarps * k.top_k;
            if (total <= 32) {
                router_select_sigmoid_biased_fast_k<HostRounded, 1><<<k.m, nwarps * 32, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride, k.bias, k.floor, k.scale);
            } else if (total <= 64) {
                router_select_sigmoid_biased_fast_k<HostRounded, 2><<<k.m, nwarps * 32, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride, k.bias, k.floor, k.scale);
            } else if (total <= 96) {
                router_select_sigmoid_biased_fast_k<HostRounded, 3><<<k.m, nwarps * 32, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride, k.bias, k.floor, k.scale);
            } else if (total <= 128) {
                router_select_sigmoid_biased_fast_k<HostRounded, 4><<<k.m, nwarps * 32, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride, k.bias, k.floor, k.scale);
            } else {
                router_select_sigmoid_biased_256_k<HostRounded><<<k.m, 256, 0, s>>>(
                    k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
                    k.logit_stride, k.bias, k.floor, k.scale);
            }
            return;
        }
        if (k.n_expert > 256) {
            router_select_sigmoid_biased_k<HostRounded, kRouterMaxExperts / 32>
                <<<k.m, 256, 0, s>>>(k.logits, k.ids, k.weights, k.shared_gate, k.status,
                                         k.n_expert, k.top_k, k.logit_stride, k.bias, k.floor,
                                         k.scale);
            return;
        }
    }
    if (k.n_expert <= kNarrowExperts) {
        router_select_k<Sigmoid, Biased, kNarrowExperts / 32, HostRounded><<<k.m, 32, 0, s>>>(
            k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
            k.logit_stride, k.bias, k.floor, k.scale);
    } else {
        router_select_k<Sigmoid, Biased, kRouterMaxExperts / 32, HostRounded><<<k.m, 32, 0, s>>>(
            k.logits, k.ids, k.weights, k.shared_gate, k.status, k.n_expert, k.top_k,
            k.logit_stride, k.bias, k.floor, k.scale);
    }
}

bool aligned_to(const void *p, size_t n) { return ((uintptr_t)p % n) == 0; }

// A flat list of independent preconditions, one per line of the contract; splitting it would only
// scatter them. It cannot check buffer sizes or overlaps (the ABI carries no sizes): Rust does.
bool valid(const inference_cuda_router_args *a) {
    return a != NULL && a->x != NULL && a->w != NULL && a->logits != NULL && a->ids != NULL &&
           a->weights != NULL && a->status != NULL &&
           (a->w_shared == NULL) == (a->shared_gate == NULL) &&
           a->m >= 1 && a->m <= kRouterMaxRows && a->hidden >= 4 && a->hidden % 4 == 0 &&
           a->hidden <= 65536 && a->n_expert >= 1 && a->n_expert <= kRouterMaxExperts &&
           a->top_k >= 1 && a->top_k <= a->n_expert && a->top_k <= kRouterMaxTop &&
           aligned_to(a->x, 16) && aligned_to(a->w, 16) &&
           (a->w_shared == NULL || (aligned_to(a->w_shared, 16) && aligned_to(a->shared_gate, 4))) &&
           aligned_to(a->logits, 4) && aligned_to(a->ids, 4) && aligned_to(a->weights, 4) &&
           aligned_to(a->status, 4);
}

bool split_span(const void *pointer, size_t available, size_t needed, size_t alignment) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    return pointer != NULL && address % alignment == 0 && available >= needed &&
           needed <= UINTPTR_MAX - address;
}

bool split_apart(const void *a, size_t an, const void *b, size_t bn) {
    return reinterpret_cast<uintptr_t>(a) + an <= reinterpret_cast<uintptr_t>(b) ||
           reinterpret_cast<uintptr_t>(b) + bn <= reinterpret_cast<uintptr_t>(a);
}

bool valid_split_logits(const inference_cuda_router_logits_args *a) {
    if (!a || a->m < 1 || a->m > kRouterMaxRows || a->hidden < 4 ||
        a->hidden > 65536 || a->hidden % 4 || a->n_expert < 1 ||
        a->n_expert > kRouterMaxExperts) return false;
    const size_t x = size_t(a->m) * a->hidden * 4;
    const size_t w = size_t(a->n_expert) * a->hidden * 4;
    const size_t y = size_t(a->m) * a->n_expert * 4;
    return split_span(a->x, a->x_bytes, x, 16) && split_span(a->w, a->w_bytes, w, 16) &&
           split_span(a->logits, a->logits_bytes, y, 4) &&
           split_apart(a->logits, y, a->x, x) && split_apart(a->logits, y, a->w, w);
}

bool valid_strided_logits(const inference_cuda_router_logits_strided_args *a) {
    if (!a || a->m < 1 || a->m >= kTiledMinRows || a->hidden < 4 || a->hidden > 65536 || a->hidden % 4 ||
        a->n_expert < 1 || a->n_expert > kRouterMaxExperts || a->logit_stride < a->n_expert ||
        a->logit_stride > (1 << 20)) return false;
    const size_t x = size_t(a->m) * a->hidden * 4;
    const size_t w = size_t(a->n_expert) * a->hidden * 4;
    const size_t y = (size_t(a->m - 1) * a->logit_stride + a->n_expert) * 4;
    return split_span(a->x, a->x_bytes, x, 16) && split_span(a->w, a->w_bytes, w, 16) &&
           split_span(a->logits, a->logits_bytes, y, 4) &&
           split_apart(a->logits, y, a->x, x) && split_apart(a->logits, y, a->w, w);
}

bool valid_sigmoid_bias(const inference_cuda_router_sigmoid_args &a, size_t picks) {
    if (a.bias == NULL) {
        return a.bias_bytes == 0 && a.floor == 0.f && a.scale == 1.f &&
               a.bias_profile == INFERENCE_CUDA_ROUTER_BIAS_KERNEL_ROUNDED;
    }
    const size_t bytes = size_t(a.n_expert) * sizeof(float);
    const bool profile =
        a.bias_profile == INFERENCE_CUDA_ROUTER_BIAS_KERNEL_ROUNDED
            ? a.floor == 0.f && a.scale == 1.f
            : a.bias_profile == INFERENCE_CUDA_ROUTER_BIAS_HOST_ROUNDED &&
                  std::isfinite(a.floor) && a.floor > 0.f && std::isfinite(a.scale);
    return profile &&
           split_span(a.bias, a.bias_bytes, bytes, 4) &&
           split_apart(a.bias, bytes, a.ids, picks) &&
           split_apart(a.bias, bytes, a.weights, picks) &&
           split_apart(a.bias, bytes, a.status, 4);
}

bool valid_split_select(const inference_cuda_router_sigmoid_args *a) {
    if (!a || a->m < 1 || a->m > kRouterMaxRows || a->n_expert < 1 ||
        a->n_expert > kRouterMaxExperts || a->top_k < 1 ||
        a->top_k > a->n_expert || a->top_k > kRouterMaxTop) return false;
    const size_t logits = size_t(a->m) * a->n_expert * 4;
    const size_t picks = size_t(a->m) * a->top_k * 4;
    return split_span(a->logits, a->logits_bytes, logits, 4) &&
           split_span(a->ids, a->ids_bytes, picks, 4) &&
           split_span(a->weights, a->weights_bytes, picks, 4) &&
           split_span(a->status, a->status_bytes, 4, 4) &&
           split_apart(a->ids, picks, a->logits, logits) &&
           split_apart(a->weights, picks, a->logits, logits) &&
           split_apart(a->status, 4, a->logits, logits) &&
           split_apart(a->ids, picks, a->weights, picks) &&
           split_apart(a->status, 4, a->ids, picks) &&
           split_apart(a->status, 4, a->weights, picks) && valid_sigmoid_bias(*a, picks);
}

}  // namespace

extern "C" int inference_cuda_router_launch(const inference_cuda_router_args *a, void *stream,
                                            int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        const int rows = a->n_expert + (a->w_shared != NULL ? 1 : 0);  // the extra row is w_shared
        if (tiled(rows, a->m)) {
            const dim3 grid((rows + kTileExperts * kTileWarpsE - 1) / (kTileExperts * kTileWarpsE),
                            (a->m + kTileTokens * kTileWarpsT - 1) / (kTileTokens * kTileWarpsT));
            router_logits_tiled_k<<<grid, kTileThreads, 0, s>>>(
                (const float *)a->x, (const float *)a->w, (const float *)a->w_shared,
                (float *)a->logits, a->hidden, a->n_expert, a->m, a->n_expert + 1);
        } else {
            const dim3 grid((rows + kLogitWarps - 1) / kLogitWarps, a->m);
            launch_router_logits(grid, s, (const float *)a->x, (const float *)a->w,
                                 (const float *)a->w_shared, (float *)a->logits, a->hidden,
                                 a->n_expert, a->n_expert + 1);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok()) {
            const SelectArgs k{(const float *)a->logits, (int *)a->ids, (float *)a->weights,
                               (float *)a->shared_gate, (int *)a->status, a->m, a->n_expert,
                               a->top_k, a->n_expert + 1};
            launch_select<false>(k, s);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_router_logits_launch(const inference_cuda_router_logits_args *a,
                                                   void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!stream || !valid_split_logits(a)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaStream_t s = (cudaStream_t)stream;
        if (tiled(a->n_expert, a->m)) {
            const dim3 grid((a->n_expert + kTileExperts * kTileWarpsE - 1) / (kTileExperts * kTileWarpsE),
                            (a->m + kTileTokens * kTileWarpsT - 1) / (kTileTokens * kTileWarpsT));
            router_logits_tiled_k<<<grid, kTileThreads, 0, s>>>(
                a->x, a->w, NULL, a->logits, a->hidden, a->n_expert, a->m, a->n_expert);
        } else {
            const dim3 grid((a->n_expert + kLogitWarps - 1) / kLogitWarps, a->m);
            launch_router_logits(grid, s, a->x, a->w, NULL, a->logits, a->hidden, a->n_expert,
                                 a->n_expert);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_router_logits_strided_launch(const inference_cuda_router_logits_strided_args *a,
                                                           void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!stream || !valid_strided_logits(a)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaStream_t s = (cudaStream_t)stream;
        const dim3 grid((a->n_expert + kLogitWarps - 1) / kLogitWarps, a->m);
        launch_router_logits(grid, s, a->x, a->w, NULL, a->logits, a->hidden, a->n_expert,
                             a->logit_stride);
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_router_sigmoid_select_launch(const inference_cuda_router_sigmoid_args *a,
                                                           void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!stream || !valid_split_select(a)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const SelectArgs k{a->logits, a->ids,        a->weights, NULL,
                           a->status, a->m,          a->n_expert, a->top_k,
                           a->n_expert, a->bias,     a->floor,   a->scale,
                           a->bias_profile};
        if (a->bias == NULL) {
            launch_select<true>(k, (cudaStream_t)stream);
        } else if (a->bias_profile == INFERENCE_CUDA_ROUTER_BIAS_HOST_ROUNDED) {
            launch_select<true, true, true>(k, (cudaStream_t)stream);
        } else {
            launch_select<true, true>(k, (cudaStream_t)stream);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
