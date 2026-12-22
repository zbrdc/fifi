#include <cuda_runtime.h>
#include <math.h>
#include <atomic>
#include <cstdlib>
#include <stdint.h>
#include <type_traits>
#include "env_switch.cuh"
#include "abi.h"
#include "device.h"
#include "resident/shortlist.h"

namespace {
using Candidate = inference_cuda_shortlist_candidate;
/* A ranked record of K candidates: the C struct `inference_cuda_shortlist_result` for K = 20. */
template <int K>
struct PartK {
    Candidate entries[K];
    uint32_t non_finite;
    uint32_t pad[3];
};
/* The widths a start can ask for: the card families rank 20 (Qwen3.6 and its kin) or 64 (Bolt). */
constexpr int kWidthA = 20;
constexpr int kWidthB = 64;
/* Byte layout of the scratch of a single-row launch of width k: kTiles partial records, then the
 * final record, then the eight f64 mass partials. */
constexpr size_t part_bytes(int k) { return size_t(k) * 8 + 16; }
constexpr size_t result_offset(int k) { return INFERENCE_CUDA_SHORTLIST_TILES * part_bytes(k); }
constexpr size_t scratch_bytes(int k) { return (INFERENCE_CUDA_SHORTLIST_TILES + 1) * part_bytes(k); }
constexpr size_t mass_offset(int k) { return scratch_bytes(k); }
constexpr size_t mass_scratch_bytes(int k) { return mass_offset(k) + 8 * INFERENCE_CUDA_SHORTLIST_MASS_PARTS; }
bool width_ok(int k) { return k == kWidthA || k == kWidthB; }
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTiles = INFERENCE_CUDA_SHORTLIST_TILES;

__device__ Candidate empty_candidate() { return {-INFINITY, UINT32_MAX}; }

__device__ bool better(Candidate a, Candidate b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

constexpr int kHistBins = 2048;
constexpr int kMaxCand = 1024;

__device__ __forceinline__ uint32_t float_to_ordered_key(float f) {
    // Map -0.0f to +0.0f so equal values always share the exact same ordered key.
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

bool device_qualified_for_shortlist_fast() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    static std::atomic<int8_t> cache[64] = {};
    if (dev < 64) {
        const int8_t cached = cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached > 0;
        }
    }
    int major = 0, minor = 0, integrated = 1;
    const bool queried =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess;
    if (!queried) {
        (void)cudaGetLastError();
        return false;
    }
    const bool ok = integrated == 0 && major == 8 && (minor == 6 || minor == 9);
    if (dev < 64) {
        cache[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_relaxed);
    }
    return ok;
}

bool shortlist_fast_enabled() {
    // Capability-scoped tri-state resolution (`env_override.unwrap_or(qualified_default)`):
    // automatically enabled on verified discrete sm_86 / sm_89 when unset; explicit =1 opts in
    // on other CUDA devices; explicit =0/false/off or malformed value rolls back fail-safe.
    static const fifi_cuda_env::SwitchOverride env_ov = fifi_cuda_env::parse_tri_state_named(
        "FIFI_CUDA_SHORTLIST_FAST", std::getenv("FIFI_CUDA_SHORTLIST_FAST"));
    if (env_ov == fifi_cuda_env::SwitchOverride::ForceOn) return true;
    if (env_ov == fifi_cuda_env::SwitchOverride::ForceOff) return false;
    return device_qualified_for_shortlist_fast();
}

__device__ Candidate warp_best(Candidate best) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const Candidate other{__shfl_xor_sync(0xffffffffu, best.logit, offset),
                              __shfl_xor_sync(0xffffffffu, best.id, offset)};
        if (better(other, best)) best = other;
    }
    return best;
}

__device__ Candidate block_best(Candidate best, Candidate *warps, Candidate *chosen) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    best = warp_best(best);
    if (lane == 0) warps[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warp_best(lane < kWarps ? warps[lane] : empty_candidate());
        if (lane == 0) *chosen = best;
    }
    __syncthreads();
    return *chosen;
}

__device__ void find_hist_threshold(const uint32_t *s_hist,
                                    uint32_t *s_grp,
                                    uint32_t *s_warp_tot,
                                    uint32_t target,
                                    uint32_t *s_thr_bin,
                                    uint32_t *s_strict_above,
                                    uint32_t *s_total_cand) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    // Group g (0..255) covers 8 consecutive bins from high to low: [(255-g)*8 + 7 .. (255-g)*8].
    const int base_bin = (255 - tid) * 8;
    uint32_t gsum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        gsum += s_hist[base_bin + j];
    }
    s_grp[tid] = gsum;
    uint32_t wsum = gsum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    }
    if (lane == 0) s_warp_tot[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int w_hit = -1;
        for (int w = 0; w < kWarps; ++w) {
            if (acc + s_warp_tot[w] >= target) {
                w_hit = w;
                break;
            }
            acc += s_warp_tot[w];
        }
        if (w_hit < 0) {
            // Fewer than `target` elements in the histogram: retain every bin (>= 0).
            *s_thr_bin = 0u;
            *s_strict_above = 0u;
            *s_total_cand = acc;
        } else {
            int g_hit = w_hit * 32 + 31;
            for (int l = 0; l < 32; ++l) {
                const int g = w_hit * 32 + l;
                if (acc + s_grp[g] >= target) {
                    g_hit = g;
                    break;
                }
                acc += s_grp[g];
            }
            int b_hit = (255 - g_hit) * 8;
            uint32_t above = acc;
            for (int j = 7; j >= 0; --j) {
                const int b = (255 - g_hit) * 8 + j;
                above = acc;
                acc += s_hist[b];
                b_hit = b;
                if (acc >= target) {
                    break;
                }
            }
            *s_thr_bin = uint32_t(b_hit);
            *s_strict_above = above;
            *s_total_cand = acc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool mask_allows(const uint32_t *bitmask, size_t index) {
    return ((bitmask[index >> 5] >> (index & 31u)) & 1u) != 0u;
}

template <int K>
__device__ __forceinline__ void store_tile_mass(PartK<K> &part, float tile_max, double tile_mass) {
    part.pad[0] = __float_as_uint(tile_max);
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(tile_mass));
    part.pad[1] = static_cast<uint32_t>(bits);
    part.pad[2] = static_cast<uint32_t>(bits >> 32);
}

template <int K>
__device__ __forceinline__ void load_tile_mass(const PartK<K> &part, float &tile_max,
                                               double &tile_mass) {
    tile_max = __uint_as_float(part.pad[0]);
    const uint64_t bits =
        static_cast<uint64_t>(part.pad[1]) | (static_cast<uint64_t>(part.pad[2]) << 32);
    tile_mass = __longlong_as_double(static_cast<long long>(bits));
}

template <int K>
__device__ __forceinline__ void finish_fused_mass(const PartK<K> *parts, PartK<K> *out,
                                                  unsigned bad, float inv_temperature) {
    const float top = out->entries[0].logit;
    double total = 0.0;
    if (bad == 0 && isfinite(top)) {
        const double inv_t = double(inv_temperature);
        const double top_d = double(top);
        for (int i = 0; i < kTiles; ++i) {
            float tmax = -INFINITY;
            double tmass = 0.0;
            load_tile_mass(parts[i], tmax, tmass);
            if (isfinite(tmax) && tmass > 0.0) {
                total += tmass * exp((double(tmax) - top_d) * inv_t);
            }
        }
    }
    static_assert(sizeof(PartK<K>) == size_t(K) * 8 + 16, "PartK layout");
    static_assert(sizeof(PartK<K>) % alignof(double) == 0, "fused mass alignment");
    *reinterpret_cast<double *>(reinterpret_cast<char *>(out) + sizeof(PartK<K>)) = total;
}

template <int K, bool Masked, bool WithMass = false>
__device__ void shortlist_parts_fast_impl(const float *row_logits, const uint32_t *bitmask, int n,
                                          PartK<K> *parts, float inv_temperature = 0.0f) {
    __shared__ uint32_t s_hist[kHistBins];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_warp_tot[kWarps];
    __shared__ Candidate s_cand[kMaxCand];
    __shared__ Candidate warps[kWarps], chosen;
    __shared__ unsigned warp_bad[kWarps];
    __shared__ float s_warp_max[kWarps];
    __shared__ double s_warp_mass[kWarps];
    __shared__ uint32_t s_thr_bin;
    __shared__ uint32_t s_strict_above;
    __shared__ uint32_t s_total_cand;
    __shared__ uint32_t s_cand_n;

    const size_t first = size_t(n) * blockIdx.x / kTiles;
    const size_t end = size_t(n) * (blockIdx.x + 1) / kTiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    // Zero 2048-bin histogram (8 bins per thread) and candidate counter.
#pragma unroll
    for (int i = 0; i < kHistBins / kThreads; ++i) {
        s_hist[tid + i * kThreads] = 0u;
    }
    if (tid == 0) s_cand_n = 0u;
    __syncthreads();

    // Pass 1: single coalesced read of [first, end) to build the coarse 11-bit order-preserving
    // histogram, check finiteness on every raw logit before applying any bitmask, and (when
    // WithMass is set) track the exact finite tile maximum.
    bool bad = false;
    float tile_max_local = -INFINITY;
    for (size_t index = first + tid; index < end; index += kThreads) {
        const float v = row_logits[index];
        if (!isfinite(v)) {
            bad = true;
        } else if (!Masked || mask_allows(bitmask, index)) {
            if constexpr (WithMass) {
                if (v > tile_max_local) tile_max_local = v;
            }
            atomicAdd(&s_hist[float_to_ordered_key(v) >> 21], 1u);
        }
    }
    const unsigned any_bad_warp = __any_sync(0xffffffffu, bad);
    if (lane == 0) warp_bad[warp] = any_bad_warp;
    if constexpr (WithMass) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, tile_max_local, off);
            if (other > tile_max_local) tile_max_local = other;
        }
        if (lane == 0) s_warp_max[warp] = tile_max_local;
    }
    __syncthreads();

    // Find the largest coarse bin such that sum_{b >= thr_bin} s_hist[b] >= K.
    find_hist_threshold(s_hist, s_grp, s_warp_tot, uint32_t(K),
                        &s_thr_bin, &s_strict_above, &s_total_cand);

    float tile_max = -INFINITY;
    if constexpr (WithMass) {
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_warp_max[w] > tile_max) tile_max = s_warp_max[w];
        }
    }

    const uint32_t thr_bin = s_thr_bin;
    const uint32_t strict_above = s_strict_above;
    uint32_t eff_total_cand = s_total_cand;
    uint32_t thr_key22 = thr_bin << 11;

    if (eff_total_cand > uint32_t(kMaxCand)) {
        // Level-2 11-bit refinement (22-bit ordered key = sign + exponent + top 14 mantissa bits)
        // reusing s_hist with zero extra shared memory. Eliminates coarse-bin overflow on wide
        // vocabularies (e.g., 248K-262K logits clustered in one 3-bit mantissa bucket).
#pragma unroll
        for (int i = 0; i < kHistBins / kThreads; ++i) {
            s_hist[tid + i * kThreads] = 0u;
        }
        __syncthreads();

        for (size_t index = first + tid; index < end; index += kThreads) {
            const float v = row_logits[index];
            if (isfinite(v) && (!Masked || mask_allows(bitmask, index))) {
                const uint32_t key = float_to_ordered_key(v);
                if ((key >> 21) == thr_bin) {
                    atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
                }
            }
        }
        __syncthreads();

        // strict_above < K is guaranteed whenever eff_total_cand > kMaxCand >= K.
        const uint32_t need = uint32_t(K) - strict_above;
        find_hist_threshold(s_hist, s_grp, s_warp_tot, need,
                            &s_thr_bin, &s_strict_above, &s_total_cand);
        thr_key22 = (thr_bin << 11) | s_thr_bin;
        eff_total_cand = strict_above + s_total_cand;
    }

    if (eff_total_cand <= uint32_t(kMaxCand)) {
        // Fast path: collect all finite elements with (ordered_key >> 10) >= thr_key22 into SMEM
        // (L1/L2-hot from Pass 1), accumulating tile softmax mass in the same pass when WithMass
        // is enabled, then run the exact K-round block_best over the <= kMaxCand candidates.
        float mass_acc = 0.0f;
        for (size_t index = first + tid; index < end; index += kThreads) {
            const float v = row_logits[index];
            if (isfinite(v) && (!Masked || mask_allows(bitmask, index))) {
                if constexpr (WithMass) {
                    if (isfinite(tile_max)) {
                        mass_acc += expf((v - tile_max) * inv_temperature);
                    }
                }
                if ((float_to_ordered_key(v) >> 10) >= thr_key22) {
                    const uint32_t pos = atomicAdd(&s_cand_n, 1u);
                    s_cand[pos] = Candidate{v, unsigned(index)};
                }
            }
        }
        if constexpr (WithMass) {
            double msum = double(mass_acc);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                msum += __shfl_down_sync(0xffffffffu, msum, off);
            }
            if (lane == 0) s_warp_mass[warp] = msum;
        }
        __syncthreads();
        const uint32_t cand_n = s_cand_n;
        Candidate cutoff{INFINITY, 0};
#pragma unroll 1
        for (int rank = 0; rank < K; ++rank) {
            Candidate best = empty_candidate();
            for (uint32_t i = uint32_t(tid); i < cand_n; i += kThreads) {
                const Candidate value = s_cand[i];
                if (better(cutoff, value) && better(value, best)) {
                    best = value;
                }
            }
            cutoff = block_best(best, warps, &chosen);
            if (tid == 0) parts[blockIdx.x].entries[rank] = cutoff;
        }
    } else {
        // Genuine 22-bit tie storm (> kMaxCand elements within the same 22-bit ordered bucket):
        // fall back cleanly to the exact K-pass global scan with zero overflow risk.
        Candidate cutoff{INFINITY, 0};
#pragma unroll 1
        for (int rank = 0; rank < K; ++rank) {
            Candidate best = empty_candidate();
            float mass_acc = 0.0f;
            for (size_t index = first + tid; index < end; index += kThreads) {
                const Candidate value{row_logits[index], unsigned(index)};
                if (isfinite(value.logit) && (!Masked || mask_allows(bitmask, index))) {
                    if constexpr (WithMass) {
                        if (rank == 0 && isfinite(tile_max)) {
                            mass_acc += expf((value.logit - tile_max) * inv_temperature);
                        }
                    }
                    if (better(cutoff, value) && better(value, best)) {
                        best = value;
                    }
                }
            }
            if constexpr (WithMass) {
                if (rank == 0) {
                    double msum = double(mass_acc);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        msum += __shfl_down_sync(0xffffffffu, msum, off);
                    }
                    if (lane == 0) s_warp_mass[warp] = msum;
                }
            }
            cutoff = block_best(best, warps, &chosen);
            if (tid == 0) parts[blockIdx.x].entries[rank] = cutoff;
        }
    }

    if (tid == 0) {
        unsigned any_bad = 0;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) any_bad |= warp_bad[i];
        parts[blockIdx.x].non_finite = any_bad;
        if constexpr (WithMass) {
            double tile_mass = 0.0;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) tile_mass += s_warp_mass[i];
            store_tile_mass(parts[blockIdx.x], tile_max, tile_mass);
        } else {
            for (int i = 0; i < 3; ++i) parts[blockIdx.x].pad[i] = 0;
        }
    }
}

template <int K>
__global__ void shortlist_parts_fast_k(const float *logits, int n, PartK<K> *parts) {
    shortlist_parts_fast_impl<K, false, false>(logits, nullptr, n, parts);
}

template <int K>
__global__ void shortlist_parts_with_mass_fast_k(const float *logits, int n, PartK<K> *parts,
                                                 float inv_temperature) {
    shortlist_parts_fast_impl<K, false, true>(logits, nullptr, n, parts, inv_temperature);
}

template <int K>
__global__ void shortlist_parts_masked_fast_k(const float *logits, const uint32_t *bitmask, int n,
                                              PartK<K> *parts) {
    shortlist_parts_fast_impl<K, true, false>(logits, bitmask, n, parts);
}

template <int K>
__global__ void shortlist_parts_masked_with_mass_fast_k(const float *logits,
                                                        const uint32_t *bitmask, int n,
                                                        PartK<K> *parts, float inv_temperature) {
    shortlist_parts_fast_impl<K, true, true>(logits, bitmask, n, parts, inv_temperature);
}

template <int K>
__global__ void shortlist_parts_rows_fast_k(const float *logits, long long ld, int n,
                                            char *scratch, long long stride) {
    const float *row_logits = logits + (size_t)blockIdx.y * (size_t)ld;
    PartK<K> *parts = reinterpret_cast<PartK<K> *>(scratch + (size_t)blockIdx.y * (size_t)stride);
    shortlist_parts_fast_impl<K, false, false>(row_logits, nullptr, n, parts);
}

/* Register-resident final merge: kTiles * K <= 1024, so each of the 256 threads holds at most
 * kPer = (kTiles * K + kThreads - 1) / kThreads <= 4 candidates in registers with zero global
 * memory reads inside the K-round selection loop. */
template <int K, bool WithMass = false>
__device__ void shortlist_final_fast_impl(const PartK<K> *parts, PartK<K> *out,
                                          float inv_temperature = 0.0f) {
    constexpr int kTotal = kTiles * K;
    constexpr int kPer = (kTotal + kThreads - 1) / kThreads;
    __shared__ Candidate warps[kWarps], chosen;
    Candidate regs[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int idx = threadIdx.x + j * kThreads;
        if (idx < kTotal) {
            const Candidate v = parts[idx / K].entries[idx % K];
            regs[j] = (v.id != UINT32_MAX) ? v : empty_candidate();
        } else {
            regs[j] = empty_candidate();
        }
    }
    Candidate cutoff{INFINITY, 0};
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        Candidate best = empty_candidate();
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const Candidate value = regs[j];
            if (value.id != UINT32_MAX && better(cutoff, value) && better(value, best)) {
                best = value;
            }
        }
        cutoff = block_best(best, warps, &chosen);
        if (threadIdx.x == 0) out->entries[rank] = cutoff;
    }
    if (threadIdx.x == 0) {
        unsigned bad = 0;
#pragma unroll
        for (int i = 0; i < kTiles; ++i) bad |= parts[i].non_finite;
        out->non_finite = bad;
        for (int i = 0; i < 3; ++i) out->pad[i] = 0;
        if constexpr (WithMass) {
            finish_fused_mass(parts, out, bad, inv_temperature);
        }
    }
}

template <int K>
__global__ void shortlist_final_fast_k(PartK<K> *parts) {
    shortlist_final_fast_impl<K, false>(parts, &parts[kTiles]);
}

template <int K>
__global__ void shortlist_final_with_mass_fast_k(PartK<K> *parts, float inv_temperature) {
    shortlist_final_fast_impl<K, true>(parts, &parts[kTiles], inv_temperature);
}

template <int K>
__global__ void shortlist_final_rows_fast_k(const char *scratch, long long stride, PartK<K> *out) {
    const PartK<K> *parts =
        reinterpret_cast<const PartK<K> *>(scratch + (size_t)blockIdx.x * (size_t)stride);
    shortlist_final_fast_impl<K, false>(parts, out + blockIdx.x);
}

template <int K, bool Masked, bool WithMass = false>
__device__ void shortlist_parts_baseline_impl(const float *logits, const uint32_t *bitmask, int n,
                                              PartK<K> *parts, float inv_temperature = 0.0f) {
    __shared__ Candidate warps[kWarps], chosen;
    __shared__ unsigned warp_bad[kWarps];
    __shared__ double s_warp_mass[kWarps];
    const size_t first = size_t(n) * blockIdx.x / kTiles;
    const size_t end = size_t(n) * (blockIdx.x + 1) / kTiles;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Candidate cutoff{INFINITY, 0};
    float tile_max = -INFINITY;
    bool bad = false;
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        Candidate best = empty_candidate();
        float mass_acc = 0.0f;
        for (size_t index = first + threadIdx.x; index < end; index += kThreads) {
            const Candidate value{logits[index], unsigned(index)};
            if (!isfinite(value.logit)) {
                bad = true;
            } else if (!Masked || mask_allows(bitmask, index)) {
                if constexpr (WithMass) {
                    if (rank == 1 && isfinite(tile_max)) {
                        mass_acc += expf((value.logit - tile_max) * inv_temperature);
                    }
                }
                if (better(cutoff, value) && better(value, best)) {
                    best = value;
                }
            }
        }
        if (rank == 0) {
            const unsigned any_bad = __any_sync(0xffffffffu, bad);
            if (lane == 0) warp_bad[warp] = any_bad;
        }
        if constexpr (WithMass) {
            if (rank == 1) {
                double msum = double(mass_acc);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    msum += __shfl_down_sync(0xffffffffu, msum, off);
                }
                if (lane == 0) s_warp_mass[warp] = msum;
            }
        }
        cutoff = block_best(best, warps, &chosen);
        if constexpr (WithMass) {
            if (rank == 0) tile_max = cutoff.logit;
        }
        if (threadIdx.x == 0) parts[blockIdx.x].entries[rank] = cutoff;
    }
    if (threadIdx.x == 0) {
        unsigned any_bad = 0;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) any_bad |= warp_bad[i];
        parts[blockIdx.x].non_finite = any_bad;
        if constexpr (WithMass) {
            double tile_mass = 0.0;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) tile_mass += s_warp_mass[i];
            store_tile_mass(parts[blockIdx.x], tile_max, tile_mass);
        } else {
            for (int i = 0; i < 3; ++i) parts[blockIdx.x].pad[i] = 0;
        }
    }
}

template <int K>
__global__ void shortlist_parts_k(const float *logits, int n, PartK<K> *parts) {
    shortlist_parts_baseline_impl<K, false, false>(logits, nullptr, n, parts);
}

template <int K>
__global__ void shortlist_parts_with_mass_k(const float *logits, int n, PartK<K> *parts,
                                            float inv_temperature) {
    shortlist_parts_baseline_impl<K, false, true>(logits, nullptr, n, parts, inv_temperature);
}

template <int K>
__global__ void shortlist_parts_masked_k(const float *logits, const uint32_t *bitmask, int n,
                                         PartK<K> *parts) {
    shortlist_parts_baseline_impl<K, true, false>(logits, bitmask, n, parts);
}

template <int K>
__global__ void shortlist_parts_masked_with_mass_k(const float *logits, const uint32_t *bitmask,
                                                   int n, PartK<K> *parts, float inv_temperature) {
    shortlist_parts_baseline_impl<K, true, true>(logits, bitmask, n, parts, inv_temperature);
}

template <int K, bool WithMass = false>
__device__ void shortlist_final_baseline_impl(PartK<K> *parts, float inv_temperature = 0.0f) {
    __shared__ Candidate warps[kWarps], chosen;
    Candidate cutoff{INFINITY, 0};
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        Candidate best = empty_candidate();
        for (int index = threadIdx.x; index < kTiles * K; index += kThreads) {
            const Candidate value = parts[index / K].entries[index % K];
            if (value.id != UINT32_MAX && better(cutoff, value) && better(value, best)) best = value;
        }
        cutoff = block_best(best, warps, &chosen);
        if (threadIdx.x == 0) parts[kTiles].entries[rank] = cutoff;
    }
    if (threadIdx.x == 0) {
        unsigned bad = 0;
#pragma unroll
        for (int i = 0; i < kTiles; ++i) bad |= parts[i].non_finite;
        parts[kTiles].non_finite = bad;
        for (int i = 0; i < 3; ++i) parts[kTiles].pad[i] = 0;
        if constexpr (WithMass) {
            finish_fused_mass(parts, &parts[kTiles], bad, inv_temperature);
        }
    }
}

template <int K>
__global__ void shortlist_final_k(PartK<K> *parts) {
    shortlist_final_baseline_impl<K, false>(parts);
}

template <int K>
__global__ void shortlist_final_with_mass_k(PartK<K> *parts, float inv_temperature) {
    shortlist_final_baseline_impl<K, true>(parts, inv_temperature);
}

/* The K-row shortlist: row r of the m logits rows (row r starts r * ld floats after the first) gets
 * the record that shortlist_parts_k and shortlist_final_k give it as a single-row launch. The loops
 * are those of the two kernels above with the row taken from the block index; the selection is made
 * of comparisons only, so the record of a row is a function of that row alone. Differences, on
 * purpose: the partials of row r live at scratch + r * scratch_stride, and the final record goes to
 * out + r * part_bytes(k) instead of the last part of the scratch, so the m records are contiguous
 * for one device-to-host read. */
template <int K>
__global__ void shortlist_parts_rows_k(const float *logits, long long ld, int n, char *scratch,
                                       long long stride) {
    __shared__ Candidate warps[kWarps], chosen;
    __shared__ unsigned warp_bad[kWarps];
    const float *row_logits = logits + (size_t)blockIdx.y * (size_t)ld;
    PartK<K> *parts = reinterpret_cast<PartK<K> *>(scratch + (size_t)blockIdx.y * (size_t)stride);
    const size_t first = size_t(n) * blockIdx.x / kTiles;
    const size_t end = size_t(n) * (blockIdx.x + 1) / kTiles;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Candidate cutoff{INFINITY, 0};
    bool bad = false;
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        Candidate best = empty_candidate();
        for (size_t index = first + threadIdx.x; index < end; index += kThreads) {
            const Candidate value{row_logits[index], unsigned(index)};
            if (!isfinite(value.logit)) {
                bad = true;
            } else if (better(cutoff, value) && better(value, best)) {
                best = value;
            }
        }
        if (rank == 0) {
            const unsigned any_bad = __any_sync(0xffffffffu, bad);
            if (lane == 0) warp_bad[warp] = any_bad;
        }
        cutoff = block_best(best, warps, &chosen);
        if (threadIdx.x == 0) parts[blockIdx.x].entries[rank] = cutoff;
    }
    if (threadIdx.x == 0) {
        unsigned any_bad = 0;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) any_bad |= warp_bad[i];
        parts[blockIdx.x].non_finite = any_bad;
        for (int i = 0; i < 3; ++i) parts[blockIdx.x].pad[i] = 0;
    }
}

template <int K>
__global__ void shortlist_final_rows_k(const char *scratch, long long stride, PartK<K> *out) {
    __shared__ Candidate warps[kWarps], chosen;
    const PartK<K> *parts = reinterpret_cast<const PartK<K> *>(scratch + (size_t)blockIdx.x * (size_t)stride);
    PartK<K> *result = out + blockIdx.x;
    Candidate cutoff{INFINITY, 0};
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        Candidate best = empty_candidate();
        for (int index = threadIdx.x; index < kTiles * K; index += kThreads) {
            const Candidate value = parts[index / K].entries[index % K];
            if (value.id != UINT32_MAX && better(cutoff, value) && better(value, best)) best = value;
        }
        cutoff = block_best(best, warps, &chosen);
        if (threadIdx.x == 0) result->entries[rank] = cutoff;
    }
    if (threadIdx.x == 0) {
        unsigned bad = 0;
#pragma unroll
        for (int i = 0; i < kTiles; ++i) bad |= parts[i].non_finite;
        result->non_finite = bad;
        for (int i = 0; i < 3; ++i) result->pad[i] = 0;
    }
}

constexpr int kMassBlocks = INFERENCE_CUDA_SHORTLIST_MASS_PARTS;

/* One block's share of the softmax mass: thread t adds the terms index = block * kThreads + t,
 * stepping by kMassBlocks * kThreads, in f32; the f32 sums are then added in f64, warp by warp and
 * block by block in a fixed order, so a launch is deterministic. */
template <bool Masked>
__device__ void shortlist_mass_impl(const float *logits, const uint32_t *bitmask, int n,
                                    char *scratch, float inv_temperature, size_t record_at,
                                    size_t partials_at) {
    __shared__ double warps[kWarps];
    const float top = reinterpret_cast<const Candidate *>(scratch + record_at)->logit;
    if (Masked && !isfinite(top)) {
        if (threadIdx.x == 0) {
            reinterpret_cast<double *>(scratch + partials_at)[blockIdx.x] = 0.0;
        }
        return;
    }
    float acc = 0.0f;
    const size_t stride = size_t(kMassBlocks) * kThreads;
#pragma unroll 4
    for (size_t index = size_t(blockIdx.x) * kThreads + threadIdx.x; index < size_t(n);
         index += stride) {
        if (!Masked || mask_allows(bitmask, index)) {
            acc += expf((logits[index] - top) * inv_temperature);
        }
    }
    double sum = double(acc);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warps[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double block = 0.0;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) block += warps[i];
        reinterpret_cast<double *>(scratch + partials_at)[blockIdx.x] = block;
    }
}

__global__ void shortlist_mass_k(const float *logits, int n, char *scratch, float inv_temperature,
                                 size_t record_at, size_t partials_at) {
    shortlist_mass_impl<false>(logits, nullptr, n, scratch, inv_temperature, record_at,
                               partials_at);
}

__global__ void shortlist_mass_masked_k(const float *logits, const uint32_t *bitmask, int n,
                                        char *scratch, float inv_temperature, size_t record_at,
                                        size_t partials_at) {
    shortlist_mass_impl<true>(logits, bitmask, n, scratch, inv_temperature, record_at, partials_at);
}

bool apart_spans(uintptr_t a, size_t ab, uintptr_t b, size_t bb) {
    return a <= b ? ab <= b - a : bb <= a - b;
}

size_t bitmask_bytes(int n) { return (size_t(n - 1) / 32 + 1) * sizeof(uint32_t); }

bool valid_mass(const inference_cuda_shortlist_mass_args *a, void *stream) {
    if (!a || !stream || !width_ok(a->k) || !a->logits || !a->scratch || a->n < 1 || a->n > (1 << 30) ||
        !isfinite(a->inv_temperature) || !(a->inv_temperature > 0.0f)) {
        return false;
    }
    const uintptr_t x = uintptr_t(a->logits), s = uintptr_t(a->scratch);
    if (x % 4 || s % 16) return false;
    return apart_spans(x, size_t(a->n) * 4, s, mass_scratch_bytes(a->k));
}

bool valid_mass_masked(const inference_cuda_shortlist_mass_masked_args *a, void *stream) {
    if (!a || !stream || !width_ok(a->k) || !a->logits || !a->bitmask || !a->scratch ||
        a->n < 1 || a->n > (1 << 30) || !isfinite(a->inv_temperature) ||
        !(a->inv_temperature > 0.0f)) {
        return false;
    }
    const uintptr_t x = uintptr_t(a->logits), m = uintptr_t(a->bitmask), s = uintptr_t(a->scratch);
    if (x % 4 || m % 4 || s % 16) return false;
    const size_t sb = mass_scratch_bytes(a->k);
    return apart_spans(x, size_t(a->n) * 4, s, sb) && apart_spans(m, bitmask_bytes(a->n), s, sb);
}

bool valid(const inference_cuda_shortlist_args *a, void *stream) {
    if (!a || !stream || !width_ok(a->k) || !a->logits || !a->scratch || a->n < 1 || a->n > (1 << 30)) return false;
    const uintptr_t x = uintptr_t(a->logits), s = uintptr_t(a->scratch);
    if (x % 4 || s % 16) return false;
    return apart_spans(x, size_t(a->n) * 4, s, scratch_bytes(a->k));
}

bool valid_masked(const inference_cuda_shortlist_masked_args *a, void *stream) {
    if (!a || !stream || !width_ok(a->k) || !a->logits || !a->bitmask || !a->scratch ||
        a->n < 1 || a->n > (1 << 30)) {
        return false;
    }
    const uintptr_t x = uintptr_t(a->logits), m = uintptr_t(a->bitmask), s = uintptr_t(a->scratch);
    if (x % 4 || m % 4 || s % 16) return false;
    const size_t sb = scratch_bytes(a->k);
    return apart_spans(x, size_t(a->n) * 4, s, sb) && apart_spans(m, bitmask_bytes(a->n), s, sb);
}

bool valid_rows(const inference_cuda_shortlist_rows_args *a, void *stream) {
    if (!a || !stream || !width_ok(a->k) || !a->logits || !a->scratch || !a->out || a->n < 1 || a->n > (1 << 30) ||
        a->m < 1 || a->m > INFERENCE_CUDA_SHORTLIST_MAX_ROWS || a->ld < a->n || a->ld > (1LL << 40) ||
        a->scratch_stride < (long long)(kTiles * part_bytes(a->k)) || a->scratch_stride % 16) {
        return false;
    }
    const uintptr_t x = uintptr_t(a->logits), s = uintptr_t(a->scratch), o = uintptr_t(a->out);
    if (x % 4 || s % 16 || o % 16) return false;
    const uintptr_t x_end = x + (uintptr_t(a->m - 1) * uintptr_t(a->ld) + uintptr_t(a->n)) * 4;
    const uintptr_t s_end = s + uintptr_t(a->m) * uintptr_t(a->scratch_stride);
    const uintptr_t o_end = o + uintptr_t(a->m) * part_bytes(a->k);
    const bool x_s = x_end <= s || s_end <= x;
    const bool x_o = x_end <= o || o_end <= x;
    const bool s_o = s_end <= o || o_end <= s;
    return x_s && x_o && s_o;
}
}

extern "C" int inference_cuda_shortlist_launch(const inference_cuda_shortlist_args *a,
                                                void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fast = shortlist_fast_enabled();
        if (a->k == kWidthA) {
            auto parts = static_cast<PartK<kWidthA> *>(a->scratch);
            if (fast) {
                shortlist_parts_fast_k<kWidthA><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts);
            } else {
                shortlist_parts_k<kWidthA><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_fast_k<kWidthA><<<1, kThreads, 0, s>>>(parts);
                } else {
                    shortlist_final_k<kWidthA><<<1, kThreads, 0, s>>>(parts);
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        } else {
            auto parts = static_cast<PartK<kWidthB> *>(a->scratch);
            if (fast) {
                shortlist_parts_fast_k<kWidthB><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts);
            } else {
                shortlist_parts_k<kWidthB><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_fast_k<kWidthB><<<1, kThreads, 0, s>>>(parts);
                } else {
                    shortlist_final_k<kWidthB><<<1, kThreads, 0, s>>>(parts);
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_rows_launch(const inference_cuda_shortlist_rows_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_rows(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fast = shortlist_fast_enabled();
        auto run = [&](auto width) {
            constexpr int K = decltype(width)::value;
            if (fast) {
                shortlist_parts_rows_fast_k<K><<<dim3(kTiles, a->m), kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->ld, a->n,
                    static_cast<char *>(a->scratch), a->scratch_stride);
            } else {
                shortlist_parts_rows_k<K><<<dim3(kTiles, a->m), kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->ld, a->n,
                    static_cast<char *>(a->scratch), a->scratch_stride);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_rows_fast_k<K><<<a->m, kThreads, 0, s>>>(
                        static_cast<const char *>(a->scratch), a->scratch_stride,
                        static_cast<PartK<K> *>(a->out));
                } else {
                    shortlist_final_rows_k<K><<<a->m, kThreads, 0, s>>>(
                        static_cast<const char *>(a->scratch), a->scratch_stride,
                        static_cast<PartK<K> *>(a->out));
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        };
        if (a->k == kWidthA) run(std::integral_constant<int, kWidthA>{});
        else run(std::integral_constant<int, kWidthB>{});
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_masked_launch(
    const inference_cuda_shortlist_masked_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_masked(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fast = shortlist_fast_enabled();
        auto run = [&](auto width) {
            constexpr int K = decltype(width)::value;
            auto parts = static_cast<PartK<K> *>(a->scratch);
            if (fast) {
                shortlist_parts_masked_fast_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->bitmask, a->n, parts);
            } else {
                shortlist_parts_masked_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->bitmask, a->n, parts);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_fast_k<K><<<1, kThreads, 0, s>>>(parts);
                } else {
                    shortlist_final_k<K><<<1, kThreads, 0, s>>>(parts);
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        };
        if (a->k == kWidthA) run(std::integral_constant<int, kWidthA>{});
        else run(std::integral_constant<int, kWidthB>{});
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_mass_launch(const inference_cuda_shortlist_mass_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_mass(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        shortlist_mass_k<<<kMassBlocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const float *>(a->logits), a->n, static_cast<char *>(a->scratch),
            a->inv_temperature, result_offset(a->k), mass_offset(a->k));
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_mass_masked_launch(
    const inference_cuda_shortlist_mass_masked_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_mass_masked(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        shortlist_mass_masked_k<<<kMassBlocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const float *>(a->logits), a->bitmask, a->n,
            static_cast<char *>(a->scratch), a->inv_temperature, result_offset(a->k),
            mass_offset(a->k));
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_with_mass_launch(
    const inference_cuda_shortlist_mass_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_mass(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fast = shortlist_fast_enabled();
        auto run = [&](auto width) {
            constexpr int K = decltype(width)::value;
            auto parts = static_cast<PartK<K> *>(a->scratch);
            if (fast) {
                shortlist_parts_with_mass_fast_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts, a->inv_temperature);
            } else {
                shortlist_parts_with_mass_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->n, parts, a->inv_temperature);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_with_mass_fast_k<K><<<1, kThreads, 0, s>>>(
                        parts, a->inv_temperature);
                } else {
                    shortlist_final_with_mass_k<K><<<1, kThreads, 0, s>>>(
                        parts, a->inv_temperature);
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        };
        if (a->k == kWidthA) run(std::integral_constant<int, kWidthA>{});
        else run(std::integral_constant<int, kWidthB>{});
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_shortlist_masked_with_mass_launch(
    const inference_cuda_shortlist_mass_masked_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_mass_masked(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fast = shortlist_fast_enabled();
        auto run = [&](auto width) {
            constexpr int K = decltype(width)::value;
            auto parts = static_cast<PartK<K> *>(a->scratch);
            if (fast) {
                shortlist_parts_masked_with_mass_fast_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->bitmask, a->n, parts,
                    a->inv_temperature);
            } else {
                shortlist_parts_masked_with_mass_k<K><<<kTiles, kThreads, 0, s>>>(
                    static_cast<const float *>(a->logits), a->bitmask, a->n, parts,
                    a->inv_temperature);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                if (fast) {
                    shortlist_final_with_mass_fast_k<K><<<1, kThreads, 0, s>>>(
                        parts, a->inv_temperature);
                } else {
                    shortlist_final_with_mass_k<K><<<1, kThreads, 0, s>>>(
                        parts, a->inv_temperature);
                }
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        };
        if (a->k == kWidthA) run(std::integral_constant<int, kWidthA>{});
        else run(std::integral_constant<int, kWidthB>{});
        report_stage(out_stage, failure.stage);
        return int(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
