#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>

#include "abi.h"
#include "abi_ring.h"
#include "peer_ring_policy.h"

namespace {

constexpr int kMaxValues = 1 << 22;
constexpr int kMaxF16Values = 1 << 20;
constexpr int kMaxPeers = 3;
constexpr unsigned kStatusTimeout = 1u;
constexpr unsigned kStatusOverflow = 2u;
constexpr unsigned kFlagOverflow = 1u;
constexpr int kHeaderBytes = 128;
constexpr int kThreads = 256;
constexpr unsigned long long kFastSpinCycles = 1024ull;
constexpr unsigned kMinSleepNs = 32u;
constexpr unsigned kMaxSleepNs = 512u;

static_assert((kHeaderBytes & 15) == 0,
              "kHeaderBytes must remain 16-byte aligned for float4 payloads");

struct alignas(8) Half4 {
    __half2 lo;
    __half2 hi;
};
static_assert(sizeof(Half4) == 8, "Half4 packs 4 fp16 values in 8 bytes");

int finish(cudaError_t err) {
    (void)cudaGetLastError();
    return err == cudaSuccess ? INFERENCE_CUDA_OK : (int)err;
}

bool aligned16(const void *p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ull) == 0ull;
}

__device__ unsigned *seq_word(void *slot) {
    return reinterpret_cast<unsigned *>(slot);
}

// The producer/consumer pair for the sequence word: a system-scope release
// store after the payload and flags, a system-scope acquire load before
// the payload reads. A plain or volatile word would compile, and would
// pass on one device, but only the system-scope pair orders the payload
// across devices. The generated PTX carries st.release.sys /
// ld.acquire.sys; the build that last changed this checked for them.
using SeqAtomic = cuda::atomic<unsigned, cuda::thread_scope_system>;

__device__ void seq_publish(void *slot, unsigned seq) {
    reinterpret_cast<SeqAtomic *>(seq_word(slot))
        ->store(seq, cuda::memory_order_release);
}

__device__ unsigned seq_observe(const void *slot) {
    return reinterpret_cast<const SeqAtomic *>(slot)->load(
        cuda::memory_order_acquire);
}

__device__ unsigned *flags_word(void *slot) {
    return reinterpret_cast<unsigned *>(reinterpret_cast<char *>(slot) + 4);
}

__device__ void *payload_of(void *slot) {
    return reinterpret_cast<char *>(slot) + kHeaderBytes;
}

__device__ const void *payload_of_const(const void *slot) {
    return reinterpret_cast<const char *>(slot) + kHeaderBytes;
}

template <bool Vec>
__device__ void copy_f32(float *dst, const float *src, int count, int start,
                         int stride) {
    if constexpr (Vec) {
        const int vecs = count >> 2;
        float4 *dst4 = reinterpret_cast<float4 *>(dst);
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        for (int i = start; i < vecs; i += stride) {
            dst4[i] = src4[i];
        }
        const int tail_base = vecs << 2;
        for (int t = start; t < count - tail_base; t += stride) {
            dst[tail_base + t] = src[tail_base + t];
        }
    } else {
        for (int i = start; i < count; i += stride) {
            dst[i] = src[i];
        }
    }
}

template <bool Vec>
__global__ void publish_f32_kernel(const float *src, void *dst_slot,
                                   int count) {
    float *dst = reinterpret_cast<float *>(payload_of(dst_slot));
    copy_f32<Vec>(dst, src, count,
                  (int)(blockIdx.x * kThreads + threadIdx.x),
                  kThreads * (int)gridDim.x);
}

/// One thread, ordered after the multi-block f32 data launch on the same
/// stream. Clear the old slot's flags before making the new sequence visible.
__global__ void publish_commit_kernel(void *dst_slot, unsigned seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *flags_word(dst_slot) = 0;
        seq_publish(dst_slot, seq);
    }
}

template <fifi_ring::PollMode Policy>
__device__ bool wait_for_slots(const void *slot0, const void *slot1,
                               const void *slot2, int peer_count,
                               unsigned seq,
                               unsigned long long timeout_cycles) {
    const void *slots[kMaxPeers] = {slot0, slot1, slot2};
    const unsigned long long start = clock64();
    unsigned sleep_ns = kMinSleepNs;
    for (;;) {
        bool ready = true;
        for (int p = 0; p < peer_count; ++p) {
            const unsigned seen = seq_observe(slots[p]);
            if (seen != seq) {
                ready = false;
                break;
            }
        }
        if (ready) {
            return true;
        }
        const unsigned long long elapsed = clock64() - start;
        if (elapsed >= timeout_cycles) {
            return false;
        }
        if constexpr (Policy == fifi_ring::PollMode::Adaptive) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (elapsed >= kFastSpinCycles) {
                __nanosleep(sleep_ns);
                if (sleep_ns < kMaxSleepNs) {
                    sleep_ns <<= 1;
                }
            }
#endif
        } else {
            (void)sleep_ns;
        }
    }
}

template <fifi_ring::PollMode Policy>
__device__ int wait_and_fence(const void *slot0, const void *slot1,
                              const void *slot2, int peer_count, unsigned seq,
                              unsigned long long timeout_cycles,
                              unsigned *status) {
    if (wait_for_slots<Policy>(slot0, slot1, slot2, peer_count, seq,
                               timeout_cycles)) {
        const void *slots[kMaxPeers] = {slot0, slot1, slot2};
        unsigned flags = 0;
        for (int p = 0; p < peer_count; ++p) {
            flags |= *reinterpret_cast<const volatile unsigned *>(
                reinterpret_cast<const char *>(slots[p]) + 4);
        }
        __threadfence_system();
        if (flags != 0) {
            atomicOr(status, kStatusOverflow);
        }
        return 1;
    }
    atomicOr(status, kStatusTimeout);
    return 0;
}

template <typename Payload, bool Vec>
__device__ void sum_slice(float *out, const float *own,
                          const void *const *slots, int peer_count,
                          int slot_elem_offset, int count, int start,
                          int stride) {
    if constexpr (Vec) {
        const int vecs = count >> 2;
        float4 *out4 = reinterpret_cast<float4 *>(out);
        const float4 *own4 = reinterpret_cast<const float4 *>(own);
        for (int i = start; i < vecs; i += stride) {
            float4 sum = own4[i];
            for (int p = 0; p < peer_count; ++p) {
                const Payload *base =
                    reinterpret_cast<const Payload *>(payload_of_const(slots[p])) +
                    slot_elem_offset;
                if constexpr (sizeof(Payload) == 2) {
                    const Half4 h4 = reinterpret_cast<const Half4 *>(base)[i];
                    const float2 lo = __half22float2(h4.lo);
                    const float2 hi = __half22float2(h4.hi);
                    sum.x += lo.x;
                    sum.y += lo.y;
                    sum.z += hi.x;
                    sum.w += hi.y;
                } else {
                    const float4 p4 = reinterpret_cast<const float4 *>(base)[i];
                    sum.x += p4.x;
                    sum.y += p4.y;
                    sum.z += p4.z;
                    sum.w += p4.w;
                }
            }
            out4[i] = sum;
        }
        const int tail_base = vecs << 2;
        for (int t = start; t < count - tail_base; t += stride) {
            const int idx = tail_base + t;
            float sum = own[idx];
            for (int p = 0; p < peer_count; ++p) {
                const Payload *base =
                    reinterpret_cast<const Payload *>(payload_of_const(slots[p])) +
                    slot_elem_offset;
                if constexpr (sizeof(Payload) == 2) {
                    sum += __half2float(base[idx]);
                } else {
                    sum += base[idx];
                }
            }
            out[idx] = sum;
        }
    } else {
        for (int i = start; i < count; i += stride) {
            float sum = own[i];
            for (int p = 0; p < peer_count; ++p) {
                const Payload *base =
                    reinterpret_cast<const Payload *>(payload_of_const(slots[p])) +
                    slot_elem_offset;
                if constexpr (sizeof(Payload) == 2) {
                    sum += __half2float(base[i]);
                } else {
                    sum += base[i];
                }
            }
            out[i] = sum;
        }
    }
}

template <typename Payload, bool Vec, fifi_ring::PollMode Policy>
__global__ void wait_sum_kernel(float *out, const float *own,
                                const void *slot0, const void *slot1,
                                const void *slot2, int peer_count,
                                int count, unsigned seq,
                                unsigned long long timeout_cycles,
                                unsigned *status) {
    __shared__ int proceed;
    if (threadIdx.x == 0) {
        proceed = wait_and_fence<Policy>(slot0, slot1, slot2, peer_count, seq,
                                         timeout_cycles, status);
    }
    __syncthreads();
    if (proceed == 0) {
        return;
    }
    const void *slots[kMaxPeers] = {slot0, slot1, slot2};
    sum_slice<Payload, Vec>(out, own, slots, peer_count, 0, count,
                            (int)(blockIdx.x * kThreads + threadIdx.x),
                            kThreads * (int)gridDim.x);
}

template <typename Payload, bool Vec, fifi_ring::PollMode Policy>
__global__ void wait_sum_pair_kernel(float *out_a, const float *own_a,
                                     int count_a, float *out_b,
                                     const float *own_b, int count_b,
                                     const void *slot0, const void *slot1,
                                     const void *slot2, int peer_count,
                                     unsigned seq,
                                     unsigned long long timeout_cycles,
                                     unsigned *status) {
    __shared__ int proceed;
    if (threadIdx.x == 0) {
        proceed = wait_and_fence<Policy>(slot0, slot1, slot2, peer_count, seq,
                                         timeout_cycles, status);
    }
    __syncthreads();
    if (proceed == 0) {
        return;
    }
    const void *slots[kMaxPeers] = {slot0, slot1, slot2};
    const int start = (int)(blockIdx.x * kThreads + threadIdx.x);
    const int stride = kThreads * (int)gridDim.x;
    const int b_off = (count_a + 7) & ~7;
    sum_slice<Payload, Vec>(out_a, own_a, slots, peer_count, 0, count_a, start,
                            stride);
    sum_slice<Payload, Vec>(out_b, own_b, slots, peer_count, b_off, count_b,
                            start, stride);
}

template <bool Vec, fifi_ring::PollMode Policy>
__global__ void wait_copy_kernel(float *out, const void *slot, int count,
                                 unsigned seq,
                                 unsigned long long timeout_cycles,
                                 unsigned *status) {
    __shared__ int proceed;
    if (threadIdx.x == 0) {
        proceed = 0;
        if (wait_for_slots<Policy>(slot, nullptr, nullptr, 1, seq,
                                   timeout_cycles)) {
            proceed = 1;
        } else {
            atomicOr(status, kStatusTimeout);
        }
    }
    __syncthreads();
    if (proceed == 0) {
        return;
    }
    const float *payload =
        reinterpret_cast<const float *>(payload_of_const(slot));
    copy_f32<Vec>(out, payload, count,
                  (int)(blockIdx.x * kThreads + threadIdx.x),
                  kThreads * (int)gridDim.x);
}

bool publish_args_ok(const float *src, const void *dst_slot, int count,
                     unsigned seq) {
    return src != nullptr && dst_slot != nullptr && aligned16(src) &&
           aligned16(dst_slot) && count > 0 && count <= kMaxValues &&
           seq != 0;
}

bool wait_args_ok(const float *out, const float *own, const void *s0,
                  const void *s1, const void *s2, int peer_count, int count,
                  unsigned seq, const unsigned *status) {
    if (out == nullptr || own == nullptr || status == nullptr ||
        !aligned16(out) || !aligned16(own) || peer_count < 0 ||
        peer_count > kMaxPeers || count <= 0 || count > kMaxValues ||
        seq == 0) {
        return false;
    }
    const void *slots[kMaxPeers] = {s0, s1, s2};
    for (int p = 0; p < peer_count; ++p) {
        if (slots[p] == nullptr || !aligned16(slots[p])) {
            return false;
        }
    }
    return true;
}

cudaStream_t as_stream(void *stream) {
    return reinterpret_cast<cudaStream_t>(stream);
}

/// One block covers this many values before the multi-block form pays
/// for its two extra launches (the eager step's payloads all sit below).
constexpr int kSingleBlockValues = fifi_ring::kValuesPerBlock;
static_assert(kSingleBlockValues == kThreads * 8);

template <bool Vec>
__device__ unsigned copy_f16(half *dst, const float *src, int count, int start,
                             int stride) {
    unsigned local = 0;
    if constexpr (Vec) {
        Half4 *dst4 = reinterpret_cast<Half4 *>(dst);
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        const int vecs = count >> 2;
        for (int i = start; i < vecs; i += stride) {
            const float4 v = src4[i];
            if (!(fabsf(v.x) <= 65504.0f) || !(fabsf(v.y) <= 65504.0f) ||
                !(fabsf(v.z) <= 65504.0f) || !(fabsf(v.w) <= 65504.0f)) {
                local = kFlagOverflow;
            }
            dst4[i] = Half4{__float22half2_rn(make_float2(v.x, v.y)),
                            __float22half2_rn(make_float2(v.z, v.w))};
        }
        const int tail_base = vecs << 2;
        for (int t = start; t < count - tail_base; t += stride) {
            const int idx = tail_base + t;
            const float v = src[idx];
            if (!(fabsf(v) <= 65504.0f)) {
                local = kFlagOverflow;
            }
            dst[idx] = __float2half_rn(v);
        }
    } else {
        for (int i = start; i < count; i += stride) {
            const float v = src[i];
            if (!(fabsf(v) <= 65504.0f)) {
                local = kFlagOverflow;
            }
            dst[i] = __float2half_rn(v);
        }
    }
    return local;
}

template <bool Vec>
__global__ void publish_f16_small_kernel(const float *src, void *dst_slot,
                                         int count, unsigned seq) {
    __shared__ unsigned overflow;
    if (threadIdx.x == 0) {
        overflow = 0;
    }
    __syncthreads();
    half *dst = reinterpret_cast<half *>(payload_of(dst_slot));
    const unsigned local = copy_f16<Vec>(dst, src, count, (int)threadIdx.x, kThreads);
    if (local != 0) {
        atomicOr(&overflow, local);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *flags_word(dst_slot) = overflow;
        seq_publish(dst_slot, seq);
    }
}

template <bool Vec>
__global__ void publish_pair_f16_small_kernel(const float *src_a, int count_a,
                                              const float *src_b, int count_b,
                                              void *dst_slot, unsigned seq) {
    __shared__ unsigned overflow;
    if (threadIdx.x == 0) {
        overflow = 0;
    }
    __syncthreads();
    half *dst = reinterpret_cast<half *>(payload_of(dst_slot));
    const int b_off = (count_a + 7) & ~7;
    const unsigned local =
        copy_f16<Vec>(dst, src_a, count_a, (int)threadIdx.x, kThreads) |
        copy_f16<Vec>(dst + b_off, src_b, count_b, (int)threadIdx.x, kThreads);
    if (local != 0) {
        atomicOr(&overflow, local);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *flags_word(dst_slot) = overflow;
        seq_publish(dst_slot, seq);
    }
}

template <bool Vec>
__global__ void publish_pair_f32_kernel(const float *src_a, int count_a,
                                        const float *src_b, int count_b,
                                        void *dst_slot) {
    float *dst = reinterpret_cast<float *>(payload_of(dst_slot));
    const int start = (int)(blockIdx.x * kThreads + threadIdx.x);
    const int stride = kThreads * (int)gridDim.x;
    const int b_off = (count_a + 7) & ~7;
    copy_f32<Vec>(dst, src_a, count_a, start, stride);
    copy_f32<Vec>(dst + b_off, src_b, count_b, start, stride);
}

template <bool Vec>
__global__ void publish_pair_f32_small_kernel(const float *src_a, int count_a,
                                              const float *src_b, int count_b,
                                              void *dst_slot, unsigned seq) {
    float *dst = reinterpret_cast<float *>(payload_of(dst_slot));
    const int b_off = (count_a + 7) & ~7;
    copy_f32<Vec>(dst, src_a, count_a, (int)threadIdx.x, kThreads);
    copy_f32<Vec>(dst + b_off, src_b, count_b, (int)threadIdx.x, kThreads);
    __syncthreads();
    if (threadIdx.x == 0) {
        *flags_word(dst_slot) = 0;
        seq_publish(dst_slot, seq);
    }
}

template <bool Vec>
__global__ void publish_f32_small_kernel(const float *src, void *dst_slot,
                                         int count, unsigned seq) {
    float *dst = reinterpret_cast<float *>(payload_of(dst_slot));
    copy_f32<Vec>(dst, src, count, (int)threadIdx.x, kThreads);
    __syncthreads();
    if (threadIdx.x == 0) {
        *flags_word(dst_slot) = 0;
        seq_publish(dst_slot, seq);
    }
}

int current_sm_count() {
    static std::atomic<int> cached[64]{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 0;
    }
    const bool trackable = (device >= 0 && device < 64);
    if (trackable) {
        const int nsm = cached[device].load(std::memory_order_acquire);
        if (nsm > 0) {
            return nsm;
        }
    }
    int nsm = 0;
    if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess ||
        nsm <= 0) {
        return 0;
    }
    if (trackable) {
        cached[device].store(nsm, std::memory_order_release);
    }
    return nsm;
}

bool vec_mode() {
    static const bool enabled =
        fifi_ring::vec_enabled(std::getenv("INFERENCE_CUDA_P2P_RING_VEC"));
    return enabled;
}

fifi_ring::PollMode poll_mode() {
    static const fifi_ring::PollMode mode =
        fifi_ring::parse_poll_mode(std::getenv("INFERENCE_CUDA_P2P_RING_POLL"));
    return mode;
}

int payload_blocks(int count) {
    if (count <= kSingleBlockValues) {
        return 1;
    }
    // Opt in before process start; the disabled path retains one-block launches.
    static const fifi_ring::MultiblockMode mode =
        fifi_ring::parse_multiblock_mode(
            std::getenv("INFERENCE_CUDA_P2P_RING_MULTIBLOCK"));
    if (mode == fifi_ring::MultiblockMode::Off) {
        return 1;
    }
    return fifi_ring::payload_blocks_for_device(count, current_sm_count(), mode);
}

template <typename Payload>
void launch_wait_sum(int blocks, cudaStream_t s, float *out, const float *own,
                     const void *s0, const void *s1, const void *s2,
                     int peer_count, int count, unsigned seq,
                     unsigned long long timeout_cycles, unsigned *status) {
    const bool vec = vec_mode();
    const fifi_ring::PollMode poll = poll_mode();
    if (vec && poll == fifi_ring::PollMode::Adaptive) {
        wait_sum_kernel<Payload, true, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out, own, s0, s1, s2, peer_count,
                                         count, seq, timeout_cycles, status);
    } else if (vec) {
        wait_sum_kernel<Payload, true, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out, own, s0, s1, s2, peer_count,
                                         count, seq, timeout_cycles, status);
    } else if (poll == fifi_ring::PollMode::Adaptive) {
        wait_sum_kernel<Payload, false, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out, own, s0, s1, s2, peer_count,
                                         count, seq, timeout_cycles, status);
    } else {
        wait_sum_kernel<Payload, false, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out, own, s0, s1, s2, peer_count,
                                         count, seq, timeout_cycles, status);
    }
}

void launch_wait_copy(int blocks, cudaStream_t s, float *out,
                      const void *peer_slot, int count, unsigned seq,
                      unsigned long long timeout_cycles, unsigned *status) {
    const bool vec = vec_mode();
    const fifi_ring::PollMode poll = poll_mode();
    if (vec && poll == fifi_ring::PollMode::Adaptive) {
        wait_copy_kernel<true, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out, peer_slot, count, seq,
                                         timeout_cycles, status);
    } else if (vec) {
        wait_copy_kernel<true, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out, peer_slot, count, seq,
                                         timeout_cycles, status);
    } else if (poll == fifi_ring::PollMode::Adaptive) {
        wait_copy_kernel<false, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out, peer_slot, count, seq,
                                         timeout_cycles, status);
    } else {
        wait_copy_kernel<false, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out, peer_slot, count, seq,
                                         timeout_cycles, status);
    }
}

template <typename Payload>
void launch_wait_sum_pair(int blocks, cudaStream_t s, float *out_a,
                          const float *own_a, int count_a, float *out_b,
                          const float *own_b, int count_b, const void *s0,
                          const void *s1, const void *s2, int peer_count,
                          unsigned seq, unsigned long long timeout_cycles,
                          unsigned *status) {
    const bool vec = vec_mode();
    const fifi_ring::PollMode poll = poll_mode();
    if (vec && poll == fifi_ring::PollMode::Adaptive) {
        wait_sum_pair_kernel<Payload, true, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out_a, own_a, count_a, out_b, own_b,
                                         count_b, s0, s1, s2, peer_count, seq,
                                         timeout_cycles, status);
    } else if (vec) {
        wait_sum_pair_kernel<Payload, true, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out_a, own_a, count_a, out_b, own_b,
                                         count_b, s0, s1, s2, peer_count, seq,
                                         timeout_cycles, status);
    } else if (poll == fifi_ring::PollMode::Adaptive) {
        wait_sum_pair_kernel<Payload, false, fifi_ring::PollMode::Adaptive>
            <<<blocks, kThreads, 0, s>>>(out_a, own_a, count_a, out_b, own_b,
                                         count_b, s0, s1, s2, peer_count, seq,
                                         timeout_cycles, status);
    } else {
        wait_sum_pair_kernel<Payload, false, fifi_ring::PollMode::Spin>
            <<<blocks, kThreads, 0, s>>>(out_a, own_a, count_a, out_b, own_b,
                                         count_b, s0, s1, s2, peer_count, seq,
                                         timeout_cycles, status);
    }
}

} // namespace

extern "C" int inference_cuda_ring_publish_f16(void *stream,
                                               const float *src,
                                               void *dst_slot, int count,
                                               unsigned seq) {
    try {
        if (!publish_args_ok(src, dst_slot, count, seq) || count > kMaxF16Values) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        cudaStream_t s = as_stream(stream);
        // The destination is peer memory. Keep overflow aggregation in one
        // local block: remote atomics are not available on every P2P link.
        if (vec_mode()) {
            publish_f16_small_kernel<true><<<1, kThreads, 0, s>>>(src, dst_slot,
                                                                  count, seq);
        } else {
            publish_f16_small_kernel<false><<<1, kThreads, 0, s>>>(src, dst_slot,
                                                                   count, seq);
        }
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_publish_f32(void *stream,
                                               const float *src,
                                               void *dst_slot, int count,
                                               unsigned seq) {
    try {
        if (!publish_args_ok(src, dst_slot, count, seq)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        cudaStream_t s = as_stream(stream);
        const int blocks = payload_blocks(count);
        const bool vec = vec_mode();
        if (blocks == 1) {
            if (vec) {
                publish_f32_small_kernel<true><<<1, kThreads, 0, s>>>(
                    src, dst_slot, count, seq);
            } else {
                publish_f32_small_kernel<false><<<1, kThreads, 0, s>>>(
                    src, dst_slot, count, seq);
            }
        } else {
            if (vec) {
                publish_f32_kernel<true><<<blocks, kThreads, 0, s>>>(
                    src, dst_slot, count);
            } else {
                publish_f32_kernel<false><<<blocks, kThreads, 0, s>>>(
                    src, dst_slot, count);
            }
            publish_commit_kernel<<<1, 1, 0, s>>>(dst_slot, seq);
        }
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_wait_sum_f16(
    void *stream, float *out, const float *own, const void *peer_slot0,
    const void *peer_slot1, const void *peer_slot2, int peer_count,
    int count, unsigned seq, unsigned long long timeout_cycles,
    unsigned *status) {
    try {
        if (!wait_args_ok(out, own, peer_slot0, peer_slot1, peer_slot2,
                          peer_count, count, seq, status) || count > kMaxF16Values) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        launch_wait_sum<half>(payload_blocks(count), as_stream(stream), out, own,
                              peer_slot0, peer_slot1, peer_slot2, peer_count,
                              count, seq, timeout_cycles, status);
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_wait_copy_f32(
    void *stream, float *out, const void *peer_slot, int count, unsigned seq,
    unsigned long long timeout_cycles, unsigned *status) {
    try {
        if (out == nullptr || peer_slot == nullptr || status == nullptr ||
            !aligned16(out) || !aligned16(peer_slot) || count <= 0 ||
            count > kMaxValues || seq == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        launch_wait_copy(payload_blocks(count), as_stream(stream), out,
                         peer_slot, count, seq, timeout_cycles, status);
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_wait_sum_f32(
    void *stream, float *out, const float *own, const void *peer_slot0,
    const void *peer_slot1, const void *peer_slot2, int peer_count,
    int count, unsigned seq, unsigned long long timeout_cycles,
    unsigned *status) {
    try {
        if (!wait_args_ok(out, own, peer_slot0, peer_slot1, peer_slot2,
                          peer_count, count, seq, status)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        launch_wait_sum<float>(payload_blocks(count), as_stream(stream), out,
                               own, peer_slot0, peer_slot1, peer_slot2,
                               peer_count, count, seq, timeout_cycles, status);
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_publish_pair_f16(
    void *stream, const float *src_a, int count_a, const float *src_b,
    int count_b, void *dst_slot, unsigned seq) {
    try {
        if (src_a == nullptr || src_b == nullptr || dst_slot == nullptr ||
            !aligned16(src_a) || !aligned16(src_b) || !aligned16(dst_slot) ||
            seq == 0 ||
            !fifi_ring::pair_payload_fits(count_a, count_b, kMaxF16Values)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        cudaStream_t s = as_stream(stream);
        if (vec_mode()) {
            publish_pair_f16_small_kernel<true><<<1, kThreads, 0, s>>>(
                src_a, count_a, src_b, count_b, dst_slot, seq);
        } else {
            publish_pair_f16_small_kernel<false><<<1, kThreads, 0, s>>>(
                src_a, count_a, src_b, count_b, dst_slot, seq);
        }
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_publish_pair_f32(
    void *stream, const float *src_a, int count_a, const float *src_b,
    int count_b, void *dst_slot, unsigned seq) {
    try {
        if (src_a == nullptr || src_b == nullptr || dst_slot == nullptr ||
            !aligned16(src_a) || !aligned16(src_b) || !aligned16(dst_slot) ||
            seq == 0 ||
            !fifi_ring::pair_payload_fits(count_a, count_b, kMaxValues)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        cudaStream_t s = as_stream(stream);
        const int blocks =
            payload_blocks(fifi_ring::pair_payload_values(count_a, count_b));
        const bool vec = vec_mode();
        if (blocks == 1) {
            if (vec) {
                publish_pair_f32_small_kernel<true><<<1, kThreads, 0, s>>>(
                    src_a, count_a, src_b, count_b, dst_slot, seq);
            } else {
                publish_pair_f32_small_kernel<false><<<1, kThreads, 0, s>>>(
                    src_a, count_a, src_b, count_b, dst_slot, seq);
            }
        } else {
            if (vec) {
                publish_pair_f32_kernel<true><<<blocks, kThreads, 0, s>>>(
                    src_a, count_a, src_b, count_b, dst_slot);
            } else {
                publish_pair_f32_kernel<false><<<blocks, kThreads, 0, s>>>(
                    src_a, count_a, src_b, count_b, dst_slot);
            }
            publish_commit_kernel<<<1, 1, 0, s>>>(dst_slot, seq);
        }
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_wait_sum_pair_f16(
    void *stream, float *out_a, const float *own_a, int count_a, float *out_b,
    const float *own_b, int count_b, const void *peer_slot0,
    const void *peer_slot1, const void *peer_slot2, int peer_count,
    unsigned seq, unsigned long long timeout_cycles, unsigned *status) {
    try {
        if (!fifi_ring::pair_payload_fits(count_a, count_b, kMaxF16Values) ||
            !wait_args_ok(out_a, own_a, peer_slot0, peer_slot1, peer_slot2,
                          peer_count, count_a, seq, status) ||
            out_b == nullptr || own_b == nullptr || !aligned16(out_b) ||
            !aligned16(own_b)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        const int blocks =
            payload_blocks(fifi_ring::pair_payload_values(count_a, count_b));
        launch_wait_sum_pair<half>(blocks, as_stream(stream), out_a, own_a,
                                   count_a, out_b, own_b, count_b, peer_slot0,
                                   peer_slot1, peer_slot2, peer_count, seq,
                                   timeout_cycles, status);
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_ring_wait_sum_pair_f32(
    void *stream, float *out_a, const float *own_a, int count_a, float *out_b,
    const float *own_b, int count_b, const void *peer_slot0,
    const void *peer_slot1, const void *peer_slot2, int peer_count,
    unsigned seq, unsigned long long timeout_cycles, unsigned *status) {
    try {
        if (!fifi_ring::pair_payload_fits(count_a, count_b, kMaxValues) ||
            !wait_args_ok(out_a, own_a, peer_slot0, peer_slot1, peer_slot2,
                          peer_count, count_a, seq, status) ||
            out_b == nullptr || own_b == nullptr || !aligned16(out_b) ||
            !aligned16(own_b)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        const int blocks =
            payload_blocks(fifi_ring::pair_payload_values(count_a, count_b));
        launch_wait_sum_pair<float>(blocks, as_stream(stream), out_a, own_a,
                                    count_a, out_b, own_b, count_b, peer_slot0,
                                    peer_slot1, peer_slot2, peer_count, seq,
                                    timeout_cycles, status);
        return finish(cudaGetLastError());
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
