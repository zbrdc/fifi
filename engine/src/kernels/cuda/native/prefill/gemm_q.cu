/*
 * C ABI entry points for the in-house Ampere INT8 Tensor Core dense prefill
 * quantized GEMM and universal Q8_1 activation quantizer (prefill/gemm_q.h).
 */
#include <climits>
#include <cstdint>

#define GEMM_Q_DEFINE_DENSE_HELPERS
#include "abi.h"
#include "device.h"
#include "prefill/gemm_q.h"
#include "prefill/gemm_q4k.cuh"
#include "prefill/gemm_q_codebook.cuh"
#include "prefill/gemm_q_types.cuh"

namespace {

constexpr int kKActGrid = 64;
constexpr int kKGrid128 = 128;
constexpr int kKGrid = 256;
constexpr int kKMax = 32768;
constexpr int kColsMax = 4096;
constexpr int kRowStrideMax = 1 << 30;
constexpr long long kGridLimit = 1LL << 30;

struct WeightSpec {
    int block_values;
    int block_bytes;
    int k_grid;
    size_t table_bytes;
};

WeightSpec weight_spec(int type) {
    switch (type) {
    case INFERENCE_CUDA_TYPE_Q5_0:  return {32, 22, kKActGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q8_0:  return {32, 34, kKActGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q4_K:  return {256, 144, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q5_K:  return {256, 176, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q6_K:  return {256, 210, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_NVFP4: return {64, 36, kKGrid128, 0u};
    case gguf::kIq2Xxs:             return {256, gguf::Iq2Xxs::kBlockBytes, kKGrid, 4u * gguf::Iq2Xxs::kHostTabWords};
    case gguf::kIq2Xs:              return {256, gguf::Iq2Xs::kBlockBytes, kKGrid, 4u * gguf::Iq2Xs::kHostTabWords};
    case gguf::kIq3Xxs:             return {256, gguf::Iq3Xxs::kBlockBytes, kKGrid, 4u * gguf::Iq3Xxs::kHostTabWords};
    case gguf::kIq1S:               return {256, gguf::Iq1S::kBlockBytes, kKGrid, 4u * gguf::Iq1S::kHostTabWords};
    case gguf::kIq4Nl:              return {32, gguf::Iq4Nl::kBlockBytes, kKActGrid, 4u * gguf::Iq4Nl::kHostTabWords};
    case gguf::kIq3S:               return {256, gguf::Iq3S::kBlockBytes, kKGrid, 4u * gguf::Iq3S::kHostTabWords};
    case gguf::kIq2S:               return {256, gguf::Iq2S::kBlockBytes, kKGrid, 4u * gguf::Iq2S::kHostTabWords};
    case gguf::kIq4Xs:              return {256, gguf::Iq4Xs::kBlockBytes, kKGrid, 4u * gguf::Iq4Xs::kHostTabWords};
    case gguf::kIq1M:               return {256, gguf::Iq1M::kBlockBytes, kKGrid, 4u * gguf::Iq1M::kHostTabWords};
    case gguf::kQ2_0:               return {64, gguf::Q2_0::kBlockBytes, kKActGrid, 4u * gguf::Q2_0::kHostTabWords};
    case gguf::kQ4_0:               return {32, gguf::Q4_0::kBlockBytes, kKActGrid, 4u * gguf::Q4_0::kHostTabWords};
    case gguf::kQ2K:                return {256, gguf::Q2K::kBlockBytes, kKGrid, 4u * gguf::Q2K::kHostTabWords};
    case gguf::kQ3K:                return {256, gguf::Q3K::kBlockBytes, kKGrid, 4u * gguf::Q3K::kHostTabWords};
    case gguf::kMxfp4:              return {32, gguf::Mxfp4::kBlockBytes, kKActGrid, 4u * gguf::Mxfp4::kHostTabWords};
    default:                        return {0, 0, 0, 0u};
    }
}

bool aligned_to(const void *p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? (a_bytes <= pb - pa) : (b_bytes <= pa - pb);
}

long long ceil_div(long long a, long long b) {
    return (a + b - 1) / b;
}

size_t act_bytes_unchecked(int k, int m) {
    const int k_pad = gemm_q_ampere::pad128(k);
    const size_t qs_bytes = static_cast<size_t>(k_pad) * static_cast<size_t>(m);
    const size_t ds_bytes = static_cast<size_t>(k_pad / 128) * 8u *
                            static_cast<size_t>(gemm_q_ampere::pad16(m)) * sizeof(float);
    return qs_bytes + ds_bytes;
}

bool valid_quantize(const inference_cuda_gemm_q_quantize_args *a) {
    if (a == nullptr || a->x == nullptr || a->y == nullptr || a->pad_ != 0) {
        return false;
    }
    if (a->k < kKActGrid || a->k > kKMax || (a->k % kKActGrid) != 0) {
        return false;
    }
    if (a->row_stride < a->k || (a->row_stride % 4) != 0 || a->row_stride > kRowStrideMax) {
        return false;
    }
    if (a->m < 1 || a->m > kColsMax) {
        return false;
    }
    if (!aligned_to(a->x, 16u) || !aligned_to(a->y, 16u)) {
        return false;
    }
    const size_t x_bytes =
        (static_cast<size_t>(a->m - 1) * static_cast<size_t>(a->row_stride) +
         static_cast<size_t>(a->k)) * sizeof(float);
    const size_t y_bytes = act_bytes_unchecked(a->k, a->m);
    return apart(a->x, x_bytes, a->y, y_bytes);
}

bool valid_dense(const inference_cuda_gemm_q_dense_args *a, WeightSpec spec) {
    if (a == nullptr || a->w == nullptr || a->y == nullptr || a->dst == nullptr) {
        return false;
    }
    if (spec.block_values == 0) {
        return false;
    }
    if (a->k < spec.k_grid || a->k > kKMax || (a->k % spec.k_grid) != 0) {
        return false;
    }
    if (a->n < 1 || a->m < 1 || a->m > kColsMax) {
        return false;
    }
    if (a->col_off < 0 || static_cast<long long>(a->ld) < static_cast<long long>(a->col_off) + a->n) {
        return false;
    }
    if (static_cast<long long>(a->m - 1) * a->ld + a->col_off + a->n > INT_MAX) {
        return false;
    }
    const long long grid = ceil_div(a->n, 64) * ceil_div(a->m, 16) * (a->k / spec.k_grid);
    if (grid >= kGridLimit) {
        return false;
    }
    if ((a->fixup == nullptr) != (a->fixup_bytes == 0u)) {
        return false;
    }
    if (a->y_scale != nullptr && a->type != INFERENCE_CUDA_TYPE_NVFP4) {
        return false;
    }
    if (a->table_bytes != spec.table_bytes || (a->table_bytes != 0u && a->table == nullptr) ||
        (a->table_bytes == 0u && a->table != nullptr)) {
        return false;
    }
    if (!aligned_to(a->w, 16u) || !aligned_to(a->y, 16u) || !aligned_to(a->dst, 4u)) {
        return false;
    }
    if (a->fixup != nullptr && !aligned_to(a->fixup, 16u)) {
        return false;
    }
    if (a->y_scale != nullptr && !aligned_to(a->y_scale, 4u)) {
        return false;
    }

    const size_t w_bytes = static_cast<size_t>(a->n) *
                           static_cast<size_t>(a->k / spec.block_values) *
                           static_cast<size_t>(spec.block_bytes);
    const size_t y_bytes = act_bytes_unchecked(a->k, a->m);
    const size_t dst_bytes =
        (static_cast<size_t>(a->m - 1) * static_cast<size_t>(a->ld) +
         static_cast<size_t>(a->col_off) + static_cast<size_t>(a->n)) * sizeof(float);

    if (!apart(a->dst, dst_bytes, a->w, w_bytes) || !apart(a->dst, dst_bytes, a->y, y_bytes)) {
        return false;
    }
    if (a->y_scale != nullptr) {
        const size_t ys_bytes = static_cast<size_t>(a->m) * sizeof(float);
        if (!apart(a->dst, dst_bytes, a->y_scale, ys_bytes)) {
            return false;
        }
        if (a->fixup != nullptr && !apart(a->fixup, a->fixup_bytes, a->y_scale, ys_bytes)) {
            return false;
        }
    }
    if (a->fixup != nullptr) {
        if (!apart(a->fixup, a->fixup_bytes, a->w, w_bytes) ||
            !apart(a->fixup, a->fixup_bytes, a->y, y_bytes) ||
            !apart(a->fixup, a->fixup_bytes, a->dst, dst_bytes)) {
            return false;
        }
    }
    return true;
}

struct DeviceInfo {
    int device = 0;
    int cc_major = 0;
    int nsm = 0;
};

cudaError_t query_device_info(DeviceInfo *out) {
    cudaError_t err = cudaGetDevice(&out->device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&out->cc_major, cudaDevAttrComputeCapabilityMajor, out->device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&out->nsm, cudaDevAttrMultiProcessorCount, out->device);
    return err;
}

}  // namespace

extern "C" size_t inference_cuda_gemm_q_act_bytes(int k, int m) {
    if (k < kKActGrid || k > kKMax || (k % kKActGrid) != 0 || m < 1 || m > kColsMax) {
        return 0u;
    }
    return act_bytes_unchecked(k, m);
}

extern "C" size_t inference_cuda_gemm_q_fixup_bytes(int nsm) {
    if (nsm <= 0) {
        return 0u;
    }
    const size_t flags_bytes = gemm_q_ampere::align256(static_cast<size_t>(nsm) * 2u * sizeof(uint32_t));
    const size_t partials_bytes = static_cast<size_t>(nsm) * 128u * 128u * sizeof(float);
    return flags_bytes + partials_bytes;
}

extern "C" int inference_cuda_gemm_q_quantize(const inference_cuda_gemm_q_quantize_args *args,
                                              void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_quantize(args)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        int device = 0;
        failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok()) {
            failure.record(
                gemm_q_ampere::launch_quantize_q8_1(
                    reinterpret_cast<const float *>(args->x), args->y,
                    args->k, args->row_stride, args->m, device,
                    static_cast<cudaStream_t>(stream)),
                INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

static int launch_dense_impl(
        const inference_cuda_gemm_q_dense_args *args, void *stream, int *out_stage, int partition_sms) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        const WeightSpec spec = (args != nullptr) ? weight_spec(args->type) : WeightSpec{0, 0, 0, 0u};
        if (!valid_dense(args, spec)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        DeviceInfo dev;
        failure.record(query_device_info(&dev), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok() && (dev.cc_major < 8 || dev.nsm <= 0)) {
            failure.record(cudaErrorNotSupported, INFERENCE_CUDA_STAGE_LAUNCH);
        }
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
        // Keep the device query and all capacity checks. Only the reduction partition
        // changes, and the Stream-K grid must still fit the actual device.
        if (failure.ok() && partition_sms != 0) {
            if (gemm_q_ampere::dense_full_k || args->type != INFERENCE_CUDA_TYPE_Q4_K || partition_sms < 1 || partition_sms > dev.nsm) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            dev.nsm = partition_sms;
        }
#else
        (void)partition_sms;
#endif
        if (failure.ok()) {
            size_t required = 0u;
            cudaError_t req_err = cudaSuccess;
            switch (args->type) {
            case INFERENCE_CUDA_TYPE_Q4_K:
            case INFERENCE_CUDA_TYPE_Q5_K:
                req_err = gemm_q_ampere::q4k_required_fixup_bytes(
                    args->n, args->k, args->m, dev.nsm, dev.device,
                    args->type == INFERENCE_CUDA_TYPE_Q5_K, &required);
                break;
            case INFERENCE_CUDA_TYPE_Q8_0:
                req_err = gemm_q_ampere::typed_required_fixup_bytes<gemm_q_ampere::WeightType::Q8_0>(
                    args->n, args->k, args->m, dev.nsm, dev.device, &required);
                break;
            case INFERENCE_CUDA_TYPE_Q5_0:
                req_err = gemm_q_ampere::typed_required_fixup_bytes<gemm_q_ampere::WeightType::Q5_0>(
                    args->n, args->k, args->m, dev.nsm, dev.device, &required);
                break;
            case INFERENCE_CUDA_TYPE_Q6_K:
                req_err = gemm_q_ampere::typed_required_fixup_bytes<gemm_q_ampere::WeightType::Q6_K>(
                    args->n, args->k, args->m, dev.nsm, dev.device, &required);
                break;
            case INFERENCE_CUDA_TYPE_NVFP4:
                req_err = gemm_q_ampere::typed_required_fixup_bytes<gemm_q_ampere::WeightType::NVFP4>(
                    args->n, args->k, args->m, dev.nsm, dev.device, &required);
                break;
            case gguf::kQ2K:
            case gguf::kQ3K:
            case gguf::kIq2Xxs:
            case gguf::kIq2Xs:
            case gguf::kIq3Xxs:
            case gguf::kIq1S:
            case gguf::kIq3S:
            case gguf::kIq2S:
            case gguf::kIq4Xs:
            case gguf::kIq1M:
                required = gemm_q_ampere::cb_required_fixup_bytes(args->n, args->k, args->m, dev.nsm, false);
                break;
            case gguf::kQ4_0:
            case gguf::kIq4Nl:
            case gguf::kQ2_0:
            case gguf::kMxfp4:
                required = gemm_q_ampere::cb_required_fixup_bytes(args->n, args->k, args->m, dev.nsm, true);
                break;
            default:
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            failure.record(req_err, INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok() && args->fixup_bytes < required) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        if (failure.ok()) {
            const size_t qs_bytes = static_cast<size_t>(gemm_q_ampere::pad128(args->k)) *
                                    static_cast<size_t>(args->m);
            const int8_t *x_qs = reinterpret_cast<const int8_t *>(args->y);
            const float *x_ds = reinterpret_cast<const float *>(
                reinterpret_cast<const uint8_t *>(args->y) + qs_bytes);
            float *dst_base = reinterpret_cast<float *>(args->dst) + args->col_off;
            const cudaStream_t s = static_cast<cudaStream_t>(stream);
            cudaError_t err = cudaErrorInvalidValue;

            switch (args->type) {
            case INFERENCE_CUDA_TYPE_Q4_K:
                err = gemm_q_ampere::launch_q4k_dense<false>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q5_K:
                err = gemm_q_ampere::launch_q4k_dense<true>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q8_0:
                err = gemm_q_ampere::launch_typed_dense<gemm_q_ampere::WeightType::Q8_0>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    nullptr, args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q5_0:
                err = gemm_q_ampere::launch_typed_dense<gemm_q_ampere::WeightType::Q5_0>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    nullptr, args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q6_K:
                err = gemm_q_ampere::launch_typed_dense<gemm_q_ampere::WeightType::Q6_K>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    nullptr, args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_NVFP4:
                err = gemm_q_ampere::launch_typed_dense<gemm_q_ampere::WeightType::NVFP4>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->y_scale, args->n, args->k, args->m, args->ld, dev.nsm, dev.device, s);
                break;
            case gguf::kIq2Xxs:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq2Xxs>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq2Xs:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq2Xs>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq3Xxs:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq3Xxs>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq3S:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq3S>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq2S:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq2S>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq4Xs:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq4Xs>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq4Nl:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq4Nl>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kQ2_0:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Q2_0>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kQ4_0:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Q4_0>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kQ2K:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Q2K>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kQ3K:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Q3K>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kMxfp4:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Mxfp4>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq1S:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq1S>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            case gguf::kIq1M:
                err = gemm_q_ampere::launch_codebook_dense<gguf::Iq1M>(
                    args->w, x_qs, x_ds, dst_base, args->fixup, args->fixup_bytes,
                    args->table, args->table_bytes, args->n, args->k, args->m, args->ld,
                    dev.nsm, dev.device, s);
                break;
            default:
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_q_dense(const inference_cuda_gemm_q_dense_args *args,
                                           void *stream, int *out_stage) {
    return launch_dense_impl(args, stream, out_stage, 0);
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
extern "C" int inference_cuda_gemm_q_dense_full_k(const inference_cuda_gemm_q_dense_args *args,
                                                  void *stream, int *out_stage) {
    // The normal entry catches exceptions and selects all launches on this host thread.
    const bool previous = gemm_q_ampere::dense_full_k;
    gemm_q_ampere::dense_full_k = true;
    const int status = inference_cuda_gemm_q_dense(args, stream, out_stage);
    gemm_q_ampere::dense_full_k = previous;
    return status;
}

extern "C" int inference_cuda_gemm_q_dense_partitioned(
    const inference_cuda_gemm_q_dense_args *args, void *stream, int *out_stage,
    int partition_sms) {
    return launch_dense_impl(args, stream, out_stage, partition_sms);
}
#endif
