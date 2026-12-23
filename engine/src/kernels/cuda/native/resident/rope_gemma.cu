/* Entry of rope_gemma on an explicit stream. Glue only, like the projector adapter. */
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "abi.h"
#include "device.h"
#include "resident/rope_gemma.h"

namespace {

// Precomputed inverse frequencies passed BY VALUE as a kernel parameter (never __constant__,
// which aliases across cubins in this multi-cubin .so — see iq4_nl_values.cuh and
// constant_bank_guard.rs). Local mode uses 128 values (head_dim=256, base 1e4); global mode uses
// 64 values (head_dim=512, base 1e6) with slots 64..127 zeroed deterministically.
struct RopeGemmaInvFreq {
    float v[128];
};

static inline RopeGemmaInvFreq make_rope_gemma_inv_freq(int global_mode) {
    // Precomputed pow(1.0e4, -2.0 * pair / 256.0) rounded to f32 for local layers (head_dim=256).
    static const float kLocal[128] = {
        0x1.000000p+0f,  0x1.dc73f0p-1f,  0x1.bb5faep-1f,  0x1.9c9758p-1f,
        0x1.7ff222p-1f,  0x1.654a0cp-1f,  0x1.4c7bc0p-1f,  0x1.356656p-1f,
        0x1.1feb34p-1f,  0x1.0beddcp-1f,  0x1.f2a79ep-2f,  0x1.d008c0p-2f,
        0x1.afd136p-2f,  0x1.91d648p-2f,  0x1.75f034p-2f,  0x1.5bf9fep-2f,
        0x1.43d136p-2f,  0x1.2d55d4p-2f,  0x1.186a08p-2f,  0x1.04f212p-2f,
        0x1.e5a848p-3f,  0x1.c3f06cp-3f,  0x1.a48fdap-3f,  0x1.875cf8p-3f,
        0x1.6c310ep-3f,  0x1.52e814p-3f,  0x1.3b6080p-3f,  0x1.257b22p-3f,
        0x1.111aeep-3f,  0x1.fc49c2p-4f,  0x1.d8ffaap-4f,  0x1.b828ccp-4f,
        0x1.99999ap-4f,  0x1.7d298ep-4f,  0x1.62b2f0p-4f,  0x1.4a12aep-4f,
        0x1.33281cp-4f,  0x1.1dd4d8p-4f,  0x1.09fc9ap-4f,  0x1.ef0a24p-5f,
        0x1.ccab86p-5f,  0x1.acafc8p-5f,  0x1.8eec7ep-5f,  0x1.733a32p-5f,
        0x1.59742ap-5f,  0x1.41783ap-5f,  0x1.2b2690p-5f,  0x1.166198p-5f,
        0x1.030dc4p-5f,  0x1.e222ecp-6f,  0x1.c0a9a4p-6f,  0x1.a18350p-6f,
        0x1.8486a0p-6f,  0x1.698d22p-6f,  0x1.507316p-6f,  0x1.39172ep-6f,
        0x1.235a72p-6f,  0x1.0f2010p-6f,  0x1.f89a66p-7f,  0x1.d591cep-7f,
        0x1.b4f7e2p-7f,  0x1.96a168p-7f,  0x1.7a6622p-7f,  0x1.6020a4p-7f,
        0x1.47ae14p-7f,  0x1.30ee0ap-7f,  0x1.1bc25ap-7f,  0x1.080ef2p-7f,
        0x1.eb7360p-8f,  0x1.c9548cp-8f,  0x1.a99428p-8f,  0x1.8c081cp-8f,
        0x1.708938p-8f,  0x1.56f306p-8f,  0x1.3f2398p-8f,  0x1.28fb5cp-8f,
        0x1.145ceep-8f,  0x1.012cfap-8f,  0x1.dea41ap-9f,  0x1.bd68f4p-9f,
        0x1.9e7c6ep-9f,  0x1.81b58ap-9f,  0x1.66ee1ep-9f,  0x1.4e02a6p-9f,
        0x1.36d21ap-9f,  0x1.213db6p-9f,  0x1.0d28dep-9f,  0x1.f4f1e2p-10f,
        0x1.d22a50p-10f, 0x1.b1cce6p-10f, 0x1.93aeb8p-10f, 0x1.77a7d8p-10f,
        0x1.5d931cp-10f, 0x1.454decp-10f, 0x1.2eb81cp-10f, 0x1.19b3b6p-10f,
        0x1.0624dep-10f, 0x1.e7e344p-11f, 0x1.c603c4p-11f, 0x1.a67e4ep-11f,
        0x1.892918p-11f, 0x1.6ddd3cp-11f, 0x1.547686p-11f, 0x1.3cd34ap-11f,
        0x1.26d42cp-11f, 0x1.125c04p-11f, 0x1.fe9f5ap-12f, 0x1.db2bc6p-12f,
        0x1.ba2e4cp-12f, 0x1.9b7b2ap-12f, 0x1.7ee9aep-12f, 0x1.6453f6p-12f,
        0x1.4b96bep-12f, 0x1.34913cp-12f, 0x1.1f24e4p-12f, 0x1.0b3552p-12f,
        0x1.f15028p-13f, 0x1.cec922p-13f, 0x1.aea7cap-13f, 0x1.90c182p-13f,
        0x1.74eea6p-13f, 0x1.5b0a52p-13f, 0x1.42f22ep-13f, 0x1.2c8646p-13f,
        0x1.17a8e4p-13f, 0x1.043e56p-13f, 0x1.e459c6p-14f, 0x1.c2b924p-14f,
    };
    // Precomputed pow(1.0e6, -2.0 * pair / 512.0) rounded to f32 for global layers (head_dim=512).
    static const float kGlobal[64] = {
        0x1.000000p+0f, 0x1.e519f0p-1f, 0x1.cb9da6p-1f, 0x1.b3781ep-1f,
        0x1.9c9758p-1f, 0x1.86ea44p-1f, 0x1.7260b8p-1f, 0x1.5eeb62p-1f,
        0x1.4c7bc0p-1f, 0x1.3b0412p-1f, 0x1.2a7750p-1f, 0x1.1ac924p-1f,
        0x1.0beddcp-1f, 0x1.fbb4c8p-2f, 0x1.e10878p-2f, 0x1.c7c2e6p-2f,
        0x1.afd136p-2f, 0x1.99218ep-2f, 0x1.83a302p-2f, 0x1.6f458ep-2f,
        0x1.5bf9fep-2f, 0x1.49b1f0p-2f, 0x1.385fc2p-2f, 0x1.27f688p-2f,
        0x1.186a08p-2f, 0x1.09aea4p-2f, 0x1.f772cap-3f, 0x1.dcffbep-3f,
        0x1.c3f06cp-3f, 0x1.ac3224p-3f, 0x1.95b330p-3f, 0x1.8062cap-3f,
        0x1.6c310ep-3f, 0x1.590eecp-3f, 0x1.46ee1ep-3f, 0x1.35c11ep-3f,
        0x1.257b22p-3f, 0x1.161002p-3f, 0x1.077440p-3f, 0x1.f339eep-4f,
        0x1.d8ffaap-4f, 0x1.c02626p-4f, 0x1.a89ad8p-4f, 0x1.924c30p-4f,
        0x1.7d298ep-4f, 0x1.69232cp-4f, 0x1.562a1cp-4f, 0x1.44303ap-4f,
        0x1.33281cp-4f, 0x1.23050ep-4f, 0x1.13bb08p-4f, 0x1.053ea4p-4f,
        0x1.ef0a24p-5f, 0x1.d50830p-5f, 0x1.bc6404p-5f, 0x1.a50b42p-5f,
        0x1.8eec7ep-5f, 0x1.79f73cp-5f, 0x1.661bd8p-5f, 0x1.534b84p-5f,
        0x1.41783ap-5f, 0x1.3094acp-5f, 0x1.209442p-5f, 0x1.116b10p-5f,
    };
    RopeGemmaInvFreq t;
    if (!global_mode) {
        memcpy(t.v, kLocal, sizeof kLocal);
    } else {
        memcpy(t.v, kGlobal, sizeof kGlobal);
        memset(t.v + 64, 0, sizeof(float) * 64);
    }
    return t;
}

bool aligned(const void *p, size_t a) { return (uintptr_t)p % a == 0; }
bool apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? ab <= y - x : bb <= x - y;
}

__global__ void rope_gemma_kernel(
    float *q, float *k, const int *pos, const float *factors,
    int rows_q, int rows_k, int n_q_head, int n_kv_head, int head_dim,
    int global_mode, RopeGemmaInvFreq inv_freq) {
    const int pair = threadIdx.x;      /* 0..head_dim/2-1 */
    const int qh = blockIdx.x;         /* 0..n_q_head-1 */
    const int row = blockIdx.y;        /* 0..max(rows_q,rows_k)-1 */
    const float posf = (float)pos[0] + (float)row;
    float freq = 0.0f;
    if (!global_mode || pair < 64) {
        freq = inv_freq.v[pair];
    }
    if (factors != NULL && freq != 0.0f) {
        const float factor = factors[pair];
        freq = (factor >= 1.0e29f) ? 0.0f : freq / factor;
    }
    const float angle = posf * freq;
    float s, c;
    sincosf(angle, &s, &c);
    const int half = head_dim / 2;
    if (row < rows_q) {
        float *qr = q + ((size_t)row * n_q_head + qh) * head_dim;
        const float a = qr[pair];
        const float b = qr[pair + half];
        qr[pair] = a * c - b * s;
        qr[pair + half] = a * s + b * c;
    }
    if (row < rows_k && qh < n_kv_head) {
        float *kr = k + ((size_t)row * n_kv_head + qh) * head_dim;
        const float a = kr[pair];
        const float b = kr[pair + half];
        kr[pair] = a * c - b * s;
        kr[pair + half] = a * s + b * c;
    }
}

}  // namespace

extern "C" int inference_cuda_rope_gemma_launch(const inference_cuda_rope_gemma_args *args,
                                                void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->q == NULL || args->k == NULL || args->pos == NULL)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->rows_q < 1 || args->rows_q > 64 || args->rows_k < 1 || args->rows_k > 64)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!(args->n_q_head == 16 && (args->n_kv_head == 1 || args->n_kv_head == 8))
            && !(args->n_q_head == 8 && args->n_kv_head == 2)
            && !(args->n_q_head == 32 && (args->n_kv_head == 16 || args->n_kv_head == 4)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->head_dim != 256 && args->head_dim != 512)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->global_mode != 0 && args->global_mode != 1)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if ((args->global_mode && args->head_dim != 512) ||
            (!args->global_mode && args->head_dim != 256))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!aligned(args->q, 4) || !aligned(args->k, 4) || !aligned(args->pos, 4) ||
            (args->factors != NULL && !aligned(args->factors, 4)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t q_bytes =
            (size_t)args->rows_q * args->n_q_head * args->head_dim * sizeof(float);
        const size_t k_bytes =
            (size_t)args->rows_k * args->n_kv_head * args->head_dim * sizeof(float);
        const size_t f_bytes = (size_t)(args->head_dim / 2) * sizeof(float);
        if (!apart(args->q, q_bytes, args->k, k_bytes) ||
            !apart(args->q, q_bytes, args->pos, 4) ||
            !apart(args->k, k_bytes, args->pos, 4) ||
            (args->factors != NULL &&
             (!apart(args->q, q_bytes, args->factors, f_bytes) ||
              !apart(args->k, k_bytes, args->factors, f_bytes))))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const dim3 grid((unsigned)args->n_q_head,
                        (unsigned)(args->rows_q > args->rows_k ? args->rows_q : args->rows_k));
        const RopeGemmaInvFreq inv_freq = make_rope_gemma_inv_freq(args->global_mode);
        Failure failure;
        rope_gemma_kernel<<<grid, args->head_dim / 2, 0, (cudaStream_t)stream>>>(
            (float *)args->q, (float *)args->k, (const int *)args->pos,
            (const float *)args->factors, args->rows_q, args->rows_k, args->n_q_head,
            args->n_kv_head, args->head_dim, args->global_mode, inv_freq);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
