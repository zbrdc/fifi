/* Host-only selection of the f16 attention part arm for the current model and GPU. */
#ifndef INFERENCE_CUDA_ATTN_PREFILL_PLAN_H
#define INFERENCE_CUDA_ATTN_PREFILL_PLAN_H

#include <stddef.h>
#include "resident/env_switch.cuh"

namespace attn_prefill_plan {

enum class Arm { none, simt, dsplit };

/* Unset, zero and unrecognized values retain the legacy launch path. */
constexpr bool adaptive_enabled(const char *value) {
    return value && value[0] == '1' && value[1] == '\0';
}

/* optin_limit is the device's cudaDevAttrMaxSharedMemoryPerBlockOptin, already
 * the per-block opt-in limit. static_bytes is each kernel's actual reported
 * static shared allocation. Subtract before comparing to avoid overflow. */
constexpr bool fits(size_t optin_limit, size_t static_bytes, size_t dynamic_bytes) {
    return static_bytes <= optin_limit && dynamic_bytes <= optin_limit - static_bytes;
}

constexpr bool fits_threads(int device_max, int kernel_max, int requested) {
    return requested > 0 && device_max >= requested && kernel_max >= requested;
}

constexpr Arm select(int dsplit_ptx, size_t optin_limit, int device_threads,
                     size_t dsplit_static, size_t dsplit_dynamic, int dsplit_threads,
                     size_t simt_static, size_t simt_dynamic, int simt_threads) {
    return dsplit_ptx >= 80 && fits_threads(device_threads, dsplit_threads, 512) &&
                   fits(optin_limit, dsplit_static, dsplit_dynamic)
               ? Arm::dsplit
           : fits_threads(device_threads, simt_threads, 128) &&
                     fits(optin_limit, simt_static, simt_dynamic)
               ? Arm::simt : Arm::none;
}

/* The head_dim 512 part kernel runs only from sm_80 PTX (its body traps below that), on a
 * device that can launch 512 threads and opt in to its dynamic shared memory. */
constexpr bool d512_available(int ptx, size_t optin_limit, size_t static_bytes,
                              size_t dynamic_bytes, int device_threads, int kernel_threads) {
    return ptx >= 80 && fits_threads(device_threads, kernel_threads, 512) &&
           fits(optin_limit, static_bytes, dynamic_bytes);
}

/* Fixed Q and key tiles, with model head dimension deciding the byte count. */
constexpr size_t simt_bytes(int rows, int tile, int head_dim) {
    return size_t(rows + 2 * tile) * size_t(head_dim) * 2;
}
constexpr size_t dsplit_bytes(int tile, int head_dim, int threads) {
    return size_t(4 * tile) * size_t(head_dim) * 2 + size_t(threads / 32) * 2048;
}

/* Turing capability dispatch scope: FIFI_CUDA_ATTN_PREFILL_TURING=1 enables
 * the qualified (256, 8) single-stage pilot; FIFI_CUDA_ATTN_PREFILL_TURING_EXTENDED=1
 * additionally opts in the remaining compiled geometries ((128, 1/8), (256, 1/4))
 * pending independent hardware qualification. */
enum class TuringPilotScope { none, qualified_only, extended };

constexpr TuringPilotScope parse_turing_scope(const char *pilot,
                                              const char *extended) {
    if (!adaptive_enabled(pilot)) return TuringPilotScope::none;
    return adaptive_enabled(extended) ? TuringPilotScope::extended
                                      : TuringPilotScope::qualified_only;
}

constexpr bool turing_geometry_compiled(int head_dim, int group) {
    return (head_dim == 128 && (group == 1 || group == 8)) ||
           (head_dim == 256 && (group == 1 || group == 4 || group == 8));
}

constexpr bool turing_pilot_allows(TuringPilotScope scope, int head_dim,
                                   int group) {
    if (scope == TuringPilotScope::none) return false;
    if (head_dim == 256 && group == 8) return true;
    return scope == TuringPilotScope::extended &&
           turing_geometry_compiled(head_dim, group);
}

static_assert(parse_turing_scope(nullptr, "1") == TuringPilotScope::none &&
                  parse_turing_scope(nullptr, nullptr) == TuringPilotScope::none,
              "extended flag alone never activates Turing pilot");
static_assert(parse_turing_scope("1", nullptr) == TuringPilotScope::qualified_only &&
                  parse_turing_scope("1", "0") == TuringPilotScope::qualified_only,
              "pilot without extended=1 restricts Turing single-stage to (256, 8)");
static_assert(parse_turing_scope("1", "1") == TuringPilotScope::extended,
              "explicit extended=1 opts in all qualified compiled geometries");
static_assert(turing_pilot_allows(TuringPilotScope::qualified_only, 256, 8) &&
                  !turing_pilot_allows(TuringPilotScope::qualified_only, 128, 8) &&
                  !turing_pilot_allows(TuringPilotScope::qualified_only, 256, 4),
              "qualified_only restricts Turing single-stage to (256, 8)");
static_assert(turing_pilot_allows(TuringPilotScope::extended, 128, 1) &&
                  turing_pilot_allows(TuringPilotScope::extended, 128, 8) &&
                  turing_pilot_allows(TuringPilotScope::extended, 256, 1) &&
                  turing_pilot_allows(TuringPilotScope::extended, 256, 4) &&
                  !turing_pilot_allows(TuringPilotScope::extended, 64, 1),
              "extended permits all qualified compiled prefill geometries");

/* Compile these model/capacity boundaries with the actual CUDA translation
 * unit. They cover loaded PTX, the reported opt-in cap and static bytes. */
static_assert(simt_bytes(64, 32, 128) == 32768, "D128 SIMT layout");
static_assert(simt_bytes(64, 32, 256) == 65536, "D256 SIMT layout");
static_assert(!adaptive_enabled(nullptr), "unset keeps legacy");
static_assert(!adaptive_enabled(""), "empty keeps legacy");
static_assert(!adaptive_enabled("0"), "zero keeps legacy");
static_assert(!adaptive_enabled("true"), "unknown keeps legacy");
static_assert(!adaptive_enabled("10"), "non-exact one keeps legacy");
static_assert(adaptive_enabled("1"), "one enables adaptation");
static_assert(dsplit_bytes(32, 128, 512) == 65536, "D128 dsplit layout");
static_assert(dsplit_bytes(32, 256, 512) == 98304, "D256 dsplit layout");
static_assert(select(75, 65536, 1024, 0, 98304, 1024, 0, 65536, 1024) == Arm::simt, "Turing D256");
static_assert(select(80, 101376, 1024, 0, 98304, 1024, 0, 65536, 1024) == Arm::dsplit, "fast D256");
static_assert(select(80, 65536, 1024, 0, 98304, 1024, 0, 65536, 1024) == Arm::simt, "smaller cap");
static_assert(select(80, 65536, 1024, 0, 65536, 1024, 0, 32768, 1024) == Arm::dsplit, "D128 fast");
static_assert(select(75, 32768, 1024, 0, 65536, 1024, 0, 32768, 1024) == Arm::simt, "D128 SIMT");
static_assert(select(80, 98304, 1024, 1, 98304, 1024, 0, 65536, 1024) == Arm::simt, "static bytes");
static_assert(select(75, 65536, 1024, 0, 98304, 1024, 1, 65536, 1024) == Arm::none, "no fit");
static_assert(select(75, 65535, 1024, 0, 98304, 1024, 0, 65536, 1024) == Arm::none, "below cap");
static_assert(select(80, 101376, 1024, 0, 98304, 511, 0, 65536, 1024) == Arm::simt, "fast threads");
static_assert(select(80, 101376, 127, 0, 98304, 1024, 0, 65536, 1024) == Arm::none, "device threads");
static_assert(select(75, 65536, 1024, 0, 98304, 1024, 0, 65536, 127) == Arm::none, "SIMT threads");

static_assert(d512_available(86, 101376, 0, 81920, 1024, 512), "d512 on the 3090");
static_assert(d512_available(80, 166912, 0, 81920, 1024, 512), "d512 on sm_80");
static_assert(!d512_available(72, 101376, 0, 81920, 1024, 512), "d512 on sm_72 (Xavier)");
static_assert(!d512_available(86, 65536, 0, 81920, 1024, 512), "d512 below an 80 KB opt-in");
static_assert(!d512_available(86, 101376, 24576, 81920, 1024, 512), "d512 static bytes");
static_assert(!d512_available(86, 101376, 0, 81920, 256, 512), "d512 device threads");
static_assert(!d512_available(86, 101376, 0, 81920, 1024, 384), "d512 kernel threads");
static_assert(d512_available(86, 101376, 0, 98304, 1024, 512), "q8 d256 on the 3090");
static_assert(!d512_available(75, 65536, 0, 98304, 1024, 512), "q8 d256 on sm_75 falls back");
static_assert(!d512_available(86, 98303, 0, 98304, 1024, 512), "q8 d256 below 96 KB opt-in");

/* FA2 warp-row-partitioned part kernel check: requires sm_80+ PTX, zero local spills, thread
 * fit for the requested block size (256 or 512), and opt-in dynamic shared memory fit. */
constexpr bool fa2_available(int ptx, size_t optin_limit, size_t static_bytes,
                             size_t dynamic_bytes, size_t local_bytes, int device_threads,
                             int kernel_threads, int requested_threads = 256) {
    return ptx >= 80 && local_bytes == 0 &&
           fits_threads(device_threads, kernel_threads, requested_threads) &&
           fits(optin_limit, static_bytes, dynamic_bytes);
}
constexpr bool q8_fa2_available(int ptx, size_t optin_limit, size_t static_bytes,
                                size_t dynamic_bytes, size_t local_bytes, int device_threads,
                                int kernel_threads) {
    return fa2_available(ptx, optin_limit, static_bytes, dynamic_bytes, local_bytes, device_threads,
                         kernel_threads, 256);
}

/* Policy for the Q8 D256 GQA=8 FA2 part kernel:
 *   cc_major < 8 -> always false (explicit opt-in never bypasses sm_80+ requirement)
 *   "0"/"false"/"off" -> explicit rollback to dsplit on every card
 *   "1"/"true"/"on" -> explicit opt-in on any sm_80+ card whose runtime attributes pass
 *                      q8_fa2_available
 *   unset -> enabled automatically on qualified sm_86 hardware; other compute
 *            capabilities keep dsplit until qualified on hardware.
 *   any other set value (empty/unknown) -> fails closed (false). */
constexpr bool q8_fa2_selected(const char *value, int cc_major, int cc_minor) {
    return fifi_cuda_env::tri_state_sm86_default_selected(value, cc_major, cc_minor);
}

static_assert(q8_fa2_available(86, 101376, 0, 98304, 0, 1024, 256), "q8 fa2 on the 3090");
static_assert(!q8_fa2_available(86, 101376, 0, 98304, 96, 1024, 256), "q8 fa2 refuses local frame");
static_assert(!q8_fa2_available(75, 65536, 0, 98304, 0, 1024, 256), "q8 fa2 below sm_80 falls back");
static_assert(!q8_fa2_available(86, 98303, 0, 98304, 0, 1024, 256), "q8 fa2 below 96 KB opt-in");
static_assert(q8_fa2_selected(nullptr, 8, 6), "q8 fa2 default on qualified sm_86");
static_assert(!q8_fa2_selected("", 8, 6), "q8 fa2 empty fails closed");
static_assert(!q8_fa2_selected("bogus", 8, 6), "q8 fa2 bogus fails closed");
static_assert(!q8_fa2_selected("0", 8, 6), "q8 fa2 explicit rollback on sm_86");
static_assert(!q8_fa2_selected("false", 8, 6), "q8 fa2 word rollback on sm_86");
static_assert(q8_fa2_selected("1", 8, 6), "q8 fa2 explicit opt-in on sm_86");
static_assert(!q8_fa2_selected(nullptr, 8, 9), "q8 fa2 stays opt-in on unqualified sm_89");
static_assert(q8_fa2_selected("1", 8, 9), "q8 fa2 explicit opt-in on sm_89");
static_assert(!q8_fa2_selected("0", 8, 9), "q8 fa2 rollback on sm_89");
static_assert(!q8_fa2_selected(nullptr, 8, 0), "q8 fa2 stays opt-in on unqualified sm_80");
static_assert(!q8_fa2_selected(nullptr, 7, 5), "q8 fa2 stays off by default on sm_75");
static_assert(!q8_fa2_selected("1", 7, 5), "q8 fa2 explicit =1 never bypasses sm_80+ requirement");

}  // namespace attn_prefill_plan
#endif
