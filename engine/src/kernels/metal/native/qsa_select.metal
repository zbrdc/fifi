// Block selection for QSA sparse attention on Metal.
//
// Mirrors `kernels/cuda/native/resident/qsa_select.{h,cu}`. One threadgroup of 256 threads selects
// for one token using an 8-bit MSB-first radix select followed by ordered compaction so ties go
// to the lower block index and output indices appear in ascending order.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256u;
constant constexpr uint kWarps = kThreads / 32u;
constant constexpr uint kDigitBits = 8u;
constant constexpr uint kDigits = 1u << kDigitBits;
constant constexpr int kStatusBits = 4;
constant constexpr uint kFlagHasPos = 1u;
constant constexpr uint kFlagHasStatus = 2u;

struct QsaSelectParams {
  uint ratio;
  uint cap_blocks;
  uint budget_blocks;
  int pos0;
  uint m;
  uint flags;
  uint pad0;
  uint pad1;
};

template <bool Signed>
static inline uint key_of(float score) {
  const uint bits = as_type<uint>(score);
  if (Signed) {
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
  }
  return (bits >> 31u) != 0u || bits > 0x7f800000u ? 0u : bits;
}

static inline uint exclusive_count(bool flag,
                                   uint tid,
                                   threadgroup uint *warp_count,
                                   thread uint &total) {
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint x = flag ? 1u : 0u;
  const uint in_warp = simd_prefix_exclusive_sum(x);
  const uint w_total = simd_sum(x);
  if (lane == 0u) {
    warp_count[warp] = w_total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0u;
  uint all = 0u;
  for (uint w = 0u; w < kWarps; ++w) {
    before += (w < warp) ? warp_count[w] : 0u;
    all += warp_count[w];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = all;
  return before + in_warp;
}

template <bool Signed>
static inline void qsa_select_impl(device const float *scores_all,
                                   device int *blocks_all,
                                   device const int *pos_buf,
                                   device atomic_int *status,
                                   constant QsaSelectParams &p,
                                   threadgroup atomic_uint *hist,
                                   threadgroup uint *warp_count,
                                   threadgroup uint &s_prefix,
                                   threadgroup uint &s_need,
                                   uint tok,
                                   uint tid) {
  if (tok >= p.m) {
    return;
  }
  const int first = ((p.flags & kFlagHasPos) != 0u) ? pos_buf[0] : p.pos0;
  const ulong cap_pos = ulong(p.cap_blocks) * ulong(p.ratio);
  if (first < 0 || ulong(first) + ulong(p.m) > cap_pos) {
    if (((p.flags & kFlagHasStatus) != 0u) && tok == 0u && tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusBits, memory_order_relaxed);
    }
    return;
  }
  device const float *scores = scores_all + size_t(tok) * size_t(p.cap_blocks);
  device int *out = blocks_all + size_t(tok) * size_t(p.budget_blocks);
  const uint blocks = uint((ulong(first) + ulong(tok) + 1ul) / ulong(p.ratio));
  const uint take = blocks < p.budget_blocks ? blocks : p.budget_blocks;
  if (take == 0u) {
    return;
  }

  uint prefix = 0u;
  uint mask = 0u;
  uint need = take;
  for (int shift = 32 - int(kDigitBits); shift >= 0; shift -= int(kDigitBits)) {
    const uint sh = uint(shift);
    for (uint d = tid; d < kDigits; d += kThreads) {
      atomic_store_explicit(&hist[d], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < blocks; i += kThreads) {
      const uint k = key_of<Signed>(scores[i]);
      if ((k & mask) == prefix) {
        atomic_fetch_add_explicit(&hist[(k >> sh) & (kDigits - 1u)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint above = 0u;
      for (int d = int(kDigits) - 1; d >= 0; --d) {
        const uint here = atomic_load_explicit(&hist[uint(d)], memory_order_relaxed);
        if (above + here >= need) {
          s_prefix = prefix | (uint(d) << sh);
          s_need = need - above;
          break;
        }
        above += here;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = s_prefix;
    need = s_need;
    mask |= (kDigits - 1u) << sh;
  }

  uint written = 0u;
  uint equal_seen = 0u;
  for (uint chunk = 0u; chunk < blocks; chunk += kThreads) {
    const uint i = chunk + tid;
    const uint k = i < blocks ? key_of<Signed>(scores[i]) : 0u;
    const bool above = i < blocks && k > prefix;
    const bool equal = i < blocks && k == prefix;
    uint equal_total = 0u;
    uint chosen_total = 0u;
    const uint equal_before = exclusive_count(equal, tid, warp_count, equal_total);
    const bool chosen = above || (equal && equal_seen + equal_before < need);
    const uint chosen_before = exclusive_count(chosen, tid, warp_count, chosen_total);
    if (chosen) {
      out[written + chosen_before] = int(i);
    }
    written += chosen_total;
    equal_seen += equal_total;
  }
}

kernel void qsa_select(device const float *scores [[buffer(0)]],
                       device int *blocks [[buffer(1)]],
                       device const int *pos_buf [[buffer(2)]],
                       device atomic_int *status [[buffer(3)]],
                       constant QsaSelectParams &p [[buffer(4)]],
                       uint3 tg_id [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[kDigits];
  threadgroup uint warp_count[kWarps];
  threadgroup uint s_prefix;
  threadgroup uint s_need;
  qsa_select_impl<false>(
      scores, blocks, pos_buf, status, p, hist, warp_count, s_prefix, s_need, tg_id.y, tid);
}

kernel void qsa_select_signed(device const float *scores [[buffer(0)]],
                              device int *blocks [[buffer(1)]],
                              device const int *pos_buf [[buffer(2)]],
                              device atomic_int *status [[buffer(3)]],
                              constant QsaSelectParams &p [[buffer(4)]],
                              uint3 tg_id [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[kDigits];
  threadgroup uint warp_count[kWarps];
  threadgroup uint s_prefix;
  threadgroup uint s_need;
  qsa_select_impl<true>(
      scores, blocks, pos_buf, status, p, hist, warp_count, s_prefix, s_need, tg_id.y, tid);
}
