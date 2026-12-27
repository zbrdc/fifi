// Causal GQA attention over fp16 KV caches on Metal (single-token decode and causal chunk
// prefill). Supports head_dim in {64, 128, 256}, any GQA ratio n_head % n_kv_head == 0, optional
// per-channel sigmoid output gate (from proj), optional per-head zero-value sink logits, optional
// sliding window + ring cache addressing:
//   - `attn_decode`: single-pass GQA-grouped attention for small `m < 16` or unsplit paths.
//   - `attn_decode_split_mma_d{64,128,256}` + `attn_decode_reduce`: GQA-grouped FlashDecoding
//     using hardware `simdgroup_matrix` MMA (`BK = 16`, 1 simdgroup = 32 threads per `(kh, gtile, s)`).
//   - `attn_prefill_q{16,32}_d{64,128,256}`: FlashAttention-2 tiled causal prefill using
//     `simdgroup_matrix` MMA (`BQ in {16, 32}`, `BK = 32`) with online FP32 softmax and zero extra
//     global scratch memory.
//
// An invalid device kv_len writes quiet NaN 0x7fc00000 to out without reading KV cache.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

struct AttnDecodeParams {
  uint m;
  uint n_head;
  uint n_kv_head;
  uint head_dim;
  uint ld;
  uint cache_rows;
  uint window;
  uint ring;
  uint flags; // bit 0: has_gate, bit 1: has_sinks, bit 2: imm_kv_len
  float scale;
  int imm_kv_len;
  uint n_splits;
};

constant constexpr uint kFlagGate = 1u << 0u;
constant constexpr uint kFlagSinks = 1u << 1u;
constant constexpr uint kFlagImmKvLen = 1u << 2u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;
constant constexpr uint kMaxKvLen = 0x40000000u;
constant constexpr uint kKeyTile = 16u;
constant constexpr uint kMaxGqaGroup = 8u;
constant constexpr uint kMaxSplits = 128u;
constant constexpr uint kInt8Group = 32u;

static inline bool is_bad_kv_len(constant AttnDecodeParams &p, int kv_len_val) {
  return (kv_len_val < 1) || (uint(kv_len_val) >= kMaxKvLen)
         || (p.ring == 0u && uint(kv_len_val) + p.m - 1u > p.cache_rows);
}

static inline size_t kv_head_bytes_q8(uint head_dim) {
  return size_t(head_dim) + size_t(head_dim >> 4u);
}

template <bool Q8, typename CacheT>
static inline float load_kv_scalar(device const CacheT *cache, constant AttnDecodeParams &p,
                                   uint cell, uint kh, uint tid) {
  if constexpr (Q8) {
    const size_t base_off =
        (size_t(cell) * size_t(p.n_kv_head) + size_t(kh)) * kv_head_bytes_q8(p.head_dim);
    device const int8_t *base = reinterpret_cast<device const int8_t *>(cache) + base_off;
    const half scale = reinterpret_cast<device const half *>(base + p.head_dim)[tid >> 5u];
    return float(base[tid]) * float(scale);
  } else {
    const size_t off =
        (size_t(cell) * size_t(p.n_kv_head) + size_t(kh)) * size_t(p.head_dim) + size_t(tid);
    return float(cache[off]);
  }
}

template <bool Q8, typename CacheT>
static inline half4 load_kv_half4(device const CacheT *cache, uint n_kv_head, uint hd, uint cell,
                                  uint kh, uint d) {
  if constexpr (Q8) {
    const size_t base_off = (size_t(cell) * size_t(n_kv_head) + size_t(kh)) * kv_head_bytes_q8(hd);
    device const int8_t *base = reinterpret_cast<device const int8_t *>(cache) + base_off;
    const char4 q4 = *(device const char4 *)(base + d);
    const float sc = float(reinterpret_cast<device const half *>(base + hd)[d >> 5u]);
    return half4(float4(q4) * sc);
  } else {
    const size_t off = (size_t(cell) * size_t(n_kv_head) + size_t(kh)) * size_t(hd) + size_t(d);
    return *(device const half4 *)(cache + off);
  }
}

// ============================================================================
// Single-pass GQA-grouped scalar/SIMD attention (`m < 16` or unsplit fallback)
// ============================================================================

template <bool Q8, typename CacheT>
static inline void attend_tile_gqa(device const CacheT *k_cache, device const CacheT *v_cache,
                                   constant AttnDecodeParams &p, uint kh, uint tid, uint pos,
                                   uint tile_len, uint g_count,
                                   thread const float qd[kMaxGqaGroup],
                                   threadgroup float partials[kMaxGqaGroup][kKeyTile][8],
                                   threadgroup float weights[kMaxGqaGroup][kKeyTile],
                                   threadgroup float alphas[kMaxGqaGroup],
                                   threadgroup float m_max_tg[kMaxGqaGroup],
                                   threadgroup float l_sum_tg[kMaxGqaGroup],
                                   thread float acc[kMaxGqaGroup]) {
  const uint simd_lane = tid & 31u;
  const uint simd_id = tid >> 5u;
  const uint n_simds = p.head_dim >> 5u;

  for (uint j = 0u; j < tile_len; ++j) {
    const uint p_idx = pos + j;
    const uint cell = (p.ring != 0u) ? (p_idx % p.ring) : p_idx;
    const float kv = load_kv_scalar<Q8>(k_cache, p, cell, kh, tid);
    for (uint g = 0u; g < g_count; ++g) {
      const float partial = simd_sum(qd[g] * kv);
      if (simd_lane == 0u) {
        partials[g][j][simd_id] = partial;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < g_count) {
    const uint g = tid;
    float sc[kKeyTile];
    float bmax = -INFINITY;
    for (uint j = 0u; j < tile_len; ++j) {
      float total = 0.0f;
      for (uint i = 0u; i < n_simds; ++i) {
        total += partials[g][j][i];
      }
      sc[j] = total;
      bmax = max(bmax, total);
    }
    const float old_m = m_max_tg[g];
    const float new_m = max(old_m, bmax);
    const float alpha = (old_m == -INFINITY) ? 0.0f : precise::exp(old_m - new_m);
    float tile_l = l_sum_tg[g] * alpha;
    for (uint j = 0u; j < tile_len; ++j) {
      const float w = precise::exp(sc[j] - new_m);
      weights[g][j] = w;
      tile_l += w;
    }
    alphas[g] = alpha;
    m_max_tg[g] = new_m;
    l_sum_tg[g] = tile_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = 0u; g < g_count; ++g) {
    acc[g] *= alphas[g];
  }
  for (uint j = 0u; j < tile_len; ++j) {
    const uint p_idx = pos + j;
    const uint cell = (p.ring != 0u) ? (p_idx % p.ring) : p_idx;
    const float vv = load_kv_scalar<Q8>(v_cache, p, cell, kh, tid);
    for (uint g = 0u; g < g_count; ++g) {
      acc[g] = fma(weights[g][j], vv, acc[g]);
    }
  }
}

template <bool Q8, typename CacheT>
static inline void attend_span_gqa(device const CacheT *k_cache, device const CacheT *v_cache,
                                   constant AttnDecodeParams &p, uint kh, uint tid, uint s_start,
                                   uint s_end, uint g_count,
                                   thread const float qd[kMaxGqaGroup],
                                   threadgroup float partials[kMaxGqaGroup][kKeyTile][8],
                                   threadgroup float weights[kMaxGqaGroup][kKeyTile],
                                   threadgroup float alphas[kMaxGqaGroup],
                                   threadgroup float m_max_tg[kMaxGqaGroup],
                                   threadgroup float l_sum_tg[kMaxGqaGroup],
                                   thread float acc[kMaxGqaGroup]) {
  uint pos = s_start;
  for (; pos + kKeyTile <= s_end; pos += kKeyTile) {
    attend_tile_gqa<Q8>(k_cache, v_cache, p, kh, tid, pos, kKeyTile, g_count, qd, partials, weights,
                        alphas, m_max_tg, l_sum_tg, acc);
  }
  const uint rem = s_end - pos;
  if (rem > 0u) {
    attend_tile_gqa<Q8>(k_cache, v_cache, p, kh, tid, pos, rem, g_count, qd, partials, weights,
                        alphas, m_max_tg, l_sum_tg, acc);
  }
}

template <bool Q8, typename CacheT>
static inline void attn_decode_impl(device const float *q, device const float *proj,
                                    device const CacheT *k_cache, device const CacheT *v_cache,
                                    device const int *kv_len, device const float *sinks,
                                    device float *out, constant AttnDecodeParams &p,
                                    threadgroup float partials[kMaxGqaGroup][kKeyTile][8],
                                    threadgroup float weights[kMaxGqaGroup][kKeyTile],
                                    threadgroup float alphas[kMaxGqaGroup],
                                    threadgroup float m_max_tg[kMaxGqaGroup],
                                    threadgroup float l_sum_tg[kMaxGqaGroup],
                                    uint tid, uint2 gid) {
  const uint group = p.n_head / p.n_kv_head;
  const uint gqa_tiles = (group + kMaxGqaGroup - 1u) / kMaxGqaGroup;
  const uint kh = gid.x / gqa_tiles;
  const uint gtile = gid.x % gqa_tiles;
  const uint t = gid.y;
  if (tid >= p.head_dim || kh >= p.n_kv_head || t >= p.m) return;

  const uint g_start = gtile * kMaxGqaGroup;
  const uint g_count = min(kMaxGqaGroup, group - g_start);
  const uint h0 = kh * group + g_start;

  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    for (uint g = 0u; g < g_count; ++g) {
      const uint h = h0 + g;
      const size_t out_off =
          (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
      out[out_off] = as_type<float>(kQuietNaNBits);
    }
    return;
  }

  const uint end = uint(kv_len_val) + t;
  const uint start = (p.window != 0u && end > p.window) ? (end - p.window) : 0u;

  float qd[kMaxGqaGroup];
  float acc[kMaxGqaGroup];
  for (uint g = 0u; g < g_count; ++g) {
    const uint h = h0 + g;
    const size_t q_off =
        (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
    qd[g] = q[q_off] * p.scale;
    acc[g] = 0.0f;
  }

  if (tid < g_count) {
    const uint h = h0 + tid;
    const bool has_sinks = (p.flags & kFlagSinks) != 0u;
    m_max_tg[tid] = has_sinks ? sinks[h] : -INFINITY;
    l_sum_tg[tid] = has_sinks ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  attend_span_gqa<Q8>(k_cache, v_cache, p, kh, tid, start, end, g_count, qd, partials, weights,
                      alphas, m_max_tg, l_sum_tg, acc);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < g_count) {
    alphas[tid] = precise::divide(1.0f, l_sum_tg[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_gate = (p.flags & kFlagGate) != 0u;
  for (uint g = 0u; g < g_count; ++g) {
    const uint h = h0 + g;
    const size_t out_off =
        (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
    float res = acc[g] * alphas[g];
    if (has_gate) {
      const size_t gate_off = size_t(t) * size_t(p.ld) + size_t(h) * 2u * size_t(p.head_dim)
                              + size_t(p.head_dim) + size_t(tid);
      const float gate_val = proj[gate_off];
      res *= precise::divide(1.0f, 1.0f + precise::exp(-gate_val));
    }
    out[out_off] = res;
  }
}

kernel void attn_decode(device const float *q [[buffer(0)]],
                        device const float *proj [[buffer(1)]],
                        device const half *k_cache [[buffer(2)]],
                        device const half *v_cache [[buffer(3)]],
                        device const int *kv_len [[buffer(4)]],
                        device const float *sinks [[buffer(5)]],
                        device float *out [[buffer(6)]],
                        constant AttnDecodeParams &p [[buffer(7)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float partials[kMaxGqaGroup][kKeyTile][8];
  threadgroup float weights[kMaxGqaGroup][kKeyTile];
  threadgroup float alphas[kMaxGqaGroup];
  threadgroup float m_max_tg[kMaxGqaGroup];
  threadgroup float l_sum_tg[kMaxGqaGroup];
  attn_decode_impl<false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, partials, weights,
                          alphas, m_max_tg, l_sum_tg, tid, gid);
}

kernel void attn_decode_q8(device const float *q [[buffer(0)]],
                           device const float *proj [[buffer(1)]],
                           device const int8_t *k_cache [[buffer(2)]],
                           device const int8_t *v_cache [[buffer(3)]],
                           device const int *kv_len [[buffer(4)]],
                           device const float *sinks [[buffer(5)]],
                           device float *out [[buffer(6)]],
                           constant AttnDecodeParams &p [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float partials[kMaxGqaGroup][kKeyTile][8];
  threadgroup float weights[kMaxGqaGroup][kKeyTile];
  threadgroup float alphas[kMaxGqaGroup];
  threadgroup float m_max_tg[kMaxGqaGroup];
  threadgroup float l_sum_tg[kMaxGqaGroup];
  attn_decode_impl<true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, partials, weights,
                         alphas, m_max_tg, l_sum_tg, tid, gid);
}

// ============================================================================
// Zero-TG-memory, zero-barrier GQA FlashDecoding (`1` simdgroup per Q head,
// all `g_count <= 8` Q heads of a KV head co-scheduled in one threadgroup to
// share K/V loads in L1 cache at 100% GPU occupancy and full FP32 precision)
// ============================================================================

template <uint HD, bool Q8, typename CacheT>
static inline float dot_key_simd(device const CacheT *k_cache, size_t off, uint lane, float4 q0,
                                 float4 q1, float2 q2) {
  if constexpr (Q8) {
    device const int8_t *base = reinterpret_cast<device const int8_t *>(k_cache) + off;
    device const half *scales = reinterpret_cast<device const half *>(base + HD);
    if constexpr (HD == 64u) {
      const char2 kv = *(device const char2 *)(base + lane * 2u);
      return simd_sum(dot(q2, float2(kv) * float(scales[lane >> 4u])));
    } else if constexpr (HD == 128u) {
      const char4 kv = *(device const char4 *)(base + lane * 4u);
      return simd_sum(dot(q0, float4(kv) * float(scales[lane >> 3u])));
    } else {
      const char4 kv0 = *(device const char4 *)(base + lane * 4u);
      const char4 kv1 = *(device const char4 *)(base + 128u + lane * 4u);
      const float s0 = float(scales[lane >> 3u]);
      const float s1 = float(scales[4u + (lane >> 3u)]);
      return simd_sum(dot(q0, float4(kv0) * s0) + dot(q1, float4(kv1) * s1));
    }
  } else {
    if constexpr (HD == 64u) {
      const half2 kv = *(device const half2 *)(k_cache + off + lane * 2u);
      return simd_sum(dot(q2, float2(kv)));
    } else if constexpr (HD == 128u) {
      const half4 kv = *(device const half4 *)(k_cache + off + lane * 4u);
      return simd_sum(dot(q0, float4(kv)));
    } else {
      const half4 kv0 = *(device const half4 *)(k_cache + off + lane * 4u);
      const half4 kv1 = *(device const half4 *)(k_cache + off + 128u + lane * 4u);
      return simd_sum(dot(q0, float4(kv0)) + dot(q1, float4(kv1)));
    }
  }
}

template <uint HD, bool Q8, typename CacheT>
static inline void fma_val_simd(device const CacheT *v_cache, size_t off, uint lane, float w,
                                thread float4 &acc0, thread float4 &acc1, thread float2 &acc2) {
  if constexpr (Q8) {
    device const int8_t *base = reinterpret_cast<device const int8_t *>(v_cache) + off;
    device const half *scales = reinterpret_cast<device const half *>(base + HD);
    if constexpr (HD == 64u) {
      const char2 vv = *(device const char2 *)(base + lane * 2u);
      acc2 = fma(float2(w * float(scales[lane >> 4u])), float2(vv), acc2);
    } else if constexpr (HD == 128u) {
      const char4 vv = *(device const char4 *)(base + lane * 4u);
      acc0 = fma(float4(w * float(scales[lane >> 3u])), float4(vv), acc0);
    } else {
      const char4 vv0 = *(device const char4 *)(base + lane * 4u);
      const char4 vv1 = *(device const char4 *)(base + 128u + lane * 4u);
      acc0 = fma(float4(w * float(scales[lane >> 3u])), float4(vv0), acc0);
      acc1 = fma(float4(w * float(scales[4u + (lane >> 3u)])), float4(vv1), acc1);
    }
  } else {
    if constexpr (HD == 64u) {
      const half2 vv = *(device const half2 *)(v_cache + off + lane * 2u);
      acc2 = fma(float2(w), float2(vv), acc2);
    } else if constexpr (HD == 128u) {
      const half4 vv = *(device const half4 *)(v_cache + off + lane * 4u);
      acc0 = fma(float4(w), float4(vv), acc0);
    } else {
      const half4 vv0 = *(device const half4 *)(v_cache + off + lane * 4u);
      const half4 vv1 = *(device const half4 *)(v_cache + off + 128u + lane * 4u);
      acc0 = fma(float4(w), float4(vv0), acc0);
      acc1 = fma(float4(w), float4(vv1), acc1);
    }
  }
}

template <uint HD, bool Q8, typename CacheT>
static inline void attn_decode_split_simd_impl(device const float *q, device const CacheT *k_cache,
                                               device const CacheT *v_cache,
                                               device const int *kv_len, device float *part,
                                               constant AttnDecodeParams &p, uint tid, uint3 gid) {
  const uint group = p.n_head / p.n_kv_head;
  const uint gqa_tiles = (group + kMaxGqaGroup - 1u) / kMaxGqaGroup;
  const uint kh = gid.x / gqa_tiles;
  const uint gtile = gid.x % gqa_tiles;
  const uint t = gid.y;
  const uint s = gid.z;
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  if (kh >= p.n_kv_head || t >= p.m || s >= p.n_splits) return;

  const uint g_start = gtile * kMaxGqaGroup;
  const uint g_count = min(kMaxGqaGroup, group - g_start);
  if (sg >= g_count) return;
  const uint h = kh * group + g_start + sg;

  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) return;

  const uint end = uint(kv_len_val) + t;
  const uint start = (p.window != 0u && end > p.window) ? (end - p.window) : 0u;
  const uint span = end - start;
  const uint chunk = (span + p.n_splits - 1u) / p.n_splits;
  const uint s_start = min(start + s * chunk, end);
  const uint s_end = min(s_start + chunk, end);

  const size_t part_stride = size_t(HD) + 2u;
  const size_t part_base =
      ((size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.n_splits) + size_t(s)) * part_stride;

  if (s_start >= s_end) {
    if (lane == 0u) {
      part[part_base + 0u] = -INFINITY;
      part[part_base + 1u] = 0.0f;
    }
    if constexpr (HD == 64u) {
      *(device float2 *)(part + part_base + 2u + size_t(lane * 2u)) = float2(0.0f);
    } else if constexpr (HD == 128u) {
      *(device float4 *)(part + part_base + 2u + size_t(lane * 4u)) = float4(0.0f);
    } else {
      *(device float4 *)(part + part_base + 2u + size_t(lane * 4u)) = float4(0.0f);
      *(device float4 *)(part + part_base + 2u + 128u + size_t(lane * 4u)) = float4(0.0f);
    }
    return;
  }

  const device float *q_row = q + (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(HD);
  float4 q0 = float4(0.0f);
  float4 q1 = float4(0.0f);
  float2 q2 = float2(0.0f);
  if constexpr (HD == 64u) {
    q2 = *(device const float2 *)(q_row + lane * 2u) * p.scale;
  } else if constexpr (HD == 128u) {
    q0 = *(device const float4 *)(q_row + lane * 4u) * p.scale;
  } else {
    q0 = *(device const float4 *)(q_row + lane * 4u) * p.scale;
    q1 = *(device const float4 *)(q_row + 128u + lane * 4u) * p.scale;
  }

  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float2 acc2 = float2(0.0f);
  float m_max = -INFINITY;
  float l_sum = 0.0f;

  const size_t head_stride = Q8 ? kv_head_bytes_q8(HD) : size_t(HD);
  const size_t kv_row_stride = size_t(p.n_kv_head) * head_stride;
  const size_t kh_off = size_t(kh) * head_stride;

  uint pos = s_start;
  for (; pos + 4u <= s_end; pos += 4u) {
    const uint c0 = (p.ring != 0u) ? ((pos + 0u) % p.ring) : (pos + 0u);
    const uint c1 = (p.ring != 0u) ? ((pos + 1u) % p.ring) : (pos + 1u);
    const uint c2 = (p.ring != 0u) ? ((pos + 2u) % p.ring) : (pos + 2u);
    const uint c3 = (p.ring != 0u) ? ((pos + 3u) % p.ring) : (pos + 3u);
    const size_t o0 = size_t(c0) * kv_row_stride + kh_off;
    const size_t o1 = size_t(c1) * kv_row_stride + kh_off;
    const size_t o2 = size_t(c2) * kv_row_stride + kh_off;
    const size_t o3 = size_t(c3) * kv_row_stride + kh_off;

    const float sc0 = dot_key_simd<HD, Q8>(k_cache, o0, lane, q0, q1, q2);
    const float sc1 = dot_key_simd<HD, Q8>(k_cache, o1, lane, q0, q1, q2);
    const float sc2 = dot_key_simd<HD, Q8>(k_cache, o2, lane, q0, q1, q2);
    const float sc3 = dot_key_simd<HD, Q8>(k_cache, o3, lane, q0, q1, q2);

    const float bmax = max(max(sc0, sc1), max(sc2, sc3));
    const float new_m = max(m_max, bmax);

    float my_x = 0.0f;
    if (lane == 0u) my_x = sc0 - new_m;
    else if (lane == 1u) my_x = sc1 - new_m;
    else if (lane == 2u) my_x = sc2 - new_m;
    else if (lane == 3u) my_x = sc3 - new_m;
    else if (lane == 4u) my_x = (m_max == -INFINITY) ? -88.0f : (m_max - new_m);
    const float my_e = (lane < 5u) ? precise::exp(my_x) : 0.0f;
    const float w0 = simd_broadcast(my_e, 0u);
    const float w1 = simd_broadcast(my_e, 1u);
    const float w2 = simd_broadcast(my_e, 2u);
    const float w3 = simd_broadcast(my_e, 3u);
    const float alpha =
        (m_max == -INFINITY) ? 0.0f : ((new_m == m_max) ? 1.0f : simd_broadcast(my_e, 4u));

    if constexpr (HD == 64u) {
      acc2 *= alpha;
    } else if constexpr (HD == 128u) {
      acc0 *= alpha;
    } else {
      acc0 *= alpha;
      acc1 *= alpha;
    }
    fma_val_simd<HD, Q8>(v_cache, o0, lane, w0, acc0, acc1, acc2);
    fma_val_simd<HD, Q8>(v_cache, o1, lane, w1, acc0, acc1, acc2);
    fma_val_simd<HD, Q8>(v_cache, o2, lane, w2, acc0, acc1, acc2);
    fma_val_simd<HD, Q8>(v_cache, o3, lane, w3, acc0, acc1, acc2);
    l_sum = fma(l_sum, alpha, (w0 + w1) + (w2 + w3));
    m_max = new_m;
  }

  for (; pos < s_end; ++pos) {
    const uint c = (p.ring != 0u) ? (pos % p.ring) : pos;
    const size_t off = size_t(c) * kv_row_stride + kh_off;
    const float sc = dot_key_simd<HD, Q8>(k_cache, off, lane, q0, q1, q2);
    const float new_m = max(m_max, sc);
    float my_x = 0.0f;
    if (lane == 0u) my_x = sc - new_m;
    else if (lane == 1u) my_x = (m_max == -INFINITY) ? -88.0f : (m_max - new_m);
    const float my_e = (lane < 2u) ? precise::exp(my_x) : 0.0f;
    const float w = simd_broadcast(my_e, 0u);
    const float alpha =
        (m_max == -INFINITY) ? 0.0f : ((new_m == m_max) ? 1.0f : simd_broadcast(my_e, 1u));
    if constexpr (HD == 64u) {
      acc2 *= alpha;
    } else if constexpr (HD == 128u) {
      acc0 *= alpha;
    } else {
      acc0 *= alpha;
      acc1 *= alpha;
    }
    fma_val_simd<HD, Q8>(v_cache, off, lane, w, acc0, acc1, acc2);
    l_sum = fma(l_sum, alpha, w);
    m_max = new_m;
  }

  if (lane == 0u) {
    part[part_base + 0u] = m_max;
    part[part_base + 1u] = l_sum;
  }
  if constexpr (HD == 64u) {
    *(device float2 *)(part + part_base + 2u + size_t(lane * 2u)) = acc2;
  } else if constexpr (HD == 128u) {
    *(device float4 *)(part + part_base + 2u + size_t(lane * 4u)) = acc0;
  } else {
    *(device float4 *)(part + part_base + 2u + size_t(lane * 4u)) = acc0;
    *(device float4 *)(part + part_base + 2u + 128u + size_t(lane * 4u)) = acc1;
  }
}

kernel void attn_decode_split_simd_d64(device const float *q [[buffer(0)]],
                                       device const half *k_cache [[buffer(1)]],
                                       device const half *v_cache [[buffer(2)]],
                                       device const int *kv_len [[buffer(3)]],
                                       device float *part [[buffer(4)]],
                                       constant AttnDecodeParams &p [[buffer(5)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<64u, false>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

kernel void attn_decode_split_simd_d128(device const float *q [[buffer(0)]],
                                        device const half *k_cache [[buffer(1)]],
                                        device const half *v_cache [[buffer(2)]],
                                        device const int *kv_len [[buffer(3)]],
                                        device float *part [[buffer(4)]],
                                        constant AttnDecodeParams &p [[buffer(5)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<128u, false>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

kernel void attn_decode_split_simd_d256(device const float *q [[buffer(0)]],
                                        device const half *k_cache [[buffer(1)]],
                                        device const half *v_cache [[buffer(2)]],
                                        device const int *kv_len [[buffer(3)]],
                                        device float *part [[buffer(4)]],
                                        constant AttnDecodeParams &p [[buffer(5)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<256u, false>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

kernel void attn_decode_split_simd_q8_d64(device const float *q [[buffer(0)]],
                                          device const int8_t *k_cache [[buffer(1)]],
                                          device const int8_t *v_cache [[buffer(2)]],
                                          device const int *kv_len [[buffer(3)]],
                                          device float *part [[buffer(4)]],
                                          constant AttnDecodeParams &p [[buffer(5)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<64u, true>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

kernel void attn_decode_split_simd_q8_d128(device const float *q [[buffer(0)]],
                                           device const int8_t *k_cache [[buffer(1)]],
                                           device const int8_t *v_cache [[buffer(2)]],
                                           device const int *kv_len [[buffer(3)]],
                                           device float *part [[buffer(4)]],
                                           constant AttnDecodeParams &p [[buffer(5)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<128u, true>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

kernel void attn_decode_split_simd_q8_d256(device const float *q [[buffer(0)]],
                                           device const int8_t *k_cache [[buffer(1)]],
                                           device const int8_t *v_cache [[buffer(2)]],
                                           device const int *kv_len [[buffer(3)]],
                                           device float *part [[buffer(4)]],
                                           constant AttnDecodeParams &p [[buffer(5)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint3 gid [[threadgroup_position_in_grid]]) {
  attn_decode_split_simd_impl<256u, true>(q, k_cache, v_cache, kv_len, part, p, tid, gid);
}

// Pass 2 of split-KV FlashDecoding: merges the `n_splits` partial accumulators (plus optional
// per-head zero-value sink logit), divides by total softmax denominator, and applies optional gate.
kernel void attn_decode_reduce(device const float *part [[buffer(0)]],
                               device const float *proj [[buffer(1)]],
                               device const int *kv_len [[buffer(2)]],
                               device const float *sinks [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant AttnDecodeParams &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (tid >= p.head_dim || h >= p.n_head || t >= p.m) return;

  const size_t out_off =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    out[out_off] = as_type<float>(kQuietNaNBits);
    return;
  }

  const size_t part_stride = size_t(p.head_dim) + 2u;
  const size_t row_base =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.n_splits) * part_stride;

  threadgroup float split_w[kMaxSplits];
  threadgroup float inv_l;

  if (tid == 0u) {
    const bool has_sinks = (p.flags & kFlagSinks) != 0u;
    float m_max = has_sinks ? sinks[h] : -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
      const float ms = part[row_base + size_t(s) * part_stride + 0u];
      m_max = max(m_max, ms);
    }
    float l_sum = has_sinks ? precise::exp(sinks[h] - m_max) : 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
      const size_t base = row_base + size_t(s) * part_stride;
      const float ls = part[base + 1u];
      if (ls > 0.0f) {
        const float ms = part[base + 0u];
        const float w = precise::exp(ms - m_max);
        split_w[s] = w;
        l_sum = fma(ls, w, l_sum);
      } else {
        split_w[s] = 0.0f;
      }
    }
    inv_l = precise::divide(1.0f, l_sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc = 0.0f;
  for (uint s = 0u; s < p.n_splits; ++s) {
    const float w = split_w[s];
    if (w > 0.0f) {
      const size_t base = row_base + size_t(s) * part_stride;
      acc = fma(part[base + 2u + size_t(tid)], w, acc);
    }
  }

  float res = acc * inv_l;
  if ((p.flags & kFlagGate) != 0u) {
    const size_t gate_off = size_t(t) * size_t(p.ld) + size_t(h) * 2u * size_t(p.head_dim)
                            + size_t(p.head_dim) + size_t(tid);
    const float g = proj[gate_off];
    res *= precise::divide(1.0f, 1.0f + precise::exp(-g));
  }
  out[out_off] = res;
}

// ============================================================================
// FlashAttention-2 Tiled Causal Prefill via simdgroup_matrix MMA
// ============================================================================

template <uint N_SG, uint HD, bool Q8, typename CacheT>
static inline void attn_prefill_tiled_impl(device const float *q, device const float *proj,
                                           device const CacheT *k_cache,
                                           device const CacheT *v_cache,
                                           device const int *kv_len, device const float *sinks,
                                           device float *out, constant AttnDecodeParams &p,
                                           threadgroup half *tg_kv, threadgroup float *tg_s,
                                           threadgroup half *tg_p, threadgroup float *tg_o,
                                           uint tid, uint2 gid) {
  constexpr uint kBQ = N_SG * 8u;
  constexpr uint kBK = 32u;
  constexpr uint kThreads = N_SG * 32u;
  constexpr uint kDTiles = HD / 8u;
  constexpr uint kKvStride = HD + 8u;

  const uint h = gid.x;
  const uint q0 = gid.y * kBQ;
  if (h >= p.n_head || q0 >= p.m) return;

  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    const uint q_end_row = min(q0 + kBQ, p.m);
    for (uint t = q0; t < q_end_row; ++t) {
      const size_t base = (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(HD);
      for (uint d = tid; d < HD; d += kThreads) {
        out[base + size_t(d)] = as_type<float>(kQuietNaNBits);
      }
    }
    return;
  }

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint group = p.n_head / p.n_kv_head;
  const uint kh = h / group;

  const uint q_last = min(q0 + kBQ, p.m) - 1u;
  const uint block_end = uint(kv_len_val) + q_last;
  const uint q0_end = uint(kv_len_val) + q0;
  const uint block_start = (p.window != 0u && q0_end > p.window) ? (q0_end - p.window) : 0u;

  // Threadgroup buffers passed from kernel entry point (max 23.5 KB for N_SG=4, HD=256):
  //   tg_kv: 32 * (HD + 8) halfs (16.5 KB for HD=256)
  //   tg_s : kBQ * 32 floats (4 KB for BQ=32, 2 KB for BQ=16)
  //   tg_p : kBQ * 32 halfs (2 KB for BQ=32, 1 KB for BQ=16)
  //   tg_o : N_SG * 64 floats (1 KB for N_SG=4, 512 B for N_SG=2)

  // Stage Q[q0..q0+kBQ, h, 0..HD] into tg_kv (reused as staging), then load into Q_reg per sg.
  for (uint idx = tid; idx < kBQ * (HD / 4u); idx += kThreads) {
    const uint r = idx / (HD / 4u);
    const uint d = (idx % (HD / 4u)) * 4u;
    const uint t = q0 + r;
    if (t < p.m) {
      const device float *q_row = q + (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(HD);
      const float4 qv = *(device const float4 *)(q_row + d);
      *(threadgroup half4 *)(tg_kv + r * kKvStride + d) = half4(qv);
    } else {
      *(threadgroup half4 *)(tg_kv + r * kKvStride + d) = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_reg[kDTiles];
  simdgroup_float8x8 o_acc[kDTiles];
  for (uint d = 0u; d < kDTiles; ++d) {
    simdgroup_load(q_reg[d], tg_kv + (sg * 8u) * kKvStride + d * 8u, kKvStride, ulong2(0, 0),
                   false);
    o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_sinks = (p.flags & kFlagSinks) != 0u;
  const float sink_val = has_sinks ? sinks[h] : -INFINITY;
  float m_max[8];
  float l_sum[8];
  uint q_starts[8];
  uint q_ends[8];
  for (uint r = 0u; r < 8u; ++r) {
    m_max[r] = has_sinks ? sink_val : -INFINITY;
    l_sum[r] = has_sinks ? 1.0f : 0.0f;
    const uint t = q0 + sg * 8u + r;
    if (t < p.m) {
      const uint qe = uint(kv_len_val) + t;
      q_ends[r] = qe;
      q_starts[r] = (p.window != 0u && qe > p.window) ? (qe - p.window) : 0u;
    } else {
      q_ends[r] = 0u;
      q_starts[r] = 0u;
    }
  }

  threadgroup float *my_o = tg_o + sg * 64u;
  bool has_o = false;

  for (uint k0 = block_start; k0 < block_end; k0 += kBK) {
    // 1. Cooperative load of K[k0..k0+32, kh, 0..HD] into tg_kv (dequantized if Q8).
    for (uint idx = tid; idx < kBK * (HD / 4u); idx += kThreads) {
      const uint r = idx / (HD / 4u);
      const uint d = (idx % (HD / 4u)) * 4u;
      const uint pos = k0 + r;
      if (pos < block_end) {
        const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
        *(threadgroup half4 *)(tg_kv + r * kKvStride + d) =
            load_kv_half4<Q8>(k_cache, p.n_kv_head, HD, cell, kh, d);
      } else {
        *(threadgroup half4 *)(tg_kv + r * kKvStride + d) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S[8, 32] = Q_reg[8, HD] @ K[32, HD]^T via hardware MMA.
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d = 0u; d < kDTiles; ++d) {
      simdgroup_half8x8 k_0, k_1, k_2, k_3;
      simdgroup_load(k_0, tg_kv + 0u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), true);
      simdgroup_load(k_1, tg_kv + 8u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), true);
      simdgroup_load(k_2, tg_kv + 16u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), true);
      simdgroup_load(k_3, tg_kv + 24u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, q_reg[d], k_0, s0);
      simdgroup_multiply_accumulate(s1, q_reg[d], k_1, s1);
      simdgroup_multiply_accumulate(s2, q_reg[d], k_2, s2);
      simdgroup_multiply_accumulate(s3, q_reg[d], k_3, s3);
    }
    threadgroup float *my_s = tg_s + (sg * 8u) * kBK;
    simdgroup_store(s0, my_s + 0u, kBK);
    simdgroup_store(s1, my_s + 8u, kBK);
    simdgroup_store(s2, my_s + 16u, kBK);
    simdgroup_store(s3, my_s + 24u, kBK);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Online FP32 softmax across BK=32 keys (each lane 0..31 owns 1 key).
    threadgroup half *my_p = tg_p + (sg * 8u) * kBK;
    const uint k_pos = k0 + lane;
    float row_alpha[8];
    bool any_rescaled = false;
    for (uint r = 0u; r < 8u; ++r) {
      const bool valid = (k_pos >= q_starts[r]) && (k_pos < q_ends[r]);
      const float sv = valid ? (my_s[r * kBK + lane] * p.scale) : -INFINITY;
      const float bmax = simd_max(sv);
      const float old_m = m_max[r];
      const float new_m = max(old_m, bmax);
      const float alpha = (old_m == -INFINITY)
                              ? 0.0f
                              : ((new_m == old_m) ? 1.0f : precise::exp(old_m - new_m));
      const float pv = (valid && new_m > -INFINITY) ? precise::exp(sv - new_m) : 0.0f;
      const float rsum = simd_sum(pv);
      my_p[r * kBK + lane] = half(pv);
      m_max[r] = new_m;
      l_sum[r] = fma(l_sum[r], alpha, rsum);
      row_alpha[r] = alpha;
      if (has_o && alpha != 1.0f) {
        any_rescaled = true;
      }
    }

    // 4. Rescale O_acc only if any row in this simdgroup updated its running max after tile 0.
    if (any_rescaled) {
      const uint r_el = lane >> 2u;
      const uint c_el = (lane & 3u) * 2u;
      const float a = row_alpha[r_el];
      for (uint d = 0u; d < kDTiles; ++d) {
        simdgroup_store(o_acc[d], my_o, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        my_o[r_el * 8u + c_el + 0u] *= a;
        my_o[r_el * 8u + c_el + 1u] *= a;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(o_acc[d], my_o, 8u, ulong2(0, 0), false);
      }
    }
    has_o = true;

    // Wait for all simdgroups to finish reading K from tg_kv before loading V into tg_kv.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Cooperative load of V[k0..k0+32, kh, 0..HD] into tg_kv (dequantized if Q8).
    for (uint idx = tid; idx < kBK * (HD / 4u); idx += kThreads) {
      const uint r = idx / (HD / 4u);
      const uint d = (idx % (HD / 4u)) * 4u;
      const uint pos = k0 + r;
      if (pos < block_end) {
        const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
        *(threadgroup half4 *)(tg_kv + r * kKvStride + d) =
            load_kv_half4<Q8>(v_cache, p.n_kv_head, HD, cell, kh, d);
      } else {
        *(threadgroup half4 *)(tg_kv + r * kKvStride + d) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. O_acc += P[8, 32] @ V[32, HD] via hardware MMA.
    simdgroup_half8x8 p0, p1, p2, p3;
    simdgroup_load(p0, my_p + 0u, kBK, ulong2(0, 0), false);
    simdgroup_load(p1, my_p + 8u, kBK, ulong2(0, 0), false);
    simdgroup_load(p2, my_p + 16u, kBK, ulong2(0, 0), false);
    simdgroup_load(p3, my_p + 24u, kBK, ulong2(0, 0), false);
    for (uint d = 0u; d < kDTiles; ++d) {
      simdgroup_half8x8 v_0, v_1, v_2, v_3;
      simdgroup_load(v_0, tg_kv + 0u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), false);
      simdgroup_load(v_1, tg_kv + 8u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), false);
      simdgroup_load(v_2, tg_kv + 16u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), false);
      simdgroup_load(v_3, tg_kv + 24u * kKvStride + d * 8u, kKvStride, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(o_acc[d], p0, v_0, o_acc[d]);
      simdgroup_multiply_accumulate(o_acc[d], p1, v_1, o_acc[d]);
      simdgroup_multiply_accumulate(o_acc[d], p2, v_2, o_acc[d]);
      simdgroup_multiply_accumulate(o_acc[d], p3, v_3, o_acc[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: normalize by 1/l_sum, apply optional sigmoid gate, and write `out`.
  const bool has_gate = (p.flags & kFlagGate) != 0u;
  const uint r_el = lane >> 2u;
  const uint c_el = (lane & 3u) * 2u;
  const uint t_row = q0 + sg * 8u + r_el;
  const bool row_valid = (t_row < p.m);
  const float inv_l = row_valid ? precise::divide(1.0f, l_sum[r_el]) : 0.0f;
  const size_t out_row_base = (size_t(t_row) * size_t(p.n_head) + size_t(h)) * size_t(HD);
  const size_t gate_row_base =
      size_t(t_row) * size_t(p.ld) + size_t(h) * 2u * size_t(HD) + size_t(HD);

  for (uint d = 0u; d < kDTiles; ++d) {
    simdgroup_store(o_acc[d], my_o, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid) {
      for (uint k = 0u; k < 2u; ++k) {
        const uint col = d * 8u + c_el + k;
        float res = my_o[r_el * 8u + c_el + k] * inv_l;
        if (has_gate) {
          const float g = proj[gate_row_base + size_t(col)];
          res *= precise::divide(1.0f, 1.0f + precise::exp(-g));
        }
        out[out_row_base + size_t(col)] = res;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void attn_prefill_q16_d64(device const float *q [[buffer(0)]],
                                 device const float *proj [[buffer(1)]],
                                 device const half *k_cache [[buffer(2)]],
                                 device const half *v_cache [[buffer(3)]],
                                 device const int *kv_len [[buffer(4)]],
                                 device const float *sinks [[buffer(5)]],
                                 device float *out [[buffer(6)]],
                                 constant AttnDecodeParams &p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (64u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 64u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q16_d128(device const float *q [[buffer(0)]],
                                  device const float *proj [[buffer(1)]],
                                  device const half *k_cache [[buffer(2)]],
                                  device const half *v_cache [[buffer(3)]],
                                  device const int *kv_len [[buffer(4)]],
                                  device const float *sinks [[buffer(5)]],
                                  device float *out [[buffer(6)]],
                                  constant AttnDecodeParams &p [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (128u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 128u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                           tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q16_d256(device const float *q [[buffer(0)]],
                                  device const float *proj [[buffer(1)]],
                                  device const half *k_cache [[buffer(2)]],
                                  device const half *v_cache [[buffer(3)]],
                                  device const int *kv_len [[buffer(4)]],
                                  device const float *sinks [[buffer(5)]],
                                  device float *out [[buffer(6)]],
                                  constant AttnDecodeParams &p [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (256u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 256u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                           tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_d64(device const float *q [[buffer(0)]],
                                 device const float *proj [[buffer(1)]],
                                 device const half *k_cache [[buffer(2)]],
                                 device const half *v_cache [[buffer(3)]],
                                 device const int *kv_len [[buffer(4)]],
                                 device const float *sinks [[buffer(5)]],
                                 device float *out [[buffer(6)]],
                                 constant AttnDecodeParams &p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (64u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 64u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_d128(device const float *q [[buffer(0)]],
                                  device const float *proj [[buffer(1)]],
                                  device const half *k_cache [[buffer(2)]],
                                  device const half *v_cache [[buffer(3)]],
                                  device const int *kv_len [[buffer(4)]],
                                  device const float *sinks [[buffer(5)]],
                                  device float *out [[buffer(6)]],
                                  constant AttnDecodeParams &p [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (128u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 128u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                           tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_d256(device const float *q [[buffer(0)]],
                                  device const float *proj [[buffer(1)]],
                                  device const half *k_cache [[buffer(2)]],
                                  device const half *v_cache [[buffer(3)]],
                                  device const int *kv_len [[buffer(4)]],
                                  device const float *sinks [[buffer(5)]],
                                  device float *out [[buffer(6)]],
                                  constant AttnDecodeParams &p [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (256u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 256u, false>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                           tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q16_q8_d64(device const float *q [[buffer(0)]],
                                    device const float *proj [[buffer(1)]],
                                    device const int8_t *k_cache [[buffer(2)]],
                                    device const int8_t *v_cache [[buffer(3)]],
                                    device const int *kv_len [[buffer(4)]],
                                    device const float *sinks [[buffer(5)]],
                                    device float *out [[buffer(6)]],
                                    constant AttnDecodeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (64u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 64u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                         tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q16_q8_d128(device const float *q [[buffer(0)]],
                                     device const float *proj [[buffer(1)]],
                                     device const int8_t *k_cache [[buffer(2)]],
                                     device const int8_t *v_cache [[buffer(3)]],
                                     device const int *kv_len [[buffer(4)]],
                                     device const float *sinks [[buffer(5)]],
                                     device float *out [[buffer(6)]],
                                     constant AttnDecodeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (128u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 128u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q16_q8_d256(device const float *q [[buffer(0)]],
                                     device const float *proj [[buffer(1)]],
                                     device const int8_t *k_cache [[buffer(2)]],
                                     device const int8_t *v_cache [[buffer(3)]],
                                     device const int *kv_len [[buffer(4)]],
                                     device const float *sinks [[buffer(5)]],
                                     device float *out [[buffer(6)]],
                                     constant AttnDecodeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (256u + 8u)];
  threadgroup float tg_s[16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_o[2u * 64u];
  attn_prefill_tiled_impl<2u, 256u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_q8_d64(device const float *q [[buffer(0)]],
                                    device const float *proj [[buffer(1)]],
                                    device const int8_t *k_cache [[buffer(2)]],
                                    device const int8_t *v_cache [[buffer(3)]],
                                    device const int *kv_len [[buffer(4)]],
                                    device const float *sinks [[buffer(5)]],
                                    device float *out [[buffer(6)]],
                                    constant AttnDecodeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (64u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 64u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                         tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_q8_d128(device const float *q [[buffer(0)]],
                                     device const float *proj [[buffer(1)]],
                                     device const int8_t *k_cache [[buffer(2)]],
                                     device const int8_t *v_cache [[buffer(3)]],
                                     device const int *kv_len [[buffer(4)]],
                                     device const float *sinks [[buffer(5)]],
                                     device float *out [[buffer(6)]],
                                     constant AttnDecodeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (128u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 128u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

kernel void attn_prefill_q32_q8_d256(device const float *q [[buffer(0)]],
                                     device const float *proj [[buffer(1)]],
                                     device const int8_t *k_cache [[buffer(2)]],
                                     device const int8_t *v_cache [[buffer(3)]],
                                     device const int *kv_len [[buffer(4)]],
                                     device const float *sinks [[buffer(5)]],
                                     device float *out [[buffer(6)]],
                                     constant AttnDecodeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tg_kv[32u * (256u + 8u)];
  threadgroup float tg_s[32u * 32u];
  threadgroup half tg_p[32u * 32u];
  threadgroup float tg_o[4u * 64u];
  attn_prefill_tiled_impl<4u, 256u, true>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_kv,
                                          tg_s, tg_p, tg_o, tid, gid);
}

// Register-balanced D-split FlashAttention-2 prefill for head_dim in {128, 256}:
//   - Splits HD across N_D simdgroups (64 dims = 8 tiles/SG) to eliminate register spilling.
//   - Direct device simdgroup_load for contiguous full tiles (p.ring == 0 && k0 + 32 <= block_end),
//     falling back to per-SG staged scratch for ring wrap or partial tail tiles.
//   - Portable one-time lane->row probe + in-register thread_elements() rescaling (no tg_o).
//   - Parallel online softmax across all N_D simdgroups (kRowsPerD = 8 / N_D rows each) using
//     base-2 exponential (`fast::exp2` with `scale * log2(e)`).
//   - Static threadgroup memory <= 5.2 KiB (down from 24 KiB), sustaining 7.2-8.3 TFLOP/s on M4 Max.
template <uint HD, uint N_Q, uint N_D>
static inline void attn_prefill_dsplit_impl(device const float *q, device const float *proj,
                                            device const half *k_cache, device const half *v_cache,
                                            device const int *kv_len, device const float *sinks,
                                            device float *out, constant AttnDecodeParams &p,
                                            threadgroup float *tg_s, threadgroup half *tg_p,
                                            threadgroup float *tg_alpha, threadgroup float *tg_inv_l,
                                            uint tid, uint2 gid) {
  constexpr uint HD_S = HD / N_D;
  constexpr uint kBQ = N_Q * 8u;
  constexpr uint kBK = 32u;
  constexpr uint kDTiles = HD_S / 8u;
  constexpr uint kRowsPerD = 8u / N_D;
  constexpr uint kThreads = N_Q * N_D * 32u;
  constexpr float kLog2E = 1.4426950408889634f;

  const uint h = gid.x;
  const uint q0 = gid.y * kBQ;
  if (h >= p.n_head || q0 >= p.m) return;

  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    const uint q_end_row = min(q0 + kBQ, p.m);
    for (uint t = q0; t < q_end_row; ++t) {
      const size_t base = (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(HD);
      for (uint d = tid; d < HD; d += kThreads) {
        out[base + size_t(d)] = as_type<float>(kQuietNaNBits);
      }
    }
    return;
  }

  const uint sg = tid >> 5u;
  const uint sg_q = sg / N_D;
  const uint sg_d = sg % N_D;
  const uint lane = tid & 31u;
  const uint d_off = sg_d * HD_S;
  const uint group = p.n_head / p.n_kv_head;
  const uint kh = h / group;

  const uint q_last = min(q0 + kBQ, p.m) - 1u;
  const uint block_end = uint(kv_len_val) + q_last;
  const uint q0_end = uint(kv_len_val) + q0;
  const uint block_start = (p.window != 0u && q0_end > p.window) ? (q0_end - p.window) : 0u;
  const uint max_q_start = (p.window != 0u && block_end > p.window) ? (block_end - p.window) : 0u;
  const bool full_q_block = (q0 + kBQ <= p.m);

  // Portable one-time lane->row probe for simdgroup_float8x8::thread_elements().
  threadgroup float *my_s = tg_s + (sg_d * kBQ + sg_q * 8u) * kBK;
  {
    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    my_s[r_el * 8u + c_el + 0u] = float(r_el);
    my_s[r_el * 8u + c_el + 1u] = float(r_el);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 row_probe;
  simdgroup_load(row_probe, my_s, 8u, ulong2(0, 0), false);
  const uint my_r0 = uint(row_probe.thread_elements()[0]);
  const uint my_r1 = uint(row_probe.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Stage this simdgroup's [8, HD_S] Q slice into my_s (reinterpreted as half[8][HD_S]).
  simdgroup_half8x8 q_reg[kDTiles];
  simdgroup_float8x8 o_acc[kDTiles];
  threadgroup half *my_q = (threadgroup half *)my_s;
  for (uint idx = lane; idx < 8u * (HD_S / 4u); idx += 32u) {
    const uint r = idx / (HD_S / 4u);
    const uint c4 = (idx % (HD_S / 4u)) * 4u;
    const uint t = q0 + sg_q * 8u + r;
    if (t < p.m) {
      const device float *q_row = q + (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(HD);
      *(threadgroup half4 *)(my_q + r * HD_S + c4) =
          half4(*(device const float4 *)(q_row + d_off + c4));
    } else {
      *(threadgroup half4 *)(my_q + r * HD_S + c4) = half4(0.0h);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint dt = 0u; dt < kDTiles; ++dt) {
    simdgroup_load(q_reg[dt], my_q + dt * 8u, HD_S, ulong2(0, 0), false);
    o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_sinks = (p.flags & kFlagSinks) != 0u;
  const float sink_val = has_sinks ? (sinks[h] * kLog2E) : -INFINITY;
  float m_max[kRowsPerD];
  float l_sum[kRowsPerD];
  uint q_starts[kRowsPerD];
  uint q_ends[kRowsPerD];
  for (uint ri = 0u; ri < kRowsPerD; ++ri) {
    m_max[ri] = has_sinks ? sink_val : -INFINITY;
    l_sum[ri] = has_sinks ? 1.0f : 0.0f;
    const uint t = q0 + sg_q * 8u + sg_d * kRowsPerD + ri;
    if (t < p.m) {
      const uint qe = uint(kv_len_val) + t;
      q_ends[ri] = qe;
      q_starts[ri] = (p.window != 0u && qe > p.window) ? (qe - p.window) : 0u;
    } else {
      q_ends[ri] = 0u;
      q_starts[ri] = 0u;
    }
  }

  const size_t kv_row_stride = size_t(p.n_kv_head) * size_t(HD);
  const size_t kh_off = size_t(kh) * size_t(HD) + size_t(d_off);
  const float scale_eff = p.scale * kLog2E;
  threadgroup half *my_p = tg_p + (sg_q * 8u) * kBK;
  bool has_o = false;

  for (uint k0 = block_start; k0 < block_end; k0 += kBK) {
    const bool direct_kv = (p.ring == 0u) && (k0 + kBK <= block_end);
    const bool all_valid = full_q_block && (k0 >= max_q_start) && (k0 + kBK <= q0_end);

    // 1. Partial S[8, 32] = Q_reg[8, HD_S] @ K[32, HD_S]^T via hardware MMA.
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (direct_kv) {
      const device half *kb = k_cache + size_t(k0) * kv_row_stride + kh_off;
      #pragma unroll
      for (uint d = 0u; d < kDTiles; ++d) {
        simdgroup_half8x8 k_0, k_1, k_2, k_3;
        simdgroup_load(k_0, kb + 0u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), true);
        simdgroup_load(k_1, kb + 8u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), true);
        simdgroup_load(k_2, kb + 16u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), true);
        simdgroup_load(k_3, kb + 24u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, q_reg[d], k_0, s0);
        simdgroup_multiply_accumulate(s1, q_reg[d], k_1, s1);
        simdgroup_multiply_accumulate(s2, q_reg[d], k_2, s2);
        simdgroup_multiply_accumulate(s3, q_reg[d], k_3, s3);
      }
    } else {
      for (uint d = 0u; d < kDTiles; d += 2u) {
        for (uint idx = lane; idx < 32u * 4u; idx += 32u) {
          const uint r = idx >> 2u;
          const uint c4 = (idx & 3u) * 4u;
          const uint pos = k0 + r;
          if (pos < block_end) {
            const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
            const device half *k_row = k_cache + size_t(cell) * kv_row_stride + kh_off;
            *(threadgroup half4 *)(my_q + r * 16u + c4) = *(device const half4 *)(k_row + d * 8u + c4);
          } else {
            *(threadgroup half4 *)(my_q + r * 16u + c4) = half4(0.0h);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0u; sub < 2u; ++sub) {
          simdgroup_half8x8 k_0, k_1, k_2, k_3;
          simdgroup_load(k_0, my_q + 0u * 16u + sub * 8u, 16u, ulong2(0, 0), true);
          simdgroup_load(k_1, my_q + 8u * 16u + sub * 8u, 16u, ulong2(0, 0), true);
          simdgroup_load(k_2, my_q + 16u * 16u + sub * 8u, 16u, ulong2(0, 0), true);
          simdgroup_load(k_3, my_q + 24u * 16u + sub * 8u, 16u, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(s0, q_reg[d + sub], k_0, s0);
          simdgroup_multiply_accumulate(s1, q_reg[d + sub], k_1, s1);
          simdgroup_multiply_accumulate(s2, q_reg[d + sub], k_2, s2);
          simdgroup_multiply_accumulate(s3, q_reg[d + sub], k_3, s3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    simdgroup_store(s0, my_s + 0u, kBK);
    simdgroup_store(s1, my_s + 8u, kBK);
    simdgroup_store(s2, my_s + 16u, kBK);
    simdgroup_store(s3, my_s + 24u, kBK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel online softmax across all N_D simdgroups (kRowsPerD rows each).
    if (all_valid) {
      #pragma unroll
      for (uint ri = 0u; ri < kRowsPerD; ++ri) {
        const uint r_loc = sg_d * kRowsPerD + ri;
        const uint r_glob = sg_q * 8u + r_loc;
        float sum_s = 0.0f;
        #pragma unroll
        for (uint dd = 0u; dd < N_D; ++dd) {
          sum_s += tg_s[(dd * kBQ + r_glob) * kBK + lane];
        }
        const float sv = sum_s * scale_eff;
        const float bmax = simd_max(sv);
        const float old_m = m_max[ri];
        const float new_m = max(old_m, bmax);
        const float alpha = (old_m == -INFINITY)
                                ? 0.0f
                                : ((new_m == old_m) ? 1.0f : fast::exp2(old_m - new_m));
        const float pv = fast::exp2(sv - new_m);
        my_p[r_loc * kBK + lane] = half(pv);
        m_max[ri] = new_m;
        l_sum[ri] = fma(l_sum[ri], alpha, simd_sum(pv));
        if (lane == 0u) tg_alpha[r_glob] = alpha;
      }
    } else {
      const uint k_pos = k0 + lane;
      for (uint ri = 0u; ri < kRowsPerD; ++ri) {
        const uint r_loc = sg_d * kRowsPerD + ri;
        const uint r_glob = sg_q * 8u + r_loc;
        const bool valid = (k_pos >= q_starts[ri]) && (k_pos < q_ends[ri]);
        float sum_s = 0.0f;
        #pragma unroll
        for (uint dd = 0u; dd < N_D; ++dd) {
          sum_s += tg_s[(dd * kBQ + r_glob) * kBK + lane];
        }
        const float sv = valid ? (sum_s * scale_eff) : -INFINITY;
        const float bmax = simd_max(sv);
        const float old_m = m_max[ri];
        const float new_m = max(old_m, bmax);
        const float alpha = (old_m == -INFINITY)
                                ? 0.0f
                                : ((new_m == old_m) ? 1.0f : fast::exp2(old_m - new_m));
        const float pv = (valid && new_m > -INFINITY) ? fast::exp2(sv - new_m) : 0.0f;
        my_p[r_loc * kBK + lane] = half(pv);
        m_max[ri] = new_m;
        l_sum[ri] = fma(l_sum[ri], alpha, simd_sum(pv));
        if (lane == 0u) tg_alpha[r_glob] = alpha;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. In-register O_acc rescaling via portable lane->row indices (zero tg_o traffic).
    if (has_o) {
      const float a0 = tg_alpha[sg_q * 8u + my_r0];
      const float a1 = tg_alpha[sg_q * 8u + my_r1];
      if (a0 != 1.0f || a1 != 1.0f) {
        #pragma unroll
        for (uint d = 0u; d < kDTiles; ++d) {
          o_acc[d].thread_elements()[0] *= a0;
          o_acc[d].thread_elements()[1] *= a1;
        }
      }
    }
    has_o = true;

    // 4. O_acc[8, HD_S] += P[8, 32] @ V[32, HD_S] via hardware MMA.
    simdgroup_half8x8 p0, p1, p2, p3;
    simdgroup_load(p0, my_p + 0u, kBK, ulong2(0, 0), false);
    simdgroup_load(p1, my_p + 8u, kBK, ulong2(0, 0), false);
    simdgroup_load(p2, my_p + 16u, kBK, ulong2(0, 0), false);
    simdgroup_load(p3, my_p + 24u, kBK, ulong2(0, 0), false);
    if (direct_kv) {
      const device half *vb = v_cache + size_t(k0) * kv_row_stride + kh_off;
      #pragma unroll
      for (uint d = 0u; d < kDTiles; ++d) {
        simdgroup_half8x8 v_0, v_1, v_2, v_3;
        simdgroup_load(v_0, vb + 0u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), false);
        simdgroup_load(v_1, vb + 8u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), false);
        simdgroup_load(v_2, vb + 16u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), false);
        simdgroup_load(v_3, vb + 24u * kv_row_stride + d * 8u, kv_row_stride, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o_acc[d], p0, v_0, o_acc[d]);
        simdgroup_multiply_accumulate(o_acc[d], p1, v_1, o_acc[d]);
        simdgroup_multiply_accumulate(o_acc[d], p2, v_2, o_acc[d]);
        simdgroup_multiply_accumulate(o_acc[d], p3, v_3, o_acc[d]);
      }
    } else {
      for (uint d = 0u; d < kDTiles; d += 2u) {
        for (uint idx = lane; idx < 32u * 4u; idx += 32u) {
          const uint r = idx >> 2u;
          const uint c4 = (idx & 3u) * 4u;
          const uint pos = k0 + r;
          if (pos < block_end) {
            const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
            const device half *v_row = v_cache + size_t(cell) * kv_row_stride + kh_off;
            *(threadgroup half4 *)(my_q + r * 16u + c4) = *(device const half4 *)(v_row + d * 8u + c4);
          } else {
            *(threadgroup half4 *)(my_q + r * 16u + c4) = half4(0.0h);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0u; sub < 2u; ++sub) {
          simdgroup_half8x8 v_0, v_1, v_2, v_3;
          simdgroup_load(v_0, my_q + 0u * 16u + sub * 8u, 16u, ulong2(0, 0), false);
          simdgroup_load(v_1, my_q + 8u * 16u + sub * 8u, 16u, ulong2(0, 0), false);
          simdgroup_load(v_2, my_q + 16u * 16u + sub * 8u, 16u, ulong2(0, 0), false);
          simdgroup_load(v_3, my_q + 24u * 16u + sub * 8u, 16u, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(o_acc[d + sub], p0, v_0, o_acc[d + sub]);
          simdgroup_multiply_accumulate(o_acc[d + sub], p1, v_1, o_acc[d + sub]);
          simdgroup_multiply_accumulate(o_acc[d + sub], p2, v_2, o_acc[d + sub]);
          simdgroup_multiply_accumulate(o_acc[d + sub], p3, v_3, o_acc[d + sub]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Publish inverse softmax normalizers across D-splits.
  if (lane == 0u) {
    for (uint ri = 0u; ri < kRowsPerD; ++ri) {
      const uint r_glob = sg_q * 8u + sg_d * kRowsPerD + ri;
      const uint t = q0 + r_glob;
      tg_inv_l[r_glob] = (t < p.m) ? precise::divide(1.0f, l_sum[ri]) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Epilogue: normalize by 1/l_sum, apply optional sigmoid gate, and write `out`.
  const bool has_gate = (p.flags & kFlagGate) != 0u;
  const uint r_el = lane >> 2u;
  const uint c_el = (lane & 3u) * 2u;
  const uint t_row = q0 + sg_q * 8u + r_el;
  const bool row_valid = (t_row < p.m);
  const float inv_l = tg_inv_l[sg_q * 8u + r_el];
  const size_t out_row_base = (size_t(t_row) * size_t(p.n_head) + size_t(h)) * size_t(HD);
  const size_t gate_row_base =
      size_t(t_row) * size_t(p.ld) + size_t(h) * 2u * size_t(HD) + size_t(HD);

  for (uint d = 0u; d < kDTiles; ++d) {
    simdgroup_store(o_acc[d], my_s, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid) {
      for (uint k = 0u; k < 2u; ++k) {
        const uint col = d_off + d * 8u + c_el + k;
        float res = my_s[r_el * 8u + c_el + k] * inv_l;
        if (has_gate) {
          const float g = proj[gate_row_base + size_t(col)];
          res *= precise::divide(1.0f, 1.0f + precise::exp(-g));
        }
        out[out_row_base + size_t(col)] = res;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void attn_prefill_dsplit_q16_d128(device const float *q [[buffer(0)]],
                                         device const float *proj [[buffer(1)]],
                                         device const half *k_cache [[buffer(2)]],
                                         device const half *v_cache [[buffer(3)]],
                                         device const int *kv_len [[buffer(4)]],
                                         device const float *sinks [[buffer(5)]],
                                         device float *out [[buffer(6)]],
                                         constant AttnDecodeParams &p [[buffer(7)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_s[2u * 16u * 32u];
  threadgroup half tg_p[16u * 32u];
  threadgroup float tg_alpha[16u];
  threadgroup float tg_inv_l[16u];
  attn_prefill_dsplit_impl<128u, 2u, 2u>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_s,
                                         tg_p, tg_alpha, tg_inv_l, tid, gid);
}

kernel void attn_prefill_dsplit_q8_d256(device const float *q [[buffer(0)]],
                                        device const float *proj [[buffer(1)]],
                                        device const half *k_cache [[buffer(2)]],
                                        device const half *v_cache [[buffer(3)]],
                                        device const int *kv_len [[buffer(4)]],
                                        device const float *sinks [[buffer(5)]],
                                        device float *out [[buffer(6)]],
                                        constant AttnDecodeParams &p [[buffer(7)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_s[4u * 8u * 32u];
  threadgroup half tg_p[8u * 32u];
  threadgroup float tg_alpha[8u];
  threadgroup float tg_inv_l[8u];
  attn_prefill_dsplit_impl<256u, 1u, 4u>(q, proj, k_cache, v_cache, kv_len, sinks, out, p, tg_s,
                                         tg_p, tg_alpha, tg_inv_l, tid, gid);
}
