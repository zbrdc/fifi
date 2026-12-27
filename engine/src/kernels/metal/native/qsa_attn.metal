// Sparse decode/prefill attention for QSA on Metal.
//
// Mirrors `kernels/cuda/native/resident/qsa_attn.{h,cu}` for both FP16 and F32 KV caches.
// Stages 16 FP16 rows (16,452 B) or 8 F32 rows (16,420 B) per threadgroup to stay well under
// Metal's 32 KiB threadgroup memory limit, caps split threadgroups at min(group, 8) * 32 <= 256
// threads with barrier-safe multi-pass looping for groups > 8, and uses stable sigmoid gating.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kHead = 256u;
constant constexpr uint kLaneDims = kHead / 32u;
constant constexpr uint kTileF16 = 16u;
constant constexpr uint kTileF32 = 8u;
constant constexpr uint kPartStride = kHead + 2u;
constant constexpr int kStatusBits = 4;
constant constexpr uint kFlagHasPos = 1u;
constant constexpr uint kFlagHasStatus = 2u;

struct QsaAttnParams {
  uint ld;
  uint n_head;
  uint n_kv;
  uint rows;
  uint ratio;
  uint budget;
  uint splits;
  int pos0;
  uint m;
  uint flags;
  float scale;
  uint pad;
};

struct Window {
  bool ok;
  uint blocks;
  uint take;
  uint count;
  device const int *chosen;
};

static inline float stable_sigmoid(float x) {
  if (x >= 0.0f) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
  }
  const float e = precise::exp(x);
  return precise::divide(e, 1.0f + e);
}

static inline Window window_of(constant QsaAttnParams &p,
                               device const int *chosen_all,
                               device const int *pos_buf,
                               uint t) {
  const int first = ((p.flags & kFlagHasPos) != 0u) ? pos_buf[0] : p.pos0;
  Window w;
  w.ok = first >= 0 && ulong(first) + ulong(p.m) <= ulong(p.rows);
  w.blocks = 0u;
  w.take = 0u;
  w.count = 0u;
  w.chosen = chosen_all + size_t(t) * size_t(p.budget);
  if (!w.ok) {
    return w;
  }
  const ulong pos_t = ulong(first) + ulong(t);
  w.blocks = uint((pos_t + 1ul) / ulong(p.ratio));
  w.take = w.blocks < p.budget ? w.blocks : p.budget;
  w.count = w.take * p.ratio + uint(pos_t + 1ul - ulong(w.blocks) * ulong(p.ratio));
  return w;
}

static inline int row_of(constant QsaAttnParams &p, thread const Window &w, uint j) {
  const uint chosen_end = w.take * p.ratio;
  if (j >= chosen_end) {
    return int(w.blocks * p.ratio + (j - chosen_end));
  }
  const int b = w.chosen[j / p.ratio];
  if (b >= 0 && uint(b) < w.blocks) {
    return int(uint(b) * p.ratio + (j % p.ratio));
  }
  return -1;
}

template <typename T>
static inline void stage_tile(device const T *k_cache,
                              device const T *v_cache,
                              constant QsaAttnParams &p,
                              thread const Window &w,
                              uint g,
                              uint t0,
                              uint n,
                              uint tid,
                              uint tg_threads,
                              threadgroup T *s_k,
                              threadgroup T *s_v,
                              threadgroup int *s_rows,
                              threadgroup int &s_bad) {
  if (tid < n) {
    const int r = row_of(p, w, t0 + tid);
    if (r < 0) {
      s_bad = 1;
    }
    s_rows[tid] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = n * kHead;
  for (uint i = tid; i < total; i += tg_threads) {
    const uint entry = i / kHead;
    const uint d = i - entry * kHead;
    const int r = s_rows[entry];
    if (r < 0) {
      s_k[i] = T(0);
      s_v[i] = T(0);
    } else {
      const size_t src = (size_t(uint(r)) * size_t(p.n_kv) + size_t(g)) * size_t(kHead) + size_t(d);
      s_k[i] = k_cache[src];
      s_v[i] = v_cache[src];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T, uint Rows>
static inline void qsa_attn_split_impl(device const float *q_all,
                                       device const T *k_cache,
                                       device const T *v_cache,
                                       device const int *chosen_all,
                                       device const int *pos_buf,
                                       device float *part_all,
                                       constant QsaAttnParams &p,
                                       threadgroup T *s_k,
                                       threadgroup T *s_v,
                                       threadgroup int *s_rows,
                                       threadgroup int &s_bad,
                                       uint3 tg_id,
                                       uint tid,
                                       uint tg_threads) {
  const uint t = tg_id.z;
  const uint g = tg_id.y / p.splits;
  const uint split = tg_id.y % p.splits;
  if (t >= p.m || g >= p.n_kv) {
    return;
  }
  const Window w = window_of(p, chosen_all, pos_buf, t);
  if (!w.ok) {
    return;
  }
  const uint group = p.n_head / p.n_kv;
  const uint warps_per_tg = tg_threads >> 5u;
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint per = (w.count + p.splits - 1u) / p.splits;
  const uint lo = split * per;
  const uint hi = (lo + per < w.count) ? (lo + per) : w.count;
  const uint passes = (group + warps_per_tg - 1u) / warps_per_tg;

  for (uint pass = 0u; pass < passes; ++pass) {
    const uint local_h = pass * warps_per_tg + warp;
    const bool active = local_h < group;
    const uint h = g * group + (active ? local_h : 0u);
    const size_t th = size_t(t) * size_t(p.n_head) + size_t(h);

    float q[kLaneDims];
    float acc[kLaneDims];
    for (uint i = 0u; i < kLaneDims; ++i) {
      q[i] = active ? q_all[th * size_t(kHead) + lane * kLaneDims + i] : 0.0f;
      acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    if (tid == 0u) {
      s_bad = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = lo; t0 < hi; t0 += Rows) {
      const uint n = (hi - t0 < Rows) ? (hi - t0) : Rows;
      stage_tile<T>(
          k_cache, v_cache, p, w, g, t0, n, tid, tg_threads, s_k, s_v, s_rows, s_bad);
      if (active) {
        for (uint j = 0u; j < n; ++j) {
          if (s_rows[j] < 0) {
            continue;
          }
          const uint base = j * kHead + lane * kLaneDims;
          float dot = 0.0f;
          for (uint i = 0u; i < kLaneDims; ++i) {
            dot += q[i] * float(s_k[base + i]);
          }
          const float score = simd_sum(dot) * p.scale;
          const float m_new = fmax(m, score);
          const float carry = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
          const float e = (score == -INFINITY) ? 0.0f : precise::exp(score - m_new);
          l = l * carry + e;
          for (uint i = 0u; i < kLaneDims; ++i) {
            acc[i] = acc[i] * carry + e * float(s_v[base + i]);
          }
          m = m_new;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
      device float *part = part_all + (th * size_t(p.splits) + size_t(split)) * size_t(kPartStride);
      if (lane == 0u) {
        part[0] = (s_bad != 0) ? as_type<float>(0x7fc00000u) : m;
        part[1] = l;
      }
      for (uint i = 0u; i < kLaneDims; ++i) {
        part[2u + lane * kLaneDims + i] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void qsa_attn_split_f16(device const float *q_all [[buffer(0)]],
                               device const half *k_cache [[buffer(1)]],
                               device const half *v_cache [[buffer(2)]],
                               device const int *chosen_all [[buffer(3)]],
                               device const int *pos_buf [[buffer(4)]],
                               device float *part_all [[buffer(5)]],
                               constant QsaAttnParams &p [[buffer(6)]],
                               uint3 tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 tpg [[threads_per_threadgroup]]) {
  threadgroup half s_k[kTileF16 * kHead];
  threadgroup half s_v[kTileF16 * kHead];
  threadgroup int s_rows[kTileF16];
  threadgroup int s_bad;
  qsa_attn_split_impl<half, kTileF16>(
      q_all, k_cache, v_cache, chosen_all, pos_buf, part_all, p, s_k, s_v, s_rows, s_bad, tg_id,
      tid, tpg.x);
}

kernel void qsa_attn_split_f32(device const float *q_all [[buffer(0)]],
                               device const float *k_cache [[buffer(1)]],
                               device const float *v_cache [[buffer(2)]],
                               device const int *chosen_all [[buffer(3)]],
                               device const int *pos_buf [[buffer(4)]],
                               device float *part_all [[buffer(5)]],
                               constant QsaAttnParams &p [[buffer(6)]],
                               uint3 tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 tpg [[threads_per_threadgroup]]) {
  threadgroup float s_k[kTileF32 * kHead];
  threadgroup float s_v[kTileF32 * kHead];
  threadgroup int s_rows[kTileF32];
  threadgroup int s_bad;
  qsa_attn_split_impl<float, kTileF32>(
      q_all, k_cache, v_cache, chosen_all, pos_buf, part_all, p, s_k, s_v, s_rows, s_bad, tg_id,
      tid, tpg.x);
}

kernel void qsa_attn_combine(device const float *proj [[buffer(0)]],
                             device const int *chosen_all [[buffer(1)]],
                             device const int *pos_buf [[buffer(2)]],
                             device const float *part_all [[buffer(3)]],
                             device float *out_all [[buffer(4)]],
                             device atomic_int *status [[buffer(5)]],
                             constant QsaAttnParams &p [[buffer(6)]],
                             uint3 tg_id [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg_id.y;
  const uint t = tg_id.z;
  const uint d = tid;
  if (h >= p.n_head || t >= p.m || d >= kHead) {
    return;
  }
  const size_t th = size_t(t) * size_t(p.n_head) + size_t(h);
  const Window w = window_of(p, chosen_all, pos_buf, t);
  bool poisoned = !w.ok;
  float top = -INFINITY;
  for (uint sp = 0u; !poisoned && sp < p.splits; ++sp) {
    const float m = part_all[(th * size_t(p.splits) + size_t(sp)) * size_t(kPartStride)];
    poisoned = isnan(m);
    top = fmax(top, m);
  }
  device float *out = out_all + th * size_t(kHead) + size_t(d);
  if (poisoned) {
    *out = as_type<float>(0x7fc00000u);
    if (((p.flags & kFlagHasStatus) != 0u) && h == 0u && d == 0u) {
      atomic_fetch_or_explicit(status, kStatusBits, memory_order_relaxed);
    }
    return;
  }
  float sum = 0.0f;
  float value = 0.0f;
  for (uint sp = 0u; sp < p.splits; ++sp) {
    device const float *part = part_all + (th * size_t(p.splits) + size_t(sp)) * size_t(kPartStride);
    if (part[1] > 0.0f) {
      const float f = precise::exp(part[0] - top);
      sum += part[1] * f;
      value += part[2u + d] * f;
    }
  }
  const float gate =
      proj[size_t(t) * size_t(p.ld) + size_t(h) * 2u * size_t(kHead) + size_t(kHead) + size_t(d)];
  *out = precise::divide(value, sum) * stable_sigmoid(gate);
}
