// Block indexer and scorer for QSA sparse attention on Metal.
//
// Mirrors `kernels/cuda/native/resident/qsa_index.{h,cu}` for both F32 and packed Int8G32 pooled
// keys. Uses fixed 256-thread threadgroups striding over `dim` (32..=1024, multiples of 32),
// dynamic threadgroup memory for `qsa_score*` queries (up to 32 KiB), byte-wise LE FP16 scales
// for Int8G32 (alignment-safe at odd strides such as 34 B for dim=32), and two-float Cody-Waite
// RoPE phase reduction (avoiding fp64 in MSL).

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256u;
constant constexpr uint kWarps = kThreads / 32u;
constant constexpr uint kMaxDim = 1024u;
constant constexpr uint kScoreWarps = kThreads / 32u;
constant constexpr uint kInt8Group = 32u;
constant constexpr int kStatusBits = 4;

constant constexpr uint kFlagHasPos = 1u;
constant constexpr uint kFlagHasStatus = 2u;
constant constexpr uint kFlagHasInvFreq = 4u;

struct QsaIndexParams {
  uint m;
  uint ld;
  uint col_off;
  uint heads;
  uint dim;
  uint rotary_dim;
  uint ratio;
  uint cap_blocks;
  int pos0;
  uint flags;
  float theta;
  float eps;
};

struct QsaScoreParams {
  uint heads;
  uint dim;
  uint ratio;
  uint cap_blocks;
  int pos0;
  uint m;
  uint flags;
  uint pad;
};

static inline bool position_ok(device const int *pos_buf,
                               int pos0,
                               uint flags,
                               uint m,
                               uint ratio,
                               uint cap_blocks,
                               thread int &first) {
  first = ((flags & kFlagHasPos) != 0u) ? pos_buf[0] : pos0;
  return first >= 0 && ulong(first) + ulong(m) <= ulong(cap_blocks) * ulong(ratio);
}

static inline float block_sum_into(float v, uint tid, threadgroup float *part) {
  v = simd_sum(v);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  if (lane == 0u) {
    part[warp] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float w = lane < kWarps ? part[lane] : 0.0f;
  const float total = simd_sum(w);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

static inline float fmax_nan(float a, float b) {
  const float m = fmax(a, b);
  const float n = isnan(b) ? b : m;
  return isnan(a) ? a : n;
}

static inline float warp_max_nan(float v) {
  for (ushort mask = ushort(16); mask != 0u; mask >>= 1u) {
    v = fmax_nan(v, simd_shuffle_xor(v, mask));
  }
  return v;
}

static inline float load_f16(device const uchar *base, size_t idx) {
  device const uchar *p = base + idx * 2u;
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  return float(as_type<half>(bits));
}

static inline float rope_apply(uint d,
                               uint rotary_dim,
                               float theta,
                               device const float *inv_freq,
                               uint flags,
                               ulong at,
                               threadgroup const float *x) {
  if (d >= rotary_dim) {
    return x[d];
  }
  const uint half_rot = rotary_dim >> 1u;
  const bool first_half = d < half_rot;
  const uint pair = first_half ? d : (d - half_rot);
  const float freq = ((flags & kFlagHasInvFreq) != 0u)
                         ? inv_freq[pair]
                         : precise::exp(-precise::divide(float(2u * pair), float(rotary_dim)) *
                                        precise::log(theta));
  const float p_f = float(at);
  const float hi = p_f * freq;
  const float lo = fma(p_f, freq, -hi);
  const float k = rint(hi * 0.15915494309189535f);
  const float angle = fma(-k, -1.7484556e-7f, fma(-k, 6.2831854820251465f, hi) + lo);
  const float cs = precise::cos(angle);
  const float sn = precise::sin(angle);
  const float x0 = x[pair];
  const float x1 = x[pair + half_rot];
  return first_half ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
}

static inline void norm_into(float sum_sq,
                             device const float *norm_w,
                             constant QsaIndexParams &p,
                             threadgroup float *x,
                             threadgroup float *part,
                             uint tid) {
  const float mean = precise::divide(block_sum_into(sum_sq, tid, part), float(p.dim));
  const float denom = precise::sqrt(mean + p.eps);
  for (uint d = tid; d < p.dim; d += kThreads) {
    x[d] = precise::divide(x[d] * (1.0f + norm_w[d]), denom);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void qsa_key_impl(device const float *proj,
                                device const float *k_norm,
                                device float *ring,
                                device uchar *keys_raw,
                                device const int *pos_buf,
                                device atomic_int *status,
                                device const float *inv_freq,
                                constant QsaIndexParams &p,
                                threadgroup float *x,
                                threadgroup float *part,
                                uint blk_idx,
                                uint tid,
                                bool int8g32) {
  (void)status;
  int first = 0;
  if (!position_ok(pos_buf, p.pos0, p.flags, p.m, p.ratio, p.cap_blocks, first)) {
    return;
  }
  const ulong b = ulong(first) / ulong(p.ratio) + ulong(blk_idx);
  if ((b + 1ul) * ulong(p.ratio) > ulong(first) + ulong(p.m)) {
    return;
  }
  const size_t key_col = size_t(p.col_off) + size_t(p.heads) * size_t(p.dim);
  float sum_sq = 0.0f;
  for (uint d = tid; d < p.dim; d += kThreads) {
    float pooled = 0.0f;
    for (uint r = 0u; r < p.ratio; ++r) {
      const ulong pos_r = b * ulong(p.ratio) + ulong(r);
      const float raw =
          (pos_r >= ulong(first))
              ? proj[size_t(pos_r - ulong(first)) * size_t(p.ld) + key_col + d]
              : ring[size_t(pos_r % ulong(p.ratio)) * size_t(p.dim) + d];
      pooled += precise::divide(raw, float(p.ratio));
    }
    x[d] = pooled;
    sum_sq += pooled * pooled;
  }
  norm_into(sum_sq, k_norm, p, x, part, tid);

  const ulong at = b * ulong(p.ratio);
  if (!int8g32) {
    device float *out = ((device float *)keys_raw) + size_t(b) * size_t(p.dim);
    for (uint d = tid; d < p.dim; d += kThreads) {
      out[d] = rope_apply(d, p.rotary_dim, p.theta, inv_freq, p.flags, at, x);
    }
    return;
  }

  const size_t stride = size_t(p.dim) + size_t(p.dim >> 5u) * 2u;
  device uchar *rec = keys_raw + size_t(b) * stride;
  for (uint d = tid; d < p.dim; d += kThreads) {
    const float val = rope_apply(d, p.rotary_dim, p.theta, inv_freq, p.flags, at, x);
    const float amax = warp_max_nan(fabs(val));
    const ushort s_bits = as_type<ushort>(half(precise::divide(amax, 127.0f)));
    const float s_stored = float(as_type<half>(s_bits));
    int q = 0;
    if (s_stored != 0.0f && !isnan(s_stored) && !isinf(s_stored) && !isnan(val)) {
      q = int(clamp(rint(precise::divide(val, s_stored)), -127.0f, 127.0f));
    }
    ((device char *)rec)[d] = char(q);
    if ((d & 31u) == 0u) {
      device uchar *sp = rec + p.dim + (d >> 5u) * 2u;
      sp[0] = uchar(s_bits & 0xffu);
      sp[1] = uchar((s_bits >> 8u) & 0xffu);
    }
  }
}

kernel void qsa_query(device const float *proj [[buffer(0)]],
                      device const float *q_norm [[buffer(1)]],
                      device const float *k_norm [[buffer(2)]],
                      device float *queries [[buffer(3)]],
                      device float *ring [[buffer(4)]],
                      device uchar *keys_raw [[buffer(5)]],
                      device const int *pos_buf [[buffer(6)]],
                      device atomic_int *status [[buffer(7)]],
                      device const float *inv_freq [[buffer(8)]],
                      constant QsaIndexParams &p [[buffer(9)]],
                      uint3 tg_id [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  (void)k_norm;
  (void)ring;
  (void)keys_raw;
  threadgroup float x[kMaxDim];
  threadgroup float part[kWarps];
  const uint h = tg_id.y;
  const uint t = tg_id.z;
  if (h >= p.heads || t >= p.m) {
    return;
  }
  int first = 0;
  device float *out = queries + (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.dim);
  if (!position_ok(pos_buf, p.pos0, p.flags, p.m, p.ratio, p.cap_blocks, first)) {
    if (((p.flags & kFlagHasStatus) != 0u) && h == 0u && t == 0u && tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusBits, memory_order_relaxed);
    }
    for (uint d = tid; d < p.dim; d += kThreads) {
      out[d] = as_type<float>(0x7fc00000u);
    }
    return;
  }
  const size_t base = size_t(t) * size_t(p.ld) + size_t(p.col_off) + size_t(h) * size_t(p.dim);
  float sum_sq = 0.0f;
  for (uint d = tid; d < p.dim; d += kThreads) {
    const float v = proj[base + d];
    x[d] = v;
    sum_sq += v * v;
  }
  norm_into(sum_sq, q_norm, p, x, part, tid);
  const ulong at = ulong(first) + ulong(t);
  for (uint d = tid; d < p.dim; d += kThreads) {
    out[d] = rope_apply(d, p.rotary_dim, p.theta, inv_freq, p.flags, at, x);
  }
}

kernel void qsa_key(device const float *proj [[buffer(0)]],
                    device const float *q_norm [[buffer(1)]],
                    device const float *k_norm [[buffer(2)]],
                    device float *queries [[buffer(3)]],
                    device float *ring [[buffer(4)]],
                    device uchar *keys_raw [[buffer(5)]],
                    device const int *pos_buf [[buffer(6)]],
                    device atomic_int *status [[buffer(7)]],
                    device const float *inv_freq [[buffer(8)]],
                    constant QsaIndexParams &p [[buffer(9)]],
                    uint3 tg_id [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  (void)q_norm;
  (void)queries;
  threadgroup float x[kMaxDim];
  threadgroup float part[kWarps];
  qsa_key_impl(
      proj, k_norm, ring, keys_raw, pos_buf, status, inv_freq, p, x, part, tg_id.y, tid, false);
}

kernel void qsa_key_int8g32(device const float *proj [[buffer(0)]],
                            device const float *q_norm [[buffer(1)]],
                            device const float *k_norm [[buffer(2)]],
                            device float *queries [[buffer(3)]],
                            device float *ring [[buffer(4)]],
                            device uchar *keys_raw [[buffer(5)]],
                            device const int *pos_buf [[buffer(6)]],
                            device atomic_int *status [[buffer(7)]],
                            device const float *inv_freq [[buffer(8)]],
                            constant QsaIndexParams &p [[buffer(9)]],
                            uint3 tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  (void)q_norm;
  (void)queries;
  threadgroup float x[kMaxDim];
  threadgroup float part[kWarps];
  qsa_key_impl(
      proj, k_norm, ring, keys_raw, pos_buf, status, inv_freq, p, x, part, tg_id.y, tid, true);
}

kernel void qsa_ring(device const float *proj [[buffer(0)]],
                     device const float *q_norm [[buffer(1)]],
                     device const float *k_norm [[buffer(2)]],
                     device float *queries [[buffer(3)]],
                     device float *ring [[buffer(4)]],
                     device uchar *keys_raw [[buffer(5)]],
                     device const int *pos_buf [[buffer(6)]],
                     device atomic_int *status [[buffer(7)]],
                     device const float *inv_freq [[buffer(8)]],
                     constant QsaIndexParams &p [[buffer(9)]],
                     uint tid [[thread_index_in_threadgroup]]) {
  (void)q_norm;
  (void)k_norm;
  (void)queries;
  (void)keys_raw;
  (void)status;
  (void)inv_freq;
  int first = 0;
  if (!position_ok(pos_buf, p.pos0, p.flags, p.m, p.ratio, p.cap_blocks, first)) {
    return;
  }
  const size_t key_col = size_t(p.col_off) + size_t(p.heads) * size_t(p.dim);
  const uint lo = p.m > p.ratio ? p.m - p.ratio : 0u;
  for (uint t = lo; t < p.m; ++t) {
    const size_t dst_row = size_t((ulong(first) + ulong(t)) % ulong(p.ratio)) * size_t(p.dim);
    const size_t src_row = size_t(t) * size_t(p.ld) + key_col;
    for (uint d = tid; d < p.dim; d += kThreads) {
      ring[dst_row + d] = proj[src_row + d];
    }
  }
}

kernel void qsa_score(device const float *queries_all [[buffer(0)]],
                      device const uchar *keys_raw [[buffer(1)]],
                      device float *scores_all [[buffer(2)]],
                      device const int *pos_buf [[buffer(3)]],
                      device atomic_int *status [[buffer(4)]],
                      constant QsaScoreParams &p [[buffer(5)]],
                      threadgroup float *q [[threadgroup(0)]],
                      uint3 tg_id [[threadgroup_position_in_grid]],
                      uint3 ntg [[threadgroups_per_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tg_id.z;
  const uint bx = tg_id.y;
  if (tok >= p.m) {
    return;
  }
  int first = 0;
  if (!position_ok(pos_buf, p.pos0, p.flags, p.m, p.ratio, p.cap_blocks, first)) {
    if (((p.flags & kFlagHasStatus) != 0u) && bx == 0u && tok == 0u && tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusBits, memory_order_relaxed);
    }
    return;
  }
  const ulong blocks = (ulong(first) + ulong(tok) + 1ul) / ulong(p.ratio);
  if (ulong(bx) * ulong(kScoreWarps) >= blocks) {
    return;
  }
  const uint q_len = p.heads * p.dim;
  device const float *queries = queries_all + size_t(tok) * size_t(q_len);
  device float *scores = scores_all + size_t(tok) * size_t(p.cap_blocks);
  for (uint i = tid; i < q_len; i += kThreads) {
    q[i] = queries[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *keys = (device const float *)keys_raw;
  const uint lane = tid & 31u;
  const ulong stride = ulong(ntg.y) * ulong(kScoreWarps);
  for (ulong b = ulong(bx) * ulong(kScoreWarps) + ulong(tid >> 5u); b < blocks; b += stride) {
    device const float *k = keys + size_t(b) * size_t(p.dim);
    float total = 0.0f;
    for (uint h = 0u; h < p.heads; ++h) {
      float dot = 0.0f;
      for (uint j = lane; j < p.dim; j += 32u) {
        dot += q[h * p.dim + j] * k[j];
      }
      dot = simd_sum(dot);
      total += fmax(dot, 0.0f);
    }
    if (lane == 0u) {
      scores[b] = total;
    }
  }
}

kernel void qsa_score_int8g32(device const float *queries_all [[buffer(0)]],
                              device const uchar *keys_raw [[buffer(1)]],
                              device float *scores_all [[buffer(2)]],
                              device const int *pos_buf [[buffer(3)]],
                              device atomic_int *status [[buffer(4)]],
                              constant QsaScoreParams &p [[buffer(5)]],
                              threadgroup float *q [[threadgroup(0)]],
                              uint3 tg_id [[threadgroup_position_in_grid]],
                              uint3 ntg [[threadgroups_per_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tg_id.z;
  const uint bx = tg_id.y;
  if (tok >= p.m) {
    return;
  }
  int first = 0;
  if (!position_ok(pos_buf, p.pos0, p.flags, p.m, p.ratio, p.cap_blocks, first)) {
    if (((p.flags & kFlagHasStatus) != 0u) && bx == 0u && tok == 0u && tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusBits, memory_order_relaxed);
    }
    return;
  }
  const ulong blocks = (ulong(first) + ulong(tok) + 1ul) / ulong(p.ratio);
  if (ulong(bx) * ulong(kScoreWarps) >= blocks) {
    return;
  }
  const uint q_len = p.heads * p.dim;
  device const float *queries = queries_all + size_t(tok) * size_t(q_len);
  device float *scores = scores_all + size_t(tok) * size_t(p.cap_blocks);
  for (uint i = tid; i < q_len; i += kThreads) {
    q[i] = queries[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint groups = p.dim / kInt8Group;
  const size_t rec_bytes = size_t(p.dim) + size_t(groups) * 2u;
  const uint lane = tid & 31u;
  const ulong stride = ulong(ntg.y) * ulong(kScoreWarps);
  for (ulong b = ulong(bx) * ulong(kScoreWarps) + ulong(tid >> 5u); b < blocks; b += stride) {
    device const uchar *rec = keys_raw + size_t(b) * rec_bytes;
    device const char *codes = (device const char *)rec;
    device const uchar *scales = rec + p.dim;
    float total = 0.0f;
    for (uint h = 0u; h < p.heads; ++h) {
      float dot = 0.0f;
      for (uint g = 0u; g < groups; ++g) {
        const float s = load_f16(scales, g);
        const float kv = float(codes[g * kInt8Group + lane]) * s;
        dot += q[h * p.dim + g * kInt8Group + lane] * kv;
      }
      dot = simd_sum(dot);
      total += fmax(dot, 0.0f);
    }
    if (lane == 0u) {
      scores[b] = total;
    }
  }
}
