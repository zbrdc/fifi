// Hyper-connection (four-branch gated residual) kernels for Metal.
//
// Mirrors `kernels/cuda/native/resident/hyper.{h,cu}` across F16, BF16, and Q8_0+F16 weights.
// Uses byte-wise little-endian 16-bit loads so odd 2-byte elements and 34-byte Q8_0 blocks stay
// alignment-safe. Uses Metal `precise::exp`, `precise::divide`, and `precise::sqrt`.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kNormThreads = 256u;
constant constexpr uint kNormGroups = kNormThreads / 32u;
constant constexpr uint kDownWarps = 4u;
constant constexpr uint kDownThreads = kDownWarps * 32u;
constant constexpr uint kUpWarps = 8u;
constant constexpr uint kUpThreads = kUpWarps * 32u;
constant constexpr uint kQ80Elems = 32u;
constant constexpr uint kQ80Bytes = 34u;

struct HyperNormParams {
  float eps;
  uint m;
  uint branches;
  uint hidden;
};

struct HyperDownParams {
  uint m;
  uint branches;
  uint width;
  uint rows;
};

struct HyperUpParams {
  uint m;
  uint branches;
  uint hidden;
  uint rank;
};

struct HyperApplyParams {
  uint m;
  uint branches;
  uint hidden;
  uint pad;
};

static inline float warp_sum(float v) {
  for (ushort mask = ushort(16); mask != 0; mask >>= 1u) {
    v += simd_shuffle_xor(v, mask);
  }
  return v;
}

static inline float stable_sigmoid(float x) {
  if (x >= 0.0f) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
  }
  const float e = precise::exp(x);
  return precise::divide(e, 1.0f + e);
}

static inline float load_f16(device const uchar *base, size_t idx) {
  device const uchar *p = base + idx * 2u;
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  return float(as_type<half>(bits));
}

static inline float load_bf16(device const uchar *base, size_t idx) {
  device const uchar *p = base + idx * 2u;
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  return as_type<float>(uint(bits) << 16u);
}

static inline float load_q80(device const uchar *base, size_t idx) {
  const size_t blk = idx >> 5u;
  const size_t lane = idx & (kQ80Elems - 1u);
  device const uchar *p = base + blk * kQ80Bytes;
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  const float scale = float(as_type<half>(bits));
  const char q = as_type<char>(p[2u + lane]);
  return scale * float(q);
}

static inline float reduce4(threadgroup const float *sm) {
  return (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

template <uint Dtype>
static inline float load_w(device const uchar *base, size_t idx) {
  if (Dtype == 0u) {
    return load_f16(base, idx);
  } else if (Dtype == 1u) {
    return load_bf16(base, idx);
  }
  return load_q80(base, idx);
}

template <uint Dtype>
static inline void hyper_norm_impl(device const float *x,
                                   device const uchar *norm_w,
                                   device float *normed,
                                   constant HyperNormParams &p,
                                   threadgroup float *partial,
                                   uint3 tg_id,
                                   uint tid) {
  const uint b = tg_id.y;
  const uint t = tg_id.z;
  if (b >= p.branches || t >= p.m) {
    return;
  }
  const size_t width = size_t(p.branches) * p.hidden;
  const size_t off = size_t(t) * width + size_t(b) * p.hidden;
  device const float *row = x + off;
  device float *out = normed + off;

  float sum = 0.0f;
  for (uint d = tid; d < p.hidden; d += kNormThreads) {
    const float v = row[d];
    sum += v * v;
  }
  sum = warp_sum(sum);
  if ((tid & 31u) == 0u) {
    partial[tid >> 5u] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  const float denom = precise::sqrt(precise::divide(total, float(p.hidden)) + p.eps);
  const size_t w_base = size_t(b) * p.hidden;
  for (uint d = tid; d < p.hidden; d += kNormThreads) {
    const float w = load_w<Dtype>(norm_w, w_base + d);
    out[d] = precise::divide(row[d] * (1.0f + w), denom);
  }
}

template <uint Dtype, bool IsInject>
static inline void hyper_down_impl(device const float *normed,
                                   device const uchar *weights,
                                   device float *out,
                                   constant HyperDownParams &p,
                                   threadgroup float *sm,
                                   uint3 tg_id,
                                   uint tid) {
  const uint r = tg_id.y;
  const uint t = tg_id.z;
  if (r >= p.rows || t >= p.m) {
    return;
  }
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  device const float *in = normed + size_t(t) * p.width;
  const size_t w_row = size_t(r) * p.width;
  float acc = 0.0f;
  for (uint i = lane + (warp << 5u); i < p.width; i += kDownThreads) {
    acc += load_w<Dtype>(weights, w_row + i) * in[i];
  }
  acc = warp_sum(acc);
  if (lane == 0u) {
    sm[warp] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) {
    return;
  }
  const float scaled = precise::divide(reduce4(sm), float(p.branches));
  if (IsInject) {
    out[size_t(t) * p.rows + r] = 2.0f * stable_sigmoid(scaled);
  } else {
    out[size_t(t) * p.rows + r] = scaled * stable_sigmoid(scaled);
  }
}

template <uint Dtype>
static inline void hyper_up_combine_impl(device const float *low,
                                         device const uchar *up,
                                         device const float *normed,
                                         device float *mix,
                                         device float *mixed,
                                         constant HyperUpParams &p,
                                         uint3 tg_id,
                                         uint tid) {
  const uint lane = tid & 31u;
  const uint d = tg_id.y * kUpWarps + (tid >> 5u);
  const uint t = tg_id.z;
  if (d >= p.hidden || t >= p.m) {
    return;
  }
  const size_t width = size_t(p.branches) * p.hidden;
  device const float *in_low = low + size_t(t) * p.rank;
  float combine_sum = 0.0f;
  for (uint b = 0u; b < p.branches; ++b) {
    const size_t row = size_t(b) * p.hidden + d;
    const size_t w_row = row * p.rank;
    float acc = 0.0f;
    for (uint j = lane; j < p.rank; j += 32u) {
      acc += load_w<Dtype>(up, w_row + j) * in_low[j];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
      const size_t at = size_t(t) * width + row;
      mix[at] = acc;
      combine_sum += stable_sigmoid(acc) * normed[at];
    }
  }
  if (lane == 0u) {
    mixed[size_t(t) * p.hidden + d] = precise::divide(combine_sum, float(p.branches));
  }
}

kernel void hyper_norm_f16(device const float *x [[buffer(0)]],
                           device const uchar *norm_w [[buffer(1)]],
                           device float *normed [[buffer(2)]],
                           constant HyperNormParams &p [[buffer(3)]],
                           uint3 tg_id [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float partial[kNormGroups];
  hyper_norm_impl<0u>(x, norm_w, normed, p, partial, tg_id, tid);
}

kernel void hyper_norm_bf16(device const float *x [[buffer(0)]],
                            device const uchar *norm_w [[buffer(1)]],
                            device float *normed [[buffer(2)]],
                            constant HyperNormParams &p [[buffer(3)]],
                            uint3 tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float partial[kNormGroups];
  hyper_norm_impl<1u>(x, norm_w, normed, p, partial, tg_id, tid);
}

kernel void hyper_down_f16(device const float *normed [[buffer(0)]],
                           device const uchar *down [[buffer(1)]],
                           device float *low [[buffer(2)]],
                           constant HyperDownParams &p [[buffer(3)]],
                           uint3 tg_id [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm[kDownWarps];
  hyper_down_impl<0u, false>(normed, down, low, p, sm, tg_id, tid);
}

kernel void hyper_down_bf16(device const float *normed [[buffer(0)]],
                            device const uchar *down [[buffer(1)]],
                            device float *low [[buffer(2)]],
                            constant HyperDownParams &p [[buffer(3)]],
                            uint3 tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm[kDownWarps];
  hyper_down_impl<1u, false>(normed, down, low, p, sm, tg_id, tid);
}

kernel void hyper_down_q80(device const float *normed [[buffer(0)]],
                           device const uchar *down [[buffer(1)]],
                           device float *low [[buffer(2)]],
                           constant HyperDownParams &p [[buffer(3)]],
                           uint3 tg_id [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm[kDownWarps];
  hyper_down_impl<2u, false>(normed, down, low, p, sm, tg_id, tid);
}

kernel void hyper_inject_f16(device const float *normed [[buffer(0)]],
                             device const uchar *inject [[buffer(1)]],
                             device float *gate [[buffer(2)]],
                             constant HyperDownParams &p [[buffer(3)]],
                             uint3 tg_id [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm[kDownWarps];
  hyper_down_impl<0u, true>(normed, inject, gate, p, sm, tg_id, tid);
}

kernel void hyper_inject_bf16(device const float *normed [[buffer(0)]],
                              device const uchar *inject [[buffer(1)]],
                              device float *gate [[buffer(2)]],
                              constant HyperDownParams &p [[buffer(3)]],
                              uint3 tg_id [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm[kDownWarps];
  hyper_down_impl<1u, true>(normed, inject, gate, p, sm, tg_id, tid);
}

kernel void hyper_up_combine_f16(device const float *low [[buffer(0)]],
                                 device const uchar *up [[buffer(1)]],
                                 device const float *normed [[buffer(2)]],
                                 device float *mix [[buffer(3)]],
                                 device float *mixed [[buffer(4)]],
                                 constant HyperUpParams &p [[buffer(5)]],
                                 uint3 tg_id [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  hyper_up_combine_impl<0u>(low, up, normed, mix, mixed, p, tg_id, tid);
}

kernel void hyper_up_combine_bf16(device const float *low [[buffer(0)]],
                                  device const uchar *up [[buffer(1)]],
                                  device const float *normed [[buffer(2)]],
                                  device float *mix [[buffer(3)]],
                                  device float *mixed [[buffer(4)]],
                                  constant HyperUpParams &p [[buffer(5)]],
                                  uint3 tg_id [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  hyper_up_combine_impl<1u>(low, up, normed, mix, mixed, p, tg_id, tid);
}

kernel void hyper_up_combine_q80(device const float *low [[buffer(0)]],
                                 device const uchar *up [[buffer(1)]],
                                 device const float *normed [[buffer(2)]],
                                 device float *mix [[buffer(3)]],
                                 device float *mixed [[buffer(4)]],
                                 constant HyperUpParams &p [[buffer(5)]],
                                 uint3 tg_id [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  hyper_up_combine_impl<2u>(low, up, normed, mix, mixed, p, tg_id, tid);
}

kernel void hyper_apply(device float *x [[buffer(0)]],
                        device const float *gate [[buffer(1)]],
                        device const float *block [[buffer(2)]],
                        constant HyperApplyParams &p [[buffer(3)]],
                        uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x;
  const uint t = pos.y;
  const uint width = p.branches * p.hidden;
  if (i >= width || t >= p.m) {
    return;
  }
  const uint b = i / p.hidden;
  const uint d = i - b * p.hidden;
  x[size_t(t) * width + i] += gate[size_t(t) * p.branches + b] * block[size_t(t) * p.hidden + d];
}

kernel void hyper_mix_apply(device const float *x [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            device const float *mix [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            device const float *block [[buffer(4)]],
                            constant HyperApplyParams &p [[buffer(5)]],
                            uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x;
  const uint t = pos.y;
  const uint width = p.branches * p.hidden;
  if (i >= width || t >= p.m) {
    return;
  }
  const uint b = i / p.hidden;
  const uint d = i - b * p.hidden;
  float acc = 0.0f;
  const size_t x_base = size_t(t) * width + d;
  const size_t m_base = size_t(t) * p.branches * p.branches + b;
  for (uint src = 0u; src < p.branches; ++src) {
    acc += x[x_base + size_t(src) * p.hidden] * mix[m_base + size_t(src) * p.branches];
  }
  acc += block[size_t(t) * p.hidden + d] * gate[size_t(t) * p.branches + b];
  out[size_t(t) * width + i] = acc;
}
