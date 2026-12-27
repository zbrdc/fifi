// Shared resident block operations on Metal mirroring CUDA's `resident/block_ops.cu`:
//   - `hc_static_read_rows`: static hyper-connection stream collapse with optional RMSNorm.
//   - `hc_broadcast`: bit-exact broadcast of `[rows, dim]` into `[rows, streams, dim]`.
//   - `clamped_relu2`: tanh-clamped squared ReLU with NaN propagation (`clamp <= 0` unclamped).
//   - `layer_norm_rows`: arbitrary-dim affine LayerNorm at 4-byte alignment.
//   - `sigmoid_bias_route_rows`: radix-key sigmoid-bias top-k routing matching MistralLarge5.
//   - `weighted_sum_rows`: weighted reduction `out[d] = sum_r weights[r] * rows[r * dim + d]`.
//   - `vec_add`: elementwise vector sum `out[i] = a[i] + b[i]`.
//   - `rms_plain_rows`: arbitrary-dim weighted RMSNorm at 4-byte alignment.
//
// MSL lacks `fp64`, so `hc_static_read_rows` (with norm), `rms_plain_rows`, and `layer_norm_rows`
// accumulate reductions in `f32` (two-pass mean/variance for LayerNorm; consistent with `rms_norm.metal`).
// Parameter struct layouts mirror the `#[repr(C)]` definitions in `resident/block_ops.rs`.

#include <metal_stdlib>
using namespace metal;

struct HcStaticReadParams {
  uint hyper;
  uint dim;
  uint rows;
  uint has_norm;
  float eps;
};

struct ClampedRelu2Params {
  uint count;
  float clamp;
};

struct SigmoidBiasRouteParams {
  uint experts;
  uint top_k;
  uint bias_on_logits;
  uint rows;
  float routed_scale;
};

struct RmsPlainParams {
  uint dim;
  uint rows;
  float eps;
};

struct LayerNormParams {
  uint dim;
  uint rows;
  float eps;
};

struct VecAddParams {
  uint count;
};

struct WeightedSumRowsParams {
  uint count;
  uint dim;
};

struct HcBroadcastParams {
  uint rows;
  uint streams;
  uint dim;
};

constant constexpr uint kWideThreads = 256u;
constant constexpr uint kWideWarps = kWideThreads / 32u;
constant constexpr uint kRouteThreads = 128u;
constant constexpr uint kRouteWarps = kRouteThreads / 32u;

static inline float lane_sum(float v) {
  for (ushort mask = 16u; mask != 0u; mask >>= 1u) {
    v += simd_shuffle_xor(v, mask);
  }
  return v;
}

static inline float sigmoid_f(float x) {
  return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// Saturates |z| >= 10.0f so `tanh` stays free of `inf/inf` NaN (2 / (exp(20) + 1) < 2^-24).
static inline float safe_tanh(float z) {
  if (isnan(z)) return z;
  if (z >= 10.0f) return 1.0f;
  if (z <= -10.0f) return -1.0f;
  return precise::tanh(z);
}

static inline int radix_key_f32(float value) {
  const uint bits = as_type<uint>(value);
  return ((bits & 0x80000000u) != 0u) ? int(bits ^ 0x7fffffffu) : int(bits);
}

static inline bool better_route_pair(int ka, int ea, int kb, int eb) {
  if (eb < 0) return ea >= 0;
  if (ea < 0) return false;
  return ka > kb || (ka == kb && ea < eb);
}

kernel void hc_static_read_rows(device const float *streams [[buffer(0)]],
                                device const float *read_w [[buffer(1)]],
                                device const float *norm_w [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                constant HcStaticReadParams &p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  if (row >= p.rows) return;
  device const float *row_streams = streams + size_t(row) * size_t(p.hyper) * size_t(p.dim);
  device float *row_out = out + size_t(row) * size_t(p.dim);

  if (p.has_norm == 0u) {
    for (uint d = tid; d < p.dim; d += kWideThreads) {
      float acc = 0.0f;
      for (uint s = 0u; s < p.hyper; ++s) {
        acc += read_w[s] * row_streams[size_t(s) * size_t(p.dim) + size_t(d)];
      }
      row_out[d] = acc;
    }
    return;
  }

  threadgroup float partial[kWideWarps];
  float sum = 0.0f;
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    float acc = 0.0f;
    for (uint s = 0u; s < p.hyper; ++s) {
      acc += read_w[s] * row_streams[size_t(s) * size_t(p.dim) + size_t(d)];
    }
    row_out[d] = acc;
    sum += acc * acc;
  }
  const float warp_sum = lane_sum(sum);
  if ((tid & 31u) == 0u) {
    partial[tid >> 5u] = warp_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  const float inv = precise::rsqrt(precise::divide(total, float(p.dim)) + p.eps);
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    row_out[d] = (row_out[d] * inv) * norm_w[d];
  }
}

kernel void clamped_relu2(device const float *x [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant ClampedRelu2Params &p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  float v = x[i];
  if (p.clamp > 0.0f) {
    v = p.clamp * safe_tanh(precise::divide(v, p.clamp));
  }
  out[i] = (v > 0.0f || isnan(v)) ? (v * v) : 0.0f;
}

kernel void sigmoid_bias_route_rows(device const float *logits [[buffer(0)]],
                                    device const float *bias [[buffer(1)]],
                                    device int *out_ids [[buffer(2)]],
                                    device float *out_weights [[buffer(3)]],
                                    constant SigmoidBiasRouteParams &p [[buffer(4)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  if (row >= p.rows) return;
  device const float *row_logits = logits + size_t(row) * size_t(p.experts);
  device int *row_ids = out_ids + size_t(row) * size_t(p.top_k);
  device float *row_weights = out_weights + size_t(row) * size_t(p.top_k);

  threadgroup int chosen[64];
  threadgroup float chosen_scores[64];
  threadgroup int warp_k[kRouteWarps];
  threadgroup int warp_e[kRouteWarps];
  threadgroup float sh_mass;

  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  float mass = 0.0f;

  for (uint k = 0u; k < p.top_k; ++k) {
    int best_key = 0;
    int best_e = -1;
    for (uint e = tid; e < p.experts; e += kRouteThreads) {
      bool used = false;
      for (uint prev = 0u; prev < k; ++prev) {
        if (chosen[prev] == int(e)) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float l = row_logits[e];
      const float sc = sigmoid_f(l);
      float key_f = (p.bias_on_logits != 0u) ? (l + bias[e]) : (sc + bias[e]);
      if (isnan(key_f)) key_f = INFINITY;
      const int key = radix_key_f32(key_f);
      if (better_route_pair(key, int(e), best_key, best_e)) {
        best_key = key;
        best_e = int(e);
      }
    }
    for (uint o = 16u; o > 0u; o >>= 1u) {
      const int ok = simd_shuffle_down(best_key, ushort(o));
      const int oe = simd_shuffle_down(best_e, ushort(o));
      if (better_route_pair(ok, oe, best_key, best_e)) {
        best_key = ok;
        best_e = oe;
      }
    }
    if (lane == 0u) {
      warp_k[warp] = best_key;
      warp_e[warp] = best_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      int win_k = warp_k[0];
      int win_e = warp_e[0];
      for (uint w = 1u; w < kRouteWarps; ++w) {
        if (better_route_pair(warp_k[w], warp_e[w], win_k, win_e)) {
          win_k = warp_k[w];
          win_e = warp_e[w];
        }
      }
      chosen[k] = win_e;
      const float sc = sigmoid_f(row_logits[win_e]);
      chosen_scores[k] = sc;
      mass += sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    sh_mass = mass;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.top_k) {
    row_ids[tid] = chosen[tid];
    row_weights[tid] = precise::divide(chosen_scores[tid], sh_mass) * p.routed_scale;
  }
}

kernel void rms_plain_rows(device const float *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant RmsPlainParams &p [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  if (row >= p.rows) return;
  device const float *row_x = x + size_t(row) * size_t(p.dim);
  device float *row_out = out + size_t(row) * size_t(p.dim);

  threadgroup float partial[kWideWarps];
  float sum = 0.0f;
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    const float v = row_x[d];
    sum += v * v;
  }
  const float warp_sum = lane_sum(sum);
  if ((tid & 31u) == 0u) {
    partial[tid >> 5u] = warp_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  const float inv = precise::rsqrt(precise::divide(total, float(p.dim)) + p.eps);
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    row_out[d] = (row_x[d] * inv) * w[d];
  }
}

kernel void layer_norm_rows(device const float *x [[buffer(0)]],
                            device const float *w [[buffer(1)]],
                            device const float *b [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant LayerNormParams &p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  if (row >= p.rows) return;
  device const float *row_x = x + size_t(row) * size_t(p.dim);
  device float *row_out = out + size_t(row) * size_t(p.dim);

  threadgroup float partial[kWideWarps];
  float sum = 0.0f;
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    sum += row_x[d];
  }
  const float warp_sum = lane_sum(sum);
  if ((tid & 31u) == 0u) {
    partial[tid >> 5u] = warp_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  const float mean = precise::divide(total, float(p.dim));
  // Wait until every thread reads `partial` for `mean` before reusing it for variance.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    const float delta = row_x[d] - mean;
    var += delta * delta;
  }
  const float warp_var = lane_sum(var);
  if ((tid & 31u) == 0u) {
    partial[tid >> 5u] = warp_var;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total_var = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                          ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  const float inv = precise::rsqrt(precise::divide(total_var, float(p.dim)) + p.eps);
  for (uint d = tid; d < p.dim; d += kWideThreads) {
    row_out[d] = ((row_x[d] - mean) * inv) * w[d] + b[d];
  }
}

kernel void vec_add(device const float *a [[buffer(0)]],
                    device const float *b [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant VecAddParams &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  out[i] = a[i] + b[i];
}

kernel void weighted_sum_rows(device const float *rows [[buffer(0)]],
                              device const float *weights [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant WeightedSumRowsParams &p [[buffer(3)]],
                              uint d [[thread_position_in_grid]]) {
  if (d >= p.dim) return;
  float acc = 0.0f;
  for (uint r = 0u; r < p.count; ++r) {
    acc += weights[r] * rows[size_t(r) * size_t(p.dim) + size_t(d)];
  }
  out[d] = acc;
}

kernel void hc_broadcast(device const uint *src [[buffer(0)]],
                         device uint *dst [[buffer(1)]],
                         constant HcBroadcastParams &p [[buffer(2)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint3 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  const uint stream = gid.z;
  if (row >= p.rows || stream >= p.streams) return;
  device const uint *in_row = src + size_t(row) * size_t(p.dim);
  device uint *out_row = dst + (size_t(row) * size_t(p.streams) + size_t(stream)) * size_t(p.dim);
  for (uint k = tid; k < p.dim; k += kWideThreads) {
    out_row[k] = in_row[k];
  }
}
