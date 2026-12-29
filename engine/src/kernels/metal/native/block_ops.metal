// Shared resident block operations on Metal mirroring CUDA's `resident/block_ops.cu`:
//   - `hc_static_read_rows`: static hyper-connection stream collapse with optional RMSNorm.
//   - `hc_broadcast`: bit-exact broadcast of `[rows, dim]` into `[rows, streams, dim]`.
//   - `hc_mean_rows`: per-row mean collapse of `[rows, streams, dim]` into `[rows, dim]`.
//   - `hc_read_rows`: 4-stream mixed hyper-connection read with Helmert 4x3 chart solve.
//   - `situ_rows`: SiTU gated activation with optional tanh-clamped linear branch.
//   - `gated_mul`: elementwise `x * sigmoid(g)`.
//   - `rda_pack_rows`: channel-decay RDA scan input packer.
//   - `clamped_relu2`: tanh-clamped squared ReLU with NaN propagation (`clamp <= 0` unclamped).
//   - `layer_norm_rows`: arbitrary-dim affine LayerNorm at 4-byte alignment.
//   - `sigmoid_bias_route_rows`: radix-key sigmoid-bias top-k routing matching MistralLarge5.
//   - `weighted_sum_rows`: weighted reduction `out[d] = sum_r weights[r] * rows[r * dim + d]`.
//   - `vec_add`: elementwise vector sum `out[i] = a[i] + b[i]`.
//   - `rows_add_scaled_bias`: in-place `x[r * dim + d] += scale * bias[d]`.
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

struct RowsAddScaledBiasParams {
  uint rows;
  uint dim;
  float scale;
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

struct HcMeanRowsParams {
  uint rows;
  uint streams;
  uint dim;
};

struct HcReadParams {
  uint rows;
  uint dim;
  float eps;
  float magnitude;
  uint fn_dtype;
};

struct SituRowsParams {
  uint rows;
  uint width;
  uint ld_gate;
  uint ld_up;
  uint gate_off;
  uint up_off;
  float beta;
  float linear_beta;
};

struct GatedMulParams {
  uint count;
};

struct RdaPackParams {
  uint rows;
  uint heads;
  uint head_dim;
  float lower_bound;
};

constant constexpr uint kHcStreams = 4u;
constant constexpr uint kHcMixes = 17u;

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

static inline float softplus_f(float x) {
  return (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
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

kernel void rows_add_scaled_bias(device float *x [[buffer(0)]],
                                 device const float *bias [[buffer(1)]],
                                 constant RowsAddScaledBiasParams &p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.dim || gid.y >= p.rows) return;
  x[size_t(gid.y) * size_t(p.dim) + size_t(gid.x)] += p.scale * bias[gid.x];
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

kernel void hc_mean_rows(device const float *resid [[buffer(0)]],
                         device float *out [[buffer(1)]],
                         constant HcMeanRowsParams &p [[buffer(2)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.y;
  if (row >= p.rows) return;
  device const float *inp = resid + size_t(row) * size_t(p.streams) * size_t(p.dim);
  device float *dst = out + size_t(row) * size_t(p.dim);
  const float inv = precise::divide(1.0f, float(p.streams));
  for (uint k = tid; k < p.dim; k += kWideThreads) {
    float acc = 0.0f;
    for (uint s = 0u; s < p.streams; ++s) {
      acc += inp[size_t(s) * size_t(p.dim) + size_t(k)];
    }
    dst[k] = acc * inv;
  }
}

static inline void hc_read_solve(thread const float *tot,
                                 device const float *base,
                                 device const float *scale,
                                 uint width,
                                 float eps,
                                 float magnitude,
                                 threadgroup float *s_pre,
                                 device float *post_row,
                                 device float *comb_row) {
  const float rms = precise::sqrt(precise::divide(tot[kHcMixes], float(width)) + eps);
  float mixes[kHcMixes];
  for (uint m = 0u; m < kHcMixes; ++m) {
    mixes[m] = precise::divide(tot[m], rms);
  }
  for (uint s = 0u; s < kHcStreams; ++s) {
    s_pre[s] = sigmoid_f(mixes[s] * scale[0] + base[s]);
    post_row[s] = magnitude * sigmoid_f(mixes[kHcStreams + s] * scale[1] + base[kHcStreams + s]);
  }
  float z[3][3];
  for (uint j = 0u; j < 3u; ++j) {
    for (uint q = 0u; q < 3u; ++q) {
      z[j][q] = mixes[2u * kHcStreams + j * 3u + q] * scale[2] +
                base[2u * kHcStreams + j * 3u + q];
    }
  }
  float helmert[kHcStreams][3];
  for (uint i = 0u; i < kHcStreams; ++i) {
    for (uint j = 0u; j < 3u; ++j) {
      const float v = (i <= j) ? 1.0f : ((i == j + 1u) ? -float(j + 1u) : 0.0f);
      helmert[i][j] = precise::divide(v, precise::sqrt(float((j + 1u) * (j + 2u))));
    }
  }
  float e[kHcStreams][kHcStreams];
  float rho = 0.0f;
  for (uint i = 0u; i < kHcStreams; ++i) {
    for (uint x = 0u; x < kHcStreams; ++x) {
      float acc = 0.0f;
      for (uint j = 0u; j < 3u; ++j) {
        for (uint q = 0u; q < 3u; ++q) {
          acc += helmert[x][q] * z[j][q] * helmert[i][j];
        }
      }
      e[i][x] = acc;
      const float chart = 0.5f * ((i == x) ? 1.0f : 0.0f) + 0.5f / float(kHcStreams);
      rho = fmax(rho, precise::divide(-acc, chart));
    }
  }
  rho = 1.0f + fmax(rho, 0.0f);
  const float gamma = sigmoid_f(scale[3]);
  for (uint i = 0u; i < kHcStreams; ++i) {
    for (uint x = 0u; x < kHcStreams; ++x) {
      const float ident = (i == x) ? 1.0f : 0.0f;
      const float phi = precise::divide(e[i][x], rho) + 0.5f * ident + 0.5f / float(kHcStreams);
      comb_row[i + x * kHcStreams] = ident + gamma * (phi - ident);
    }
  }
}

kernel void hc_read_rows(device const float *resid [[buffer(0)]],
                         device const ushort *fn [[buffer(1)]],
                         device const float *base [[buffer(2)]],
                         device const float *scale [[buffer(3)]],
                         device float *branch [[buffer(4)]],
                         device float *post_out [[buffer(5)]],
                         device float *comb_out [[buffer(6)]],
                         constant HcReadParams &p [[buffer(7)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 gid [[threadgroup_position_in_grid]]) {
  const uint t = gid.y;
  if (t >= p.rows) return;
  const uint width = kHcStreams * p.dim;
  device const float *inp = resid + size_t(t) * size_t(width);
  threadgroup float red[kHcMixes + 1u][kWideWarps];
  threadgroup float s_pre[kHcStreams];
  float dots[kHcMixes];
  for (uint m = 0u; m < kHcMixes; ++m) {
    dots[m] = 0.0f;
  }
  float ss = 0.0f;
  if (p.fn_dtype == 0u) {
    for (uint r = tid; r < width; r += kWideThreads) {
      const float v = inp[r];
      ss += v * v;
      for (uint m = 0u; m < kHcMixes; ++m) {
        dots[m] += float(as_type<half>(fn[size_t(m) * size_t(width) + size_t(r)])) * v;
      }
    }
  } else {
    for (uint r = tid; r < width; r += kWideThreads) {
      const float v = inp[r];
      ss += v * v;
      for (uint m = 0u; m < kHcMixes; ++m) {
        const float w = as_type<float>(uint(fn[size_t(m) * size_t(width) + size_t(r)]) << 16u);
        dots[m] += w * v;
      }
    }
  }
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  ss = lane_sum(ss);
  for (uint m = 0u; m < kHcMixes; ++m) {
    dots[m] = lane_sum(dots[m]);
  }
  if (lane == 0u) {
    red[kHcMixes][warp] = ss;
    for (uint m = 0u; m < kHcMixes; ++m) {
      red[m][warp] = dots[m];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot[kHcMixes + 1u];
    for (uint m = 0u; m <= kHcMixes; ++m) {
      float sum = 0.0f;
      for (uint w = 0u; w < kWideWarps; ++w) {
        sum += red[m][w];
      }
      tot[m] = sum;
    }
    hc_read_solve(tot,
                  base,
                  scale,
                  width,
                  p.eps,
                  p.magnitude,
                  s_pre,
                  post_out + size_t(t) * size_t(kHcStreams),
                  comb_out + size_t(t) * 16u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = tid; k < p.dim; k += kWideThreads) {
    float acc = 0.0f;
    for (uint s = 0u; s < kHcStreams; ++s) {
      acc += inp[size_t(s) * size_t(p.dim) + size_t(k)] * s_pre[s];
    }
    branch[size_t(t) * size_t(p.dim) + size_t(k)] = acc;
  }
}

kernel void situ_rows(device const float *gate [[buffer(0)]],
                      device const float *up [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant SituRowsParams &p [[buffer(3)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 gid [[threadgroup_position_in_grid]]) {
  const uint t = gid.y;
  if (t >= p.rows) return;
  device const float *g_row = gate + size_t(t) * size_t(p.ld_gate) + size_t(p.gate_off);
  device const float *u_row = up + size_t(t) * size_t(p.ld_up) + size_t(p.up_off);
  device float *y_row = out + size_t(t) * size_t(p.width);
  for (uint i = tid; i < p.width; i += kWideThreads) {
    const float g = g_row[i];
    const float u = u_row[i];
    const float act = safe_tanh(precise::divide(g, p.beta)) * p.beta * sigmoid_f(g);
    const float upq =
        (p.linear_beta > 0.0f)
            ? (safe_tanh(precise::divide(u, p.linear_beta)) * p.linear_beta)
            : u;
    y_row[i] = act * upq;
  }
}

kernel void gated_mul(device const float *x [[buffer(0)]],
                      device const float *g [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant GatedMulParams &p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  out[i] = x[i] * sigmoid_f(g[i]);
}

kernel void rda_pack_rows(device const float *g1 [[buffer(0)]],
                          device const float *dt_bias [[buffer(1)]],
                          device const float *a [[buffer(2)]],
                          device const float *beta [[buffer(3)]],
                          device const float *delta [[buffer(4)]],
                          device const float *g2 [[buffer(5)]],
                          device float *qkv [[buffer(6)]],
                          device float *decay [[buffer(7)]],
                          device float *proj [[buffer(8)]],
                          constant RdaPackParams &p [[buffer(9)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint t = gid.y;
  if (t >= p.rows) return;
  const uint w = p.heads * p.head_dim;
  const size_t row = size_t(t) * size_t(w);
  const size_t proj_row = size_t(t) * size_t(w + p.heads);
  threadgroup float fold[256];
  if (tid < p.heads) {
    const float bi = beta[size_t(t) * size_t(p.heads) + size_t(tid)];
    const float de = bi + delta[size_t(t) * size_t(p.heads) + size_t(tid)];
    fold[tid] = precise::exp(softplus_f(-bi) - softplus_f(-de));
    proj[proj_row + size_t(w) + size_t(tid)] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *v = qkv + size_t(t) * 3u * size_t(w) + 2u * size_t(w);
  for (uint i = tid; i < w; i += kWideThreads) {
    const uint h = i / p.head_dim;
    v[i] = v[i] * fold[h];
    const float raw = (g1[row + size_t(i)] + dt_bias[i]) * a[h];
    decay[row + size_t(i)] = precise::exp(p.lower_bound * sigmoid_f(-raw));
    proj[proj_row + size_t(i)] = g2[row + size_t(i)];
  }
}
