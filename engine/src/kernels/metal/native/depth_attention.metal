// Attention-residual depth stream on Metal: mix, seal, add, norm and bitwise copy.
// The contract mirrors CUDA's resident/depth_attention.h:
//
// State layout (f32, device memory), `width` floats per row:
//   state = [ current | sealed[0] | sealed[1] | ... | sealed[blocks - 1] ]
// A sealed row is the RMS-normalized copy of the row that was current when it was sealed.
//
// depth_attention_mix:
//   Rows in mix order: sealed[blocks - 1], ..., sealed[first_block], then the normalized
//   current row. Each row scores dot(row, query) / sqrt(width); softmax weights mix the rows
//   into `out`. When flag bit 0 is unset, `out` receives the raw current row. When flag bit 1
//   is set, `out` is RMS-normalized with `norm_eps` and scaled by `gamma`.
//
// depth_attention_seal:
//   sealed[blocks] = current * rms_scale(current), then current = next.
//
// depth_attention_add:
//   current = current + row.
//
// depth_attention_norm:
//   dst = src * rms_scale(src).
//
// depth_attention_copy:
//   Bitwise 32-bit word copy (`dst[i] = src[i]`) for mark/rewind state snapshots.
//
// Every kernel uses one threadgroup of 256 threads per state/row (except copy, one thread per
// 32-bit word). `health` is one float: left untouched when finite, or set to quiet NaN
// (0x7fc00000) if any read input or written output is non-finite.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256u;
constant constexpr uint kGroups = kThreads / 32u;
constant constexpr uint kMaxRows = 64u;
constant constexpr uint kFlagHasQuery = 1u;
constant constexpr uint kFlagHasGamma = 2u;

struct MixParams {
  uint first_block;
  uint blocks;
  uint width;
  uint stride;
  uint out_stride;
  uint flags;
  float mix_eps;
  float norm_eps;
};

struct SealParams {
  uint blocks;
  uint width;
  uint stride;
  float eps;
};

struct AddParams {
  uint width;
  uint stride;
};

struct NormParams {
  uint width;
  float eps;
};

struct CopyParams {
  uint words;
};

static inline float lane_sum(float v) {
  for (ushort mask = ushort(16); mask != 0; mask >>= 1u) {
    v += simd_shuffle_xor(v, mask);
  }
  return v;
}

static inline float lane_rms_scale(device const float *row, uint width, float eps,
                                   threadgroup float *scratch, thread int &invalid, uint t) {
  float sum = 0.0f;
  for (uint i = t; i < width; i += kThreads) {
    const float x = row[i];
    invalid |= !isfinite(x);
    sum += x * x;
  }
  const float warp_total = lane_sum(sum);
  if ((t & 31u) == 0u) scratch[t >> 5u] = warp_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((scratch[0] + scratch[1]) + (scratch[2] + scratch[3])) +
                      ((scratch[4] + scratch[5]) + (scratch[6] + scratch[7]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = precise::rsqrt(precise::divide(total, float(width)) + eps);
  invalid |= !isfinite(scale);
  return scale;
}

static inline void report(device float *health, threadgroup uint *inv, int invalid, uint t) {
  const uint any_lane = simd_any(invalid != 0) ? 1u : 0u;
  if ((t & 31u) == 0u) inv[t >> 5u] = any_lane;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    const uint any_group =
        (inv[0] | inv[1] | inv[2] | inv[3]) | (inv[4] | inv[5] | inv[6] | inv[7]);
    if (any_group != 0u) {
      health[0] = as_type<float>(0x7fc00000u);
    }
  }
}

static inline device const float *mix_row(device const float *state, uint blocks, uint rows, uint r,
                                          uint width) {
  if (r == rows - 1u) return state;
  return state + (size_t(blocks) - size_t(r)) * size_t(width);
}

kernel void depth_attention_mix(device const float *state_base [[buffer(0)]],
                                device const float *query [[buffer(1)]],
                                device const float *gamma [[buffer(2)]],
                                device float *out_base [[buffer(3)]],
                                device float *health [[buffer(4)]],
                                constant MixParams &p [[buffer(5)]],
                                uint2 pos [[thread_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kGroups];
  threadgroup float scores[kMaxRows];
  threadgroup float weights[kMaxRows];
  threadgroup float shared_mass;
  threadgroup uint inv[kGroups];

  device const float *state = state_base + size_t(pos.y) * size_t(p.stride) * size_t(p.width);
  device float *out = out_base + size_t(pos.y) * size_t(p.out_stride);
  int invalid = 0;

  if ((p.flags & kFlagHasQuery) != 0u) {
    const uint rows = p.blocks - p.first_block + 1u;
    const float current_scale = lane_rms_scale(state, p.width, p.mix_eps, scratch, invalid, t);
    const float norm = precise::rsqrt(float(p.width));
    const uint simd = t >> 5u;
    const uint lane = t & 31u;

    for (uint r = simd; r < rows; r += kGroups) {
      device const float *row = mix_row(state, p.blocks, rows, r, p.width);
      const float scale = (r == rows - 1u) ? current_scale : 1.0f;
      float sum = 0.0f;
      for (uint i = lane; i < p.width; i += 32u) {
        const float v = row[i];
        const float q = query[i];
        invalid |= !isfinite(v) || !isfinite(q);
        sum += (v * scale) * q;
      }
      const float total = lane_sum(sum);
      if (lane == 0u) scores[r] = total * norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u) {
      float peak = -INFINITY;
      for (uint r = 0u; r < rows; ++r) {
        peak = fmax(peak, scores[r]);
      }
      float mass = 0.0f;
      for (uint r = 0u; r < rows; ++r) {
        const float w = precise::exp(scores[r] - peak);
        weights[r] = w;
        mass += w;
      }
      shared_mass = mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mass = shared_mass;
    for (uint i = t; i < p.width; i += kThreads) {
      float acc = 0.0f;
      for (uint r = 0u; r < rows; ++r) {
        const float raw = mix_row(state, p.blocks, rows, r, p.width)[i];
        const float v = (r == rows - 1u) ? (raw * current_scale) : raw;
        acc += weights[r] * v;
      }
      const float value = precise::divide(acc, mass);
      out[i] = value;
      invalid |= !isfinite(value);
    }
  } else {
    for (uint i = t; i < p.width; i += kThreads) {
      const float value = state[i];
      invalid |= !isfinite(value);
      out[i] = value;
    }
  }

  if ((p.flags & kFlagHasGamma) != 0u) {
    const float scale = lane_rms_scale(out, p.width, p.norm_eps, scratch, invalid, t);
    for (uint i = t; i < p.width; i += kThreads) {
      const float g = gamma[i];
      const float value = (out[i] * scale) * g;
      out[i] = value;
      invalid |= !isfinite(g) || !isfinite(value);
    }
  }

  report(health, inv, invalid, t);
}

kernel void depth_attention_seal(device float *state_base [[buffer(0)]],
                                 device const float *next_base [[buffer(1)]],
                                 device float *health [[buffer(2)]],
                                 constant SealParams &p [[buffer(3)]],
                                 uint2 pos [[thread_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kGroups];
  threadgroup uint inv[kGroups];

  device float *state = state_base + size_t(pos.y) * size_t(p.stride) * size_t(p.width);
  device const float *next = next_base + size_t(pos.y) * size_t(p.width);
  int invalid = 0;

  const float scale = lane_rms_scale(state, p.width, p.eps, scratch, invalid, t);
  device float *sealed = state + (size_t(p.blocks) + 1u) * size_t(p.width);
  for (uint i = t; i < p.width; i += kThreads) {
    const float value = state[i] * scale;
    const float replacement = next[i];
    sealed[i] = value;
    state[i] = replacement;
    invalid |= !isfinite(value) || !isfinite(replacement);
  }

  report(health, inv, invalid, t);
}

kernel void depth_attention_add(device float *state_base [[buffer(0)]],
                                device const float *row_base [[buffer(1)]],
                                device float *health [[buffer(2)]],
                                constant AddParams &p [[buffer(3)]],
                                uint2 pos [[thread_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint inv[kGroups];

  device float *state = state_base + size_t(pos.y) * size_t(p.stride) * size_t(p.width);
  device const float *row = row_base + size_t(pos.y) * size_t(p.width);
  int invalid = 0;

  for (uint i = t; i < p.width; i += kThreads) {
    const float a = state[i];
    const float b = row[i];
    const float value = a + b;
    state[i] = value;
    invalid |= !isfinite(a) || !isfinite(b) || !isfinite(value);
  }

  report(health, inv, invalid, t);
}

kernel void depth_attention_norm(device const float *src [[buffer(0)]],
                                 device float *dst [[buffer(1)]],
                                 device float *health [[buffer(2)]],
                                 constant NormParams &p [[buffer(3)]],
                                 uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kGroups];
  threadgroup uint inv[kGroups];

  int invalid = 0;
  const float scale = lane_rms_scale(src, p.width, p.eps, scratch, invalid, t);
  for (uint i = t; i < p.width; i += kThreads) {
    const float value = src[i] * scale;
    dst[i] = value;
    invalid |= !isfinite(value);
  }

  report(health, inv, invalid, t);
}

kernel void depth_attention_copy(device const uint *src [[buffer(0)]],
                                 device uint *dst [[buffer(1)]],
                                 constant CopyParams &p [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
  if (i >= p.words) return;
  dst[i] = src[i];
}

// Fused cross-pass controller apply + RMS norm with gamma (multi-row via pos.y):
//   v[i] = (x[i] - tanh(forget[i]) * x[i]) + tanh(gain[i]) * msg[i]
//   out[i] = v[i] * rsqrt(mean(v^2) + eps) * gamma[i]
kernel void depth_attention_control_norm(device const float *x_base [[buffer(0)]],
                                         device const float *msg_base [[buffer(1)]],
                                         device const float *gain_base [[buffer(2)]],
                                         device const float *forget_base [[buffer(3)]],
                                         device const float *gamma [[buffer(4)]],
                                         device float *out_base [[buffer(5)]],
                                         device float *health [[buffer(6)]],
                                         constant NormParams &p [[buffer(7)]],
                                         uint2 pos [[thread_position_in_grid]],
                                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kGroups];
  threadgroup uint inv[kGroups];

  const size_t row_off = size_t(pos.y) * size_t(p.width);
  device const float *x = x_base + row_off;
  device const float *msg = msg_base + row_off;
  device const float *gain = gain_base + row_off;
  device const float *forget = forget_base + row_off;
  device float *out = out_base + row_off;

  int invalid = 0;
  float sum = 0.0f;
  for (uint i = t; i < p.width; i += kThreads) {
    const float xv = x[i];
    const float mv = msg[i];
    const float gv = gain[i];
    const float fv = forget[i];
    const float v = (xv - precise::tanh(fv) * xv) + precise::tanh(gv) * mv;
    out[i] = v;
    invalid |= !isfinite(xv) || !isfinite(mv) || !isfinite(gv) || !isfinite(fv) || !isfinite(v);
    sum += v * v;
  }
  const float warp_total = lane_sum(sum);
  if ((t & 31u) == 0u) scratch[t >> 5u] = warp_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((scratch[0] + scratch[1]) + (scratch[2] + scratch[3])) +
                      ((scratch[4] + scratch[5]) + (scratch[6] + scratch[7]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = precise::rsqrt(precise::divide(total, float(p.width)) + p.eps);
  invalid |= !isfinite(scale);
  for (uint i = t; i < p.width; i += kThreads) {
    const float gm = gamma[i];
    const float value = out[i] * scale * gm;
    out[i] = value;
    invalid |= !isfinite(gm) || !isfinite(value);
  }

  report(health, inv, invalid, t);
}

// Multi-row RMS norm + 2-way concatenation for controller gate input:
//   dst[pos.y * 2 * width + 0..width]       = rms_norm(src_a[pos.y * width])
//   dst[pos.y * 2 * width + width..2*width] = rms_norm(src_b[pos.y * width])
// Dispatched with grid = [kThreads, rows, 2].
kernel void depth_attention_norm_cat(device const float *src_a [[buffer(0)]],
                                     device const float *src_b [[buffer(1)]],
                                     device float *dst_base [[buffer(2)]],
                                     device float *health [[buffer(3)]],
                                     constant NormParams &p [[buffer(4)]],
                                     uint3 pos [[thread_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kGroups];
  threadgroup uint inv[kGroups];

  device const float *src =
      (pos.z == 0u ? src_a : src_b) + size_t(pos.y) * size_t(p.width);
  device float *dst =
      dst_base + (size_t(pos.y) * 2u + size_t(pos.z)) * size_t(p.width);
  int invalid = 0;
  const float scale = lane_rms_scale(src, p.width, p.eps, scratch, invalid, t);
  for (uint i = t; i < p.width; i += kThreads) {
    const float value = src[i] * scale;
    dst[i] = value;
    invalid |= !isfinite(value);
  }
  report(health, inv, invalid, t);
}
