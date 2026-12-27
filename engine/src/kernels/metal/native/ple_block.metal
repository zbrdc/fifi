// Per-layer-embedding kernels for a decode step on Metal: IQ4_NL row decode, gated RMS
// normalization against the residual streams, and causal convolution with an in-place ring.
//
// The arithmetic mirrors `kernels/cuda/native/resident/ple_block.cu` using Metal precise divide,
// precise square root, and a branch-stable sigmoid so extreme inputs stay finite. The parameter
// struct layouts match the 12-byte little-endian buffers serialized by `resident/ple_block.rs`.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kThreads = 256u;
constant constexpr uint kGroups = kThreads / 32u;
constant constexpr uint kIq4Block = 32u;
constant constexpr uint kIq4Bytes = 18u;

// The 16 dequantization values of IQ4_NL (GGUF kvalues_iq4nl).
constant constexpr float kIq4Table[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f,
};

struct PleRowsParams {
  float scale;
  uint rows;
  uint head_dim;
};

struct PleGateParams {
  float eps;
  uint branches;
  uint hidden;
};

struct PleConvParams {
  uint width;
  uint conv_kernel;
  uint ngram;
};

static inline float block_sum(float v, threadgroup float *partial, uint t) {
  for (ushort mask = ushort(16); mask != 0; mask >>= 1u) {
    v += simd_shuffle_xor(v, mask);
  }
  if ((t & 31u) == 0u) {
    partial[t >> 5u] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

static inline float stable_sigmoid(float x) {
  if (x >= 0.0f) {
    return precise::divide(1.0f, 1.0f + exp(-x));
  }
  const float e = exp(x);
  return precise::divide(e, 1.0f + e);
}

kernel void ple_rows(device float *out [[buffer(0)]],
                     device const uchar *raw [[buffer(1)]],
                     constant PleRowsParams &p [[buffer(2)]],
                     uint2 pos [[thread_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
  const uint row = pos.y;
  if (row >= p.rows) {
    return;
  }
  const uint blocks = p.head_dim / kIq4Block;
  device const uchar *src = raw + size_t(row) * blocks * kIq4Bytes;
  device float *dst = out + size_t(row) * p.head_dim;
  for (uint i = t; i < p.head_dim; i += kThreads) {
    const uint b = i / kIq4Block;
    const uint j = i % kIq4Block;
    device const uchar *blk = src + size_t(b) * kIq4Bytes;
    const ushort bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
    const half d = as_type<half>(bits);
    const uchar q = blk[2u + (j & 15u)];
    const uint nibble = (j < 16u) ? (uint(q) & 0xfu) : (uint(q) >> 4u);
    dst[i] = float(d) * kIq4Table[nibble] * p.scale;
  }
}

kernel void ple_gate(device const float *keys [[buffer(0)]],
                     device const float *hyper [[buffer(1)]],
                     device const float *value [[buffer(2)]],
                     device const float *norm_key [[buffer(3)]],
                     device const float *norm_query [[buffer(4)]],
                     device const float *norm_conv [[buffer(5)]],
                     device float *gated [[buffer(6)]],
                     device float *normed [[buffer(7)]],
                     constant PleGateParams &p [[buffer(8)]],
                     uint2 pos [[thread_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[kGroups];
  const uint b = pos.y;
  if (b >= p.branches) {
    return;
  }
  const size_t base = size_t(b) * p.hidden;
  float sk = 0.0f;
  float sq = 0.0f;
  for (uint i = t; i < p.hidden; i += kThreads) {
    const float k = keys[base + i];
    const float q = hyper[base + i];
    sk += k * k;
    sq += q * q;
  }
  sk = block_sum(sk, partial, t);
  sq = block_sum(sq, partial, t);
  const float dk = precise::sqrt(precise::divide(sk, float(p.hidden)) + p.eps);
  const float dq = precise::sqrt(precise::divide(sq, float(p.hidden)) + p.eps);

  float dotp = 0.0f;
  for (uint i = t; i < p.hidden; i += kThreads) {
    const float kn = precise::divide(keys[base + i] * (1.0f + norm_key[base + i]), dk);
    const float qn = precise::divide(hyper[base + i] * (1.0f + norm_query[base + i]), dq);
    dotp += kn * qn;
  }
  dotp = block_sum(dotp, partial, t);
  const float d = precise::divide(dotp, precise::sqrt(float(p.hidden)));
  const float magnitude = precise::sqrt(max(abs(d), 1e-6f));
  const float shaped = (d < 0.0f) ? -magnitude : magnitude;
  const float g = stable_sigmoid(shaped);

  float sg = 0.0f;
  for (uint i = t; i < p.hidden; i += kThreads) {
    const float v = g * value[i];
    gated[base + i] = v;
    sg += v * v;
  }
  sg = block_sum(sg, partial, t);
  const float dg = precise::sqrt(precise::divide(sg, float(p.hidden)) + p.eps);
  for (uint i = t; i < p.hidden; i += kThreads) {
    normed[base + i] = precise::divide(gated[base + i] * (1.0f + norm_conv[base + i]), dg);
  }
}

kernel void ple_conv(device const float *gated [[buffer(0)]],
                     device const float *normed [[buffer(1)]],
                     device const float *conv [[buffer(2)]],
                     device float *ring [[buffer(3)]],
                     device float *out [[buffer(4)]],
                     constant PleConvParams &p [[buffer(5)]],
                     uint pos [[thread_position_in_grid]]) {
  const uint c = pos;
  if (c >= p.width) {
    return;
  }
  const uint taps = p.conv_kernel - 1u;
  const uint stride = taps * p.ngram;
  device const float *kernel_w = conv + size_t(c) * p.conv_kernel;
  device float *slot = ring + size_t(c) * stride;
  const float n = normed[c];
  float acc = kernel_w[taps] * n;
  for (uint k = 0u; k < taps; ++k) {
    acc += kernel_w[k] * slot[k * p.ngram];
  }
  out[c] = gated[c] + acc * stable_sigmoid(acc);
  for (uint i = 0u; i + 1u < stride; ++i) {
    slot[i] = slot[i + 1u];
  }
  slot[stride - 1u] = n;
}
