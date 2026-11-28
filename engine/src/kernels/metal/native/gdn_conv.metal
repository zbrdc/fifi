// DeltaNet causal depthwise 1-D convolution (kernel 4) with SiLU activation over m strided rows
// proj[m][ld]. State is planar f32 [3][channels], oldest input at row 0, updated in place.
// Weights are f32 [channels][4], tap 0 multiplying the oldest input.
//
// One thread per channel keeps (s0, s1, s2) in registers across all m tokens and stores the final
// three history samples once, so a chunk of m tokens is bit-identical to m single-token steps.

#include <metal_stdlib>
using namespace metal;

struct GdnConvParams {
  uint m;
  uint channels;
  uint ld;
  uint _pad;
};

kernel void gdn_conv(device const float *proj [[buffer(0)]],
                     device const float *weights [[buffer(1)]],
                     device float *state [[buffer(2)]],
                     device float *out [[buffer(3)]],
                     constant GdnConvParams &p [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
  const uint c = gid;
  if (c >= p.channels) return;

  const size_t ch = size_t(p.channels);
  const float w0 = weights[size_t(c) * 4u + 0u];
  const float w1 = weights[size_t(c) * 4u + 1u];
  const float w2 = weights[size_t(c) * 4u + 2u];
  const float w3 = weights[size_t(c) * 4u + 3u];

  float s0 = state[0u * ch + size_t(c)];
  float s1 = state[1u * ch + size_t(c)];
  float s2 = state[2u * ch + size_t(c)];

  for (uint t = 0u; t < p.m; ++t) {
    const float x = proj[size_t(t) * size_t(p.ld) + size_t(c)];
    const float sum = fma(w3, x, fma(w2, s2, fma(w1, s1, w0 * s0)));
    const float y = precise::divide(sum, 1.0f + precise::exp(-sum));
    out[size_t(t) * ch + size_t(c)] = y;
    s0 = s1;
    s1 = s2;
    s2 = x;
  }

  state[0u * ch + size_t(c)] = s0;
  state[1u * ch + size_t(c)] = s1;
  state[2u * ch + size_t(c)] = s2;
}
