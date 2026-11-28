// MoE combine on Metal: residual plus pick-ordered weighted down projections plus optional
// gated shared expert output, in one dispatch.
//
// Mirrors CUDA's resident/moe_combine.cu:
//   s = w[t][0] * down[t][0][j]
//   for i in 1..top_k: s = s + w[t][i] * down[t][i][j]
//   if has_shared: s = s + shared_gate[t] * shared[t][j]
//   out[t][j] = res[t][j] + s
//
// Each thread handles four consecutive columns (float4) of one token `pos.y`. `res` and `out`
// may alias identically (in-place). `flags` bit 0 selects the optional shared-expert term.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kFlagHasShared = 1u;

struct CombineParams {
  uint n;
  uint top_k;
  uint ld_down;
  uint flags;
};

kernel void moe_combine(device const float *res [[buffer(0)]],
                        device const float *down [[buffer(1)]],
                        device const float *weights [[buffer(2)]],
                        device const float *shared_gate [[buffer(3)]],
                        device const float *shared [[buffer(4)]],
                        device float *out [[buffer(5)]],
                        constant CombineParams &p [[buffer(6)]],
                        uint2 pos [[thread_position_in_grid]]) {
  const uint col = pos.x * 4u;
  if (col >= p.n) return;
  const size_t t = size_t(pos.y);
  device const float *w = weights + t * size_t(p.top_k);
  device const float *pick = down + t * size_t(p.top_k) * size_t(p.ld_down) + size_t(col);

  float4 s = w[0] * (*reinterpret_cast<device const float4 *>(pick));
  for (uint i = 1u; i < p.top_k; ++i) {
    const float4 d = *reinterpret_cast<device const float4 *>(pick + size_t(i) * size_t(p.ld_down));
    s = s + (w[i] * d);
  }
  if ((p.flags & kFlagHasShared) != 0u) {
    const float4 sh = *reinterpret_cast<device const float4 *>(shared + t * size_t(p.n) + size_t(col));
    s = s + (shared_gate[t] * sh);
  }
  const float4 r = *reinterpret_cast<device const float4 *>(res + t * size_t(p.n) + size_t(col));
  *reinterpret_cast<device float4 *>(out + t * size_t(p.n) + size_t(col)) = r + s;
}
