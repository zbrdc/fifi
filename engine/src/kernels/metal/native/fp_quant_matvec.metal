// Resident NVFP4 (ModelOpt E2M1 + per-16 E4M3FN scale + f32 outer) and MXFP8 (E4M3FN +
// per-32 E8M0 scale) matrix-vector product on Metal.
//
// One simdgroup (32 threads) computes one output row y[row] = outer * dot(W[row, :], x[:]).
// Supports byte offsets into the codes and scales buffers so an expert slice inside a mapped
// safetensors stack can be read zero-copy regardless of sub-word alignment.

#include <metal_stdlib>
using namespace metal;

struct FpQuantParams {
  uint rows;
  uint cols;
  uint mode;       // 0 = NVFP4 (group 16), 1 = MXFP8 (group 32)
  uint codes_off;  // byte offset inside codes buffer
  uint scales_off; // byte offset inside scales buffer
  float outer;     // f32 per-matrix outer multiplier
  uint _pad0;
  uint _pad1;
};

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float decode_e4m3(uchar code) {
  const uint exp = (uint(code) >> 3u) & 15u;
  const uint frac = uint(code) & 7u;
  float mag;
  if (exp == 0u) {
    mag = float(frac) * (1.0f / 512.0f);
  } else if (exp == 15u && frac == 7u) {
    mag = as_type<float>(0x7fc00000u);
  } else {
    mag = as_type<float>(((exp + 120u) << 23u) | (frac << 20u));
  }
  return ((code & 128u) != 0u) ? -mag : mag;
}

static inline float decode_e8m0(uchar code) {
  if (code == 255u) {
    return as_type<float>(0x7fc00000u);
  }
  const uint bits = (code == 0u) ? (1u << 22u) : (uint(code) << 23u);
  return as_type<float>(bits);
}

kernel void fp_quant_matvec(device const uchar *codes_base [[buffer(0)]],
                            device const uchar *scales_base [[buffer(1)]],
                            device const float *x [[buffer(2)]],
                            device float *y [[buffer(3)]],
                            constant FpQuantParams &p [[buffer(4)]],
                            uint lane [[thread_index_in_threadgroup]],
                            uint gid [[threadgroup_position_in_grid]]) {
  if (gid >= p.rows) return;
  device const uchar *codes = codes_base + size_t(p.codes_off);
  device const uchar *scales = scales_base + size_t(p.scales_off);
  float acc = 0.0f;

  if (p.mode == 0u) {
    // NVFP4: group size 16, 8 packed bytes + 1 E4M3FN scale per group.
    const uint n_groups = p.cols >> 4u;
    const size_t row_code_off = size_t(gid) * size_t(p.cols >> 1u);
    const size_t row_scale_off = size_t(gid) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uint x_off = g << 4u;
      float gdot = 0.0f;
      for (uint b = 0u; b < 8u; ++b) {
        const uchar packed = codes[c_off + size_t(b)];
        const float w0 = kE2M1[packed & 0x0fu];
        const float w1 = kE2M1[packed >> 4u];
        gdot = fma(w0, x[x_off + (b << 1u)], gdot);
        gdot = fma(w1, x[x_off + (b << 1u) + 1u], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  } else {
    // MXFP8: group size 32, 32 E4M3FN bytes + 1 E8M0 scale per group.
    const uint n_groups = p.cols >> 5u;
    const size_t row_code_off = size_t(gid) * size_t(p.cols);
    const size_t row_scale_off = size_t(gid) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), x[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }

  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y[gid] = sum * p.outer;
  }
}
