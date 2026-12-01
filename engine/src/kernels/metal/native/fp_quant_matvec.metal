// Resident NVFP4 (ModelOpt E2M1 + per-16 E4M3FN scale + f32 outer) and MXFP8 (E4M3FN +
// per-32 E8M0 scale) matrix-vector product on Metal.
//
// One simdgroup (32 threads) computes one output row y[row] = outer * dot(W[row, :], x[:]).
// Supports byte offsets into the codes and scales buffers so an expert slice inside a mapped
// safetensors stack can be read zero-copy regardless of sub-word alignment.

#include <metal_simdgroup_matrix>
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

struct InklingActParams {
  uint n_pairs;
  float gate_cap;
  float up_cap;
  uint _pad;
};

struct WeightedAddParams {
  uint len;
  float scale;
  uint _pad0;
  uint _pad1;
};

constant constexpr uint kFpGroups = 8u;
constant constexpr uint kMaxMoeExperts = 32u;

struct FpQuantMoeEntry {
  uint expert_id;
  float w13_outer;
  float w2_outer;
  float route_weight;
};

struct FpQuantMoeParams {
  uint n_pairs;
  uint hidden;
  uint n_used;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint _pad0;
  uint _pad1;
  FpQuantMoeEntry entries[kMaxMoeExperts];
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
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]],
                            uint gid [[threadgroup_position_in_grid]]) {
  const uint row = gid * kFpGroups + group;
  if (row >= p.rows) return;
  device const uchar *codes = codes_base + size_t(p.codes_off);
  device const uchar *scales = scales_base + size_t(p.scales_off);
  float acc = 0.0f;

  if (p.mode == 0u) {
    // NVFP4: group size 16, 8 packed bytes + 1 E4M3FN scale per group.
    const uint n_groups = p.cols >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.cols >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                         (metal::dot(w2, x2) + metal::dot(w3, x3));
      acc = fma(sc, gdot, acc);
    }
  } else {
    // MXFP8: group size 32, 32 E4M3FN bytes + 1 E8M0 scale per group.
    const uint n_groups = p.cols >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.cols);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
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
    y[row] = sum * p.outer;
  }
}

static inline float inkling_softcap(float x, float cap) {
  return cap * precise::tanh(precise::divide(x, cap));
}

kernel void fp_quant_softcap_swiglu(device const float *pairs [[buffer(0)]],
                                    device float *out [[buffer(1)]],
                                    constant InklingActParams &p [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.n_pairs) return;
  const float gate = pairs[2u * tid];
  const float up = pairs[2u * tid + 1u];
  const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  out[tid] = inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
}

kernel void fp_quant_weighted_add(device float *dst [[buffer(0)]],
                                  device const float *src [[buffer(1)]],
                                  constant WeightedAddParams &p [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
  if (tid >= p.len) return;
  dst[tid] = fma(p.scale, src[tid], dst[tid]);
}

// Fused parallel multi-expert w13 + softcap SwiGLU: grid = (ceil(n_pairs/8)*256, n_used, 1).
// Each simdgroup computes one (gate = 2*pair, up = 2*pair+1) row pair in a single pass over x.
kernel void fp_quant_moe_w13_swiglu(device const uchar *codes_base [[buffer(0)]],
                                    device const uchar *scales_base [[buffer(1)]],
                                    device const float *x [[buffer(2)]],
                                    device float *mid [[buffer(3)]],
                                    constant FpQuantMoeParams &p [[buffer(4)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint group [[simdgroup_index_in_threadgroup]],
                                    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (pair >= p.n_pairs || slot >= p.n_used) return;
  const FpQuantMoeEntry e = p.entries[slot];
  if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) {
    if (lane == 0u) {
      mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    }
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(e.expert_id) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(e.expert_id) * size_t(p.expert_scale_stride);
  const uint row_g = 2u * pair;
  const uint row_u = row_g + 1u;
  float acc_g = 0.0f;
  float acc_u = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.hidden >> 4u;
    const size_t row_cbytes = size_t(p.hidden >> 1u);
    const size_t rg_c = size_t(row_g) * row_cbytes;
    const size_t ru_c = size_t(row_u) * row_cbytes;
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const size_t goff = size_t(g) * 8u;

      {
        const float sc = decode_e4m3(scales[rg_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                           (metal::dot(w2, x2) + metal::dot(w3, x3));
        acc_g = fma(sc, gdot, acc_g);
      }
      {
        const float sc = decode_e4m3(scales[ru_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                           (metal::dot(w2, x2) + metal::dot(w3, x3));
        acc_u = fma(sc, gdot, acc_u);
      }
    }
  } else {
    const uint n_groups = p.hidden >> 5u;
    const size_t rg_c = size_t(row_g) * size_t(p.hidden);
    const size_t ru_c = size_t(row_u) * size_t(p.hidden);
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc_g = decode_e8m0(scales[rg_s + size_t(g)]);
      const float sc_u = decode_e8m0(scales[ru_s + size_t(g)]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float dg = 0.0f;
      float du = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        const float xv = x[x_off + i];
        dg = fma(decode_e4m3(codes[rg_c + goff + size_t(i)]), xv, dg);
        du = fma(decode_e4m3(codes[ru_c + goff + size_t(i)]), xv, du);
      }
      acc_g = fma(sc_g, dg, acc_g);
      acc_u = fma(sc_u, du, acc_u);
    }
  }

  const float gate = simd_sum(acc_g) * e.w13_outer;
  const float up = simd_sum(acc_u) * e.w13_outer;
  if (lane == 0u) {
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] =
        inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
  }
}

// Parallel multi-expert w2: grid = (ceil(hidden/8)*256, n_used, 1).
kernel void fp_quant_moe_w2(device const uchar *codes_base [[buffer(0)]],
                            device const uchar *scales_base [[buffer(1)]],
                            device const float *mid [[buffer(2)]],
                            device float *y_slots [[buffer(3)]],
                            constant FpQuantMoeParams &p [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]],
                            uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (row >= p.hidden || slot >= p.n_used) return;
  const FpQuantMoeEntry e = p.entries[slot];
  if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) {
    if (lane == 0u) {
      y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    }
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(e.expert_id) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(e.expert_id) * size_t(p.expert_scale_stride);
  device const float *xs = mid + size_t(slot) * size_t(p.n_pairs);
  float acc = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.n_pairs >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = xs + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                         (metal::dot(w2, x2) + metal::dot(w3, x3));
      acc = fma(sc, gdot, acc);
    }
  } else {
    const uint n_groups = p.n_pairs >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), xs[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }

  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = sum * e.w2_outer;
  }
}

// Deterministic slot-ordered weighted reduction across active experts.
kernel void fp_quant_moe_reduce(device const float *y_slots [[buffer(0)]],
                                device float *out [[buffer(1)]],
                                constant FpQuantMoeParams &p [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
  if (tid >= p.hidden) return;
  float acc = 0.0f;
  for (uint s = 0u; s < p.n_used; ++s) {
    const FpQuantMoeEntry e = p.entries[s];
    if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) continue;
    acc = fma(e.route_weight, y_slots[size_t(s) * size_t(p.hidden) + size_t(tid)], acc);
  }
  out[tid] = acc;
}

struct FpQuantMoeRoutedParams {
  uint n_pairs;
  uint hidden;
  uint n_used;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint n_experts;
  uint _pad1;
};

// Device-routed w13 + softcap SwiGLU consuming router_sigmoid ids/weights + outer tables directly.
kernel void fp_quant_moe_w13_swiglu_routed(device const uchar *codes_base [[buffer(0)]],
                                           device const uchar *scales_base [[buffer(1)]],
                                           device const float *x [[buffer(2)]],
                                           device float *mid [[buffer(3)]],
                                           device const int *ids [[buffer(4)]],
                                           device const float *weights [[buffer(5)]],
                                           device const float *w13_outer_tbl [[buffer(6)]],
                                           device const float *w2_outer_tbl [[buffer(7)]],
                                           constant FpQuantMoeRoutedParams &p [[buffer(8)]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint group [[simdgroup_index_in_threadgroup]],
                                           uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (pair >= p.n_pairs || slot >= p.n_used) return;
  const int raw_id = ids[slot];
  if (raw_id < 0 || uint(raw_id) >= p.n_experts) {
    if (lane == 0u) mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    return;
  }
  const uint eid = uint(raw_id);
  const float w13_outer = w13_outer_tbl[eid];
  const float w2_outer = w2_outer_tbl[eid];
  const float rw = weights[slot];
  if (w13_outer == 0.0f || w2_outer == 0.0f || rw == 0.0f) {
    if (lane == 0u) mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(eid) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(eid) * size_t(p.expert_scale_stride);
  const uint row_g = 2u * pair;
  const uint row_u = row_g + 1u;
  float acc_g = 0.0f;
  float acc_u = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.hidden >> 4u;
    const size_t row_cbytes = size_t(p.hidden >> 1u);
    const size_t rg_c = size_t(row_g) * row_cbytes;
    const size_t ru_c = size_t(row_u) * row_cbytes;
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const size_t goff = size_t(g) * 8u;
      {
        const float sc = decode_e4m3(scales[rg_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        acc_g = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                        (metal::dot(w2, x2) + metal::dot(w3, x3)), acc_g);
      }
      {
        const float sc = decode_e4m3(scales[ru_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        acc_u = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                        (metal::dot(w2, x2) + metal::dot(w3, x3)), acc_u);
      }
    }
  } else {
    const uint n_groups = p.hidden >> 5u;
    const size_t rg_c = size_t(row_g) * size_t(p.hidden);
    const size_t ru_c = size_t(row_u) * size_t(p.hidden);
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc_g = decode_e8m0(scales[rg_s + size_t(g)]);
      const float sc_u = decode_e8m0(scales[ru_s + size_t(g)]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float dg = 0.0f;
      float du = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        const float xv = x[x_off + i];
        dg = fma(decode_e4m3(codes[rg_c + goff + size_t(i)]), xv, dg);
        du = fma(decode_e4m3(codes[ru_c + goff + size_t(i)]), xv, du);
      }
      acc_g = fma(sc_g, dg, acc_g);
      acc_u = fma(sc_u, du, acc_u);
    }
  }
  const float gate = simd_sum(acc_g) * w13_outer;
  const float up = simd_sum(acc_u) * w13_outer;
  if (lane == 0u) {
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] =
        inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
  }
}

kernel void fp_quant_moe_w2_routed(device const uchar *codes_base [[buffer(0)]],
                                   device const uchar *scales_base [[buffer(1)]],
                                   device const float *mid [[buffer(2)]],
                                   device float *y_slots [[buffer(3)]],
                                   device const int *ids [[buffer(4)]],
                                   device const float *weights [[buffer(5)]],
                                   device const float *w13_outer_tbl [[buffer(6)]],
                                   device const float *w2_outer_tbl [[buffer(7)]],
                                   constant FpQuantMoeRoutedParams &p [[buffer(8)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint group [[simdgroup_index_in_threadgroup]],
                                   uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (row >= p.hidden || slot >= p.n_used) return;
  const int raw_id = ids[slot];
  if (raw_id < 0 || uint(raw_id) >= p.n_experts) {
    if (lane == 0u) y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    return;
  }
  const uint eid = uint(raw_id);
  const float w13_outer = w13_outer_tbl[eid];
  const float w2_outer = w2_outer_tbl[eid];
  const float rw = weights[slot];
  if (w13_outer == 0.0f || w2_outer == 0.0f || rw == 0.0f) {
    if (lane == 0u) y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(eid) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(eid) * size_t(p.expert_scale_stride);
  device const float *xs = mid + size_t(slot) * size_t(p.n_pairs);
  float acc = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.n_pairs >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = xs + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      acc = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                    (metal::dot(w2, x2) + metal::dot(w3, x3)), acc);
    }
  } else {
    const uint n_groups = p.n_pairs >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), xs[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }
  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = sum * w2_outer;
  }
}

kernel void fp_quant_moe_reduce_routed(device const float *y_slots [[buffer(0)]],
                                       device float *out [[buffer(1)]],
                                       device const int *ids [[buffer(2)]],
                                       device const float *weights [[buffer(3)]],
                                       device const float *w13_outer_tbl [[buffer(4)]],
                                       device const float *w2_outer_tbl [[buffer(5)]],
                                       constant FpQuantMoeRoutedParams &p [[buffer(6)]],
                                       uint tid [[thread_position_in_grid]]) {
  if (tid >= p.hidden) return;
  float acc = 0.0f;
  for (uint s = 0u; s < p.n_used; ++s) {
    const int raw_id = ids[s];
    if (raw_id < 0 || uint(raw_id) >= p.n_experts) continue;
    const uint eid = uint(raw_id);
    const float rw = weights[s];
    if (w13_outer_tbl[eid] == 0.0f || w2_outer_tbl[eid] == 0.0f || rw == 0.0f) continue;
    acc = fma(rw, y_slots[size_t(s) * size_t(p.hidden) + size_t(tid)], acc);
  }
  out[tid] = acc;
}

// ============================================================================
// Expert-grouped multi-row MoE prefill (hybrid BN = 32 rows, BM = 32 tokens, 128 threads/TG):
// Mirrors fifi's proven GGUF grouped-expert MMA architecture (`gguf_matvec.metal`):
//   - count 1..4:   BK = 256 zero-w_tile register path (4 threads/row via simd_shuffle_xor).
//   - count 5..16:  4x1 hardware `simdgroup_float8x8` FP32 MMA (each SG owns 8 rows x 16 tokens).
//   - count 17..32: 2x2 hardware `simdgroup_float8x8` FP32 MMA (each SG owns 16 rows x 16 tokens).
// Uses 9.125 KiB threadgroup SRAM (36-float bank-conflict-free stride, 3 TGs/core on M4 Max),
// contiguous `pair_base..pair_base+count` storage in `mid`/`y_slots`, fused softcap SwiGLU in
// the w13 epilogue, and deterministic slot-ordered FP32 reduction in `fp_quant_moe_reduce_grouped`.
// ============================================================================
constant constexpr uint kMoeGroupTileM = 32u;
constant constexpr uint kMoeInactivePair = 0xffffffffu;

struct FpQuantMoeGroup {
  uint expert_id;
  uint count;     // 1..=kMoeGroupTileM (32)
  uint pair_base; // contiguous base index into tile_toks, mid, and y_slots
  uint _pad0;
  float w13_outer;
  float w2_outer;
  uint _pad1;
  uint _pad2;
};

struct FpQuantMoeTokenSlot {
  uint pair_idx; // index into y_slots, or kMoeInactivePair if inactive
  float route_weight;
};

struct FpQuantMoeGroupedParams {
  uint n_pairs;
  uint hidden;
  uint n_groups;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint n_tokens;
  uint max_used;
};

// Dequantizes 8 NVFP4 weights at `k_off = k_base + sub * 8` (sub in 0..3) into `dst[0..7]`.
static inline void dequant8_nvfp4(device const uchar *codes_row, device const uchar *scales_row,
                                  uint k_base, uint sub, thread float *dst) {
  const uint g = (k_base >> 4u) + (sub >> 1u);
  const float sc = decode_e4m3(scales_row[g]);
  const uchar4 c =
      uchar4(*(device const packed_uchar4 *)(codes_row + size_t(k_base >> 1u) + size_t(sub << 2u)));
  dst[0] = kE2M1[c.x & 0x0fu] * sc;
  dst[1] = kE2M1[c.x >> 4u] * sc;
  dst[2] = kE2M1[c.y & 0x0fu] * sc;
  dst[3] = kE2M1[c.y >> 4u] * sc;
  dst[4] = kE2M1[c.z & 0x0fu] * sc;
  dst[5] = kE2M1[c.z >> 4u] * sc;
  dst[6] = kE2M1[c.w & 0x0fu] * sc;
  dst[7] = kE2M1[c.w >> 4u] * sc;
}

// Dequantizes 8 MXFP8 weights at `k_off = k_base + sub * 8` (sub in 0..3) into `dst[0..7]`.
static inline void dequant8_mxfp8(device const uchar *codes_row, device const uchar *scales_row,
                                  uint k_base, uint sub, thread float *dst) {
  const float sc = decode_e8m0(scales_row[k_base >> 5u]);
  const size_t c_off = size_t(k_base) + size_t(sub << 3u);
  const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes_row + c_off));
  const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes_row + c_off + 4u));
  dst[0] = decode_e4m3(c0.x) * sc;
  dst[1] = decode_e4m3(c0.y) * sc;
  dst[2] = decode_e4m3(c0.z) * sc;
  dst[3] = decode_e4m3(c0.w) * sc;
  dst[4] = decode_e4m3(c1.x) * sc;
  dst[5] = decode_e4m3(c1.y) * sc;
  dst[6] = decode_e4m3(c1.z) * sc;
  dst[7] = decode_e4m3(c1.w) * sc;
}

static inline float dot8_tg(thread const float *w, threadgroup const float *xp) {
  float s = fma(w[0], xp[0], 0.0f);
  s = fma(w[1], xp[1], s);
  s = fma(w[2], xp[2], s);
  s = fma(w[3], xp[3], s);
  s = fma(w[4], xp[4], s);
  s = fma(w[5], xp[5], s);
  s = fma(w[6], xp[6], s);
  s = fma(w[7], xp[7], s);
  return s;
}

static inline float softcap_swiglu_val(float gate, float up, float gate_cap, float up_cap) {
  const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  return inkling_softcap(gate, gate_cap) * sig * inkling_softcap(up, up_cap);
}

// Unified hybrid BN=32, BM=32 grouped body shared by NVFP4/MXFP8 and w13/w2.
// `kMode`: 0 = NVFP4, 1 = MXFP8. `kIsW13`: true = fused gate/up softcap SwiGLU, false = w2 linear.
template <uint kMode, bool kIsW13>
static inline void fp_quant_moe_grouped_mma_body(
    device const uchar *codes_base, device const uchar *scales_base, device const float *x,
    device float *out, device const FpQuantMoeGroup *groups, device const uint *tile_toks,
    constant FpQuantMoeGroupedParams &p, threadgroup float *smem, threadgroup uint *tg_tok,
    uint tid, uint sg, uint2 gid) {
  const uint gidx = gid.y;
  if (gidx >= p.n_groups) return;
  device const FpQuantMoeGroup &grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint rows = kIsW13 ? (p.n_pairs * 2u) : p.hidden;
  const uint cols = kIsW13 ? p.hidden : p.n_pairs;
  const uint r_base = gid.x * 32u;
  if (r_base >= rows) return;

  const uint eid = grp.expert_id;
  const uint pb = grp.pair_base;
  const float outer = kIsW13 ? grp.w13_outer : grp.w2_outer;

  const uint rn = tid >> 2u;  // 0..31 output row within 32-row tile
  const uint sub = tid & 3u;  // 0..3 quarter of 32-col K-tile (8 elems/thread)
  const uint r_idx = r_base + rn;
  const bool r_valid = (r_idx < rows);

  const size_t row_cbytes = (kMode == 0u) ? size_t(cols >> 1u) : size_t(cols);
  const size_t row_sbytes = (kMode == 0u) ? size_t(cols >> 4u) : size_t(cols >> 5u);
  device const uchar *codes_row = codes_base + size_t(p.codes_off) +
                                  size_t(eid) * size_t(p.expert_code_stride) +
                                  (r_valid ? size_t(r_idx) * row_cbytes : 0u);
  device const uchar *scales_row = scales_base + size_t(p.scales_off) +
                                   size_t(eid) * size_t(p.expert_scale_stride) +
                                   (r_valid ? size_t(r_idx) * row_sbytes : 0u);

  if (kIsW13) {
    if (tid < count) {
      tg_tok[tid] = tile_toks[pb + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float *x_tile = smem;
  threadgroup float *w_tile = smem + 32u * 36u;

  if (count <= 4u) {
    // BK = 256 zero-w_tile register path for 1..4 tokens.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint row_in_pair = tid >> 6u;  // 0 or 1
    const uint col4 = (tid & 63u) * 4u;  // 0, 4, ..., 252
    for (uint col_base = 0u; col_base < cols; col_base += 256u) {
      const uint col_rem = min(256u, cols - col_base);
      for (uint t0 = 0u; t0 < count; t0 += 2u) {
        const uint t = t0 + row_in_pair;
        if (t < count && col4 < col_rem) {
          const uint x_row = kIsW13 ? tg_tok[t] : (pb + t);
          const float4 xv = float4(*(device const packed_float4 *)(
              x + size_t(x_row) * size_t(cols) + size_t(col_base + col4)));
          threadgroup float *xd = x_tile + t * 256u + col4;
          xd[0] = xv.x;
          xd[1] = xv.y;
          xd[2] = xv.z;
          xd[3] = xv.w;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (r_valid) {
        for (uint k_off = 0u; k_off < col_rem; k_off += 32u) {
          const uint k_elem = k_off + (sub << 3u);
          if (k_elem < col_rem) {
            float wv[8];
            if (kMode == 0u) {
              dequant8_nvfp4(codes_row, scales_row, col_base + k_off, sub, wv);
            } else {
              dequant8_mxfp8(codes_row, scales_row, col_base + k_off, sub, wv);
            }
            a0 += dot8_tg(wv, x_tile + 0u * 256u + k_elem);
            if (count > 1u) a1 += dot8_tg(wv, x_tile + 1u * 256u + k_elem);
            if (count > 2u) a2 += dot8_tg(wv, x_tile + 2u * 256u + k_elem);
            if (count > 3u) a3 += dot8_tg(wv, x_tile + 3u * 256u + k_elem);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4-lane reduction across sub = 0..3.
    a0 += simd_shuffle_xor(a0, ushort(2)); a0 += simd_shuffle_xor(a0, ushort(1));
    if (count > 1u) { a1 += simd_shuffle_xor(a1, ushort(2)); a1 += simd_shuffle_xor(a1, ushort(1)); }
    if (count > 2u) { a2 += simd_shuffle_xor(a2, ushort(2)); a2 += simd_shuffle_xor(a2, ushort(1)); }
    if (count > 3u) { a3 += simd_shuffle_xor(a3, ushort(2)); a3 += simd_shuffle_xor(a3, ushort(1)); }

    if (kIsW13) {
      // Pair adjacent rows (gate = even rn, up = odd rn) via 1 simd_shuffle_xor(val, 4).
      const float u0 = simd_shuffle_xor(a0, ushort(4));
      const float u1 = (count > 1u) ? simd_shuffle_xor(a1, ushort(4)) : 0.0f;
      const float u2 = (count > 2u) ? simd_shuffle_xor(a2, ushort(4)) : 0.0f;
      const float u3 = (count > 3u) ? simd_shuffle_xor(a3, ushort(4)) : 0.0f;
      if (r_valid && (rn & 1u) == 0u && sub == 0u) {
        const uint pair = r_idx >> 1u;
        out[size_t(pb + 0u) * size_t(p.n_pairs) + size_t(pair)] =
            softcap_swiglu_val(a0 * outer, u0 * outer, p.gate_cap, p.up_cap);
        if (count > 1u) {
          out[size_t(pb + 1u) * size_t(p.n_pairs) + size_t(pair)] =
              softcap_swiglu_val(a1 * outer, u1 * outer, p.gate_cap, p.up_cap);
        }
        if (count > 2u) {
          out[size_t(pb + 2u) * size_t(p.n_pairs) + size_t(pair)] =
              softcap_swiglu_val(a2 * outer, u2 * outer, p.gate_cap, p.up_cap);
        }
        if (count > 3u) {
          out[size_t(pb + 3u) * size_t(p.n_pairs) + size_t(pair)] =
              softcap_swiglu_val(a3 * outer, u3 * outer, p.gate_cap, p.up_cap);
        }
      }
    } else {
      if (r_valid && sub == 0u) {
        out[size_t(pb + 0u) * size_t(p.hidden) + size_t(r_idx)] = a0 * outer;
        if (count > 1u) out[size_t(pb + 1u) * size_t(p.hidden) + size_t(r_idx)] = a1 * outer;
        if (count > 2u) out[size_t(pb + 2u) * size_t(p.hidden) + size_t(r_idx)] = a2 * outer;
        if (count > 3u) out[size_t(pb + 3u) * size_t(p.hidden) + size_t(r_idx)] = a3 * outer;
      }
    }
  } else if (count <= 16u) {
    // Hardware simdgroup_float8x8 MMA path for 5..16 tokens: 4 SGs each own 8 rows x 16 tokens.
    const uint n0 = sg * 8u;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xm = tid >> 3u;        // 0..15
    const uint xk = (tid & 7u) * 4u;  // 0, 4, ..., 28
    const bool xm_valid = (xm < count);
    const uint x_row = xm_valid ? (kIsW13 ? tg_tok[xm] : (pb + xm)) : 0u;
    device const float *x_src = xm_valid ? (x + size_t(x_row) * size_t(cols)) : x;

    for (uint k_base = 0u; k_base < cols; k_base += 32u) {
      threadgroup float *xdst = x_tile + xm * 36u + xk;
      if (xm_valid && (k_base + xk) < cols) {
        const float4 xv = float4(*(device const packed_float4 *)(x_src + k_base + xk));
        xdst[0] = xv.x;
        xdst[1] = xv.y;
        xdst[2] = xv.z;
        xdst[3] = xv.w;
      } else {
        xdst[0] = 0.0f;
        xdst[1] = 0.0f;
        xdst[2] = 0.0f;
        xdst[3] = 0.0f;
      }

      threadgroup float *wdst = w_tile + rn * 36u + (sub << 3u);
      if (r_valid && (k_base + (sub << 3u)) < cols) {
        float wv[8];
        if (kMode == 0u) {
          dequant8_nvfp4(codes_row, scales_row, k_base, sub, wv);
        } else {
          dequant8_mxfp8(codes_row, scales_row, k_base, sub, wv);
        }
        wdst[0] = wv[0]; wdst[1] = wv[1]; wdst[2] = wv[2]; wdst[3] = wv[3];
        wdst[4] = wv[4]; wdst[5] = wv[5]; wdst[6] = wv[6]; wdst[7] = wv[7];
      } else {
        wdst[0] = 0.0f; wdst[1] = 0.0f; wdst[2] = 0.0f; wdst[3] = 0.0f;
        wdst[4] = 0.0f; wdst[5] = 0.0f; wdst[6] = 0.0f; wdst[7] = 0.0f;
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (count <= 8u) {
        for (uint kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 A0, B;
          simdgroup_load(A0, x_tile + 0u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(B, w_tile + n0 * 36u + kk, 36u, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(C0, A0, B, C0);
        }
      } else {
        for (uint kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 A0, A1, B;
          simdgroup_load(A0, x_tile + 0u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(A1, x_tile + 8u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(B, w_tile + n0 * 36u + kk, 36u, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(C0, A0, B, C0);
          simdgroup_multiply_accumulate(C1, A1, B, C1);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, w_tile + 0u * 32u + n0, 32u);
    if (count > 8u) {
      simdgroup_store(C1, w_tile + 8u * 32u + n0, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ym = tid >> 3u;  // 0..15
    if (ym < count) {
      if (kIsW13) {
        const uint yp0 = (tid & 7u) * 2u;  // 0, 2, ..., 14 (2 pairs per thread)
        const uint p_base = r_base >> 1u;
        device float *ydst = out + size_t(pb + ym) * size_t(p.n_pairs) + size_t(p_base + yp0);
        threadgroup const float *src = w_tile + ym * 32u + yp0 * 2u;
        if (p_base + yp0 < p.n_pairs) {
          ydst[0] = softcap_swiglu_val(src[0] * outer, src[1] * outer, p.gate_cap, p.up_cap);
        }
        if (p_base + yp0 + 1u < p.n_pairs) {
          ydst[1] = softcap_swiglu_val(src[2] * outer, src[3] * outer, p.gate_cap, p.up_cap);
        }
      } else {
        const uint yr0 = (tid & 7u) * 4u;  // 0, 4, ..., 28
        device float *ydst = out + size_t(pb + ym) * size_t(p.hidden) + size_t(r_base + yr0);
        threadgroup const float *src = w_tile + ym * 32u + yr0;
        for (uint i = 0u; i < 4u; ++i) {
          if (r_base + yr0 + i < p.hidden) {
            ydst[i] = src[i] * outer;
          }
        }
      }
    }
  } else {
    // Hardware simdgroup_float8x8 MMA path for 17..32 tokens: 2x2 SGs each own 16 rows x 16 tokens.
    const uint sg_m = sg & 1u;
    const uint sg_n = sg >> 1u;
    const uint m0 = sg_m * 16u;
    const uint n0 = sg_n * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool xm_valid = (rn < count);
    const uint x_row = xm_valid ? (kIsW13 ? tg_tok[rn] : (pb + rn)) : 0u;
    device const float *x_src = xm_valid ? (x + size_t(x_row) * size_t(cols)) : x;

    for (uint k_base = 0u; k_base < cols; k_base += 32u) {
      const uint k_off = k_base + (sub << 3u);
      threadgroup float *xdst = x_tile + rn * 36u + (sub << 3u);
      if (xm_valid && k_off < cols) {
        const float4 x0 = float4(*(device const packed_float4 *)(x_src + k_off));
        const float4 x1 = float4(*(device const packed_float4 *)(x_src + k_off + 4u));
        xdst[0] = x0.x; xdst[1] = x0.y; xdst[2] = x0.z; xdst[3] = x0.w;
        xdst[4] = x1.x; xdst[5] = x1.y; xdst[6] = x1.z; xdst[7] = x1.w;
      } else {
        xdst[0] = 0.0f; xdst[1] = 0.0f; xdst[2] = 0.0f; xdst[3] = 0.0f;
        xdst[4] = 0.0f; xdst[5] = 0.0f; xdst[6] = 0.0f; xdst[7] = 0.0f;
      }

      threadgroup float *wdst = w_tile + rn * 36u + (sub << 3u);
      if (r_valid && k_off < cols) {
        float wv[8];
        if (kMode == 0u) {
          dequant8_nvfp4(codes_row, scales_row, k_base, sub, wv);
        } else {
          dequant8_mxfp8(codes_row, scales_row, k_base, sub, wv);
        }
        wdst[0] = wv[0]; wdst[1] = wv[1]; wdst[2] = wv[2]; wdst[3] = wv[3];
        wdst[4] = wv[4]; wdst[5] = wv[5]; wdst[6] = wv[6]; wdst[7] = wv[7];
      } else {
        wdst[0] = 0.0f; wdst[1] = 0.0f; wdst[2] = 0.0f; wdst[3] = 0.0f;
        wdst[4] = 0.0f; wdst[5] = 0.0f; wdst[6] = 0.0f; wdst[7] = 0.0f;
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_float8x8 A0, A1, B0, B1;
        simdgroup_load(A0, x_tile + (m0 + 0u) * 36u + kk, 36u, ulong2(0, 0), false);
        simdgroup_load(A1, x_tile + (m0 + 8u) * 36u + kk, 36u, ulong2(0, 0), false);
        simdgroup_load(B0, w_tile + (n0 + 0u) * 36u + kk, 36u, ulong2(0, 0), true);
        simdgroup_load(B1, w_tile + (n0 + 8u) * 36u + kk, 36u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(C00, A0, B0, C00);
        simdgroup_multiply_accumulate(C01, A0, B1, C01);
        simdgroup_multiply_accumulate(C10, A1, B0, C10);
        simdgroup_multiply_accumulate(C11, A1, B1, C11);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C00, x_tile + (m0 + 0u) * 32u + (n0 + 0u), 32u);
    simdgroup_store(C01, x_tile + (m0 + 0u) * 32u + (n0 + 8u), 32u);
    simdgroup_store(C10, x_tile + (m0 + 8u) * 32u + (n0 + 0u), 32u);
    simdgroup_store(C11, x_tile + (m0 + 8u) * 32u + (n0 + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (xm_valid) {
      if (kIsW13) {
        const uint yp0 = sub * 4u;  // 0, 4, 8, 12 (4 pairs per thread)
        const uint p_base = r_base >> 1u;
        device float *ydst = out + size_t(pb + rn) * size_t(p.n_pairs) + size_t(p_base + yp0);
        threadgroup const float *src = x_tile + rn * 32u + yp0 * 2u;
        for (uint i = 0u; i < 4u; ++i) {
          if (p_base + yp0 + i < p.n_pairs) {
            ydst[i] = softcap_swiglu_val(
                src[2u * i] * outer, src[2u * i + 1u] * outer, p.gate_cap, p.up_cap);
          }
        }
      } else {
        const uint yr0 = sub * 8u;  // 0, 8, 16, 24
        device float *ydst = out + size_t(pb + rn) * size_t(p.hidden) + size_t(r_base + yr0);
        threadgroup const float *src = x_tile + rn * 32u + yr0;
        for (uint i = 0u; i < 8u; ++i) {
          if (r_base + yr0 + i < p.hidden) {
            ydst[i] = src[i] * outer;
          }
        }
      }
    }
  }
}

// Grid = (ceil(n_pairs / 16) * 128, n_groups, 1), TG = (128, 1, 1).
kernel void fp_quant_moe_w13_swiglu_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  device const uint *tile_toks [[buffer(5)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(6)]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float smem[32u * 36u * 2u];
  threadgroup uint tg_tok[kMoeGroupTileM];
  fp_quant_moe_grouped_mma_body<0u, true>(
      codes_base, scales_base, x, mid, groups, tile_toks, p, smem, tg_tok, tid, sg, gid);
}

// Grid = (ceil(n_pairs / 16) * 128, n_groups, 1), TG = (128, 1, 1).
kernel void fp_quant_moe_w13_swiglu_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  device const uint *tile_toks [[buffer(5)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(6)]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float smem[32u * 36u * 2u];
  threadgroup uint tg_tok[kMoeGroupTileM];
  fp_quant_moe_grouped_mma_body<1u, true>(
      codes_base, scales_base, x, mid, groups, tile_toks, p, smem, tg_tok, tid, sg, gid);
}

// Grid = (ceil(hidden / 32) * 128, n_groups, 1), TG = (128, 1, 1).
kernel void fp_quant_moe_w2_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float smem[32u * 36u * 2u];
  threadgroup uint tg_tok[1];
  fp_quant_moe_grouped_mma_body<0u, false>(
      codes_base, scales_base, mid, y_slots, groups, nullptr, p, smem, tg_tok, tid, sg, gid);
}

// Grid = (ceil(hidden / 32) * 128, n_groups, 1), TG = (128, 1, 1).
kernel void fp_quant_moe_w2_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float smem[32u * 36u * 2u];
  threadgroup uint tg_tok[1];
  fp_quant_moe_grouped_mma_body<1u, false>(
      codes_base, scales_base, mid, y_slots, groups, nullptr, p, smem, tg_tok, tid, sg, gid);
}

// Deterministic slot-ordered weighted reduction across all `n_tokens` in a single dispatch.
// Grid = (ceil(hidden / 256) * 256, n_tokens, 1), TG = (256, 1, 1).
kernel void fp_quant_moe_reduce_grouped(device const float *y_slots [[buffer(0)]],
                                        device float *out [[buffer(1)]],
                                        device const FpQuantMoeTokenSlot *token_slots [[buffer(2)]],
                                        constant FpQuantMoeGroupedParams &p [[buffer(3)]],
                                        uint2 tid [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint tok = tid.y;
  if (col >= p.hidden || tok >= p.n_tokens) return;
  float acc = 0.0f;
  const size_t base = size_t(tok) * size_t(p.max_used);
  for (uint s = 0u; s < p.max_used; ++s) {
    const FpQuantMoeTokenSlot ts = token_slots[base + size_t(s)];
    if (ts.pair_idx == kMoeInactivePair || ts.route_weight == 0.0f) continue;
    acc = fma(ts.route_weight, y_slots[size_t(ts.pair_idx) * size_t(p.hidden) + size_t(col)], acc);
  }
  out[size_t(tok) * size_t(p.hidden) + size_t(col)] = acc;
}
