// Zero-copy Metal <-> ANE IOSurface layout conversion kernels.
//
// Metal activations are row-major f32 [rows, channels] (stride ld_row >= channels).
// ANE surfaces are channel-major fp16 [channels, spatial] (spatial >= rows, padded with 0.0h).

#include <metal_stdlib>
using namespace metal;

struct AneIoParams {
  uint rows;
  uint channels;
  uint spatial;
  uint ld_row;
  uint accumulate;
  uint _pad0;
  uint _pad1;
  uint _pad2;
};

// Packs Metal f32 [rows, channels] into ANE fp16 [channels, spatial] (zeros rows..spatial).
kernel void ane_pack_f32_to_f16(device const float *src [[buffer(0)]],
                                device half *dst [[buffer(1)]],
                                constant AneIoParams &p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint t = gid.x;
  const uint c = gid.y;
  if (t >= p.spatial || c >= p.channels) return;
  const half v = (t < p.rows) ? half(src[size_t(t) * size_t(p.ld_row) + size_t(c)]) : half(0.0h);
  dst[size_t(c) * size_t(p.spatial) + size_t(t)] = v;
}

// Unpacks ANE fp16 [channels, spatial] into Metal f32 [rows, channels] (overwrite or +=).
kernel void ane_unpack_f16_to_f32(device const half *src [[buffer(0)]],
                                  device float *dst [[buffer(1)]],
                                  constant AneIoParams &p [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint t = gid.y;
  if (c >= p.channels || t >= p.rows) return;
  const float v = float(src[size_t(c) * size_t(p.spatial) + size_t(t)]);
  const size_t idx = size_t(t) * size_t(p.ld_row) + size_t(c);
  if (p.accumulate != 0u) {
    dst[idx] += v;
  } else {
    dst[idx] = v;
  }
}
