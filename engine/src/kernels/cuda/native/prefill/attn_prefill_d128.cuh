/* FlashAttention-2 warp-row-partitioned part kernels of attn_prefill for head_dim 128 (sm_80+).
 * Included by attn_prefill.cu inside its anonymous namespace after attn_prefill_q8_d256.cuh so it
 * reuses Args, Block, sees, cache_row, swz, d512_dequant8, q8_dequant8_signed_f16, ldmatrix,
 * mma_16816, exp_score_delta, and normalizer_weight; it writes the exact same partial cells as
 * attn_prefill_part_dsplit_k and shares the split plan and combine kernel.
 *
 * Geometry: each warp owns 16 query rows x all 128 head dims (no head-dim quarter split, zero
 * bar_row_group barriers, zero exchange smem).
 *   - kWarps = 8  (256 threads): 128 query rows/CTA (8 tokens x 16-head GQA or 16 tokens x 8-head GQA).
 *     Smem = 32 KiB Q + 8 KiB K + 8 KiB V = 48 KiB (49,152 B), fitting 2 blocks/SM on sm_86+.
 *   - kWarps = 16 (512 threads): 256 query rows/CTA (16 tokens x 16-head GQA).
 *     Smem = 64 KiB Q + 8 KiB K + 8 KiB V = 80 KiB (81,920 B), 1 block/SM with 2x KV reuse.
 * Covers both F16 KV (IsQ8 = false, cp.async overlapped) and Q8 affine KV (IsQ8 = true,
 * non-blocking LDG + overlapped dequant into smem). */

constexpr int kD128 = 128;
constexpr int kD128PlaneBytes = kTile * kD128 * 2;  // 8,192 B per 32-key x 128-dim fp16 plane

__device__ inline int d128_cache_row(const Args &a, int pos) {
    if (a.mode == 1) return pos - a.key_origin;
    return a.ring > 0 ? pos % a.ring : pos;
}

#if __CUDA_ARCH__ >= 800
template <int kWarps, int kGroup>
__device__ inline void d128_load_q_smem(const Args &a, int tile0, int kvh, unsigned char *q_smem) {
    constexpr int kTotalRows = kWarps * 16;
    constexpr int kRowStep = (kWarps * 32) / 16;  // 16 threads per 128-dim row (8-elem chunks)
    const int chunk = threadIdx.x & 15;
    const int t0 = tile0 * kQTile;
#pragma unroll 1
    for (int r = threadIdx.x >> 4; r < kTotalRows; r += kRowStep) {
        const int t = t0 + r / kGroup;
        const int hg = r % kGroup;
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (t < a.m) {
            const float *qp =
                a.q + ((size_t)t * a.n_head + (size_t)kvh * kGroup + hg) * kD128 + 8 * chunk;
            const float4 v0 = *reinterpret_cast<const float4 *>(qp);
            const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
            const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
            const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
            const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
            const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
            packed = make_uint4(*reinterpret_cast<const unsigned *>(&h0),
                                *reinterpret_cast<const unsigned *>(&h1),
                                *reinterpret_cast<const unsigned *>(&h2),
                                *reinterpret_cast<const unsigned *>(&h3));
        }
        *reinterpret_cast<uint4 *>(q_smem + swz<kD128>(r, chunk)) = packed;
    }
}

template <int kWarps>
__device__ inline void d128_issue_f16_plane(const Args &a, int kvh, int pos_base, int loop_stop,
                                            bool is_v, unsigned plane_smem) {
    const __half *src = is_v ? a.v_cache : a.k_cache;
#pragma unroll
    for (int i = threadIdx.x; i < kTile * (kD128 / 8); i += kWarps * 32) {
        const int key = i >> 4, chunk = i & 15;
        const int pos = pos_base + key;
        const bool valid = pos < loop_stop;
        const size_t row = (size_t)d128_cache_row(a, valid ? pos : pos_base);
        const size_t at = (row * a.n_kv_head + kvh) * kD128 + chunk * 8;
        cp_async16(plane_smem + swz<kD128>(key, chunk), src + at, valid ? 16 : 0);
    }
    cp_async_commit();
}

template <int kSteps, bool FastSignedF16>
struct D128Q8Raw {
    uint2 codes[kSteps];
    unsigned short scales_f16[kSteps];
    float scales_f32[kSteps];
};

template <int kWarps, int kSteps, bool FastSignedF16, bool Paged = false>
__device__ inline void d128_load_q8_plane(const Args &a, const inference_cuda_attn_kv_view &view,
                                          int kvh, int pos_base, int loop_stop,
                                          D128Q8Raw<kSteps, FastSignedF16> &r) {
    const int j0 = threadIdx.x >> 4, chunk = threadIdx.x & 15, group = chunk >> 2;
    const int key_stride = kWarps * 2;  // 16 keys for kWarps=8, 32 keys for kWarps=16
    const unsigned char *p = (const unsigned char *)view.payload +
                             (size_t)kvh * view.payload_head_stride_bytes + 8 * chunk;
    const unsigned char *sp = (const unsigned char *)view.scales +
                              (size_t)kvh * view.scale_head_stride_bytes +
                              (size_t)group * view.scale_group_stride_bytes;
    if constexpr (Paged) {
        // All logical blocks in [loop_pos_begin, loop_stop) are validated before the main loop,
        // and window == 0 guarantees pos_base is 32-aligned so all 32 keys lie in one 128-token block.
        const int base_row =
            (int)((a.block_table[pos_base >> 7] << 7) | (unsigned int)(pos_base & 96));
        if constexpr (kSteps == 1) {
            if (pos_base + kTile <= loop_stop) {
                const size_t row = (size_t)(base_row + j0);
                r.codes[0] =
                    *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
                if constexpr (FastSignedF16) {
                    r.scales_f16[0] = *reinterpret_cast<const unsigned short *>(
                        sp + row * view.scale_time_stride_bytes);
                } else {
                    r.scales_f32[0] = affine_scalar(view.scales, view.scale_dtype,
                                                    row * view.scale_time_stride_bytes +
                                                        (size_t)kvh * view.scale_head_stride_bytes +
                                                        (size_t)group * view.scale_group_stride_bytes);
                }
                return;
            }
        }
        // Keep the single loop for kSteps > 1 (G=8, 8 warps) so ptxas 12.6 stays at 0 B stack / 0 B spills.
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
            const int off = j0 + key_stride * t;
            if (pos_base + off >= loop_stop) {
                r.codes[t] = make_uint2(0, 0);
                if constexpr (FastSignedF16)
                    r.scales_f16[t] = 0;
                else
                    r.scales_f32[t] = 0.f;
                continue;
            }
            const size_t row = (size_t)(base_row + off);
            r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
            if constexpr (FastSignedF16) {
                r.scales_f16[t] = *reinterpret_cast<const unsigned short *>(
                    sp + row * view.scale_time_stride_bytes);
            } else {
                r.scales_f32[t] = affine_scalar(view.scales, view.scale_dtype,
                                                row * view.scale_time_stride_bytes +
                                                    (size_t)kvh * view.scale_head_stride_bytes +
                                                    (size_t)group * view.scale_group_stride_bytes);
            }
        }
        return;
    } else {
        if (a.mode == 0 && a.ring == 0 && pos_base + kTile <= loop_stop) {
#pragma unroll
            for (int t = 0; t < kSteps; ++t) {
                const size_t row = (size_t)(pos_base + j0 + key_stride * t);
                r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
                if constexpr (FastSignedF16) {
                    r.scales_f16[t] = *reinterpret_cast<const unsigned short *>(
                        sp + row * view.scale_time_stride_bytes);
                } else {
                    r.scales_f32[t] = affine_scalar(view.scales, view.scale_dtype,
                                                    row * view.scale_time_stride_bytes +
                                                        (size_t)kvh * view.scale_head_stride_bytes +
                                                        (size_t)group * view.scale_group_stride_bytes);
                }
            }
            return;
        }
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
            const int pos = pos_base + j0 + key_stride * t;
            if (pos >= loop_stop) {
                r.codes[t] = make_uint2(0, 0);
                if constexpr (FastSignedF16)
                    r.scales_f16[t] = 0;
                else
                    r.scales_f32[t] = 0.f;
                continue;
            }
            const size_t row = (size_t)d128_cache_row(a, pos);
            r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
            if constexpr (FastSignedF16) {
                r.scales_f16[t] = *reinterpret_cast<const unsigned short *>(
                    sp + row * view.scale_time_stride_bytes);
            } else {
                r.scales_f32[t] = affine_scalar(view.scales, view.scale_dtype,
                                                row * view.scale_time_stride_bytes +
                                                    (size_t)kvh * view.scale_head_stride_bytes +
                                                    (size_t)group * view.scale_group_stride_bytes);
            }
        }
    }
}

template <int kWarps, int kSteps, bool FastSignedF16>
__device__ inline void d128_store_q8_plane_step(const D128Q8Raw<kSteps, FastSignedF16> &r,
                                                bool is_signed, unsigned plane_smem_addr, int t) {
    const int j0 = threadIdx.x >> 4, chunk = threadIdx.x & 15;
    const int key_stride = kWarps * 2;
    const unsigned addr = plane_smem_addr + swz<kD128>(j0 + key_stride * t, chunk);
    const uint4 v = [&]() {
        if constexpr (FastSignedF16)
            return q8_dequant8_signed_f16(r.codes[t], r.scales_f16[t]);
        else
            return d512_dequant8(r.codes[t], r.scales_f32[t], is_signed);
    }();
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w));
}

template <int kWarps, int kSteps, bool Paged = false>
__device__ inline void d128_load_store_q8_generic(const Args &a,
                                                  const inference_cuda_attn_kv_view &view, int kvh,
                                                  int pos_base, int loop_stop,
                                                  unsigned plane_smem_addr) {
    const int j0 = threadIdx.x >> 4, chunk = threadIdx.x & 15, group = chunk >> 2;
    const int key_stride = kWarps * 2;
#pragma unroll 1
    for (int t = 0; t < kSteps; ++t) {
        const int pos = pos_base + j0 + key_stride * t;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (pos < loop_stop) {
            const int row_i = Paged
                                  ? (int)((a.block_table[pos >> 7] << 7) | (unsigned int)(pos & 127))
                                  : d128_cache_row(a, pos);
            const size_t row = (size_t)row_i;
            const uint2 codes = *reinterpret_cast<const uint2 *>(
                (const unsigned char *)view.payload +
                (size_t)kvh * view.payload_head_stride_bytes + 8 * chunk +
                row * view.payload_time_stride_bytes);
            const float scale = affine_scalar(view.scales, view.scale_dtype,
                                              row * view.scale_time_stride_bytes +
                                                  (size_t)kvh * view.scale_head_stride_bytes +
                                                  (size_t)group * view.scale_group_stride_bytes);
            v = d512_dequant8(codes, scale, view.q8_signed != 0);
        }
        const unsigned addr = plane_smem_addr + swz<kD128>(j0 + key_stride * t, chunk);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y),
                     "r"(v.z), "r"(v.w));
    }
}
template <int kWarps, int kGroup, int kCellsPerBlk>
__device__ __forceinline__ void d128_poison_paged_block(const Args &a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = (lane & 3) * 2;
    const int e_qtiles = (a.m + kQTile - 1) / kQTile;
    const int e_blks = (e_qtiles + kCellsPerBlk - 1) / kCellsPerBlk;
    const int e_tile0 = kCellsPerBlk * (e_blks - 1 - (int)blockIdx.x);
    const int e_r0 = 16 * warp + (lane >> 2);
    const int e_r1 = e_r0 + 8;
    const int e_t0 = e_r0 / kGroup, e_t1 = e_r1 / kGroup;
    const int e_cell = (kCellsPerBlk == 1) ? 0 : (e_t0 / kQTile);
    if (threadIdx.x == 0 && a.status != NULL) {
        atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
    }
    if (e_tile0 + e_cell >= e_qtiles) return;
    Block mb = {};
    if (!block_of<kD128, kGroup>(a, blockIdx.z, blockIdx.y, e_tile0 + e_cell, mb)) return;
    const int rr0 = (e_t0 % kQTile) * kGroup + (e_r0 % kGroup);
    const int rr1 = (e_t1 % kQTile) * kGroup + (e_r1 % kGroup);
    if ((lane & 3) == 0) {
        mb.stats[rr0 * 2] = NAN;
        mb.stats[rr0 * 2 + 1] = NAN;
        mb.stats[rr1 * 2] = NAN;
        mb.stats[rr1 * 2 + 1] = NAN;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dim = 8 * j + c;
        *reinterpret_cast<float2 *>(mb.accs + (size_t)rr0 * kD128 + dim) = make_float2(NAN, NAN);
        *reinterpret_cast<float2 *>(mb.accs + (size_t)rr1 * kD128 + dim) = make_float2(NAN, NAN);
    }
}
#endif

template <int kWarps, int kGroup, bool IsQ8, bool FastSignedF16 = false, bool Paged = false>
__global__ void __launch_bounds__(kWarps * 32, kWarps == 8 ? 2 : 1)
    attn_prefill_part_fa2_d128_k(Args a, inference_cuda_attn_kv_pair views) {
    __shared__ int paged_invalid;
    if constexpr (Paged) {
        if (threadIdx.x == 0) paged_invalid = 0;
        __syncthreads();
    }
#if __CUDA_ARCH__ >= 800
    static_assert(kWarps == 8 || kWarps == 16, "d128 fa2 supports 8 or 16 warps");
    static_assert((kWarps * 16) % (kQTile * kGroup) == 0, "query rows fill whole partial cells");
    constexpr int kTokensPerBlk = (kWarps * 16) / kGroup;
    constexpr int kCellsPerBlk = kTokensPerBlk / kQTile;
    constexpr int kQBytes = kWarps * 16 * kD128 * 2;
    constexpr int kQ8Steps = 16 / kWarps;
    static_assert(kCellsPerBlk == 1 || kCellsPerBlk == 2, "one or two q_tile cells per CTA");
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int blk_count = kCellsPerBlk == 1 ? q_tiles : (q_tiles + 1) / 2;
    const int blk = blk_count - 1 - (int)blockIdx.x;
    const int tile0 = kCellsPerBlk * blk;
    const int kvh = blockIdx.y, s = blockIdx.z;

    Block b0 = {}, b1 = {};
    const bool act0 = block_of<kD128, kGroup>(a, s, kvh, tile0, b0);
    const bool act1 = (kCellsPerBlk == 2) && (tile0 + 1 < q_tiles) &&
                      block_of<kD128, kGroup>(a, s, kvh, tile0 + 1, b1);
    if (!act0 && !act1) return;

    const int p0_lo = b0.first + b0.k_begin, p0_hi = b0.first + b0.k_end;
    const int p1_lo = b1.first + b1.k_begin, p1_hi = b1.first + b1.k_end;
    const int loop_pos_begin = (act0 && act1) ? min(p0_lo, p1_lo) : (act0 ? p0_lo : p1_lo);
    const int loop_pos_end = (act0 && act1) ? max(p0_hi, p1_hi) : (act0 ? p0_hi : p1_hi);
    const int loop_max_p = act1 ? b1.max_p : b0.max_p;
    const int loop_stop = min(loop_pos_end, loop_max_p + 1);

    const unsigned q_smem_addr = smem_addr(dsmem);

    d128_load_q_smem<kWarps, kGroup>(a, tile0, kvh, dsmem);

    D128Q8Raw<kQ8Steps, FastSignedF16> raw_plane;
    const bool has_tile = loop_pos_begin < loop_stop;
    if constexpr (Paged) {
        if (has_tile) {
            const int lb0 = loop_pos_begin >> 7;
            const int lb1 = (loop_stop - 1) >> 7;
            for (int lb = lb0 + threadIdx.x; lb <= lb1; lb += kWarps * 32) {
                bool ok = lb >= 0 && lb < a.max_blocks;
                if (ok) {
                    const unsigned int phys = __ldg(&a.block_table[lb]);
                    ok = phys != 0u && ((unsigned long long)phys + 1ULL) * 128ULL <=
                                           (unsigned long long)a.cache_rows;
                }
                if (!ok) atomicOr(&paged_invalid, 1);
            }
        }
        __syncthreads();
        if (paged_invalid != 0) {
            d128_poison_paged_block<kWarps, kGroup, kCellsPerBlk>(a);
            return;
        }
    }
    if (has_tile) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, raw_plane);
#pragma unroll
            for (int st = 0; st < kQ8Steps; ++st)
                d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                    raw_plane, true, q_smem_addr + kQBytes, st);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, q_smem_addr + kQBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, loop_pos_begin, loop_stop, false,
                                         q_smem_addr + kQBytes);
            cp_async_wait_all();
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = (lane & 3) * 2;
    const int r0_in_blk = 16 * warp + g;
    const int t0_rel = r0_in_blk / kGroup;
    const int cell_idx = (kCellsPerBlk == 1) ? 0 : (t0_rel / kQTile);
    const bool my_act = (cell_idx == 0) ? act0 : act1;
    const int my_pos_begin = (cell_idx == 0) ? p0_lo : p1_lo;
    const int my_pos_end = (cell_idx == 0) ? p0_hi : p1_hi;
    const int p_row0 = a.p0 + tile0 * kQTile + t0_rel;
    const int p_row1 = p_row0 + (8 / kGroup);
    const float score_scale = a.scale;

    const int mi = lane >> 3, rr = lane & 7;
    const int q_row = 16 * warp + 8 * (mi & 1) + rr;
    const int q_c_off = mi >> 1;
    const int k_key = 8 * (mi >> 1) + rr, k_c_off = mi & 1;
    const int v_key = 8 * (mi & 1) + rr, v_c_off = mi >> 1;

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.f;
        o[j][1] = 0.f;
        o[j][2] = 0.f;
        o[j][3] = 0.f;
    }
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};

    for (int pos_base = loop_pos_begin; pos_base < loop_stop; pos_base += kTile) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.v, kvh, pos_base, loop_stop,
                                                       raw_plane);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.v, kvh, pos_base, loop_stop, q_smem_addr + kQBytes + kD128PlaneBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, pos_base, loop_stop, true,
                                         q_smem_addr + kQBytes + kD128PlaneBytes);
        }

        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            sq[nb][0] = 0.f;
            sq[nb][1] = 0.f;
            sq[nb][2] = 0.f;
            sq[nb][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            unsigned qf[4];
            ldsm_x4(q_smem_addr + swz<kD128>(q_row, 2 * ks + q_c_off), qf);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4((q_smem_addr + kQBytes) + swz<kD128>(16 * np + k_key, 2 * ks + k_c_off),
                        kb);
                mma_16816(sq[2 * np], qf, kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf, kb[2], kb[3]);
            }
            if constexpr (IsQ8 && FastSignedF16) {
                if (ks >= 4 && ((ks - 4) & 1) == 0) {
                    const int st = (ks - 4) >> 1;
                    if (st < kQ8Steps) {
                        d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                            raw_plane, true, q_smem_addr + kQBytes + kD128PlaneBytes, st);
                    }
                }
            }
        }

        const bool full = my_act && pos_base >= my_pos_begin && pos_base + kTile <= my_pos_end &&
                          pos_base + kTile - 1 <= p_row0 &&
                          (a.window == 0 || pos_base > p_row1 - a.window);
        unsigned vis_mask = 0u;
        float bm0 = -INFINITY, bm1 = -INFINITY;
        if (full) {
            vis_mask = 0xffffu;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                sq[nb][0] = __fmul_rn(sq[nb][0], score_scale);
                sq[nb][1] = __fmul_rn(sq[nb][1], score_scale);
                sq[nb][2] = __fmul_rn(sq[nb][2], score_scale);
                sq[nb][3] = __fmul_rn(sq[nb][3], score_scale);
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int key0 = pos_base + 8 * nb + c;
                const int key1 = key0 + 1;
                const bool in0 = my_act && key0 >= my_pos_begin && key0 < my_pos_end;
                const bool in1 = my_act && key1 >= my_pos_begin && key1 < my_pos_end;
                const bool v0 = in0 && sees(a, key0, p_row0);
                const bool v1 = in1 && sees(a, key1, p_row0);
                const bool v2 = in0 && sees(a, key0, p_row1);
                const bool v3 = in1 && sees(a, key1, p_row1);
                vis_mask |= ((unsigned)v0 << (4 * nb)) | ((unsigned)v1 << (4 * nb + 1)) |
                            ((unsigned)v2 << (4 * nb + 2)) | ((unsigned)v3 << (4 * nb + 3));
                sq[nb][0] = v0 ? __fmul_rn(sq[nb][0], score_scale) : -INFINITY;
                sq[nb][1] = v1 ? __fmul_rn(sq[nb][1], score_scale) : -INFINITY;
                sq[nb][2] = v2 ? __fmul_rn(sq[nb][2], score_scale) : -INFINITY;
                sq[nb][3] = v3 ? __fmul_rn(sq[nb][3], score_scale) : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, o2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, o2));
        }

        const float m_new0 = fmaxf(m_run[0], bm0);
        const float m_new1 = fmaxf(m_run[1], bm1);
        const float m_ref0 = m_new0 == -INFINITY ? 0.f : m_new0;
        const float m_ref1 = m_new1 == -INFINITY ? 0.f : m_new1;

        float ps0 = 0.f, ps1 = 0.f;
        unsigned pa[2][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float p0 = exp_score_delta(sq[nb][0] - m_ref0);
            const float p1 = exp_score_delta(sq[nb][1] - m_ref0);
            const float p2 = exp_score_delta(sq[nb][2] - m_ref1);
            const float p3 = exp_score_delta(sq[nb][3] - m_ref1);
            if (full) {
                ps0 += normalizer_weight(true, sq[nb][0], p0) +
                       normalizer_weight(true, sq[nb][1], p1);
                ps1 += normalizer_weight(true, sq[nb][2], p2) +
                       normalizer_weight(true, sq[nb][3], p3);
            } else {
                ps0 += normalizer_weight((vis_mask >> (4 * nb)) & 1u, sq[nb][0], p0) +
                       normalizer_weight((vis_mask >> (4 * nb + 1)) & 1u, sq[nb][1], p1);
                ps1 += normalizer_weight((vis_mask >> (4 * nb + 2)) & 1u, sq[nb][2], p2) +
                       normalizer_weight((vis_mask >> (4 * nb + 3)) & 1u, sq[nb][3], p3);
            }
            const __half2 h01 = __floats2half2_rn(p0, p1);
            const __half2 h23 = __floats2half2_rn(p2, p3);
            const int ks_p = nb >> 1;
            const int hi_p = (nb & 1) << 1;
            pa[ks_p][hi_p] = *reinterpret_cast<const unsigned *>(&h01);
            pa[ks_p][hi_p + 1] = *reinterpret_cast<const unsigned *>(&h23);
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, o2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, o2);
        }

        const bool keep0 = (m_run[0] == m_new0) && (m_new0 != INFINITY);
        const bool keep1 = (m_run[1] == m_new1) && (m_new1 != INFINITY);
        const float corr0 = keep0 ? 1.f : exp_score_delta(m_run[0] - m_ref0);
        const float corr1 = keep1 ? 1.f : exp_score_delta(m_run[1] - m_ref1);
        l_run[0] = l_run[0] * corr0 + ps0;
        l_run[1] = l_run[1] * corr1 + ps1;
        m_run[0] = m_new0;
        m_run[1] = m_new1;

        if (__any_sync(0xffffffffu, !keep0)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][0] *= corr0;
                o[j][1] *= corr0;
            }
        }
        if (__any_sync(0xffffffffu, !keep1)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][2] *= corr1;
                o[j][3] *= corr1;
            }
        }

        if constexpr (!IsQ8) cp_async_wait_all();
        __syncthreads();

        const int next = pos_base + kTile;
        const bool more = next < loop_stop;
        if (more) {
            if constexpr (IsQ8 && FastSignedF16) {
                d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.k, kvh, next, loop_stop,
                                                           raw_plane);
            } else if constexpr (!IsQ8) {
                d128_issue_f16_plane<kWarps>(a, kvh, next, loop_stop, false,
                                             q_smem_addr + kQBytes);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int jp = 0; jp < 8; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans((q_smem_addr + kQBytes + kD128PlaneBytes) +
                                  swz<kD128>(16 * ks + v_key, 2 * jp + v_c_off),
                              vb);
                mma_16816(o[2 * jp], pa[ks], vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa[ks], vb[2], vb[3]);
                if constexpr (IsQ8 && FastSignedF16) {
                    if (more && ks == 1 && (jp & 3) == 0) {
                        const int st = jp >> 2;
                        if (st < kQ8Steps) {
                            d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                                raw_plane, true, q_smem_addr + kQBytes, st);
                        }
                    }
                }
            }
        }

        if (more) {
            if constexpr (IsQ8 && !FastSignedF16) {
                d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                    a, views.k, kvh, next, loop_stop, q_smem_addr + kQBytes);
            }
            if constexpr (!IsQ8) cp_async_wait_all();
            __syncthreads();
        }
    }

    if (!my_act) return;
    const int e_qtiles = (a.m + kQTile - 1) / kQTile;
    const int e_blks = kCellsPerBlk == 1 ? e_qtiles : (e_qtiles + 1) / 2;
    const int e_tile0 = kCellsPerBlk * (e_blks - 1 - (int)blockIdx.x);
    const int e_r0 = 16 * (threadIdx.x >> 5) + ((threadIdx.x & 31) >> 2);
    const int e_r1 = e_r0 + 8;
    const int e_t0 = e_r0 / kGroup, e_t1 = e_r1 / kGroup;
    const int e_cell = (kCellsPerBlk == 1) ? 0 : (e_t0 / kQTile);
    Block mb = {};
    block_of<kD128, kGroup>(a, blockIdx.z, blockIdx.y, e_tile0 + e_cell, mb);
    float *const mb_stats = mb.stats;
    float *const mb_accs = mb.accs;
    const int rr0 = (e_t0 % kQTile) * kGroup + (e_r0 % kGroup);
    const int rr1 = (e_t1 % kQTile) * kGroup + (e_r1 % kGroup);
    if ((lane & 3) == 0) {
        mb_stats[rr0 * 2] = m_run[0];
        mb_stats[rr0 * 2 + 1] = l_run[0];
        mb_stats[rr1 * 2] = m_run[1];
        mb_stats[rr1 * 2 + 1] = l_run[1];
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dim = 8 * j + c;
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr0 * kD128 + dim) =
            make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr1 * kD128 + dim) =
            make_float2(o[j][2], o[j][3]);
    }
#else
    (void)a;
    (void)views;
    __trap();
#endif
}

/* Separate G=8 (kCellsPerBlk == 2) entry point encoding inactive cells via my_pos_end = -1 so
 * ptxas 12.6 keeps <8, 8, true, true> at 0 B stack / 0 B spills on sm_86 and sm_89 without
 * shifting register allocation in the G=16 <16, 16, true, true> kernel. */
template <int kWarps, int kGroup, bool IsQ8, bool FastSignedF16 = false, bool Paged = false>
__global__ void __launch_bounds__(kWarps * 32, kWarps == 8 ? 2 : 1)
    attn_prefill_part_fa2_d128_g8_k(Args a, inference_cuda_attn_kv_pair views) {
    __shared__ int paged_invalid;
    if constexpr (Paged) {
        if (threadIdx.x == 0) paged_invalid = 0;
        __syncthreads();
    }
#if __CUDA_ARCH__ >= 800
    static_assert(kWarps == 8 || kWarps == 16, "d128 fa2 supports 8 or 16 warps");
    static_assert((kWarps * 16) % (kQTile * kGroup) == 0, "query rows fill whole partial cells");
    constexpr int kTokensPerBlk = (kWarps * 16) / kGroup;
    constexpr int kCellsPerBlk = kTokensPerBlk / kQTile;
    constexpr int kQBytes = kWarps * 16 * kD128 * 2;
    constexpr int kQ8Steps = 16 / kWarps;
    static_assert(kCellsPerBlk == 1 || kCellsPerBlk == 2, "one or two q_tile cells per CTA");
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int blk_count = kCellsPerBlk == 1 ? q_tiles : (q_tiles + 1) / 2;
    const int blk = blk_count - 1 - (int)blockIdx.x;
    const int tile0 = kCellsPerBlk * blk;
    const int kvh = blockIdx.y, s = blockIdx.z;

    Block b0 = {}, b1 = {};
    const bool act0 = block_of<kD128, kGroup>(a, s, kvh, tile0, b0);
    const bool act1 = (kCellsPerBlk == 2) && (tile0 + 1 < q_tiles) &&
                      block_of<kD128, kGroup>(a, s, kvh, tile0 + 1, b1);
    if (!act0 && !act1) return;

    const int p0_lo = b0.first + b0.k_begin, p0_hi = b0.first + b0.k_end;
    const int p1_lo = b1.first + b1.k_begin, p1_hi = b1.first + b1.k_end;
    const int loop_pos_begin = (act0 && act1) ? min(p0_lo, p1_lo) : (act0 ? p0_lo : p1_lo);
    const int loop_pos_end = (act0 && act1) ? max(p0_hi, p1_hi) : (act0 ? p0_hi : p1_hi);
    const int loop_max_p = act1 ? b1.max_p : b0.max_p;
    const int loop_stop = min(loop_pos_end, loop_max_p + 1);

    const unsigned q_smem_addr = smem_addr(dsmem);

    d128_load_q_smem<kWarps, kGroup>(a, tile0, kvh, dsmem);

    D128Q8Raw<kQ8Steps, FastSignedF16> raw_plane;
    const bool has_tile = loop_pos_begin < loop_stop;
    if constexpr (Paged) {
        if (has_tile) {
            const int lb0 = loop_pos_begin >> 7;
            const int lb1 = (loop_stop - 1) >> 7;
            for (int lb = lb0 + threadIdx.x; lb <= lb1; lb += kWarps * 32) {
                bool ok = lb >= 0 && lb < a.max_blocks;
                if (ok) {
                    const unsigned int phys = a.block_table[lb];
                    ok = phys != 0u && ((unsigned long long)phys + 1ULL) * 128ULL <=
                                           (unsigned long long)a.cache_rows;
                }
                if (!ok) atomicOr(&paged_invalid, 1);
            }
        }
        __syncthreads();
    }
    if (has_tile && (!Paged || paged_invalid == 0)) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, raw_plane);
#pragma unroll
            for (int st = 0; st < kQ8Steps; ++st)
                d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                    raw_plane, true, q_smem_addr + kQBytes, st);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, q_smem_addr + kQBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, loop_pos_begin, loop_stop, false,
                                         q_smem_addr + kQBytes);
            cp_async_wait_all();
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = (lane & 3) * 2;
    const int r0_in_blk = 16 * warp + g;
    const int t0_rel = r0_in_blk / kGroup;
    const int cell_idx = (kCellsPerBlk == 1) ? 0 : (t0_rel / kQTile);
    const bool my_act_init = (cell_idx == 0) ? act0 : act1;
    const int my_pos_begin = (cell_idx == 0) ? p0_lo : p1_lo;
    const int my_pos_end = my_act_init ? ((cell_idx == 0) ? p0_hi : p1_hi) : -1;
    const int p_row0 = a.p0 + tile0 * kQTile + t0_rel;
    const int p_row1 = p_row0 + (8 / kGroup);
    const float score_scale = a.scale;
    if constexpr (Paged) {
        if (paged_invalid != 0) {
            // Inline copy (recomputing e_tile0 via my_pos_end >= 0) keeps ptxas 12.6 at 0 B stack / 0 B spills for G=8.
            if (threadIdx.x == 0 && a.status != NULL) {
                atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
            }
            if (my_pos_end >= 0) {
                const int e_qtiles = (a.m + kQTile - 1) / kQTile;
                const int e_blks = kCellsPerBlk == 1 ? e_qtiles : (e_qtiles + 1) / 2;
                const int e_tile0 = kCellsPerBlk * (e_blks - 1 - (int)blockIdx.x);
                const int e_r0 = 16 * (threadIdx.x >> 5) + ((threadIdx.x & 31) >> 2);
                const int e_r1 = e_r0 + 8;
                const int e_t0 = e_r0 / kGroup, e_t1 = e_r1 / kGroup;
                const int e_cell = (kCellsPerBlk == 1) ? 0 : (e_t0 / kQTile);
                Block mb = {};
                block_of<kD128, kGroup>(a, blockIdx.z, blockIdx.y, e_tile0 + e_cell, mb);
                const int rr0 = (e_t0 % kQTile) * kGroup + (e_r0 % kGroup);
                const int rr1 = (e_t1 % kQTile) * kGroup + (e_r1 % kGroup);
                if ((lane & 3) == 0) {
                    mb.stats[rr0 * 2] = NAN;
                    mb.stats[rr0 * 2 + 1] = NAN;
                    mb.stats[rr1 * 2] = NAN;
                    mb.stats[rr1 * 2 + 1] = NAN;
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int dim = 8 * j + c;
                    *reinterpret_cast<float2 *>(mb.accs + (size_t)rr0 * kD128 + dim) = make_float2(NAN, NAN);
                    *reinterpret_cast<float2 *>(mb.accs + (size_t)rr1 * kD128 + dim) = make_float2(NAN, NAN);
                }
            }
            return;
        }
    }

    const int mi = lane >> 3, rr = lane & 7;
    const int q_row = 16 * warp + 8 * (mi & 1) + rr;
    const int q_c_off = mi >> 1;
    const int k_key = 8 * (mi >> 1) + rr, k_c_off = mi & 1;
    const int v_key = 8 * (mi & 1) + rr, v_c_off = mi >> 1;

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.f;
        o[j][1] = 0.f;
        o[j][2] = 0.f;
        o[j][3] = 0.f;
    }
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};

    for (int pos_base = loop_pos_begin; pos_base < loop_stop; pos_base += kTile) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.v, kvh, pos_base, loop_stop,
                                                       raw_plane);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.v, kvh, pos_base, loop_stop, q_smem_addr + kQBytes + kD128PlaneBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, pos_base, loop_stop, true,
                                         q_smem_addr + kQBytes + kD128PlaneBytes);
        }

        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            sq[nb][0] = 0.f;
            sq[nb][1] = 0.f;
            sq[nb][2] = 0.f;
            sq[nb][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            unsigned qf[4];
            ldsm_x4(q_smem_addr + swz<kD128>(q_row, 2 * ks + q_c_off), qf);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4((q_smem_addr + kQBytes) + swz<kD128>(16 * np + k_key, 2 * ks + k_c_off),
                        kb);
                mma_16816(sq[2 * np], qf, kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf, kb[2], kb[3]);
            }
            if constexpr (IsQ8 && FastSignedF16) {
                if (ks >= 4 && ((ks - 4) & 1) == 0) {
                    const int st = (ks - 4) >> 1;
                    if (st < kQ8Steps) {
                        d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                            raw_plane, true, q_smem_addr + kQBytes + kD128PlaneBytes, st);
                    }
                }
            }
        }

        const bool full = pos_base >= my_pos_begin && pos_base + kTile <= my_pos_end &&
                          pos_base + kTile - 1 <= p_row0 &&
                          (a.window == 0 || pos_base > p_row1 - a.window);
        unsigned vis_mask = 0u;
        float bm0 = -INFINITY, bm1 = -INFINITY;
        if (full) {
            vis_mask = 0xffffu;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                sq[nb][0] = __fmul_rn(sq[nb][0], score_scale);
                sq[nb][1] = __fmul_rn(sq[nb][1], score_scale);
                sq[nb][2] = __fmul_rn(sq[nb][2], score_scale);
                sq[nb][3] = __fmul_rn(sq[nb][3], score_scale);
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int key0 = pos_base + 8 * nb + c;
                const int key1 = key0 + 1;
                const bool in0 = key0 >= my_pos_begin && key0 < my_pos_end;
                const bool in1 = key1 >= my_pos_begin && key1 < my_pos_end;
                const bool v0 = in0 && sees(a, key0, p_row0);
                const bool v1 = in1 && sees(a, key1, p_row0);
                const bool v2 = in0 && sees(a, key0, p_row1);
                const bool v3 = in1 && sees(a, key1, p_row1);
                vis_mask |= ((unsigned)v0 << (4 * nb)) | ((unsigned)v1 << (4 * nb + 1)) |
                            ((unsigned)v2 << (4 * nb + 2)) | ((unsigned)v3 << (4 * nb + 3));
                sq[nb][0] = v0 ? __fmul_rn(sq[nb][0], score_scale) : -INFINITY;
                sq[nb][1] = v1 ? __fmul_rn(sq[nb][1], score_scale) : -INFINITY;
                sq[nb][2] = v2 ? __fmul_rn(sq[nb][2], score_scale) : -INFINITY;
                sq[nb][3] = v3 ? __fmul_rn(sq[nb][3], score_scale) : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, o2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, o2));
        }

        const float m_new0 = fmaxf(m_run[0], bm0);
        const float m_new1 = fmaxf(m_run[1], bm1);
        const float m_ref0 = m_new0 == -INFINITY ? 0.f : m_new0;
        const float m_ref1 = m_new1 == -INFINITY ? 0.f : m_new1;

        float ps0 = 0.f, ps1 = 0.f;
        unsigned pa[2][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float p0 = exp_score_delta(sq[nb][0] - m_ref0);
            const float p1 = exp_score_delta(sq[nb][1] - m_ref0);
            const float p2 = exp_score_delta(sq[nb][2] - m_ref1);
            const float p3 = exp_score_delta(sq[nb][3] - m_ref1);
            if (full) {
                ps0 += normalizer_weight(true, sq[nb][0], p0) +
                       normalizer_weight(true, sq[nb][1], p1);
                ps1 += normalizer_weight(true, sq[nb][2], p2) +
                       normalizer_weight(true, sq[nb][3], p3);
            } else {
                ps0 += normalizer_weight((vis_mask >> (4 * nb)) & 1u, sq[nb][0], p0) +
                       normalizer_weight((vis_mask >> (4 * nb + 1)) & 1u, sq[nb][1], p1);
                ps1 += normalizer_weight((vis_mask >> (4 * nb + 2)) & 1u, sq[nb][2], p2) +
                       normalizer_weight((vis_mask >> (4 * nb + 3)) & 1u, sq[nb][3], p3);
            }
            const __half2 h01 = __floats2half2_rn(p0, p1);
            const __half2 h23 = __floats2half2_rn(p2, p3);
            const int ks_p = nb >> 1;
            const int hi_p = (nb & 1) << 1;
            pa[ks_p][hi_p] = *reinterpret_cast<const unsigned *>(&h01);
            pa[ks_p][hi_p + 1] = *reinterpret_cast<const unsigned *>(&h23);
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, o2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, o2);
        }

        const bool keep0 = (m_run[0] == m_new0) && (m_new0 != INFINITY);
        const bool keep1 = (m_run[1] == m_new1) && (m_new1 != INFINITY);
        const float corr0 = keep0 ? 1.f : exp_score_delta(m_run[0] - m_ref0);
        const float corr1 = keep1 ? 1.f : exp_score_delta(m_run[1] - m_ref1);
        l_run[0] = l_run[0] * corr0 + ps0;
        l_run[1] = l_run[1] * corr1 + ps1;
        m_run[0] = m_new0;
        m_run[1] = m_new1;

        if (__any_sync(0xffffffffu, !keep0)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][0] *= corr0;
                o[j][1] *= corr0;
            }
        }
        if (__any_sync(0xffffffffu, !keep1)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][2] *= corr1;
                o[j][3] *= corr1;
            }
        }

        if constexpr (!IsQ8) cp_async_wait_all();
        __syncthreads();

        const int next = pos_base + kTile;
        const bool more = next < loop_stop;
        if (more) {
            if constexpr (IsQ8 && FastSignedF16) {
                d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.k, kvh, next, loop_stop,
                                                           raw_plane);
            } else if constexpr (!IsQ8) {
                d128_issue_f16_plane<kWarps>(a, kvh, next, loop_stop, false,
                                             q_smem_addr + kQBytes);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int jp = 0; jp < 8; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans((q_smem_addr + kQBytes + kD128PlaneBytes) +
                                  swz<kD128>(16 * ks + v_key, 2 * jp + v_c_off),
                              vb);
                mma_16816(o[2 * jp], pa[ks], vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa[ks], vb[2], vb[3]);
                if constexpr (IsQ8 && FastSignedF16) {
                    if (more && ks == 1 && (jp & 3) == 0) {
                        const int st = jp >> 2;
                        if (st < kQ8Steps) {
                            d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                                raw_plane, true, q_smem_addr + kQBytes, st);
                        }
                    }
                }
            }
        }

        if (more) {
            if constexpr (IsQ8 && !FastSignedF16) {
                d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                    a, views.k, kvh, next, loop_stop, q_smem_addr + kQBytes);
            }
            if constexpr (!IsQ8) cp_async_wait_all();
            __syncthreads();
        }
    }

    if (my_pos_end < 0) return;
    const int e_qtiles = (a.m + kQTile - 1) / kQTile;
    const int e_blks = kCellsPerBlk == 1 ? e_qtiles : (e_qtiles + 1) / 2;
    const int e_tile0 = kCellsPerBlk * (e_blks - 1 - (int)blockIdx.x);
    const int e_r0 = 16 * (threadIdx.x >> 5) + ((threadIdx.x & 31) >> 2);
    const int e_r1 = e_r0 + 8;
    const int e_t0 = e_r0 / kGroup, e_t1 = e_r1 / kGroup;
    const int e_cell = (kCellsPerBlk == 1) ? 0 : (e_t0 / kQTile);
    Block mb = {};
    block_of<kD128, kGroup>(a, blockIdx.z, blockIdx.y, e_tile0 + e_cell, mb);
    float *const mb_stats = mb.stats;
    float *const mb_accs = mb.accs;
    const int rr0 = (e_t0 % kQTile) * kGroup + (e_r0 % kGroup);
    const int rr1 = (e_t1 % kQTile) * kGroup + (e_r1 % kGroup);
    if ((lane & 3) == 0) {
        mb_stats[rr0 * 2] = m_run[0];
        mb_stats[rr0 * 2 + 1] = l_run[0];
        mb_stats[rr1 * 2] = m_run[1];
        mb_stats[rr1 * 2 + 1] = l_run[1];
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dim = 8 * j + c;
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr0 * kD128 + dim) =
            make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr1 * kD128 + dim) =
            make_float2(o[j][2], o[j][3]);
    }
#else
    (void)a;
    (void)views;
    __trap();
#endif
}

/* Generalized G in {2, 4} (kCellsPerBlk in {4, 8}) entry point reusing the exact same 48 KiB
 * smem tile (2 blocks/SM on sm_86+) and zero-spill layout without modifying G=8 or G=16. */
template <int kWarps, int kGroup, bool IsQ8, bool FastSignedF16 = false, bool Paged = false>
__global__ void __launch_bounds__(kWarps * 32, kWarps == 8 ? 2 : 1)
    attn_prefill_part_fa2_d128_gn_k(Args a, inference_cuda_attn_kv_pair views) {
    __shared__ int paged_invalid;
    __shared__ float l_smem[2][kWarps * 8];
    if constexpr (Paged) {
        if (threadIdx.x == 0) paged_invalid = 0;
        __syncthreads();
    }
#if __CUDA_ARCH__ >= 800
    static_assert(kWarps == 8 || kWarps == 16, "d128 fa2 supports 8 or 16 warps");
    static_assert((kWarps * 16) % (kQTile * kGroup) == 0, "query rows fill whole partial cells");
    constexpr int kTokensPerBlk = (kWarps * 16) / kGroup;
    constexpr int kCellsPerBlk = kTokensPerBlk / kQTile;
    constexpr int kQBytes = kWarps * 16 * kD128 * 2;
    constexpr int kQ8Steps = 16 / kWarps;
    static_assert(kCellsPerBlk == 4 || kCellsPerBlk == 8, "four or eight q_tile cells per CTA");
    static_assert((kQTile * kGroup) >= 16, "each warp stays strictly inside one cell");
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int blk_count = (q_tiles + kCellsPerBlk - 1) / kCellsPerBlk;
    const int blk = blk_count - 1 - (int)blockIdx.x;
    const int tile0 = kCellsPerBlk * blk;
    const int kvh = blockIdx.y, s = blockIdx.z;

    const int init_cell_idx = ((int)(threadIdx.x >> 5) * 16) / (kQTile * kGroup);
    bool any_act = false, my_act_init = false;
    int loop_pos_begin = 0, loop_pos_end = 0, loop_max_p = 0;
    int my_pos_begin = 0, my_pos_end = -1;
#pragma unroll
    for (int ci = 0; ci < kCellsPerBlk; ++ci) {
        if (tile0 + ci >= q_tiles) break;
        Block bc = {};
        if (!block_of<kD128, kGroup>(a, s, kvh, tile0 + ci, bc)) continue;
        const int lo = bc.first + bc.k_begin, hi = bc.first + bc.k_end;
        if (!any_act) {
            loop_pos_begin = lo;
            loop_pos_end = hi;
            loop_max_p = bc.max_p;
            any_act = true;
        } else {
            loop_pos_begin = min(loop_pos_begin, lo);
            loop_pos_end = max(loop_pos_end, hi);
            loop_max_p = max(loop_max_p, bc.max_p);
        }
        if (ci == init_cell_idx) {
            my_act_init = true;
            my_pos_begin = lo;
            my_pos_end = hi;
        }
    }
    if (!any_act) return;
    const int loop_stop = min(loop_pos_end, loop_max_p + 1);

    const unsigned q_smem_addr = smem_addr(dsmem);

    d128_load_q_smem<kWarps, kGroup>(a, tile0, kvh, dsmem);

    D128Q8Raw<kQ8Steps, FastSignedF16> raw_plane;
    const bool has_tile = loop_pos_begin < loop_stop;
    if constexpr (Paged) {
        if (has_tile) {
            const int lb0 = loop_pos_begin >> 7;
            const int lb1 = (loop_stop - 1) >> 7;
            for (int lb = lb0 + threadIdx.x; lb <= lb1; lb += kWarps * 32) {
                bool ok = lb >= 0 && lb < a.max_blocks;
                if (ok) {
                    const unsigned int phys = a.block_table[lb];
                    ok = phys != 0u && ((unsigned long long)phys + 1ULL) * 128ULL <=
                                           (unsigned long long)a.cache_rows;
                }
                if (!ok) atomicOr(&paged_invalid, 1);
            }
        }
        __syncthreads();
    }
    if (has_tile && (!Paged || paged_invalid == 0)) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, raw_plane);
#pragma unroll
            for (int st = 0; st < kQ8Steps; ++st)
                d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                    raw_plane, true, q_smem_addr + kQBytes, st);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.k, kvh, loop_pos_begin, loop_stop, q_smem_addr + kQBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, loop_pos_begin, loop_stop, false,
                                         q_smem_addr + kQBytes);
            cp_async_wait_all();
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = (lane & 3) * 2;
    const int r0_in_blk = 16 * warp + g;
    const int t0_rel = r0_in_blk / kGroup;
    (void)my_act_init;
    const int p_row0 = a.p0 + tile0 * kQTile + t0_rel;
    const int p_row1 = p_row0 + (8 / kGroup);
    const float score_scale = a.scale;
    if constexpr (Paged) {
        if (paged_invalid != 0) {
            d128_poison_paged_block<kWarps, kGroup, kCellsPerBlk>(a);
            return;
        }
    }

    const int mi = lane >> 3, rr = lane & 7;
    const int q_row = 16 * warp + 8 * (mi & 1) + rr;
    const int q_c_off = mi >> 1;
    const int k_key = 8 * (mi >> 1) + rr, k_c_off = mi & 1;
    const int v_key = 8 * (mi & 1) + rr, v_c_off = mi >> 1;

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.f;
        o[j][1] = 0.f;
        o[j][2] = 0.f;
        o[j][3] = 0.f;
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    // Keep running denominators in 512 B bank-conflict-free smem (private per lane%4==0) so G=2/4 hit 0 B spills.
    if ((lane & 3) == 0) { l_smem[0][warp * 8 + g] = 0.f; l_smem[1][warp * 8 + g] = 0.f; }

    for (int pos_base = loop_pos_begin; pos_base < loop_stop; pos_base += kTile) {
        if constexpr (IsQ8 && FastSignedF16) {
            d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.v, kvh, pos_base, loop_stop,
                                                       raw_plane);
        } else if constexpr (IsQ8) {
            d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                a, views.v, kvh, pos_base, loop_stop, q_smem_addr + kQBytes + kD128PlaneBytes);
        } else {
            d128_issue_f16_plane<kWarps>(a, kvh, pos_base, loop_stop, true,
                                         q_smem_addr + kQBytes + kD128PlaneBytes);
        }

        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            sq[nb][0] = 0.f;
            sq[nb][1] = 0.f;
            sq[nb][2] = 0.f;
            sq[nb][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            unsigned qf[4];
            ldsm_x4(q_smem_addr + swz<kD128>(q_row, 2 * ks + q_c_off), qf);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4((q_smem_addr + kQBytes) + swz<kD128>(16 * np + k_key, 2 * ks + k_c_off),
                        kb);
                mma_16816(sq[2 * np], qf, kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf, kb[2], kb[3]);
            }
            if constexpr (IsQ8 && FastSignedF16) {
                if (ks >= 4 && ((ks - 4) & 1) == 0) {
                    const int st = (ks - 4) >> 1;
                    if (st < kQ8Steps) {
                        d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                            raw_plane, true, q_smem_addr + kQBytes + kD128PlaneBytes, st);
                    }
                }
            }
        }

        const bool full = pos_base >= my_pos_begin && pos_base + kTile <= my_pos_end &&
                          pos_base + kTile - 1 <= p_row0 &&
                          (a.window == 0 || pos_base > p_row1 - a.window);
        unsigned vis_mask = 0u;
        float bm0 = -INFINITY, bm1 = -INFINITY;
        if (full) {
            vis_mask = 0xffffu;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                sq[nb][0] = __fmul_rn(sq[nb][0], score_scale);
                sq[nb][1] = __fmul_rn(sq[nb][1], score_scale);
                sq[nb][2] = __fmul_rn(sq[nb][2], score_scale);
                sq[nb][3] = __fmul_rn(sq[nb][3], score_scale);
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int key0 = pos_base + 8 * nb + c;
                const int key1 = key0 + 1;
                const bool in0 = key0 >= my_pos_begin && key0 < my_pos_end;
                const bool in1 = key1 >= my_pos_begin && key1 < my_pos_end;
                const bool v0 = in0 && sees(a, key0, p_row0);
                const bool v1 = in1 && sees(a, key1, p_row0);
                const bool v2 = in0 && sees(a, key0, p_row1);
                const bool v3 = in1 && sees(a, key1, p_row1);
                vis_mask |= ((unsigned)v0 << (4 * nb)) | ((unsigned)v1 << (4 * nb + 1)) |
                            ((unsigned)v2 << (4 * nb + 2)) | ((unsigned)v3 << (4 * nb + 3));
                sq[nb][0] = v0 ? __fmul_rn(sq[nb][0], score_scale) : -INFINITY;
                sq[nb][1] = v1 ? __fmul_rn(sq[nb][1], score_scale) : -INFINITY;
                sq[nb][2] = v2 ? __fmul_rn(sq[nb][2], score_scale) : -INFINITY;
                sq[nb][3] = v3 ? __fmul_rn(sq[nb][3], score_scale) : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, o2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, o2));
        }

        const float m_new0 = fmaxf(m_run[0], bm0);
        const float m_new1 = fmaxf(m_run[1], bm1);
        const float m_ref0 = m_new0 == -INFINITY ? 0.f : m_new0;
        const float m_ref1 = m_new1 == -INFINITY ? 0.f : m_new1;

        float ps0 = 0.f, ps1 = 0.f;
        unsigned pa[2][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float p0 = exp_score_delta(sq[nb][0] - m_ref0);
            const float p1 = exp_score_delta(sq[nb][1] - m_ref0);
            const float p2 = exp_score_delta(sq[nb][2] - m_ref1);
            const float p3 = exp_score_delta(sq[nb][3] - m_ref1);
            if (full) {
                ps0 += normalizer_weight(true, sq[nb][0], p0) +
                       normalizer_weight(true, sq[nb][1], p1);
                ps1 += normalizer_weight(true, sq[nb][2], p2) +
                       normalizer_weight(true, sq[nb][3], p3);
            } else {
                ps0 += normalizer_weight((vis_mask >> (4 * nb)) & 1u, sq[nb][0], p0) +
                       normalizer_weight((vis_mask >> (4 * nb + 1)) & 1u, sq[nb][1], p1);
                ps1 += normalizer_weight((vis_mask >> (4 * nb + 2)) & 1u, sq[nb][2], p2) +
                       normalizer_weight((vis_mask >> (4 * nb + 3)) & 1u, sq[nb][3], p3);
            }
            const __half2 h01 = __floats2half2_rn(p0, p1);
            const __half2 h23 = __floats2half2_rn(p2, p3);
            const int ks_p = nb >> 1;
            const int hi_p = (nb & 1) << 1;
            pa[ks_p][hi_p] = *reinterpret_cast<const unsigned *>(&h01);
            pa[ks_p][hi_p + 1] = *reinterpret_cast<const unsigned *>(&h23);
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, o2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, o2);
        }

        const bool keep0 = (m_run[0] == m_new0) && (m_new0 != INFINITY);
        const bool keep1 = (m_run[1] == m_new1) && (m_new1 != INFINITY);
        const float corr0 = keep0 ? 1.f : exp_score_delta(m_run[0] - m_ref0);
        const float corr1 = keep1 ? 1.f : exp_score_delta(m_run[1] - m_ref1);
        if ((lane & 3) == 0) {
            const int li = warp * 8 + g;
            l_smem[0][li] = l_smem[0][li] * corr0 + ps0;
            l_smem[1][li] = l_smem[1][li] * corr1 + ps1;
        }
        m_run[0] = m_new0;
        m_run[1] = m_new1;

        if (__any_sync(0xffffffffu, !keep0)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][0] *= corr0;
                o[j][1] *= corr0;
            }
        }
        if (__any_sync(0xffffffffu, !keep1)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][2] *= corr1;
                o[j][3] *= corr1;
            }
        }

        if constexpr (!IsQ8) cp_async_wait_all();
        __syncthreads();

        const int next = pos_base + kTile;
        const bool more = next < loop_stop;
        if (more) {
            if constexpr (IsQ8 && FastSignedF16) {
                d128_load_q8_plane<kWarps, kQ8Steps, true, Paged>(a, views.k, kvh, next, loop_stop,
                                                           raw_plane);
            } else if constexpr (!IsQ8) {
                d128_issue_f16_plane<kWarps>(a, kvh, next, loop_stop, false,
                                             q_smem_addr + kQBytes);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int jp = 0; jp < 8; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans((q_smem_addr + kQBytes + kD128PlaneBytes) +
                                  swz<kD128>(16 * ks + v_key, 2 * jp + v_c_off),
                              vb);
                mma_16816(o[2 * jp], pa[ks], vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa[ks], vb[2], vb[3]);
                if constexpr (IsQ8 && FastSignedF16) {
                    if (more && ks == 1 && (jp & 3) == 0) {
                        const int st = jp >> 2;
                        if (st < kQ8Steps) {
                            d128_store_q8_plane_step<kWarps, kQ8Steps, true>(
                                raw_plane, true, q_smem_addr + kQBytes, st);
                        }
                    }
                }
            }
        }

        if (more) {
            if constexpr (IsQ8 && !FastSignedF16) {
                d128_load_store_q8_generic<kWarps, kQ8Steps, Paged>(
                    a, views.k, kvh, next, loop_stop, q_smem_addr + kQBytes);
            }
            if constexpr (!IsQ8) cp_async_wait_all();
            __syncthreads();
        }
    }

    if (my_pos_end < 0) return;
    const int e_qtiles = (a.m + kQTile - 1) / kQTile;
    const int e_blks = (e_qtiles + kCellsPerBlk - 1) / kCellsPerBlk;
    const int e_tile0 = kCellsPerBlk * (e_blks - 1 - (int)blockIdx.x);
    const int e_r0 = 16 * (threadIdx.x >> 5) + ((threadIdx.x & 31) >> 2);
    const int e_r1 = e_r0 + 8;
    const int e_t0 = e_r0 / kGroup, e_t1 = e_r1 / kGroup;
    const int e_cell = e_t0 / kQTile;
    Block mb = {};
    block_of<kD128, kGroup>(a, blockIdx.z, blockIdx.y, e_tile0 + e_cell, mb);
    float *const mb_stats = mb.stats;
    float *const mb_accs = mb.accs;
    const int rr0 = (e_t0 % kQTile) * kGroup + (e_r0 % kGroup);
    const int rr1 = (e_t1 % kQTile) * kGroup + (e_r1 % kGroup);
    if ((lane & 3) == 0) {
        mb_stats[rr0 * 2] = m_run[0];
        mb_stats[rr0 * 2 + 1] = l_smem[0][warp * 8 + g];
        mb_stats[rr1 * 2] = m_run[1];
        mb_stats[rr1 * 2 + 1] = l_smem[1][warp * 8 + g];
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dim = 8 * j + c;
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr0 * kD128 + dim) =
            make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(mb_accs + (size_t)rr1 * kD128 + dim) =
            make_float2(o[j][2], o[j][3]);
    }
#else
    (void)a;
    (void)views;
    __trap();
#endif
}
