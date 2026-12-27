/*
 * The per-type block decoders of the in-house dequantizing GEMM (gemm_dq.cu). A decoder is a
 * struct with the block geometry of its GGUF type and `decode_chunk`, which writes the 64
 * dequantized halves of one 64-value slice (chunk) of one on-disk block, straight into the
 * shared-memory weight tile. The layouts are the GGUF block layouts, read out in this
 * engine's own structure (the CPU oracle that checks them is weights/gguf_dequant.rs).
 *
 * A new quant type adds a decoder here, not a kernel: gemm_dq.cu is generic over the decoder.
 */
#ifndef INFERENCE_CUDA_PREFILL_GEMM_DQ_DECODERS_CUH
#define INFERENCE_CUDA_PREFILL_GEMM_DQ_DECODERS_CUH

#include <cuda_fp16.h>

#include <stdint.h>

/* The lookup tables of the codebook types ride by-value kernel arguments (never a
 * __constant__ definition: native/constant_bank_guard.rs keeps those out of the tree, and its
 * comment says why). */
#include "resident/gguf_decode.cuh"

namespace gemm_dq {

__device__ __forceinline__ float half_at(const unsigned char *p) {
    __half raw;
    memcpy(&raw, p, sizeof(raw));
    return __half2float(raw);
}

/* Q5_K block layout (176 bytes for 256 values, split into 8 groups of 32): an f16 value
 * scale at +0, an f16 offset scale at +2, 12 packed 6-bit group factors at +4, 32 high-bit
 * bytes at +16, 128 4-bit code bytes at +48. Group g carries a 6-bit multiplier and 6-bit
 * offset, and value i of the block weighs
 *   (value_scale * mult[g]) * (code_i + 16 * high_i) - offset_scale * offs[g].
 * The factor bytes unpack by scale_min_k4 (resident/k4_scales.cuh).
 *
 * Chunk c (0..3) of a Q5_K block carries values [64c, 64c+64): part 0 decodes group 2c
 * (low code nibbles + high bit 2c) into dst[0..32), part 1 decodes group 2c+1 (high nibbles
 * + high bit 2c+1) into dst[32..64). Each part unpacks only its own group factor and stores
 * packed __half2 pairs to shared memory. */
struct Q5kDecoder {
    static const int kQK = 256;
    static const int kBlockBytes = 176;
    static const int kChunkBlocks = 1;
    static const int kTabWords = 4;
    static const int kHostTabWords = 0;
    static const int kParts = 2;

    __device__ static int chunk_block_off(int c) { return c >> 2; }

    /* c is the raw 64-value chunk index along k (0..k/64); the slice inside this block is
     * c mod 4, because four chunks share one 256-value block. */
    __device__ static void decode_chunk(const unsigned char *block, int c, __half *dst,
                                        const uint32_t *, int part) {
        c &= 3;
        const int g = 2 * c + part;
        unsigned sc, mn;
        scale_min_k4(block + 4, g, sc, mn);
        const float mul = half_at(block) * (float)sc;
        const float off = half_at(block + 2) * (float)mn;
        const unsigned bit = 1u << g;
        const unsigned char *high = block + 16;
        const unsigned char *codes = block + 48 + 32 * c;
        __half *out = dst + 32 * part;
        #pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const unsigned char c0 = codes[l];
            const unsigned char c1 = codes[l + 1];
            const unsigned char h0 = high[l];
            const unsigned char h1 = high[l + 1];
            const int n0 = part ? (c0 >> 4) : (c0 & 0x0f);
            const int n1 = part ? (c1 >> 4) : (c1 & 0x0f);
            const float v0 = (float)(n0 + ((h0 & bit) ? 16 : 0));
            const float v1 = (float)(n1 + ((h1 & bit) ? 16 : 0));
            *reinterpret_cast<__half2 *>(out + l) =
                __floats2half2_rn(fmaf(mul, v0, -off), fmaf(mul, v1, -off));
        }
    }
};

/* Q4_K block layout (144 bytes for 256 values, 8 groups of 32): an f16 value scale at +0, an
 * f16 offset scale at +2, the same 12 packed 6-bit group factors as Q5_K at +4, and 128 code
 * bytes at +16 whose byte j holds the codes of values j (low nibble) and j + 128 (high
 * nibble). Value i of group g weighs (value_scale * mult[g]) * code - offset_scale * offs[g]. */
struct Q4kDecoder {
    static const int kQK = 256;
    static const int kBlockBytes = 144;
    static const int kChunkBlocks = 1;
    static const int kTabWords = 4;
    static const int kHostTabWords = 0;
    static const int kParts = 2;

    __device__ static int chunk_block_off(int c) { return c >> 2; }

    /* Chunk c (0..3) carries values [64c, 64c+64): part 0 decodes low nibbles against group 2c
     * into dst[0..32), part 1 decodes high nibbles against group 2c+1 into dst[32..64). */
    __device__ static void decode_chunk(const unsigned char *block, int c, __half *dst,
                                        const uint32_t *, int part) {
        c &= 3;
        const int g = 2 * c + part;
        unsigned sc, mn;
        scale_min_k4(block + 4, g, sc, mn);
        const float mul = half_at(block) * (float)sc;
        const float off = half_at(block + 2) * (float)mn;
        const unsigned char *codes = block + 16 + 32 * c;
        __half *out = dst + 32 * part;
        #pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const float v0 = (float)(part ? (codes[l] >> 4) : (codes[l] & 0x0f));
            const float v1 = (float)(part ? (codes[l + 1] >> 4) : (codes[l + 1] & 0x0f));
            *reinterpret_cast<__half2 *>(out + l) =
                __floats2half2_rn(fmaf(mul, v0, -off), fmaf(mul, v1, -off));
        }
    }
};

/* Q6_K block layout (210 bytes for 256 values, 16 groups of 16): 128 code bytes at +0 (the
 * low 4 bits of values [0,128), then of [128,256)), 32 bytes at +128 holding bits 4-5 of value
 * l and bits 6-7 of value l+16 of each 32-value quarter q at byte 32q + l, 16 signed 8-bit
 * group scales at +192 and an f16 value scale at +208. Value i weighs value_scale *
 * scales[i / 16] * (code - 32). */
struct Q6kDecoder {
    static const int kQK = 256;
    static const int kBlockBytes = 210;
    static const int kChunkBlocks = 1;
    static const int kTabWords = 4;
    static const int kHostTabWords = 0;
    static const int kParts = 2;

    __device__ static int chunk_block_off(int c) { return c >> 2; }

    /* Chunk c (0..3) carries values [64c, 64c+64): part 0 decodes l=0..15 (group scale pair
     * scales[0], scales[2]) and part 1 decodes l=16..31 (group scale pair scales[1], scales[3]),
     * hoisting both group scales out of the 16-value inner loop. */
    __device__ static void decode_chunk(const unsigned char *block, int c, __half *dst,
                                        const uint32_t *, int part) {
        c &= 3;
        const int half = c >> 1;
        const int nibble = c & 1;
        const float d = half_at(block + 208);
        const unsigned char *ql = block + 64 * half;
        const unsigned char *qh = block + 128 + 32 * half;
        const signed char *scales =
            reinterpret_cast<const signed char *>(block + 192 + 8 * half + 4 * nibble);
        const float s1 = d * (float)scales[part];
        const float s2 = d * (float)scales[part + 2];
        const unsigned shift = 4 * nibble;
        const int base = 16 * part;
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int l0 = base + i;
            const int l1 = l0 + 1;
            const unsigned h0 = qh[l0];
            const unsigned h1 = qh[l1];
            const int lo1_0 = nibble ? (ql[l0] >> 4) : (ql[l0] & 0x0f);
            const int lo1_1 = nibble ? (ql[l1] >> 4) : (ql[l1] & 0x0f);
            const int lo2_0 = nibble ? (ql[l0 + 32] >> 4) : (ql[l0 + 32] & 0x0f);
            const int lo2_1 = nibble ? (ql[l1 + 32] >> 4) : (ql[l1 + 32] & 0x0f);
            const float q1_0 = (float)(lo1_0 | ((int)((h0 >> shift) & 3) << 4)) - 32.0f;
            const float q1_1 = (float)(lo1_1 | ((int)((h1 >> shift) & 3) << 4)) - 32.0f;
            const float q2_0 = (float)(lo2_0 | ((int)((h0 >> (shift + 2)) & 3) << 4)) - 32.0f;
            const float q2_1 = (float)(lo2_1 | ((int)((h1 >> (shift + 2)) & 3) << 4)) - 32.0f;
            *reinterpret_cast<__half2 *>(dst + l0) = __floats2half2_rn(s1 * q1_0, s1 * q1_1);
            *reinterpret_cast<__half2 *>(dst + 32 + l0) = __floats2half2_rn(s2 * q2_0, s2 * q2_1);
        }
    }
};

/* Q4_0 block layout (18 bytes for 32 values): an f16 scale d at +0, then 16 code bytes at
 * +2 whose byte j holds the codes of values j (low nibble) and j + 16 (high nibble); value i
 * of the block is d * (code_i - 8). A 64-value chunk is exactly two whole blocks, so the
 * row's chunk-c blocks start at block 2c. */
struct Q40Decoder {
    static const int kQK = 32;
    static const int kBlockBytes = 18;
    static const int kChunkBlocks = 2;
    static const int kTabWords = 4;
    static const int kHostTabWords = 0;
    static const int kParts = 2;

    __device__ static int chunk_block_off(int c) { return 2 * c; }

    /* Each part decodes one 32-value block of the 2-block chunk. */
    __device__ static void decode_chunk(const unsigned char *chunk, int c, __half *dst,
                                        const uint32_t *, int part) {
        (void)c;
        const unsigned char *blk = chunk + 18 * part;
        const float d = half_at(blk);
        __half *out = dst + 32 * part;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const unsigned char c0 = blk[2 + j];
            const unsigned char c1 = blk[3 + j];
            *reinterpret_cast<__half2 *>(out + j) = __floats2half2_rn(
                d * (float)((c0 & 0x0f) - 8), d * (float)((c1 & 0x0f) - 8));
            *reinterpret_cast<__half2 *>(out + 16 + j) = __floats2half2_rn(
                d * (float)((c0 >> 4) - 8), d * (float)((c1 >> 4) - 8));
        }
    }
};

/* Q3_K block layout (110 bytes for 256 values), per the CPU oracle of
 * weights/gguf_dequant.rs (the ggml reference `dequantize_row_q3_K`): 32
 * hmask bytes at +0, 64 qs bytes at +32, 12 packed 6-bit sub-scale bytes at
 * +96, the f16 super scale at +108. A 256-value block is two 128-value
 * halves; each half reads qs[32*half..) with lane j (0..4) at bit pair 2*j,
 * groups of 16 at +16, and its hmask bit 4*half + j of hmask[r] (set
 * subtracts 0, clear 4); the
 * 16 sub-scales come from the aux shuffle (see `scale_of`) biased by 32. */
struct Q3kDecoder {
    static const int kQK = 256;
    static const int kBlockBytes = 110;
    static const int kChunkBlocks = 1;
    static const int kTabWords = 4;
    static const int kHostTabWords = 0;
    static const int kParts = 2;

    __device__ static int chunk_block_off(int c) { return c >> 2; }

    /* One of the 16 packed 6-bit sub-scales of the ggml aux shuffle (the CPU
     * oracle's aux[0..3] expansion, addressed directly): scale `is` is byte
     * is&3 of row is>>2, low nibble of ks[(row&1)*4 + byte] at shift
     * 4*(row>>1), plus the 2-bit high field of ks[8+byte] at shift 2*row. */
    __device__ static int scale_of(const unsigned char *ks, int is) {
        const int row = is >> 2;
        const int byte = is & 3;
        const int lo = (ks[(row & 1) * 4 + byte] >> (4 * (row >> 1))) & 0x0f;
        const int hi = ((ks[8 + byte] >> (2 * row)) & 0x03) << 4;
        return lo | hi;
    }

    /* Part 0 decodes the first 32-value lane of the chunk, part 1 decodes the second, hoisting
     * both 16-value sub-scales out of the inner loop. */
    __device__ static void decode_chunk(const unsigned char *block, int c, __half *dst,
                                        const uint32_t *, int part) {
        c &= 3;
        const int half = c >> 1;
        const int j = 2 * (c & 1) + part;
        const float d = half_at(block + 108);
        const unsigned char *hm = block;
        const unsigned char *qs = block + 32 + 32 * half;
        const unsigned char *ks = block + 96;
        const float dl0 = d * (float)(scale_of(ks, half * 8 + 2 * j) - 32);
        const float dl1 = d * (float)(scale_of(ks, half * 8 + 2 * j + 1) - 32);
        const unsigned qshift = 2 * j;
        const unsigned hbit = 1u << (4 * half + j);
        __half *out = dst + 32 * part;
        #pragma unroll
        for (int l = 0; l < 16; l += 2) {
            const int q0_0 = (int)((qs[l] >> qshift) & 3) - ((hm[l] & hbit) == 0 ? 4 : 0);
            const int q0_1 = (int)((qs[l + 1] >> qshift) & 3) - ((hm[l + 1] & hbit) == 0 ? 4 : 0);
            *reinterpret_cast<__half2 *>(out + l) =
                __floats2half2_rn(dl0 * (float)q0_0, dl0 * (float)q0_1);
            const int q1_0 =
                (int)((qs[16 + l] >> qshift) & 3) - ((hm[16 + l] & hbit) == 0 ? 4 : 0);
            const int q1_1 =
                (int)((qs[17 + l] >> qshift) & 3) - ((hm[17 + l] & hbit) == 0 ? 4 : 0);
            *reinterpret_cast<__half2 *>(out + 16 + l) =
                __floats2half2_rn(dl1 * (float)q1_0, dl1 * (float)q1_1);
        }
    }
};

/* The window decoders of the in-house codebook matvec (resident/gguf_decode.cuh) as GEMM
 * decoders: a 64-value chunk is two 32-value windows. For the 256-value blocks (and Q2_0's
 * 64-value block) the chunk is a slice of one block and windows 2 * (c mod (windows / 2)) and
 * the next; IQ4_NL's 32-value blocks put two whole blocks in a chunk. The lookup table of the
 * type is the shared-memory copy the kernel stages from its by-value argument. */
template <class T>
struct WindowDecoder {
    static const int kQK = 32 * T::kWinPerBlock;
    static const int kBlockBytes = T::kBlockBytes;
    static const int kChunkBlocks = T::kWinPerBlock >= 2 ? 1 : 2;
    static const int kTabWords = T::kTabWords;
    static const int kHostTabWords = T::kHostTabWords;
    static const int kParts = 2;
    /* The raw chunk is staged in 16-byte words only when its size is a multiple of 16, which
     * needs a 16-byte aligned weight; the window types stage bytes and need two. */
    static_assert(((T::kWinPerBlock >= 2 ? 1 : 2) * T::kBlockBytes) % 16 != 0,
                  "a window type whose chunk is a multiple of 16 bytes would need 16-byte alignment");

    __device__ static int chunk_block_off(int c) {
        return T::kWinPerBlock >= 2 ? c / (T::kWinPerBlock / 2) : 2 * c;
    }

    /* Exact int8x4 -> two __half2 scaled by s2 (same IEEE-754 fp16 1152.0 bias trick as
     * relative_attention.cu). Caller verifies s2 is bit-exact fp16 (no double rounding) and
     * |scale| is zero or in [2^-14, 511] so neither subnormal precision loss nor fp16 overflow
     * can occur; the 11-bit fp16 scale times 7-bit integer has <= 18 bits and rounds once. */
    __device__ __forceinline__ static void i8x4_to_h2x2(uint32_t w, __half2 s2, __half2 &h0,
                                                        __half2 &h1) {
        const uint32_t u = w ^ 0x80808080u;
        const uint32_t p0 = __byte_perm(u, 0x64006400u, 0x7150u);
        const uint32_t p1 = __byte_perm(u, 0x64006400u, 0x7352u);
        const __half2 bias = __halves2half2(__short_as_half(0x6480), __short_as_half(0x6480));
        h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias), s2);
        h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias), s2);
    }

    __device__ static void write_window(const gguf::Win &wn, __half *dst) {
        if constexpr (!T::kHasAdd && !T::kHasMin) {
            if constexpr (T::kWinPerBlock <= 2) {
                /* 32- and 64-value blocks (IQ4_NL, Q5_0, Q8_0, Q2_0) carry a raw fp16 scale
                 * directly in s0/s1 (and MXFP4 carries a UE8M0 power-of-two scale); when `ok0 && ok1`
                 * holds, half2 multiply is bit-exact to f32 multiply + f16 round. */
                const __half hs0 = __float2half_rn(wn.s0);
                const __half hs1 = __float2half_rn(wn.s1);
                const float a0 = fabsf(wn.s0);
                const float a1 = fabsf(wn.s1);
                const bool ok0 = (__half2float(hs0) == wn.s0) &&
                                 (a0 >= 6.1035156e-5f || wn.s0 == 0.0f) && a0 <= 511.0f;
                const bool ok1 = (__half2float(hs1) == wn.s1) &&
                                 (a1 >= 6.1035156e-5f || wn.s1 == 0.0f) && a1 <= 511.0f;
                if (ok0 && ok1) {
                    const __half2 s0 = __halves2half2(hs0, hs0);
                    const __half2 s1 = __halves2half2(hs1, hs1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        __half2 h0, h1;
                        i8x4_to_h2x2(static_cast<uint32_t>(wn.w[i]), s0, h0, h1);
                        *reinterpret_cast<__half2 *>(dst + 4 * i) = h0;
                        *reinterpret_cast<__half2 *>(dst + 4 * i + 2) = h1;
                    }
#pragma unroll
                    for (int i = 4; i < 8; ++i) {
                        __half2 h0, h1;
                        i8x4_to_h2x2(static_cast<uint32_t>(wn.w[i]), s1, h0, h1);
                        *reinterpret_cast<__half2 *>(dst + 4 * i) = h0;
                        *reinterpret_cast<__half2 *>(dst + 4 * i + 2) = h1;
                    }
                    return;
                }
            }
            const float s0 = wn.s0;
            const float s1 = wn.s1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = i < 4 ? s0 : s1;
                const uint32_t w = static_cast<uint32_t>(wn.w[i]);
                const float f0 = __fmul_rn(s, (float)(int)(signed char)(w & 0xFFu));
                const float f1 = __fmul_rn(s, (float)(int)(signed char)((w >> 8) & 0xFFu));
                const float f2 = __fmul_rn(s, (float)(int)(signed char)((w >> 16) & 0xFFu));
                const float f3 = __fmul_rn(s, (float)(int)(signed char)((w >> 24) & 0xFFu));
                *reinterpret_cast<__half2 *>(dst + 4 * i) = __floats2half2_rn(f0, f1);
                *reinterpret_cast<__half2 *>(dst + 4 * i + 2) = __floats2half2_rn(f2, f3);
            }
            return;
        } else {
            #pragma unroll
            for (int j = 0; j < 32; j += 2) {
                *reinterpret_cast<__half2 *>(dst + j) = __floats2half2_rn(
                    gguf::window_value<T>(wn, j), gguf::window_value<T>(wn, j + 1));
            }
        }
    }

    __device__ static void decode_chunk(const unsigned char *chunk, int c, __half *dst,
                                        const uint32_t *tab, int h) {
        gguf::Win wn;
        if constexpr (T::kWinPerBlock >= 2) {
            const int first = 2 * (c % (T::kWinPerBlock / 2));
            T::decode(T::load(chunk, first + h), tab, wn);
        } else {
            T::decode(T::load(chunk + h * T::kBlockBytes, 0), tab, wn);
        }
        write_window(wn, dst + 32 * h);
    }
};

}  // namespace gemm_dq

#endif /* INFERENCE_CUDA_PREFILL_GEMM_DQ_DECODERS_CUH */
