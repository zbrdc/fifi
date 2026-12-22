//! Shared digest and checksum helpers with hardware dispatch where available.
//!
//! - SHA-256: `sha2` 0.10.9 dispatches to x86 hardware SHA instructions automatically on
//!   `x86`/`x86_64`, while using its pure-Rust software backend on `aarch64` without the
//!   `sha2-asm` crate. Calling macOS `libSystem` `CommonCrypto` `CC_SHA256*` enables ARMv8
//!   `FEAT_SHA256` with zero extra dependencies and bit-identical FIPS 180-4 output.
//! - CRC32C (Castagnoli `0x82f6_3b78`): dispatches to runtime-detected ARMv8 CRC instructions on
//!   `aarch64` and SSE4.2 on `x86_64`, falling back to the slice-by-8 software table elsewhere.

/// Computes the SHA-256 digest of `bytes`.
pub(crate) fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if let Ok(len) = u32::try_from(bytes.len()) {
            let mut out = [0u8; 32];
            // SAFETY: `bytes.as_ptr()` is valid for `len` bytes (0 is allowed by CommonCrypto)
            // and `out` holds 32 writable bytes (`CC_SHA256_DIGEST_LENGTH`).
            #[allow(unsafe_code, reason = "macOS libSystem CommonCrypto CC_SHA256 FFI")]
            unsafe {
                macos_cc::CC_SHA256(bytes.as_ptr(), len, out.as_mut_ptr());
            }
            return out;
        }
        let mut h = FastSha256::new();
        h.update(bytes);
        h.finalize()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        use sha2::Digest;
        sha2::Sha256::digest(bytes).into()
    }
}

/// Streaming SHA-256 hasher backed by `CommonCrypto` on Apple Silicon and `sha2::Sha256` elsewhere.
#[derive(Clone)]
pub(crate) struct FastSha256 {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ctx: macos_cc::CcSha256Ctx,
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    inner: sha2::Sha256,
}

impl FastSha256 {
    pub(crate) fn new() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut ctx = macos_cc::CcSha256Ctx::zeroed();
            // SAFETY: `ctx` matches macOS SDK `CC_SHA256_CTX` (`size=104, align=4`).
            #[allow(unsafe_code, reason = "macOS libSystem CommonCrypto CC_SHA256 FFI")]
            let rc = unsafe { macos_cc::CC_SHA256_Init(&mut ctx) };
            debug_assert_eq!(rc, 1);
            Self { ctx }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            use sha2::Digest;
            Self {
                inner: sha2::Sha256::new(),
            }
        }
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            for chunk in bytes.chunks(u32::MAX as usize) {
                // SAFETY: `ctx` is initialized and `chunk` is valid for `chunk.len() <= u32::MAX`.
                #[allow(unsafe_code, reason = "macOS libSystem CommonCrypto CC_SHA256 FFI")]
                let rc = unsafe {
                    macos_cc::CC_SHA256_Update(&mut self.ctx, chunk.as_ptr(), chunk.len() as u32)
                };
                debug_assert_eq!(rc, 1);
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            use sha2::Digest;
            self.inner.update(bytes);
        }
    }

    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(unused_mut)
    )]
    pub(crate) fn finalize(mut self) -> [u8; 32] {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut out = [0u8; 32];
            // SAFETY: `self.ctx` is initialized and `out` holds 32 writable bytes.
            #[allow(unsafe_code, reason = "macOS libSystem CommonCrypto CC_SHA256 FFI")]
            let rc = unsafe { macos_cc::CC_SHA256_Final(out.as_mut_ptr(), &mut self.ctx) };
            debug_assert_eq!(rc, 1);
            out
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            use sha2::Digest;
            self.inner.finalize().into()
        }
    }
}

impl std::io::Write for FastSha256 {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod macos_cc {
    /// ABI-compatible storage for macOS `CC_SHA256_CTX` (`sizeof=104`, `align=4`).
    #[repr(C, align(4))]
    #[derive(Clone, Copy)]
    pub(super) struct CcSha256Ctx([u8; 104]);

    impl CcSha256Ctx {
        pub(super) const fn zeroed() -> Self {
            Self([0u8; 104])
        }
    }

    #[link(name = "System")]
    #[allow(unsafe_code, reason = "macOS libSystem CommonCrypto CC_SHA256 FFI")]
    unsafe extern "C" {
        pub(super) fn CC_SHA256(data: *const u8, len: u32, md: *mut u8) -> *mut u8;
        pub(super) fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> i32;
        pub(super) fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const u8, len: u32) -> i32;
        pub(super) fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> i32;
    }
}

/// CRC32C (reflected Castagnoli `0x82f6_3b78`, initial and final XOR `0xffff_ffff`).
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_resume(0xffff_ffff, bytes) ^ 0xffff_ffff
}

/// Resumes a running CRC32C computation over `bytes`.
pub(crate) fn crc32c_resume(state: u32, bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: guarded by runtime detection of the `crc` feature.
            #[allow(unsafe_code, reason = "runtime-detected ARMv8 CRC32C intrinsics")]
            return unsafe { crc32c_aarch64_resume(state, bytes) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: guarded by runtime detection of the `sse4.2` feature.
            #[allow(
                unsafe_code,
                reason = "runtime-detected x86_64 SSE4.2 CRC32C intrinsics"
            )]
            return unsafe { crc32c_x86_64_resume(state, bytes) };
        }
    }
    crc32c_sw_resume(state, bytes)
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CRC32C_ILP_BLOCK: usize = 4096;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CRC32C_ILP_SUPERBLOCK: usize = CRC32C_ILP_BLOCK * 3;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn crc32c_gf2_mat_vec(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while vec != 0 {
        if vec & 1 != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn crc32c_gf2_mat_sq(sq: &mut [u32; 32], mat: &[u32; 32]) {
    for (n, slot) in sq.iter_mut().enumerate() {
        *slot = crc32c_gf2_mat_vec(mat, mat[n]);
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn crc32c_shift_ops() -> &'static ([u32; 32], [u32; 32]) {
    static OPS: std::sync::OnceLock<([u32; 32], [u32; 32])> = std::sync::OnceLock::new();
    OPS.get_or_init(|| {
        let build = |len: usize| -> [u32; 32] {
            let mut odd = [0u32; 32];
            odd[0] = 0x82f6_3b78;
            for (i, slot) in odd[1..].iter_mut().enumerate() {
                *slot = 1u32 << i;
            }
            let mut even = [0u32; 32];
            crc32c_gf2_mat_sq(&mut even, &odd);
            crc32c_gf2_mat_sq(&mut odd, &even);
            let mut res = [0u32; 32];
            for (i, slot) in res.iter_mut().enumerate() {
                *slot = 1u32 << i;
            }
            let mut n = len;
            loop {
                crc32c_gf2_mat_sq(&mut even, &odd);
                if n & 1 != 0 {
                    let mut next = [0u32; 32];
                    for (i, slot) in next.iter_mut().enumerate() {
                        *slot = crc32c_gf2_mat_vec(&even, res[i]);
                    }
                    res = next;
                }
                n >>= 1;
                if n == 0 {
                    break;
                }
                crc32c_gf2_mat_sq(&mut odd, &even);
                if n & 1 != 0 {
                    let mut next = [0u32; 32];
                    for (i, slot) in next.iter_mut().enumerate() {
                        *slot = crc32c_gf2_mat_vec(&odd, res[i]);
                    }
                    res = next;
                }
                n >>= 1;
                if n == 0 {
                    break;
                }
            }
            res
        };
        (build(CRC32C_ILP_BLOCK), build(CRC32C_ILP_BLOCK * 2))
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
#[allow(unsafe_code, reason = "runtime-detected ARMv8 CRC32C intrinsics")]
unsafe fn crc32c_aarch64_resume(mut crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    let mut off = 0usize;
    if bytes.len() >= CRC32C_ILP_SUPERBLOCK {
        let (op1, op2) = crc32c_shift_ops();
        while off + CRC32C_ILP_SUPERBLOCK <= bytes.len() {
            let (ca, _) = bytes[off..off + CRC32C_ILP_BLOCK].as_chunks::<8>();
            let (cb, _) =
                bytes[off + CRC32C_ILP_BLOCK..off + CRC32C_ILP_BLOCK * 2].as_chunks::<8>();
            let (cc, _) =
                bytes[off + CRC32C_ILP_BLOCK * 2..off + CRC32C_ILP_SUPERBLOCK].as_chunks::<8>();
            let (mut c0, mut c1, mut c2) = (crc, 0u32, 0u32);
            for i in 0..(CRC32C_ILP_BLOCK / 8) {
                c0 = __crc32cd(c0, u64::from_le_bytes(ca[i]));
                c1 = __crc32cd(c1, u64::from_le_bytes(cb[i]));
                c2 = __crc32cd(c2, u64::from_le_bytes(cc[i]));
            }
            crc = crc32c_gf2_mat_vec(op2, c0) ^ crc32c_gf2_mat_vec(op1, c1) ^ c2;
            off += CRC32C_ILP_SUPERBLOCK;
        }
    }
    let (chunks, remainder) = bytes[off..].as_chunks::<8>();
    for chunk in chunks {
        crc = __crc32cd(crc, u64::from_le_bytes(*chunk));
    }
    for &byte in remainder {
        crc = __crc32cb(crc, byte);
    }
    crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[allow(
    unsafe_code,
    reason = "runtime-detected x86_64 SSE4.2 CRC32C intrinsics"
)]
unsafe fn crc32c_x86_64_resume(mut crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let mut off = 0usize;
    if bytes.len() >= CRC32C_ILP_SUPERBLOCK {
        let (op1, op2) = crc32c_shift_ops();
        while off + CRC32C_ILP_SUPERBLOCK <= bytes.len() {
            let (ca, _) = bytes[off..off + CRC32C_ILP_BLOCK].as_chunks::<8>();
            let (cb, _) =
                bytes[off + CRC32C_ILP_BLOCK..off + CRC32C_ILP_BLOCK * 2].as_chunks::<8>();
            let (cc, _) =
                bytes[off + CRC32C_ILP_BLOCK * 2..off + CRC32C_ILP_SUPERBLOCK].as_chunks::<8>();
            let (mut c0, mut c1, mut c2) = (crc, 0u32, 0u32);
            for i in 0..(CRC32C_ILP_BLOCK / 8) {
                c0 = _mm_crc32_u64(u64::from(c0), u64::from_le_bytes(ca[i])) as u32;
                c1 = _mm_crc32_u64(u64::from(c1), u64::from_le_bytes(cb[i])) as u32;
                c2 = _mm_crc32_u64(u64::from(c2), u64::from_le_bytes(cc[i])) as u32;
            }
            crc = crc32c_gf2_mat_vec(op2, c0) ^ crc32c_gf2_mat_vec(op1, c1) ^ c2;
            off += CRC32C_ILP_SUPERBLOCK;
        }
    }
    let (chunks, remainder) = bytes[off..].as_chunks::<8>();
    for chunk in chunks {
        crc = _mm_crc32_u64(u64::from(crc), u64::from_le_bytes(*chunk)) as u32;
    }
    for &byte in remainder {
        crc = _mm_crc32_u8(crc, byte);
    }
    crc
}

fn crc32c_sw_resume(state: u32, bytes: &[u8]) -> u32 {
    // Eight tables: table 0 is the byte-at-a-time table, table k advances a byte that sits k
    // positions earlier in the stream, so eight input bytes fold in one step.
    static TABLES: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let mut tables = [[0u32; 256]; 8];
        for (i, slot) in tables[0].iter_mut().enumerate() {
            let mut crc = i as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0x82f6_3b78 & ((crc & 1).wrapping_neg()));
            }
            *slot = crc;
        }
        for i in 0..256 {
            for k in 1..8 {
                let prev = tables[k - 1][i];
                tables[k][i] = tables[0][(prev & 0xff) as usize] ^ (prev >> 8);
            }
        }
        tables
    });
    let mut crc = state;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let low = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let high = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = tables[7][(low & 0xff) as usize]
            ^ tables[6][((low >> 8) & 0xff) as usize]
            ^ tables[5][((low >> 16) & 0xff) as usize]
            ^ tables[4][(low >> 24) as usize]
            ^ tables[3][(high & 0xff) as usize]
            ^ tables[2][((high >> 8) & 0xff) as usize]
            ^ tables[1][((high >> 16) & 0xff) as usize]
            ^ tables[0][(high >> 24) as usize];
    }
    for &byte in remainder {
        crc = tables[0][((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::{FastSha256, crc32c, crc32c_resume, crc32c_sw_resume, sha256_bytes};
    use sha2::{Digest, Sha256};

    #[test]
    fn crc32c_matches_software_and_vectors_across_boundaries_and_resume() {
        assert_eq!(crc32c(&[]), 0);
        assert_eq!(crc32c(&[0, 0, 0, 0]), 0x4867_4bc7);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        let sizes = [
            0usize, 1, 7, 8, 9, 15, 16, 63, 64, 1025, 12_287, 12_288, 12_289, 24_576, 36_865,
            139_264,
        ];
        for size in sizes {
            let data: Vec<u8> = (0..size).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let expected = crc32c_sw_resume(0xffff_ffff, &data);
            assert_eq!(
                crc32c_resume(0xffff_ffff, &data),
                expected,
                "oneshot crc32c mismatch at {size}"
            );
            let split = size / 3;
            let resumed = crc32c_resume(crc32c_resume(0xffff_ffff, &data[..split]), &data[split..]);
            assert_eq!(resumed, expected, "split resume mismatch at {size}");
        }
    }

    #[test]
    fn fast_sha256_matches_reference_across_boundaries_and_clone() {
        let sizes = [0usize, 1, 55, 56, 63, 64, 65, 1025, 139_264];
        for size in sizes {
            let data: Vec<u8> = (0..size).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let expected: [u8; 32] = Sha256::digest(&data).into();
            assert_eq!(sha256_bytes(&data), expected, "oneshot mismatch at {size}");

            let mut stream = FastSha256::new();
            let split = size / 3;
            stream.update(&data[..split]);
            let clone_done = stream.clone();
            stream.update(&data[split..]);
            assert_eq!(stream.finalize(), expected, "stream mismatch at {size}");

            let prefix_expected: [u8; 32] = Sha256::digest(&data[..split]).into();
            assert_eq!(
                clone_done.finalize(),
                prefix_expected,
                "clone mismatch at {size}"
            );
        }
    }
}
