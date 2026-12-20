//! Shared SHA-256 helpers using macOS `libSystem` CommonCrypto on Apple Silicon.
//!
//! `sha2` 0.10.9 dispatches to x86 hardware SHA instructions automatically on `x86`/`x86_64`, but uses its
//! pure-Rust software backend on `aarch64` without the `sha2-asm` crate. Calling macOS's built-in
//! `CommonCrypto` `CC_SHA256*` symbols enables `ARMv8 FEAT_SHA256` with zero extra dependencies
//! and bit-identical FIPS 180-4 output.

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

#[cfg(test)]
mod tests {
    use super::{FastSha256, sha256_bytes};
    use sha2::{Digest, Sha256};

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
