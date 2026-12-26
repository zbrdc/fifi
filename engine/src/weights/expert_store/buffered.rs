//! Shared positioned-read trait and retry loop over an immutable file handle.
//!
//! `read_at_offset` uses plain pread behavior and fills a caller buffer at a file offset. It does
//! not move the handle cursor, so several threads can share one handle without a mutex.

use std::fs::File;
use std::io;

/// Positioned read from a shared handle: fills `dst` starting at `offset`
/// without moving any handle's cursor. Implementations follow pread
/// semantics: they may return short, and `Ok(0)` means end of file.
pub(crate) trait PositionedReader: Send + Sync {
    fn read_at_offset(&self, dst: &mut [u8], offset: u64) -> io::Result<usize>;
}

impl PositionedReader for File {
    fn read_at_offset(&self, dst: &mut [u8], offset: u64) -> io::Result<usize> {
        // Spelled fully: a bare read_at here would resolve to this trait
        // and recurse.
        std::os::unix::fs::FileExt::read_at(self, dst, offset)
    }
}

/// Reads at most `dst.len()` bytes positioned at `offset`, retrying `Interrupted` (a signal must
/// not fail a read that was making progress). Returns the count of bytes read. A count below the
/// requested length means the end of the file. This is the one copy of that loop in the tree: the
/// expert-bank ring reads through it too.
pub(crate) fn pread_at_most<R: PositionedReader + ?Sized>(
    reader: &R,
    dst: &mut [u8],
    offset: u64,
) -> io::Result<usize> {
    let mut done = 0;
    while done < dst.len() {
        let at = offset
            .checked_add(done as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        match reader.read_at_offset(&mut dst[done..], at) {
            Ok(n) => {
                if n == 0 {
                    break;
                }
                done += n;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// Shared test assertion helpers for expert-store backends.
#[cfg(test)]
pub(crate) mod tests_support {
    /// `expect_err` for types without `Debug`: panics with `msg` on `Ok`.
    pub(crate) trait ErrOf<E> {
        fn err_of(self, msg: &str) -> E;
    }

    impl<T, E> ErrOf<E> for Result<T, E> {
        fn err_of(self, msg: &str) -> E {
            match self {
                Ok(_) => panic!("{msg}"),
                Err(e) => e,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct StubReader<'a> {
        bytes: &'a [u8],
        eintr_once: AtomicBool,
        partial_bytes: Option<usize>,
    }

    impl PositionedReader for StubReader<'_> {
        fn read_at_offset(&self, dst: &mut [u8], offset: u64) -> io::Result<usize> {
            if self.eintr_once.swap(false, Ordering::SeqCst) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "retry"));
            }
            let start = offset as usize;
            if start >= self.bytes.len() {
                return Ok(0);
            }
            let rem = self.bytes.len() - start;
            let give = self
                .partial_bytes
                .unwrap_or(dst.len())
                .min(dst.len())
                .min(rem);
            dst[..give].copy_from_slice(&self.bytes[start..start + give]);
            Ok(give)
        }
    }

    #[test]
    fn pread_at_most_retries_eintr_and_fills_short_reads() {
        let data = b"abcdef0123456789";
        let reader = StubReader {
            bytes: data,
            eintr_once: AtomicBool::new(true),
            partial_bytes: Some(3),
        };
        let mut buf = [0u8; 10];
        let n = pread_at_most(&reader, &mut buf, 2).expect("retries and fills");
        assert_eq!(n, 10);
        assert_eq!(&buf, &data[2..12]);
    }

    #[test]
    fn pread_at_most_stops_at_eof_and_rejects_offset_overflow() {
        let data = b"abcd";
        let reader = StubReader {
            bytes: data,
            eintr_once: AtomicBool::new(false),
            partial_bytes: None,
        };
        let mut buf = [0u8; 8];
        let n = pread_at_most(&reader, &mut buf, 2).expect("short eof");
        assert_eq!(n, 2);
        assert_eq!(&buf[..2], b"cd");
        struct OneByteReader;
        impl PositionedReader for OneByteReader {
            fn read_at_offset(&self, dst: &mut [u8], _: u64) -> io::Result<usize> {
                dst[0] = 0x42;
                Ok(1)
            }
        }
        let err = pread_at_most(&OneByteReader, &mut buf, u64::MAX).expect_err("overflow");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
