//! Stable digests of generated operation sequences.
//!
//! A digest identifies the actual generated sequence, not just its length or operation
//! counts. A fixed-seed replay must reproduce the digest exactly.

use std::fmt::Debug;

use sha2::{Digest, Sha256};

pub(crate) struct SequenceDigest {
    hasher: Sha256,
}

impl SequenceDigest {
    pub(crate) fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    pub(crate) fn add<T: Debug>(&mut self, value: &T) {
        self.hasher.update(format!("{value:?}\n").as_bytes());
    }

    pub(crate) fn finish(self) -> String {
        self.hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}
