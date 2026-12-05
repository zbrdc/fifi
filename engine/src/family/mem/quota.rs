//! Owned host bytes against one limit: a [`Quota`] and its RAII [`Charge`].
//!
//! One quota belongs to the owner that reserves the bytes, such as a paged KV host backing or
//! a derived-page store. A charge releases its bytes when its last owner drops it.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use crate::EngError;

pub(crate) struct Quota {
    used: AtomicUsize,
    limit: usize,
}

impl Quota {
    /// A quota of `limit` bytes with `used` bytes already owned.
    pub(crate) fn new(used: usize, limit: usize) -> Self {
        Self {
            used: AtomicUsize::new(used),
            limit,
        }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes currently owned against the limit.
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    pub(crate) fn take(&self, bytes: usize) -> Result<(), EngError> {
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|next| *next <= self.limit)
            })
            .map(|_| ())
            .map_err(|_| {
                EngError::MemoryPlan(format!("owned bytes exceed the {}-byte limit", self.limit))
            })
    }
}

pub(crate) struct Charge {
    quota: Arc<Quota>,
    bytes: usize,
}

impl Charge {
    pub(crate) fn new(quota: &Arc<Quota>, bytes: usize) -> Result<Self, EngError> {
        quota.take(bytes)?;
        Ok(Self {
            quota: Arc::clone(quota),
            bytes,
        })
    }

    /// The quota this charge holds its bytes against.
    pub(crate) fn quota(&self) -> &Arc<Quota> {
        &self.quota
    }

    pub(crate) fn grow(&mut self, bytes: usize) -> Result<(), EngError> {
        let total = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| EngError::MemoryPlan("host allocation: size overflows".into()))?;
        self.quota.take(bytes)?;
        self.bytes = total;
        Ok(())
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.quota.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_charge_holds_its_bytes_until_the_last_owner_drops() {
        let quota = Arc::new(Quota::new(6, 10));
        assert_eq!(quota.limit(), 10);
        let charge = Charge::new(&quota, 4).unwrap();
        assert_eq!(quota.used.load(Ordering::Acquire), 10);
        assert!(Charge::new(&quota, 1).is_err(), "the limit holds");
        drop(charge);
        assert_eq!(quota.used.load(Ordering::Acquire), 6);
        let mut charge = Charge::new(&quota, 4).unwrap();
        assert!(charge.grow(1).is_err());
        charge.grow(0).unwrap();
        drop(charge);
        assert_eq!(quota.used.load(Ordering::Acquire), 6);
    }
}
