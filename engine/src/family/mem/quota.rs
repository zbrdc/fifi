//! Owned host bytes against one limit: a [`Quota`] and its RAII [`Charge`].
//!
//! One quota belongs to the owner that reserves the bytes, such as a paged KV host backing or
//! a derived-page store. A charge releases its bytes when its last owner drops it.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use super::resource_ledger::{PhysicalMemoryDomain, ResourceCategory, ResourceLedger};
use crate::EngError;

#[derive(Clone)]
struct LedgerBinding {
    ledger: Arc<ResourceLedger>,
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
}

pub(crate) struct Quota {
    used: AtomicUsize,
    limit: usize,
    binding: Mutex<Option<LedgerBinding>>,
}

impl Quota {
    /// A quota of `limit` bytes with `used` bytes already owned.
    pub(crate) fn new(used: usize, limit: usize) -> Self {
        Self {
            used: AtomicUsize::new(used),
            limit,
            binding: Mutex::new(None),
        }
    }

    /// A quota bound at creation time to [`ResourceLedger`], atomically reflecting its initial
    /// `used` seed, all [`Charge`] acquisitions/releases, and final drop in the ledger.
    pub(crate) fn with_resource_ledger(
        used: usize,
        limit: usize,
        ledger: Arc<ResourceLedger>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> Self {
        let quota = Self::new(used, limit);
        quota.attach_resource_ledger(ledger, domain, category);
        quota
    }

    /// Binds this quota's byte limit and live charges to a shared [`ResourceLedger`] if unbound.
    pub(crate) fn attach_resource_ledger(
        &self,
        ledger: Arc<ResourceLedger>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) {
        let mut guard = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return;
        }
        ledger.add_logical_bytes(domain, category, self.limit as u64);
        let current = self.used.load(Ordering::Acquire);
        ledger.add_charged_bytes(domain, category, current as u64);
        *guard = Some(LedgerBinding {
            ledger,
            domain,
            category,
        });
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes currently owned against the limit.
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    pub(crate) fn take(&self, bytes: usize) -> Result<(), EngError> {
        let guard = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|next| *next <= self.limit)
            })
            .map(|_| ())
            .map_err(|_| {
                EngError::MemoryPlan(format!("owned bytes exceed the {}-byte limit", self.limit))
            })?;
        if let Some(bound) = guard.as_ref() {
            bound
                .ledger
                .add_charged_bytes(bound.domain, bound.category, bytes as u64);
        }
        Ok(())
    }
}

impl Drop for Quota {
    fn drop(&mut self) {
        let guard = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bound) = guard.as_ref() {
            let remaining = self.used.load(Ordering::Acquire);
            bound
                .ledger
                .sub_charged_bytes(bound.domain, bound.category, remaining as u64);
            bound
                .ledger
                .sub_logical_bytes(bound.domain, bound.category, self.limit as u64);
        }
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
        let guard = self.quota.binding.lock().unwrap_or_else(|e| e.into_inner());
        self.quota.used.fetch_sub(self.bytes, Ordering::AcqRel);
        if let Some(bound) = guard.as_ref() {
            bound
                .ledger
                .sub_charged_bytes(bound.domain, bound.category, self.bytes as u64);
        }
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

    #[test]
    fn quota_binding_tracks_raii_charges_and_releases_on_drop_in_resource_ledger() {
        let ledger = Arc::new(ResourceLedger::discrete(0, 4096));
        let quota = Arc::new(Quota::with_resource_ledger(
            128,
            1024,
            Arc::clone(&ledger),
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::GlobalKv,
        ));
        let snap0 = ledger.snapshot();
        let m0 = snap0.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m0.logical_bytes, 1024);
        assert_eq!(m0.backed_bytes, 128);
        assert_eq!(m0.live_bytes, 128);

        let mut c = Charge::new(&quota, 256).expect("charge 256");
        c.grow(128).expect("grow 128");
        let snap1 = ledger.snapshot();
        let m1 = snap1.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m1.backed_bytes, 512);
        assert_eq!(m1.live_bytes, 512);
        assert_eq!(m1.peak_live_bytes, 512);

        drop(c);
        let snap2 = ledger.snapshot();
        let m2 = snap2.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m2.backed_bytes, 128);
        assert_eq!(m2.live_bytes, 128);
        assert_eq!(m2.peak_live_bytes, 512);

        drop(quota);
        let snap3 = ledger.snapshot();
        let m3 = snap3.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m3.logical_bytes, 0);
        assert_eq!(m3.backed_bytes, 0);
        assert_eq!(m3.live_bytes, 0);
    }

    #[test]
    fn quota_concurrent_attach_take_and_drop_keeps_exact_ledger_accounting() {
        let ledger = Arc::new(ResourceLedger::discrete(0, 65_536));
        let quota = Arc::new(Quota::new(64, 32_768));

        let q_attach = Arc::clone(&quota);
        let l_attach = Arc::clone(&ledger);
        let t_attach = std::thread::spawn(move || {
            q_attach.attach_resource_ledger(
                l_attach,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
            );
        });

        let mut workers = Vec::new();
        for _ in 0..4 {
            let q = Arc::clone(&quota);
            workers.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    let mut c = Charge::new(&q, 16).expect("charge 16");
                    c.grow(16).expect("grow 16");
                }
            }));
        }

        t_attach.join().expect("attach join");
        for w in workers {
            w.join().expect("worker join");
        }

        let snap = ledger.snapshot();
        let m = snap.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m.logical_bytes, 32_768);
        assert_eq!(m.backed_bytes, 64);
        assert_eq!(m.live_bytes, 64);

        drop(quota);
        let snap_end = ledger.snapshot();
        let m_end = snap_end.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
        assert_eq!(m_end.logical_bytes, 0);
        assert_eq!(m_end.backed_bytes, 0);
        assert_eq!(m_end.live_bytes, 0);
    }
}
