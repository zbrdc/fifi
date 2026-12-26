use std::{
    ops::{Deref, Range},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
use std::{num::NonZeroU64, rc::Rc};

use crate::EngError;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::mlx::native::Resident;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerKey(pub(crate) NonZeroU64);

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub struct ExecutionTensor {
    pub(crate) storage: Rc<Resident>,
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
impl ExecutionTensor {
    pub(crate) fn new(storage: Resident) -> Self {
        Self {
            storage: Rc::new(storage),
        }
    }

    pub fn dtype(&self) -> Dtype {
        self.storage.dtype()
    }

    pub fn shape(&self) -> &[u32] {
        self.storage.shape()
    }

    pub fn byte_len(&self) -> u64 {
        self.storage.byte_len()
    }

    pub fn share(&self) -> Self {
        Self {
            storage: Rc::clone(&self.storage),
        }
    }

    pub(crate) fn ref_count(&self) -> usize {
        Rc::strong_count(&self.storage)
    }

    pub(crate) fn owner_key(&self) -> OwnerKey {
        self.storage.owner_key()
    }

    pub(crate) fn shares_storage_with(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.storage, &other.storage)
    }

    pub(crate) fn all_plane_pairs_unshared<A, B>(
        snaps: &[Option<A>],
        live: Option<&[Option<B>]>,
        snap_kv: impl Fn(&A) -> (&Self, &Self),
        live_kv: impl Fn(&B) -> (&Self, &Self),
    ) -> bool {
        let shared = live.is_some_and(|live_planes| {
            live_planes.iter().zip(snaps).any(|(a, b)| {
                matches!((a, b), (Some(a), Some(b)) if {
                    let (ak, av) = live_kv(a);
                    let (bk, bv) = snap_kv(b);
                    ak.shares_storage_with(bk) || av.shares_storage_with(bv)
                })
            })
        });
        let cap = 1 + usize::from(shared);
        snaps.iter().flatten().all(|p| {
            let (pk, pv) = snap_kv(p);
            pk.ref_count() <= cap && pv.ref_count() <= cap
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    U8,
    U32,
    I64,
    I16,
    I32,
}

impl Dtype {
    /// The family code, the kernel validation code, and the native adapter all use this one
    /// table.
    pub(crate) fn byte_width(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Backing {
    Bytes(Arc<[u8]>),
    // Keeps the original read buffer when an existing Vec must be shared.
    #[cfg(any(
        test,
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    ))]
    SharedVec(Arc<Vec<u8>>),
    Mapped(Arc<memmap2::Mmap>),
}

impl Deref for Backing {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Bytes(bytes) => bytes,
            #[cfg(any(
                test,
                all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
            ))]
            Self::SharedVec(bytes) => bytes,
            Self::Mapped(bytes) => bytes,
        }
    }
}

const FINITE_CACHE_MIN_BYTES: u64 = 4096;

#[derive(Debug, Clone)]
pub struct Tensor {
    dtype: Dtype,
    shape: Vec<u32>,
    bytes: Backing,
    range: Range<usize>,
    byte_len: u64,
    // Shared across clones of the same immutable tensor allocation and byte range.
    // Prevents ABA reuse and thread-local leaks without pinning dropped weights.
    verified_f32: Option<Arc<AtomicBool>>,
}

impl Tensor {
    pub fn try_from_host(dtype: Dtype, shape: Vec<u32>, bytes: Vec<u8>) -> Result<Self, EngError> {
        let len = bytes.len();
        Self::from_shared(dtype, shape, Backing::Bytes(Arc::from(bytes)), 0..len)
    }

    pub(crate) fn from_shared(
        dtype: Dtype,
        shape: Vec<u32>,
        bytes: Backing,
        range: Range<usize>,
    ) -> Result<Self, EngError> {
        let elements = shape.iter().try_fold(1u64, |count, &dim| {
            count.checked_mul(u64::from(dim)).ok_or_else(|| {
                EngError::Checkpoint("stored dimension product overflows u64".into())
            })
        })?;
        let byte_len = elements
            .checked_mul(dtype.byte_width())
            .ok_or_else(|| EngError::Checkpoint("stored byte length overflows u64".into()))?;
        let expected = usize::try_from(byte_len)
            .map_err(|_| EngError::Checkpoint("stored byte length exceeds host limits".into()))?;
        let payload = bytes
            .get(range.clone())
            .ok_or_else(|| EngError::Checkpoint("tensor range exceeds backing bytes".into()))?;
        if payload.len() != expected {
            return Err(EngError::Checkpoint(format!(
                "stored shape requires {expected} bytes, received {}",
                payload.len()
            )));
        }
        let verified_f32 = (dtype == Dtype::F32 && byte_len >= FINITE_CACHE_MIN_BYTES)
            .then(|| Arc::new(AtomicBool::new(false)));
        Ok(Self {
            dtype,
            shape,
            bytes,
            range,
            byte_len,
            verified_f32,
        })
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn shape(&self) -> &[u32] {
        &self.shape
    }

    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub fn host_bytes(&self) -> Option<&[u8]> {
        Some(&self.bytes[self.range.clone()])
    }

    /// Checks that this tensor holds `Dtype::F32` data with only finite values.
    ///
    /// Caches a `true` result across clones for tensors of at least 4096 bytes.
    pub(crate) fn is_f32_finite(&self) -> bool {
        if self.dtype != Dtype::F32 {
            return false;
        }
        let Some(flag) = &self.verified_f32 else {
            return self.all_f32_values_finite();
        };
        if flag.load(Ordering::Acquire) {
            return true;
        }
        let valid = self.all_f32_values_finite();
        if valid {
            flag.store(true, Ordering::Release);
        }
        valid
    }

    fn all_f32_values_finite(&self) -> bool {
        self.bytes[self.range.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_vec_tensor_keeps_the_original_read_allocation() {
        let bytes = Arc::new(vec![0, 1, 2, 3, 4, 5]);
        let original = bytes[1..5].as_ptr();
        let tensor = Tensor::from_shared(
            Dtype::U8,
            vec![2, 2],
            Backing::SharedVec(Arc::clone(&bytes)),
            1..5,
        )
        .unwrap();
        drop(bytes);
        assert_eq!(tensor.host_bytes().unwrap(), [1, 2, 3, 4]);
        assert_eq!(tensor.host_bytes().unwrap().as_ptr(), original);
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn f32_finite_cache_shares_across_clones_and_never_poisons_nan() {
        let len = (FINITE_CACHE_MIN_BYTES / 4) as usize;
        let finite =
            Tensor::try_from_host(Dtype::F32, vec![len as u32], f32_bytes(&vec![1.5; len]))
                .unwrap();
        let clone_before = finite.clone();
        let flag = finite.verified_f32.as_ref().unwrap();
        assert!(!flag.load(Ordering::Acquire));
        assert!(finite.is_f32_finite());
        assert!(flag.load(Ordering::Acquire));
        assert!(
            clone_before
                .verified_f32
                .as_ref()
                .unwrap()
                .load(Ordering::Acquire)
        );
        assert!(clone_before.is_f32_finite());

        let mut bad_vals = vec![1.0f32; len];
        bad_vals[len - 1] = f32::NAN;
        let bad =
            Tensor::try_from_host(Dtype::F32, vec![len as u32], f32_bytes(&bad_vals)).unwrap();
        assert!(!bad.is_f32_finite());
        assert!(!bad.verified_f32.as_ref().unwrap().load(Ordering::Acquire));
        assert!(!bad.is_f32_finite());

        let small = Tensor::try_from_host(Dtype::F32, vec![2], f32_bytes(&[1.0, 2.0])).unwrap();
        assert!(small.verified_f32.is_none());
        assert!(small.is_f32_finite());
        let small_bad =
            Tensor::try_from_host(Dtype::F32, vec![2], f32_bytes(&[1.0, f32::INFINITY])).unwrap();
        assert!(!small_bad.is_f32_finite());
        let small_neg_inf =
            Tensor::try_from_host(Dtype::F32, vec![2], f32_bytes(&[1.0, f32::NEG_INFINITY]))
                .unwrap();
        assert!(!small_neg_inf.is_f32_finite());

        let u8_tensor = Tensor::try_from_host(Dtype::U8, vec![4], vec![0; 4]).unwrap();
        assert!(!u8_tensor.is_f32_finite());
    }

    #[test]
    fn f32_finite_checks_only_tensor_range_and_resets_after_drop() {
        let len = (FINITE_CACHE_MIN_BYTES / 4) as usize;
        let mut raw = vec![1.0f32; len * 2];
        raw[0] = f32::NAN;
        let backing = Backing::SharedVec(Arc::new(f32_bytes(&raw)));
        let mid = len * 4;
        let clean =
            Tensor::from_shared(Dtype::F32, vec![len as u32], backing.clone(), mid..mid * 2)
                .unwrap();
        let dirty = Tensor::from_shared(Dtype::F32, vec![len as u32], backing, 0..mid).unwrap();
        assert!(clean.is_f32_finite());
        assert!(!dirty.is_f32_finite());
        drop(clean);
        drop(dirty);

        // Allocate fresh NaN tensors of identical size after dropping valid ones.
        for _ in 0..32 {
            let valid =
                Tensor::try_from_host(Dtype::F32, vec![len as u32], f32_bytes(&vec![2.0; len]))
                    .unwrap();
            assert!(valid.is_f32_finite());
            drop(valid);
            let mut vals = vec![2.0f32; len];
            vals[0] = f32::NAN;
            let reused =
                Tensor::try_from_host(Dtype::F32, vec![len as u32], f32_bytes(&vals)).unwrap();
            assert!(!reused.is_f32_finite());
        }
    }
}
