//! The CUDA step of the lineage: one executor over the shared step for every model the family's
//! recipe describes. The module also holds the model's device load and the legs that score
//! and check the model on a card.

#[cfg(feature = "native-cuda")]
pub(crate) mod serve;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(super) mod session_park_device_tests;
#[cfg(feature = "native-cuda")]
pub(crate) mod step;
