//! Flint `KvPlan` and `LayerKvAllocation` integration tests over the shared CUDA
//! `attn_prefill` Q8 and sink-decode kernels. Moved out of `kernels/cuda` so `shared_core`
//! tests never depend upward on `family::flint`.

mod allocation;
mod sink_decode;
