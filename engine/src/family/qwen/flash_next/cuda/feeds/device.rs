//! The device half of the feeds. It holds the PLE key and value projections on the card and the
//! sink that writes a token start to the device.
//!
//! [`DevicePle`] borrows the trunk's stored F16 or BF16 `key_proj` (`width x ple_embed`)
//! and `value_proj` (`hidden x ple_embed`). It runs them with `CudaContext::dense_gemv`.
//! [`DevicePle::enqueue`] writes the embedding and queues the two kernel calls on the step stream.
//! [`DevicePle::collect`] reads the keys and the value back (50 KiB), behind the queued work.
//! [`DeviceStart`] is the [`StartSink`] over the device words block and two F32 buffers. It builds
//! the `StepParams` block (token and position) and writes the initial stream and the PLE embedding,
//! all ordered on the step stream.
//!
//! WHY the projections run here: they depend on the token only, but the token is known at step
//! start. Thus the host would have to finish the 12,800 x 2,560 product while the device runs
//! layers 0 and 1 (about 1 ms). Measured under load 13-20 on this machine (8 threads, F16 weights),
//! the host product took 1.57 ms at best. It took 2.6 ms at p50 (p99 7.6 ms), and 4-5 ms at p50
//! on 1-4 threads. It reads 65 MiB (131 MiB as F32) from host memory per token. That read competes
//! with the pinned expert copies and keeps 8 host threads busy. The kernel reads the 65 MiB on the
//! device in well under 0.1 ms. That is the kernel's own measured time. The route's own time, with
//! the copies and the read-back, is not measured yet. The rest of the PLE block (norms, gate,
//! convolution ring, about 100 us) stays on the host in `ple::step`. It takes the downloaded keys
//! and value in place of its two `linear` calls.
//!
//! SYNCHRONIZATION: `DeviceBuffer::write_at` and `read_at` are pageable copies that return
//! after the copy finishes. `collect` reads behind the queued work. So [`DevicePle::project`]
//! (and the [`DevicePleRoute`] built on it) is a host-device synchronization in the middle of the
//! step. It waits for everything queued on the stream before it. A captured graph of the token
//! therefore must be cut at the PLE layer, or capture only the segments before and after it. The
//! start sink writes are the same kind of copy.

use crate::{
    EngError,
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream,
        resident::{
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape},
            step_params::StepParams,
        },
    },
    tensor::Dtype,
};

use super::StartSink;
use crate::family::qwen::flash_next::cuda::ple_feed::{PleKeyValue, PleProjection};
use std::rc::Rc;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// Matrix dimensions and the maximum number of staged token rows.
pub(in crate::family) struct PleDeviceShape {
    pub(in crate::family) width: usize,
    pub(in crate::family) hidden: usize,
    pub(in crate::family) embed: usize,
    pub(in crate::family) rows_max: usize,
}

impl PleDeviceShape {
    fn workspace(&self) -> Result<[usize; 3], EngError> {
        let bytes = |features: usize| {
            features
                .checked_mul(self.rows_max)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| EngError::MemoryPlan("PLE projection workspace overflows".into()))
        };
        Ok([bytes(self.embed)?, bytes(self.width)?, bytes(self.hidden)?])
    }

    pub(in crate::family) fn workspace_bytes(&self) -> Result<u64, EngError> {
        self.workspace()?.into_iter().try_fold(0u64, |sum, bytes| {
            sum.checked_add(bytes as u64)
                .ok_or_else(|| EngError::MemoryPlan("PLE projection workspace overflows".into()))
        })
    }
}

/// The PLE projections borrow the trunk's stored matrices and own only the chunk workspace.
pub(in crate::family) struct DevicePle<'w> {
    key_weight: DeviceRange<'w>,
    value_weight: DeviceRange<'w>,
    embedding: DeviceBuffer,
    keys: DeviceBuffer,
    value: DeviceBuffer,
    dtype: DenseDtype,
    width: usize,
    hidden: usize,
    embed: usize,
    rows_max: usize,
}

impl<'w> DevicePle<'w> {
    pub(in crate::family) fn new(
        context: &CudaContext,
        stored: Dtype,
        [key_weight, value_weight]: [DeviceRange<'w>; 2],
        shape: PleDeviceShape,
    ) -> Result<Self, EngError> {
        let [embedding, keys, value] = shape.workspace()?;
        let PleDeviceShape {
            width,
            hidden,
            embed,
            rows_max,
        } = shape;
        let dtype = match stored {
            Dtype::F16 => DenseDtype::F16,
            Dtype::Bf16 => DenseDtype::Bf16,
            other => {
                return Err(EngError::Checkpoint(format!(
                    "the PLE projections are stored as {other:?}, the device route takes F16 or BF16"
                )));
            }
        };
        let bytes = |rows: usize| {
            rows.checked_mul(embed)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| EngError::Checkpoint("PLE projection size overflows".into()))
        };
        let (key_bytes, value_bytes) = (bytes(width)?, bytes(hidden)?);
        if key_weight.bytes() != key_bytes || value_weight.bytes() != value_bytes {
            return Err(EngError::Checkpoint(format!(
                "ple projections hold {} and {} bytes, expected {key_bytes} and {value_bytes}",
                key_weight.bytes(),
                value_weight.bytes()
            )));
        }
        Ok(Self {
            key_weight,
            value_weight,
            embedding: context.allocate(embedding)?,
            keys: context.allocate(keys)?,
            value: context.allocate(value)?,
            dtype,
            width,
            hidden,
            embed,
            rows_max,
        })
    }

    /// The most rows one [`Self::enqueue_chunk`] takes.
    pub(in crate::family) fn rows_max(&self) -> usize {
        self.rows_max
    }

    /// Writes `embedding` and queues both projections on `stream`. The results stay on the device
    /// until [`Self::collect`]. `&mut self`: the buffers are shared, so a second `enqueue` before
    /// the `collect` of the first would overwrite its results.
    pub(in crate::family) fn enqueue(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        embedding: &[f32],
    ) -> Result<(), EngError> {
        if embedding.len() != self.embed {
            return Err(EngError::BadRequest(format!(
                "the PLE embedding has {} values, expected {}",
                embedding.len(),
                self.embed
            )));
        }
        self.embedding.write_at(stream, 0, &f32_bytes(embedding))?;
        for (rows, weight, y, y_len) in [
            (self.width, self.key_weight, &self.keys, self.width),
            (self.hidden, self.value_weight, &self.value, self.hidden),
        ] {
            context.dense_gemv(
                stream,
                DenseGemvCall {
                    shape: DenseGemvShape::packed(1, rows, self.embed),
                    dtype: self.dtype,
                    w: weight,
                    x: self.embedding.range(0, self.embed * 4)?,
                    y: y.range(0, y_len * 4)?,
                },
            )?;
        }
        Ok(())
    }

    /// Reads the keys and the value of the last [`Self::enqueue`], behind the queued work.
    pub(in crate::family) fn collect(
        &self,
        stream: &DeviceStream,
    ) -> Result<PleKeyValue, EngError> {
        let mut keys = vec![0u8; self.width * 4];
        let mut value = vec![0u8; self.hidden * 4];
        self.keys.read_at(stream, 0, &mut keys)?;
        self.value.read_at(stream, 0, &mut value)?;
        Ok(PleKeyValue {
            keys: f32_values(&keys),
            value: f32_values(&value),
        })
    }

    /// [`Self::enqueue`] and [`Self::collect`].
    pub(in crate::family) fn project(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        embedding: &[f32],
    ) -> Result<PleKeyValue, EngError> {
        self.enqueue(context, stream, embedding)?;
        self.collect(stream)
    }

    /// Writes the `m` embeddings of one chunk (already scaled) and queues both projections as one
    /// kernel call per matrix. Each GEMV block handles one token row. The results stay on the
    /// device until [`Self::collect_chunk`].
    pub(in crate::family) fn enqueue_chunk(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        embeddings: &[f32],
        m: usize,
    ) -> Result<(), EngError> {
        if embeddings.len() != m * self.embed {
            return Err(EngError::BadRequest(format!(
                "the PLE chunk holds {} embedding values for {m} rows of {}",
                embeddings.len(),
                self.embed
            )));
        }
        if m > self.rows_max() {
            return Err(EngError::BadRequest(format!(
                "a PLE chunk of {m} rows exceeds the {} the device buffers hold",
                self.rows_max()
            )));
        }
        self.embedding.write_at(stream, 0, &f32_bytes(embeddings))?;
        for (rows, weight, y, y_len) in [
            (self.width, self.key_weight, &self.keys, m * self.width),
            (self.hidden, self.value_weight, &self.value, m * self.hidden),
        ] {
            context.dense_gemv(
                stream,
                DenseGemvCall {
                    shape: DenseGemvShape::packed(m, rows, self.embed),
                    dtype: self.dtype,
                    w: weight,
                    x: self.embedding.range(0, m * self.embed * 4)?,
                    y: y.range(0, y_len * 4)?,
                },
            )?;
        }
        Ok(())
    }

    /// Reads the key and value rows of the last [`Self::enqueue_chunk`], behind the queued work.
    pub(in crate::family) fn collect_chunk(
        &self,
        stream: &DeviceStream,
        m: usize,
    ) -> Result<Vec<PleKeyValue>, EngError> {
        let mut key_bytes = vec![0u8; m * self.width * 4];
        let mut value_bytes = vec![0u8; m * self.hidden * 4];
        self.keys.read_at(stream, 0, &mut key_bytes)?;
        self.value.read_at(stream, 0, &mut value_bytes)?;
        let keys = f32_values(&key_bytes);
        let values = f32_values(&value_bytes);
        Ok((0..m)
            .map(|r| PleKeyValue {
                keys: keys[r * self.width..(r + 1) * self.width].to_vec(),
                value: values[r * self.hidden..(r + 1) * self.hidden].to_vec(),
            })
            .collect())
    }
}

/// The device route of the PLE step: [`PleProjection`] over [`DevicePle`], for `PleFeed`. It owns
/// shared handles to the step's context and stream. Thus the projection queues behind the layers
/// already enqueued on that stream. `project` returns after reading its results back.
pub(in crate::family) struct DevicePleRoute<'w> {
    ple: DevicePle<'w>,
    context: Rc<CudaContext>,
    stream: Rc<DeviceStream>,
}

impl<'w> DevicePleRoute<'w> {
    pub(in crate::family) fn new(
        ple: DevicePle<'w>,
        context: Rc<CudaContext>,
        stream: Rc<DeviceStream>,
    ) -> Self {
        Self {
            ple,
            context,
            stream,
        }
    }
}

impl PleProjection for DevicePleRoute<'_> {
    fn project(&mut self, embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        self.ple.project(&self.context, &self.stream, embedding)
    }
}

/// The token start on the device: where the Flash state keeps the step parameters, the hyper
/// stream and the PLE embedding. The offsets come from the state layout.
pub(in crate::family) struct DeviceStart<'a> {
    pub(in crate::family) stream: &'a DeviceStream,
    pub(in crate::family) words: &'a DeviceBuffer,
    pub(in crate::family) params_offset: usize,
    pub(in crate::family) hyper: &'a DeviceBuffer,
    pub(in crate::family) hyper_offset: usize,
    pub(in crate::family) ple: &'a DeviceBuffer,
    pub(in crate::family) ple_offset: usize,
}

impl StartSink for DeviceStart<'_> {
    fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
        let params = StepParams::new(token, pos)?;
        self.words
            .write_at(self.stream, self.params_offset, &params.to_bytes())
    }

    fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
        self.hyper
            .write_at(self.stream, self.hyper_offset, &f32_bytes(stream))
    }

    fn write_ple_embedding(&mut self, embedding: &[f32]) -> Result<(), EngError> {
        self.ple
            .write_at(self.stream, self.ple_offset, &f32_bytes(embedding))
    }
}

#[cfg(test)]
mod tests;
