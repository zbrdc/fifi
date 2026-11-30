//! The depth streams of a prompt's rows, kept on the device between visits.
//!
//! Each row's state is its current row and then its sealed rows (each stored RMS-normalized, as
//! the host [`Stream`] stores them), `1 + capacity` rows apart. Every row of a prompt crosses the
//! same visits, so all rows hold the same number of sealed rows. The launches are those of the
//! shared depth site ([`Depth`]), a block per row, so a prompt row's states and mixes have the
//! bits a decode token's would of the same inputs; both agree with the host's within rounding.

use super::{MIX_EPS, Stream, bad};
use crate::{
    EngError,
    family::step::{
        depth::{Depth, Mix},
        walk::Half,
    },
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream, resident::depth_attention::MAX_BLOCKS,
    },
};

const WORD: usize = size_of::<f32>();

pub(super) struct PromptStreams {
    states: DeviceBuffer,
    health: DeviceBuffer,
    rows: usize,
    width: usize,
    blocks: usize,
    capacity: usize,
}

/// What one mix reads besides the states, and where it writes.
pub(super) struct MixTarget<'a> {
    /// The depth query; without one the output is the raw current row.
    pub(super) query: Option<DeviceRange<'a>>,
    /// The norm weight and epsilon of `CpuForward::norm`, applied after the mix.
    pub(super) norm: Option<(DeviceRange<'a>, f32)>,
    /// The first sealed row the mix reads.
    pub(super) first_block: usize,
    /// Row `r` of the output starts `r * stride` floats into `out`.
    pub(super) out: DeviceRange<'a>,
    pub(super) stride: usize,
}

impl PromptStreams {
    /// Uploads `streams` (one per prompt row, all with the same sealed rows) with room for
    /// `capacity` sealed rows each.
    pub(super) fn upload(
        context: &CudaContext,
        stream: &DeviceStream,
        streams: &[&Stream],
        capacity: usize,
    ) -> Result<Self, EngError> {
        let first = streams
            .first()
            .ok_or_else(|| bad("a device prompt needs at least one row"))?;
        let (width, blocks) = (first.current().len(), first.block_count());
        if capacity > MAX_BLOCKS
            || blocks > capacity
            || width == 0
            || streams
                .iter()
                .any(|s| s.block_count() != blocks || s.current().len() != width)
        {
            return Err(bad("prompt rows do not share one device stream shape"));
        }
        let stride = (1 + capacity) * width * WORD;
        let states = context.allocate(streams.len() * stride)?;
        // The device zeroes the room for later seals; only each row's rows cross the bus, one
        // enqueued copy per row from a packed host image.
        states.zero_at(stream, 0, streams.len() * stride)?;
        let used = (1 + blocks) * width * WORD;
        let mut bytes = vec![0; streams.len() * used];
        for (row, out) in streams.iter().zip(bytes.chunks_exact_mut(used)) {
            row.write_device_state(out);
        }
        for (index, row) in bytes.chunks_exact(used).enumerate() {
            states.write_at_enqueue(stream, index * stride, row)?;
        }
        let health = context.allocate(WORD)?;
        // `write_at` synchronizes `stream`, guaranteeing the pageable `bytes` staging buffer
        // above is consumed before it drops.
        health.write_at(stream, 0, &[0; WORD])?;
        Ok(Self {
            states,
            health,
            rows: streams.len(),
            width,
            blocks,
            capacity,
        })
    }

    /// Bytes of `states` occupied by the active `rows` states at `(capacity, width)`.
    fn active_bytes(&self) -> usize {
        self.rows * (1 + self.capacity) * self.width * WORD
    }

    /// Reuses this device state buffer for `streams` and `capacity` when it fits, avoiding a
    /// fresh device allocation. Returns false (leaving buffers untouched) when it is too small.
    pub(super) fn reload(
        &mut self,
        stream: &DeviceStream,
        streams: &[&Stream],
        capacity: usize,
    ) -> Result<bool, EngError> {
        let first = streams
            .first()
            .ok_or_else(|| bad("a device prompt needs at least one row"))?;
        let (width, blocks) = (first.current().len(), first.block_count());
        if capacity > MAX_BLOCKS
            || blocks > capacity
            || width == 0
            || streams
                .iter()
                .any(|s| s.block_count() != blocks || s.current().len() != width)
        {
            return Err(bad("prompt rows do not share one device stream shape"));
        }
        let stride = (1 + capacity) * width * WORD;
        let needed = streams.len() * stride;
        if needed > self.states.bytes() {
            return Ok(false);
        }
        self.states.zero_at(stream, 0, needed)?;
        let used = (1 + blocks) * width * WORD;
        let mut bytes = vec![0; streams.len() * used];
        for (row, out) in streams.iter().zip(bytes.chunks_exact_mut(used)) {
            row.write_device_state(out);
        }
        for (index, row) in bytes.chunks_exact(used).enumerate() {
            self.states.write_at_enqueue(stream, index * stride, row)?;
        }
        // `write_at` synchronizes `stream` before `bytes` drops.
        self.health.write_at(stream, 0, &[0; WORD])?;
        self.rows = streams.len();
        self.width = width;
        self.blocks = blocks;
        self.capacity = capacity;
        Ok(true)
    }

    /// Allocates empty device depth states (`blocks == 0`) for `rows` rows of `width` floats
    /// without queuing any kernel work yet (call [`Self::reload_from_device_rows`] to populate).
    pub(super) fn allocate_empty(
        context: &CudaContext,
        (rows, width, capacity): (usize, usize, usize),
    ) -> Result<Self, EngError> {
        if rows == 0 || width == 0 || capacity > MAX_BLOCKS {
            return Err(bad("invalid device prompt stream seed geometry"));
        }
        let stride = (1 + capacity) * width * WORD;
        let states = context.allocate(rows * stride)?;
        let health = context.allocate(WORD)?;
        Ok(Self {
            states,
            health,
            rows,
            width,
            blocks: 0,
            capacity,
        })
    }

    /// Whether the backing state buffer can hold `rows` states of `(width, capacity)`.
    pub(super) fn can_fit(&self, rows: usize, width: usize, capacity: usize) -> bool {
        rows > 0
            && width > 0
            && capacity <= MAX_BLOCKS
            && (1 + capacity)
                .checked_mul(width)
                .and_then(|per_row| per_row.checked_mul(WORD))
                .and_then(|stride| rows.checked_mul(stride))
                .is_some_and(|needed| needed <= self.states.bytes())
    }

    /// Allocates empty device depth states (`blocks == 0`) for `rows` rows of `width` floats and
    /// seeds row 0 of each state from packed device `raw_rows` (`[rows][width]`), applying
    /// `embed_norm` (`(gamma, eps)`) on the device via shared [`Depth::seed_rows`].
    #[cfg(test)]
    pub(super) fn seed_from_device_rows(
        context: &CudaContext,
        stream: &DeviceStream,
        raw_rows: DeviceRange<'_>,
        (rows, width, capacity): (usize, usize, usize),
        embed_norm: (DeviceRange<'_>, f32),
    ) -> Result<Self, EngError> {
        let mut prompt = Self::allocate_empty(context, (rows, width, capacity))?;
        let seeded = prompt.reload_from_device_rows(
            context,
            stream,
            raw_rows,
            (rows, width, capacity),
            embed_norm,
        )?;
        debug_assert!(seeded);
        Ok(prompt)
    }

    /// Reuses this device state buffer to seed `rows` empty states (`blocks == 0`) directly from
    /// packed device `raw_rows` (`[rows][width]`) with fused `embed_norm`. Returns `false`
    /// without mutating active state if the backing allocation is too small.
    pub(super) fn reload_from_device_rows(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        raw_rows: DeviceRange<'_>,
        (rows, width, capacity): (usize, usize, usize),
        embed_norm: (DeviceRange<'_>, f32),
    ) -> Result<bool, EngError> {
        if rows == 0 || width == 0 || capacity > MAX_BLOCKS {
            return Err(bad("invalid device prompt stream seed geometry"));
        }
        let stride = (1 + capacity) * width * WORD;
        let needed = rows * stride;
        if needed > self.states.bytes() {
            return Ok(false);
        }
        self.states.zero_at(stream, 0, needed)?;
        self.health.zero_at(stream, 0, WORD)?;
        self.rows = rows;
        self.width = width;
        self.blocks = 0;
        self.capacity = capacity;
        self.site()
            .seed_rows(context, stream, raw_rows, Some(embed_norm), 0, rows)?;
        Ok(true)
    }

    /// Copies the active states into `dst` when `dst` has enough backing capacity, avoiding a
    /// fresh device allocation. Returns false when `dst` is too small.
    pub(super) fn copy_into(
        &self,
        context: &CudaContext,
        stream: &DeviceStream,
        dst: &mut Self,
    ) -> Result<bool, EngError> {
        let active = self.active_bytes();
        if active > dst.states.bytes() {
            return Ok(false);
        }
        context.copy_device(
            stream,
            self.states.range(0, active)?,
            dst.states.range(0, active)?,
        )?;
        dst.health.zero_at(stream, 0, WORD)?;
        dst.rows = self.rows;
        dst.width = self.width;
        dst.blocks = self.blocks;
        dst.capacity = self.capacity;
        Ok(true)
    }

    /// A copy of the states on the device, with its own clean health word: a pass's prelude,
    /// or the restart of a pass from it.
    pub(super) fn duplicate(
        &self,
        context: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<Self, EngError> {
        let active = self.active_bytes();
        let states = context.allocate(active)?;
        context.copy_device(
            stream,
            self.states.range(0, active)?,
            states.range(0, active)?,
        )?;
        let health = context.allocate(WORD)?;
        health.zero_at(stream, 0, WORD)?;
        Ok(Self {
            states,
            health,
            rows: self.rows,
            width: self.width,
            blocks: self.blocks,
            capacity: self.capacity,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The sealed rows each state holds.
    pub(super) fn blocks(&self) -> usize {
        self.blocks
    }

    /// Whether another block can be sealed.
    pub(super) fn has_room(&self) -> bool {
        self.blocks < self.capacity
    }

    /// The shared depth site over these states.
    fn site(&self) -> Depth<'_> {
        Depth {
            width: self.width,
            capacity: self.capacity,
            eps: MIX_EPS,
            states: &self.states,
            bank: None,
            mark: None,
            health: &self.health,
        }
    }

    /// `Stream::mix(first_block, query)` of every row, optionally normalized and scaled.
    pub(super) fn mix(
        &self,
        context: &CudaContext,
        stream: &DeviceStream,
        target: MixTarget<'_>,
    ) -> Result<(), EngError> {
        let mix = Mix {
            query: target.query,
            norm: target.norm,
            first_block: target.first_block,
            out: target.out,
            stride: target.stride,
        };
        self.site()
            .mix(context, stream, mix, (0, self.blocks), self.rows)
    }

    /// `Stream::seal(next)` of every row; `next` holds one row per state, packed.
    pub(super) fn seal(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        next: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if !self.has_room() {
            return Err(bad(
                "the device prompt streams have no room for another block",
            ));
        }
        let (blocks, rows) = (self.blocks, self.rows);
        self.site()
            .apply(context, stream, Half::Mixer, true, next, (0, blocks), rows)?;
        self.blocks += 1;
        Ok(())
    }

    /// `Stream::add_current(row)` of every row; `rows` holds one row per state, packed.
    pub(super) fn add(
        &self,
        context: &CudaContext,
        stream: &DeviceStream,
        rows: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let site = self.site();
        site.apply(
            context,
            stream,
            Half::Forward,
            false,
            rows,
            (0, self.blocks),
            self.rows,
        )
    }

    /// Fails when any launch since the last check saw a value that was not finite.
    pub(super) fn check(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let mut word = [0; WORD];
        self.health.read_at(stream, 0, &mut word)?;
        if f32::from_ne_bytes(word).to_bits() != 0 {
            return Err(bad("non-finite Inkling device prompt stream"));
        }
        Ok(())
    }

    /// The host streams the device states hold.
    pub(super) fn download(&self, stream: &DeviceStream) -> Result<Vec<Stream>, EngError> {
        self.check(stream)?;
        let mut bytes = vec![0; self.active_bytes()];
        self.states.read_at(stream, 0, &mut bytes)?;
        let floats = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<WORD>()
                .0
                .iter()
                .map(|w| f32::from_ne_bytes(*w))
                .collect()
        };
        let row = self.width * WORD;
        Ok(bytes
            .chunks_exact((1 + self.capacity) * row)
            .map(|state| {
                let current = floats(&state[..row]);
                let sealed = (0..self.blocks)
                    .map(|b| floats(&state[(1 + b) * row..(2 + b) * row]))
                    .collect();
                Stream::from_parts(current, sealed)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::{device_present, lane_mix, lane_norm};

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        }

        fn row(&mut self, width: usize) -> Vec<f32> {
            (0..width).map(|_| self.next()).collect()
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn upload_floats(context: &CudaContext, stream: &DeviceStream, values: &[f32]) -> DeviceBuffer {
        let buffer = context.allocate(values.len() * WORD).unwrap();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        buffer.write_at(stream, 0, &bytes).unwrap();
        buffer
    }

    fn read_floats(buffer: &DeviceBuffer, stream: &DeviceStream) -> Vec<f32> {
        let mut bytes = vec![0; buffer.bytes()];
        buffer.read_at(stream, 0, &mut bytes).unwrap();
        bytes
            .as_chunks::<WORD>()
            .0
            .iter()
            .map(|w| f32::from_ne_bytes(*w))
            .collect()
    }

    /// A host stream's state, current row first, as the device lays it out.
    fn state_floats(stream: &Stream) -> Vec<f32> {
        let mut bytes = vec![0; stream.device_state_bytes()];
        stream.write_device_state(&mut bytes);
        bytes
            .as_chunks::<WORD>()
            .0
            .iter()
            .map(|w| f32::from_ne_bytes(*w))
            .collect()
    }

    fn state_bits(stream: &Stream) -> Vec<u32> {
        bits(&state_floats(stream))
    }

    fn max_error(device: &[f32], host: &[f32]) -> f32 {
        device
            .iter()
            .zip(host)
            .map(|(d, h)| (d - h).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn device_prompt_streams_mix_seal_and_add_in_the_lane_order() {
        if !device_present("Inkling device prompt streams") {
            return;
        }
        let context = CudaContext::new().unwrap();
        let stream = context.stream().unwrap();
        let mut rng = Lcg(7);
        let (rows, eps) = (256, 1e-5);
        // Widths below, at and above one load of every lane (2304 is nine), and the widest mix
        // of the most rows (4096 values, 63 sealed rows and the current one).
        for (width, sealed) in [
            (2304, 0),
            (2304, 1),
            (2304, 6),
            (1000, 6),
            (1000, 40),
            (960, 6),
            (100, 3),
            (4096, MAX_BLOCKS),
        ] {
            let host: Vec<Stream> = (0..rows)
                .map(|_| {
                    let mut s = Stream::new(rng.row(width));
                    for _ in 0..sealed {
                        s.seal(rng.row(width));
                    }
                    s
                })
                .collect();
            let refs: Vec<&Stream> = host.iter().collect();
            let capacity = (sealed.max(6) + 2).min(MAX_BLOCKS);
            let mut device = PromptStreams::upload(&context, &stream, &refs, capacity).unwrap();
            let query = rng.row(width);
            let gamma = rng.row(width);
            let (q, g) = (
                upload_floats(&context, &stream, &query),
                upload_floats(&context, &stream, &gamma),
            );
            // Mixes from every first block into a strided output: within rounding of the host's
            // mix, and the fused norm the lane-order norm of that mix, bit for bit.
            let stride = width + 5;
            let out = context.allocate(rows * stride * WORD).unwrap();
            let firsts: Vec<usize> = if sealed > 8 {
                vec![0, 1, sealed / 2, sealed]
            } else {
                (0..=sealed).collect()
            };
            for first in firsts {
                let mut mixed: Vec<Vec<f32>> = Vec::new();
                for norm in [false, true] {
                    device
                        .mix(
                            &context,
                            &stream,
                            MixTarget {
                                query: Some(q.range(0, q.bytes()).unwrap()),
                                norm: norm.then(|| (g.range(0, g.bytes()).unwrap(), eps)),
                                first_block: first,
                                out: out.range(0, ((rows - 1) * stride + width) * WORD).unwrap(),
                                stride,
                            },
                        )
                        .unwrap();
                    let values = read_floats(&out, &stream);
                    for (r, h) in host.iter().enumerate() {
                        let actual = &values[r * stride..][..width];
                        if norm {
                            let expected = lane_norm(&mixed[r], Some(&gamma), eps);
                            assert_eq!(
                                bits(actual),
                                bits(&expected),
                                "sealed {sealed} first {first} norm row {r}"
                            );
                        } else {
                            let error = max_error(actual, &h.mix(first, &query));
                            assert!(
                                error <= 1e-4,
                                "sealed {sealed} first {first} row {r}: max error {error}"
                            );
                            let state = state_floats(h);
                            let (current, rows) = state.split_at(width);
                            let rows: Vec<&[f32]> = rows.chunks(width).collect();
                            let lane = lane_mix(current, &rows, first, &query, MIX_EPS);
                            assert_eq!(
                                bits(actual),
                                bits(&lane),
                                "sealed {sealed} first {first} lane order row {r}"
                            );
                            mixed.push(actual.to_vec());
                        }
                    }
                }
            }
            // Without a query: the raw current row, alone or normalized and scaled.
            for norm in [false, true] {
                device
                    .mix(
                        &context,
                        &stream,
                        MixTarget {
                            query: None,
                            norm: norm.then(|| (g.range(0, g.bytes()).unwrap(), eps)),
                            first_block: 0,
                            out: out.range(0, rows * width * WORD).unwrap(),
                            stride: width,
                        },
                    )
                    .unwrap();
                let values = read_floats(&out, &stream);
                for (r, h) in host.iter().enumerate() {
                    let expected = if norm {
                        lane_norm(h.current(), Some(&gamma), eps)
                    } else {
                        h.current().to_vec()
                    };
                    assert_eq!(
                        bits(&values[r * width..][..width]),
                        bits(&expected),
                        "current row {r} norm {norm}"
                    );
                }
            }
            // Seal, then add, while a block is free: the sealed row is the lane-order norm of the
            // old current row and the add one rounded sum per element.
            if sealed == capacity {
                continue;
            }
            let next: Vec<Vec<f32>> = (0..rows).map(|_| rng.row(width)).collect();
            let addend: Vec<Vec<f32>> = (0..rows).map(|_| rng.row(width)).collect();
            let next_buffer = upload_floats(&context, &stream, &next.concat());
            let add_buffer = upload_floats(&context, &stream, &addend.concat());
            device
                .seal(
                    &context,
                    &stream,
                    next_buffer.range(0, next_buffer.bytes()).unwrap(),
                )
                .unwrap();
            device
                .add(
                    &context,
                    &stream,
                    add_buffer.range(0, add_buffer.bytes()).unwrap(),
                )
                .unwrap();
            let downloaded = device.download(&stream).unwrap();
            for (r, ((h, n), a)) in host.iter().zip(next).zip(&addend).enumerate() {
                let mut expected = state_bits(h);
                let row = expected.split_off(width);
                let current: Vec<f32> = n.iter().zip(a).map(|(x, y)| x + y).collect();
                let mut expected_state = bits(&current);
                expected_state.extend(row);
                expected_state.extend(bits(&lane_norm(h.current(), None, MIX_EPS)));
                assert_eq!(
                    state_bits(&downloaded[r]),
                    expected_state,
                    "state of row {r}"
                );
            }
        }
    }

    #[test]
    fn prompt_streams_reload_and_copy_into_preserve_tail_chunks() {
        if !device_present("Inkling prompt streams reload and copy_into") {
            return;
        }
        let context = CudaContext::new().unwrap();
        let stream = context.stream().unwrap();
        let mut rng = Lcg(42);
        let width = 128;
        let full_rows = 16;
        let tail_rows = 5;
        let capacity = 4;

        let make_streams = |count: usize, sealed: usize, rng: &mut Lcg| -> Vec<Stream> {
            (0..count)
                .map(|_| {
                    let mut s = Stream::new(rng.row(width));
                    for _ in 0..sealed {
                        s.seal(rng.row(width));
                    }
                    s
                })
                .collect()
        };

        let full = make_streams(full_rows, 2, &mut rng);
        let full_refs: Vec<&Stream> = full.iter().collect();
        let mut pooled = PromptStreams::upload(&context, &stream, &full_refs, capacity).unwrap();
        let mut spare = pooled.duplicate(&context, &stream).unwrap();

        // Reload with a smaller tail chunk and verify download + copy_into match bit-for-bit.
        let tail = make_streams(tail_rows, 1, &mut rng);
        let tail_refs: Vec<&Stream> = tail.iter().collect();
        assert!(pooled.reload(&stream, &tail_refs, capacity).unwrap());
        let got_tail = pooled.download(&stream).unwrap();
        assert_eq!(got_tail.len(), tail_rows);
        for (r, (got, want)) in got_tail.iter().zip(&tail).enumerate() {
            assert_eq!(state_bits(got), state_bits(want), "tail row {r}");
        }

        assert!(pooled.copy_into(&context, &stream, &mut spare).unwrap());
        let got_copy = spare.download(&stream).unwrap();
        assert_eq!(got_copy.len(), tail_rows);
        for (r, (got, want)) in got_copy.iter().zip(&tail).enumerate() {
            assert_eq!(state_bits(got), state_bits(want), "copied tail row {r}");
        }

        // Oversized reload must decline cleanly without mutating active state.
        let oversized = make_streams(full_rows + 1, 0, &mut rng);
        let oversized_refs: Vec<&Stream> = oversized.iter().collect();
        assert!(!pooled.reload(&stream, &oversized_refs, capacity).unwrap());
        assert_eq!(pooled.rows(), tail_rows);
    }

    #[test]
    fn prompt_streams_seed_from_device_rows_matches_host_upload() {
        if !device_present("Inkling prompt streams seed_from_device_rows") {
            return;
        }
        let context = CudaContext::new().unwrap();
        let stream = context.stream().unwrap();
        let mut rng = Lcg(99);
        let width = 128;
        let capacity = 4;
        let eps = 1e-6;
        let gamma = rng.row(width);
        let gamma_dev = upload_floats(&context, &stream, &gamma);

        let full_raw: Vec<Vec<f32>> = (0..12).map(|_| rng.row(width)).collect();
        let full_raw_dev = upload_floats(&context, &stream, &full_raw.concat());
        let mut device = PromptStreams::seed_from_device_rows(
            &context,
            &stream,
            full_raw_dev.range(0, full_raw_dev.bytes()).unwrap(),
            (full_raw.len(), width, capacity),
            (gamma_dev.range(0, gamma_dev.bytes()).unwrap(), eps),
        )
        .unwrap();
        device.check(&stream).unwrap();
        let got_full = device.download(&stream).unwrap();
        assert_eq!(got_full.len(), full_raw.len());
        for (r, (got, raw)) in got_full.iter().zip(&full_raw).enumerate() {
            let expected = Stream::new(lane_norm(raw, Some(&gamma), eps));
            assert_eq!(state_bits(got), state_bits(&expected), "full row {r}");
        }

        // Reuse the pooled buffer for a smaller tail chunk and verify bit-exact parity.
        let tail_raw: Vec<Vec<f32>> = (0..5).map(|_| rng.row(width)).collect();
        let tail_raw_dev = upload_floats(&context, &stream, &tail_raw.concat());
        assert!(
            device
                .reload_from_device_rows(
                    &context,
                    &stream,
                    tail_raw_dev.range(0, tail_raw_dev.bytes()).unwrap(),
                    (tail_raw.len(), width, capacity),
                    (gamma_dev.range(0, gamma_dev.bytes()).unwrap(), eps),
                )
                .unwrap()
        );
        device.check(&stream).unwrap();
        let got_tail = device.download(&stream).unwrap();
        assert_eq!(got_tail.len(), tail_raw.len());
        for (r, (got, raw)) in got_tail.iter().zip(&tail_raw).enumerate() {
            let expected = Stream::new(lane_norm(raw, Some(&gamma), eps));
            assert_eq!(state_bits(got), state_bits(&expected), "tail row {r}");
        }
    }
}
