//! Where the bytes of one prefix entry sit in a family's host slab, and how an entry is cut into
//! the objects of the disk cache. Pure arithmetic over byte offsets: a family builds the layout
//! of an entry from its own state geometry and the tier does the rest.

use super::SlotBytes;
use crate::EngError;

/// Sparse host copy of a canonical snapshot when immutable prefix frames (`0..skip_prefix_rows`)
/// are already persisted on disk. Holds only non-overlapping `(slab_offset, bytes)` segments for
/// fixed/windowed state and newly appended attention slices at their exact canonical slab offsets.
#[allow(
    dead_code,
    reason = "used by incremental MLX and Metal snapshot persistence"
)]
pub(crate) struct SparseCanonicalSlot {
    /// Non-overlapping `(slab_offset, bytes)` segments in strictly ascending `slab_offset` order.
    segments: Vec<(usize, Vec<u8>)>,
}

#[allow(
    dead_code,
    reason = "used by incremental MLX and Metal snapshot persistence"
)]
impl SparseCanonicalSlot {
    /// Validates that `segments` are non-overlapping and in strictly ascending `slab_offset` order.
    pub(crate) fn new(segments: Vec<(usize, Vec<u8>)>) -> Result<Self, EngError> {
        let mut prev_end = 0usize;
        for (idx, (start, seg)) in segments.iter().enumerate() {
            if idx > 0 && *start < prev_end {
                return Err(EngError::BadRequest(format!(
                    "kv disk: sparse canonical segment {idx} at {start} overlaps previous end {prev_end}"
                )));
            }
            prev_end = start.checked_add(seg.len()).ok_or_else(|| {
                EngError::BadRequest("kv disk: sparse canonical segment overflows usize".into())
            })?;
        }
        Ok(Self { segments })
    }
}

impl SlotBytes for SparseCanonicalSlot {
    fn read(&self, at: usize, out: &mut [u8]) -> Result<(), EngError> {
        if out.is_empty() {
            return Ok(());
        }
        let Some(end) = at.checked_add(out.len()) else {
            return Err(EngError::BadRequest(
                "kv disk: sparse canonical read overflows".into(),
            ));
        };
        let idx = self
            .segments
            .partition_point(|(start, _)| *start <= at)
            .checked_sub(1)
            .ok_or_else(|| {
                EngError::BadRequest(
                    "kv disk: sparse canonical read hit skipped prefix range".into(),
                )
            })?;
        let (start, seg) = &self.segments[idx];
        let seg_end = start.saturating_add(seg.len());
        if end > seg_end {
            return Err(EngError::BadRequest(
                "kv disk: sparse canonical read crossed skipped prefix boundary".into(),
            ));
        }
        let rel = at - start;
        out.copy_from_slice(&seg[rel..rel + out.len()]);
        Ok(())
    }
}

/// Receives the bytes that belong at a slab offset.
pub(crate) type Put<'a> = dyn FnMut(usize, &[u8]) -> Result<(), EngError> + 'a;

/// A contiguous piece of an entry's slab: `bytes` at `slab` offset of the held slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) slab: usize,
    pub(crate) bytes: usize,
}

/// Minimum block alignment in rows for chunked attention-layer objects, matching the disk
/// record envelope's 256-row block size.
const FRAME_BLOCK_ROWS: usize = 256;

/// Maximum distinct dependency objects a single disk manifest can reference.
const MANIFEST_DEPENDENCY_MAX: usize = 256;

/// Default target frame height (in committed token rows) for chunked attention-layer objects.
pub(crate) const DEFAULT_FRAME_ROWS: usize = 4_096;

/// Target maximum byte size per striped `ObjectRole::FixedState` (balanced) or
/// `ObjectRole::Pages` (prefix-stable head chunks) object so large monolithic slabs split across
/// parallel `FinishPool` writers and `extra_read_rings` readers instead of saturating one core's
/// SHA-256 pipeline. Objects at or below this bound stay single objects.
pub(crate) const FIXED_STATE_STRIPE_BYTES: usize = 8 << 20;

/// What one object of an entry holds, which is what the manifest names it by. The envelope fixes
/// the page size (256 rows), so a family names either a constant-size state kind, all rows of a
/// layer, or one block-aligned row frame of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectRole {
    /// State of constant size whatever the length (recurrent state): `kind` names it.
    FixedState { kind: &'static str },
    /// The rows `0..positions` of one attention layer's cache.
    Pages,
    /// A block-aligned frame `[first_pos, first_pos + valid_rows)` of `layer`'s attention cache.
    PageChunk {
        layer: u32,
        first_pos: u64,
        valid_rows: u64,
    },
}

/// Chooses the smallest 256-row multiple `>= min_frame_rows.max(256)` such that the total
/// distinct objects (`fixed_objects + sliding_layers + linear_layers * frames_per_layer`) fits
/// within the manifest limit of 256 dependencies.
pub(crate) fn effective_frame_rows(
    committed_rows: usize,
    fixed_objects: usize,
    linear_layers: usize,
    sliding_layers: usize,
    min_frame_rows: usize,
) -> Result<usize, EngError> {
    let base_objects = fixed_objects
        .checked_add(sliding_layers)
        .ok_or_else(|| EngError::BadRequest("kv disk: object count overflows".into()))?;
    let min_objects = base_objects
        .checked_add(linear_layers)
        .ok_or_else(|| EngError::BadRequest("kv disk: object count overflows".into()))?;
    if base_objects > MANIFEST_DEPENDENCY_MAX
        || (committed_rows > 0 && min_objects > MANIFEST_DEPENDENCY_MAX)
    {
        return Err(EngError::BadRequest(format!(
            "kv disk: {min_objects} minimum objects exceed the {MANIFEST_DEPENDENCY_MAX}-dependency manifest limit"
        )));
    }
    let floor = min_frame_rows
        .max(FRAME_BLOCK_ROWS)
        .checked_next_multiple_of(FRAME_BLOCK_ROWS)
        .ok_or_else(|| EngError::BadRequest("kv disk: frame rows overflow usize".into()))?;
    if committed_rows == 0 || linear_layers == 0 {
        return Ok(floor);
    }
    let budget = MANIFEST_DEPENDENCY_MAX - base_objects;
    let max_frames_per_layer = budget / linear_layers;
    let min_for_cap = committed_rows.div_ceil(max_frames_per_layer);
    floor
        .max(min_for_cap)
        .checked_next_multiple_of(FRAME_BLOCK_ROWS)
        .ok_or_else(|| EngError::BadRequest("kv disk: frame rows overflow usize".into()))
}

/// The objects of one entry, in file order, each the runs of the slab that make it up back to
/// back, and what each holds. An object does not depend on the capacity of the process that
/// wrote it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SlabLayout {
    pub(crate) objects: Vec<Vec<Run>>,
    pub(crate) roles: Vec<ObjectRole>,
}

impl SlabLayout {
    /// The byte length of every object, in file order.
    pub(crate) fn object_bytes(&self) -> Vec<u64> {
        self.objects
            .iter()
            .map(|runs| runs.iter().map(|run| run.bytes as u64).sum())
            .collect()
    }

    /// Every run in the order the objects are written.
    pub(crate) fn flat(&self) -> Vec<Run> {
        self.objects.iter().flatten().copied().collect()
    }

    /// Places `bytes`, which start `offset` bytes into object `object`, at their slab offsets.
    pub(crate) fn scatter(
        &self,
        object: usize,
        mut offset: u64,
        mut bytes: &[u8],
        put: &mut Put<'_>,
    ) -> Result<(), EngError> {
        let runs: &[Run] = self
            .objects
            .get(object)
            .ok_or_else(|| EngError::BadRequest("kv disk: object index".into()))?;
        let mut start = 0u64;
        for run in runs {
            let end = start + run.bytes as u64;
            if offset < end && !bytes.is_empty() {
                let within = (offset - start) as usize;
                let take = (run.bytes - within).min(bytes.len());
                put(run.slab + within, &bytes[..take])?;
                bytes = &bytes[take..];
                offset += take as u64;
            }
            start = end;
        }
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(EngError::BadRequest(
                "kv disk: bytes past the end of an object".into(),
            ))
        }
    }

    /// Slices `0..committed_rows` of `layer` into block-aligned `(first_pos, valid_rows)` frames
    /// of at most `frame_rows` rows, appending each frame's slab runs and [`ObjectRole::PageChunk`]
    /// in frame order.
    pub(crate) fn push_framed_linear_layer(
        &mut self,
        layer: u32,
        committed_rows: usize,
        frame_rows: usize,
        mut frame_runs: impl FnMut(usize, usize) -> Result<Vec<Run>, EngError>,
    ) -> Result<(), EngError> {
        if frame_rows == 0 || !frame_rows.is_multiple_of(FRAME_BLOCK_ROWS) {
            return Err(EngError::BadRequest(format!(
                "kv disk: frame_rows ({frame_rows}) must be a positive multiple of {FRAME_BLOCK_ROWS}"
            )));
        }
        let mut first_pos = 0usize;
        while first_pos < committed_rows {
            let valid_rows = (committed_rows - first_pos).min(frame_rows);
            let runs = frame_runs(first_pos, valid_rows)?;
            self.objects.push(runs);
            self.roles.push(ObjectRole::PageChunk {
                layer,
                first_pos: first_pos as u64,
                valid_rows: valid_rows as u64,
            });
            first_pos += valid_rows;
        }
        Ok(())
    }

    /// Splits oversized `ObjectRole::FixedState` (balanced) and `ObjectRole::Pages`
    /// (prefix-stable fixed `FIXED_STATE_STRIPE_BYTES` chunks) objects while staying within
    /// `MANIFEST_DEPENDENCY_MAX` (`256`).
    ///
    /// Pass 1 stripes `FixedState` first so fixed state is never starved of spare dependency
    /// slots by later `Pages` layers; Pass 2 stripes `Pages` into fixed-size head chunks so
    /// row-major / contiguous-prefix growth preserves bit-identical leading objects for
    /// content-addressed deduplication while all layouts gain multi-worker verified NVMe reads.
    /// `PageChunk` entries remain untouched.
    pub(crate) fn stripe_large_objects(&mut self) {
        self.stripe_large_objects_with(FIXED_STATE_STRIPE_BYTES);
    }

    fn stripe_large_objects_with(&mut self, max_stripe_bytes: usize) {
        if max_stripe_bytes == 0 || self.objects.len() >= MANIFEST_DEPENDENCY_MAX {
            return;
        }
        let mut spare = MANIFEST_DEPENDENCY_MAX - self.objects.len();
        // Pass 1: balanced striping for `FixedState` (fixed size across turns).
        self.stripe_pass(max_stripe_bytes, &mut spare, false);
        // Pass 2: prefix-stable fixed-size striping for `Pages` (growing across turns).
        if spare > 0 {
            self.stripe_pass(max_stripe_bytes, &mut spare, true);
        }
    }

    fn stripe_pass(&mut self, max_stripe_bytes: usize, spare: &mut usize, pages_pass: bool) {
        let matches_pass = |role: ObjectRole| {
            if pages_pass {
                matches!(role, ObjectRole::Pages)
            } else {
                matches!(role, ObjectRole::FixedState { .. })
            }
        };
        let any_split = self.objects.iter().zip(&self.roles).any(|(runs, &role)| {
            matches_pass(role)
                && runs
                    .iter()
                    .try_fold(0usize, |acc, r| acc.checked_add(r.bytes))
                    .is_some_and(|total| total > max_stripe_bytes)
        });
        if !any_split {
            return;
        }
        let old_objects = std::mem::take(&mut self.objects);
        let old_roles = std::mem::take(&mut self.roles);
        for (runs, role) in old_objects.into_iter().zip(old_roles) {
            let total = runs
                .iter()
                .try_fold(0usize, |acc, r| acc.checked_add(r.bytes));
            let Some(total) =
                total.filter(|&n| *spare > 0 && matches_pass(role) && n > max_stripe_bytes)
            else {
                self.objects.push(runs);
                self.roles.push(role);
                continue;
            };
            let parts = total.div_ceil(max_stripe_bytes).min(*spare + 1);
            if parts <= 1 {
                self.objects.push(runs);
                self.roles.push(role);
                continue;
            }
            *spare -= parts - 1;
            let (base, rem) = (total / parts, total % parts);
            let mut run_idx = 0usize;
            let mut run_off = 0usize;
            let mut remaining = total;
            for part in 0..parts {
                let mut need = if pages_pass {
                    // Fixed `max_stripe_bytes` head chunks keep byte boundaries stable on
                    // contiguous-prefix growth; the final part absorbs any tail (including when
                    // capped by `spare`).
                    let chunk = if part + 1 == parts {
                        remaining
                    } else {
                        max_stripe_bytes
                    };
                    remaining -= chunk;
                    chunk
                } else {
                    base + usize::from(part < rem)
                };
                let mut stripe = Vec::new();
                while need > 0 {
                    let run = runs[run_idx];
                    let avail = run.bytes - run_off;
                    let take = avail.min(need);
                    stripe.push(Run {
                        slab: run.slab + run_off,
                        bytes: take,
                    });
                    need -= take;
                    run_off += take;
                    if run_off == run.bytes {
                        run_idx += 1;
                        run_off = 0;
                    }
                }
                self.objects.push(stripe);
                self.roles.push(role);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> SlabLayout {
        SlabLayout {
            roles: vec![
                ObjectRole::FixedState { kind: "state" },
                ObjectRole::Pages,
                ObjectRole::Pages,
            ],
            objects: vec![
                vec![Run { slab: 0, bytes: 10 }],
                vec![
                    Run {
                        slab: 100,
                        bytes: 6,
                    },
                    Run {
                        slab: 200,
                        bytes: 4,
                    },
                ],
                vec![Run {
                    slab: 300,
                    bytes: 8,
                }],
            ],
        }
    }

    #[test]
    fn object_sizes_and_flat_runs_follow_the_file_order() {
        let layout = layout();
        assert_eq!(layout.object_bytes(), vec![10, 10, 8]);
        let flat = layout.flat();
        assert_eq!(flat.len(), 4);
        assert_eq!(flat[0], Run { slab: 0, bytes: 10 });
        assert_eq!(
            flat[3],
            Run {
                slab: 300,
                bytes: 8
            }
        );
    }

    #[test]
    fn scatter_splits_a_chunk_across_runs_and_refuses_bytes_past_the_object() {
        let layout = layout();
        let placed: std::cell::RefCell<Vec<(usize, Vec<u8>)>> = Default::default();
        let mut put = |slab: usize, bytes: &[u8]| {
            placed.borrow_mut().push((slab, bytes.to_vec()));
            Ok(())
        };
        // Bytes 4..10 of object 1 cross from its first run into its second.
        layout.scatter(1, 4, &[1, 2, 3, 4, 5, 6], &mut put).unwrap();
        assert_eq!(
            *placed.borrow(),
            vec![(104, vec![1, 2]), (200, vec![3, 4, 5, 6])]
        );
        placed.borrow_mut().clear();
        layout.scatter(0, 0, &[9; 10], &mut put).unwrap();
        assert_eq!(*placed.borrow(), vec![(0, vec![9; 10])]);
        assert!(layout.scatter(2, 6, &[0; 3], &mut put).is_err());
        assert!(layout.scatter(3, 0, &[0], &mut put).is_err());
    }

    #[test]
    fn effective_frame_rows_bounds_256k_64_layers_to_manifest_dependency_limit() {
        let frame_rows = effective_frame_rows(262_144, 0, 64, 0, DEFAULT_FRAME_ROWS).unwrap();
        assert!(frame_rows.is_multiple_of(FRAME_BLOCK_ROWS));
        assert!(frame_rows >= DEFAULT_FRAME_ROWS);
        assert!(64 * 262_144usize.div_ceil(frame_rows) <= MANIFEST_DEPENDENCY_MAX);
        assert_eq!(frame_rows, 65_536);

        // Smaller layer counts keep the requested floor when within 256 dependencies.
        assert_eq!(
            effective_frame_rows(8_192, 1, 8, 2, DEFAULT_FRAME_ROWS).unwrap(),
            DEFAULT_FRAME_ROWS
        );
        // Unaligned or sub-block floors round up to the 256-row block alignment.
        assert_eq!(effective_frame_rows(1_024, 0, 1, 0, 1).unwrap(), 256);
        assert_eq!(effective_frame_rows(4_096, 0, 1, 0, 300).unwrap(), 512);
        // Exceeding 256 base + linear-layer minimum objects fails with BadRequest.
        assert!(matches!(
            effective_frame_rows(262_144, 1, 256, 0, DEFAULT_FRAME_ROWS),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn effective_frame_rows_accepts_256_linear_layers_and_refuses_257_at_256k() {
        let frame_rows = effective_frame_rows(262_144, 0, 256, 0, DEFAULT_FRAME_ROWS).unwrap();
        assert_eq!(frame_rows, 262_144);
        assert_eq!(
            256 * 262_144usize.div_ceil(frame_rows),
            MANIFEST_DEPENDENCY_MAX
        );
        assert!(matches!(
            effective_frame_rows(262_144, 0, 257, 0, DEFAULT_FRAME_ROWS),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn effective_frame_rows_enforces_exact_256_dep_limit_with_fixed_and_ring_objects() {
        let frame_rows = effective_frame_rows(262_144, 3, 249, 4, DEFAULT_FRAME_ROWS).unwrap();
        assert_eq!(frame_rows, 262_144);
        assert_eq!(
            3 + 4 + 249 * 262_144usize.div_ceil(frame_rows),
            MANIFEST_DEPENDENCY_MAX
        );
        assert!(matches!(
            effective_frame_rows(262_144, 3, 250, 4, DEFAULT_FRAME_ROWS),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn effective_frame_rows_pins_realistic_256k_geometries() {
        let ten_layer = effective_frame_rows(262_144, 1, 10, 0, DEFAULT_FRAME_ROWS).unwrap();
        assert_eq!(ten_layer, 10_496);
        let ten_layer_deps = 1 + 10 * 262_144usize.div_ceil(ten_layer);
        assert_eq!(ten_layer_deps, 251);
        assert!(ten_layer_deps <= MANIFEST_DEPENDENCY_MAX);

        let ten_layer_12k = effective_frame_rows(262_144, 1, 10, 0, 12_288).unwrap();
        assert_eq!(ten_layer_12k, 12_288);
        assert_eq!(1 + 10 * 262_144usize.div_ceil(ten_layer_12k), 221);

        let sixty_four_layer = effective_frame_rows(262_144, 1, 64, 0, DEFAULT_FRAME_ROWS).unwrap();
        assert_eq!(sixty_four_layer, 87_552);
        assert_eq!(1 + 64 * 262_144usize.div_ceil(sixty_four_layer), 193);
    }

    #[test]
    fn push_framed_linear_layer_slices_frames_and_rejects_unaligned_frame_rows() {
        let mut layout = SlabLayout {
            objects: Vec::new(),
            roles: Vec::new(),
        };
        layout
            .push_framed_linear_layer(3, 2_500, 1_024, |first_pos, valid_rows| {
                Ok(vec![Run {
                    slab: first_pos * 16,
                    bytes: valid_rows * 16,
                }])
            })
            .unwrap();
        assert_eq!(
            layout.roles,
            vec![
                ObjectRole::PageChunk {
                    layer: 3,
                    first_pos: 0,
                    valid_rows: 1_024,
                },
                ObjectRole::PageChunk {
                    layer: 3,
                    first_pos: 1_024,
                    valid_rows: 1_024,
                },
                ObjectRole::PageChunk {
                    layer: 3,
                    first_pos: 2_048,
                    valid_rows: 452,
                },
            ]
        );
        assert_eq!(layout.object_bytes(), vec![16_384, 16_384, 7_232]);
        assert!(matches!(
            layout.push_framed_linear_layer(0, 1_024, 0, |_, _| Ok(Vec::new())),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            layout.push_framed_linear_layer(0, 1_024, 300, |_, _| Ok(Vec::new())),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn stripe_large_objects_balances_fixed_state_and_prefix_stripes_pages() {
        // Exactly at the threshold stays a single object.
        let mut exact = SlabLayout {
            objects: vec![vec![Run {
                slab: 0,
                bytes: FIXED_STATE_STRIPE_BYTES,
            }]],
            roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
        };
        exact.stripe_large_objects();
        assert_eq!(exact.object_bytes(), vec![FIXED_STATE_STRIPE_BYTES as u64]);

        // 68,484,046 B (~65.31 MiB) fixed state splits into 9 balanced <= 8 MiB stripes;
        // 20 MiB Pages splits into prefix-stable [8 MiB, 8 MiB, 4 MiB].
        let mut q36 = SlabLayout {
            objects: vec![
                vec![Run {
                    slab: 0,
                    bytes: 68_484_046,
                }],
                vec![Run {
                    slab: 68_484_046,
                    bytes: 20 << 20,
                }],
            ],
            roles: vec![
                ObjectRole::FixedState { kind: "deltanet" },
                ObjectRole::Pages,
            ],
        };
        q36.stripe_large_objects();
        let bytes = q36.object_bytes();
        assert_eq!(bytes.len(), 12);
        assert_eq!(bytes[9..12], [8 << 20, 8 << 20, 4 << 20]);
        assert!(
            bytes[..9]
                .iter()
                .all(|&b| b <= FIXED_STATE_STRIPE_BYTES as u64)
        );
        assert_eq!(bytes[..9].iter().sum::<u64>(), 68_484_046);
        assert_eq!(
            q36.roles[..9],
            [ObjectRole::FixedState { kind: "deltanet" }; 9]
        );
        assert_eq!(q36.roles[9..12], [ObjectRole::Pages; 3]);

        // Growing Pages from 20 MiB -> 22 MiB preserves identical leading 8 MiB chunks.
        let mut grown = SlabLayout {
            objects: vec![vec![Run {
                slab: 0,
                bytes: 22 << 20,
            }]],
            roles: vec![ObjectRole::Pages],
        };
        grown.stripe_large_objects();
        assert_eq!(grown.object_bytes(), vec![8 << 20, 8 << 20, 6 << 20]);

        // Multi-run fixed state splits cleanly across run boundaries and obeys cap = 256.
        let mut multi = SlabLayout {
            objects: vec![
                vec![
                    Run { slab: 0, bytes: 10 },
                    Run {
                        slab: 100,
                        bytes: 20,
                    },
                ],
                vec![Run {
                    slab: 200,
                    bytes: 5,
                }],
            ],
            roles: vec![ObjectRole::FixedState { kind: "mamba" }, ObjectRole::Pages],
        };
        multi.stripe_large_objects_with(10);
        assert_eq!(
            multi.objects,
            vec![
                vec![Run { slab: 0, bytes: 10 }],
                vec![Run {
                    slab: 100,
                    bytes: 10
                }],
                vec![Run {
                    slab: 110,
                    bytes: 10
                }],
                vec![Run {
                    slab: 200,
                    bytes: 5
                }],
            ]
        );

        // When `spare` is smaller than full 8 MiB striping, trailing Pages chunk absorbs tail.
        let mut capped_pages = SlabLayout {
            objects: (0..MANIFEST_DEPENDENCY_MAX - 2)
                .map(|i| {
                    vec![Run {
                        slab: i * 16,
                        bytes: if i == 0 { 30 << 20 } else { 16 },
                    }]
                })
                .collect(),
            roles: vec![ObjectRole::Pages; MANIFEST_DEPENDENCY_MAX - 2],
        };
        capped_pages.stripe_large_objects();
        assert_eq!(capped_pages.objects.len(), MANIFEST_DEPENDENCY_MAX);
        assert_eq!(
            capped_pages.object_bytes()[..3],
            [8 << 20, 8 << 20, 14 << 20]
        );

        // Pass 1 reserves spare slots for FixedState before Pages striping runs.
        let mut fixed_first = SlabLayout {
            objects: (0..MANIFEST_DEPENDENCY_MAX - 2)
                .map(|i| {
                    vec![Run {
                        slab: i * 16,
                        bytes: if i == 0 {
                            20 << 20
                        } else if i == 1 {
                            24 << 20
                        } else {
                            16
                        },
                    }]
                })
                .collect(),
            roles: (0..MANIFEST_DEPENDENCY_MAX - 2)
                .map(|i| {
                    if i == 1 {
                        ObjectRole::FixedState { kind: "deltanet" }
                    } else {
                        ObjectRole::Pages
                    }
                })
                .collect(),
        };
        fixed_first.stripe_large_objects();
        assert_eq!(fixed_first.objects.len(), MANIFEST_DEPENDENCY_MAX);
        assert_eq!(fixed_first.object_bytes()[0], 20 << 20);
        assert_eq!(
            fixed_first.object_bytes()[1..4],
            [8 << 20, 8 << 20, 8 << 20]
        );

        let mut full = SlabLayout {
            objects: (0..MANIFEST_DEPENDENCY_MAX)
                .map(|i| {
                    vec![Run {
                        slab: i * 16,
                        bytes: if i == 0 { 68_484_046 } else { 16 },
                    }]
                })
                .collect(),
            roles: (0..MANIFEST_DEPENDENCY_MAX)
                .map(|i| {
                    if i == 0 {
                        ObjectRole::FixedState { kind: "deltanet" }
                    } else {
                        ObjectRole::Pages
                    }
                })
                .collect(),
        };
        full.stripe_large_objects();
        assert_eq!(full.objects.len(), MANIFEST_DEPENDENCY_MAX);
        assert_eq!(full.object_bytes()[0], 68_484_046);

        // Two oversized fixed-state objects share limited spare slots across iterations.
        let mut two_large = SlabLayout {
            objects: (0..MANIFEST_DEPENDENCY_MAX - 5)
                .map(|i| {
                    vec![Run {
                        slab: i * 16,
                        bytes: if i < 2 { 32 << 20 } else { 16 },
                    }]
                })
                .collect(),
            roles: (0..MANIFEST_DEPENDENCY_MAX - 5)
                .map(|i| {
                    if i < 2 {
                        ObjectRole::FixedState { kind: "deltanet" }
                    } else {
                        ObjectRole::Pages
                    }
                })
                .collect(),
        };
        two_large.stripe_large_objects();
        assert_eq!(two_large.objects.len(), MANIFEST_DEPENDENCY_MAX);
        let two_bytes = two_large.object_bytes();
        assert_eq!(two_bytes[..4].iter().sum::<u64>(), 32 << 20);
        assert_eq!(two_bytes[4..7].iter().sum::<u64>(), 32 << 20);
    }
}
