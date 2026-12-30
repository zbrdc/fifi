use super::*;
use crate::kernels::cuda::resident::step_params::{POS_MAX, STATUS_INVALID_STEP_STATE};
use crate::kernels::cuda::testkit::{
    Rng, device_present, floats, read_bytes, upload_f32, upload_filled,
};
use crate::kernels::cuda::{CapturePlan, DeviceBuffer};

const SHAPE: RelativeAttentionShape = RelativeAttentionShape {
    query_heads: 24,
    kv_heads: 8,
    relative_dims: 16,
    // A ring past the block's bias-table threshold (64 rows) and an extent short of it, so the
    // positions cover both bias paths and distances with and without a bias.
    relative_extent: 70,
    capacity: 83,
};
const QUERY: usize = SHAPE.query_heads * HEAD_DIM;
const KV: usize = SHAPE.kv_heads * HEAD_DIM;

fn pattern(len: usize, seed: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed as u64);
    (0..len)
        .map(|_| (rng.below(1031) as f32 - 515.0) / 431.0)
        .collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().copied().flat_map(f32::to_le_bytes).collect()
}

struct Fixture {
    q: Vec<f32>,
    relative: Vec<f32>,
    table: Vec<f32>,
    sinks: Vec<f32>,
    gates: Vec<f32>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Fixture {
    fn new(steps: usize) -> Self {
        Self {
            q: pattern(QUERY, 1),
            relative: pattern(SHAPE.query_heads * SHAPE.relative_dims, 2),
            table: pattern(SHAPE.relative_dims * SHAPE.relative_extent, 3),
            sinks: pattern(SHAPE.query_heads, 4)
                .into_iter()
                .map(|s| s * 8.0)
                .collect(),
            gates: pattern(QUERY, 5).into_iter().map(|x| x * 4.0).collect(),
            keys: (0..steps).map(|p| pattern(KV, p * 2 + 6)).collect(),
            values: (0..steps).map(|p| pattern(KV, p * 2 + 7)).collect(),
        }
    }

    fn reference(&self, pos: usize) -> Vec<f32> {
        let row = Row {
            q: &self.q,
            relative: &self.relative,
            sinks: &self.sinks,
            gates: &self.gates,
        };
        reference(row, &self.keys, &self.values, &self.table, pos)
    }
}

/// The per-row inputs of one query: Q, the relative coefficients, the sinks and the gates.
#[derive(Clone, Copy)]
struct Row<'a> {
    q: &'a [f32],
    relative: &'a [f32],
    sinks: &'a [f32],
    gates: &'a [f32],
}

/// Newest-first FP64 reference with the unscaled relative logits and zero-value sink in the same
/// positions as the CPU family. `keys` and `values` use position as their index.
fn reference(
    row: Row<'_>,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    table: &[f32],
    pos: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; QUERY];
    let visible = pos.saturating_sub(SHAPE.capacity - 1)..=pos;
    let (rows, _) = out.as_chunks_mut::<HEAD_DIM>();
    for (head, slot) in rows.iter_mut().enumerate() {
        let q = head * HEAD_DIM;
        let kv = head / (SHAPE.query_heads / SHAPE.kv_heads) * HEAD_DIM;
        let scores = scores(row, keys, table, pos, head);
        let sink = f64::from(row.sinks[head]);
        let peak = scores.iter().copied().fold(sink, f64::max);
        let masses: Vec<_> = scores.iter().map(|score| (score - peak).exp()).collect();
        let normalizer = (sink - peak).exp() + masses.iter().sum::<f64>();
        for (d, result) in slot.iter_mut().enumerate() {
            let value: f64 = visible
                .clone()
                .rev()
                .zip(&masses)
                .map(|(token, mass)| mass * f64::from(values[token][kv + d]))
                .sum();
            let gate = 1.0 / (1.0 + (-f64::from(row.gates[q + d])).exp());
            *result = (value / normalizer * gate) as f32;
        }
    }
    out
}

fn scores(row: Row<'_>, keys: &[Vec<f32>], table: &[f32], pos: usize, head: usize) -> Vec<f64> {
    let q = head * HEAD_DIM;
    let rel = head * SHAPE.relative_dims;
    let kv = head / (SHAPE.query_heads / SHAPE.kv_heads) * HEAD_DIM;
    (0..=(pos.min(SHAPE.capacity - 1)))
        .map(|distance| {
            let qk: f64 = (0..HEAD_DIM)
                .map(|d| f64::from(row.q[q + d]) * f64::from(keys[pos - distance][kv + d]))
                .sum();
            let mut bias = 0.0;
            if distance < SHAPE.relative_extent {
                for c in 0..SHAPE.relative_dims {
                    bias += f64::from(row.relative[rel + c])
                        * f64::from(table[c * SHAPE.relative_extent + distance]);
                }
            }
            qk / (HEAD_DIM as f64).sqrt() + bias
        })
        .collect()
}

struct Buffers {
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    relative: DeviceBuffer,
    table: DeviceBuffer,
    sinks: DeviceBuffer,
    gates: DeviceBuffer,
    keys: DeviceBuffer,
    values: DeviceBuffer,
    pos: DeviceBuffer,
    status: DeviceBuffer,
    out: DeviceBuffer,
}

impl Buffers {
    fn new(ctx: &CudaContext, fixture: &Fixture) -> Self {
        let allocate = |bytes| upload_filled(ctx, 0xff, bytes);
        Self {
            q: upload_f32(ctx, &fixture.q),
            k: allocate(KV * 4),
            v: allocate(KV * 4),
            relative: upload_f32(ctx, &fixture.relative),
            table: upload_f32(ctx, &fixture.table),
            sinks: upload_f32(ctx, &fixture.sinks),
            gates: upload_f32(ctx, &fixture.gates),
            keys: allocate(SHAPE.capacity * KV * 4),
            values: allocate(SHAPE.capacity * KV * 4),
            pos: allocate(4),
            status: upload_filled(ctx, 0, 4),
            out: allocate(QUERY * 4),
        }
    }

    fn pins(&self) -> [&DeviceBuffer; RANGES] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.relative,
            &self.table,
            &self.sinks,
            &self.gates,
            &self.keys,
            &self.values,
            &self.pos,
            &self.status,
            &self.out,
        ]
    }

    fn call(&self) -> RelativeAttentionCall<'_> {
        RelativeAttentionCall {
            shape: SHAPE,
            kv_format: RelativeKvFormat::F32,
            hadamard_sign_seed: None,
            q: whole(&self.q),
            k: whole(&self.k),
            v: whole(&self.v),
            relative: whole(&self.relative),
            table: whole(&self.table),
            sinks: whole(&self.sinks),
            gates: whole(&self.gates),
            k_cache: whole(&self.keys),
            v_cache: whole(&self.values),
            pos: whole(&self.pos),
            status: whole(&self.status),
            out: whole(&self.out),
        }
    }

    fn set_position(&self, stream: &DeviceStream, fixture: &Fixture, pos: usize) {
        self.k
            .write_at(stream, 0, &bytes(&fixture.keys[pos]))
            .unwrap();
        self.v
            .write_at(stream, 0, &bytes(&fixture.values[pos]))
            .unwrap();
        self.pos
            .write_at(stream, 0, &(pos as i32).to_le_bytes())
            .unwrap();
    }
}

fn whole(buf: &DeviceBuffer) -> DeviceRange<'_> {
    buf.range(0, buf.bytes()).expect("whole device buffer")
}

fn compare(actual: &[u8], expected: &[f32], pos: usize) {
    let actual = floats(actual);
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 2e-5,
            "position {pos}, element {i}: expected {e}, got {a}"
        );
    }
}

fn assert_refuses(ctx: &CudaContext, stream: &DeviceStream, buf: &Buffers) {
    let mut call = buf.call();
    call.k = buf.keys.range(0, KV * 4).unwrap();
    let Err(EngError::BadRequest(message)) = ctx.relative_attention(stream, call) else {
        panic!("key/cache overlap must be refused");
    };
    assert!(message.contains("overlap"), "{message}");

    let mut call = buf.call();
    call.relative = buf.relative.range(0, buf.relative.bytes() - 4).unwrap();
    let Err(EngError::BadRequest(message)) = ctx.relative_attention(stream, call) else {
        panic!("short relative coefficients must be refused");
    };
    assert!(message.contains("needs"), "{message}");
}

#[test]
fn geometry_rejects_invalid_shapes() {
    assert!(SHAPE.region_bytes().is_some());
    for shape in [
        RelativeAttentionShape {
            kv_heads: 0,
            ..SHAPE
        },
        RelativeAttentionShape {
            query_heads: 23,
            ..SHAPE
        },
        RelativeAttentionShape {
            relative_dims: 33,
            ..SHAPE
        },
        RelativeAttentionShape {
            relative_extent: 0,
            ..SHAPE
        },
        RelativeAttentionShape {
            capacity: usize::MAX,
            ..SHAPE
        },
    ] {
        assert!(shape.region_bytes().is_none());
    }
}

#[test]
fn query_tile_validates_strided_bounds_and_positions() {
    let tile = RelativeAttentionTile {
        first: POS_MAX as usize - 1,
        count: 2,
        input_stride: (2 * KV + 1) * 4,
        query_stride: (2 * QUERY + SHAPE.query_heads * (SHAPE.relative_dims + 1)) * 4,
        side_stride: (2 * QUERY + SHAPE.query_heads * (SHAPE.relative_dims + 1)) * 4,
    };
    let row = SHAPE.region_bytes().unwrap();
    let extents = tile.region_bytes(SHAPE).unwrap();
    assert_eq!(extents[0], 2 * row[0]);
    assert_eq!(extents[1..3], row[1..3]);
    assert_eq!(extents[3], 8);
    assert!(tile.input_stride < row[4]); // host rows carry only K/V/position
    assert_eq!(extents[4], row[4] + tile.query_stride);
    assert_eq!(extents[5], row[5] + tile.input_stride);
    assert_eq!(extents[6], row[6] + tile.input_stride);
    assert_eq!(extents[7], row[7] + tile.query_stride);
    assert_eq!(extents[8], row[8]);
    assert_eq!(extents[9], row[9] + tile.side_stride);
    assert_eq!(extents[10], row[10] + tile.side_stride);
    assert_eq!(extents[11], 4 + tile.input_stride);
    for invalid in [
        RelativeAttentionTile { count: 1, ..tile },
        RelativeAttentionTile {
            count: QUERY_TILE_LIMIT + 1,
            ..tile
        },
        RelativeAttentionTile {
            first: POS_MAX as usize,
            ..tile
        },
        RelativeAttentionTile {
            first: usize::MAX,
            ..tile
        },
        RelativeAttentionTile {
            input_stride: 4,
            ..tile
        },
        RelativeAttentionTile {
            query_stride: row[4] - 4,
            ..tile
        },
        RelativeAttentionTile {
            side_stride: tile.side_stride + 1,
            ..tile
        },
        RelativeAttentionTile {
            input_stride: MAX_STRIDE + 4,
            ..tile
        },
    ] {
        assert!(invalid.region_bytes(SHAPE).is_none());
    }
}

#[test]
fn rolling_relative_attention_capture_matches_cpu() {
    if !device_present("rolling relative attention") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let steps = SHAPE.capacity * 2 + 3;
    let fixture = Fixture::new(steps);
    let eager = Buffers::new(&ctx, &fixture);
    let replay = Buffers::new(&ctx, &fixture);
    assert_refuses(&ctx, &stream, &eager);

    eager.set_position(&stream, &fixture, 0);
    ctx.relative_attention(&stream, eager.call()).unwrap();
    stream.synchronize().unwrap();
    let pins = replay.pins();
    let (graph, ()) = ctx
        .capture(
            &stream,
            CapturePlan {
                pins: &pins,
                holds: Vec::new(),
            },
            || ctx.relative_attention(&stream, replay.call()),
        )
        .unwrap();
    assert_eq!(graph.nodes(), 1);

    for pos in 0..steps {
        eager.set_position(&stream, &fixture, pos);
        replay.set_position(&stream, &fixture, pos);
        ctx.relative_attention(&stream, eager.call()).unwrap();
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let captured = read_bytes(&ctx, &replay.out, QUERY * 4);
        let direct = read_bytes(&ctx, &eager.out, QUERY * 4);
        assert_eq!(captured, direct, "position {pos}");
        compare(&captured, &fixture.reference(pos), pos);
    }

    assert_ring(&ctx, &replay.keys, &fixture.keys);
    assert_ring(&ctx, &replay.values, &fixture.values);
    assert_invalid_positions(&ctx, &stream, &replay, || graph.launch(&stream).unwrap());
}

fn assert_ring(ctx: &CudaContext, ring: &DeviceBuffer, rows: &[Vec<f32>]) {
    let all = read_bytes(ctx, ring, ring.bytes());
    for (pos, row) in rows.iter().enumerate().skip(rows.len() - SHAPE.capacity) {
        let start = pos % SHAPE.capacity * KV * 4;
        assert_eq!(&all[start..start + KV * 4], bytes(row), "ring row {pos}");
    }
}

fn assert_invalid_positions(
    ctx: &CudaContext,
    stream: &DeviceStream,
    buf: &Buffers,
    launch: impl Fn(),
) {
    let snapshots = [&buf.keys, &buf.values, &buf.out].map(|b| read_bytes(ctx, b, b.bytes()));
    for invalid in [-1, POS_MAX + 1] {
        buf.status
            .write_at(stream, 0, &1_i32.to_le_bytes())
            .unwrap();
        buf.pos.write_at(stream, 0, &invalid.to_le_bytes()).unwrap();
        launch();
        stream.synchronize().unwrap();
        let status = read_bytes(ctx, &buf.status, 4).try_into().unwrap();
        assert_eq!(i32::from_le_bytes(status), 1 | STATUS_INVALID_STEP_STATE);
        for (b, snapshot) in [&buf.keys, &buf.values, &buf.out]
            .into_iter()
            .zip(&snapshots)
        {
            assert_eq!(&read_bytes(ctx, b, b.bytes()), snapshot);
        }
    }
}

/// Compares a query tile against the FP64 reference. Rows `first .. first + count` use their own
/// queries, coefficients, sinks and gates. The older keys sit in the pre-tile ring (its other rows
/// hold NaN, so a wrong row shows). The tile's own keys are staged. The tensor-core kernel rounds
/// Q, K, V, the probabilities, the coefficients and the bias table to f16. An emulation of
/// that rounding on these values peaks at 1.1e-3. The commit then publishes the tile's keys
/// and values to the ring bit for bit.
#[test]
fn query_tile_matches_the_fp64_reference() {
    if !device_present("relative attention query tile") {
        return;
    }
    const TOLERANCE: f32 = 4e-3;
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    // A tile wrapping the ring with three query blocks, a first tile, and the smallest tile.
    for (first, count) in [(150, 130), (0, 70), (7, 2)] {
        let positions = first + count;
        let keys: Vec<Vec<f32>> = (0..positions).map(|p| pattern(KV, p * 2 + 6)).collect();
        let values: Vec<Vec<f32>> = (0..positions).map(|p| pattern(KV, p * 2 + 7)).collect();
        let rows = |width: usize, seed: usize, scale: f32| -> Vec<f32> {
            pattern(count * width, seed)
                .into_iter()
                .map(|x| x * scale)
                .collect()
        };
        let q = rows(QUERY, 1, 1.0);
        let relative = rows(SHAPE.query_heads * SHAPE.relative_dims, 2, 1.0);
        let sinks = rows(SHAPE.query_heads, 4, 8.0);
        let gates = rows(QUERY, 5, 4.0);
        let table = pattern(SHAPE.relative_dims * SHAPE.relative_extent, 3);
        let mut ring = [
            vec![f32::NAN; SHAPE.capacity * KV],
            vec![f32::NAN; SHAPE.capacity * KV],
        ];
        for p in first.saturating_sub(SHAPE.capacity)..first {
            let at = p % SHAPE.capacity * KV;
            ring[0][at..at + KV].copy_from_slice(&keys[p]);
            ring[1][at..at + KV].copy_from_slice(&values[p]);
        }
        let positions_bytes: Vec<u8> = (first..positions)
            .flat_map(|p| i32::try_from(p).unwrap().to_le_bytes())
            .collect();
        let q_buf = upload_f32(&ctx, &q);
        let k_buf = upload_f32(&ctx, &keys[first..].concat());
        let v_buf = upload_f32(&ctx, &values[first..].concat());
        let relative_buf = upload_f32(&ctx, &relative);
        let table_buf = upload_f32(&ctx, &table);
        let sinks_buf = upload_f32(&ctx, &sinks);
        let gates_buf = upload_f32(&ctx, &gates);
        let ring_buf = ring.each_ref().map(|plane| upload_f32(&ctx, plane));
        let pos_buf = ctx.upload(&positions_bytes).unwrap();
        let status = upload_filled(&ctx, 0, count * 4);
        let out = upload_filled(&ctx, 0xff, count * QUERY * 4);
        let call = RelativeAttentionCall {
            shape: SHAPE,
            kv_format: RelativeKvFormat::F32,
            hadamard_sign_seed: None,
            q: whole(&q_buf),
            k: whole(&k_buf),
            v: whole(&v_buf),
            relative: whole(&relative_buf),
            table: whole(&table_buf),
            sinks: whole(&sinks_buf),
            gates: whole(&gates_buf),
            k_cache: whole(&ring_buf[0]),
            v_cache: whole(&ring_buf[1]),
            out: whole(&out),
            pos: whole(&pos_buf),
            status: whole(&status),
        };
        let tile = RelativeAttentionTile {
            first,
            count,
            input_stride: 0,
            query_stride: 0,
            side_stride: 0,
        };
        ctx.relative_attention_tile(&stream, call, tile).unwrap();
        stream.synchronize().unwrap();
        assert!(
            read_bytes(&ctx, &status, count * 4).iter().all(|&b| b == 0),
            "first {first}: a row reported an invalid state"
        );
        let got = floats(&read_bytes(&ctx, &out, count * QUERY * 4));
        let mut worst = 0.0f32;
        for (r, actual) in got.as_chunks::<QUERY>().0.iter().enumerate() {
            let row = Row {
                q: &q[r * QUERY..][..QUERY],
                relative: &relative[r * SHAPE.query_heads * SHAPE.relative_dims..]
                    [..SHAPE.query_heads * SHAPE.relative_dims],
                sinks: &sinks[r * SHAPE.query_heads..][..SHAPE.query_heads],
                gates: &gates[r * QUERY..][..QUERY],
            };
            let expected = reference(row, &keys, &values, &table, first + r);
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                let error = (a - e).abs();
                assert!(
                    error <= TOLERANCE,
                    "first {first}, row {r}, element {i}: expected {e}, got {a}"
                );
                worst = worst.max(error);
            }
        }
        println!("query tile at {first} of {count} rows: worst error {worst:e}");
        for (plane, rows) in ring_buf.iter().zip([&keys, &values]) {
            let all = read_bytes(&ctx, plane, plane.bytes());
            let kept = positions.saturating_sub(SHAPE.capacity).max(first);
            for (p, row) in rows.iter().enumerate().skip(kept) {
                let at = p % SHAPE.capacity * KV * 4;
                assert_eq!(&all[at..at + KV * 4], bytes(row), "ring row {p}");
            }
        }
    }
}

#[test]
fn compact_kv_formats_match_shared_kv_format_and_round_trip() {
    for kv_heads in [1, 8, 16] {
        for fmt in [
            RelativeKvFormat::F32,
            RelativeKvFormat::F16,
            RelativeKvFormat::Int8,
        ] {
            assert!(fmt.plane_bytes_matches_shared(kv_heads), "{fmt:?}");
        }
    }
    let row = pattern(KV, 42);
    for (fmt, tol) in [
        (RelativeKvFormat::F16, 2e-3),
        (RelativeKvFormat::Int8, 2e-2),
    ] {
        let mut encoded = Vec::new();
        fmt.encode_row(&row, &mut encoded);
        assert_eq!(encoded.len(), fmt.row_bytes(SHAPE.kv_heads));
        let decoded = fmt.decode_row(&encoded);
        assert_eq!(decoded.len(), row.len());
        for (i, (&a, &b)) in decoded.iter().zip(&row).enumerate() {
            assert!((a - b).abs() <= tol, "{fmt:?} [{i}]: {a} vs {b}");
        }
    }
    let mut poisoned = row.clone();
    poisoned[37] = f32::NAN;
    let mut encoded = Vec::new();
    RelativeKvFormat::Int8.encode_row(&poisoned, &mut encoded);
    let decoded = RelativeKvFormat::Int8.decode_row(&encoded);
    assert!(decoded[32..64].iter().all(|v| v.is_nan()));
    assert!(decoded[..32].iter().all(|v| v.is_finite()));
}

#[test]
fn int8_split_plane_ring_upload_and_download_round_trips_across_wrap() {
    if !device_present("Int8 split-plane ring upload/download") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let capacity = 6usize;
    let kv_heads = 2usize;
    let kv_words = kv_heads * HEAD_DIM;
    let cache_bytes = capacity * RelativeKvFormat::Int8.row_bytes(kv_heads);
    let arena = upload_filled(&ctx, 0xaa, cache_bytes * 2);
    let rows: Vec<Vec<f32>> = (0..capacity).map(|i| pattern(kv_words, 900 + i)).collect();
    // Upload wrapped across ring boundary: slots [4, 5] then [0, 1, 2, 3].
    let splits = [(4usize, 2usize), (0usize, 4usize)];
    let mut scratch = Vec::new();
    RelativeKvFormat::Int8
        .upload_ring_plane(
            &stream,
            &arena,
            cache_bytes,
            capacity,
            kv_heads,
            splits,
            rows.iter().map(Vec::as_slice),
            false,
            &mut scratch,
        )
        .unwrap();
    let got = RelativeKvFormat::Int8
        .download_ring_plane(
            &stream,
            &arena,
            cache_bytes,
            capacity,
            kv_heads,
            splits,
            capacity,
        )
        .unwrap();
    assert_eq!(got.len(), capacity);
    for (idx, row) in rows.iter().enumerate() {
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        RelativeKvFormat::encode_int8_row_split(row, &mut codes, &mut scales);
        assert_eq!(
            got[idx],
            RelativeKvFormat::decode_int8_row_split(&codes, &scales),
            "wrapped split-plane row {idx}"
        );
    }
}

fn write_ring_slot(
    fmt: RelativeKvFormat,
    ring: &mut [u8],
    capacity: usize,
    kv_heads: usize,
    slot: usize,
    row: &[f32],
) {
    if fmt == RelativeKvFormat::Int8 {
        let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
        let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
        let mut codes = Vec::with_capacity(codes_row);
        let mut scales = Vec::with_capacity(scales_row);
        RelativeKvFormat::encode_int8_row_split(row, &mut codes, &mut scales);
        let c_at = slot * codes_row;
        let s_at = capacity * codes_row + slot * scales_row;
        ring[c_at..c_at + codes_row].copy_from_slice(&codes);
        ring[s_at..s_at + scales_row].copy_from_slice(&scales);
    } else {
        let row_bytes = fmt.row_bytes(kv_heads);
        let mut enc = Vec::with_capacity(row_bytes);
        fmt.encode_row(row, &mut enc);
        let at = slot * row_bytes;
        ring[at..at + row_bytes].copy_from_slice(&enc);
    }
}

fn assert_ring_slot_eq(
    fmt: RelativeKvFormat,
    ring: &[u8],
    capacity: usize,
    kv_heads: usize,
    slot: usize,
    row: &[f32],
    label: &str,
) {
    if fmt == RelativeKvFormat::Int8 {
        let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
        let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
        let mut codes = Vec::with_capacity(codes_row);
        let mut scales = Vec::with_capacity(scales_row);
        RelativeKvFormat::encode_int8_row_split(row, &mut codes, &mut scales);
        let c_at = slot * codes_row;
        let s_at = capacity * codes_row + slot * scales_row;
        assert_eq!(&ring[c_at..c_at + codes_row], codes, "{label} codes");
        assert_eq!(&ring[s_at..s_at + scales_row], scales, "{label} scales");
    } else {
        let row_bytes = fmt.row_bytes(kv_heads);
        let mut expected = Vec::with_capacity(row_bytes);
        fmt.encode_row(row, &mut expected);
        let at = slot * row_bytes;
        assert_eq!(&ring[at..at + row_bytes], expected, "{label}");
    }
}

#[test]
fn compact_kv_rings_match_fp64_reference_in_decode_and_tile() {
    if !device_present("compact relative attention rings") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let steps = SHAPE.capacity + 11;
    let fixture = Fixture::new(steps);
    let table_buf = upload_f32(&ctx, &fixture.table);
    let q_buf = upload_f32(&ctx, &fixture.q);
    let rel_buf = upload_f32(&ctx, &fixture.relative);
    let sink_buf = upload_f32(&ctx, &fixture.sinks);
    let gate_buf = upload_f32(&ctx, &fixture.gates);

    for (fmt, decode_tol, tile_tol) in [
        (RelativeKvFormat::F16, 3e-3f32, 4e-3f32),
        (RelativeKvFormat::Int8, 3e-2f32, 3e-2f32),
    ] {
        let row_bytes = fmt.row_bytes(SHAPE.kv_heads);
        let cache_bytes = SHAPE.capacity * row_bytes;
        let k_ring = upload_filled(&ctx, 0, cache_bytes);
        let v_ring = upload_filled(&ctx, 0, cache_bytes);
        let k_buf = ctx.allocate(KV * 4).unwrap();
        let v_buf = ctx.allocate(KV * 4).unwrap();
        let pos_buf = ctx.allocate(4).unwrap();
        let status = upload_filled(&ctx, 0, 4);
        let out = ctx.allocate(QUERY * 4).unwrap();
        for pos in 0..steps {
            k_buf
                .write_at(&stream, 0, &bytes(&fixture.keys[pos]))
                .unwrap();
            v_buf
                .write_at(&stream, 0, &bytes(&fixture.values[pos]))
                .unwrap();
            pos_buf
                .write_at(&stream, 0, &(pos as i32).to_le_bytes())
                .unwrap();
            ctx.relative_attention(
                &stream,
                RelativeAttentionCall {
                    shape: SHAPE,
                    kv_format: fmt,
                    hadamard_sign_seed: None,
                    q: whole(&q_buf),
                    k: whole(&k_buf),
                    v: whole(&v_buf),
                    relative: whole(&rel_buf),
                    table: whole(&table_buf),
                    sinks: whole(&sink_buf),
                    gates: whole(&gate_buf),
                    k_cache: whole(&k_ring),
                    v_cache: whole(&v_ring),
                    pos: whole(&pos_buf),
                    status: whole(&status),
                    out: whole(&out),
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            if pos == 0 || pos == SHAPE.capacity - 1 || pos + 1 == steps {
                let got = floats(&read_bytes(&ctx, &out, QUERY * 4));
                let want = fixture.reference(pos);
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= decode_tol,
                    "{fmt:?} decode pos {pos}: worst {worst:e} > {decode_tol:e}"
                );
            }
        }
        // Device-encoded ring cells match host split-plane/row encoding bit-for-bit.
        for (ring, rows) in [(&k_ring, &fixture.keys), (&v_ring, &fixture.values)] {
            let all = read_bytes(&ctx, ring, cache_bytes);
            for (pos, row) in rows.iter().enumerate().skip(steps - SHAPE.capacity) {
                assert_ring_slot_eq(
                    fmt,
                    &all,
                    SHAPE.capacity,
                    SHAPE.kv_heads,
                    pos % SHAPE.capacity,
                    row,
                    &format!("{fmt:?} row {pos}"),
                );
            }
        }
        // Tile path past a ring wrap reading pre-tile compact cells and committing compact cells.
        let (first, count) = (100usize, 70usize);
        let total = first + count;
        let keys: Vec<Vec<f32>> = (0..total).map(|p| pattern(KV, p * 2 + 6)).collect();
        let values: Vec<Vec<f32>> = (0..total).map(|p| pattern(KV, p * 2 + 7)).collect();
        let mut init = [vec![0u8; cache_bytes], vec![0u8; cache_bytes]];
        for p in first.saturating_sub(SHAPE.capacity)..first {
            let slot = p % SHAPE.capacity;
            write_ring_slot(
                fmt,
                &mut init[0],
                SHAPE.capacity,
                SHAPE.kv_heads,
                slot,
                &keys[p],
            );
            write_ring_slot(
                fmt,
                &mut init[1],
                SHAPE.capacity,
                SHAPE.kv_heads,
                slot,
                &values[p],
            );
        }
        let tile_rings = init.each_ref().map(|b| ctx.upload(b).unwrap());
        let rows_f = |width: usize, seed: usize, scale: f32| -> Vec<f32> {
            pattern(count * width, seed)
                .into_iter()
                .map(|x| x * scale)
                .collect()
        };
        let q = rows_f(QUERY, 1, 1.0);
        let rel = rows_f(SHAPE.query_heads * SHAPE.relative_dims, 2, 1.0);
        let sinks = rows_f(SHAPE.query_heads, 4, 8.0);
        let gates = rows_f(QUERY, 5, 4.0);
        let pos_bytes: Vec<u8> = (first..total)
            .flat_map(|p| (p as i32).to_le_bytes())
            .collect();
        let q_t = upload_f32(&ctx, &q);
        let k_t = upload_f32(&ctx, &keys[first..].concat());
        let v_t = upload_f32(&ctx, &values[first..].concat());
        let rel_t = upload_f32(&ctx, &rel);
        let sink_t = upload_f32(&ctx, &sinks);
        let gate_t = upload_f32(&ctx, &gates);
        let pos_t = ctx.upload(&pos_bytes).unwrap();
        let status_t = upload_filled(&ctx, 0, count * 4);
        let out_t = upload_filled(&ctx, 0xff, count * QUERY * 4);
        ctx.relative_attention_tile(
            &stream,
            RelativeAttentionCall {
                shape: SHAPE,
                kv_format: fmt,
                hadamard_sign_seed: None,
                q: whole(&q_t),
                k: whole(&k_t),
                v: whole(&v_t),
                relative: whole(&rel_t),
                table: whole(&table_buf),
                sinks: whole(&sink_t),
                gates: whole(&gate_t),
                k_cache: whole(&tile_rings[0]),
                v_cache: whole(&tile_rings[1]),
                out: whole(&out_t),
                pos: whole(&pos_t),
                status: whole(&status_t),
            },
            RelativeAttentionTile {
                first,
                count,
                input_stride: 0,
                query_stride: 0,
                side_stride: 0,
            },
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert!(
            read_bytes(&ctx, &status_t, count * 4)
                .iter()
                .all(|&b| b == 0)
        );
        let got = floats(&read_bytes(&ctx, &out_t, count * QUERY * 4));
        let mut worst = 0.0f32;
        for (r, actual) in got.as_chunks::<QUERY>().0.iter().enumerate() {
            let row = Row {
                q: &q[r * QUERY..][..QUERY],
                relative: &rel[r * SHAPE.query_heads * SHAPE.relative_dims..]
                    [..SHAPE.query_heads * SHAPE.relative_dims],
                sinks: &sinks[r * SHAPE.query_heads..][..SHAPE.query_heads],
                gates: &gates[r * QUERY..][..QUERY],
            };
            let want = reference(row, &keys, &values, &fixture.table, first + r);
            for (a, e) in actual.iter().zip(&want) {
                worst = worst.max((a - e).abs());
            }
        }
        assert!(
            worst <= tile_tol,
            "{fmt:?} tile worst {worst:e} > {tile_tol:e}"
        );
        for (plane, rows) in tile_rings.iter().zip([&keys, &values]) {
            let all = read_bytes(&ctx, plane, cache_bytes);
            for (p, row) in rows.iter().enumerate().skip(first) {
                assert_ring_slot_eq(
                    fmt,
                    &all,
                    SHAPE.capacity,
                    SHAPE.kv_heads,
                    p % SHAPE.capacity,
                    row,
                    &format!("{fmt:?} tile row {p}"),
                );
            }
        }
    }
}

#[test]
fn split_k_matches_single_block_across_formats_and_ring_wrap() {
    if !device_present("split-k relative attention") {
        return;
    }
    let shape = RelativeAttentionShape {
        query_heads: 16,
        kv_heads: 2,
        relative_dims: 16,
        relative_extent: 1024,
        capacity: 1536,
    };
    assert_eq!(decode_splits(shape), 32);
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            capacity: 65_536,
            ..shape
        }),
        64
    );
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            capacity: 262_144,
            ..shape
        }),
        128
    );
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            query_heads: 24,
            kv_heads: 8,
            capacity: 1024,
            ..shape
        }),
        16
    );
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            query_heads: 24,
            kv_heads: 8,
            capacity: 262_144,
            ..shape
        }),
        128
    );
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            query_heads: 24,
            kv_heads: 8,
            capacity: 524_288,
            ..shape
        }),
        128
    );
    assert_eq!(
        decode_splits(RelativeAttentionShape {
            capacity: SPLIT_MIN_COUNT,
            ..shape
        }),
        1
    );
    let q_words = shape.query_heads * HEAD_DIM;
    let kv_words = shape.kv_heads * HEAD_DIM;
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let q_buf = upload_f32(&ctx, &pattern(q_words, 11));
    let k_cur = upload_f32(&ctx, &pattern(kv_words, 12));
    let v_cur = upload_f32(&ctx, &pattern(kv_words, 13));
    let rel_buf = upload_f32(&ctx, &pattern(shape.query_heads * shape.relative_dims, 14));
    let table_buf = upload_f32(
        &ctx,
        &pattern(shape.relative_dims * shape.relative_extent, 15),
    );
    let sinks_buf = upload_f32(
        &ctx,
        &pattern(shape.query_heads, 16)
            .into_iter()
            .map(|x| x * 6.0)
            .collect::<Vec<_>>(),
    );
    let gates_buf = upload_f32(
        &ctx,
        &pattern(q_words, 17)
            .into_iter()
            .map(|x| x * 3.0)
            .collect::<Vec<_>>(),
    );
    let total_rows = 1700usize;
    let ring_keys: Vec<Vec<f32>> = (0..total_rows)
        .map(|p| pattern(kv_words, 100 + p * 2))
        .collect();
    let ring_vals: Vec<Vec<f32>> = (0..total_rows)
        .map(|p| pattern(kv_words, 101 + p * 2))
        .collect();
    fn whole(b: &DeviceBuffer) -> DeviceRange<'_> {
        b.range(0, b.bytes()).unwrap()
    }
    fn make_call<'a>(
        shape: RelativeAttentionShape,
        kv_format: RelativeKvFormat,
        common: [&'a DeviceBuffer; 8],
        dst: [&'a DeviceBuffer; 4],
    ) -> RelativeAttentionCall<'a> {
        let [q, k, v, rel, table, sinks, gates, pos] = common;
        let [k_c, v_c, out, st] = dst;
        RelativeAttentionCall {
            shape,
            kv_format,
            hadamard_sign_seed: None,
            q: whole(q),
            k: whole(k),
            v: whole(v),
            relative: whole(rel),
            table: whole(table),
            sinks: whole(sinks),
            gates: whole(gates),
            k_cache: whole(k_c),
            v_cache: whole(v_c),
            out: whole(out),
            pos: whole(pos),
            status: whole(st),
        }
    }

    for (fmt, split_tol) in [
        (RelativeKvFormat::F32, 1e-5f32),
        (RelativeKvFormat::F16, 1e-5f32),
        (RelativeKvFormat::Int8, 4e-3f32),
    ] {
        let row_bytes = fmt.row_bytes(shape.kv_heads);
        let cache_bytes = shape.capacity * row_bytes;
        let mut init_k = vec![0u8; cache_bytes];
        let mut init_v = vec![0u8; cache_bytes];
        for p in 0..total_rows {
            let slot = p % shape.capacity;
            write_ring_slot(
                fmt,
                &mut init_k,
                shape.capacity,
                shape.kv_heads,
                slot,
                &ring_keys[p],
            );
            write_ring_slot(
                fmt,
                &mut init_v,
                shape.capacity,
                shape.kv_heads,
                slot,
                &ring_vals[p],
            );
        }
        let k_ref = ctx.upload(&init_k).unwrap();
        let v_ref = ctx.upload(&init_v).unwrap();
        let k_sp = ctx.upload(&init_k).unwrap();
        let v_sp = ctx.upload(&init_v).unwrap();
        let out_ref = upload_filled(&ctx, 0xff, q_words * 4);
        let out_sp = upload_filled(&ctx, 0xee, q_words * 4);
        let status_ref = upload_filled(&ctx, 0, 4);
        let status_sp = upload_filled(&ctx, 0, 4);
        let pos_buf = upload_filled(&ctx, 0, 4);
        let splits = decode_splits(shape);
        let scratch = upload_filled(
            &ctx,
            0x7f,
            split_scratch_bytes(shape.query_heads, splits).unwrap(),
        );
        let common = [
            &q_buf, &k_cur, &v_cur, &rel_buf, &table_buf, &sinks_buf, &gates_buf, &pos_buf,
        ];
        // Split-K runs across all positions (count == 1, short, local-window, long, and wrapped)
        // matching single-block within format tolerance while keeping KV cell writes bit-identical.
        for pos in [0usize, 15, 127, 1023, 1024, 1699] {
            pos_buf
                .write_at(&stream, 0, &(pos as i32).to_le_bytes())
                .unwrap();
            status_ref.write_at(&stream, 0, &[0; 4]).unwrap();
            status_sp.write_at(&stream, 0, &[0; 4]).unwrap();
            ctx.relative_attention(
                &stream,
                make_call(shape, fmt, common, [&k_ref, &v_ref, &out_ref, &status_ref]),
            )
            .unwrap();
            ctx.relative_attention_split(
                &stream,
                make_call(shape, fmt, common, [&k_sp, &v_sp, &out_sp, &status_sp]),
                whole(&scratch),
                splits,
            )
            .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(read_bytes(&ctx, &status_ref, 4), [0; 4]);
            assert_eq!(read_bytes(&ctx, &status_sp, 4), [0; 4]);
            let want_bytes = read_bytes(&ctx, &out_ref, q_words * 4);
            let got_bytes = read_bytes(&ctx, &out_sp, q_words * 4);
            let want = floats(&want_bytes);
            let got = floats(&got_bytes);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= split_tol,
                "{fmt:?} split-k pos {pos}: worst {worst:e} > {split_tol:e}"
            );
            let slot = pos % shape.capacity;
            if fmt == RelativeKvFormat::Int8 {
                let codes_row = shape.kv_heads * INT8_HEAD_CODES_BYTES;
                let scales_row = shape.kv_heads * INT8_HEAD_SCALES_BYTES;
                let c_at = slot * codes_row;
                let s_at = shape.capacity * codes_row + slot * scales_row;
                for (r_buf, s_buf, name) in [(&k_ref, &k_sp, "K"), (&v_ref, &v_sp, "V")] {
                    let (mut rc, mut sc) = (vec![0u8; codes_row], vec![0u8; codes_row]);
                    let (mut rs, mut ss) = (vec![0u8; scales_row], vec![0u8; scales_row]);
                    r_buf.read_at(&stream, c_at, &mut rc).unwrap();
                    s_buf.read_at(&stream, c_at, &mut sc).unwrap();
                    r_buf.read_at(&stream, s_at, &mut rs).unwrap();
                    s_buf.read_at(&stream, s_at, &mut ss).unwrap();
                    assert_eq!(sc, rc, "{fmt:?} pos {pos} {name} codes");
                    assert_eq!(ss, rs, "{fmt:?} pos {pos} {name} scales");
                }
            } else {
                let slot_at = slot * row_bytes;
                let mut ref_cell = vec![0u8; row_bytes];
                let mut sp_cell = vec![0u8; row_bytes];
                k_ref.read_at(&stream, slot_at, &mut ref_cell).unwrap();
                k_sp.read_at(&stream, slot_at, &mut sp_cell).unwrap();
                assert_eq!(sp_cell, ref_cell, "{fmt:?} pos {pos} K cell");
                v_ref.read_at(&stream, slot_at, &mut ref_cell).unwrap();
                v_sp.read_at(&stream, slot_at, &mut sp_cell).unwrap();
                assert_eq!(sp_cell, ref_cell, "{fmt:?} pos {pos} V cell");
            }
        }
        // Invalid split count is refused before launch.
        assert!(
            ctx.relative_attention_split(
                &stream,
                make_call(shape, fmt, common, [&k_sp, &v_sp, &out_sp, &status_sp]),
                whole(&scratch),
                1,
            )
            .is_err()
        );
        // Trailing inactive splits (pos = 1024 -> active = 114 < 128) and full active = 128
        // (pos = 1699, capacity = 1536 -> count = 1536, active = 128 == MAX_SPLITS).
        let scratch_max = upload_filled(
            &ctx,
            0x7f,
            split_scratch_bytes(shape.query_heads, MAX_SPLITS).unwrap(),
        );
        for pos in [1024usize, 1699] {
            pos_buf
                .write_at(&stream, 0, &(pos as i32).to_le_bytes())
                .unwrap();
            status_ref.write_at(&stream, 0, &[0; 4]).unwrap();
            status_sp.write_at(&stream, 0, &[0; 4]).unwrap();
            ctx.relative_attention(
                &stream,
                make_call(shape, fmt, common, [&k_ref, &v_ref, &out_ref, &status_ref]),
            )
            .unwrap();
            ctx.relative_attention_split(
                &stream,
                make_call(shape, fmt, common, [&k_sp, &v_sp, &out_sp, &status_sp]),
                whole(&scratch_max),
                MAX_SPLITS,
            )
            .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(read_bytes(&ctx, &status_sp, 4), [0; 4]);
            let want_max = floats(&read_bytes(&ctx, &out_ref, q_words * 4));
            let got_max = floats(&read_bytes(&ctx, &out_sp, q_words * 4));
            let worst_max = got_max
                .iter()
                .zip(&want_max)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst_max <= split_tol,
                "{fmt:?} splits={MAX_SPLITS} pos {pos}: worst {worst_max:e} > {split_tol:e}"
            );
        }
        // Graph replay across short/long positions and bad-position guard.
        let pins = [
            &q_buf, &k_cur, &v_cur, &rel_buf, &table_buf, &sinks_buf, &gates_buf, &k_sp, &v_sp,
            &out_sp, &pos_buf, &status_sp, &scratch,
        ];
        let (graph, ()) = ctx
            .capture(
                &stream,
                CapturePlan {
                    pins: &pins,
                    holds: Vec::new(),
                },
                || {
                    ctx.relative_attention_split(
                        &stream,
                        RelativeAttentionCall {
                            shape,
                            kv_format: fmt,
                            hadamard_sign_seed: None,
                            q: whole(&q_buf),
                            k: whole(&k_cur),
                            v: whole(&v_cur),
                            relative: whole(&rel_buf),
                            table: whole(&table_buf),
                            sinks: whole(&sinks_buf),
                            gates: whole(&gates_buf),
                            k_cache: whole(&k_sp),
                            v_cache: whole(&v_sp),
                            out: whole(&out_sp),
                            pos: whole(&pos_buf),
                            status: whole(&status_sp),
                        },
                        whole(&scratch),
                        splits,
                    )
                },
            )
            .unwrap();
        for pos in [500i32, 1400, -1] {
            pos_buf.write_at(&stream, 0, &pos.to_le_bytes()).unwrap();
            status_ref.write_at(&stream, 0, &[0; 4]).unwrap();
            status_sp.write_at(&stream, 0, &[0; 4]).unwrap();
            if pos >= 0 {
                ctx.relative_attention(
                    &stream,
                    make_call(shape, fmt, common, [&k_ref, &v_ref, &out_ref, &status_ref]),
                )
                .unwrap();
            }
            graph.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let st = i32::from_le_bytes(read_bytes(&ctx, &status_sp, 4).try_into().unwrap());
            if pos < 0 {
                assert_ne!(st & STATUS_INVALID_STEP_STATE, 0, "{fmt:?} bad pos");
            } else {
                assert_eq!(st, 0, "{fmt:?} graph replay pos {pos}");
                let want_bytes = read_bytes(&ctx, &out_ref, q_words * 4);
                let got_bytes = read_bytes(&ctx, &out_sp, q_words * 4);
                let worst = floats(&got_bytes)
                    .iter()
                    .zip(floats(&want_bytes))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= split_tol,
                    "{fmt:?} replay pos {pos}: worst {worst:e} > {split_tol:e}"
                );
            }
        }
    }

    // Exercise Inkling 24/8 GQA (H=3) local-window split-K (capacity=1024, splits=16, Int8),
    // including a -INFINITY bias row (must not poison via (-INF) - (-INF) = NaN) and NaN guard.
    let local_shape = RelativeAttentionShape {
        query_heads: 24,
        kv_heads: 8,
        relative_dims: 16,
        relative_extent: 1024,
        capacity: 1024,
    };
    let local_splits = decode_splits(local_shape);
    assert_eq!(local_splits, 16);
    let lq_words = local_shape.query_heads * HEAD_DIM;
    let lkv_words = local_shape.kv_heads * HEAD_DIM;
    let lq = upload_f32(&ctx, &pattern(lq_words, 701));
    let lk_cur = upload_f32(&ctx, &pattern(lkv_words, 702));
    let lv_cur = upload_f32(&ctx, &pattern(lkv_words, 703));
    let lrel = upload_f32(
        &ctx,
        &vec![1.0f32; local_shape.query_heads * local_shape.relative_dims],
    );
    let mut ltable_vals = pattern(local_shape.relative_dims * local_shape.relative_extent, 704);
    // Drive distance 0 score to -INFINITY so warp 0's very first iteration sees -INFINITY.
    ltable_vals[0] = f32::NEG_INFINITY;
    let ltable = upload_f32(&ctx, &ltable_vals);
    let lsinks = upload_f32(&ctx, &pattern(local_shape.query_heads, 705));
    let lgates = upload_f32(&ctx, &pattern(lq_words, 706));
    let lrow_bytes = RelativeKvFormat::Int8.row_bytes(local_shape.kv_heads);
    let mut lkr = vec![0u8; local_shape.capacity * lrow_bytes];
    let mut lvr = vec![0u8; local_shape.capacity * lrow_bytes];
    for slot in 0..local_shape.capacity {
        write_ring_slot(
            RelativeKvFormat::Int8,
            &mut lkr,
            local_shape.capacity,
            local_shape.kv_heads,
            slot,
            &pattern(lkv_words, 800 + slot * 2),
        );
        write_ring_slot(
            RelativeKvFormat::Int8,
            &mut lvr,
            local_shape.capacity,
            local_shape.kv_heads,
            slot,
            &pattern(lkv_words, 801 + slot * 2),
        );
    }
    let lk_ref = ctx.upload(&lkr).unwrap();
    let lv_ref = ctx.upload(&lvr).unwrap();
    let lk_sp = ctx.upload(&lkr).unwrap();
    let lv_sp = ctx.upload(&lvr).unwrap();
    let lout_ref = upload_filled(&ctx, 0xff, lq_words * 4);
    let lout_sp = upload_filled(&ctx, 0xee, lq_words * 4);
    let lst_ref = upload_filled(&ctx, 0, 4);
    let lst_sp = upload_filled(&ctx, 0, 4);
    let lpos = upload_filled(&ctx, 0, 4);
    let lscratch = upload_filled(
        &ctx,
        0x7f,
        split_scratch_bytes(local_shape.query_heads, local_splits).unwrap(),
    );
    let lcommon = [
        &lq, &lk_cur, &lv_cur, &lrel, &ltable, &lsinks, &lgates, &lpos,
    ];
    for pos in [0usize, 1023, 1500] {
        lpos.write_at(&stream, 0, &(pos as i32).to_le_bytes())
            .unwrap();
        lst_ref.write_at(&stream, 0, &[0; 4]).unwrap();
        lst_sp.write_at(&stream, 0, &[0; 4]).unwrap();
        ctx.relative_attention(
            &stream,
            make_call(
                local_shape,
                RelativeKvFormat::Int8,
                lcommon,
                [&lk_ref, &lv_ref, &lout_ref, &lst_ref],
            ),
        )
        .unwrap();
        ctx.relative_attention_split(
            &stream,
            make_call(
                local_shape,
                RelativeKvFormat::Int8,
                lcommon,
                [&lk_sp, &lv_sp, &lout_sp, &lst_sp],
            ),
            whole(&lscratch),
            local_splits,
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(read_bytes(&ctx, &lst_ref, 4), [0; 4]);
        assert_eq!(read_bytes(&ctx, &lst_sp, 4), [0; 4]);
        let want = floats(&read_bytes(&ctx, &lout_ref, lq_words * 4));
        let got = floats(&read_bytes(&ctx, &lout_sp, lq_words * 4));
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= 4e-3,
            "H=3 local-window split-k pos {pos}: worst {worst:e} > 4e-3"
        );
    }
    // Verify NaN in Q propagates through Int8 MMA split-K and flags INVALID_STEP_STATE.
    let mut nan_q = pattern(lq_words, 701);
    nan_q[0] = f32::NAN;
    let lq_nan = upload_f32(&ctx, &nan_q);
    for pos in [0usize, 1500] {
        lpos.write_at(&stream, 0, &(pos as i32).to_le_bytes())
            .unwrap();
        lst_sp.write_at(&stream, 0, &[0; 4]).unwrap();
        let lcommon_nan = [
            &lq_nan, &lk_cur, &lv_cur, &lrel, &ltable, &lsinks, &lgates, &lpos,
        ];
        ctx.relative_attention_split(
            &stream,
            make_call(
                local_shape,
                RelativeKvFormat::Int8,
                lcommon_nan,
                [&lk_sp, &lv_sp, &lout_sp, &lst_sp],
            ),
            whole(&lscratch),
            local_splits,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let st = i32::from_le_bytes(read_bytes(&ctx, &lst_sp, 4).try_into().unwrap());
        assert_ne!(
            st & STATUS_INVALID_STEP_STATE,
            0,
            "Int8 MMA split-k NaN Q at pos {pos} must flag INVALID_STEP_STATE"
        );
    }
}

#[test]
fn snapshot_tile_fast_path_matches_reference_across_gqa_and_formats() {
    if !device_present("snapshot tile fast path") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (first, count) = (360usize, 70usize);
    let total = first + count;
    for (query_heads, kv_heads, relative_dims) in [
        (6usize, 2usize, 16usize),
        (6, 2, 24),
        (6, 2, 32),
        (4, 2, 16),
        (2, 2, 16),
    ] {
        let shape = RelativeAttentionShape {
            query_heads,
            kv_heads,
            relative_dims,
            relative_extent: 70,
            capacity: 300,
        };
        let q_w = query_heads * HEAD_DIM;
        let kv_w = kv_heads * HEAD_DIM;
        let group = query_heads / kv_heads;
        let table = pattern(shape.relative_dims * shape.relative_extent, 31 + group);
        let keys: Vec<Vec<f32>> = (0..total).map(|p| pattern(kv_w, p * 2 + 100)).collect();
        let values: Vec<Vec<f32>> = (0..total).map(|p| pattern(kv_w, p * 2 + 101)).collect();
        let q = pattern(count * q_w, 11 + group);
        let rel = pattern(count * query_heads * shape.relative_dims, 12 + group);
        let sinks: Vec<f32> = pattern(count * query_heads, 13 + group)
            .into_iter()
            .map(|x| x * 4.0)
            .collect();
        let gates: Vec<f32> = pattern(count * q_w, 14 + group)
            .into_iter()
            .map(|x| x * 3.0)
            .collect();
        let pos_bytes: Vec<u8> = (first..total)
            .flat_map(|p| (p as i32).to_le_bytes())
            .collect();
        let table_b = upload_f32(&ctx, &table);
        let q_b = upload_f32(&ctx, &q);
        let k_b = upload_f32(&ctx, &keys[first..].concat());
        let v_b = upload_f32(&ctx, &values[first..].concat());
        let rel_b = upload_f32(&ctx, &rel);
        let sink_b = upload_f32(&ctx, &sinks);
        let gate_b = upload_f32(&ctx, &gates);
        let pos_b = ctx.upload(&pos_bytes).unwrap();

        // Compute FP64 reference once per (query_heads, kv_heads) for checked rows.
        let check_rows = [0usize, 15, 31, 63, 64, count - 1];
        let refs: Vec<Vec<f32>> = check_rows
            .iter()
            .map(|&r| {
                let pos = first + r;
                let visible = pos.saturating_sub(shape.capacity - 1)..=pos;
                let mut out = vec![0.0f32; q_w];
                for head in 0..query_heads {
                    let q0 = r * q_w + head * HEAD_DIM;
                    let r0 = (r * query_heads + head) * shape.relative_dims;
                    let kv0 = (head / group) * HEAD_DIM;
                    let scores: Vec<f64> = (0..=(pos.min(shape.capacity - 1)))
                        .map(|dist| {
                            let qk: f64 = (0..HEAD_DIM)
                                .map(|d| {
                                    f64::from(q[q0 + d]) * f64::from(keys[pos - dist][kv0 + d])
                                })
                                .sum();
                            let mut bias = 0.0;
                            if dist < shape.relative_extent {
                                for c in 0..shape.relative_dims {
                                    bias += f64::from(rel[r0 + c])
                                        * f64::from(table[c * shape.relative_extent + dist]);
                                }
                            }
                            qk / (HEAD_DIM as f64).sqrt() + bias
                        })
                        .collect();
                    let sink = f64::from(sinks[r * query_heads + head]);
                    let peak = scores.iter().copied().fold(sink, f64::max);
                    let masses: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
                    let denom = (sink - peak).exp() + masses.iter().sum::<f64>();
                    for d in 0..HEAD_DIM {
                        let val: f64 = visible
                            .clone()
                            .rev()
                            .zip(&masses)
                            .map(|(tok, m)| m * f64::from(values[tok][kv0 + d]))
                            .sum();
                        let gate = 1.0 / (1.0 + (-f64::from(gates[q0 + d])).exp());
                        out[head * HEAD_DIM + d] = (val / denom * gate) as f32;
                    }
                }
                out
            })
            .collect();

        for (fmt, tol) in [
            (RelativeKvFormat::F32, 3e-3f32),
            (RelativeKvFormat::F16, 4e-3f32),
            (RelativeKvFormat::Int8, 3e-2f32),
        ] {
            let row_bytes = fmt.row_bytes(kv_heads);
            let cache_bytes = shape.capacity * row_bytes;
            let mut init = [vec![0u8; cache_bytes], vec![0u8; cache_bytes]];
            for p in first.saturating_sub(shape.capacity)..first {
                let slot = p % shape.capacity;
                write_ring_slot(fmt, &mut init[0], shape.capacity, kv_heads, slot, &keys[p]);
                write_ring_slot(
                    fmt,
                    &mut init[1],
                    shape.capacity,
                    kv_heads,
                    slot,
                    &values[p],
                );
            }
            let rings = init.each_ref().map(|b| ctx.upload(b).unwrap());
            let status_b = upload_filled(&ctx, 0, count * 4);
            let out_b = upload_filled(&ctx, 0xff, count * q_w * 4);
            ctx.relative_attention_tile(
                &stream,
                RelativeAttentionCall {
                    shape,
                    kv_format: fmt,
                    hadamard_sign_seed: None,
                    q: whole(&q_b),
                    k: whole(&k_b),
                    v: whole(&v_b),
                    relative: whole(&rel_b),
                    table: whole(&table_b),
                    sinks: whole(&sink_b),
                    gates: whole(&gate_b),
                    k_cache: whole(&rings[0]),
                    v_cache: whole(&rings[1]),
                    out: whole(&out_b),
                    pos: whole(&pos_b),
                    status: whole(&status_b),
                },
                RelativeAttentionTile {
                    first,
                    count,
                    input_stride: 0,
                    query_stride: 0,
                    side_stride: 0,
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            assert!(
                read_bytes(&ctx, &status_b, count * 4)
                    .iter()
                    .all(|&b| b == 0),
                "group {group} {fmt:?}: invalid status"
            );
            let got = floats(&read_bytes(&ctx, &out_b, count * q_w * 4));
            for (&r, want) in check_rows.iter().zip(&refs) {
                let worst = got[r * q_w..][..q_w]
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= tol,
                    "group {group} rel_dims {relative_dims} {fmt:?} row {r}: worst {worst:e} > {tol:e}"
                );
            }
        }
        // Also cover single-step fast path (n_fast = 1) for F16 & Int8 cp.async wait_all and NaN status.
        if query_heads == 6 && relative_dims == 16 {
            for fmt in [RelativeKvFormat::F16, RelativeKvFormat::Int8] {
                let (first1, count1) = (102usize, 8usize);
                let row_bytes = fmt.row_bytes(kv_heads);
                let cache_bytes = shape.capacity * row_bytes;
                let mut init = [vec![0u8; cache_bytes], vec![0u8; cache_bytes]];
                for p in 0..first1 {
                    let slot = p % shape.capacity;
                    write_ring_slot(fmt, &mut init[0], shape.capacity, kv_heads, slot, &keys[p]);
                    write_ring_slot(
                        fmt,
                        &mut init[1],
                        shape.capacity,
                        kv_heads,
                        slot,
                        &values[p],
                    );
                }
                let rings = init.each_ref().map(|b| ctx.upload(b).unwrap());
                let mut q1 = q[..count1 * q_w].to_vec();
                for v in &mut q1[..q_w] {
                    *v = f32::NAN;
                }
                let q1_b = upload_f32(&ctx, &q1);
                let k1_b = upload_f32(&ctx, &keys[first1..first1 + count1].concat());
                let v1_b = upload_f32(&ctx, &values[first1..first1 + count1].concat());
                let pos1_b = ctx
                    .upload(
                        &(first1..first1 + count1)
                            .flat_map(|p| (p as i32).to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                let status1_b = upload_filled(&ctx, 0, count1 * 4);
                let out1_b = upload_filled(&ctx, 0, count1 * q_w * 4);
                ctx.relative_attention_tile(
                    &stream,
                    RelativeAttentionCall {
                        shape,
                        kv_format: fmt,
                        hadamard_sign_seed: None,
                        q: whole(&q1_b),
                        k: whole(&k1_b),
                        v: whole(&v1_b),
                        relative: rel_b
                            .range(0, count1 * query_heads * shape.relative_dims * 4)
                            .unwrap(),
                        table: whole(&table_b),
                        sinks: sink_b.range(0, count1 * query_heads * 4).unwrap(),
                        gates: gate_b.range(0, count1 * q_w * 4).unwrap(),
                        k_cache: whole(&rings[0]),
                        v_cache: whole(&rings[1]),
                        out: whole(&out1_b),
                        pos: whole(&pos1_b),
                        status: whole(&status1_b),
                    },
                    RelativeAttentionTile {
                        first: first1,
                        count: count1,
                        input_stride: 0,
                        query_stride: 0,
                        side_stride: 0,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let st_bytes = read_bytes(&ctx, &status1_b, count1 * 4);
                let st0 = i32::from_le_bytes(st_bytes[..4].try_into().unwrap());
                assert_ne!(
                    st0 & STATUS_INVALID_STEP_STATE,
                    0,
                    "{fmt:?}: all-NaN row 0 must flag INVALID_STEP_STATE"
                );
                assert!(
                    st_bytes[4..].iter().all(|&b| b == 0),
                    "{fmt:?}: finite rows 1..{count1} must succeed on n_fast=1"
                );
            }
        }
    }
}

fn reference_shape(
    shape: RelativeAttentionShape,
    (q, rel, sinks, gates): (&[f32], &[f32], &[f32], &[f32]),
    (keys, values): (&[Vec<f32>], &[Vec<f32>]),
    table: &[f32],
    pos: usize,
) -> Vec<f32> {
    let q_w = shape.query_heads * HEAD_DIM;
    let group = shape.query_heads / shape.kv_heads;
    let visible_start = pos.saturating_sub(shape.capacity - 1);
    let scale = 1.0f64 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0.0f32; q_w];
    for (head, &sink_val) in sinks.iter().enumerate().take(shape.query_heads) {
        let kv_head = head / group;
        let q_off = head * HEAD_DIM;
        let r_off = head * shape.relative_dims;
        let kv_off = kv_head * HEAD_DIM;
        let mut scores = Vec::with_capacity(pos - visible_start + 1);
        for dist in 0..=(pos - visible_start) {
            let dot: f64 = (0..HEAD_DIM)
                .map(|d| f64::from(q[q_off + d]) * f64::from(keys[pos - dist][kv_off + d]))
                .sum();
            let bias = if dist < shape.relative_extent {
                (0..shape.relative_dims)
                    .map(|l| {
                        f64::from(rel[r_off + l])
                            * f64::from(table[l * shape.relative_extent + dist])
                    })
                    .sum::<f64>()
            } else {
                0.0
            };
            scores.push(scale * dot + bias);
        }
        let sink = f64::from(sink_val);
        let peak = scores.iter().copied().fold(sink, f64::max);
        let masses: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
        let denom = (sink - peak).exp() + masses.iter().sum::<f64>();
        for d in 0..HEAD_DIM {
            let acc: f64 = (visible_start..=pos)
                .rev()
                .zip(&masses)
                .map(|(p, &w)| w * f64::from(values[p][kv_off + d]))
                .sum();
            let gate = 1.0 / (1.0 + (-f64::from(gates[q_off + d])).exp());
            out[q_off + d] = (acc / denom * gate) as f32;
        }
    }
    out
}

#[test]
fn hadamard_inkling_switch_and_admission_fail_closed() {
    use crate::family::kv_format::KvTransformMeta;

    assert_eq!(
        KvTransformMeta::parse_for_geometry(KV_HADAMARD_VAR, None, HEAD_DIM as u64, false).unwrap(),
        KvTransformMeta::NONE
    );
    assert_eq!(
        KvTransformMeta::parse_for_geometry(KV_HADAMARD_VAR, Some("0"), HEAD_DIM as u64, false)
            .unwrap(),
        KvTransformMeta::NONE
    );
    assert_eq!(
        KvTransformMeta::parse_for_geometry(KV_HADAMARD_VAR, Some("none"), HEAD_DIM as u64, false)
            .unwrap(),
        KvTransformMeta::NONE
    );
    assert_eq!(
        KvTransformMeta::parse_for_geometry(KV_HADAMARD_VAR, Some("1"), HEAD_DIM as u64, false)
            .unwrap(),
        KvTransformMeta::FWHT_Q8_D128
    );
    assert_eq!(
        KvTransformMeta::parse_for_geometry(
            KV_HADAMARD_VAR,
            Some("q8_dh128"),
            HEAD_DIM as u64,
            false
        )
        .unwrap(),
        KvTransformMeta::FWHT_Q8_D128
    );
    assert!(
        KvTransformMeta::parse_for_geometry(
            KV_HADAMARD_VAR,
            Some("q8_dh256"),
            HEAD_DIM as u64,
            false
        )
        .is_err()
    );
    assert!(
        KvTransformMeta::parse_for_geometry(
            KV_HADAMARD_VAR,
            Some("q4_sym_dh256"),
            HEAD_DIM as u64,
            false
        )
        .is_err()
    );
    assert!(
        KvTransformMeta::parse_for_geometry(KV_HADAMARD_VAR, Some("bogus"), HEAD_DIM as u64, false)
            .is_err()
    );

    assert!(admit_relative_kv_hadamard(KvTransformMeta::NONE, RelativeKvFormat::F32).is_ok());
    assert!(admit_relative_kv_hadamard(KvTransformMeta::NONE, RelativeKvFormat::Int8).is_ok());
    assert!(
        admit_relative_kv_hadamard(KvTransformMeta::FWHT_Q8_D128, RelativeKvFormat::Int8).is_ok()
    );
    assert!(
        admit_relative_kv_hadamard(KvTransformMeta::FWHT_Q8_D128, RelativeKvFormat::F16).is_err()
    );
    assert!(
        admit_relative_kv_hadamard(KvTransformMeta::FWHT_Q8_D128, RelativeKvFormat::F32).is_err()
    );
}

#[test]
fn hadamard_int8_ring_upload_and_download_round_trips_canonical_rows() {
    if !device_present("Hadamard Int8 ring upload/download") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let capacity = 6usize;
    let kv_heads = 2usize;
    let kv_words = kv_heads * HEAD_DIM;
    let seed = crate::family::kv_format::KvTransformMeta::FWHT_Q8_D128.layer_seed(3);
    let cache_bytes = capacity * RelativeKvFormat::Int8.row_bytes(kv_heads);
    let arena = upload_filled(&ctx, 0xaa, cache_bytes);
    let rows: Vec<Vec<f32>> = (0..capacity).map(|i| pattern(kv_words, 1200 + i)).collect();
    let splits = [(4usize, 2usize), (0usize, 4usize)];
    let mut scratch = Vec::new();
    RelativeKvFormat::Int8
        .upload_ring_plane_transformed(
            &stream,
            &arena,
            0,
            capacity,
            kv_heads,
            splits,
            rows.iter().map(Vec::as_slice),
            false,
            &mut scratch,
            Some(seed),
        )
        .unwrap();
    let got = RelativeKvFormat::Int8
        .download_ring_plane_transformed(
            &stream,
            &arena,
            0,
            capacity,
            kv_heads,
            splits,
            capacity,
            Some(seed),
        )
        .unwrap();
    for (idx, row) in rows.iter().enumerate() {
        let mut rotated = row.clone();
        transform_128_row_in_place(&mut rotated, Some(seed), true);
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        RelativeKvFormat::encode_int8_row_split(&rotated, &mut codes, &mut scales);
        let mut expected = RelativeKvFormat::decode_int8_row_split(&codes, &scales);
        transform_128_row_in_place(&mut expected, Some(seed), false);
        assert_eq!(got[idx], expected, "transformed row {idx} parity");
        let max_err = got[idx]
            .iter()
            .zip(row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.05,
            "transformed int8 error too large: {max_err}"
        );
    }
}

#[test]
fn hadamard_f32_and_f16_orthogonal_invariance_across_decode_split_and_tiles() {
    if !device_present("Hadamard F32/F16 orthogonal invariance") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let seed = crate::family::kv_format::KvTransformMeta::FWHT_Q8_D128.layer_seed(7);

    // 1. Exact F32 + F16 decode, split-K decode (incl. group=8 H=4 where head0 % group != 0),
    //    and prefill snapshot_tile + snapshot_commit across multiple seeds & GQA geometries.
    for (query_heads, kv_heads, capacity, first, count, splits) in [
        (24usize, 8usize, 83usize, 50usize, 18usize, 0usize),
        (16usize, 2usize, 192usize, 150usize, 70usize, 4usize),
        (12usize, 4usize, 160usize, 140usize, 40usize, 3usize),
    ] {
        let shape = RelativeAttentionShape {
            query_heads,
            kv_heads,
            relative_dims: 16,
            relative_extent: 48,
            capacity,
        };
        let q_w = query_heads * HEAD_DIM;
        let kv_w = kv_heads * HEAD_DIM;
        let total = first + count;
        let table = pattern(
            shape.relative_dims * shape.relative_extent,
            211 + query_heads,
        );
        let keys: Vec<Vec<f32>> = (0..total).map(|p| pattern(kv_w, 300 + p * 3)).collect();
        let values: Vec<Vec<f32>> = (0..total).map(|p| pattern(kv_w, 301 + p * 3)).collect();
        let q_all = pattern(count * q_w, 401 + kv_heads);
        let rel_all = pattern(count * query_heads * shape.relative_dims, 402 + kv_heads);
        let sinks_all = pattern(count * query_heads, 403);
        let gates_all = pattern(count * q_w, 404);
        let table_b = upload_f32(&ctx, &table);

        for (fmt, tol) in [
            (RelativeKvFormat::F32, 2e-4f32),
            (RelativeKvFormat::F16, 4e-3f32),
        ] {
            let row_bytes = fmt.row_bytes(kv_heads);
            let cache_bytes = capacity * row_bytes;
            let mut init_k = vec![0u8; cache_bytes];
            let mut init_v = vec![0u8; cache_bytes];
            for p in 0..first {
                write_ring_slot(fmt, &mut init_k, capacity, kv_heads, p % capacity, &keys[p]);
                write_ring_slot(
                    fmt,
                    &mut init_v,
                    capacity,
                    kv_heads,
                    p % capacity,
                    &values[p],
                );
            }
            let k_ring_plain = ctx.upload(&init_k).unwrap();
            let v_ring_plain = ctx.upload(&init_v).unwrap();

            // Pre-transform pre-tile history into Hadamard ring using host reference.
            let k_ring_rot = upload_filled(&ctx, 0, cache_bytes);
            let v_ring_rot = upload_filled(&ctx, 0, cache_bytes);
            let mut scratch = Vec::new();
            let pre_rows = first.min(capacity);
            let pre_start = first - pre_rows;
            let wraps = [
                (
                    pre_start % capacity,
                    pre_rows.min(capacity - (pre_start % capacity)),
                ),
                (
                    0,
                    pre_rows.saturating_sub(capacity - (pre_start % capacity)),
                ),
            ];
            fmt.upload_ring_plane_transformed(
                &stream,
                &k_ring_rot,
                0,
                capacity,
                kv_heads,
                wraps,
                keys[pre_start..first].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                Some(seed),
            )
            .unwrap();
            fmt.upload_ring_plane_transformed(
                &stream,
                &v_ring_rot,
                0,
                capacity,
                kv_heads,
                wraps,
                values[pre_start..first].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                Some(seed),
            )
            .unwrap();

            let q_b = upload_f32(&ctx, &q_all);
            let k_b = upload_f32(&ctx, &keys[first..total].concat());
            let v_b = upload_f32(&ctx, &values[first..total].concat());
            let rel_b = upload_f32(&ctx, &rel_all);
            let sink_b = upload_f32(&ctx, &sinks_all);
            let gate_b = upload_f32(&ctx, &gates_all);
            let pos_b = ctx
                .upload(
                    &(first..total)
                        .flat_map(|p| (p as i32).to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();

            let out_plain = upload_filled(&ctx, 0, count * q_w * 4);
            let out_rot = upload_filled(&ctx, 0, count * q_w * 4);
            let st_plain = upload_filled(&ctx, 0, count * 4);
            let st_rot = upload_filled(&ctx, 0, count * 4);
            let tile = RelativeAttentionTile {
                first,
                count,
                input_stride: 0,
                query_stride: 0,
                side_stride: 0,
            };
            for (kc, vc, out, st, hs) in [
                (&k_ring_plain, &v_ring_plain, &out_plain, &st_plain, None),
                (&k_ring_rot, &v_ring_rot, &out_rot, &st_rot, Some(seed)),
            ] {
                ctx.relative_attention_tile(
                    &stream,
                    RelativeAttentionCall {
                        shape,
                        kv_format: fmt,
                        hadamard_sign_seed: hs,
                        q: whole(&q_b),
                        k: whole(&k_b),
                        v: whole(&v_b),
                        relative: whole(&rel_b),
                        table: whole(&table_b),
                        sinks: whole(&sink_b),
                        gates: whole(&gate_b),
                        k_cache: whole(kc),
                        v_cache: whole(vc),
                        out: whole(out),
                        pos: whole(&pos_b),
                        status: whole(st),
                    },
                    tile,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            assert!(read_bytes(&ctx, &st_rot, count * 4).iter().all(|&b| b == 0));
            let gp = floats(&read_bytes(&ctx, &out_plain, count * q_w * 4));
            let gr = floats(&read_bytes(&ctx, &out_rot, count * q_w * 4));
            let worst_tile = gp
                .iter()
                .zip(&gr)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // `relative_attention_split_mma` casts F32 Q/K/V to FP16 for Tensor Core MMA,
            // matching `snapshot_tile_fast_path_matches_reference_across_gqa_and_formats` (`3e-3`).
            let tile_tol = if fmt == RelativeKvFormat::F32 {
                3e-3f32
            } else {
                tol
            };
            assert!(
                worst_tile <= tile_tol,
                "tile orthogonal invariance {fmt:?} (qh={query_heads}, kvh={kv_heads}): {worst_tile} > {tile_tol}"
            );

            // Check decode + split-K decode at last position (`pos = total - 1`) against FP64 reference!
            let pos = total - 1;
            let tail = pos - first;
            let k_cur = upload_f32(&ctx, &keys[pos]);
            let v_cur = upload_f32(&ctx, &values[pos]);
            let pos1 = ctx.upload(&(pos as i32).to_le_bytes()).unwrap();
            let q1 = upload_f32(&ctx, &q_all[tail * q_w..][..q_w]);
            let r1 = upload_f32(
                &ctx,
                &rel_all[tail * query_heads * shape.relative_dims..]
                    [..query_heads * shape.relative_dims],
            );
            let s1 = upload_f32(&ctx, &sinks_all[tail * query_heads..][..query_heads]);
            let g1 = upload_f32(&ctx, &gates_all[tail * q_w..][..q_w]);
            let out_dec = upload_filled(&ctx, 0, q_w * 4);
            let st_dec = upload_filled(&ctx, 0, 4);
            // Notice tile above already committed rows up to `pos`, so upload ring up to `pos - 1` cleanly:
            let hist_n = pos.min(capacity - 1);
            let hist_start = pos - hist_n;
            let first_len = hist_n.min(capacity - (hist_start % capacity));
            let hwraps = [(hist_start % capacity, first_len), (0, hist_n - first_len)];
            let kr_dec = upload_filled(&ctx, 0, cache_bytes);
            let vr_dec = upload_filled(&ctx, 0, cache_bytes);
            fmt.upload_ring_plane_transformed(
                &stream,
                &kr_dec,
                0,
                capacity,
                kv_heads,
                hwraps,
                keys[hist_start..pos].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                Some(seed),
            )
            .unwrap();
            fmt.upload_ring_plane_transformed(
                &stream,
                &vr_dec,
                0,
                capacity,
                kv_heads,
                hwraps,
                values[hist_start..pos].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                Some(seed),
            )
            .unwrap();

            let dec_call = RelativeAttentionCall {
                shape,
                kv_format: fmt,
                hadamard_sign_seed: Some(seed),
                q: whole(&q1),
                k: whole(&k_cur),
                v: whole(&v_cur),
                relative: whole(&r1),
                table: whole(&table_b),
                sinks: whole(&s1),
                gates: whole(&g1),
                k_cache: whole(&kr_dec),
                v_cache: whole(&vr_dec),
                out: whole(&out_dec),
                pos: whole(&pos1),
                status: whole(&st_dec),
            };
            if splits >= 2 {
                let scratch_b = ctx
                    .allocate(split_scratch_bytes(query_heads, splits).unwrap())
                    .unwrap();
                ctx.relative_attention_split(&stream, dec_call, whole(&scratch_b), splits)
                    .unwrap();
            } else {
                ctx.relative_attention(&stream, dec_call).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(read_bytes(&ctx, &st_dec, 4), [0; 4]);
            let got_dec = floats(&read_bytes(&ctx, &out_dec, q_w * 4));
            let want_dec = reference_shape(
                shape,
                (
                    &q_all[tail * q_w..][..q_w],
                    &rel_all[tail * query_heads * shape.relative_dims..]
                        [..query_heads * shape.relative_dims],
                    &sinks_all[tail * query_heads..][..query_heads],
                    &gates_all[tail * q_w..][..q_w],
                ),
                (&keys, &values),
                &table,
                pos,
            );
            let worst_dec = got_dec
                .iter()
                .zip(&want_dec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst_dec <= tol,
                "decode orthogonal invariance {fmt:?} (splits={splits}, qh={query_heads}, kvh={kv_heads}): {worst_dec} > {tol}"
            );
        }
    }
}

#[test]
fn hadamard_int8_mma_split_decode_and_outliers_beat_plain_int8() {
    if !device_present("Hadamard Int8 MMA split decode and outlier reduction") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let seed = crate::family::kv_format::KvTransformMeta::FWHT_Q8_D128.layer_seed(11);
    let shape = RelativeAttentionShape {
        query_heads: 16,
        kv_heads: 2,
        relative_dims: 16,
        relative_extent: 48,
        capacity: 192,
    };
    let (total, q_w, kv_w, splits) = (240usize, 16 * HEAD_DIM, 2 * HEAD_DIM, 4usize);
    let table = pattern(shape.relative_dims * shape.relative_extent, 501);
    let q = pattern(q_w, 502);
    let rel = pattern(shape.query_heads * shape.relative_dims, 503);
    let sinks = vec![-2.0f32; shape.query_heads];
    let gates = vec![1.5f32; q_w];

    // Construct adversarial channel outliers (mag +/- 48 on dim 0) + signal 0.15 elsewhere:
    let mut keys: Vec<Vec<f32>> = (0..total)
        .map(|p| {
            pattern(kv_w, 600 + p)
                .into_iter()
                .map(|x| x * 0.15)
                .collect()
        })
        .collect();
    let mut values: Vec<Vec<f32>> = (0..total)
        .map(|p| {
            pattern(kv_w, 900 + p)
                .into_iter()
                .map(|x| x * 0.15)
                .collect()
        })
        .collect();
    for p in 0..total {
        for h in 0..shape.kv_heads {
            keys[p][h * HEAD_DIM] = if p % 2 == 0 { 48.0 } else { -48.0 };
            values[p][h * HEAD_DIM + 3] = if p % 3 == 0 { 48.0 } else { -48.0 };
        }
    }
    let pos = total - 1;
    let exact = reference_shape(
        shape,
        (&q, &rel, &sinks, &gates),
        (&keys, &values),
        &table,
        pos,
    );

    let cache_bytes = shape.capacity * RelativeKvFormat::Int8.row_bytes(shape.kv_heads);
    let hist_n = pos.min(shape.capacity - 1);
    let hist_start = pos - hist_n;
    let mut scratch = Vec::new();
    let first_len = hist_n.min(shape.capacity - (hist_start % shape.capacity));
    let hwraps = [
        (hist_start % shape.capacity, first_len),
        (0, hist_n - first_len),
    ];

    let mut run_split = |hs: Option<u64>| -> f32 {
        let kr = upload_filled(&ctx, 0, cache_bytes);
        let vr = upload_filled(&ctx, 0, cache_bytes);
        RelativeKvFormat::Int8
            .upload_ring_plane_transformed(
                &stream,
                &kr,
                0,
                shape.capacity,
                shape.kv_heads,
                hwraps,
                keys[hist_start..pos].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                hs,
            )
            .unwrap();
        RelativeKvFormat::Int8
            .upload_ring_plane_transformed(
                &stream,
                &vr,
                0,
                shape.capacity,
                shape.kv_heads,
                hwraps,
                values[hist_start..pos].iter().map(Vec::as_slice),
                false,
                &mut scratch,
                hs,
            )
            .unwrap();
        let out = upload_filled(&ctx, 0, q_w * 4);
        let st = upload_filled(&ctx, 0, 4);
        let scratch_b = ctx
            .allocate(split_scratch_bytes(shape.query_heads, splits).unwrap())
            .unwrap();
        let qb = upload_f32(&ctx, &q);
        let kb = upload_f32(&ctx, &keys[pos]);
        let vb = upload_f32(&ctx, &values[pos]);
        let rb = upload_f32(&ctx, &rel);
        let tb = upload_f32(&ctx, &table);
        let sb = upload_f32(&ctx, &sinks);
        let gb = upload_f32(&ctx, &gates);
        let pb = ctx.upload(&(pos as i32).to_le_bytes()).unwrap();
        ctx.relative_attention_split(
            &stream,
            RelativeAttentionCall {
                shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: hs,
                q: whole(&qb),
                k: whole(&kb),
                v: whole(&vb),
                relative: whole(&rb),
                table: whole(&tb),
                sinks: whole(&sb),
                gates: whole(&gb),
                k_cache: whole(&kr),
                v_cache: whole(&vr),
                out: whole(&out),
                pos: whole(&pb),
                status: whole(&st),
            },
            whole(&scratch_b),
            splits,
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(read_bytes(&ctx, &st, 4), [0; 4]);
        let got = floats(&read_bytes(&ctx, &out, q_w * 4));
        let l1: f32 = got
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / q_w as f32;
        l1
    };

    let err_plain = run_split(None);
    let err_hadamard = run_split(Some(seed));
    assert!(
        err_hadamard < err_plain * 0.5,
        "expected Hadamard Int8 to slash outlier error by >2x: plain={err_plain:.6}, hadamard={err_hadamard:.6}"
    );
}

#[test]
fn raw_int8_ring_range_roundtrips_bit_exact_across_wrap_without_requant() {
    if !crate::kernels::cuda::device_present("raw Int8 ring wrap roundtrip") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let capacity = 8usize;
    let kv_heads = 2usize;
    let shape = RelativeAttentionShape {
        query_heads: 4,
        kv_heads,
        relative_dims: 4,
        relative_extent: 8,
        capacity,
    };
    let [_, cache_bytes, ..] = shape.region_bytes_for(RelativeKvFormat::Int8).unwrap();
    let src_buf = ctx.allocate(cache_bytes).unwrap();
    let dst_buf = ctx.allocate(cache_bytes).unwrap();
    let row_bytes = RelativeKvFormat::Int8.row_bytes(kv_heads);
    // Construct arbitrary non-canonical raw bytes (`codes` and `FP16 scales`) directly;
    // any re-quantization or float roundtrip would alter them.
    let mut raw_expected = vec![0u8; capacity * row_bytes];
    for (idx, b) in raw_expected.iter_mut().enumerate() {
        *b = ((idx.wrapping_mul(37)) ^ (idx >> 3)).wrapping_add(11) as u8;
    }
    let position = 13usize;
    let first_pos = position - capacity; // 5..13 wraps across slots 5..8, 0..5
    RelativeKvFormat::Int8
        .upload_ring_raw_slice(
            &stream,
            &src_buf,
            0,
            capacity,
            kv_heads,
            first_pos,
            capacity,
            &raw_expected,
        )
        .unwrap();
    let mut slab = vec![0u8; capacity * row_bytes];
    RelativeKvFormat::Int8
        .download_ring_raw_range(
            &stream, &src_buf, 0, capacity, kv_heads, position, first_pos, capacity, &mut slab,
        )
        .unwrap();
    assert_eq!(
        slab, raw_expected,
        "raw download must preserve wrapped Int8 codes+scales bit-for-bit"
    );
    RelativeKvFormat::Int8
        .upload_ring_raw_slice(
            &stream, &dst_buf, 0, capacity, kv_heads, first_pos, capacity, &slab,
        )
        .unwrap();
    let mut slab_reloaded = vec![0u8; capacity * row_bytes];
    RelativeKvFormat::Int8
        .download_ring_raw_range(
            &stream,
            &dst_buf,
            0,
            capacity,
            kv_heads,
            position,
            first_pos,
            capacity,
            &mut slab_reloaded,
        )
        .unwrap();
    assert_eq!(
        slab_reloaded, raw_expected,
        "raw restore must be bit-exact without requantization"
    );
}
