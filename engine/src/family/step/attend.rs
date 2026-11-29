//! The gated full-attention mixer of a visit.
//!
//! Three projections write the query with its gate, the key and the value of every row into one
//! strided row. The prep norms every head, turns the rotary positions and appends the keys and
//! values to the layer's cache; the attention reads the cache and applies the gate; an output
//! projection returns to the hidden width. One row reads its position from the device words of
//! the step, so its launches are the same for every token; a chunk takes the position of its
//! first row as a launch argument.

use super::rows::{DefaultDevice, Device, Map, Out, Rows, StepIo};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode::attn_part_bytes;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode_loop::attn_loop_part_bytes;

#[cfg(feature = "native-cuda")]
pub(crate) mod latent;
pub(crate) mod relative;

pub(crate) use super::recipe::Scoring;

const F32: usize = size_of::<f32>();

fn floats<D: Device>(buffer: &D::Buffer, len: usize) -> Result<D::Range<'_>, EngError> {
    D::buffer_range(buffer, 0, len * F32)
}

fn whole<D: Device>(buffer: &D::Buffer) -> Result<D::Range<'_>, EngError> {
    D::buffer_range(buffer, 0, D::buffer_bytes(buffer))
}

impl Scoring {
    /// Resolves every tensor the scoring names, so a missing one stops a load and not a step.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn check(&self, map: &Map<'_>, dims: Option<Dims>) -> Result<(), EngError> {
        match (self, dims) {
            (Self::Rotary { stem }, Some(dims)) => resolve(map, stem, dims).map(|_| ()),
            (Self::Rotary { .. }, None) => Err(EngError::BadRequest(format!(
                "{}: an attention layer needs the attention widths",
                map.family
            ))),
            #[cfg(feature = "native-cuda")]
            (Self::Latent(names), _) => names.check(map),
            (Self::Relative, _) => Ok(()),
        }
    }

    /// Resolves every tensor the scoring names against a non-CUDA weight map.
    #[cfg(not(feature = "native-cuda"))]
    pub(crate) fn check_on<D: Device>(
        &self,
        map: &Map<'_, D>,
        dims: Option<Dims>,
    ) -> Result<(), EngError> {
        match (self, dims) {
            (Self::Rotary { stem }, Some(dims)) => resolve_on(map, stem, dims).map(|_| ()),
            (Self::Rotary { .. }, None) => Err(EngError::BadRequest(format!(
                "{}: an attention layer needs the attention widths",
                map.family
            ))),
            (Self::Relative, _) => Ok(()),
        }
    }
}

/// The weights and the widths of one attention layer.
pub(crate) struct Attend<'a, D: Device = DefaultDevice> {
    pub(crate) q: &'a D::Weight,
    pub(crate) k: &'a D::Weight,
    pub(crate) v: &'a D::Weight,
    pub(crate) o: &'a D::Weight,
    pub(crate) q_norm: D::Range<'a>,
    pub(crate) k_norm: D::Range<'a>,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
    /// The rotary positions: the turned dimensions, the base and the inverse frequencies.
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    /// The most key splits of a one-row step.
    pub(crate) row_splits: usize,
}

impl<D: Device> Clone for Attend<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Attend<'_, D> {}

/// The widths of an attention layer and its rotary positions.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    pub(crate) row_splits: usize,
}

/// The most rows a visit takes on the attention that reads its position from the step's device
/// words: what either of its kernels scores in one launch.
#[cfg(feature = "native-cuda")]
pub(crate) const ROW_ATTENTION_ROWS: usize = {
    let (group, looped) = (
        crate::kernels::cuda::resident::attn_decode::MAX_TOKENS,
        crate::kernels::cuda::resident::attn_decode_loop::MAX_TOKENS,
    );
    if group < looped { group } else { looped }
};

/// The most rows a visit takes on the Metal attention that reads its position from device words.
#[cfg(not(feature = "native-cuda"))]
pub(crate) const ROW_ATTENTION_ROWS: usize = crate::kernels::metal::ATTN_PREP_MAX_TOKENS;

impl Dims {
    /// The bytes of partial rows `n` rows take on the attention that reads its position from
    /// the step's device words.
    pub(crate) fn row_part_bytes(&self, n: usize) -> Result<usize, EngError> {
        #[cfg(feature = "native-cuda")]
        {
            match self.heads / self.kv_heads {
                4 if self.head_dim == 256 => {
                    attn_loop_part_bytes(n, self.kv_heads, self.row_splits)
                }
                _ => attn_part_bytes(n, self.kv_heads, self.head_dim, self.row_splits),
            }
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            Ok(n.max(1) * F32)
        }
    }
}

/// The tensors of the attention layer of block `stem`, by name.
pub(crate) fn tensors(stem: &str) -> impl Iterator<Item = String> + '_ {
    [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "attn_q_norm",
        "attn_k_norm",
    ]
    .into_iter()
    .map(move |name| format!("{stem}.{name}.weight"))
}

/// The layer of block `stem` over the tensors of `map` on [`DefaultDevice`], under the names a
/// GGUF gives them.
pub(crate) fn resolve<'a>(
    map: &Map<'a, DefaultDevice>,
    stem: &str,
    dims: Dims,
) -> Result<Attend<'a, DefaultDevice>, EngError> {
    resolve_on::<DefaultDevice>(map, stem, dims)
}

/// The layer of block `stem` over the tensors of `map` on device `D`, under the names a GGUF
/// gives them.
pub(crate) fn resolve_on<'a, D: Device>(
    map: &Map<'a, D>,
    stem: &str,
    dims: Dims,
) -> Result<Attend<'a, D>, EngError> {
    let native = |name: &str| map.native(&format!("{stem}.{name}.weight"));
    let raw = |name: &str| map.raw(&format!("{stem}.{name}.weight"));
    Ok(Attend {
        q: native("attn_q")?,
        k: native("attn_k")?,
        v: native("attn_v")?,
        o: native("attn_output")?,
        q_norm: raw("attn_q_norm")?,
        k_norm: raw("attn_k_norm")?,
        heads: dims.heads,
        kv_heads: dims.kv_heads,
        head_dim: dims.head_dim,
        scale: dims.scale,
        eps: dims.eps,
        rot_dims: dims.rot_dims,
        freq_base: dims.freq_base,
        row_splits: dims.row_splits,
    })
}

impl<'a, D: Device> Attend<'a, D> {
    /// The quantized projections of the layer, the output last.
    #[cfg(test)]
    pub(crate) fn projections(&self) -> [&'a D::Weight; 4] {
        [self.q, self.k, self.v, self.o]
    }

    fn dims(&self) -> Dims {
        Dims {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            eps: self.eps,
            rot_dims: self.rot_dims,
            freq_base: self.freq_base,
            row_splits: self.row_splits,
        }
    }
}

/// The rows an attention visit works in.
pub(crate) struct AttendRows<'a, D: Device = DefaultDevice> {
    /// The normed input rows.
    pub(crate) input: Rows<'a, D>,
    /// The strided `[query and gate | key | value]` rows.
    pub(crate) proj: &'a D::Buffer,
    pub(crate) query: &'a D::Buffer,
    /// The attention output rows before the output projection, and their q8_1 rows.
    pub(crate) attended: Rows<'a, D>,
    pub(crate) part: &'a D::Buffer,
    /// The inverse frequencies of the rotary positions, one per turned pair.
    pub(crate) inv_freq: &'a D::Buffer,
    /// The mixer output rows, hidden wide.
    pub(crate) out: &'a D::Buffer,
}

impl<D: Device> Clone for AttendRows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for AttendRows<'_, D> {}

/// The key and value planes of one visit, `rows` rows deep.
pub(crate) struct Cache<'a, D: Device = DefaultDevice> {
    pub(crate) k: &'a D::Buffer,
    pub(crate) v: &'a D::Buffer,
    pub(crate) rows: usize,
}

impl<D: Device> Clone for Cache<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Cache<'_, D> {}

/// Where the rows of a visit sit in the context.
pub(crate) enum At<'a, D: Device = DefaultDevice> {
    /// A few rows starting at one position: the kernels read that position and the key count
    /// from the device words of the step and report into its status word. Row `t` sits at the
    /// position plus `t` and sees the keys up to itself, so each row has the bits of a one-row
    /// step.
    Row {
        pos: D::Range<'a>,
        kv_len: D::Range<'a>,
        status: D::Range<'a>,
    },
    /// A chunk whose first row sits at `p0`; `sm_count` sizes its key splits.
    Chunk { p0: usize, sm_count: usize },
}

impl<D: Device> Clone for At<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for At<'_, D> {}

/// One attention visit over `n` rows.
pub(crate) fn mix<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'_, D>,
    rows: &AttendRows<'_, D>,
    cache: Cache<'_, D>,
    n: usize,
    at: At<'_, D>,
) -> Result<(), EngError> {
    let (hq, hd) = (layer.heads, layer.head_dim);
    let (q_rows, kv_rows) = (D::weight_rows(layer.q), D::weight_rows(layer.k));
    let (ld, hidden, width) = (q_rows + 2 * kv_rows, D::weight_rows(layer.o), hq * hd);
    let Some(attended_f32) = rows.attended.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the attention needs f32 rows for its output",
            io.family
        )));
    };
    let proj = floats::<D>(rows.proj, n * ld)?;
    for (role, weight, col_off) in [
        ("attn_q", layer.q, 0),
        ("attn_k", layer.k, q_rows),
        ("attn_v", layer.v, q_rows + kv_rows),
    ] {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
    }
    let (q_norm, k_norm) = (
        D::range_slice(layer.q_norm, 0, hd * F32)?,
        D::range_slice(layer.k_norm, 0, hd * F32)?,
    );
    let inv_freq = floats::<D>(rows.inv_freq, layer.rot_dims / 2)?;
    let (query, attended) = (
        floats::<D>(rows.query, n * width)?,
        floats::<D>(attended_f32, n * width)?,
    );
    let (k_cache, v_cache) = (whole::<D>(cache.k)?, whole::<D>(cache.v)?);
    D::rotary_attend(
        io,
        layer.dims(),
        cache.rows,
        ld,
        n,
        at,
        proj,
        q_norm,
        k_norm,
        inv_freq,
        k_cache,
        v_cache,
        query,
        rows.part,
        attended,
    )?;
    if io.reads_q8(layer.o, rows.attended, n) {
        D::quantize_q8_1_rows(io, attended, rows.attended.q8, width, n)?;
    }
    io.project_role_into(
        "attn_output",
        layer.o,
        rows.attended,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoring_tensors_cover_rotary_latent_and_relative() {
        let rotary = Scoring::Rotary {
            stem: "blk.3".into(),
        };
        assert_eq!(
            rotary.tensors(),
            [
                "blk.3.attn_q.weight",
                "blk.3.attn_k.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
                "blk.3.attn_q_norm.weight",
                "blk.3.attn_k_norm.weight",
            ]
        );
        #[cfg(feature = "native-cuda")]
        {
            let latent = Scoring::Latent(Box::new(latent::Names {
                query_low: "ql".into(),
                query_norm: "qn".into(),
                query: "q".into(),
                latent: "kv".into(),
                latent_norm: "kvn".into(),
                gate: "g".into(),
                out: "o".into(),
            }));
            assert_eq!(latent.tensors(), ["ql", "qn", "q", "kv", "kvn", "g", "o"]);
        }
        assert!(Scoring::Relative.tensors().is_empty());
    }
}
