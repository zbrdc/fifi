//! The per-layer expert bank of the tiered decode.
//!
//! WHAT: an [`ExpertBank`] is two (`up`, `down`, ungated) or three (`gate`, `up`, `down`, gated)
//! zero-initialised native-layout weights of `slots` experts each (the file's own record type per
//! stack), the stack the existing `matvec_expert` launches read with `n_expert = slots` and the
//! slot index as the expert id. [`ExpertBank::fill`] and [`ExpertBank::fill_ungated`] queue
//! asynchronous H2D copies (`write_at_enqueue`) of one expert's slices into a slot without
//! blocking the host. WHY: the tiered step keeps only the hot experts of a layer in VRAM; the
//! existing launches stay untouched, so the bank has to look exactly like an expert stack, and
//! it has to be finite everywhere (a missed pick reads slot 0 with weight 0.0, and `0 * Inf` would
//! be NaN). Built by the tiered load.
//!
//! `slots` must be at least `top_k`: the launch needs `n_used <= n_expert`. Slot 0 doubles as
//! the dummy target of a missed pick but may also hold a real expert: duplicate ids in one
//! launch are legal and write distinct output rows, so `slots = 8` gives eight resident slots.

use crate::EngError;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::weights::GgufType;

use super::{CudaContext, DeviceStream, NativeWeight, QuantTensor};

/// Source bytes the zero upload materialises at once.
const ZERO_CHUNK_BYTES: usize = 8 << 20;
/// Both native expert dispatches can consume a bank. Respect the narrower launch bound.
const MAX_TOP_K: usize = {
    use crate::kernels::cuda::native::resident::{matvec_expert_q, matvec_gguf};
    let a = matvec_expert_q::MAX_USED;
    let b = matvec_gguf::MAX_USED;
    if a < b { a } else { b }
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertBankGeometry {
    /// Model hidden size: columns of gate and up, rows of down.
    pub(crate) hidden: usize,
    /// Per-expert intermediate size: rows of gate and up, columns of down.
    pub(crate) inter: usize,
    /// Experts picked per token and layer, bounded by the native expert launch.
    pub(crate) top_k: usize,
    /// The file's record type of the gate, up and down stacks of this layer. The three need not
    /// agree: a file may keep a layer's down projection in a wider type than its gate and up.
    pub(crate) quant: [GgufType; 3],
}

/// Optional gate stack plus up and down native stacks of `slots` experts (`gate: None` for
/// ungated 2-stack MoE layers, avoiding allocating a dummy third stack).
pub(crate) struct ExpertBank {
    gate: Option<NativeWeight>,
    up: NativeWeight,
    down: NativeWeight,
    slots: usize,
    geometry: ExpertBankGeometry,
}

fn refuse(what: String) -> EngError {
    EngError::BadRequest(format!("expert bank: {what}"))
}

impl ExpertBankGeometry {
    /// A geometry whose three stacks are all Q4_K.
    #[cfg(test)]
    pub(crate) const fn q4k(hidden: usize, inter: usize, top_k: usize) -> Self {
        Self {
            hidden,
            inter,
            top_k,
            quant: [GgufType::Q4K; 3],
        }
    }

    /// `base` with the types of the layer whose three records are largest among `quants`: the
    /// geometry that sizes a plan for a file whose layers mix types.
    pub(crate) fn widest(base: Self, quants: &[[GgufType; 3]]) -> Result<Self, EngError> {
        let mut best: Option<(usize, Self)> = None;
        for quant in quants {
            let geometry = Self {
                quant: *quant,
                ..base
            };
            let bytes = geometry.slice_bytes()?.into_iter().sum::<usize>();
            if best.is_none_or(|(most, _)| bytes > most) {
                best = Some((bytes, geometry));
            }
        }
        best.map(|(_, geometry)| geometry)
            .ok_or_else(|| refuse("the model has no layers".to_owned()))
    }

    /// `base` with the independently widest `up` and `down` record types across `quants`,
    /// guaranteeing every layer's `up` and `down` slices fit without inspecting slot 0 (`gate`).
    pub(crate) fn widest_ungated(base: Self, quants: &[[GgufType; 2]]) -> Result<Self, EngError> {
        let mut best_up: Option<(usize, GgufType)> = None;
        let mut best_down: Option<(usize, GgufType)> = None;
        for &[up, down] in quants {
            let geometry = Self {
                quant: [GgufType::F32, up, down],
                ..base
            };
            let [up_b, down_b] = geometry.ungated_slice_bytes()?;
            if best_up.is_none_or(|(most, _)| up_b > most) {
                best_up = Some((up_b, up));
            }
            if best_down.is_none_or(|(most, _)| down_b > most) {
                best_down = Some((down_b, down));
            }
        }
        match (best_up, best_down) {
            (Some((_, up)), Some((_, down))) => Ok(Self {
                quant: [GgufType::F32, up, down],
                ..base
            }),
            _ => Err(refuse("the model has no layers".to_owned())),
        }
    }

    /// The kernel type of the stack `which` (0 gate, 1 up, 2 down), refused when the file's type
    /// has no native kernel.
    fn stack_type(&self, which: usize) -> Result<QuantType, EngError> {
        let ty = self.quant[which];
        QuantType::from_gguf(ty).ok_or_else(|| {
            refuse(format!(
                "the expert type {} has no native kernel",
                ty.name()
            ))
        })
    }

    /// Bytes of one expert's gate, up and down slices: `inter` rows of `hidden` values for the
    /// first two and `hidden` rows of `inter` values for the third, in each stack's own blocks.
    pub(crate) fn slice_bytes(&self) -> Result<[usize; 3], EngError> {
        self.slice_bytes_with_gate(true)
    }

    /// Bytes of one expert's up and down slices for an ungated 2-stack bank (ignores `quant[0]`).
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn ungated_slice_bytes(&self) -> Result<[usize; 2], EngError> {
        let [_, up, down] = self.slice_bytes_with_gate(false)?;
        Ok([up, down])
    }

    fn slice_bytes_with_gate(&self, gated: bool) -> Result<[usize; 3], EngError> {
        let bytes = |which: usize, rows: usize, k: usize| {
            self.stack_type(which)?
                .weight_bytes(rows, k)
                .ok_or_else(|| {
                    refuse(format!(
                        "{rows} rows of {k} values overflow or are off the block grid"
                    ))
                })
        };
        let gate = if gated {
            bytes(0, self.inter, self.hidden)?
        } else {
            0
        };
        Ok([
            gate,
            bytes(1, self.inter, self.hidden)?,
            bytes(2, self.hidden, self.inter)?,
        ])
    }

    /// The refusals shared by sizing and building, before anything is allocated.
    fn check(&self, slots: usize, gated: bool) -> Result<(), EngError> {
        if self.hidden == 0
            || self.inter == 0
            || !self.hidden.is_multiple_of(4)
            || !self.inter.is_multiple_of(4)
        {
            return Err(refuse(format!(
                "hidden {} and inter {} must be nonzero multiples of 4",
                self.hidden, self.inter
            )));
        }
        if !(1..=MAX_TOP_K).contains(&self.top_k) {
            return Err(refuse(format!(
                "top_k {} is outside 1..={MAX_TOP_K}",
                self.top_k
            )));
        }
        if slots < self.top_k {
            return Err(refuse(format!(
                "{slots} slots are fewer than top_k {}: the expert launch needs n_used <= n_expert",
                self.top_k
            )));
        }
        self.slice_bytes_with_gate(gated).map(|_| ())
    }
}

fn validate_stack(
    label: &str,
    stack: &NativeWeight,
    want_quant: QuantType,
    rows: usize,
    k: usize,
    slots: usize,
    slice_bytes: usize,
) -> Result<(), EngError> {
    let want_rows = rows
        .checked_mul(slots)
        .ok_or_else(|| refuse(format!("{slots} slots of {rows} rows overflow")))?;
    let want_bytes = slice_bytes
        .checked_mul(slots)
        .ok_or_else(|| refuse(format!("{label}: {slots} slot bytes overflow")))?;
    if stack.quant() != want_quant
        || stack.k() != k
        || stack.n_rows() != want_rows
        || stack.experts() != Some(slots)
        || stack.active_bytes() != want_bytes
    {
        return Err(refuse(format!(
            "{label} stack shape mismatch for {slots} slots (quant {:?} vs {:?}, k {} vs {}, n_rows {} vs {}, experts {:?}, active_bytes {} vs {})",
            stack.quant(),
            want_quant,
            stack.k(),
            k,
            stack.n_rows(),
            want_rows,
            stack.experts(),
            stack.active_bytes(),
            want_bytes
        )));
    }
    Ok(())
}

impl ExpertBank {
    /// Device bytes of a bank of `slots` slots: three stacks. A pure checked function, so
    /// admission can size a bank before allocating it.
    pub(crate) fn bytes_for(geometry: ExpertBankGeometry, slots: usize) -> Result<u64, EngError> {
        Self::bytes_for_with_gate(geometry, slots, true)
    }

    /// Device bytes of an ungated 2-stack bank of `slots` slots (up + down only; ignores
    /// `geometry.quant[0]`).
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn bytes_for_ungated(
        geometry: ExpertBankGeometry,
        slots: usize,
    ) -> Result<u64, EngError> {
        Self::bytes_for_with_gate(geometry, slots, false)
    }

    fn bytes_for_with_gate(
        geometry: ExpertBankGeometry,
        slots: usize,
        gated: bool,
    ) -> Result<u64, EngError> {
        geometry.check(slots, gated)?;
        let [gate, up, down] = geometry.slice_bytes_with_gate(gated)?;
        let total = gate
            .checked_add(up)
            .and_then(|both| both.checked_add(down))
            .and_then(|three| three.checked_mul(slots))
            .ok_or_else(|| refuse(format!("{slots} slots overflow the byte count")))?;
        u64::try_from(total).map_err(|_| refuse(String::from("the byte count does not fit u64")))
    }

    /// Builds a zero-initialised bank of `slots` slots. Refuses before any allocation when the
    /// geometry is invalid or `slots < top_k`; the zero blocks are uploaded chunk by chunk, so
    /// the host never holds the bank.
    pub(crate) fn new(
        ctx: &CudaContext,
        geometry: ExpertBankGeometry,
        slots: usize,
    ) -> Result<Self, EngError> {
        Self::new_with_gate(ctx, geometry, slots, true)
    }

    /// Builds a zero-initialised ungated 2-stack bank (up + down only; allocates no gate stack).
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn new_ungated(
        ctx: &CudaContext,
        geometry: ExpertBankGeometry,
        slots: usize,
    ) -> Result<Self, EngError> {
        Self::new_with_gate(ctx, geometry, slots, false)
    }

    fn new_with_gate(
        ctx: &CudaContext,
        geometry: ExpertBankGeometry,
        slots: usize,
        gated: bool,
    ) -> Result<Self, EngError> {
        Self::bytes_for_with_gate(geometry, slots, gated)?;
        let stack =
            |name: &str, which: usize, rows: usize, k: usize| -> Result<NativeWeight, EngError> {
                let n_rows = rows
                    .checked_mul(slots)
                    .ok_or_else(|| refuse(format!("{slots} slots of {rows} rows overflow")))?;
                let source_len = geometry
                    .stack_type(which)?
                    .weight_bytes(n_rows, k)
                    .ok_or_else(|| refuse(format!("{n_rows} rows of {k} values overflow")))?;
                let tensor = QuantTensor {
                    name,
                    ty: geometry.quant[which],
                    n_rows,
                    k,
                    source_len,
                };
                let mut zeros = |_offset: usize, out: &mut [u8]| {
                    out.fill(0);
                    Ok(())
                };
                Ok(ctx
                    .upload_native(tensor, ZERO_CHUNK_BYTES, &mut zeros)?
                    .with_experts(Some(slots)))
            };
        let gate = if gated {
            Some(stack(
                "expert bank gate",
                0,
                geometry.inter,
                geometry.hidden,
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            up: stack("expert bank up", 1, geometry.inter, geometry.hidden)?,
            down: stack("expert bank down", 2, geometry.hidden, geometry.inter)?,
            slots,
            geometry,
        })
    }

    /// Slots per layer. Tests only: the production callers know the count they built the bank with.
    #[cfg(test)]
    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    /// Slots per layer, for the tiered runtime's chunk arm (MR #20): the grouped MMQ
    /// launch's `n_experts` is the bank depth, so the chunk code asks the bank.
    pub(crate) fn slots_of(&self) -> usize {
        self.slots
    }

    /// Whether this bank allocates a gate stack (`true` for 3-stack, `false` for 2-stack).
    pub(crate) fn is_gated(&self) -> bool {
        self.gate.is_some()
    }

    /// Optional gate stack (`None` for ungated 2-stack banks).
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn gate_opt(&self) -> Option<&NativeWeight> {
        self.gate.as_ref()
    }

    /// The gate stack: `slots` experts of `inter` rows of `hidden` values.
    ///
    /// Panics if called on an ungated 2-stack bank; check [`Self::is_gated`] or use
    /// [`Self::gate_opt`] on code paths that accept both layouts.
    pub(crate) fn gate(&self) -> &NativeWeight {
        self.gate
            .as_ref()
            .expect("ExpertBank::gate called on an ungated 2-stack bank; use gate_opt()")
    }

    /// The up stack, laid out like the gate stack.
    pub(crate) fn up(&self) -> &NativeWeight {
        &self.up
    }

    /// The down stack: `slots` experts of `hidden` rows of `inter` values.
    pub(crate) fn down(&self) -> &NativeWeight {
        &self.down
    }

    pub(crate) fn slice_bytes(&self) -> Result<[usize; 3], EngError> {
        self.geometry.slice_bytes_with_gate(self.is_gated())
    }

    /// Slice byte sizes for an ungated 2-stack bank (`[up, down]`).
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn ungated_slice_bytes(&self) -> Result<[usize; 2], EngError> {
        self.geometry.ungated_slice_bytes()
    }

    /// Total device bytes held by all allocated stacks of this bank.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.gate
            .as_ref()
            .map_or(0u64, |g| g.active_bytes() as u64)
            .saturating_add(self.up.active_bytes() as u64)
            .saturating_add(self.down.active_bytes() as u64)
    }

    /// Wraps three already-owned `[gate, up, down]` stacks (including VMM-backed stacks resized
    /// in-place over stable virtual addresses) as an [`ExpertBank`] of `slots` active experts.
    pub(crate) fn from_stacks(
        stacks: [NativeWeight; 3],
        slots: usize,
        geometry: ExpertBankGeometry,
    ) -> Result<Self, EngError> {
        Self::bytes_for(geometry, slots)?;
        let [gate, up, down] = stacks;
        let expected_slices = geometry.slice_bytes()?;
        validate_stack(
            "gate",
            &gate,
            geometry.stack_type(0)?,
            geometry.inter,
            geometry.hidden,
            slots,
            expected_slices[0],
        )?;
        validate_stack(
            "up",
            &up,
            geometry.stack_type(1)?,
            geometry.inter,
            geometry.hidden,
            slots,
            expected_slices[1],
        )?;
        validate_stack(
            "down",
            &down,
            geometry.stack_type(2)?,
            geometry.hidden,
            geometry.inter,
            slots,
            expected_slices[2],
        )?;
        Ok(Self {
            gate: Some(gate),
            up,
            down,
            slots,
            geometry,
        })
    }

    /// Wraps two already-owned `[up, down]` stacks as an ungated 2-stack [`ExpertBank`].
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn from_stacks_ungated(
        stacks: [NativeWeight; 2],
        slots: usize,
        geometry: ExpertBankGeometry,
    ) -> Result<Self, EngError> {
        Self::bytes_for_ungated(geometry, slots)?;
        let [up, down] = stacks;
        let [up_bytes, down_bytes] = geometry.ungated_slice_bytes()?;
        validate_stack(
            "up",
            &up,
            geometry.stack_type(1)?,
            geometry.inter,
            geometry.hidden,
            slots,
            up_bytes,
        )?;
        validate_stack(
            "down",
            &down,
            geometry.stack_type(2)?,
            geometry.hidden,
            geometry.inter,
            slots,
            down_bytes,
        )?;
        Ok(Self {
            gate: None,
            up,
            down,
            slots,
            geometry,
        })
    }

    /// Consumes a gated bank and returns its three owned `[gate, up, down]` native stacks.
    ///
    /// Panics if called on an ungated 2-stack bank; use [`Self::into_stacks_ungated`].
    pub(crate) fn into_stacks(self) -> [NativeWeight; 3] {
        let gate = self.gate.expect(
            "ExpertBank::into_stacks called on an ungated 2-stack bank; use into_stacks_ungated()",
        );
        [gate, self.up, self.down]
    }

    /// Consumes an ungated 2-stack bank and returns its `[up, down]` native stacks.
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn into_stacks_ungated(self) -> Result<[NativeWeight; 2], EngError> {
        if self.gate.is_some() {
            return Err(refuse(
                "gated bank holds a gate stack; use into_stacks".to_owned(),
            ));
        }
        Ok([self.up, self.down])
    }

    /// Queues the copy of one expert into `slot` (three copies, gate, up, down) behind the work
    /// queued on `stream` and returns without waiting for it. The slices must stay valid and
    /// unchanged until `stream` completes the copies when they are page-locked memory (a pageable
    /// source is consumed before the call returns). Refuses before any copy for a slot out of
    /// range or a slice of the wrong length. An error from a copy itself can leave the slot half
    /// written: the caller treats it as a failed fill and never publishes the slot.
    pub(crate) fn fill(
        &self,
        stream: &DeviceStream,
        slot: usize,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<(), EngError> {
        let Some(gate_w) = self.gate.as_ref() else {
            return Err(refuse(
                "ungated bank has no gate stack; use fill_ungated".to_owned(),
            ));
        };
        let [gate_bytes, up_bytes, down_bytes] = self.slice_bytes()?;
        if slot >= self.slots {
            return Err(refuse(format!("slot {slot} is outside 0..{}", self.slots)));
        }
        for (what, got, want) in [
            ("gate", gate.len(), gate_bytes),
            ("up", up.len(), up_bytes),
            ("down", down.len(), down_bytes),
        ] {
            if got != want {
                return Err(refuse(format!(
                    "the {what} slice has {got} bytes, a slot holds {want}"
                )));
            }
        }
        gate_w
            .buffer()
            .write_at_enqueue(stream, slot * gate_bytes, gate)?;
        self.up
            .buffer()
            .write_at_enqueue(stream, slot * up_bytes, up)?;
        self.down
            .buffer()
            .write_at_enqueue(stream, slot * down_bytes, down)
    }

    /// Queues the copy of one ungated 2-stack expert into `slot` (up, down) behind work queued on
    /// `stream` without waiting. Refuses gated banks, out-of-range slots, or mismatched lengths
    /// before issuing any copy.
    #[cfg_attr(not(test), allow(dead_code, reason = "wired in Slice 2C-2"))]
    pub(crate) fn fill_ungated(
        &self,
        stream: &DeviceStream,
        slot: usize,
        up: &[u8],
        down: &[u8],
    ) -> Result<(), EngError> {
        if self.gate.is_some() {
            return Err(refuse(
                "gated bank requires a gate slice; use fill".to_owned(),
            ));
        }
        let [up_bytes, down_bytes] = self.ungated_slice_bytes()?;
        if slot >= self.slots {
            return Err(refuse(format!("slot {slot} is outside 0..{}", self.slots)));
        }
        for (what, got, want) in [("up", up.len(), up_bytes), ("down", down.len(), down_bytes)] {
            if got != want {
                return Err(refuse(format!(
                    "the {what} slice has {got} bytes, a slot holds {want}"
                )));
            }
        }
        self.up
            .buffer()
            .write_at_enqueue(stream, slot * up_bytes, up)?;
        self.down
            .buffer()
            .write_at_enqueue(stream, slot * down_bytes, down)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::DeviceBuffer;
    use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall;
    use crate::kernels::cuda::resident::matvec_q::tests::reference;
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
    use crate::kernels::cuda::testkit;

    const REAL: ExpertBankGeometry = ExpertBankGeometry::q4k(2048, 512, 8);
    const SLICE: usize = 512 * 8 * 144; // 589,824 bytes: gate, up and down are all this size

    /// Every copy of a fill is an enqueue: a blocking write would drain the stream the fill
    /// is meant to leave running. The count is textual: it skips whole-line comments.
    #[test]
    fn fill_queues_its_three_copies_and_blocks_on_none() {
        let source = include_str!("expert_bank.rs");
        let start = source
            .find("pub(crate) fn fill(")
            .expect("expert_bank.rs defines fill");
        let body = &source[start..];
        let end = body
            .find("\n    }\n")
            .expect("fill ends at its closing brace");
        let code: String = body[..end]
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect();
        assert_eq!(code.matches(".write_at_enqueue(").count(), 3, "{code}");
        assert_eq!(code.matches(".write_at(").count(), 0, "{code}");
    }

    #[test]
    fn bank_sizes_follow_the_geometry() {
        assert_eq!(REAL.slice_bytes().unwrap(), [SLICE; 3]);
        assert_eq!(
            ExpertBank::bytes_for(REAL, 8).unwrap(),
            3 * 8 * SLICE as u64
        );
        assert_eq!(
            ExpertBank::bytes_for(REAL, 61).unwrap(),
            3 * 61 * SLICE as u64
        );
        let wide = ExpertBankGeometry::q4k(2048, 1024, 4);
        assert_eq!(
            wide.slice_bytes().unwrap(),
            [1024 * 8 * 144, 1024 * 8 * 144, 2048 * 4 * 144]
        );
        // Each stack sizes by its own type: a Q6_K down beside Q5_K gate and up.
        let mixed = ExpertBankGeometry {
            quant: [GgufType::Q5K, GgufType::Q5K, GgufType::Q6K],
            ..wide
        };
        assert_eq!(
            mixed.slice_bytes().unwrap(),
            [1024 * 8 * 176, 1024 * 8 * 176, 2048 * 4 * 210]
        );
        // An absurd slot count is a typed refusal, never a wrapped size.
        assert!(ExpertBank::bytes_for(REAL, usize::MAX / 2).is_err());
    }

    #[test]
    fn bank_refuses_bad_geometry_and_slots_before_any_work() {
        let bad = |g: ExpertBankGeometry, slots: usize| {
            format!("{:?}", ExpertBank::bytes_for(g, slots).unwrap_err())
        };
        assert!(bad(REAL, 7).contains("fewer than top_k 8"));
        assert!(bad(ExpertBankGeometry { top_k: 0, ..REAL }, 8).contains("top_k 0"));
        assert!(ExpertBank::bytes_for(ExpertBankGeometry { top_k: 16, ..REAL }, 16).is_ok());
        assert!(
            ExpertBank::bytes_for(
                ExpertBankGeometry {
                    top_k: MAX_TOP_K,
                    ..REAL
                },
                MAX_TOP_K
            )
            .is_ok()
        );
        let unsupported = MAX_TOP_K + 1;
        assert!(
            bad(
                ExpertBankGeometry {
                    top_k: unsupported,
                    ..REAL
                },
                unsupported
            )
            .contains("outside")
        );
        assert!(
            bad(ExpertBankGeometry { hidden: 0, ..REAL }, 8).contains("nonzero multiples of 4")
        );
        assert!(bad(ExpertBankGeometry { inter: 6, ..REAL }, 8).contains("nonzero multiples of 4"));
        // Off the Q4_K block grid (256 values): 2052 is a multiple of 4 but not of 256.
        assert!(
            bad(
                ExpertBankGeometry {
                    hidden: 2052,
                    ..REAL
                },
                8
            )
            .contains("block grid")
        );
    }

    /// The slot layout of a launch: eight picks of `rows` rows, packed.
    fn launch(
        ctx: &CudaContext,
        stream: &DeviceStream,
        stack: &DeviceBuffer,
        (k, rows): (usize, usize),
        ids: &[i32; 8],
        n_expert: usize,
        x_q8: &DeviceBuffer,
    ) -> Vec<u8> {
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let ids_dev = testkit::upload_bytes(ctx, &id_bytes);
        let y = testkit::upload_filled(ctx, 0xAA, 8 * rows * 4);
        let w_bytes = QuantType::Q4K.weight_bytes(rows * n_expert, k).unwrap();
        ctx.matvec_expert(
            stream,
            ExpertMatvecCall {
                ty: QuantType::Q4K,
                w_stack: stack.range(0, w_bytes).unwrap(),
                ids: ids_dev.range(0, 32).unwrap(),
                x_q8: x_q8.range(0, q8_1_bytes(k, 1).unwrap()).unwrap(),
                x_per_slot: false,
                y: y.range(0, 8 * rows * 4).unwrap(),
                y_slot_stride: rows,
                k,
                rows,
                n_expert,
                n_used: 8,
                glu_gate: None,
            },
        )
        .unwrap();
        stream.synchronize().unwrap();
        testkit::read_bytes(ctx, &y, 8 * rows * 4)
    }

    fn quantized_row(
        ctx: &CudaContext,
        stream: &DeviceStream,
        k: usize,
        rng: &mut testkit::Rng,
    ) -> DeviceBuffer {
        let x: Vec<f32> = (0..k).map(|_| rng.normal() as f32 * 0.05).collect();
        let x_dev = testkit::upload_f32(ctx, &x);
        let bytes = q8_1_bytes(k, 1).unwrap();
        let out = testkit::upload_filled(ctx, 0xAA, bytes);
        let call = QuantizeCall {
            x: x_dev.range(0, k * 4).unwrap(),
            y: out.range(0, bytes).unwrap(),
            k,
            ncols: 1,
        };
        ctx.quantize_q8_1(stream, call).unwrap();
        stream.synchronize().unwrap();
        out
    }

    #[test]
    fn a_zero_bank_gives_finite_zero_rows() {
        if !testkit::device_present("a_zero_bank_gives_finite_zero_rows") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let bank = ExpertBank::new(&ctx, REAL, 8).unwrap();
        let x = quantized_row(&ctx, &stream, 2048, &mut testkit::Rng::new(0xB4AC_0001));
        let rows = launch(
            &ctx,
            &stream,
            bank.gate().buffer(),
            (2048, 512),
            &[0, 1, 2, 3, 4, 5, 6, 7],
            8,
            &x,
        );
        assert!(
            rows.iter().all(|&b| b == 0),
            "a zero bank must give exact zeros"
        );
        assert_eq!(bank.gate().experts(), Some(8));
        assert_eq!(bank.slots(), 8);
        assert_eq!(bank.down().n_rows(), 8 * 2048);
    }

    #[test]
    fn a_filled_slot_matches_the_same_expert_in_a_full_stack_bitwise() {
        if !testkit::device_present("a_filled_slot_matches_the_same_expert_in_a_full_stack_bitwise")
        {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let mut rng = testkit::Rng::new(0xB4AC_0002);
        // A full stack of 16 random experts (gate and down), and a bank whose slot i holds
        // expert (3i + 1) % 16.
        let full_gate = reference::build_weight(QuantType::Q4K, 16 * 512, 2048, &mut rng);
        let full_down = reference::build_weight(QuantType::Q4K, 16 * 2048, 512, &mut rng);
        let gate_dev = testkit::upload_bytes(&ctx, &full_gate);
        let down_dev = testkit::upload_bytes(&ctx, &full_down);
        let bank = ExpertBank::new(&ctx, REAL, 8).unwrap();
        let picks: [usize; 8] = std::array::from_fn(|i| (3 * i + 1) % 16);
        for (slot, &expert) in picks.iter().enumerate() {
            let at = expert * SLICE;
            bank.fill(
                &stream,
                slot,
                &full_gate[at..at + SLICE],
                &full_gate[at..at + SLICE],
                &full_down[at..at + SLICE],
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let x_gate = quantized_row(&ctx, &stream, 2048, &mut rng);
        let x_down = quantized_row(&ctx, &stream, 512, &mut rng);
        let via_full_ids: [i32; 8] = picks.map(|e| e as i32);
        let via_bank_ids: [i32; 8] = std::array::from_fn(|i| i as i32);
        let want_gate = launch(
            &ctx,
            &stream,
            &gate_dev,
            (2048, 512),
            &via_full_ids,
            16,
            &x_gate,
        );
        let got_gate = launch(
            &ctx,
            &stream,
            bank.gate().buffer(),
            (2048, 512),
            &via_bank_ids,
            8,
            &x_gate,
        );
        assert_eq!(
            testkit::first_difference(&want_gate, &got_gate),
            None,
            "gate rows differ"
        );
        let want_down = launch(
            &ctx,
            &stream,
            &down_dev,
            (512, 2048),
            &via_full_ids,
            16,
            &x_down,
        );
        let got_down = launch(
            &ctx,
            &stream,
            bank.down().buffer(),
            (512, 2048),
            &via_bank_ids,
            8,
            &x_down,
        );
        assert_eq!(
            testkit::first_difference(&want_down, &got_down),
            None,
            "down rows differ"
        );
    }

    #[test]
    fn a_fill_touches_only_its_slot_and_refusals_copy_nothing() {
        if !testkit::device_present("a_fill_touches_only_its_slot_and_refusals_copy_nothing") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let bank = ExpertBank::new(&ctx, REAL, 8).unwrap();
        let total = 8 * SLICE;
        let (a, b, c) = (
            vec![0x11u8; SLICE],
            vec![0x22u8; SLICE],
            vec![0x33u8; SLICE],
        );
        // Refusals first: a wrong length and a slot out of range leave the bank all zero.
        assert!(bank.fill(&stream, 2, &a[..SLICE - 1], &b, &c).is_err());
        assert!(bank.fill(&stream, 8, &a, &b, &c).is_err());
        for stack in [bank.gate(), bank.up(), bank.down()] {
            assert!(
                testkit::read_bytes(&ctx, stack.buffer(), total)
                    .iter()
                    .all(|&x| x == 0)
            );
        }
        bank.fill(&stream, 2, &a, &b, &c).unwrap();
        stream.synchronize().unwrap();
        for (stack, byte) in [
            (bank.gate(), 0x11u8),
            (bank.up(), 0x22),
            (bank.down(), 0x33),
        ] {
            let bytes = testkit::read_bytes(&ctx, stack.buffer(), total);
            assert!(bytes[2 * SLICE..3 * SLICE].iter().all(|&x| x == byte));
            assert!(
                bytes[..2 * SLICE]
                    .iter()
                    .chain(&bytes[3 * SLICE..])
                    .all(|&x| x == 0)
            );
        }
    }

    /// 0 x Inf = NaN is the only way the dummy slot of a missed pick can poison a combine: a bank
    /// with only some slots filled must give finite rows from EVERY slot, filled or zero.
    #[test]
    fn a_partly_filled_bank_is_finite_in_every_slot() {
        if !testkit::device_present("a_partly_filled_bank_is_finite_in_every_slot") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let mut rng = testkit::Rng::new(0xB4AC_0004);
        let bank = ExpertBank::new(&ctx, REAL, 16).unwrap();
        let filled = [0usize, 3, 9];
        for &slot in &filled {
            let gate = reference::build_weight(QuantType::Q4K, 512, 2048, &mut rng);
            let up = reference::build_weight(QuantType::Q4K, 512, 2048, &mut rng);
            let down = reference::build_weight(QuantType::Q4K, 2048, 512, &mut rng);
            bank.fill(&stream, slot, &gate, &up, &down).unwrap();
        }
        stream.synchronize().unwrap();
        let x = quantized_row(&ctx, &stream, 2048, &mut rng);
        for first in [0i32, 8] {
            let ids: [i32; 8] = std::array::from_fn(|i| first + i as i32);
            let bytes = launch(
                &ctx,
                &stream,
                bank.gate().buffer(),
                (2048, 512),
                &ids,
                16,
                &x,
            );
            let (words, _) = bytes.as_chunks::<4>();
            for (pick, row) in words.chunks(512).enumerate() {
                let slot = first as usize + pick;
                let values: Vec<f32> = row.iter().map(|w| f32::from_le_bytes(*w)).collect();
                assert!(
                    values.iter().all(|v| v.is_finite()),
                    "slot {slot} gave a non-finite row"
                );
                let zero = values.iter().all(|v| *v == 0.0);
                assert_eq!(
                    zero,
                    !filled.contains(&slot),
                    "slot {slot}: only zero slots give zero rows"
                );
            }
        }
    }

    #[test]
    fn fill_ungated_queues_its_two_copies_and_blocks_on_none() {
        let source = include_str!("expert_bank.rs");
        let start = source
            .find("pub(crate) fn fill_ungated(")
            .expect("expert_bank.rs defines fill_ungated");
        let body = &source[start..];
        let end = body
            .find("\n    }\n")
            .expect("fill_ungated ends at its closing brace");
        let code: String = body[..end]
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect();
        assert_eq!(code.matches(".write_at_enqueue(").count(), 2, "{code}");
        assert_eq!(code.matches(".write_at(").count(), 0, "{code}");
    }

    #[test]
    fn ungated_bank_sizes_skip_gate_quant_and_save_one_third() {
        // Use a non-native gate quant in slot 0 to prove ungated paths never inspect it.
        let geom = ExpertBankGeometry {
            hidden: 768,
            inter: 4096,
            top_k: 8,
            quant: [GgufType::F64, GgufType::Mxfp4, GgufType::Mxfp4],
        };
        let slice = 4096 * (768 / 32) * 17;
        assert_eq!(geom.ungated_slice_bytes().unwrap(), [slice, slice]);
        assert!(geom.slice_bytes().is_err());
        assert_eq!(
            ExpertBank::bytes_for_ungated(geom, 512).unwrap(),
            2 * 512 * slice as u64
        );
        let full = ExpertBankGeometry {
            quant: [GgufType::Mxfp4; 3],
            ..geom
        };
        assert_eq!(
            ExpertBank::bytes_for(full, 512).unwrap()
                - ExpertBank::bytes_for_ungated(geom, 512).unwrap(),
            512 * slice as u64
        );
        // Equal-sum swapped quants must take independent per-stack maxima.
        let wide = ExpertBankGeometry::widest_ungated(
            geom,
            &[
                [GgufType::Q4K, GgufType::Q6K],
                [GgufType::Q6K, GgufType::Q4K],
            ],
        )
        .unwrap();
        assert_eq!(wide.quant, [GgufType::F32, GgufType::Q6K, GgufType::Q6K]);
        assert!(ExpertBankGeometry::widest_ungated(geom, &[]).is_err());
    }

    #[test]
    fn ungated_fill_touches_only_its_slot_and_roundtrips_stacks() {
        if !testkit::device_present("ungated_fill_touches_only_its_slot_and_roundtrips_stacks") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let geom = ExpertBankGeometry {
            hidden: 128,
            inter: 128,
            top_k: 4,
            quant: [GgufType::F64, GgufType::Mxfp4, GgufType::Mxfp4],
        };
        let slice = 128 * (128 / 32) * 17;
        let total = 4 * slice;
        let bank = ExpertBank::new_ungated(&ctx, geom, 4).unwrap();
        assert!(!bank.is_gated());
        assert!(bank.gate_opt().is_none());
        assert_eq!(bank.slice_bytes().unwrap(), [0, slice, slice]);
        assert_eq!(bank.ungated_slice_bytes().unwrap(), [slice, slice]);
        assert_eq!(bank.total_bytes(), (2 * total) as u64);

        let (up, down) = (vec![0x22u8; slice], vec![0x33u8; slice]);
        assert!(bank.fill(&stream, 0, &up, &up, &down).is_err());
        assert!(
            bank.fill_ungated(&stream, 1, &up[..slice - 1], &down)
                .is_err()
        );
        assert!(bank.fill_ungated(&stream, 4, &up, &down).is_err());
        bank.fill_ungated(&stream, 1, &up, &down).unwrap();
        stream.synchronize().unwrap();
        for (stack, byte) in [(bank.up(), 0x22u8), (bank.down(), 0x33u8)] {
            let bytes = testkit::read_bytes(&ctx, stack.buffer(), total);
            assert!(bytes[slice..2 * slice].iter().all(|&x| x == byte));
            assert!(
                bytes[..slice]
                    .iter()
                    .chain(&bytes[2 * slice..])
                    .all(|&x| x == 0)
            );
        }

        let stacks = bank.into_stacks_ungated().unwrap();
        let rebuilt = ExpertBank::from_stacks_ungated(stacks, 4, geom).unwrap();
        assert!(!rebuilt.is_gated());
        assert_eq!(rebuilt.total_bytes(), (2 * total) as u64);

        let gated = ExpertBank::new(&ctx, REAL, 8).unwrap();
        let dummy = vec![0u8; SLICE];
        assert!(gated.fill_ungated(&stream, 0, &dummy, &dummy).is_err());
        assert!(gated.into_stacks_ungated().is_err());
    }

    #[test]
    fn ungated_geometry_accepts_gsq_rco_mixed_quants_and_refuses_unsupported() {
        let base = ExpertBankGeometry {
            hidden: 512,
            inter: 256,
            top_k: 4,
            quant: [GgufType::F32, GgufType::Iq2Xxs, GgufType::Iq3S],
        };
        let cases = [
            ([GgufType::Iq1M, GgufType::Iq3S], [28_672, 56_320]),
            ([GgufType::Iq2Xxs, GgufType::Iq2S], [33_792, 41_984]),
            ([GgufType::Iq2Xs, GgufType::Iq3Xxs], [37_888, 50_176]),
            ([GgufType::Q20, GgufType::Iq4Xs], [36_864, 69_632]),
            ([GgufType::Q2K, GgufType::Iq4Nl], [43_008, 73_728]),
        ];
        for (pair, want) in cases {
            let geom = ExpertBankGeometry {
                quant: [GgufType::F32, pair[0], pair[1]],
                ..base
            };
            assert_eq!(geom.ungated_slice_bytes().unwrap(), want, "{pair:?}");
        }
        let pairs: Vec<[GgufType; 2]> = cases.iter().map(|&(pair, _)| pair).collect();
        let wide = ExpertBankGeometry::widest_ungated(base, &pairs).unwrap();
        assert_eq!(wide.quant, [GgufType::F32, GgufType::Q2K, GgufType::Iq4Nl]);
        assert_eq!(wide.ungated_slice_bytes().unwrap(), [43_008, 73_728]);

        let nvfp4_err = ExpertBankGeometry {
            quant: [GgufType::F32, GgufType::Nvfp4, GgufType::Iq3S],
            ..base
        }
        .ungated_slice_bytes()
        .expect_err("NVFP4 refused");
        assert!(
            matches!(&nvfp4_err, EngError::BadRequest(msg) if msg.contains("NVFP4")),
            "unexpected error: {nvfp4_err:?}"
        );
        let f32_err = ExpertBankGeometry {
            quant: [GgufType::F32, GgufType::Iq2Xs, GgufType::F32],
            ..base
        }
        .ungated_slice_bytes()
        .expect_err("F32 refused");
        assert!(
            matches!(&f32_err, EngError::BadRequest(msg) if msg.contains("F32")),
            "unexpected error: {f32_err:?}"
        );
    }
}
