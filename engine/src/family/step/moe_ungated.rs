//! Shared latent-routed and tiered ungated ReLU² MoE helpers for `LoopStep`.
//!
//! Covers cross-platform configuration validation, `LoopArena` scratch declarations, fail-closed
//! load validation for `Site::StaticHyper`, `Forward::DenseUngated`, and
//! `Forward::RoutedUngatedLatent`, and CUDA execution backed by [`UngatedExpertStore`].

#[cfg(feature = "native-cuda")]
use std::cell::RefCell;
#[cfg(feature = "native-cuda")]
use std::sync::Arc;

#[cfg(feature = "native-cuda")]
use super::expert_store_ungated::{UngatedExpertStore, UngatedScratch};
#[cfg(feature = "native-cuda")]
use super::ffn;
#[cfg(feature = "native-cuda")]
use super::moe::{self, SigmoidRule};
#[cfg(feature = "native-cuda")]
use super::recipe::{Forward, LatentUngatedNames, Layer, Site};
#[cfg(feature = "native-cuda")]
use super::rows::{Cuda as CudaDev, Device, Map, Out, Rows, StepIo};
#[cfg(feature = "native-cuda")]
use super::scratch::Alloc;
#[cfg(feature = "native-cuda")]
use super::site::StaticHyperSpec;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::block_ops::BlockOp;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::router::{RouterLogitsCall, RouterShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{DeviceBuffer, DeviceRange};

#[cfg(feature = "native-cuda")]
const F32: usize = size_of::<f32>();
#[cfg(feature = "native-cuda")]
const I32: usize = size_of::<i32>();

/// Configuration for `Forward::RoutedUngatedLatent` layers on shared `LoopStep`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LatentUngatedConfig {
    pub(crate) latent: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) shared_ff: usize,
    pub(crate) clamp: f32,
    pub(crate) eps: f32,
    pub(crate) router_bias_on_logits: bool,
    pub(crate) routed_scale: f32,
    pub(crate) stage_slots: usize,
    pub(crate) expert_inter: usize,
}

impl LatentUngatedConfig {
    /// Checks geometry, routing scalars, and scratch byte arithmetic without device calls.
    pub(crate) fn validate(&self, hidden: usize, max_rows: usize) -> Result<(), EngError> {
        if hidden == 0 || max_rows == 0 || self.latent == 0 || self.expert_inter == 0 {
            return Err(EngError::BadRequest(
                "latent ungated MoE requires positive hidden, max_rows, latent, and expert_inter"
                    .to_owned(),
            ));
        }
        if self.experts == 0 || self.top_k == 0 || self.top_k > self.experts {
            return Err(EngError::BadRequest(format!(
                "latent ungated MoE requires 1 <= top_k ({}) <= experts ({})",
                self.top_k, self.experts
            )));
        }
        if self.stage_slots == 0 {
            return Err(EngError::BadRequest(
                "latent ungated MoE requires stage_slots >= 1".to_owned(),
            ));
        }
        if !self.clamp.is_finite() || self.clamp <= 0.0 {
            return Err(EngError::BadRequest(
                "latent ungated MoE clamp must be finite and positive".to_owned(),
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(EngError::BadRequest(
                "latent ungated MoE eps must be finite and positive".to_owned(),
            ));
        }
        if !self.routed_scale.is_finite() {
            return Err(EngError::BadRequest(
                "latent ungated MoE routed_scale must be finite".to_owned(),
            ));
        }
        let check_bytes = |a: usize, b: usize, label: &str| {
            a.checked_mul(b)
                .and_then(|v| v.checked_mul(size_of::<f32>()))
                .ok_or_else(|| {
                    EngError::BadRequest(format!("latent ungated MoE {label} bytes overflow"))
                })
        };
        check_bytes(max_rows, self.latent, "latent")?;
        check_bytes(max_rows, self.experts, "router_logits")?;
        check_bytes(max_rows, self.top_k, "router_picks")?;
        check_bytes(self.top_k, self.expert_inter, "expert_up_out")?;
        check_bytes(self.top_k, self.latent, "expert_slot_out")?;
        if self.shared_ff > 0 {
            check_bytes(max_rows, self.shared_ff, "shared_up")?;
        }
        Ok(())
    }
}

/// Scratch dimensions for tiered ungated MoE layers inside the shared `LoopArena`.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopStepUngatedMoeDims {
    pub(crate) latent: Option<usize>,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) shared_ff: usize,
    pub(crate) expert_inter: usize,
    pub(crate) needs_shortcut: bool,
}

#[cfg(feature = "native-cuda")]
impl LoopStepUngatedMoeDims {
    /// Derives scratch dimensions from recipe layers and optional latent config/store.
    pub(crate) fn from_layers(
        layers: &[Layer],
        latent_cfg: Option<LatentUngatedConfig>,
        store: Option<&UngatedExpertStore>,
    ) -> Option<Self> {
        let has_latent = layers
            .iter()
            .any(|l| matches!(l.forward, Forward::RoutedUngatedLatent(_)));
        let needs_shortcut = layers
            .iter()
            .any(|l| l.forward.pre_mixer_shortcut().is_some());
        if let Some(cfg) = latent_cfg
            && has_latent
        {
            return Some(Self {
                latent: Some(cfg.latent),
                experts: cfg.experts,
                top_k: cfg.top_k,
                shared_ff: cfg.shared_ff,
                expert_inter: cfg.expert_inter,
                needs_shortcut,
            });
        }
        let has_plain = layers
            .iter()
            .any(|l| matches!(l.forward, Forward::RoutedUngated { .. }));
        if has_plain && let Some(s) = store {
            let scfg = s.config();
            return Some(Self {
                latent: None,
                experts: scfg.experts,
                top_k: scfg.top_k,
                shared_ff: 0,
                expert_inter: scfg.inter,
                needs_shortcut: false,
            });
        }
        None
    }

    pub(crate) fn validate(&self, hidden: usize) -> Result<(), EngError> {
        if hidden == 0 || self.experts == 0 || self.top_k == 0 || self.expert_inter == 0 {
            return Err(EngError::BadRequest(
                "ungated MoE scratch requires positive hidden, experts, top_k, and expert_inter"
                    .to_owned(),
            ));
        }
        if self.latent == Some(0) {
            return Err(EngError::BadRequest(
                "ungated MoE scratch latent width must be non-zero".to_owned(),
            ));
        }
        if self.needs_shortcut && self.latent.is_none() {
            return Err(EngError::BadRequest(
                "ungated MoE shortcut requires a latent ungated layer".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Phase-aliased `LoopArena` workspace for latent or plain tiered ungated MoE execution.
/// `shortcut` lives in phase `(0, 2)` so it survives the mixer phase. All other items live in
/// phase `(2, 2)` and alias mixer scratch.
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepUngatedMoeRows<B = DeviceBuffer> {
    pub(crate) shortcut: Option<B>,
    pub(crate) shortcut_q8: Option<B>,
    pub(crate) router_logits: B,
    pub(crate) router_ids: B,
    pub(crate) router_weights: B,
    pub(crate) latent: Option<B>,
    pub(crate) latent_q8: Option<B>,
    pub(crate) routed_out: B,
    pub(crate) routed_normed: Option<B>,
    pub(crate) routed_normed_q8: Option<B>,
    pub(crate) routed_up: Option<B>,
    pub(crate) shared_up: Option<B>,
    pub(crate) shared_act: Option<B>,
    pub(crate) shared_act_q8: Option<B>,
    pub(crate) shared_out: Option<B>,
    pub(crate) exp_up_out: B,
    pub(crate) exp_act: B,
    pub(crate) exp_down_q8: B,
    pub(crate) exp_slot_out: B,
    pub(crate) exp_row_out: B,
    pub(crate) exp_row_acc: B,
    pub(crate) exp_mapped_ids: B,
    pub(crate) exp_mapped_weights: B,
}

#[cfg(feature = "native-cuda")]
impl LoopStepUngatedMoeRows<DeviceBuffer> {
    fn expert_scratch(&self) -> UngatedScratch<'_> {
        UngatedScratch {
            up_out: &self.exp_up_out,
            act: &self.exp_act,
            down_q8: &self.exp_down_q8,
            slot_out: &self.exp_slot_out,
            row_out: &self.exp_row_out,
            row_acc: &self.exp_row_acc,
            mapped_ids: &self.exp_mapped_ids,
            mapped_weights: &self.exp_mapped_weights,
        }
    }
}

#[cfg(feature = "native-cuda")]
fn checked_q8(width: usize, rows: usize, label: &str) -> Result<usize, EngError> {
    q8_1_bytes(width, rows)
        .ok_or_else(|| EngError::BadRequest(format!("ungated MoE {label} q8_1 overflow")))
}

#[cfg(feature = "native-cuda")]
fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::BadRequest(format!("ungated MoE {label} elems overflow")))
}

/// Allocates phase-`(2, 2)` ungated MoE workspace buffers inside the shared `LoopArena`.
#[cfg(feature = "native-cuda")]
pub(crate) fn declare_ungated_moe_phase2<A: Alloc>(
    a: &A,
    d: LoopStepUngatedMoeDims,
    hidden: usize,
    rows: usize,
    shortcut: Option<A::Buf>,
) -> Result<LoopStepUngatedMoeRows<A::Buf>, EngError> {
    let expert_h = d.latent.unwrap_or(hidden);
    let shortcut_q8 = d
        .needs_shortcut
        .then(|| a.bytes(checked_q8(hidden, rows, "shortcut")?))
        .transpose()?;
    let (latent, latent_q8, routed_normed, routed_normed_q8, routed_up) =
        if let Some(lat) = d.latent {
            let lat_elems = checked_mul(rows, lat, "latent")?;
            let lat_q8 = checked_q8(lat, rows, "latent")?;
            (
                Some(a.floats(lat_elems)?),
                Some(a.bytes(lat_q8)?),
                Some(a.floats(lat_elems)?),
                Some(a.bytes(lat_q8)?),
                Some(a.floats(checked_mul(rows, hidden, "routed_up")?)?),
            )
        } else {
            (None, None, None, None, None)
        };
    let (shared_up, shared_act, shared_act_q8, shared_out) = if d.shared_ff > 0 {
        let sh_elems = checked_mul(rows, d.shared_ff, "shared")?;
        (
            Some(a.floats(sh_elems)?),
            Some(a.floats(sh_elems)?),
            Some(a.bytes(checked_q8(d.shared_ff, rows, "shared_act")?)?),
            Some(a.floats(checked_mul(rows, hidden, "shared_out")?)?),
        )
    } else {
        (None, None, None, None)
    };
    let exp_up_elems = checked_mul(d.top_k, d.expert_inter, "exp_up")?;
    Ok(LoopStepUngatedMoeRows {
        shortcut,
        shortcut_q8,
        router_logits: a.floats(checked_mul(rows, d.experts, "router_logits")?)?,
        router_ids: a.bytes(checked_mul(
            checked_mul(rows, d.top_k, "router_ids")?,
            I32,
            "ids_b",
        )?)?,
        router_weights: a.floats(checked_mul(rows, d.top_k, "router_weights")?)?,
        latent,
        latent_q8,
        routed_out: a.floats(checked_mul(rows, expert_h, "routed_out")?)?,
        routed_normed,
        routed_normed_q8,
        routed_up,
        shared_up,
        shared_act,
        shared_act_q8,
        shared_out,
        exp_up_out: a.floats(exp_up_elems)?,
        exp_act: a.floats(exp_up_elems)?,
        exp_down_q8: a.bytes(checked_q8(d.expert_inter, d.top_k, "exp_down")?)?,
        exp_slot_out: a.floats(checked_mul(d.top_k, expert_h, "exp_slot_out")?)?,
        exp_row_out: a.floats(expert_h)?,
        exp_row_acc: a.floats(expert_h)?,
        exp_mapped_ids: a.bytes(checked_mul(d.top_k, I32, "exp_mapped_ids")?)?,
        exp_mapped_weights: a.floats(d.top_k)?,
    })
}

#[cfg(feature = "native-cuda")]
fn check_raw_len(map: &Map<'_>, name: &str, want_bytes: usize) -> Result<(), EngError> {
    let got = map.raw(name)?.bytes();
    if got != want_bytes {
        return Err(EngError::Checkpoint(format!(
            "{}: tensor {name} has {got} bytes, expected {want_bytes}",
            map.family
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn check_native_shape(
    map: &Map<'_>,
    name: &str,
    want_rows: usize,
    want_cols: usize,
) -> Result<(), EngError> {
    let w = map.native(name)?;
    let (rows, cols) = (w.n_rows(), w.k());
    if rows != want_rows || cols != want_cols {
        return Err(EngError::Checkpoint(format!(
            "{}: tensor {name} has shape ({rows}, {cols}), expected ({want_rows}, {want_cols})",
            map.family
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn validate_static_hyper_layer(
    map: &Map<'_>,
    layer: &Layer,
    branches: usize,
    hidden: usize,
    prefill_rows: usize,
) -> Result<(), EngError> {
    let Site::StaticHyper { halves } = &layer.site else {
        return Ok(());
    };
    let mix_bytes = prefill_rows
        .checked_mul(branches)
        .and_then(|v| v.checked_mul(branches))
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::BadRequest("static-hyper mix bytes overflow".to_owned()))?;
    let write_bytes = prefill_rows
        .checked_mul(branches)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::BadRequest("static-hyper write bytes overflow".to_owned()))?;
    for [read_w, norm_w, mix_t, write_w] in halves.iter().flatten() {
        check_raw_len(map, read_w, branches * F32)?;
        check_raw_len(map, norm_w, hidden * F32)?;
        if map.raw(mix_t)?.bytes() < mix_bytes {
            return Err(EngError::Checkpoint(format!(
                "{}: static-hyper {mix_t} needs at least {mix_bytes} bytes for {prefill_rows} rows",
                map.family
            )));
        }
        if map.raw(write_w)?.bytes() < write_bytes {
            return Err(EngError::Checkpoint(format!(
                "{}: static-hyper {write_w} needs at least {write_bytes} bytes for {prefill_rows} rows",
                map.family
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn validate_latent_layer(
    map: &Map<'_>,
    names: &LatentUngatedNames,
    hidden: usize,
    cfg: LatentUngatedConfig,
    store: &UngatedExpertStore,
) -> Result<(), EngError> {
    let scfg = store.config();
    if names.store_slot >= store.layer_count() {
        return Err(EngError::BadRequest(format!(
            "{}: latent ungated store_slot {} >= store layer_count {}",
            map.family,
            names.store_slot,
            store.layer_count()
        )));
    }
    if scfg.hidden != cfg.latent
        || scfg.inter != cfg.expert_inter
        || scfg.experts != cfg.experts
        || scfg.top_k != cfg.top_k
        || (scfg.clamp - cfg.clamp).abs() > 1e-6
    {
        return Err(EngError::BadRequest(format!(
            "{}: UngatedExpertStore config does not match LatentUngatedConfig",
            map.family
        )));
    }
    check_raw_len(map, &names.router, cfg.experts * hidden * F32)?;
    check_raw_len(map, &names.bias, cfg.experts * F32)?;
    check_raw_len(map, &names.routed_norm, cfg.latent * F32)?;
    check_native_shape(map, &names.latent_down, cfg.latent, hidden)?;
    check_native_shape(map, &names.latent_up, hidden, cfg.latent)?;
    if let Some([sh_up, sh_down]) = &names.shared {
        if cfg.shared_ff == 0 {
            return Err(EngError::BadRequest(format!(
                "{}: latent ungated shared expert requires shared_ff > 0",
                map.family
            )));
        }
        check_native_shape(map, sh_up, cfg.shared_ff, hidden)?;
        check_native_shape(map, sh_down, hidden, cfg.shared_ff)?;
    }
    Ok(())
}

/// Single cohesive state owner on `LoopStep` for `Site::StaticHyper`, `Forward::RoutedUngatedLatent`,
/// and optional tiered [`UngatedExpertStore`] execution.
#[cfg(feature = "native-cuda")]
pub(crate) struct UngatedStepState {
    static_hyper: Option<StaticHyperSpec>,
    latent_cfg: Option<LatentUngatedConfig>,
    store: Option<RefCell<UngatedExpertStore>>,
    plain_slots: Vec<Option<usize>>,
}

#[cfg(feature = "native-cuda")]
impl UngatedStepState {
    /// Checks static-hyper and ungated MoE configuration, then returns state and scratch sizes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_and_validate(
        map: &Map<'_>,
        layers: &[Layer],
        hidden: usize,
        dense_ff: usize,
        streams: usize,
        prefill_rows: usize,
        static_hyper: Option<StaticHyperSpec>,
        latent_cfg: Option<LatentUngatedConfig>,
        store: Option<UngatedExpertStore>,
    ) -> Result<(Self, Option<LoopStepUngatedMoeDims>), EngError> {
        let plain_slots = validate_step(
            map,
            layers,
            hidden,
            dense_ff,
            streams,
            prefill_rows,
            static_hyper.as_ref(),
            latent_cfg,
            store.as_ref(),
        )?;
        let dims = LoopStepUngatedMoeDims::from_layers(layers, latent_cfg, store.as_ref());
        Ok((
            Self {
                static_hyper,
                latent_cfg,
                store: store.map(RefCell::new),
                plain_slots,
            },
            dims,
        ))
    }

    pub(crate) fn has_static_hyper(&self) -> bool {
        self.static_hyper.is_some()
    }

    pub(crate) fn has_store(&self) -> bool {
        self.store.is_some()
    }

    pub(crate) fn external_routed(&self, external_routed: bool) -> bool {
        external_routed || self.store.is_some()
    }

    pub(crate) fn static_hyper(&self) -> Option<&StaticHyperSpec> {
        self.static_hyper.as_ref()
    }

    pub(crate) fn store(&self) -> Option<&RefCell<UngatedExpertStore>> {
        self.store.as_ref()
    }

    pub(crate) fn store_slot_for_visit(&self, visit: usize, layers: &[Layer]) -> Option<usize> {
        match &layers.get(visit)?.forward {
            Forward::RoutedUngatedLatent(names) => Some(names.store_slot),
            Forward::RoutedUngated { .. } => self.plain_slots.get(visit).copied().flatten(),
            _ => None,
        }
    }

    pub(crate) fn has_plain_slot(&self, visit: usize) -> bool {
        self.store.is_some() && self.plain_slots.get(visit).copied().flatten().is_some()
    }

    /// Binds or rebinds the owned [`UngatedExpertStore`] onto `ledger` without double-adoption.
    pub(crate) fn bind_accounting_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        if let Some(store) = &self.store {
            let mut st = store.borrow_mut();
            let adopt = st
                .resource_ledger()
                .is_none_or(|cur| !Arc::ptr_eq(&cur, ledger));
            st.bind_resource_ledger(ledger, adopt);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_latent_opt(
        &self,
        io: &StepIo<'_>,
        names: &LatentUngatedNames,
        rows: Option<&LoopStepUngatedMoeRows>,
        normed_rows: Rows<'_>,
        hidden: usize,
        n: usize,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let (Some(cfg), Some(store), Some(u_rows)) = (self.latent_cfg, &self.store, rows) else {
            return Err(EngError::BadRequest(format!(
                "{}: latent ungated MoE is not configured",
                io.family
            )));
        };
        forward_latent_ungated_cuda(io, names, cfg, store, u_rows, normed_rows, hidden, n, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_plain(
        &self,
        io: &StepIo<'_>,
        visit: usize,
        router: &str,
        bias: Option<&str>,
        rule: SigmoidRule,
        shared: Option<(&[String; 2], moe::UngatedShared<'_>, &DeviceBuffer)>,
        rows: Option<&LoopStepUngatedMoeRows>,
        status: DeviceRange<'_>,
        normed_rows: Rows<'_>,
        n: usize,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let (Some(slot), Some(store), Some(u_rows)) = (
            self.plain_slots.get(visit).copied().flatten(),
            &self.store,
            rows,
        ) else {
            return Err(EngError::BadRequest(format!(
                "{}: plain ungated MoE store missing at visit {visit}",
                io.family
            )));
        };
        forward_plain_ungated_store_cuda(
            io,
            slot,
            router,
            bias,
            rule,
            shared,
            store,
            u_rows,
            status,
            normed_rows,
            n,
            out,
        )
    }
}

/// Checks `StepExtensions` fields for static-hyper and latent ungated MoE execution.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_extensions(
    family: &str,
    streams: usize,
    has_mixed: bool,
    has_gated: bool,
    has_ngram: bool,
    static_hyper: Option<&StaticHyperSpec>,
    latent: Option<LatentUngatedConfig>,
) -> Result<(), EngError> {
    if let Some(sh) = static_hyper {
        if has_mixed || has_gated || has_ngram {
            return Err(EngError::BadRequest(format!(
                "{family}: Site::StaticHyper cannot be combined with Site::Mixed, Site::Gated, or n-gram"
            )));
        }
        sh.validate(1)?;
        if streams != sh.branches {
            return Err(EngError::BadRequest(format!(
                "{family}: Site::StaticHyper requires {} streams, got {}",
                sh.branches, streams
            )));
        }
    }
    if let Some(cfg) = latent {
        cfg.validate(1, 1)?;
    }
    Ok(())
}

/// Checks `Site::StaticHyper`, `Forward::DenseUngated`, `Forward::RoutedUngatedLatent`, and
/// optional plain `Forward::RoutedUngated` store bindings at `LoopStep` open time.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_step(
    map: &Map<'_>,
    layers: &[Layer],
    hidden: usize,
    dense_ff: usize,
    streams: usize,
    prefill_rows: usize,
    static_hyper: Option<&StaticHyperSpec>,
    latent_cfg: Option<LatentUngatedConfig>,
    store: Option<&UngatedExpertStore>,
) -> Result<Vec<Option<usize>>, EngError> {
    let branches = if let Some(spec) = static_hyper {
        spec.validate(hidden)?;
        if streams != spec.branches {
            return Err(EngError::BadRequest(format!(
                "{}: Site::StaticHyper requires {} streams, got {}",
                map.family, spec.branches, streams
            )));
        }
        check_raw_len(map, &spec.head_read, spec.branches * F32)?;
        Some(spec.branches)
    } else {
        None
    };
    if let Some(cfg) = latent_cfg {
        cfg.validate(hidden, prefill_rows.max(1))?;
    }
    let mut plain_slots = vec![None; layers.len()];
    let mut next_plain_slot = 0usize;
    for (idx, layer) in layers.iter().enumerate() {
        if matches!(layer.site, Site::StaticHyper { .. }) {
            let Some(b) = branches else {
                return Err(EngError::BadRequest(format!(
                    "{}: Site::StaticHyper layer requires StepExtensions::static_hyper",
                    map.family
                )));
            };
            validate_static_hyper_layer(map, layer, b, hidden, prefill_rows.max(1))?;
        }
        match &layer.forward {
            Forward::DenseUngated { up, down, clamp } => {
                if dense_ff == 0 || !clamp.is_finite() || *clamp <= 0.0 {
                    return Err(EngError::BadRequest(format!(
                        "{}: Forward::DenseUngated requires dense_ff > 0 and finite positive clamp",
                        map.family
                    )));
                }
                check_native_shape(map, up, dense_ff, hidden)?;
                check_native_shape(map, down, hidden, dense_ff)?;
            }
            Forward::RoutedUngatedLatent(names) => {
                let (Some(cfg), Some(s)) = (latent_cfg, store) else {
                    return Err(EngError::BadRequest(format!(
                        "{}: Forward::RoutedUngatedLatent requires latent_ungated and ungated_expert_store",
                        map.family
                    )));
                };
                validate_latent_layer_with_branches(map, layer, names, hidden, cfg, s, branches)?;
            }
            Forward::RoutedUngated {
                router,
                bias,
                shared,
                ..
            } if latent_cfg.is_none() && store.is_some() => {
                let s = store.expect("checked");
                validate_plain_store_layer(
                    map,
                    idx,
                    next_plain_slot,
                    hidden,
                    router,
                    bias.as_deref(),
                    shared.as_ref(),
                    s,
                )?;
                plain_slots[idx] = Some(next_plain_slot);
                next_plain_slot += 1;
            }
            _ => {}
        }
    }
    Ok(plain_slots)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn validate_plain_store_layer(
    map: &Map<'_>,
    idx: usize,
    slot: usize,
    hidden: usize,
    router: &str,
    bias: Option<&str>,
    shared: Option<&[String; 2]>,
    store: &UngatedExpertStore,
) -> Result<(), EngError> {
    let scfg = store.config();
    if scfg.hidden != hidden
        || scfg.experts == 0
        || scfg.top_k == 0
        || scfg.top_k > scfg.experts
        || scfg.inter == 0
        || slot >= store.layer_count()
    {
        return Err(EngError::BadRequest(format!(
            "{}: plain ungated store mismatch at visit {idx}",
            map.family
        )));
    }
    let router_bytes = checked_mul(
        checked_mul(scfg.experts, hidden, "plain_router")?,
        F32,
        "plain_router_b",
    )?;
    check_raw_len(map, router, router_bytes)?;
    if let Some(b) = bias {
        check_raw_len(map, b, checked_mul(scfg.experts, F32, "plain_bias_b")?)?;
    }
    if let Some([sh_up, sh_down]) = shared {
        let up_w = map.native(sh_up)?;
        let down_w = map.native(sh_down)?;
        let inter = up_w.n_rows();
        if inter == 0 || up_w.k() != hidden || down_w.n_rows() != hidden || down_w.k() != inter {
            return Err(EngError::Checkpoint(format!(
                "{}: plain ungated shared expert mismatch at visit {idx}",
                map.family
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn validate_latent_layer_with_branches(
    map: &Map<'_>,
    layer: &Layer,
    names: &LatentUngatedNames,
    hidden: usize,
    cfg: LatentUngatedConfig,
    store: &UngatedExpertStore,
    branches: Option<usize>,
) -> Result<(), EngError> {
    validate_latent_layer(map, names, hidden, cfg, store)?;
    if let Some([s_read, s_norm]) = &names.shortcut {
        let Some(b) = branches else {
            return Err(EngError::BadRequest(format!(
                "{}: latent ungated shortcut requires Site::StaticHyper",
                map.family
            )));
        };
        if !matches!(layer.site, Site::StaticHyper { .. }) {
            return Err(EngError::BadRequest(format!(
                "{}: latent ungated shortcut requires Site::StaticHyper",
                map.family
            )));
        }
        check_raw_len(map, s_read, b * F32)?;
        check_raw_len(map, s_norm, hidden * F32)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn maybe_quantize(
    io: &StepIo<'_>,
    x_f32: &DeviceBuffer,
    x_q8: &DeviceBuffer,
    k: usize,
    n: usize,
) -> Result<(), EngError> {
    let f_bytes = checked_mul(checked_mul(n, k, "quantize")?, F32, "quantize_b")?;
    let q_bytes = checked_q8(k, n, "quantize")?;
    io.ctx.quantize_q8_1_rows(
        io.stream,
        QuantizeCall {
            x: x_f32.range(0, f_bytes)?,
            y: x_q8.range(0, q_bytes)?,
            k,
            ncols: n,
        },
    )
}

/// Runs one `Forward::RoutedUngatedLatent` layer via an attached [`UngatedExpertStore`].
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_latent_ungated_cuda(
    io: &StepIo<'_>,
    names: &LatentUngatedNames,
    cfg: LatentUngatedConfig,
    store: &RefCell<UngatedExpertStore>,
    rows: &LoopStepUngatedMoeRows,
    normed_rows: Rows<'_>,
    hidden: usize,
    n: usize,
    out: &DeviceBuffer,
) -> Result<(), EngError> {
    if n == 0 {
        return Ok(());
    }
    let n_hidden = checked_mul(n, hidden, "row")?;
    let row_bytes = checked_mul(n_hidden, F32, "row_b")?;
    let n_exp_bytes = checked_mul(checked_mul(n, cfg.experts, "logits")?, F32, "logits_b")?;
    let n_topk = checked_mul(n, cfg.top_k, "topk")?;
    let topk_i32_bytes = checked_mul(n_topk, I32, "topk_i32_b")?;
    let topk_f32_bytes = checked_mul(n_topk, F32, "topk_f32_b")?;
    let router_w_bytes = checked_mul(
        checked_mul(cfg.experts, hidden, "router_w")?,
        F32,
        "router_w_b",
    )?;
    let bias_bytes = checked_mul(cfg.experts, F32, "bias_b")?;
    let lat_norm_bytes = checked_mul(cfg.latent, F32, "lat_norm_b")?;
    let (route_f32, route_rows) = if names.shortcut.is_some() {
        let sc = rows.shortcut.as_ref().ok_or_else(|| {
            EngError::BadRequest(format!("{}: missing shortcut scratch", io.family))
        })?;
        let sc_q8 = rows.shortcut_q8.as_ref().ok_or_else(|| {
            EngError::BadRequest(format!("{}: missing shortcut q8 scratch", io.family))
        })?;
        let down_w = io.native(&names.latent_down)?;
        let r = Rows::both(sc_q8, sc);
        if io.reads_q8(down_w, r, n) {
            maybe_quantize(io, sc, sc_q8, hidden, n)?;
        }
        (sc, r)
    } else {
        let nf = normed_rows.f32.ok_or_else(|| {
            EngError::BadRequest(format!("{}: latent router needs f32 rows", io.family))
        })?;
        (nf, normed_rows)
    };
    io.ctx.router_logits_rows(
        io.stream,
        RouterLogitsCall {
            shape: RouterShape {
                m: n,
                hidden,
                n_expert: cfg.experts,
                top_k: cfg.top_k,
            },
            x: route_f32.range(0, row_bytes)?,
            w: io.raw(&names.router)?.slice(0, router_w_bytes)?,
            logits: rows.router_logits.range(0, n_exp_bytes)?,
        },
    )?;
    io.run(BlockOp::sigmoid_bias_route_rows(
        n,
        cfg.experts,
        cfg.top_k,
        cfg.router_bias_on_logits,
        cfg.routed_scale,
        rows.router_logits.range(0, n_exp_bytes)?,
        io.raw(&names.bias)?.slice(0, bias_bytes)?,
        rows.router_ids.range(0, topk_i32_bytes)?,
        rows.router_weights.range(0, topk_f32_bytes)?,
    )?)?;
    let lat = rows.latent.as_ref().expect("validated");
    let lat_q8 = rows.latent_q8.as_ref().expect("validated");
    let rn = rows.routed_normed.as_ref().expect("validated");
    let rn_q8 = rows.routed_normed_q8.as_ref().expect("validated");
    let up_buf = rows.routed_up.as_ref().expect("validated");

    io.project_into(
        io.native(&names.latent_down)?,
        route_rows,
        n,
        Out::packed(lat, n, cfg.latent)?,
    )?;
    // UngatedExpertStore always consumes q8_1 rows for matvec_expert_q.
    maybe_quantize(io, lat, lat_q8, cfg.latent, n)?;
    let expert_sc = rows.expert_scratch();
    store.borrow_mut().forward_layer(
        io,
        names.store_slot,
        Rows::both(lat_q8, lat),
        n,
        &rows.router_ids,
        &rows.router_weights,
        &expert_sc,
        &rows.routed_out,
    )?;
    let lat_bytes = checked_mul(n, cfg.latent, "latent")?
        .checked_mul(F32)
        .ok_or_else(|| EngError::BadRequest("ungated MoE latent bytes overflow".to_owned()))?;
    io.run(BlockOp::rms_plain_rows(
        n,
        cfg.latent,
        cfg.eps,
        rows.routed_out.range(0, lat_bytes)?,
        io.raw(&names.routed_norm)?.slice(0, lat_norm_bytes)?,
        rn.range(0, lat_bytes)?,
    )?)?;
    let rn_rows = Rows::both(rn_q8, rn);
    let up_w = io.native(&names.latent_up)?;
    if io.reads_q8(up_w, rn_rows, n) {
        maybe_quantize(io, rn, rn_q8, cfg.latent, n)?;
    }
    if let Some([sh_up, sh_down]) = &names.shared {
        io.project_into(up_w, rn_rows, n, Out::packed(up_buf, n, hidden)?)?;
        let sh_u = rows.shared_up.as_ref().expect("validated");
        let sh_a = rows.shared_act.as_ref().expect("validated");
        let sh_q = rows.shared_act_q8.as_ref().expect("validated");
        let sh_o = rows.shared_out.as_ref().expect("validated");
        ffn::ungated(
            io,
            io.native(sh_up)?,
            io.native(sh_down)?,
            normed_rows,
            n,
            cfg.clamp,
            sh_u,
            Rows::both(sh_q, sh_a),
            sh_o,
        )?;
        io.run(BlockOp::vec_add(
            n_hidden,
            sh_o.range(0, row_bytes)?,
            up_buf.range(0, row_bytes)?,
            out.range(0, row_bytes)?,
        )?)?;
    } else {
        io.project(up_w, rn_rows, out, n)?;
    }
    Ok(())
}

/// Runs a non-latent `Forward::RoutedUngated` layer through an attached [`UngatedExpertStore`].
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_plain_ungated_store_cuda(
    io: &StepIo<'_>,
    slot: usize,
    router: &str,
    bias: Option<&str>,
    rule: SigmoidRule,
    shared: Option<(&[String; 2], moe::UngatedShared<'_>, &DeviceBuffer)>,
    store: &RefCell<UngatedExpertStore>,
    rows: &LoopStepUngatedMoeRows,
    status: DeviceRange<'_>,
    normed_rows: Rows<'_>,
    n: usize,
    out: &DeviceBuffer,
) -> Result<(), EngError> {
    if n == 0 {
        return Ok(());
    }
    let scfg = store.borrow().config();
    let n_hidden = checked_mul(n, scfg.hidden, "plain_row")?;
    let row_bytes = checked_mul(n_hidden, F32, "plain_row_b")?;
    let n_exp_bytes = checked_mul(
        checked_mul(n, scfg.experts, "plain_logits")?,
        F32,
        "plain_logits_b",
    )?;
    let n_topk = checked_mul(n, scfg.top_k, "plain_topk")?;
    let topk_i32_bytes = checked_mul(n_topk, I32, "plain_topk_i32_b")?;
    let topk_f32_bytes = checked_mul(n_topk, F32, "plain_topk_f32_b")?;
    let x_f32 = normed_rows.f32.ok_or_else(|| {
        EngError::BadRequest(format!("{}: ungated MoE router needs f32 rows", io.family))
    })?;
    let shape = moe::RouteShape {
        m: n,
        hidden: scfg.hidden,
        n_expert: scfg.experts,
        top_k: scfg.top_k,
    };
    CudaDev::router_sigmoid(
        io,
        shape,
        CudaDev::buffer_range(x_f32, 0, row_bytes)?,
        io.raw(router)?,
        bias.map(|b| io.raw(b)).transpose()?,
        rule,
        CudaDev::buffer_range(&rows.router_logits, 0, n_exp_bytes)?,
        CudaDev::buffer_range(&rows.router_ids, 0, topk_i32_bytes)?,
        CudaDev::buffer_range(&rows.router_weights, 0, topk_f32_bytes)?,
        status,
    )?;
    // UngatedExpertStore always consumes q8_1 rows for matvec_expert_q.
    maybe_quantize(io, x_f32, normed_rows.q8, scfg.hidden, n)?;
    let expert_sc = rows.expert_scratch();
    store.borrow_mut().forward_layer(
        io,
        slot,
        normed_rows,
        n,
        &rows.router_ids,
        &rows.router_weights,
        &expert_sc,
        &rows.routed_out,
    )?;
    if let Some(([sh_up, sh_down], sh, sh_out)) = shared {
        // Store-backed plain layers share scfg.clamp across routed and shared experts.
        ffn::ungated(
            io,
            io.native(sh_up)?,
            io.native(sh_down)?,
            normed_rows,
            n,
            scfg.clamp,
            sh.up_out,
            Rows::both(sh.act_q8, sh.act_f32),
            sh_out,
        )?;
        io.run(BlockOp::vec_add(
            n_hidden,
            sh_out.range(0, row_bytes)?,
            rows.routed_out.range(0, row_bytes)?,
            out.range(0, row_bytes)?,
        )?)?;
    } else {
        io.ctx.copy_device_nonoverlapping(
            io.stream,
            rows.routed_out.range(0, row_bytes)?,
            out.range(0, row_bytes)?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_cfg() -> LatentUngatedConfig {
        LatentUngatedConfig {
            latent: 64,
            experts: 16,
            top_k: 4,
            shared_ff: 128,
            clamp: 7.0,
            eps: 1e-5,
            router_bias_on_logits: true,
            routed_scale: 1.0,
            stage_slots: 4,
            expert_inter: 128,
        }
    }

    #[test]
    fn latent_ungated_config_validation() {
        let base = valid_cfg();
        assert!(base.validate(128, 8).is_ok());
        assert!(
            LatentUngatedConfig {
                shared_ff: 0,
                ..base
            }
            .validate(128, 8)
            .is_ok()
        );
        for bad in [
            (base, 0, 8),
            (base, 128, 0),
            (LatentUngatedConfig { latent: 0, ..base }, 128, 8),
            (
                LatentUngatedConfig {
                    expert_inter: 0,
                    ..base
                },
                128,
                8,
            ),
            (LatentUngatedConfig { experts: 0, ..base }, 128, 8),
            (LatentUngatedConfig { top_k: 0, ..base }, 128, 8),
            (LatentUngatedConfig { top_k: 17, ..base }, 128, 8),
            (
                LatentUngatedConfig {
                    stage_slots: 0,
                    ..base
                },
                128,
                8,
            ),
            (LatentUngatedConfig { clamp: 0.0, ..base }, 128, 8),
            (
                LatentUngatedConfig {
                    clamp: -1.0,
                    ..base
                },
                128,
                8,
            ),
            (
                LatentUngatedConfig {
                    clamp: f32::NAN,
                    ..base
                },
                128,
                8,
            ),
            (LatentUngatedConfig { eps: 0.0, ..base }, 128, 8),
            (
                LatentUngatedConfig {
                    eps: f32::INFINITY,
                    ..base
                },
                128,
                8,
            ),
            (
                LatentUngatedConfig {
                    routed_scale: f32::NAN,
                    ..base
                },
                128,
                8,
            ),
            (
                LatentUngatedConfig {
                    latent: usize::MAX,
                    ..base
                },
                128,
                8,
            ),
        ] {
            assert!(bad.0.validate(bad.1, bad.2).is_err());
        }
    }
}
