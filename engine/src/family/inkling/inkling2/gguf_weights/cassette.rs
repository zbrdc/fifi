//! Runtime MoE expert-slot cassette backend for Inkling 2 Mini GGUF weights.
//!
//! Applies and reverts byte-range patches against the two packed expert stacks
//! (`ffn_gate_up_exps.weight` and `ffn_down_exps.weight`). Resident original CUDA
//! banks are updated in place after synchronizing, cache slots for modified experts
//! are invalidated, and cold/host reads consult `cassette_overrides`. Converted NVFP4
//! resident banks are refused before any transfer or host mutation.

use super::GgufTextWeights;
use crate::{
    EngError,
    family::step::cassette::{
        CassetteApplyOutcome, CassetteBackend, CassetteEntry, CassetteManifest, CassetteSelectOp,
        CassetteTargetMetadata, validate_manifest_against_target, validate_weight_entry,
    },
};

fn bad(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(msg.into())
}

fn parse_expert_tensor_name(name: &str) -> Result<(u32, usize, String), EngError> {
    let rest = name
        .strip_prefix("blk.")
        .ok_or_else(|| bad(format!("unsupported Inkling cassette tensor {name:?}")))?;
    let (layer_str, suffix) = rest
        .split_once('.')
        .ok_or_else(|| bad(format!("unsupported Inkling cassette tensor {name:?}")))?;
    if layer_str.is_empty()
        || !layer_str.bytes().all(|b| b.is_ascii_digit())
        || (layer_str.len() > 1 && layer_str.starts_with('0'))
    {
        return Err(bad(format!("invalid Inkling cassette layer in {name:?}")));
    }
    let layer = layer_str
        .parse::<u32>()
        .map_err(|_| bad(format!("invalid Inkling cassette layer in {name:?}")))?;
    let (part, native_suffix) = match suffix {
        "ffn_gate_up_exps.weight" => (0usize, "w13_weight"),
        "ffn_down_exps.weight" => (1usize, "w2_weight"),
        _ => {
            return Err(bad(format!(
                "unsupported Inkling cassette tensor {name:?}; expected ffn_gate_up_exps.weight or ffn_down_exps.weight"
            )));
        }
    };
    Ok((
        layer,
        part,
        format!("model.llm.layers.{layer}.mlp.experts.{native_suffix}"),
    ))
}

struct ResolvedEntry {
    layer: u32,
    part: usize,
    slot: usize,
    native_name: String,
    base_offset: usize,
    stride: usize,
}

pub(super) struct InklingGgufCassetteBackend<'a> {
    weights: &'a mut GgufTextWeights,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    synced: bool,
    invalidated: bool,
}

impl<'a> InklingGgufCassetteBackend<'a> {
    fn new(weights: &'a mut GgufTextWeights) -> Self {
        Self {
            weights,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            synced: false,
            invalidated: false,
        }
    }

    fn resolve_entry(
        &self,
        entry: &CassetteEntry,
        slice_len: usize,
    ) -> Result<ResolvedEntry, EngError> {
        let (layer, part, native_name) = parse_expert_tensor_name(&entry.tensor)?;
        if entry.layer != layer as usize {
            return Err(bad(format!(
                "Inkling cassette tensor {} layer mismatch: manifest says {}",
                entry.tensor, entry.layer
            )));
        }
        let (tensor, raw) = self
            .weights
            .tensor(&native_name)
            .map_err(|_| bad(format!("Inkling cassette tensor {native_name} not loaded")))?;
        if tensor.planes == 0 || !raw.len().is_multiple_of(tensor.planes) {
            return Err(bad(format!(
                "Inkling cassette tensor {native_name} has invalid expert layout"
            )));
        }
        if entry.slot >= tensor.planes {
            return Err(bad(format!(
                "Inkling cassette slot {} out of range for {native_name} (experts={})",
                entry.slot, tensor.planes
            )));
        }
        validate_weight_entry(entry, tensor.kind.name(), raw.len(), Some(tensor.planes))?;
        let stride = raw.len() / tensor.planes;
        if entry.byte_len != stride || slice_len != stride {
            return Err(bad(format!(
                "Inkling cassette entry {} byte_len {} does not match expert stride {stride} (buffer={slice_len})",
                entry.tensor, entry.byte_len
            )));
        }
        let slot_rel = entry
            .slot
            .checked_mul(stride)
            .ok_or_else(|| bad("Inkling cassette slot offset overflow"))?;
        let expected_abs = (tensor.bytes.start as u64)
            .checked_add(slot_rel as u64)
            .ok_or_else(|| bad("Inkling cassette file offset overflow"))?;
        if entry.abs_offset != expected_abs {
            return Err(bad(format!(
                "Inkling cassette tensor {} abs_offset mismatch: manifest says {}, engine expects {expected_abs}",
                entry.tensor, entry.abs_offset
            )));
        }
        Ok(ResolvedEntry {
            layer,
            part,
            slot: entry.slot,
            native_name,
            base_offset: slot_rel,
            stride,
        })
    }
}

impl CassetteBackend for InklingGgufCassetteBackend<'_> {
    fn validate_manifest(&self, manifest: &CassetteManifest) -> Result<(), EngError> {
        let target = CassetteTargetMetadata {
            arch: Some(self.weights.arch.to_owned()),
            expert_count: Some(self.weights.expert_count),
            source_file_size: Some(self.weights.mapping.as_ref().len() as u64),
        };
        validate_manifest_against_target(manifest, &target)?;
        for entry in &manifest.entries {
            let resolved = self.resolve_entry(entry, entry.byte_len)?;
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            if let Some(cuda) = self.weights.cuda.as_ref() {
                let id = crate::expert_tier::ExpertId {
                    layer: resolved.layer,
                    expert: resolved.slot as u32,
                };
                cuda.validate_cassette_slice(id, resolved.part, entry.byte_len)?;
            }
            #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
            let _ = resolved;
        }
        Ok(())
    }

    fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError> {
        let resolved = self.resolve_entry(entry, out.len())?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(cuda) = self.weights.cuda.as_ref() {
            let id = crate::expert_tier::ExpertId {
                layer: resolved.layer,
                expert: resolved.slot as u32,
            };
            if cuda.read_cassette_slice(id, resolved.part, &mut self.synced, out)? {
                return Ok(());
            }
        }
        if let Some(patched) =
            self.weights
                .cassette_overrides
                .get(&(resolved.layer, resolved.part, resolved.slot))
        {
            out.copy_from_slice(patched);
            return Ok(());
        }
        let (_, raw) = self.weights.tensor(&resolved.native_name)?;
        out.copy_from_slice(&raw[resolved.base_offset..][..resolved.stride]);
        Ok(())
    }

    fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
        let resolved = self.resolve_entry(entry, data.len())?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(cuda) = self.weights.cuda.as_ref() {
            let id = crate::expert_tier::ExpertId {
                layer: resolved.layer,
                expert: resolved.slot as u32,
            };
            let _ = cuda.write_cassette_slice(id, resolved.part, &mut self.synced, data)?;
        }
        let (_, raw) = self.weights.tensor(&resolved.native_name)?;
        let base_slice = &raw[resolved.base_offset..][..resolved.stride];
        let key = (resolved.layer, resolved.part, resolved.slot);
        if data == base_slice {
            self.weights.cassette_overrides.remove(&key);
        } else {
            self.weights.cassette_overrides.insert(key, data.to_vec());
        }
        Ok(())
    }

    fn invalidate_after_swap(&mut self) {
        self.invalidated = true;
    }
}

impl GgufTextWeights {
    pub(in crate::family::inkling::inkling2) fn apply_cassette_op(
        &mut self,
        op: &CassetteSelectOp,
    ) -> CassetteApplyOutcome {
        let mut backend = InklingGgufCassetteBackend::new(self);
        let mut outcome = op.execute_outcome(&mut backend);
        outcome.invalidated |= backend.invalidated;
        outcome
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    use sha2::{Digest, Sha256};

    use super::*;
    use crate::expert_tier::ExpertId;
    use crate::family::inkling::inkling2::gguf_weights::{Tensor, VectorOrder};
    use crate::family::mapped_file::MappedFile;
    use crate::family::step::cassette::{
        CASSETTE_SCHEMA_VERSION, CassetteBundle, CassetteRegistry,
    };
    use crate::weights::GgufType;

    fn sha256_hex(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn synthetic_weights() -> (tempfile::NamedTempFile, GgufTextWeights, Vec<f32>, Vec<f32>) {
        // 2 experts per stack:
        // w13_weight: [cols=2, rows=2, planes=2] => 8 f32 values (16 B per expert).
        // w2_weight:  [cols=1, rows=2, planes=2] => 4 f32 values (8 B per expert).
        let w13_vals = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let w2_vals = vec![0.5_f32, 1.5, 2.5, 3.5];
        let w13_raw = f32_bytes(&w13_vals);
        let w2_raw = f32_bytes(&w2_vals);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&w13_raw).unwrap();
        file.write_all(&w2_raw).unwrap();
        file.flush().unwrap();
        let total = (w13_raw.len() + w2_raw.len()) as u64;

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.llm.layers.0.mlp.experts.w13_weight".into(),
            Tensor {
                kind: GgufType::F32,
                bytes: 0..w13_raw.len(),
                columns: 2,
                rows: 2,
                planes: 2,
                vector_order: VectorOrder::Stored,
                decoded: None,
            },
        );
        tensors.insert(
            "model.llm.layers.0.mlp.experts.w2_weight".into(),
            Tensor {
                kind: GgufType::F32,
                bytes: w13_raw.len()..w13_raw.len() + w2_raw.len(),
                columns: 1,
                rows: 2,
                planes: 2,
                vector_order: VectorOrder::Stored,
                decoded: None,
            },
        );
        let weights = GgufTextWeights {
            mapping: MappedFile::open(file.path(), total).unwrap(),
            tensors,
            arch: "inkling2_loop",
            expert_count: 2,
            cassette_overrides: BTreeMap::new(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            cuda: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            ram: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            cold_nvme_backing: true,
        };
        (file, weights, w13_vals, w2_vals)
    }

    type BundleEntrySpec<'a> = (usize, usize, &'a str, &'a str, u64, Vec<u8>, Vec<u8>);

    fn make_bundle(
        arch: &str,
        expert_count: usize,
        source_file_size: u64,
        entries_spec: Vec<BundleEntrySpec<'_>>,
    ) -> CassetteBundle {
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for (layer, slot, tensor, tensor_type, abs_offset, orig, new_bytes) in entries_spec {
            let orig_off = payload.len() as u64;
            payload.extend_from_slice(&orig);
            let new_off = payload.len() as u64;
            payload.extend_from_slice(&new_bytes);
            entries.push(CassetteEntry {
                layer,
                slot,
                tensor: tensor.to_owned(),
                tensor_type: tensor_type.to_owned(),
                abs_offset,
                byte_len: orig.len(),
                orig_sha256: sha256_hex(&orig),
                new_sha256: sha256_hex(&new_bytes),
                orig_payload_offset: orig_off,
                new_payload_offset: new_off,
            });
        }
        let manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "patch".into(),
            arch: arch.into(),
            source_file_size,
            expert_count,
            payload_file: "patch.bin".into(),
            payload_bytes: payload.len() as u64,
            entries,
        };
        CassetteBundle::from_parts(manifest, payload).unwrap()
    }

    fn apply(
        weights: &mut GgufTextWeights,
        reg: &Arc<Mutex<CassetteRegistry>>,
        id: Option<&str>,
    ) -> CassetteApplyOutcome {
        let op = CassetteSelectOp {
            registry: Arc::clone(reg),
            target_id: id.map(str::to_owned),
        };
        weights.apply_cassette_op(&op)
    }

    #[test]
    fn inkling2_cassette_swaps_diverges_slot1_preserves_slot0_and_reverts_bit_exact() {
        let (_file, mut weights, w13_vals, w2_vals) = synthetic_weights();
        let file_size = weights.mapping.as_ref().len() as u64;
        let orig_w13_s1 = f32_bytes(&w13_vals[4..8]);
        let new_w13_s1 = f32_bytes(&[10.0, 20.0, 30.0, 40.0]);
        let orig_w2_s1 = f32_bytes(&w2_vals[2..4]);
        let new_w2_s1 = f32_bytes(&[9.0, 11.0]);

        let bundle = make_bundle(
            "inkling2_loop",
            2,
            file_size,
            vec![
                (
                    0,
                    1,
                    "blk.0.ffn_gate_up_exps.weight",
                    "F32",
                    16,
                    orig_w13_s1,
                    new_w13_s1,
                ),
                (
                    0,
                    1,
                    "blk.0.ffn_down_exps.weight",
                    "F32",
                    40,
                    orig_w2_s1,
                    new_w2_s1,
                ),
            ],
        );
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        reg.lock().unwrap().register("c1", bundle).unwrap();

        let e0 = ExpertId {
            layer: 0,
            expert: 0,
        };
        let e1 = ExpertId {
            layer: 0,
            expert: 1,
        };
        let base_s0_w13 = weights
            .expert("model.llm.layers.0.mlp.experts.w13_weight", e0, &[1.0, 2.0])
            .unwrap();
        let base_s1_w13 = weights
            .expert("model.llm.layers.0.mlp.experts.w13_weight", e1, &[1.0, 2.0])
            .unwrap();
        let base_s1_w2 = weights
            .expert("model.llm.layers.0.mlp.experts.w2_weight", e1, &[2.0])
            .unwrap();

        let on = apply(&mut weights, &reg, Some("c1"));
        assert!(on.result.is_ok(), "apply failed: {:?}", on.result);
        assert!(on.invalidated);
        assert!(on.active_after);
        assert_eq!(weights.cassette_overrides.len(), 2);

        let patched_s0_w13 = weights
            .expert("model.llm.layers.0.mlp.experts.w13_weight", e0, &[1.0, 2.0])
            .unwrap();
        let patched_s1_w13 = weights
            .expert("model.llm.layers.0.mlp.experts.w13_weight", e1, &[1.0, 2.0])
            .unwrap();
        let patched_s1_w2 = weights
            .expert("model.llm.layers.0.mlp.experts.w2_weight", e1, &[2.0])
            .unwrap();
        assert_eq!(patched_s0_w13, base_s0_w13);
        assert_ne!(patched_s1_w13, base_s1_w13);
        assert_eq!(patched_s1_w13, vec![50.0, 110.0]);
        assert_ne!(patched_s1_w2, base_s1_w2);
        assert_eq!(patched_s1_w2, vec![18.0, 22.0]);

        let off = apply(&mut weights, &reg, None);
        assert!(off.result.is_ok(), "revert failed: {:?}", off.result);
        assert!(off.invalidated);
        assert!(!off.active_after);
        assert!(weights.cassette_overrides.is_empty());

        let reverted_s1_w13 = weights
            .expert("model.llm.layers.0.mlp.experts.w13_weight", e1, &[1.0, 2.0])
            .unwrap();
        let reverted_s1_w2 = weights
            .expert("model.llm.layers.0.mlp.experts.w2_weight", e1, &[2.0])
            .unwrap();
        assert_eq!(
            reverted_s1_w13
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_s1_w13.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            reverted_s1_w2
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_s1_w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn inkling2_cassette_rejects_mismatched_target_tensor_dtype_and_offset() {
        let (_file, mut weights, w13_vals, _w2_vals) = synthetic_weights();
        let file_size = weights.mapping.as_ref().len() as u64;
        let orig_s1 = f32_bytes(&w13_vals[4..8]);
        let new_s1 = f32_bytes(&[9.0, 9.0, 9.0, 9.0]);

        let cases = [
            (
                "wrong_arch",
                make_bundle(
                    "qwen35moe",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_experts",
                make_bundle(
                    "inkling2_loop",
                    4,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_file_size",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size + 16,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "unknown_tensor",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_dtype",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F16",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_offset",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        0,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_layer_field",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        1,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "leading_zero_layer",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.00.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "plus_sign_layer",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.+0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1.clone(),
                        new_s1.clone(),
                    )],
                ),
            ),
            (
                "wrong_byte_len",
                make_bundle(
                    "inkling2_loop",
                    2,
                    file_size,
                    vec![(
                        0,
                        1,
                        "blk.0.ffn_gate_up_exps.weight",
                        "F32",
                        16,
                        orig_s1[..8].to_vec(),
                        new_s1[..8].to_vec(),
                    )],
                ),
            ),
        ];

        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        for (name, bundle) in cases {
            reg.lock().unwrap().register(name, bundle).unwrap();
            let outcome = apply(&mut weights, &reg, Some(name));
            assert!(
                matches!(outcome.result, Err(EngError::BadRequest(_))),
                "case {name} expected BadRequest, got {:?}",
                outcome.result
            );
            assert!(!outcome.invalidated, "case {name} must not invalidate");
            assert!(!outcome.active_after, "case {name} must remain inactive");
            assert!(weights.cassette_overrides.is_empty());
        }
        let bad_slot = CassetteEntry {
            layer: 0,
            slot: 2,
            tensor: "blk.0.ffn_gate_up_exps.weight".into(),
            tensor_type: "F32".into(),
            abs_offset: 32,
            byte_len: 16,
            orig_sha256: sha256_hex(&orig_s1),
            new_sha256: sha256_hex(&new_s1),
            orig_payload_offset: 0,
            new_payload_offset: 16,
        };
        let backend = InklingGgufCassetteBackend::new(&mut weights);
        assert!(matches!(
            backend.resolve_entry(&bad_slot, 16),
            Err(EngError::BadRequest(_))
        ));
    }
}
