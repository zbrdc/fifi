//! The load-time compile warm-up decision is pure, so it compiles and tests on Linux. The decoder
//! collects the weight facts of every layer and asks this module which programs the model needs.
//! For a model that cannot run compiled, the decoder refuses the load BEFORE the first token, never
//! in the middle of a request. The warm-up itself needs the Mac GPU and lives in `decoder.rs`.

use crate::EngError;
use crate::kernels::compile_key::{self, AttnPreBaked, DeltaBaked, MoeBaked};

/// Holds the facts of one packed weight of a compiled block for the load-time plan. These facts are
/// the scale dtype, the quantization, and whether the weight carries biases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WeightFacts {
    /// The scale dtype key (`compile_key::dtype_key`).
    pub(super) scale_key: u64,
    /// The quantization triple: mode, group, and bits. A mode without a group or bits stores -1 in
    /// each missing slot.
    pub(super) quant: [i32; 3],
    /// Whether the weight carries biases. A packed weight WITHOUT biases (an mxfp weight) has no
    /// compiled form. The seam would pass a null biases slot into a vector that mlx-c rejects.
    /// That rejection would make the adapter terminal at the first token that reaches the layer.
    /// Thus the plan refuses such a model at load instead.
    pub(super) biases: bool,
}

/// Holds the facts of one DeltaNet layer of the model: layer position and block constants. It also
/// holds the weight facts of qkv, z, b, a, out in the seam's order.
#[derive(Clone, Copy, Debug)]
pub(super) struct DeltaLayerFacts {
    /// The layer index in the decoder's layer list (the refusal text and the warm-up name it).
    pub(super) layer: usize,
    pub(super) hidden: u32,
    /// The eight checked dimensions of the block (`compile_key::checked_delta_dims`).
    pub(super) dims: [u32; 8],
    /// Holds 1 for a pre-recurrence middle that runs as the ONE `delta_middle` kernel
    /// (`Q36_FUSED_DECODE=1` with three taps, read at load). That case uses a different closure
    /// body, so it needs a different warm-up program.
    pub(super) fused: u32,
    /// `f32::to_bits(eps)`: the RMS norm epsilon of the block.
    pub(super) eps_bits: u32,
    /// The activation dtype key (`compile_key::dtype_key`).
    pub(super) act: u64,
    /// The weight facts, in the seam's order qkv, z, b, a, out.
    pub(super) weights: [WeightFacts; 5],
}

/// Holds the facts of one MoE layer of the model: layer position and block constants. It also
/// holds the weight facts of the shared gate, up, down weights and the gate, up, down expert stacks
/// in the seam's order.
#[derive(Clone, Copy, Debug)]
pub(super) struct MoeLayerFacts {
    pub(super) layer: usize,
    pub(super) hidden: u32,
    pub(super) experts: u32,
    pub(super) top_k: u32,
    /// Holds 1 for gates that renormalize over the selection, and 0 otherwise.
    pub(super) renorm: u32,
    /// The clamp bound of the expert ids, `experts - 1`.
    pub(super) clamp: u32,
    /// `f32::to_bits(eps)`: the RMS norm epsilon of the folded post-attention norm.
    pub(super) eps_bits: u32,
    /// The activation dtype key (`compile_key::dtype_key`).
    pub(super) act: u64,
    /// The weight facts, in the seam's order.
    pub(super) weights: [WeightFacts; 5],
}

/// Holds the facts of one attention layer of the model: layer position and baked constants of its
/// compiled pre-RoPE step. It also holds the weight facts of the q, k, v projections in the
/// seam's order.
#[derive(Clone, Copy, Debug)]
pub(super) struct AttnLayerFacts {
    /// The layer index in the decoder's layer list (the refusal text and the warm-up name it).
    pub(super) layer: usize,
    pub(super) hidden: u32,
    pub(super) heads: u32,
    pub(super) kv_heads: u32,
    pub(super) width: u32,
    /// `f32::to_bits(eps)`: the RMS norm epsilon of the q and k norms.
    pub(super) eps_bits: u32,
    /// The activation dtype key (`compile_key::dtype_key`).
    pub(super) act: u64,
    /// The weight facts, in the seam's order q, k, v, o (the last for the post-core closure).
    pub(super) weights: [WeightFacts; 4],
}

/// Which programs the load-time warm-up traces: one layer per DISTINCT cache key, because every
/// layer with the same constants replays the same compiled program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Warmup {
    /// One entry per distinct DeltaNet cache key: the first layer that holds it and the key.
    pub(super) delta: Vec<(usize, u64)>,
    /// One entry per distinct device-routed MoE cache key: the first layer and the key.
    pub(super) moe: Vec<(usize, u64)>,
    /// One entry per distinct attention pre-RoPE cache key: the first layer and the key.
    pub(super) attn: Vec<(usize, u64)>,
}

/// Refuses a packed weight without biases, naming the layer and the weight.
fn refuse_biasless<const N: usize>(
    block: &str,
    layer: usize,
    weights: &[WeightFacts; N],
    names: [&str; N],
) -> Result<(), EngError> {
    for (weight, name) in weights.iter().zip(names) {
        if !weight.biases {
            return Err(EngError::BadRequest(format!(
                "layer {layer}: the compiled {block} block needs packed weights with biases; \
                 the {name} weight has none"
            )));
        }
    }
    Ok(())
}

/// Performs the load-time compile admission over the WHOLE model. With `compile` off, nothing is
/// needed. With `compile` on, every DeltaNet layer compiles regardless of routing (its step ignores
/// the routing). Under that setting, every MoE layer compiles on the device-routed path alone. A
/// host-routed decoder runs its MoE through the uncompiled parity reference, so the plan skips the
/// MoE weights entirely there. The plan refuses any packed weight without biases in blocks
/// that compile. The model may need at most the adapter's configured budget of distinct programs.
/// Beyond that budget, the adapter cannot serve the model compiled. Thus the plan refuses the model
/// HERE at load instead of at the first token that reaches a new layer.
pub(super) fn model_warmup(
    limit: compile_key::ProgramLimit,
    compile: bool,
    device_routing: bool,
    delta: &[DeltaLayerFacts],
    moe: &[MoeLayerFacts],
    attn: &[AttnLayerFacts],
) -> Result<Warmup, EngError> {
    if !compile {
        return Ok(Warmup::default());
    }
    let mut delta_plan: Vec<(usize, u64)> = Vec::new();
    for facts in delta {
        refuse_biasless(
            "DeltaNet",
            facts.layer,
            &facts.weights,
            ["qkv", "z", "b", "a", "out"],
        )?;
        let baked = DeltaBaked {
            hidden: facts.hidden,
            dims: facts.dims,
            fused: facts.fused,
            eps_bits: facts.eps_bits,
            act: facts.act,
            scale_keys: facts.weights.each_ref().map(|weight| weight.scale_key),
            quant: facts.weights.each_ref().map(|weight| weight.quant),
        };
        let id = compile_key::delta_fun_id(&baked);
        if !delta_plan.iter().any(|&(_, seen)| seen == id) {
            delta_plan.push((facts.layer, id));
        }
    }
    let mut moe_plan: Vec<(usize, u64)> = Vec::new();
    if device_routing {
        for facts in moe {
            refuse_biasless(
                "MoE",
                facts.layer,
                &facts.weights,
                [
                    "shared gate",
                    "shared up",
                    "shared down",
                    "stacked gate/up",
                    "down stack",
                ],
            )?;
            let baked = MoeBaked {
                hidden: facts.hidden,
                experts: facts.experts,
                top_k: facts.top_k,
                renorm: facts.renorm,
                clamp: facts.clamp,
                act: facts.act,
                eps_bits: facts.eps_bits,
                scale_keys: facts.weights.each_ref().map(|weight| weight.scale_key),
                quant: facts.weights.each_ref().map(|weight| weight.quant),
            };
            let id = compile_key::moe_fun_id(&baked);
            if !moe_plan.iter().any(|&(_, seen)| seen == id) {
                moe_plan.push((facts.layer, id));
            }
        }
    }
    let mut attn_plan: Vec<(usize, u64)> = Vec::new();
    for facts in attn {
        refuse_biasless(
            "attention",
            facts.layer,
            &facts.weights,
            ["q", "k", "v", "o"],
        )?;
        let baked = AttnPreBaked {
            hidden: facts.hidden,
            heads: facts.heads,
            kv_heads: facts.kv_heads,
            width: facts.width,
            eps_bits: facts.eps_bits,
            act: facts.act,
            scale_keys: [
                facts.weights[0].scale_key,
                facts.weights[1].scale_key,
                facts.weights[2].scale_key,
            ],
            quant: [
                facts.weights[0].quant,
                facts.weights[1].quant,
                facts.weights[2].quant,
            ],
        };
        let id = compile_key::attn_pre_fun_id(&baked);
        if !attn_plan.iter().any(|&(_, seen)| seen == id) {
            attn_plan.push((facts.layer, id));
        }
    }
    // Every distinct attention constant set needs TWO programs (the pre-RoPE and post-core
    // closures); the post key's attention-core dtype is fixed per decoder (one cache form),
    // so it is one post program per set however the cache form is configured.
    let total = delta_plan.len() + moe_plan.len() + 2 * attn_plan.len();
    if total > limit.get() {
        return Err(EngError::BadRequest(format!(
            "the model needs {total} distinct compiled programs ({} delta, {} moe, {} attn); at \
             most {} fit one adapter",
            delta_plan.len(),
            moe_plan.len(),
            2 * attn_plan.len(),
            limit.get()
        )));
    }
    Ok(Warmup {
        delta: delta_plan,
        moe: moe_plan,
        attn: attn_plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Portable source pin for the native-only wiring; execution still needs the Mac gate.
    #[test]
    fn program_budget_native_wiring_is_before_warmup_and_shared_with_plan() {
        let start = include_str!("../start.rs");
        assert!(start.contains("compile_program_limit: settings.compile_program_limit,"));
        let executor = include_str!("executor.rs");
        let configure = executor
            .find("kernels.set_program_limit(rules.compile_program_limit)?;")
            .unwrap();
        let construct = executor
            .find("let mut decoder = ResidentDecoder::new_with_placement(")
            .unwrap();
        let warmup = executor.find("decoder.set_compile(true)?;").unwrap();
        assert!(configure < construct && construct < warmup);
        let wrapper = include_str!("../../../../kernels/mlx/mod.rs");
        assert!(wrapper.contains("self.context.set_program_limit(limit)"));
        assert!(wrapper.contains("self.context.program_limit()"));
        let native: String = include_str!("../../../../kernels/mlx/native.rs")
            .split_whitespace()
            .collect();
        assert!(native.contains(".programs.set_limit(limit)"));
        assert!(native.contains(".programs.limit()"));
        let decoder = include_str!("decoder.rs");
        assert_eq!(decoder.matches("self.kernels.program_limit(),").count(), 2);
    }

    fn model_warmup(
        compile: bool,
        device_routing: bool,
        delta: &[DeltaLayerFacts],
        moe: &[MoeLayerFacts],
        attn: &[AttnLayerFacts],
    ) -> Result<Warmup, EngError> {
        super::model_warmup(
            Default::default(),
            compile,
            device_routing,
            delta,
            moe,
            attn,
        )
    }

    #[test]
    fn explicit_program_budget_admits_above_eight_and_refuses_above_budget() {
        let delta: Vec<_> = (0..10)
            .map(|layer| {
                let mut facts = delta_layer(layer, 4);
                facts.eps_bits = (1e-5_f32 + layer as f32 * 1e-6).to_bits();
                facts
            })
            .collect();
        let limit = compile_key::ProgramLimit::new(9).unwrap();
        let plan = super::model_warmup(limit, true, true, &delta[..9], &[], &[]).unwrap();
        assert_eq!(plan.delta.len(), 9);
        // A duplicate at a full budget still needs no additional program.
        let mut repeated = delta[..9].to_vec();
        repeated.push(delta[0]);
        assert_eq!(
            super::model_warmup(limit, true, true, &repeated, &[], &[])
                .unwrap()
                .delta
                .len(),
            9
        );
        let error = super::model_warmup(limit, true, true, &delta, &[], &[]).unwrap_err();
        assert!(format!("{error:?}").contains("at most 9"));
        assert!(model_warmup(true, true, &delta[..9], &[], &[]).is_err());
    }
    use crate::kernels::compile_key::dtype_key;
    use crate::tensor::Dtype;

    /// An affine weight in groups of 64 at `bits` bits, with biases, like every weight of the
    /// real model at `bits = 4`.
    fn affine(bits: i32) -> WeightFacts {
        WeightFacts {
            scale_key: dtype_key(Dtype::F32),
            quant: [0, 64, bits],
            biases: true,
        }
    }

    fn delta_layer(layer: usize, bits: i32) -> DeltaLayerFacts {
        DeltaLayerFacts {
            layer,
            hidden: 2048,
            dims: [16, 128, 32, 128, 8192, 3, 2048, 4096],
            fused: 0,
            eps_bits: 1e-6f32.to_bits(),
            act: dtype_key(Dtype::F32),
            weights: [affine(bits); 5],
        }
    }

    fn moe_layer(layer: usize, bits: i32) -> MoeLayerFacts {
        MoeLayerFacts {
            layer,
            hidden: 2048,
            experts: 256,
            top_k: 8,
            renorm: 1,
            clamp: 255,
            act: dtype_key(Dtype::F32),
            weights: [affine(bits); 5],
            eps_bits: 1e-6f32.to_bits(),
        }
    }

    fn attn_layer(layer: usize, bits: i32) -> AttnLayerFacts {
        AttnLayerFacts {
            layer,
            hidden: 2048,
            heads: 32,
            kv_heads: 8,
            width: 128,
            eps_bits: 1e-6f32.to_bits(),
            act: dtype_key(Dtype::F32),
            weights: [affine(bits); 4],
        }
    }

    #[test]
    fn compile_off_needs_no_program_whatever_the_weights_hold() {
        // Five distinct ids and a biasless weight change nothing when the setting is off: no
        // compiled program exists, so the model needs none.
        let mut biasless_delta = delta_layer(0, 4);
        biasless_delta.weights[2].biases = false;
        let delta = [
            biasless_delta,
            delta_layer(1, 5),
            delta_layer(2, 6),
            delta_layer(3, 7),
        ];
        let mut biasless_moe = moe_layer(0, 4);
        biasless_moe.weights[4].biases = false;
        let moe = [biasless_moe, moe_layer(1, 4)];
        assert_eq!(
            model_warmup(false, true, &delta, &moe, &[attn_layer(0, 4)]).unwrap(),
            Warmup::default(),
            "an engine with compile off traces no block at load"
        );
    }

    #[test]
    fn a_uniform_model_needs_one_program_per_block_kind() {
        let delta = [delta_layer(0, 4), delta_layer(2, 4)];
        let moe = [
            moe_layer(0, 4),
            moe_layer(1, 4),
            moe_layer(2, 4),
            moe_layer(3, 4),
        ];
        let plan = model_warmup(true, true, &delta, &moe, &[attn_layer(0, 4)]).unwrap();
        assert_eq!(
            plan.delta.len(),
            1,
            "one delta program for the uniform model"
        );
        assert_eq!(plan.delta[0].0, 0, "the first DeltaNet layer");
        assert_eq!(plan.moe.len(), 1, "one moe program for the uniform model");
        assert_eq!(plan.moe[0].0, 0, "layer 0");
        assert_ne!(
            plan.delta[0].1, plan.moe[0].1,
            "the two block kinds hold distinct keys"
        );
    }

    #[test]
    fn per_layer_quantization_needs_one_program_per_distinct_constants() {
        // Two DeltaNet bit widths and two MoE bit widths: four distinct ids, one layer each.
        let delta = [delta_layer(0, 4), delta_layer(2, 8)];
        let moe = [moe_layer(0, 4), moe_layer(1, 8)];
        let plan = model_warmup(true, true, &delta, &moe, &[]).unwrap();
        assert_eq!(plan.delta.len(), 2, "two delta programs");
        assert_eq!(plan.moe.len(), 2, "two moe programs");
        assert_ne!(plan.delta[0].1, plan.delta[1].1, "the bit widths differ");
        // Three distinct ids when only the DeltaNet layers vary.
        let plan = model_warmup(
            true,
            true,
            &[delta_layer(0, 4), delta_layer(2, 8)],
            &[moe_layer(0, 4), moe_layer(1, 4)],
            &[],
        )
        .unwrap();
        assert_eq!(plan.delta.len() + plan.moe.len(), 3, "3 ids");
    }

    #[test]
    fn more_than_eight_distinct_programs_are_refused() {
        let delta = [delta_layer(0, 4), delta_layer(1, 5), delta_layer(2, 6)];
        let moe = [moe_layer(0, 4), moe_layer(1, 8)];
        // Eight programs pass (3 delta + 2 moe + one attention set counting pre + post):
        // the limit is exactly the program budget, and this is the oQ6 dense plan shape with
        // one attention set.
        let eight = model_warmup(true, true, &delta, &moe, &[attn_layer(0, 4)]).unwrap();
        assert_eq!(
            eight.delta.len() + eight.moe.len() + eight.attn.len(),
            6,
            "six plan entries = eight programs"
        );
        // A ninth program (the second attention set adds pre + post) exceeds it.
        let refused = model_warmup(
            true,
            true,
            &delta,
            &moe,
            &[attn_layer(0, 4), attn_layer(1, 8)],
        )
        .unwrap_err();
        let EngError::BadRequest(message) = refused else {
            panic!("the admission refusal is a BadRequest");
        };
        assert!(
            message.contains("needs 9 distinct compiled programs (3 delta, 2 moe, 4 attn)"),
            "the refusal names the count: {message}"
        );
        assert!(
            message.contains("at most 8"),
            "the refusal names the limit: {message}"
        );
    }

    #[test]
    fn a_biasless_weight_is_refused_with_the_layer_name() {
        let mut facts = delta_layer(3, 4);
        facts.weights[1].biases = false;
        let refused = model_warmup(true, true, &[facts], &[], &[attn_layer(0, 4)]).unwrap_err();
        let EngError::BadRequest(message) = refused else {
            panic!("the biasless refusal is a BadRequest");
        };
        assert!(
            message.contains("layer 3"),
            "the refusal names the layer: {message}"
        );
        assert!(
            message.contains("the z weight has none"),
            "the refusal names the weight: {message}"
        );
        // The MoE block refuses its own biasless weights on the device-routed path.
        let mut moe = moe_layer(5, 4);
        moe.weights[3].biases = false;
        let refused = model_warmup(true, true, &[], &[moe], &[]).unwrap_err();
        let EngError::BadRequest(message) = refused else {
            panic!("the biasless refusal is a BadRequest");
        };
        assert!(
            message.contains("layer 5") && message.contains("the stacked gate/up weight has none"),
            "the refusal names the layer and the weight: {message}"
        );
    }

    #[test]
    fn a_host_routed_decoder_warms_the_delta_blocks_only() {
        // The MoE block compiles only on the device-routed path, so the plan skips the MoE
        // weights entirely — even a biasless MoE stack is fine, because its compiled form never
        // runs — and warms the DeltaNet blocks, whose step ignores the routing.
        let mut biasless_moe = moe_layer(0, 4);
        biasless_moe.weights[0].biases = false;
        let plan = model_warmup(true, false, &[delta_layer(0, 4)], &[biasless_moe], &[]).unwrap();
        assert_eq!(plan.delta.len(), 1, "the DeltaNet blocks are warmed");
        assert!(plan.moe.is_empty(), "the host-routed MoE needs no program");
    }
    #[test]
    fn attention_layers_share_one_program_and_join_the_budget() {
        let delta = [delta_layer(0, 4)];
        let moe = [moe_layer(0, 4)];
        let attn = [attn_layer(0, 4), attn_layer(1, 4), attn_layer(2, 4)];
        let plan = model_warmup(true, true, &delta, &moe, &attn).unwrap();
        assert_eq!(
            plan.attn.len(),
            1,
            "one attention program for the uniform model"
        );
        assert_eq!(plan.attn[0].0, 0, "the first attention layer");
        assert_ne!(
            plan.attn[0].1, plan.delta[0].1,
            "distinct from the delta key"
        );
        // A biasless attention weight is refused with the layer name.
        let mut biasless = attn_layer(3, 4);
        biasless.weights[1].biases = false;
        let refused = model_warmup(true, true, &delta, &moe, &[biasless]).unwrap_err();
        let EngError::BadRequest(message) = refused else {
            panic!("the biasless refusal is a BadRequest");
        };
        assert!(
            message.contains("layer 3") && message.contains("the k weight has none"),
            "the refusal names the layer and the weight: {message}"
        );
    }

    #[test]
    fn attention_programs_count_against_the_limit() {
        // two delta quantizations + moe + three attention quantizations (pre + post each)
        // = nine programs: refused, and the attention sets count double in the message.
        let delta = [delta_layer(0, 4), delta_layer(1, 8)];
        let moe = [moe_layer(0, 4)];
        let attn = [attn_layer(0, 4), attn_layer(1, 8), attn_layer(2, 5)];
        let refused = model_warmup(true, true, &delta, &moe, &attn).unwrap_err();
        let EngError::BadRequest(message) = refused else {
            panic!("the limit refusal is a BadRequest");
        };
        assert!(
            message.contains("needs 9 distinct compiled programs (2 delta, 1 moe, 6 attn)"),
            "the refusal names all three kinds: {message}"
        );
    }
}
