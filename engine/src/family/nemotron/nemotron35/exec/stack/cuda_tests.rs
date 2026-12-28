use std::collections::HashMap;

use crate::{
    EngError,
    family::nemotron::nemotron35::{
        NemotronBlockKind, NemotronGeometry, NemotronMambaGeometry, NemotronMoeGeometry,
        admission::{
            self, ACTIVATION_WORKSPACE_BYTES,
            cuda::{CudaAdmission, CudaPlanInput, admit_cuda_plan},
        },
        exec::{
            ExpertIndex, ExpertProjection, NemotronExecSpec, NemotronStack, NemotronState,
            WeightSource,
        },
    },
    memory::MemoryPolicy,
    tensor::{Dtype, Tensor},
};

const ROOT: &str = "language_model.backbone.";

fn tensor(shape: &[u32], values: &[f32]) -> Tensor {
    Tensor::try_from_host(
        Dtype::F32,
        shape.to_vec(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .unwrap()
}

fn values(t: &Tensor) -> Vec<f32> {
    t.host_bytes()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn spec(blocks: Vec<NemotronBlockKind>) -> NemotronExecSpec {
    NemotronExecSpec::new(
        NemotronGeometry {
            hidden_size: 8,
            vocab_size: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            max_position_embeddings: 16,
            layer_norm_epsilon: 2.0,
        },
        NemotronMambaGeometry {
            groups: 1,
            state_size: 1,
            conv_kernel: 2,
            heads: 2,
            head_dim: 4,
            expand: 1,
            inner_size: 8,
            chunk_size: 1,
        },
        NemotronMoeGeometry {
            intermediate_size: 1,
            moe_intermediate_size: 1,
            latent_size: 2,
            shared_expert_intermediate_size: 1,
            routed_experts: 4,
            shared_experts: 1,
            experts_per_token: 1,
            n_group: 1,
            n_groups: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        },
        blocks,
    )
    .unwrap()
}

fn fixture_admission(source: &mut NonzeroMixedSource, spec: &NemotronExecSpec) -> CudaAdmission {
    fixture_admission_with_cache(source, spec, 0)
}

fn fixture_admission_with_cache(
    source: &mut NonzeroMixedSource,
    spec: &NemotronExecSpec,
    device_weight_cache_bytes: u64,
) -> CudaAdmission {
    let mut tensors: Vec<_> = source.dense.values().cloned().collect();
    for expert in [ExpertIndex::Routed(2), ExpertIndex::Shared] {
        for projection in [ExpertProjection::Up, ExpertProjection::Down] {
            tensors.push(source.expert(2, expert, projection).unwrap());
        }
    }
    let mut source_bytes = 0_u64;
    let mut largest = 0_u64;
    let mut max_shape = [0_u64; 2];
    for tensor in &tensors {
        let bytes = u64::try_from(tensor.host_bytes().unwrap().len()).unwrap();
        source_bytes = source_bytes.checked_add(bytes).unwrap();
        largest = largest.max(bytes);
        if let &[rows, columns] = tensor.shape() {
            max_shape[0] = max_shape[0].max(u64::from(rows));
            max_shape[1] = max_shape[1].max(u64::from(columns));
        }
    }
    let states = NemotronState::planned_bytes(spec, 12)
        .unwrap()
        .checked_mul(3)
        .unwrap();
    let copies = largest.checked_mul(2).unwrap();
    let host_base_bytes = ACTIVATION_WORKSPACE_BYTES
        .checked_add(source_bytes)
        .and_then(|bytes| bytes.checked_add(states))
        .and_then(|bytes| bytes.checked_add(copies))
        .and_then(|bytes| bytes.checked_add(device_weight_cache_bytes))
        .unwrap();
    admit_cuda_plan(
        CudaPlanInput {
            host_base_bytes,
            largest_tensor_bytes: largest,
            packed_pair_bytes: 0,
            max_shape,
            device_weight_cache_bytes,
        },
        MemoryPolicy::default_share(),
        admission::host_available_bytes().expect("measured host memory"),
    )
    .unwrap()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
struct NonzeroMixedSource {
    dense: HashMap<String, Tensor>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl NonzeroMixedSource {
    fn new() -> Self {
        let mut source = Self {
            dense: HashMap::new(),
        };
        source.put_matrix(
            "language_model.backbone.embeddings.weight",
            3,
            8,
            &[
                (0, 0, 1.0),
                (0, 1, 0.25),
                (1, 1, 1.0),
                (1, 2, 0.25),
                (2, 2, 1.0),
            ],
        );
        source.put_vector("language_model.backbone.norm_f.weight", &[1.0; 8]);
        source.put_matrix(
            "language_model.lm_head.weight",
            3,
            8,
            &[(0, 0, 0.5), (1, 1, 1.0), (2, 2, 0.75)],
        );

        for block in 0..3 {
            source.put_vector(&format!("{ROOT}layers.{block}.norm.weight"), &[1.0; 8]);
        }
        source.put_vector(&format!("{ROOT}layers.0.mixer.norm.weight"), &[1.0; 8]);
        let mut mamba_input = Vec::new();
        for index in 0..8 {
            mamba_input.push((index, index, 0.2));
            mamba_input.push((8 + index, index, 0.2));
        }
        mamba_input.extend([(16, 0, 0.2), (17, 1, 0.2), (18, 0, 0.1), (19, 1, 0.1)]);
        source.put_matrix(
            &format!("{ROOT}layers.0.mixer.in_proj.weight"),
            20,
            8,
            &mamba_input,
        );
        source.put_matrix(
            &format!("{ROOT}layers.0.mixer.out_proj.weight"),
            8,
            8,
            &(0..8).map(|index| (index, index, 0.1)).collect::<Vec<_>>(),
        );
        source.put(
            &format!("{ROOT}layers.0.mixer.conv1d.weight"),
            &[10, 1, 2],
            &(0..10).flat_map(|_| [0.25, 0.5]).collect::<Vec<_>>(),
        );
        source.put_vector(&format!("{ROOT}layers.0.mixer.conv1d.bias"), &[0.0; 10]);
        source.put_vector(&format!("{ROOT}layers.0.mixer.dt_bias"), &[0.1; 2]);
        source.put_vector(&format!("{ROOT}layers.0.mixer.A_log"), &[0.0; 2]);
        source.put_vector(&format!("{ROOT}layers.0.mixer.D"), &[0.1; 2]);

        source.put_matrix(
            &format!("{ROOT}layers.1.mixer.q_proj.weight"),
            8,
            8,
            &[(0, 0, 0.25), (4, 1, 0.25)],
        );
        source.put_matrix(
            &format!("{ROOT}layers.1.mixer.k_proj.weight"),
            4,
            8,
            &[(0, 0, 0.25), (1, 1, 0.25)],
        );
        source.put_matrix(
            &format!("{ROOT}layers.1.mixer.v_proj.weight"),
            4,
            8,
            &[(0, 0, 0.5), (1, 1, 0.5)],
        );
        source.put_matrix(
            &format!("{ROOT}layers.1.mixer.o_proj.weight"),
            8,
            8,
            &[(0, 0, 0.25), (1, 1, 0.25), (4, 4, 0.25)],
        );

        source.put_matrix(
            &format!("{ROOT}layers.2.mixer.gate.weight"),
            4,
            8,
            &[(0, 1, 0.1), (2, 0, 0.2)],
        );
        source.put_vector(
            &format!("{ROOT}layers.2.mixer.gate.e_score_correction_bias"),
            &[0.0, 0.0, 1.0, 0.0],
        );
        source.put_matrix(
            &format!("{ROOT}layers.2.mixer.fc1_latent_proj.weight"),
            2,
            8,
            &[(0, 0, 0.25), (1, 1, 0.25)],
        );
        source.put_matrix(
            &format!("{ROOT}layers.2.mixer.fc2_latent_proj.weight"),
            8,
            2,
            &[(0, 0, 0.25), (1, 1, 0.25), (2, 0, 0.1)],
        );
        source
    }

    fn put_matrix(
        &mut self,
        name: &str,
        rows: usize,
        columns: usize,
        entries: &[(usize, usize, f32)],
    ) {
        let mut data = vec![0.0; rows * columns];
        for &(row, column, value) in entries {
            data[row * columns + column] = value;
        }
        self.put(name, &[rows as u32, columns as u32], &data);
    }

    fn put_vector(&mut self, name: &str, values: &[f32]) {
        self.put(name, &[values.len() as u32], values);
    }

    fn put(&mut self, name: &str, shape: &[u32], values: &[f32]) {
        self.dense.insert(name.into(), tensor(shape, values));
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl WeightSource for NonzeroMixedSource {
    fn dense(&mut self, name: &str) -> Result<Tensor, EngError> {
        self.dense
            .get(name)
            .cloned()
            .ok_or_else(|| EngError::Checkpoint(format!("unknown text weight: {name}")))
    }

    fn expert(
        &mut self,
        layer: u32,
        expert: ExpertIndex,
        projection: ExpertProjection,
    ) -> Result<Tensor, EngError> {
        if layer != 2 {
            return Err(EngError::Checkpoint("unexpected expert layer".into()));
        }
        match (expert, projection) {
            (ExpertIndex::Routed(2), ExpertProjection::Up) => Ok(tensor(&[1, 2], &[0.25, 0.0])),
            (ExpertIndex::Routed(2), ExpertProjection::Down) => Ok(tensor(&[2, 1], &[0.25, 0.125])),
            (ExpertIndex::Shared, ExpertProjection::Up) => {
                Ok(tensor(&[1, 8], &[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            }
            (ExpertIndex::Shared, ExpertProjection::Down) => Ok(tensor(
                &[8, 1],
                &[0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )),
            _ => Err(EngError::Checkpoint("unselected expert requested".into())),
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_fixture_spec() -> NemotronExecSpec {
    spec(vec![
        NemotronBlockKind::Mamba,
        NemotronBlockKind::Attention,
        NemotronBlockKind::Moe,
    ])
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_device_present() -> bool {
    crate::kernels::cuda::device_present("cuda_stack_matches_cpu_across_prefill_and_decode")
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn assert_cuda_head(
    cpu: &NemotronStack<NonzeroMixedSource>,
    cuda: &NemotronStack<NonzeroMixedSource>,
) {
    let expected = cpu.logits().expect("the host arm keeps its row");
    assert!(
        cuda.logits().is_none(),
        "the CUDA arm returned a host vocabulary row"
    );
    let mut best = 0;
    for id in 1..expected.len() {
        if expected[id] > expected[best] {
            best = id;
        }
    }
    assert_eq!(cuda.last_prediction(), Some(best as u32));
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn assert_cuda_state(
    cpu: &NemotronStack<NonzeroMixedSource>,
    cuda: &NemotronStack<NonzeroMixedSource>,
) {
    assert_eq!(cuda.state().position(), cpu.state().position());
    assert_eq!(
        cuda.state().total_state_bytes(),
        cpu.state().total_state_bytes()
    );
    for block in [0, 1, 2] {
        match block {
            0 => {
                let (cpu_conv, cpu_ssm) = cpu.state().mamba_state(block).unwrap();
                let (cuda_conv, cuda_ssm) = cuda.state().mamba_state(block).unwrap();
                assert_eq!(cuda_conv.host_bytes(), cpu_conv.host_bytes());
                assert_eq!(cuda_ssm.host_bytes(), cpu_ssm.host_bytes());
            }
            1 => {
                let to_bytes = |row: Option<&[f32]>| {
                    row.unwrap()
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>()
                };
                assert_eq!(
                    to_bytes(cuda.attention_keys(block)),
                    to_bytes(cpu.attention_keys(block))
                );
            }
            2 => {}
            _ => unreachable!(),
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_stack_matches_cpu_across_prefill_and_decode() {
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let spec = cuda_fixture_spec();
    let mut cpu = NemotronStack::new(
        spec.clone(),
        NonzeroMixedSource::new(),
        NemotronState::new(&spec, 12).unwrap(),
    )
    .unwrap();
    let mut source = NonzeroMixedSource::new();
    let state = NemotronState::new(&spec, 12).unwrap();
    let admission = fixture_admission(&mut source, &spec);
    let mut cuda = NemotronStack::new_cuda(spec.clone(), source, state, admission).unwrap();

    cpu.prefill(&[0, 1]).unwrap();
    cuda.prefill(&[0, 1]).unwrap();
    assert_cuda_head(&cpu, &cuda);
    assert_cuda_state(&cpu, &cuda);
    assert!(
        values(cpu.state().mamba_state(0).unwrap().1)
            .iter()
            .any(|&value| value != 0.0)
    );
    assert!(
        cpu.attention_keys(1)
            .unwrap()
            .iter()
            .any(|&value| value != 0.0)
    );

    for _ in 0..3 {
        assert_eq!(cuda.next_token().unwrap(), cpu.next_token().unwrap());
        assert_cuda_head(&cpu, &cuda);
        assert_cuda_state(&cpu, &cuda);
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_shared_stack_parts_keep_independent_state_and_match_solo() {
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let base = cuda_stack();
    let mut part_a = base.new_part().unwrap();
    let mut part_b = base.new_part().unwrap();
    let mut cpu_a = cpu_stack();
    let mut cpu_b = cpu_stack();

    part_a.prefill(&[0, 1]).unwrap();
    cpu_a.prefill(&[0, 1]).unwrap();
    part_b.prefill(&[2, 0, 1]).unwrap();
    cpu_b.prefill(&[2, 0, 1]).unwrap();
    assert_cuda_head(&cpu_a, &part_a);
    assert_cuda_head(&cpu_b, &part_b);
    assert_cuda_state(&cpu_a, &part_a);
    assert_cuda_state(&cpu_b, &part_b);

    for _ in 0..3 {
        assert_eq!(part_a.next_token().unwrap(), cpu_a.next_token().unwrap());
        assert_cuda_head(&cpu_a, &part_a);
        assert_cuda_state(&cpu_a, &part_a);
        assert_eq!(part_b.next_token().unwrap(), cpu_b.next_token().unwrap());
        assert_cuda_head(&cpu_b, &part_b);
        assert_cuda_state(&cpu_b, &part_b);
    }

    part_a.swap_part(&mut part_b).unwrap();
    assert_cuda_head(&cpu_b, &part_a);
    assert_cuda_state(&cpu_b, &part_a);
    assert_cuda_head(&cpu_a, &part_b);
    assert_cuda_state(&cpu_a, &part_b);
    assert_eq!(part_a.next_token().unwrap(), cpu_b.next_token().unwrap());
    assert_eq!(part_b.next_token().unwrap(), cpu_a.next_token().unwrap());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn host_shared_parts_batch_matches_solo_stacks() {
    let base = cpu_stack();
    let mut part_a = base.new_part().unwrap();
    let mut part_b = base.new_part().unwrap();
    let mut part_c = base.new_part().unwrap();
    let mut solo_a = cpu_stack();
    let mut solo_b = cpu_stack();
    let mut solo_c = cpu_stack();
    part_a.set_greedy_head_only(true);
    solo_a.set_greedy_head_only(true);

    part_a.prefill(&[0, 1]).unwrap();
    solo_a.prefill(&[0, 1]).unwrap();
    part_b.prefill(&[2, 0, 1]).unwrap();
    solo_b.prefill(&[2, 0, 1]).unwrap();
    part_c.prefill(&[0]).unwrap();
    solo_c.prefill(&[0]).unwrap();

    let before_a = part_a.attention_keys(1).map(<[f32]>::to_vec);
    let err = NemotronStack::step_parts_deferred(
        &mut [&mut part_a, &mut part_b],
        &[0, 99],
        &[false, false],
        &[false; 2],
    )
    .unwrap_err();
    assert!(
        matches!(err, EngError::BadRequest(_) | EngError::Checkpoint(_)),
        "{err:?}"
    );
    assert_eq!(part_a.attention_keys(1), before_a.as_deref());
    assert_eq!(part_a.state().position(), 2);

    for round in 0..3 {
        let tokens = [
            part_a.last_prediction().unwrap(),
            part_b.last_prediction().unwrap(),
            part_c.last_prediction().unwrap(),
        ];
        let need = [round == 0, true, false];
        NemotronStack::step_parts_deferred(
            &mut [&mut part_a, &mut part_b, &mut part_c],
            &tokens,
            &need,
            &[false; 3],
        )
        .unwrap();
        let want_a = solo_a.step_for_decode(tokens[0], need[0]).unwrap();
        let want_b = solo_b.step_for_decode(tokens[1], need[1]).unwrap();
        let want_c = solo_c.step_for_decode(tokens[2], need[2]).unwrap();
        assert_eq!(part_a.last_prediction(), Some(want_a), "round {round} a");
        assert_eq!(part_b.last_prediction(), Some(want_b), "round {round} b");
        assert_eq!(part_c.last_prediction(), Some(want_c), "round {round} c");
        for (part, solo, label) in [
            (&part_a, &solo_a, "a"),
            (&part_b, &solo_b, "b"),
            (&part_c, &solo_c, "c"),
        ] {
            assert_eq!(part.state().position(), solo.state().position(), "{label}");
            assert_eq!(part.logits(), solo.logits(), "round {round} {label} logits");
            assert_eq!(part.attention_keys(1), solo.attention_keys(1));
            let (conv, ssm) = part.state().mamba_state(0).unwrap();
            let (want_conv, want_ssm) = solo.state().mamba_state(0).unwrap();
            assert_eq!(conv.host_bytes(), want_conv.host_bytes());
            assert_eq!(ssm.host_bytes(), want_ssm.host_bytes());
        }
    }
    assert_ne!(part_a.attention_keys(1), part_b.attention_keys(1));
    let mut too_many: Vec<_> = (0..9).map(|_| base.new_part().unwrap()).collect();
    let mut too_many_refs: Vec<_> = too_many.iter_mut().collect();
    let over =
        NemotronStack::step_parts_deferred(&mut too_many_refs, &[0; 9], &[false; 9], &[false; 9])
            .unwrap_err();
    assert!(
        matches!(over, EngError::BadRequest(_) | EngError::Checkpoint(_)),
        "{over:?}"
    );
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_shared_parts_batch_matches_solo_stacks() {
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let base = cuda_stack();
    let mut part_a = base.new_part().unwrap();
    let mut part_b = base.new_part().unwrap();
    let mut part_c = base.new_part().unwrap();
    let mut cpu_a = cpu_stack();
    let mut cpu_b = cpu_stack();
    let mut cpu_c = cpu_stack();
    part_a.prefill(&[0, 1]).unwrap();
    cpu_a.prefill(&[0, 1]).unwrap();
    part_b.prefill(&[2, 0, 1]).unwrap();
    cpu_b.prefill(&[2, 0, 1]).unwrap();
    part_c.prefill(&[0]).unwrap();
    cpu_c.prefill(&[0]).unwrap();
    assert_cuda_head(&cpu_a, &part_a);
    assert_cuda_head(&cpu_b, &part_b);
    assert_cuda_head(&cpu_c, &part_c);
    assert_cuda_state(&cpu_a, &part_a);
    assert_cuda_state(&cpu_b, &part_b);
    assert_cuda_state(&cpu_c, &part_c);

    for round in 0..3 {
        let tokens = [
            part_a.last_prediction().unwrap(),
            part_b.last_prediction().unwrap(),
            part_c.last_prediction().unwrap(),
        ];
        let need = match round {
            0 => [true, false, true],
            1 => [false, true, false],
            _ => [false, false, false],
        };
        NemotronStack::step_parts_deferred(
            &mut [&mut part_a, &mut part_b, &mut part_c],
            &tokens,
            &need,
            &[false; 3],
        )
        .unwrap();
        let want_a = cpu_a.step_for_decode(tokens[0], need[0]).unwrap();
        let want_b = cpu_b.step_for_decode(tokens[1], need[1]).unwrap();
        let want_c = cpu_c.step_for_decode(tokens[2], need[2]).unwrap();
        for (part, cpu, want, logits, label) in [
            (&part_a, &cpu_a, want_a, need[0], "a"),
            (&part_b, &cpu_b, want_b, need[1], "b"),
            (&part_c, &cpu_c, want_c, need[2], "c"),
        ] {
            assert_eq!(part.last_prediction(), Some(want), "round {round} {label}");
            if logits {
                assert_cuda_logits_parity(
                    &format!("round {round} {label} logits"),
                    part.logits().expect("logits requested"),
                    cpu.logits().expect("cpu logits"),
                );
                assert!(!part.has_head_hidden());
            } else {
                assert_cuda_head(cpu, part);
                assert!(part.has_head_hidden());
            }
            assert_cuda_state(cpu, part);
        }
    }
    assert_ne!(part_a.attention_keys(1), part_b.attention_keys(1));
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_stack() -> NemotronStack<NonzeroMixedSource> {
    let spec = cuda_fixture_spec();
    let mut source = NonzeroMixedSource::new();
    let state = NemotronState::new(&spec, 12).unwrap();
    let admission = fixture_admission(&mut source, &spec);
    NemotronStack::new_cuda(spec, source, state, admission).unwrap()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cpu_stack() -> NemotronStack<NonzeroMixedSource> {
    let spec = cuda_fixture_spec();
    let state = NemotronState::new(&spec, 12).unwrap();
    NemotronStack::new(spec, NonzeroMixedSource::new(), state).unwrap()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn test_generation() -> crate::family::executor::GenerationState {
    use crate::{
        family::executor::GenerationState,
        tokenizer::{IncrementalDecoder, Tokenizer},
    };
    let tokenizer = Tokenizer::from_bytes(
        br#"{"version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2},"unk_token":"a"}}"#,
    )
    .unwrap();
    GenerationState::new(IncrementalDecoder::new(&tokenizer))
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn test_generation_with_sampler(
    sampler: crate::family::sampler::Sampler,
) -> crate::family::executor::GenerationState {
    crate::family::executor::GenerationState::with_sampler(test_generation().decoder, sampler)
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn assert_cuda_logits_parity(label: &str, actual: &[f32], expected: &[f32]) {
    crate::test_parity::assert_non_trivial_finite(label, actual, 1e-4);
    let abs_diff = crate::test_parity::strict_max_abs_diff(actual, expected);
    assert!(abs_diff <= 1e-4, "{label}: max abs diff {abs_diff}");
    let rel_err = crate::test_parity::strict_max_rel_err(actual, expected, 1e-4);
    assert!(rel_err <= 1e-4, "{label}: max rel err {rel_err}");
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_executor_preserves_device_greedy_fast_path_and_matches_cpu() {
    use crate::family::executor::ExecutorOps;
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![2]).unwrap();
    cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
    let mut cpu_job = test_generation().with_max_tokens(3);
    let mut expected_batches = Vec::new();
    for _ in 0..3 {
        let batch = cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap();
        let done = batch.finish.is_some();
        expected_batches.push(batch);
        if done {
            break;
        }
    }
    let expected_first = expected_batches[0].tokens[0];

    let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cuda_stack(), vec![2]).unwrap();
    assert!(cuda_exec.enforces_output_constraints());
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    assert!(
        cuda_st.stack().logits().is_none(),
        "CUDA greedy prefill must keep full logits uncopied"
    );
    assert!(cuda_st.stack().has_head_hidden());
    assert_eq!(cuda_st.stack().last_prediction(), Some(expected_first));

    let mut cuda_job = test_generation().with_max_tokens(3);
    assert!(cuda_job.sampler.allows_device_greedy());
    for expected in &expected_batches {
        let batch = cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap();
        assert_eq!(&batch, expected);
        assert!(
            cuda_st.stack().logits().is_none(),
            "unconstrained device-greedy decode must avoid copying logits"
        );
        assert_eq!(cuda_job.sampler.first_top2_margin(), None);
    }
    assert_cuda_state(cpu_st.stack(), cuda_st.stack());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_executor_seeded_sampling_penalties_logprobs_capture_and_logit_parity() {
    use crate::family::executor::ExecutorOps;
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;
    use crate::family::sampler::{Sampler, SamplingParams};

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    // Raw logits parity across deferred prefill readback (`ensure_logits`) and decode (`step_for_decode(..., true)`).
    {
        let mut cpu = cpu_stack();
        let mut cuda = cuda_stack();
        cpu.prefill(&[0, 1]).unwrap();
        cuda.prefill(&[0, 1]).unwrap();
        assert!(cuda.logits().is_none());
        let cuda_l0 = cuda.ensure_logits().unwrap().to_vec();
        let cpu_l0 = cpu.logits().unwrap().to_vec();
        assert_cuda_logits_parity("prefill ensure_logits", &cuda_l0, &cpu_l0);
        let t0 = cuda.last_prediction().unwrap();
        assert_eq!(t0, cpu.last_prediction().unwrap());
        let p_cuda = cuda.step_for_decode(t0, true).unwrap();
        let p_cpu = cpu.step_for_decode(t0, true).unwrap();
        assert_eq!(p_cuda, p_cpu);
        assert_cuda_logits_parity(
            "decode step_for_decode logits",
            cuda.logits().unwrap(),
            cpu.logits().unwrap(),
        );
    }

    let params = SamplingParams::new(0.8, 0.9, 2)
        .unwrap()
        .with_penalties(0.25, 0.25)
        .unwrap()
        .with_extensions(0.05, 0.9, 1.15)
        .unwrap();
    let make_sampler = || {
        let mut s = Sampler::new(params, 42)
            .with_logit_bias(vec![(0, 1.5), (1, -0.5)])
            .unwrap()
            .with_logprobs(Some(2))
            .unwrap();
        let cap = s.arm_capture(8);
        (s, cap)
    };

    let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![2]).unwrap();
    cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
    let (cpu_s, cpu_cap) = make_sampler();
    let mut cpu_job = test_generation_with_sampler(cpu_s).with_max_tokens(3);
    let mut cpu_batches = Vec::new();
    for _ in 0..3 {
        let batch = cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap();
        let done = batch.finish.is_some();
        cpu_batches.push(batch);
        if done {
            break;
        }
    }

    let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cuda_stack(), vec![2]).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    let (cuda_s, cuda_cap) = make_sampler();
    let mut cuda_job = test_generation_with_sampler(cuda_s).with_max_tokens(3);
    for (idx, expected) in cpu_batches.iter().enumerate() {
        let batch = cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap();
        assert_eq!(&batch, expected, "sampled decode step {idx}");
    }

    assert_eq!(cuda_job.sampler.rng_state(), cpu_job.sampler.rng_state());
    let cuda_margin = cuda_job.sampler.first_top2_margin().unwrap();
    let cpu_margin = cpu_job.sampler.first_top2_margin().unwrap();
    assert_cuda_logits_parity("first_top2_margin", &[cuda_margin], &[cpu_margin]);

    let cuda_lp = cuda_job.sampler.take_logprobs();
    let cpu_lp = cpu_job.sampler.take_logprobs();
    assert_eq!(cuda_lp.len(), cpu_lp.len());
    for (c, r) in cuda_lp.iter().zip(&cpu_lp) {
        assert_eq!(c.token_id, r.token_id);
        assert_cuda_logits_parity("token logprob", &[c.logprob], &[r.logprob]);
    }
    let cuda_pos = &cuda_cap.lock().unwrap().positions;
    let cpu_pos = &cpu_cap.lock().unwrap().positions;
    assert_eq!(cuda_pos.len(), cpu_pos.len());
    for (c, r) in cuda_pos.iter().zip(cpu_pos) {
        assert_eq!(c.token, r.token);
        assert_eq!(c.rank, r.rank);
        assert_eq!(c.kept, r.kept);
        assert_eq!(c.greedy, r.greedy);
    }

    // Identical seed replays deterministically on reset session.
    cuda_exec.reset(&mut cuda_st).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    let (replay_s, _) = make_sampler();
    let mut replay_job = test_generation_with_sampler(replay_s).with_max_tokens(3);
    let mut replay_batches = Vec::new();
    for _ in 0..cpu_batches.len() {
        replay_batches.push(cuda_exec.decode(&mut cuda_st, &mut replay_job).unwrap());
    }
    assert_eq!(replay_batches, cpu_batches);
    assert_eq!(replay_job.sampler.rng_state(), cpu_job.sampler.rng_state());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_executor_enforces_lazy_grammar_min_tokens_and_negative_controls() {
    use crate::family::executor::ExecutorOps;
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;
    use crate::family::sampler::Sampler;
    use crate::tokenizer::{
        AllowedTokenSet, DecodeFinish, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
    };

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let g0 = {
        let mut cpu = cpu_stack();
        cpu.prefill(&[0, 1]).unwrap();
        cpu.last_prediction().unwrap()
    };
    let alt0 = (g0 + 1) % 3;
    let alt1 = (g0 + 2) % 3;

    // Cases (a), (b), (d) with eos = [alt1].
    {
        let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![alt1]).unwrap();
        let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cuda_stack(), vec![alt1]).unwrap();

        // (a) Immediate Constrained mask overrides unconstrained argmax g0 at step 0.
        cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
        assert!(cuda_st.stack().logits().is_none());
        let imm_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(3, alt1, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![alt0], vec![]),
        )
        .into_boxed();
        let mut imm_job =
            test_generation_with_sampler(Sampler::greedy().with_lazy_grammar(imm_ctrl));
        let b0 = cuda_exec.decode(&mut cuda_st, &mut imm_job).unwrap();
        assert_eq!(b0.tokens, [alt0]);
        assert!(cuda_st.stack().logits().is_some());
        assert!(imm_job.sampler.first_top2_margin().is_some());

        // (b) Pre-trigger greedy -> Constrained -> re-enter Unconstrained device greedy.
        cuda_exec.reset(&mut cuda_st).unwrap();
        cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
        cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
        let make_trig = || {
            let ctrl = LazyGrammarController::new(
                LazyGrammarConfig::new(3, alt1, vec![g0]).with_reenter(true),
                AllowedTokenSet::new(vec![alt0], vec![alt0]),
            )
            .into_boxed();
            test_generation_with_sampler(Sampler::greedy().with_lazy_grammar(ctrl))
                .with_max_tokens(3)
        };
        let mut cuda_trig = make_trig();
        let mut cpu_trig = make_trig();

        let s0 = cuda_exec.decode(&mut cuda_st, &mut cuda_trig).unwrap();
        assert_eq!(s0, cpu_exec.decode(&mut cpu_st, &mut cpu_trig).unwrap());
        assert_eq!(s0.tokens, [g0]);
        assert_eq!(
            cuda_trig.sampler.grammar_phase(),
            Some(&GrammarPhase::Constrained)
        );
        assert!(cuda_st.stack().logits().is_some());

        let s1 = cuda_exec.decode(&mut cuda_st, &mut cuda_trig).unwrap();
        assert_eq!(s1, cpu_exec.decode(&mut cpu_st, &mut cpu_trig).unwrap());
        assert_eq!(s1.tokens, [alt0]);
        assert_eq!(
            cuda_trig.sampler.grammar_phase(),
            Some(&GrammarPhase::Unconstrained)
        );
        assert!(
            cuda_st.stack().logits().is_none(),
            "reenter_after_span must restore device-greedy fast path"
        );
        assert!(cuda_st.stack().has_head_hidden());

        let s2 = cuda_exec.decode(&mut cuda_st, &mut cuda_trig).unwrap();
        assert_eq!(s2, cpu_exec.decode(&mut cpu_st, &mut cpu_trig).unwrap());

        // (d) Negative control: empty allowed set returns BadRequest, clears EOS ban, and resets cleanly.
        cuda_exec.reset(&mut cuda_st).unwrap();
        cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
        let empty_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(3, alt1, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut bad_job =
            test_generation_with_sampler(Sampler::greedy().with_lazy_grammar(empty_ctrl))
                .with_min_tokens(1);
        let err = cuda_exec.decode(&mut cuda_st, &mut bad_job).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        assert!(!bad_job.sampler.has_logits_modifiers());
        assert!(cuda_exec.history(&cuda_st).is_empty());
        assert_eq!(cuda_st.stack().state().position(), 0);
        assert!(cuda_st.stack().logits().is_none());
        assert!(!cuda_st.stack().has_head_hidden());
        assert_eq!(cuda_st.stack().last_prediction(), None);

        // Subsequent valid request runs cleanly on the reset CUDA session.
        cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
        assert_eq!(
            cuda_exec
                .decode(&mut cuda_st, &mut test_generation())
                .unwrap()
                .tokens,
            [g0]
        );
    }

    // (c) min_tokens bans EOS g0 on step 0, then releases back to device greedy once met.
    {
        let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![g0]).unwrap();
        let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cuda_stack(), vec![g0]).unwrap();
        cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
        cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
        let mut cpu_job = test_generation().with_min_tokens(1).with_max_tokens(2);
        let mut cuda_job = test_generation().with_min_tokens(1).with_max_tokens(2);
        let c0 = cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap();
        let r0 = cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap();
        assert_eq!(c0, r0);
        assert_ne!(c0.tokens[0], g0, "min_tokens must ban EOS on step 0");
        assert!(
            cuda_st.stack().logits().is_none(),
            "next step no longer bans EOS"
        );
        assert!(!cuda_job.sampler.has_logits_modifiers());
        let c1 = cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap();
        let r1 = cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap();
        assert_eq!(c1, r1);
        if c1.tokens[0] == g0 {
            assert_eq!(c1.finish, Some(DecodeFinish::Stop));
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_executor_cancellation_and_sampler_rollback_preserve_parity() {
    use crate::family::executor::ExecutorOps;
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::tokenizer::{
        AllowedTokenSet, DecodeBatch, DecodeFinish, LazyGrammarConfig, LazyGrammarController,
    };
    use std::sync::atomic::Ordering;

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let g0 = {
        let mut cpu = cpu_stack();
        cpu.prefill(&[0, 1]).unwrap();
        cpu.last_prediction().unwrap()
    };
    let alt0 = (g0 + 1) % 3;
    let eos_tok = (g0 + 2) % 3;

    let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cuda_stack(), vec![eos_tok]).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    let mut cancelled_job =
        test_generation_with_sampler(Sampler::new(SamplingParams::new(0.8, 0.9, 2).unwrap(), 7))
            .with_min_tokens(1)
            .with_max_tokens(2);
    cancelled_job.cancel.store(true, Ordering::SeqCst);
    let cancelled = cuda_exec.decode(&mut cuda_st, &mut cancelled_job).unwrap();
    assert_eq!(
        cancelled,
        DecodeBatch {
            tokens: vec![],
            text: String::new(),
            finish: Some(DecodeFinish::Cancelled),
        }
    );
    assert!(cuda_exec.history(&cuda_st).is_empty());
    assert_eq!(cuda_st.stack().state().position(), 0);
    assert!(cuda_st.stack().logits().is_none());
    assert!(!cuda_st.stack().has_head_hidden());
    assert_eq!(cuda_st.stack().last_prediction(), None);
    assert_eq!(cancelled_job.remaining_tokens(), Some(2));

    // Sampler checkpoint/rollback + snapshot restore + replay parity against fresh CPU oracle.
    let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![eos_tok]).unwrap();
    cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();

    let make_ctrl = || {
        LazyGrammarController::new(
            LazyGrammarConfig::new(3, eos_tok, vec![g0]).with_reenter(true),
            AllowedTokenSet::new(vec![alt0, eos_tok], vec![alt0]),
        )
        .into_boxed()
    };
    let mut sampler =
        Sampler::new(SamplingParams::new(0.8, 0.9, 2).unwrap(), 99).with_lazy_grammar(make_ctrl());
    let ckpt = sampler.checkpoint_state().unwrap();
    assert_eq!(ckpt, 1);
    let snap = cuda_st.stack_mut().export_state_snapshot().unwrap();
    let spec_logits = cuda_st.stack_mut().ensure_logits().unwrap().to_vec();
    let _spec_pick = sampler.sample(&spec_logits).unwrap();
    cuda_st.stack_mut().step(g0).unwrap();
    assert_eq!(cuda_st.stack().state().position(), 3);
    sampler.rollback_state(1).unwrap();
    cuda_st.stack_mut().import_state_snapshot(&snap).unwrap();
    assert_eq!(cuda_st.stack().state().position(), 2);
    assert!(!cuda_st.stack().has_head_hidden());
    assert!(cuda_st.stack().logits().is_none());
    assert_cuda_state(cpu_st.stack(), cuda_st.stack());

    cuda_exec.reset(&mut cuda_st).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    let mut cuda_job = test_generation_with_sampler(sampler).with_max_tokens(2);
    let mut cpu_job = test_generation_with_sampler(
        Sampler::new(SamplingParams::new(0.8, 0.9, 2).unwrap(), 99).with_lazy_grammar(make_ctrl()),
    )
    .with_max_tokens(2);
    for step_idx in 0..2 {
        assert_eq!(
            cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap(),
            cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap(),
            "post-rollback replay parity step {step_idx}"
        );
    }
    assert_eq!(cuda_job.sampler.rng_state(), cpu_job.sampler.rng_state());
    assert_eq!(
        cuda_job.sampler.grammar_state_digest(),
        cpu_job.sampler.grammar_state_digest()
    );
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_worker_production_path_enforces_constraints_and_sampling() {
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::sched::job::{Job, JobEvent};
    use crate::sched::worker::spawn_engine;
    use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let g0 = {
        let mut cpu = cpu_stack();
        cpu.prefill(&[0, 1]).unwrap();
        cpu.last_prediction().unwrap()
    };
    let alt0 = (g0 + 1) % 3;
    let eos_tok = (g0 + 2) % 3;

    let run_engine =
        |use_cuda: bool, make_gen: &dyn Fn() -> crate::family::executor::GenerationState| {
            let engine = spawn_engine(1, move |_| {
                let stack = if use_cuda { cuda_stack() } else { cpu_stack() };
                NemotronExecutor::new(stack, vec![eos_tok])
            })
            .unwrap();
            let (job, mut handle) = Job::new(vec![0, 1], make_gen()).unwrap();
            engine.handle().try_submit(job).unwrap();
            let mut tokens = Vec::new();
            let mut text = String::new();
            let mut usage = None;
            let mut started = false;
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    JobEvent::Started => {
                        started = true;
                        assert!(engine.handle().enforces_output_constraints());
                        assert_eq!(engine.handle().published_output_constraints(), Some(true));
                    }
                    JobEvent::Batch(batch) => {
                        tokens.extend(batch.tokens);
                        text.push_str(&batch.text);
                    }
                    JobEvent::Finished(value) => usage = Some(value),
                    JobEvent::Error(error) => panic!("job failed: {error:?}"),
                    JobEvent::Overloaded { message, .. } => panic!("job overloaded: {message}"),
                }
            }
            assert!(started);
            engine.shutdown();
            (tokens, text, usage.unwrap())
        };

    // (1) Unconstrained greedy through worker.
    let greedy_gen = || test_generation().with_max_tokens(2);
    let (cuda_tok, cuda_txt, cuda_usage) = run_engine(true, &greedy_gen);
    let (cpu_tok, cpu_txt, _) = run_engine(false, &greedy_gen);
    assert_eq!(cuda_tok, cpu_tok);
    assert_eq!(cuda_txt, cpu_txt);
    assert_eq!(cuda_usage.first_token_margin, None);

    // (2) Seeded sampling + penalties + logit_bias + extensions through worker.
    let sampled_gen = || {
        let params = SamplingParams::new(0.8, 0.9, 2)
            .unwrap()
            .with_penalties(0.25, 0.25)
            .unwrap()
            .with_extensions(0.05, 0.9, 1.15)
            .unwrap();
        let sampler = Sampler::new(params, 13)
            .with_logit_bias(vec![(0, 1.5), (1, -0.5)])
            .unwrap();
        test_generation_with_sampler(sampler).with_max_tokens(2)
    };
    let (cuda_tok, cuda_txt, cuda_usage) = run_engine(true, &sampled_gen);
    let (cpu_tok, cpu_txt, cpu_usage) = run_engine(false, &sampled_gen);
    assert_eq!(cuda_tok, cpu_tok);
    assert_eq!(cuda_txt, cpu_txt);
    assert!(cuda_usage.first_token_margin.is_some());
    assert_cuda_logits_parity(
        "worker sampled first_token_margin",
        &[cuda_usage.first_token_margin.unwrap()],
        &[cpu_usage.first_token_margin.unwrap()],
    );

    // (3) Immediate LazyGrammar constrained job through worker.
    let grammar_gen = || {
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(3, eos_tok, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![alt0, eos_tok], vec![alt0]),
        )
        .into_boxed();
        test_generation_with_sampler(Sampler::greedy().with_lazy_grammar(ctrl)).with_max_tokens(2)
    };
    let (cuda_tok, cuda_txt, cuda_usage) = run_engine(true, &grammar_gen);
    let (cpu_tok, cpu_txt, _) = run_engine(false, &grammar_gen);
    assert_eq!(cuda_tok[0], alt0);
    assert_eq!(cuda_tok, cpu_tok);
    assert_eq!(cuda_txt, cpu_txt);
    assert!(cuda_usage.first_token_margin.is_some());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_stack_score_step_compact_row_matches_logits_and_preserves_state() {
    use crate::family::{
        nemotron::nemotron35::stack_score::StackScoreStep, session::TokenStepper,
        step::stepper::compact_row_from_logits,
    };

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let mut cpu_stack = cpu_stack();
    let mut cpu_stepper = StackScoreStep(&mut cpu_stack);
    assert!(!cpu_stepper.supports_compact_scoring());
    assert!(cpu_stepper.compact_row(0, 1, 3).unwrap().is_none());

    let mut ref_cuda = cuda_stack();
    let mut compact_cuda = cuda_stack();
    ref_cuda.prefill(&[0]).unwrap();
    compact_cuda.prefill(&[0]).unwrap();

    let mut ref_stepper = StackScoreStep(&mut ref_cuda);
    let mut compact_stepper = StackScoreStep(&mut compact_cuda);
    assert!(compact_stepper.supports_compact_scoring());
    assert_eq!(compact_stepper.fed(), 1);
    assert!(matches!(
        compact_stepper.compact_row(1, 3, 3),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(compact_stepper.fed(), 1);

    let full_logits = ref_stepper.logits(1).unwrap();
    let want = compact_row_from_logits(&full_logits, 3, 3, 2).unwrap();
    let got = compact_stepper
        .compact_row(1, 2, 3)
        .unwrap()
        .expect("CUDA StackScoreStep produces compact row");
    crate::family::scoring::assert_compact_row_close(&got, &want);
    assert_eq!(compact_stepper.fed(), 2);
    assert!(compact_cuda.logits().is_none());
    assert!(compact_cuda.has_head_hidden());
    let materialized = compact_cuda.ensure_logits().unwrap().to_vec();
    assert_eq!(materialized, full_logits);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_executor_compact_score_matches_full_logits() {
    use crate::family::{
        executor::ExecutorOps, nemotron::nemotron35::executor::NemotronExecutor,
        scoring::ScoreRequest,
    };

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let req = ScoreRequest {
        prompt: vec![0, 1],
        continuation: vec![2, 0],
        top_n: 3,
        include_prompt_logprobs: false,
    };
    let (mut exec, mut sess) = NemotronExecutor::new(cuda_stack(), vec![2]).unwrap();
    let compact = exec.score(&mut sess, &req, &cancel).expect("compact score");
    let mut ref_stack = cuda_stack();
    let mut ref_stepper =
        crate::family::nemotron::nemotron35::stack_score::StackScoreStep(&mut ref_stack);
    let mut logits =
        crate::family::session::TokenStepper::logits(&mut ref_stepper, req.prompt[0]).unwrap();
    let mut ref_prompt = Vec::with_capacity(req.prompt.len() - 1);
    for (position, &token) in req.prompt.iter().enumerate().skip(1) {
        ref_prompt.push(
            crate::family::scoring::score_row(position, &logits, 3, token, req.top_n).unwrap(),
        );
        logits = crate::family::session::TokenStepper::logits(&mut ref_stepper, token).unwrap();
    }
    let mut reference = Vec::with_capacity(req.continuation.len());
    for (position, &token) in req.continuation.iter().enumerate() {
        reference.push(
            crate::family::scoring::score_row(position, &logits, 3, token, req.top_n).unwrap(),
        );
        if position + 1 < req.continuation.len() {
            logits = crate::family::session::TokenStepper::logits(&mut ref_stepper, token).unwrap();
        }
    }
    assert_eq!(compact.continuation.len(), 2);
    crate::family::scoring::assert_token_scores_close(&compact.continuation, &reference);

    let with_prompt = ScoreRequest {
        include_prompt_logprobs: true,
        ..req
    };
    let scored_prompt = exec
        .score(&mut sess, &with_prompt, &cancel)
        .expect("compact prompt score");
    assert_eq!(scored_prompt.prompt.len(), with_prompt.prompt.len());
    assert!(scored_prompt.prompt[0].is_none());
    let got_prompt: Vec<_> = scored_prompt.prompt[1..]
        .iter()
        .map(|row| row.clone().expect("prompt row"))
        .collect();
    crate::family::scoring::assert_token_scores_close(&got_prompt, &ref_prompt);
    crate::family::scoring::assert_token_scores_close(&scored_prompt.continuation, &reference);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_shortlist_decode_matches_cpu_with_lazy_grammar_and_eos_ban() {
    use crate::family::executor::ExecutorOps;
    use crate::family::nemotron::nemotron35::executor::NemotronExecutor;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }

    let g0 = {
        let mut cpu = cpu_stack();
        cpu.prefill(&[0, 1]).unwrap();
        cpu.last_prediction().unwrap()
    };
    let alt0 = (g0 + 1) % 3;
    let eos_tok = (g0 + 2) % 3;
    let params = SamplingParams::new(0.8, 1.0, 2).unwrap();

    // Cached-weight CUDA stack exercises linear_shortlist_sample_f32 (not pinned Ok(None)).
    let cached_cuda = || {
        let spec = cuda_fixture_spec();
        let mut source = NonzeroMixedSource::new();
        let state = NemotronState::new(&spec, 12).unwrap();
        let admission = fixture_admission_with_cache(&mut source, &spec, 1 << 20);
        NemotronStack::new_cuda(spec, source, state, admission).unwrap()
    };

    // 1. Direct deferred step + try_sample_shortlist parity & first_top2_margin.
    let (mut cuda_exec, mut cuda_st) = NemotronExecutor::new(cached_cuda(), vec![eos_tok]).unwrap();
    let (mut cpu_exec, mut cpu_st) = NemotronExecutor::new(cpu_stack(), vec![eos_tok]).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
    let mut cuda_job = test_generation_with_sampler(Sampler::new(params, 41))
        .with_max_tokens(3)
        .with_min_tokens(1);
    let mut cpu_job = test_generation_with_sampler(Sampler::new(params, 41))
        .with_max_tokens(3)
        .with_min_tokens(1);
    for step in 0..3 {
        let got = cuda_exec.decode(&mut cuda_st, &mut cuda_job).unwrap();
        let want = cpu_exec.decode(&mut cpu_st, &mut cpu_job).unwrap();
        assert_eq!(got, want, "shortlist decode step {step}");
        if step == 0 {
            assert!(cuda_st.stack().logits().is_none());
            assert!(cuda_st.stack().has_head_hidden());
        }
        if got.finish.is_some() {
            break;
        }
    }
    assert_eq!(cuda_job.sampler.rng_state(), cpu_job.sampler.rng_state());
    match (
        cuda_job.sampler.first_top2_margin(),
        cpu_job.sampler.first_top2_margin(),
    ) {
        (Some(got), Some(want)) => assert_cuda_logits_parity("first_top2_margin", &[got], &[want]),
        (got, want) => assert_eq!(got, want),
    }

    // 2. Lazy grammar: pre-trigger shortlist draw observes trigger token; active mask falls back.
    let make_ctrl = || {
        LazyGrammarController::new(
            LazyGrammarConfig::new(3, eos_tok, vec![g0]).with_reenter(true),
            AllowedTokenSet::new(vec![alt0, eos_tok], vec![alt0]),
        )
        .into_boxed()
    };
    cuda_exec.reset(&mut cuda_st).unwrap();
    cpu_exec.reset(&mut cpu_st).unwrap();
    cuda_exec.prefill(&mut cuda_st, &[0, 1]).unwrap();
    cpu_exec.prefill(&mut cpu_st, &[0, 1]).unwrap();
    let mut cuda_g =
        test_generation_with_sampler(Sampler::new(params, 99).with_lazy_grammar(make_ctrl()))
            .with_max_tokens(3);
    let mut cpu_g =
        test_generation_with_sampler(Sampler::new(params, 99).with_lazy_grammar(make_ctrl()))
            .with_max_tokens(3);
    for step in 0..3 {
        let got = cuda_exec.decode(&mut cuda_st, &mut cuda_g).unwrap();
        let want = cpu_exec.decode(&mut cpu_st, &mut cpu_g).unwrap();
        assert_eq!(got, want, "lazy grammar shortlist step {step}");
        if got.finish.is_some() {
            break;
        }
    }
    assert_eq!(cuda_g.sampler.rng_state(), cpu_g.sampler.rng_state());
    assert_eq!(
        cuda_g.sampler.grammar_state_digest(),
        cpu_g.sampler.grammar_state_digest()
    );
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_mamba_device_chain_matches_cpu_across_prefill_decode_and_parts() {
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let mut cpu = cpu_stack();
    let mut cuda = cuda_stack();
    cpu.prefill(&[0, 1]).unwrap();
    cuda.prefill(&[0, 1]).unwrap();
    assert_eq!(cuda.device_mamba_count(), 0);
    cuda.set_mamba_device_chain(true);
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    for _ in 0..3 {
        assert_eq!(cuda.next_token().unwrap(), cpu.next_token().unwrap());
        assert!(
            max_diff(
                cuda.attention_keys(1).unwrap(),
                cpu.attention_keys(1).unwrap()
            ) < 1e-4
        );
    }
    assert_eq!(cuda.device_mamba_count(), 3);
    // Export directly from dirty device mirror before flushing host tensors.
    let snap = cuda.export_state_snapshot().unwrap();
    let mut restored_cpu = cpu_stack();
    restored_cpu.import_state_snapshot(&snap).unwrap();
    let (rc, rs) = restored_cpu.state().mamba_state(0).unwrap();
    let (cc, cs) = cpu.state().mamba_state(0).unwrap();
    assert!(max_diff(&values(rc), &values(cc)) < 1e-4);
    assert!(max_diff(&values(rs), &values(cs)) < 1e-4);
    // Toggling off mid-session flushes dirty GPU state cleanly to host, and toggling back on
    // without reset() re-uploads the post-CPU state instead of reusing stale GPU buffers.
    cuda.set_mamba_device_chain(false);
    assert_eq!(cuda.next_token().unwrap(), cpu.next_token().unwrap());
    let (cc, cs) = cpu.state().mamba_state(0).unwrap();
    let (gc, gs) = cuda.state().mamba_state(0).unwrap();
    assert!(max_diff(&values(gc), &values(cc)) < 1e-4);
    assert!(max_diff(&values(gs), &values(cs)) < 1e-4);
    cuda.set_mamba_device_chain(true);
    let before_re = cuda.device_mamba_count();
    assert_eq!(cuda.next_token().unwrap(), cpu.next_token().unwrap());
    assert_eq!(cuda.device_mamba_count(), before_re + 1);
    let snap_re = cuda.export_state_snapshot().unwrap();
    let mut check_re = cpu_stack();
    check_re.import_state_snapshot(&snap_re).unwrap();
    let (rc, rs) = check_re.state().mamba_state(0).unwrap();
    let (cc, cs) = cpu.state().mamba_state(0).unwrap();
    assert!(max_diff(&values(rc), &values(cc)) < 1e-4);
    assert!(max_diff(&values(rs), &values(cs)) < 1e-4);
    // import_state_snapshot invalidates a dirty mirror so the next GPU step sees restored state.
    let mut fresh_cpu = cpu_stack();
    fresh_cpu.prefill(&[2]).unwrap();
    let fresh_snap = fresh_cpu.export_state_snapshot().unwrap();
    cuda.import_state_snapshot(&fresh_snap).unwrap();
    let next = fresh_cpu.last_prediction().unwrap();
    assert_eq!(cuda.step(next).unwrap(), fresh_cpu.step(next).unwrap());
    // Reset and chunked prefill with NEM35_DEVICE_CHAIN=1 match CPU.
    cuda.reset();
    cpu.reset();
    cuda.prefill_chunked(&[0, 1, 2], 2).unwrap();
    cpu.prefill(&[0, 1, 2]).unwrap();
    let snap_ch = cuda.export_state_snapshot().unwrap();
    let mut check_ch = cpu_stack();
    check_ch.import_state_snapshot(&snap_ch).unwrap();
    let (cc, cs) = cpu.state().mamba_state(0).unwrap();
    let (gc, gs) = check_ch.state().mamba_state(0).unwrap();
    assert!(max_diff(&values(gc), &values(cc)) < 1e-4);
    assert!(max_diff(&values(gs), &values(cs)) < 1e-4);
    // Independent parts + swap_part keep per-session device mirrors isolated.
    let mut part_a = cuda.new_part().unwrap();
    let mut part_b = cuda.new_part().unwrap();
    let mut cpu_a = cpu_stack();
    let mut cpu_b = cpu_stack();
    part_a.prefill(&[0, 1]).unwrap();
    cpu_a.prefill(&[0, 1]).unwrap();
    part_b.prefill(&[2, 0]).unwrap();
    cpu_b.prefill(&[2, 0]).unwrap();
    let before = cuda.device_mamba_count();
    NemotronStack::step_parts_deferred(
        &mut [&mut part_a, &mut part_b],
        &[1, 0],
        &[false, false],
        &[false; 2],
    )
    .unwrap();
    cpu_a.step_for_decode(1, false).unwrap();
    cpu_b.step_for_decode(0, false).unwrap();
    assert_eq!(cuda.device_mamba_count(), before + 2);
    // Export directly from dirty part mirrors without flushing host state first.
    let snap_a = part_a.export_state_snapshot().unwrap();
    let mut check_a = cpu_stack();
    check_a.import_state_snapshot(&snap_a).unwrap();
    let (_, want_a) = cpu_a.state().mamba_state(0).unwrap();
    let (_, got_a) = check_a.state().mamba_state(0).unwrap();
    assert!(max_diff(&values(got_a), &values(want_a)) < 1e-4);
    assert!(part_a.device_mamba.borrow().as_ref().unwrap().is_dirty());
    part_a.swap_part(&mut part_b).unwrap();
    for (part, solo) in [(&mut part_b, &cpu_a), (&mut part_a, &cpu_b)] {
        part.flush_mamba_for_test().unwrap();
        let (_, cs) = solo.state().mamba_state(0).unwrap();
        let (_, gs) = part.state().mamba_state(0).unwrap();
        assert!(max_diff(&values(gs), &values(cs)) < 1e-4);
    }
}

#[test]
fn cuda_executor_device_chain_accounts_mamba_mirror_in_live_ledger() {
    use crate::family::{
        executor::ExecutorOps,
        mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory, ResourceLedger},
        nemotron::nemotron35::executor::NemotronExecutor,
    };
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let stack = cuda_stack();
    let (mut executor, mut session_a) =
        NemotronExecutor::new_with_max_seqs(stack, vec![2], 2).expect("executor init");
    let ledger: std::sync::Arc<ResourceLedger> = executor
        .resource_ledger_arc()
        .expect("CUDA executor exposes resource ledger");
    let rec_bytes = || {
        ledger
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::RecurrentState,
            )
            .backed_bytes
    };
    assert_eq!(rec_bytes(), 0);

    // Primary session reserves mirror VRAM from the live device-sized ledger.
    session_a.stack_mut().set_mamba_device_chain(true);
    session_a.stack_mut().step(0).expect("session A step");
    let mirror_bytes = session_a
        .stack()
        .device_mamba
        .borrow()
        .as_ref()
        .expect("mirror allocated")
        .total_vram_bytes();
    assert!(mirror_bytes > 0);
    assert_eq!(rec_bytes(), mirror_bytes);

    // Forked session shares the ledger and owner ID without double-counting or leaking.
    let mut session_b = executor.new_session().expect("session B fork");
    session_b.stack_mut().set_mamba_device_chain(true);
    session_b.stack_mut().step(1).expect("session B step");
    assert_eq!(rec_bytes(), mirror_bytes * 2);

    drop(session_b);
    assert_eq!(rec_bytes(), mirror_bytes);
    drop(session_a);
    assert_eq!(rec_bytes(), 0);
}

#[test]
fn nemotron_executors_share_per_device_resource_ledger_and_adopt_weights() {
    use crate::family::{
        executor::ExecutorOps,
        mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory, ResourceLedger},
        nemotron::nemotron35::executor::NemotronExecutor,
    };
    let _gpu = super::gpu_test_lock();
    if !cuda_device_present() {
        return;
    }
    let spec_a = cuda_fixture_spec();
    let source_a = NonzeroMixedSource::new();
    let state_a = NemotronState::new(&spec_a, 12).unwrap();
    let packed_admission = admit_cuda_plan(
        CudaPlanInput {
            host_base_bytes: ACTIVATION_WORKSPACE_BYTES + (1 << 20),
            largest_tensor_bytes: 2048,
            packed_pair_bytes: 512,
            max_shape: [20, 32],
            device_weight_cache_bytes: 0,
        },
        MemoryPolicy::default_share(),
        admission::host_available_bytes().expect("measured host memory"),
    )
    .unwrap();
    let stack_a = NemotronStack::new_cuda(spec_a, source_a, state_a, packed_admission).unwrap();
    let f8_codes = [0x38u8; 16 * 32];
    let packed = [0x10u8; 16 * 32 / 2];
    let scale = [0x40u8; 16 * 32 / 16];
    let (pre_dense, pre_expert) = (f8_codes.len() as u64, (packed.len() + scale.len()) as u64);
    if let super::StackProjector::Cuda(cuda) = &mut *stack_a.shared.projector.borrow_mut() {
        cuda.ensure_f8_resident("pre_exec_f8", &f8_codes, 1.0, [16, 32], false)
            .expect("pre-bind f8 upload");
        cuda.load_resident_expert(77, &packed, &scale, 1.0, [16, 32])
            .expect("pre-bind expert upload");
    } else {
        panic!("expected CUDA projector");
    }
    let (exec_a, mut session_a) =
        NemotronExecutor::new_with_max_seqs(stack_a, vec![2], 1).expect("exec A init");
    let ledger_a: std::sync::Arc<ResourceLedger> = exec_a
        .resource_ledger_arc()
        .expect("exec A exposes resource ledger");
    let slot_dom = ledger_a.slot_domain(PhysicalMemoryDomain::DiscreteDevice);
    let backed = |cat| ledger_a.snapshot().category(slot_dom, cat).backed_bytes;
    assert_eq!(backed(ResourceCategory::DenseWeights), pre_dense);
    assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert);

    let stack_b = cuda_stack();
    let (exec_b, mut session_b) =
        NemotronExecutor::new_with_max_seqs(stack_b, vec![2], 1).expect("exec B init");
    let ledger_b: std::sync::Arc<ResourceLedger> = exec_b
        .resource_ledger_arc()
        .expect("exec B exposes resource ledger");
    assert!(
        std::sync::Arc::ptr_eq(&ledger_a, &ledger_b),
        "executors on the same CUDA device must share one ResourceLedger"
    );

    let ws_before = backed(ResourceCategory::ExecutionWorkspace);
    session_a.stack_mut().set_mamba_device_chain(true);
    session_a.stack_mut().step(0).expect("session A step");
    session_b.stack_mut().set_mamba_device_chain(true);
    session_b.stack_mut().step(1).expect("session B step");
    let mirror_a = session_a
        .stack()
        .device_mamba
        .borrow()
        .as_ref()
        .expect("mirror A")
        .total_vram_bytes();
    let mirror_b = session_b
        .stack()
        .device_mamba
        .borrow()
        .as_ref()
        .expect("mirror B")
        .total_vram_bytes();
    assert_eq!(
        backed(ResourceCategory::RecurrentState),
        mirror_a + mirror_b
    );
    assert!(
        backed(ResourceCategory::ExecutionWorkspace) > ws_before,
        "device mamba runner scratch buffers must be accounted as ExecutionWorkspace"
    );

    drop(session_b);
    drop(exec_b);
    assert_eq!(backed(ResourceCategory::RecurrentState), mirror_a);

    drop(session_a);
    drop(exec_a);
    assert_eq!(backed(ResourceCategory::DenseWeights), 0);
    assert_eq!(backed(ResourceCategory::ExpertWeights), 0);
    assert_eq!(backed(ResourceCategory::RecurrentState), 0);
    assert_eq!(backed(ResourceCategory::ExecutionWorkspace), ws_before);
}
