# Models

| `family` | Model | Apple Silicon | NVIDIA CUDA | Checkpoint |
| --- | --- | --- | --- | --- |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | **yes** (native Metal GGUF default-on on M4 Max, MLX elsewhere) | **yes** (GGUF) | Metal / CUDA GGUF: any valid conversion from `ggml-org/Qwen3.6-35B-A3B-GGUF`. In a directory the loader picks the largest file of the Qwen3.6 architecture. MLX: an Apple affine safetensors pack. A 24 GB card or a 36 GB Mac holds this 35B model only at about 4 bits per weight. CUDA refuses `exl3` for this family. |
| `inkling2_mini` | Inkling 2 Mini | **yes** (native Metal safetensors default-on on M4 Max `<= 256K`, MLX fallback & GGUF) | no (use `inkling2_loop`) | [Official mixed NVFP4/MXFP8 safetensors](../how-to/inkling.md) (`thinkingmachines/Inkling-2-Mini` rev `ed40e7da`), or text GGUF (`inkling2_loop` / `inkling2` layout on MLX). |
| `inkling2_loop` | Inkling 2 Mini | CPU | **yes** | Pinned safetensors release (`ed40e7da`) or text GGUF with `--config` (see [Run Inkling 2 Mini on CPU or CUDA](../how-to/inkling-loop.md)). |
| `raon1` | Raon-1-mini-preview, 28.8B total, 4.3B active (MLA + DeltaNet) | no | **yes** (qualified on Ampere+) | GGUF from `KRAFTON/Raon-1-mini-preview-gguf` (`general.architecture` = `raon1`). Reads embedded tokenizer and chat template from the GGUF header. A 24 GB card holds this 28.8B model only at about 4 bits per weight. |
| `gemma4` | Nemotron Bolt E4B | no | **yes** (Bolt E4B only) | Bolt E4B `Q8_0` GGUF or a K-quant conversion of it (`general.architecture` = `gemma4`). Other Gemma 4 checkpoints do not serve yet. |
| `mellum2_1` | JetBrains Mellum 2.1, 12B total, 2.5B active | **yes** (native Metal GGUF default-on on M4 Max `<= 32K`) | no | `Mellum-2.1-12B-A2.5B-Thinking-Q8_0.gguf` (`general.architecture` = `mellum`) via `--config` on `--features native-metal`. |
| `flint` | Flint, 39.8B total, 2.5B active | **yes** (MLX, native Metal GGUF default-on on M4 Max `<= 128K`) | **yes** (GGUF via shared `LoopStep` + automatic spillover) | MLX: an Apple affine safetensors pack of Flint (2 to 6 or 8 bits per weight, group size 64, INT8 embedding). The loader derives the bit width from the shard headers. GGUF (`general.architecture` = `flint`): any valid conversion, on CUDA or `--features native-metal`. |
| `muse_glimmer` | Muse Glimmer 1.0 / 1.5 30B dense (text) | **yes** (native Metal GGUF default-on on M4 Max `<= 262K`. `FIFI_MUSE_METAL=0` disables, `=1` opts in on other SKUs) | **yes** (GGUF, optional DFlash-2 sidecar) | A Muse Glimmer GGUF (`general.architecture` = `muse-glimmer`, 1.0 `reasoning_strength` and 1.5 `reasoning_effort` templates) with the pinned HF tokenizer directory in `tokenizer_dir`. An optional DFlash-2 sidecar GGUF is named by `FIFI_DFLASH2_GGUF` (legacy alias `FIFI_SENSENOVA_DFLASH2_GGUF`). A 24 GB card holds this 30B dense model only at about 4 bits per weight. Vision/video `mmproj` is not yet consumed. |
| `nemotron35` | Nemotron 3.5 Super, 120B total, 12B active | CPU reference | **yes** (device argmax fast path for greedy, shared `Sampler` + `LazyGrammar` on CUDA) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (revision `8a115b9d`). |
| `qwen3_8_flash_next` | Qwen3.8-Flash-Next (80B-A3B) | experimental (MLX) | opt-in (`FIFI_FLASH_NEXT_GGUF=1`) | GGUF checkpoint (`FIFI_FLASH_NEXT_GGUF=1` or `INFERENCE_FLASH_NEXT_GGUF_SERVE=1`) or MLX pack. EXL3 is not a supported weight format. |
| `sensenova` | SenseNova-Loop-9B (text) | CPU (`<= 4,096` ctx) | opt-in (`FIFI_SENSENOVA_CUDA=1`) | `sensenova/SenseNova-Loop-9B-GGUF` (`--family sensenova`). |
| `sensenova_decision` | SenseNova-Decision-4B (text decision model) | automatic (`>= 7.41 GB` free) | automatic (`>= 7.41 GB` free) | `sensenova/SenseNova-Decision-4B-GGUF` `model.gguf` (`general.architecture` = `qwen35`, `decision.type` = `sensenova-decision`). Serves `POST /v1/decision` and one-shot `fifisrv decision` (see [SenseNova-Decision](#sensenova-decision)). |
| `qwen3_8_27b_dense` | Qwen3.8-27B (dense) | in source tree (MLX) | no | Not qualified end to end. Single-sequence MLX only. |
| `minicpm5` | MiniCPM5 | no | **yes** (GGUF, implemented, not qualified) | MiniCPM5 GGUF (`general.architecture` = `minicpm5_moe`). Implemented on CUDA over the shared step code. Not qualified. No performance figures are published. |
| `nemochonk` | Mistral NemoChonk Nano Preview (95B total, 7B active) | no | **yes** (GGUF on `native-cuda` Linux, implemented, not qualified) | Official consolidated safetensors checkpoint of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`): `params.json`, `consolidated.safetensors.index.json`, four shards and official Tekken v15 assets. An alternative is the AtomicChat GGUF conversion of the same checkpoint (revision `33135485d074dfb14ae97e65f0c42b35b320fa89`): split `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf` and `-00002-of-00002.gguf` (`general.architecture` = `nemochonk`). Both backends require the official Tekken v15 `tekken.json` as the tokenizer authority (`--tokenizer-dir` names its directory, defaulting to the model directory). The engine compares the embedded GGUF tokenizer metadata against that asset. It refuses mismatches or a missing asset. Serial decode (`PREFILL_PIECE=16`) runs over packed weights. On discrete Linux CUDA, the GGUF path runs through `CudaStep` using `CudaWeights` (`BorrowedLoader::load_native_dense`), device F32 GDP and DSA caches, shared `StaticHyper`, `delta::mix`, `attend::dsa`, `ffn::ungated`, `BlockOp`, and `UngatedExpertStore` (`Resident`, `HostPinned`, opt-in `FIFI_UNGATED_HOST_MAPPED`, and `Disk` tiers). `FIFI_NEMOCHONK_CUDA=0` rolls back to the host CPU path. Builds without `native-cuda`, integrated UMA hosts, and the consolidated checkpoint backend stay on the host CPU. Config files accept top-level `kv_cache` when `prefix_reuse` is enabled. Checkpoint BF16 trunk masters with optional per-block F32 `qscale_weight` are converted on demand to E4M3FN/E8M0. Packed MXFP4 experts decode E2M1 with UE8M0 scales. The engine makes no hardware MXFP8 kernel claim. Real-weight CUDA text smokes were captured. Full real-weight qualification, performance, Metal/MLX GPU, vision, MTP, hardware MXFP8-kernel, and long-context qualification are not complete. The checkpoint is under the Mistral 5 Ecosystem Open-Weight License (modified MIT, attribution `2026 - Mistral`). Model-as-a-Service or more than $1B revenue in 12 months requires a separate commercial license. |
| — | Qwen4-35B-A3B | no | no (not served) | In the source tree: the recipe, the tokenizer and the GGUF weight loading are verified against the reference. Execution is not implemented and no device kernel is qualified. |
| `fake` | Deterministic test fixture (not a model family) | yes | yes | Built-in echo engine. It loads no weights. |

The table lists the `family` ids this build accepts. Inkling 2 Mini has two entries, `inkling2_mini` and `inkling2_loop`. `qwen` is accepted as an alias of the Qwen family. `fake` is a test fixture, not a model.

See [Serve a model without a config file](../how-to/serve-a-model.md) for CLI auto-detection rules and [Current status](../explanation/status.md) for how far each model is qualified. The table's qualification words (`merged`, `measured`, `qualified`, `enabled by default`) name how far each model is qualified.

On CUDA (and Apple Silicon Metal), any valid `.gguf` quantization of `Qwen3.6-35B-A3B` in `model_dir` serves. For a directory with multiple `.gguf` files, the loader picks the largest file of the Qwen3.6 architecture, which for one model is its highest precision. To bind CUDA startup to an exact SHA-256 file digest, set [`qwen36.gguf_sha256`](configuration.md#gguf-content-pinning-cuda).

## SenseNova-Loop

Run:

```sh
fifisrv serve --model "/path/to/<checkpoint>.gguf" --family sensenova
```

Without `FIFI_SENSENOVA_CUDA=1`, the experimental CPU reference path serves text up to `4,096` tokens using the GGUF's embedded tokenizer and chat template. On a `native-cuda` Linux build, `FIFI_SENSENOVA_CUDA=1` serves from one GPU up to the checkpoint's trained context (admitted against free VRAM).

## SenseNova-Decision

SenseNova-Decision-4B is a decision model. It answers multiple-choice, yes-or-no, and score questions. It does not generate text. Serve it with `fifisrv serve` on `POST /v1/decision`, or run one request with `fifisrv decision`:

```sh
fifisrv serve --model /path/to/model.gguf --listen 127.0.0.1:18792
fifisrv decision --model /path/to/model.gguf < request.json
```

`fifisrv serve` auto-detects `qwen35.decision.type = sensenova-decision` and keeps weights warm across requests. `POST /v1/decision` shares bearer auth, request logging, `/metrics`, cancellation, and `FIFI_TRACE` spans with generation routes. Generation routes refuse decision engines with `400`. `POST /v1/decision` refuses generation engines with `400`.

The request holds a `state` and a `questions` object. Each question has a `type` (`choice`, `noul` or `score`), optional `instructions`, and `criteria` in the vendor's format. The reply matches the vendor answer JSON with selected option or score, probabilities, and confidence. Each question runs one whole-sequence pass. Images, videos, assets, and localization questions (`bbox`, `box`, `temporal_grounding`) are refused.

`--workers N` sets the number of CPU threads on `fifisrv decision` (default: one per core). On a `native-cuda` Linux build, both paths run on CUDA device 0 automatically for `7,142,027,264` weight bytes plus `256 MiB` activation headroom (`7,410,462,720` free bytes). `DecisionDevice` reserves and commits staged weights in `ResourceLedger`. Serving falls back to CPU on automatic memory or backend refusal. Pass `--device cpu` or `FIFI_SENSENOVA_DECISION_CUDA=0` to keep the trunk on the host. Pass `--device cuda` or `FIFI_SENSENOVA_DECISION_CUDA=1` to force the CUDA device without fallback. A build without `native-cuda` refuses `--device cuda` and the value `1`.

On the device trunks, CUDA and Metal, each question's rendered prompt takes at most `32,768` tokens. `MAX_BATCH_TOKENS` is the smaller of the attention row cap and the dense GEMV activation row cap (`engine/src/family/qwen/sensenova/decision_device.rs`, `decision_metal.rs`). Both caps are `32,768`. Each trunk refuses a longer prompt before it gathers embedding rows or allocates a device buffer. The refusal is 400 `bad_request`. CUDA says `sensenova-decision: the device trunk takes at most 32768 tokens in one pass and this prompt has N. Use host CPU mode (FIFI_SENSENOVA_DECISION_CUDA=0 or --device cpu) for the model's full context`. Metal says `sensenova-decision metal: prompt length N outside 1..=32768`. Automatic mode does not fall back to the CPU on this refusal: the record shows the 400 reaching the client. The checkpoint declares `qwen35.context_length = 262,144`. Host CPU mode serves that context, with no cap. The time at that length has no measurement. The 256K qualification measured the cap on the RTX 3090 host (driver `580.159.03`, binary `3fa225768c`, wave 5, `results/sdec-smoke/record.json`). The trunk refused a prompt of `32,783` rendered tokens. It served prompts of `32,747` and `32,698` tokens, and the single-needle choice and both `noul` probes passed.

On the Jetson AGX Xavier, `fifisrv decision` (`efac7b3ede`) answered the three vendor text examples in 14 s, 23 s, and 22 s on the device. The same binary took 49 s, 148 s, and 142 s on the CPU. The device answers agree with the CPU answers to within 5.1e-8.

On an Apple silicon `native-metal` build, both paths run on Metal automatically for `7,142,027,264` weight bytes plus `256 MiB` activation headroom (`7,410,462,720` free bytes). `DecisionMetal` reserves and commits staged weights in `ResourceLedger`. Serving falls back to CPU on automatic memory or backend refusal. Pass `--device cpu` or `FIFI_SENSENOVA_DECISION_METAL=0` to keep the trunk on the host. Pass `--device metal` or `FIFI_SENSENOVA_DECISION_METAL=1` to force Metal without fallback. A build without Apple silicon `native-metal` refuses `--device metal` and the value `1`.

On an Apple silicon Mac (`d60308b425`), `fifisrv decision` answered the three vendor text examples in 3.431 s, 7.283 s, and 3.272 s on Metal. The same binary took 11.151 s, 33.445 s, and 12.532 s on the CPU (3.25x, 4.59x, and 3.83x). Metal answers match CPU within 6.736e-7, and `FIFI_SENSENOVA_DECISION_METAL=0` matches CPU (`0.0`). Warm `POST /v1/decision` means were 2.114 s, 6.397 s, and 2.368 s (`0.0` gap vs one-shot). Cold load finished in 0.989 s, and `SIGTERM` exited 0 in 0.089 s. The 3-question batch test matched single passes (`6411.8 ms` batch vs `6444.7 ms` single sum, 1.005x).

## Tokenizer files

- **Embedded GGUF tokenizers**: `raon1`, `sensenova`, `mellum2_1`, `gemma4`, and any GGUF engine entry whose `tokenizer_dir` is omitted. These read vocabulary and chat-template metadata directly from the `.gguf` header. NemoChonk is not in this set. Both its GGUF and consolidated checkpoint paths require the official Tekken v15 `tekken.json` asset, from `--tokenizer-dir` or the model directory. Both build the shared HF tokenizer adapter from it. For GGUF serving, the engine compares the embedded tokenizer metadata with the official tokens, merges, and special ids. It refuses a missing asset or any mismatch by field. The canonical Mistral v15 template is bundled in the engine in both cases. The GGUF header chat template and tokenizer metadata are never a separate tokenizer authority.
- **Directory tokenizers**: With `tokenizer_dir` set to a directory, startup reads `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `generation_config.json`. For Qwen3.6, Flint, and Nemotron 3.5 Super, explicit directory tokenizers are verified against the SHA-256 digests of the tested release (`mlx-community/Qwen3.6-35B-A3B-4bit` matches Qwen3.6).

## Weight formats

| Format | Used by |
| --- | --- |
| GGUF (`F16`, `BF16`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1`–`IQ4`) | Qwen3.6 (CUDA & Apple Silicon Metal). Flint v1.1 (CUDA & Apple Silicon Metal). Raon-1 (CUDA). Mellum 2.1 (Metal). Muse Glimmer 1.5 (CUDA, opt-in Metal). SenseNova-Loop (CPU & CUDA). Inkling 2 Mini (CUDA, CPU, & MLX). Bolt E4B (`Q8_0` & K-quants on CUDA). Flash-Next (opt-in GGUF, experimental). MiniCPM5 (CUDA, implemented not qualified). NemoChonk (GGUF CUDA dense trunk and shared expert-tier VRAM/host-pinned/disk-streamed native GGML MXFP4 routed experts, with host fallback. `Q8_0`/`F16`/`F32` trunk. Not qualified.) |
| Consolidated safetensors (`BF16` trunk with optional per-block F32 `qscale_weight` converted to E4M3FN/E8M0 on demand, and packed `MXFP4` experts with `U8` UE8M0 scales) | NemoChonk (host CPU, not qualified) |
| MLX affine-quantized safetensors (`config.json` quantization) | Qwen3.6, Qwen3.8-27B, Qwen3.8-Flash-Next, and Flint on Apple Silicon MLX |
| NVFP4 safetensors | Nemotron 3.5 Super (CUDA & CPU) |
| Mixed NVFP4 and MXFP8 safetensors | Inkling 2 Mini on Apple Silicon (Metal & MLX), CUDA, and CPU |

EXL3 is not supported. Qwen4-35B-A3B has recipe, tokenizer and GGUF weight loading only. It has no serving path.

## Context limits

These are configured limits: the default for an unset switch and the maximum the engine supports. They are not measured inference results. [The benchmarks page](../explanation/benchmarks.md) reports admitted capacity and the runs that were measured.

| Model and backend | Default for an unset switch | Maximum supported |
| --- | ---: | --- |
| Qwen3.6, CUDA | Auto-sized from free VRAM (up to 262,144, fallback 32,768) | `262,144` (`524,288`–`1,048,576` opt-in with `FIFI_STEP_YARN_FACTOR`) |
| Qwen3.6, Apple Silicon (Metal) | `32,768` | `262,144` default-on on M4 Max (`524,288`–`1,048,576` opt-in with `FIFI_STEP_YARN_FACTOR`) |
| Qwen3.6, Apple Silicon (MLX) | `262,144` (shrunk to host budget) | `262,144` |
| Inkling 2 Mini, Apple Silicon (`inkling2_mini`) | `1,024` | `262,144` default-on Metal ceiling on M4 Max. Configurable up to `1,048,576` subject to admission (`512K` Metal uses opt-in Int8 global KV) |
| Inkling 2 Mini, CUDA / CPU (`inkling2_loop`) | Auto-planned on CUDA, `8,192` on CPU / DSpark | `1,048,576` (memory-planned. Progressive physical KV starts at `16,384` on partial-fit GPUs) |
| Raon-1-mini, CUDA | Auto-sized from free VRAM | `262,144` (`524,288` opt-in via `FIFI_RAON_MAX_CONTEXT`) |
| Bolt E4B (`gemma4`), CUDA | Auto-sized from free VRAM | `131,072` (`65,536` typical on 24 GB) |
| Mellum 2.1 (`mellum2_1`), Apple Silicon (Metal) | `32,768` | `32,768` default-on on M4 Max (`131,072` max with `FIFI_MELLUM_METAL=1`) |
| Flint, Apple Silicon (MLX / Metal GGUF) | `32,768` | `32,768` default on MLX. `FIFI_FLINT_MLX_CONTEXT_LIMIT` sets a limit in `513..=262,144` under admission by unified memory (256K qualified). `32,768` default (`262,144` max) on Metal GGUF |
| Flint, CUDA (GGUF) | Auto-sized from free VRAM | `262,144` (automatic routed-expert spillover or `FIFI_MOE_EVICT=1` with all weights fitting on the card at startup) |
| Muse Glimmer 1.5, CUDA / Apple Silicon (Metal) | `32,768` target (CUDA admits against free VRAM), `32,768` on opt-in Metal | Checkpoint context `1,048,576`. Metal launcher caps at `262,144` (unqualified) |
| Qwen3.8-Flash-Next, CUDA / MLX | Auto-planned on CUDA (`>= 4,096`), `262,144` on MLX | `262,144` |
| Nemotron 3.5 Super, CUDA / CPU | Required in `nemotron.context_limit` | `262,144` trained |
| SenseNova-Loop, CPU / CUDA | `4,096` (CPU), auto-sized from VRAM (CUDA) | `4,096` (CPU), `262,144` trained (CUDA) |
| SenseNova-Decision, CUDA / Metal (device trunk) | Device trunk in automatic mode. Host CPU when forced, when the trunk is unqualified, or when its open fails for memory or backend reasons | `32,768` per question (`MAX_BATCH_TOKENS`). The refusal gets no automatic fallback. Host CPU mode serves `262,144`. The time at that length has no measurement |
| NemoChonk Nano (`nemochonk`), GGUF CUDA / host CPU or checkpoint host CPU | `max_position_embeddings` from checkpoint `params.json` or `nemochonk.context_length` from GGUF (`1,048,576` for the pinned preview) | `1,048,576` declared, not qualified |

## Thinking and reasoning effort

Each engine advertises its thinking protocol on `GET /v1/system` under `engines[].capabilities.thinking`.

| Family | Default | Toggleable (`x-thinking` / `enable_thinking`) | Supported `reasoning_effort` values |
| --- | --- | --- | --- |
| `qwen3_6_35b_a3b`, `qwen3_8_27b_dense`, `sensenova`, `raon1` | `on` | yes | `none`, `high` |
| `mellum2_1` | `on` | yes | none (`x-thinking` / `enable_thinking` only) |
| `qwen3_8_flash_next` | `on` | yes | `none`, `low`, `medium`, `high`, `xhigh` |
| `nemotron35` | `on` | yes | `none`, `medium`, `high` |
| `gemma4` | `off` | yes | `none`, `high` |
| `inkling2_mini` | `on` | yes | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` |
| `inkling2_loop` | `off` | yes | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` |
| `flint` | `model` | no | none (model-controlled, and explicit overrides return `400`) |
| `nemochonk` | `on` | no | `low`, `high` (default), `max` |
| `muse_glimmer` | `on` | no | `low`, `medium`, `high`, `xhigh` (default) |

A checkpoint that loads on the generic protocol takes its thinking protocol from the checkpoint's own chat template. This applies to `fake` and to any family with no protocol of its own. It also applies to `vulkan_dense`, which tries the Qwen protocol first.

| The chat template | Default | Toggleable | Supported `reasoning_effort` values |
| --- | --- | --- | --- |
| names `enable_thinking` or `reasoning_effort` | `off` | yes | `none`, `high` |
| emits `<think>` itself | `model` | no | none (model-controlled, and explicit overrides return `400`) |
| has neither | `off` | no | none (unsupported, and explicit overrides return `400`) |

A Jinja comment does not name a variable. A template that fails the load probe keeps the toggle.

`ENGINESRV_STRICT_THINKING=0` makes an engine accept an override it does not support. The override then has no effect.
