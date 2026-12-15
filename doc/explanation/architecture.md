# Architecture

This page explains how fifi turns an HTTP request into tokens on a device, and which parts of that path are shared across models and backends. It describes the implemented architecture. Work that is not available yet is listed under [What is planned](#what-is-planned).

## Request handling

The server accepts OpenAI-compatible and Anthropic-compatible requests on `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/messages`, with a 16 MiB request body limit. Each handler validates the request, resolves the engine, and hands the work to the scheduler. The server never touches model state itself.

Token, template and spell-check routes answer from the selected engine's tokenizer or dictionary without queuing a device job. See the [HTTP API reference](../reference/http-api.md).

## Tokenization and templates

A chat request is rendered with the model's chat template and tokenized before admission. Some checkpoints carry their tokenizer and template inside the file; others use a tokenizer directory. The [model reference](../reference/models.md) records which is which.

## Scheduling and admission

Each engine loads its weights on its own thread, and the server starts listening before the engines finish. A request is admitted only when the engine's context limit and memory budget can hold it. When a plan does not fit, the engine refuses the load and names the part that failed. See [memory planning](memory.md).

Admitted requests become sessions. The scheduler runs one decode window per tick over the active sessions, so several requests share one engine thread and one set of weights. A session that was in a failed decode window is discarded rather than reused, because its state cannot be trusted.

## Shared execution

A model is described to the engine as its layer structure, its tensor names and its weight formats. The execution path that runs those layers, the session management around it and the sampler are shared. Families differ where the mathematics differ: attention layouts, recurrent layers, expert routing and positional encodings are specialized behind the shared contracts.

One shared sampler picks every token, including grammar-constrained output for structured replies. Engines that cannot enforce an output constraint refuse it with `400` instead of answering without it; `GET /v1/system` reports `grammar_constrained` for each engine.

The same executor contracts back `POST /v1/score`: an engine that can expose a logits row returns raw probabilities, per-token log-probabilities, entropy and bits per byte for a prompt and optional continuation, and an engine that cannot refuses with `400` instead of fabricating a score. Shared fused GLU/SwiGLU and dense-GLU matvec paths cover routed experts and dense projections where the mathematics agree, and EXL3 output reconstruction is shared between exact and binary16 outputs. These are implementation choices inside the shared paths, not per-family benchmark claims.

## Backend operations

Each backend supplies its own kernels: CUDA for NVIDIA GPUs, Metal and MLX for Apple Silicon, and CPU code for supported operations. The engine measures the device at startup and plans with those facts.

## Numerical representations

Weights load from the formats the [model reference](../reference/models.md) lists: GGUF quantizations, MLX affine-quantized safetensors, EXL3, NVFP4, and mixed NVFP4 and MXFP8 checkpoints. Attention state is stored as `f32`, `bf16`, `f16` or an 8-bit grouped integer format, and the byte cost of each format is computed in one shared place.

The engine also has process-wide numerical switches for a few kernels. They change results at the bit level, so saved state from one setting is not reused under another.

## Resource accounting

One ledger accounts for every physical resource an engine holds. It separates four physical domains: discrete device memory, host RAM, unified memory, and local NVMe storage. Unified memory is counted once, not as both host and device.

Memory is reserved before it is used and committed when it is held, so a refused plan leaves nothing behind. Across processes, a host ledger records what each loading engine has promised during its load window. On disk, a shared budget with write reservations and reader fences keeps one engine from reading or deleting another's state.

Execution owners publish immutable per-category accounting snapshots at owner-thread lifecycle boundaries: physical backing, occupied bytes and finalized requirements. The residency manager binds a worker report to the parent grant and releases only what exceeds the parent's own requirement, outstanding credit and the worker's reported backing, per category and once per snapshot sequence. A report alone never authorizes a release; a category the report cannot account for keeps its commitment. `GET /v1/engines` exposes these rows where the execution owner publishes one.

## Model and expert residency

Weights live in the fastest tier that can hold them: device memory first, then host RAM, then local NVMe. The engine plans that placement before it loads, and refuses a load that does not fit.

On CUDA, the shared admission planner also divides the KV cache in whole positions across device memory, host RAM and local NVMe when a spill tier is authorized. Unknown or unavailable spill capacity counts as zero, and a remainder that exceeds the authorized capacity refuses the load instead of truncating the context. Positions are never split between tiers; dormant recall keeps its own physical plan.

For mixture-of-experts models, expert weights can stay in a slower tier and move to the device when they are routed. On a GPU that cannot hold weights and a full long-context state at once, the engine allocates the attention state progressively as the conversation grows. Several models can share one GPU; see [Share one GPU across multiple models](../how-to/single-gpu-residency.md).

## Honeycomb and state lifecycle

Honeycomb is the part of the engine that keeps inference state and reuses it. After a finished turn, and at block boundaries inside a turn, the engine can save the state of a conversation. When a later request starts with the same tokens, it restores that state and reads only the new tokens.

Saved state is only reused when the new prompt's token IDs match a saved prefix. `POST /v1/score` uses the same saved-prefix path unless prompt log-probabilities are requested, in which case it scores every prompt token from fresh prefill. State lives on the GPU while it is hot, in pinned host RAM for recent turns, and on local NVMe for later turns. Active host KV waves stage through a double-buffered pool that is compatible with CUDA graph replay; eviction and recall use coalesced snapshots and batched block-table updates, and dormant NVMe recall uses bounded coalesced slab reads with parallel SHA-256 verification. Idle sessions can be parked out of device memory under pressure and restored when they are needed again. A copy-on-write block pool can let several sessions share the blocks of one prefix; on Bolt it is automatic on qualified SM86/SM89 GPUs, and on the shared step it remains opt-in pending a prefill throughput gate.

Disk snapshots contain the exact prompt tokens and model activations. Turn the disk cache off when prompts must never touch persistent storage. See [how conversation reuse works](prefix-reuse.md).

## Concurrent serving

Several requests run as sessions inside one engine. The scheduler bounds how many are active, mixes prompt reading with token generation, and stops a request when it is cancelled. Concurrency limits, latency targets and chunk sizes are configurable under `slo` in the [configuration reference](../reference/configuration.md).

Concurrent greedy requests return the same tokens as the same request sent alone.

## Speculative decoding

The engine can draft several candidate tokens and verify them in one pass. Candidates come from repetition patterns in the prompt or from a draft head inside the model. A drafted token is kept only when the verifier agrees, and the state after a verified window equals the state of the same tokens generated one at a time.

Speculative decoding is off unless it is enabled for the model and hardware. [Current status](status.md) records the qualified scope.

## Backend capability selection

On Apple Silicon the engine selects the native Metal backend when the working set is large enough, and the MLX backend otherwise. On NVIDIA GPUs it uses CUDA. `GET /v1/system` reports the capabilities of each running engine, including context limits, state formats, thinking controls and output constraints. It also carries each engine's effective settings rows — backend, weight format, checkpoint basename, context limit, recurrent loop depth, prefix reuse and disk-cache provenance — with the origin of each resolved value.

`fifisrv doctor` and `fifisrv check` report what this build can serve on this machine before any model is loaded. See [diagnostics](../how-to/diagnostics.md).

## What is planned

The following are development objectives, not available features:

- Broadening multi-GPU serving beyond the current experimental path.
- Wiring the merged heterogeneous expert-residency contract and step=1 capacity solver into production placement.
- Default enablement of elastic virtual-memory backing for attention state and experts, which is implemented behind the opt-in `FIFI_CUDA_VMM` switch and qualified on RTX 3090 for Qwen3.6 and Raon-1.
- One shared workspace for prompt reading and token generation across sessions.
- Hardware qualification of token scoring beyond single-session Qwen3.6 on CUDA, and default enablement of host-RAM cold-KV attention partials and device exact verification after they pass their remaining gates.

[Current status](status.md) records what is implemented, what is qualified and what is enabled by default.
