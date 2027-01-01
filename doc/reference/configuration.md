# Configuration file

`fifisrv --config <file>` reads one JSON file.
Startup refuses unknown keys, out-of-range values, and models that do not fit in memory.
Use `fifisrv config validate <file>`, `fifisrv --check-config <file>`, or `fifisrv config effective <file>` to check a configuration without loading weights.

Example files live in [`engine/config`](../../engine/config/README.md).

## Top level

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `listen` | yes | | Address and port, for example `127.0.0.1:18791`. Loopback (`127.0.0.1` or `::1`) always works. Any other address needs `allow_lan`. Startup refuses port `8788`. |
| `allow_lan` | no | `false` | Permits a non-loopback `listen`. Such a start always requires the API key: `ENGINESRV_REQUIRE_API_KEY` must be `1`, `true` or `on`, and `api_key_env` must name a set, non-empty variable. Every other route keeps its bearer key, but `GET /health` and `GET /ready` are public. With `web_dir` set, `GET /` and `GET /assets/...` are public too. A `not_ready` answer names every engine id and its state. A non-loopback bind serves no web session, also for a local browser. The transport is plaintext HTTP, so the bearer key is readable on the network segment. `fifisrv serve --model --listen` never accepts a non-loopback address. |
| `api_key_env` | yes | | Name of the environment variable holding the primary operator API key. It names the variable only: the key requirement is off unless `ENGINESRV_REQUIRE_API_KEY` is `1`, `true` or `on`. While it is off, the server refuses a request whose `Sec-Fetch-Site` header is present and is neither `same-origin` nor `none`, or whose `Host` or `Origin` names a non-loopback authority. The answer is `403` with code `forbidden` (`permission_error` on `/v1/messages*`). Startup fails if the variable is unset or empty while the requirement is on. A non-loopback `listen` fails unless the requirement is on and the variable is set and non-empty. |
| `tenant_keys_env` | no | `{}` | Map of `tenant_id` (`[A-Za-z0-9_-]{1,64}`, `"default"` reserved) to environment variable names holding per-tenant bearer keys. Isolates `/v1/sampler-trace` rings per tenant and restricts `/v1/slo*` to the primary operator key. A start that requires no key is refused when this map is not empty. |
| `prefix_reuse` | no | unset | Reuses finished conversation prefixes. Unset uses each family's qualified default: on for Qwen3.6 CUDA (unless `tiered` or `Q36_P2P_PREFIX=1`), Flash-Next CUDA, Bolt (`gemma4`) CUDA, Inkling 2 Loop CUDA, Raon-1 CUDA, Muse Glimmer CUDA, Flint GGUF on CUDA and Apple Silicon Metal, and Qwen3.6 on Apple Silicon MLX when host memory fits; off elsewhere. `true` or `false` sets every engine that omits its own `prefix_reuse`; Flint still honors `FIFI_FLINT_PREFIX_REUSE`, and Inkling 2 Mini native Metal still requires its qualified envelope. |
| `sample_trace` | no | `false` | Permits requests on `/v1/chat/completions` to arm candidate-probability capture via `"x-sample-trace": true`. |
| `supervised_engines` | no | `false` | Enables dynamic engine start/stop (`POST /v1/engines` and `DELETE /v1/engines/{id}`), spawning supervised worker processes for families whose device allocations persist for the process lifetime. |
| `residency` | no | off | Opt-in single-GPU dynamic model residency. Swaps supervised worker processes on demand while persisting each model's prefixes on disk. See [`residency`](#residency) and [Share one GPU across multiple models](../how-to/single-gpu-residency.md). |
| `web_dir` | no | | Path to built web frontend (`web/dist`). Serves public `GET /` (`index.html`) and `GET /assets/...` plus loopback `/v1/web-session`. Requires `index.html`. |
| `engines` | yes | | Non-empty array of engine objects to serve. |

## Engine entry

| Key | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Unique engine identifier. Clients can target it directly with `"x-engine"`. |
| `family` | yes | Model family name. See [Models](models.md). |
| `model_dir` | yes | Checkpoint directory or `.gguf` file on local storage. See [Local storage](#local-storage). |
| `tokenizer_dir` | no (for embedded GGUF) | Directory holding `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `generation_config.json`, or a `.gguf` file with an embedded vocabulary. May be omitted when `model_dir` is a `.gguf` file or a directory holding a GGUF with an embedded tokenizer; required otherwise. An explicit `""` is always refused. For `nemochonk`, `tokenizer_dir` must be a directory holding the official Tekken v15 `tekken.json`; when omitted it defaults to the model directory (or the GGUF file's parent directory), and an explicit GGUF path resolves to its parent. Embedded GGUF tokenizer metadata is compared with that asset and any mismatch or missing asset is refused. |
| `model` | no | Public model name in `/v1/models` and API requests. Defaults to `family`. |
| `context_limit` | no | Engine-level context limit in tokens for `fake` (default `4,096`), `inkling2_mini` (default `1,024`, up to `1,048,576`), `inkling2_loop` (auto-planned on CUDA up to `1,048,576`; `8,192` on CPU), `raon1` (`2,048` to `262,144`), `sensenova`, `nemochonk` (default and ceiling from the checkpoint `params.json` `max_position_embeddings` or GGUF `nemochonk.context_length`; `1,048,576` declared for the pinned preview; GGUF CUDA or host CPU, checkpoint host CPU; not qualified), and `mellum2_1` (default `32,768`, up to `131,072`). Use `qwen36.context_limit`, `flash_next.context`, or `nemotron.context_limit` for those families. |
| `qwen36` | no | [Qwen3.6 and Qwen3.8-27B options](#qwen36). |
| `gemma4` | no | [Bolt (`gemma4`) options](#gemma4). |
| `flash_next` | no | [Flash-Next options](#flash_next), including [MLX prefill](#flash-next-mlx-prefill). |
| `nemotron` | `nemotron35` only | [Nemotron 3.5 Super options](#nemotron). |
| `fake` | no | [Test engine options](#fake). |
| `kv_cache` | no | On-disk prefix cache options (`dir`, `quota_bytes`, `enabled`). Cannot be combined with `qwen36.kv_cache` or `gemma4.kv_cache` on the same entry. See [Prefix cache on disk](#prefix-cache-on-disk). |
| `slo` | no | Per-engine latency SLO observation, admission, and adaptive prefill chunking. See [`slo`](#slo). |
| `think_replay` | no | `false` drops prior assistant reasoning from rendered prompts for this engine (`true` is rejected; omit for the default). |
| `notice_toolwrap` | no | `false` renders system messages after assistant turns as plain system text (`true` is rejected; omit for the default). |
| `prefix_reuse` | no | `true` or `false` for this engine only, overriding top-level `prefix_reuse` and the family default. |
| `spell_check` | no | File name of a Hunspell `.dic` word list (the `.aff` rules beside it, same stem, apply when present). Turns on `POST /v1/spell-check`, which reports every **unknown** lowercase or capitalized word of three to 64 characters in `text` or in **user** message content that sits between whitespace, prose quotes, brackets or Markdown emphasis and punctuation, with up to three nearest words. Code blocks, inline code, tokens holding a path, domain, file name or URL, acronyms, CamelCase, identifiers, elisions and names with a one-letter prefix are never reported. The engine never changes a prompt: whether to apply a suggestion is the client's decision. A dictionary cannot tell a typo from a domain term it does not know (`numpy` is reported next to `lumpy` with `en_US`), so use one that matches the prompt's language and layer the technical names with `spell_check_terms`. UTF-8 and Latin-1 dictionaries load; any other declared encoding is refused. Absent, or unreadable: the route answers 400 and the engine starts and serves normally. |
| `spell_check_terms` | no | Word lists layered onto the engine's `spell_check` dictionary, so that it knows every word of each and the report never carries them (`fifi`, `gguf`, `prefill`, `json`, `yaml` are not reported beside `recieve`). Omitted (the default): the three lists the engine ships, embedded in the binary so no checkout is needed at run time: `inference.dic` (model families, engines, runtimes, formats and the vocabulary of inference such as `prefill`, `logits`, `tokenizer`), `file-extensions.dic` (extensions and dotfile names written without the dot, such as `json`, `yaml`, `gitignore`) and `computing.dic` (computing vocabulary, abbreviations, tools and platforms such as `env`, `ctx`, `cuda`, `worktree`). `[]`: the dictionary alone. A non-empty list: those files instead of the shipped ones. A word list is UTF-8 text with one term per line: 3 to 64 lowercase letters, because a lowercase term also covers the capitalized form and the policy never reports a run with a digit, a dot, a hyphen, an underscore or another capital letter (`.gguf`, `exl3`, `PyTorch` need no line). A term carries no inflection, so a plural that occurs in prose gets its own line. The rules for a new line are in `engine/dictionaries/README.md`. A list without `spell_check` fails the configuration check. A word list that cannot be read, or a line that is not a term, turns the spell check off for that engine: the path, the file and the line are on stderr, and `GET /v1/system` shows `spell_check` as `off: <reason>` naming the file and the line but never a directory; the engine starts and serves normally. The reply names the word lists it loaded (`word_lists`) and its digest covers their bytes. |

### Local storage

Model weights must reside on local storage.
Startup refuses any `model_dir` on a network filesystem (NFS, SMB, AFP, WebDAV, sshfs, Ceph), an empty automount, or a symlink pointing to one.
If startup cannot prove local storage, the engine fails to load.
Startup skips this check for `tokenizer_dir` because it holds only small text files.

### CUDA FP16 prefill attention

FP16 prefill attention uses the default PTX path.
Set `FIFI_CUDA_ATTN_PREFILL_ADAPT=1` to pick tensor-core or compact SIMT kernels from device shared-memory and thread limits (requires compatible PTX via [`INFERENCE_CUDA_ARCHS`](environment.md#build)).

## Flash-Next MLX prefill

Set `flash_next.prefill_budget_bytes` to enable chunked prompt processing on MLX (omitting it processes one token at a time).
Startup chooses the largest fitting chunk up to `flash_next.prefill_chunk` (default `16`, range `1`–`2,048`).
The wave-cap, prefix-budget, and decode-cache tuning flags (`FIFI_FLASH_NEXT_MLX_*`) are internal and not documented here.

## `qwen36`

Options for `qwen3_6_35b_a3b` and `qwen3_8_27b_dense`.

| Key | Backend | Default | Meaning |
| --- | --- | --- | --- |
| `context_limit` | Metal, MLX, CUDA | Metal `32,768`, MLX `262,144`, CUDA GGUF auto up to `262,144` | Context limit in tokens (minimum `2`). Single-card CUDA GGUF auto-sizes to the largest multiple of `1,024` that fits free VRAM; MLX shrinks to host budget when probed. Explicit values stay fixed. |
| `kv_dtype` | Metal, MLX, CUDA | CUDA `LoopStep` & Metal `q8`; MLX `f32` (or `q8` in shipped profile); CUDA specialist auto | KV cache format: `q8` (`Int8G32`), `f32` (stored as FP16 on CUDA), or `bf16` (MLX only). Explicit `"f32"` on CUDA selects FP16 KV on `QwenResidentStep` (`FIFI_STEP_KV_FORMAT=f16` selects FP16 on `LoopStep` / Metal). |
| `activation_dtype` | MLX | `bf16` | Decode activations: `bf16` or `f32`. Ignored on CUDA. |
| `cache_limit_bytes` | MLX | host-derived (`memory / 9`, `1` to `8 GiB`) or `Q36_CACHE_LIMIT` | MLX allocator cache limit in bytes. |
| `session_cap_bytes` | MLX | `4 GiB` | Memory cap for live session and saved prefixes. |
| `prefill_budget_bytes` | MLX | host-derived (`memory - OS floor`) or off | Memory budget for chunked prefill. Without it, prefill runs one token per step. |
| `prefill_session_reserve_bytes` | MLX | derived | Free memory reserved during prefill. Requires `prefill_budget_bytes`. |
| `prefill_chunk` | MLX | `256` | Maximum prompt chunk size, `1` to `2,048` rows. |
| `compile` | MLX | `true` (probed MoE without speculation), else `false` | Compile the decode step with `mlx_compile`. Ignored on CUDA. |
| `compile_program_limit` | MLX | `8` | Compiled program key budget per adapter (minimum `1`). Refused on CUDA. |
| `max_seqs` | MLX, CUDA | CUDA plain GGUF and MLX compiled MoE target the global session count funded by the pool/context/memory plan; else `1` | Concurrent decode sequences (positive count on CUDA or MLX; no family-wide count ceiling). Explicit `1` selects single-session execution; values above `1` require MoE routing without speculation (and `compile: true`, `prefill_chunk >= 4`, and a funded aggregate budget on MLX). The shared decode-window driver chunks any funded count above the exact eight-row kernel bound. |
| `prefix_store_entries` | MLX, CUDA | MLX `6`, CUDA `6` (pooled) or `2` (single) | Saved prefixes kept when `prefix_reuse` is on (`1` to `4,096`). Honored by MLX and shared `LoopStep`; ignored by specialist `QwenResidentStep`. |
| `weight_format` | CUDA | `gguf` | Checkpoint format (`gguf` only; `exl3` and other values are refused). |
| `gguf_sha256` | CUDA GGUF | off | Expected 64-hex-digit SHA-256 of the GGUF file. Refused on MLX. See [content pinning](#gguf-content-pinning-cuda). |
| `capture` | CUDA | `true` (`false` on tiered/banked) | Run each single-row decode step as a CUDA graph (`false` forces eager launches). Ignored on MLX. |
| `cuda_devices` | CUDA | `[0]` | Ascending CUDA device indices (at most `4`). Direct multi-card execution requires identical compute capability and peer access, and disables `tiered`, `kv_offload_host_bytes`, `capture`, and speculation. Supervised and residency-managed workers (`host-resource-ownership.md`, "Worker lifetime and queued cancellation") reject multiple devices even when the host ledger is disabled. |
| `kv_offload_host_bytes` | CUDA | off | Keep the KV cache in host RAM up to this byte cap. See [Host-memory KV cache](#host-memory-kv-cache-cuda). |
| `kv_cache` | CUDA, MLX | on for CUDA (`$XDG_CACHE_HOME/fifi/kv`) | Disk prefix cache config (`dir`, `quota_bytes`, `enabled`). See [Prefix cache on disk](#prefix-cache-on-disk). |
| `tiered` | CUDA | off | Keep selected expert slots in VRAM and run remaining experts on CPU. See [Tiered experts](#tiered-experts-cuda). |
| `draft_mode` | MLX | `disabled` | Speculative draft source on MLX GGUF: `disabled`, `ngram`, or `mtp` (not usable yet). Refused on CUDA. |
| `num_draft_tokens` | MLX | `2` | Maximum draft tokens per check window (`1` to `16`). |
| `dynamic_draft_tokens` | MLX | `false` | Shorten check windows dynamically from MTP confidence (`ngram` ignores it). |
| `draft_confidence` | MLX | `0.4` | Minimum cumulative confidence product (`0` to `1`) when `dynamic_draft_tokens` is `true`. |
| `draft_max_rows` | MLX | `8` | Maximum rows per check window, including pending token (`2` to `64`, max `8` when `draft_mode` is active). |
| `hybrid_draft_tokens` | MLX | `0` | Draft tokens copied from repeated context passages (`0`, or `ngram_match_min` to `256`). |
| `ngram_match_min` | MLX | `2` | Minimum repeated tail length for n-gram drafting (`1` to `64`). |
| `mtp_model_dir` | MLX | none | Pack directory holding `mtp.*` tensors. Required when `draft_mode` is `mtp`, refused otherwise. |
| `draft_rollback` | MLX | `host` | Rollback method (`host` only). |
| `draft_verify` | MLX | `eager` | Draft check mode (`eager` only). |

CUDA refuses `prefill_budget_bytes`, `prefill_session_reserve_bytes`, `compile_program_limit`, and all `draft_*` / `num_draft_tokens` / `hybrid_draft_tokens` / `ngram_match_min` / `mtp_model_dir` keys.
MLX ignores `capture` and refuses `tiered` and `gguf_sha256`.

### Prefix cache on disk

`kv_cache` persists saved prefixes to local disk for Qwen3.6/Qwen3.8, Flash-Next GGUF CUDA and MLX (`qwen3_8_flash_next`), Bolt (`gemma4`), Raon-1, MiniCPM5, Inkling 2 Loop, Inkling 2 Mini, Mellum 2.1, SenseNova (`FIFI_SENSENOVA_CUDA=1` with `prefix_reuse`), Nemotron 3.5 (`prefix_reuse`), Flint GGUF, and Muse Glimmer. Set `kv_cache` on the engine entry (or `qwen36.kv_cache` / `gemma4.kv_cache`, never both).

Flint MLX refuses the `kv_cache` configuration key and arms its opt-in disk tier through `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR` with `FIFI_FLINT_PREFIX_REUSE=1`. Flash-Next MLX also accepts `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR` with `prefix_reuse`, and canonical MLX snapshots default on (`FIFI_MLX_CANONICAL_SNAPSHOT=0` rolls back). SenseNova CPU (`FIFI_SENSENOVA_CUDA` unset) refuses `kv_cache`.

```json
"kv_cache": { "dir": "/var/cache/fifi/kv", "quota_bytes": 21474836480 }
```

| Member | Default | Meaning |
| --- | --- | --- |
| `dir` | `$XDG_CACHE_HOME/fifi/kv/<family>` | Absolute owner-only (`0700`) directory on local storage supporting `O_DIRECT` (Linux). Startup creates it if missing and probes I/O rates. |
| `quota_bytes` | 25% of free space (`4 GiB` min, `64 GiB` max) | Maximum disk usage, at least `1 GiB`. Startup evicts oldest entries if usage exceeds `quota_bytes`. |
| `enabled` | `true` | `false` disables disk writes unless `FIFI_KV_CACHE=1` overrides it. |

Environment overrides: `FIFI_KV_CACHE` (`0`/`1`), `FIFI_KV_CACHE_DIR`, `FIFI_KV_CACHE_QUOTA_BYTES`, and `FIFI_KV_CACHE_HOST_BYTES` (legacy `Q36_KV_CACHE_*` names also work).
Pass `--purge-kv-cache` before `--config` or `serve` to delete existing `kv-*.fifikv` snapshots at startup.

Entries hold exact tokens and state, verified on read with CRC32C, SHA-256, and load-identity digests, skipping saves under `1,024` positions and keeping `512 MiB` free on disk.

### GGUF content pinning (CUDA)

Set `qwen36.gguf_sha256` to a 64-hex-digit SHA-256 digest to bind startup to exact GGUF file bytes.
Startup verifies the digest before loading weights and refuses mismatches (overriding `Q36_VERIFY_GGUF_SHA256`).

### Host-memory KV cache (CUDA)

`kv_offload_host_bytes` keeps the KV cache in host RAM for contexts exceeding VRAM.
Requires `"kv_dtype": "q8"`, `"capture": false`, `"prefix_reuse": false`, and `Q36_CUDA_CHUNK_PREFILL=0` (routes to `QwenResidentStep`).
Set `Q36_CUDA_PAGED_DEVICE_FIRST=1` to keep as much KV cache in VRAM as fits after a `1 GiB` reserve.

Planned step admission uses the shared tier split: positions that fit on the device stay there, the remainder is assigned to authorized host RAM and local NVMe capacity in whole positions, and a plan whose remainder exceeds that capacity is refused rather than truncated. Unknown or unavailable spill capacity counts as zero.

### Tiered experts (CUDA)

`tiered` keeps a fixed number of expert slots per layer in VRAM and runs other experts on CPU from the memory-mapped model file (`QwenResidentStep`).
Tiered mode refuses `capture: true` and `kv_dtype: q8`, processes prompts one token per step unless `Q36_TIERED_CHUNK=1`, and keeps no saved prefixes by default.

| Key | Default | Meaning |
| --- | --- | --- |
| `slots` | required | Exact count (`8` to `256`) or `"auto"` (largest count leaving `1 GiB` free VRAM). |
| `threads` | `6` | CPU worker threads, `1` to `8`. |
| `timeout_ms` | `10,000` | Maximum wait per layer's CPU experts in milliseconds (`1` to `600,000`). |
| `preload` | `true` | `true` fills slots before the first token; `false` fills on demand. |
| `swaps_milli` | `250` | Bank swaps per token in thousandths (`0` to `8,000`). |

## `gemma4`

Options for Nemotron Bolt E4B (`family: "gemma4"`).

| Key | Default | Meaning |
| --- | --- | --- |
| `max_seqs` | `"auto"` (funded by the session pool) | Concurrent decode sequences (positive count, or `"auto"`). Values above `1` disable single-token CUDA graph capture; decode windows still execute in exact chunks of at most eight rows. |
| `prompt_rows` | device-derived | Prompt tokens processed per prefill chunk (`8` to `4,096`). |
| `kv_cache` | on (`$XDG_CACHE_HOME/fifi/kv`) | Disk prefix cache options (`dir`, `quota_bytes`, `enabled`). |

## `slo`

Per-engine latency SLO observation, admission control, and adaptive prefill chunking (`engines[].slo`). Runtime updates are also available via `PUT` / `PATCH /v1/engines/{id}/slo`.

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `"enforce"` when `ttft_ms`/`tpot_ms` set, `"observe"` when `adaptive_chunk` set, else `"off"` | `"off"`, `"observe"`, `"enforce"`, or `"auto"`. |
| `ttft_ms` | unset | Target time-to-first-token threshold in milliseconds (`> 0`). |
| `tpot_ms` | unset | Target time-per-output-token threshold in milliseconds (`> 0`). |
| `prefill_chunk` | unset | Explicit prefill chunk bound in tokens (`>= 1`) to bound decode head-of-line stalls. |
| `adaptive_chunk` | `false` (`true` when `itl_target_ms` is set) | Adjust prefill chunk size dynamically from observed inter-token latency. |
| `itl_target_ms` | unset | Target decode inter-token latency in milliseconds (`> 0`) for adaptive chunking. |

## `flash_next`

Options for `qwen3_8_flash_next` (experimental).

| Key | Default | Meaning |
| --- | --- | --- |
| `cuda_decode` | `true` on `native-cuda` Linux unless MLX keys exist, else `false` | Serves the model on CUDA. |
| `prefill_chunk` | `16` | Rows per chunked-prefill piece, `1` to `2,048`. |
| `prefill_rows` | `256` | Rows per device prefill step, `1` to `2,048` (`1` selects per-token prefill). |
| `ring_rows` | `32` | Shared prefill expert-ring row threshold on CUDA (`1` to `2,048`). |
| `expert_stats` | unset | Optional path to a popularity-profile JSON file for pre-warming hot experts. |
| `context` | auto-planned (`>= 4,096`) | KV positions on CUDA, a multiple of `4` from `4` to `262,144`. |
| `kv_format` | `f16` | KV storage on card (`f16` only; `int8` is refused). |
| `max_seqs` | `1` | CUDA GGUF only: positive concurrent decode sessions hosted by the pooled executor. Each session owns an independent Flash-Next state arena and PLE feed over the shared weights. Decode windows run in exact chunks of at most eight rows: stateless projections, hyper reads, the router and the head run over the rows, while stateful mixer kernels and routed experts stay per row over each session's own state. Values above `1` are refused on the MLX path. |

## `nemotron`

`nemotron35` requires `backend`, `context_limit`, and `prefill_chunk`. You may omit `cache_entries` and `max_seqs`.

| Key | Values | Meaning |
| --- | --- | --- |
| `backend` | `"cuda"`, `"cpu_reference"` | `cuda` requires `--features native-cuda` on Linux. Unconstrained greedy (`temperature: 0`) stays on the device argmax fast path; non-greedy, logit modifiers, `logprobs` and constrained requests use the shared host sampler (implemented and fixture-tested, not live-qualified). `cpu_reference` runs on CPU. |
| `context_limit` | `1` or more | Context limit in tokens. |
| `cache_entries` | `1` or more, or omitted | Decoded expert tensors in host RAM. Omitting it auto-sizes to 85% of available host budget and trims the `12 GiB` CUDA cache request to fit VRAM. |
| `prefill_chunk` | `1` to `context_limit` | Prompt tokens per step. |
| `max_seqs` | `1` (default) or positive | Concurrent decode sessions over one shared stack. Each session owns independent Mamba recurrent and attention K/V state while weights, expert caches and the projector are shared. Decode windows run in exact chunks of at most eight rows: Mamba and attention stay per row over each session's own state, while the routed MoE uses its multi-row exact path. Hybrid CPU-routed stacks fall back to sequential one-row steps. |

## `residency`

Opt-in single-GPU dynamic model-residency manager. Omitting `residency` leaves automatic model swapping off.
See [Share one GPU across multiple models](../how-to/single-gpu-residency.md) for an end-to-end three-model example.

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `max_resident` | yes | | Maximum concurrently loaded workers (`1` to `4`; values above `1` require `>= 2` engines, explicit `co_resident_admission: true` or `FIFI_RESIDENCY_CO_RESIDENT=1`, and distinct enabled `kv_cache.dir` paths). |
| `co_resident_admission` | no | `false` | Opt-in switch for `max_resident` of `2` to `4` enforcing serialized `switch_lock` loader-derived pre-spawn checkpoint resolution, discrete VRAM + `ResourceLedger` + `HostLedger` aggregate admission (failing closed on unified-memory hosts), and HTTP `409` `memory_plan` refusal before spawning while keeping live residents intact. Stays default-off until RTX 3090 qualification passes; `false` or `FIFI_RESIDENCY_CO_RESIDENT=0` preserves single-resident rollback. |
| `initial_engine` | no | unset | Optional engine `id` to preload at coordinator startup; when unset, all engines start dormant until requested. |
| `drain_timeout_secs` | no | `120` | Maximum seconds to wait for a graceful worker shutdown and disk-cache durability drain before `SIGKILL` (`1` to `600`). |
| `load_timeout_secs` | no | `300` | Maximum seconds to wait for a newly spawned worker to report `/ready` (`5` to `900`). |
| `vram_tolerance_mib` | no | `256` | Allowed post-unload VRAM delta above the startup baseline in MiB (`0` to `16,384`). |

## `fake`

Test engine that replies with fixed text and loads no weights.

| Key | Default | Meaning |
| --- | --- | --- |
| `reply` | `Hello from the fake engine.` | Text returned in every reply. |
| `token_delay_ms` | `0` | Delay before each token, in milliseconds. |
