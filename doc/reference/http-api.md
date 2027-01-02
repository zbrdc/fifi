# HTTP API

`fifisrv` serves the routes below on its configured `listen` address (default `127.0.0.1:18791` on `fifisrv serve`).
The address is loopback by default. A configuration file needs `allow_lan` for a non-loopback address.
`fifisrv serve` accepts a loopback address only.
The full schema contract is in [`api/openapi.yaml`](../../api/openapi.yaml).

## Routes

| Method and path | Auth needed | Purpose |
| --- | --- | --- |
| `GET /health` | no | Answers `{"status":"ok"}` while the process runs. |
| `GET /ready` | no | `200 {"status":"ready"}` when at least one engine is ready or busy (or dynamic residency is active). Otherwise `503` with code `not_ready` and per-engine states. |
| `GET /`, `GET /assets/{*path}` | no | Static web UI shell and hashed assets (mounted only when `--web`, `--web-dir`, or `web_dir` is set). |
| `POST /v1/web-session`, `DELETE /v1/web-session` | primary key (`POST`) / session (`DELETE`) | Loopback cookie exchange (`HttpOnly; SameSite=Strict` `fifi_session`) for the web UI when `web_dir` is enabled. Refusals (non-loopback peer, cross-origin request, failed creation) keep their status codes and carry the standard JSON error body. |
| `GET /metrics` | yes | Prometheus text exposition `0.0.4`: request/token/TTFT/TPOT/ITL/SLO histograms, KV disk/session-park gauges, and optional 1 Hz NVML GPU power/energy/temp/clocks (`FIFI_NVML_TELEMETRY=1`). |
| `GET /v1/models` | yes | Model names, each with the engines serving it and their states. |
| `GET /v1/system` | yes | Build, host, and engine facts, settings, and capabilities. No GPU probe. See [Monitor routes](#monitor-routes). |
| `POST /v1/chat/completions` | yes | OpenAI-style chat completion, with or without streaming. |
| `POST /v1/completions` | yes | Raw text completion of one prompt string, with or without streaming (no chat template). |
| `POST /v1/responses` | yes | Stateless OpenAI Responses API, with or without streaming. See [Responses](#responses). |
| `POST /v1/score` | yes | Conditional token and sequence scoring with raw model probabilities (`fifi` extension). See [Scoring](#scoring). |
| `POST /v1/messages` | yes (`Bearer` or `x-api-key`) | Anthropic-style Messages request, with or without streaming. |
| `POST /v1/messages/count_tokens` | yes (`Bearer` or `x-api-key`) | Token count of a Messages prompt without generation. |
| `POST /v1/token/encode` | yes | Token IDs of raw `text` or template-rendered `messages`. |
| `POST /v1/token/decode` | yes | Decoded text of an array of token IDs. |
| `POST /v1/apply-template` | yes | Rendered prompt string produced by the chat template. |
| `POST /v1/spell-check` | yes | Suspected misspellings of `text` or of user message content, with suggestions; prompts are never changed. |
| `GET /v1/sampler-trace` | yes (tenant-scoped) | Armed sampler-trace packet `?id=<reply id>`. See [Sampler trace](#sampler-trace). |
| `GET /v1/telemetry` | yes | GPU rows sampled via `nvidia-smi`. See [Monitor routes](#monitor-routes). |
| `GET /v1/recent-requests` | yes | Last 64 completed request-log rows plus active in-flight requests. See [Monitor routes](#monitor-routes). |
| `GET /v1/logs` | yes | Recent server log lines. |
| `GET /v1/route-trace` | yes | Last 16 MoE decode routing steps (`404` unless `Q36_ROUTE_STAGE=1`). |
| `GET /v1/slo`, `GET /v1/engines/{id}/slo` | operator key only | Inspect process-wide and per-engine SLO state, rolling goodput, and chunking settings. |
| `PUT /v1/engines/{id}/slo`, `PATCH /v1/engines/{id}/slo` | operator key only | Replace or patch an engine's SLO mode, latency bounds, or prefill chunking at runtime. |
| `GET /v1/engines` | yes | List configured and dynamically launched engines (plus residency switch receipts when `residency` is active). |
| `POST /v1/engines`, `DELETE /v1/engines/{id}` | yes | Dynamically start or stop an engine (requires `supervised_engines: true`). |
| `POST /v1/engines/{id}/stage` | operator key only | Start advisory page-cache warming for a dormant managed engine before a model switch. |
| `GET /v1/hf/search`, `GET /v1/hf/tree` | yes | Search Hugging Face repositories and list repository files. |
| `GET /v1/hf/cache`, `DELETE /v1/hf/cache` | yes | List or delete cached models in the local Hugging Face hub cache. |
| `GET /v1/hf/downloads`, `POST /v1/hf/downloads`, `DELETE /v1/hf/downloads/{id}` | yes | List, start, or cancel Hugging Face model downloads. |

## Authentication and multi-tenancy

No credential is required by default. Set `ENGINESRV_REQUIRE_API_KEY` to `1`, `true` or `on` to require the API key described below. Leave it unset, or set it to `0`, `false` or `off`, to require none. An empty value counts as unset. Any other value stops startup. A non-loopback listen without the requirement on also stops startup. A configuration that names `tenant_keys_env` without the requirement on also stops startup.

Without a key, any process on the machine can run inference on this server. Browsers that send `Sec-Fetch-Site` (Chrome 76+, Firefox 90+, Safari 16.4+) do not let a page on another origin run inference. While the requirement is off, the server checks this header on its authenticated routes. It refuses a request that carries the header with a value other than `same-origin` or `none`. For a request that carries this browser-set header, it also refuses a `Host` or `Origin` that names a non-loopback authority. That closes a DNS-rebinding page whose domain resolves to `127.0.0.1`. The answer is `403` with code `forbidden` on OpenAI-style routes and `permission_error` on `/v1/messages*`. The browser sets `Sec-Fetch-Site` and page script cannot set it. A simple cross-origin `POST` to a raw-body route such as `/v1/chat/completions` therefore never runs. Non-browser clients omit `Sec-Fetch-Site` and may use their own `Host`. Public routes (`/health`, `/ready`, `/`, `/assets/*`) are outside this check. A browser UI on another port sends `same-site` or `cross-site`, so it needs the key requirement on. The Vite dev proxy forwards the browser's `same-origin` value and keeps working keyless.

Send the API key as `Authorization: Bearer <key>`.
- **Primary operator key (`api_key_env`)**: Grants access to all authenticated routes, including `/v1/slo*`, `/v1/engines/{id}/stage`, and `/v1/web-session`. With the requirement on and `ENGINESRV_API_KEY` unset, `fifisrv serve` auto-provisions `~/.config/fifi/loopback-key`. When `ENGINESRV_API_KEY` is unset it first accepts `FIFI_API_KEY`, the variable the getting-started configuration names.
- **Per-tenant keys (`tenant_keys_env`)**: Optional distinct bearer tokens per tenant. Tenant keys authenticate generation and read routes, isolate `/v1/sampler-trace` entries by tenant so one tenant cannot read another's traces, and receive `403 forbidden` on operator-only `/v1/slo*` and `/v1/engines/{id}/stage` routes.
- **Anthropic header (`x-api-key`)**: Accepted on `/v1/messages` and `/v1/messages/count_tokens` in place of `Authorization: Bearer` (when `x-api-key` is present, only that header is checked; `fifi_session` cookies are not accepted on `/v1/messages*`).
- **Loopback web session (`fifi_session`)**: Same-origin loopback browser cookie minted by `POST /v1/web-session` when `web_dir` is enabled.

A missing or invalid key returns `401`.

## Sampler trace

`POST /v1/chat/completions` accepts the request-body boolean `"x-sample-trace": true` (default `false`; HTTP headers of that name are ignored). When top-level `"sample_trace": true` is enabled in the server config, arming a request records each sampled token's kept candidates and probabilities and serves them at `GET /v1/sampler-trace?id=<reply id>` (`Cache-Control: no-store`). Without `"sample_trace": true`, an armed request returns `400`.

The ring retains up to four traces per tenant within a global position budget, evicting the oldest (`404` when unknown, evicted, or owned by another tenant). Captured packets contain unredacted reasoning and tool-call tokens alongside candidate probabilities.

## Chat completions

Request fields on `POST /v1/chat/completions`:

| Field | Default | Notes |
| --- | --- | --- |
| `model` | | Model name from `/v1/models`. Optional when `x-engine` or a previously bound `x-session` selects the engine. |
| `messages` | required | Chat conversation array. |
| `stream` | `false` | Server-sent events ending with `data: [DONE]`. |
| `max_tokens` | remaining context | Legacy token cap; omitted uses the engine's remaining context (an explicit value is clamped to fit). |
| `max_completion_tokens` | remaining context | Preferred OpenAI token cap (`null` counts as absent; wins over `max_tokens` when both are sent); omitted uses the engine's remaining context. |
| `temperature` | `generation_config.json`, else `0.7` | `0` to `2` (`0` selects greedy decoding). |
| `top_p` | `generation_config.json`, else `1.0` | `0` to `1`. |
| `top_k` | `generation_config.json`, else `0` | `0` disables top-k filtering. |
| `min_p` | `0` | `0` to `1`. Keep tokens whose probability is at least `min_p` times the largest kept probability; applied after `top_p`. |
| `typical_p` | `1` | `0` to `1`. Entropy-aware typical sampling; `1` keeps every token. |
| `presence_penalty` | `0` | `-2` to `2`. Additive penalty for tokens that already appeared. |
| `frequency_penalty` | `0` | `-2` to `2`. Additive penalty scaled by generated frequency. |
| `repetition_penalty` | `1` | Greater than `0`, at most `4`. Multiplicative penalty on generated tokens; `1` is neutral. |
| `logit_bias` | none | Object mapping token ids to biases in `-100` to `100`. Token ids outside the vocabulary return `400`. |
| `seed` | random | Non-negative integer. The same seed and request reproduce the same tokens, including each sibling of `n > 1`. |
| `n` | `1` | `1` to `8` independent completions. Each sibling has its own deterministic RNG stream. |
| `min_tokens` | `0` | Non-negative integer, at most the effective output cap. Suppresses EOS until this many non-EOS tokens have been generated. |
| `logprobs` | `false` | `true` records generated-token log probabilities. |
| `top_logprobs` | `0` | `0` to `20`; requires `logprobs: true`. |
| `stream_options.include_usage` | `true` | When streaming, emit the final usage chunk. |
| `stop` | none | Stop string or array of strings matched on decoded text. |
| `tools` | none | OpenAI function tool definitions. |
| `tool_choice` | `auto` | `none`, `auto`, `required`, or a named function object. A forced choice cannot be combined with a JSON output constraint. |
| `response_format` | `text` | `text`, `json_object` or `json_schema`. JSON constraints cannot be combined with a forced `tool_choice`. An engine that does not enforce output constraints refuses them with `400`; `GET /v1/system` reports `grammar_constrained` per engine. |
| `x-thinking` | `default` | `on`, `off`, or `default` (`400` on an engine that does not accept a thinking override, such as model-controlled `flint`). |
| `chat_template_kwargs` | none | Accepts `enable_thinking` (`true` or `false`). |
| `reasoning_effort` | none | `none`, `minimal`, `low`, `medium`, `high`, or `xhigh` matching `engines[].capabilities.thinking.efforts` on `GET /v1/system`. |
| `x-engine` | none | Target engine `id` directly (overrides `model`; unknown ID returns `404`). |
| `x-session` | none | Sticky routing key (`1`..`128` ASCII graphic chars, 256-entry LRU): binds to the serving engine on first use and routes subsequent requests with the same `x-session` to that engine. Unbound `x-session` with neither `model` nor `x-engine` returns `404`. |

By default the `generation_config.json` defaults cover `temperature`, `top_p`, and `top_k` only: the server does not read the other members of that file (`do_sample`, `repetition_penalty`, `min_p`, ...), so a file with `do_sample: false` and unset fields resolves to the contract defaults above. This is a compatibility decision for three numbers, not Hugging Face `GenerationConfig` parity.

A server started with `FIFI_SAMPLING_FILE_EXTENSIONS=1` applies a second policy to the same file. `do_sample: false` makes that engine's default greedy (`temperature` 0), and a file `repetition_penalty` in `(0, 4]` is the default of a request that omits the field. A request's own `temperature` above 0 still samples, and a request's `repetition_penalty` replaces the file's. An absent key or JSON `null` changes nothing; a `do_sample` or `repetition_penalty` of the wrong type, or a penalty outside the bounds, refuses the engine start. Every other member stays ignored. `GET /v1/system` reports the defaults each engine loaded under `sampling_defaults`, including `repetition_penalty` and `sampling_file_extensions`, which states whether this policy read the file. With `n` greater than `1` and no request `temperature`, every choice is the same greedy sequence; set `temperature` above `0` for distinct choices.

Reply messages include `content`, optional `tool_calls`, and optional `reasoning_content`, with `finish_reason` of `stop`, `length`, or `tool_calls`.
`usage` reports `prompt_tokens`, `completion_tokens`, `total_tokens`, plus `reused_tokens` and `prompt_tokens_details.cached_tokens` unless `ENGINESRV_CACHE_USAGE=0`.

## Responses

`POST /v1/responses` implements the stateless OpenAI Responses API over the same engine, tool, and prefix-reuse pipeline as chat completions:

- **Accepted fields**: `model`, `input` (string or array of `message`, `reasoning`, `function_call`, and `function_call_output` items), `instructions`, `tools` (`function`, `custom`, and `namespace` tools), `tool_choice` (`"auto"`, `"none"`, `"required"`, or a named function), `reasoning` (`effort`, `summary`), `max_output_tokens`, `min_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `seed`, `stream`, `store` (`false` or omitted), `x-engine`, `x-session`, and `x-thinking`.
- **Stateless contract**: `store: true`, `previous_response_id`, `conversation`, `background: true`, `include` and hosted built-in tools return `400`. `text.format` of `json_object` or `json_schema` is accepted, and cannot be combined with a forced `tool_choice`.
- **Streaming & usage**: `stream: true` emits `response.created`, `response.in_progress`, output item and content delta events, and terminal `response.completed` / `response.incomplete` / `response.failed` events. `usage` reports `input_tokens`, `input_tokens_details.cached_tokens`, `output_tokens`, `output_tokens_details.reasoning_tokens`, and `total_tokens`.

## Completions

`POST /v1/completions` continues one non-empty `prompt` string without applying a chat template or adding a BOS token. Special token strings (such as `<|im_end|>`) tokenize directly, and raw output text is returned unparsed. Prefix boundaries are not saved or restored on this route.

Accepted fields: `model`, `prompt`, `stream`, `max_tokens` (omitted uses the engine's remaining context), `min_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `seed`, `n` (`1` to `8`), `logprobs` (`0` to `5`), `stream_options.include_usage`, `stop`, `x-engine`, and `x-session`. `echo: true` and non-null `best_of` or `suffix` return `400`. Request bodies over `16 MiB` return `400`.

## Scoring

`POST /v1/score` is a documented `fifi` extension, not OpenAI compatibility. It scores a prompt and an optional continuation with the raw model distribution and reports per-token log-probabilities, the greedy argmax and runner-up, the top-two margin, the full-vocabulary entropy, and the top-N entries. `nll`, `mean_logprob`, `perplexity`, and `entropy` cover the continuation only; `entropy` is the full-distribution entropy, never the entropy of the truncated top-N report. Each continuation token also reports `bytes`, the UTF-8 byte length of its decoded text, and the reply adds `bits` (`nll / ln 2`), `continuation_bytes` (the sum of those lengths) and `bpb` (`bits / continuation_bytes`, `null` when the continuation has no bytes); these are the shared primitives the model-evaluation framework uses for bits-per-byte, attributed with the engine's own tokenizer. The first prompt token has no preceding row, so `prompt_logprobs[0]` is always `null`.

Accepted fields: `model`, `x-engine`, `x-session`, exactly one of `prompt` or `prompt_tokens`, at most one of `continuation` or `continuation_tokens`, `top_n` (`0` to `100`, default `5`), and `include_prompt_logprobs` (default `false`). Text is tokenized as written with no start token; token ids are used directly. A `-inf` logit is an intentional mask (zero probability): masked ids are excluded from argmax, runner-up, top-N, and entropy, a masked selected token is refused, and a row with fewer than two unmasked ids is refused. NaN and `+inf` are refused as unexpected model outputs. A request that sets both forms of a region, neither prompt form, or a sampling field (`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, penalties, `logit_bias`, `seed`, `stop`, `stop_tokens`, `logprobs`, `best_of`, `n`, `stream`) gets `400`: the score is always the raw distribution, never a sampling-transformed one. The prompt and continuation together must fit below the engine's context limit. The request runs through the same admission, queue, cancellation, session isolation, and request-log accounting as generation; an executor that cannot expose a logits row advertises `capabilities.token_scoring: false` on `GET /v1/engines` and refuses with `400` rather than fabricating a score. Scoring is hardware-qualified for Qwen3.6 on CUDA with a single session (`max_seqs: 1`); every other engine that advertises the capability serves an implemented score that has not been qualified on hardware. When `include_prompt_logprobs` is false and prefix reuse is available on the selected executor, the route restores the longest matching saved prompt prefix and saves the newly computed scored prefix through the same prefix store, lattice alignment, semantic anchors, request reset and telemetry as generation. Reuse appears in the request log as `reused_tokens` and the `prefix_*` fields, not in the score body. Setting `include_prompt_logprobs: true` bypasses prefix restore so every prompt token is scored from fresh prefill.

## Token, template and spell-check routes

`POST /v1/token/encode`, `POST /v1/token/decode`, `POST /v1/apply-template`, and `POST /v1/spell-check` run on the selected engine's tokenizer, chat template or spell-check dictionary without queuing a GPU job (answering even while an engine loads or after load failure):

- `POST /v1/token/encode`: takes `text` or `messages` (never both, plus optional `tools`, `tool_choice`, `x-thinking`, `chat_template_kwargs`, `reasoning_effort` with `messages`) and returns `{"tokens": [...], "length": n}`.
- `POST /v1/token/decode`: takes `tokens` (integers `0..vocab_size`, up to `context_limit` items) and returns `{"text": "..."}` with special tokens omitted.
- `POST /v1/apply-template`: takes `messages` (and optional template controls) and returns `{"prompt": "..."}`.
- `POST /v1/spell-check`: takes `text` or `messages` (the checks of the chat route apply to `messages`) and an optional `suggestions` (default `true`; `false` reports detection only), and returns `{"dictionary", "dictionary_sha256", "word_lists", "count", "truncated", "truncation", "issues": [...]}`: the word list's file name, the SHA-256 of its bytes followed by the bytes of every word list loaded, and the file names of those word lists in load order (`word_lists`: the shipped ones when the entry omits `spell_check_terms`, else the files it names; empty for an explicit empty list), together the provenance of every suggestion (directories are never returned), the number of issues returned, whether a bound stopped the scan and which one, and each issue `{"index", "start", "end", "word", "suggestions"}` — `start` and `end` are byte offsets of the unknown word, `suggestions` holds up to three nearest words from the engine's dictionary, and `index` is the message's position for `messages` (`null` for `text`). One request is served under one set of bounds, shared by every message: at most 32 suggestion searches (a word searched once keeps its suggestions for every later occurrence), at most 1,000 issues and at most 1 MiB of text examined; a request that reaches a bound answers with `truncated: true` and the bound in `truncation`. At most two requests run at once, so the route cannot crowd out inference; a request that finds no slot gets 503. Detection is a dictionary lookup per word; a suggestion search costs milliseconds per unknown word, so a composer checks as the user types with `suggestions: false` and asks for suggestions for one word at a time. With `messages` only user-role content is checked. Code blocks, inline code, and any token holding a path, domain, file name or URL are never reported; acronyms, CamelCase and identifiers are never reported. The engine never changes a prompt: this route reports, and the client decides, whether by showing the list to the user or by asking the model for a context-aware fix. An engine whose entry sets no `spell_check` dictionary, or whose dictionary could not be loaded, gets 400.
## Messages

`POST /v1/messages` and `POST /v1/messages/count_tokens` implement the Anthropic Messages API. `model` (unless bound via `x-session` or `x-engine`), `max_tokens`, and `messages` are required; `system`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`, `tools`, `tool_choice` (`auto` or `none`), `thinking` (`enabled`, `adaptive`, or `disabled`), and `metadata` are optional.

Replies contain `text`, `thinking`, and `tool_use` content blocks, with `usage.cache_read_input_tokens` reporting tokens served from a saved prefix and `input_tokens` counting the remainder.

## Monitor routes

- `GET /v1/system`: Crate version, compiled backends, host memory/CPU/I/O counters, top-level `capabilities` (`sample_trace`, `supervised_engines`, `route_trace`, `grammar_constrained`, `launch_families`), and per-engine states, resolved context limits, sampling defaults, scheduler/execution/expert-placement details, and `capabilities` (`prefix_reuse`, `prefix_reuse_reason`, `route_trace`, `token_scoring`, `context_limit_override`, `kv_dtypes`, `thinking`). `prefix_reuse_reason` states why reuse is on or off: the family default's reason when no key is set, or the configuration key that decided it. Top-level `grammar_constrained` is true only when every engine enforces output constraints, and each engine entry carries its own `grammar_constrained`. A request with `response_format`, `text.format`, or a forced `tool_choice` is refused with `400` when the selected engine does not enforce them. Each engine also retains the settings rows `config effective` prints (`settings`, each with its origin); for the spell check, `spell_check` is the dictionary's file name or `off`, and `off: <reason>` when the dictionary or a word list failed to load, the reason naming the file and the line but never a directory, and `spell_check_terms` is the word lists loaded by file name, `none` for the dictionary alone, or `off` with the spell check. Does not probe GPU drivers at runtime; use `fifisrv doctor` for hardware preflight.
- `GET /v1/telemetry`: 2-second cached GPU snapshot from `nvidia-smi` (index, name, utilization, VRAM used/total, temperature, power). Returns `200` with empty `gpus` and an `error` string if `nvidia-smi` is absent.
- `GET /v1/recent-requests`: Returns `{"requests": [...], "active": [...]}` containing the last 64 completed request-log rows (newest first) alongside currently running requests.
- `GET /v1/route-trace`: Last 16 MoE decode routing steps when started with `Q36_ROUTE_STAGE=1` (`404` otherwise).

## Engine accounting rows

`GET /v1/engines` may include an `accounting` snapshot on a row when an execution owner currently publishes one. It is one immutable report assembled at a lifecycle boundary and exposed on the worker's own row; internal accounting publication is the owner's `AccountingSlot` boundary, while the parent-visible row is the snapshot the router reads from that slot (or the health poll copies from a supervised worker's row). When no snapshot exists or an allocation transition is underway, the field is absent.

The snapshot names the `worker_instance_id` that produced it, `reservation_id` (nullable when unbound), `commitment_version`, `allocation_generation`, `snapshot_sequence`, and per-domain/category `categories` rows (`domain`, `category`, `finalized_requirement_bytes`, `backed_bytes`, `occupied_bytes`, `live_bytes`, `retained_bytes`, `sidecar_bytes`, `outstanding_credit_bytes`). Absent figures are `null`, never zero. The rows are diagnostic and for cross-validation against the parent's aggregate view; no reservation is released from an accounting row or a report alone. The residency parent selects the row by engine identity, binds it to the worker instance and parent commitment, and releases capacity only from verified excess decided by the existing resource owner; a missing, stale, unbound, incomplete, or contradictory report keeps the conservative commitment.

## Errors and engine states

OpenAI-style routes return `{"error": {"message": "...", "code": "..."}}` (including partial `usage` when an error occurs after execution begins); `/v1/messages*` uses the Anthropic error envelope.

| Status | Code | Meaning |
| --- | --- | --- |
| `400` | `bad_request` | Invalid syntax or unsupported request option. |
| `400` | `context_length_exceeded` | Prompt exceeds currently available session pool capacity below `context_limit`. |
| `401` | `unauthorized` | Missing or invalid API key / session cookie. |
| `403` | `forbidden` | Tenant API key attempted to call an operator-only route (`/v1/slo*`) with the requirement on, or a keyless server refused a cross-site browser request (`permission_error` on `/v1/messages*`). |
| `404` | `not_found` | Unknown route, model, `x-engine`, or unbound `x-session`. |
| `409` | `memory_plan`, `context_limit` | Request exceeds the engine's configured context limit or memory plan. |
| `422` | `checkpoint_failure` | Checkpoint failed validation or read. |
| `500` | `backend_error` | Execution error, or engine is in state `error` or `native-failed`. |
| `503` | `overloaded` | Engine queue is full, SLO admission rejected load, or worker is switching (includes `Retry-After` header). |
| `503` | `not_ready` | Returned by `/ready` while loading or failed. |

`/v1/models` and `/v1/engines` report each engine as `loading`, `ready`, `busy`, `error` (startup load failed), `stopped`, or `native-failed` (post-startup GPU fault). A native failure is terminal for the engine, and its worker process holds the device memory until the process ends. A worker that a front started (the supervisor or the residency manager, which mark it with `ENGINESRV_SUPERVISED`) exits with the engine's cause once no engine of that worker can serve. Replacement is demand-triggered: nothing respawns the worker on its own; under residency management `/v1/engines` reports the engine `error` with residency state `failed` ("the worker process ended; the next request replaces it") until a request for it makes the residency manager treat the dead worker as the switch victim, verify the device memory against its baseline and start a replacement that serves the request. A server started by hand keeps answering the failure until it is stopped.
