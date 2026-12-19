# Serve a model without a config file

`fifisrv serve` starts a single model from a local path, a model name, or a Hugging Face repository. It runs the same startup validation and memory admission checks as `--config`.

```sh
export ENGINESRV_API_KEY=my-secret-key
fifisrv serve --model ~/models/qwen3.6/Qwen3.6-35B-A3B-Q4_K_M.gguf
```

The server listens on `127.0.0.1:18791` by default and reads the API key from `ENGINESRV_API_KEY`. When `ENGINESRV_API_KEY` is unset or empty on `fifisrv serve`, the server creates (or reuses) a `0600` 64-hex-character loopback key at `$XDG_CONFIG_HOME/fifi/loopback-key` (`~/.config/fifi/loopback-key`) and prints its path on standard error (`--config` starts still require the configured environment variable to be set). When `ENGINESRV_API_KEY` is unset, a simplified start also accepts `FIFI_API_KEY`, the variable the getting-started configuration names.

Wait for `curl --fail http://127.0.0.1:18791/ready` to return ready before sending requests; see [Connect a client](clients.md).

`fifisrv serve` leaves `prefix_reuse` unset in its synthesized configuration so each family's qualified default applies automatically (see [`prefix_reuse`](../reference/configuration.md#top-level)): conversation reuse is enabled where it is qualified for the model and backend, and disabled otherwise. To disable reuse explicitly or configure multiple engines, print the generated configuration with `--print-config`, set `"prefix_reuse": false` (or adjust entries), and launch with `--config`.

## What `--model` accepts

| Argument | What the server loads |
| --- | --- |
| A directory | The checkpoint inside it (`qwen3_6_35b_a3b`, `qwen3_8_27b_dense`, `inkling2_mini`, `flint`, or a single-architecture GGUF directory). |
| A `.gguf` file | That file, reading embedded tokenizer and chat-template metadata from its header unless `--tokenizer-dir` overrides it. |
| A plain name, such as `qwen3.6` | A matching local model searched in order across `$FIFI_MODELS_DIR` (`~/models`), `$OLLAMA_MODELS` (`~/.ollama/models`, supporting `name:tag`), and the Hugging Face hub cache. Multiple matches in one store fail closed and list their paths. |
| `org/repo` or `org/repo:QUANT` | A GGUF repository on Hugging Face. Downloads one quantization into the hub cache and serves it; without `:QUANT`, picks the largest quantization that fits the GPU at the default context (otherwise the smallest) and logs the reason. |
| Omitted (`fifisrv serve`) | The most recently modified local model that this build can serve, logging which model was chosen and any newer ones skipped. |

GGUF auto-detection maps `qwen35moe` to `qwen3_6_35b_a3b`, `gemma4` to `gemma4` (Bolt E4B), `raon1` to `raon1`, `flint` to `flint`, `minicpm5_moe` to `minicpm5`, `nemochonk` to `nemochonk`, and Inkling text GGUFs (`inkling2` / `inkling2_loop`) to `inkling2_mini` on Apple Silicon. `qwen4exp` (Flash-Next GGUF) refuses standalone detection because its quantized kernels are missing. SenseNova-Loop requires `--family sensenova`. `nemochonk` serves from either the pinned split GGUF set or the official consolidated safetensors checkpoint directory (`params.json` + `consolidated.safetensors.index.json`). On a `native-cuda` Linux build the GGUF backend executes dense `Q8_0`/`F32` projections on CUDA through the shared projector and places fitting native GGML MXFP4 routed-expert layers in VRAM through the shared expert tier, pins as many remaining layers as the admitted host budget allows in host RAM, and streams the rest through the shared CUDA dense-GEMV path, with ineligible dense tensors falling back to the host; the consolidated checkpoint backend and non-CUDA builds remain on the host CPU. Both backends require the official Tekken v15 `tekken.json` asset as the tokenizer authority, read from `--tokenizer-dir` when given or from the model directory (for a GGUF file, its parent directory) otherwise. Embedded GGUF tokenizer metadata is compared with the official asset and any mismatch is refused; a missing `tekken.json` is refused rather than silently falling back to GGUF metadata. Families that require multi-field configuration (`inkling2_loop`, `mellum2_1`, `nemotron35`, `qwen3_8_flash_next`) use `--config`; see [Models](../reference/models.md).

## Options

| Option | Meaning |
| --- | --- |
| `--tokenizer-dir <dir>` | Read tokenizer files from `<dir>` instead of the model path or embedded GGUF header. |
| `--family <name>` | Override family detection (`qwen3_6_35b_a3b`, `qwen3_8_27b_dense`, `inkling2_mini`, `sensenova`, `gemma4`, `raon1`, `flint`, `minicpm5`, `nemochonk`; multi-field families use `--config`). |
| `--context <n>` | Context limit in tokens (supported on `qwen3_6_35b_a3b`, `qwen3_8_27b_dense`, `inkling2_mini`, `raon1`, `minicpm5`, `nemochonk`, `sensenova`, and `flint`; rejected on `gemma4`). |
| `--kv f32\|q8\|bf16` | KV cache format (`qwen3_6_35b_a3b` and `qwen3_8_27b_dense` only). |
| `--listen <addr>` | Loopback listen address (`127.0.0.1:<port>` or `[::1]:<port>`). |
| `--web` | Serve the built web UI from `web/dist` at `/` (auto-discovered relative to the binary or working directory). See [Use the web UI](web-ui.md). |
| `--web-dir <dir>` | Serve the built web UI from `<dir>` at `/`. |
| `--purge-kv-cache` | Remove existing `kv-*.fifikv` snapshots in configured disk-cache directories before starting (accepted before `serve` or `--config`). |
| `--slo-mode <off\|observe\|enforce\|auto>` | Enable per-engine latency SLO observation or admission control. |
| `--slo-ttft-ms <ms>` | Target time-to-first-token SLO bound in milliseconds (`> 0`). |
| `--slo-tpot-ms <ms>` | Target time-per-output-token SLO bound in milliseconds (`> 0`). |
| `--slo-prefill-chunk <tokens>` | Bound prefill chunk size in tokens (`>= 1`) for SLO interleaving. |
| `--slo-adaptive-chunk` | Adjust prefill chunk size dynamically from observed decode inter-token latency. |
| `--slo-itl-target-ms <ms>` | Target inter-token latency in milliseconds (`> 0`) for adaptive chunking. |
| `--print-config` | Print the equivalent JSON configuration file to standard output and exit `0`. It never downloads a model: for a hub repository that is not in the cache it refuses and names the next step. |

See the [configuration reference](../reference/configuration.md) for all JSON keys.

## Downloads

Downloads via `org/repo` share the local Hugging Face hub cache:

| Variable | Meaning |
| --- | --- |
| `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` | Access token for gated or private repositories (`HF_TOKEN` takes precedence). |
| `FIFI_HF_ENDPOINT` or `HF_ENDPOINT` | Hub endpoint URL for mirrors (`FIFI_HF_ENDPOINT` takes precedence). |
| `FIFI_HF_HUB`, `HF_HUB_CACHE`, or `HF_HOME` | Hub cache directory, in that order of precedence (`HF_HOME` uses `HF_HOME/hub`). |
