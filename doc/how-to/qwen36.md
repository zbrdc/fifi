# Run Qwen3.6

Run `Qwen3.6-35B-A3B` on Apple Silicon (native Metal GGUF or MLX safetensors) or on Linux with an NVIDIA GPU (CUDA GGUF).
A first build of fifi needs the [getting-started tutorial](../getting-started.md).

## On a Mac (Apple Silicon)

fifi supports two Apple Silicon execution paths for `Qwen3.6-35B-A3B`:

- **Native Metal (`--features native-metal`, GGUF)**: **Enabled by default on Apple M4 Max** (`>= 28 GiB` recommended Metal working set) up to `262,144` context. `FIFI_Q36_METAL=0` rolls back to MLX. `FIFI_Q36_METAL=1` opts in on other Apple Silicon SKUs, or with `FIFI_STEP_YARN_FACTOR=2.0` up to 512K. This path uses zero-copy `mmap` GGUF weights, the `Int8G32` Q8 KV cache, and single-sequence `SerialDecode`.
- **MLX (`--features native-mlx`, safetensors)**: Default on 16–24 GB or non-M4-Max Apple Silicon Macs. The default is also MLX for an MLX-only safetensors pack. The published MLX packs of this model are 4-bit. A higher-precision pack of a 35B model needs more unified memory than a 36 GB Mac has. The backend supports compiled multi-sequence decoding with a positive `max_seqs`. Automatic starts target the memory-funded session count, and the shared decode-window driver chunks it at the exact eight-row kernel bound. The backend also supports `step-state-v2` NVMe disk prefix caching. An experimental disk-streamed expert profile also serves on 16 GB Macs at 4,096 context.

Prerequisites on macOS:

- Xcode and command-line tools (`xcode-select --install`), plus `brew install cmake` for a `native-mlx` build.
- Network access on the first `native-mlx` build (fetches MLX sources) and `pip install -U huggingface_hub` for model downloads.

### Option A: Native Metal with GGUF (M4 Max 36 GB+)

1. Download a GGUF checkpoint of `Qwen3.6-35B-A3B`. The loader serves any valid conversion. In a directory with several files, the loader picks the largest file of the Qwen3.6 architecture, which for one model is its highest precision. A 36 GB Mac holds this 35B model only at about 4 bits per weight. A higher-precision file needs a larger machine:

   ```sh
   hf download ggml-org/Qwen3.6-35B-A3B-GGUF "<checkpoint>.gguf" --local-dir ~/models/qwen3.6-gguf
   ```

2. Build with `native-metal` (or `native-metal,native-mlx` to include MLX fallback) and serve:

   ```sh
   cd fifi/engine
   cargo build --release --bin fifisrv --features native-metal,native-mlx
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv serve --model ~/models/qwen3.6-gguf/"<checkpoint>.gguf" --context 32768
   ```

   The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require the key. The `ENGINESRV_API_KEY` line applies to that case only.

   Without `context_limit` on native Metal, Qwen3.6 defaults to `32,768` tokens and supports up to `262,144` by default on M4 Max.

### Option B: MLX safetensors with your own config

The repository ships no Qwen3.6 MLX config. Write one for your pack. These members are the 36 GB profile. They set a 30 GiB prefill budget, a 4 GiB allocator cache, and the 8-bit KV cache at 262,144 positions. The reserve is the plan sum:

1. Put an MLX safetensors pack of `Qwen3.6-35B-A3B` in a directory, for example `~/models/qwen3.6-mlx`.

2. Build with `native-mlx` and write `qwen36-mlx.json`:

   ```json
   {
     "listen": "127.0.0.1:18791",
     "api_key_env": "ENGINESRV_API_KEY",
     "prefix_reuse": false,
     "engines": [
       {
         "id": "q36",
         "family": "qwen3_6_35b_a3b",
         "model": "fifi-q36",
         "model_dir": "/Users/you/models/qwen3.6-mlx",
         "tokenizer_dir": "/Users/you/models/qwen3.6-mlx",
         "qwen36": {
           "cache_limit_bytes": 4294967296,
           "context_limit": 262144,
           "session_cap_bytes": 4294967296,
           "prefill_budget_bytes": 32212254720,
           "prefill_session_reserve_bytes": 8286699520,
           "activation_dtype": "bf16",
           "kv_dtype": "q8",
           "compile": true
         }
       }
     ]
   }
   ```

3. Start the server:

   ```sh
   cd fifi/engine
   cargo build --release --bin fifisrv --features native-mlx
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv --config qwen36-mlx.json
   ```

   The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require this key.

4. Wait until `curl http://127.0.0.1:18791/ready` returns `{"status":"ready"}`. Requests use `"model": "fifi-q36"`.

## On an NVIDIA GPU (RTX 3090 24 GB example)

Prerequisites on Linux:

- NVIDIA driver and CUDA 12 toolkit (`nvcc --version` reporting release 12.x, and CUDA 12.8+ for `INFERENCE_CUDA_ARCHS=120` on RTX 50 series).
- Hugging Face CLI (`pip install -U huggingface_hub`), or let `fifisrv serve --model ggml-org/Qwen3.6-35B-A3B-GGUF` download into the hub cache.

1. Download a GGUF checkpoint of Qwen3.6-35B-A3B. The loader serves any valid conversion. In a directory with several files, the loader picks the largest file of the Qwen3.6 architecture, which for one model is its highest precision. A 24 GB card holds this 35B model only at about 4 bits per weight. A higher-precision file needs a larger card:

   ```sh
   hf download ggml-org/Qwen3.6-35B-A3B-GGUF "<checkpoint>.gguf" --local-dir ~/models/qwen3.6
   ```

2. The GGUF carries its own tokenizer. For a `--config` file with an explicit `tokenizer_dir`, point it at the four tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`) of the same model release as the checkpoint.

   Without `tokenizer_dir` on a GGUF path, `fifi` reads the embedded tokenizer from the GGUF header.

3. Build with the CUDA backend:

   ```sh
   cd fifi/engine
   cargo build --release --bin fifisrv --features native-cuda
   ```

   For faster single-architecture builds, set `INFERENCE_CUDA_ARCHS` (for example `INFERENCE_CUDA_ARCHS=86` for RTX 30 series or `89` for RTX 40 series).

4. Choose a shipped profile from `config/` (or run `fifisrv serve --model ~/models/qwen3.6/"<checkpoint>.gguf"` for automatic VRAM context sizing):

   | Profile | Context | Use it when |
   | --- | ---: | --- |
   | `qwen36-cuda-3090-kv8-prefix.json` | 180,224 | Default desktop 24 GB profile (`Int8G32` Q8 KV, and it tolerates up to `1.5 GiB` used by other GPU apps). |
   | `qwen36-cuda-3090-kv8-prefix-131k.json` | 131,072 | Fastest long-prompt startup with extra VRAM margin. |
   | `qwen36-cuda-3090-kv8-prefix-262k.json` | 262,144 | Full 256K ceiling. Needs a checkpoint file small enough to leave room: the published `Q4_K_M` file admits about 237,778 tokens, and the smaller `UD-IQ4_XS` and `UD-IQ3_XXS` files reach the ceiling. Use a headless 24 GB card. |

   See [Benchmarks](../explanation/benchmarks.md#context-capacity-on-one-24-gb-card) for quantization comparisons.

   A 24 GB card that should run 8-bit weights has a smaller-model example: `config/bolt-e4b-cuda-3090-q8.json` (Nemotron Bolt E4B `Q8_0`, auto-sized context).

5. Update `model_dir` and `tokenizer_dir` in your chosen profile, then start the server:

   ```sh
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv --config config/qwen36-cuda-3090-kv8-prefix.json
   ```

   The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require this key.

To verify the GGUF SHA-256 digest at load, set `qwen36.gguf_sha256`. The digest is compared with the file the loader selected. In a directory with several files, point `model_dir` at the file itself to choose it. One `fifisrv` process runs at most one in-process Qwen3.6 CUDA engine (use [dynamic single-GPU residency](single-gpu-residency.md) to rotate multiple models).

## Conversation prefix reuse

All shipped CUDA profiles enable `"prefix_reuse": true` (and default-on NVMe `kv_cache` spill plus Ampere+ idle-session parking).
On Apple Silicon MLX, an omitted `prefix_reuse` auto-enables reuse on hosts with sufficient memory. The MLX example above sets `"prefix_reuse": false` explicitly to keep `session_cap_bytes` at `4 GiB`. To enable reuse at `262,144` tokens on MLX, set `"prefix_reuse": true` and raise `session_cap_bytes` to at least `5770117120`. On native Metal, `"prefix_reuse": true` checkpoints Q8 KV and DeltaNet state within Metal's remaining working-set budget. Reuse is an optimization. Clients still need to send conversation history with each request.

## Troubleshooting startup refusals

A failure of every configured engine to load makes `fifisrv` print the refusal on standard error and exit with a non-zero code. The server does not stay up unready.

| Log message mentions | Cause | Fix |
| --- | --- | --- |
| GGUF architecture or tensor set | A truncated file or a file that is not a Qwen3.6 GGUF | Verify the file with `fifisrv check <path>` or re-download from `ggml-org/Qwen3.6-35B-A3B-GGUF`. |
| tokenizer file or SHA-256 | `tokenizer_dir` files are missing or do not match the pinned release | Use the tokenizer files of the checkpoint's own model release, or omit `tokenizer_dir` to use the embedded GGUF tokenizer. |
| free GPU memory / cuda admission | Requested context + workspace exceed free VRAM | Close other GPU processes (`nvidia-smi`), pick a smaller context profile, or use a smaller checkpoint file. |
| `session_cap_bytes` | MLX prefix reuse needs room for live state plus one saved prefix | Raise `session_cap_bytes` (for example `5770117120` at 262K Q8) or set `"prefix_reuse": false`. |
