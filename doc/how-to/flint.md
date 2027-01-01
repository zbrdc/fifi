# Run Flint

Flint (including Flint v1.1) is a mixture-of-experts model with 39.8B parameters, 2.5B of them active per token.
fifi serves Flint GGUF checkpoints natively on NVIDIA CUDA (`--features native-cuda`) and Apple Silicon Metal (`--features native-metal`), and serves Flint safetensors checkpoints on Apple Silicon via MLX (`--features native-mlx`).

If you have not built fifi before, follow the [tutorial](../getting-started.md) first.

## GGUF on NVIDIA CUDA (`native-cuda`) or Apple Silicon Metal (`native-metal`)

1. Build `fifisrv` with the native backend for your platform:

   ```sh
   cd fifi/engine
   # Linux / NVIDIA CUDA
   cargo build --release --bin fifisrv --features native-cuda
   # macOS / Apple Silicon Metal
   cargo build --release --bin fifisrv --features native-metal
   ```

2. Start the server directly against the GGUF file (omit `prefix_reuse` to inherit qualified defaults):

   ```sh
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv serve --model /path/to/"<checkpoint>.gguf" --context 65536
   ```

   The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require the key. The `ENGINESRV_API_KEY` line applies to that case only. The path names a model, not a conversion: the loader serves any valid Flint GGUF. A 24 GB card holds this 39.8B-parameter model only at about 4 bits per weight. A higher-precision conversion needs a larger card.

   Or write a JSON config file with explicit paths (optional `kv_cache` enables Honeycomb disk persistence across restarts):

   ```json
   {
     "listen": "127.0.0.1:18791",
     "api_key_env": "ENGINESRV_API_KEY",
     "engines": [
       {
         "id": "flint",
         "family": "flint",
         "model_dir": "/path/to/<checkpoint>.gguf",
         "tokenizer_dir": "/path/to/flint-v1.1-gguf",
         "context_limit": 65536
       }
     ]
   }
   ```

3. Wait for `curl --fail http://127.0.0.1:18791/ready` to return ready, then send requests with `"model": "flint"`; see [Connect a client](clients.md).

Notes for Flint GGUF:
- Conversation prefix reuse is enabled automatically on qualified Linux CUDA and Apple Silicon Metal GGUF serving when `"prefix_reuse"` is omitted from config. Set `"prefix_reuse": false` or `FIFI_FLINT_PREFIX_REUSE=0` to roll back.
- On discrete CUDA GPUs whose VRAM cannot hold all routed experts, shared host-pinned expert spillover activates automatically; tune the host spillover budget with `FIFI_HOST_EXPERT_BYTES`.
- On Apple Silicon Metal (`native-metal`), automatic serving is currently qualified for unified-memory working-set ceilings of at least `28 GiB` through `128K` context (qualification boundaries, not permanent architectural limits); set `FIFI_FLINT_METAL=1` to opt into larger contexts or other Apple Silicon SKUs, or `FIFI_FLINT_METAL=0` to roll back.

## Safetensors on Apple Silicon MLX (`native-mlx`)

Run Flint MLX in a server process of its own: it sets the MLX allocator cache limit to 64 MiB for the whole process (rollback: `FIFI_FLINT_MLX_CACHE_LIMIT=0`).
You need Apple Silicon, Xcode with its command-line tools, CMake, and network access during the first build.
The loader takes any Apple affine-quantized Flint pack: a `config.json` whose `quantization` object holds only `bits`, `group_size`, and `mode` and whose `mlx_export.scale_rule` is `mse`, and exactly the five shards `model-00000.safetensors` to `model-00004.safetensors`. It reads every shard header and derives each packed tensor's bit width (2 to 6 or 8 bits, group size 64). The embedding stays INT8. The published 4-bit pack is 22.6 GB.

1. Put the pack in a directory, for example `~/models/flint-mlx`.

2. Build with the MLX backend:

   ```sh
   cd fifi/engine
   cargo build --release --bin fifisrv --features native-mlx
   ```

3. Create `flint.json`. Write the paths out in full:

   ```json
   {
     "listen": "127.0.0.1:18791",
     "api_key_env": "ENGINESRV_API_KEY",
     "engines": [
       {
         "id": "flint",
         "family": "flint",
         "model_dir": "/Users/you/models/flint-mlx",
         "tokenizer_dir": "/Users/you/models/flint-mlx"
       }
     ]
   }
   ```

4. Start the server:

   ```sh
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv --config flint.json
   ```

   The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require this key.

The MLX default context limit is 32,768 tokens. Set `FIFI_FLINT_MLX_CONTEXT_LIMIT` to any capacity in `513..=262144` that unified memory can admit (for example `8192` for a tight memory budget, or `262144` when unified memory admits the model and requested KV capacity). Out-of-range or un-admittable settings refuse startup explicitly.
Experimental MLX conversation prefix reuse remains opt-in via `"prefix_reuse": true` and `FIFI_FLINT_PREFIX_REUSE=1`. Its incremental `PageChunk` disk persistence (qualified up to 256K on Apple Silicon unified memory) opts in through `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR` rather than the `kv_cache` configuration key; `FIFI_MLX_CANONICAL_SNAPSHOT=0` rolls back canonical snapshots.

## See also

- [Flint environment variables](../reference/environment.md#other-families)
- [How fifi plans memory](../explanation/memory.md)
