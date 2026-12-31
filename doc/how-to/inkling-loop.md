# Run Inkling 2 Mini on CPU or CUDA

The `inkling2_loop` family runs Inkling 2 Mini on one NVIDIA CUDA GPU or on a 64-bit CPU.
It serves raw completions, chat, and tool calls with one active sequence, using the publisher chat template with thinking default-off (`Thinking effort level: 0`) and optional explicit thinking (`x-thinking: on` or `reasoning_effort`).
For Apple Silicon, see [Run Inkling 2 Mini on Apple Silicon](inkling.md).

## Start with a configuration file

`inkling2_loop` requires a `--config` JSON file (`fifisrv serve` does not yet synthesize a bare startup for `inkling2_loop`).

1. Download the pinned safetensors checkpoint (`thinkingmachines/Inkling-2-Mini`, revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`) or a published fixed-loop text GGUF alongside the pinned tokenizer files.
2. From the repository root, build `fifisrv` for CPU:

   ```sh
   cd engine
   cargo build --release --locked --bin fifisrv
   ```

   For CUDA on Linux, use `cargo build --release --locked --bin fifisrv --features native-cuda` instead.

3. Create `inkling-loop.json` with full local paths:

   ```json
   {
     "listen": "127.0.0.1:18791",
     "api_key_env": "ENGINESRV_API_KEY",
     "engines": [
       {
         "id": "inkling2",
         "family": "inkling2_loop",
         "model": "inkling2",
         "model_dir": "/home/you/models/Inkling-2-Mini-UD-Q4_K_XL.gguf",
         "tokenizer_dir": "/home/you/models/inkling2-mini-tokenizer"
       }
     ]
   }
   ```

   Omit `context_limit` on CUDA to let startup plan the largest context that fits free device and host memory (up to the `1,048,576` model limit). On partial-fit GPUs (such as 6 GB laptop cards), progressive physical KV allocation (`FIFI_PROGRESSIVE_KV`, default-on) starts physical KV buffers at `16,384` tokens under the planned ceiling. The buffers double on demand as conversations grow.

4. Start the server:

   ```sh
   export ENGINESRV_API_KEY=my-secret-key
   target/release/fifisrv --config inkling-loop.json
   ```

The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require the key. The `ENGINESRV_API_KEY` line applies to that case only.

With no backend override set, a 64-bit Linux build with `native-cuda` runs on the first visible CUDA device (`CUDA_VISIBLE_DEVICES` selects a card). With no override, any other 64-bit build runs on the CPU.
For `fifisrv check` on a GGUF directory, pass `--tokenizer-dir` explicitly.

## Common options

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_INKLING_CONTEXT_TOKENS` | auto-planned on CUDA (`8192` on CPU / DSpark) | Context limit override (`1` to `1,048,576`. `context_limit` in the engine JSON entry sets the same bound). |
| `FIFI_INKLING_CPU_REFERENCE` | off | `1` forces CPU execution (`1` on both CPU and CUDA flags fails startup). |
| `FIFI_INKLING_CUDA_REFERENCE` | off | `1` forces CUDA execution. |
| `FIFI_INKLING_CUDA_RESIDENT_EXPERT_MIB` | unlimited | Caps the combined size of resident packed experts and adaptive cache banks, including prefill promotions (`0` streams all experts). This is not a limit on total device memory. |
| `FIFI_INKLING_CUDA_RAM_EXPERT_MIB` | auto | Unset or `auto` sizes host-RAM warming via authoritative host headroom for cold layers (`0` forces demand paging. Positive MiB caps warming). |
| `FIFI_INKLING_CUDA_PREFILL_ROWS` | auto (`512`–`2048`) | Prompt tokens grouped per prefill chunk (`1` runs single-token prefill. Values above `4096` clamp to `4096`). |
| `FIFI_INKLING_DSPARK_GGUF` | unset | Path to the Inkling 2 Mini DSpark sidecar GGUF for speculative decoding. |

To reuse conversation prefixes without four full sliding-window copies in host RAM at long context, configure an on-disk `kv_cache` directory alongside `"prefix_reuse": true`. For multi-model NVMe rotation, see [single-GPU residency](single-gpu-residency.md).
Send requests with `"model": "inkling2"`. See [Connect a client](clients.md).
