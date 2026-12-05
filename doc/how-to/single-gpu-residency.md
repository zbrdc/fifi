# Share one GPU across multiple models

Dynamic single-GPU model residency lets one `enginesrv` coordinator serve multiple large models on a single CUDA GPU by loading them on demand. Eligible cached prefixes can be saved to local storage across unloads; clients must still send conversation history with each request.

Dynamic residency is opt-in and off by default. Configurations without a top-level `residency` block keep the standard startup behavior.

## How it works

1. At startup, the coordinator lists every configured model on `/v1/models` and `/v1/engines`. Models start dormant unless `residency.initial_engine` names one to preload.
2. When a request targets a model that is not currently loaded, the coordinator:
   - waits for any in-flight streaming responses on the current worker to finish,
   - sends a graceful stop signal (`SIGTERM`) so the current worker can flush eligible unsaved prefixes to its disk cache and report a structured drain receipt,
   - confirms via `nvidia-smi` that GPU memory has returned within `vram_tolerance_mib` of the startup baseline,
   - starts a supervised worker process for the requested model, which can reuse an eligible saved prefix and serves the request.
3. Concurrent requests for the same unloaded model coalesce into one load. A client disconnect during a switch does not leave the coordinator wedged.

## Shared NVMe cache isolation

Multiple families can point their `kv_cache.dir` at the same owner-only (`0700`) directory on a local filesystem that supports direct I/O.
Each worker derives a cryptographic load-identity namespace from its model weights, architecture, numeric path, and tokenizer, to isolate cached entries for different models.

Create the parent directory and let `enginesrv` create the leaf cache directory (or set permissions to `0700` explicitly).

## Example: Qwen3.6, Inkling 2 Mini, and Raon-1 on one 24 GB GPU

A ready-to-edit copy lives at [`engine/config/residency-3090-qwen36-inkling2-raon1.json`](../../engine/config/residency-3090-qwen36-inkling2-raon1.json).

The file's `prefix_reuse` turns reuse on for Qwen3.6 and Raon-1. The Inkling 2 entry turns it off for itself: its CUDA path holds each saved prefix as a full copy of its state in host memory, four copies with reuse on, which at a long context exceeds the host's memory. An engine's own `prefix_reuse` overrides the file value for that engine. The Inkling 2 entry sets no `context_limit`: for that family a fixed limit is checked against the model's geometry only, so the example leaves the context to the engine, which plans it from free host and device memory when the worker loads.

```json
{
  "listen": "127.0.0.1:18791",
  "api_key_env": "ENGINESRV_API_KEY",
  "prefix_reuse": true,
  "residency": {
    "max_resident": 1,
    "drain_timeout_secs": 120,
    "load_timeout_secs": 300,
    "vram_tolerance_mib": 256
  },
  "engines": [
    {
      "id": "qwen36",
      "family": "qwen3_6_35b_a3b",
      "model": "fifi-q36",
      "model_dir": "/path/to/Qwen3.6-35B-A3B-GGUF",
      "tokenizer_dir": "/path/to/Qwen3.6-35B-A3B-GGUF",
      "qwen36": {
        "context_limit": 32768,
        "kv_cache": {
          "dir": "/var/cache/fifi/kv",
          "quota_bytes": 17179869184
        }
      }
    },
    {
      "id": "inkling2",
      "family": "inkling2_loop",
      "model": "inkling2",
      "model_dir": "/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf",
      "tokenizer_dir": "/path/to/Inkling-2-Mini-tokenizer",
      "prefix_reuse": false,
      "kv_cache": {
        "dir": "/var/cache/fifi/kv",
        "quota_bytes": 17179869184
      }
    },
    {
      "id": "raon1",
      "family": "raon1",
      "model": "raon1",
      "model_dir": "/path/to/raon-1-mini-preview-Q4_K_M.gguf",
      "context_limit": 16384,
      "kv_cache": {
        "dir": "/var/cache/fifi/kv",
        "quota_bytes": 17179869184
      }
    }
  ]
}
```

From the repository root, after updating the paths in the configuration, start the coordinator:

```sh
export ENGINESRV_API_KEY=my-secret-key
enginesrv --config engine/config/residency-3090-qwen36-inkling2-raon1.json
```

Send requests to any configured `model` (`fifi-q36`, `inkling2`, or `raon1`) on `http://127.0.0.1:18791/v1/chat/completions`. The coordinator swaps workers automatically when the requested model differs from the currently loaded one.

## Inspecting switches and drain receipts

`GET /v1/engines` returns each engine's residency state (`dormant` or `resident`, plus `load_count`) alongside a top-level `residency` summary containing the startup VRAM baseline, total switch count, currently resident engine, and recent switch receipts:

- `wait_inflight_ms`: time spent waiting for active streams to complete before unloading.
- `drain_and_unload_ms`: time spent flushing unsaved checkpoints and stopping the worker process.
- `vram_verify_ms` and `vram_within_baseline`: post-unload GPU memory verification.
- `load_ms`: time spent loading the target model's weights and preparing its worker.
- `drain_outcome`: persisted entry and byte counts, unwritten count, timeout/forced-kill flags, and worker exit code.

For all configuration keys and bounds, see the [configuration reference](../reference/configuration.md#residency).
