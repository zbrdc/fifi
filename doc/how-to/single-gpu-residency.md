# Share one GPU across multiple models

Dynamic single-GPU model residency lets one `fifisrv` coordinator serve multiple large models on a single CUDA GPU by loading them on demand. Eligible cached prefixes can be saved to local storage across unloads. Clients must still send conversation history with each request.

Dynamic residency is opt-in and off by default. Configurations without a top-level `residency` block keep the standard startup behavior.

On a host with several GPUs, set `CUDA_VISIBLE_DEVICES` to the UUID of one GPU (`nvidia-smi -L` lists them). The coordinator measures the memory of the first GPU in that variable, and the worker loads onto it.

## How it works

1. At startup, the coordinator lists every configured model on `/v1/models` and `/v1/engines`. Each model starts dormant, with one exception: the model that `residency.initial_engine` names preloads.
2. A request for a model that is not currently loaded makes the coordinator:
   - waits for any in-flight streaming responses on the current worker to finish,
   - sends a graceful stop signal (`SIGTERM`) so the current worker can flush eligible unsaved prefixes to its disk cache and report a structured drain receipt,
   - checks via `nvidia-smi` that GPU memory is back within `vram_tolerance_mib` of the startup baseline,
   - starts a supervised worker process for the requested model, which can reuse an eligible saved prefix and serves the request.
3. Concurrent requests for the same unloaded model coalesce into one load. A client disconnect during a switch does not leave the coordinator wedged.

## Shared NVMe cache isolation

Multiple families can point their `kv_cache.dir` at the same owner-only (`0700`) directory on a local filesystem that supports direct I/O.
Each worker derives a cryptographic load-identity namespace from its model weights, architecture, numeric path, and tokenizer, to isolate cached entries for different models.

Create the parent directory and let `fifisrv` create the leaf cache directory (or set permissions to `0700` explicitly).

## Example: Qwen3.6, Inkling 2 Mini, and Raon-1 on one 24 GB GPU

A ready-to-edit copy lives at [`engine/config/residency-3090-qwen36-inkling2-raon1.json`](../../engine/config/residency-3090-qwen36-inkling2-raon1.json).

The paths name models, not conversions. Each loader serves any valid GGUF of its model. A 24 GB card holds each of these models only at about 4 bits per weight.

The file's `prefix_reuse` turns reuse on for Qwen3.6 and Raon-1. The Inkling 2 entry turns reuse off for itself. The CUDA path of Inkling 2 holds each saved prefix as a full copy of its state in host memory. With reuse on, that makes four copies. At a long context, the four copies exceed the host's memory. An engine's own `prefix_reuse` overrides the file value for that engine. The Inkling 2 entry sets no `context_limit`. For that family, the engine checks a fixed limit against the model's geometry only. The example thus leaves the context to the engine, which plans it from free host and device memory at worker load.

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
      "model_dir": "/path/to/Inkling-2-Mini.gguf",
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
      "model_dir": "/path/to/raon-1-mini-preview.gguf",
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
fifisrv --config engine/config/residency-3090-qwen36-inkling2-raon1.json
```

The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require the key. The `ENGINESRV_API_KEY` line applies to that case only.

Send requests to any configured `model` (`fifi-q36`, `inkling2`, or `raon1`) on `http://127.0.0.1:18791/v1/chat/completions`. The coordinator swaps workers automatically for a requested model that differs from the currently loaded one.

## Inspecting switches and drain receipts

`GET /v1/engines` returns each engine's residency state (`dormant` or `resident`, plus `load_count`). A top-level `residency` summary holds the startup VRAM baseline, the total switch count, the currently resident engine, and recent switch receipts. Each receipt carries:

- `wait_inflight_ms`: time spent waiting for active streams to complete before unloading.
- `drain_and_unload_ms`: time spent flushing unsaved checkpoints and stopping the worker process.
- `vram_verify_ms` and `vram_within_baseline`: post-unload GPU memory verification.
- `load_ms`: time spent loading the target model's weights and preparing its worker.
- `drain_outcome`: persisted entry and byte counts, unwritten count, timeout/forced-kill flags, and worker exit code.

For all configuration keys and bounds, see the [configuration reference](../reference/configuration.md#residency).

## Proactive staging hint

With predictive staging enabled, an operator can warm a dormant managed engine before the next request triggers a switch:

```sh
curl -X POST -H "Authorization: Bearer $ENGINESRV_API_KEY" \
  http://127.0.0.1:18791/v1/engines/inkling2/stage
```

The endpoint requires the primary operator key and returns `{"id", "started", "predictive_staging_enabled", "selection_reason"}`. `started: true` means a warming job or immediate skip receipt (already warm, non-local storage, or tight headroom) is queued for adoption. It returns `started: false` for disabled predictive staging, an active switch, or a target engine that is not dormant. A later switch to that engine adopts the active staging job and records the result in the switch receipt.
