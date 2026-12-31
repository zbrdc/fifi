# Diagnostics: doctor, check, and the support bundle

Use these commands to diagnose why fifi will not run, before or after a failure.
None loads model weights, starts a server, or touches the network.

```text
fifisrv doctor [--config <path>] [--json | --bundle <file>]
fifisrv check <model_dir-or-gguf> [--tokenizer-dir <dir>] [--family <name>]
                 [--context <tokens>] [--kv <f32|bf16|q8>] [--json]
fifisrv config validate <path> [--json]
fifisrv config effective <path> [--json]
fifisrv --check-config [--config] <path>
```

## Which surface answers which question

| Question | Surface |
| --- | --- |
| Would this configuration file start? | `fifisrv config validate <path> [--json]` — the same preflight `--check-config` runs |
| What would `fifisrv serve --model` start? | `fifisrv serve --model <path> --print-config` (never downloads a model) |
| Can this build and this machine serve it? | `fifisrv doctor [--json]` and `fifisrv check <model_dir-or-gguf>` |
| What is a running server doing now? | `GET /v1/system` (facts, settings and capabilities), `GET /metrics` (counters and gauges), `GET /v1/logs` (the lifecycle ring) |
| What happened at startup? | the banner on standard error, and the same lifecycle lines in `GET /v1/logs` |
| What should I attach to an issue? | `fifisrv doctor --bundle <file>` |

`GET /v1/logs` holds lifecycle lines only: listening, engine registration, hub download progress,
and failures. Each line carries counts, names, and clocks. The ring never holds a key, a prompt, or
a reply. The hardware capability record is a diagnostic. The engine computes it on every start and
prints it only with `FIFI_CAPABILITY_RECORD` set to `1`, `true`, or `on`.

- `doctor` — what this build can serve on this machine: compiled backends,
  CUDA device and free VRAM, host RAM and threads. With `--config`, it also
  checks that file (`--json` and `--bundle` are mutually exclusive).
- `check` — a model directory or one `.gguf` file: compatibility verdict,
  the checks behind it, and a memory estimate where supported. The estimate
  also proposes the largest context that fits and the number of sequences that
  context could hold. Both are proposals. Load-time admission decides. An explicit
  file excludes the other weight files in the directory and takes its tokenizer
  and geometry from its own header. A directory reads side files only with
  `--tokenizer-dir`. For Qwen3.6 CUDA, the weight check names the
  selected GGUF and the estimate uses its byte count. Exit 0 reports a servable
  model.
- `config validate <path> [--json]` — the same startup preflight as
  `--check-config`, run against a file: JSON syntax, schema bounds, the listen
  address rule, `api_key_env` and `tenant_keys_env` presence, `web_dir/index.html`,
  and the model and tokenizer directories. A non-loopback `listen` needs `allow_lan`.
  It does not touch GPUs or bind a port.
  Exit 0 reports a configuration that would start.
- `config effective` — the resolved configuration with the origin of every
  value (`config file`, `environment`, `derived`, `default`, or
  `ignored on this backend`).
- `--check-config` — the same preflight at startup, printing a
  `PreflightSummary` JSON object and exiting `0` without touching GPUs or
  binding a port. `fifisrv doctor --config <path>` reports the same facts.

## The support bundle

From the repository root, for example:

```bash
fifisrv doctor --bundle fifi-bundle.json --config engine/config/qwen36-cuda-3090-kv8-prefix.json
```

This writes one JSON document you can attach to an issue. It works with no GPU,
no model, and no running server. The bundle records those facts as unavailable
and never guesses. The writer never overwrites an existing file. It writes a
`.part` sibling, then renames it atomically.

What is inside:

- `fifi` — version and platform. `os` — the distribution's `PRETTY_NAME`.
- `hardware` — the same probe `doctor` runs, every value labeled
  `measured` or `unavailable`.
- `engines` — for each configured engine: the preflight report `check`
  prints, and the effective settings rows `config effective` prints,
  each with its origin. A broken config or an unreadable model directory
  degrades to an `unavailable` note for that engine. The writer still outputs
  the rest of the bundle.
- `manifest` — which sections the tool collected, marked unavailable, or did not
  request.
- `summary` — the same text the CLI prints.

The bundle omits API keys and all environment values except the allowlisted
`Q36_CACHE_LIMIT` that the settings rows read. It omits prompts and completions
(no request data enters), logs (attach yours separately), and model or tokenizer
contents. Home directory paths become `~` everywhere, including paths quoted
inside refusal messages. Loading stages exist only in a running server, so the
bundle records that section as unavailable rather than inventing it.

Inspect the file before sharing it:

```bash
jq .summary fifi-bundle.json
jq '.engines[0].preflight.checks' fifi-bundle.json
```

A trimmed sample (schema `fifi-diagnostic-bundle/1`, synthetic values):

```json
{
  "bundle_schema": "fifi-diagnostic-bundle/1",
  "generated": {"measured": true, "unix_seconds": 1762200000},
  "fifi": {"version": "0.1.0", "platform": {"os": "linux", "arch": "x86_64"}},
  "hardware": {
    "backends": {"cuda_compiled": true, "mlx_compiled": false, "none_compiled": false},
    "cuda": {
      "device_count": {"measured": 1},
      "first_device_free_bytes": {"measured": 21474836480},
      "first_device_total_bytes": {"measured": 24220051456}
    },
    "host": {"mem_total_bytes": {"measured": 67426263040}, "cpu_threads": 24}
  },
  "engines": [
    {
      "id": "q36",
      "family": "qwen3_6_35b_a3b",
      "model_dir": "~/models/qwen36",
      "preflight": {
        "verdict": "ready",
        "checks": [
          {"name": "gguf header", "status": "pass", "detail": "model.gguf: 32 B"},
          {"name": "backend", "status": "pass", "detail": "cuda"}
        ],
        "next_step": "start the engine"
      },
      "effective_settings": [
        {"key": "kv_dtype", "value": "q8", "origin": "config file"},
        {"key": "context_limit", "value": "32768", "origin": "default"}
      ]
    }
  ],
  "manifest": [
    {"name": "hardware", "status": "collected"},
    {"name": "engines", "status": "collected", "count": 1},
    {"name": "startup_stages", "status": "unavailable"},
    {"name": "logs", "status": "not_collected"}
  ]
}
```
