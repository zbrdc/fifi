# Getting started

Build fifi, start its server, and send your first requests. You do not need a GPU or a model download: the built-in `fake` engine answers every request with a fixed sentence.
Once this works, the same steps run a real model.

## What you need

- Linux or macOS with a terminal.
- `git`, `curl` and a C compiler. On macOS, run `xcode-select --install`. On Debian or Ubuntu, run `sudo apt install build-essential`.
- A few GB of free disk space for the build.

## 1. Install Rust

fifi uses Rust. Install the Rust toolchain with `rustup`:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Accept the defaults, then open a new terminal so that `cargo` is on your `PATH`.
The repository pins the exact Rust version it needs. `cargo` downloads it on first use.

## 2. Get the source and build

fifi ships as source. There is no published binary, install script, container image or
service unit yet, so a checkout is the installation.

```sh
git clone https://github.com/zbrdc/fifi.git   # or use the checkout you already have
cd fifi/engine
cargo build --locked --release --bin fifisrv
```

`--locked` builds the exact dependency versions the repository pins, so two builds of the same
commit agree. The repository also pins the Rust toolchain (1.98.1). `cargo` downloads it on first
use.

This builds without a GPU backend, which is all the `fake` engine needs. For real models, rebuild
with a backend:

| Backend | Build command | Prerequisites |
| --- | --- | --- |
| NVIDIA GPU (Linux) | `cargo build --locked --release --bin fifisrv --features native-cuda` | NVIDIA driver and the CUDA 12 toolkit (`nvcc` 12.1 or newer, and 12.8 or newer for `INFERENCE_CUDA_ARCHS=120` on RTX 50 series) |
| Apple Silicon | `cargo build --locked --release --bin fifisrv --features native-metal,native-mlx` | Xcode command line tools (`xcode-select --install`) |

After the build, the server is at `target/release/fifisrv`.

To put `fifisrv` on your `PATH` (in `~/.cargo/bin`), install it from the checkout with the same
features you built:

```sh
cargo install --locked --path . --bin fifisrv                          # no backend
cargo install --locked --path . --bin fifisrv --features native-cuda   # NVIDIA GPU
```

The optional web UI is a separate build that needs Node.js 20+ (`npm ci` and `npm run build` in
`web/`). See [Use the web UI](how-to/web-ui.md).

## 3. Write a config file

The server reads one JSON file that lists its engines.
Create `fifi.json` in the `engine` directory:

```json
{
  "listen": "127.0.0.1:18791",
  "api_key_env": "FIFI_API_KEY",
  "engines": [
    {
      "id": "demo",
      "family": "fake",
      "model_dir": "src/server/testdata/tokenizer",
      "tokenizer_dir": "src/server/testdata/tokenizer"
    }
  ]
}
```

- `listen` is the address of the server. It must be on this machine (`127.0.0.1` or `::1`).
- `api_key_env` names the environment variable that holds the API key for clients.
- `engines` lists the models to serve. `fake` needs only a tokenizer. The repository ships a small one for tests.

## 4. Start the server

The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` and the variable you named to require one, then start the server:

```sh
export ENGINESRV_REQUIRE_API_KEY=1
export FIFI_API_KEY=my-secret-key
target/release/fifisrv --config fifi.json
```

The server prints:

```text
engine demo: sampling defaults temperature 0.7, top_p 1, top_k 0, repetition_penalty 1 from src/server/testdata/tokenizer/generation_config.json; sampling file extensions off
warm turns: ON (default; ENGINESRV_WARM_TURNS=0 disables)
seeded retries: ON (default; ENGINESRV_SEED_RESENDS=0 disables)
fifisrv listening on 127.0.0.1:18791
```

Leave it running and open a second terminal for the next steps.
The server also prints one JSON line for each request it handles.

## 5. Check that it is ready

```sh
curl http://127.0.0.1:18791/ready
```

```json
{"status":"ready"}
```

`/ready` answers once at least one engine loads. `/ready` and `/health` are public in every mode. With the key requirement on, they are the only routes that need no key, plus static `/` and `/assets/*` for `--web` or `web_dir`. `/health` also reports whether the loaded models can serve. After a failed load under residency the server stays up. That engine answers 503 with the cause. `inference.not_serviceable` lists its id until a later request loads it again.
A failure of every engine makes the server exit with a non-zero code and print the cause on standard error. The server does not wait.

## 6. Send a chat request

```sh
curl http://127.0.0.1:18791/v1/chat/completions \
  -H "Authorization: Bearer my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "fake", "messages": [{"role": "user", "content": "Hello!"}]}'
```

The reply follows the OpenAI chat completions format:

```json
{
  "id": "chatcmpl-0000000000000001",
  "object": "chat.completion",
  "created": 1793230956,
  "model": "fake",
  "engine": "demo",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from the fake engine."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 25, "completion_tokens": 28, "total_tokens": 53, "reused_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}
}
```

`model` is the name clients use to pick an engine. It defaults to the family name.
With the key requirement on, a request without the `Authorization` header gets `401`.

## 7. Stream the reply

Add `"stream": true` to receive the reply as the server generates it:

```sh
curl -N http://127.0.0.1:18791/v1/chat/completions \
  -H "Authorization: Bearer my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "fake", "stream": true, "messages": [{"role": "user", "content": "Hello!"}]}'
```

The server sends one `data:` line per piece of text and ends with `data: [DONE]`:

```text
data: {"id":"chatcmpl-0000000000000002",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

data: {"id":"chatcmpl-0000000000000002",...,"choices":[{"index":0,"delta":{"content":"H"}}]}

...

data: [DONE]
```

## 8. Use the Anthropic-style API

The same engine also answers the Messages API. It accepts the key in `x-api-key`:

```sh
curl http://127.0.0.1:18791/v1/messages \
  -H "x-api-key: my-secret-key" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model": "fake", "max_tokens": 64, "messages": [{"role": "user", "content": "Hello!"}]}'
```

```json
{"id":"msg_0000000000000003","type":"message","role":"assistant","model":"fake","content":[{"type":"text","text":"Hello from the fake engine."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":25,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":28}}
```

## 9. Stop the server

Press `Ctrl+C` in the terminal where the server runs.

## What you did

You built `fifisrv` and configured an engine. You started the server with an API key configured. You sent requests through the OpenAI-style and Anthropic-style APIs.
Every real model works the same way. Only the engine entry and the build change.

## Next steps

- Choose a real model. The [model reference](reference/models.md) covers Qwen3.6, Inkling 2, Raon-1, Nemotron Bolt E4B, Mellum 2.1, Flint, Nemotron 3.5 Super, Qwen3.8 Flash-Next, SenseNova-Loop, Qwen3.8-27B, and MiniCPM5. Start with [Qwen3.6](how-to/qwen36.md), [Flint](how-to/flint.md) or [Nemotron 3.5 Super](how-to/nemotron.md).
- Start a model from a path or a name, without a config file: [Serve a model without a config file](how-to/serve-a-model.md).
- Open the browser workbench: [Use the web UI](how-to/web-ui.md).
- Point an SDK or another tool at the server: [Connect a client](how-to/clients.md).
- See every config key: [Configuration reference](reference/configuration.md).
