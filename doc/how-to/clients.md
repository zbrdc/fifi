# Connect a client

`fifisrv` speaks the OpenAI Chat Completions API (`/v1/chat/completions`), the stateless OpenAI Responses API (`/v1/responses`), and the Anthropic Messages API (`/v1/messages`). Standard SDKs and coding agents connect with their base URL and API key pointed at the server.
The examples below use `http://127.0.0.1:18791` and `fifi-q36`. The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require one. Replace `my-secret-key` with the server's configured API key. With the requirement on, `fifisrv serve` prints the path of a generated loopback key at startup. Read the key from that file.

## Find the model name

```sh
curl http://127.0.0.1:18791/v1/models -H "Authorization: Bearer $ENGINESRV_API_KEY"
```

Each entry's `id` is a valid `model` name: `engines[].model`, or `engines[].family` without `model`.

## OpenAI SDK (Chat Completions and Responses)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18791/v1", api_key="my-secret-key")

reply = client.chat.completions.create(
    model="fifi-q36",
    messages=[{"role": "user", "content": "Write a haiku about cats."}],
)
print(reply.choices[0].message.content)

resp = client.responses.create(
    model="fifi-q36",
    input="Summarize why integer KV quantization saves memory bandwidth.",
)
print(resp.output_text)
```

Add `stream=True` on either route to stream server-sent events. CLI tools built on the OpenAI SDK read `OPENAI_BASE_URL` and `OPENAI_API_KEY`:

```sh
export OPENAI_BASE_URL=http://127.0.0.1:18791/v1
export OPENAI_API_KEY=my-secret-key
```

## Anthropic SDK

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:18791", api_key="my-secret-key")

message = client.messages.create(
    model="fifi-q36",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Write a haiku about cats."}],
)
print(message.content[0].text)
```

The `/v1/messages` routes accept `x-api-key` or `Authorization: Bearer`. Tools built on the Anthropic SDK usually read `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`.

## Control thinking and reasoning effort

Models with reasoning support expose their exact capabilities under `engines[].capabilities.thinking` on `GET /v1/system`:

- **OpenAI Chat Completions**: send `"reasoning_effort"` (for example `"none"` or `"high"`), `"chat_template_kwargs": {"enable_thinking": false}`, or `"x-thinking": "off"`. `"on"` and `"default"` also work. Pass extensions via `extra_body` in Python. Reasoning text returns in `reasoning_content`.
- **OpenAI Responses**: send `"reasoning": {"effort": "high"}` (or `"none"`). Reasoning items return as `type: "reasoning"`.
- **Anthropic Messages**: send `"thinking": {"type": "enabled"}` (or `"adaptive"` / `"disabled"`). Reasoning returns in `thinking` content blocks.

## Use tools

Send function tools in the standard format of each API. `tool_choice` accepts `"auto"` and `"none"`.

## Route to a specific engine or stick a session

With multiple engines that share a `model` name, the server picks the first matching entry.
- Send `"x-engine": "q36"` in the request body to target an engine by `id`.
- Send `"x-session": "my-session-id"` (`1` to `128` ASCII graphic characters) to bind that session ID to the chosen engine in an in-memory LRU map (256 entries). Subsequent requests with the same `x-session` stick to that engine. An unbound `x-session` without `model` or `x-engine` returns `404`.

## Current API limitations

- **No constrained JSON / grammar decoding**: `response_format` of `json_object` or `json_schema` (and `text.format` schemas on `/v1/responses`) returns `400`.
- **No forced tool calls**: `tool_choice` values of `"required"`, `"any"`, `"tool"`, or a named function return `400`.
- **Stateless Responses API only**: `/v1/responses` requires `store` to be `false` or omitted. `previous_response_id`, `conversation`, `background: true`, and hosted built-in tools return `400`.

See the [HTTP API reference](../reference/http-api.md) for every route and field.
