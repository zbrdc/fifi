# Use the web UI

fifi ships a zero-framework TypeScript web UI (`web/`) for chatting, managing local and Hugging Face models, and monitoring live engine telemetry.

Web serving is **opt-in**: `enginesrv` serves only API routes unless `--web`, `--web-dir`, or `web_dir` in a configuration file is set.

## 1. Build the frontend

Requires Node.js 20+ and npm. From the repository root:

```sh
cd web
npm ci
npm run build
```

This emits the static bundle into `web/dist/` (`index.html` and hashed `/assets/*`).

## 2. Launch with `enginesrv serve`

From the repository root in a terminal with `enginesrv` on `PATH`, pass `--web` to auto-locate `web/dist` relative to the current directory or binary, or `--web-dir <path>` to name it explicitly:

```sh
enginesrv serve --model ~/models/qwen3.6/Qwen3.6-35B-A3B-Q4_K_M.gguf --web
```

Or with an explicit path:

```sh
enginesrv serve --model ~/models/qwen3.6/Qwen3.6-35B-A3B-Q4_K_M.gguf --web-dir web/dist
```

When enabled, the server prints the loopback URL at startup:

```text
web UI: serving web/dist at http://127.0.0.1:18791/
enginesrv listening on 127.0.0.1:18791
```

You can also enable the web UI in a `--config` JSON file by setting `"web_dir": "web/dist"`. See the [configuration reference](../reference/configuration.md).

## 3. Authentication on loopback

The HTML shell at `/` and its hashed `/assets/*` files are static and unauthenticated. All `/v1/*` API routes remain protected.

Set `ENGINESRV_API_KEY` before starting the server and enter that value in the top auth bar at `http://127.0.0.1:18791/`. If `serve` generated a loopback key instead, use the key in the file whose path it printed at startup.

After you enter the key:

- On loopback connections, the browser exchanges the bearer key at `POST /v1/web-session` for an `HttpOnly; SameSite=Strict` session cookie (`fifi_session`), then clears the raw key from JavaScript memory.
- Sessions are kept strictly in server memory (revoked immediately on `Forget` / `DELETE /v1/web-session` or when `enginesrv` restarts), with a 2-hour idle timeout and an 8-hour maximum lifetime.
- Cookie-authenticated requests enforce loopback peer checks and same-origin `Origin` / `Sec-Fetch-Site` validation. API clients sending `Authorization: Bearer` continue to authenticate directly with no behavior change.

## 4. Frontend development workflow

During UI development, run `enginesrv` on `127.0.0.1:18791` and start Vite's dev server in a second terminal from the repository root:

```sh
cd web
npm run dev
```

Vite serves on `http://127.0.0.1:5173` and proxies `/health`, `/ready`, and `/v1/*` to `http://127.0.0.1:18791`.

Run the frontend checks from the repository root before committing changes under `web/`:

```sh
cd web
npm run typecheck
npm test
npm run test:browser
```
