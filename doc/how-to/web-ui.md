# Use the web UI

fifi ships a zero-framework TypeScript web UI (`web/`) for chatting, managing local and Hugging Face models, and monitoring live engine telemetry.

Web serving is **opt-in**: `fifisrv` serves only API routes unless `--web`, `--web-dir`, or `web_dir` in a configuration file is set.

## 1. Build the frontend

Requires Node.js 20+ and npm. From the repository root:

```sh
cd web
npm ci
npm run build
```

This emits the static bundle into `web/dist/` (`index.html` and hashed `/assets/*`).

## 2. Launch with `fifisrv serve`

From the repository root in a terminal with `fifisrv` on `PATH`, pass `--web` to auto-locate `web/dist` relative to the current directory or binary, or `--web-dir <path>` to name it explicitly:

```sh
fifisrv serve --model ~/models/qwen3.6/Qwen3.6-35B-A3B-Q4_K_M.gguf --web
```

Or with an explicit path:

```sh
fifisrv serve --model ~/models/qwen3.6/Qwen3.6-35B-A3B-Q4_K_M.gguf --web-dir web/dist
```

When enabled, the server prints the loopback URL at startup:

```text
web UI: serving web/dist at http://127.0.0.1:18791/
fifisrv listening on 127.0.0.1:18791
```

You can also enable the web UI in a `--config` JSON file by setting `"web_dir": "web/dist"`. See the [configuration reference](../reference/configuration.md).

## 3. Authentication on loopback

The HTML shell at `/` and its hashed `/assets/*` files are static and unauthenticated. All `/v1/*` API routes remain protected.

Set `ENGINESRV_API_KEY` before starting the server and enter that value in the top auth bar at `http://127.0.0.1:18791/`. If `serve` generated a loopback key instead, use the key in the file whose path it printed at startup.

After you enter the key:

- On loopback connections, the browser exchanges the bearer key at `POST /v1/web-session` for an `HttpOnly; SameSite=Strict` session cookie (`fifi_session`), then clears the raw key from JavaScript memory.
- Sessions are kept strictly in server memory (revoked immediately on `Forget` / `DELETE /v1/web-session` or when `fifisrv` restarts), with a 2-hour idle timeout and an 8-hour maximum lifetime.
- Cookie-authenticated requests enforce loopback peer checks and same-origin `Origin` / `Sec-Fetch-Site` validation. API clients sending `Authorization: Bearer` continue to authenticate directly with no behavior change.

## 4. Live status bar

The status bar sits under every view and shows live facts from the server's Prometheus endpoint (`GET /metrics`): decode and prefill throughput, live and queued jobs, admission rate, and GPU power. Each fact carries a sparkline over the selected range (**2 min**, **10 min**, **1 hour**). Select a fact to open Monitor.

The bar reads `/metrics` with the same authentication as every other data route (the bearer key or the loopback session cookie). A fact disappears when the server does not publish its metric; it never shows zero for something that was not measured.

How the readings are taken:

- A rate uses only adjacent scrapes. A missing metric or a first sighting leaves a gap; a rate is never computed across time the page did not observe.
- A counter that decreases is treated as a reset. The rate stays, and the fact's tooltip says how many resets the window contains.
- Figures summed across engines add per-engine readings. If one engine has no reading, the sum shows `—` rather than an under-count.
- Samples older than three poll intervals (at least 15 s) are stale: the bar says so and the tooltip names the last sample's age.

### Status bar settings

These settings are stored in the browser (`fifi-settings` in `localStorage`), not in the server configuration.

| Setting | Default | Meaning |
|---|---|---|
| `statusBar` | `true` | Shows the status bar and polls `/metrics`. The **Live status bar** button in the sidebar footer turns it off or on. |
| `statusRange` | `10m` | Window the trends and rate averages cover: `2m`, `10m`, or `1h`. |
| `metricsIntervalSec` | `5` | Seconds between scrapes while the tab is visible (5 to 60). The diagnostics panel offers 5, 10, and 30 s. |

Polling pauses while the tab is hidden, backs off after a failure (up to one minute), and stops when the server refuses the key or does not publish `/metrics`. It starts again by itself once the session is accepted.

For an explicit rollback without changing the saved setting, open the page with `?statusbar=0`.

### Diagnostics panel

The **Metrics** button in the status bar opens the pipeline's own cost: poll interval, scrape count and size, fetch, parse, store-update, and render times (last, median, maximum), the series and samples retained, the bytes the history holds, the JS heap where the browser exposes it, and the number of elements in the bar. `window.__fifiMetricsDiagnostics()` returns the same snapshot.

History is bounded: only the families the bar reads are retained, each series keeps at most 732 samples (one hour at the shortest interval), a series unseen for an hour is dropped, and at most 256 series are kept.

## 5. Frontend development workflow

During UI development, run `fifisrv` on `127.0.0.1:18791` and start Vite's dev server in a second terminal from the repository root:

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
