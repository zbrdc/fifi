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

No API key is needed by default: the browser and API clients on the loopback listener are served without a credential. Set `ENGINESRV_REQUIRE_API_KEY=1` before starting the server to require one. The rest of this section describes that mode.

The HTML shell at `/` and its hashed `/assets/*` files are static and unauthenticated. With the requirement on, all `/v1/*` API routes are protected.

Set `ENGINESRV_API_KEY` before starting the server and enter that value in the top auth bar at `http://127.0.0.1:18791/`. If `serve` generated a loopback key instead, use the key in the file whose path it printed at startup.

After you enter the key:

- On loopback connections, the browser exchanges the bearer key at `POST /v1/web-session` for an `HttpOnly; SameSite=Strict` session cookie (`fifi_session`), then clears the raw key from JavaScript memory.
- Sessions are kept strictly in server memory (revoked immediately on `Forget` / `DELETE /v1/web-session` or when `fifisrv` restarts), with a 2-hour idle timeout and an 8-hour maximum lifetime.
- Cookie-authenticated requests enforce loopback peer checks and same-origin `Origin` / `Sec-Fetch-Site` validation. API clients sending `Authorization: Bearer` continue to authenticate directly with no behavior change.
- The bearer key is kept for the tab's session when the server does not exchange it for a session — `POST /v1/web-session` answering 404, or 403, which can also be a refusal — and whenever a key is saved from the About panel's API key field. It is then held in `sessionStorage` under `fifi.api-key` — never in `localStorage` and never in a cookie — and stays in the page, which sends it as `Authorization: Bearer` with the API requests that need it (health and readiness are asked without it). A reload of the tab has it again only if the slot still holds it and the page can read it then, and so does a tab duplicated or restored from this one, because the browser copies a tab's session storage; it ends with the tab. `Forget` in the About panel, or saving an empty field, removes it.
- Where the browser refuses session storage, or the page cannot read the slot back after writing it, the page says so and claims no more. Without a session exchange the key is then in memory for this page, the page cannot say whether the tab's storage holds it, and the next reload uses whatever that storage holds when the page can read it then — this key if the write took, an earlier key if it did not — and sends no key of its own when it holds none or cannot be read; the page then asks for a key only when the server answers that one is needed. When the exchange for a session succeeded, the key is removed from the page; if the page could not confirm that the browser removed the key it keeps for the tab, it says that, and closing the tab is the way to be sure it is gone. The note under the About panel's key field, and the notice of its last Save or Forget, say what the tab's storage is known to hold, as one fresh read of it shows, and never more than that: the notice of a Save says that the key is set for the tab only while the storage is known to hold that very key, and no notice says what a reload will ask for, which the server decides when it answers; what a reload will have is said only as what the slot holds then, if the page can read it then. They are read again when the panel is shown, when the page comes back to the front, when another document of the tab changes the storage, and once a second while the panel or the auth bar is on screen and the tab is in front — not while the tab is hidden. The auth bar's notice of a key it could not confirm is read again the same way, closes once the storage is known to hold what was asked of it, and is dropped when the key is changed from another control or removed by the bar's own Forget. A server that answers `POST /v1/web-session` with 404 or 403 has not tried the key, and the page does not say that it works.

### Try chat tools

Open `http://127.0.0.1:18791/?chattools=1#chat` (or add `?chattools=1` before the `#` in your server URL). These experimental controls are off by default. Remove the parameter to return to the usual interface.

- Choose **Fork from here** under a completed reply. A separate chat opens with the messages through that reply. Nothing is generated until you send. The original keeps its later turns and any unfinished draft. Choose a model before continuing to switch.
- Switch chats to set aside unsent text, large pastes and attachments. **New chat** returns to the unfinished new message. Drafts stay in this page only: sending clears the draft, deleting the chat discards it, and a reload loses all drafts. Images are previews only.
- Type in **Search chats and messages**. Select an excerpt or press **Enter** to open the first matching message. **Previous** and **Next** move between matching messages in that chat. **Done** or **Escape** in the search controls returns to the composer. A title-only match opens the chat normally.
- Forks are ordinary chats saved in the browser, not links to the original. On save failure, keep the page open until you have copied anything you need. **Edit** and **Regenerate** still remove later turns in the chat you use them in.

## 4. Live status bar

The status bar sits under every view and shows facts from the server's Prometheus endpoint (`GET /metrics`): completed decode and prefill token rates, live and queued jobs, admission rate, and GPU power. Each fact carries a sparkline over the selected range (**2 min**, **10 min**, **1 hour**). Select a fact to open Monitor.

The bar is **off until you turn it on** with the **Live status bar** button in the sidebar footer. The choice is saved in the browser.

The bar reads `/metrics` with the same authentication as every other data route (the bearer key or the loopback session cookie). A fact disappears when the server does not publish its metric; it never shows zero for something that was not measured.

### How the readings are taken

- **Completed decode** and **Completed prefill** are rates of finished work. The server adds a request's tokens to its counters when the request completes, so a generation that is still running is not in the figure until it finishes, and the trend steps when requests do.
- A rate uses only adjacent scrapes. A missing metric, a first sighting, or a silence longer than three poll intervals leaves a gap; a rate is never computed across time the page did not observe. The trend shows the gap as a break rather than joining the readings on either side.
- A trend is drawn against time: its x axis is the selected range, so a silence is as wide as it was long and the line starts where the readings do. Longer ranges are bucketed by time; a bucket with no reading, or with a hole in it, stays a hole.
- A plotted total covers every owner the fact knew at that time. An owner is known at a time when a family of the fact had seen it by then and still remembers it — still reporting, judged gone, or only remembered as dropped. A time at which such an owner has no reading of its own in the plotted family has no total: the trend leaves a hole there instead of plotting a partial one. This holds for the whole window, so a point that was partial before coverage recovered is not drawn afterwards either. The owner is the `engine` label, or `gpu_uuid` for GPU power; a series without the label is checked on its own. A series that returns after being dropped is still known from when it was first seen, and the intervals it was gone for are kept, so each time is judged as it was then. A trend whose times all lack a total says `no complete samples`, not `no samples yet`. A family that has lost track of the series it held — over the series cap, or over the cap on the memory of dropped series — says `history is over capacity`, and so do the related families of the same fact, which are checked against it.
- A counter that decreases is treated as a reset. The rate stays, and the fact's tooltip says how many resets the window contains.
- Each series is divided by the time its own pairs cover, so an engine seen for ten seconds of a ten-minute window is not divided by another engine's span. The tooltip says how much of the window was observed.
- A figure summed across engines is shown only when every engine has a current reading. If one is missing, the fact reads `—` and the tooltip says how many series have no current sample; it never shows a partial total as the total.
- Each total is checked on its own, against every engine the fact has seen. An engine that still reports live jobs but has stopped reporting queued ones is named in the queued total, not hidden by the healthy one: `3 live · 1 queued (queued: 1 of 2 engines reporting)`. The same holds for the rejected and deferred figures in the admission tooltip. The qualifier appears only on figures that are shown; a part that reads `—` has no figure to qualify. A published part that has no rate of its own — a first sample, an interruption, or a family over capacity — makes the fact warn rather than look unconcerned. A trend whose current population is not whole says so in its description.
- A series that stays absent for longer than a minute (three staleness limits at longer intervals) is treated as gone and leaves the sum. The bar cannot tell an engine that left from one whose metric went missing, so the figure is labelled for what it is: `1 live · 0 queued (1 of 2 engines reporting)`, with the tooltip saying how many series dropped out in the last hour. If the series reports again, it counts again; if it is published again with timestamps too old to use, it is known again without a current reading, so its family goes back to `—` until a usable sample arrives. Absence is counted from the last scrape that carried a series, not from its last usable sample, so a series that had been publishing stale timestamps is not gone the moment it is left out.
- Samples older than three poll intervals (at least 15 s) are stale: the fact reads `—` and the bar says so. A series whose samples are all stale is still known, so it keeps its family's total unknown rather than dropping out of it — for as long as the server keeps publishing it that way. If it stops being published it is judged gone like any other series, once it has been absent for longer than a minute, and is then remembered as dropped coverage for an hour. The same goes for a series that was fresh and then starts publishing stale timestamps: it stays known, without a current reading, until the server stops publishing it, and only then is it judged gone. A timestamp that is not a decimal integer cannot be read, and is not treated as no timestamp: the line is not a sample, so the series has no reading from that scrape.
- If more than 256 series are seen, the least recently seen is dropped and the store can no longer tell which series are missing. Every fact that reads an affected family then reads `—` with `history is over capacity` in its tooltip, for as long as the page lives; the tooltip then says only that, and the trend's description counts no engines or GPUs, because the ones still held are not known to be all of them.
- Any interruption (a failed fetch, a hidden tab, switching the bar off) ends the current readings, and a scrape that was already on its way is discarded rather than taken as an observation after the interruption. When observation resumes, every series starts a new baseline, so the bar reads `—` until there is something current to show. An interruption in the same millisecond as the last sample breaks the pair just the same. Hiding the tab repaints the bar at once, and so does returning to it, so figures from before the interruption are not left on screen as live while the next scrape is on its way. The bar reads as interrupted, with no figure, from the moment the tab is hidden until a scrape succeeds, unless the server has refused the key or does not publish `/metrics`: those terminal states stay as they are.
- A failed scrape is reported at once as **Interrupted**, with the age of the last sample and the reason; the bar does not keep saying "Live" while its figures are no longer current. It recovers by itself with the next successful scrape.
- Histogram quantiles interpolate Prometheus buckets, `+Inf` included, and bucket increases are summed across engines first. Every bucket of every engine must be a current reading, every engine must report the same bounds, and all of them must have been observed at the same scrapes; a mean needs `_sum` and `_count` from the same engines at the same scrapes. Otherwise the reading is refused with its reason. Summary quantiles stay per series.

### Status bar settings

These settings are stored in the browser (`fifi-settings` in `localStorage`), not in the server configuration.

| Setting | Default | Meaning |
|---|---|---|
| `statusBar` | `false` | Shows the status bar and polls `/metrics`. The **Live status bar** button in the sidebar footer turns it off or on. |
| `statusRange` | `10m` | Window the trends and rate averages cover: `2m`, `10m`, or `1h`. |
| `metricsIntervalSec` | `5` | Seconds between scrapes while the tab is visible (5 to 60). The diagnostics panel offers 5, 10, and 30 s. |

Polling pauses while the tab is hidden and backs off after a failure (up to one minute). It stops when the server refuses the key or does not publish `/metrics`; the bar then shows no figures and a **Retry** button. A fact whose history is over capacity still says so in its tooltip then. The poll starts again by itself only for what could fix it: a key the server has just accepted, or a different server version. A missing route is otherwise left alone until **Retry**, until the bar is switched off and on, or until the page is reloaded. Coming back to the tab resumes a running poll but does not retry a refused key or a missing route.

For an explicit rollback without changing the saved setting, open the page with `?statusbar=0`.

### Diagnostics panel

The **Metrics** button in the status bar opens the pipeline's own cost: poll interval, scrape count and size, fetch, parse, store-update, and view-model-plus-render times (last, median, maximum), the cost of the once-a-second freshness pass, the series and samples retained, the bytes the history holds, the JS heap of the whole page where the browser exposes it, and the number of elements in the bar. `window.__fifiMetricsDiagnostics()` returns the same snapshot.

History is bounded: only the families the bar reads are retained, each series keeps at most 732 samples (one hour at the shortest interval), a series unseen for an hour is dropped, at most 256 series are kept, and a scrape larger than 4 MiB is cancelled while it is being read. An error body is read up to 64 KiB and the rest is cancelled; the HTTP status decides what the failure means.

## 5. Request inspector

The **Inspector** button in the top bar opens one panel for the whole application. It is docked beside the content on a wide window and becomes a sheet over it on a narrow one. It opens on the **Sampling & prompt** tab; whether it was left open is saved in the browser. `Escape` closes it when the focus is inside it, and the arrow keys switch tabs. Closing the panel returns the focus to the control that opened it; in Monitor, where rows are replaced as they refresh, that control is looked up again by its request.

**Sampling & prompt** holds the sampling parameters and the system prompt the chat composer sends. The inline parameter chips under the composer open this tab on the field they name.

**Request** shows one request's lifecycle:

- **Selecting a request.** A row in Monitor (in flight or recent) and the list at the top of the tab select the same request. An engine row's **Inspect** action in Models selects that engine and opens this tab. The server numbers its requests from one when it starts, so an id names a request only within the run that issued it, and its clock can move back: an id and a start time do not say that two rows are the same request, and a finished row is selected only when the board holds the same recorded row, compared field by field. The board does use an id and a start time to follow a request from sweep to sweep and to tell that the server has started again; that is continuity, not identity.
  - A finished row is selected at once when the board holds the same recorded row, compared field by field. When it does not, the row is shown as Monitor received it, with nothing selected; if a later answer carries the same recorded row, that row is selected.
  - An in-flight row is shown as Monitor received it, with nothing selected: the panel shows what it last saw, and says that it does not follow the request.
  - A reply's **Inspect request** action in Chat opens this tab with nothing selected and says why: the server's request log does not say which reply a request belongs to, and no sweep this page can make says which run answered it. Choose the request in Monitor or in the list, where the server's own row is shown.
  - When the server's ids start again, a request selected before that is dropped. A finished row that comes back under a retained id with any recorded field different is taken for a new run as well, because a finished row does not change while the server runs; A sweep can carry a request as in flight and finished at once: the server pushes the finished row before it takes the request out of the in-flight list, and reads the two lists one after the other. That overlap, repeated across sweeps, is one request finishing and not a new run. An in-flight row that comes alone under an id whose finished row is retained is a new run at once when it differs from that finished row in any recorded field. When it matches in every field the two rows carry, nothing tells the two rows apart: the server writes the finished line and takes the in-flight row out in two steps, and a writer delayed between them leaves that row listed after other completions have pushed the line out of the ring, so the row may be the finished request's own. The retained finished row then stands, nothing is cleared, and the in-flight row is shown as a request of its own, marked as one that may be the request finished under that id. That stays so for as many sweeps as the server lists the row: no number of sweeps turns it into a new run. When the server stops listing it, it is shown as a hole, like any request that was in flight and is no longer listed. When the board stops retaining that finished row, the row kept apart no longer names it and keeps the key it was shown under; the finished row of that request then joins it under that key. Nothing from before a new run stays shown, and only a finished entry can be selected by its recorded row: an entry that is in flight shows the in-flight row.
  - The time shown for a row Monitor received is the time of the fetch that carried it, not the time the rest of Monitor's refresh finished.
- **The lists.** The two lists at the top of the tab are drawn by the page rather than by the browser's own popup, so the page knows when one is open. A list that is open follows the board's sweeps: a row the server adds is there, a row that has left is gone at the next sweep, and the list is neither closed nor disabled under the reader's hand. `Escape` closes an open list and leaves the panel open with the focus on the button. A press, `F4` or `Alt+Down` opens a list; `F4`, `Alt+Up`, `Escape`, `Tab`, a press elsewhere or the focus leaving it close one. The arrow keys move the highlight and `Enter` chooses it; a press on a row chooses it and closes the list. A sweep that leaves nothing to compare with does not close or disable a list that is open; the control is disabled once the list is closed. A list is fitted to what the panel's pane shows, not to the window: on a short window a list that would run past the bottom of the pane opens upward instead, and no row ends up behind the inspector's header. An open list is fitted again whenever that room changes: the pane is scrolled under it, the window changes size, the pane changes shape, the rows come or go, or the body above it is rebuilt at another height (the lists are fitted after the body is drawn, not before, so the fit is to where the button stands once the body has its new height). A list whose button is scrolled out of the pane closes, because no row could be reached from where it stands, and so does a list whose button a rebuilt body has moved out of sight.
- **What is measured.** Queue wait (admission to engine start) and prefill (engine start to first batch) are the server's own durations. First token is admission to first batch and spans both, so it is shown as a figure and not as a third segment of the bar. Decode is shown as the rate the server reports (tokens after the first batch over the time from the first batch to the last), not as a duration. Prompt-processing and completion durations are not reported by the server: they are shown as `—` with the reason, and nothing is derived from token counts or rates. The time to the first batch is stated only when both queue wait and prefill were reported; a request that has only one of them says which is missing.
- **In flight.** The server publishes the current phase and the start time, so the panel shows the phase and the time elapsed on this device's clock at the last check. When this device's clock is behind the server's start time, the time elapsed is a hole with that reason, not a zero. The panel does not show when each phase began.
- **Not visible.** A request that was in flight and is not in the server's next answer is shown as a hole: this page knows neither how it ended nor whether it is still running.
- **Comparing.** **Compare with** puts a second retained request beside the first. A difference is shown only where both sides are reported. No comparison chosen is not a comparison whose request has gone missing; a comparison whose request has left the board is reported as missing, and choosing **None** clears that.
- **Failures.** A refused API key and a server without the recent-requests route are terminal: the panel names the failure, stops asking, and keeps the retained requests as history. Closing and reopening the panel, or leaving and returning to this tab, does not start it again; only a key the server has just accepted or a different server build does. A request that was on its way when such a recovery restarts the board is abandoned, so that its answer cannot stop the board again. The board is only polled while this tab is showing.

The board keeps at most 256 requests for 61 minutes. A request that falls outside that is no longer in the list. The limit is applied whenever the board is read, including while polling has stopped or is failing.

## 6. Frontend development workflow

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

`FIFI_BROWSER_TEST_ENGINES=32 FIFI_BROWSER_TEST_FILLER=196 npm run test:browser` runs the browser suite again with 32 engines and 196 filler model families. The suite needs ports 4319 and 9339 to be free, and stops the preview server and browser it starts even when a run fails. A check whose precondition a run could not establish is reported as `UNSETTLED`, and a run with an unsettled check does not pass.

Every browser-suite run also checks two properties of the page. While a reply streams, no frame adds more than a few elements: every element of every node added to the chat column since the check read the frame before is counted against the frame in which the check reads it, after that frame's animation callbacks and after layout, in a resize observer of the check's own (so a reply whose elements were rebuilt in a frame would count every block already written, and text rewritten in place is not counted; a run in which an element was added between such a reading and the next frame's first animation callback is unsettled, because the frame it was painted in is not known). What the check reads at that moment is what the frame shows: exactly the text of whole blocks already streamed, never a block the stream had not been given when the frame was read, and never fewer blocks than the frame before (a run in which the check's observer was not called in every frame is unsettled, and a change made for the paint by an observer or handler that runs after the check's own observer in that frame, and is undone in a later frame, would not be seen). Each block is on screen before the reply ends: the check waits two frames for it and then, if it is not there yet, up to five seconds more, so it does not establish how long a block that is late takes; the full render the page does once the reply has ended is not part of that. And from the first request of the run until the page has been navigated away and every other target the browser opened has ended, every request the page and its workers make goes to the origin the page was loaded from: every target is held until its network events are on and it has the same hold for targets of its own, and a request that does leave is reported with its origin and, as far as the browser names it, the code that made it.

`node test-contract/validate.mjs --base http://127.0.0.1:18791 --key-file <path> --binary <path to fifisrv> --revision <commit> --record <file>` checks a running engine against its own contract: the OpenAPI definition in `api/openapi.yaml`, as generated into `engine/src/server/testdata/openapi.json`. Every answer the contract gives a schema for is validated against the schema for that route, status and content type; a probe that asks for a success requires the status that means success, and each refusal is asked for with the status it is meant to answer with. What the contract states in words about a stream is checked as well, on the plain stream and on the one with thinking turned on: the first chunk carries the assistant role and empty content, the final chunk has an empty delta with a finish reason and usage, and `[DONE]` is the last event. The rule that think text arrives in `reasoning_content` and never in `content` is checked where it can be observed: think tags left in the answer text are reported, and a stream that breaks the contract is reported whether or not think text arrived in it. A chunk that carries a think fragment and answer text together is allowed by the contract and is not reported, and a reasoning fragment sent as untagged `content` cannot be told from an answer by this probe. A rule the run could not exercise (the contract lists no setting that turns thinking on, no think text arrived, no text arrived before the stream was cut off, the server does not give a web session) is reported as unexercised, and a run with one does not pass; a reference the contract does not define fails the run as well. No value that changes from run to run is compared with a fixed value; the one value compared with another is a request's id with its own recent-request row. The record holds the digest of the executable of the process found holding the listening socket on the base's loopback address and port, and how many processes on the host could not be inspected (every process is looked into, since one of another user can hold the socket by being handed it); the process that listens on that address and port is identified with the named binary only when the scan left no process it could not look into, and otherwise that probe is unexercised and the run does not pass. That identifies the listener and nothing more: a process that serves an accepted connection in the listener's place, or that forwards the requests elsewhere, is not found by looking for the listening descriptor (a remote engine, or a proxy in front of one, is recorded as not identified), the revision as given by the build's `--provenance` file for a binary with that digest (or, without one, as given on the command line; the engine does not report one), the digest of the model directory of the engine that served the completion (a model directory given as a symbolic link to a directory is followed; inside a directory, a symbolic link to a file is followed and digested by what that file holds, while a symbolic link to a directory is not followed and makes the model unidentified, as does any entry that cannot be read), the contract's digest and every probe's result. The API key is removed from everything printed or recorded, and a record that would still hold it is not written; what is searched is the record as it is written and parsed, so that a key with a quote or a backslash in it is found as well. A fixture engine in `test-contract/fake-engine.mjs` answers the same routes with bodies the contract's own schemas allow, so `npm test` exercises the script's rules — the web session among them, which the engine used for qualification does not offer — and checks that the script reports an engine that breaks one. A run that stops before the end still leaves the record of the probes it had made. A server that requires no key writes no key file, so pass any value with `--key` for such a server.
