/**
 * Views own their content; this module owns the shell: routing, shared
 * live telemetry, inline authentication, the model picker, and the chat list.
 */

import { ApiError, createWebSession, deleteWebSession, listRecentRequests, type Model } from "./api";
import { AboutView, applyTheme } from "./about";
import { keyOutcomeFor } from "./keynote";
import { ChatView } from "./chat";
import { Inspector } from "./inspector";
import type { MonitorInspectTarget } from "./monitor";
import { MetricsController } from "./metrics/controller";
import { MetricsPoller } from "./metrics/poller";
import { RequestBoard, parseBoardText } from "./requests/board";
import { SelectionStore } from "./selection";
import {
  EMPTY_SNAPSHOT,
  LiveStore,
  formatModelOption,
  telemetryStripFacts,
  type LiveSnapshot,
} from "./live-store";
import { MonitorView, type MonitorTab } from "./monitor";
import { ModelsView } from "./models";
import { noticeList } from "./notices";
import { chatMarkdown, searchChat } from "./history";
import { downloadText } from "./copy";
import { pollPlan } from "./panel";
import { TraceView } from "./trace";
import {
  API_KEY_SLOT,
  loadApiKey,
  loadSettings,
  onApiKeyChange,
  onSettingsChange,
  onStorageError,
  saveApiKey,
  saveSettings,
  sessionKeyHolds,
  type ChatRecord,
  type ThemeChoice,
} from "./store";

type ViewName = "chat" | "models" | "monitor" | "trace" | "about";
type PillState = "offline" | "starting" | "ready" | "busy" | "error" | "auth";

const pillLabels: Record<PillState, string> = {
  offline: "Offline",
  starting: "Starting",
  ready: "Ready",
  busy: "Busy",
  error: "Error",
  auth: "API key needed",
};

function el<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (found === null) throw new Error("Missing element #" + id);
  return found as T;
}

function announce(text: string): void {
  const region = document.getElementById("live-region");
  if (region !== null) region.textContent = text;
}

function main(): void {
  applyTheme(loadSettings().theme);

  const sidebar = el<HTMLElement>("sidebar");
  const sidebarToggle = el<HTMLButtonElement>("sidebar-toggle");
  const sidebarBackdrop = el<HTMLElement>("sidebar-backdrop");
  const chatList = el<HTMLUListElement>("chat-list");
  const newChatButton = el<HTMLButtonElement>("new-chat");
  const viewTitle = el<HTMLElement>("view-title");
  const modelPicker = el<HTMLSelectElement>("model-picker");
  const telemetryStrip = el<HTMLButtonElement>("telemetry-strip");
  const drawerButton = el<HTMLButtonElement>("drawer-button");
  const pill = el<HTMLButtonElement>("status-pill");
  const pillLabel = el<HTMLElement>("status-label");
  const authBar = el<HTMLFormElement>("auth-bar");
  const authReason = el<HTMLElement>("auth-bar-reason");
  const authInput = el<HTMLInputElement>("auth-bar-input");
  const authShow = el<HTMLButtonElement>("auth-bar-show");
  const authForget = el<HTMLButtonElement>("auth-bar-forget");
  const authClose = el<HTMLButtonElement>("auth-bar-close");
  const authTrigger = el<HTMLButtonElement>("auth-trigger");
  const versionLink = el<HTMLAnchorElement>("server-version-link");
  const versionLabel = versionLink.textContent ?? "";
  const statusBarHost = el<HTMLElement>("status-bar");
  const statusBarToggle = el<HTMLButtonElement>("status-bar-toggle");
  // Explicit rollback: ?statusbar=0 hides the bar whatever the saved setting says.
  const statusBarOff = new URLSearchParams(window.location.search).get("statusbar") === "0";

  const about = new AboutView(el<HTMLElement>("view-about"));
  // One selection and one request board for the whole shell. Every view reads and writes
  // these; the inspector shows what they hold.
  const selection = new SelectionStore();
  const board = new RequestBoard();
  const inspector = new Inspector({
    root: el<HTMLElement>("app"),
    host: el<HTMLElement>("inspector-host"),
    selection,
    board,
    onToggle: (open) => {
      drawerButton.setAttribute("aria-expanded", String(open));
      drawerButton.classList.toggle("is-active", open);
      syncBoardPolling();
    },
    onTabChange: () => syncBoardPolling(),
    fallbackFocus: () => drawerButton,
  });

  const noticeHost = document.createElement("div");
  noticeHost.className = "notice-host";
  document.body.append(noticeHost);

  // One banner per distinct text, newest last, at most three at a time.
  let noticeTexts: string[] = [];
  const noticeBanners = new Map<string, HTMLElement>();

  function dismissNotice(text: string): void {
    noticeTexts = noticeTexts.filter((t) => t !== text);
    renderNotices();
  }

  function buildNoticeBanner(text: string): HTMLElement {
    const banner = document.createElement("div");
    banner.className = "notice-banner";
    const msg = document.createElement("span");
    msg.className = "notice-text";
    msg.textContent = text;
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.className = "notice-dismiss";
    dismiss.textContent = "Dismiss";
    dismiss.addEventListener("click", () => dismissNotice(text));
    banner.append(msg, dismiss);
    return banner;
  }

  function renderNotices(): void {
    for (const [text, banner] of noticeBanners) {
      if (!noticeTexts.includes(text)) {
        banner.remove();
        noticeBanners.delete(text);
      }
    }
    noticeHost.textContent = "";
    for (const text of noticeTexts) {
      let banner = noticeBanners.get(text);
      if (banner === undefined) {
        banner = buildNoticeBanner(text);
        noticeBanners.set(text, banner);
      }
      noticeHost.append(banner);
    }
  }

  function showNotice(text: string): void {
    noticeTexts = noticeList(noticeTexts, text);
    renderNotices();
  }

  onStorageError((message) => showNotice(message));

  let authManualOpen = false;
  /** Whether the bar, opened by hand, is saying that the session is active. */
  let authSaysSession = false;
  /** What the bar is saying of a key it handled, while it is saying it: what was asked of the
   *  tab's storage, the key it was asked for, what is said of it first, and whether the bar
   *  stays open once the storage is known to hold what was asked. The key is kept in memory
   *  to tell whether the storage still holds that very key; it is never shown. */
  /** What is said first of the key the bar handled, before what a fresh read of the tab's
   *  storage says of it: nothing; that the server did not exchange the key for a session; or
   *  that the server exchanged it for one. What is said of the session is said again from
   *  what is the case when it is shown. */
  type AuthLead = "none" | "not-exchanged" | "session";
  let authOutcome: { kind: "set" | "removed"; key: string; lead: AuthLead; keepOpen: boolean } | null = null;
  /** Whether the key is being changed by the bar's own controls. */
  let authOwnChange = false;
  /** The timer that reads the tab's storage again while a notice about the key is on screen. */
  let keyPoll: number | undefined;
  let webSessionActive = false;
  /** The credential generation: incremented whenever the key or session the page asks with
   *  changes, so a reply that started under an earlier credential cannot set the current
   *  reply's speed. */
  let credentialEpoch = 0;
  let lastReplyTokPerSec: number | null = null;
  let streaming = false;
  let latestSnapshot: LiveSnapshot | null = null;
  // What the page last knew of the engine's public answers. Health and readiness are asked for
  // without any key or session, so they are kept when what the page asks the server with
  // changes, as the last thing known.
  let lastPublic = { healthOk: false, readyOk: false };
  let currentPill: PillState = "offline";
  let currentView: ViewName = "chat";

  function syncAuthControls(): void {
    const hasAuth = loadApiKey() !== "" || webSessionActive;
    authForget.hidden = !hasAuth;
    authTrigger.textContent = webSessionActive
      ? "Session · active"
      : loadApiKey() !== ""
        ? "API key · set"
        : "API key";
  }

  /** What the bar says when it is opened by hand: that the session is active, or that a key is
   *  asked for. */
  const SESSION_ACTIVE = "Authenticated via loopback HttpOnly session cookie.";
  const KEY_ASKED = "Enter your bearer API key to start a loopback web session.";
  const AUTH_REJECTED = "The server rejected the API key. Enter the correct key, then send again.";
  const authBarReason = (): string => (webSessionActive ? SESSION_ACTIVE : KEY_ASKED);
  /** What is said first of the key the bar handled. A session the server has since ended is
   *  not said to be set any more. */
  const authLeadText = (lead: AuthLead): string =>
    lead === "session"
      ? webSessionActive
        ? "The session is set. "
        : "The session is no longer set: the server asks for a key. "
      : lead === "not-exchanged"
        ? "The server did not exchange this key for a session, so the page cannot say yet whether the key works. "
        : "";

  /** What the bar says changes only through here, so that whether it is taken to be saying
   *  that the session is active is never left behind by what it now says. What is on screen
   *  is not rewritten while it does not change: a read that finds the same state leaves the
   *  notice, and the text the reader may have selected in it, as it is. */
  function sayAuthReason(text: string): void {
    authSaysSession = text === SESSION_ACTIVE;
    if (authReason.textContent !== text) authReason.textContent = text;
  }

  /** The page's knowledge of the session changes: what the bar says of a session it set, or
   *  of a key, is said again from what is now the case. */
  function setWebSessionActive(active: boolean): void {
    if (webSessionActive === active) return;
    webSessionActive = active;
    if (!active) {
      credentialEpoch += 1;
      lastReplyTokPerSec = null;
    }
    syncAuthControls();
    refreshAuthReason();
  }

  function openAuthBar(reason: string, focus = true): void {
    authManualOpen = true;
    // The bar is opened to say something else: what it said of a key it handled is over.
    authOutcome = null;
    sayAuthReason(reason);
    authInput.value = loadApiKey();
    syncAuthControls();
    authBar.hidden = false;
    if (focus) authInput.focus();
    watchKeyNotices();
  }

  function closeAuthBar(): void {
    authManualOpen = false;
    authOutcome = null;
    authSaysSession = false;
    authBar.hidden = true;
    watchKeyNotices();
  }

  /** What the bar says of the key it handled follows a fresh read of the tab's storage, as
   *  the About panel's notices do: the same text for the same storage state. Once the storage
   *  is known to hold what was asked of it, and nothing else is to be said, the bar closes. */
  function refreshAuthReason(): void {
    if (authOutcome === null || authBar.hidden) return;
    const held = sessionKeyHolds(authOutcome.key);
    if (held === (authOutcome.kind === "set" ? "same" : "none") && !authOutcome.keepOpen) {
      closeAuthBar();
      return;
    }
    sayAuthReason(authLeadText(authOutcome.lead) + keyOutcomeFor(authOutcome.kind, held));
  }

  /** The About panel's note and notice, and the bar's notice, are read again. */
  function rereadKeyNotices(): void {
    if (currentView === "about") about.followKeyNote();
    refreshAuthReason();
  }

  /** A change made in this very document — by the browser's tools or an extension — raises no
   *  event, so while the About panel or the bar is on screen, and the tab is in front, the
   *  storage is read again every second. A tab that is hidden is not read for: nothing is on
   *  screen to be kept true, and the storage is read at once when the tab comes back. */
  function watchKeyNotices(): void {
    const wanted = !document.hidden && (currentView === "about" || !authBar.hidden);
    if (wanted && keyPoll === undefined) keyPoll = window.setInterval(rereadKeyNotices, 1000);
    else if (!wanted && keyPoll !== undefined) {
      window.clearInterval(keyPoll);
      keyPoll = undefined;
    }
  }

  // The key can be set or forgotten from the About panel's field as well. The bar follows it:
  // its field takes the new key, and what it was saying of the key it handled is over.
  onApiKeyChange(() => {
    syncAuthControls();
    // What the page asks the server with has changed: a refresh that is under way found a
    // state that is over, and is not taken for the state of the new key or the new session.
    liveStore.invalidate();
    forgetCredentials();
    if (authOwnChange) return;
    authInput.value = loadApiKey();
    if (authOutcome !== null) closeAuthBar();
    else if (!authBar.hidden) {
      // A refusal the old snapshot put on the bar is not kept for a credential that is not
      // the one it refused. A bar opened by the snapshot closes; one opened by hand says
      // what is asked for while the new probe is pending.
      if (!authManualOpen) closeAuthBar();
      else sayAuthReason(authBarReason());
    }
  });

  function setPill(state: PillState): void {
    if (state === currentPill) return;
    currentPill = state;
    const cssState = state === "auth" ? "busy" : state;
    pill.className = "pill pill-" + cssState;
    pillLabel.textContent = pillLabels[state];
    pill.title =
      state === "auth"
        ? "Enter API key to unlock the server"
        : "Open Monitor";
    announce(pillLabels[state]);
  }

  /** What the pill says while no snapshot is current: the engine's health and readiness as
   *  last answered — they are public, and are kept — and that a key is needed when the page has
   *  neither a key nor a session to ask with, for the server refuses every protected route for
   *  such a request. Nothing else is claimed: whether the server accepts what the page asks
   *  with now is for the probe made in the place of the one that was under way to tell. */
  function pillWithoutSnapshot(): PillState {
    if (!lastPublic.healthOk) return "offline";
    if (!webSessionActive && loadApiKey() === "") return "auth";
    return lastPublic.readyOk ? "ready" : "starting";
  }

  /** What the page asks the server with has changed. What was answered for the key or the
   *  session before is not what the page may show now, so it is dropped at once: the models,
   *  the server's facts, the telemetry and the session's own state. What is left is what the
   *  page still knows — the engine's public health and readiness as last answered — until the
   *  probe made in the place of the one that was under way answers for what the page asks with
   *  now. */
  function forgetCredentials(): void {
    credentialEpoch += 1;
    lastReplyTokPerSec = null;
    latestSnapshot = null;
    const keyNeeded = !webSessionActive && loadApiKey() === "";
    const known: LiveSnapshot = { ...EMPTY_SNAPSHOT, healthOk: lastPublic.healthOk, readyOk: lastPublic.readyOk };
    if (keyNeeded) {
      // A key is needed: that is what the picker says, as the pill does.
      renderPicker(null, true, known);
    } else {
      // With a key in the tab nothing is known of the models until the server has answered,
      // and the picker says nothing of them.
      modelPicker.textContent = "";
      modelPicker.disabled = true;
    }
    syncEngineContext(known);
    renderTelemetryStrip(known);
    about.updateModels(null);
    versionLink.textContent = versionLabel;
    chat.setOffline(!lastPublic.healthOk);
    if (!streaming) setPill(pillWithoutSnapshot());
  }

  const liveStore = new LiveStore();

  // The request board is polled with the metrics poll's own lifecycle (one request at a
  // time, a four-second deadline, nothing while the tab is hidden, a terminal failure
  // stopped until what could fix it changes), and only while the inspector's request tab
  // is showing: nothing else in the shell reads it.
  const boardFailureText: Record<string, string> = {
    unauthorized: "the API key was refused",
    unsupported: "the server has no recent-requests route",
    network: "the server is unreachable",
    timeout: "the request timed out",
  };
  let boardTerminal = false;
  let boardWanted = false;
  const boardPoller = new MetricsPoller(
    {
      fetchText: async (signal) => ({ text: JSON.stringify(await listRecentRequests(signal)) }),
      now: Date.now,
      setTimer: (fn, ms) => window.setTimeout(fn, ms),
      clearTimer: (id) => window.clearTimeout(id),
      isHidden: () => document.hidden,
      onScrape: (text, at) => {
        const body = parseBoardText(text);
        if (body === null) {
          board.fail(at, "the server's answer could not be read");
          return;
        }
        boardTerminal = false;
        board.ingest(body, at);
      },
      onFailure: (kind, message) => {
        if (kind === "unauthorized" || kind === "unsupported") boardTerminal = true;
        board.fail(Date.now(), boardFailureText[kind] ?? message);
      },
    },
    { intervalMs: 5000, maxChars: 4 * 1024 * 1024 }
  );
  function syncBoardPolling(): void {
    const wanted = inspector.isOpen && inspector.activeTab === "request";
    if (wanted === boardWanted) return;
    boardWanted = wanted;
    if (!wanted) {
      boardPoller.stop();
      return;
    }
    // A terminal failure stays terminal across closing and reopening the panel and across
    // tabs: it is started again only by what could fix it (see restartBoard).
    if (!boardTerminal) boardPoller.start();
  }
  // A stopped board is started again only by what could fix it: a session the server has
  // just accepted, or a different server build (see applySnapshot and the auth bar).
  function restartBoard(): void {
    boardTerminal = false;
    if (!boardWanted) return;
    // An answer to a request sent before the recovery must not stop the board again: it is
    // abandoned, and the next request carries the new key or goes to the new build.
    boardPoller.stop();
    boardPoller.start();
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) boardPoller.invalidate();
    else if (boardWanted && !boardTerminal) void boardPoller.pollNow("return");
  });

  const metrics = new MetricsController({
    host: statusBarHost,
    enabled: loadSettings().statusBar && !statusBarOff,
    range: loadSettings().statusRange,
    intervalSec: loadSettings().metricsIntervalSec,
    announce,
    openMonitor: () => {
      window.location.hash = "#monitor";
    },
    onRangeChange: (range) => saveSettings({ ...loadSettings(), statusRange: range }),
    onIntervalChange: (sec) => saveSettings({ ...loadSettings(), metricsIntervalSec: sec }),
  });

  // A stopped metrics poll is restarted only by what could fix it: a
  // session that has just become accepted, a different server build, or
  // the reader pressing Retry.
  let lastAuthOk: boolean | null = null;
  let lastServerVersion: string | null = null;
  // Monitor's Metrics tab collects on its own account, so it works with
  // the status bar switched off; the bar stays hidden unless it is wanted.
  let metricsTabOpen = false;

  function applyMetrics(): void {
    const wantBar = loadSettings().statusBar && !statusBarOff;
    metrics.setEnabled(wantBar || metricsTabOpen);
    statusBarHost.hidden = !wantBar;
  }

  function syncStatusBarToggle(): void {
    statusBarToggle.setAttribute("aria-pressed", String(loadSettings().statusBar && !statusBarOff));
  }

  statusBarToggle.addEventListener("click", () => {
    saveSettings({ ...loadSettings(), statusBar: !loadSettings().statusBar });
  });

  function renderTelemetryStrip(snap: LiveSnapshot): void {
    const modelId = loadSettings().model;
    const speed =
      lastReplyTokPerSec !== null ? { kind: "last" as const, tokPerSec: lastReplyTokPerSec } : null;
    const facts = telemetryStripFacts(snap, modelId, speed);
    telemetryStrip.textContent = "";
    telemetryStrip.hidden = facts.length === 0;
    for (let i = 0; i < facts.length; i++) {
      const fact = facts[i]!;
      if (i > 0) {
        const sep = document.createElement("span");
        sep.className = "strip-sep";
        sep.setAttribute("aria-hidden", "true");
        sep.textContent = "\u00b7";
        telemetryStrip.append(sep);
      }
      const span = document.createElement("span");
      span.className = "strip-item";
      span.textContent = fact.label;
      span.title = fact.title;
      telemetryStrip.append(span);
    }
  }

  function renderPicker(models: Model[] | null, unauthorized: boolean, snap: LiveSnapshot): void {
    const settings = loadSettings();
    modelPicker.textContent = "";
    if (models === null || models.length === 0) {
      const option = document.createElement("option");
      option.textContent = unauthorized ? "API key needed" : "No models";
      option.value = "";
      modelPicker.append(option);
      modelPicker.disabled = true;
      return;
    }
    modelPicker.disabled = false;
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = formatModelOption(model.id, snap.system);
      if (model.id === settings.model) option.selected = true;
      modelPicker.append(option);
    }
    if (settings.model === "" || !models.some((m) => m.id === settings.model)) {
      const first = models[0];
      if (first !== undefined) {
        modelPicker.value = first.id;
        saveSettings({ ...loadSettings(), model: first.id });
      }
    }
  }

  function engineForModel(snap: LiveSnapshot, modelId: string) {
    return snap.system?.engines.find((e) => e.model === modelId) ?? snap.system?.engines[0];
  }

  function engineContext(snap: LiveSnapshot) {
    const engine = engineForModel(snap, loadSettings().model);
    return {
      defaults: engine?.sampling_defaults ?? null,
      sampleTraceAllowed: snap.system?.capabilities?.sample_trace ?? null,
      thinkingCapability: engine?.capabilities?.thinking ?? null,
    };
  }

  function selectedEngine(snap: LiveSnapshot) {
    const selected = snap.system?.engines.find((e) => e.id === selection.snapshot().engineId) ?? null;
    return selected === null ? null : { id: selected.id, model: selected.model, state: selected.state };
  }

  function syncEngineContext(snap: LiveSnapshot): void {
    const engine = engineForModel(snap, loadSettings().model);
    const ctx = engineContext(snap);
    // The engine selection starts at the picker's engine and then belongs to the reader:
    // a later sweep never takes it back.
    if (selection.snapshot().engineId === null && engine !== undefined) {
      selection.selectEngine(engine.id);
    }
    inspector.setEngineContext({ ...ctx, engine: selectedEngine(snap) });
    chat.setEngineContext(ctx);
  }

  // The engine the panel names follows the selection at once, wherever the selection was made.
  selection.subscribe(() => {
    if (latestSnapshot !== null) {
      inspector.setEngineContext({ ...engineContext(latestSnapshot), engine: selectedEngine(latestSnapshot) });
    }
  });

  function applySnapshot(snap: LiveSnapshot): void {
    // What the page asks the server with has changed since this snapshot was taken: nothing of
    // what it carries was asked for with what the page asks with now, so none of it is applied
    // — not the models, the server's facts or the telemetry, not the pill, and not the session.
    // (A reply that ends reapplies the last snapshot; the probe made in the place of the one
    // that was under way is what tells the page what the server answers now.)
    if (!liveStore.isCurrent()) return;
    latestSnapshot = snap;
    lastPublic = { healthOk: snap.healthOk, readyOk: snap.readyOk };
    const authOk = snap.healthOk && !snap.unauthorized;
    if (authOk && lastAuthOk === false) {
      metrics.retry("credentials");
      restartBoard();
    }
    lastAuthOk = authOk;
    const serverVersion = snap.system?.version ?? null;
    if (serverVersion !== null && lastServerVersion !== null && serverVersion !== lastServerVersion) {
      metrics.retry("server");
      restartBoard();
    }
    if (serverVersion !== null) lastServerVersion = serverVersion;
    chat.setOffline(!snap.healthOk);
    renderPicker(snap.models, snap.unauthorized, snap);
    syncEngineContext(snap);
    renderTelemetryStrip(snap);
    about.updateModels(snap.models);

    if (snap.system?.version) {
      versionLink.textContent = "v" + snap.system.version;
    }

    if (!streaming) {
      if (!snap.healthOk) setPill("offline");
      else if (snap.unauthorized) setPill("auth");
      else setPill(snap.readyOk ? "ready" : "starting");
    }

    if (snap.healthOk && snap.unauthorized) {
      setWebSessionActive(false);
      if (authBar.hidden) {
        sayAuthReason("API key required");
        authBar.hidden = false;
        watchKeyNotices();
      } else if (authSaysSession) {
        // The bar was opened by hand while the session was active: the server now answers
        // that a key is required, so what the bar says of the session is over.
        sayAuthReason("API key required");
      }
    } else {
      if (snap.healthOk && !snap.unauthorized && loadApiKey() === "" && snap.models !== null) {
        setWebSessionActive(true);
      }
      if (!authManualOpen) {
        authBar.hidden = true;
        watchKeyNotices();
      }
    }
  }

  liveStore.subscribe(applySnapshot);

  const chat = new ChatView(
    el<HTMLElement>("chat-column"),
    el<HTMLElement>("chat-scroll"),
    el<HTMLTextAreaElement>("composer-input"),
    el<HTMLButtonElement>("send-button"),
    el<HTMLElement>("send-icon"),
    el<HTMLElement>("stop-icon"),
    {
      onBusyChange: (busy) => {
        streaming = busy;
        if (busy) {
          setPill("busy");
        } else if (latestSnapshot !== null) {
          applySnapshot(latestSnapshot);
          void triggerRefresh(true);
        } else {
          // Nothing current is known of what the server answers the page: the pill says what
          // the page still knows (see pillWithoutSnapshot). The probe made in the place of the
          // one that was under way when the key or the session changed is what tells the rest.
          setPill(pillWithoutSnapshot());
        }
      },
      onUnauthorized: (replyEpoch) => {
        if (replyEpoch !== credentialEpoch) return;
        if (authBar.hidden) {
          openAuthBar(AUTH_REJECTED, true);
          return;
        }
        // Another reply's refusal for the same credential closes over a form already open:
        // keep the key the reader is typing and its focus; only bring the notice in line.
        sayAuthReason(AUTH_REJECTED);
      },
      onChatsChanged: (changed) => {
        if (changed && searchList?.stored) {
          // A local edit or fork already has the whole record. Don't fetch every chat again.
          searchList.chats = [changed, ...searchList.chats.filter((row) => row.id !== changed.id)];
          drawChatList(searchList);
        } else void renderChatList();
      },
      onNotice: (text) => showNotice(text),
      onAnnounce: (text) => announce(text),
      onShowTrace: (message) => {
        new TraceView(el<HTMLElement>("view-trace"), message, () => showView("chat"));
        showView("trace");
      },
      onOpenInspector: (field) => inspector.open({ tab: "sampling", focusField: field }),
      onInspectRequest: inspectFromReply,
      getCredentialEpoch: () => credentialEpoch,
      onReplySpeed: (tokPerSec, replyEpoch) => {
        if (replyEpoch !== credentialEpoch) return;
        lastReplyTokPerSec = tokPerSec;
        if (latestSnapshot !== null) renderTelemetryStrip(latestSnapshot);
      },
    }
  );

  modelPicker.addEventListener("change", () => {
    saveSettings({ ...loadSettings(), model: modelPicker.value });
    if (latestSnapshot !== null) {
      // Choosing a model chooses the engine that serves it.
      selection.selectEngine(engineForModel(latestSnapshot, modelPicker.value)?.id ?? null);
      syncEngineContext(latestSnapshot);
      renderTelemetryStrip(latestSnapshot);
    }
  });

  telemetryStrip.addEventListener("click", () => {
    window.location.hash = "#monitor";
  });

  pill.addEventListener("click", () => {
    if (currentPill === "auth") {
      openAuthBar("Enter the server API key to unlock models and telemetry.", true);
    } else {
      window.location.hash = "#monitor";
    }
  });

  authShow.addEventListener("click", () => {
    const reveal = authInput.type === "password";
    authInput.type = reveal ? "text" : "password";
    authShow.textContent = reveal ? "Hide" : "Show";
    authShow.setAttribute("aria-pressed", String(reveal));
  });

  authBar.addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = authInput.value.trim();
    if (key === "") return;
    // A new key is being tried: what the bar said of the key it handled before is over.
    authOutcome = null;
    let kept = true;
    try {
      const mode = await createWebSession(key);
      authOwnChange = true;
      try {
        if (mode === "cookie") {
          // The server holds the HttpOnly session cookie; drop the raw key from JS memory. A
          // key the browser would not remove would be sent again on the next reload. The
          // session is set before the key is removed, so the credential display is cleared
          // against the state the page now has: with a session and no key, it does not claim
          // that a key is needed.
          setWebSessionActive(true);
          kept = saveApiKey("");
        } else {
          kept = saveApiKey(key);
          setWebSessionActive(false);
        }
      } finally {
        authOwnChange = false;
      }
    } catch (err) {
      // Only a refusal is a rejection: a server that could not be asked says nothing about
      // the key.
      sayAuthReason(
        err instanceof ApiError && err.status === 401
          ? "The server rejected the API key. Check the key and try again."
          : "The server could not be asked about this key, so the page cannot say whether it works. Try again."
      );
      authInput.focus();
      return;
    }
    authInput.value = "";
    syncAuthControls();
    if (kept) {
      closeAuthBar();
    } else if (webSessionActive) {
      // The bar stays open to say what is known about the key, and what is not. `kept` is
      // false when the browser refused the write and when the slot could not be read back;
      // what the slot holds is read again for as long as the bar says it.
      openAuthBar("", false);
      authOutcome = { kind: "removed", key: "", lead: "session", keepOpen: false };
      refreshAuthReason();
    } else {
      // A server that does not exchange keys for a session has not tried the key.
      openAuthBar("", false);
      authOutcome = { kind: "set", key, lead: "not-exchanged", keepOpen: true };
      refreshAuthReason();
    }
    // A key the server has just accepted is the one thing that can fix a
    // metrics poll, or the request board, stopped by a refused key.
    metrics.retry("credentials");
    restartBoard();
    void triggerRefresh(true);
    if (currentView === "models") void modelsView.refresh(true);
  });

  authForget.addEventListener("click", async () => {
    await deleteWebSession();
    // The session has ended at the server. Its state changes before the key is removed, so
    // the credential display is cleared against the state the page now has: with no key and
    // no session, both the picker and the pill say that a key is needed while the refresh
    // that follows is held.
    setWebSessionActive(false);
    authOwnChange = true;
    let removed: boolean;
    try {
      removed = saveApiKey("");
    } finally {
      authOwnChange = false;
    }
    authInput.value = "";
    syncAuthControls();
    if (removed) {
      // The key is gone from the tab's storage, as far as the page can tell, and the session
      // is ended: what the bar was saying, of a key it handled or of the session that was
      // active, is over. The bar closes if it was open for a key it handled; a bar that was
      // opened by hand says what is now the case.
      if (authOutcome !== null) closeAuthBar();
      else if (!authBar.hidden && authSaysSession) openAuthBar(authBarReason(), false);
    } else {
      openAuthBar("", false);
      authOutcome = { kind: "removed", key: "", lead: "none", keepOpen: false };
      refreshAuthReason();
    }
    void triggerRefresh(true);
  });

  authClose.addEventListener("click", closeAuthBar);

  authTrigger.addEventListener("click", () => {
    if (!authBar.hidden) closeAuthBar();
    else openAuthBar(authBarReason(), true);
    closeSidebar();
  });

  const themeButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>("#theme-segmented button[data-theme-choice]")
  );
  function syncThemeButtons(choice: ThemeChoice): void {
    for (const b of themeButtons) {
      b.setAttribute("aria-pressed", String(b.dataset.themeChoice === choice));
    }
  }
  for (const b of themeButtons) {
    b.addEventListener("click", () => {
      const choice = b.dataset.themeChoice as ThemeChoice;
      saveSettings({ ...loadSettings(), theme: choice });
    });
  }
  syncThemeButtons(loadSettings().theme);
  syncAuthControls();

  let pollOutstanding = false;

  async function triggerRefresh(force = false): Promise<void> {
    if (pollOutstanding && !force) return;
    pollOutstanding = true;
    try {
      const snap = await liveStore.refresh(force);
      if (
        pollPlan({
          monitorVisible: currentView === "monitor",
          lastKnownServerReady: snap.readyOk,
        }).refreshMonitor
      ) {
        await monitor.refresh();
      }
    } finally {
      pollOutstanding = false;
    }
  }

  let searchQuery = "";
  type Listing = { chats: ChatRecord[]; stored: boolean };
  let searchList: Listing | undefined;
  const searchInput = document.createElement("input");
  searchInput.type = "search";
  searchInput.className = "chat-search";
  searchInput.placeholder = chat.chatTools ? "Search chats and messages" : "Search chats";
  searchInput.setAttribute("aria-label", searchInput.placeholder);
  if (chat.chatTools) searchInput.addEventListener("focus", () => {
    if (searchList?.stored === false) void renderChatList();
  });
  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value;
    if (chat.chatTools) {
      chat.closeFind();
      if (searchList) drawChatList(searchList);
    } else void renderChatList();
  });
  if (chat.chatTools) searchInput.addEventListener("keydown", (event) => {
    if (event.isComposing || !searchList) return;
    const first = chatList.querySelector<HTMLButtonElement>(".chat-open");
    if (event.key === "Enter") first?.click();
    if (event.key === "ArrowDown") {
      event.preventDefault();
      first?.focus();
    }
  });
  chatList.parentElement?.insertBefore(searchInput, chatList);
  chatList.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const buttons = Array.from(chatList.querySelectorAll<HTMLButtonElement>(".chat-open"));
    const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (at < 0) return;
    e.preventDefault();
    const next = e.key === "ArrowDown" ? buttons[at + 1] : buttons[at - 1];
    next?.focus();
  });

  let listRender = 0;
  let listDrawn = 0;
  async function renderChatList(): Promise<void> {
    // An answer is drawn unless a later render has already been drawn. A read that is answered
    // after a later one was drawn is late and is dropped, so that it cannot bring back a chat
    // that was deleted or hide one that was saved; a later read that is still waiting does not
    // keep an earlier answer off the screen, so the list is never left as it was for a read
    // that has not come back.
    const render = ++listRender;
    searchList = undefined;
    let listed: Listing;
    try {
      listed = await chat.listChats();
    } catch {
      if (render <= listDrawn) return;
      listDrawn = render;
      chatList.textContent = "";
      const item = document.createElement("li");
      item.className = "chat-empty";
      item.textContent = "Chat storage is unavailable.";
      chatList.append(item);
      return;
    }
    if (render <= listDrawn) return;
    listDrawn = render;
    // Reuse the rows already in memory instead of reading IndexedDB on every keystroke.
    if (chat.chatTools) searchList = listed;
    drawChatList(listed);
  }

  function drawChatList(listed: Listing): void {
    chatList.textContent = "";
    if (!listed.stored) {
      const item = document.createElement("li");
      item.className = "chat-empty";
      item.textContent = "Saved chats could not be read; only the chats this page still holds are listed.";
      chatList.append(item);
    }
    const chats = listed.chats;
    const currentId = chat.currentChatId();
    if (chats.length === 0) {
      const item = document.createElement("li");
      item.className = "chat-empty";
      item.textContent = listed.stored ? "No chats yet." : "No chats could be read.";
      chatList.append(item);
      return;
    }
    const visible = chats.flatMap((record) => {
      const match = searchChat(record, searchQuery, chat.chatTools);
      return match === null ? [] : [{ record, hit: match === "chat" ? undefined : match }];
    });
    if (visible.length === 0) {
      const item = document.createElement("li");
      item.className = "chat-empty";
      item.textContent = "No chats match the search.";
      chatList.append(item);
      return;
    }
    for (const { record, hit } of visible) {
      const item = document.createElement("li");
      item.className = "chat-item";
      if (record.id === currentId) item.setAttribute("aria-current", "true");
      const open = document.createElement("button");
      open.type = "button";
      open.className = "chat-open";
      open.textContent = record.title;
      if (hit) {
        const preview = document.createElement("span");
        preview.className = "chat-excerpt";
        preview.textContent = hit.excerpt;
        open.append(preview);
      }
      if (chat.activeChatIds().includes(record.id)) {
        item.classList.add("is-generating");
        const mark = document.createElement("span");
        mark.className = "chat-generating";
        mark.setAttribute("role", "img");
        mark.setAttribute("aria-label", "Generating");
        // Before the title: the button clips what does not fit, and a long title would push a
        // mark that came after it out of sight.
        open.prepend(mark);
      }
      open.addEventListener("click", () => {
        if (currentView !== "chat") {
          if (hit) showView("chat");
          window.location.hash = "#chat";
        }
        closeSidebar();
        void chat.openChat(record.id, hit).then(() => {
          if (chat.chatTools && chat.currentChatId() === record.id && item.isConnected) {
            chatList.querySelector("[aria-current]")?.removeAttribute("aria-current");
            item.setAttribute("aria-current", "true");
          }
        }).catch(() => showNotice("Could not open this chat."));
      });
      const startRename = (): void => {
        const editor = document.createElement("input");
        editor.type = "text";
        editor.className = "chat-rename";
        editor.value = record.title;
        editor.setAttribute("aria-label", "Rename chat");
        open.replaceWith(editor);
        editor.focus();
        editor.select();
        let done = false;
        const commit = (save: boolean): void => {
          if (done) return;
          done = true;
          if (save && editor.value.trim() !== "") {
            // The rename goes to the chat's current record, not to the row's copy of it.
            void chat.renameChat(record.id, editor.value.trim()).then(() => renderChatList());
            return;
          }
          void renderChatList();
        };
        editor.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") commit(true);
          if (ev.key === "Escape") commit(false);
        });
        editor.addEventListener("blur", () => commit(true));
      };
      open.addEventListener("dblclick", startRename);
      const rename = document.createElement("button");
      rename.type = "button";
      rename.className = "chat-action";
      rename.title = "Rename chat";
      rename.setAttribute("aria-label", "Rename chat: " + record.title);
      rename.innerHTML =
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M4 20h4l10-10-4-4L4 16v4zM13 7l4 4" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/></svg>';
      rename.addEventListener("click", startRename);
      const exp = document.createElement("button");
      exp.type = "button";
      exp.className = "chat-action";
      exp.title = "Export chat as markdown";
      exp.setAttribute("aria-label", "Export chat: " + record.title);
      exp.innerHTML =
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 19h14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>';
      exp.addEventListener("click", () => {
        downloadText("chat.md", chatMarkdown(record), "text/markdown");
      });
      const del = document.createElement("button");
      del.type = "button";
      del.className = "chat-delete";
      del.title = "Delete chat";
      del.setAttribute("aria-label", "Delete chat: " + record.title);
      del.textContent = "\u2715";
      del.addEventListener("click", async () => {
        chat.abort(record.id);
        // The chat is being deleted, so it leaves the list now and not when the delete ends:
        // the delete can wait for a save, and its row must not stay reachable meanwhile. The
        // row is taken out at once, and not when a list read comes back; the list is drawn
        // again below, whatever the outcome.
        item.remove();
        void renderChatList();
        if (!(await chat.deleteChat(record.id))) {
          // The delete failed, so the reply it kept is saved again with the chat.
          chat.saveHeldRecord(record.id);
          // The chat is still there, so its row is put back at once, without waiting for a
          // read; the list is drawn again from storage when one comes back.
          if (!item.isConnected) chatList.append(item);
          await renderChatList();
          return;
        }
        await renderChatList();
      });
      item.append(open, rename, exp, del);
      chatList.append(item);
    }
  }

  newChatButton.addEventListener("click", () => {
    chat.newChat();
    if (currentView !== "chat") window.location.hash = "#chat";
    void renderChatList();
    closeSidebar();
  });

  const views: Record<ViewName, HTMLElement> = {
    chat: el<HTMLElement>("view-chat"),
    models: el<HTMLElement>("view-models"),
    monitor: el<HTMLElement>("view-monitor"),
    trace: el<HTMLElement>("view-trace"),
    about: el<HTMLElement>("view-about"),
  };
  const viewTitles: Record<ViewName, string> = {
    chat: "Chat",
    models: "Models",
    monitor: "Monitor",
    trace: "Token trace",
    about: "About",
  };
  // A reply's request is not looked up. The server's request log does not say which reply a
  // request belongs to, and the server numbers its requests from one when it starts, so the
  // request the server lists under a reply's id may be another request from a later run. No
  // sweep this page can make says which run answered it, so nothing is selected.
  const REPLY_NOTE =
    "The server's request log does not say which reply a request belongs to, and the server numbers its requests from one when it starts, so this page cannot tell the reply's request from another request that has since been given the same id. Nothing is selected: choose the request in Monitor or in the list, where the server's own row is shown.";
  function inspectFromReply(): void {
    inspector.open({ tab: "request", requestKey: null, note: REPLY_NOTE });
  }

  let boardGeneration = board.snapshot().generation;
  board.subscribe((snapshot) => {
    if (snapshot.generation !== boardGeneration) {
      // The server's ids started again: nothing chosen before that names a request any more.
      boardGeneration = snapshot.generation;
      selection.selectRequest(null);
      selection.selectCompare(null);
      return;
    }
    if (snapshot.error !== null) return;
    // A finished row the reader clicked in Monitor that the board did not hold is selected as
    // soon as a sweep carries the same recorded row: the same row, not something inferred from
    // its id and start time.
    const shown = inspector.shownFinishedRow();
    if (shown === null) return;
    const key = board.resolve(shown);
    if (key !== null) selection.selectRequest(key);
  });

  function inspectFromMonitor(target: MonitorInspectTarget): void {
    // A finished row is selected at once when the board holds the same recorded row. Any other
    // row is shown as Monitor received it, with nothing selected: an id and a start time do
    // not say that two rows are the same request, because the server hands ids out again when
    // it restarts and its clock can move back.
    // What the board holds is what it retains now: a row that has aged out since the page last
    // read the board is not resolved, and is shown as Monitor received it.
    board.expire(Date.now());
    const key = target.kind === "finished" ? board.resolve(target.row) : null;
    if (key !== null) {
      inspector.open({ tab: "request", requestKey: key });
      return;
    }
    inspector.open({ tab: "request", requestKey: null });
    inspector.showRecord(target);
  }
  const monitor = new MonitorView(el<HTMLElement>("view-monitor"), {
    selection,
    onInspectRequest: inspectFromMonitor,
    metrics: {
      read: () => metrics.readInput(),
      subscribe: (listener) => metrics.subscribe(listener),
      setTabOpen: (open) => {
        metricsTabOpen = open;
        applyMetrics();
      },
    },
  });
  const modelsView = new ModelsView(views.models, {
    onInspectEngine: (id) => {
      selection.selectEngine(id);
      inspector.open({ tab: "request" });
    },
  });

  function showView(name: ViewName, monitorTab?: MonitorTab): void {
    currentView = name;
    for (const [key, section] of Object.entries(views) as Array<[ViewName, HTMLElement]>) {
      section.hidden = key !== name;
    }
    for (const link of document.querySelectorAll<HTMLAnchorElement>(".nav a")) {
      if (link.dataset.view === name) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    viewTitle.textContent = viewTitles[name];
    if (name === "monitor") {
      if (monitorTab !== undefined) monitor.setTab(monitorTab);
      void monitor.refresh();
    } else {
      monitor.deactivate();
    }
    if (name === "models") void modelsView.refresh();
    else modelsView.closeDownloads();
    if (name === "about") {
      about.updateModels(latestSnapshot?.models ?? null);
      about.followKeyNote();
    }
    watchKeyNotices();
    if (name === "chat" && !document.activeElement?.closest(".chat-find")) {
      el<HTMLTextAreaElement>("composer-input").focus();
    }
  }

  function applyHashRoute(): void {
    const hash = window.location.hash.replace(/^#\/?"?/, "");
    // Preserve #internals bookmarks by routing directly to Monitor's MoE routing sub-tab.
    if (hash === "internals" || hash === "monitor/routing") {
      showView("monitor", "routing");
      return;
    }
    if (hash === "monitor/requests") {
      showView("monitor", "requests");
      return;
    }
    if (hash === "monitor/events") {
      showView("monitor", "events");
      return;
    }
    if (hash === "monitor/metrics") {
      showView("monitor", "metrics");
      return;
    }
    if (hash === "monitor") {
      showView("monitor", "overview");
      return;
    }
    if (hash === "models" || hash === "about") {
      showView(hash);
      return;
    }
    showView("chat");
  }

  window.addEventListener("hashchange", applyHashRoute);
  // The tab's storage can be changed outside the page's own controls — by the browser's tools,
  // an extension, or another document of this tab — so what is known of it is read again when
  // the page comes back to the front, when the browser tells of a change, and once a second
  // while a notice about the key is on screen and the tab is in front. Nothing is read while
  // the tab is hidden.
  window.addEventListener("focus", () => {
    if (!document.hidden) rereadKeyNotices();
  });
  document.addEventListener("visibilitychange", () => {
    // The reading stops while the tab is hidden, and is done at once when it comes back.
    watchKeyNotices();
    if (document.visibilityState === "visible") rereadKeyNotices();
  });
  window.addEventListener("storage", (e) => {
    // As the timer: a change the browser tells of while the tab is hidden is not read for
    // either, and the storage is read at once when the tab comes back.
    if (document.hidden) return;
    if (e.key === null || e.key === API_KEY_SLOT) rereadKeyNotices();
  });

  drawerButton.addEventListener("click", () => inspector.toggle());
  document.addEventListener("keydown", (e) => inspector.handleKeydown(e));

  function closeSidebar(): void {
    document.body.classList.remove("sidebar-open");
    sidebarBackdrop.hidden = true;
    sidebarToggle.setAttribute("aria-expanded", "false");
  }

  sidebarToggle.addEventListener("click", () => {
    const open = !document.body.classList.contains("sidebar-open");
    document.body.classList.toggle("sidebar-open", open);
    sidebarBackdrop.hidden = !open;
    sidebarToggle.setAttribute("aria-expanded", String(open));
  });
  sidebarBackdrop.addEventListener("click", closeSidebar);

  onSettingsChange((settings) => {
    applyTheme(settings.theme);
    syncThemeButtons(settings.theme);
    applyMetrics();
    metrics.setRange(settings.statusRange);
    metrics.setIntervalSec(settings.metricsIntervalSec);
    syncStatusBarToggle();
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    if (chat.chatTools && !chatList.querySelector(".chat-rename")) void renderChatList();
    void triggerRefresh(false);
  });

  metrics.start();
  syncStatusBarToggle();
  applyHashRoute();
  inspector.restoreDocked(loadSettings().inspectorOpen);
  syncBoardPolling();
  void renderChatList();
  void triggerRefresh(false);
  window.setInterval(() => {
    if (!document.hidden) void triggerRefresh(false);
  }, 5000);

  void sidebar;
}

main();
