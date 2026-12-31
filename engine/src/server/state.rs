//! Routing rules: the scheduler design ("Request flow") and the server design ("Session
//! handling"). A named session (`x-session`) is an attribution binding. The first request that
//! carries it binds it to the engine that serves it. Later requests with the same id return to
//! that engine. It carries no conversation state of its own. The chat history is the client's. The
//! registry is bounded and evicts the least recently used binding, after which the id binds again
//! on its next request.

use super::auth::{KeyTable, TenantId};
use super::error::ServerError;
use super::reqlog::{ActiveBoard, RecentRing, Sink, default_sink};
use super::sampler_trace::{SamplerTraceRing, TraceMeta};
use super::wire::{EngineErrorInfo, EngineInfo, Model, ModelList, state_name};
use crate::EngError;
use crate::family::sampler::{CaptureHandle, SamplingDefaults};
use crate::sched::worker::{EngineHandle, EngineState, RetryClass};
use crate::tokenizer::TokenizerBundle;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The most server events the monitor's ring holds.
const EVENT_CAP: usize = 512;

/// The spell-check requests served at once. The route's work runs on the blocking pool
/// beside inference, so the count is bounded and a request that finds no slot is refused.
const SPELL_CHECK_SLOTS: usize = 2;

/// One server event line for `GET /v1/logs`.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct EventLine {
    pub(crate) ts_ms: u64,
    pub(crate) line: String,
}

/// The quiet time after which a stream sends a keep-alive comment (the server design).
const KEEP_ALIVE: Duration = Duration::from_secs(15);

pub(crate) struct EngineEntry {
    /// The engine id of `x-engine`.
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) handle: EngineHandle,
    pub(crate) bundle: Arc<TokenizerBundle>,
    /// The most tokens of prompt plus completion that the engine accepts. The family of the engine
    /// reports it at the start. The chat handler reads no other source for it.
    pub(crate) context_limit: u32,
    /// True for a chat handler that sends the prompt boundary of each job to the engine
    /// (`prefix_reuse` in the configuration file).
    pub(crate) prefix_reuse: bool,
    /// Why prefix reuse is on or off for this engine: the family default's reason with neither key
    /// set, or the configuration key that decided it. `GET /v1/system` reports it.
    pub(crate) prefix_reuse_reason: String,
    /// The warm tokenizer keeps the active conversation's rendered head and IDs. A proven turn can
    /// serve an exact retry with matching inputs and tokenizer. With seeded retries and an extra
    /// byte budget, one displaced turn may also retain its IDs. A retry can then use them after
    /// another conversation has used this engine. An edited history goes through the normal append
    /// or full-encode checks. The tokenizer reports its retained allocations through
    /// `accounted_bytes()`. The cache is per engine, keyed by content and not per session: one
    /// active slot plus one displaced slot. The first eligible request initializes this cache.
    pub(crate) warm: std::sync::Arc<std::sync::Mutex<Option<crate::tokenizer::WarmTurnCache>>>,
    /// Bounded exact deterministic chat response cache for this engine entry. The replacement of
    /// the entry drops the cache, so engine restarts never reuse stale responses.
    pub(crate) chat_cache: std::sync::Arc<super::chat_cache::ChatResponseCache>,
    /// Per-engine runtime MoE cassette registry (single owner for this engine's overlays).
    pub(crate) cassettes:
        std::sync::Arc<std::sync::Mutex<crate::family::step::cassette::CassetteRegistry>>,
    /// The sampling defaults of this engine: the `temperature`, `top_p`, `top_k` and
    /// `repetition_penalty` that its `model_dir/generation_config.json` sets, with the contract
    /// default for an absent file or key. The chat handler applies them to every field that a
    /// request omits. The last two members of the file reach them only under the extensions
    /// policy (`defaults_file_extensions`).
    pub(crate) defaults: SamplingDefaults,
    /// Whether the extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS`) governed the read of this
    /// engine's defaults. Under that policy, `do_sample: false` makes the default greedy, and the
    /// file's `repetition_penalty` is the default of a request that omits it. Recorded at start
    /// from the loader's result, so the start line and `GET /v1/system` report the policy that
    /// applied without a second read.
    pub(crate) defaults_file_extensions: bool,
    /// The resolved per-key configuration rows retained at start for
    /// `GET /v1/system` (the `config effective` view over the settings the
    /// engine actually started with — never a second resolution). Empty
    /// for families whose per-key origins are not composed yet.
    pub(crate) effective: Vec<crate::capability::effective::EffectiveSetting>,
    /// The directory the weights loaded from. `GET /v1/engines` shows
    /// it so the GUI can match a served engine to a cache snapshot.
    pub(crate) model_dir: std::path::PathBuf,
    /// The family name the engine was started as.
    pub(crate) family: String,
    /// The spell-check dictionary this engine reports through, shared with every engine that names
    /// the same word list. `None` for an entry with no `spell_check` key or with a dictionary that
    /// could not be loaded. The tokenizer never reads it.
    pub(crate) spell_check: Option<Arc<crate::text::spellcheck::SpellChecker>>,
}

impl EngineEntry {
    /// True for a stop of this engine that returns no device or host memory. The family allocates
    /// its weights for the life of the process. Thus a server restart returns the memory.
    pub(crate) fn memory_held_until_restart(&self) -> bool {
        super::run::holds_memory_until_restart(&self.family)
    }
}

type PromptMemoryMap = Arc<Mutex<HashMap<(String, String), Vec<u32>>>>;

pub(crate) struct AppState {
    keys: KeyTable,
    /// The engines this process serves, as one immutable snapshot. A runtime add or removal swaps
    /// the whole list. Thus a reader either sees the old set or the new one, never a half swap.
    engines: RwLock<Arc<[Arc<EngineEntry>]>>,
    /// Engines added through the runtime API, by id. The API may remove only what it added. Boot
    /// engines live and die with the process, because their `Engine` owners sit on `run`'s stack.
    owned: Mutex<HashMap<String, crate::sched::worker::Engine>>,
    /// Runtime engines whose shutdown is still running, by id: a second
    /// stop of the same id answers "shutting down", not "unknown".
    stopping: Mutex<HashSet<String>>,
    /// Families whose weights live for the process (see
    /// `EngineEntry::memory_held_until_restart`), each mapped to the engine id
    /// that started it. A family stays here after its engine stops: its memory
    /// is still held, so a new start is refused up front.
    pinned: Mutex<HashMap<String, String>>,
    /// Derives one engine configuration from a model directory: `serve --model`'s own
    /// `build_config`. Tests substitute one.
    derive: DeriveFn,
    /// The hub bridge: search, cache listing, download jobs. Shared
    /// state is all locks and atomics, so handlers clone the Arc.
    hf: Arc<super::hf::HfHub>,
    started: u64,
    requests: AtomicU64,
    keep_alive: Duration,
    log: Box<dyn Fn(&str) + Send + Sync>,
    /// The monitor's event ring, fed by lifecycle calls and the hub's download events, read by
    /// `GET /v1/logs`. Bounded by EVENT_CAP. Lines are server-authored lifecycle text, never
    /// request text.
    events: Arc<Mutex<VecDeque<EventLine>>>,
    request_log: Sink,
    /// The monitor's recent-request ring, fed by the served routes' log
    /// lines and read by `GET /v1/recent-requests`.
    recent: RecentRing,
    /// The monitor's active-request board, fed by the same routes'
    /// lifecycle calls and read by the same route's `active` array.
    active: ActiveBoard,
    /// Whether the process permits sampler-trace capture: the config's
    /// `sample_trace` setting, checked before a request arms a sampler.
    sample_trace: bool,
    /// The supervised worker engines (see `supervisor.rs`): a
    /// runtime-added engine of a process-lifetime family serves from
    /// its own process, so stopping it frees the memory.
    workers: Arc<super::supervisor::WorkerSupervisor>,
    /// Whether runtime-added pinned-family engines start supervised
    /// workers instead of loading in-process: the config's
    /// `supervised_engines` setting, set once at boot.
    supervised_engines: std::sync::atomic::AtomicBool,
    /// The sampler-trace ring, fed by submit for a request that arms capture, and read by
    /// `GET /v1/sampler-trace`.
    traces: SamplerTraceRing,
    /// The previous prompt ids per `(tenant_scope, model)`, for the request log's LCP row.
    prompt_memory: PromptMemoryMap,
    /// The built frontend directory served at `/` for a configuration that sets one.
    web_dir: Option<std::path::PathBuf>,
    /// True for a listening socket that is bound to a loopback address.
    loopback_listener: bool,
    /// Whether a request must carry a credential. True for a start that requires one. `run.rs`
    /// sets it from `ENGINESRV_REQUIRE_API_KEY`.
    auth_required: bool,
    /// In-memory loopback web sessions (revoked automatically on restart).
    web_sessions: super::web_session::WebSessionStore,
    /// Named-session bindings: session id → engine id and last use
    /// (Unix milliseconds). Bounded by SESSION_CAP with LRU eviction.
    sessions: Mutex<HashMap<String, (String, u64)>>,
    /// The last GPU telemetry snapshot and the time it was taken. The monitor polls every 5 s. The
    /// subprocess probe is cached, so the poll cannot spawn it more than once per TELEMETRY_TTL.
    telemetry: Mutex<Option<(std::time::Instant, serde_json::Value)>>,
    /// Lock-free completed-request token & phase-time counters for serving energy efficiency.
    serving_counters: Arc<crate::capability::nvml::ServingTokenCounters>,
    /// Opt-in 1 Hz read-only NVML sampler (`FIFI_NVML_TELEMETRY=1`), set once at startup.
    nvml: std::sync::OnceLock<Arc<crate::capability::nvml::NvmlSampler>>,
    /// Opt-in single-GPU dynamic model residency manager (`residency` config block).
    residency: Option<Arc<super::residency::ResidencyManager>>,
    /// Opt-in runtime MoE cassette control API (`FIFI_CASSETTES=1`, default off).
    cassettes_enabled: bool,
    /// Allowlisted root directory for loading cassette bundles (`FIFI_CASSETTE_DIR`).
    cassette_dir: Option<std::path::PathBuf>,
    /// The spell-check requests served at once. See `SPELL_CHECK_SLOTS`.
    spell_check_slots: Arc<tokio::sync::Semaphore>,
}

/// How long a GPU telemetry snapshot stays fresh.
pub(crate) const TELEMETRY_TTL: std::time::Duration = std::time::Duration::from_secs(2);

/// The most named sessions the registry holds at once.
const SESSION_CAP: usize = 256;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

pub(crate) fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Append one event to a ring, evicting the oldest line at the cap.
fn push_event(ring: &mut VecDeque<EventLine>, line: &str) {
    if ring.len() >= EVENT_CAP {
        ring.pop_front();
    }
    ring.push_back(EventLine {
        ts_ms: now_ms(),
        line: line
            .chars()
            .filter(|ch| !ch.is_control())
            .take(256)
            .collect(),
    });
}

/// Why `remove_engine` refused: the id names an engine the boot configuration
/// owns (removable only by restart), or no engine at all.
#[derive(Debug, PartialEq)]
pub(crate) enum RemoveRefused {
    BootEngine,
    Unknown,
    /// Another stop of the same id is still shutting the worker down.
    ShuttingDown,
}

/// The signature of `model_serve::build_config`.
pub(crate) type DeriveFn =
    fn(&super::model_serve::ModelServeArgs) -> Result<super::config::Config, super::StartupError>;

/// Why `try_add_engine` refused.
#[derive(Debug, PartialEq)]
pub(crate) enum AddRefused {
    IdTaken,
    TooMany,
}

/// The most engines the runtime API owns at once (running or stopping).
pub(crate) const MAX_RUNTIME_ENGINES: usize = 8;

impl AppState {
    /// The key is empty only for a start that requires no credential.
    pub(crate) fn new(api_key: &str, engines: Vec<EngineEntry>) -> Self {
        let pinned = engines
            .iter()
            .filter(|entry| entry.memory_held_until_restart())
            .map(|entry| (entry.family.clone(), entry.id.clone()))
            .collect();
        Self {
            keys: KeyTable::single(api_key.as_bytes()),
            engines: RwLock::new(engines.into_iter().map(Arc::new).collect()),
            owned: Mutex::new(HashMap::new()),
            derive: super::model_serve::build_config,
            stopping: Mutex::new(HashSet::new()),
            pinned: Mutex::new(pinned),
            hf: Arc::new(super::hf::HfHub::from_env()),
            started: unix_seconds(),
            requests: AtomicU64::new(0),
            keep_alive: KEEP_ALIVE,
            log: Box::new(|line| eprintln!("error: {line}")),
            events: Arc::new(Mutex::new(VecDeque::new())),
            request_log: default_sink(),
            recent: RecentRing::new(),
            active: ActiveBoard::new(),
            sample_trace: false,
            traces: SamplerTraceRing::default(),
            prompt_memory: Arc::new(Mutex::new(HashMap::new())),
            web_dir: None,
            loopback_listener: false,
            auth_required: true,
            web_sessions: super::web_session::WebSessionStore::new(),
            sessions: Mutex::new(HashMap::new()),
            workers: Arc::new(super::supervisor::WorkerSupervisor::new()),
            supervised_engines: std::sync::atomic::AtomicBool::new(false),
            telemetry: Mutex::new(None),
            serving_counters: Arc::new(crate::capability::nvml::ServingTokenCounters::new()),
            nvml: std::sync::OnceLock::new(),
            residency: None,
            cassettes_enabled: super::cassettes::cassettes_enabled_from_env(),
            cassette_dir: super::cassettes::cassette_dir_from_env(),
            spell_check_slots: Arc::new(tokio::sync::Semaphore::new(SPELL_CHECK_SLOTS)),
        }
    }

    pub(crate) fn with_residency(
        mut self,
        residency: Arc<super::residency::ResidencyManager>,
    ) -> Self {
        self.residency = Some(residency);
        self
    }

    pub(crate) fn residency(&self) -> Option<&Arc<super::residency::ResidencyManager>> {
        self.residency.as_ref()
    }

    pub(crate) fn cassettes_enabled(&self) -> bool {
        self.cassettes_enabled
    }

    pub(crate) fn cassette_dir(&self) -> Option<&std::path::Path> {
        self.cassette_dir.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn with_cassettes_enabled(mut self, on: bool) -> Self {
        self.cassettes_enabled = on;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_cassette_dir(mut self, dir: Option<std::path::PathBuf>) -> Self {
        self.cassette_dir = dir;
        self
    }

    /// A permit for one spell-check request, or `None` with every slot taken. The permit is held
    /// for the whole scan and released at the end of the request.
    pub(crate) fn spell_check_slot(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.spell_check_slots).try_acquire_owned().ok()
    }

    /// Builder: adds per-tenant API keys while keeping the primary API key.
    pub(crate) fn with_tenant_keys(mut self, extra: Vec<(String, String)>) -> Self {
        self.keys = self.keys.with_tenants(extra);
        self
    }

    /// Builder: maps configured tenants to explicit trusted shared cache namespaces.
    pub(crate) fn with_tenant_namespaces<I, K, V>(mut self, mapping: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.keys = self.keys.with_trusted_namespaces(mapping);
        self
    }

    /// Resolves `tenant` into its canonical cache namespace label.
    pub(crate) fn resolve_tenant_scope(&self, tenant: &TenantId) -> Arc<str> {
        Arc::from(self.keys.resolve_namespace(tenant))
    }

    /// Builder: run.rs applies the config's `sample_trace` setting.
    pub(crate) fn with_sample_trace(mut self, on: bool) -> Self {
        self.sample_trace = on;
        self
    }

    pub(crate) fn sample_trace_enabled(&self) -> bool {
        self.sample_trace
    }

    /// Registers one reply's capture buffer at submit, bound to the creating tenant:
    /// in-progress captures count against the ring's budgets from the first token on.
    pub(crate) fn register_trace(
        &self,
        id: &str,
        tenant: &TenantId,
        meta: TraceMeta,
        buffer: CaptureHandle,
    ) {
        self.traces.register(id, tenant, meta, buffer);
    }

    /// One reply's trace metadata and buffer, for a trace that is still retained and owned
    /// by `tenant`.
    pub(crate) fn sampler_trace(
        &self,
        id: &str,
        tenant: &TenantId,
    ) -> Option<(TraceMeta, CaptureHandle)> {
        self.traces.get(id, tenant)
    }

    pub(crate) fn with_web_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.web_dir = Some(dir);
        self
    }

    pub(crate) fn with_loopback_listener(mut self, loopback: bool) -> Self {
        self.loopback_listener = loopback;
        self
    }

    /// Builder: run.rs applies the `ENGINESRV_REQUIRE_API_KEY` switch.
    pub(crate) fn with_auth_required(mut self, required: bool) -> Self {
        self.auth_required = required;
        self
    }

    pub(crate) fn auth_required(&self) -> bool {
        self.auth_required
    }

    pub(crate) fn web_dir(&self) -> Option<&std::path::Path> {
        self.web_dir.as_deref()
    }

    /// Loopback web sessions are active only for a `web_dir` that is served on a loopback socket.
    pub(crate) fn web_sessions_enabled(&self) -> bool {
        self.web_dir.is_some() && self.loopback_listener
    }

    pub(crate) fn web_sessions(&self) -> &super::web_session::WebSessionStore {
        &self.web_sessions
    }

    pub(crate) fn note_prompt_for_tenant(
        &self,
        tenant: &TenantId,
        model: &str,
        ids: &[u32],
    ) -> u32 {
        let scope = self.keys.resolve_namespace(tenant);
        let key = (scope, model.to_string());
        let mut memory = self.prompt_memory.lock().unwrap_or_else(|e| e.into_inner());
        let lcp = memory
            .get(&key)
            .map(|prev| prev.iter().zip(ids).take_while(|(a, b)| a == b).count())
            .unwrap_or(0) as u32;
        memory.insert(key, ids.to_vec());
        lcp
    }

    pub(crate) fn request_log(&self) -> Sink {
        Arc::clone(&self.request_log)
    }

    #[cfg(test)]
    pub(crate) fn with_request_log(mut self, sink: impl std::io::Write + Send + 'static) -> Self {
        self.request_log = Arc::new(Mutex::new(sink));
        self
    }

    /// The monitor's recent-request ring: one per state, so every test
    /// server owns its own rows.
    pub(crate) fn recent_ring(&self) -> RecentRing {
        self.recent.clone()
    }

    /// The monitor's active-request board: one per state, like the ring.
    pub(crate) fn active_board(&self) -> ActiveBoard {
        self.active.clone()
    }

    /// Lock-free serving token & phase-time counters shared across all served routes.
    pub(crate) fn serving_counters(&self) -> Arc<crate::capability::nvml::ServingTokenCounters> {
        Arc::clone(&self.serving_counters)
    }

    /// Attaches the opt-in 1 Hz NVML telemetry sampler once at startup.
    pub(crate) fn attach_nvml_telemetry(&self, sampler: Arc<crate::capability::nvml::NvmlSampler>) {
        let _ = self.nvml.set(sampler);
    }

    /// Returns the active opt-in NVML sampler, or `None` with `FIFI_NVML_TELEMETRY` off.
    pub(crate) fn nvml_telemetry(&self) -> Option<&Arc<crate::capability::nvml::NvmlSampler>> {
        self.nvml.get()
    }

    #[cfg(test)]
    pub(crate) fn with_log(mut self, sink: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.log = Box::new(sink);
        self
    }

    /// Tests use this to avoid a wait of 15 seconds.
    #[cfg(test)]
    pub(crate) fn with_keep_alive(mut self, interval: Duration) -> Self {
        self.keep_alive = interval;
        self
    }

    pub(crate) fn record_event(&self, line: &str) {
        let mut ring = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        push_event(&mut ring, line);
    }

    /// The ring, oldest first, for `GET /v1/logs`.
    pub(crate) fn events_snapshot(&self) -> Vec<EventLine> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Route the hub's download lifecycle into the event ring. Runs
    /// after every builder, so the closure shares the final ring.
    pub(crate) fn wire_hub_events(&self) {
        let ring = Arc::clone(&self.events);
        self.hf.set_event_logger(move |line| {
            let mut ring = ring.lock().unwrap_or_else(PoisonError::into_inner);
            push_event(&mut ring, line);
        });
    }

    pub(crate) fn keep_alive(&self) -> Duration {
        self.keep_alive
    }

    pub(crate) fn keys(&self) -> &KeyTable {
        &self.keys
    }

    pub(crate) fn next_completion_id(&self) -> String {
        let number = self.requests.fetch_add(1, Ordering::Relaxed) + 1;
        format!("chatcmpl-{number:016x}")
    }

    pub(crate) fn resolve(
        &self,
        session: Option<&str>,
        engine: Option<&str>,
        model: Option<&str>,
    ) -> Result<Arc<EngineEntry>, ServerError> {
        if let Some(id) = session {
            return self.resolve_session(id, engine, model);
        }
        self.resolve_unbound(engine, model)
    }

    fn resolve_unbound(
        &self,
        engine: Option<&str>,
        model: Option<&str>,
    ) -> Result<Arc<EngineEntry>, ServerError> {
        let engines = self.engines();
        if let Some(id) = engine {
            return engines
                .iter()
                .find(|entry| entry.id == id)
                .cloned()
                .ok_or_else(|| ServerError::NotFound(format!("engine {id} does not exist")));
        }
        if let Some(name) = model {
            return engines
                .iter()
                .find(|entry| entry.model == name)
                .cloned()
                .ok_or_else(|| ServerError::NotFound(format!("model {name} does not exist")));
        }
        Err(ServerError::Eng(EngError::BadRequest(
            "one of model, x-engine, or x-session is required".to_string(),
        )))
    }

    /// A known session returns to its bound engine. An explicit engine or model that disagrees with
    /// the binding is a 404, because the session does not exist there. An unknown session binds to
    /// the engine the request's own routing picks. A session with no routing field at all stays a
    /// 404, as before sessions existed.
    fn resolve_session(
        &self,
        id: &str,
        engine: Option<&str>,
        model: Option<&str>,
    ) -> Result<Arc<EngineEntry>, ServerError> {
        let bound = {
            let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
            sessions.get_mut(id).map(|(engine_id, used)| {
                *used = now_ms();
                engine_id.clone()
            })
        };
        if let Some(engine_id) = bound {
            let entry = self
                .engines()
                .iter()
                .find(|entry| entry.id == engine_id)
                .cloned()
                .ok_or_else(|| ServerError::NotFound(format!("session {id} does not exist")))?;
            if let Some(wanted) = engine
                && wanted != entry.id
            {
                return Err(ServerError::NotFound(format!(
                    "session {id} does not exist on engine {wanted}"
                )));
            }
            if let Some(name) = model
                && name != entry.model
            {
                return Err(ServerError::NotFound(format!(
                    "session {id} does not exist for model {name}"
                )));
            }
            return Ok(entry);
        }
        if engine.is_none() && model.is_none() {
            return Err(ServerError::NotFound(format!(
                "session {id} does not exist"
            )));
        }
        let entry = self.resolve_unbound(engine, model)?;
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        if sessions.len() >= SESSION_CAP
            && !sessions.contains_key(id)
            && let Some(oldest) = sessions
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone())
        {
            sessions.remove(&oldest);
        }
        sessions.insert(id.to_string(), (entry.id.clone(), now_ms()));
        // The entry is its own Arc snapshot; the registry holds only its id.
        Ok(entry)
    }

    /// A cached telemetry snapshot that is still fresh enough.
    pub(crate) fn telemetry_cached(&self) -> Option<serde_json::Value> {
        let guard = self
            .telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match guard.as_ref() {
            Some((taken, value)) if taken.elapsed() < TELEMETRY_TTL => Some(value.clone()),
            _ => None,
        }
    }

    pub(crate) fn telemetry_store(&self, value: serde_json::Value) {
        *self
            .telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((std::time::Instant::now(), value));
    }

    /// The bound engine id of a session (test introspection).
    #[cfg(test)]
    pub(crate) fn session_engine(&self, id: &str) -> Option<String> {
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(id)
            .map(|(engine_id, _)| engine_id.clone())
    }

    pub(crate) fn is_ready(&self) -> bool {
        if self.residency.as_ref().is_some_and(|r| r.has_engines()) {
            return true;
        }
        self.engines()
            .iter()
            .any(|entry| matches!(entry.handle.state(), EngineState::Ready | EngineState::Busy))
    }

    /// `/health`'s inference readiness. An alive process can hold a model that is not
    /// serviceable after a failed load. Ids and counts only: the route is public.
    pub(crate) fn inference_readiness(&self) -> serde_json::Value {
        if let Some(residency) = self.residency() {
            return residency.readiness();
        }
        let mut ready = 0;
        let mut not_serviceable = Vec::new();
        let mut other = 0;
        for entry in self.engines().iter() {
            match entry.handle.state() {
                EngineState::Ready | EngineState::Busy => ready += 1,
                EngineState::Error | EngineState::NativeFailed => {
                    not_serviceable.push(entry.id.clone())
                }
                EngineState::Loading | EngineState::Stopped => other += 1,
            }
        }
        super::residency::readiness_json(ready, not_serviceable, other)
    }

    /// The message of the `not_ready` answer: the state of every engine. It never shows the text
    /// of a failure, because the route is public. `log_new_failures` supplies that text for the log.
    pub(crate) fn not_ready_message(&self) -> String {
        let engines = self.engines();
        if engines.is_empty() {
            return "no engine is configured".to_string();
        }
        let parts: Vec<String> = engines
            .iter()
            .map(|entry| format!("{} is {}", entry.id, state_name(entry.handle.state())))
            .collect();
        format!("no engine is ready: {}", parts.join("; "))
    }

    fn log_failure(&self, entry: &EngineEntry) {
        // Keep the claim and append together so a concurrent stop cannot overtake them.
        let mut ring = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(failure) = entry.handle.unreported_failure() {
            let id = &entry.id;
            push_event(&mut ring, &format!("engine {id} failed ({})", failure.code));
            drop(ring);
            // Raw diagnostics can contain local paths or remote error text.
            (self.log)(&format!("engine {id} failed: {}", failure.message));
        }
    }

    pub(crate) fn log_new_failures(&self) {
        for entry in self.engines().iter() {
            self.log_failure(entry);
        }
    }

    /// Every engine entry once, in configuration order. For status
    /// surfaces that need fields the models list does not carry,
    /// such as the context limit.
    pub(crate) fn entries(&self) -> Vec<Arc<EngineEntry>> {
        self.engines().iter().cloned().collect()
    }

    /// The engine list as one immutable snapshot.
    pub(crate) fn engines(&self) -> Arc<[Arc<EngineEntry>]> {
        Arc::clone(&self.engines.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Builder: replaces the hub bridge (tests point it at a mock hub).
    #[cfg(test)]
    pub(crate) fn with_hf(mut self, hf: super::hf::HfHub) -> Self {
        self.hf = Arc::new(hf);
        self
    }

    /// Builder: replaces the derivation (tests start a fake engine).
    #[cfg(test)]
    pub(crate) fn with_derive(mut self, derive: DeriveFn) -> Self {
        self.derive = derive;
        self
    }

    pub(crate) fn derive(&self) -> DeriveFn {
        self.derive
    }

    /// The engine that holds `family`'s process-lifetime memory, for a family ever started in this
    /// process, and whether it still runs.
    pub(crate) fn pinned_holder(&self, family: &str) -> Option<(String, bool)> {
        let id = self
            .pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(family)
            .cloned()?;
        let running = self.engine_exists(&id);
        Some((id, running))
    }

    /// How many engines the runtime API owns (running or stopping).
    pub(crate) fn runtime_engine_count(&self) -> usize {
        let owned = self
            .owned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        let stopping = self
            .stopping
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        owned + stopping + self.workers.count()
    }

    /// The supervised worker engines.
    pub(crate) fn workers(&self) -> &super::supervisor::WorkerSupervisor {
        &self.workers
    }

    /// A test drives the real spawn with a stand-in for `fifisrv`.
    #[cfg(test)]
    pub(crate) fn with_worker_binary(mut self, binary: std::path::PathBuf) -> Self {
        self.workers = Arc::new(super::supervisor::WorkerSupervisor::with_worker_binary(
            binary,
        ));
        self
    }

    /// Whether runtime-added pinned-family engines start supervised
    /// workers: the config's `supervised_engines` setting.
    pub(crate) fn supervised_engines(&self) -> bool {
        self.supervised_engines
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn set_supervised_engines(&self, on: bool) {
        self.supervised_engines
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// The engine id of a session that has a binding: the proxy path's read side
    /// of `resolve_session`.
    pub(crate) fn session_binding(&self, id: &str) -> Option<String> {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        sessions.get_mut(id).map(|(engine_id, used)| {
            *used = now_ms();
            engine_id.clone()
        })
    }

    /// Binds a session to an engine id the local resolve path does
    /// not know: a supervised worker. Mirrors `resolve_session`'s
    /// capacity eviction.
    pub(crate) fn bind_session(&self, id: &str, engine_id: &str) {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        if sessions.len() >= SESSION_CAP
            && !sessions.contains_key(id)
            && let Some(oldest) = sessions
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone())
        {
            sessions.remove(&oldest);
        }
        sessions.insert(id.to_string(), (engine_id.to_string(), now_ms()));
    }

    /// Drops every session binding an engine id holds: the worker
    /// stop path, mirroring `remove_engine`'s retain.
    pub(crate) fn drop_sessions_for(&self, engine_id: &str) {
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (bound, _)| bound != engine_id);
    }

    /// Test hook: marks an id as shutting down, the window a second
    /// stop of the same engine must answer for.
    #[cfg(test)]
    pub(crate) fn mark_stopping_for_test(&self, id: &str) {
        self.stopping
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id.to_string());
    }

    /// The hub bridge.
    pub(crate) fn hf(&self) -> &Arc<super::hf::HfHub> {
        &self.hf
    }

    /// True for an `id` that names a served engine, a supervised worker, or a
    /// residency-managed engine.
    pub(crate) fn engine_exists(&self, id: &str) -> bool {
        self.engines().iter().any(|entry| entry.id == id)
            || self.workers.contains(id)
            || self.residency.as_ref().is_some_and(|r| r.contains(id))
    }

    /// True for an engine id that the runtime API — not the boot configuration — owns, and can
    /// therefore remove.
    pub(crate) fn owns_engine(&self, id: &str) -> bool {
        self.owned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(id)
    }

    /// Registers one runtime-started engine, refusing an id the list already carries. The
    /// collision check runs under the list's write lock. Thus two concurrent adds cannot both pass
    /// it and strand an `Engine` (which only `shutdown` joins). The list is updated before
    /// `owned`, the order `remove_engine` reads in reverse, so the two cannot interleave into a
    /// listed but unremovable engine. On refusal the caller owns the `Engine` and must shut it
    /// down itself.
    #[cfg(test)]
    pub(crate) fn add_engine(
        &self,
        entry: EngineEntry,
        engine: crate::sched::worker::Engine,
    ) -> Option<Arc<EngineEntry>> {
        self.try_add_engine(entry, engine).ok()
    }

    /// `add_engine` with the reason of a refusal: the id is taken, or
    /// the runtime API already owns `MAX_RUNTIME_ENGINES` engines.
    pub(crate) fn try_add_engine(
        &self,
        entry: EngineEntry,
        engine: crate::sched::worker::Engine,
    ) -> Result<Arc<EngineEntry>, AddRefused> {
        let shared = Arc::new(entry);
        let mut engines = self.engines.write().unwrap_or_else(PoisonError::into_inner);
        let refusal = if engines.iter().any(|existing| existing.id == shared.id) {
            Some(AddRefused::IdTaken)
        } else if self.runtime_engine_count() >= MAX_RUNTIME_ENGINES {
            Some(AddRefused::TooMany)
        } else {
            None
        };
        if let Some(refusal) = refusal {
            // Refused: shut the engine down here — dropping it
            // without a join would strand the worker thread.
            drop(engines);
            engine.shutdown();
            return Err(refusal);
        }
        let mut list: Vec<Arc<EngineEntry>> = engines.iter().cloned().collect();
        list.push(Arc::clone(&shared));
        // Record registration before another request can observe this engine failing.
        self.record_event(&format!("engine {} registered", shared.id));
        *engines = list.into();
        drop(engines);
        self.owned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(shared.id.clone(), engine);
        if shared.memory_held_until_restart() {
            self.pinned
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(shared.family.clone(), shared.id.clone());
        }
        Ok(shared)
    }

    /// Removes one runtime-added engine. First the id leaves the list (new requests 404 instead of
    /// submitting to a stopping engine). Then its session bindings drop so they rebind. Then the
    /// worker thread stops and joins. `Engine::shutdown` cancels the running and every queued job.
    pub(crate) fn remove_engine(
        &self,
        id: &str,
    ) -> Result<(Arc<EngineEntry>, crate::sched::worker::ShutdownReport), RemoveRefused> {
        let engine = {
            let mut owned = self.owned.lock().unwrap_or_else(PoisonError::into_inner);
            let mut stopping = self.stopping.lock().unwrap_or_else(PoisonError::into_inner);
            if stopping.contains(id) {
                return Err(RemoveRefused::ShuttingDown);
            }
            let engine = owned.remove(id);
            if engine.is_some() {
                stopping.insert(id.to_string());
            }
            engine
        };
        let Some(engine) = engine else {
            return Err(if self.engine_exists(id) {
                RemoveRefused::BootEngine
            } else {
                RemoveRefused::Unknown
            });
        };
        let removed = {
            let engines = self.engines();
            engines.iter().find(|entry| entry.id == id).cloned()
        };
        {
            let mut engines = self.engines.write().unwrap_or_else(PoisonError::into_inner);
            let list: Vec<Arc<EngineEntry>> = engines
                .iter()
                .filter(|entry| entry.id != id)
                .cloned()
                .collect();
            *engines = list.into();
        }
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (engine_id, _)| engine_id != id);
        let report = engine.shutdown();
        if let Some(entry) = &removed {
            self.log_failure(entry);
        }
        self.record_event(&format!("engine {id} stopped"));
        self.stopping
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(id);
        match removed {
            Some(entry) => Ok((entry, report)),
            // The engine was owned but never listed; the honest answer
            // is the same 404 an unknown id gets.
            None => Err(RemoveRefused::Unknown),
        }
    }

    pub(crate) fn models(&self) -> ModelList {
        let mut models: Vec<Model> = Vec::new();
        for entry in self.engines().iter() {
            let info = EngineInfo {
                id: entry.id.clone(),
                model: entry.model.clone(),
                state: state_name(entry.handle.state()),
                load_stage: entry.handle.load_stage(),
                error: engine_error_info(entry),
            };
            match models.iter_mut().find(|model| model.id == entry.model) {
                Some(model) => model.engines.push(info),
                None => models.push(Model::new(entry.model.clone(), self.started, vec![info])),
            }
        }
        // The supervised workers ride the same list once their engine
        // can name its model: before readiness the engine list shows
        // them, and a name that arrives late groups exactly when
        // requests can use it. The failure detail stays on the engine
        // list, which the worker's own loader state feeds.
        for worker in self.workers.snapshot() {
            let Some(model) = worker.model else {
                continue;
            };
            let info = EngineInfo {
                id: worker.id.clone(),
                model: model.clone(),
                // The four states the supervisor records, as the wire
                // type's static names; the stage detail a loading
                // worker carries stays on the engine list.
                state: match worker.status.state.as_str() {
                    "ready" => "ready",
                    "failed" => "failed",
                    "stopped" => "stopped",
                    _ => "starting",
                },
                load_stage: None,
                error: None,
            };
            match models.iter_mut().find(|candidate| candidate.id == model) {
                Some(candidate) => candidate.engines.push(info),
                None => models.push(Model::new(model, self.started, vec![info])),
            }
        }
        if let Some(residency) = &self.residency {
            let (managed, _) = residency.snapshot();
            for row in managed {
                let info = EngineInfo {
                    id: row.id.clone(),
                    model: row.model.clone(),
                    state: row.state,
                    load_stage: None,
                    error: None,
                };
                match models
                    .iter_mut()
                    .find(|candidate| candidate.id == row.model)
                {
                    Some(candidate) => candidate.engines.push(info),
                    None => models.push(Model::new(row.model, self.started, vec![info])),
                }
            }
        }
        ModelList::new(models)
    }
}

/// The recorded failure of one engine in the wire form that both the models list and the runtime
/// engine list carry. The wire form holds the stage that refused the engine (for example
/// `admission`) and the loader's own message.
pub(crate) fn engine_error_info(entry: &EngineEntry) -> Option<EngineErrorInfo> {
    entry.handle.failure_info().map(|failure| EngineErrorInfo {
        code: failure.code,
        stage: failure.stage,
        message: failure.message,
        retry: match failure.retry {
            RetryClass::AfterCorrection => "after_correction",
            RetryClass::Unknown => "unknown",
        },
        suggestion: suggestion_for(failure.code),
    })
}

/// The corrective action the recorded code justifies, and no more:
/// codes without an evidence-backed user action get none.
fn suggestion_for(code: &str) -> Option<&'static str> {
    match code {
        "memory_plan" => Some(
            "free memory or lower the context, then restart; `fifisrv check <model_dir>` estimates the largest fitting context",
        ),
        "checkpoint_failure" => Some(
            "verify the model and tokenizer files; `fifisrv check <model_dir>` runs the same file and pin checks",
        ),
        "bad_request" | "context_limit" => {
            Some("correct the engine entry in the configuration file, then restart")
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{AppState, unix_seconds};
    use crate::EngError;
    use crate::sched::worker::EngineState;
    use crate::server::error::ServerError;
    use crate::server::testkit;

    fn two_engines() -> (AppState, Vec<crate::sched::worker::Engine>) {
        let first = testkit::engine(Vec::new());
        let second = testkit::engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &first, 4_096),
            testkit::entry("e2", "model-b", &second, 4_096),
        ];
        (
            AppState::new(testkit::API_KEY, entries),
            vec![first, second],
        )
    }

    #[test]
    fn event_ring_evicts_the_oldest_and_bounds_each_line() {
        let state = AppState::new(testkit::API_KEY, Vec::new());
        for i in 0..=super::EVENT_CAP {
            state.record_event(&format!("event {i}\n{}", "é".repeat(300)));
        }
        let events = state.events_snapshot();
        assert_eq!(events.len(), super::EVENT_CAP);
        assert!(events[0].line.starts_with("event 1é"));
        assert_eq!(events[0].line.chars().count(), 256);
    }

    #[test]
    fn wire_hub_events_routes_download_lines_into_the_ring() {
        let state = AppState::new(testkit::API_KEY, Vec::new());
        state.wire_hub_events();
        state.hf().emit("download org/repo finished: 1.0 MiB");
        let events = state.events_snapshot();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].line, "download org/repo finished: 1.0 MiB");
    }

    #[test]
    fn x_engine_takes_precedence_over_model() {
        let (state, _engines) = two_engines();
        let picked = state
            .resolve(None, Some("e2"), Some("model-a"))
            .expect("resolve");
        assert_eq!(picked.id, "e2");
    }

    #[test]
    fn a_model_name_picks_the_first_engine_that_holds_it() {
        let engines = [
            testkit::engine(Vec::new()),
            testkit::engine(Vec::new()),
            testkit::engine(Vec::new()),
        ];
        let entries = vec![
            testkit::entry("e1", "model-a", &engines[0], 4_096),
            testkit::entry("e2", "model-b", &engines[1], 4_096),
            testkit::entry("e3", "model-b", &engines[2], 4_096),
        ];
        let state = AppState::new(testkit::API_KEY, entries);
        let picked = state.resolve(None, None, Some("model-b")).expect("resolve");
        assert_eq!(picked.id, "e2");
    }

    #[test]
    fn unknown_engine_or_model_returns_404() {
        let (state, _engines) = two_engines();
        let engine = state.resolve(None, Some("e9"), None).err().expect("engine");
        assert_eq!(engine.status().as_u16(), 404);
        let model = state
            .resolve(None, None, Some("nope"))
            .err()
            .expect("model");
        assert_eq!(model.status().as_u16(), 404);
        let both = state
            .resolve(None, Some("e9"), Some("model-a"))
            .err()
            .expect("both");
        assert_eq!(
            both.status().as_u16(),
            404,
            "a bad x-engine does not fall back to model"
        );
    }

    #[test]
    fn x_session_missing_returns_404() {
        // A session id with no routing field has nothing to bind to.
        let (state, _engines) = two_engines();
        let error = state
            .resolve(Some("s1"), None, None)
            .err()
            .expect("session");
        assert_eq!(error.status().as_u16(), 404);
        assert_eq!(error.code(), "not_found");
    }

    #[test]
    fn runtime_added_engines_round_trip() {
        let (state, _boot) = two_engines();
        let added = testkit::engine(Vec::new());
        testkit::wait_for_state(&added.handle(), EngineState::Ready);
        let shared = state
            .add_engine(testkit::entry("late", "model-c", &added, 8_192), added)
            .expect("add must register");
        assert_eq!(shared.id, "late");
        assert!(state.engine_exists("late"));
        assert!(state.owns_engine("late"));
        assert!(!state.owns_engine("e1"), "boot engines stay unowned");

        let (removed, report) = state.remove_engine("late").expect("remove");
        assert_eq!(removed.id, "late");
        assert!(report.failure.is_none(), "clean shutdown");
        assert!(!state.engine_exists("late"));
        assert!(!state.owns_engine("late"));
    }

    #[test]
    fn only_runtime_added_engines_are_removable() {
        let (state, _boot) = two_engines();
        assert!(matches!(
            state.remove_engine("e1"),
            Err(super::RemoveRefused::BootEngine)
        ));
        assert!(matches!(
            state.remove_engine("nope"),
            Err(super::RemoveRefused::Unknown)
        ));
        assert!(
            state.engine_exists("e1"),
            "the refused removal left the engine listed"
        );
    }

    #[test]
    fn a_session_binds_on_first_use_and_sticks_to_its_engine() {
        let (state, _engines) = two_engines();
        let first = state
            .resolve(Some("s1"), None, Some("model-b"))
            .expect("bind");
        assert_eq!(first.id, "e2");
        assert_eq!(state.session_engine("s1").as_deref(), Some("e2"));
        // Later requests return to the bound engine even when they
        // name the other engine's model only by session.
        let again = state.resolve(Some("s1"), None, None).expect("sticky");
        assert_eq!(again.id, "e2");
        // An explicit conflicting engine or model does not move it.
        assert_eq!(
            state
                .resolve(Some("s1"), Some("e1"), None)
                .err()
                .expect("conflict")
                .status()
                .as_u16(),
            404
        );
        assert_eq!(
            state
                .resolve(Some("s1"), None, Some("model-a"))
                .err()
                .expect("conflict")
                .status()
                .as_u16(),
            404
        );
    }

    #[test]
    fn a_request_without_any_routing_field_is_a_bad_request() {
        let (state, _engines) = two_engines();
        let error = state.resolve(None, None, None).err().expect("no route");
        assert!(matches!(error, ServerError::Eng(EngError::BadRequest(_))));
    }

    #[test]
    fn completion_ids_are_unique_and_fixed_width() {
        let (state, _engines) = two_engines();
        let first = state.next_completion_id();
        let second = state.next_completion_id();
        assert_eq!(first, "chatcmpl-0000000000000001");
        assert_eq!(second, "chatcmpl-0000000000000002");
    }

    #[test]
    fn the_state_is_ready_only_while_an_engine_can_take_a_job() {
        let (state, _engines) = two_engines();
        for entry in state.engines().iter() {
            testkit::wait_for_state(&entry.handle, EngineState::Ready);
        }
        assert!(state.is_ready());
        let broken = testkit::failing_engine();
        let entries = vec![testkit::entry("e1", "model-a", &broken, 4_096)];
        let down = AppState::new(testkit::API_KEY, entries);
        testkit::wait_for_state(&down.engines()[0].handle, EngineState::Error);
        assert!(!down.is_ready());
        let empty = AppState::new(testkit::API_KEY, Vec::new());
        assert!(!empty.is_ready());
    }

    #[test]
    fn the_not_ready_message_names_each_engine_and_its_state_and_hides_the_failure() {
        let broken = testkit::failing_engine();
        let (waiting, gate) = testkit::gated_engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &waiting, 4_096),
        ];
        let state = AppState::new(testkit::API_KEY, entries);
        testkit::wait_for_state(&state.engines()[0].handle, EngineState::Error);
        let message = state.not_ready_message();
        assert!(message.starts_with("no engine is ready: "), "{message}");
        assert!(message.contains("e1 is error"), "{message}");
        assert!(!message.contains("fixture load failure"), "{message}");
        assert!(message.contains("e2 is loading"), "{message}");
        drop(gate);
    }

    #[test]
    fn a_failure_text_goes_to_the_log_once_for_each_failed_engine() {
        let broken = testkit::failing_engine();
        let (waiting, gate) = testkit::gated_engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &waiting, 4_096),
        ];
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = seen.clone();
        let state = AppState::new(testkit::API_KEY, entries).with_log(move |line| {
            sink.lock().expect("sink").push(line.to_string());
        });
        testkit::wait_for_state(&state.engines()[0].handle, EngineState::Error);
        state.log_new_failures();
        state.log_new_failures();
        let lines = seen.lock().expect("sink");
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("engine e1 failed: "));
        assert!(lines[0].contains("fixture load failure"));
        let events = state.events_snapshot();
        assert_eq!(events.len(), 1);
        assert!(events[0].line.starts_with("engine e1 failed ("));
        assert!(!events[0].line.contains("fixture load failure"));
        drop(gate);
    }

    #[test]
    fn reused_engine_ids_report_each_failure_even_if_removed_before_a_poll() {
        let state = AppState::new(testkit::API_KEY, Vec::new());
        for _ in 0..2 {
            let engine = testkit::failing_engine();
            let entry = testkit::entry("repeat", "model-a", &engine, 4_096);
            let handle = entry.handle.clone();
            assert!(state.add_engine(entry, engine).is_some());
            testkit::wait_for_state(&handle, EngineState::Error);
            state.remove_engine("repeat").expect("remove failed engine");
        }
        let events = state.events_snapshot();
        assert_eq!(events.len(), 6);
        for instance in events.as_chunks::<3>().0 {
            assert_eq!(instance[0].line, "engine repeat registered");
            assert!(instance[1].line.starts_with("engine repeat failed ("));
            assert_eq!(instance[2].line, "engine repeat stopped");
        }
    }

    #[test]
    fn the_not_ready_message_of_a_server_without_engines_says_so() {
        let state = AppState::new(testkit::API_KEY, Vec::new());
        assert_eq!(state.not_ready_message(), "no engine is configured");
    }

    #[test]
    fn the_keep_alive_interval_is_fifteen_seconds_unless_a_test_changes_it() {
        let state = AppState::new(testkit::API_KEY, Vec::new());
        assert_eq!(state.keep_alive(), std::time::Duration::from_secs(15));
        let quick = state.with_keep_alive(std::time::Duration::from_millis(5));
        assert_eq!(quick.keep_alive(), std::time::Duration::from_millis(5));
    }

    #[test]
    fn models_group_engines_by_model_name() {
        let first = testkit::engine(Vec::new());
        let second = testkit::engine(Vec::new());
        let third = testkit::engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &first, 4_096),
            testkit::entry("e2", "model-b", &second, 4_096),
            testkit::entry("e3", "model-a", &third, 4_096),
        ];
        let state = AppState::new(testkit::API_KEY, entries);
        let list = serde_json::to_value(state.models()).expect("serialize");
        let ids: Vec<&str> = list["data"]
            .as_array()
            .expect("data")
            .iter()
            .map(|model| model["id"].as_str().expect("id"))
            .collect();
        assert_eq!(ids, ["model-a", "model-b"]);
        let engines_of_a: Vec<&str> = list["data"][0]["engines"]
            .as_array()
            .expect("engines")
            .iter()
            .map(|engine| engine["id"].as_str().expect("engine id"))
            .collect();
        assert_eq!(engines_of_a, ["e1", "e3"]);
    }

    #[test]
    fn the_model_creation_time_is_the_start_time() {
        let before = unix_seconds();
        let (state, _engines) = two_engines();
        let created =
            serde_json::to_value(state.models()).expect("serialize")["data"][0]["created"]
                .as_u64()
                .expect("created");
        assert!(created >= before && created <= unix_seconds(), "{created}");
    }
}
