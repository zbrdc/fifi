//! Opt-in structured diagnostics for the engine and `fifisrv`: levels, timestamps, spans and
//! request correlation, off by default and on only through `FIFI_TRACE`.
//!
//! Rules: the request log's rule (`server::reqlog`) — counts, timings, codes, names and clocks only,
//! never prompt text, reply text, a key or a header value. A field whose name is not on
//! `FIELD_ALLOWLIST` is written as `"[redacted]"`, so an event a later slice adds cannot leak by
//! accident. A line is one JSON object on standard error or in `FIFI_TRACE_FILE`. It never goes to
//! standard output, whose first line is the listening banner. It also never carries a top-level
//! `request_id`, which is what tells a request-log line from a trace line.
//!
//! With tracing on, a line is bounded. A value is cut at `MAX_VALUE_BYTES`. An object carries at
//! most `MAX_FIELDS` fields. One process writes at most `MAX_TRACE_BYTES` before the one line
//! that says the trace stopped. [`TRACE_TARGET`] narrows what is traced to the module paths it
//! names. A line is written with one call, so two sessions never share a line or a span.
//!
//! A destination that refuses a line gets that line's reservation back and ends the trace. That
//! keeps the count at the bytes on the destination, and a failing sink is not retried once per
//! event. The subscriber formats an event into a buffer of its own and writes that buffer to the
//! destination afterwards. Thus the destination's writer is what accounts a refusal, and the next
//! event carries the stop line. A value that panics while it is formatted ends the trace instead of
//! the thread that emitted the event. A diagnostic never takes its caller down. The one stop line
//! is the only line past the bound, and it names why the trace stopped: `bound`, `write_refused`
//! or `formatter_panic`.
//!
//! The switch is read once, at process start. With no subscriber installed every `tracing` callsite
//! is disabled, so the off path costs one atomic load per site.

use crate::env_switch::parse_bool_word;
use serde_json::{Map, Value, json};
use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use tracing::field::{Field, Visit};
use tracing::level_filters::LevelFilter;
use tracing::{Event, Subscriber};
use tracing_subscriber::field::RecordFields;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, Writer};
use tracing_subscriber::fmt::{FmtContext, FormattedFields, MakeWriter};
use tracing_subscriber::layer::{Layer, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

/// The switch: `1`, `true` or `on` installs the subscriber. Anything else keeps it off.
pub const TRACE: &str = "FIFI_TRACE";
/// The level: `error`, `warn`, `info`, `debug` or `trace`. `info` otherwise.
pub const TRACE_LEVEL: &str = "FIFI_TRACE_LEVEL";
/// The destination: a file opened for append, or standard error for an unset value.
pub const TRACE_FILE: &str = "FIFI_TRACE_FILE";
/// The targets: a comma-separated list of module paths, or every target for an unset value.
pub const TRACE_TARGET: &str = "FIFI_TRACE_TARGET";

/// The `kind` of every trace line. A request-log line has none.
const KIND: &str = "fifi.trace";

/// What a field whose name is not on the allowlist is written as.
const REDACTED: &str = "[redacted]";

/// The key an object carries after a bound cut a value or dropped a field, so a reader never
/// mistakes a part for the whole. It is written after the caller's fields, so no field of that name
/// can hide it.
const TRUNCATED: &str = "[truncated]";

/// The longest a field value may be, in bytes. A longer one is cut at a character boundary.
const MAX_VALUE_BYTES: usize = 256;

/// The most fields one object — an event's or a span's — may carry. A later one is dropped, except
/// the message, which is the diagnostic text itself.
const MAX_FIELDS: usize = 32;

/// The most one process writes, in bytes, on any destination, before the one line that says
/// the trace stopped. A diagnostic must not be able to fill a disk or a captured stream.
const MAX_TRACE_BYTES: u64 = 64 * 1024 * 1024;

/// The field names a line may carry. A name is here only for a value that is a count, a duration, a
/// code, an identifier or a name the engine itself authors. Every other name is redacted. Thus a
/// prompt, a reply, a key, a header value or a token id cannot reach a line under an unknown name.
const FIELD_ALLOWLIST: &[&str] = &[
    // Identity and routing.
    "request_id",
    "method",
    "path",
    "endpoint",
    "engine",
    "model",
    "session",
    "stream",
    // The routed-expert layer index an execution-path tag names (engine-authored count).
    "layer",
    // Outcomes.
    "status",
    "outcome",
    "code",
    "error_code",
    "finish_reason",
    // What ran.
    "operation",
    "stage",
    "family",
    "protocol",
    "state",
    "reason",
    "source",
    "tier",
    "mode",
    "strategy",
    "resource",
    "switch",
    "version",
    "digest",
    // Counts.
    "prompt_tokens",
    "completion_tokens",
    "reused_tokens",
    "max_tokens",
    "limit_tokens",
    "entries",
    "bytes",
    "rows",
    "batches",
    "readback_bytes",
    "synchronizations",
    "top_n",
    "slots",
    "cells",
    "count",
    "queued",
    "pieces",
    // A progressive KV ask's attempt, the cells a restore held, and whether its part was
    // missing (#252).
    "attempt",
    "held_cells",
    "missing_part",
    // Timings.
    "elapsed_ms",
    "prefill_us",
    "row_us",
    "build_us",
    "upload_us",
    "launch_us",
    // A progressive KV ask and its growth step: the whole, and the expert, idle-KV and KV
    // backing stages (#252).
    "elapsed_us",
    "expert_us",
    "idle_kv_us",
    "kv_us",
    "ask_us",
    "reclaim_us",
    "sync_us",
    "download_us",
    "decode_us",
    "request_us",
    "queue_wait_ms",
    "prefill_ms",
    "prompt_ms",
    "continuation_ms",
    "host_post_ms",
    "time_to_first_token_ms",
    "decode_tokens_per_second",
    "ms",
    "ns",
    "secs",
    "retry_after_secs",
];

/// The polarity of the switch: absent is off, an explicit enable word is on, and every other value
/// is off. A line names the reason. A rollback can never silently fail.
fn switch_from(value: Option<&OsStr>) -> (bool, Option<String>) {
    let Some(raw) = value else {
        return (false, None);
    };
    let Some(text) = raw.to_str() else {
        return (
            false,
            Some(format!(
                "{TRACE}: the value is not UTF-8; tracing stays off"
            )),
        );
    };
    match parse_bool_word(text, true) {
        Some(on) => (on, None),
        None => (
            false,
            Some(format!(
                "{TRACE}: unrecognized value {text:?} (expected 1/true/on or 0/false/off/no); tracing stays off"
            )),
        ),
    }
}

/// The level of the switch: `info` for an unset value, and `info` with a reason for a value that is
/// not one of the five words.
fn level_from(value: Option<&OsStr>) -> (LevelFilter, Option<String>) {
    let Some(raw) = value else {
        return (LevelFilter::INFO, None);
    };
    let Some(text) = raw.to_str() else {
        return (
            LevelFilter::INFO,
            Some(format!("{TRACE_LEVEL}: the value is not UTF-8; using info")),
        );
    };
    match text.trim().to_ascii_lowercase().as_str() {
        "error" => (LevelFilter::ERROR, None),
        "warn" => (LevelFilter::WARN, None),
        "info" => (LevelFilter::INFO, None),
        "debug" => (LevelFilter::DEBUG, None),
        "trace" => (LevelFilter::TRACE, None),
        other => (
            LevelFilter::INFO,
            Some(format!(
                "{TRACE_LEVEL}: unrecognized value {other:?} (expected error, warn, info, debug or trace); using info"
            )),
        ),
    }
}

/// The targets of the switch: every target for an unset value, and a list of crate-qualified module
/// paths otherwise. An entry selects itself and the paths under it at a `::` boundary,
/// so `fifi::server` selects `fifi::server` and `fifi::server::router` and never
/// `fifi::serverless`. An entry that is empty or carries white space is an error: a filter that
/// cannot be read must not widen the trace to everything.
fn targets_from(value: Option<&OsStr>) -> Result<Option<Vec<String>>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let Some(text) = raw.to_str() else {
        return Err(format!(
            "{TRACE_TARGET}: the value is not UTF-8; tracing stays off"
        ));
    };
    let mut targets = Vec::new();
    for entry in text.split(',') {
        let entry = entry.trim();
        if entry.is_empty() || entry.split_whitespace().count() != 1 {
            return Err(format!(
                "{TRACE_TARGET}: unrecognized entry {entry:?} (expected comma-separated module paths); tracing stays off"
            ));
        }
        targets.push(entry.to_string());
    }
    Ok(Some(targets))
}

/// Whether a target is one of the entries: the entry itself, or a path under it.
fn target_selected(targets: &[String], target: &str) -> bool {
    targets.iter().any(|entry| {
        target
            .strip_prefix(entry.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
    })
}

/// The destination: standard error for an unset value, and a file opened for append otherwise. A
/// path that cannot be opened is an error, so tracing stays off instead of writing somewhere the
/// operator did not name.
fn sink_from(value: Option<&OsStr>, budget: Arc<Budget>) -> Result<Sink, String> {
    let Some(raw) = value else {
        return Ok(Sink::Stderr(Mutex::new(io::stderr()), budget));
    };
    let path = std::path::Path::new(raw);
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map(|file| Sink::File(Mutex::new(file), budget))
        .map_err(|error| {
            format!(
                "{TRACE_FILE}: cannot open {}: {error}; tracing stays off",
                path.display()
            )
        })
}

/// The subscriber the environment asks for: `None` for an off switch.
fn subscriber_from<F>(env: F) -> Result<Option<impl Subscriber + Send + Sync + 'static>, String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let (on, warning) = switch_from(env(TRACE).as_deref());
    if let Some(text) = warning {
        eprintln!("{text}");
    }
    if !on {
        return Ok(None);
    }
    let (level, warning) = level_from(env(TRACE_LEVEL).as_deref());
    if let Some(text) = warning {
        eprintln!("{text}");
    }
    let targets = targets_from(env(TRACE_TARGET).as_deref())?;
    let budget = Arc::new(Budget::default());
    let sink = sink_from(env(TRACE_FILE).as_deref(), budget.clone())?;
    // One filter decides level and target together, once per callsite: the `tracing` core
    // caches the verdict, so a call site that is filtered out costs one atomic load.
    let layer = tracing_subscriber::fmt::layer()
        .fmt_fields(JsonSpanFields)
        .event_format(JsonLine { budget })
        .with_writer(sink)
        .with_filter(filter_fn(move |meta| {
            *meta.level() <= level
                && targets
                    .as_ref()
                    .is_none_or(|list| target_selected(list, meta.target()))
        }));
    Ok(Some(tracing_subscriber::registry().with(layer)))
}

/// Installs the subscriber from the process environment, once per process. A failure prints
/// one line and leaves tracing off: a diagnostic never keeps the server from starting.
pub fn install_from_env() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| match subscriber_from(|name| std::env::var_os(name)) {
        Ok(Some(subscriber)) => {
            if tracing::subscriber::set_global_default(subscriber).is_err() {
                eprintln!("{TRACE}: a global subscriber is already installed; tracing stays off");
            }
        }
        Ok(None) => {}
        Err(reason) => eprintln!("{reason}"),
    });
}

/// Why a trace stopped. The stop line names it, so a reader never has to guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum StopReason {
    /// The line would have reached the byte bound.
    Bound = 0,
    /// The destination refused a line.
    WriteRefused = 1,
    /// A value panicked while it was formatted.
    FormatterPanic = 2,
}

impl StopReason {
    /// The name the stop line carries.
    fn as_str(self) -> &'static str {
        match self {
            Self::Bound => "bound",
            Self::WriteRefused => "write_refused",
            Self::FormatterPanic => "formatter_panic",
        }
    }

    /// What the stop line says.
    fn message(self) -> &'static str {
        match self {
            Self::Bound => "the trace byte bound was reached; no further event is written",
            Self::WriteRefused => {
                "the trace destination refused a line; no further event is written"
            }
            Self::FormatterPanic => {
                "a value panicked while it was formatted; no further event is written"
            }
        }
    }
}

/// What one process has written and whether it has stopped. The formatter asks before it builds a
/// line, so a stopped trace costs no allocation and no formatting. It reserves what it writes in
/// one atomic step, so the bound holds on any destination and however many writers are in flight.
struct Budget {
    written: AtomicU64,
    stopped: AtomicBool,
    announced: AtomicBool,
    reason: AtomicU8,
    limit: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self::with_limit(MAX_TRACE_BYTES)
    }
}

impl Budget {
    /// A budget of `limit` bytes. A process uses [`MAX_TRACE_BYTES`].
    fn with_limit(limit: u64) -> Self {
        Self {
            written: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
            announced: AtomicBool::new(false),
            reason: AtomicU8::new(StopReason::Bound as u8),
            limit,
        }
    }

    /// The bytes written so far.
    fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    /// Whether the bound has been reached.
    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    /// Reserves `bytes` for one line in one atomic step, or refuses and stops the trace. Writers
    /// that are in flight together cannot each pass a check and carry the trace past the bound. The
    /// comparison and the count are the same step.
    fn reserve(&self, bytes: usize) -> bool {
        let bytes = bytes as u64;
        let mut written = self.written.load(Ordering::Relaxed);
        loop {
            if written.saturating_add(bytes) >= self.limit {
                self.stop();
                return false;
            }
            match self.written.compare_exchange_weak(
                written,
                written + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => written = actual,
            }
        }
    }

    /// Gives a reservation back for a line that was not written, so the count stays the bytes on
    /// the destination.
    fn release(&self, bytes: usize) {
        let bytes = bytes as u64;
        let _ = self
            .written
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |written| {
                Some(written.saturating_sub(bytes))
            });
    }

    /// A destination refused a line: its reservation goes back and the trace stops.
    fn refused(&self, bytes: usize) {
        self.release(bytes);
        self.stop_because(StopReason::WriteRefused);
    }

    /// Stops the trace at the byte bound.
    fn stop(&self) {
        self.stop_because(StopReason::Bound);
    }

    /// Stops the trace and records why. The first reason is the one the stop line names.
    fn stop_because(&self, reason: StopReason) {
        let _ = self.reason.compare_exchange(
            StopReason::Bound as u8,
            reason as u8,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        self.stopped.store(true, Ordering::Relaxed);
    }

    /// Why the trace stopped.
    fn reason(&self) -> StopReason {
        match self.reason.load(Ordering::Relaxed) {
            1 => StopReason::WriteRefused,
            2 => StopReason::FormatterPanic,
            _ => StopReason::Bound,
        }
    }

    /// True once, for the one line that says the trace stopped.
    fn announce(&self) -> bool {
        !self.announced.swap(true, Ordering::Relaxed)
    }

    /// Counts a line the formatter has decided to write.
    fn add(&self, bytes: usize) {
        self.written.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// Where the lines go. One writer per event, under one lock on either destination. Thus two events
/// never interleave inside a line: a line of one session is never cut by a line of another.
enum Sink {
    Stderr(Mutex<io::Stderr>, Arc<Budget>),
    File(Mutex<std::fs::File>, Arc<Budget>),
}

impl<'a> MakeWriter<'a> for Sink {
    type Writer = Accounted<SinkWriter<'a>>;

    fn make_writer(&'a self) -> Self::Writer {
        match self {
            Sink::Stderr(stream, budget) => Accounted {
                inner: SinkWriter::Stderr(stream.lock().unwrap_or_else(PoisonError::into_inner)),
                budget: budget.clone(),
            },
            Sink::File(file, budget) => Accounted {
                inner: SinkWriter::File(file.lock().unwrap_or_else(PoisonError::into_inner)),
                budget: budget.clone(),
            },
        }
    }
}

enum SinkWriter<'a> {
    Stderr(MutexGuard<'a, io::Stderr>),
    File(MutexGuard<'a, std::fs::File>),
}

impl io::Write for SinkWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            SinkWriter::Stderr(stream) => stream.write(buf),
            SinkWriter::File(file) => file.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            SinkWriter::Stderr(stream) => stream.flush(),
            SinkWriter::File(file) => file.flush(),
        }
    }
}

/// A destination that accounts what it could not take. The subscriber formats an event into a
/// buffer and writes that buffer here afterwards. Thus a refused write is seen by the writer
/// and never by the formatter. The reservation of the refused line goes back and the trace stops
/// here. The next event carries the one stop line.
struct Accounted<W> {
    inner: W,
    budget: Arc<Budget>,
}

impl<W: io::Write> io::Write for Accounted<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.inner.write(buf) {
            Ok(written) => Ok(written),
            Err(error) => {
                self.budget.refused(buf.len());
                Err(error)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The span fields, as one JSON object. The subscriber keeps a span's formatted fields in a string.
/// Thus a second recording merges into the first object instead of appending a second one the way
/// the trait's default does.
struct JsonSpanFields;

impl<'writer> FormatFields<'writer> for JsonSpanFields {
    fn format_fields<R: RecordFields>(
        &self,
        mut writer: Writer<'writer>,
        fields: R,
    ) -> fmt::Result {
        let mut map = Map::new();
        let mut visitor = FieldVisitor::new(&mut map);
        // A field that panics while it is formatted leaves the fields recorded before it and
        // the span itself in place: the span's events still carry it.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fields.record(&mut visitor);
            visitor.finish();
        }));
        write!(writer, "{}", Value::Object(map))
    }

    fn add_fields(
        &self,
        current: &'writer mut FormattedFields<Self>,
        fields: &tracing::span::Record<'_>,
    ) -> fmt::Result {
        let mut map =
            serde_json::from_str::<Map<String, Value>>(&current.fields).unwrap_or_default();
        let mut visitor = FieldVisitor::new(&mut map);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fields.record(&mut visitor);
            visitor.finish();
        }));
        current.fields.clear();
        write!(current.fields, "{}", Value::Object(map))
    }
}

/// The event line: one JSON object with a fixed key set. `request_id` appears only under
/// `spans`, never at the top level, so a reader that selects request-log lines by that key
/// keeps selecting only request-log lines.
struct JsonLine {
    budget: Arc<Budget>,
}

impl Default for JsonLine {
    fn default() -> Self {
        Self {
            budget: Arc::new(Budget::default()),
        }
    }
}

impl JsonLine {
    /// The one line that says the trace stopped, and why.
    fn stop_line(&self) -> String {
        let reason = self.budget.reason();
        let line = json!({
            "kind": KIND,
            "ts_ms": unix_millis(),
            "level": "warn",
            "target": "fifi::trace",
            "spans": [],
            "fields": {
                "message": reason.message(),
                "reason": reason.as_str(),
                "bytes": self.budget.written(),
            },
        });
        format!("{line}\n")
    }

    /// Writes the one line that says the trace stopped, counted like any other line.
    fn write_stop_line(&self, out: &mut Writer<'_>) -> fmt::Result {
        let text = self.stop_line();
        self.budget.add(text.len());
        if out.write_str(&text).is_err() {
            self.budget.refused(text.len());
        }
        Ok(())
    }
}

impl<S, N> FormatEvent<S, N> for JsonLine
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        context: &FmtContext<'_, S, N>,
        mut out: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        // A stopped trace builds no line at all: no allocation, no formatting, no write.
        if self.budget.stopped() {
            if !self.budget.announce() {
                return Ok(());
            }
            return self.write_stop_line(&mut out);
        }
        // A value that panics while it is formatted ends the trace, not the thread that
        // emitted the event.
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut fields = Map::new();
            let mut visitor = FieldVisitor::new(&mut fields);
            event.record(&mut visitor);
            visitor.finish();
            let mut spans = Vec::new();
            if let Some(scope) = context.event_scope() {
                for span in scope.from_root() {
                    let stored = span
                        .extensions()
                        .get::<FormattedFields<N>>()
                        .and_then(|formatted| serde_json::from_str::<Value>(&formatted.fields).ok())
                        .unwrap_or(Value::Null);
                    spans.push(json!({"name": span.name(), "fields": stored}));
                }
            }
            let line = json!({
                "kind": KIND,
                "ts_ms": unix_millis(),
                "level": event.metadata().level().as_str(),
                "target": event.metadata().target(),
                "spans": spans,
                "fields": Value::Object(fields),
            });
            format!("{line}\n")
        }));
        let text = match built {
            Ok(text) => text,
            Err(_) => {
                self.budget.stop_because(StopReason::FormatterPanic);
                if self.budget.announce() {
                    let _ = self.write_stop_line(&mut out);
                }
                return Ok(());
            }
        };
        if !self.budget.reserve(text.len()) {
            // The event that would reach the bound is replaced by the line that says so, so
            // nothing past the bound is ever written and the stop is never silent.
            if !self.budget.announce() {
                return Ok(());
            }
            return self.write_stop_line(&mut out);
        }
        // One line per event into the subscriber's buffer, newline included: the subscriber
        // then writes it with one call, so a line is never split across two writes.
        if out.write_str(&text).is_err() {
            self.budget.refused(text.len());
        }
        Ok(())
    }
}

/// The visitor every event and span field passes through. An allowlisted name keeps its value, any
/// other name is redacted, and no value or object outgrows its bound. The message is the
/// diagnostic text and is kept. The rule is that no message interpolates a prompt, a reply, a key
/// or a header value.
struct FieldVisitor<'a> {
    map: &'a mut Map<String, Value>,
    truncated: bool,
}

impl<'a> FieldVisitor<'a> {
    fn new(map: &'a mut Map<String, Value>) -> Self {
        Self {
            map,
            truncated: false,
        }
    }

    /// Writes the marker after a bound cut something. It is written last, so no field can hide it.
    fn finish(self) {
        if self.truncated {
            self.map.insert(TRUNCATED.to_string(), Value::Bool(true));
        }
    }

    fn put(&mut self, field: &Field, value: Value) {
        let name = field.name();
        let value = if name == "message" || FIELD_ALLOWLIST.contains(&name) {
            value
        } else {
            Value::String(REDACTED.to_string())
        };
        let value = match value {
            Value::String(text) => Value::String(self.clip(&text)),
            other => other,
        };
        // A field that is already there is an update, not a new one, and the message is never
        // dropped: everything else stops at the bound.
        if name != "message" && !self.map.contains_key(name) && self.map.len() >= MAX_FIELDS {
            self.truncated = true;
            return;
        }
        self.map.insert(name.to_string(), value);
    }

    /// Records a redacted field and says so, for a value that is replaced without ever being read.
    /// A name that is neither the message nor on the allowlist never reaches a formatter. Thus a
    /// value that is expensive or panics to format cannot touch the trace at all.
    fn redacted(&mut self, field: &Field) -> bool {
        let name = field.name();
        if name == "message" || FIELD_ALLOWLIST.contains(&name) {
            return false;
        }
        self.put(field, Value::String(REDACTED.to_string()));
        true
    }

    /// A value no longer than [`MAX_VALUE_BYTES`], cut at a character boundary.
    fn clip(&mut self, text: &str) -> String {
        if text.len() <= MAX_VALUE_BYTES {
            return text.to_string();
        }
        self.truncated = true;
        let end = text
            .char_indices()
            .map(|(index, _)| index)
            .take_while(|index| *index <= MAX_VALUE_BYTES)
            .last()
            .unwrap_or(0);
        text[..end].to_string()
    }
}

impl Visit for FieldVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if self.redacted(field) {
            return;
        }
        self.put(field, Value::String(format!("{value:?}")));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if self.redacted(field) {
            return;
        }
        self.put(field, Value::String(value.to_string()));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.put(field, Value::Bool(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.put(field, json!(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.put(field, json!(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.put(field, json!(value));
    }
}

/// Wall-clock milliseconds since the Unix epoch, the same clock the request log stamps.
fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Installs the process subscriber one test process needs. It has the same formatter, field
/// allowlist and byte bound as the environment path, a file destination and one target. It is
/// global, so the first caller owns it and a later caller reads what the first one wrote. The
/// target keeps every other module's events disabled.
#[cfg(test)]
pub(crate) fn install_for_test(path: &std::path::Path, target: &str) -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| {
        let env = |name: &str| match name {
            TRACE => Some(OsString::from("1")),
            TRACE_LEVEL => Some(OsString::from("trace")),
            TRACE_FILE => Some(OsString::from(path)),
            TRACE_TARGET => Some(OsString::from(target)),
            _ => None,
        };
        match subscriber_from(env) {
            Ok(Some(subscriber)) => tracing::subscriber::set_global_default(subscriber).is_ok(),
            _ => false,
        }
    })
}

/// One event that [`capture_thread_events`] recorded: its fields as text.
#[cfg(test)]
pub(crate) struct CapturedEvent {
    fields: Vec<(String, String)>,
}

#[cfg(test)]
impl CapturedEvent {
    /// The recorded text of the field `name`, without the quotes of a string value.
    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Runs `f` with a subscriber that records every event the calling thread emits at any level.
/// The subscriber serves one thread only, so parallel tests keep their own, and a process
/// subscriber another test installed does not receive these events.
#[cfg(test)]
pub(crate) fn capture_thread_events<T>(f: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use tracing::span::{Attributes, Id, Record};
    use tracing::subscriber::with_default;
    use tracing::{Metadata, Subscriber};

    #[derive(Clone, Default)]
    struct Recorder(Arc<Mutex<Vec<CapturedEvent>>>);

    struct Fields(Vec<(String, String)>);
    impl Visit for Fields {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.push((field.name().to_string(), value.to_string()));
        }
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            self.0
                .push((field.name().to_string(), format!("{value:?}")));
        }
    }

    impl Subscriber for Recorder {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _attributes: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(Vec::new());
            event.record(&mut fields);
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(CapturedEvent { fields: fields.0 });
        }
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
    }

    let recorder = Recorder::default();
    let value = with_default(recorder.clone(), f);
    let mut events = recorder.0.lock().unwrap_or_else(|e| e.into_inner());
    (value, std::mem::take(&mut *events))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tracing::field::{Empty, display};
    use tracing::{info, info_span};

    #[test]
    fn capture_thread_events_records_fields_and_message() {
        let (value, events) = capture_thread_events(|| {
            tracing::debug!(
                operation = "probe",
                state = "expected",
                bytes = 7u64,
                error_code = ?std::io::ErrorKind::OutOfMemory,
                "kept"
            );
            42
        });
        assert_eq!(value, 42);
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event.field("operation"), Some("probe"));
        assert_eq!(event.field("state"), Some("expected"));
        assert_eq!(event.field("bytes"), Some("7"));
        assert_eq!(event.field("error_code"), Some("OutOfMemory"));
        assert!(event.field("message").is_some_and(|m| m.contains("kept")));
    }

    /// Keeps every byte a formatter writes, so a test reads the lines themselves.
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl Capture {
        fn text(&self) -> String {
            let bytes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8_lossy(&bytes).into_owned()
        }

        fn lines(&self) -> Vec<Value> {
            self.text()
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).expect("a JSON line"))
                .collect()
        }
    }

    impl<'a> MakeWriter<'a> for Capture {
        type Writer = CaptureWriter;

        fn make_writer(&'a self) -> Self::Writer {
            CaptureWriter(self.0.clone())
        }
    }

    struct CaptureWriter(Arc<Mutex<Vec<u8>>>);

    impl io::Write for CaptureWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Runs `body` under a scoped subscriber that writes into a capture. The global
    /// subscriber is never touched, so every test owns its own lines.
    fn capture_with<F: FnOnce()>(level: LevelFilter, body: F) -> Capture {
        let capture = Capture::default();
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(level)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine::default())
            .with_writer(capture.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, body);
        capture
    }

    /// The polarity of the switch: absent is off, only the enable words are on, and every
    /// other value — a disable word, an empty export, a typo — is off with a reason that names
    /// the variable. The pure table is the authority the process read delegates to.
    #[test]
    fn the_switch_polarity_is_strict() {
        assert_eq!(switch_from(None), (false, None), "absent is off");
        for on in ["1", "true", "on", " ON ", "True"] {
            assert_eq!(switch_from(Some(OsStr::new(on))), (true, None), "{on:?}");
        }
        for off in ["0", "false", "off", "no", "OFF", " 0 ", "0\r"] {
            assert_eq!(switch_from(Some(OsStr::new(off))), (false, None), "{off:?}");
        }
        for bad in ["", "   ", "yes", "y", "maybe", "flase", "2"] {
            let (on, reason) = switch_from(Some(OsStr::new(bad)));
            assert!(!on, "{bad:?} must stay off");
            let reason = reason.unwrap_or_else(|| panic!("{bad:?} needs a reason"));
            assert!(
                reason.contains(TRACE) && reason.contains("stays off"),
                "{reason}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let (on, reason) = switch_from(Some(OsStr::from_bytes(b"\xff")));
            assert!(!on, "a non-UTF-8 value stays off");
            assert!(
                reason.is_some_and(|text| text.contains("not UTF-8")),
                "the reason names the cause"
            );
        }
    }

    /// The process environment resolves the same way, in child processes: the parent re-execs
    /// the test binary per case, so no case mutates the environment of another.
    ///
    /// Mutation check: a reader that treats any set value as on (`Some(_) => true`) turns the
    /// disable words, the empty export and the typos on, and every one of those rows fails.
    #[test]
    fn the_switch_reads_the_process_environment_in_child_processes() {
        const CHILD: &str =
            "trace::tests::the_switch_reads_the_process_environment_in_child_processes";
        if std::env::var_os("TRACE_CHILD").is_none() {
            for (value, expected) in [
                (None, false),
                (Some("1"), true),
                (Some("true"), true),
                (Some("on"), true),
                (Some(" ON "), true),
                (Some("0"), false),
                (Some("false"), false),
                (Some("off"), false),
                (Some("no"), false),
                (Some(""), false),
                (Some("maybe"), false),
                (Some("yes"), false),
            ] {
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("TRACE_CHILD", "1")
                    .env_remove(TRACE);
                if let Some(value) = value {
                    command.env(TRACE, value);
                }
                let output = command.output().expect("spawn the trace child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "child for {value:?} exited with {}\nstdout:\n{stdout}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    stdout.contains(&format!("trace child: {expected}")),
                    "child for {value:?} is missing its verdict\nstdout:\n{stdout}"
                );
            }
            // A non-UTF-8 value cannot ride the `&str` table; spawn it directly.
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("TRACE_CHILD", "1")
                    .env_remove(TRACE)
                    .env(TRACE, OsStr::from_bytes(b"\xff"));
                let output = command.output().expect("spawn the non-UTF-8 child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("trace child: false"),
                    "a non-UTF-8 value stays off\nstdout:\n{stdout}"
                );
            }
            return;
        }
        let (on, _) = switch_from(std::env::var_os(TRACE).as_deref());
        println!("trace child: {on}");
    }

    /// The level words map to their filters, and anything else is `info` with a reason.
    #[test]
    fn the_level_parses_and_falls_back_to_info() {
        assert_eq!(level_from(None), (LevelFilter::INFO, None));
        for (word, want) in [
            ("error", LevelFilter::ERROR),
            ("warn", LevelFilter::WARN),
            ("info", LevelFilter::INFO),
            ("debug", LevelFilter::DEBUG),
            ("trace", LevelFilter::TRACE),
            (" DEBUG ", LevelFilter::DEBUG),
        ] {
            assert_eq!(level_from(Some(OsStr::new(word))), (want, None), "{word:?}");
        }
        for bad in ["", "verbose", "warning", "5"] {
            let (level, reason) = level_from(Some(OsStr::new(bad)));
            assert_eq!(level, LevelFilter::INFO, "{bad:?}");
            assert!(
                reason.is_some_and(|text| text.contains(TRACE_LEVEL)),
                "{bad:?} needs a reason"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let (level, reason) = level_from(Some(OsStr::from_bytes(b"\xff")));
            assert_eq!(level, LevelFilter::INFO);
            assert!(reason.is_some_and(|text| text.contains("not UTF-8")));
        }
    }

    /// An absent switch builds no subscriber at all, and a path that cannot be opened is an
    /// error rather than a silent fall back to standard error.
    #[test]
    fn the_switch_decides_whether_a_subscriber_exists() {
        assert!(
            subscriber_from(|_| None)
                .expect("an absent switch is not an error")
                .is_none(),
            "an absent switch must build no subscriber"
        );
        let missing = std::path::Path::new("/nonexistent-directory-fifi-trace/trace.jsonl");
        let error = subscriber_from(|name| match name {
            TRACE => Some(OsString::from("1")),
            TRACE_FILE => Some(missing.as_os_str().to_os_string()),
            _ => None,
        })
        .err()
        .expect("an unopenable path is an error");
        assert!(
            error.contains(TRACE_FILE) && error.contains("stays off"),
            "{error}"
        );
    }

    /// A file destination appends one JSON line per event, in order.
    #[test]
    fn a_file_destination_appends_one_line_per_event() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        let subscriber = subscriber_from(|name| match name {
            TRACE => Some(OsString::from("1")),
            TRACE_FILE => Some(path.clone().into_os_string()),
            _ => None,
        })
        .expect("a subscriber")
        .expect("the switch is on");
        tracing::subscriber::with_default(subscriber, || {
            info!(engine = "e1", "first");
            info!(engine = "e1", "second");
        });
        let text = std::fs::read_to_string(&path).expect("the trace file");
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("a JSON line"))
            .collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert_eq!(lines[0]["fields"]["message"], "first");
        assert_eq!(lines[1]["fields"]["message"], "second");
        assert_eq!(lines[0]["kind"], KIND);
    }

    /// A line is one JSON object with exactly the documented keys, and no top-level
    /// `request_id`: a reader that selects request-log lines by that key keeps selecting only
    /// request-log lines.
    #[test]
    fn a_line_is_one_json_object_with_the_documented_keys() {
        let capture = capture_with(LevelFilter::INFO, || {
            info!(
                engine = "e1",
                elapsed_ms = 12_u64,
                stream = false,
                "engine ready"
            );
        });
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "{}", capture.text());
        let line = &lines[0];
        assert_eq!(line["kind"], KIND);
        assert!(line["ts_ms"].is_u64(), "{line}");
        assert_eq!(line["level"], "INFO");
        assert_eq!(line["target"], module_path!());
        assert_eq!(line["spans"], json!([]));
        assert_eq!(line["fields"]["engine"], "e1");
        assert_eq!(line["fields"]["elapsed_ms"], 12);
        assert_eq!(line["fields"]["stream"], false);
        assert_eq!(line["fields"]["message"], "engine ready");
        assert!(
            line.get("request_id").is_none(),
            "a trace line never carries a top-level request id"
        );
        let mut keys: Vec<&str> = line
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["fields", "kind", "level", "spans", "target", "ts_ms"]
        );
    }

    /// A span's fields nest under `spans`, and a field the span declared empty and recorded
    /// later merges into the same object.
    ///
    /// Mutation check: the trait's default `add_fields` appends a second object after a space,
    /// which is not JSON; the recorded `request_id` would then be lost from the line.
    #[test]
    fn span_fields_nest_under_spans_and_a_later_recording_merges() {
        let capture = capture_with(LevelFilter::INFO, || {
            let span = info_span!(
                "http",
                method = "POST",
                path = "/v1/chat/completions",
                request_id = Empty
            );
            span.record("request_id", display("chatcmpl-0000000000000001"));
            let _guard = span.enter();
            info!(engine = "e1", "admitted");
        });
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "{}", capture.text());
        let line = &lines[0];
        assert!(line.get("request_id").is_none(), "{line}");
        assert_eq!(line["spans"].as_array().map(Vec::len), Some(1), "{line}");
        let span = &line["spans"][0];
        assert_eq!(span["name"], "http");
        assert_eq!(span["fields"]["method"], "POST");
        assert_eq!(span["fields"]["path"], "/v1/chat/completions");
        assert_eq!(span["fields"]["request_id"], "chatcmpl-0000000000000001");
        assert_eq!(line["fields"]["message"], "admitted");
    }

    /// A field whose name is not on the allowlist is written as `[redacted]`, in an event and
    /// in a span, so a prompt, a reply, a key, a header value or a token id cannot reach a
    /// line. A count under an allowlisted name keeps its value.
    ///
    /// Mutation check: a visitor that keeps every field writes the canaries and fails here.
    #[test]
    fn an_unlisted_field_name_is_redacted() {
        const CANARIES: [&str; 6] = [
            "zebra-prompt",
            "Pong.",
            "sk-secret",
            "Bearer abc",
            "1,2,3",
            "header-value",
        ];
        let capture = capture_with(LevelFilter::TRACE, || {
            let span = info_span!(
                "http",
                prompt = "zebra-prompt",
                tokens = "1,2,3",
                headers = "header-value"
            );
            let _guard = span.enter();
            info!(
                messages = "zebra-prompt",
                content = "Pong.",
                reply = "Pong.",
                api_key = "sk-secret",
                authorization = "Bearer abc",
                prompt_tokens = 21_u64,
                "served"
            );
        });
        let raw = capture.text();
        for canary in CANARIES {
            assert!(!raw.contains(canary), "{canary} reached the line: {raw}");
        }
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "{raw}");
        let line = &lines[0];
        for name in ["prompt", "tokens", "headers"] {
            assert_eq!(line["spans"][0]["fields"][name], REDACTED, "{name}");
        }
        for name in ["messages", "content", "reply", "api_key", "authorization"] {
            assert_eq!(line["fields"][name], REDACTED, "{name}");
        }
        assert_eq!(
            line["fields"]["prompt_tokens"], 21,
            "a count keeps its name"
        );
        assert_eq!(line["fields"]["message"], "served");
    }

    /// Installing twice with the switch absent is silent: no warning line, no panic, and the
    /// second call does nothing. A child process runs it, so the test never mutates the
    /// environment of the test binary.
    #[test]
    fn install_from_env_twice_is_quiet_when_the_switch_is_absent() {
        const CHILD: &str =
            "trace::tests::install_from_env_twice_is_quiet_when_the_switch_is_absent";
        if std::env::var_os("TRACE_INSTALL_CHILD").is_none() {
            let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
                .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("TRACE_INSTALL_CHILD", "1")
                .env_remove(TRACE)
                .env_remove(TRACE_LEVEL)
                .env_remove(TRACE_FILE)
                .env_remove(TRACE_TARGET)
                .output()
                .expect("spawn the install child");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "the install child failed: {stderr}"
            );
            for name in [TRACE, TRACE_LEVEL, TRACE_FILE, TRACE_TARGET] {
                assert!(
                    !stderr.contains(name),
                    "installing twice with the switch absent printed {name}: {stderr}"
                );
            }
            return;
        }
        install_from_env();
        install_from_env();
    }

    /// A target list narrows what is traced, by module path: an entry selects itself and the
    /// paths under it, never a path that merely starts with the same letters. An entry that
    /// cannot be read is an error, so a typo never widens the trace to everything.
    #[test]
    fn a_target_list_narrows_what_is_traced() {
        assert_eq!(targets_from(None), Ok(None), "unset is every target");
        assert_eq!(
            targets_from(Some(OsStr::new(" server::router , family::mem "))),
            Ok(Some(vec![
                "server::router".to_string(),
                "family::mem".to_string()
            ]))
        );
        for bad in [
            "",
            " ",
            "server,",
            ",server",
            "server,,router",
            "a b",
            "server router",
        ] {
            let error = targets_from(Some(OsStr::new(bad))).expect_err(bad);
            assert!(
                error.contains(TRACE_TARGET) && error.contains("stays off"),
                "{error}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let error = targets_from(Some(OsStr::from_bytes(b"\xff"))).expect_err("non-UTF-8");
            assert!(error.contains("not UTF-8"), "{error}");
        }
        let list = vec![
            "server".to_string(),
            "family::mem".to_string(),
            "fifi::family::step::expert_store".to_string(),
        ];
        for (target, want) in [
            ("fifi::family::step::expert_store", true),
            ("engine::family::step::expert_store", false),
            ("server", true),
            ("server::router", true),
            ("serverless", false),
            ("family::mem", true),
            ("family::mem::host", true),
            ("family::memory", false),
            ("engine", false),
        ] {
            assert_eq!(target_selected(&list, target), want, "{target}");
        }
    }

    /// The subscriber a target list builds writes the selected target and nothing else.
    #[test]
    fn a_subscriber_writes_only_the_selected_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        let subscriber = subscriber_from(|name| match name {
            TRACE => Some(OsString::from("1")),
            TRACE_TARGET => Some(OsString::from("server::router")),
            TRACE_FILE => Some(path.clone().into_os_string()),
            _ => None,
        })
        .expect("a subscriber")
        .expect("the switch is on");
        tracing::subscriber::with_default(subscriber, || {
            info!(target: "server::router", endpoint = "/v1/chat/completions", "routed");
            info!(target: "family::mem", bytes = 12_u64, "reserved");
        });
        let text = std::fs::read_to_string(&path).expect("the trace file");
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("a JSON line"))
            .collect();
        assert_eq!(lines.len(), 1, "{text}");
        assert_eq!(lines[0]["target"], "server::router");
        assert_eq!(lines[0]["fields"]["endpoint"], "/v1/chat/completions");
    }

    /// A value longer than the bound is cut at a character boundary and an object carries no
    /// more fields than the bound; both say so with one key, so a reader never mistakes a part
    /// for the whole. The message is never dropped.
    #[test]
    fn a_long_value_and_a_crowded_object_are_cut_and_say_so() {
        let long = "é".repeat(400);
        let capture = capture_with(LevelFilter::INFO, || {
            info!(
                model = long.as_str(),
                a1 = 1_u64,
                a2 = 2_u64,
                a3 = 3_u64,
                a4 = 4_u64,
                a5 = 5_u64,
                a6 = 6_u64,
                a7 = 7_u64,
                a8 = 8_u64,
                a9 = 9_u64,
                a10 = 10_u64,
                a11 = 11_u64,
                a12 = 12_u64,
                a13 = 13_u64,
                a14 = 14_u64,
                a15 = 15_u64,
                a16 = 16_u64,
                a17 = 17_u64,
                a18 = 18_u64,
                a19 = 19_u64,
                a20 = 20_u64,
                a21 = 21_u64,
                a22 = 22_u64,
                a23 = 23_u64,
                a24 = 24_u64,
                a25 = 25_u64,
                a26 = 26_u64,
                a27 = 27_u64,
                a28 = 28_u64,
                a29 = 29_u64,
                a30 = 30_u64,
                a31 = 31_u64,
                a32 = 32_u64,
                a33 = 33_u64,
                a34 = 34_u64,
                "crowded"
            );
        });
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "{}", capture.text());
        let fields = lines[0]["fields"].as_object().expect("an object");
        let model = fields["model"].as_str().expect("a string");
        assert!(model.len() <= MAX_VALUE_BYTES, "{}", model.len());
        assert!(
            long.starts_with(model),
            "the cut keeps a prefix of the value"
        );
        assert_eq!(fields[TRUNCATED], Value::Bool(true), "{fields:?}");
        assert_eq!(fields["message"], "crowded", "the message is kept");
        assert!(
            !fields.contains_key("a34"),
            "a field past the bound is dropped"
        );
        assert!(
            fields.len() <= MAX_FIELDS + 2,
            "the bound, the message and the marker: {}",
            fields.len()
        );
    }

    /// A span's fields obey the same rules as an event's: an unlisted name is redacted and a
    /// long value is cut, so a span cannot carry what an event may not.
    #[test]
    fn a_span_field_is_redacted_and_cut_like_an_event_field() {
        let long = "x".repeat(1000);
        let capture = capture_with(LevelFilter::INFO, || {
            let span = info_span!("http", prompt = "zebra-prompt", model = long.as_str());
            let _guard = span.enter();
            info!("served");
        });
        let raw = capture.text();
        assert!(!raw.contains("zebra-prompt"), "{raw}");
        let lines = capture.lines();
        let span = &lines[0]["spans"][0]["fields"];
        assert_eq!(span["prompt"], REDACTED, "{span}");
        assert_eq!(span["model"].as_str().map(str::len), Some(MAX_VALUE_BYTES));
        assert_eq!(span[TRUNCATED], Value::Bool(true), "{span}");
    }

    /// The byte bound: the event that would reach it is replaced by the one line that says the
    /// trace stopped, and nothing is built or written after it.
    #[test]
    fn the_byte_bound_ends_the_trace_with_one_line() {
        let capture = Capture::default();
        let budget = Arc::new(Budget::with_limit(600));
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(capture.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            for index in 0..50_u64 {
                info!(count = index, "tick");
            }
        });
        let lines = capture.lines();
        assert!(
            lines.len() < 50,
            "the bound stops the trace: {}",
            lines.len()
        );
        let last = lines.last().expect("a line");
        assert!(
            last["fields"]["message"]
                .as_str()
                .is_some_and(|text| text.contains("bound")),
            "{last}"
        );
        assert_eq!(last["fields"]["reason"], json!("bound"), "{last}");
        assert!(budget.stopped(), "the budget knows the trace stopped");
        assert_eq!(budget.reason(), StopReason::Bound);
        assert_eq!(
            budget.written() as usize,
            capture.text().len(),
            "every written byte is counted"
        );
        assert!(budget.written() < 600 + 256, "{}", budget.written());
        let events = lines[..lines.len() - 1]
            .iter()
            .filter(|line| line["fields"]["count"].is_u64())
            .count();
        assert_eq!(
            events,
            lines.len() - 1,
            "one stop line, the rest are events"
        );
    }

    /// Two sessions on one subscriber: every line is whole, carries only its own session's
    /// span, and the lines of one session never mix with the other's.
    #[test]
    fn two_sessions_never_share_a_line_or_a_span() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        let subscriber = subscriber_from(|name| match name {
            TRACE => Some(OsString::from("1")),
            TRACE_FILE => Some(path.clone().into_os_string()),
            _ => None,
        })
        .expect("a subscriber")
        .expect("the switch is on");
        let dispatch = tracing::dispatcher::Dispatch::new(subscriber);
        std::thread::scope(|scope| {
            for (session, base) in [("chatcmpl-a", 0_u64), ("chatcmpl-b", 1000_u64)] {
                let dispatch = dispatch.clone();
                scope.spawn(move || {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let span = info_span!("http", request_id = session);
                        let _guard = span.enter();
                        for index in 0..200_u64 {
                            info!(count = base + index, "tick");
                        }
                    });
                });
            }
        });
        let text = std::fs::read_to_string(&path).expect("the trace file");
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("a whole JSON line"))
            .collect();
        assert_eq!(lines.len(), 400, "{}", text.len());
        let mut seen = [0_u64; 2];
        for line in &lines {
            let count = line["fields"]["count"].as_u64().expect("a count");
            let session = line["spans"][0]["fields"]["request_id"]
                .as_str()
                .expect("a session");
            if count >= 1000 {
                assert_eq!(session, "chatcmpl-b", "{line}");
                seen[1] += 1;
            } else {
                assert_eq!(session, "chatcmpl-a", "{line}");
                seen[0] += 1;
            }
        }
        assert_eq!(seen, [200, 200]);
    }

    /// Eight writers reach the byte bound together on the file destination. The reservation is
    /// one atomic step, so the event lines stay inside the bound however the threads interleave,
    /// every line is whole, no event is written twice, each line carries only its own session's
    /// span, and one line says the trace stopped.
    #[test]
    fn concurrent_writers_stay_inside_the_bound_and_never_share_a_line() {
        const SESSIONS: [&str; 8] = [
            "chatcmpl-0",
            "chatcmpl-1",
            "chatcmpl-2",
            "chatcmpl-3",
            "chatcmpl-4",
            "chatcmpl-5",
            "chatcmpl-6",
            "chatcmpl-7",
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("the trace file");
        let limit = 24 * 1024_u64;
        let budget = Arc::new(Budget::with_limit(limit));
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(Sink::File(Mutex::new(file), budget.clone()))
            .finish();
        let dispatch = tracing::dispatcher::Dispatch::new(subscriber);
        std::thread::scope(|scope| {
            for (thread, session) in SESSIONS.iter().enumerate() {
                let dispatch = dispatch.clone();
                scope.spawn(move || {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let span = info_span!("http", request_id = *session);
                        let _guard = span.enter();
                        for index in 0..300_u64 {
                            info!(count = thread as u64 * 1000 + index, "tick");
                        }
                    });
                });
            }
        });
        let text = std::fs::read_to_string(&path).expect("the trace file");
        let mut seen = std::collections::HashSet::new();
        let mut event_bytes = 0_usize;
        let mut stops = 0_usize;
        for raw in text.lines() {
            let line: Value = serde_json::from_str(raw).expect("a whole JSON line");
            if line["target"] == "fifi::trace" {
                stops += 1;
                let counted = line["fields"]["bytes"].as_u64().expect("the counted bytes");
                assert!(counted < limit, "{line}");
                assert_eq!(line["fields"]["reason"], json!("bound"), "{line}");
                continue;
            }
            let count = line["fields"]["count"].as_u64().expect("a count");
            assert!(seen.insert(count), "an event written twice: {count}");
            let session = line["spans"][0]["fields"]["request_id"]
                .as_str()
                .expect("a session");
            assert_eq!(session, SESSIONS[(count / 1000) as usize], "{line}");
            event_bytes += raw.len() + 1;
        }
        assert_eq!(
            stops,
            1,
            "one line says the trace stopped: {} bytes",
            text.len()
        );
        assert!(
            seen.len() < SESSIONS.len() * 300,
            "the bound stopped the trace: {}",
            seen.len()
        );
        assert!(
            (event_bytes as u64) < limit,
            "the event lines stay inside the bound: {event_bytes} of {limit}"
        );
        assert_eq!(
            budget.written() as usize,
            text.len(),
            "every written byte is counted"
        );
        assert!(budget.stopped(), "the budget knows the trace stopped");
    }

    /// A destination that refuses every write and counts the attempts.
    #[derive(Clone)]
    struct Refusing {
        attempts: Arc<Mutex<usize>>,
        budget: Arc<Budget>,
    }

    impl<'a> MakeWriter<'a> for Refusing {
        type Writer = Accounted<RefusingWriter>;

        fn make_writer(&'a self) -> Self::Writer {
            Accounted {
                inner: RefusingWriter(self.attempts.clone()),
                budget: self.budget.clone(),
            }
        }
    }

    struct RefusingWriter(Arc<Mutex<usize>>);

    impl io::Write for RefusingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            Err(io::Error::other("refused"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A failed write: the line's reservation goes back, the trace stops, the stop line is
    /// attempted once, and the events after it cost no write at all.
    #[test]
    fn a_failed_write_releases_its_reservation_and_stops_the_trace() {
        let budget = Arc::new(Budget::with_limit(1_000_000));
        let attempts = Refusing {
            attempts: Arc::new(Mutex::new(0)),
            budget: budget.clone(),
        };
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(attempts.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            for index in 0..5_u64 {
                info!(count = index, "tick");
            }
        });
        assert_eq!(
            budget.written(),
            0,
            "a line that was not written is not counted"
        );
        assert!(budget.stopped(), "a failing destination ends the trace");
        assert_eq!(budget.reason(), StopReason::WriteRefused);
        assert_eq!(
            *attempts
                .attempts
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            2,
            "one refused event and one refused stop line; the rest cost nothing"
        );
    }

    /// A destination that accepts a few lines and then refuses: the count is the bytes it kept,
    /// including when the line it refuses is the stop line.
    #[test]
    fn a_refused_stop_line_is_not_counted() {
        struct Accepts {
            state: Arc<Mutex<(Vec<u8>, usize)>>,
            budget: Arc<Budget>,
        }

        impl<'a> MakeWriter<'a> for Accepts {
            type Writer = Accounted<AcceptsWriter>;

            fn make_writer(&'a self) -> Self::Writer {
                Accounted {
                    inner: AcceptsWriter(self.state.clone()),
                    budget: self.budget.clone(),
                }
            }
        }

        struct AcceptsWriter(Arc<Mutex<(Vec<u8>, usize)>>);

        impl io::Write for AcceptsWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                state.1 += 1;
                if state.1 > 2 {
                    return Err(io::Error::other("full"));
                }
                state.0.extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let state = Arc::new(Mutex::new((Vec::new(), 0usize)));
        let budget = Arc::new(Budget::with_limit(1_000_000));
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(Accepts {
                state: state.clone(),
                budget: budget.clone(),
            })
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            for index in 0..50_u64 {
                info!(count = index, "tick");
            }
        });
        let kept = state.lock().unwrap_or_else(PoisonError::into_inner).0.len() as u64;
        assert!(kept > 0, "the first lines were accepted");
        assert_eq!(
            budget.written(),
            kept,
            "every counted byte is a byte on the destination"
        );
        assert!(budget.stopped());
        assert_eq!(budget.reason(), StopReason::WriteRefused);
    }

    /// An allowlisted field whose value panics while it is formatted ends the trace and never
    /// reaches the caller.
    #[test]
    fn a_panicking_value_ends_the_trace_and_not_the_caller() {
        struct Explodes;

        impl fmt::Debug for Explodes {
            fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
                panic!("this value cannot be formatted")
            }
        }

        let capture = Capture::default();
        let budget = Arc::new(Budget::with_limit(1_000_000));
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(capture.clone())
            .finish();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracing::subscriber::with_default(subscriber, || {
                info!(count = ?Explodes, "a value that cannot be formatted");
                info!(count = 1_u64, "after");
            });
        }));
        assert!(outcome.is_ok(), "the panic does not reach the caller");
        assert!(budget.stopped(), "the trace ended");
        assert_eq!(budget.reason(), StopReason::FormatterPanic);
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "the stop line only: {lines:?}");
        assert_eq!(
            lines[0]["fields"]["reason"],
            json!("formatter_panic"),
            "{lines:?}"
        );
        assert_eq!(budget.written() as usize, capture.text().len());
    }

    /// A field whose name is not on the allowlist is redacted without its value ever being
    /// formatted.
    #[test]
    fn a_redacted_field_is_never_formatted() {
        struct Loud(Arc<AtomicBool>);

        impl fmt::Debug for Loud {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.store(true, Ordering::SeqCst);
                write!(f, "loud")
            }
        }

        let formatted = Arc::new(AtomicBool::new(false));
        let capture = capture_with(LevelFilter::INFO, || {
            info!(
                secret = ?Loud(formatted.clone()),
                "a field off the allowlist"
            );
        });
        assert!(
            !formatted.load(Ordering::SeqCst),
            "the value of a redacted field is never formatted"
        );
        assert_eq!(capture.lines()[0]["fields"]["secret"], json!("[redacted]"));
    }

    /// A session that opens and closes without an event leaves no reservation and no bytes.
    #[test]
    fn a_session_that_ends_without_an_event_leaves_nothing_behind() {
        let capture = Capture::default();
        let budget = Arc::new(Budget::with_limit(1_000_000));
        let subscriber = tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(LevelFilter::INFO)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine {
                budget: budget.clone(),
            })
            .with_writer(capture.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let span = info_span!("job", request_id = "r-1");
            let _entered = span.enter();
        });
        assert_eq!(budget.written(), 0);
        assert!(capture.text().is_empty());
        assert!(!budget.stopped());
    }
}
