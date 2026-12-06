//! Opt-in structured diagnostics for `enginesrv`: levels, timestamps, spans and request
//! correlation, off unless `FIFI_TRACE` says on.
//!
//! Rules: the request log's rule (`super::reqlog`) — counts, timings, codes, names and clocks
//! only, never prompt text, reply text, a key or a header value. A field whose name is not on
//! [`FIELD_ALLOWLIST`] is written as `"[redacted]"`, so an event a later slice adds cannot leak
//! by accident. A line is one JSON object on standard error or in `FIFI_TRACE_FILE`. It never
//! goes to standard output, whose first line is the listening banner, and it never carries a
//! top-level `request_id`, which is what tells a request-log line from a trace line.
//!
//! When it is on, a line is bounded: a value is cut at [`MAX_VALUE_BYTES`], an object carries
//! at most [`MAX_FIELDS`] fields, and one process writes at most [`MAX_TRACE_BYTES`] before
//! the one line that says the trace stopped. [`TRACE_TARGET`] narrows what is traced to the
//! module paths it names, and a line is written with one call, so two sessions never share a
//! line or a span.
//!
//! The switch is read once, when the process starts. With no subscriber installed every
//! `tracing` callsite is disabled, so the off path costs one atomic load per site.

use crate::env_switch::parse_bool_word;
use serde_json::{Map, Value, json};
use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// The switch: `1`, `true` or `on` installs the subscriber; anything else keeps it off.
pub(crate) const TRACE: &str = "FIFI_TRACE";
/// The level: `error`, `warn`, `info`, `debug` or `trace`; `info` otherwise.
pub(crate) const TRACE_LEVEL: &str = "FIFI_TRACE_LEVEL";
/// The destination: a file opened for append; standard error when unset.
pub(crate) const TRACE_FILE: &str = "FIFI_TRACE_FILE";
/// The targets: a comma-separated list of module paths; every target when unset.
pub(crate) const TRACE_TARGET: &str = "FIFI_TRACE_TARGET";

/// The `kind` of every trace line. A request-log line has none.
const KIND: &str = "fifi.trace";

/// What a field whose name is not on the allowlist is written as.
const REDACTED: &str = "[redacted]";

/// The key an object carries when a bound cut a value or dropped a field, so a reader never
/// mistakes a part for the whole. It is written after the caller's fields, so no field of
/// that name can hide it.
const TRUNCATED: &str = "[truncated]";

/// The longest a field value may be, in bytes; a longer one is cut at a character boundary.
const MAX_VALUE_BYTES: usize = 256;

/// The most fields one object — an event's or a span's — may carry; a later one is dropped,
/// except the message, which is the diagnostic text itself.
const MAX_FIELDS: usize = 32;

/// The most one process writes, in bytes, on any destination, before the one line that says
/// the trace stopped. A diagnostic must not be able to fill a disk or a captured stream.
const MAX_TRACE_BYTES: u64 = 64 * 1024 * 1024;

/// The field names a line may carry. A name is here only when its value is a count, a
/// duration, a code, an identifier or a name the engine itself authors; every other name is
/// redacted, so a prompt, a reply, a key, a header value or a token id cannot reach a line
/// under a name this list does not know.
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
    "slots",
    "cells",
    "count",
    "pieces",
    // Timings.
    "elapsed_ms",
    "queue_wait_ms",
    "prefill_ms",
    "time_to_first_token_ms",
    "decode_tokens_per_second",
    "ms",
    "ns",
    "secs",
];

/// The polarity of the switch: absent is off, an explicit enable word is on, and every other
/// value is off with the reason a line names. A rollback can never silently fail.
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

/// The level of the switch: `info` when unset, and `info` with a reason for a value that is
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

/// The targets of the switch: every target when unset, and a list of module paths otherwise.
/// An entry selects itself and the paths under it at a `::` boundary, so `server` selects
/// `server` and `server::router` and never `serverless`. An entry that is empty or carries
/// white space is an error: a filter that cannot be read must not widen the trace to
/// everything.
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

/// The destination: standard error when unset, and a file opened for append otherwise. A path
/// that cannot be opened is an error, so tracing stays off instead of writing somewhere the
/// operator did not name.
fn sink_from(value: Option<&OsStr>) -> Result<Sink, String> {
    let Some(raw) = value else {
        return Ok(Sink::Stderr(Mutex::new(io::stderr())));
    };
    let path = std::path::Path::new(raw);
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map(|file| Sink::File(Mutex::new(file)))
        .map_err(|error| {
            format!(
                "{TRACE_FILE}: cannot open {}: {error}; tracing stays off",
                path.display()
            )
        })
}

/// The subscriber the environment asks for: `None` when the switch is off.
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
    let sink = sink_from(env(TRACE_FILE).as_deref())?;
    // One filter decides level and target together, once per callsite: the `tracing` core
    // caches the verdict, so a call site that is filtered out costs one atomic load.
    let layer = tracing_subscriber::fmt::layer()
        .fmt_fields(JsonSpanFields)
        .event_format(JsonLine::default())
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
pub(crate) fn install_from_env() {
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

/// What one process has written and whether it has stopped. The formatter asks before it
/// builds a line, so a stopped trace costs no allocation and no formatting, and it counts
/// what it writes, so the bound holds on any destination.
struct Budget {
    written: AtomicU64,
    stopped: AtomicBool,
    announced: AtomicBool,
    limit: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self::with_limit(MAX_TRACE_BYTES)
    }
}

impl Budget {
    /// A budget of `limit` bytes; a process uses [`MAX_TRACE_BYTES`].
    fn with_limit(limit: u64) -> Self {
        Self {
            written: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
            announced: AtomicBool::new(false),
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

    /// Whether a line of `bytes` more would reach the bound.
    fn would_exceed(&self, bytes: usize) -> bool {
        self.written().saturating_add(bytes as u64) >= self.limit
    }

    /// Stops the trace.
    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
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

/// Where the lines go. One writer per event, under one lock on either destination, so two
/// events never interleave inside a line: a line of one session is never cut by a line of
/// another.
enum Sink {
    Stderr(Mutex<io::Stderr>),
    File(Mutex<std::fs::File>),
}

impl<'a> MakeWriter<'a> for Sink {
    type Writer = SinkWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        match self {
            Sink::Stderr(stream) => {
                SinkWriter::Stderr(stream.lock().unwrap_or_else(PoisonError::into_inner))
            }
            Sink::File(file) => {
                SinkWriter::File(file.lock().unwrap_or_else(PoisonError::into_inner))
            }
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

/// The span fields, as one JSON object. The subscriber keeps a span's formatted fields in a
/// string, so a second recording merges into the first object instead of appending a second
/// one the way the trait's default does.
struct JsonSpanFields;

impl<'writer> FormatFields<'writer> for JsonSpanFields {
    fn format_fields<R: RecordFields>(
        &self,
        mut writer: Writer<'writer>,
        fields: R,
    ) -> fmt::Result {
        let mut map = Map::new();
        let mut visitor = FieldVisitor::new(&mut map);
        fields.record(&mut visitor);
        visitor.finish();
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
        fields.record(&mut visitor);
        visitor.finish();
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
    /// The one line that says the trace stopped.
    fn stop_line(&self) -> String {
        let line = json!({
            "kind": KIND,
            "ts_ms": unix_millis(),
            "level": "warn",
            "target": "fifi::trace",
            "spans": [],
            "fields": {
                "message": "the trace byte bound was reached; no further event is written",
                "bytes": self.budget.written(),
            },
        });
        format!("{line}\n")
    }

    /// Writes the one line that says the trace stopped, counted like any other line.
    fn write_stop_line(&self, out: &mut Writer<'_>) -> fmt::Result {
        let text = self.stop_line();
        self.budget.add(text.len());
        out.write_str(&text)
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
        let text = format!("{line}\n");
        if self.budget.would_exceed(text.len()) {
            // The event that would reach the bound is replaced by the line that says so, so
            // nothing past the bound is ever written and the stop is never silent.
            self.budget.stop();
            if !self.budget.announce() {
                return Ok(());
            }
            return self.write_stop_line(&mut out);
        }
        self.budget.add(text.len());
        // One write per event, newline included: a line is never split across two writes.
        out.write_str(&text)
    }
}

/// The visitor every event and span field passes through: an allowlisted name keeps its value,
/// any other name is redacted, and no value or object outgrows its bound. The message is the
/// diagnostic text and is kept; the rule is that no message interpolates a prompt, a reply, a
/// key or a header value.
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

    /// Writes the marker when a bound cut something. It is written last, so no field can
    /// hide it.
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
        self.put(field, Value::String(format!("{value:?}")));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tracing::field::{Empty, display};
    use tracing::{info, info_span};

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
            "server::trace::tests::the_switch_reads_the_process_environment_in_child_processes";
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
            "server::trace::tests::install_from_env_twice_is_quiet_when_the_switch_is_absent";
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
        let list = vec!["server".to_string(), "family::mem".to_string()];
        for (target, want) in [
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
        assert!(budget.stopped(), "the budget knows the trace stopped");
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
}
