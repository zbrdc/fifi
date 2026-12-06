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
//! The switch is read once, when the process starts. With no subscriber installed every
//! `tracing` callsite is disabled, so the off path costs one atomic load per site.

use crate::env_switch::parse_bool_word;
use serde_json::{Map, Value, json};
use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
use std::io;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use tracing::field::{Field, Visit};
use tracing::level_filters::LevelFilter;
use tracing::{Event, Subscriber};
use tracing_subscriber::field::RecordFields;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, Writer};
use tracing_subscriber::fmt::{FmtContext, FormattedFields, MakeWriter};
use tracing_subscriber::registry::LookupSpan;

/// The switch: `1`, `true` or `on` installs the subscriber; anything else keeps it off.
pub(crate) const TRACE: &str = "FIFI_TRACE";
/// The level: `error`, `warn`, `info`, `debug` or `trace`; `info` otherwise.
pub(crate) const TRACE_LEVEL: &str = "FIFI_TRACE_LEVEL";
/// The destination: a file opened for append; standard error when unset.
pub(crate) const TRACE_FILE: &str = "FIFI_TRACE_FILE";

/// The `kind` of every trace line. A request-log line has none.
const KIND: &str = "fifi.trace";

/// What a field whose name is not on the allowlist is written as.
const REDACTED: &str = "[redacted]";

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

/// The destination: standard error when unset, and a file opened for append otherwise. A path
/// that cannot be opened is an error, so tracing stays off instead of writing somewhere the
/// operator did not name.
fn sink_from(value: Option<&OsStr>) -> Result<Sink, String> {
    let Some(raw) = value else {
        return Ok(Sink::Stderr);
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
    let sink = sink_from(env(TRACE_FILE).as_deref())?;
    Ok(Some(
        tracing_subscriber::fmt::Subscriber::builder()
            .with_max_level(level)
            .fmt_fields(JsonSpanFields)
            .event_format(JsonLine)
            .with_writer(sink)
            .finish(),
    ))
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

/// Where the lines go. One writer per event, under one lock for a file, so two events never
/// interleave inside a line.
enum Sink {
    Stderr,
    File(Mutex<std::fs::File>),
}

impl<'a> MakeWriter<'a> for Sink {
    type Writer = SinkWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        match self {
            Sink::Stderr => SinkWriter::Stderr,
            Sink::File(file) => {
                SinkWriter::File(file.lock().unwrap_or_else(PoisonError::into_inner))
            }
        }
    }
}

enum SinkWriter<'a> {
    Stderr,
    File(MutexGuard<'a, std::fs::File>),
}

impl io::Write for SinkWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            SinkWriter::Stderr => io::stderr().write(buf),
            SinkWriter::File(file) => file.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            SinkWriter::Stderr => io::stderr().flush(),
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
        fields.record(&mut FieldVisitor(&mut map));
        write!(writer, "{}", Value::Object(map))
    }

    fn add_fields(
        &self,
        current: &'writer mut FormattedFields<Self>,
        fields: &tracing::span::Record<'_>,
    ) -> fmt::Result {
        let mut map =
            serde_json::from_str::<Map<String, Value>>(&current.fields).unwrap_or_default();
        fields.record(&mut FieldVisitor(&mut map));
        current.fields.clear();
        write!(current.fields, "{}", Value::Object(map))
    }
}

/// The event line: one JSON object with a fixed key set. `request_id` appears only under
/// `spans`, never at the top level, so a reader that selects request-log lines by that key
/// keeps selecting only request-log lines.
struct JsonLine;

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
        let mut fields = Map::new();
        event.record(&mut FieldVisitor(&mut fields));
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
        writeln!(out, "{line}")
    }
}

/// The visitor every event and span field passes through: an allowlisted name keeps its value,
/// any other name is redacted. The message is the diagnostic text and is kept; the rule is
/// that no message interpolates a prompt, a reply, a key or a header value.
struct FieldVisitor<'a>(&'a mut Map<String, Value>);

impl FieldVisitor<'_> {
    fn put(&mut self, field: &Field, value: Value) {
        let name = field.name();
        let value = if name == "message" || FIELD_ALLOWLIST.contains(&name) {
            value
        } else {
            Value::String(REDACTED.to_string())
        };
        self.0.insert(name.to_string(), value);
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
            .event_format(JsonLine)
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
                .output()
                .expect("spawn the install child");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "the install child failed: {stderr}"
            );
            for name in [TRACE, TRACE_LEVEL, TRACE_FILE] {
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
}
