use super::{
    PromptMessage, ToolSpec,
    protocol::{ChatProtocol, ThinkingControl},
    pyjson, pystr,
};
use crate::EngError;
use minijinja::{Error, ErrorKind, Value};

/// Prefix marking a mid-list system message demoted to a user turn. The
/// marker is informational for the model, not a trust boundary: ordinary
/// user text can carry the same bytes.
const MID_SYSTEM_MARKER: &str = "[system] ";

/// Private-use characters that bracket message data the bundle must encode as ordinary text
/// (see `HistoryPolicy::data_ordinary`). They never appear in a template or in marked data.
/// `TokenizerBundle::render_prompt` strips them from the string it returns.
pub(super) const DATA_OPEN: char = '\u{E000}';
pub(super) const DATA_CLOSE: char = '\u{E001}';

/// The added-token texts of a tokenizer, grouped by first byte so one pass over a string decides
/// whether it contains any of them.
#[derive(Default)]
pub(super) struct OrdinaryData {
    by_first_byte: Vec<Vec<String>>,
    present: Vec<bool>,
}

impl OrdinaryData {
    fn new(added_tokens: Vec<String>) -> Self {
        let mut by_first_byte = vec![Vec::new(); 256];
        let mut present = vec![false; 256];
        for token in added_tokens.into_iter().filter(|token| {
            !token.is_empty() && !token.contains(DATA_OPEN) && !token.contains(DATA_CLOSE)
        }) {
            let first = token.as_bytes()[0] as usize;
            present[first] = true;
            by_first_byte[first].push(token);
        }
        Self {
            by_first_byte,
            present,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.present.iter().all(|present| !present)
    }

    /// This states whether `text` contains any added-token text. The result is
    /// false where nothing is armed.
    pub(super) fn contains(&self, text: &str) -> bool {
        !self.present.is_empty()
            && text.bytes().enumerate().any(|(index, byte)| {
                self.present[byte as usize]
                    && self.by_first_byte[byte as usize]
                        .iter()
                        .any(|token| text[index..].starts_with(token.as_str()))
            })
    }

    /// This is `text` wrapped in [`DATA_OPEN`]..[`DATA_CLOSE`] where it contains an added
    /// token and carries no marker itself, and otherwise a copy of `text`.
    fn wrapped(&self, text: &str) -> String {
        if text.contains(DATA_OPEN) || text.contains(DATA_CLOSE) || !self.contains(text) {
            text.to_owned()
        } else {
            format!("{DATA_OPEN}{text}{DATA_CLOSE}")
        }
    }
}

/// Escapes user/tool ChatML delimiters for ChatML protocols. Other protocols keep their templates.
pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
    pub(super) protocol: ChatProtocol,
    chatml_delimiters: bool,
    /// The probe decided at load that demoting mid-list system messages
    /// to marked user turns in place fixes this template.
    pub(super) demote_mid_system: bool,
    /// `ENGINESRV_THINK_REPLAY`: resent assistant reasoning reaches the
    /// template (the strip below stays off) and the template's own keep/drop
    /// rule decides which turns replay it. On by default ONLY for the pinned
    /// Qwen3.6 template bytes (the one template with an A/B).
    /// `ENGINESRV_THINK_REPLAY=0` rolls back to the pre-feature bytes.
    pub(super) think_replay: bool,
    /// `ENGINESRV_NOTICE_TOOLWRAP`: demoted notices that follow an assistant
    /// row render in the template's tool-response shape so its last_query_index
    /// scan keeps the tool loop's think blocks. Requires think replay. On by
    /// default with it. `=0` rolls back to plain demoted notices.
    pub(super) notice_toolwrap: bool,
    /// Remaps `reasoning_effort` to `reasoning_strength` for Muse Glimmer 1.0 templates.
    uses_reasoning_strength: bool,
    /// The added-token texts of the loaded tokenizer for a protocol whose data is ordinary
    /// (`HistoryPolicy::data_ordinary`), and empty otherwise. A render wraps data that
    /// contains one of them in [`DATA_OPEN`]..[`DATA_CLOSE`].
    ordinary_data: OrdinaryData,
}

/// The instructions one render of a chat template may execute. A real template needs a few
/// thousand per message. The bound ends a template that loops over huge ranges, which a GGUF
/// header can carry from any publisher.
const RENDER_FUEL: u64 = 20_000_000;

impl ChatTemplate {
    #[cfg(test)]
    pub(crate) fn from_str(source: &str) -> Result<Self, EngError> {
        Self::for_protocol(source, ChatProtocol::GENERIC)
    }

    pub(crate) fn for_protocol(source: &str, protocol: ChatProtocol) -> Result<Self, EngError> {
        Self::build(source, protocol, true)
    }

    /// The same template without the load line, for a probe that renders it once.
    pub(crate) fn probe(source: &str) -> Result<Self, EngError> {
        Self::build(source, ChatProtocol::GENERIC, false)
    }

    fn build(source: &str, protocol: ChatProtocol, announce: bool) -> Result<Self, EngError> {
        let mut env = minijinja::Environment::new();
        env.set_fuel(Some(RENDER_FUEL));
        // The reference renders with trim_blocks and lstrip_blocks enabled.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_global("raise_exception", Value::from_function(raise_exception));
        env.add_global("strftime_now", Value::from_function(strftime_now));
        env.add_filter("tojson", pyjson::tojson_filter);
        env.add_filter("trim", pystr::trim_filter);
        env.set_unknown_method_callback(unknown_method);
        // The engine loads one template per process. The owned source keeps the
        // environment free of lifetimes without leaking the bytes.
        let normalized = normalize_newlines(source);
        let template = without_generation_tags(&normalized);
        env.add_template_owned("chat", template).map_err(|error| {
            EngError::Checkpoint(format!("chat_template.jinja syntax error: {error}"))
        })?;
        let demote_mid_system = demotion_fixes_mid_system(&env);
        // Only the pinned Qwen3.6 template is eligible for the replay
        // default: it is the one template with an A/B. Other templates that
        // also pass the demotion probe (Flash-Next does) carry different
        // keep/drop rules — e.g. `preserve_thinking` undefined replays ALL
        // resent reasoning — and stay off until each has its own evidence.
        let replay_eligible = Self::replay_eligible(source);
        let replay_env_set = std::env::var_os("ENGINESRV_THINK_REPLAY").is_some();
        let (think_replay, notice_toolwrap) = Self::resolve_replay_flags(
            demote_mid_system && replay_eligible,
            Self::env_allows("ENGINESRV_THINK_REPLAY"),
            Self::env_allows("ENGINESRV_NOTICE_TOOLWRAP"),
        );
        if announce && (think_replay || replay_env_set) && !cfg!(test) {
            // The one load line an operator needs to confirm a rollback.
            eprintln!(
                "chat template: think replay {}, notice wrap {}{}",
                on_off(think_replay),
                on_off(notice_toolwrap),
                if replay_eligible {
                    ""
                } else {
                    " (template not replay-eligible)"
                },
            );
        }
        let uses_reasoning_strength = protocol.name == "muse_glimmer"
            && normalized.contains("reasoning_strength")
            && !normalized.contains("reasoning_effort");
        Ok(Self {
            env,
            protocol,
            chatml_delimiters: source.contains("<|im_start|>") && source.contains("<|im_end|>"),
            demote_mid_system,
            think_replay,
            notice_toolwrap,
            uses_reasoning_strength,
            ordinary_data: OrdinaryData::default(),
        })
    }

    /// Arms ordinary data for this template: every render marks message data that contains
    /// one of `added_tokens`. The bundle calls it at load for a protocol whose data is ordinary.
    pub(crate) fn mark_ordinary_data(&mut self, added_tokens: Vec<String>) {
        self.ordinary_data = OrdinaryData::new(added_tokens);
    }

    /// Whether any data of `message` would be marked by a render. The warm encoder refuses
    /// such a turn: its delta encodes bypass the marked-span split.
    pub(super) fn carries_ordinary_data(&self, message: &PromptMessage) -> bool {
        self.ordinary_data
            .contains(message.content.as_deref().unwrap_or(""))
            || self
                .ordinary_data
                .contains(message.reasoning_content.as_deref().unwrap_or(""))
            || message.tool_calls.iter().any(|call| {
                self.ordinary_data.contains(&call.name)
                    || self.ordinary_data.contains(&call.arguments)
            })
    }

    /// The messages with every data string that contains an added token wrapped in
    /// [`DATA_OPEN`]..[`DATA_CLOSE`]. The result is `None` where no message qualifies, so
    /// the common render borrows its messages.
    fn marked_messages(&self, msgs: &[PromptMessage]) -> Option<Vec<PromptMessage>> {
        if self.ordinary_data.is_empty()
            || !msgs
                .iter()
                .any(|message| self.carries_ordinary_data(message))
        {
            return None;
        }
        let mut marked = msgs.to_vec();
        for message in &mut marked {
            for text in [&mut message.content, &mut message.reasoning_content]
                .into_iter()
                .flatten()
            {
                *text = self.ordinary_data.wrapped(text);
            }
            for call in &mut message.tool_calls {
                call.name = self.ordinary_data.wrapped(&call.name);
                call.arguments = self.ordinary_data.wrapped(&call.arguments);
            }
        }
        Some(marked)
    }

    /// The replay default's eligibility: byte-exact equality with the
    /// pinned Qwen3.6 template, the one template with an A/B. Every other
    /// template — Flint, Flash-Next, synthetic — stays off until it carries
    /// its own evidence.
    pub(super) fn replay_eligible(source: &str) -> bool {
        source == include_str!("../../testdata/chat_template.jinja")
    }

    /// Pure resolution of the replay flags so the coupling is testable without
    /// touching process-global environment. Replay needs an ELIGIBLE template
    /// (the caller passes demotion AND the pinned-template eligibility check).
    /// The notice wrap rides on replay and never enables it alone.
    /// Probe-passing but ineligible templates (Flash-Next among them) stay off
    /// until each carries its own evidence.
    pub(super) fn resolve_replay_flags(
        demote_mid_system: bool,
        think_env: bool,
        wrap_env: bool,
    ) -> (bool, bool) {
        let think_replay = demote_mid_system && think_env;
        (think_replay, think_replay && wrap_env)
    }

    /// Test-only: forces both replay flags off so server-side pins do not
    /// depend on the ambient environment (the fields are private to the
    /// tokenizer tree).
    #[cfg(test)]
    pub fn force_flags_off(&mut self) {
        self.think_replay = false;
        self.notice_toolwrap = false;
    }

    /// Test-only: forces both replay flags on so config-override pins do
    /// not depend on the ambient environment or the template's own
    /// default resolution.
    #[cfg(test)]
    pub fn force_flags_on(&mut self) {
        self.think_replay = true;
        self.notice_toolwrap = true;
    }

    fn env_allows(name: &str) -> bool {
        crate::env_switch::env_allows_default_on(name)
    }

    /// The `bos_token` a template may name (`{{- bos_token }}`): the one in
    /// `tokenizer_config.json`, so the template's own BOS placement holds.
    pub(super) fn set_bos_token(&mut self, token: &str) {
        self.env.add_global("bos_token", token.to_owned());
    }

    pub fn render(
        &self,
        msgs: &[PromptMessage],
        tools: &[ToolSpec],
        thinking: impl Into<ThinkingControl>,
    ) -> Result<String, EngError> {
        self.render_with(msgs, tools, thinking.into(), true)
    }

    /// For a template that appends its generation prompt, this is the text up
    /// to the last message boundary.
    pub fn render_without_generation_prompt(
        &self,
        msgs: &[PromptMessage],
        tools: &[ToolSpec],
        thinking: impl Into<ThinkingControl>,
    ) -> Result<String, EngError> {
        self.render_with(msgs, tools, thinking.into(), false)
    }

    /// Renders without a generation prompt, with each tool call also given in the OpenAI shape
    /// (`function` holding `name` and `arguments`) that some templates read. This render is
    /// for probing a template's own markers. Serving renders through [`Self::render`].
    pub(crate) fn render_openai_calls(
        &self,
        msgs: &[PromptMessage],
        tools: &[ToolSpec],
        thinking: impl Into<ThinkingControl>,
    ) -> Result<String, EngError> {
        self.render_inner(msgs, tools, thinking.into(), false, true)
    }

    /// Load-time behavioral probe helper used by [`ChatProtocol::validate_loaded`] to check
    /// whether a model-controlled template ignores `enable_thinking`.
    pub(super) fn render_load_probe(
        &self,
        msgs: &[PromptMessage],
        force_enable_thinking: Option<bool>,
    ) -> Result<String, EngError> {
        let mut context = serde_json::Map::new();
        context.insert("messages".to_string(), message_context(msgs, false)?);
        context.insert("tools".to_string(), serde_json::json!([]));
        context.insert("add_generation_prompt".to_string(), serde_json::json!(true));
        if let Some(flag) = force_enable_thinking {
            context.insert("enable_thinking".to_string(), serde_json::json!(flag));
        }
        let template = self.env.get_template("chat").map_err(render_defect)?;
        template
            .render(Value::from_serialize(serde_json::Value::Object(context)))
            .map_err(render_error)
    }

    fn render_with(
        &self,
        msgs: &[PromptMessage],
        tools: &[ToolSpec],
        control: ThinkingControl,
        generation_prompt: bool,
    ) -> Result<String, EngError> {
        self.render_inner(msgs, tools, control, generation_prompt, false)
    }

    fn render_inner(
        &self,
        msgs: &[PromptMessage],
        tools: &[ToolSpec],
        control: ThinkingControl,
        generation_prompt: bool,
        openai_calls: bool,
    ) -> Result<String, EngError> {
        if msgs.is_empty() {
            return Err(EngError::BadRequest("message list is empty".to_string()));
        }
        let marked = self.marked_messages(msgs);
        let context = build_context(
            marked.as_deref().unwrap_or(msgs),
            tools,
            control,
            generation_prompt,
            openai_calls,
            self,
        )?;
        let template = self.env.get_template("chat").map_err(render_defect)?;
        template.render(context).map_err(render_error)
    }
}

/// Training-oriented chat templates mark the assistant span with `{% generation %}` and
/// `{% endgeneration %}`, a tag outside the base template language that renders nothing. The tags become an
/// always-true `if` block so the dash and whitespace controls of the tag keep their effect.
fn without_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find("{%") {
        let (before, tag_and_after) = rest.split_at(open);
        out.push_str(before);
        let Some(close) = tag_and_after.find("%}") else {
            out.push_str(tag_and_after);
            return out;
        };
        let tag = &tag_and_after[..close + 2];
        let inner = &tag[2..tag.len() - 2];
        let name = inner.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        let replacement = match name {
            "generation" => Some(("generation", "if true")),
            "endgeneration" => Some(("endgeneration", "endif")),
            _ => None,
        };
        match replacement {
            Some((word, with)) => out.push_str(&tag.replacen(word, with, 1)),
            None => out.push_str(tag),
        }
        rest = &tag_and_after[close + 2..];
    }
    out.push_str(rest);
    out
}

// Jinja turns every newline sequence in template text into "\n".
fn normalize_newlines(source: &str) -> String {
    source.replace("\r\n", "\n").replace('\r', "\n")
}

/// Two probe renders at load decide whether demoting a mid-list system message
/// to a marked user turn fixes this template. The template itself must reject
/// [user, system, user], and the demoted candidate [user, user, user], with the
/// marked row in place, must render successfully. Demotion is enabled only
/// where the rewrite makes the rejected shape render. Templates rejecting the
/// probe for an unrelated reason (a required leading system message,
/// user/assistant alternation that skips system rows) therefore reject the
/// demoted candidate too. Such templates stay untouched. Known limit: a
/// template that requires a leading system message and also rejects mid-list
/// ones stays off — no pinned template does both.
fn demotion_fixes_mid_system(env: &minijinja::Environment<'static>) -> bool {
    let demoted = format!("{MID_SYSTEM_MARKER}b");
    probe_raises(env, &[("user", "a"), ("system", "b"), ("user", "c")])
        && probe_renders(env, &[("user", "a"), ("user", &demoted), ("user", "c")])
}

fn probe_raises(env: &minijinja::Environment<'static>, rows: &[(&str, &str)]) -> bool {
    matches!(probe_render(env, rows), Err(error) if is_template_raise(&error))
}

fn probe_renders(env: &minijinja::Environment<'static>, rows: &[(&str, &str)]) -> bool {
    probe_render(env, rows).is_ok()
}

fn probe_render(env: &minijinja::Environment<'static>, rows: &[(&str, &str)]) -> Result<(), Error> {
    let messages: Vec<_> = rows
        .iter()
        .map(|(role, content)| {
            serde_json::json!({
                "role": role,
                "content": content,
                "name": null,
                "tool_call_id": null,
                "tool_calls": [],
            })
        })
        .collect();
    let context = serde_json::json!({
        "messages": messages,
        "tools": [],
        "add_generation_prompt": false,
    });
    let template = env.get_template("chat")?;
    template.render(Value::from_serialize(context)).map(|_| ())
}

// Marks an error that `raise_exception` produced. The template author chose to
// reject this request, so the cause is the request. Every other render error is
// a template or engine defect.
#[derive(Debug)]
struct TemplateRaised;

impl std::fmt::Display for TemplateRaised {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("raised by raise_exception")
    }
}

impl std::error::Error for TemplateRaised {}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message).with_source(TemplateRaised))
}

/// The `strftime_now` template global reference chat templates call (for example Muse
/// Glimmer's `Current date:` line): formats the current UTC time with the common directives.
fn strftime_now(format: String) -> Result<String, Error> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    Ok(format_strftime(&format, secs))
}

fn format_strftime(format: &str, secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let time = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (time / 3600, (time % 3600) / 60, time % 60);
    let mut out = String::with_capacity(format.len() + 8);
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{year:04}")),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

fn is_template_raise(error: &Error) -> bool {
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        if cause.is::<TemplateRaised>() {
            return true;
        }
        source = cause.source();
    }
    false
}

fn unknown_method(
    state: &minijinja::State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if value.kind() == minijinja::value::ValueKind::Map && method == "items" {
        let _: () = minijinja::value::from_args(args)?;
        return state.apply_filter("items", std::slice::from_ref(value));
    }
    if value.kind() == minijinja::value::ValueKind::Map && method == "get" {
        // Python dict.get shape, but a missing key with no default yields
        // undefined, not Python's None, on purpose: the Bolt template's falsy
        // chains treat undefined and None alike, and `is undefined` stays
        // distinguishable from `is none`.
        let (key, default): (Value, Option<Value>) = minijinja::value::from_args(args)?;
        let found = value.get_item(&key)?;
        if found.is_undefined() {
            return Ok(default.unwrap_or(Value::UNDEFINED));
        }
        return Ok(found);
    }
    let Some(text) = value.as_str() else {
        return Err(unknown_name(method));
    };
    pystr::call(text, method, args).unwrap_or_else(|| Err(unknown_name(method)))
}

fn on_off(flag: bool) -> &'static str {
    if flag { "on" } else { "off" }
}

fn unknown_name(method: &str) -> Error {
    Error::new(
        ErrorKind::UnknownMethod,
        format!("unknown template method {method}"),
    )
}

fn build_context(
    msgs: &[PromptMessage],
    tools: &[ToolSpec],
    control: ThinkingControl,
    generation_prompt: bool,
    openai_calls: bool,
    template: &ChatTemplate,
) -> Result<Value, EngError> {
    let history = template.protocol.history;
    if !history.allow_tools
        && (!tools.is_empty()
            || msgs
                .iter()
                .any(|msg| !msg.tool_calls.is_empty() || matches!(msg.role, super::Role::Tool)))
    {
        return Err(EngError::BadRequest(format!(
            "{} protocol does not accept tool definitions or tool messages",
            template.protocol.name
        )));
    }
    let mut context = serde_json::Map::new();
    let mut messages = message_context(msgs, openai_calls || history.openai_tool_call_shape)?;
    let rows = messages
        .as_array_mut()
        .expect("message_context returns an array");
    let strip_reasoning = history.strip_reasoning_unless_replay && !template.think_replay;
    normalize_message_rows(rows, history.developer_as_system, strip_reasoning);
    if template.demote_mid_system {
        demote_mid_system_rows(rows, template.notice_toolwrap);
    }
    if history.escape_chatml && template.chatml_delimiters {
        escape_chatml_rows(rows);
    }
    context.insert("messages".to_string(), messages);
    context.insert("tools".to_string(), to_value(tools, "tools")?);
    context.insert(
        "add_generation_prompt".to_string(),
        serde_json::json!(generation_prompt),
    );
    template.protocol.apply_thinking(control, &mut context)?;
    if template.uses_reasoning_strength
        && let Some(effort) = context.remove("reasoning_effort")
    {
        context.insert("reasoning_strength".to_string(), effort);
    }
    Ok(Value::from_serialize(serde_json::Value::Object(context)))
}

fn normalize_message_rows(
    rows: &mut [serde_json::Value],
    developer_as_system: bool,
    strip_reasoning: bool,
) {
    if !developer_as_system && !strip_reasoning {
        return;
    }
    for row in rows {
        if developer_as_system && row["role"] == "developer" {
            row["role"] = serde_json::json!("system");
        }
        if strip_reasoning {
            row.as_object_mut()
                .expect("message row")
                .remove("reasoning_content");
        }
    }
}

fn demote_mid_system_rows(rows: &mut [serde_json::Value], notice_toolwrap: bool) {
    // Some templates (the real Qwen3.6 one among them) reject a system
    // message that is not first — and Claude Code injects its environment
    // and token-budget notices exactly there. Demote in place to a marked
    // user turn. The rendered prefix stays byte-identical across turns
    // while the demoted rows stay in history with unchanged content. The
    // one break: appending a demoted row to a request that left a tool
    // loop open (assistant rows after its last user-role row) moves the
    // Qwen template's last_query_index onto the new row, and those
    // assistants re-render without their think wrapper — the same thing
    // a new real user query does there — so the prefix cache falls back
    // to an earlier boundary. Claude Code ends every request with a
    // system row (environment context on turn 1, its token-budget
    // notice after), so no assistant ever sits after its last user-role
    // row and the stable shape holds.
    let mut demoted: Vec<usize> = Vec::new();
    for (index, row) in rows.iter_mut().enumerate() {
        if index > 0 && row["role"] == "system" {
            row["role"] = serde_json::json!("user");
            row["content"] = serde_json::Value::String(match row["content"].as_str() {
                Some(text) => format!("{MID_SYSTEM_MARKER}{text}"),
                // A system row without text still renders as a marked,
                // visibly empty user turn.
                None => MID_SYSTEM_MARKER.trim_end().to_string(),
            });
            demoted.push(index);
        }
    }
    if !notice_toolwrap {
        return;
    }
    // The pinned template keeps an assistant turn's think block only
    // while the turn sits after its `last_query_index` — the last
    // user row that is not a tool response. Demoted notices are user
    // rows, so un-wrapped they move that index past the tool-loop
    // assistants and the resent turns lose the think block the engine
    // decoded — the mid-session prefix loss the n9 dogfood session
    // showed as full re-prefills. Wrapping a notice that follows an
    // assistant row in the template's own tool-response shape keeps
    // the scan at the real user query. The rule is position-stable:
    // once an assistant row precedes the notice, every later request
    // wraps it the same way, so the rendered prefix still extends
    // byte-for-byte. Rollback: ENGINESRV_NOTICE_TOOLWRAP=0.
    // Wrap only rows the demotion loop actually demoted, never
    // user text that merely begins with the marker: a user string
    // that happens to start with it is untrusted content, not a
    // notice the server produced.
    let mut saw_assistant = false;
    for (index, row) in rows.iter_mut().enumerate() {
        if row["role"] == "assistant" {
            saw_assistant = true;
        } else if saw_assistant && demoted.contains(&index) {
            let text = row["content"].as_str().expect("demoted rows carry text");
            row["content"] =
                serde_json::Value::String(format!("<tool_response>\n{text}\n</tool_response>"));
        }
    }
}

fn escape_chatml_rows(rows: &mut [serde_json::Value]) {
    for row in rows {
        if matches!(row["role"].as_str(), Some("user" | "tool"))
            && let Some(text) = row["content"].as_str()
        {
            // Escape untrusted delimiters without touching trusted template headers.
            row["content"] = serde_json::Value::String(
                text.replace("<|im_start|>", "&lt;|im_start|&gt;")
                    .replace("<|im_end|>", "&lt;|im_end|&gt;")
                    .replace("<|endoftext|>", "&lt;|endoftext|&gt;"),
            );
        }
    }
}

fn message_context(
    msgs: &[PromptMessage],
    openai_calls: bool,
) -> Result<serde_json::Value, EngError> {
    let mut messages = to_value(msgs, "messages")?;
    let rows = messages
        .as_array_mut()
        .ok_or_else(|| EngError::Checkpoint("messages template context failed".to_string()))?;
    for row in rows {
        let Some(calls) = row
            .get_mut("tool_calls")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for call in calls {
            let text = call
                .get("arguments")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    EngError::BadRequest("tool call arguments must be JSON text".to_string())
                })?;
            let parsed: serde_json::Value = serde_json::from_str(text).map_err(|error| {
                EngError::BadRequest(format!("tool call arguments failed: {error}"))
            })?;
            if !parsed.is_object() {
                return Err(EngError::BadRequest(
                    "tool call arguments must be a JSON object".to_string(),
                ));
            }
            call["arguments"] = parsed;
            if openai_calls {
                call["function"] = serde_json::json!({
                    "name": call["name"].clone(),
                    "arguments": call["arguments"].clone(),
                });
            }
        }
    }
    Ok(messages)
}

fn to_value<T: serde::Serialize + ?Sized>(
    value: &T,
    what: &str,
) -> Result<serde_json::Value, EngError> {
    serde_json::to_value(value)
        .map_err(|error| EngError::Checkpoint(format!("{what} template context failed: {error}")))
}

fn render_defect(error: Error) -> EngError {
    EngError::Checkpoint(format!("chat template failed: {error}"))
}

fn render_error(error: Error) -> EngError {
    if is_template_raise(&error) {
        EngError::BadRequest(format!("chat template rejected the request: {error}"))
    } else {
        render_defect(error)
    }
}

#[cfg(test)]
mod generation_tag_tests {
    use super::without_generation_tags;

    #[test]
    fn generation_tags_become_an_always_true_block_that_keeps_the_dash_controls() {
        assert_eq!(
            without_generation_tags("a {%- generation %} b {%- endgeneration -%} c"),
            "a {%- if true %} b {%- endif -%} c"
        );
        assert_eq!(
            without_generation_tags("{% generation %}x{% endgeneration %}"),
            "{% if true %}x{% endif %}"
        );
    }

    #[test]
    fn other_tags_and_unclosed_tags_pass_through_unchanged() {
        let source =
            "{% if generation %}{{ generation }}{% endif %} {% for i in x %}{% endfor %} {%";
        assert_eq!(without_generation_tags(source), source);
    }

    #[test]
    fn a_template_without_the_tags_keeps_its_bytes() {
        let source = include_str!("../../testdata/chat_template.jinja");
        assert_eq!(without_generation_tags(source), source);
    }
}

#[cfg(test)]
mod limit_tests {
    use super::ChatTemplate;
    use crate::tokenizer::{PromptMessage, Role, Thinking};

    fn user(text: &str) -> PromptMessage {
        PromptMessage {
            role: Role::User,
            content: Some(text.to_owned()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn a_template_that_loops_over_huge_ranges_stops_with_an_error_instead_of_running() {
        let template = ChatTemplate::from_str(
            "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}",
        )
        .expect("the template parses");
        let started = std::time::Instant::now();
        let error = template
            .render(&[user("hi")], &[], Thinking::Default)
            .expect_err("the render runs out of fuel");
        assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
        assert!(
            error.describe().to_lowercase().contains("fuel"),
            "{}",
            error.describe()
        );
    }

    #[test]
    fn a_long_conversation_renders_inside_the_fuel() {
        let template = ChatTemplate::from_str(
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}",
        )
        .expect("the template parses");
        let messages: Vec<PromptMessage> = (0..5000).map(|i| user(&format!("turn {i}"))).collect();
        let text = template
            .render(&messages, &[], Thinking::Default)
            .expect("renders");
        assert!(text.contains("turn 4999"));
    }
}

#[cfg(test)]
mod inkling_tests {
    use super::*;

    #[test]
    fn inkling_generation_annotations_keep_their_whitespace_controls() {
        let source = "a \n{%- generation -%}\n {{ value }} \n{%- endgeneration -%}\n b";
        let mut env = minijinja::Environment::new();
        assert!(env.add_template("original", source).is_err());
        let rewritten = without_generation_tags(source);
        env.add_template("rewritten", &rewritten).unwrap();
        let text = env
            .get_template("rewritten")
            .unwrap()
            .render(minijinja::context!(value => "answer"))
            .unwrap();
        assert_eq!(text, "aanswerb");
    }
}

#[cfg(test)]
mod strftime_tests {
    use super::format_strftime;

    #[test]
    fn strftime_now_formats_common_directives() {
        assert_eq!(format_strftime("%Y-%m-%d", 0), "1970-01-01");
        assert_eq!(format_strftime("%Y-%m-%d", 1_700_000_000), "2023-11-14");
        assert_eq!(
            format_strftime("%Y-%m-%d %H:%M:%S %%", 1_700_000_000),
            "2023-11-14 22:13:20 %"
        );
    }
}
