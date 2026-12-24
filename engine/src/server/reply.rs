//! Reads the events of one job and turns them into reply parts, a finish reason, and usage.
//!
//! Both reply writers use this pump. It applies the stop strings, which `OutputAssembler` matches
//! on decoded text. It splits the text into answer, think text, and tool calls. It does not count
//! tokens: the executor enforces the output limit of the job through `GenerationState` and ends the
//! job with `Length`. Dropping the pump drops the `JobHandle`, which cancels the job.

use super::error::ServerError;
use super::pieces::{Piece, ReplyParser};
use super::reqlog::RequestLog;
use super::sampler_trace::TraceAligner;
use super::wire::{FinishReason, ReplyParts, ToolCall, Usage};
use crate::EngError;
use crate::family::sampler::TokenLogprob;
use crate::family::session_park::SessionParkReport;
use crate::sched::job::{
    JobEvent, JobHandle, JobUsage, PrefillBankReport, PrefillPieces, PrefixReport,
};
use crate::tokenizer::{DecodeBatch, DecodeFinish, OutputAssembler};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// New parts for the client. The list is never empty.
    Pieces(Vec<Piece>),
    Done {
        pieces: Vec<Piece>,
        finish: FinishReason,
        usage: Usage,
    },
    /// The engine ended the job without a finish: a cancellation that the pump did not request,
    /// or an output channel that overflowed. The client gets no more data.
    Aborted,
}

/// A submitted job and the output state of its reply. Dropping it drops the `JobHandle`, which
/// cancels the job. It also owns the request log of the job. The pump writes the line of a finished
/// reply and of a failed step. The drop writes the line of an abandoned request.
pub(crate) struct RunningJob {
    handle: JobHandle,
    assembler: OutputAssembler,
    parser: ReplyParser,
    prompt_tokens: u32,
    produced: u32,
    /// The prompt tokens that the engine served from a saved prefix state. It is known only from
    /// the `Finished` event, which the pump reads after a job that ended by itself. A reply that a
    /// stop string ended reports 0, because the pump does not wait for the cancelled job.
    reused: u32,
    /// The prefix-store report of the job, read from the same `Finished` event as `reused`, with
    /// the same fallback. The report stays `None` for an event the pump did not read. Thus a
    /// cancelled, failed, refused, or stop-string reply logs no prefix keys.
    prefix: Option<PrefixReport>,
    /// The expert-bank counters of the job, read from the same `Finished` event: the per-request
    /// delta of the counters (log-only `prefill_bank_*` keys). `None` keeps them out.
    prefill_bank: Option<PrefillBankReport>,
    /// Cumulative dormant KV recall telemetry snapshot for active dormant recall
    /// (`None` otherwise).
    dormant: Option<crate::sched::job::DormantReport>,
    /// The prefill piece shape read from the same `Finished` event, with the same fallback as
    /// `reused`: zeros for an event the pump never read.
    prefill_pieces: PrefillPieces,
    /// The top-two logit margin at the first decode position, read from the same `Finished` event
    /// (log-only). `None` for a job that had no draw, or for an event the pump never read.
    first_token_margin: Option<f32>,
    session_park: Option<SessionParkReport>,
    calls: u32,
    /// The alignment replay of a traced reply: fed every batch's tokens,
    /// finished at `Done`. `None` on every request that did not arm capture.
    trace: Option<TraceAligner>,
    /// Per-token logprobs buffered from `JobHandle` as batches commit.
    pending_logprobs: Vec<TokenLogprob>,
    /// The log of the request. A writer that ends the request without a step writes through it.
    pub(crate) log: RequestLog,
}

fn finish_reason(finish: DecodeFinish) -> Option<FinishReason> {
    match finish {
        DecodeFinish::Stop => Some(FinishReason::Stop),
        DecodeFinish::Length => Some(FinishReason::Length),
        DecodeFinish::Cancelled => None,
    }
}

impl RunningJob {
    /// The job carries its own output limit.
    pub(crate) fn new(
        handle: JobHandle,
        assembler: OutputAssembler,
        parser: ReplyParser,
        prompt_tokens: u32,
        log: RequestLog,
        trace: Option<TraceAligner>,
    ) -> Self {
        Self {
            handle,
            assembler,
            parser,
            prompt_tokens,
            produced: 0,
            reused: 0,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            first_token_margin: None,
            session_park: None,
            calls: 0,
            trace,
            pending_logprobs: Vec::new(),
            log,
        }
    }

    /// Drains all buffered per-token logprobs emitted since the previous call.
    pub(crate) fn take_logprobs(&mut self) -> Vec<TokenLogprob> {
        std::mem::take(&mut self.pending_logprobs)
    }

    /// Read after `collect` or a `Done` step: the assembler keeps the recorded match.
    pub(crate) fn matched_stop(&self) -> Option<String> {
        self.assembler.matched_stop().map(str::to_string)
    }

    /// The prompt token count of the request, known at the acceptance of the job. The stream
    /// reports it in message_start, before any step arrives.
    pub(crate) fn prompt_tokens(&self) -> u32 {
        self.prompt_tokens
    }

    /// After `Done`, `Aborted`, or an error, the caller stops.
    /// `Done` and an error write the line of the request log. The failure line's reuse
    /// is 0 on most real failures: a prefix report arrives only in the `Finished`
    /// event, which a failing job usually never sends.
    pub(crate) async fn next(&mut self) -> Result<Step, ServerError> {
        let step = self.read_step().await;
        if let Err(error) = &step {
            self.log.fail(error, self.reused);
        }
        step
    }

    /// The work a failed request had done: the accepted prompt and the tokens the job committed
    /// before the failure. `produced` counts tokens generated, not tokens delivered: a stop tail
    /// the assembler was still holding back is not subtracted. The error payload of a reply reports
    /// this, so a client can account for the compute a failed request consumed. `reused_tokens` is
    /// 0 except for a job whose `Finished` event was read before the failure. A failing job rarely
    /// sends that event.
    pub(crate) fn partial_usage(&self) -> Usage {
        Usage::new(self.prompt_tokens, self.produced, self.reused)
    }

    async fn read_step(&mut self) -> Result<Step, ServerError> {
        loop {
            let Some(event) = self.handle.events.recv().await else {
                // The channel closed with no terminal event. A cancelled job means a slow client
                // or a disconnect. Otherwise a submit raced with a failure or a stop.
                if self.handle.is_cancelled() {
                    return Ok(Step::Aborted);
                }
                return Err(ServerError::Eng(EngError::Backend {
                    operation: "engine",
                    message: "the engine closed the job without a result".to_string(),
                }));
            };
            match event {
                JobEvent::Started => self.log.started(),
                JobEvent::Batch(batch) => {
                    if batch.finish == Some(DecodeFinish::Cancelled) {
                        return Ok(Step::Aborted);
                    }
                    let committed = u32::try_from(batch.tokens.len()).unwrap_or(u32::MAX);
                    self.produced = self.produced.saturating_add(committed);
                    self.log.batch(committed);
                    if matches!(
                        batch.finish,
                        Some(DecodeFinish::Stop | DecodeFinish::Length)
                    ) {
                        let usage = self.read_finished().await?;
                        self.reused = usage.reused_tokens;
                        self.prefix = usage.prefix;
                        self.prefill_bank = usage.prefill_bank.map(|bank| *bank);
                        self.dormant = usage.dormant.map(|d| *d);
                        self.prefill_pieces = usage.prefill_pieces;
                        self.first_token_margin = usage.first_token_margin;
                        self.log.set_job_state(self.handle.take_state());
                        self.session_park = usage.session_park.as_deref().copied();
                    }
                    if let Some(step) = self.on_batch(&batch)? {
                        return Ok(step);
                    }
                }
                JobEvent::Overloaded {
                    message,
                    retry_after_secs,
                } => {
                    return Err(ServerError::OverloadedRetry {
                        message,
                        retry_after_secs,
                    });
                }
                JobEvent::Error(error) => return Err(boundary_error(error)),
                JobEvent::Finished(_) => {}
            }
        }
    }

    /// Reads the event that follows the last batch of a job that ended by itself. The engine sends
    /// the `Finished` event right after that batch, and the channel always has room for it. Any
    /// explicit engine failure propagates. Other events, or a closed channel, give zero usage.
    async fn read_finished(&mut self) -> Result<JobUsage, ServerError> {
        match self.handle.events.recv().await {
            Some(JobEvent::Finished(usage)) => Ok(usage),
            Some(JobEvent::Overloaded {
                message,
                retry_after_secs,
            }) => Err(ServerError::OverloadedRetry {
                message,
                retry_after_secs,
            }),
            Some(JobEvent::Error(error)) => Err(boundary_error(error)),
            _ => Ok(JobUsage {
                prompt_tokens: 0,
                completion_tokens: 0,
                reused_tokens: 0,
                prefix: None,
                prefill_bank: None,
                dormant: None,
                prefill_pieces: PrefillPieces::default(),
                first_token_margin: None,
                session_park: None,
                layer_visits: None,
            }),
        }
    }

    fn on_batch(&mut self, batch: &DecodeBatch) -> Result<Option<Step>, ServerError> {
        // The replay sees the batch's tokens before the assembler and the
        // parser read its text: the same ids, in the same order, so the
        // positions stay aligned with what the reply will show.
        if let Some(trace) = self.trace.as_mut() {
            trace.on_batch(&batch.tokens);
        }
        if !batch.tokens.is_empty() {
            let mut batch_lps = self.handle.drain_logprobs();
            self.pending_logprobs.append(&mut batch_lps);
        }
        let delta = self.assembler.push_batch(batch)?;
        let mut pieces = self.parser.push(&delta.text);
        if let Some(finish) = delta.finish.and_then(finish_reason) {
            if batch.finish.is_none() {
                // A stop string ended the reply while the job still runs.
                self.handle.cancel();
            }
            pieces.extend(self.parser.finish(finish == FinishReason::Length));
            return Ok(Some(self.done(pieces, finish)));
        }
        self.calls += count_calls(&pieces);
        Ok((!pieces.is_empty()).then_some(Step::Pieces(pieces)))
    }

    /// Assembles the reply's final step: it finishes the trace and counts the tool calls. It logs
    /// the request line (with the prefix and expert-bank reports that the pump read). It returns
    /// the pieces with the usage.
    fn done(&mut self, pieces: Vec<Piece>, finish: FinishReason) -> Step {
        if let Some(trace) = self.trace.as_mut() {
            trace.finish();
        }
        self.calls += count_calls(&pieces);
        let finish = if self.calls > 0 {
            FinishReason::ToolCalls
        } else {
            finish
        };
        let usage = Usage::new(self.prompt_tokens, self.produced, self.reused);
        self.log.set_dormant(self.dormant);
        self.log.set_session_park(self.session_park);
        self.log.done(
            finish,
            &usage,
            self.prefix.as_ref(),
            self.prefill_bank.as_ref(),
            self.prefill_pieces,
            self.first_token_margin,
        );
        Step::Done {
            pieces,
            finish,
            usage,
        }
    }
}

fn count_calls(pieces: &[Piece]) -> u32 {
    let calls = pieces
        .iter()
        .filter(|piece| matches!(piece, Piece::Call(_)))
        .count();
    u32::try_from(calls).unwrap_or(u32::MAX)
}

/// The Anthropic route walks this so its content blocks stay interleaved as the model produced
/// them. A job that ends without a finish is a backend failure for a reply that has no stream.
pub(crate) async fn collect_pieces(
    job: &mut RunningJob,
) -> Result<(Vec<Piece>, FinishReason, Usage), ServerError> {
    let mut pieces = Vec::new();
    loop {
        match job.next().await? {
            Step::Pieces(step) => pieces.extend(step),
            Step::Done {
                pieces: mut last,
                finish,
                usage,
            } => {
                pieces.append(&mut last);
                return Ok((pieces, finish, usage));
            }
            Step::Aborted => {
                let error = ServerError::Eng(EngError::Backend {
                    operation: "engine",
                    message: "the engine ended the job without a finish".to_string(),
                });
                job.log.fail(&error, job.reused);
                return Err(error);
            }
        }
    }
}

/// The boundary between the engine and the reply. Request validation happens before a job starts.
/// Thus a `BadRequest` that arrives from a running job is an engine defect wearing the client's
/// error code: rewrap it as the engine's own backend failure. The client sees the sanitized backend
/// row (500 `backend_error`, no native text), while stderr and the request line keep the cause. The
/// refusals that legitimately belong to the request (memory plan, context limit, over-length
/// prompt) keep their rows. The match is exhaustive with no catch-all, so a new error kind must
/// decide its side here. `operation` is `engine job` to tell the rewrap apart in stderr from the
/// engine-closed-without-result failure. No client-visible text carries it.
fn boundary_error(error: EngError) -> ServerError {
    match error {
        EngError::BadRequest(message) => ServerError::Eng(EngError::Backend {
            operation: "engine job",
            message,
        }),
        error @ (EngError::Checkpoint(_)
        | EngError::ModelOutput(_)
        | EngError::MemoryPlan(_)
        | EngError::ContextLimit(_)
        | EngError::PromptTooLong { .. }
        | EngError::Backend { .. }) => ServerError::Eng(error),
    }
}

pub(crate) async fn collect(
    job: &mut RunningJob,
) -> Result<(ReplyParts, FinishReason, Usage), ServerError> {
    let (pieces, finish, usage) = collect_pieces(job).await?;
    let mut parts = ReplyParts::default();
    add_pieces(&mut parts, pieces);
    Ok((parts, finish, usage))
}

pub(crate) async fn collect_with_logprobs(
    job: &mut RunningJob,
) -> Result<(ReplyParts, FinishReason, Usage, Vec<TokenLogprob>), ServerError> {
    let (parts, finish, usage) = collect(job).await?;
    let logprobs = job.take_logprobs();
    Ok((parts, finish, usage, logprobs))
}

fn add_pieces(parts: &mut ReplyParts, pieces: Vec<Piece>) {
    for piece in pieces {
        match piece {
            Piece::Content(text) => parts.content.push_str(&text),
            Piece::Reasoning(text) => parts.reasoning.push_str(&text),
            Piece::Call(call) => {
                parts
                    .tool_calls
                    .push(ToolCall::new(call.id, call.name, call.arguments));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefillPieces, RunningJob, Step, collect};
    use crate::EngError;
    use crate::family::executor::GenerationState;
    use crate::sched::job::{Job, JobEvent, JobUsage, PrefillBankReport};
    use crate::sched::worker::Engine;
    use crate::server::error::{BACKEND_MESSAGE, ServerError};
    use crate::server::pieces::{Piece, ReplyParser};
    use crate::server::reqlog::{RequestLog, default_clock};
    use crate::server::testkit;
    use crate::server::wire::{FinishReason, ReplyHead, Usage};
    use crate::tokenizer::toolcall::{Start, ToolCall as ParsedCall};
    use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, OutputAssembler};
    use axum::http::StatusCode;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    const PROMPT: [u32; 3] = [104, 105, 33];

    fn silent() -> RequestLog {
        RequestLog::new(
            Arc::new(Mutex::new(std::io::sink())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        )
    }

    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .expect("capture lock")
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Capture {
        fn text(&self) -> String {
            let bytes = self.0.lock().expect("capture lock");
            String::from_utf8(bytes.clone()).expect("utf-8 write")
        }
    }

    fn head() -> ReplyHead {
        ReplyHead {
            id: "chatcmpl-0000000000000001".to_string(),
            created: 0,
            model: "m".to_string(),
            engine: "e1".to_string(),
        }
    }

    fn run(engine: &Engine, stops: &[&str], budget: u32) -> (RunningJob, Arc<AtomicBool>) {
        submit(engine, stops, budget, None)
    }

    fn submit(
        engine: &Engine,
        stops: &[&str],
        budget: u32,
        boundary: Option<usize>,
    ) -> (RunningJob, Arc<AtomicBool>) {
        submit_logged(engine, stops, budget, boundary, silent())
    }

    fn submit_logged(
        engine: &Engine,
        stops: &[&str],
        budget: u32,
        boundary: Option<usize>,
        log: RequestLog,
    ) -> (RunningJob, Arc<AtomicBool>) {
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()))
            .with_max_tokens(budget);
        let cancel = Arc::clone(&generation.cancel);
        let (job, handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        let job = match boundary {
            Some(boundary) => job.with_prefix_boundary(boundary).expect("boundary"),
            None => job,
        };
        engine.handle().try_submit(job).expect("submit");
        let stops = stops.iter().map(|stop| (*stop).to_string()).collect();
        let assembler = OutputAssembler::new(stops).expect("assembler");
        let parser = ReplyParser::new(
            Start::Content,
            &[testkit::add_tool()],
            &head().call_prefix(),
        );
        (
            RunningJob::new(handle, assembler, parser, 3, log, None),
            cancel,
        )
    }

    async fn steps(job: &mut RunningJob) -> Vec<Step> {
        let mut found = Vec::new();
        loop {
            let step = job.next().await.expect("step");
            let last = !matches!(step, Step::Pieces(_));
            found.push(step);
            if last {
                return found;
            }
        }
    }

    fn content(text: &str) -> Piece {
        Piece::Content(text.to_string())
    }

    fn content_of(found: &[Step]) -> String {
        found
            .iter()
            .flat_map(|step| match step {
                Step::Pieces(pieces) | Step::Done { pieces, .. } => pieces.as_slice(),
                Step::Aborted => &[],
            })
            .filter_map(|piece| match piece {
                Piece::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    const CALL: &str = "<tool_call><function=add><parameter=a>1</parameter><parameter=b>2</parameter></function></tool_call>";

    #[tokio::test]
    async fn text_arrives_per_batch_and_the_last_step_carries_the_usage() {
        let engine = testkit::engine(testkit::script("ab"));
        let (mut job, _cancel) = run(&engine, &[], 100);
        assert_eq!(
            steps(&mut job).await,
            vec![
                Step::Pieces(vec![content("a")]),
                Step::Pieces(vec![content("b")]),
                Step::Done {
                    pieces: Vec::new(),
                    finish: FinishReason::Stop,
                    usage: Usage::new(3, 3, 0),
                },
            ]
        );
    }

    /// The pump hands the prefix report of the `Finished` event to the request log:
    /// the value flows worker → `JobUsage` → this pump → the log line. The fake charges a flat
    /// 1,000 bytes per stored entry, and this boundary job stores one tip of two tokens, so
    /// the line of the finished request carries the four prefix keys with `prefix_bytes` 1000.
    ///
    /// Mutation check: zeroing `bytes` in the fake's report makes the `prefix_bytes` row fail.
    #[tokio::test]
    async fn a_finished_job_hands_its_prefix_report_to_the_request_log() {
        let engine = testkit::engine(testkit::script("a"));
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        );
        log.set_prefix_boundary();
        let (mut job, _cancel) = submit_logged(&engine, &[], 100, Some(2), log);
        let found = steps(&mut job).await;
        assert!(
            matches!(found.last(), Some(Step::Done { .. })),
            "the reply finished"
        );
        let line: serde_json::Value =
            serde_json::from_str(capture.text().trim_end()).expect("the log line");
        assert_eq!(line["prefix_hit"], "miss", "{line}");
        assert_eq!(line["prefix_entries"], 1, "one stored tip, {line}");
        assert_eq!(
            line["prefix_bytes"], 1_000,
            "one entry at 1,000 bytes, {line}"
        );
        assert_eq!(line["prefix_uncached_shared"], 0, "{line}");
    }

    #[tokio::test]
    async fn a_finished_job_hands_its_prefill_bank_report_to_the_request_log() {
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (_job, mut handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        let (sender, receiver) = tokio::sync::mpsc::channel(2);
        handle.events = receiver;
        sender
            .try_send(JobEvent::Batch(DecodeBatch {
                tokens: vec![97],
                text: "a".to_string(),
                finish: Some(DecodeFinish::Length),
            }))
            .expect("terminal batch");
        sender
            .try_send(JobEvent::Finished(JobUsage {
                prompt_tokens: 3,
                completion_tokens: 1,
                reused_tokens: 0,
                prefix: None,
                prefill_bank: Some(Box::new(PrefillBankReport {
                    passes: 4,
                    misses: 7,
                    miss_histogram: vec![1, 2, 3],
                    route_histogram: vec![5, 6],
                    upload_bytes: 123_456,
                    upload_ns: 789,
                })),
                dormant: None,
                prefill_pieces: PrefillPieces::default(),
                first_token_margin: None,
                session_park: None,
                layer_visits: None,
            }))
            .expect("usage");
        drop(sender);
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        );
        log.admit();
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let mut running = RunningJob::new(handle, assembler, parser, 3, log, None);
        let (parts, finish, usage) = collect(&mut running).await.expect("collect");
        assert_eq!(parts.content, "a");
        assert_eq!(finish, FinishReason::Length);
        assert_eq!(usage, Usage::new(3, 1, 0));
        let line: serde_json::Value =
            serde_json::from_str(capture.text().trim_end()).expect("the log line");
        assert_eq!(line["prefill_bank_passes"], 4);
        assert_eq!(line["prefill_bank_misses"], 7);
        assert_eq!(line["prefill_bank_miss_histogram"], json!([1, 2, 3]));
        assert_eq!(line["prefill_bank_route_histogram"], json!([5, 6]));
        assert_eq!(line["prefill_bank_upload_bytes"], 123_456);
        assert_eq!(line["prefill_bank_upload_ns"], 789);
    }

    #[tokio::test]
    async fn a_stop_string_ends_the_reply_hides_the_stop_text_and_cancels_the_job() {
        let engine = testkit::engine(testkit::script("xxENDyy"));
        let (mut job, cancel) = run(&engine, &["END"], 100);
        let found = steps(&mut job).await;
        assert_eq!(content_of(&found), "xx");
        assert!(
            found
                .iter()
                .all(|step| !matches!(step, Step::Pieces(pieces) if pieces.is_empty())),
            "an empty step reached the caller: {found:?}"
        );
        assert_eq!(
            found.last(),
            Some(&Step::Done {
                pieces: Vec::new(),
                finish: FinishReason::Stop,
                usage: Usage::new(3, 5, 0),
            })
        );
        assert!(
            cancel.load(Ordering::SeqCst),
            "the running job was not cancelled"
        );
    }

    #[tokio::test]
    async fn the_job_limit_ends_the_reply_with_length_and_releases_held_text() {
        let engine = testkit::engine(testkit::script("abcdef"));
        let (mut job, cancel) = run(&engine, &["cd"], 3);
        let found = steps(&mut job).await;
        assert_eq!(
            found.last(),
            Some(&Step::Done {
                pieces: vec![content("c")],
                finish: FinishReason::Length,
                usage: Usage::new(3, 3, 0),
            })
        );
        assert!(
            !cancel.load(Ordering::SeqCst),
            "the pump cancelled a job that the executor had ended"
        );
    }

    #[tokio::test]
    async fn think_text_and_tool_calls_leave_the_answer_and_change_the_finish_reason() {
        let text = format!("<think>plan</think>Adding.{CALL}");
        let engine = testkit::engine(testkit::script(&text));
        let (mut job, _cancel) = run(&engine, &[], 1_000);
        let (parts, finish, usage) = collect(&mut job).await.expect("collect");
        assert_eq!(parts.reasoning, "plan");
        assert_eq!(parts.content, "Adding.");
        assert_eq!(finish, FinishReason::ToolCalls);
        assert_eq!(
            usage,
            Usage::new(3, u32::try_from(text.len()).expect("len") + 1, 0)
        );
        let calls = serde_json::to_value(&parts.tool_calls).expect("calls");
        assert_eq!(
            calls,
            json!([{"id": "call_0000000000000001_0", "type": "function",
                    "function": {"name": "add", "arguments": "{\"a\":1,\"b\":2}"}}])
        );
    }

    #[tokio::test]
    async fn a_call_streams_as_a_piece_only_when_it_is_complete() {
        let engine = testkit::engine(testkit::script(CALL));
        let (mut job, _cancel) = run(&engine, &[], 1_000);
        let found = steps(&mut job).await;
        let call_steps: Vec<usize> = found
            .iter()
            .enumerate()
            .filter(|(_, step)| match step {
                Step::Pieces(pieces) | Step::Done { pieces, .. } => {
                    pieces.iter().any(|piece| matches!(piece, Piece::Call(_)))
                }
                Step::Aborted => false,
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(call_steps.len(), 1, "{found:?}");
        let expected = ParsedCall {
            id: "call_0000000000000001_0".to_string(),
            name: "add".to_string(),
            arguments: "{\"a\":1,\"b\":2}".to_string(),
        };
        let last_pieces = match &found[call_steps[0]] {
            Step::Pieces(pieces) | Step::Done { pieces, .. } => pieces,
            Step::Aborted => unreachable!("filtered above"),
        };
        assert_eq!(last_pieces, &vec![Piece::Call(expected)]);
        assert_eq!(content_of(&found), "");
    }

    #[tokio::test]
    async fn a_call_left_open_at_the_job_limit_is_dropped_and_the_reason_stays_length() {
        let text = "hi <tool_call><function=add><parameter=a>1</parameter></function></tool_call>";
        let engine = testkit::engine(testkit::script(text));
        let (mut job, _cancel) = run(&engine, &[], 20);
        let found = steps(&mut job).await;
        assert_eq!(content_of(&found), "hi");
        let Some(Step::Done { finish, .. }) = found.last() else {
            panic!("expected Done, got {found:?}");
        };
        assert_eq!(*finish, FinishReason::Length);
    }

    #[tokio::test]
    async fn a_call_left_open_when_the_reply_stops_stays_as_text() {
        let text = "ok <tool_call>\n<function=add>";
        let engine = testkit::engine(testkit::script(text));
        let (mut job, _cancel) = run(&engine, &[], 1_000);
        let found = steps(&mut job).await;
        assert_eq!(content_of(&found), "ok<tool_call>\n<function=add>");
        let Some(Step::Done { finish, .. }) = found.last() else {
            panic!("expected Done, got {found:?}");
        };
        assert_eq!(*finish, FinishReason::Stop);
    }

    #[tokio::test]
    async fn an_unrequested_cancellation_from_the_engine_is_an_abort() {
        let engine = testkit::ending_engine("ab", testkit::Ending::Cancel);
        let (mut job, _cancel) = run(&engine, &[], 100);
        let found = steps(&mut job).await;
        assert_eq!(found.last(), Some(&Step::Aborted));
        assert_eq!(content_of(&found), "ab");
    }

    #[tokio::test]
    async fn an_engine_error_becomes_the_error_of_the_step() {
        let engine = testkit::refusing_engine(EngError::MemoryPlan("no room".to_string()));
        let (mut job, _cancel) = run(&engine, &[], 100);
        let error = job.next().await.expect_err("error");
        assert_eq!(
            error,
            ServerError::Eng(EngError::MemoryPlan("no room".to_string()))
        );
    }

    #[tokio::test]
    async fn a_bad_request_from_a_running_job_is_the_engine_backend_failure() {
        // The engine's internal invariant failures ride BadRequest; from a running job
        // that is a server defect, so the boundary rewraps it instead of blaming the
        // client with a 400 and an unsanitized message.
        let native = "the executor planned a prefill piece of 0".to_string();
        let engine = testkit::refusing_engine(EngError::BadRequest(native.clone()));
        let (mut job, _cancel) = run(&engine, &[], 100);
        let error = job.next().await.expect_err("error");
        assert_eq!(
            error,
            ServerError::Eng(EngError::Backend {
                operation: "engine job",
                message: native,
            })
        );
        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.code(), "backend_error");
        assert_eq!(error.message(), BACKEND_MESSAGE);
    }

    #[tokio::test]
    async fn a_job_cancelled_before_it_starts_is_aborted() {
        let (engine, gate) = testkit::gated_engine(testkit::script("ab"));
        let (mut job, cancel) = run(&engine, &[], 100);
        cancel.store(true, Ordering::SeqCst);
        drop(gate);
        assert_eq!(job.next().await, Ok(Step::Aborted));
    }

    #[tokio::test]
    async fn a_cancelled_job_whose_channel_closes_is_aborted() {
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (job, handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        drop(job);
        handle.cancel();
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let mut running = RunningJob::new(handle, assembler, parser, 3, silent(), None);
        assert_eq!(running.next().await, Ok(Step::Aborted));
    }

    #[tokio::test]
    async fn a_job_that_closes_without_an_event_is_a_backend_failure() {
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (job, handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        drop(job);
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let mut running = RunningJob::new(handle, assembler, parser, 3, silent(), None);
        let error = running.next().await.expect_err("error");
        assert!(
            matches!(error, ServerError::Eng(EngError::Backend { .. })),
            "{error:?}"
        );
    }

    #[test]
    fn dropping_the_pump_cancels_the_job() {
        // The gate keeps the job queued, so the engine thread cannot touch the cancel flag.
        let (engine, gate) = testkit::gated_engine(testkit::script("ab"));
        let (job, cancel) = run(&engine, &[], 100);
        assert!(!cancel.load(Ordering::SeqCst));
        drop(job);
        assert!(
            cancel.load(Ordering::SeqCst),
            "the drop did not cancel the job"
        );
        drop(gate);
    }

    #[tokio::test]
    async fn text_streamed_before_an_engine_error_is_kept_and_then_the_step_fails() {
        let lost = || EngError::Backend {
            operation: "decode",
            message: "device lost".to_string(),
        };
        let engine = testkit::ending_engine("ab", testkit::Ending::Error(lost()));
        let (mut job, _cancel) = run(&engine, &[], 100);
        let mut text = String::new();
        let failure = loop {
            match job.next().await {
                Ok(Step::Pieces(pieces)) => {
                    for piece in pieces {
                        if let Piece::Content(part) = piece {
                            text.push_str(&part);
                        }
                    }
                }
                other => break other,
            }
        };
        assert_eq!(text, "ab");
        assert_eq!(failure, Err(ServerError::Eng(lost())));
    }

    #[tokio::test]
    async fn a_bad_request_after_a_terminal_batch_is_rewrapped_at_the_second_site() {
        // The Finished read after a self-ending batch is the boundary's second call
        // site; the engine's own BadRequest there is the job's backend failure too.
        let native = "restored prefix covers the whole prompt".to_string();
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (_job, mut handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        let (sender, receiver) = tokio::sync::mpsc::channel(2);
        handle.events = receiver;
        sender
            .try_send(JobEvent::Batch(DecodeBatch {
                tokens: vec![97],
                text: "a".to_string(),
                finish: Some(DecodeFinish::Stop),
            }))
            .expect("terminal batch");
        sender
            .try_send(JobEvent::Error(EngError::BadRequest(native.clone())))
            .expect("deferred failure");
        drop(sender);
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        );
        log.admit();
        let mut running = RunningJob::new(handle, assembler, parser, 3, log, None);
        let error = running.next().await.expect_err("error");
        assert_eq!(
            error,
            ServerError::Eng(EngError::Backend {
                operation: "engine job",
                message: native,
            })
        );
    }

    #[tokio::test]
    async fn a_failed_job_reports_its_partial_usage_and_known_reuse() {
        // After the failure the caller can still read the work the job had done: the
        // accepted prompt, the committed tokens, and the prefix report that the
        // Finished event had delivered before the failure. The request line carries
        // the same reuse; without a Finished it stays 0.
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (_job, mut handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        let (sender, receiver) = tokio::sync::mpsc::channel(4);
        handle.events = receiver;
        sender
            .try_send(JobEvent::Batch(DecodeBatch {
                tokens: vec![97],
                text: "a".to_string(),
                finish: Some(DecodeFinish::Stop),
            }))
            .expect("terminal batch");
        sender
            .try_send(JobEvent::Finished(JobUsage {
                prompt_tokens: 3,
                completion_tokens: 1,
                reused_tokens: 2,
                prefix: None,
                prefill_bank: None,
                dormant: None,
                prefill_pieces: PrefillPieces::default(),
                first_token_margin: None,
                session_park: None,
                layer_visits: None,
            }))
            .expect("usage");
        sender
            .try_send(JobEvent::Error(EngError::BadRequest(
                "late defect".to_string(),
            )))
            .expect("failure after the usage");
        drop(sender);
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        );
        log.admit();
        let mut running = RunningJob::new(handle, assembler, parser, 3, log, None);
        // The terminal batch is read first: its Done step carries the Finished usage
        // (reused 2) and writes the done line. The queued error is what the SECOND
        // read returns; partial usage still reports the reuse that was read.
        let done = match running.next().await.expect("done step") {
            Step::Done { usage, .. } => usage,
            other => panic!("expected Done, got {other:?}"),
        };
        assert_eq!(done.reused_tokens(), 2);
        let error = running.next().await.expect_err("error");
        assert_eq!(error.code(), "backend_error");
        assert_eq!(running.partial_usage(), Usage::new(3, 1, 2));
        let line: serde_json::Value =
            serde_json::from_str(capture.text().trim_end()).expect("the log line");
        assert_eq!(line["completion_tokens"], 1);
        assert_eq!(line["reused_tokens"], 2);
    }

    #[tokio::test]
    async fn a_failure_without_a_finished_keeps_reuse_at_zero() {
        // Most real failures never read a Finished event, so the failure line's
        // reuse stays 0: the prefix report was never delivered.
        let bundle = testkit::bundle();
        let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
        let (_job, mut handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
        let (sender, receiver) = tokio::sync::mpsc::channel(2);
        handle.events = receiver;
        sender
            .try_send(JobEvent::Batch(DecodeBatch {
                tokens: vec![97, 98],
                text: "ab".to_string(),
                finish: None,
            }))
            .expect("batch");
        sender
            .try_send(JobEvent::Error(EngError::Backend {
                operation: "qmm",
                message: "Metal command buffer 7 failed".to_string(),
            }))
            .expect("failure");
        drop(sender);
        let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
        let parser = ReplyParser::new(Start::Content, &[], "call_");
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3,
            "GET",
            "/v1/test",
        );
        log.admit();
        let mut running = RunningJob::new(handle, assembler, parser, 3, log, None);
        // The batch yields Pieces first; the failure is what the next read returns.
        let mut text = String::new();
        let error = loop {
            match running.next().await {
                Err(error) => break error,
                Ok(Step::Pieces(pieces)) => {
                    for piece in pieces {
                        if let Piece::Content(chunk) = piece {
                            text.push_str(&chunk);
                        }
                    }
                }
                Ok(other) => panic!("expected the failure, got {other:?}"),
            }
        };
        assert_eq!(text, "ab");
        assert!(matches!(error, ServerError::Eng(EngError::Backend { .. })));
        assert_eq!(running.partial_usage(), Usage::new(3, 2, 0));
        let line: serde_json::Value =
            serde_json::from_str(capture.text().trim_end()).expect("the log line");
        assert_eq!(line["outcome"], "error");
        assert_eq!(line["reused_tokens"], 0);
    }

    #[tokio::test]
    async fn errors_after_terminal_batches_are_not_successful_replies() {
        let failure = || EngError::Backend {
            operation: "prefix",
            message: "deferred transfer failed".to_string(),
        };
        for finish in [DecodeFinish::Length, DecodeFinish::Stop] {
            for collected in [false, true] {
                let bundle = testkit::bundle();
                let generation = GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()));
                let (_job, mut handle) = Job::new(PROMPT.to_vec(), generation).expect("job");
                let (sender, receiver) = tokio::sync::mpsc::channel(2);
                handle.events = receiver;
                sender
                    .try_send(JobEvent::Batch(DecodeBatch {
                        tokens: vec![97],
                        text: "a".to_string(),
                        finish: Some(finish),
                    }))
                    .expect("terminal batch");
                sender
                    .try_send(JobEvent::Error(failure()))
                    .expect("deferred failure");
                drop(sender);
                let assembler = OutputAssembler::new(Vec::new()).expect("assembler");
                let parser = ReplyParser::new(Start::Content, &[], "call_");
                let capture = Capture::default();
                let mut log = RequestLog::new(
                    Arc::new(Mutex::new(capture.clone())),
                    default_clock(),
                    "m",
                    !collected,
                    3,
                    "GET",
                    "/v1/test",
                );
                log.admit();
                let mut running = RunningJob::new(handle, assembler, parser, 3, log, None);
                let result = if collected {
                    collect(&mut running).await.map(|_| ())
                } else {
                    running.next().await.map(|_| ())
                };
                assert_eq!(result, Err(ServerError::Eng(failure())));
                let line: serde_json::Value =
                    serde_json::from_str(capture.text().trim_end()).expect("error log");
                assert_eq!(line["completion_tokens"], 1);
                assert!(line["time_to_first_token_ms"].is_number());
                assert_eq!(line["outcome"], "error");
                assert_eq!(line["status"], if collected { 500 } else { 200 });
            }
        }
    }

    #[tokio::test]
    async fn the_usage_counts_every_token_of_a_batch() {
        let engine = testkit::engine(vec![
            testkit::ids("abc"),
            testkit::ids("de"),
            vec![testkit::EOS],
        ]);
        let (mut job, _cancel) = run(&engine, &[], 100);
        let (parts, finish, usage) = collect(&mut job).await.expect("collect");
        assert_eq!(parts.content, "abcde");
        assert_eq!(finish, FinishReason::Stop);
        assert_eq!(usage, Usage::new(3, 6, 0));
    }

    #[tokio::test]
    async fn the_usage_reports_the_prompt_tokens_that_a_saved_prefix_served() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        let mut reused = Vec::new();
        for _ in 0..2 {
            // The first 2 of the 3 prompt tokens are the reusable prefix.
            let (mut job, _cancel) = submit(&engine, &[], 100, Some(2));
            let (_, _, usage) = collect(&mut job).await.expect("collect");
            reused.push(usage.reused_tokens());
        }
        assert_eq!(reused, [0, 2]);
    }

    #[tokio::test]
    async fn the_usage_reports_the_reused_tokens_of_a_reply_that_ended_at_the_job_limit() {
        let engine = testkit::engine(testkit::script("abcdef"));
        let mut found = Vec::new();
        for _ in 0..2 {
            // A budget of 2 tokens ends each reply with `Length` before the script ends.
            let (mut job, _cancel) = submit(&engine, &[], 2, Some(2));
            let (_, finish, usage) = collect(&mut job).await.expect("collect");
            found.push((finish, usage.reused_tokens()));
        }
        assert_eq!(
            found,
            [(FinishReason::Length, 0), (FinishReason::Length, 2)]
        );
    }

    #[tokio::test]
    async fn collect_joins_the_text_and_returns_the_reason_and_usage() {
        let engine = testkit::engine(testkit::script("Hi!"));
        let (mut job, _cancel) = run(&engine, &[], 100);
        let (parts, finish, usage) = collect(&mut job).await.expect("collect");
        assert_eq!(parts.content, "Hi!");
        assert_eq!(parts.reasoning, "");
        assert!(parts.tool_calls.is_empty());
        assert_eq!(finish, FinishReason::Stop);
        assert_eq!(usage, Usage::new(3, 4, 0));
    }

    #[tokio::test]
    async fn collect_reports_a_job_that_the_engine_aborted() {
        let (engine, gate) = testkit::gated_engine(testkit::script("ab"));
        let (mut job, cancel) = run(&engine, &[], 100);
        cancel.store(true, Ordering::SeqCst);
        drop(gate);
        let error = collect(&mut job).await.expect_err("error");
        assert!(
            matches!(error, ServerError::Eng(EngError::Backend { .. })),
            "{error:?}"
        );
    }
}
