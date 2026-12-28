//! The HTTP smokes of the opt-in GGUF serving paths, each the real server in process over one
//! engine: a greedy Flash-Next continuation checked against the host oracle, the seeded
//! SenseNova-Loop twin, which must give the same tokens with the DFlash2 draft step off and on,
//! and the Inkling-2 parity of the sampling-file extensions policy, switch off, on and `0`.

use super::{run, state::AppState, testkit};
use crate::family::serve_config::EngineConfig;
use crate::{family::qwen::flash_next::settings::FlashEnv, sched::worker::Engine};
use serde_json::{Value, json};
use sha2::Digest as _;
use std::io::{Read, Write as _};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

const MODEL_DIR: &str = "FIFI_FLASH_GGUF_MODEL_DIR";
const TOKENIZER_DIR: &str = "FIFI_FLASH_GGUF_TOKENIZER_DIR";
const PROMPT: &str = "FIFI_FLASH_GGUF_SMOKE_PROMPT";
const EXPECTED: &str = "FIFI_FLASH_GGUF_SMOKE_EXPECTED";
const CONTEXT: &str = "FIFI_FLASH_GGUF_SMOKE_CONTEXT";
const SWITCH: &str = "INFERENCE_FLASH_NEXT_GGUF_SERVE";
const MODEL: &str = "flash-next-gguf";
/// The prompt ids of the pinned host oracle (`full-host-oracle.json`: prompt `[9707, 11, 1879]`),
/// the reference when no oracle file is named.
const PROMPT_IDS: [u32; 3] = [9707, 11, 1879];
/// The host oracle file, the same one the full-model probe reads; optional `…_SHA256` pins another one.
const ORACLE: &str = "FIFI_FLASH_GGUF_HOST_ORACLE";
const ORACLE_SHA256: &str = "FIFI_FLASH_GGUF_HOST_ORACLE_SHA256";
/// The content hash of the pinned oracle, which the probe pins an unnamed oracle to as well.
const PINNED_ORACLE_SHA256: &str =
    "2c2133dccb289ad6f3e244d304f655189c04497bf19cd3b609779eb5af235ffa";
/// The maximum wait for the engine to load (the 84 GB trunk uploads from the files in place).
const LOAD_WAIT: Duration = Duration::from_secs(3600);

/// What the smoke compares: the ids its prompt must encode to, and the greedy tokens of the host
/// after it.
struct Reference {
    prompt: Vec<u32>,
    greedy: Vec<u32>,
}

impl Reference {
    /// The host oracle file, when one is named. The probe reads the same file the same way, so one
    /// oracle serves both and the two cannot disagree.
    fn from_env() -> Option<Self> {
        let path = std::env::var_os(ORACLE)?;
        let pinned = match std::env::var(ORACLE_SHA256) {
            Ok(digest) => digest,
            Err(std::env::VarError::NotPresent) => PINNED_ORACLE_SHA256.to_string(),
            Err(_) => panic!("{ORACLE_SHA256} is not Unicode"),
        };
        Some(Self::read(std::path::Path::new(&path), &pinned))
    }

    /// An oracle file that is as its content hash says.
    fn read(path: &std::path::Path, pinned: &str) -> Self {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            pinned,
            "unexpected host oracle {}",
            path.display()
        );
        Self::parse(&bytes)
            .unwrap_or_else(|message| panic!("host oracle {}: {message}", path.display()))
    }

    /// The `prompt` and the `greedy` tokens of an oracle file; each holds at least one token.
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let oracle: Value =
            serde_json::from_slice(bytes).map_err(|error| format!("not JSON ({error})"))?;
        let ids = |field: &str| -> Result<Vec<u32>, String> {
            serde_json::from_value(oracle[field].clone())
                .map_err(|error| format!("field {field}: {error}"))
        };
        let reference = Self {
            prompt: ids("prompt")?,
            greedy: ids("greedy")?,
        };
        if reference.prompt.is_empty() || reference.greedy.is_empty() {
            return Err("prompt and greedy must each hold at least one token".to_string());
        }
        Ok(reference)
    }
}

fn required(name: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| panic!("{name} must name the smoke's input"))
}

fn context() -> u32 {
    std::env::var(CONTEXT)
        .ok()
        .as_deref()
        .unwrap_or("64")
        .parse()
        .unwrap_or_else(|_| panic!("{CONTEXT} must be a token count"))
}

fn expected() -> Vec<u32> {
    std::env::var(EXPECTED)
        .unwrap_or_else(|_| "5854,11,59710".to_string())
        .split(',')
        .map(|id| {
            id.trim()
                .parse()
                .expect("whole token ids in FIFI_FLASH_GGUF_SMOKE_EXPECTED")
        })
        .collect()
}

/// One HTTP exchange over a loopback socket, as the `run.rs` socket tests do: the request goes
/// out with `Connection: close` and the whole response comes back before the peer closes.
fn exchange(address: std::net::SocketAddr, request: String) -> String {
    let mut socket = std::net::TcpStream::connect(address).expect("connect");
    socket
        .set_read_timeout(Some(Duration::from_secs(600)))
        .expect("read timeout");
    socket.write_all(request.as_bytes()).expect("write");
    let mut answer = Vec::new();
    socket.read_to_end(&mut answer).expect("read");
    String::from_utf8_lossy(&answer).to_string()
}

async fn send(
    address: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> String {
    let body = body.map(|value| value.to_string()).unwrap_or_default();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {}\r\nContent-Type: \
         application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        testkit::API_KEY,
        body.len()
    );
    tokio::task::spawn_blocking(move || exchange(address, request))
        .await
        .expect("client task")
}

/// The JSON body of a `200` reply; anything else fails with the whole response. A `null` body
/// sends none, for `GET`.
async fn json_call(address: std::net::SocketAddr, method: &str, path: &str, body: &Value) -> Value {
    let answer = send(address, method, path, (!body.is_null()).then_some(body)).await;
    assert!(
        answer.starts_with("HTTP/1.1 200"),
        "{method} {path}: {answer}"
    );
    let (_, body) = answer.split_once("\r\n\r\n").unwrap_or(("", &answer));
    serde_json::from_str(body).unwrap_or_else(|error| panic!("{method} {path}: not JSON ({error})"))
}

async fn encode(address: std::net::SocketAddr, text: &str) -> Vec<u32> {
    let reply = json_call(
        address,
        "POST",
        "/v1/token/encode",
        &json!({"model": MODEL, "text": text}),
    )
    .await;
    reply["tokens"]
        .as_array()
        .expect("the encode reply carries the tokens")
        .iter()
        .map(|id| id.as_u64().expect("a token id") as u32)
        .collect()
}

/// Waits for `/ready`, or fails with the engine's own cause when its load ends first.
async fn await_ready(address: std::net::SocketAddr, engine: &Engine) {
    let began = Instant::now();
    while !send(address, "GET", "/ready", None)
        .await
        .starts_with("HTTP/1.1 200")
    {
        if let Some(cause) = engine.handle().failure() {
            panic!("the GGUF engine failed to load: {cause}");
        }
        assert!(
            began.elapsed() < LOAD_WAIT,
            "the engine did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// The server of the smoke: one engine over the pinned GGUF (the two directories name the
/// environment), bound to a loopback port and waited until ready. A start refusal (a missing
/// manifest, the switch off, a kernel gap) fails here with its text.
async fn serve_pinned() -> (
    Engine,
    std::net::SocketAddr,
    tokio::task::JoinHandle<std::result::Result<(), super::config::StartupError>>,
) {
    let entry: EngineConfig = serde_json::from_value(json!({
        "id": "flash-gguf",
        "family": "qwen3_8_flash_next",
        "model": MODEL,
        "model_dir": required(MODEL_DIR),
        "tokenizer_dir": required(TOKENIZER_DIR),
        "context_limit": null,
        "flash_next": {"cuda_decode": true, "context": context()}
    }))
    .expect("a valid engine entry");
    let (engine, started) = run::start_one(&entry, Some(false))
        .unwrap_or_else(|error| panic!("the Flash-Next GGUF start refused: {}", error.0));
    let state = std::sync::Arc::new(AppState::new(testkit::API_KEY, vec![started]));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(run::serve(listener, state, std::future::pending()));
    await_ready(address, &engine).await;
    (engine, address, server)
}

/// The opt-in serving path end to end: `INFERENCE_FLASH_NEXT_GGUF_SERVE=1`, the real server on a
/// loopback port, the pinned GGUF, and a greedy continuation checked against the host oracle's ids
/// (three for the pinned oracle: `5854, 11, 59710`, the text `_len, eos`).
///
/// Route: `POST /v1/completions` is the one route whose prompt the tokenizer "encodes as written:
/// no chat template, no start token" (`completions.rs`), so the engine consumes exactly the bare
/// ids `9707, 11, 1879`. `/v1/chat/completions` and `/v1/messages` render the chat template, and
/// a route that prepended a start token would be wrong for this check in the same way: every added
/// id moves the first logits off the oracle's.
///
/// Ids: both lists are read through the engine's own `POST /v1/token/encode`. The prompt is
/// encoded before the request (a tokenizer mismatch fails there, by name); the completion's text
/// is encoded after it, which is exact for this continuation because its text `_len, eos`
/// re-encodes to the same three ids (59710 is the ordinary text token ` eos`, not a special
/// token). `logprobs` is not served on this route.
///
/// What the two lists are compared with is the host oracle file named by `FIFI_FLASH_GGUF_HOST_ORACLE`
/// when there is one: its `prompt` (the prompt text must encode to exactly these ids) and its
/// `greedy` tokens, as many as the request asks for. Its content hash must be the pinned oracle's,
/// or the one `FIFI_FLASH_GGUF_HOST_ORACLE_SHA256` names. The full-model probe reads that file the
/// same way, so one oracle serves the probe and the smoke.
///
/// Inputs: `FIFI_FLASH_GGUF_MODEL_DIR` (the GGUF shards), `FIFI_FLASH_GGUF_TOKENIZER_DIR` (the
/// tokenizer files AND a `download-manifest.json` with the four pinned entries: the GGUF start
/// keeps the pack's manifest rule and refuses, with the lookup's own message, without one),
/// optional `FIFI_FLASH_GGUF_SMOKE_PROMPT` (default `.Q, input`, the pinned oracle's prompt),
/// `FIFI_FLASH_GGUF_SMOKE_EXPECTED` (default `5854,11,59710`; only the reference when no oracle
/// file is named) and `FIFI_FLASH_GGUF_SMOKE_CONTEXT` (default 64).
///
/// The switch is read from the process environment when the start captures `FlashEnv`. A test does
/// not write that environment, so the runner sets `INFERENCE_FLASH_NEXT_GGUF_SERVE=1`, and without
/// it this test fails by name rather than through a start refusal that would hide the cause.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the pinned Flash-Next GGUF, its tokenizer files with a download manifest, and an admitted CUDA device"]
async fn flash_next_gguf_http_smoke_greedy_matches_host() {
    assert!(
        matches!(FlashEnv::capture().gguf_serve(), Ok(true)),
        "{SWITCH} must be set to 1 in the environment this test runs in"
    );
    let prompt = std::env::var(PROMPT).unwrap_or(".Q, input".to_string());
    let reference = Reference::from_env().unwrap_or_else(|| Reference {
        prompt: PROMPT_IDS.to_vec(),
        greedy: expected(),
    });
    let (engine, address, server) = serve_pinned().await;

    let prompt_ids = encode(address, &prompt).await;
    let reply = json_call(
        address,
        "POST",
        "/v1/completions",
        &json!({"model": MODEL, "prompt": prompt, "max_tokens": reference.greedy.len(), "temperature": 0.0}),
    )
    .await;
    let text = reply["choices"][0]["text"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let generated = encode(address, &text).await;
    println!(
        "flash-next gguf http smoke: prompt {prompt:?} -> {prompt_ids:?}; generated {generated:?} text {text:?}"
    );
    server.abort();
    let _ = engine.shutdown();
    assert_eq!(
        prompt_ids, reference.prompt,
        "the prompt {prompt:?} must encode to the oracle's ids"
    );
    assert_eq!(
        generated, reference.greedy,
        "the greedy continuation (text {text:?})"
    );
}

#[test]
fn a_reference_reads_the_prompt_and_the_greedy_tokens_of_an_oracle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("oracle.json");
    let oracle =
        br#"{"prompt": [760, 6511, 314, 9338, 369], "greedy": [11751, 13, 561], "logits": []}"#;
    std::fs::write(&path, oracle).expect("write the oracle");
    let digest = format!("{:x}", sha2::Sha256::digest(oracle));
    let reference = Reference::read(&path, &digest);
    assert_eq!(reference.prompt, [760, 6511, 314, 9338, 369]);
    assert_eq!(reference.greedy, [11751, 13, 561]);
    let refused = [
        &br#"{"prompt": [], "greedy": [1]}"#[..],
        &br#"{"prompt": [1], "greedy": []}"#[..],
        &br#"{"prompt": [1]}"#[..],
        &br#"{"prompt": [760, "Paris"], "greedy": [1]}"#[..],
        &b"not json"[..],
    ];
    for bytes in refused {
        assert!(
            Reference::parse(bytes).is_err(),
            "accepted {}",
            String::from_utf8_lossy(bytes)
        );
    }
}

#[test]
#[should_panic(expected = "unexpected host oracle")]
fn a_reference_refuses_an_oracle_that_is_not_its_hash() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("oracle.json");
    std::fs::write(&path, br#"{"prompt": [1], "greedy": [2]}"#).expect("write the oracle");
    let _ = Reference::read(&path, &"0".repeat(64));
}

const SENSENOVA_GGUF: &str = "SENSENOVA_GGUF";
const SENSENOVA_CUDA: &str = "FIFI_SENSENOVA_CUDA";
const DRAFTER: &str = "FIFI_SENSENOVA_DFLASH2_GGUF";
/// Names the leg inside the process the parent spawned (`off` or `on`); unset in the parent.
const TWIN_LEG: &str = "FIFI_TEST_SENSENOVA_TWIN_LEG";
const TWIN_SELECTOR: &str =
    "server::gguf_smoke_tests::sensenova_dflash2_http_seeded_twin_matches_plain";
const SENSENOVA_MODEL: &str = "sensenova-loop-gguf";
const TWIN_PROMPT: &str = "The capital of France is";
const TWIN_SEED: u64 = 7;
const TWIN_TOKENS: u32 = 64;
const TWIN_SENTINEL: &str = "sensenova dflash2 twin leg:";
/// One leg loads the model, answers two requests and shuts down; both legs must end inside one
/// 780 s device lease, so each gets well under half of it.
const LEG_WAIT: Duration = Duration::from_secs(360);

type Pipes = (
    std::thread::JoinHandle<Vec<u8>>,
    std::thread::JoinHandle<Vec<u8>>,
);

/// Runs one leg to its end and returns its status with its combined output. The pipes are drained
/// on their own threads while the leg runs, so a talkative leg never blocks on a full pipe, and a
/// leg that outlives `wait` is killed and reported with the output it produced.
async fn leg_output(
    command: &mut std::process::Command,
    leg: &str,
    wait: Duration,
) -> (std::process::ExitStatus, String) {
    let mut child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("the {leg} leg did not start: {error}"));
    let pipes = (
        drain(child.stdout.take().expect("the leg's stdout")),
        drain(child.stderr.take().expect("the leg's stderr")),
    );
    let began = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return (status, drained(pipes)),
            Ok(None) if began.elapsed() < wait => {
                tokio::time::sleep(Duration::from_millis(100)).await
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                panic!(
                    "the {leg} leg did not end within {wait:?}: {}",
                    drained(pipes)
                );
            }
            Err(error) => panic!("the {leg} leg could not be waited on: {error}"),
        }
    }
}

/// Reads a pipe to its end on its own thread and hands back the bytes.
fn drain<R: Read + Send + 'static>(mut pipe: R) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = pipe.read_to_end(&mut bytes);
        bytes
    })
}

/// Joins both pipe readers; a reader that died yields no bytes, which the leg's exit shows.
fn drained(pipes: Pipes) -> String {
    let text = |reader: std::thread::JoinHandle<Vec<u8>>| {
        reader
            .join()
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default()
    };
    format!("{}{}", text(pipes.0), text(pipes.1))
}

/// The server of the twin: one SenseNova-Loop engine over the target GGUF, on the CUDA arm the
/// leg's environment selected (`FIFI_SENSENOVA_CUDA=1`; without it the starter serves on the CPU).
async fn serve_sensenova(
    gguf: &str,
) -> (
    Engine,
    std::net::SocketAddr,
    tokio::task::JoinHandle<std::result::Result<(), super::config::StartupError>>,
) {
    let entry: EngineConfig = serde_json::from_value(json!({
        "id": "sensenova-twin",
        "family": "sensenova",
        "model": SENSENOVA_MODEL,
        "model_dir": gguf,
        "tokenizer_dir": gguf,
        "context_limit": 512
    }))
    .expect("a valid engine entry");
    let (engine, started) = run::start_one(&entry, Some(false))
        .unwrap_or_else(|error| panic!("the SenseNova start refused: {}", error.0));
    let state = std::sync::Arc::new(AppState::new(testkit::API_KEY, vec![started]));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(run::serve(listener, state, std::future::pending()));
    await_ready(address, &engine).await;
    (engine, address, server)
}

/// The drafter's summary in a leg's output. The executor prints
/// `speculate: spec: windows=W … accepted=A emitted=E …` at a boundary once its window count is
/// above zero. The served SenseNova path is the pooled card step, which admits requests while
/// leaving `fifi_sched_windows_total` at zero (measured on the admitted CUDA device, 2026-12-18),
/// so this line is the one measure of the draft step that a leg's output holds.
#[derive(Debug, PartialEq, Eq)]
struct SpecTotals {
    windows: u64,
    accepted: u64,
    emitted: u64,
}

/// `None` when the output holds no summary line, or one that lacks a field.
fn spec_totals(output: &str) -> Option<SpecTotals> {
    let line = output
        .lines()
        .find(|line| line.contains("speculate: spec: windows="))?;
    let field = |name: &str| {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.parse::<u64>().ok())
    };
    Some(SpecTotals {
        windows: field("windows=")?,
        accepted: field("accepted=")?,
        emitted: field("emitted=")?,
    })
}

/// The JSON after the sentinel in one leg's output, without the leg's name. Under `--nocapture`
/// the harness prints the test's name before the test's first output line, so the sentinel is
/// looked for anywhere in a line (measured on the admitted CUDA device, 2026-12-18).
fn leg_result(sentinel: &str, output: &str) -> Value {
    let at = output
        .find(sentinel)
        .unwrap_or_else(|| panic!("no sentinel in the leg's output: {output}"));
    let line = output[at..].lines().next().unwrap_or_default();
    let mut value: Value = serde_json::from_str(line.trim_start_matches(sentinel).trim())
        .expect("the sentinel's JSON");
    value
        .as_object_mut()
        .expect("the sentinel's object")
        .remove("leg");
    value
}

/// One leg, in the process the parent spawned: the real server over `SENSENOVA_GGUF`, the same two
/// seeded requests (`/v1/completions` with logprobs, `/v1/chat/completions`), and the leg's
/// outcome after the sentinel: tokens, logprobs and text of the completion, text and token count of
/// the chat reply.
async fn twin_leg() {
    let leg = std::env::var(TWIN_LEG).unwrap_or_else(|_| panic!("{TWIN_LEG} must name the leg"));
    let gguf = required(SENSENOVA_GGUF);
    let (engine, address, server) = serve_sensenova(&gguf).await;
    let completion = json_call(
        address,
        "POST",
        "/v1/completions",
        &json!({
            "model": SENSENOVA_MODEL,
            "prompt": TWIN_PROMPT,
            "max_tokens": TWIN_TOKENS,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": TWIN_SEED,
            "logprobs": 1,
        }),
    )
    .await;
    let chat = json_call(
        address,
        "POST",
        "/v1/chat/completions",
        &json!({
            "model": SENSENOVA_MODEL,
            "messages": [{"role": "user", "content": TWIN_PROMPT}],
            "max_tokens": TWIN_TOKENS,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": TWIN_SEED,
        }),
    )
    .await;
    let choice = &completion["choices"][0];
    assert!(
        choice["text"].is_string(),
        "no completion text: {completion}"
    );
    assert!(
        choice["logprobs"]["tokens"].is_array(),
        "no completion logprobs: {completion}"
    );
    assert!(
        chat["choices"][0]["message"]["content"].is_string(),
        "no chat text: {chat}"
    );
    println!(
        "{TWIN_SENTINEL} {}",
        json!({
            "leg": leg,
            "completion": {
                "text": choice["text"],
                "finish_reason": choice["finish_reason"],
                "logprobs": choice["logprobs"],
                "completion_tokens": completion["usage"]["completion_tokens"],
            },
            "chat": {
                "text": chat["choices"][0]["message"]["content"],
                "finish_reason": chat["choices"][0]["finish_reason"],
                "completion_tokens": chat["usage"]["completion_tokens"],
            },
        })
    );
    server.abort();
    let _ = engine.shutdown();
}

/// The seeded DFlash2 twin of the opt-in SenseNova-Loop serving path. One process holds one card
/// engine (`card_device.rs`), so the parent runs two children of this test: each starts the real
/// server over `SENSENOVA_GGUF` and answers the same two seeded requests, once with every
/// `FIFI_SENSENOVA_DFLASH2_*` variable and `FIFI_VERIFY_GRAPH` removed (`off`) and once with
/// `FIFI_SENSENOVA_DFLASH2_GGUF` naming the sidecar (`on`).
///
/// A draft step may change how many tokens one decode call commits, never which tokens: the
/// request's seed fixes the sampler's draws and a draft token is accepted only against the
/// target's own logits, so the completion's tokens, logprobs and text and the chat reply's text
/// and token count are the same in both legs. The `on` leg must show the draft step's own two
/// lines, and its summary line must count accepted draft tokens: every accepted draft is a token
/// the target committed without a decode step of its own. The served path is the pooled card step,
/// which counts no `fifi_sched_windows_total`, so the summary line is the measure. A leg that ran
/// zero tests cannot pass.
///
/// Inputs: `SENSENOVA_GGUF` (the target GGUF) and `FIFI_SENSENOVA_DFLASH2_GGUF` (the sidecar), both
/// read here in the parent only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the SenseNova-Loop GGUF, its DFlash2 sidecar and an admitted CUDA device; run with --ignored --exact --test-threads=1"]
async fn sensenova_dflash2_http_seeded_twin_matches_plain() {
    if std::env::var_os(TWIN_LEG).is_some() {
        twin_leg().await;
        return;
    }
    if !crate::kernels::cuda::device_present("the SenseNova DFlash2 twin") {
        eprintln!("sensenova dflash2 twin: no CUDA device, skipping");
        return;
    }
    let gguf = required(SENSENOVA_GGUF);
    let drafter = required(DRAFTER);
    let mut results = Vec::new();
    let mut outputs = Vec::new();
    for leg in ["off", "on"] {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                TWIN_SELECTOR,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(TWIN_LEG, leg)
            .env(SENSENOVA_GGUF, &gguf)
            .env(SENSENOVA_CUDA, "1")
            .env("INFERENCE_CUDA_REQUIRE_DEVICE", "1");
        for (key, _) in std::env::vars_os() {
            let key = key.to_string_lossy();
            if key.starts_with("FIFI_SENSENOVA_DFLASH2_") || key == "FIFI_VERIFY_GRAPH" {
                command.env_remove(key.as_ref());
            }
        }
        if leg == "on" {
            command.env(DRAFTER, &drafter);
        }
        let (status, text) = leg_output(&mut command, leg, LEG_WAIT).await;
        assert!(status.success(), "the {leg} leg failed: {text}");
        assert!(
            text.contains("1 passed"),
            "the {leg} leg ran zero tests: {text}"
        );
        results.push(leg_result(TWIN_SENTINEL, &text));
        outputs.push(text);
    }
    let (off, on) = (&results[0], &results[1]);
    println!("sensenova dflash2 twin: off {off} | on {on}");
    assert_eq!(
        off["completion"], on["completion"],
        "the seeded completion changed under the draft step"
    );
    assert_eq!(
        off["chat"], on["chat"],
        "the seeded chat reply changed under the draft step"
    );
    let spec = spec_totals(&outputs[1]).expect("the on leg shows no draft step summary");
    assert!(
        spec.accepted > 0,
        "the draft step accepted nothing: {spec:?}"
    );
    println!("sensenova dflash2 twin: draft step {spec:?}");
    assert!(
        outputs[1].contains("DFlash2 opt-in (k=") && outputs[1].contains("speculate: "),
        "the on leg shows no draft step: {}",
        outputs[1]
    );
    assert!(
        !outputs[0].contains("DFlash2 opt-in (k=") && !outputs[0].contains("speculate: "),
        "the off leg ran a draft step: {}",
        outputs[0]
    );
}

#[test]
fn spec_totals_reads_the_drafter_summary_line() {
    let output = "noise\nspeculate: spec: windows=9 rows_fed=30 drafted=21 accepted=12 emitted=21 stand_down_no_draft=0 stand_down_no_room=1 acceptance=0.571 tokens_per_step=2.33 | p0=0.800,p1=0.400 | draft=1.20ms/call verify=3.40ms/call\ntest ... ok\n";
    assert_eq!(
        spec_totals(output),
        Some(SpecTotals {
            windows: 9,
            accepted: 12,
            emitted: 21
        })
    );
    assert_eq!(spec_totals("speculate: spec: windows=4 accepted=3\n"), None);
    assert_eq!(
        spec_totals("fifi_sched_windows_total{engine=\"a\"} 12\n"),
        None
    );
}

#[test]
fn a_leg_result_is_the_sentinel_json_without_the_leg_name() {
    let output = "running 1 test\ntest server::gguf_smoke_tests::sensenova_dflash2_http_seeded_twin_matches_plain ... sensenova dflash2 twin leg: {\"leg\":\"off\",\"chat\":{\"completion_tokens\":9}}\nok\ntest result: ok. 1 passed\n";
    assert_eq!(
        leg_result(TWIN_SENTINEL, output),
        json!({"chat": {"completion_tokens": 9}})
    );
    assert!(std::panic::catch_unwind(|| leg_result(TWIN_SENTINEL, "no sentinel here\n")).is_err());
}

const INKLING_GGUF: &str = "INKLING_GGUF";
const INKLING_TOK_DIR: &str = "INKLING_TOK_DIR";
/// Names the leg inside the process the parent spawned (`off`, `on` or `zero`); unset in the parent.
const PARITY_LEG: &str = "FIFI_TEST_SAMPLING_PARITY_LEG";
const PARITY_SELECTOR: &str =
    "server::gguf_smoke_tests::sampling_file_extensions_http_seeded_parity";
const POLICY: &str = "FIFI_SAMPLING_FILE_EXTENSIONS";
const INKLING_MODEL: &str = "inkling2-mini-gguf";
const PARITY_PROMPT: &str = "The capital of France is";
const PARITY_SEEDS: [u64; 3] = [7, 11, 13];
const PARITY_TOKENS: u32 = 48;
/// The fixture file: the Inkling-2 Mini `generation_config.json` (`do_sample: true`,
/// `temperature` 1.0) with the two extension members the policy reads. No checkpoint directory on
/// this host carries them (2026-12-18), so each leg writes its own directory around the real GGUF.
/// The penalty is `PARITY_PENALTY`; keep the two equal.
const PARITY_FILE: &str = r#"{"do_sample": false, "temperature": 1.0, "eos_token_id": 200006, "pad_token_id": 199999, "repetition_penalty": 1.3}"#;
/// Strong enough that the witness (the penalty changes at least one greedy token) is near-certain
/// over `PARITY_TOKENS` steps; within the contract's `(0, 4]`.
const PARITY_PENALTY: f64 = 1.3;
const PARITY_SENTINEL: &str = "sampling file extensions parity leg:";
/// Three legs, each bounded by this, must end inside one device lease: 900 s covers the worst
/// case (3 × 240 s) with the load.
const PARITY_LEG_WAIT: Duration = Duration::from_secs(240);

/// The server of the parity run: one `inkling2_loop` engine over a directory that holds the
/// Inkling-2 Mini GGUF and the fixture `generation_config.json`. This module compiles only in a
/// `native-cuda` Linux build, so the parity is the CUDA arm; the Metal and CPU arms need their
/// own instrument.
async fn serve_inkling2(
    model_dir: &std::path::Path,
    tokenizer_dir: &str,
) -> (
    Engine,
    std::net::SocketAddr,
    tokio::task::JoinHandle<std::result::Result<(), super::config::StartupError>>,
) {
    let entry: EngineConfig = serde_json::from_value(json!({
        "id": "inkling-parity",
        "family": crate::family::inkling::inkling2::FAMILY,
        "model": INKLING_MODEL,
        "model_dir": model_dir,
        "tokenizer_dir": tokenizer_dir,
        "context_limit": 512
    }))
    .expect("a valid engine entry");
    let (engine, started) = run::start_one(&entry, Some(false))
        .unwrap_or_else(|error| panic!("the Inkling start refused: {}", error.0));
    let state = std::sync::Arc::new(AppState::new(testkit::API_KEY, vec![started]));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(run::serve(listener, state, std::future::pending()));
    await_ready(address, &engine).await;
    (engine, address, server)
}

/// The text and the tokens of one completion reply; a reply without them fails.
fn completion(reply: &Value) -> Value {
    let choice = &reply["choices"][0];
    assert!(choice["text"].is_string(), "no completion text: {reply}");
    assert!(
        choice["logprobs"]["tokens"].is_array(),
        "no completion logprobs: {reply}"
    );
    json!({"text": choice["text"], "tokens": choice["logprobs"]["tokens"]})
}

/// One leg, in the process the parent spawned: its fixture directory, the server over it under
/// the leg's policy, then for every seed a request that omits the sampling fields (`file`), one
/// that sets `temperature` 0 and the fixture's `repetition_penalty` (`explicit`) and one that
/// sets `temperature` 0 with the neutral penalty (`unpenalized`), and the engine's `/v1/system`
/// row after the sentinel.
async fn parity_leg() {
    let leg =
        std::env::var(PARITY_LEG).unwrap_or_else(|_| panic!("{PARITY_LEG} must name the leg"));
    let gguf = required(INKLING_GGUF);
    let tokenizer = required(INKLING_TOK_DIR);
    let dir = tempfile::tempdir().expect("the fixture directory");
    let target = std::path::Path::new(&gguf);
    assert!(
        target.is_absolute() && target.extension().is_some_and(|e| e == "gguf"),
        "{INKLING_GGUF} must name a .gguf file by absolute path: {gguf}"
    );
    std::os::unix::fs::symlink(
        target,
        dir.path()
            .join(target.file_name().expect("the GGUF's name")),
    )
    .expect("link the GGUF into the fixture directory");
    std::fs::write(dir.path().join("generation_config.json"), PARITY_FILE)
        .expect("write the fixture file");
    let (engine, address, server) = serve_inkling2(dir.path(), &tokenizer).await;
    let mut file = Vec::new();
    let mut explicit = Vec::new();
    let mut unpenalized = Vec::new();
    for &seed in &PARITY_SEEDS {
        let omitted = json!({
            "model": INKLING_MODEL,
            "prompt": PARITY_PROMPT,
            "max_tokens": PARITY_TOKENS,
            "seed": seed,
            "logprobs": 1,
        });
        let mut set = omitted.clone();
        set["temperature"] = json!(0.0);
        set["repetition_penalty"] = json!(PARITY_PENALTY);
        file.push(completion(
            &json_call(address, "POST", "/v1/completions", &omitted).await,
        ));
        explicit.push(completion(
            &json_call(address, "POST", "/v1/completions", &set).await,
        ));
        set["repetition_penalty"] = json!(1.0);
        unpenalized.push(completion(
            &json_call(address, "POST", "/v1/completions", &set).await,
        ));
    }
    let system = json_call(address, "GET", "/v1/system", &Value::Null).await;
    println!(
        "{PARITY_SENTINEL} {}",
        json!({
            "leg": leg,
            "sampling_defaults": system["engines"][0]["sampling_defaults"],
            "file": file,
            "explicit": explicit,
            "unpenalized": unpenalized,
        })
    );
    server.abort();
    let _ = engine.shutdown();
}

/// The device parity of the sampling-file extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS`).
/// One process holds one card engine, so the parent runs three children of this test, each over
/// its own fixture directory: `off` unsets the switch, `on` sets it to `1` and `zero` sets it to
/// `0`, the documented rollback. Under `on` a request that omits the sampling fields inherits the
/// file's `do_sample: false` (greedy) and `repetition_penalty`, so for every seed it draws the
/// tokens of a request that sets the same two values; `/v1/system` and the start line say the
/// policy was on. Under `off` the same file still starts and resolves to its three-number
/// defaults, and the seeded requests answer alike under `off` and `zero`. A leg that ran zero
/// tests cannot pass. Two witnesses keep the parity from passing over a dropped value: the
/// fixture's penalty changes at least one token of the greedy reply, and the seeded replies under
/// `off` are not all identical, so the omitted-field request samples there.
///
/// Inputs: `INKLING_GGUF` (an Inkling-2 Mini GGUF by absolute path) and `INKLING_TOK_DIR` (its
/// tokenizer bundle), the names the Inkling device tests read. The lease is 900 s.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an Inkling-2 Mini GGUF, its tokenizer bundle and an admitted CUDA device; run with --ignored --exact --test-threads=1"]
async fn sampling_file_extensions_http_seeded_parity() {
    if std::env::var_os(PARITY_LEG).is_some() {
        parity_leg().await;
        return;
    }
    if !crate::kernels::cuda::device_present("the sampling file extensions parity run") {
        eprintln!("sampling file extensions parity: no CUDA device, skipping");
        return;
    }
    let gguf = required(INKLING_GGUF);
    let tokenizer = required(INKLING_TOK_DIR);
    let mut results = Vec::new();
    let mut outputs = Vec::new();
    for (leg, policy) in [("off", None), ("on", Some("1")), ("zero", Some("0"))] {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                PARITY_SELECTOR,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(PARITY_LEG, leg)
            .env(INKLING_GGUF, &gguf)
            .env(INKLING_TOK_DIR, &tokenizer)
            .env("INFERENCE_CUDA_REQUIRE_DEVICE", "1");
        match policy {
            Some(value) => {
                command.env(POLICY, value);
            }
            None => {
                command.env_remove(POLICY);
            }
        }
        let (status, text) = leg_output(&mut command, leg, PARITY_LEG_WAIT).await;
        assert!(status.success(), "the {leg} leg failed: {text}");
        assert!(
            text.contains("1 passed"),
            "the {leg} leg ran zero tests: {text}"
        );
        results.push(leg_result(PARITY_SENTINEL, &text));
        outputs.push(text);
    }
    println!(
        "sampling file extensions parity: {}",
        serde_json::to_string(&results).expect("the legs' JSON")
    );
    let defaults = |leg: usize| results[leg]["sampling_defaults"].clone();
    assert_eq!(
        defaults(1),
        json!({
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "repetition_penalty": PARITY_PENALTY,
            "sampling_file_extensions": true,
        }),
        "the on leg did not resolve the file's extension defaults"
    );
    for leg in [0, 2] {
        assert_eq!(
            defaults(leg),
            json!({
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "repetition_penalty": 1.0,
                "sampling_file_extensions": false,
            }),
            "leg {leg} did not resolve the three-number defaults"
        );
    }
    for (index, &seed) in PARITY_SEEDS.iter().enumerate() {
        assert_eq!(
            &results[1]["file"][index], &results[1]["explicit"][index],
            "seed {seed}: under the switch on, the file's defaults drew other tokens than the explicit greedy request"
        );
        for leg in [0, 2] {
            assert_eq!(
                &results[leg]["explicit"][index], &results[1]["explicit"][index],
                "seed {seed}: the explicit greedy request changed in leg {leg}"
            );
        }
        assert_eq!(
            &results[0]["file"][index], &results[2]["file"][index],
            "seed {seed}: =0 did not restore the off policy"
        );
    }
    assert!(
        PARITY_SEEDS.iter().enumerate().any(|(index, _)| {
            results[1]["unpenalized"][index] != results[1]["explicit"][index]
        }),
        "the fixture's repetition_penalty changed no greedy token: {}",
        results[1]
    );
    assert!(
        results[0]["file"][0] != results[0]["file"][1]
            || results[0]["file"][1] != results[0]["file"][2],
        "the seeded replies under off are all identical, so the omitted-field request does not sample: {}",
        results[0]["file"]
    );
    assert!(
        outputs[1].contains("sampling file extensions on"),
        "the on leg's start line does not state the policy: {}",
        outputs[1]
    );
    for leg in [0, 2] {
        assert!(
            outputs[leg].contains("sampling file extensions off"),
            "leg {leg}'s start line does not state the policy: {}",
            outputs[leg]
        );
    }
}
