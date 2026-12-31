//! Command-line tests of `fifisrv`: configuration errors, startup, a served request, and shutdown.
//! The server runs the `fake` family, which replays a fixed reply and needs no checkpoint.
//! The tests use `kill`, so they run on Unix only.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "sk-cli-test-key-4711";
const KEY_VARIABLE: &str = "ENGINESRV_CLI_TEST_KEY";
const REQUIRE_VARIABLE: &str = "ENGINESRV_REQUIRE_API_KEY";

/// A model directory under the temp dir, so the local-storage check passes whatever the working
/// directory is (a checkout on a network share). The fake family reads nothing from it.
fn model_dir() -> std::path::PathBuf {
    std::env::temp_dir().join("fake-model-dir")
}

fn tokenizer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/server/testdata/tokenizer")
}

fn config_text(listen: &str, family: &str) -> String {
    // The `fake` member belongs to the fake family alone; any other family carries neither
    // `fake` nor `context_limit`.
    let fake = if family == "fake" {
        r#", "fake": {"reply": "Pong."}"#
    } else {
        ""
    };
    format!(
        r#"{{
            "listen": "{listen}",
            "api_key_env": "{KEY_VARIABLE}",
            "engines": [{{
                "id": "e1", "model": "demo", "family": "{family}",
                "model_dir": "{model}", "tokenizer_dir": "{}"{fake}
            }}]
        }}"#,
        tokenizer_dir().display(),
        model = model_dir().display()
    )
}

fn write_config(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("fifisrv.json");
    std::fs::write(&path, text).expect("write config");
    path
}

/// `require_key` false leaves the default in place: the server starts and serves with no
/// credential.
fn command(args: &[&str], key: Option<&str>, require_key: bool) -> Command {
    command_with_requirement(args, key, require_key.then_some("1"))
}

/// The command with `ENGINESRV_REQUIRE_API_KEY` set to `require`, or removed for `None`.
fn command_with_requirement(args: &[&str], key: Option<&str>, require: Option<&str>) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_fifisrv"));
    command.args(args).env_remove(KEY_VARIABLE);
    match require {
        Some(value) => {
            command.env(REQUIRE_VARIABLE, value);
        }
        None => {
            command.env_remove(REQUIRE_VARIABLE);
        }
    }
    if let Some(key) = key {
        command.env(KEY_VARIABLE, key);
    }
    command
}

fn wait_for_exit(child: &mut Child) -> Option<ExitStatus> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().expect("poll the child") {
            return Some(status);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Runs the binary to its end and returns the exit code and the standard error text.
/// The exit code is `None` when the process did not exit in time or died by a signal.
fn fail(args: &[&str], key: Option<&str>) -> (Option<i32>, String) {
    fail_with(args, key, true)
}

fn fail_with(args: &[&str], key: Option<&str>, require_key: bool) -> (Option<i32>, String) {
    fail_requiring(args, key, require_key.then_some("1"))
}

/// `fail_with` for a start whose `ENGINESRV_REQUIRE_API_KEY` holds `require`.
fn fail_requiring(
    args: &[&str],
    key: Option<&str>,
    require: Option<&str>,
) -> (Option<i32>, String) {
    let mut child = command_with_requirement(args, key, require)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fifisrv");
    let status = wait_for_exit(&mut child);
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut stderr)
        .expect("read stderr");
    (status.and_then(|status| status.code()), stderr)
}

#[test]
fn a_missing_config_argument_prints_the_usage_and_fails() {
    let (code, stderr) = fail(&[], Some(KEY));
    assert_eq!(code, Some(1));
    assert!(
        stderr.contains("usage: fifisrv --config <path>"),
        "{stderr}"
    );
}

#[test]
fn a_missing_config_file_names_the_path() {
    let (code, stderr) = fail(&["--config", "/nonexistent/fifisrv.json"], Some(KEY));
    assert_eq!(code, Some(1));
    assert!(stderr.contains("/nonexistent/fifisrv.json"), "{stderr}");
}

#[test]
fn a_missing_key_variable_stops_startup_and_names_the_variable() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_config(dir.path(), &config_text("127.0.0.1:0", "fake"));
    let (code, stderr) = fail(&["--config", path.to_str().expect("utf-8")], None);
    assert_eq!(code, Some(1));
    assert!(stderr.contains(KEY_VARIABLE), "{stderr}");
}

#[test]
fn an_unsupported_family_stops_startup() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_config(dir.path(), &config_text("127.0.0.1:0", "flash-next"));
    let (code, stderr) = fail(&["--config", path.to_str().expect("utf-8")], Some(KEY));
    assert_eq!(code, Some(1));
    assert!(stderr.contains("flash-next"), "{stderr}");
    assert!(stderr.contains("does not support"), "{stderr}");
}

#[test]
fn an_address_in_use_stops_startup() {
    let holder = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let listen = holder.local_addr().expect("address").to_string();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_config(dir.path(), &config_text(&listen, "fake"));
    let (code, stderr) = fail(&["--config", path.to_str().expect("utf-8")], Some(KEY));
    assert_eq!(code, Some(1));
    assert!(stderr.contains(&listen), "{stderr}");
}

/// A running `fifisrv` and the address that it printed. Dropping it kills the process.
struct Running {
    child: Child,
    address: String,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Starts the server and waits up to ten seconds for its banner. The guard owns the child from
/// the spawn on, so a wrong banner or a silent child never leaves a process behind.
fn start(dir: &Path) -> Running {
    start_with(dir, Some(KEY), true)
}

fn start_with(dir: &Path, key: Option<&str>, require_key: bool) -> Running {
    let path = write_config(dir, &config_text("127.0.0.1:0", "fake"));
    let mut running = Running {
        child: command(
            &["--config", path.to_str().expect("utf-8")],
            key,
            require_key,
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fifisrv"),
        address: String::new(),
    };
    let stdout = running.child.stdout.take().expect("stdout");
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let read = BufReader::new(stdout).read_line(&mut line);
        let _ = sender.send(read.map(|_| line));
    });
    let line = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("the server printed no banner within ten seconds")
        .expect("read the banner");
    running.address = line
        .trim()
        .strip_prefix("fifisrv listening on ")
        .unwrap_or_else(|| panic!("unexpected banner {line:?}"))
        .to_string();
    running
}

fn exchange(address: &str, request: &str) -> String {
    let mut socket = std::net::TcpStream::connect(address).expect("connect");
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    socket.write_all(request.as_bytes()).expect("write");
    let mut answer = String::new();
    socket.read_to_string(&mut answer).expect("read");
    answer
}

/// Sends the named signal and returns the exit code and the standard error text of the server.
/// The exit code is `None` when the server did not exit in time or died by a signal.
fn stop_with(mut running: Running, signal: &str) -> (Option<i32>, String) {
    let status = Command::new("kill")
        .args([signal, &running.child.id().to_string()])
        .status()
        .expect("run kill");
    assert!(status.success());
    let exit = wait_for_exit(&mut running.child);
    let mut stderr = String::new();
    running
        .child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut stderr)
        .expect("read stderr");
    (exit.and_then(|status| status.code()), stderr)
}

#[test]
fn the_server_serves_a_chat_request_and_exits_with_code_zero_on_sigterm() {
    let dir = tempfile::tempdir().expect("tempdir");
    let running = start(dir.path());
    let health = exchange(
        &running.address,
        "GET /health HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
    );
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");
    let body = r#"{"model":"demo","messages":[{"role":"user","content":"ping"}]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let reply = exchange(&running.address, &request);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains(r#""content":"Pong.""#), "{reply}");
    let rejected = exchange(
        &running.address,
        "GET /v1/models HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n",
    );
    assert!(rejected.starts_with("HTTP/1.1 401"), "{rejected}");
    let (code, stderr) = stop_with(running, "-TERM");
    assert_eq!(code, Some(0), "SIGTERM must end with code 0: {stderr}");
    assert!(!stderr.contains(KEY), "the key reached the log");
}

#[test]
fn a_start_that_requires_no_key_serves_a_request_without_a_credential() {
    let dir = tempfile::tempdir().expect("tempdir");
    let running = start_with(dir.path(), None, false);
    let reply = exchange(
        &running.address,
        "GET /v1/models HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let body = r#"{"model":"demo","messages":[{"role":"user","content":"ping"}]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let reply = exchange(&running.address, &request);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains(r#""content":"Pong.""#), "{reply}");
    // The start line tells a start that requires no key from one that requires a key.
    let (code, stderr) = stop_with(running, "-TERM");
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stderr.contains("api key: not required"), "{stderr}");
}

#[test]
fn an_unrecognized_key_requirement_value_stops_startup() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_config(dir.path(), &config_text("127.0.0.1:0", "fake"));
    let (code, stderr) = fail_requiring(
        &["--config", path.to_str().expect("utf-8")],
        Some(KEY),
        Some("yes"),
    );
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains(REQUIRE_VARIABLE), "{stderr}");
    assert!(
        stderr.contains("must be 1, true, on, 0, false or off"),
        "{stderr}"
    );
}

#[test]
fn a_start_that_requires_no_key_refuses_a_non_loopback_listen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let text =
        config_text("192.0.2.5:0", "fake").replace(r#""listen""#, r#""allow_lan": true, "listen""#);
    let path = write_config(dir.path(), &text);
    let (code, stderr) = fail_with(&["--config", path.to_str().expect("utf-8")], None, false);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("must stay on loopback"), "{stderr}");
}

#[test]
fn a_sigint_right_after_the_banner_ends_the_server_with_code_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let running = start(dir.path());
    let (code, stderr) = stop_with(running, "-INT");
    assert_eq!(code, Some(0), "SIGINT must end with code 0: {stderr}");
    assert!(!stderr.contains(KEY), "the key reached the log");
}

#[test]
fn a_sigterm_right_after_the_banner_ends_the_server_with_code_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let running = start(dir.path());
    let (code, stderr) = stop_with(running, "-TERM");
    assert_eq!(code, Some(0), "SIGTERM must end with code 0: {stderr}");
}
