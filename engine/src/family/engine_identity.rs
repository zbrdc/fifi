//! One started engine: the operator's configured name and a runtime identity that is unique to
//! this start (design: `doc/explanation/identity-contracts.md`, R2a).
//!
//! The configured id (`x-engine`) is the operator's name. The id is reused across restarts and may
//! exist in several processes, so it identifies no running engine. The instance id is minted once
//! per started engine by the process that runs it and never repeats. A supervised child mints its
//! own and reports it on its `/v1/engines` row, which the front's health poll reads. Neither id is
//! a compatibility digest or a tenant boundary, and no admission, reuse or compatibility decision
//! reads them. Everything a consumer can see is behind `FIFI_ENGINE_IDENTITY`, default off.

use super::switch_table::switch_table;
use serde::Serialize;
use sha2::Digest as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

switch_table! {
    /// The per-engine identity: the `instance_id` of an engine row and, later, of a receipt.
    pub(crate) enum EngineIdentity {
        Enabled = "FIFI_ENGINE_IDENTITY", false;
    }
}

/// One started engine. `configured_id` is the operator's name. `instance_id` is unique to
/// this start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct EngineInstance {
    pub(crate) configured_id: String,
    /// SHA-256 over the process nonce, the start sequence and the configured id, as hex.
    pub(crate) instance_id: String,
    pub(crate) pid: u32,
    /// The order in which this process started engines, from 0.
    pub(crate) sequence: u64,
}

static PROCESS_NONCE: OnceLock<[u8; 32]> = OnceLock::new();
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// The identity of one engine starting now. No two calls return the same `instance_id`: the
/// sequence advances within the process and the nonce differs between processes.
pub(crate) fn mint(configured_id: &str) -> EngineInstance {
    let sequence = SEQUENCE.fetch_add(1, Ordering::SeqCst);
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"fifi-engine-instance-v1\n");
    hasher.update(process_nonce());
    hasher.update(sequence.to_le_bytes());
    hasher.update(configured_id.as_bytes());
    EngineInstance {
        configured_id: configured_id.to_string(),
        instance_id: format!("{:x}", hasher.finalize()),
        pid: std::process::id(),
        sequence,
    }
}

/// Per-process entropy: the standard library's randomly keyed hasher, the process id and the
/// wall clock. Two processes would need all three to match to share a nonce.
fn process_nonce() -> [u8; 32] {
    *PROCESS_NONCE.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut keyed = std::collections::hash_map::RandomState::new().build_hasher();
        keyed.write_u64(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let mut hasher = sha2::Sha256::new();
        hasher.update(b"fifi-process-nonce-v1\n");
        hasher.update(keyed.finish().to_le_bytes());
        hasher.update(std::process::id().to_le_bytes());
        hasher.update(nanos.to_le_bytes());
        hasher.finalize().into()
    })
}

/// This test binary, one named test, with `FIFI_ENGINE_IDENTITY=1`: the on-path of the
/// production callers without an environment change racing the tests that read the switch.
#[cfg(all(feature = "server", test))]
pub(crate) fn run_test_with_the_switch_on(test: &str) {
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([test, "--exact", "--test-threads=1"])
        .env("FIFI_ENGINE_IDENTITY", "1")
        .output()
        .expect("run the test binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{test}: {stdout}{stderr}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_named_and_off_unless_the_environment_turns_it_on() {
        assert_eq!(EngineIdentity::Enabled.name(), "FIFI_ENGINE_IDENTITY");
        if std::env::var_os("FIFI_ENGINE_IDENTITY").is_none() {
            assert!(!EngineIdentity::Enabled.on());
        }
    }

    #[test]
    fn two_starts_of_one_configured_id_get_different_instance_ids() {
        let first = mint("chat");
        let second = mint("chat");
        assert_eq!(first.configured_id, "chat");
        assert_eq!(first.pid, std::process::id());
        assert_eq!(first.instance_id.len(), 64);
        assert!(second.sequence > first.sequence);
        assert_ne!(first.instance_id, second.instance_id);
    }

    /// The child half of the cross-process test: prints one instance id and does nothing else.
    #[test]
    fn a_child_process_prints_the_instance_id_of_one_configured_id() {
        let Some(configured) = std::env::var_os("FIFI_TEST_MINT_CONFIGURED") else {
            return;
        };
        let instance = mint(&configured.to_string_lossy());
        println!(
            "fifi-test-instance {} {}",
            instance.configured_id, instance.instance_id
        );
    }

    /// Two processes mint the same configured id: the ids differ, each a full SHA-256 hex.
    #[test]
    fn two_processes_mint_different_instance_ids_for_one_configured_id() {
        let mut ids = Vec::new();
        for _ in 0..2 {
            let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
                .args([
                    "family::engine_identity::tests::a_child_process_prints_the_instance_id_of_one_configured_id",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("FIFI_TEST_MINT_CONFIGURED", "chat")
                .output()
                .expect("run the test binary");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}{stderr}"
            );
            let text = stdout.to_string();
            // The harness writes "test <name> ... " without a newline before the test's own
            // output, so the marker is not at the start of its line.
            let line = text
                .split_once("fifi-test-instance ")
                .and_then(|(_, line)| line.lines().next())
                .expect("the child's line");
            let (configured, id) = line.split_once(' ').expect("configured id and instance id");
            assert_eq!(configured, "chat");
            assert_eq!(id.len(), 64);
            assert!(id.bytes().all(|byte| byte.is_ascii_hexdigit()), "{id}");
            ids.push(id.to_string());
        }
        assert_ne!(ids[0], ids[1]);
    }
}
