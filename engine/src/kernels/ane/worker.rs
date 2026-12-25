//! Asynchronous `Send + Sync` Apple Neural Engine worker thread for Metal+ANE co-execution.
//!
//! Owns one dedicated OS thread that executes submitted ANE evaluations concurrently with Metal
//! GPU command buffers. Callers submit `(Arc<AneProgram>, Arc<AneSurface>, Arc<AneSurface>)` and
//! receive a [`AneTicket`] whose [`AneTicket::wait`] joins the ANE completion and reports eval ns.

use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use crate::EngError;

use super::{AneProgram, AneSurface};

struct Job {
    program: Arc<AneProgram>,
    input: Arc<AneSurface>,
    output: Arc<AneSurface>,
    reply: Sender<Result<u64, EngError>>,
}

/// Completion handle for an in-flight asynchronous ANE evaluation.
///
/// A ticket dropped without calling [`Self::wait`] blocks until the in-flight ANE job finishes.
/// Thus nothing overwrites the caller's shared `IOSurface` buffers while ANE is still running.
pub(crate) struct AneTicket {
    rx: Option<Receiver<Result<u64, EngError>>>,
}

impl AneTicket {
    /// Blocks until the ANE evaluation finishes, returning its hardware elapsed nanoseconds.
    pub(crate) fn wait(mut self) -> Result<u64, EngError> {
        let rx = self.rx.take().ok_or_else(|| EngError::Backend {
            operation: "ane worker wait",
            message: "ANE ticket already awaited".to_owned(),
        })?;
        rx.recv().map_err(|_| EngError::Backend {
            operation: "ane worker wait",
            message: "ANE worker thread terminated before completing evaluation".to_owned(),
        })?
    }
}

impl Drop for AneTicket {
    fn drop(&mut self) {
        if let Some(rx) = self.rx.take() {
            let _ = rx.recv();
        }
    }
}

/// Dedicated background worker thread for overlapping ANE evaluations with Metal GPU execution.
pub(crate) struct AneWorker {
    tx: Option<Sender<Job>>,
    join: Option<JoinHandle<()>>,
}

impl AneWorker {
    /// Spawns a new `Send` ANE worker thread.
    pub(crate) fn spawn() -> Result<Self, EngError> {
        let (tx, rx) = mpsc::channel::<Job>();
        let join = thread::Builder::new()
            .name("fifi-ane-worker".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let res = job.program.eval_sync(&job.input, &job.output);
                    let _ = job.reply.send(res);
                }
            })
            .map_err(|error| EngError::Backend {
                operation: "ane worker spawn",
                message: format!("failed to spawn ANE worker thread: {error}"),
            })?;
        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    /// Submits an ANE evaluation asynchronously, returning a [`AneTicket`] immediately so the
    /// caller can encode and run Metal GPU work concurrently.
    pub(crate) fn submit(
        &self,
        program: Arc<AneProgram>,
        input: Arc<AneSurface>,
        output: Arc<AneSurface>,
    ) -> Result<AneTicket, EngError> {
        let (reply, rx) = mpsc::channel();
        let tx = self.tx.as_ref().ok_or_else(|| EngError::Backend {
            operation: "ane worker submit",
            message: "ANE worker has been shut down".to_owned(),
        })?;
        tx.send(Job {
            program,
            input,
            output,
            reply,
        })
        .map_err(|_| EngError::Backend {
            operation: "ane worker submit",
            message: "ANE worker channel closed".to_owned(),
        })?;
        Ok(AneTicket { rx: Some(rx) })
    }
}

impl Drop for AneWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}
