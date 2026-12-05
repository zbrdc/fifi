# Reusable qualification manifests (exploration, 2026-12-05)

Status: exploration for a slice after R1. No engine code, nothing default-on, nothing that gates
R1 integration.

## Why

The battery on `a663edb8b` shows the gap. Its receipt records the commit, the platform
(`uname -sm`), the Mac host, each arm's label, exit code, duration and log path, and the start and
end time. Three of its four red arms are inherited from main and the fourth is load-dependent.
Telling those apart, and reusing another lane's result, meant comparing logs from three lanes by
hand. A result is reusable only when the reader knows exactly what was built, how, and where it
ran.

## What a manifest would hold

Three identities, each a digest over canonical JSON, in the same tagged-digest style R1 already
uses (`digest_of(tag, value)` in `engine/src/family/execution_identity.rs`).

1. **Source identity.** Commit, tree hash, dirty-state digest (hash of the working-tree diff plus
   the untracked file list), submodule state. `BuildIdentity.dirty` is a bool today, which says
   that the tree was dirty but not in what way.
2. **Build configuration identity.** What `BuildIdentity` already names (`version`, `commit`,
   `dirty`, `rustc`, `backends`, `cuda_toolkit`, `cuda_runtime`, `driver`) plus what it does not:
   `Cargo.lock` hash, feature set, profile (dev or release, debug info, incremental), target
   triple, `RUSTFLAGS` and `CARGO_PROFILE_*`, and for the container arms the image digest. The gate
   script pins `CTR_IMAGE=sha256:feff5d69…` but does not write it into the receipt.
3. **Test-environment identity.** Host and machine identity, kernel release, CPU model and count,
   memory limit, the gates interpreter and its package-set digest, and device presence (none, or
   GPU model, driver and CUDA version). Today the gates interpreter lacks `transformers`, and no
   receipt records the interpreter or its packages.

Annotations that are not identity: lock wait, host load, concurrent lanes, wall-clock time. They
explain a result; they do not key it.

## Reuse rule

- Two runs are comparable when all three digests match.
- A pass is reusable by another lane when that lane asks for the same manifest and a stored result
  carries it. A mismatch names the differing part ("same source, different container image").
- Inherited red becomes visible: a manifest for main's own tree lets a lane show that its result
  equals main's.

## Fit with R1

- `ExecutionIdentity` is the identity of one load inside a process. A manifest is its file-level
  counterpart for a test run, sharing the build part with `BuildIdentity` and the same `schema`
  and tagged-digest vocabulary.
- `ExecutionProfile` (what can execute) and `ExecutionReceipt` (what happened in one request)
  already separate capability from observation. The manifest separates what was built from what a
  run observed.
- Missing pieces: tree and dirty digests, lockfile and profile identity, environment identity, a
  canonical serialization, and a store.

## Open questions

- Who may assert a pass for a manifest, and where results live: lane directory, coordinator queue,
  or a shared index?
- How is the host identified without putting hostnames or credentials into a shared record?
- Is the device a fourth identity, or part of the environment?
- What does a manifest cost: one JSON file beside `receipt.txt` per run?
- What re-run policy covers flakiness, given the KV disk lock failure recorded in
  `analysis/kv-disk-lock-test-failures.md`?

## Next step (not R1)

A prototype that writes `manifest.json` beside `receipt.txt` in one gate run and compares two
runs, before any engine type is added.
