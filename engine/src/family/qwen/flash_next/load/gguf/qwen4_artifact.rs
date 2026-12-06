//! The published Qwen4-35B-A3B Q4_K shards a probe may open, and the digest check that proves
//! it. This adds a second, fully verified identity beside the Flash-Next pin; it never relaxes
//! the first. Every shard the opened model reports is verified, not only the file that was
//! named, because the largest shard holds most of the weights and the n-gram table.
//!
//! Identity and tokenization are host concerns: nothing here needs a device, so the prompt a
//! probe compares can be produced without building the CUDA backend.

use std::path::{Path, PathBuf};

/// File-name suffix and sha256 of each published shard, in order.
const QWEN4_SHARDS: [(&str, &str); 3] = [
    (
        "-00001-of-00003.gguf",
        "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
    ),
    (
        "-00002-of-00003.gguf",
        "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
    ),
    (
        "-00003-of-00003.gguf",
        "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
    ),
];

/// The digest of a file read in bounded chunks: the largest shard is 28 GB, so it is never held
/// in memory the way the single-file pin of the Flash-Next artifact is.
fn digest_file(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .unwrap_or_else(|error| panic!("cannot open {}: {error}", path.display()));
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; 8 << 20];
    loop {
        let read = file
            .read(&mut chunk)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    format!("{:x}", hasher.finalize())
}

/// Refuses any opened file that is not one of the three published shards, and any set that is
/// not all three of them. `named` is the shard the caller asked for; it must be among them.
pub(crate) fn assert_published(paths: &[PathBuf], named: &Path) {
    assert!(
        paths.iter().any(|path| path == named),
        "the named shard {named:?} is not among the opened files {paths:?}"
    );
    let mut seen = [false; QWEN4_SHARDS.len()];
    for path in paths {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let Some((index, (_, expected))) = QWEN4_SHARDS
            .iter()
            .enumerate()
            .find(|(_, (suffix, _))| name.ends_with(suffix))
        else {
            panic!("{name} is not a published Qwen4 shard");
        };
        assert_eq!(
            digest_file(path),
            *expected,
            "unexpected digest for {name}"
        );
        seen[index] = true;
    }
    assert!(
        seen.iter().all(|seen| *seen),
        "the opened set is not the three published shards: {seen:?}"
    );
}

/// The prompt a Qwen4 probe compares is the engine's own tokenization, never a literal and never
/// another implementation's: this writes the ids of `FIFI_QWEN4_PROMPT_TEXT` from the verified
/// published shards, for the oracle dumper to consume.
#[test]
#[ignore = "requires the verified published Qwen4 shards"]
fn qwen4_prompt_ids_from_the_engine_tokenizer() {
    let path = std::env::var_os("FIFI_QWEN4_GGUF")
        .expect("FIFI_QWEN4_GGUF names the published first shard");
    let model = super::GgufModel::open(Path::new(&path)).unwrap().unwrap();
    assert_published(model.weights.paths(), Path::new(&path));
    let text = std::env::var("FIFI_QWEN4_PROMPT_TEXT")
        .unwrap_or_else(|_| "The capital of France is".to_string());
    let bundle = crate::tokenizer::gguf::bundle_from_gguf_for(
        Path::new(&path),
        crate::family::QWEN4_PROTOCOL,
    )
    .expect("the engine's Qwen4 tokenizer binding");
    let ids = bundle.tokenizer().encode(&text).expect("encode");
    assert!(!ids.is_empty(), "the prompt encodes to no tokens");
    let json = serde_json::json!({ "text": text, "ids": ids });
    println!("{json}");
    if let Some(out) = std::env::var_os("FIFI_QWEN4_PROMPT_IDS_OUT") {
        std::fs::write(out, serde_json::to_vec(&json).unwrap()).unwrap();
    }
}
