//! Request parsing and reply rendering for `POST /v1/score`.
//!
//! The endpoint is a documented `fifi` extension. Text and token inputs are exclusive per
//! region; sampling fields are refused because the score is always the raw model distribution.

use super::error::ServerError;
use super::messages::bad;
use super::validate::{count, flag};
use crate::family::scoring::{ScoreOutput, TokenScore};
use serde_json::{Map, Value, json};

/// A prompt or continuation given as text or as tokenizer ids.
#[derive(Debug)]
pub(super) enum TextOrTokens {
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Debug)]
pub(super) struct ScoreInput {
    pub(super) prompt: TextOrTokens,
    pub(super) continuation: Option<TextOrTokens>,
    pub(super) top_n: usize,
    pub(super) include_prompt_logprobs: bool,
}

/// Fields that would make the result a sampling-transformed distribution. They are refused
/// rather than ignored: a caller that asks for temperature must not receive an untransformed
/// score labelled as if it had been applied.
const SAMPLING_FIELDS: [&str; 20] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "seed",
    "stop",
    "stop_tokens",
    "logprobs",
    "best_of",
    "n",
    "max_tokens",
    "min_tokens",
    "echo",
    "suffix",
    "stream_options",
];

/// Fields that would constrain the token distribution through a grammar. The score is the raw
/// model distribution, so these are refused rather than ignored: a grammar-shaped request must
/// not receive an unconstrained score labelled as if the grammar had run.
const GRAMMAR_FIELDS: [&str; 7] = [
    "grammar",
    "grammar_json",
    "json_schema",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
];

pub(super) fn parse_score(object: &Map<String, Value>) -> Result<ScoreInput, ServerError> {
    if let Some(field) = SAMPLING_FIELDS
        .iter()
        .find(|field| object.get(**field).is_some_and(|value| !value.is_null()))
    {
        return Err(bad(format!(
            "score reports raw model probabilities; sampling field '{field}' is not supported"
        )));
    }
    let response_format_constrains = match object.get("response_format") {
        None | Some(Value::Null) => false,
        Some(Value::Object(fmt)) => {
            !matches!(fmt.get("type"), Some(Value::String(kind)) if kind == "text")
        }
        Some(_) => true,
    };
    if response_format_constrains {
        return Err(bad(
            "score reports the raw model distribution; grammar field 'response_format' is not supported",
        ));
    }
    if let Some(field) = GRAMMAR_FIELDS
        .iter()
        .find(|field| object.get(**field).is_some_and(|value| !value.is_null()))
    {
        return Err(bad(format!(
            "score reports the raw model distribution; grammar field '{field}' is not supported"
        )));
    }
    if flag(object, "stream")? {
        return Err(bad("score does not stream"));
    }
    let prompt = text_or_tokens(object, "prompt", "prompt_tokens")?
        .ok_or_else(|| bad("prompt or prompt_tokens is required"))?;
    let continuation = text_or_tokens(object, "continuation", "continuation_tokens")?;
    let top_n = count(object, "top_n", 0)?.unwrap_or(5);
    let top_n = usize::try_from(top_n).map_err(|_| bad("top_n is too large"))?;
    if top_n > 100 {
        return Err(bad("top_n must be at most 100"));
    }
    let include_prompt_logprobs = flag(object, "include_prompt_logprobs")?;
    Ok(ScoreInput {
        prompt,
        continuation,
        top_n,
        include_prompt_logprobs,
    })
}

fn text_or_tokens(
    object: &Map<String, Value>,
    text_field: &str,
    tokens_field: &str,
) -> Result<Option<TextOrTokens>, ServerError> {
    match (object.get(text_field), object.get(tokens_field)) {
        (Some(_), Some(_)) => Err(bad(format!(
            "{text_field} and {tokens_field} cannot both be set"
        ))),
        (Some(Value::String(text)), None) => Ok(Some(TextOrTokens::Text(text.clone()))),
        (Some(_), None) => Err(bad(format!("{text_field} must be a string"))),
        (None, Some(Value::Array(items))) => {
            Ok(Some(TextOrTokens::Tokens(token_ids(items, tokens_field)?)))
        }
        (None, Some(_)) => Err(bad(format!("{tokens_field} must be an array"))),
        (None, None) => Ok(None),
    }
}

fn token_ids(items: &[Value], field: &str) -> Result<Vec<u32>, ServerError> {
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            item.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| bad(format!("{field}[{index}] must be a non-negative integer")))
        })
        .collect()
}

/// The wire reply. `nll`, `mean_logprob`, `perplexity`, and `entropy` are `null` when the
/// continuation is empty; `prompt_logprobs[0]` is always `null`.
pub(super) fn score_reply(model: &str, output: ScoreOutput) -> Value {
    let prompt_logprobs: Vec<Value> = output
        .prompt
        .iter()
        .map(|record| record.as_ref().map_or(Value::Null, token_reply))
        .collect();
    let continuation: Vec<Value> = output.continuation.iter().map(token_reply).collect();
    json!({
        "object": "score",
        "model": model,
        "prompt_tokens": output.prompt_tokens,
        "continuation_tokens": output.continuation_tokens,
        "prompt_logprobs": prompt_logprobs,
        "continuation": continuation,
        "nll": output.nll,
        "mean_logprob": output.mean_logprob,
        "perplexity": output.perplexity,
        "entropy": output.entropy,
        "bits": output.bits,
        "continuation_bytes": output.continuation_bytes,
        "bpb": output.bpb,
        "usage": {
            "prompt_tokens": output.prompt_tokens,
            "scored_tokens": output.continuation_tokens,
            "total_tokens": output.prompt_tokens.saturating_add(output.continuation_tokens),
        }
    })
}

fn token_reply(record: &TokenScore) -> Value {
    json!({
        "position": record.position,
        "token": record.token,
        "logprob": record.logprob,
        "argmax": record.argmax,
        "runner_up": record.runner_up,
        "margin": record.margin,
        "entropy": record.entropy,
        "bytes": record.bytes,
        "top_logprobs": record.top_logprobs.iter().map(|entry| json!({
            "token": entry.token,
            "logprob": entry.logprob,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn text_and_tokens_are_exclusive_per_region() {
        assert!(parse_score(&object(json!({"prompt": "x", "prompt_tokens": [1]}))).is_err());
        assert!(
            parse_score(&object(
                json!({"prompt_tokens": [1, 2], "continuation_tokens": [3]})
            ))
            .is_ok()
        );
    }

    #[test]
    fn sampling_fields_are_refused() {
        let error = parse_score(&object(json!({"prompt": "x", "top_p": 0.9}))).unwrap_err();
        assert!(format!("{error:?}").contains("raw model probabilities"));
    }

    #[test]
    fn grammar_fields_are_refused_as_unconstrained_scoring() {
        assert!(
            parse_score(&object(
                json!({"prompt": "x", "response_format": {"type": "text"}})
            ))
            .is_ok()
        );
        for bad_rf in [
            json!({}),
            json!({"type": "json_object"}),
            json!({"type": "json_schema"}),
            json!("text"),
        ] {
            let error = parse_score(&object(json!({"prompt": "x", "response_format": bad_rf})))
                .unwrap_err();
            let text = format!("{error:?}");
            assert!(text.contains("raw model distribution"), "{text}");
            assert!(text.contains("response_format"), "{text}");
        }
        for field in ["grammar", "guided_json"] {
            let error = parse_score(&object(json!({"prompt": "x", field: {}}))).unwrap_err();
            let text = format!("{error:?}");
            assert!(text.contains("raw model distribution"), "{field}: {text}");
            assert!(text.contains(field), "{field}: {text}");
        }
    }

    #[test]
    fn top_n_is_bounded_and_defaults_to_five() {
        assert_eq!(
            parse_score(&object(json!({"prompt": "x"}))).unwrap().top_n,
            5
        );
        assert!(parse_score(&object(json!({"prompt": "x", "top_n": 200}))).is_err());
        assert!(parse_score(&object(json!({"prompt": "x", "top_n": -1}))).is_err());
    }
}
