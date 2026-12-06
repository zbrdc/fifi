//! Text utilities the server serves beside inference.
//!
//! These modules read text and report on it. None of them changes a prompt, and none of them is
//! part of tokenization: the tokenizer renders and encodes the bytes a client sent.

pub mod spellcheck;
