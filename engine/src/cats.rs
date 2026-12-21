//! Cats: small, rare, and never on a wire.
//!
//! A cat reaches an operator's terminal only. No response body, header or
//! event carries one, so no client and no contract can see it.

/// One-line cats. A clock reading picks one.
const CATS: [&str; 6] = [
    "=^.^=",
    "^..^",
    "/\\_/\\  (=^.^=)",
    "~(=^..^)",
    "(=^-^=)",
    "/\\_/\\  ( -.-)  zzz",
];

/// The cat that greets an operator who starts the server on a terminal.
pub const AWAKE: &str = "/\\_/\\  fifi is awake";

fn now_nanos() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.subsec_nanos())
}

fn pick(nanos: u32) -> &'static str {
    CATS[nanos as usize % CATS.len()]
}

fn rare_at(nanos: u32) -> Option<&'static str> {
    nanos.is_multiple_of(8).then(|| pick(nanos / 8))
}

/// A cat for a message that deserves one: about one time in eight.
pub fn rare() -> Option<&'static str> {
    rare_at(now_nanos())
}

/// A cat on demand.
pub fn any() -> &'static str {
    pick(now_nanos())
}

#[cfg(test)]
mod tests {
    use super::{CATS, pick, rare_at};
    use std::collections::BTreeSet;

    #[test]
    fn every_cat_is_ascii_the_clock_reaches_each_one_and_rare_is_one_in_eight() {
        assert!(CATS.iter().all(|cat| !cat.is_empty() && cat.is_ascii()));
        let reached: BTreeSet<&str> = (0..CATS.len() as u32).map(pick).collect();
        assert_eq!(reached.len(), CATS.len());
        assert_eq!((0..16u32).filter_map(rare_at).count(), 2);
    }
}
