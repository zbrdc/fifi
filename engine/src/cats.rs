//! Cats for an operator's terminal, and for nowhere else.
//!
//! No response body, header or event carries a cat. A captured standard error never carries one
//! either: a worker's last stderr line is quoted into responses as the cause of a failure.
//! Thus only a terminal gets a cat.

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

fn rare_at(terminal: bool, nanos: u32) -> Option<&'static str> {
    (terminal && nanos.is_multiple_of(8)).then(|| pick(nanos / 8))
}

/// The cat that precedes a failure an operator reads on a terminal: about one
/// time in eight, and never on a captured standard error.
pub fn failure(terminal: bool) -> Option<&'static str> {
    rare_at(terminal, now_nanos())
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
    fn captured_stderr_never_gets_a_cat() {
        assert!((0..64u32).all(|nanos| rare_at(false, nanos).is_none()));
    }

    #[test]
    fn a_terminal_gets_an_ascii_cat_about_one_time_in_eight() {
        assert!(CATS.iter().all(|cat| !cat.is_empty() && cat.is_ascii()));
        let reached: BTreeSet<&str> = (0..CATS.len() as u32).map(pick).collect();
        assert_eq!(reached.len(), CATS.len());
        assert_eq!(
            (0..16u32).filter_map(|nanos| rare_at(true, nanos)).count(),
            2
        );
    }
}
