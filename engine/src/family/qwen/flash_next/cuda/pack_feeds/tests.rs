use crate::{EngError, family::step::input_rows::PendingTokenQueue};

#[test]
fn pending_rows_serve_their_own_token_once() {
    let mut pending: PendingTokenQueue<&str, ()> = PendingTokenQueue::default();
    pending.push_ready(7, "rows");
    assert_eq!(pending.take_with(7, |_| unreachable!()).unwrap(), "rows");
    assert!(matches!(
        pending.take_with(7, |_| unreachable!()),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn rows_read_for_another_token_are_refused_and_kept() {
    let mut pending: PendingTokenQueue<&str, ()> = PendingTokenQueue::default();
    pending.push_ready(7, "rows");
    assert!(matches!(
        pending.take_with(8, |_| unreachable!()),
        Err(EngError::BadRequest(text)) if text.contains("token 8")
    ));
    // The queue keeps its row: a mismatched take is a caller bug, not a reason to drop
    // the row the real token still needs.
    assert_eq!(pending.len(), 1);
    assert_eq!(pending.take_with(7, |_| unreachable!()).unwrap(), "rows");
    let mut empty: PendingTokenQueue<(), ()> = PendingTokenQueue::default();
    assert!(empty.take_with(1, |_| unreachable!()).is_err());
}
