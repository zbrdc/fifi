//! The sequence, the position, the poison rule and the greedy draw of the token driver, on fakes.

use super::{
    TokenDriver,
    fakes::{FakeDevice, FakeFeeds, LOGITS, POSITIONS, SAMPLER_VOCAB, STREAM, shape},
};
use crate::{
    EngError,
    family::{
        sampler::Sampler,
        session::{TokenStepper, sample_logits},
    },
};

fn driver() -> TokenDriver<FakeDevice, FakeFeeds> {
    TokenDriver::new(FakeDevice::default(), FakeFeeds::default(), shape()).unwrap()
}

#[test]
fn a_fed_token_runs_the_start_the_layers_around_the_ple_update_and_no_head() {
    let mut driver = driver();
    driver.feed(3).unwrap();
    assert_eq!(
        driver.device().log,
        [
            "params 3 0",
            "stream",
            "ple_embedding",
            "begin",
            "layers 0..2 @0",
            "read_stream",
            "write_back",
            "layers 2..4 @0",
            "health",
        ]
    );
    assert_eq!(driver.fed(), 1);
    // The update saw the stream after layers 0 and 1: 3 + 1 + 2.
    assert_eq!(driver.feeds().updates, [(3, vec![6.0; STREAM])]);
}

#[test]
fn the_logits_token_runs_the_head_and_the_row_follows_the_update() {
    let mut driver = driver();
    let row = driver.logits(3).unwrap();
    let log = &driver.device().log;
    assert_eq!(
        &log[log.len() - 3..],
        ["head", "read_logits", "health"].map(String::from)
    );
    // 3 + (1 + 2) + 0.5 + (3 + 4) = 13.5 on every value; value i is 13.5 * i.
    assert_eq!(row.len(), LOGITS);
    for (i, value) in row.iter().enumerate() {
        assert_eq!(*value, 13.5 * i as f32);
    }
}

#[test]
fn the_position_advances_per_token_and_reaches_the_device_and_the_layers() {
    let mut driver = driver();
    driver.feed(1).unwrap();
    driver.feed(2).unwrap();
    let log = &driver.device().log;
    assert!(log.contains(&"params 2 1".to_string()), "{log:?}");
    assert!(log.contains(&"layers 2..4 @1".to_string()), "{log:?}");
    assert_eq!(driver.fed(), 2);
}

#[test]
fn a_token_outside_the_sampler_vocabulary_is_refused_before_any_device_write() {
    let mut driver = driver();
    let error = driver.feed(SAMPLER_VOCAB as u32).unwrap_err();
    assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
    assert!(driver.device().log.is_empty());
    assert_eq!(driver.fed(), 0);
    // Not poisoned: a valid token goes through.
    driver.feed(1).unwrap();
    assert_eq!(driver.fed(), 1);
}

#[test]
fn a_device_failure_poisons_the_driver_until_reset() {
    let mut driver = driver();
    driver.feed(1).unwrap();
    driver.device.fail = Some("layers");
    assert!(matches!(
        driver.feed(2).unwrap_err(),
        EngError::Backend { .. }
    ));
    assert_eq!(driver.fed(), 1, "a failed token is not fed");
    let again = driver.feed(2).unwrap_err();
    assert!(
        matches!(&again, EngError::BadRequest(text) if text.contains("needs a reset")),
        "{again:?}"
    );
    driver.reset().unwrap();
    assert_eq!((driver.device().resets, driver.feeds().resets), (1, 1));
    assert_eq!(driver.fed(), 0);
    driver.feed(2).unwrap();
    assert_eq!(driver.fed(), 1);
    let log = &driver.device().log;
    assert!(log.contains(&"params 2 0".to_string()), "{log:?}");
}

/// Every failure after the first write to the card poisons the driver, whichever call it is in.
#[test]
fn a_failure_at_any_device_call_after_the_first_write_poisons() {
    for call in [
        "params",
        "stream",
        "begin",
        "layers",
        "read_stream",
        "write_back",
        "health",
    ] {
        let mut driver = driver();
        driver.device.fail = Some(call);
        assert!(driver.feed(1).is_err(), "{call}");
        assert_eq!(driver.fed(), 0, "{call}");
        let again = driver.feed(1).unwrap_err();
        assert!(
            matches!(&again, EngError::BadRequest(text) if text.contains("needs a reset")),
            "{call}: {again:?}"
        );
        driver.reset().unwrap();
        driver.feed(1).unwrap();
    }
}

/// The head and its read-back run only for a logits token.
#[test]
fn a_failure_at_the_head_or_the_logits_read_poisons_a_logits_token() {
    for call in ["head", "read_logits"] {
        let mut driver = driver();
        driver.device.fail = Some(call);
        assert!(driver.logits(1).is_err(), "{call}");
        assert_eq!(driver.fed(), 0, "{call}");
        assert!(driver.feed(1).is_err(), "{call}: poisoned");
        driver.reset().unwrap();
        assert_eq!(driver.logits(1).unwrap().len(), super::fakes::LOGITS);
    }
}

#[test]
fn a_failed_ple_update_poisons_and_keeps_the_position() {
    let mut driver = driver();
    driver.feeds.fail_update = true;
    assert!(matches!(
        driver.feed(1).unwrap_err(),
        EngError::Checkpoint(_)
    ));
    assert_eq!(driver.fed(), 0);
    assert!(driver.feed(1).is_err());
    driver.reset().unwrap();
    driver.feeds.fail_update = false;
    driver.feed(1).unwrap();
}

#[test]
fn the_phases_of_a_token_are_timed_and_a_fed_token_has_no_head_time() {
    let mut driver = driver();
    driver.feed(1).unwrap();
    assert_eq!(driver.last_times().head, std::time::Duration::ZERO);
    assert_eq!(driver.bank_misses(), None);
}

#[test]
fn a_failed_health_check_poisons_and_does_not_advance() {
    let mut driver = driver();
    driver.device.fail = Some("health");
    driver.logits(1).unwrap_err();
    assert_eq!(driver.fed(), 0);
    assert!(driver.feed(1).is_err());
}

#[test]
fn a_host_read_failure_leaves_the_driver_usable() {
    let mut driver = driver();
    driver.feeds.fail_begin = Some(4);
    assert!(matches!(
        driver.feed(4).unwrap_err(),
        EngError::Checkpoint(_)
    ));
    assert!(driver.device().log.is_empty());
    driver.feed(1).unwrap();
}

#[test]
fn a_ple_update_of_the_wrong_width_is_refused_and_poisons() {
    let mut driver = driver();
    driver.feeds.update_width = Some(STREAM - 1);
    assert!(driver.feed(1).is_err());
    assert_eq!(driver.fed(), 0);
    assert!(driver.feed(1).is_err());
}

#[test]
fn the_caches_bound_the_tokens_and_the_refusal_does_not_poison() {
    let mut driver = driver();
    for _ in 0..POSITIONS {
        driver.feed(1).unwrap();
    }
    assert!(matches!(
        driver.feed(1).unwrap_err(),
        EngError::ContextLimit(_)
    ));
    assert_eq!(driver.fed(), POSITIONS);
    driver.reset().unwrap();
    driver.feed(1).unwrap();
}

#[test]
fn greedy_draws_within_the_sampler_vocabulary_not_from_the_padded_head() {
    let mut driver = driver();
    let mut sampler = Sampler::greedy();
    let token = driver.next_token(1, &mut sampler, SAMPLER_VOCAB).unwrap();
    // The row is increasing, so the head's own argmax is its last id, above the vocabulary.
    assert_eq!(token as usize, SAMPLER_VOCAB - 1);
    driver.reset().unwrap();
    let row = driver.logits(1).unwrap();
    assert_eq!(row.len(), LOGITS);
    assert_eq!(
        sample_logits("t", &row, &mut Sampler::greedy(), SAMPLER_VOCAB).unwrap(),
        token
    );
    let narrow = sample_logits("t", &row[..2], &mut Sampler::greedy(), SAMPLER_VOCAB);
    assert!(matches!(narrow, Err(EngError::Backend { .. })));
}

#[test]
fn a_compact_token_scores_the_device_row_without_reading_it() {
    let mut driver = driver();
    driver.device.compact = true;
    assert!(driver.supports_compact_scoring());
    let row = driver.compact_row(3, 1, SAMPLER_VOCAB).unwrap().unwrap();
    assert_eq!(row.argmax, 1);
    assert_eq!(row.top.len(), 2);
    assert_eq!(driver.device.compact_calls, [(1, SAMPLER_VOCAB)]);
    let log = &driver.device().log;
    assert_eq!(
        &log[log.len() - 3..],
        ["head", "compact_row 1 6", "health"].map(String::from)
    );
    assert!(!log.iter().any(|line| line == "read_logits"), "{log:?}");
    assert_eq!(driver.fed(), 1);
}

#[test]
fn a_compact_token_refuses_the_vocabulary_before_any_device_write() {
    let mut driver = driver();
    driver.device.compact = true;
    for sampler_vocab in [1, super::fakes::LOGITS + 1] {
        let error = driver.compact_row(3, 1, sampler_vocab).unwrap_err();
        assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
        assert!(driver.device().log.is_empty());
        assert_eq!(driver.fed(), 0);
    }
    driver.compact_row(3, 1, SAMPLER_VOCAB).unwrap().unwrap();
    assert_eq!(driver.fed(), 1);
}

#[test]
fn greedy_device_path_skips_logits_and_second_health_read_after_first_margin() {
    let mut driver = driver();
    driver.device.takes_tokens = true;
    driver.device.greedy_id = 4;
    let mut sampler = Sampler::greedy();

    // First greedy token still reads logits to latch the first-token top-2 margin.
    let first = driver.next_token(1, &mut sampler, SAMPLER_VOCAB).unwrap();
    assert_eq!(first as usize, SAMPLER_VOCAB - 1);
    assert!(driver.device().log.iter().any(|line| line == "read_logits"));
    assert!(driver.device().greedy_calls.is_empty());

    // Subsequent unconstrained greedy tokens take the 8-byte device greedy path once.
    let mark = driver.device().log.len();
    let second = driver
        .next_token(first, &mut sampler, SAMPLER_VOCAB)
        .unwrap();
    assert_eq!(second, 4);
    assert_eq!(driver.device().greedy_calls, [SAMPLER_VOCAB]);
    let tail = &driver.device().log[mark..];
    assert_eq!(
        &tail[tail.len() - 2..],
        ["head", "greedy_token 6"].map(String::from)
    );
    assert!(!tail.iter().any(|line| line == "read_logits"), "{tail:?}");
    assert!(!tail.iter().any(|line| line == "health"), "{tail:?}");
    assert_eq!(driver.fed(), 2);
}

#[test]
fn greedy_device_path_validates_vocab_before_mutating_state_or_poisoning() {
    let mut driver = driver();
    driver.device.takes_tokens = true;
    driver.device.greedy_id = 2;
    for bad in [0, SAMPLER_VOCAB + 1] {
        let err = driver.greedy_token(1, bad).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        assert!(driver.device().log.is_empty());
        assert_eq!(driver.fed(), 0);
    }
    assert_eq!(driver.greedy_token(1, SAMPLER_VOCAB).unwrap(), 2);
    assert_eq!(driver.fed(), 1);
}

#[test]
fn a_device_without_the_compact_capability_returns_none() {
    let mut driver = driver();
    assert!(!driver.supports_compact_scoring());
    assert!(driver.compact_row(3, 1, SAMPLER_VOCAB).unwrap().is_none());
    assert!(driver.device().log.is_empty());
    assert_eq!(driver.fed(), 0);
}

#[test]
fn a_compact_device_that_returns_none_is_refused_and_poisons() {
    let mut driver = driver();
    driver.device.compact = true;
    driver.device.compact_none = true;
    let error = driver.compact_row(3, 1, SAMPLER_VOCAB).unwrap_err();
    assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
    assert_eq!(driver.fed(), 0);
    assert!(driver.compact_row(3, 1, SAMPLER_VOCAB).is_err());
    driver.reset().unwrap();
    driver.device.compact_none = false;
    driver.compact_row(3, 1, SAMPLER_VOCAB).unwrap().unwrap();
}

#[cfg(feature = "native-cuda")]
#[test]
fn flash_device_step_defers_health_drain_and_wires_shortlist_and_masked_hooks() {
    use std::cell::{Cell, RefCell};

    use crate::family::kv_disk::RecurrenceDescriptor;
    use crate::family::qwen::flash_next::cuda::driver::{
        FlashDeviceStep, FlashStateDevice, StartSink, StateIo, StateSlot, TokenDevice, TokenDriver,
        TokenFeeds, TokenFeedsFork,
    };
    use crate::family::sampler::SamplingParams;
    use crate::family::scoring::CompactRow;
    use crate::family::step::snapshot::SnapshotShape;
    use crate::family::step::stepper::DeviceStep;
    use crate::tokenizer::LogitBitmask;

    #[derive(Default)]
    struct ForkFeeds(FakeFeeds);
    impl TokenFeeds for ForkFeeds {
        fn begin(&mut self, token: u32) -> Result<super::StartVectors, EngError> {
            self.0.begin(token)
        }
        fn ple_update(&mut self, token: u32, stream: &[f32]) -> Result<Vec<f32>, EngError> {
            self.0.ple_update(token, stream)
        }
        fn reset(&mut self) {
            self.0.reset();
        }
    }
    impl TokenFeedsFork for ForkFeeds {
        fn fork_fresh(&self) -> Self {
            Self::default()
        }
    }

    struct StateFake {
        inner: FakeDevice,
        shortlist_res: RefCell<Option<Result<Option<u32>, EngError>>>,
        health_calls: Cell<usize>,
        health_err: Cell<bool>,
        poisoned: Cell<bool>,
    }

    impl crate::family::mem::accounting_report::AccountingOwner for StateFake {}
    impl StartSink for StateFake {
        fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
            self.inner.write_step_params(token, pos)
        }
        fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
            self.inner.write_stream(stream)
        }
        fn write_ple_embedding(&mut self, emb: &[f32]) -> Result<(), EngError> {
            self.inner.write_ple_embedding(emb)
        }
    }
    impl TokenDevice for StateFake {
        fn begin_token(&mut self) -> Result<(), EngError> {
            self.inner.begin_token()
        }
        fn layers(&mut self, r: std::ops::Range<usize>, p: usize) -> Result<(), EngError> {
            self.inner.layers(r, p)
        }
        fn read_stream(&mut self) -> Result<Vec<f32>, EngError> {
            self.inner.read_stream()
        }
        fn write_stream_back(&mut self, s: &[f32]) -> Result<(), EngError> {
            self.inner.write_stream_back(s)
        }
        fn head(&mut self) -> Result<(), EngError> {
            self.inner.head()
        }
        fn read_logits(&mut self) -> Result<Vec<f32>, EngError> {
            self.inner.read_logits()
        }
        fn compact_vocab(&self) -> Option<usize> {
            self.inner.compact_vocab()
        }
        fn compact_row(&mut self, s: u32, v: usize) -> Result<Option<CompactRow>, EngError> {
            self.inner.compact_row(s, v)
        }
        fn takes_shortlist(&self) -> bool {
            true
        }
        fn shortlist_token(&self, _: &mut Sampler, _: usize) -> Result<Option<u32>, EngError> {
            self.shortlist_res
                .borrow_mut()
                .take()
                .unwrap_or(Ok(Some(2)))
        }
        fn shortlist_token_masked(
            &self,
            _: &mut Sampler,
            _: &LogitBitmask,
            _: usize,
        ) -> Result<Option<u32>, EngError> {
            self.shortlist_res
                .borrow_mut()
                .take()
                .unwrap_or(Ok(Some(4)))
        }
        fn finish_resident_head(&self) -> Result<(), EngError> {
            self.health_calls.set(self.health_calls.get() + 1);
            if self.health_err.replace(false) {
                self.poisoned.set(true);
                return Err(EngError::ModelOutput("status fault".to_owned()));
            }
            Ok(())
        }
        fn check_health(&mut self) -> Result<(), EngError> {
            self.inner.check_health()
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.poisoned.set(false);
            self.inner.reset()
        }
    }
    impl StateIo for StateFake {
        fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>, EngError> {
            Ok(vec![])
        }
        fn fixed_state_bytes(&self) -> u64 {
            0
        }
        fn write_fixed_state(&mut self, _: &[(StateSlot, Vec<u8>)]) -> Result<(), EngError> {
            Ok(())
        }
        fn device_snapshot_shape(&self, _: usize) -> Option<Result<SnapshotShape, EngError>> {
            Some(Ok(SnapshotShape {
                recurrent_kind: None,
                ring: None,
                record: None,
                extra_fixed: None,
                visits: vec![],
                visit_transforms: vec![],
                position_encoding: None,
                recurrence: RecurrenceDescriptor::stock(),
            }))
        }
    }
    impl FlashStateDevice for StateFake {
        type StatePart = ();
        fn new_state_part(&mut self) -> Result<(), EngError> {
            Ok(())
        }
        fn swap_state_part(&mut self, _: &mut ()) {}
        fn state_bytes(&self) -> u64 {
            0
        }
        fn embedding_rows(&self) -> usize {
            SAMPLER_VOCAB
        }
        fn state_is_poisoned(&self) -> bool {
            self.poisoned.get()
        }
        fn sync_stream(&self) -> Result<(), EngError> {
            Ok(())
        }
    }

    let inner = FakeDevice {
        compact: true,
        ..FakeDevice::default()
    };
    let dev = StateFake {
        inner,
        shortlist_res: RefCell::new(None),
        health_calls: Cell::new(0),
        health_err: Cell::new(false),
        poisoned: Cell::new(false),
    };
    let driver = TokenDriver::new(dev, ForkFeeds::default(), shape()).unwrap();
    let mut step = FlashDeviceStep::new(driver).unwrap();
    assert!(step.takes_shortlist());
    assert!(step.takes_masked_shortlist());

    // compact_row already drained inline health, so after_decode_sync is a no-op.
    step.compact_row(1, 2, 0, SAMPLER_VOCAB).unwrap().unwrap();
    step.after_decode_sync().unwrap();
    assert_eq!(step.driver.device().health_calls.get(), 0);

    // Full-row logits fallback still executes read_logits + inline health.
    let _ = step.logits(1, 1).unwrap();
    assert!(
        step.driver
            .device()
            .inner
            .log
            .iter()
            .any(|line| line == "read_logits")
    );
    assert_eq!(step.driver.device().health_calls.get(), 0);

    // decode_to_logits defers health drain until sample_from_logits runs.
    let mut s = Sampler::new(SamplingParams::new(0.8, 0.9, 4).unwrap(), 1);
    step.decode_to_logits(1, 2).unwrap();
    assert_eq!(step.driver.device().health_calls.get(), 0);
    assert_eq!(step.sample_from_logits(&mut s, SAMPLER_VOCAB).unwrap(), 2);
    assert_eq!(step.driver.device().health_calls.get(), 1);

    // Masked shortlist rejects vocab > SAMPLER_VOCAB and drains pending health; happy path returns 4.
    let mask = LogitBitmask::all_allowed(SAMPLER_VOCAB);
    step.decode_to_logits(2, 3).unwrap();
    assert!(matches!(
        step.sample_from_logits_masked(&mut s, &mask, SAMPLER_VOCAB + 1),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(step.driver.device().health_calls.get(), 2);
    step.decode_to_logits(2, 3).unwrap();
    assert_eq!(
        step.sample_from_logits_masked(&mut s, &mask, SAMPLER_VOCAB)
            .unwrap(),
        4
    );
    assert_eq!(step.driver.device().health_calls.get(), 3);

    // Unmasked shortlist rejects sampler_vocab == 0 and drains pending health.
    step.decode_to_logits(2, 3).unwrap();
    assert!(matches!(
        step.sample_from_logits(&mut s, 0),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(step.driver.device().health_calls.get(), 4);

    // Shortlist Ok(None) and Err still run finish_resident_head once.
    step.decode_to_logits(2, 4).unwrap();
    *step.driver.device().shortlist_res.borrow_mut() = Some(Ok(None));
    assert!(matches!(
        step.sample_from_logits(&mut s, SAMPLER_VOCAB),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(step.driver.device().health_calls.get(), 5);

    step.decode_to_logits(2, 5).unwrap();
    *step.driver.device().shortlist_res.borrow_mut() = Some(Err(EngError::Backend {
        operation: "fake",
        message: "boom".to_owned(),
    }));
    assert!(
        step.sample_from_logits_masked(&mut s, &mask, SAMPLER_VOCAB)
            .is_err()
    );
    assert_eq!(step.driver.device().health_calls.get(), 6);

    // Health error poisons device; next call mirrors poisoned flag without draining health.
    step.decode_to_logits(2, 5).unwrap();
    step.driver.device().health_err.set(true);
    assert!(matches!(
        step.sample_from_logits(&mut s, SAMPLER_VOCAB),
        Err(EngError::ModelOutput(_))
    ));
    assert_eq!(step.driver.device().health_calls.get(), 7);
    assert!(step.driver.device().state_is_poisoned());
    assert!(matches!(
        step.decode_to_logits(2, 5),
        Err(EngError::BadRequest(_))
    ));
    step.after_decode_sync().unwrap();
    assert_eq!(step.driver.device().health_calls.get(), 7);
}
