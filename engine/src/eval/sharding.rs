//! Deterministic corpus sharding for resumable evaluation.
//!
//! Sorting before sharding makes the partition depend only on the corpus and the
//! selection filters. Therefore, independently admitted jobs reproduce the same
//! shards on any device.

use super::corpus::DocumentRecord;
use super::provenance::ShardRef;

/// Sorts the selection by document id and keeps one deterministic shard of it.
pub fn select_shard(
    selected: &mut Vec<&DocumentRecord>,
    shard: Option<(usize, usize)>,
    split: &str,
) -> Result<Option<ShardRef>, String> {
    selected.sort_by(|left, right| left.id.cmp(&right.id));
    let Some((index, count)) = shard else {
        return Ok(None);
    };
    if count == 0 || index >= count {
        return Err(format!(
            "--shard must be INDEX/COUNT with INDEX < COUNT; got {index}/{count}"
        ));
    }
    let total = selected.len();
    *selected = selected
        .iter()
        .enumerate()
        .filter(|(position, _)| position % count == index)
        .map(|(_, record)| *record)
        .collect();
    if selected.is_empty() {
        return Err(format!(
            "shard {index}/{count} selects no documents of the {total} selected for split '{split}'"
        ));
    }
    Ok(Some(ShardRef {
        index: index as u32,
        count: count as u32,
    }))
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use crate::property::model::{SequenceModel, run_sequence};
    use crate::property::report::{
        PropertyRun, bounded_cases, replay_hint, rotating_seed, stable_seed, started,
    };
    use crate::property::shrink::ddmin;

    /// Independent reference model: a document's shard is its rank among the
    /// sorted ids, modulo the shard count.
    fn reference_shard_index(sorted_ids: &[&str], id: &str, count: usize) -> usize {
        let rank = sorted_ids.iter().filter(|other| **other < id).count();
        rank % count
    }

    /// The sharding invariant over a complete partition: every document in
    /// exactly one shard, each shard sorted, no unexpected documents. Shared
    /// by the generated campaign and its negative controls.
    fn check_partition(shards: &[Vec<String>], expected: &[String]) -> Result<(), String> {
        let mut seen = std::collections::BTreeMap::new();
        for (index, shard) in shards.iter().enumerate() {
            let mut previous: Option<&str> = None;
            for id in shard {
                if let Some(prior) = previous
                    && prior >= id.as_str()
                {
                    return Err(format!("shard {index} is not sorted at {id}"));
                }
                previous = Some(id.as_str());
                if seen.insert(id.clone(), index).is_some() {
                    return Err(format!("document {id} appears in more than one shard"));
                }
            }
        }
        for id in expected {
            if !seen.contains_key(id) {
                return Err(format!("document {id} is missing from the partition"));
            }
        }
        if seen.len() != expected.len() {
            return Err("the partition carries an unexpected document".to_string());
        }
        Ok(())
    }

    /// Deterministic generated case: (shuffled ids, shard count) from one seed.
    /// Seeded and reproducible, independent of the production ordering.
    fn generated_case(seed: u64) -> (Vec<String>, usize) {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let count = 1 + (next() % 8) as usize;
        let total = count + (next() % 32) as usize;
        let mut ids: Vec<String> = (0..total).map(|i| format!("doc-{i:04}")).collect();
        for i in (1..ids.len()).rev() {
            let j = (next() as usize) % (i + 1);
            ids.swap(i, j);
        }
        (ids, count)
    }

    fn record(id: &str) -> DocumentRecord {
        DocumentRecord {
            id: id.to_string(),
            domain: "general_text".to_string(),
            language: None,
            split: "development".to_string(),
            source: "generated".to_string(),
            license: None,
            date: None,
            notes: None,
            text: "x".to_string(),
        }
    }

    /// The production sharding under the shared sequence-model contract: one op
    /// is one generated case; `apply` selects every shard through the production
    /// `select_shard` and compares each against the independent reference.
    #[derive(Default)]
    struct ShardModel {
        ids: Vec<String>,
        shards: Vec<Vec<String>>,
        documents: u64,
        shards_total: u64,
    }

    impl SequenceModel for ShardModel {
        type Op = u64;

        fn apply(&mut self, op: &Self::Op) -> Result<(), String> {
            let (ids, count) = generated_case(*op);
            let records: Vec<DocumentRecord> = ids.iter().map(|id| record(id)).collect();
            let mut sorted: Vec<&str> = ids.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            let mut shards: Vec<Vec<String>> = Vec::new();
            for index in 0..count {
                let mut selected: Vec<&DocumentRecord> = records.iter().collect();
                select_shard(&mut selected, Some((index, count)), "development")
                    .map_err(|reason| format!("seed {op} shard {index}/{count}: {reason}"))?;
                let shard: Vec<String> = selected.iter().map(|record| record.id.clone()).collect();
                for id in &shard {
                    if reference_shard_index(&sorted, id, count) != index {
                        return Err(format!("seed {op}: {id} must belong to shard {index}"));
                    }
                }
                shards.push(shard);
            }
            self.ids = ids;
            self.shards = shards;
            self.documents += records.len() as u64;
            self.shards_total += count as u64;
            Ok(())
        }

        fn check(&self) -> Result<(), String> {
            check_partition(&self.shards, &self.ids)
        }
    }

    /// Generated property campaign in the shared harness: every shard of every
    /// generated case matches the independent reference model, and the complete
    /// partition covers each document exactly once. Rotating seeds, bounded
    /// cases, ddmin on failure, replay hints, and a receipt.
    #[test]
    fn sharding_partition_shared_property_campaign() {
        const NAME: &str = "eval.sharding.partition";
        let seed = stable_seed(NAME);
        let cases = bounded_cases();
        let started = started();
        let mut documents = 0u64;
        let mut shards_total = 0u64;
        for case in 0..cases {
            let mut model = ShardModel::default();
            let ops: Vec<u64> = (0..4)
                .map(|index| rotating_seed(NAME, u64::from(case) * 4 + index))
                .collect();
            if let Err(failure) = run_sequence(&mut model, &ops) {
                let minimized = ddmin(&ops, |sequence| {
                    let mut fresh = ShardModel::default();
                    run_sequence(&mut fresh, sequence).is_err()
                });
                panic!(
                    "{failure}; minimized {:?} (attempts {}); {}",
                    minimized.value,
                    minimized.attempts,
                    replay_hint(NAME, seed, &minimized.value)
                );
            }
            documents += model.documents;
            shards_total += model.shards_total;
        }
        PropertyRun::new(
            NAME,
            seed,
            cases,
            started.elapsed(),
            vec![("documents", documents), ("shards", shards_total)],
        )
        .finish();
    }

    /// Negative control: the same predicate must reject a dropped document and
    /// a duplicated one, proving the generated property is not vacuous.
    #[test]
    fn the_partition_predicate_rejects_dropped_and_duplicated_documents() {
        let ids: Vec<String> = (0..6).map(|i| format!("doc-{i:04}")).collect();
        let mut sorted: Vec<&str> = ids.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        let good: Vec<Vec<String>> = (0..3)
            .map(|index| {
                ids.iter()
                    .filter(|id| reference_shard_index(&sorted, id, 3) == index)
                    .cloned()
                    .collect()
            })
            .collect();
        check_partition(&good, &ids).expect("the reference partition is valid");

        let mut dropped = good.clone();
        dropped[0].pop();
        assert!(
            check_partition(&dropped, &ids).is_err(),
            "a dropped document must be rejected"
        );

        let mut duplicated = good.clone();
        let stray = duplicated[1][0].clone();
        duplicated[2].push(stray);
        duplicated[2].sort();
        assert!(
            check_partition(&duplicated, &ids).is_err(),
            "a duplicated document must be rejected"
        );
    }

    /// Boundary: a shard count above the document count refuses, so an empty
    /// shard can never be published as a complete run.
    #[test]
    fn a_shard_count_above_the_document_count_refuses() {
        let records: Vec<DocumentRecord> = (0..3).map(|i| record(&format!("doc-{i:04}"))).collect();
        let mut selected: Vec<&DocumentRecord> = records.iter().collect();
        let error = select_shard(&mut selected, Some((3, 4)), "development")
            .expect_err("an empty shard must refuse");
        assert!(error.contains("selects no documents"), "{error}");
    }
}
