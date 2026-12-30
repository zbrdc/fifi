//! Launch counters of the K-row verify window path in test builds, per kernel identity.
//!
//! A bitwise-equal output cannot tell the K-row path from K single-row launches, so a negative
//! control needs a count of what ran. Counted where the dispatch decides, at enqueue
//! or capture. A replay of a captured graph does not count again. Test builds only: the serving
//! path counts nothing.
#![cfg_attr(not(all(test, feature = "native-cuda")), allow(dead_code))]

/// The launches the K-row path adds, by identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowKernel {
    ArgmaxRows,
    StatusFold,
    PackRows,
    /// `router_logits_k` with a logit stride other than `n_expert` (beta and alpha written into the
    /// `[K][ld]` row).
    RouterStrided,
    /// `verify_greedy_k`: the device-side comparison of the pair tokens with the window ids.
    VerifyGreedy,
    /// `shortlist_parts_rows_k` and `shortlist_final_rows_k`: one launch of the K-row shortlist.
    ShortlistRows,
}

/// How many launches of each kernel identity one context has enqueued since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RowLaunches {
    pub(crate) argmax_rows: u64,
    pub(crate) status_fold: u64,
    pub(crate) pack_rows: u64,
    pub(crate) router_strided: u64,
    pub(crate) verify_greedy: u64,
    pub(crate) shortlist_rows: u64,
}

impl RowLaunches {
    /// Counts one launch of `kernel`.
    pub(crate) fn record(&mut self, kernel: RowKernel) {
        let slot = match kernel {
            RowKernel::ArgmaxRows => &mut self.argmax_rows,
            RowKernel::StatusFold => &mut self.status_fold,
            RowKernel::PackRows => &mut self.pack_rows,
            RowKernel::RouterStrided => &mut self.router_strided,
            RowKernel::VerifyGreedy => &mut self.verify_greedy,
            RowKernel::ShortlistRows => &mut self.shortlist_rows,
        };
        *slot += 1;
    }

    /// One line for a record.
    pub(crate) fn describe(&self) -> String {
        format!(
            "argmax_rows={} status_fold={} pack_rows={} router_strided={} verify_greedy={} \
             shortlist_rows={}",
            self.argmax_rows,
            self.status_fold,
            self.pack_rows,
            self.router_strided,
            self.verify_greedy,
            self.shortlist_rows
        )
    }
}

#[cfg(test)]
mod tests;
