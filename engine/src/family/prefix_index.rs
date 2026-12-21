use std::collections::HashMap;
use std::sync::Arc;

/// Upgrade threshold from a compact inline `Vec` to a `HashMap` on high-fanout radix nodes.
const INLINE_CHILDREN_MAX: usize = 8;

enum Children {
    Empty,
    Inline(Vec<(u32, usize)>),
    Map(HashMap<u32, usize>),
}

impl Children {
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Inline(v) => v.is_empty(),
            Self::Map(m) => m.is_empty(),
        }
    }

    fn get(&self, token: u32) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Inline(v) => v
                .iter()
                .find(|&&(tok, _)| tok == token)
                .map(|&(_, idx)| idx),
            Self::Map(m) => m.get(&token).copied(),
        }
    }

    fn insert(&mut self, token: u32, child: usize) {
        match self {
            Self::Empty => *self = Self::Inline(vec![(token, child)]),
            Self::Inline(v) => {
                if let Some(entry) = v.iter_mut().find(|(tok, _)| *tok == token) {
                    entry.1 = child;
                    return;
                }
                if v.len() >= INLINE_CHILDREN_MAX {
                    let mut map = HashMap::with_capacity(v.len() + 1);
                    for (tok, idx) in v.drain(..) {
                        map.insert(tok, idx);
                    }
                    map.insert(token, child);
                    *self = Self::Map(map);
                } else {
                    v.push((token, child));
                }
            }
            Self::Map(m) => {
                m.insert(token, child);
            }
        }
    }

    fn remove(&mut self, token: u32) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Inline(v) => {
                let pos = v.iter().position(|&(tok, _)| tok == token)?;
                let (_, idx) = v.swap_remove(pos);
                if v.is_empty() {
                    *self = Self::Empty;
                }
                Some(idx)
            }
            Self::Map(m) => {
                let idx = m.remove(&token)?;
                if m.is_empty() {
                    *self = Self::Empty;
                }
                Some(idx)
            }
        }
    }

    fn sole_child(&self) -> Option<(u32, usize)> {
        match self {
            Self::Inline(v) if v.len() == 1 => Some(v[0]),
            Self::Map(m) if m.len() == 1 => m.iter().next().map(|(&tok, &idx)| (tok, idx)),
            _ => None,
        }
    }

    fn for_each_child(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::Empty => {}
            Self::Inline(v) => {
                for &(_, idx) in v {
                    f(idx);
                }
            }
            Self::Map(m) => {
                for &idx in m.values() {
                    f(idx);
                }
            }
        }
    }
}

struct Node<V> {
    /// Backing token slice owned by an inserted key. `edge[edge_start..edge_end]` is this edge.
    edge: Arc<[u32]>,
    edge_start: usize,
    edge_end: usize,
    /// Total token depth from root to the end of this node's edge (`0` for root).
    depth: usize,
    /// Maximum key length among all live terminal values in this subtree (`0` with none).
    max_key_len: usize,
    /// Arena index of a terminal node achieving `max_key_len` (`0` for `max_key_len == 0`).
    max_leaf_node: usize,
    children: Children,
    values: Vec<V>,
}

impl<V> Node<V> {
    fn root() -> Self {
        Self {
            edge: Arc::from([]),
            edge_start: 0,
            edge_end: 0,
            depth: 0,
            max_key_len: 0,
            max_leaf_node: 0,
            children: Children::Empty,
            values: Vec::new(),
        }
    }

    fn new_edge(edge: Arc<[u32]>, edge_start: usize, edge_end: usize, depth: usize) -> Self {
        Self {
            edge,
            edge_start,
            edge_end,
            depth,
            max_key_len: 0,
            max_leaf_node: 0,
            children: Children::Empty,
            values: Vec::new(),
        }
    }

    fn edge_slice(&self) -> &[u32] {
        &self.edge[self.edge_start..self.edge_end]
    }
}

/// Arena-backed compressed radix trie over `Arc<[u32]>` token slices.
///
/// Edge labels borrow directly from inserted `Arc<[u32]>` keys with zero token copying on insert,
/// split, or path-compression collapse. Each node maintains `(max_key_len, max_leaf_node)` across
/// its subtree. Thus exact lookup, longest/all prefix lookup, and longest-common-prefix lookup run
/// in `O(match_len)` without scanning unrelated keys or sibling subtrees. For multiple values
/// inserted by a caller under an identical key, `get`/`longest_prefix` return `values.first()`,
/// `best_lcp` returns `values.last()`, and `remove_matching` uses `swap_remove`.
pub(crate) struct TokenPrefixIndex<V> {
    nodes: Vec<Node<V>>,
    free: Vec<usize>,
    len: usize,
}

impl<V> Default for TokenPrefixIndex<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> TokenPrefixIndex<V> {
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![Node::root()],
            free: Vec::new(),
            len: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn alloc_node(&mut self, node: Node<V>) -> usize {
        if let Some(idx) = self.free.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn release_node(&mut self, idx: usize) {
        debug_assert_ne!(idx, 0);
        self.nodes[idx] = Node::root();
        self.free.push(idx);
    }

    fn recompute_max(&mut self, idx: usize) {
        let mut best = if !self.nodes[idx].values.is_empty() {
            (self.nodes[idx].depth, idx)
        } else {
            (0, 0)
        };
        self.nodes[idx].children.for_each_child(|child| {
            let clen = self.nodes[child].max_key_len;
            let cleaf = self.nodes[child].max_leaf_node;
            if clen > best.0 {
                best = (clen, cleaf);
            }
        });
        self.nodes[idx].max_key_len = best.0;
        self.nodes[idx].max_leaf_node = best.1;
    }

    /// Inserts `value` under `key`, sharing `key`'s backing allocation with zero token copying.
    pub(crate) fn insert(&mut self, key: Arc<[u32]>, value: V) {
        let key_len = key.len();
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut path = vec![0usize];
        let leaf = loop {
            if pos == key_len {
                break cur;
            }
            let tok = key[pos];
            let Some(child) = self.nodes[cur].children.get(tok) else {
                let leaf = self.alloc_node(Node::new_edge(Arc::clone(&key), pos, key_len, key_len));
                self.nodes[cur].children.insert(tok, leaf);
                path.push(leaf);
                break leaf;
            };
            let (edge_start, edge_end, off) = {
                let edge = self.nodes[child].edge_slice();
                let off = common_prefix_len(edge, &key[pos..]);
                (
                    self.nodes[child].edge_start,
                    self.nodes[child].edge_end,
                    off,
                )
            };
            let edge_len = edge_end - edge_start;
            if off == edge_len {
                cur = child;
                pos += edge_len;
                path.push(cur);
                continue;
            }
            // Split `child` at `off`: both the upper split node and `child` keep zero-copy slices
            // of `child.edge`.
            let split_edge = Arc::clone(&self.nodes[child].edge);
            let split_depth = pos + off;
            let split = self.alloc_node(Node::new_edge(
                split_edge,
                edge_start,
                edge_start + off,
                split_depth,
            ));
            let old_next_tok = self.nodes[child].edge[edge_start + off];
            self.nodes[child].edge_start = edge_start + off;
            self.nodes[split].children.insert(old_next_tok, child);
            self.nodes[cur].children.insert(tok, split);
            self.recompute_max(split);
            path.push(split);
            if split_depth == key_len {
                break split;
            }
            let leaf = self.alloc_node(Node::new_edge(
                Arc::clone(&key),
                split_depth,
                key_len,
                key_len,
            ));
            let new_next_tok = key[split_depth];
            self.nodes[split].children.insert(new_next_tok, leaf);
            path.push(leaf);
            break leaf;
        };
        self.nodes[leaf].values.push(value);
        self.len += 1;
        // Only this key can raise a maximum. The split already inherited its old
        // child's maximum, so a tie or a longer key also settles every ancestor.
        for idx in path.into_iter().rev() {
            let node = &mut self.nodes[idx];
            if node.max_key_len >= key_len {
                break;
            }
            node.max_key_len = key_len;
            node.max_leaf_node = leaf;
        }
    }

    /// Removes one value matching `key` and `pred`, collapsing redundant internal edges and
    /// recycling empty arena slots.
    pub(crate) fn remove_matching(
        &mut self,
        key: &[u32],
        pred: impl FnMut(&V) -> bool,
    ) -> Option<V> {
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut path: Vec<(usize, u32)> = Vec::new();
        while pos < key.len() {
            let tok = key[pos];
            let child = self.nodes[cur].children.get(tok)?;
            let edge = self.nodes[child].edge_slice();
            if key.len() - pos < edge.len() || &key[pos..pos + edge.len()] != edge {
                return None;
            }
            path.push((cur, tok));
            pos += edge.len();
            cur = child;
        }
        let val_pos = self.nodes[cur].values.iter().position(pred)?;
        let removed = self.nodes[cur].values.swap_remove(val_pos);
        self.len -= 1;

        if !self.nodes[cur].values.is_empty() {
            return Some(removed);
        }
        // A terminal with descendants was not their longest key. Collapsing
        // edges preserves leaf indices, so only ancestors naming cur need a scan.
        let mut child = cur;
        while let Some((parent, tok)) = path.pop() {
            if self.nodes[child].values.is_empty() && self.nodes[child].children.is_empty() {
                self.nodes[parent].children.remove(tok);
                self.release_node(child);
            } else if self.nodes[child].values.is_empty()
                && let Some((_, sole)) = self.nodes[child].children.sole_child()
            {
                // `sole.edge` covers every token from root through `child` and `sole`, so widening
                // `sole.edge_start` to `child.edge_start` collapses the edge without copying.
                let merged_start = self.nodes[child].edge_start;
                debug_assert!(merged_start <= self.nodes[sole].edge_start);
                self.nodes[sole].edge_start = merged_start;
                self.nodes[parent].children.insert(tok, sole);
                self.release_node(child);
            }
            if self.nodes[parent].max_leaf_node == cur {
                self.recompute_max(parent);
            }
            child = parent;
        }
        Some(removed)
    }

    fn walk_exact(&self, key: &[u32]) -> Option<usize> {
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < key.len() {
            let child = self.nodes[cur].children.get(key[pos])?;
            let edge = self.nodes[child].edge_slice();
            if key.len() - pos < edge.len() || &key[pos..pos + edge.len()] != edge {
                return None;
            }
            pos += edge.len();
            cur = child;
        }
        (!self.nodes[cur].values.is_empty()).then_some(cur)
    }

    /// Returns the first value stored under exact `key`, or none for a missing key.
    pub(crate) fn get(&self, key: &[u32]) -> Option<&V> {
        let idx = self.walk_exact(key)?;
        self.nodes[idx].values.first()
    }

    /// Returns `(key_len, &V)` for the longest stored key of length `<= max_len` that is a prefix
    /// of `prompt`.
    pub(crate) fn longest_prefix(&self, prompt: &[u32], max_len: usize) -> Option<(usize, &V)> {
        let limit = prompt.len().min(max_len);
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut best: Option<(usize, &V)> = None;
        loop {
            if let Some(val) = self.nodes[cur].values.first() {
                best = Some((pos, val));
            }
            if pos >= limit {
                break;
            }
            let Some(child) = self.nodes[cur].children.get(prompt[pos]) else {
                break;
            };
            let edge = self.nodes[child].edge_slice();
            if limit - pos < edge.len() || &prompt[pos..pos + edge.len()] != edge {
                break;
            }
            pos += edge.len();
            cur = child;
        }
        best
    }

    /// Returns `(key_len, &V)` for every stored key of length `<= max_len` that is a prefix of
    /// `prompt`, from longest key length down to shortest.
    pub(crate) fn collect_prefixes_descending(
        &self,
        prompt: &[u32],
        max_len: usize,
    ) -> Vec<(usize, &V)> {
        let limit = prompt.len().min(max_len);
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut found: Vec<(usize, &V)> = Vec::new();
        loop {
            for val in &self.nodes[cur].values {
                found.push((pos, val));
            }
            if pos >= limit {
                break;
            }
            let Some(child) = self.nodes[cur].children.get(prompt[pos]) else {
                break;
            };
            let edge = self.nodes[child].edge_slice();
            if limit - pos < edge.len() || &prompt[pos..pos + edge.len()] != edge {
                break;
            }
            pos += edge.len();
            cur = child;
        }
        found.reverse();
        found
    }

    /// Exact `O(match_len)` longest-common-prefix query matching `KvDisk::reusable_page_chunks`:
    /// among all stored keys with `key.len() >= min_key_len` (at least `2`), defines
    /// `shared_positions = lcp(tokens, key).min((tokens.len() - 1).min(key.len() - 1))` and picks
    /// the stored entry maximizing `(shared_positions, key.len())` with
    /// `shared_positions >= min_shared`.
    ///
    /// Equal-scoring keys are interchangeable; the cached winner can survive a tie.
    /// Caller requires `tokens.len() >= 2` and `min_key_len >= 2`.
    pub(crate) fn best_lcp(
        &self,
        tokens: &[u32],
        min_key_len: usize,
        min_shared: usize,
    ) -> Option<(usize, usize, &V)> {
        if tokens.len() < 2 || self.len == 0 {
            return None;
        }
        let target_positions = tokens.len() - 1;
        let min_kl = min_key_len.max(2);
        let mut best: Option<(usize, usize, usize)> = None;
        let mut consider = |sp: usize, kl: usize, node_idx: usize| {
            if kl < min_kl || sp < min_shared {
                return;
            }
            if best.is_none_or(|(best_sp, best_kl, _)| (sp, kl) >= (best_sp, best_kl)) {
                best = Some((sp, kl, node_idx));
            }
        };

        let mut cur = 0usize;
        let mut pos = 0usize;
        loop {
            let cur_node = &self.nodes[cur];
            // A terminal right at `cur` shares `pos` tokens with `tokens`, capped by `pos - 1`.
            if !cur_node.values.is_empty() && pos >= min_kl {
                consider(target_positions.min(pos - 1), pos, cur);
            }
            if pos >= target_positions {
                // Every descendant of `cur` shares at least `target_positions` tokens with
                // `tokens`, so `cur.max_leaf_node` maximizes `(target_positions, key.len())`.
                if cur_node.max_key_len > pos {
                    consider(
                        target_positions,
                        cur_node.max_key_len,
                        cur_node.max_leaf_node,
                    );
                }
                break;
            }
            // Any descendant of `cur` outside a matching child shares `lcp == pos`, and
            // `cur.max_leaf_node` gives the longest key across `cur`'s subtree (safe lower bound
            // if it happens to lie inside the matching child we descend into next).
            if cur_node.max_key_len > pos {
                consider(pos, cur_node.max_key_len, cur_node.max_leaf_node);
            }
            let Some(child) = cur_node.children.get(tokens[pos]) else {
                break;
            };
            let child_node = &self.nodes[child];
            let edge = child_node.edge_slice();
            let off = common_prefix_len(edge, &tokens[pos..]);
            let lcp = pos + off;
            if lcp >= target_positions {
                // Every descendant of `child` shares at least `target_positions` tokens, and
                // `child.max_key_len >= child.depth > pos` covers keys with `key.len() > target_positions`
                // (or `key.len() == target_positions`, already bounded by `consider(pos, ...)` above).
                if child_node.max_key_len > target_positions {
                    consider(
                        target_positions,
                        child_node.max_key_len,
                        child_node.max_leaf_node,
                    );
                } else if !child_node.values.is_empty() && child_node.depth >= min_kl {
                    consider(
                        target_positions.min(child_node.depth - 1),
                        child_node.depth,
                        child,
                    );
                }
                break;
            }
            if off < edge.len() {
                // Every descendant of `child` diverges at `lcp < target_positions`, so all share
                // exactly `lcp` tokens and `lcp <= child.depth - 1 <= child.max_key_len - 1`.
                consider(lcp, child_node.max_key_len, child_node.max_leaf_node);
                break;
            }
            cur = child;
            pos = lcp;
        }

        let (sp, kl, node_idx) = best?;
        let val = self.nodes[node_idx].values.last()?;
        Some((sp, kl, val))
    }

    /// Returns the length of the longest common prefix between `prompt` and any stored key.
    pub(crate) fn longest_lcp_len(&self, prompt: &[u32]) -> usize {
        if self.len == 0 || prompt.is_empty() {
            return 0;
        }
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < prompt.len() {
            let Some(child) = self.nodes[cur].children.get(prompt[pos]) else {
                break;
            };
            let edge = self.nodes[child].edge_slice();
            let off = common_prefix_len(edge, &prompt[pos..]);
            pos += off;
            if off < edge.len() {
                break;
            }
            cur = child;
        }
        pos
    }

    /// Visits every stored value with its maximal-extension branch count (`0`, `1`, or `2`) among
    /// strictly longer keys in this trie, using an iterative post-order pass (`O(nodes)`).
    ///
    /// Matches `PrefixStore::evict_lru_one`:
    /// - `0`: no strictly longer key exists under this node.
    /// - `1`: all strictly longer keys form one chain with a unique deepest key.
    /// - `2`: at least two incomparable (or tied deepest duplicate) longer keys exist.
    pub(crate) fn for_each_branch_rank(&self, mut f: impl FnMut(&V, u8)) {
        if self.len == 0 {
            return;
        }
        // State per node: 0 = empty subtree, 1 = leaf with 1 val, 2 = leaf with >=2 vals,
        // 3 = maxima 1 below, 4 = maxima 2 below.
        let mut states = vec![0u8; self.nodes.len()];
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((idx, expanded)) = stack.pop() {
            if !expanded {
                stack.push((idx, true));
                self.nodes[idx].children.for_each_child(|child| {
                    stack.push((child, false));
                });
                continue;
            }
            let mut active = 0u8;
            let mut sole_state = 0u8;
            self.nodes[idx].children.for_each_child(|child| {
                let st = states[child];
                if st != 0 {
                    active = active.saturating_add(1);
                    sole_state = st;
                }
            });
            let vals = &self.nodes[idx].values;
            let (maxima, state) = match active {
                0 => (
                    0,
                    if vals.is_empty() {
                        0
                    } else if vals.len() == 1 {
                        1
                    } else {
                        2
                    },
                ),
                1 => {
                    let m = match sole_state {
                        2 | 4 => 2,
                        _ => 1,
                    };
                    (m, if m == 2 { 4 } else { 3 })
                }
                _ => (2, 4),
            };
            states[idx] = state;
            for v in vals {
                f(v, maxima);
            }
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Positions per page-table row for state-only prefix entries.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) const PAGE_POSITIONS: u32 = 2_048;

/// Page-table row unit charged by the state-only prefix allowance (16 bytes on 64-bit targets).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Page {
    pub start: u32,
    pub len: u32,
    refs: usize,
}

/// Returns the page-table row count that an alias of `pos` positions covers.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn allowance_pages(pos: u32) -> u64 {
    (u64::from(pos) / PAGE_POSITIONS as u64 + 1).max(1)
}

/// Returns the page-table allowance in bytes for an alias of `pos` positions.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn allowance_bytes(pos: u32) -> u64 {
    allowance_pages(pos) * std::mem::size_of::<Page>() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn oracle_best_lcp(
        entries: &[(Arc<[u32]>, u64)],
        tokens: &[u32],
        min_key_len: usize,
        min_shared: usize,
    ) -> Option<(usize, usize)> {
        if tokens.len() < 2 {
            return None;
        }
        let target_positions = tokens.len() - 1;
        let min_kl = min_key_len.max(2);
        let mut best: Option<(usize, usize)> = None;
        for (key, _) in entries {
            if key.len() < min_kl {
                continue;
            }
            let record_positions = key.len() - 1;
            let max_shared = target_positions.min(record_positions);
            if max_shared < min_shared {
                continue;
            }
            let lcp = common_prefix_len(key, tokens);
            let sp = lcp.min(max_shared);
            if sp >= min_shared && best.is_none_or(|(bs, bkl)| (sp, key.len()) >= (bs, bkl)) {
                best = Some((sp, key.len()));
            }
        }
        best
    }

    #[test]
    fn differential_fuzz_matches_linear_oracle_across_splits_collapses_and_ties() {
        let mut rng = XorShift64(0xfeed_face_cafe_babe);
        let mut trie = TokenPrefixIndex::<u64>::new();
        let mut oracle: Vec<(Arc<[u32]>, u64)> = Vec::new();
        let mut next_id = 1u64;

        for step in 0..2_500 {
            let op = rng.next() % 10;
            if op < 5 || oracle.is_empty() {
                // Bias keys to share prefixes, hit short lengths, and occasionally collide verbatim.
                let prefix_len = if !oracle.is_empty() && !rng.next().is_multiple_of(3) {
                    let src = &oracle[(rng.next() as usize) % oracle.len()].0;
                    if src.is_empty() {
                        0
                    } else {
                        (rng.next() as usize) % (src.len() + 1)
                    }
                } else {
                    0
                };
                let mut key = if prefix_len > 0 {
                    let src = &oracle[(rng.next() as usize) % oracle.len()].0;
                    let take = prefix_len.min(src.len());
                    src[..take].to_vec()
                } else {
                    Vec::new()
                };
                let extra = if rng.next().is_multiple_of(5) {
                    0
                } else {
                    (rng.next() as usize) % 10
                };
                for _ in 0..extra {
                    key.push((rng.next() % 4) as u32);
                }
                let arc: Arc<[u32]> = key.into();
                let id = next_id;
                next_id += 1;
                trie.insert(Arc::clone(&arc), id);
                oracle.push((arc, id));
            } else if op < 8 {
                let idx = (rng.next() as usize) % oracle.len();
                let (key, id) = oracle.swap_remove(idx);
                let removed = trie.remove_matching(&key, |&v| v == id);
                assert_eq!(removed, Some(id), "step {step}: remove mismatch");
            } else {
                // Query existing key or random key.
                let q: Vec<u32> = if rng.next().is_multiple_of(2) {
                    let mut v = oracle[(rng.next() as usize) % oracle.len()].0.to_vec();
                    let trim = (rng.next() as usize) % (v.len() + 1);
                    v.truncate(trim);
                    if rng.next().is_multiple_of(2) {
                        v.push((rng.next() % 4) as u32);
                    }
                    v
                } else {
                    (0..((rng.next() as usize) % 12))
                        .map(|_| (rng.next() % 4) as u32)
                        .collect()
                };

                // Exact get
                let expected_get = oracle.iter().any(|(k, _)| k.as_ref() == q.as_slice());
                assert_eq!(
                    trie.get(&q).is_some(),
                    expected_get,
                    "step {step}: get mismatch"
                );

                // Longest prefix (strict and inclusive)
                for max_len in [q.len().saturating_sub(1), q.len()] {
                    let expected_lp = oracle
                        .iter()
                        .filter(|(k, _)| k.len() <= max_len && q.starts_with(k.as_ref()))
                        .map(|(k, _)| k.len())
                        .max();
                    assert_eq!(
                        trie.longest_prefix(&q, max_len).map(|(len, _)| len),
                        expected_lp,
                        "step {step}: longest_prefix mismatch"
                    );
                }

                // All prefixes descending
                let limit = q.len().saturating_sub(1);
                let mut expected_all: Vec<(usize, u64)> = oracle
                    .iter()
                    .filter(|(k, _)| k.len() <= limit && q.starts_with(k.as_ref()))
                    .map(|(k, id)| (k.len(), *id))
                    .collect();
                expected_all.sort_by_key(|&(len, id)| (std::cmp::Reverse(len), id));
                let mut got_all: Vec<(usize, u64)> = trie
                    .collect_prefixes_descending(&q, limit)
                    .into_iter()
                    .map(|(len, &id)| (len, id))
                    .collect();
                for pair in got_all.windows(2) {
                    assert!(pair[0].0 >= pair[1].0, "step {step}: not descending");
                }
                got_all.sort_by_key(|&(len, id)| (std::cmp::Reverse(len), id));
                assert_eq!(
                    got_all, expected_all,
                    "step {step}: collect_prefixes mismatch"
                );

                // best_lcp across multiple thresholds
                for min_shared in [0usize, 1, 2, 4] {
                    let expected = oracle_best_lcp(&oracle, &q, 2, min_shared);
                    let got = trie.best_lcp(&q, 2, min_shared);
                    assert_eq!(
                        got.map(|(sp, kl, _)| (sp, kl)),
                        expected,
                        "step {step}: best_lcp mismatch for q={q:?} min_shared={min_shared}"
                    );
                    if let Some((sp, kl, &val)) = got {
                        let (k, _) = oracle
                            .iter()
                            .find(|(_, id)| *id == val)
                            .expect("returned id must exist in oracle");
                        assert_eq!(k.len(), kl);
                        let actual_sp = common_prefix_len(k, &q).min((q.len() - 1).min(kl - 1));
                        assert_eq!(actual_sp, sp);
                    }
                }
            }
            assert_eq!(trie.len(), oracle.len(), "step {step}: len mismatch");
        }

        // Remove all remaining entries and verify clean empty state and root reuse.
        while let Some((key, id)) = oracle.pop() {
            assert_eq!(trie.remove_matching(&key, |&v| v == id), Some(id));
        }
        assert!(trie.is_empty());
        assert_eq!(trie.best_lcp(&[1, 2, 3], 2, 1), None);
        trie.insert(Arc::from([10u32, 20, 30]), 99);
        assert_eq!(trie.get(&[10, 20, 30]), Some(&99));
    }

    #[test]
    fn high_fanout_root_upgrades_to_map_and_handles_edge_collapse() {
        let mut trie = TokenPrefixIndex::<usize>::new();
        for tok in 0u32..32 {
            trie.insert(Arc::from([tok, 1, 2]), tok as usize);
        }
        assert_eq!(trie.len(), 32);
        for tok in 0u32..32 {
            assert_eq!(trie.get(&[tok, 1, 2]), Some(&(tok as usize)));
        }
        // Trigger split and collapse with shared prefix.
        trie.insert(Arc::from([5u32, 1, 2, 3, 4]), 100);
        trie.insert(Arc::from([5u32, 1]), 101);
        assert_eq!(trie.remove_matching(&[5, 1, 2], |&v| v == 5), Some(5));
        assert_eq!(trie.remove_matching(&[5, 1], |&v| v == 101), Some(101));
        assert_eq!(trie.get(&[5, 1, 2, 3, 4]), Some(&100));
        assert_eq!(trie.longest_prefix(&[5, 1, 2, 3, 4, 5], 5), Some((5, &100)));

        // Query a missing branch so only the root's cached longest leaf can answer.
        let longest =
            |t: &TokenPrefixIndex<usize>| t.best_lcp(&[99, 0], 2, 0).map(|(_, len, &id)| (len, id));
        let key = [5, 1, 2, 3, 4];
        assert_eq!(longest(&trie), Some((5, 100)));
        trie.insert(Arc::from(key), 102);
        trie.insert(Arc::from([5, 1, 9, 9]), 103);
        assert_eq!(trie.remove_matching(&key, |&v| v == 100), Some(100));
        assert_eq!(longest(&trie), Some((5, 102)));
        // Removing the last value collapses its parent; recycling either slot must
        // not leave the root pointing at the shorter replacement.
        assert_eq!(trie.remove_matching(&key, |_| true), Some(102));
        trie.insert(Arc::from([42, 0]), 104);
        assert_eq!(longest(&trie), Some((4, 103)));
        assert_eq!(trie.remove_matching(&[5, 1, 9, 9], |_| true), Some(103));
        let (len, id) = longest(&trie).unwrap();
        assert_eq!(len, 3);
        assert_eq!(trie.get(&[id as u32, 1, 2]), Some(&id));
    }

    #[test]
    fn longest_lcp_and_branch_ranks_match_oracle() {
        let mut trie = TokenPrefixIndex::<u64>::new();
        let entries: &[(u64, &[u32])] = &[
            (0, &[9]),
            (1, &[1]),
            (2, &[1, 2]),
            (3, &[1, 2]),
            (4, &[1, 3]),
            (5, &[1, 2, 3, 4]),
        ];
        for &(id, k) in entries {
            trie.insert(Arc::from(k), id);
        }
        assert_eq!(trie.longest_lcp_len(&[1, 2, 3, 99]), 3);
        assert_eq!(trie.longest_lcp_len(&[8, 7]), 0);
        assert_eq!(trie.longest_lcp_len(&[]), 0);

        let mut ranks = HashMap::new();
        trie.for_each_branch_rank(|&id, r| {
            ranks.insert(id, r);
        });
        // [9], [1,3], [1,2,3,4] are leaves (0); [1,2] has single extender [1,2,3,4] (1);
        // [1] has incomparable [1,2,3,4] and [1,3] (2).
        assert_eq!(ranks[&0], 0);
        assert_eq!(ranks[&1], 2);
        assert_eq!(ranks[&2], 1);
        assert_eq!(ranks[&3], 1);
        assert_eq!(ranks[&4], 0);
        assert_eq!(ranks[&5], 0);

        // Removing [1,2,3,4] exposes duplicate [1,2] leaves: [1] still has rank 2.
        assert_eq!(trie.remove_matching(&[1, 2, 3, 4], |&v| v == 5), Some(5));
        ranks.clear();
        trie.for_each_branch_rank(|&id, r| {
            ranks.insert(id, r);
        });
        assert_eq!(ranks[&1], 2);
        assert_eq!(ranks[&2], 0);
        assert_eq!(ranks[&3], 0);

        // Removing [1,3] leaves only duplicate [1,2] under [1]: rank stays 2.
        assert_eq!(trie.remove_matching(&[1, 3], |&v| v == 4), Some(4));
        ranks.clear();
        trie.for_each_branch_rank(|&id, r| {
            ranks.insert(id, r);
        });
        assert_eq!(ranks[&1], 2);

        // Removing one duplicate [1,2] turns [1] into a single-chain interior (rank 1).
        assert_eq!(trie.remove_matching(&[1, 2], |&v| v == 3), Some(3));
        ranks.clear();
        trie.for_each_branch_rank(|&id, r| {
            ranks.insert(id, r);
        });
        assert_eq!(ranks[&1], 1);
    }

    #[test]
    fn the_allowance_rule_is_pinned_at_the_stride_boundaries() {
        assert_eq!(PAGE_POSITIONS, 2_048, "the design-note stride");
        assert_eq!(std::mem::size_of::<Page>(), 16, "the cost unit");
        assert_eq!(
            allowance_pages(0),
            1,
            "a zero-length alias still holds one row"
        );
        assert_eq!(allowance_pages(1), 1);
        assert_eq!(
            allowance_pages(PAGE_POSITIONS - 1),
            1,
            "the last row of page one"
        );
        assert_eq!(
            allowance_pages(PAGE_POSITIONS),
            2,
            "the first row of page two"
        );
        assert_eq!(allowance_pages(2 * PAGE_POSITIONS), 3);
        assert_eq!(allowance_bytes(0), 16);
        assert_eq!(allowance_bytes(PAGE_POSITIONS), 32);
    }
}
