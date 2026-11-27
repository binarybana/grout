//! Prompt-lookup (n-gram) drafting: find the most recent earlier occurrence
//! of the sequence's last few tokens and propose the tokens that followed
//! it. Free on the host, and very accurate on copied text (file edits,
//! paths, JSON keys, tool output).
//!
//! The index maps a hash of the `SHORT` and `LONG` tokens ending at each
//! position to the position after them (the most recent occurrence wins),
//! and remembers the occurrence each entry replaced so `truncate` can undo
//! it. A lookup tries the long key first, then the short one, and measures
//! the real match length by comparing tokens backwards, so hash collisions
//! cost nothing but a miss.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const SHORT: usize = 2;
const LONG: usize = 4;
/// Longest match length a lookup reports.
pub const MAX_MATCH: usize = 32;

/// The keys are already hashes.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("IdHasher only hashes u64 keys")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

type Map = HashMap<u64, u32, BuildHasherDefault<IdHasher>>;

const NONE: u32 = u32::MAX;

/// The latest occurrence of each `N`-gram, and per position the occurrence
/// its entry replaced.
#[derive(Default)]
struct Grams<const N: usize> {
    latest: Map,
    /// `prev[v]`: what the entry for the n-gram before position `v` held
    /// before `v` was pushed (`NONE` for nothing; unused for `v < N`).
    prev: Vec<u32>,
}

impl<const N: usize> Grams<N> {
    /// Records that `seq[end - N..end]` is followed by position `end`
    /// (`seq.len() == end`).
    fn push(&mut self, seq: &[u32]) {
        let end = seq.len();
        let old = if end >= N { self.latest.insert(key(&seq[end - N..end]), end as u32) } else { None };
        self.prev.push(old.unwrap_or(NONE));
    }

    /// Undoes the pushes of positions `n..seq.len()`, latest first.
    fn truncate(&mut self, seq: &[u32], n: usize) {
        for v in (n.max(N)..seq.len()).rev() {
            let k = key(&seq[v - N..v]);
            match self.prev[v] {
                NONE => self.latest.remove(&k),
                old => self.latest.insert(k, old),
            };
        }
        self.prev.truncate(n);
    }

    fn get(&self, seq: &[u32]) -> Option<usize> {
        let end = seq.len();
        (end > N).then(|| self.latest.get(&key(&seq[end - N..end]))).flatten().map(|&v| v as usize)
    }
}

fn key(toks: &[u32]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ toks.len() as u64;
    for &t in toks {
        h = (h ^ t as u64).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
    }
    // The map's bucket choice uses the low bits.
    h ^ (h >> 32)
}

/// A proposal: `len` tokens of the sequence ending at its last token also
/// end at `start - 1`; the tokens from `start` on followed them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    pub len: usize,
    pub start: usize,
}

#[derive(Default)]
pub struct NgramIndex {
    seq: Vec<u32>,
    short: Grams<SHORT>,
    long: Grams<LONG>,
}

impl NgramIndex {
    pub fn seq(&self) -> &[u32] {
        &self.seq
    }

    /// Keeps the first `n` tokens, restoring the entries their successors
    /// replaced.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.seq.len() {
            return;
        }
        self.short.truncate(&self.seq, n);
        self.long.truncate(&self.seq, n);
        self.seq.truncate(n);
    }

    pub fn push(&mut self, tok: u32) {
        // Index the n-grams ending at the previous token: they are now
        // followed by `tok`, at position `len`.
        self.short.push(&self.seq);
        self.long.push(&self.seq);
        self.seq.push(tok);
    }

    pub fn extend(&mut self, toks: &[u32]) {
        self.short.latest.reserve(toks.len());
        self.long.latest.reserve(toks.len());
        for &t in toks {
            self.push(t);
        }
    }

    /// Makes the index cover exactly `seq`, re-indexing from the first
    /// token that differs.
    pub fn sync(&mut self, seq: &[u32]) {
        let lcp = self.seq.iter().zip(seq).take_while(|(a, b)| a == b).count();
        self.truncate(lcp);
        self.extend(&seq[lcp..]);
    }

    /// The best earlier occurrence of the sequence's suffix: the long key's
    /// if it really matches, else the short key's.
    pub fn lookup(&self) -> Option<Match> {
        let s = &self.seq;
        let end = s.len();
        for (n, start) in [(LONG, self.long.get(s)), (SHORT, self.short.get(s))] {
            let Some(start) = start else {
                continue;
            };
            debug_assert!(start < end, "entries past the end are undone by truncate");
            let len = (1..=MAX_MATCH.min(start))
                .take_while(|&i| s[start - i] == s[end - i])
                .count();
            if len >= n {
                return Some(Match { len, start });
            }
        }
        None
    }

    /// Up to `max` tokens proposed after the sequence's end.
    pub fn propose(&self, max: usize, min_match: usize) -> &[u32] {
        match self.lookup() {
            Some(m) if m.len >= min_match => &self.seq[m.start..(m.start + max).min(self.seq.len())],
            _ => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_the_continuation_of_the_latest_match() {
        let mut ix = NgramIndex::default();
        ix.extend(&[1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3, 4, 7, 8, 0, 1, 2, 3, 4]);
        // The suffix 1 2 3 4 last occurred before 7 8.
        assert_eq!(ix.lookup(), Some(Match { len: 4, start: 12 }));
        assert_eq!(ix.propose(3, 3), &[7, 8, 0]);
        assert!(ix.propose(3, 5).is_empty());
    }

    #[test]
    fn short_key_and_truncate() {
        let mut ix = NgramIndex::default();
        ix.extend(&[5, 6, 7, 1, 5, 6]);
        assert_eq!(ix.lookup(), Some(Match { len: 2, start: 2 }));
        ix.truncate(5);
        // Suffix 1 5: no earlier occurrence.
        assert_eq!(ix.lookup(), None);
        ix.sync(&[5, 6, 7, 1, 5, 6, 7]);
        assert_eq!(ix.lookup(), Some(Match { len: 3, start: 3 }));
        ix.truncate(2);
        assert_eq!(ix.lookup(), None);
    }

    #[test]
    fn truncate_restores_earlier_occurrences() {
        let mut ix = NgramIndex::default();
        let prompt = [1, 2, 3, 4, 5, 9, 1, 2, 3, 4];
        ix.extend(&prompt);
        assert_eq!(ix.lookup().map(|m| m.start), Some(4));
        // A reply that repeats the copy, then a rollback to the prompt: the
        // reply's entries must not shadow the prompt's.
        ix.extend(&[5, 9, 1, 2, 3, 4]);
        ix.sync(&prompt);
        assert_eq!(ix.lookup(), Some(Match { len: 4, start: 4 }));
        let mut fresh = NgramIndex::default();
        fresh.extend(&prompt);
        for (a, b) in [(&ix.short.latest, &fresh.short.latest), (&ix.long.latest, &fresh.long.latest)] {
            assert_eq!(a, b);
        }
    }
}
