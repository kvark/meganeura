//! CPU suffix-matching drafter for speculative decoding, and the policy that
//! decides when a draft is worth verifying.
//!
//! Inspired by prompt-lookup / n-gram suffix drafting (as used in Strata's
//! `muse-glimmer15-sm86` engine): [`SuffixDrafter`] looks through the prompt
//! and the tokens generated so far for the longest, most recent earlier
//! occurrence of the sequence ending at the current token, and proposes the
//! tokens that followed it. The drafter needs no model weights and no VRAM.
//!
//! A draft is only a guess. [`super::Generator`] checks it with one
//! multi-token pass of a separate verify session and keeps the prefix that
//! pass agrees with, so every token it commits is a greedy choice of the
//! verify graph. The verify graph runs different kernels than single-token
//! decode, so the output is *not* guaranteed to equal plain greedy decoding;
//! see [`super::GeneratorOptions::speculative_draft_tokens`].
//!
//! # Cost
//!
//! The drafter keeps an index from each pair of adjacent tokens to the
//! positions where that pair ended. Extending it costs one hash insertion
//! per new token. A query walks the earlier occurrences of the final pair
//! from the most recent backwards, comparing up to six further tokens at
//! each, and stops at the first occurrence that matches all eight tokens of
//! the longest suffix. So a query costs one hash lookup when the final pair
//! is new and a few comparisons when the text is repeating; it grows with
//! the history only when a pair recurs many times without ever recurring in
//! an eight-token context.

use std::collections::HashMap;

/// Maximum suffix length probed when looking for a historical match.
const MAX_SUFFIX_LEN: usize = 8;
/// Minimum suffix length required to propose a draft (avoids noisy unigram
/// matches while immediately capturing repeated bigrams, identifiers, and
/// structured output).
const MIN_SUFFIX_LEN: usize = 2;

/// Accepted draft tokens a verify step needs before it has paid for itself.
///
/// A verify step that accepts `a` drafts stands in for `a + 1` decode steps.
/// On an RX 7900 XT with Q8_0 and Q4_0 weights (the PR #477 test report) one
/// verify step cost 2.1–2.9 decode steps with 4 drafts (`M = 5`) and 2.6–3.6
/// with 15 (`M = 16`), so it breaks even at 1.1–2.6 accepted drafts. Two
/// covers every `M = 5` measurement, and `M = 16` up to a cost of three
/// decode steps.
pub(crate) const BREAK_EVEN_ACCEPTED: usize = 2;
/// Decode steps drafting is suspended for after the first verify step that
/// accepts fewer than the break-even count. Each further such step in a row
/// doubles the suspension, up to [`BACKOFF_MAX_STEPS`].
const BACKOFF_FIRST_STEPS: usize = 4;
/// Longest suspension. A verify step that accepts nothing wastes about
/// 1.1–2.6 decode steps (its cost less the one token it still yields), so
/// probing once every 65 steps bounds the overhead on text that never
/// repeats usefully at roughly 2–4%.
const BACKOFF_MAX_STEPS: usize = 64;

/// Cumulative speculative decoding counters for a [`super::Generator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Number of multi-token verification steps executed on the GPU.
    pub verify_steps: usize,
    /// Total draft tokens submitted for verification (excluding anchors).
    pub draft_tokens: usize,
    /// Total draft tokens the verify pass agreed with.
    pub accepted_tokens: usize,
    /// Verify steps that accepted fewer drafts than the break-even count
    /// and so cost more than the decode steps they replaced. Each one
    /// suspends drafting for a while; see [`Self::backoff_steps`].
    pub unprofitable_steps: usize,
    /// Decode steps taken without consulting the drafter because earlier
    /// verify steps were unprofitable.
    pub backoff_steps: usize,
    /// Drafts dropped unverified because they were shorter than the
    /// break-even count, so that verifying them could not have paid off.
    pub short_drafts: usize,
}

impl SpeculativeStats {
    /// Fraction of submitted draft tokens accepted (`0.0` if none submitted).
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.draft_tokens as f64
        }
    }
}

/// Suspends drafting while it is not paying for itself.
///
/// Deterministic: it depends only on how many drafts each verify step
/// accepted. A verify step below break-even suspends drafting for
/// [`BACKOFF_FIRST_STEPS`] decode steps, doubling with each further one in a
/// row up to [`BACKOFF_MAX_STEPS`]. The first draft after a suspension is a
/// probe, and a verify step at or above break-even clears the record.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DraftBackoff {
    /// Unprofitable verify steps since the last profitable one.
    losing_streak: u32,
    /// Decode steps left before drafting resumes.
    suspended_for: usize,
}

impl DraftBackoff {
    /// Whether the coming decode step must go without a draft. Counts that
    /// step against the suspension when it must.
    pub(crate) fn suspends_step(&mut self) -> bool {
        if self.suspended_for == 0 {
            return false;
        }
        self.suspended_for -= 1;
        true
    }

    /// Account for a verify step that accepted `accepted` drafts where
    /// `break_even` were needed. Returns whether it was profitable.
    pub(crate) fn record(&mut self, accepted: usize, break_even: usize) -> bool {
        if accepted >= break_even {
            self.losing_streak = 0;
            return true;
        }
        // Past the cap further doublings change nothing, so they need not
        // be counted, and the shift cannot overflow.
        let doublings = self
            .losing_streak
            .min((BACKOFF_MAX_STEPS / BACKOFF_FIRST_STEPS).ilog2());
        self.losing_streak = doublings + 1;
        self.suspended_for = (BACKOFF_FIRST_STEPS << doublings).min(BACKOFF_MAX_STEPS);
        false
    }
}

/// "No earlier occurrence" in `SuffixDrafter::earlier`.
const NONE: u32 = u32::MAX;

/// CPU suffix drafter over a token history that only grows.
///
/// The history itself stays with the caller. The drafter holds an index into
/// it, which each [`Self::draft`] call first extends over the tokens added
/// since the last one. A history that is replaced rather than extended needs
/// [`Self::clear`] first.
#[derive(Clone, Debug, Default)]
pub struct SuffixDrafter {
    /// How many leading history positions are indexed.
    indexed: usize,
    /// The token at the last indexed position, to notice a history that was
    /// replaced without [`Self::clear`].
    last_indexed: u32,
    /// The most recent indexed position each pair of adjacent tokens ends at.
    latest: HashMap<(u32, u32), u32>,
    /// For each indexed position, the previous position the same pair ended
    /// at, or [`NONE`].
    earlier: Vec<u32>,
}

impl SuffixDrafter {
    /// Forget the indexed history.
    pub fn clear(&mut self) {
        self.indexed = 0;
        self.latest.clear();
        self.earlier.clear();
    }

    /// Index `history[..upto]`, picking up where the last call stopped.
    fn index(&mut self, history: &[u32], upto: usize) {
        let stale = self.indexed > upto
            || (self.indexed > 0 && history[self.indexed - 1] != self.last_indexed);
        if stale {
            self.clear();
        }
        for at in self.indexed..upto {
            let previous = if at == 0 {
                NONE
            } else {
                self.latest
                    .insert((history[at - 1], history[at]), at as u32)
                    .unwrap_or(NONE)
            };
            self.earlier.push(previous);
        }
        if upto > 0 {
            self.indexed = upto;
            self.last_indexed = history[upto - 1];
        }
    }

    /// Propose up to `max_draft` tokens following the longest most-recent
    /// match of the suffix ending in `[...history, anchor]`.
    ///
    /// Suffixes of 2 to 8 tokens are considered. Returns an empty `Vec` when
    /// none of them occurs earlier in `history` or when `max_draft == 0`.
    ///
    /// `history` must be the one passed to the previous call, possibly with
    /// tokens appended; call [`Self::clear`] before passing any other.
    pub fn draft(&mut self, history: &[u32], anchor: u32, max_draft: usize) -> Vec<u32> {
        let len = history.len();
        if max_draft == 0 || len < MIN_SUFFIX_LEN || len >= NONE as usize {
            return Vec::new();
        }
        // A match must leave at least one token after it to propose, so it
        // ends at `len - 2` at the latest, and the last position stays out
        // of the index until the history has grown past it.
        self.index(history, len - 1);

        let Some(&most_recent) = self.latest.get(&(history[len - 1], anchor)) else {
            return Vec::new();
        };
        // Walk the occurrences of the final pair from the most recent
        // backwards, keeping the first one that matches the longest suffix.
        let (mut best_len, mut best_end) = (0, 0);
        let mut end = most_recent as usize;
        loop {
            let mut matched = MIN_SUFFIX_LEN;
            while matched < MAX_SUFFIX_LEN
                && matched <= end
                && history[end - matched] == history[len - matched]
            {
                matched += 1;
            }
            if matched > best_len {
                (best_len, best_end) = (matched, end);
            }
            if matched == MAX_SUFFIX_LEN || self.earlier[end] == NONE {
                break;
            }
            end = self.earlier[end] as usize;
        }
        let first = best_end + 1;
        history[first..len.min(first + max_draft)].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drafter as first written: one backwards scan of the whole
    /// history per suffix length, longest first.
    fn reference_draft(history: &[u32], anchor: u32, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || history.len() + 1 < MIN_SUFFIX_LEN + 1 {
            return Vec::new();
        }
        let total = history.len() + 1;
        let token_at = |idx: usize| -> u32 {
            if idx < history.len() {
                history[idx]
            } else {
                anchor
            }
        };

        let max_len = MAX_SUFFIX_LEN.min(total - 1);
        for len in (MIN_SUFFIX_LEN..=max_len).rev() {
            // `end` is the exclusive end of the candidate match, so
            // `token_at(end)` is the first drafted token.
            let mut end = total - 1;
            while end > len {
                end -= 1;
                if token_at(end - 1) != anchor {
                    continue;
                }
                if (1..len).all(|k| token_at(end - 1 - k) == token_at(total - 1 - k)) {
                    let avail = (total - 1 - end).min(max_draft);
                    return (0..avail).map(|j| token_at(end + j)).collect();
                }
            }
        }
        Vec::new()
    }

    /// A fresh drafter's proposal, checked against the reference.
    fn draft(history: &[u32], anchor: u32, max_draft: usize) -> Vec<u32> {
        let got = SuffixDrafter::default().draft(history, anchor, max_draft);
        assert_eq!(got, reference_draft(history, anchor, max_draft));
        got
    }

    #[test]
    fn drafts_longest_most_recent_suffix_continuation() {
        // History contains `[10, 20, 30, 40, 50]` earlier and `[10, 20, 99, 10, 20, 30]` later.
        // Anchor is `30` after `[..., 10, 20]`, matching `[10, 20, 30]` -> drafts `[40, 50]`.
        let history = [10, 20, 30, 40, 50, 1, 2, 10, 20];
        assert_eq!(draft(&history, 30, 4), vec![40, 50, 1, 2]);
    }

    #[test]
    fn prefers_longer_match_over_shorter_recent_match() {
        // `[1, 2, 3, 4]` followed by `[9, 9]` earlier, `[2, 3, 4]` followed by `[8]` later.
        // Tail `[1, 2, 3]` + anchor `4` matches length-4 `[1, 2, 3, 4]` -> `[9, 9]`.
        let history = [1, 2, 3, 4, 9, 9, 2, 3, 4, 8, 1, 2, 3];
        assert_eq!(draft(&history, 4, 2), vec![9, 9]);
    }

    #[test]
    fn returns_empty_when_no_bigram_or_longer_matches() {
        let history = [1, 2, 3, 4, 5];
        assert!(draft(&history, 6, 4).is_empty());
        // Single-token unigram match (only `3` repeats) is skipped.
        assert!(draft(&[1, 3, 7, 8], 3, 4).is_empty());
    }

    #[test]
    fn a_loop_of_one_token_drafts_only_the_token_before_the_anchor() {
        // The most recent match of `[7, 7]` ends one position back, which
        // leaves a single token to propose however long the run is.
        assert_eq!(draft(&[7; 12], 7, 4), vec![7]);
        assert!(draft(&[7], 7, 4).is_empty());
    }

    /// SplitMix64, as in the generator's sampler.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn the_incremental_drafter_matches_the_reference_on_streams_with_repeats() {
        let mut state = 477;
        let mut drafted = 0;
        for stream in 0..48 {
            // A small alphabet repeats by chance; copying earlier stretches
            // adds the long repeats a suffix of 8 can match in full.
            let alphabet = [2, 3, 5, 12, 40][stream % 5];
            let mut tokens: Vec<u32> = Vec::new();
            while tokens.len() < 220 {
                if tokens.len() > 8 && next(&mut state).is_multiple_of(3) {
                    let from = next(&mut state) as usize % (tokens.len() - 1);
                    let count = 1 + next(&mut state) as usize % 24;
                    for at in from..(from + count).min(tokens.len()) {
                        tokens.push(tokens[at]);
                    }
                } else {
                    tokens.push((next(&mut state) % alphabet) as u32);
                }
            }

            // One drafter follows the stream as the generator uses it;
            // `tokens[at]` is the anchor of each step.
            let mut drafter = SuffixDrafter::default();
            let mut at = 0;
            while at < tokens.len() {
                let max_draft = [1, 2, 5, 15, 40][next(&mut state) as usize % 5];
                let got = drafter.draft(&tokens[..at], tokens[at], max_draft);
                let want = reference_draft(&tokens[..at], tokens[at], max_draft);
                assert_eq!(
                    got, want,
                    "stream {stream}, anchor at {at}, max {max_draft}"
                );
                drafted += usize::from(!got.is_empty());
                // Accepted drafts commit several tokens between two calls.
                at += 1 + next(&mut state) as usize % 3;
            }
        }
        assert!(drafted > 1000, "only {drafted} steps produced a draft");
    }

    #[test]
    fn a_replaced_history_is_reindexed() {
        let mut drafter = SuffixDrafter::default();
        assert_eq!(drafter.draft(&[1, 2, 3, 1], 2, 4), vec![3, 1]);
        // Shorter than what was indexed.
        assert_eq!(drafter.draft(&[5, 6, 5], 6, 4), vec![5]);
        // As long, but different where the index ended.
        assert_eq!(drafter.draft(&[8, 9, 8], 9, 4), vec![8]);
        drafter.clear();
        assert!(drafter.draft(&[1, 2, 3, 4], 2, 4).is_empty());
    }

    #[test]
    fn drafting_backs_off_while_it_does_not_pay_and_resumes_on_a_probe() {
        let mut backoff = DraftBackoff::default();
        assert!(!backoff.suspends_step(), "nothing is known at the start");

        // Each unprofitable step in a row doubles the suspension, to a cap.
        let mut waits = Vec::new();
        for _ in 0..7 {
            assert!(!backoff.record(BREAK_EVEN_ACCEPTED - 1, BREAK_EVEN_ACCEPTED));
            let mut wait = 0;
            while backoff.suspends_step() {
                wait += 1;
            }
            waits.push(wait);
        }
        assert_eq!(waits, [4, 8, 16, 32, 64, 64, 64]);

        // A profitable probe clears the record: the next miss starts over.
        assert!(backoff.record(BREAK_EVEN_ACCEPTED, BREAK_EVEN_ACCEPTED));
        assert!(!backoff.suspends_step());
        assert!(!backoff.record(0, BREAK_EVEN_ACCEPTED));
        assert_eq!((0..9).filter(|_| backoff.suspends_step()).count(), 4);
    }
}
