//! Zero-VRAM CPU suffix-matching drafter for lossless speculative decoding.
//!
//! Inspired by prompt-lookup / n-gram suffix drafting (as used in Strata's
//! `muse-glimmer15-sm86` engine): searches backwards through the prompt and
//! already-generated history for the longest recent suffix matching the tail
//! ending at the current anchor token, and proposes the tokens that followed
//! that match. Requires zero extra model weights or VRAM, runs in
//! sub-microsecond CPU time, and pairs with the target model's greedy
//! multi-token verification pass to guarantee identical output to `M = 1`
//! greedy decoding.

/// Maximum suffix length probed when looking for a historical match.
const MAX_SUFFIX_LEN: usize = 8;
/// Minimum suffix length required to propose a draft (avoids noisy unigram
/// matches while immediately capturing repeated bigrams, identifiers, and
/// structured output).
const MIN_SUFFIX_LEN: usize = 2;

/// Cumulative speculative decoding counters for a [`super::Generator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Number of multi-token verification steps executed on the GPU.
    pub verify_steps: usize,
    /// Total draft tokens submitted for verification (excluding anchors).
    pub draft_tokens: usize,
    /// Total draft tokens accepted by the target model.
    pub accepted_tokens: usize,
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

/// Stateless CPU suffix drafter operating over the committed token history
/// plus the pending anchor token.
#[derive(Clone, Copy, Debug, Default)]
pub struct SuffixDrafter;

impl SuffixDrafter {
    /// Propose up to `max_draft` tokens following the longest most-recent
    /// match of the suffix ending in `[...history, anchor]`.
    ///
    /// Returns an empty `Vec` when no suffix of length `>= 2` matches or when
    /// `max_draft == 0`.
    pub fn draft(history: &[u32], anchor: u32, max_draft: usize) -> Vec<u32> {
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
        // Probe longest suffixes first, scanning backwards so the most recent
        // matching continuation wins.
        for len in (MIN_SUFFIX_LEN..=max_len).rev() {
            // `end` is the exclusive end of the candidate match in `history`,
            // so `token_at(end)` is the first drafted token (must lie strictly
            // before the anchor's own suffix end `total - 1` so we have at
            // least one continuation token).
            let mut end = total - 1;
            while end > len {
                end -= 1;
                // Quick check on the last token of the suffix (= anchor).
                if token_at(end - 1) != anchor {
                    continue;
                }
                let mut matched = true;
                for k in 1..len {
                    if token_at(end - 1 - k) != token_at(total - 1 - k) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    let avail = (total - 1 - end).min(max_draft);
                    if avail > 0 {
                        let mut out = Vec::with_capacity(avail);
                        for j in 0..avail {
                            out.push(token_at(end + j));
                        }
                        return out;
                    }
                }
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_longest_most_recent_suffix_continuation() {
        // History contains `[10, 20, 30, 40, 50]` earlier and `[10, 20, 99, 10, 20, 30]` later.
        // Anchor is `30` after `[..., 10, 20]`, matching `[10, 20, 30]` -> drafts `[40, 50]`.
        let history = [10, 20, 30, 40, 50, 1, 2, 10, 20];
        let draft = SuffixDrafter::draft(&history, 30, 4);
        assert_eq!(draft, vec![40, 50, 1, 2]);
    }

    #[test]
    fn prefers_longer_match_over_shorter_recent_match() {
        // `[1, 2, 3, 4]` followed by `[9, 9]` earlier, `[2, 3, 4]` followed by `[8]` later.
        // Tail `[1, 2, 3]` + anchor `4` matches length-4 `[1, 2, 3, 4]` -> `[9, 9]`.
        let history = [1, 2, 3, 4, 9, 9, 2, 3, 4, 8, 1, 2, 3];
        let draft = SuffixDrafter::draft(&history, 4, 2);
        assert_eq!(draft, vec![9, 9]);
    }

    #[test]
    fn returns_empty_when_no_bigram_or_longer_matches() {
        let history = [1, 2, 3, 4, 5];
        assert!(SuffixDrafter::draft(&history, 6, 4).is_empty());
        // Single-token unigram match (only `3` repeats) is skipped.
        assert!(SuffixDrafter::draft(&[1, 3, 7, 8], 3, 4).is_empty());
    }
}
