//! Bounded token-suffix loop detection, inspired by ExLlamaV3's
//! `generator/loop_detect.py`. This simpler detector uses exact token
//! comparisons and fixed periods; it does not track insertions/deletions.

const MAX_PERIOD: usize = 1024;
const MAX_HISTORY: usize = 8 * MAX_PERIOD;
const CHECK_INTERVAL: usize = 32;
const EXACT_MIN: usize = 256;
const NEAR_MIN: usize = 2048;

/// The caller supplies committed completion tokens, not the prompt or drafts.
/// No allocation or work on intervening tokens beyond the cadence check.
pub(crate) fn check(tokens: &[u32], final_check: bool) -> bool {
    if tokens.len() < EXACT_MIN || (!final_check && !tokens.len().is_multiple_of(CHECK_INTERVAL)) {
        return false;
    }
    let suffix = &tokens[tokens.len().saturating_sub(MAX_HISTORY)..];
    let end = suffix.len();
    for period in 1..=MAX_PERIOD.min(end / 4) {
        // A common suffix selects candidate periods before comparing the span.
        if suffix[end - 6..] != suffix[end - period - 6..end - period] {
            continue;
        }
        let span = EXACT_MIN.max(4 * period);
        let exact = &suffix[end - span..];
        if exact[period..] == exact[..span - period] {
            return true;
        }
        let span = NEAR_MIN.max(8 * period);
        if period < 16 || span > end {
            continue;
        }
        let near = &suffix[end - span..];
        // At least 98% of aligned tokens must match. Stop at the first
        // mismatch beyond the budget, even in an enabled clean stream.
        let budget = (span - period) / 50;
        let mismatches = near[period..]
            .iter()
            .zip(near)
            .filter(|(a, b)| a != b)
            .take(budget + 1)
            .count();
        if mismatches <= budget {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_exact_and_near_loops() {
        assert!(!check(&[7; EXACT_MIN - 1], true));
        assert!(check(&[7; EXACT_MIN], false));
        let mut near: Vec<u32> = (0..NEAR_MIN).map(|i| (i % 64) as u32).collect();
        for (i, token) in near.iter_mut().enumerate().skip(11).step_by(64) {
            // One variation in some copies, rather than a new exact period.
            if i / 64 % 3 == 1 {
                *token = 10_000 + i as u32;
            }
        }
        assert!(!check(&near[..NEAR_MIN - 1], true));
        assert!(check(&near, false));
    }

    #[test]
    fn ignores_clean_and_short_repeated_spans() {
        let mut clean: Vec<u32> = (0..4096).collect();
        clean.extend([1, 2, 3].repeat(20));
        assert!(!check(&clean, true));
        let growing: Vec<_> = (0..4096)
            .map(|i| if i % 4 == 0 { i } else { i % 4 })
            .collect();
        assert!(!check(&growing, true));
    }
}
