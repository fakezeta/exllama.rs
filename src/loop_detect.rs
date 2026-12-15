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
    eligible(tokens, final_check) && check_suffix(tokens, within_mismatch_budget)
}

fn eligible(tokens: &[u32], final_check: bool) -> bool {
    tokens.len() >= EXACT_MIN && (final_check || tokens.len().is_multiple_of(CHECK_INTERVAL))
}

// Keep the candidate scan identical for the production and reference
// mismatch counters, and out of the per-token cadence check.
#[inline(never)]
fn check_suffix(tokens: &[u32], within_budget: fn(&[u32], &[u32], usize) -> bool) -> bool {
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
        if within_budget(&near[period..], &near[..span - period], budget) {
            return true;
        }
    }
    false
}

fn within_mismatch_budget(a: &[u32], b: &[u32], mut budget: usize) -> bool {
    // Skip equal blocks using the standard library's slice comparison.
    // Count individual changes only in differing blocks.
    for (a, b) in a.chunks(32).zip(b.chunks(32)) {
        if a != b {
            let mismatches = a.iter().zip(b).filter(|(x, y)| x != y).count();
            let Some(left) = budget.checked_sub(mismatches) else {
                return false;
            };
            budget = left;
        }
    }
    true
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
    #[ignore = "release-mode timing probe; no wall-time assertions"]
    fn clean_loop_detection_overhead() {
        use std::{hint::black_box, time::Instant};

        fn original(tokens: &[u32], final_check: bool) -> bool {
            eligible(tokens, final_check)
                && check_suffix(tokens, |a, b, budget| {
                    a.iter()
                        .zip(b)
                        .filter(|(x, y)| x != y)
                        .take(budget + 1)
                        .count()
                        <= budget
                })
        }

        fn time(
            tokens: &[u32],
            detector: Option<fn(&[u32], bool) -> bool>,
            repetitions: usize,
        ) -> f64 {
            let start = Instant::now();
            let mut flagged = false;
            for _ in 0..repetitions {
                for end in 1..=tokens.len() {
                    if let Some(check) = black_box(detector).filter(|_| !flagged) {
                        flagged = check(black_box(&tokens[..end]), false);
                    }
                }
                if let Some(check) = detector.filter(|_| !flagged) {
                    flagged = check(black_box(tokens), true);
                }
                assert!(!flagged, "clean fixture produced a false positive");
            }
            start.elapsed().as_secs_f64() * 1e9 / (tokens.len() * repetitions) as f64
        }

        let unique: Vec<u32> = (0..32_768).collect();
        let structured: Vec<u32> = (0..32_768)
            .map(|i| if i % 64 < 8 { 1_000 + i } else { i % 64 })
            .collect();
        for (name, tokens, reps) in [
            ("short unique", &unique[..256], 4096),
            ("long unique", &unique[..], 32),
            ("long structured", &structured[..], 16),
        ] {
            time(tokens, Some(check), 1);
            let mut off = Vec::new();
            let mut original_times = Vec::new();
            let mut optimized = Vec::new();
            for pair in 0..7 {
                off.push(time(tokens, None, reps));
                if pair % 2 == 0 {
                    original_times.push(time(tokens, Some(original), reps));
                    optimized.push(time(tokens, Some(check), reps));
                } else {
                    optimized.push(time(tokens, Some(check), reps));
                    original_times.push(time(tokens, Some(original), reps));
                }
            }
            println!("{name} ({} tokens):", tokens.len());
            for (mode, mut times) in [
                ("off", off),
                ("original", original_times),
                ("optimized", optimized),
            ] {
                times.sort_by(f64::total_cmp);
                println!(
                    "  {mode}: {:.2} [{:.2}, {:.2}] ns/token",
                    times[3], times[0], times[6]
                );
            }
        }
    }

    #[test]
    fn block_mismatch_count_matches_scalar_at_budget_boundary() {
        let a = [0; 257];
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 257] {
            for stride in [1, 2, 17, 32, 33, 258] {
                let mut b = a;
                for i in (0..len).step_by(stride) {
                    b[i] = 1;
                }
                let expected = a[..len]
                    .iter()
                    .zip(&b[..len])
                    .filter(|(x, y)| x != y)
                    .count();
                for budget in [expected.saturating_sub(1), expected, expected + 1] {
                    assert_eq!(
                        within_mismatch_budget(&a[..len], &b[..len], budget),
                        expected <= budget
                    );
                }
            }
        }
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
