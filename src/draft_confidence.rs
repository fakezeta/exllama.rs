//! Sequential draft truncation, ported from ExLlamaV3's
//! DraftConfidenceCalibrator (813d9d3, MIT). See third_party/exllamav3/LICENSE.
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct Calibrator {
    bins: BTreeMap<i32, (f64, f64)>,
    total: f64,
}

impl Calibrator {
    pub(crate) const REACH_TARGET: f64 = 0.4;

    pub(crate) fn label(&mut self, score: f32, accepted: bool) {
        if !score.is_finite() {
            return;
        }
        let bin = self.bins.entry(score.floor() as i32).or_default();
        bin.0 += 1.0;
        bin.1 += if accepted { 1.0 } else { 0.0 };
        self.total += 1.0;
    }

    pub(crate) fn decay(&mut self) {
        self.total *= 0.995;
        for (tested, accepted) in self.bins.values_mut() {
            *tested *= 0.995;
            *accepted *= 0.995;
        }
    }

    pub(crate) fn estimate(&self, score: f32) -> f64 {
        if self.total < 64.0 || !score.is_finite() {
            return 1.0;
        }
        let index = score.floor() as i32;
        self.bins
            .range(..=index)
            .rev()
            .chain(
                self.bins
                    .range((std::ops::Bound::Excluded(index), std::ops::Bound::Unbounded)),
            )
            .find_map(|(_, &(tested, accepted))| {
                if tested >= 8.0 {
                    Some(accepted / tested)
                } else {
                    None
                }
            })
            .unwrap_or(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrates_only_after_burn_in_and_skips_sparse_bins() {
        let mut cal = Calibrator::default();
        for i in 0..63 {
            cal.label(3.2, i % 2 == 0);
        }
        assert_eq!(cal.estimate(3.2), 1.0);
        cal.label(8.0, false);
        assert_eq!(cal.estimate(8.0), 32.0 / 63.0);
        assert_eq!(cal.estimate(0.0), 32.0 / 63.0);
        cal.decay();
        assert_eq!(cal.estimate(3.2), 1.0);
    }
}
