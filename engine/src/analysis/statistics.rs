// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Permutation test of a statistic of two spike trains

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Test with permutations whether a statistic of two trains is larger than by chance.
///
/// The samples of both trains are put together, mixed and divided again into two trains of the old
/// lengths. This is a permutation test and not a bootstrap: samples are drawn without replacement.
/// Its null hypothesis is that all samples are exchangeable, so a difference of the rates and an
/// order in time inside a train count against it as well as a bond between the trains.
///
/// Returns the statistic of the two trains and the two-sided p-value `(b + 1) / (n_surrogates + 1)`,
/// with `b` mixtures at least as far from zero as the data, which is never zero (Phipson & Smyth
/// 2010, doi:10.2202/1544-6115.1585). The function takes a Rust closure and has no Python binding.
pub fn significance_bootstrap<F>(
    statistic_func: F,
    train_a: &[f64],
    train_b: &[f64],
    n_surrogates: usize,
    seed: u64,
) -> (f64, f64)
where
    F: Fn(&[f64], &[f64]) -> f64,
{
    let observed = statistic_func(train_a, train_b);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut samples = [train_a, train_b].concat();
    let mut count_extreme = 0_usize;
    for _ in 0..n_surrogates {
        samples.shuffle(&mut rng);
        let (a, b) = samples.split_at(train_a.len());
        if statistic_func(a, b).abs() >= observed.abs() {
            count_extreme += 1;
        }
    }
    let p_value = (count_extreme + 1) as f64 / (n_surrogates + 1) as f64;
    (observed, p_value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn difference_of_sums(a: &[f64], b: &[f64]) -> f64 {
        a.iter().sum::<f64>() - b.iter().sum::<f64>()
    }

    /// With one spike in four samples and one sample in the first train, a quarter of the mixtures
    /// has the spike there. Five standard deviations of a share of 20,000 draws are 0.015.
    #[test]
    fn a_quarter_of_the_mixtures_is_as_extreme() {
        let first = |a: &[f64], _: &[f64]| a[0];
        let (observed, p_value) = significance_bootstrap(first, &[1.0], &[0.0; 3], 20_000, 3);
        assert_eq!(observed, 1.0);
        assert!((p_value - 0.25).abs() < 0.015, "{p_value}");
    }

    /// Two of the six ways to choose two samples of four are as far from zero as the data, one on
    /// each side. Five standard deviations are 0.017.
    #[test]
    fn both_sides_count() {
        let (a, b) = ([0.0, 0.0], [1.0, 1.0]);
        let (observed, p_value) = significance_bootstrap(difference_of_sums, &a, &b, 20_000, 5);
        assert_eq!(observed, -2.0);
        assert!((p_value - 1.0 / 3.0).abs() < 0.017, "{p_value}");
    }

    /// Only two of the 12,870 ways to divide 16 samples are as extreme, so none of 99 is expected.
    #[test]
    fn the_p_value_is_never_zero() {
        let (a, b) = ([10.0; 8], [0.0; 8]);
        let (_, p_value) = significance_bootstrap(difference_of_sums, &a, &b, 99, 42);
        assert_eq!(p_value, 0.01);
    }

    #[test]
    fn equal_samples_and_no_mixtures_give_one() {
        let same = [1.0; 5];
        assert_eq!(
            significance_bootstrap(difference_of_sums, &same, &same, 50, 1),
            (0.0, 1.0)
        );
        assert_eq!(
            significance_bootstrap(difference_of_sums, &same, &[0.0], 0, 1),
            (5.0, 1.0)
        );
    }

    #[test]
    fn a_seed_gives_the_same_mixtures_again() {
        let (a, b) = ([1.0, 2.0, 3.0, 4.0, 9.0], [2.0, 5.0, 7.0, 8.0]);
        let test = |seed| significance_bootstrap(difference_of_sums, &a, &b, 200, seed).1;
        assert_eq!(test(42), test(42));
        assert!((0..20).any(|seed| test(seed) != test(42)));
    }
}
