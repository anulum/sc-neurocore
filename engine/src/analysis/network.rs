// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Network-level spike train analysis: connectivity, coincidences, assemblies, chains

use std::cmp::Reverse;

use super::basic::{bin_spike_train, spike_steps};
use super::correlation::{cross_correlation, steps_within};
use nalgebra::{DMatrix, DVector, DVectorView, SymmetricEigen};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

/// Rounds of the component analysis at most, as in the program of Lopes-dos-Santos et al.
const ROUNDS: usize = 500;

/// Largest absolute cross-correlation of every pair of trains, at lags of up to `max_lag_ms` to
/// either side.
///
/// Returns the rows of a symmetric matrix with 1 on the diagonal. For two trains or more a negative
/// or infinite `max_lag_ms` and a `dt` (s) that is not a finite number above zero are refused.
pub fn functional_connectivity(
    trains: &[&[i32]],
    max_lag_ms: f64,
    dt: f64,
) -> Result<Vec<Vec<f64>>, String> {
    let n = trains.len();
    let mut mat = vec![vec![1.0; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let (cc, _) = cross_correlation(trains[i], trains[j], max_lag_ms, dt)?;
            let peak = cc.iter().map(|v| v.abs()).fold(0.0, f64::max);
            mat[i][j] = peak;
            mat[j][i] = peak;
        }
    }
    Ok(mat)
}

/// Bins in which all trains fire together, if that happens more often than by chance.
///
/// A train is active in a bin with the probability `p_i`, its share of active bins, so independent
/// trains are all active in `bins * prod(p_i)` bins on average. The coincidences are unitary events
/// when a Poisson count with this mean reaches the observed number with a probability below `alpha`
/// (Grün, Diesmann & Aertsen 2002, Neural Comput. 14:43). The test speaks about all coincidences at
/// once, and the rates must be steady over the trains.
///
/// The shortest train sets the number of bins. No more coincidences than chance explains and fewer
/// than two trains give an empty vector. An `alpha` outside 0 to 1 and a bin below one step are
/// refused.
pub fn unitary_events(trains: &[&[i32]], bin_size: i64, alpha: f64) -> Result<Vec<usize>, String> {
    require_level(alpha)?;
    if trains.len() < 2 {
        return Ok(vec![]);
    }
    let counts = binned_counts(trains, bin_size)?;
    let bins = counts[0].len();
    let active = |row: &Vec<i64>| row.iter().filter(|&&count| count > 0).count();
    let shares = counts.iter().map(|row| active(row) as f64 / bins as f64);
    let expected = bins as f64 * shares.product::<f64>();
    let together: Vec<usize> = (0..bins)
        .filter(|&bin| counts.iter().all(|row| row[bin] > 0))
        .collect();
    if poisson_at_least(together.len(), expected) >= alpha {
        return Ok(vec![]);
    }
    Ok(together)
}

/// Groups of neurons that fire in the same bins, by principal and independent components.
///
/// The counts per bin are z-scored. Every eigenvalue of their correlation matrix above
/// `(1 + sqrt(neurons / bins))^2`, the Marčenko-Pastur bound for independent trains, stands for one
/// assembly. An independent component analysis inside the space of these eigenvectors gives one
/// weight pattern per assembly (Lopes-dos-Santos, Ribeiro & Tort 2013, J. Neurosci. Methods
/// 220:149).
///
/// A pattern has length 1 and its largest weight is positive. A member has more than `threshold`
/// times the weight `1 / sqrt(n)` that all `n` neurons would have in an even pattern; this rule is
/// the library's own. Returns the members of each assembly with at least two of them; a neuron can
/// belong to several. Fewer than three trains give an empty vector. A bin below one step and no
/// more bins than trains are refused.
pub fn cell_assembly_detection(
    trains: &[&[i32]],
    bin_size: i64,
    threshold: f64,
) -> Result<Vec<Vec<usize>>, String> {
    let n = trains.len();
    if n < 3 {
        return Ok(vec![]);
    }
    let counts = binned_counts(trains, bin_size)?;
    let bins = counts[0].len();
    if bins <= n {
        return Err(format!(
            "needs more bins than trains, got {bins} bins for {n} trains"
        ));
    }
    let mut scores = DMatrix::from_fn(n, bins, |i, bin| counts[i][bin] as f64);
    for mut row in scores.row_iter_mut() {
        let mean = row.mean();
        let spread = (row.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / bins as f64).sqrt();
        let unit = if spread > 0.0 { spread } else { 1.0 };
        row.apply(|count| *count = (*count - mean) / unit);
    }
    let eigen = SymmetricEigen::new(&scores * scores.transpose() / bins as f64);
    let bound = (1.0 + (n as f64 / bins as f64).sqrt()).powi(2);
    let significant: Vec<usize> = (0..n).filter(|&i| eigen.eigenvalues[i] > bound).collect();
    if significant.is_empty() {
        return Ok(vec![]);
    }
    let whitening = DMatrix::from_fn(n, significant.len(), |i, column| {
        let k = significant[column];
        eigen.eigenvectors[(i, k)] / eigen.eigenvalues[k].sqrt()
    });
    let patterns = &whitening * independent_rotation(&(whitening.transpose() * &scores))?;
    let mut groups: Vec<Vec<usize>> = patterns
        .column_iter()
        .map(|pattern| members(pattern, threshold))
        .filter(|group| group.len() >= 2)
        .collect();
    groups.sort();
    Ok(groups)
}

/// Chains of neurons in the order of the delays at which they follow each other.
///
/// Neuron `j` follows neuron `i` when the most frequent delay between their spikes occurs more
/// often than independent trains explain: a Poisson count with the mean `steps * p_i * p_j` reaches
/// the observed number with a probability below `alpha`, divided by the number of delays (up to
/// `max_delay_ms`) and ordered pairs that are looked at. A chain goes from each neuron to the one
/// that follows it soonest.
///
/// This is a heuristic of this library and not a published detector: in the synfire chain of Abeles
/// (1991, Corticonics) whole pools of neurons fire together one after the other, here a link is a
/// single pair, and nothing tests that the links of a chain fire in one sweep.
///
/// The trains are cut to the shortest. Returns the chains of at least `min_chain_length` neurons,
/// longest first, without those whose neurons are all part of a longer one. An `alpha` outside 0 to
/// 1 and a duration that is no usable length of time are refused.
pub fn synfire_chain_detection(
    trains: &[&[i32]],
    dt: f64,
    max_delay_ms: f64,
    min_chain_length: usize,
    alpha: f64,
) -> Result<Vec<Vec<usize>>, String> {
    require_level(alpha)?;
    let longest = steps_within(max_delay_ms, dt * 1000.0)?;
    let steps = trains.iter().map(|train| train.len()).min().unwrap_or(0);
    let longest = longest.min(steps.saturating_sub(1));
    if trains.len() < min_chain_length || longest < 1 {
        return Ok(vec![]);
    }
    let cut: Vec<&[i32]> = trains.iter().map(|train| &train[..steps]).collect();
    let delays = significant_delays(&cut, longest, alpha);
    let mut found: Vec<Vec<usize>> = (0..trains.len()).map(|i| follow(&delays, i)).collect();
    found.sort_by_key(|chain| Reverse(chain.len()));
    let mut chains: Vec<Vec<usize>> = vec![];
    for chain in found {
        let part_of = |longer: &Vec<usize>| chain.iter().all(|neuron| longer.contains(neuron));
        if chain.len() >= min_chain_length && !chains.iter().any(part_of) {
            chains.push(chain);
        }
    }
    Ok(chains)
}

/// Refuse a significance level that is no probability between 0 and 1.
pub(super) fn require_level(alpha: f64) -> Result<(), String> {
    if alpha > 0.0 && alpha < 1.0 {
        return Ok(());
    }
    Err(format!("alpha must lie between 0 and 1, got {alpha:?}"))
}

/// The counts of all trains per bin, cut to the shortest train.
fn binned_counts(trains: &[&[i32]], bin_size: i64) -> Result<Vec<Vec<i64>>, String> {
    if bin_size < 1 {
        return Err(format!(
            "bin_size must be a positive integer, got {bin_size}"
        ));
    }
    let count = |train: &&[i32]| bin_spike_train(train, bin_size as usize);
    let mut counts: Vec<Vec<i64>> = trains.iter().map(count).collect();
    let bins = counts.iter().map(Vec::len).min().unwrap_or(0);
    for row in &mut counts {
        row.truncate(bins);
    }
    Ok(counts)
}

/// Probability that a Poisson count with this mean is at least `count`.
///
/// The terms of the smaller side of the law are added from the largest one on.
fn poisson_at_least(count: usize, mean: f64) -> f64 {
    if count == 0 {
        return 1.0;
    }
    if mean == 0.0 {
        return 0.0;
    }
    let term = |k: usize| (k as f64 * mean.ln() - mean - libm::lgamma(k as f64 + 1.0)).exp();
    if count as f64 > mean {
        let (mut k, mut next, mut above) = (count, term(count), 0.0);
        while next > above * f64::EPSILON {
            above += next;
            k += 1;
            next *= mean / k as f64;
        }
        return above;
    }
    let (mut k, mut next, mut below) = (count - 1, term(count - 1), 0.0);
    while next > below * f64::EPSILON {
        below += next;
        next *= k as f64 / mean;
        k = k.saturating_sub(1);
    }
    1.0 - below
}

/// Rotate white signals (signals by bins) into independent ones; the columns are directions.
///
/// The fixed-point iteration with tanh and symmetric orthogonalisation of Hyvärinen (1999, IEEE
/// Trans. Neural Netw. 10:626), from a fixed random start.
fn independent_rotation(white: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let (size, bins) = (white.nrows(), white.ncols() as f64);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let start: DMatrix<f64> = DMatrix::from_fn(size, size, |_, _| rng.sample(StandardNormal));
    let mut rotation = start.qr().q();
    for _ in 0..ROUNDS {
        let bounded = (rotation.transpose() * white).map(f64::tanh);
        let slopes = DVector::from_fn(size, |i, _| 1.0 - bounded.row(i).norm_squared() / bins);
        let step = white * bounded.transpose() / bins - &rotation * DMatrix::from_diagonal(&slopes);
        // The nearest rotation has the same singular vectors and the singular values 1.
        let mut parts = step.svd(true, true);
        parts.singular_values.fill(1.0);
        let turned = parts.recompose()?;
        let pairs = turned.column_iter().zip(rotation.column_iter());
        let turn = pairs.map(|(new, old)| 1.0 - new.dot(&old).abs());
        let settled = turn.fold(0.0, f64::max) <= 1e-10;
        rotation = turned;
        if settled {
            break;
        }
    }
    Ok(rotation)
}

/// The neurons with more than `threshold` times the weight of an even pattern.
fn members(pattern: DVectorView<'_, f64>, threshold: f64) -> Vec<usize> {
    let larger = |a: f64, b: f64| if b.abs() > a.abs() { b } else { a };
    let largest = pattern.iter().copied().fold(0.0, larger);
    let unit = pattern.norm() * largest.signum();
    let limit = threshold / (pattern.len() as f64).sqrt();
    let weights = pattern.iter().enumerate();
    weights
        .filter(|(_, &weight)| weight / unit > limit)
        .map(|(i, _)| i)
        .collect()
}

/// The most frequent delay (steps) of each ordered pair, 0 where chance explains it.
fn significant_delays(trains: &[&[i32]], longest: usize, alpha: f64) -> Vec<Vec<usize>> {
    let n = trains.len();
    let times: Vec<Vec<usize>> = trains.iter().map(|train| spike_steps(train)).collect();
    let mut delays = vec![vec![0; n]; n];
    for (i, train_delays) in delays.iter_mut().enumerate() {
        let steps = trains[i].len() as f64;
        for (j, delay) in train_delays.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let follows = |&&time: &&usize, lag: usize| trains[j].get(time + lag) > Some(&0);
            let (mut most, mut frequent) = (0, 1);
            for lag in 1..=longest {
                let count = times[i].iter().filter(|time| follows(time, lag)).count();
                if count > most {
                    (most, frequent) = (count, lag);
                }
            }
            let expected = times[i].len() as f64 * times[j].len() as f64 / steps;
            let looked_at = longest as f64 * n as f64 * (n - 1) as f64;
            if poisson_at_least(most, expected) < alpha / looked_at {
                *delay = frequent;
            }
        }
    }
    delays
}

/// Walk from `start` to the neuron that follows soonest until no new one follows.
fn follow(delays: &[Vec<usize>], start: usize) -> Vec<usize> {
    let mut chain = vec![];
    let mut soonest = Some(start);
    while let Some(neuron) = soonest {
        chain.push(neuron);
        let ahead = delays[neuron].iter().enumerate();
        let new = ahead.filter(|(j, &delay)| delay > 0 && !chain.contains(j));
        soonest = new.min_by_key(|(_, &delay)| delay).map(|(j, _)| j);
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slices(trains: &[Vec<i32>]) -> Vec<&[i32]> {
        trains.iter().map(Vec::as_slice).collect()
    }

    fn train_of(spikes: &[usize], steps: usize) -> Vec<i32> {
        let mut train = vec![0; steps];
        for &spike in spikes {
            train[spike] = 1;
        }
        train
    }

    /// Independent trains with this probability of a spike in each step.
    fn poisson_group(rng: &mut ChaCha8Rng, n: usize, steps: usize, p: f64) -> Vec<Vec<i32>> {
        let mut train = || (0..steps).map(|_| i32::from(rng.random_bool(p))).collect();
        (0..n).map(|_| train()).collect()
    }

    #[test]
    fn the_connectivity_is_the_largest_absolute_correlation() {
        // Without their means the trains are 3, -1, -1, -1 and -1, 3, -1, -1 quarters: one step
        // apart the products add up to 11 sixteenths, and the norm is 12 sixteenths.
        let trains = [train_of(&[0], 4), train_of(&[1], 4), train_of(&[0], 4)];
        let mat = functional_connectivity(&slices(&trains), 2.0, 0.001).unwrap();
        for (row, wanted) in mat.iter().zip([
            [1.0, 11.0 / 12.0, 1.0],
            [11.0 / 12.0, 1.0, 11.0 / 12.0],
            [1.0, 11.0 / 12.0, 1.0],
        ]) {
            for (value, want) in row.iter().zip(wanted) {
                assert!((value - want).abs() < 1e-12, "{mat:?}");
            }
        }
        // Trains that take turns have the correlation -1 at lag 0.
        let turns = [train_of(&[0, 2], 4), train_of(&[1, 3], 4)];
        let mat = functional_connectivity(&slices(&turns), 0.0, 0.001).unwrap();
        assert!((mat[0][1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_useless_lag_or_step_is_refused_for_a_pair() {
        let trains = [train_of(&[0], 4), train_of(&[1], 4)];
        for dt in [0.0, -0.001, f64::NAN, f64::INFINITY] {
            let message = functional_connectivity(&slices(&trains), 20.0, dt).unwrap_err();
            assert!(message.starts_with("dt must be finite and positive"));
        }
        for lag in [-1.0, f64::NAN, f64::INFINITY] {
            let message = functional_connectivity(&slices(&trains), lag, 0.001).unwrap_err();
            assert!(message.starts_with("max_lag_ms must be finite and non-negative"));
        }
        let single = functional_connectivity(&slices(&trains[..1]), 20.0, 0.0);
        assert_eq!(single, Ok(vec![vec![1.0]]));
        assert_eq!(functional_connectivity(&[], 20.0, 0.001), Ok(vec![]));
    }

    #[test]
    fn the_tail_of_the_poisson_law() {
        let near = |value: f64, wanted: f64| {
            assert!((value / wanted - 1.0).abs() < 1e-11, "{value} and {wanted}");
        };
        for mean in [0.3_f64, 1.0, 2.0, 7.0] {
            near(poisson_at_least(1, mean), -(-mean).exp_m1());
            let up_to_two = (-mean).exp() * (1.0 + mean + mean * mean / 2.0);
            near(poisson_at_least(3, mean), 1.0 - up_to_two);
        }
        // The series of 1 - exp(-m) (1 + m + m^2 / 2) for a small mean.
        let mean = 1e-3_f64;
        let series = 1.0 / 6.0 - mean / 8.0 + mean.powi(2) / 20.0 - mean.powi(3) / 72.0;
        near(poisson_at_least(3, mean), mean.powi(3) * series);
        assert_eq!(poisson_at_least(0, 5.0), 1.0);
        assert_eq!(poisson_at_least(2, 0.0), 0.0);
        near(poisson_at_least(1, 1e5), 1.0);
    }

    #[test]
    fn the_level_of_unitary_events_is_the_tail_of_the_poisson_law() {
        // Two trains that are active in 40 of 100 bins meet 16 times by chance.
        for coincidences in [16, 20, 24, 28] {
            let first: Vec<usize> = (0..40).collect();
            let second: Vec<usize> = (40 - coincidences..80 - coincidences).collect();
            let trains = [train_of(&first, 100), train_of(&second, 100)];
            let (mut term, mut fewer) = ((-16.0_f64).exp(), 0.0);
            for k in 1..=coincidences {
                fewer += term;
                term *= 16.0 / k as f64;
            }
            let events = |alpha| unitary_events(&slices(&trains), 1, alpha).unwrap();
            let shared: Vec<usize> = (40 - coincidences..40).collect();
            assert_eq!(events(1.001 * (1.0 - fewer)), shared);
            assert!(events(0.999 * (1.0 - fewer)).is_empty());
        }
    }

    #[test]
    fn a_unitary_event_needs_all_trains_in_a_bin() {
        // Three trains meet in bins 2 and 7; two of them alone in bin 5 do not count.
        let trains = [
            train_of(&[10, 25, 35], 1000),
            train_of(&[12, 29, 39], 1000),
            train_of(&[14, 36], 990),
        ];
        assert_eq!(unitary_events(&slices(&trains), 5, 0.05), Ok(vec![2, 7]));
        assert_eq!(unitary_events(&slices(&trains[..1]), 5, 0.05), Ok(vec![]));
        let silent = [vec![1; 50], vec![0; 50]];
        assert_eq!(unitary_events(&slices(&silent), 5, 0.05), Ok(vec![]));
    }

    #[test]
    fn a_useless_level_or_bin_is_refused() {
        let trains = [vec![1; 50], vec![1; 50], vec![1; 50]];
        let trains = slices(&trains);
        for alpha in [0.0, 1.0, -0.1, f64::NAN] {
            let wanted = format!("alpha must lie between 0 and 1, got {alpha:?}");
            assert_eq!(unitary_events(&trains, 5, alpha), Err(wanted.clone()));
            assert_eq!(
                synfire_chain_detection(&trains, 0.001, 20.0, 3, alpha),
                Err(wanted)
            );
        }
        for bin_size in [0, -5] {
            let wanted = format!("bin_size must be a positive integer, got {bin_size}");
            assert_eq!(unitary_events(&trains, bin_size, 0.05), Err(wanted.clone()));
            assert_eq!(cell_assembly_detection(&trains, bin_size, 1.0), Err(wanted));
        }
        assert!(synfire_chain_detection(&trains, 0.0, 20.0, 3, 0.01).is_err());
        assert_eq!(
            cell_assembly_detection(&trains, 25, 1.0),
            Err("needs more bins than trains, got 2 bins for 3 trains".to_string())
        );
    }

    #[test]
    fn two_assemblies_of_one_strength_come_apart() {
        // Neuron 3 takes part in both groups and is named in both.
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut trains = poisson_group(&mut rng, 20, 20_000, 0.01);
        for _ in 0..200 {
            for group in [[0, 1, 2, 3], [3, 4, 5, 6]] {
                let time = rng.random_range(0..20_000);
                for neuron in group {
                    trains[neuron][time] = 1;
                }
            }
        }
        let groups = cell_assembly_detection(&slices(&trains), 5, 1.0).unwrap();
        assert_eq!(groups, [vec![0, 1, 2, 3], vec![3, 4, 5, 6]]);
    }

    #[test]
    fn the_threshold_counts_in_weights_of_an_even_pattern() {
        // Four equal members among sixteen neurons have twice the weight of an even pattern.
        let mut trains = poisson_group(&mut ChaCha8Rng::seed_from_u64(6), 16, 40_000, 0.02);
        for neuron in 1..4 {
            trains[neuron] = trains[0].clone();
        }
        let trains = slices(&trains);
        assert_eq!(
            cell_assembly_detection(&trains, 5, 1.9),
            Ok(vec![vec![0, 1, 2, 3]])
        );
        assert_eq!(cell_assembly_detection(&trains, 5, 2.1), Ok(vec![]));
        // Two copies among two trains are too few to look at.
        assert_eq!(cell_assembly_detection(&trains[..2], 5, 1.0), Ok(vec![]));
    }

    #[test]
    fn independent_and_silent_trains_are_no_assembly() {
        let mut trains = poisson_group(&mut ChaCha8Rng::seed_from_u64(7), 8, 10_000, 0.02);
        trains[2].fill(0);
        assert_eq!(
            cell_assembly_detection(&slices(&trains), 5, 1.0),
            Ok(vec![])
        );
    }

    #[test]
    fn a_known_rotation_of_independent_signals_is_undone() {
        // Two signals with the values -2, 2 and six times 0 have the variance 1; every pair of
        // values once makes them independent. They are mixed by a rotation of 30 degrees.
        let values = [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let source = DMatrix::from_fn(2, 64, |i, k| values[if i == 0 { k / 8 } else { k % 8 }]);
        let (sine, cosine) = std::f64::consts::FRAC_PI_6.sin_cos();
        let mixing = DMatrix::from_row_slice(2, 2, &[cosine, -sine, sine, cosine]);
        let rotation = independent_rotation(&(&mixing * source)).unwrap();
        let undone = (mixing.transpose() * rotation).abs();
        for column in undone.column_iter() {
            assert!((column.max() - 1.0).abs() < 1e-9 && column.min() < 1e-4);
        }
        assert!((undone.row(0).max() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_chain_is_found_once_and_in_order() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let mut trains = poisson_group(&mut rng, 5, 20_000, 0.005);
        for _ in 0..100 {
            let time = rng.random_range(0..19_000);
            for (neuron, delay) in [(2, 0), (0, 3), (3, 8), (1, 12)] {
                trains[neuron][time + delay] = 1;
            }
        }
        let trains = slices(&trains);
        let chains = |dt, delay, length| synfire_chain_detection(&trains, dt, delay, length, 0.01);
        assert_eq!(chains(0.001, 20.0, 3), Ok(vec![vec![2, 0, 3, 1]]));
        assert_eq!(chains(0.001, 20.0, 5), Ok(vec![]));
        // At steps of 2 ms the delay of 5 steps is 10 ms.
        assert_eq!(chains(0.002, 10.0, 3), Ok(vec![vec![2, 0, 3, 1]]));
        assert_eq!(chains(0.002, 9.0, 3), Ok(vec![]));
        assert_eq!(chains(0.001, 0.5, 3), Ok(vec![]));
        assert_eq!(
            synfire_chain_detection(&trains[..2], 0.001, 20.0, 3, 0.01),
            Ok(vec![])
        );
        assert_eq!(
            synfire_chain_detection(&[&[1], &[1], &[1]], 0.001, 20.0, 3, 0.01),
            Ok(vec![])
        );
    }

    #[test]
    fn independent_trains_have_no_chain() {
        // A chain of three needs two links, and one link has a chance of 1 % at most.
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        for _ in 0..40 {
            let trains = poisson_group(&mut rng, 5, 2000, 0.02);
            let chains = synfire_chain_detection(&slices(&trains), 0.001, 20.0, 3, 0.01);
            assert_eq!(chains, Ok(vec![]));
        }
    }

    #[test]
    fn a_walk_takes_the_soonest_new_neuron() {
        let delays = [
            vec![0, 4, 2, 2],
            vec![1, 0, 0, 0],
            vec![1, 3, 0, 0],
            vec![0, 0, 0, 0],
        ];
        assert_eq!(follow(&delays, 0), [0, 2, 1]);
        assert_eq!(follow(&delays, 1), [1, 0, 2]);
        assert_eq!(follow(&delays, 3), [3]);
    }
}
