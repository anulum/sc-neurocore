// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — SPADE: Spike Pattern Detection and Evaluation

//! Spike patterns with fixed lags that repeat more often than independent neurons explain.
//!
//! - Torre, Picado-Muiño, Denker, Borgelt & Grün 2013, Front. Comput. Neurosci. 7:132: closed
//!   frequent patterns, the test of their size and count on surrogates, and the reduction to
//!   patterns that do not explain each other.
//! - Quaglio, Yegenoglu, Torre, Endres & Grün 2017, Front. Comput. Neurosci. 11:41: the search in a
//!   sliding window, which gives patterns with lags.

use std::cmp::Reverse;

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::basic::spike_steps;
use super::correlation::steps_within;
use super::network::require_level;
use super::surrogates::dithered;

/// How far a spike moves in a surrogate, in bins to each side.
const DITHER_BINS: usize = 5;

/// The corrections h and k of Torre et al. 2013 (section 3.2) for the tests of nested patterns.
const MORE_OCCURRENCES: usize = 1;
const MORE_SPIKES: usize = 2;

/// A pattern of spikes with fixed lags.
#[derive(Debug, Clone, PartialEq)]
pub struct SpadePattern {
    /// Neurons in the pattern, in ascending order.
    pub neurons: Vec<usize>,
    /// Lag of each neuron behind the first spike, in bins.
    pub lags: Vec<usize>,
    /// Number of occurrences.
    pub count: usize,
    /// Share of the surrogates, the data counted as one of them, with a pattern of at least this
    /// size and count.
    pub p_value: f64,
}

/// The limits of a search.
#[derive(Clone, Copy)]
struct Limits {
    max_lag: usize,
    min_support: usize,
    /// Most spikes in a pattern.
    largest: usize,
}

/// The lag of every neuron in ascending order of the neurons, and the number of occurrences.
type Pattern = (Vec<(usize, usize)>, usize);

/// Whether a number of spikes (rows) with a number of occurrences is significant.
type Significance = Vec<Vec<bool>>;

/// Find patterns of spikes with fixed lags that repeat more often than by chance.
///
/// 1. Each train is binned to 0 or 1 (`bin_ms`, at least one step). A pattern is a set of at most
///    `max_pattern_size` neurons, each with a lag of up to `max_lag` bins behind the first spike;
///    each neuron fires once in it. All patterns with at least `min_support` occurrences are
///    searched, except those that a larger pattern explains because it occurs just as often.
/// 2. The search runs again on `n_surrogates` copies of the data in which every spike has moved by
///    a random time of up to five bins. The p-value of `z` spikes with `c` occurrences is the share
///    of copies, the data counted as one of them, with a pattern of at least `z` spikes and `c`
///    occurrences.
/// 3. A pattern is significant with a p-value of at most `alpha` divided by the number of pattern
///    sizes. The surrogates give the largest count of each size, so the counts need no further
///    correction; Torre et al. divide by the number of pairs `(z, c)` in the data.
/// 4. Of a pattern and a part of it, one goes if the other explains it: the part must be
///    significant with the occurrences it has in excess, the whole with the spikes it has in
///    excess. If neither is, the one with more spikes in all its occurrences stays.
///
/// Returns the patterns with the most spikes in all their occurrences first. A train that is
/// shorter than the longest is silent after its end. Fewer than two trains and trains below one bin
/// give an empty vector. `min_support` or `max_pattern_size` below 2, a negative `max_lag`, an
/// `alpha` outside 0 to 1, a duration that is no usable length of time and too few surrogates for
/// any pattern to be significant are refused.
pub fn spade_detect(
    trains: &[&[i32]],
    bin_ms: f64,
    dt: f64,
    min_support: i64,
    max_pattern_size: i64,
    n_surrogates: i64,
    alpha: f64,
    seed: u64,
    max_lag: i64,
) -> Result<Vec<SpadePattern>, String> {
    if min_support < 2 || max_pattern_size < 2 || max_lag < 0 {
        return Err(format!(
            "min_support and max_pattern_size must be at least 2 and max_lag at least 0, got \
             {min_support}, {max_pattern_size} and {max_lag}"
        ));
    }
    require_level(alpha)?;
    let bin_steps = steps_within(bin_ms, dt * 1000.0)?.max(1);
    let steps = trains.iter().map(|train| train.len()).max().unwrap_or(0);
    let bins = steps / bin_steps;
    if trains.len() < 2 || bins == 0 {
        return Ok(vec![]);
    }
    let limits = Limits {
        // A longer lag than the recording has no occurrence.
        max_lag: (max_lag as usize).min(bins - 1),
        min_support: min_support as usize,
        largest: (max_pattern_size as usize).min(trains.len()),
    };
    let sizes = (limits.largest - 1) as f64;
    let allowed = alpha * (n_surrogates as f64 + 1.0) / sizes;
    if allowed < 1.0 {
        return Err(format!(
            "{n_surrogates} surrogates cannot make a pattern significant: {sizes} pattern sizes at \
             alpha = {alpha} need at least {}",
            (sizes / alpha).ceil() - 1.0
        ));
    }
    let patterns = closed_patterns(&active_bins(trains, bin_steps, bins), limits);
    if patterns.is_empty() {
        return Ok(vec![]);
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut reached = vec![vec![0_i64; bins + 1]; limits.largest + 1];
    for _ in 0..n_surrogates {
        let reach = (DITHER_BINS * bin_steps) as i64;
        let moved: Vec<Vec<i32>> = trains
            .iter()
            .map(|t| dithered(t, reach, &mut rng))
            .collect();
        let moved: Vec<&[i32]> = moved.iter().map(Vec::as_slice).collect();
        let most = largest_counts(&active_bins(&moved, bin_steps, bins), limits);
        for (row, count) in reached.iter_mut().zip(most) {
            row[..=count]
                .iter_mut()
                .for_each(|surrogates| *surrogates += 1);
        }
    }
    let is_significant = |(count, &surrogates): (usize, &i64)| {
        count >= limits.min_support && (surrogates + 1) as f64 <= allowed
    };
    let significant: Significance = reached
        .iter()
        .map(|row| row.iter().enumerate().map(is_significant).collect())
        .collect();
    let found = patterns
        .into_iter()
        .filter(|(lags, count)| significant[lags.len()][*count])
        .collect();
    let kept = without_explained(found, &significant);
    let described = kept.into_iter().map(|(lags, count)| SpadePattern {
        neurons: lags.iter().map(|&(neuron, _)| neuron).collect(),
        lags: lags.iter().map(|&(_, lag)| lag).collect(),
        count,
        p_value: (reached[lags.len()][count] + 1) as f64 / (n_surrogates + 1) as f64,
    });
    Ok(described.collect())
}

/// Which trains fire in which bins (trains by bins).
fn active_bins(trains: &[&[i32]], bin_steps: usize, bins: usize) -> Vec<Vec<bool>> {
    let mut active = vec![vec![false; bins]; trains.len()];
    for (row, train) in active.iter_mut().zip(trains) {
        for step in spike_steps(train) {
            if let Some(bin) = row.get_mut(step / bin_steps) {
                *bin = true;
            }
        }
    }
    active
}

/// Show each frequent pattern below the largest size with its count and the counts of one more
/// spike.
///
/// A spike is the number `(lag + max_lag) * neurons + neuron`, the lag counted from the first spike
/// of the pattern, so a pattern grows in the order of time. The counts say for every such number,
/// also of earlier spikes, how many occurrences of the pattern hold it.
fn visit_expansions(
    active: &[Vec<bool>],
    limits: Limits,
    mut visit: impl FnMut(&[usize], usize, &[usize]),
) {
    let (neurons, bins, max_lag) = (active.len(), active[0].len(), limits.max_lag);
    let firing: Vec<Vec<usize>> = (0..bins)
        .map(|bin| (0..neurons).filter(|&neuron| active[neuron][bin]).collect())
        .collect();
    let mut waiting: Vec<(Vec<usize>, Vec<usize>)> = active
        .iter()
        .enumerate()
        .map(|(neuron, row)| {
            let starts = (0..bins).filter(|&bin| row[bin]).collect();
            (vec![max_lag * neurons + neuron], starts)
        })
        .collect();
    while let Some((spikes, starts)) = waiting.pop() {
        let mut counts = vec![0; (2 * max_lag + 1) * neurons];
        for &start in &starts {
            for bin in start.saturating_sub(max_lag)..=(start + max_lag).min(bins - 1) {
                for neuron in &firing[bin] {
                    counts[(bin + max_lag - start) * neurons + neuron] += 1;
                }
            }
        }
        for at_one_lag in counts.chunks_mut(neurons) {
            spikes
                .iter()
                .for_each(|spike| at_one_lag[spike % neurons] = 0);
        }
        visit(&spikes, starts.len(), &counts);
        if spikes.len() < limits.largest - 1 {
            let first = spikes[spikes.len() - 1] + 1;
            for spike in (first..counts.len()).filter(|&k| counts[k] >= limits.min_support) {
                let (lag, neuron) = (spike / neurons - max_lag, spike % neurons);
                let fires = |start: &usize| active[neuron].get(start + lag) == Some(&true);
                let held = starts.iter().copied().filter(fires).collect();
                waiting.push(([&spikes[..], &[spike]].concat(), held));
            }
        }
    }
}

/// The lag of every neuron and the count of all closed frequent patterns.
fn closed_patterns(active: &[Vec<bool>], limits: Limits) -> Vec<Pattern> {
    let neurons = active.len();
    let lags = |spikes: &[usize]| {
        let lag = |&spike: &usize| (spike % neurons, spike / neurons - limits.max_lag);
        let mut lags: Vec<(usize, usize)> = spikes.iter().map(lag).collect();
        lags.sort();
        lags
    };
    let mut patterns = vec![];
    visit_expansions(active, limits, |spikes, support, counts| {
        let last = spikes[spikes.len() - 1];
        // An earlier spike explains the pattern only if both fit into one window.
        let span = last / neurons - limits.max_lag;
        let explained = counts[span * neurons..]
            .iter()
            .any(|&count| count >= support);
        if spikes.len() > 1 && !explained {
            patterns.push((lags(spikes), support));
        }
        if spikes.len() == limits.largest - 1 {
            for (spike, &count) in counts.iter().enumerate().skip(last + 1) {
                if count >= limits.min_support {
                    patterns.push((lags(&[spikes, &[spike]].concat()), count));
                }
            }
        }
    });
    patterns
}

/// The largest count of a pattern for each size up to the largest.
fn largest_counts(active: &[Vec<bool>], limits: Limits) -> Vec<usize> {
    let mut most = vec![0; limits.largest + 1];
    visit_expansions(active, limits, |spikes, _, counts| {
        let size = spikes.len() + 1;
        let later = counts[spikes[spikes.len() - 1] + 1..].iter().copied();
        most[size] = later.fold(most[size], usize::max);
    });
    most
}

/// Whether a smaller pattern lies in a larger one, moved in time or not.
fn is_part(part: &[(usize, usize)], whole: &[(usize, usize)]) -> bool {
    let lag_in_whole = |neuron| {
        whole
            .iter()
            .find(|spike| spike.0 == neuron)
            .map(|spike| spike.1)
    };
    let offset = |&(neuron, lag): &(usize, usize)| Some(lag_in_whole(neuron)? as i64 - lag as i64);
    let first = part.first().and_then(offset);
    part.len() < whole.len() && first.is_some() && part.iter().all(|spike| offset(spike) == first)
}

/// Whether a kept pattern and one with no more spikes in all occurrences both stay.
fn compare(kept: &Pattern, pattern: &Pattern, significant: &Significance) -> (bool, bool) {
    let kept_is_part = is_part(&kept.0, &pattern.0);
    if !kept_is_part && !is_part(&pattern.0, &kept.0) {
        return (true, true);
    }
    let (part, whole) = if kept_is_part {
        (kept, pattern)
    } else {
        (pattern, kept)
    };
    let part_stands = significant[part.0.len()][part.1 - whole.1 + MORE_OCCURRENCES];
    let whole_stands = significant[whole.0.len() - part.0.len() + MORE_SPIKES][whole.1];
    let (kept_stands, stands) = if kept_is_part {
        (part_stands, whole_stands)
    } else {
        (whole_stands, part_stands)
    };
    (kept_stands || !stands, stands)
}

/// Keep patterns that stand beside each other (Torre et al. 2013, section 3.2.4).
///
/// They are taken in the order of the spikes in all their occurrences. A pattern that has gone
/// explains no other one, so at least one stays.
fn without_explained(mut patterns: Vec<Pattern>, significant: &Significance) -> Vec<Pattern> {
    patterns.sort_by_key(|(lags, count)| Reverse((lags.len() * count, lags.len())));
    let mut kept: Vec<Pattern> = vec![];
    for pattern in patterns {
        let verdict = |other: &Pattern| compare(other, &pattern, significant);
        if kept.iter().all(|other| verdict(other).1) {
            kept.retain(|other| verdict(other).0);
            kept.push(pattern);
        }
    }
    kept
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

    /// Poisson trains of 3000 steps with a pattern; a neuron without a lag takes no part.
    ///
    /// The occurrences start in the middle of a bin of 5 steps; the lags count in bins.
    fn planted(lags: &[Option<usize>], occurrences: usize) -> Vec<Vec<i32>> {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut train = |lag: &Option<usize>| {
            let mut train: Vec<i32> = (0..3000).map(|_| rng.random_bool(0.005).into()).collect();
            for start in (0..occurrences).map(|k| 102 + k * 180) {
                lag.iter().for_each(|lag| train[start + 5 * lag] = 1);
            }
            train
        };
        lags.iter().map(&mut train).collect()
    }

    fn found(trains: &[Vec<i32>], max_pattern_size: i64, max_lag: i64) -> Vec<SpadePattern> {
        let trains = slices(trains);
        spade_detect(
            &trains,
            5.0,
            0.001,
            3,
            max_pattern_size,
            100,
            0.05,
            42,
            max_lag,
        )
        .unwrap()
    }

    #[test]
    fn a_pattern_needs_no_synchronous_spikes() {
        for lags in [
            [Some(0), Some(3), Some(6), None],
            [Some(6), None, Some(3), Some(0)],
            [None, Some(2), Some(0), Some(2)],
        ] {
            let patterns = found(&planted(&lags, 15), 5, 6);
            let neurons: Vec<usize> = (0..4).filter(|&i| lags[i].is_some()).collect();
            let wanted: Vec<usize> = lags.iter().flatten().copied().collect();
            assert_eq!(patterns.len(), 1, "{patterns:?}");
            assert_eq!(
                (&patterns[0].neurons, &patterns[0].lags),
                (&neurons, &wanted)
            );
            assert!(patterns[0].count >= 15);
        }
    }

    #[test]
    fn the_window_limits_the_lag() {
        let trains = planted(&[Some(0), Some(6)], 15);
        assert!(found(&trains, 5, 5).is_empty());
        assert_eq!(found(&trains, 5, 6)[0].lags, [0, 6]);
        // Lags beyond the recording change nothing.
        assert_eq!(found(&trains, 5, i64::MAX)[0].lags, [0, 6]);
    }

    #[test]
    fn a_group_above_the_largest_size_shows_its_parts() {
        let patterns = found(&planted(&[Some(0), Some(0), Some(0), None], 15), 2, 1);
        let mut neurons: Vec<Vec<usize>> = patterns.into_iter().map(|p| p.neurons).collect();
        neurons.sort();
        assert_eq!(neurons, [[0, 1], [0, 2], [1, 2]]);
    }

    #[test]
    fn the_chance_counts_every_lag() {
        // Two pairs of spikes lie 3 bins apart, each at the start of a bin, so a spike moves by -5
        // to 5 bins with the probabilities 5, ..., 5 and 1 of 51. Lags up to 10 are searched: a
        // pair of moves that brings the spikes -10 to 10 bins apart, the same for both, counts.
        let trains = [train_of(&[50, 125], 200), train_of(&[65, 140], 200)];
        let moves = |bins: i32| if bins == 5 { 1.0 } else { 5.0 } / 51.0;
        let chance: f64 = (-10..=7)
            .map(|apart| {
                let ways = (-5..=5).filter(|first| (-5..=5).contains(&(first + apart)));
                let p: f64 = ways.map(|first| moves(first) * moves(first + apart)).sum();
                p * p
            })
            .sum();
        let patterns = spade_detect(&slices(&trains), 5.0, 0.001, 2, 5, 1000, 0.5, 1, 10).unwrap();
        assert_eq!(patterns.len(), 1);
        assert_eq!((&patterns[0].lags[..], patterns[0].count), (&[0, 3][..], 2));
        // Four standard deviations of a share of 1000.
        let error = 4.0 * (chance * (1.0 - chance) / 1000.0).sqrt() + 1.0 / 1001.0;
        assert!((patterns[0].p_value - chance).abs() <= error, "{chance}");
    }

    #[test]
    fn independent_trains_rarely_give_a_pattern() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut groups = 0;
        for seed in 0..30 {
            let mut train = || (0..1500).map(|_| rng.random_bool(0.02).into()).collect();
            let trains: Vec<Vec<i32>> = (0..3).map(|_| train()).collect();
            let trains = slices(&trains);
            let patterns = spade_detect(&trains, 5.0, 0.001, 3, 5, 40, 0.05, seed, 4).unwrap();
            groups += usize::from(!patterns.is_empty());
        }
        // More than 5 of 30 have a probability below 0.4 % at a level of 5 %.
        assert!(groups <= 5, "{groups}");
    }

    #[test]
    fn the_search_finds_what_the_definition_says() {
        // Every pattern of up to 3 of 4 neurons with lags of up to 2 bins is counted by hand.
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for min_support in 2..5 {
            let mut row = || (0..40).map(|_| rng.random_bool(0.3)).collect();
            let active: Vec<Vec<bool>> = (0..4).map(|_| row()).collect();
            let mut all: Vec<Pattern> = vec![];
            for code in 0..256 {
                let digits = (0..4).map(|neuron| (neuron, code / 4_usize.pow(neuron as u32) % 4));
                let lags: Vec<(usize, usize)> = digits.filter(|&(_, lag)| lag < 3).collect();
                let fires = |b: usize| {
                    lags.iter()
                        .all(|&(i, lag)| active[i].get(b + lag) == Some(&true))
                };
                let count = (0..40).filter(|&start| fires(start)).count();
                let starts_at_zero = lags.iter().any(|&(_, lag)| lag == 0);
                if (2..=3).contains(&lags.len()) && starts_at_zero && count >= min_support {
                    all.push((lags, count));
                }
            }
            let explained = |p: &Pattern| all.iter().any(|q| is_part(&p.0, &q.0) && q.1 >= p.1);
            let mut closed: Vec<Pattern> = all.iter().filter(|p| !explained(p)).cloned().collect();
            closed.sort();
            let limits = Limits {
                max_lag: 2,
                min_support,
                largest: 3,
            };
            let mut patterns = closed_patterns(&active, limits);
            patterns.sort();
            assert!(closed.iter().any(|(lags, _)| lags.len() == 2));
            assert_eq!(patterns, closed);
            let most = |size| all.iter().filter(|p| p.0.len() == size).map(|p| p.1).max();
            // A count below the smallest support is not searched to its end.
            let counts = largest_counts(&active, limits);
            let frequent = |size: usize| Some(counts[size]).filter(|&count| count >= min_support);
            assert_eq!((frequent(2), frequent(3)), (most(2), most(3)));
        }
    }

    #[test]
    fn a_part_can_lie_later_in_the_whole() {
        let whole = [(0, 0), (1, 2), (3, 5)];
        assert!(is_part(&[(1, 0), (3, 3)], &whole));
        assert!(!is_part(&[(1, 0), (3, 4)], &whole));
        assert!(!is_part(&[(1, 0), (2, 3)], &whole));
        assert!(!is_part(&whole, &whole));
    }

    #[test]
    fn of_two_nested_patterns_one_explains_the_other() {
        // The part has 7 occurrences and the whole 5, so the part is judged with 7 - 5 + 1 = 3
        // occurrences of 3 spikes and the whole with 4 - 3 + 2 = 3 spikes and 5 occurrences.
        let part: Pattern = (vec![(0, 0), (1, 0), (2, 0)], 7);
        let whole: Pattern = (vec![(0, 0), (1, 0), (2, 0), (3, 0)], 5);
        let other: Pattern = (vec![(4, 0), (5, 1)], 3);
        let table = |part_stands: bool, whole_stands: bool| {
            let mut table = vec![vec![false; 9]; 5];
            table[3][3] = part_stands;
            table[3][5] = whole_stands;
            table
        };
        let all = || vec![other.clone(), whole.clone(), part.clone()];
        for (part_stands, whole_stands, wanted) in [
            (true, true, vec![&part, &whole, &other]),
            (true, false, vec![&part, &other]),
            (false, true, vec![&whole, &other]),
            // Neither stands: the part covers 21 spikes and the whole 20.
            (false, false, vec![&part, &other]),
        ] {
            let kept = without_explained(all(), &table(part_stands, whole_stands));
            assert_eq!(kept.iter().collect::<Vec<_>>(), wanted);
        }
        // With 6 occurrences the whole covers 24 spikes as well as a part with 8, and stays.
        let (part, whole): (Pattern, Pattern) = ((part.0, 8), (whole.0, 6));
        let kept = without_explained(vec![part, whole.clone()], &table(false, false));
        assert_eq!(kept, [whole]);
    }

    #[test]
    fn a_shorter_train_is_silent_after_its_end() {
        let trains = planted(&[Some(0), Some(2), None], 15);
        let mut cut = trains.clone();
        cut[2].truncate(*spike_steps(&trains[2]).last().unwrap() + 1);
        assert_eq!(found(&trains, 5, 2)[0].count, found(&cut, 5, 2)[0].count);
    }

    #[test]
    fn too_little_to_look_at() {
        assert!(found(&[], 5, 10).is_empty());
        assert!(found(&[vec![1; 100]], 5, 10).is_empty());
        assert!(found(&[vec![1; 3], vec![1; 3]], 5, 10).is_empty());
        assert!(found(&[vec![1; 100], vec![0; 100]], 5, 10).is_empty());
    }

    #[test]
    fn a_search_without_a_possible_result_is_refused() {
        let trains = planted(&[Some(0); 3], 15);
        let trains = slices(&trains);
        let refusal = |support, size, surrogates, alpha, lag| {
            spade_detect(
                &trains, 5.0, 0.001, support, size, surrogates, alpha, 42, lag,
            )
            .unwrap_err()
        };
        for (support, size, lag) in [(1, 5, 10), (3, 1, 10), (3, 5, -1)] {
            let message = refusal(support, size, 100, 0.05, lag);
            assert!(message.starts_with("min_support and max_pattern_size must be at least 2"));
            assert!(message.ends_with(&format!("got {support}, {size} and {lag}")));
        }
        for alpha in [0.0, 1.0, f64::NAN] {
            assert!(refusal(3, 5, 100, alpha, 10).starts_with("alpha must lie between 0 and 1"));
        }
        // Two pattern sizes at 5 % need a share of 1 in 40, so 39 surrogates beside the data.
        let message = refusal(3, 5, 38, 0.05, 10);
        assert!(message.starts_with("38 surrogates cannot make a pattern significant: 2 pattern"));
        assert!(message.ends_with("alpha = 0.05 need at least 39"));
        assert!(spade_detect(&trains, 5.0, 0.0, 3, 5, 100, 0.05, 42, 10).is_err());
    }
}
