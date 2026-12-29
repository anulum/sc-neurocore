// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Distances that follow two spike trains through time (Rust)

//! ISI-distance, SPIKE-distance, SPIKE-synchronisation and the similarity by the nearest spikes.
//!
//! What counts at the ends of a recording follows PySpike, the reference code of the authors: a
//! train without a spike has one at both ends, and an interval that reaches over an end counts as
//! long as the part that was seen, or as its neighbour if that is longer.

/// The sorted spike times inside the recording; `None` when a time is not finite or the recording
/// does not end after its start. A recording may be without a start or an end.
fn in_window(times: &[f64], t_start: f64, t_end: f64) -> Option<Vec<f64>> {
    let ordered = t_end > t_start;
    if !ordered || !times.iter().all(|t| t.is_finite()) {
        return None;
    }
    let mut kept: Vec<f64> = times
        .iter()
        .copied()
        .filter(|t| (t_start..=t_end).contains(t))
        .collect();
    kept.sort_unstable_by(f64::total_cmp);
    Some(kept)
}

/// As [`in_window`], with a spike at both ends of the recording for a silent train.
///
/// `None` also for a recording without a start or an end, which has no mean over its time.
fn never_silent(times: &[f64], t_start: f64, t_end: f64) -> Option<Vec<f64>> {
    if !(t_start.is_finite() && t_end.is_finite()) {
        return None;
    }
    in_window(times, t_start, t_end).map(|spikes| {
        if spikes.is_empty() {
            vec![t_start, t_end]
        } else {
            spikes
        }
    })
}

/// The interval before each spike and the one after the last.
fn intervals(spikes: &[f64], t_start: f64, t_end: f64) -> Vec<f64> {
    let last = spikes.len() - 1;
    let mut all = vec![spikes[0] - t_start];
    all.extend(spikes.windows(2).map(|pair| pair[1] - pair[0]));
    all.push(t_end - spikes[last]);
    if last > 0 {
        all[0] = all[0].max(all[1]);
        all[last + 1] = all[last + 1].max(all[last]);
    }
    all
}

/// How far a spike is from the nearest one of a sorted train that is not empty.
fn gap(spike: f64, other: &[f64]) -> f64 {
    let after = other.partition_point(|&t| t < spike).min(other.len() - 1);
    let before = after.saturating_sub(1);
    (spike - other[before])
        .abs()
        .min((other[after] - spike).abs())
}

/// Average over the recording of a value for every piece between two neighbouring spikes.
///
/// `value` gets the number of spikes that each train has had, and the start and end of the piece.
fn mean_over_pieces(
    a: &[f64],
    b: &[f64],
    t_start: f64,
    t_end: f64,
    value: impl Fn(usize, usize, f64, f64) -> f64,
) -> f64 {
    let mut cuts = [&[t_start, t_end], a, b].concat();
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup();
    let area: f64 = cuts
        .windows(2)
        .map(|cut| {
            let seen = |train: &[f64]| train.partition_point(|&t| t <= cut[0]);
            value(seen(a), seen(b), cut[0], cut[1]) * (cut[1] - cut[0])
        })
        .sum();
    area / (t_end - t_start)
}

/// How far the spikes of one train around any time are from the other train.
struct Follower {
    interval: Vec<f64>,
    gap: Vec<f64>,
    previous: Vec<f64>,
}

impl Follower {
    fn new(own: &[f64], other: &[f64], t_start: f64, t_end: f64) -> Self {
        // The other train gets a spike at each end of the recording or one interval further out.
        let n = other.len();
        let (mut first, mut last) = (t_start, t_end);
        if n > 1 {
            first = first.min(2.0 * other[0] - other[1]);
            last = last.max(2.0 * other[n - 1] - other[n - 2]);
        }
        let near = [&[first], other, &[last]].concat();
        let own_gaps: Vec<f64> = own.iter().map(|&spike| gap(spike, &near)).collect();
        let interval = intervals(own, t_start, t_end);
        Follower {
            // Before the first and after the last spike the gap of that spike holds.
            gap: [&own_gaps[..1], &own_gaps, &own_gaps[own.len() - 1..]].concat(),
            previous: [&[own[0] - interval[0]], own].concat(),
            interval,
        }
    }

    fn at(&self, seen: usize, t: f64) -> f64 {
        let along = (t - self.previous[seen]) / self.interval[seen];
        self.gap[seen] + (self.gap[seen + 1] - self.gap[seen]) * along
    }
}

/// ISI-distance (Kreuz et al. 2007) of two binary spike trains, one value per step.
///
/// The mean over time of `|x - y| / max(x, y)` for the intervals `x` and `y` around every time.
/// NaN for fewer than two steps or a step that is not positive.
pub fn isi_distance(train_a: &[f64], train_b: &[f64], dt: f64) -> f64 {
    let n = train_a.len().min(train_b.len());
    let t_end = n.saturating_sub(1) as f64 * dt;
    let times = |train: &[f64]| -> Vec<f64> {
        let steps = train[..n].iter().enumerate();
        steps
            .filter(|(_, &value)| value > 0.0)
            .map(|(step, _)| step as f64 * dt)
            .collect()
    };
    let (Some(a), Some(b)) = (
        never_silent(&times(train_a), 0.0, t_end),
        never_silent(&times(train_b), 0.0, t_end),
    ) else {
        return f64::NAN;
    };
    let (x, y) = (intervals(&a, 0.0, t_end), intervals(&b, 0.0, t_end));
    mean_over_pieces(&a, &b, 0.0, t_end, |i, j, _, _| {
        (x[i] - y[j]).abs() / x[i].max(y[j])
    })
}

/// SPIKE-distance (Kreuz et al. 2013) of two trains of spike times.
///
/// NaN when a time is not finite or the recording does not end after its start.
pub fn spike_distance(times_a: &[f64], times_b: &[f64], t_start: f64, t_end: f64) -> f64 {
    let (Some(a), Some(b)) = (
        never_silent(times_a, t_start, t_end),
        never_silent(times_b, t_start, t_end),
    ) else {
        return f64::NAN;
    };
    let from_a = Follower::new(&a, &b, t_start, t_end);
    let from_b = Follower::new(&b, &a, t_start, t_end);
    mean_over_pieces(&a, &b, t_start, t_end, |i, j, start, end| {
        let (x, y) = (from_a.interval[i], from_b.interval[j]);
        let at = |t: f64| (from_a.at(i, t) * y + from_b.at(j, t) * x) * 2.0 / (x + y).powi(2);
        // The distance is linear inside a piece.
        (at(start) + at(end)) / 2.0
    })
}

/// SPIKE-synchronisation (Kreuz et al. 2015): the share of the spikes with a partner.
///
/// Two spikes coincide when they are closer than half of the shortest interval next to them. 1 when
/// no train has a spike; NaN when a time is not finite or the recording does not end after its start.
pub fn spike_sync(times_a: &[f64], times_b: &[f64], t_start: f64, t_end: f64) -> f64 {
    let (Some(a), Some(b)) = (
        in_window(times_a, t_start, t_end),
        in_window(times_b, t_start, t_end),
    ) else {
        return f64::NAN;
    };
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let shortest = |train: &[f64], i: usize| {
        let before = i.checked_sub(1).map(|j| train[i] - train[j]);
        let after = train.get(i + 1).map(|next| next - train[i]);
        let whole = t_end - t_start;
        before.unwrap_or(whole).min(after.unwrap_or(whole))
    };
    let hits = |own: &[f64], other: &[f64]| {
        let partners = own.iter().enumerate().filter(|&(i, &spike)| {
            let after = other.partition_point(|&t| t < spike);
            let around = [after.wrapping_sub(1), after];
            around.iter().any(|&j| {
                other.get(j).is_some_and(|partner| {
                    let window = shortest(own, i).min(shortest(other, j)) / 2.0;
                    (partner - spike).abs() < window
                })
            })
        });
        partners.count()
    };
    (hits(&a, &b) + hits(&b, &a)) as f64 / (a.len() + b.len()) as f64
}

/// Similarity by the nearest spikes (Hunter and Milton 2003).
///
/// `exp(-distance / tau)` to the nearest spike of the other train, averaged over the spikes of each
/// train and then over both trains. 0 when a train has no spike; NaN when a time is not finite.
pub fn hunter_milton_similarity(times_a: &[f64], times_b: &[f64], tau: f64) -> f64 {
    if times_a.iter().chain(times_b).any(|t| !t.is_finite()) {
        return f64::NAN;
    }
    if times_a.is_empty() || times_b.is_empty() {
        return 0.0;
    }
    let mean = |own: &[f64], other: &[f64]| {
        let mut sorted = other.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let near: f64 = own.iter().map(|&t| (-gap(t, &sorted) / tau).exp()).sum();
        near / own.len() as f64
    };
    (mean(times_a, times_b) + mean(times_b, times_a)) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    fn close(got: f64, wanted: f64) {
        assert!((got - wanted).abs() < EPS, "{got} is not {wanted}");
    }

    fn binary(spikes: &[usize], steps: usize) -> Vec<f64> {
        (0..steps)
            .map(|step| f64::from(u8::from(spikes.contains(&step))))
            .collect()
    }

    /// 0-10 ms: 10 against 30; 10-30 ms: both 30; 30-40 ms: 30 against 10.
    #[test]
    fn isi_distance_compares_the_intervals_of_the_same_time() {
        let (a, b) = (binary(&[0, 10, 40], 41), binary(&[0, 30, 40], 41));
        close(isi_distance(&a, &b, 0.001), 1.0 / 3.0);
        close(isi_distance(&a, &a, 0.001), 0.0);
    }

    /// Silent trains count as one interval over the recording; a spike in its middle halves it.
    #[test]
    fn isi_distance_of_silent_trains() {
        let (silent, middle) = (binary(&[], 41), binary(&[20], 41));
        close(isi_distance(&silent, &silent, 0.001), 0.0);
        close(isi_distance(&silent, &middle, 0.001), 0.5);
        assert!(isi_distance(&[1.0], &[1.0], 0.001).is_nan());
        assert!(isi_distance(&middle, &middle, 0.0).is_nan());
    }

    /// The value that the independent program SPIKY gives, from the tests of PySpike.
    #[test]
    fn spike_distance_has_the_value_of_spiky() {
        let (a, b) = ([0.0, 2.0, 5.0, 8.0], [9.0, 0.0, 1.0, 5.0]);
        close(spike_distance(&a, &b, 0.0, 10.0), 0.186_309_523_809_523_8);
        close(spike_distance(&b, &a, 0.0, 10.0), 0.186_309_523_809_523_8);
        close(spike_distance(&a, &a, 0.0, 10.0), 0.0);
        close(spike_distance(&[], &[], 0.0, 1.0), 0.0);
    }

    #[test]
    fn spike_sync_counts_the_spikes_with_a_partner() {
        close(spike_sync(&[0.2, 0.4], &[0.4, 0.2], 0.0, 1.0), 1.0);
        close(spike_sync(&[0.1, 0.5], &[0.11, 0.8], 0.0, 1.0), 0.5);
        close(spike_sync(&[1.0], &[4.0], 0.0, 10.0), 1.0);
        close(spike_sync(&[1.0], &[7.0], 0.0, 10.0), 0.0);
        close(spike_sync(&[], &[0.5], 0.0, 1.0), 0.0);
        close(spike_sync(&[], &[], 0.0, 1.0), 1.0);
    }

    #[test]
    fn unusable_input_has_no_distance() {
        for measure in [spike_distance, spike_sync] {
            assert!(measure(&[0.1, f64::NAN], &[0.2], 0.0, 1.0).is_nan());
            assert!(measure(&[0.1], &[0.2], 2.0, 1.0).is_nan());
            assert!(measure(&[0.1], &[0.2], 0.0, f64::NAN).is_nan());
        }
        assert!(hunter_milton_similarity(&[f64::NAN], &[0.2], 0.01).is_nan());
    }

    /// The pairs of spikes do not depend on where the recording ends, a mean over its time does.
    #[test]
    fn a_recording_without_an_end_has_pairs_and_no_mean() {
        for (start, end) in [
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (f64::NEG_INFINITY, f64::INFINITY),
        ] {
            close(spike_sync(&[0.1, 0.5], &[0.11, 0.8], start, end), 0.5);
            close(spike_sync(&[], &[], start, end), 1.0);
            close(spike_sync(&[0.1], &[0.9], start, end), 1.0);
            assert!(spike_distance(&[0.1, 0.5], &[0.11, 0.8], start, end).is_nan());
        }
    }

    /// The first train has two spikes and the second one, so both means count the same.
    #[test]
    fn hunter_milton_averages_each_train_and_then_both() {
        let near = (-0.5_f64).exp();
        let far = (-10.0_f64).exp();
        let got = hunter_milton_similarity(&[0.2, 0.095], &[0.1], 0.01);
        close(got, ((near + far) / 2.0 + near) / 2.0);
        close(hunter_milton_similarity(&[], &[0.5], 0.01), 0.0);
    }
}
