// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike train distance and similarity metrics

//! Distances and similarities of spike trains, with the results of the Python module
//! `spike_stats.distance`.
//!
//! What counts at the ends of a recording follows PySpike, the reference code of the authors of the
//! ISI- and the SPIKE-distance: a train without a spike has one at both ends, and an interval that
//! reaches over an end counts as long as the part that was seen, or as its neighbour if that is
//! longer. Input without a meaning is refused with a message.

use std::cmp::Ordering;

use super::basic::spike_times;
use super::correlation::{floats, steps_within};
use super::rate::instantaneous_rate;

/// Van Rossum (2001) distance of two trains filtered with an exponential.
///
/// The root of the integral of the squared difference over all time, divided by the time constant:
/// one spike more or less gives `sqrt(1/2)`. NaN without a positive time constant.
pub fn van_rossum_distance(train_a: &[i32], train_b: &[i32], dt: f64, tau_ms: f64) -> f64 {
    let tau = tau_ms / 1000.0;
    if tau <= 0.0 {
        return f64::NAN;
    }
    let decay = (-dt / tau).exp();
    let (mut difference, mut squares) = (0.0_f64, 0.0_f64);
    for (&a, &b) in train_a.iter().zip(train_b) {
        difference = decay * difference + f64::from(a) - f64::from(b);
        squares += difference * difference;
    }
    // Between two steps the difference decays; after the last one it does so for ever.
    let integral = (1.0 - decay * decay) * squares + (decay * difference).powi(2);
    (integral / 2.0).sqrt()
}

/// Victor-Purpura 1996 — edit distance between spike time arrays.
/// cost_per_s: cost of shifting a spike by 1 second (q parameter).
pub fn victor_purpura_distance(times_a: &[f64], times_b: &[f64], cost_per_s: f64) -> f64 {
    let na = times_a.len();
    let nb = times_b.len();
    if na == 0 {
        return nb as f64;
    }
    if nb == 0 {
        return na as f64;
    }

    // DP table
    let mut d = vec![vec![0.0_f64; nb + 1]; na + 1];
    for i in 0..=na {
        d[i][0] = i as f64;
    }
    for j in 0..=nb {
        d[0][j] = j as f64;
    }
    for i in 1..=na {
        for j in 1..=nb {
            let shift_cost = cost_per_s * (times_a[i - 1] - times_b[j - 1]).abs();
            d[i][j] = (d[i - 1][j] + 1.0)
                .min(d[i][j - 1] + 1.0)
                .min(d[i - 1][j - 1] + shift_cost);
        }
    }
    d[na][nb]
}

/// The spike times if all of them are finite.
fn finite(times: &[f64]) -> Result<&[f64], String> {
    if times.iter().all(|t| t.is_finite()) {
        Ok(times)
    } else {
        Err("spike times must be finite".to_string())
    }
}

/// The sorted spike times inside the recording, which has to end after its start.
pub(super) fn in_window(times: &[f64], t_start: f64, t_end: f64) -> Result<Vec<f64>, String> {
    if t_end.partial_cmp(&t_start) != Some(Ordering::Greater) {
        return Err("t_end must be later than t_start".to_string());
    }
    let mut kept: Vec<f64> = finite(times)?
        .iter()
        .copied()
        .filter(|t| (t_start..=t_end).contains(t))
        .collect();
    kept.sort_unstable_by(f64::total_cmp);
    Ok(kept)
}

/// Refuse a recording without a start or an end; it has no mean over time and no bins.
fn require_ends(t_start: f64, t_end: f64) -> Result<(), String> {
    if t_start.is_finite() && t_end.is_finite() {
        Ok(())
    } else {
        Err("t_start and t_end must be finite".to_string())
    }
}

/// As [`in_window`], with a spike at both ends of the recording for a silent train.
fn never_silent(times: &[f64], t_start: f64, t_end: f64) -> Result<Vec<f64>, String> {
    let spikes = in_window(times, t_start, t_end)?;
    require_ends(t_start, t_end)?;
    Ok(if spikes.is_empty() {
        vec![t_start, t_end]
    } else {
        spikes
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

/// The edges of bins of equal width.
pub(super) fn bin_edges(start: f64, end: f64, n_bins: usize) -> Result<Vec<f64>, String> {
    if n_bins == 0 {
        return Err("n_bins must be at least 1".to_string());
    }
    require_ends(start, end)?;
    let width = (end - start) / n_bins as f64;
    let mut edges: Vec<f64> = (0..n_bins).map(|k| start + k as f64 * width).collect();
    edges.push(end);
    Ok(edges)
}

/// The bin that holds a value. The last one holds its right edge too.
pub(super) fn bin_of(value: f64, edges: &[f64]) -> Option<usize> {
    let last = edges.len() - 1;
    (edges[0]..=edges[last])
        .contains(&value)
        .then(|| (edges.partition_point(|&edge| edge <= value) - 1).min(last - 1))
}

/// A part of the recording between two neighbouring spikes, with the distance at both of its ends.
struct Piece {
    start: f64,
    end: f64,
    first: f64,
    last: f64,
}

/// Cut the recording at every spike.
///
/// `distance` gets the number of spikes that each train has had, and the start and end of the piece.
fn pieces(
    trains: [&[f64]; 2],
    t_start: f64,
    t_end: f64,
    distance: impl Fn([usize; 2], f64, f64) -> (f64, f64),
) -> Vec<Piece> {
    let mut cuts = [&[t_start, t_end], trains[0], trains[1]].concat();
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup();
    cuts.windows(2)
        .map(|cut| {
            let seen = trains.map(|train| train.partition_point(|&t| t <= cut[0]));
            let (first, last) = distance(seen, cut[0], cut[1]);
            Piece {
                start: cut[0],
                end: cut[1],
                first,
                last,
            }
        })
        .collect()
}

/// Average a distance that is linear in each piece over bins of equal width.
fn bin_means(
    pieces: &[Piece],
    t_start: f64,
    t_end: f64,
    n_bins: usize,
) -> Result<Vec<f64>, String> {
    let edges = bin_edges(t_start, t_end, n_bins)?;
    let mut means = vec![0.0; n_bins];
    let mut bin = 0;
    for piece in pieces {
        let slope = (piece.last - piece.first) / (piece.end - piece.start);
        let mut from = piece.start;
        while from < piece.end {
            let to = piece.end.min(edges[bin + 1]);
            let along = (from + to) / 2.0 - piece.start;
            means[bin] += (piece.first + slope * along) * (to - from);
            from = to;
            if to == edges[bin + 1] && bin + 1 < n_bins {
                bin += 1;
            }
        }
    }
    for (mean, edge) in means.iter_mut().zip(edges.windows(2)) {
        *mean /= edge[1] - edge[0];
    }
    Ok(means)
}

/// The ISI-distance of two binary trains between their spikes, and the end of the recording.
fn isi_pieces(train_a: &[i32], train_b: &[i32], dt: f64) -> Result<(Vec<Piece>, f64), String> {
    let n = train_a.len().min(train_b.len());
    let t_end = n.saturating_sub(1) as f64 * dt;
    let a = never_silent(&spike_times(&train_a[..n], dt), 0.0, t_end)?;
    let b = never_silent(&spike_times(&train_b[..n], dt), 0.0, t_end)?;
    let (x, y) = (intervals(&a, 0.0, t_end), intervals(&b, 0.0, t_end));
    let curve = pieces([&a, &b], 0.0, t_end, |[i, j], _, _| {
        let ratio = (x[i] - y[j]).abs() / x[i].max(y[j]);
        (ratio, ratio)
    });
    Ok((curve, t_end))
}

/// ISI-distance (Kreuz et al. 2007) of two binary spike trains, one value per step.
///
/// The mean over time of `|x - y| / max(x, y)` for the intervals `x` and `y` around every time.
/// Fewer than two steps, or a step without a length, are refused.
pub fn isi_distance(train_a: &[i32], train_b: &[i32], dt: f64) -> Result<f64, String> {
    isi_profile(train_a, train_b, dt, 1).map(|means| means[0])
}

/// Mean of the ISI-distance in bins of equal width; their mean is [`isi_distance`].
pub fn isi_profile(
    binary_train_a: &[i32],
    binary_train_b: &[i32],
    dt: f64,
    n_bins: usize,
) -> Result<Vec<f64>, String> {
    let (curve, t_end) = isi_pieces(binary_train_a, binary_train_b, dt)?;
    bin_means(&curve, 0.0, t_end, n_bins)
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

/// The SPIKE-distance of two sorted trains with spikes, averaged over bins of equal width.
fn spike_means(
    trains: [&[f64]; 2],
    t_start: f64,
    t_end: f64,
    threshold: f64,
    n_bins: usize,
) -> Result<Vec<f64>, String> {
    let from_a = Follower::new(trains[0], trains[1], t_start, t_end);
    let from_b = Follower::new(trains[1], trains[0], t_start, t_end);
    let curve = pieces(trains, t_start, t_end, |[i, j], start, end| {
        let (x, y) = (from_a.interval[i], from_b.interval[j]);
        let mean = (x + y) / 2.0;
        let scale = 2.0 * mean * mean.max(threshold);
        let at = |t: f64| (from_a.at(i, t) * y + from_b.at(j, t) * x) / scale;
        (at(start), at(end))
    });
    bin_means(&curve, t_start, t_end, n_bins)
}

/// SPIKE-distance (Kreuz et al. 2013) of two trains of spike times.
///
/// The mean over time of how far the spikes around that time are from the nearest spikes of the
/// other train, relative to the intervals; between 0 and 1.
pub fn spike_distance(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
) -> Result<f64, String> {
    spike_profile(times_a, times_b, 1, t_start, t_end).map(|means| means[0])
}

/// Mean of the SPIKE-distance in bins of equal width; their mean is [`spike_distance`].
pub fn spike_profile(
    times_a: &[f64],
    times_b: &[f64],
    n_bins: usize,
    t_start: f64,
    t_end: f64,
) -> Result<Vec<f64>, String> {
    let a = never_silent(times_a, t_start, t_end)?;
    let b = never_silent(times_b, t_start, t_end)?;
    spike_means([&a, &b], t_start, t_end, 0.0, n_bins)
}

/// Adaptive SPIKE-distance (Satuvuori et al. 2017).
///
/// Where the mean interval of both trains is below the threshold (s), the threshold takes its place,
/// so small shifts count less than in [`spike_distance`]. `None` takes the root mean square of all
/// intervals of both trains; a threshold that is NaN gives NaN.
pub fn adaptive_spike_distance(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
    threshold: Option<f64>,
) -> Result<f64, String> {
    let a = never_silent(times_a, t_start, t_end)?;
    let b = never_silent(times_b, t_start, t_end)?;
    let threshold = threshold.unwrap_or_else(|| {
        let pool = [intervals(&a, t_start, t_end), intervals(&b, t_start, t_end)].concat();
        (pool.iter().map(|x| x * x).sum::<f64>() / pool.len() as f64).sqrt()
    });
    if threshold.is_nan() {
        return Ok(f64::NAN);
    }
    spike_means([&a, &b], t_start, t_end, threshold, 1).map(|means| means[0])
}

/// Tell for each spike of a sorted train whether one of the other lies within half of the shortest
/// interval next to either of them. A missing neighbour is as far as the recording is long.
fn coincident(own: &[f64], other: &[f64], length: f64) -> Vec<bool> {
    let shortest = |train: &[f64], i: usize| {
        let before = i.checked_sub(1).map_or(length, |j| train[i] - train[j]);
        let after = train.get(i + 1).map_or(length, |next| next - train[i]);
        before.min(after)
    };
    own.iter()
        .enumerate()
        .map(|(i, &spike)| {
            let after = other.partition_point(|&t| t < spike);
            // Of the spikes around it only the nearest can be close enough.
            (after.saturating_sub(1)..other.len().min(after + 1))
                .any(|j| (other[j] - spike).abs() < shortest(own, i).min(shortest(other, j)) / 2.0)
        })
        .collect()
}

/// The time of every spike of both trains and whether it has a partner.
fn all_coincidences(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
) -> Result<Vec<(f64, bool)>, String> {
    let a = in_window(times_a, t_start, t_end)?;
    let b = in_window(times_b, t_start, t_end)?;
    let hits = [
        coincident(&a, &b, t_end - t_start),
        coincident(&b, &a, t_end - t_start),
    ];
    Ok([a, b].concat().into_iter().zip(hits.concat()).collect())
}

/// SPIKE-synchronisation (Kreuz et al. 2015): the share of the spikes with a partner.
///
/// Two spikes coincide when they are closer than half of the shortest interval next to them. 1 when
/// no train has a spike.
pub fn spike_sync(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
) -> Result<f64, String> {
    let spikes = all_coincidences(times_a, times_b, t_start, t_end)?;
    if spikes.is_empty() {
        return Ok(1.0);
    }
    let shared = spikes.iter().filter(|(_, hit)| *hit).count();
    Ok(shared as f64 / spikes.len() as f64)
}

/// SPIKE-synchronisation in bins of equal width.
///
/// The share of the spikes of each bin that have a partner anywhere in the other train; NaN in a
/// bin without a spike.
pub fn spike_sync_profile(
    times_a: &[f64],
    times_b: &[f64],
    n_bins: usize,
    t_start: f64,
    t_end: f64,
) -> Result<Vec<f64>, String> {
    let spikes = all_coincidences(times_a, times_b, t_start, t_end)?;
    let edges = bin_edges(t_start, t_end, n_bins)?;
    let (mut count, mut shared) = (vec![0.0_f64; n_bins], vec![0.0_f64; n_bins]);
    for (time, hit) in spikes {
        if let Some(bin) = bin_of(time, &edges) {
            count[bin] += 1.0;
            shared[bin] += f64::from(u8::from(hit));
        }
    }
    // 0 / 0 is NaN.
    Ok(shared.iter().zip(&count).map(|(s, c)| s / c).collect())
}

/// Similarity of two trains filtered with a Gaussian (Schreiber et al. 2003).
///
/// The inner product of the filtered trains divided by their norms, between 0 and 1; 0 when a train
/// has no spike. The whole steps in `sigma_ms` count, at least one.
pub fn schreiber_similarity(
    train_a: &[i32],
    train_b: &[i32],
    dt: f64,
    sigma_ms: f64,
) -> Result<f64, String> {
    let step_ms = dt * 1000.0;
    let sigma = steps_within(sigma_ms, step_ms)?.max(1) as f64 * step_ms;
    let filtered = |train: &[i32]| instantaneous_rate(&floats(train), dt, "gaussian", sigma);
    let (a, b) = (filtered(train_a)?, filtered(train_b)?);
    let n = a.len().min(b.len());
    let inner = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    let (a, b) = (&a[..n], &b[..n]);
    let norms = inner(a, a).sqrt() * inner(b, b).sqrt();
    Ok(if norms > 0.0 {
        inner(a, b) / norms
    } else {
        0.0
    })
}

/// Similarity by the nearest spikes (Hunter and Milton 2003).
///
/// `exp(-distance / tau)` to the nearest spike of the other train, averaged over the spikes of each
/// train and then over both trains. 0 when a train has no spike.
pub fn hunter_milton_similarity(times_a: &[f64], times_b: &[f64], tau: f64) -> Result<f64, String> {
    let (times_a, times_b) = (finite(times_a)?, finite(times_b)?);
    if times_a.is_empty() || times_b.is_empty() {
        return Ok(0.0);
    }
    let mean = |own: &[f64], other: &[f64]| {
        let mut sorted = other.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let near: f64 = own.iter().map(|&t| (-gap(t, &sorted) / tau).exp()).sum();
        near / own.len() as f64
    };
    Ok((mean(times_a, times_b) + mean(times_b, times_a)) / 2.0)
}

/// Earth mover's distance between spike time distributions (Rubner et al. 1998).
///
/// Spikes outside the recording are left out; the last bin holds its right edge too. 0 when both
/// trains are silent and NaN when one is: nothing can be moved to where there is no spike. A
/// recording that ends before its start or never is refused, and so are no bins.
pub fn earth_movers_distance(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
    n_bins: usize,
) -> Result<f64, String> {
    let edges = bin_edges(t_start, t_end, n_bins)?;
    if t_end < t_start {
        return Err("t_end must not be earlier than t_start".to_string());
    }
    let histogram = |times: &[f64]| {
        let mut counts = vec![0.0_f64; n_bins];
        for bin in times.iter().filter_map(|&t| bin_of(t, &edges)) {
            counts[bin] += 1.0;
        }
        let spikes: f64 = counts.iter().sum();
        (counts, spikes)
    };
    let ((in_a, spikes_a), (in_b, spikes_b)) = (histogram(times_a), histogram(times_b));
    if spikes_a + spikes_b == 0.0 {
        return Ok(0.0);
    }
    let (mut ahead, mut moved) = (0.0_f64, 0.0_f64);
    for (a, b) in in_a.iter().zip(&in_b) {
        // 0 / 0 is NaN.
        ahead += a / spikes_a - b / spikes_b;
        moved += ahead.abs();
    }
    Ok(moved * (t_end - t_start) / n_bins as f64)
}

/// All-pairs Victor-Purpura distance matrix for multiple neurons.
pub fn multi_neuron_victor_purpura(spike_times_list: &[&[f64]], cost_per_s: f64) -> Vec<Vec<f64>> {
    let n = spike_times_list.len();
    let mut mat = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = victor_purpura_distance(spike_times_list[i], spike_times_list[j], cost_per_s);
            mat[i][j] = d;
            mat[j][i] = d;
        }
    }
    mat
}

/// Generalized Victor-Purpura with arbitrary cost function.
/// cost_func(dt) returns the cost of shifting a spike by dt seconds.
pub fn generalized_victor_purpura(
    times_a: &[f64],
    times_b: &[f64],
    cost_func: fn(f64) -> f64,
) -> f64 {
    let na = times_a.len();
    let nb = times_b.len();
    if na == 0 {
        return nb as f64;
    }
    if nb == 0 {
        return na as f64;
    }
    let mut d = vec![vec![0.0_f64; nb + 1]; na + 1];
    for i in 0..=na {
        d[i][0] = i as f64;
    }
    for j in 0..=nb {
        d[0][j] = j as f64;
    }
    for i in 1..=na {
        for j in 1..=nb {
            let shift = cost_func(times_a[i - 1] - times_b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1.0)
                .min(d[i][j - 1] + 1.0)
                .min(d[i - 1][j - 1] + shift);
        }
    }
    d[na][nb]
}

/// A distance of two arrays of spike times in the recording from the third number to the fourth.
type Measure = fn(&[f64], &[f64], f64, f64) -> Result<f64, String>;

/// Distances between all pairs of trains.
///
/// `metric` is `spike_distance`, `spike_sync` (1 minus the synchronisation) or `victor_purpura`;
/// another name is refused.
pub fn spike_distance_matrix(
    spike_times_list: &[&[f64]],
    metric: &str,
    t_start: f64,
    t_end: f64,
) -> Result<Vec<Vec<f64>>, String> {
    let distance: Measure = match metric {
        "spike_distance" => spike_distance,
        "spike_sync" => |a, b, start, end| spike_sync(a, b, start, end).map(|sync| 1.0 - sync),
        "victor_purpura" => |a, b, _, _| Ok(victor_purpura_distance(a, b, 1000.0)),
        _ => {
            return Err(format!(
                "metric must be one of ['spike_distance', 'spike_sync', 'victor_purpura'], \
                 not '{metric}'"
            ))
        }
    };
    let n = spike_times_list.len();
    let mut mat = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = distance(spike_times_list[i], spike_times_list[j], t_start, t_end)?;
            mat[i][j] = d;
            mat[j][i] = d;
        }
    }
    Ok(mat)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, wanted: f64) {
        assert!((got - wanted).abs() < 1e-12, "{got} is not {wanted}");
    }

    fn binary(spikes: &[usize], steps: usize) -> Vec<i32> {
        (0..steps)
            .map(|step| i32::from(spikes.contains(&step)))
            .collect()
    }

    // ── van_rossum_distance ─────────────────────────────────────────

    /// The part after the last step counts, so it does not matter when the spike comes.
    #[test]
    fn van_rossum_distance_of_one_spike_more() {
        for step in [0, 150, 299] {
            let d = van_rossum_distance(&binary(&[step], 300), &[0; 300], 0.001, 10.0);
            close(d, 0.5_f64.sqrt());
        }
    }

    /// Two spikes 5 ms apart: the square is `1 - exp(-5/10)`.
    #[test]
    fn van_rossum_distance_of_a_shift() {
        let (a, b) = (binary(&[100], 300), binary(&[105], 300));
        let d = van_rossum_distance(&a, &b, 0.001, 10.0);
        close(d * d, 1.0 - (-0.5_f64).exp());
        close(van_rossum_distance(&a, &a, 0.001, 10.0), 0.0);
        assert!(van_rossum_distance(&a, &b, 0.001, 0.0).is_nan());
        close(van_rossum_distance(&[], &a, 0.001, 10.0), 0.0);
    }

    // ── victor_purpura_distance ─────────────────────────────────────

    #[test]
    fn test_vp_identical() {
        let times = vec![0.1, 0.3, 0.5];
        let d = victor_purpura_distance(&times, &times, 1000.0);
        assert!(d < 1e-10, "identical spike times → 0");
    }

    #[test]
    fn test_vp_empty_vs_spikes() {
        let d = victor_purpura_distance(&[], &[0.1, 0.2, 0.3], 1000.0);
        assert!((d - 3.0).abs() < 1e-10, "3 insertions → cost 3");
    }

    #[test]
    fn test_vp_close_spikes() {
        let a = vec![0.1];
        let b = vec![0.1001];
        let d = victor_purpura_distance(&a, &b, 1000.0);
        // shift cost = 1000 * 0.0001 = 0.1, cheaper than delete+insert = 2
        assert!(d < 0.2, "close spikes → small shift cost, got {d}");
    }

    #[test]
    fn test_vp_symmetry() {
        let a = vec![0.1, 0.5];
        let b = vec![0.3, 0.7];
        let d1 = victor_purpura_distance(&a, &b, 1000.0);
        let d2 = victor_purpura_distance(&b, &a, 1000.0);
        assert!((d1 - d2).abs() < 1e-10);
    }

    // ── isi_distance, isi_profile ───────────────────────────────────

    /// 0-10 ms: 10 against 30; 10-30 ms: both 30; 30-40 ms: 30 against 10.
    #[test]
    fn isi_distance_compares_the_intervals_of_the_same_time() {
        let (a, b) = (binary(&[0, 10, 40], 41), binary(&[0, 30, 40], 41));
        close(isi_distance(&a, &b, 0.001).unwrap(), 1.0 / 3.0);
        close(isi_distance(&a, &a, 0.001).unwrap(), 0.0);
        let profile = isi_profile(&a, &b, 0.001, 8).unwrap();
        let wanted = [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0].map(|v| v / 3.0);
        profile
            .iter()
            .zip(wanted)
            .for_each(|(&got, value)| close(got, value));
    }

    /// Silent trains count as one interval over the recording; a spike in its middle halves it.
    #[test]
    fn isi_distance_of_silent_trains() {
        let (silent, middle) = (binary(&[], 41), binary(&[20], 41));
        close(isi_distance(&silent, &silent, 0.001).unwrap(), 0.0);
        close(isi_distance(&silent, &middle, 0.001).unwrap(), 0.5);
        for (train, dt) in [
            (&[1][..], 0.001),
            (&middle[..], 0.0),
            (&middle[..], f64::NAN),
        ] {
            assert!(isi_distance(train, train, dt)
                .unwrap_err()
                .contains("t_end"));
        }
    }

    // ── spike_distance, spike_profile, adaptive_spike_distance ──────

    /// The value that the program SPIKY of the authors gives, from the tests of PySpike.
    #[test]
    fn spike_distance_has_the_value_of_spiky() {
        let (a, b) = ([0.0, 2.0, 5.0, 8.0], [9.0, 0.0, 1.0, 5.0]);
        let wanted = 0.186_309_523_809_523_8;
        close(spike_distance(&a, &b, 0.0, 10.0).unwrap(), wanted);
        close(spike_distance(&b, &a, 0.0, 10.0).unwrap(), wanted);
        close(spike_distance(&a, &a, 0.0, 10.0).unwrap(), 0.0);
        close(spike_distance(&[], &[], 0.0, 1.0).unwrap(), 0.0);
        let profile = spike_profile(&a, &b, 7, 0.0, 10.0).unwrap();
        close(profile.iter().sum::<f64>() / 7.0, wanted);
    }

    /// Spikes at 4 and 6 of 10 s are 2 s apart all the time, so the distance is 2 s divided by the
    /// mean interval: 5 s before the first and after the second spike and 6 s between them.
    #[test]
    fn a_spike_against_another_by_hand() {
        let (a, b) = ([4.0], [6.0]);
        let wanted = 0.8 * 2.0 / 5.0 + 0.2 * 2.0 / 6.0;
        close(spike_distance(&a, &b, 0.0, 10.0).unwrap(), wanted);
        let profile = spike_profile(&a, &b, 4, 0.0, 10.0).unwrap();
        let mixed = (1.5 * 2.0 / 5.0 + 1.0 / 3.0) / 2.5;
        [0.4, mixed, mixed, 0.4]
            .iter()
            .zip(&profile)
            .for_each(|(&value, &got)| close(got, value));

        let adaptive = |t| adaptive_spike_distance(&a, &b, 0.0, 10.0, t).unwrap();
        close(adaptive(Some(0.0)), wanted);
        close(adaptive(Some(5.5)), 0.8 * 2.0 / 5.5 + 0.2 * 2.0 / 6.0);
        close(adaptive(Some(8.0)), 2.0 / 8.0);
        // The intervals 4, 6, 6 and 4 have the root mean square sqrt(26).
        close(
            adaptive(None),
            0.8 * 2.0 / 26.0_f64.sqrt() + 0.2 * 2.0 / 6.0,
        );
    }

    // ── spike_sync, spike_sync_profile ──────────────────────────────

    #[test]
    fn spike_sync_counts_the_spikes_with_a_partner() {
        let sync = |a: &[f64], b: &[f64], end| spike_sync(a, b, 0.0, end).unwrap();
        close(sync(&[0.2, 0.4], &[0.4, 0.2], 1.0), 1.0);
        close(sync(&[0.1, 0.5], &[0.11, 0.8], 1.0), 0.5);
        close(sync(&[1.0], &[4.0], 10.0), 1.0);
        close(sync(&[1.0], &[7.0], 10.0), 0.0);
        close(sync(&[], &[0.5], 1.0), 0.0);
        close(sync(&[], &[], 1.0), 1.0);
    }

    /// Each bin holds the share of its own spikes; a bin without a spike has none.
    #[test]
    fn a_pair_of_spikes_across_the_edge_of_a_bin_still_coincides() {
        let profile = spike_sync_profile(&[0.499, 0.8, 1.0], &[0.501], 4, 0.0, 1.0).unwrap();
        assert!(profile[0].is_nan());
        assert_eq!(profile[1..], [1.0, 1.0, 0.0]);
    }

    // ── schreiber_similarity ────────────────────────────────────────

    /// Gaussians a distance d apart overlap by `exp(-d^2 / (4 sigma^2))`; far apart by nothing.
    #[test]
    fn schreiber_similarity_of_two_gaussians() {
        let a = binary(&[100], 400);
        let similarity = |b: &[i32], sigma| schreiber_similarity(&a, b, 0.001, sigma).unwrap();
        // The filter ends at three standard deviations, which costs less than a thousandth.
        assert!((similarity(&binary(&[106], 400), 5.0) - (-0.36_f64).exp()).abs() < 1e-3);
        close(similarity(&binary(&[300], 400), 5.0), 0.0);
        close(similarity(&a, 5.0), 1.0);
        close(similarity(&[0; 400], 5.0), 0.0);
        // The whole steps count.
        let near = binary(&[106], 400);
        close(similarity(&near, 5.9), similarity(&near, 5.0));
        assert!(schreiber_similarity(&a, &a, 0.0, 5.0).is_err());
        assert!(schreiber_similarity(&a, &a, 0.001, -5.0).is_err());
    }

    // ── hunter_milton_similarity ────────────────────────────────────

    /// The first train has two spikes and the second one, so both means count the same.
    #[test]
    fn hunter_milton_averages_each_train_and_then_both() {
        let (near, far) = ((-0.5_f64).exp(), (-10.0_f64).exp());
        let similarity = |a: &[f64], b: &[f64]| hunter_milton_similarity(a, b, 0.01).unwrap();
        close(
            similarity(&[0.2, 0.095], &[0.1]),
            ((near + far) / 2.0 + near) / 2.0,
        );
        close(similarity(&[], &[0.5]), 0.0);
    }

    // ── earth_movers_distance ───────────────────────────────────────

    /// Two spikes at 0.1 and one at 0.9 against one at 0.5: the mass moves by 0.4 s. A spike at the
    /// end of the recording counts, and one outside does not.
    #[test]
    fn earth_movers_distance_by_hand() {
        let moved = |a: &[f64], b: &[f64]| earth_movers_distance(a, b, 0.0, 1.0, 100).unwrap();
        close(moved(&[0.105, 0.105, 0.905], &[0.505]), 0.4);
        close(moved(&[1.0], &[0.005]), 0.99);
        close(moved(&[-0.3, 0.505, 1.2], &[0.505]), 0.0);
        close(moved(&[], &[]), 0.0);
        close(moved(&[f64::NAN, 0.105], &[0.505]), 0.4);
        // Within a recording of one moment nothing can move.
        close(
            earth_movers_distance(&[1.0], &[1.0], 1.0, 1.0, 5).unwrap(),
            0.0,
        );
        assert!(moved(&[0.1], &[]).is_nan() && moved(&[], &[0.1]).is_nan());
    }

    /// The pairs of a recording without an end are known; a mean over its time or its bins are not.
    #[test]
    fn a_recording_without_an_end_still_has_pairs() {
        let (a, b, end) = ([0.1, 0.5], [0.11, 0.8], f64::INFINITY);
        close(spike_sync(&a, &b, 0.0, end).unwrap(), 0.5);
        for refused in [
            spike_distance(&a, &b, 0.0, end),
            spike_distance(&a, &b, -end, 1.0),
            earth_movers_distance(&a, &b, 0.0, end, 10),
            spike_sync_profile(&a, &b, 10, 0.0, end).map(|means| means[0]),
        ] {
            assert_eq!(refused.unwrap_err(), "t_start and t_end must be finite");
        }
    }

    // ── input without a meaning ─────────────────────────────────────

    #[test]
    fn unusable_input_is_refused() {
        type Measure = fn(&[f64], &[f64], f64, f64) -> Result<f64, String>;
        let measures: [Measure; 5] = [
            spike_distance,
            spike_sync,
            |a, b, start, end| adaptive_spike_distance(a, b, start, end, None),
            |a, b, start, end| spike_profile(a, b, 2, start, end).map(|means| means[0]),
            |a, b, start, end| spike_sync_profile(a, b, 2, start, end).map(|means| means[0]),
        ];
        for measure in measures {
            for bad in [f64::NAN, f64::INFINITY] {
                let message = measure(&[0.1, bad], &[0.2], 0.0, 1.0).unwrap_err();
                assert_eq!(message, "spike times must be finite");
            }
            for (start, end) in [(1.0, 1.0), (2.0, 1.0), (0.0, f64::NAN), (f64::NAN, 1.0)] {
                let message = measure(&[0.1], &[0.2], start, end).unwrap_err();
                assert_eq!(message, "t_end must be later than t_start");
            }
        }
        assert!(hunter_milton_similarity(&[f64::NAN], &[0.2], 0.01).is_err());
        let threshold = Some(f64::NAN);
        let adaptive = adaptive_spike_distance(&[0.1], &[], 0.0, 1.0, threshold);
        assert!(adaptive.unwrap().is_nan());
        assert!(earth_movers_distance(&[], &[], 1.0, 0.0, 10).is_err());
        for refused in [
            spike_profile(&[], &[], 0, 0.0, 1.0),
            spike_sync_profile(&[], &[], 0, 0.0, 1.0),
            isi_profile(&[0, 1], &[1, 0], 0.001, 0),
            earth_movers_distance(&[0.1], &[0.2], 0.0, 1.0, 0).map(|moved| vec![moved]),
        ] {
            assert_eq!(refused.unwrap_err(), "n_bins must be at least 1");
        }
    }

    // ── multi_neuron_victor_purpura ─────────────────────────────────

    #[test]
    fn test_multi_vp_diagonal_zero() {
        let t1 = vec![0.1, 0.3];
        let t2 = vec![0.2, 0.4];
        let trains: Vec<&[f64]> = vec![&t1, &t2];
        let mat = multi_neuron_victor_purpura(&trains, 1000.0);
        assert_eq!(mat[0][0], 0.0);
        assert_eq!(mat[1][1], 0.0);
        assert!(mat[0][1] > 0.0);
        assert!((mat[0][1] - mat[1][0]).abs() < 1e-10);
    }

    // ── generalized_victor_purpura ──────────────────────────────────

    #[test]
    fn test_gen_vp_linear_matches_standard() {
        fn linear_cost(dt: f64) -> f64 {
            1000.0 * dt.abs()
        }
        let a = vec![0.1, 0.5];
        let b = vec![0.2, 0.6];
        let d_gen = generalized_victor_purpura(&a, &b, linear_cost);
        let d_std = victor_purpura_distance(&a, &b, 1000.0);
        assert!((d_gen - d_std).abs() < 1e-10);
    }

    #[test]
    fn test_gen_vp_quadratic_cost() {
        fn quad_cost(dt: f64) -> f64 {
            1000.0 * dt * dt
        }
        let a = vec![0.1];
        let b = vec![0.2];
        let d = generalized_victor_purpura(&a, &b, quad_cost);
        // shift cost = 1000 * 0.01 = 10 → cheaper to delete+insert (cost=2)
        assert!(
            (d - 2.0).abs() < 1e-10,
            "high shift cost → delete+insert, got {d}"
        );
    }

    // ── spike_distance_matrix ───────────────────────────────────────

    /// Every pair has the distance that was asked for; another name is refused.
    #[test]
    fn the_matrix_holds_the_distance_that_was_asked_for() {
        let (a, b, c) = ([0.4], [0.6], [0.6, 0.9]);
        let trains: [&[f64]; 3] = [&a, &b, &c];
        let matrix = |metric| spike_distance_matrix(&trains, metric, 0.0, 1.0).unwrap();
        let spike = matrix("spike_distance");
        close(spike[0][1], 0.8 * 2.0 / 5.0 + 0.2 * 2.0 / 6.0);
        for i in 0..3 {
            assert_eq!(spike[i][i], 0.0);
            (0..3).for_each(|j| assert_eq!(spike[i][j], spike[j][i]));
        }
        // The spikes at 0.6 coincide, the one at 0.9 has no partner.
        close(matrix("spike_sync")[1][2], 1.0 / 3.0);
        close(matrix("victor_purpura")[1][2], 1.0);
        assert_eq!(
            spike_distance_matrix(&[], "isi_distance", 0.0, 1.0).unwrap_err(),
            "metric must be one of ['spike_distance', 'spike_sync', 'victor_purpura'], \
             not 'isi_distance'"
        );
    }
}
