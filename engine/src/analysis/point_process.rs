// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Point process models and hazard functions

use super::basic::{isi, spike_steps};
use super::correlation::steps_within;

/// One value for each bin and the centres of the bins (s).
type Curve = (Vec<f64>, Vec<f64>);

/// Conditional intensity (Hz) at each step, from the spikes in the time before it.
///
/// `lambda(t | H_t)` is the probability of a spike at `t` per time, given the spikes before `t`
/// (Tao, Weber, Arai & Eden 2018, J. Comput. Neurosci. 45:147, equation 1). The estimate is the
/// number of spikes in the last `window_ms` that end before the step, over the time that this
/// window covers. Near the start only the part inside the train counts; the first value is NaN,
/// because nothing is known before it. A window or `dt` that is no usable length of time is
/// refused.
pub fn conditional_intensity(
    binary_train: &[i32],
    dt: f64,
    window_ms: f64,
) -> Result<Vec<f64>, String> {
    let window = steps_within(window_ms, dt * 1000.0)?.max(1);
    let mut intensity = Vec::with_capacity(binary_train.len());
    let mut spikes = 0_i64;
    for (step, &value) in binary_train.iter().enumerate() {
        intensity.push(if step == 0 {
            f64::NAN
        } else {
            spikes as f64 / (step.min(window) as f64 * dt)
        });
        spikes += i64::from(value);
        if step >= window {
            spikes -= i64::from(binary_train[step - window]);
        }
    }
    Ok(intensity)
}

/// Hazard (Hz) of a spike at each time since the last one, and the centres of the bins (s).
///
/// `h(t) = f(t) / S(t)` (Gerstner, Kistler, Naud & Paninski 2014, Neuronal Dynamics, equation 7.25;
/// Tuckwell 1988): the number of intervals that end in a bin over the number that reach its start
/// and its width. `bins` is the largest number of bins between the shortest and the longest
/// interval; all have the same width, a whole number of steps. In the last bin every interval that
/// is left ends, so its value is `1 / width`. Fewer than five intervals give two empty vectors. A
/// `dt` that is not above zero and fewer than one bin are refused.
pub fn isi_hazard_function(binary_train: &[i32], dt: f64, bins: i64) -> Result<Curve, String> {
    require_step_and_bins(dt, bins)?;
    let times = spike_steps(binary_train);
    let Some((shortest, longest)) = extreme_intervals(&times) else {
        return Ok((vec![], vec![]));
    };
    let width = (longest - shortest + 1).div_ceil(bins as usize);
    let mut ending = vec![0_usize; (longest - shortest) / width + 1];
    for pair in times.windows(2) {
        ending[(pair[1] - pair[0] - shortest) / width] += 1;
    }
    let mut reaching = times.len() - 1;
    let mut hazard = Vec::with_capacity(ending.len());
    let mut centres = Vec::with_capacity(ending.len());
    for (bin, &count) in ending.iter().enumerate() {
        hazard.push(count as f64 / ((reaching * width) as f64 * dt));
        centres.push(((shortest + width * bin) as f64 + (width - 1) as f64 / 2.0) * dt);
        reaching -= count;
    }
    Ok((hazard, centres))
}

/// Share of intervals that are longer than the centre of each bin, and these centres (s).
///
/// The survivor function `S(t) = P(ISI > t)` (Tuckwell 1988) at the centres of `bins` equal bins
/// between 0 and the longest interval. Fewer than two intervals give two empty vectors. A `dt` that
/// is negative or not finite is refused.
pub fn isi_survivor_function(binary_train: &[i32], dt: f64, bins: usize) -> Result<Curve, String> {
    if !(dt.is_finite() && dt >= 0.0) {
        return Err(format!(
            "dt must be a finite non-negative real number, got {dt:?}"
        ));
    }
    let intervals = isi(binary_train, dt);
    if intervals.len() < 2 {
        return Ok((vec![], vec![]));
    }
    let longest = intervals.iter().copied().fold(0.0, f64::max);
    let width = longest / bins as f64;
    let edge = |k: usize| if k == bins { longest } else { k as f64 * width };
    let centres: Vec<f64> = (0..bins).map(|k| (edge(k) + edge(k + 1)) / 2.0).collect();
    let longer = |t: f64| intervals.iter().filter(|&&interval| interval > t).count();
    let survivor = centres
        .iter()
        .map(|&t| longer(t) as f64 / intervals.len() as f64)
        .collect();
    Ok((survivor, centres))
}

/// Density of any later spike at each time after a spike over the mean rate, and the centres of the
/// bins (s).
///
/// The later spike can be the first after it, the second or any other (Gerstner, Kistler, Naud &
/// Paninski 2014, Neuronal Dynamics, equation 7.40; Cox 1962): a Poisson train gives 1 at every
/// time. `bins` is the largest number of bins between the first step and the longest interval; all
/// have the same width, a whole number of steps, but the last one ends with the longest interval. A
/// spike counts only at the times that lie inside the recording. Fewer than five intervals give two
/// empty vectors. A `dt` that is not above zero and fewer than one bin are refused.
pub fn renewal_density(binary_train: &[i32], dt: f64, bins: i64) -> Result<Curve, String> {
    require_step_and_bins(dt, bins)?;
    let times = spike_steps(binary_train);
    let Some((_, longest)) = extreme_intervals(&times) else {
        return Ok((vec![], vec![]));
    };
    let mut later = vec![0_usize; longest + 1];
    for (i, &start) in times.iter().enumerate() {
        let lags = times[i + 1..].iter().map(|&time| time - start);
        for lag in lags.take_while(|&lag| lag <= longest) {
            later[lag] += 1;
        }
    }
    let followed = |lag: usize| times.partition_point(|&time| time < binary_train.len() - lag);
    let mean = (times[times.len() - 1] - times[0]) as f64 / (times.len() - 1) as f64;
    let mut density = vec![];
    let mut centres = vec![];
    let width = longest.div_ceil(bins as usize);
    for first in (1..=longest).step_by(width) {
        let last = (first + width - 1).min(longest);
        let pairs: usize = later[first..=last].iter().sum();
        let starts: usize = (first..=last).map(followed).sum();
        density.push(pairs as f64 * mean / starts as f64);
        centres.push((first + last) as f64 / 2.0 * dt);
    }
    Ok((density, centres))
}

fn require_step_and_bins(dt: f64, bins: i64) -> Result<(), String> {
    if dt > 0.0 && bins >= 1 {
        return Ok(());
    }
    Err(format!(
        "dt must be above 0 and bins at least 1, got {dt:?} and {bins}"
    ))
}

/// The shortest and the longest interval in steps; nothing for fewer than five intervals.
fn extreme_intervals(times: &[usize]) -> Option<(usize, usize)> {
    if times.len() < 6 {
        return None;
    }
    let intervals = times.windows(2).map(|pair| pair[1] - pair[0]);
    Some((intervals.clone().min()?, intervals.max()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A train that starts and ends with a spike and has these intervals in steps.
    fn train_of(intervals: &[usize]) -> Vec<i32> {
        let mut train = vec![1];
        for &interval in intervals {
            train.resize(train.len() + interval - 1, 0);
            train.push(1);
        }
        train
    }

    fn assert_near(values: &[f64], wanted: &[f64]) {
        assert_eq!(values.len(), wanted.len(), "{values:?} and {wanted:?}");
        for (value, want) in values.iter().zip(wanted) {
            assert!(
                (value - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{values:?} and {wanted:?}"
            );
        }
    }

    #[test]
    fn a_steady_train_has_a_steady_intensity() {
        let intensity = conditional_intensity(&[1; 200], 0.001, 50.0).unwrap();
        assert_eq!(intensity.len(), 200);
        assert!(intensity[0].is_nan());
        assert_near(&intensity[1..], &[1000.0; 199]);
        assert!(conditional_intensity(&[], 0.001, 50.0).unwrap().is_empty());
    }

    #[test]
    fn a_spike_raises_the_intensity_in_the_steps_after_it() {
        let mut train = [0; 12];
        train[5] = 1;
        let intensity = conditional_intensity(&train, 0.001, 4.0).unwrap();
        assert_near(&intensity[1..6], &[0.0; 5]);
        assert_near(&intensity[6..], &[250.0, 250.0, 250.0, 250.0, 0.0, 0.0]);
        // A window below one step counts as one step.
        let last = conditional_intensity(&train, 0.001, 0.5).unwrap();
        assert_near(&last[5..8], &[0.0, 1000.0, 0.0]);
    }

    #[test]
    fn the_hazard_of_six_intervals() {
        // Of the intervals 1 to 6 one in six ends after 1 step, one in five of the rest after 2.
        let train = train_of(&[4, 1, 6, 3, 2, 5]);
        let (hazard, centres) = isi_hazard_function(&train, 1.0, 6).unwrap();
        let shares = [1.0 / 6.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0];
        assert_near(&hazard, &shares);
        assert_near(&centres, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        for bins in [3, 4] {
            let (hazard, centres) = isi_hazard_function(&train, 1.0, bins).unwrap();
            assert_near(&hazard, &[1.0 / 6.0, 1.0 / 4.0, 1.0 / 2.0]);
            assert_near(&centres, &[1.5, 3.5, 5.5]);
        }
    }

    #[test]
    fn a_regular_train_has_all_its_hazard_at_one_time() {
        let (hazard, centres) = isi_hazard_function(&train_of(&[25; 40]), 0.001, 30).unwrap();
        assert_near(&hazard, &[1000.0]);
        assert_near(&centres, &[0.025]);
    }

    #[test]
    fn the_survivor_function_of_four_intervals() {
        let train = train_of(&[3, 1, 4, 2]);
        let (survivor, centres) = isi_survivor_function(&train, 1.0, 4).unwrap();
        assert_near(&survivor, &[1.0, 0.75, 0.5, 0.25]);
        assert_near(&centres, &[0.5, 1.5, 2.5, 3.5]);
        let (survivor, centres) = isi_survivor_function(&train, 1.0, 0).unwrap();
        assert!(survivor.is_empty() && centres.is_empty());
        let (survivor, centres) = isi_survivor_function(&train_of(&[3]), 1.0, 4).unwrap();
        assert!(survivor.is_empty() && centres.is_empty());
    }

    #[test]
    fn the_renewal_density_counts_every_later_spike() {
        // Spikes at 0, 1, 2, 4, 5 and 7 of 8 steps: 3 pairs are 1 step apart and 3 pairs 2 steps, 5
        // spikes have a step in the train 1 step later and 5 have one 2 steps later, and the mean
        // interval is 7 / 5.
        let train = train_of(&[1, 1, 2, 1, 2]);
        let (density, centres) = renewal_density(&train, 1.0, 30).unwrap();
        assert_near(&density, &[3.0 / 5.0 * 1.4, 3.0 / 5.0 * 1.4]);
        assert_near(&centres, &[1.0, 2.0]);
        let (density, centres) = renewal_density(&train, 1.0, 1).unwrap();
        assert_near(&density, &[6.0 / 10.0 * 1.4]);
        assert_near(&centres, &[1.5]);
    }

    #[test]
    fn the_renewal_density_of_a_regular_train() {
        // The next spike follows after 25 steps with the density 1 per step, 25 times the mean
        // rate.
        let (density, centres) = renewal_density(&train_of(&[25; 40]), 0.001, 30).unwrap();
        let mut wanted = [0.0; 25];
        wanted[24] = 25.0;
        assert_near(&density, &wanted);
        assert_near(&centres[..2], &[0.001, 0.002]);
        // Ten bins of 3 steps do not fit: the ninth holds only the longest interval.
        let (density, centres) = renewal_density(&train_of(&[25; 40]), 0.001, 10).unwrap();
        assert_near(&density[7..], &[0.0, 25.0]);
        assert_near(&centres[7..], &[0.023, 0.025]);
    }

    #[test]
    fn four_intervals_are_too_few() {
        for measure in [isi_hazard_function, renewal_density] {
            let (values, centres) = measure(&train_of(&[1, 2, 3, 4]), 0.001, 30).unwrap();
            assert!(values.is_empty() && centres.is_empty());
            let (values, centres) = measure(&train_of(&[1, 2, 3, 4, 5]), 0.001, 30).unwrap();
            assert_eq!((values.len(), centres.len()), (5, 5));
        }
    }

    #[test]
    fn a_useless_step_or_number_of_bins_is_refused() {
        let train = train_of(&[1, 2, 3, 4, 5]);
        for measure in [isi_hazard_function, renewal_density] {
            for (dt, bins) in [(0.0, 30), (-0.001, 30), (f64::NAN, 30), (0.001, 0)] {
                let message = measure(&train, dt, bins).unwrap_err();
                assert!(message.starts_with("dt must be above 0 and bins at least 1"));
            }
        }
        for dt in [-0.001, f64::NAN, f64::INFINITY] {
            assert!(isi_survivor_function(&train, dt, 30).is_err());
        }
        assert!(conditional_intensity(&train, 0.0, 50.0).is_err());
        assert!(conditional_intensity(&train, 0.001, -1.0).is_err());
    }
}
