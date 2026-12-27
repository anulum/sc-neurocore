// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike waveform shape analysis

/// Refuse a waveform without a sample.
fn samples(waveform: &[f64]) -> Result<&[f64], String> {
    if waveform.is_empty() {
        return Err("waveform must have at least one sample".to_string());
    }
    Ok(waveform)
}

/// The place of the first value that comes `before` all others: the lowest one with `f64::lt`, the
/// highest one with `f64::gt`. The first NaN counts as the lowest and the highest value.
fn first(values: &[f64], before: fn(&f64, &f64) -> bool) -> usize {
    let mut found = 0;
    for (i, value) in values.iter().enumerate() {
        if values[found].is_nan() {
            break;
        }
        if value.is_nan() || before(value, &values[found]) {
            found = i;
        }
    }
    found
}

/// The change per second between neighbouring samples.
fn slopes(voltage: &[f64], dt: f64) -> Vec<f64> {
    voltage
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) / dt)
        .collect()
}

/// Time (s) from the lowest sample to the highest one after it (Bartho et al. 2004,
/// doi:10.1152/jn.01170.2003).
///
/// The first of equal samples counts. NaN when the waveform ends with the trough or holds a sample
/// that is not a number; an empty waveform is refused.
pub fn waveform_width(waveform: &[f64], dt: f64) -> Result<f64, String> {
    let trough = first(samples(waveform)?, f64::lt);
    if trough + 1 >= waveform.len() || waveform[trough].is_nan() {
        return Ok(f64::NAN);
    }
    Ok(first(&waveform[trough..], f64::gt) as f64 * dt)
}

/// Difference of the highest and the lowest sample. An empty waveform is refused.
pub fn waveform_amplitude(waveform: &[f64]) -> Result<f64, String> {
    let voltage = samples(waveform)?;
    Ok(voltage[first(voltage, f64::gt)] - voltage[first(voltage, f64::lt)])
}

/// Steepest rise per second between two samples from the trough on.
///
/// NaN when fewer than two samples follow the trough; an empty waveform is refused.
pub fn waveform_repolarization_slope(waveform: &[f64], dt: f64) -> Result<f64, String> {
    let trough = first(samples(waveform)?, f64::lt);
    if trough + 2 >= waveform.len() {
        return Ok(f64::NAN);
    }
    let rises = slopes(&waveform[trough..], dt);
    Ok(rises[first(&rises, f64::gt)])
}

/// Steepest fall per second between two samples from the highest one after the trough on.
///
/// Below 0 where the waveform falls after its peak. NaN when fewer than two samples follow the peak;
/// an empty waveform is refused.
pub fn waveform_recovery_slope(waveform: &[f64], dt: f64) -> Result<f64, String> {
    let trough = first(samples(waveform)?, f64::lt);
    let peak = trough + first(&waveform[trough..], f64::gt);
    if peak + 2 >= waveform.len() {
        return Ok(f64::NAN);
    }
    let falls = slopes(&waveform[peak..], dt);
    Ok(falls[first(&falls, f64::lt)])
}

/// How long (s) the trough of a spike is deeper than half of its depth.
///
/// The width at half amplitude, one of the two durations by which extracellular spikes are told
/// apart (Bartho et al. 2004, doi:10.1152/jn.01170.2003). The baseline is zero. Between two samples
/// the waveform is taken as a straight line, so the width is not bound to whole samples.
///
/// NaN when the waveform does not go below zero or does not cross half of the depth on both sides of
/// the trough; an empty waveform is refused.
pub fn waveform_halfwidth(waveform: &[f64], dt: f64) -> Result<f64, String> {
    let voltage = samples(waveform)?;
    let trough = first(voltage, f64::lt);
    let half = voltage[trough] / 2.0;
    let above = |value: &f64| *value >= half;
    let before = voltage[..trough].iter().rposition(above);
    let after = voltage[trough..].iter().position(above);
    let (true, Some(left), Some(steps)) = (voltage[trough] < 0.0, before, after) else {
        return Ok(f64::NAN);
    };
    let right = trough + steps;
    let start = left as f64 + (voltage[left] - half) / (voltage[left] - voltage[left + 1]);
    let end = right as f64 - (voltage[right] - half) / (voltage[right] - voltage[right - 1]);
    Ok((end - start) * dt)
}

/// Size of the highest sample after the trough divided by the size of the trough.
///
/// NaN when the waveform ends with the trough or the trough is zero (below 1e-30); an empty waveform
/// is refused.
pub fn waveform_pt_ratio(waveform: &[f64]) -> Result<f64, String> {
    let trough = first(samples(waveform)?, f64::lt);
    let depth = waveform[trough].abs();
    if trough + 1 >= waveform.len() || depth < 1e-30 {
        return Ok(f64::NAN);
    }
    let later = &waveform[trough..];
    Ok(later[first(later, f64::gt)].abs() / depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spike with its trough of -1 at sample 5 and its peak of 0.5 at sample 9.
    const SPIKE: [f64; 14] = [
        0.0, 0.1, 0.0, -0.3, -0.8, -1.0, -0.7, -0.2, 0.3, 0.5, 0.4, 0.2, 0.1, 0.0,
    ];

    fn assert_close(got: Result<f64, String>, wanted: f64) {
        let got = got.unwrap();
        assert!((got - wanted).abs() < 1e-12, "{got} is not {wanted}");
    }

    fn assert_nan(got: Result<f64, String>) {
        assert!(got.unwrap().is_nan());
    }

    #[test]
    fn a_spike_has_the_values_by_hand() {
        // Four steps from the trough to the peak; the steepest rise is that from -0.2 to 0.3 and the
        // steepest fall that from 0.4 to 0.2.
        assert_close(waveform_width(&SPIKE, 0.5), 2.0);
        assert_close(waveform_amplitude(&SPIKE), 1.5);
        assert_close(waveform_repolarization_slope(&SPIKE, 0.5), 1.0);
        assert_close(waveform_recovery_slope(&SPIKE, 0.5), -0.4);
        assert_close(waveform_pt_ratio(&SPIKE), 0.5);
    }

    #[test]
    fn the_first_of_two_equal_peaks_counts() {
        // The flat peak begins two steps after the trough and falls only later, with 1 per step.
        let flat = [0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        assert_close(waveform_width(&flat, 1.0), 2.0);
        assert_close(waveform_recovery_slope(&flat, 1.0), -1.0);
        assert_close(waveform_recovery_slope(&flat[..6], 1.0), 0.0);
        assert_close(waveform_width(&[-1.0, 1.0, -1.0, 2.0], 1.0), 3.0);
        assert_close(waveform_width(&[0.5; 10], 1.0), 0.0);
    }

    #[test]
    fn the_half_width_is_measured_between_the_crossings() {
        // Half of the depth is crossed 0.4 steps after sample 3 and 0.4 steps after sample 6.
        assert_close(waveform_halfwidth(&SPIKE, 0.5), 1.5);
        // The sides of a triangle with a base of eight steps are four steps apart at half height.
        let triangle = [0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -3.0, -2.0, -1.0, 0.0];
        assert_close(waveform_halfwidth(&triangle, 0.5), 2.0);
        // A second dip after the spike does not count.
        assert_close(waveform_halfwidth(&[0.0, -4.0, 0.0, -3.0, 0.0], 1.0), 1.0);
    }

    #[test]
    fn a_trough_without_both_sides_has_no_half_width() {
        for waveform in [
            &[-1.0, -0.8, 0.0][..],
            &[0.0, -0.8, -1.0],
            &[0.0, -1.0, -0.8],
            &[1.0, 0.5, 1.0],
            &[0.0, 0.0, 0.0],
            &[-1.0],
        ] {
            assert_nan(waveform_halfwidth(waveform, 1.0));
        }
    }

    #[test]
    fn a_waveform_that_ends_too_early_has_no_value() {
        let ends = [0.0, -1.0];
        assert_nan(waveform_width(&ends, 1.0));
        assert_nan(waveform_pt_ratio(&ends));
        assert_nan(waveform_repolarization_slope(&[0.0, -1.0, 0.5], 1.0));
        assert_nan(waveform_recovery_slope(&[0.0, -1.0, 0.5, 0.0], 1.0));
        assert_nan(waveform_pt_ratio(&[0.0, 1.0, 2.0]));
        for shape in [
            waveform_width,
            waveform_repolarization_slope,
            waveform_recovery_slope,
        ] {
            assert_nan(shape(&[5.0], 1.0));
        }
        assert_eq!(waveform_amplitude(&[5.0]), Ok(0.0));
    }

    #[test]
    fn a_sample_that_is_no_number_is_carried_on() {
        let broken = [0.0, -1.0, f64::NAN, 0.5, 0.2, 0.0];
        assert_nan(waveform_width(&broken, 1.0));
        assert_nan(waveform_amplitude(&broken));
        assert_nan(waveform_repolarization_slope(&broken, 1.0));
        assert_nan(waveform_recovery_slope(&broken, 1.0));
        assert_nan(waveform_halfwidth(&broken, 1.0));
        assert_nan(waveform_pt_ratio(&broken));
    }

    #[test]
    fn an_empty_waveform_is_refused() {
        let message = Err("waveform must have at least one sample".to_string());
        for shape in [
            waveform_width,
            waveform_repolarization_slope,
            waveform_recovery_slope,
            waveform_halfwidth,
        ] {
            assert_eq!(shape(&[], 1.0), message);
        }
        assert_eq!(waveform_amplitude(&[]), message);
        assert_eq!(waveform_pt_ratio(&[]), message);
    }
}
