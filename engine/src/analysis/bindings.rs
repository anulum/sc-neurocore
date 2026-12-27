// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike-train analysis PyO3 bindings

//! Python bindings for spike-train and neural-signal analysis.

mod arrays;
mod causality;
mod covariance;
mod decoding;
mod neural_decoders;
mod patterns;

use arrays::{contiguous, matrix_size};

use crate::analysis;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Register the analysis functions on the Python extension module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Analysis functions (P0-A: spike_stats)
    m.add_function(wrap_pyfunction!(py_spike_times, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi, m)?)?;
    m.add_function(wrap_pyfunction!(py_firing_rate, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_count, m)?)?;
    m.add_function(wrap_pyfunction!(py_bin_spike_train, m)?)?;
    m.add_function(wrap_pyfunction!(py_instantaneous_rate, m)?)?;
    m.add_function(wrap_pyfunction!(py_psth, m)?)?;
    m.add_function(wrap_pyfunction!(py_cv_isi, m)?)?;
    m.add_function(wrap_pyfunction!(py_cv2, m)?)?;
    m.add_function(wrap_pyfunction!(py_local_variation, m)?)?;
    m.add_function(wrap_pyfunction!(py_fano_factor, m)?)?;
    m.add_function(wrap_pyfunction!(py_lempel_ziv_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(py_permutation_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_hurst_exponent, m)?)?;
    m.add_function(wrap_pyfunction!(py_approximate_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_entropy, m)?)?;
    covariance::register(m)?;
    // correlation
    m.add_function(wrap_pyfunction!(py_cross_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(py_pairwise_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(py_event_synchronization, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_train_coherence, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_time_tiling_coefficient, m)?)?;
    m.add_function(wrap_pyfunction!(py_autocorrelation_time, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(py_signal_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(py_joint_psth, m)?)?;
    m.add_function(wrap_pyfunction!(py_coincidence_index, m)?)?;
    // distance
    m.add_function(wrap_pyfunction!(py_van_rossum_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_victor_purpura_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_sync, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_sync_profile, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_profile, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi_profile, m)?)?;
    m.add_function(wrap_pyfunction!(py_adaptive_spike_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_schreiber_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(py_hunter_milton_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(py_earth_movers_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_neuron_victor_purpura, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_distance_matrix, m)?)?;
    // information
    m.add_function(wrap_pyfunction!(py_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(py_transfer_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_train_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_noise_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_stimulus_specific_information, m)?)?;
    m.add_function(wrap_pyfunction!(py_kozachenko_leonenko_mi, m)?)?;
    causality::register(m)?;
    decoding::register(m)?;
    neural_decoders::register(m)?;
    // network
    m.add_function(wrap_pyfunction!(py_functional_connectivity, m)?)?;
    m.add_function(wrap_pyfunction!(py_unitary_events, m)?)?;
    m.add_function(wrap_pyfunction!(py_cell_assembly_detection, m)?)?;
    m.add_function(wrap_pyfunction!(py_synfire_chain_detection, m)?)?;
    // surrogates
    m.add_function(wrap_pyfunction!(py_surrogate_isi_shuffle, m)?)?;
    m.add_function(wrap_pyfunction!(py_surrogate_dither, m)?)?;
    m.add_function(wrap_pyfunction!(py_homogeneous_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(py_gamma_process, m)?)?;
    m.add_function(wrap_pyfunction!(py_compound_poisson_process, m)?)?;
    m.add_function(wrap_pyfunction!(py_surrogate_joint_isi, m)?)?;
    m.add_function(wrap_pyfunction!(py_surrogate_bin_shuffling, m)?)?;
    m.add_function(wrap_pyfunction!(py_surrogate_spike_train_shifting, m)?)?;
    // temporal
    m.add_function(wrap_pyfunction!(py_burst_detection, m)?)?;
    m.add_function(wrap_pyfunction!(py_first_spike_latency, m)?)?;
    m.add_function(wrap_pyfunction!(py_response_onset, m)?)?;
    m.add_function(wrap_pyfunction!(py_change_point_detection, m)?)?;
    patterns::register(m)?;
    // patterns
    // spectral
    m.add_function(wrap_pyfunction!(py_power_spectrum, m)?)?;
    // waveform
    m.add_function(wrap_pyfunction!(py_waveform_width, m)?)?;
    m.add_function(wrap_pyfunction!(py_waveform_amplitude, m)?)?;
    m.add_function(wrap_pyfunction!(py_waveform_repolarization_slope, m)?)?;
    m.add_function(wrap_pyfunction!(py_waveform_recovery_slope, m)?)?;
    m.add_function(wrap_pyfunction!(py_waveform_halfwidth, m)?)?;
    m.add_function(wrap_pyfunction!(py_waveform_pt_ratio, m)?)?;
    // point_process
    m.add_function(wrap_pyfunction!(py_conditional_intensity, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi_hazard_function, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi_survivor_function, m)?)?;
    m.add_function(wrap_pyfunction!(py_renewal_density, m)?)?;
    // stimulus
    m.add_function(wrap_pyfunction!(py_spike_triggered_average, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_triggered_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(py_spatial_information, m)?)?;
    m.add_function(wrap_pyfunction!(py_place_field_detection, m)?)?;
    m.add_function(wrap_pyfunction!(py_tuning_curve, m)?)?;
    // lfp
    m.add_function(wrap_pyfunction!(py_phase_locking_value, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_field_coherence, m)?)?;
    m.add_function(wrap_pyfunction!(py_spike_phase_histogram, m)?)?;
    // sorting_quality
    m.add_function(wrap_pyfunction!(py_isolation_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_l_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(py_silhouette_score, m)?)?;
    m.add_function(wrap_pyfunction!(py_d_prime, m)?)?;
    m.add_function(wrap_pyfunction!(py_isi_violation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(py_presence_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(py_amplitude_cutoff, m)?)?;
    m.add_function(wrap_pyfunction!(py_snr, m)?)?;
    m.add_function(wrap_pyfunction!(py_nn_hit_rate, m)?)?;
    m.add_function(wrap_pyfunction!(py_drift_metric, m)?)?;
    // dimensionality
    m.add_function(wrap_pyfunction!(py_spike_train_pca, m)?)?;
    m.add_function(wrap_pyfunction!(py_demixed_pca, m)?)?;
    m.add_function(wrap_pyfunction!(py_factor_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(py_pca_components, m)?)?;
    m.add_function(wrap_pyfunction!(py_demixed_components, m)?)?;
    m.add_function(wrap_pyfunction!(py_factor_loadings, m)?)?;
    // gpfa
    m.add_function(wrap_pyfunction!(py_gpfa, m)?)?;
    m.add_function(wrap_pyfunction!(py_gpfa_em, m)?)?;
    m.add_function(wrap_pyfunction!(py_gpfa_transform, m)?)?;
    // spade
    m.add_function(wrap_pyfunction!(py_spade_detect, m)?)?;
    Ok(())
}

// ── Analysis PyO3 wrappers (P0-A: spike_stats) ─────────────────────

/// Return the times (s) of the spikes. A negative or endless step is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_spike_times(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    let times = analysis::basic::spike_times(train, dt);
    Ok(times.into_pyarray(py).into())
}

/// Return the intervals (s) between the spikes. A negative or endless step is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_isi(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::basic::isi(train, dt).into_pyarray(py).into())
}

/// Return the mean firing rate (Hz). A negative or endless step is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_firing_rate(binary_train: PyReadonlyArray1<'_, i32>, dt: f64) -> PyResult<f64> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::basic::firing_rate(train, dt))
}

/// Return the number of spikes.
#[pyfunction]
fn py_spike_count(binary_train: PyReadonlyArray1<'_, i32>) -> PyResult<i64> {
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::basic::spike_count(train))
}

/// Return the number of spikes in each bin of `bin_size` steps. A bin without steps is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, bin_size=10))]
fn py_bin_spike_train(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    bin_size: i64,
) -> PyResult<Py<PyArray1<i64>>> {
    let steps = usize::try_from(bin_size).unwrap_or(0);
    if steps == 0 {
        let message = format!("bin_size must be a positive integer, got {bin_size}");
        return Err(PyValueError::new_err(message));
    }
    let train = contiguous(&binary_train, "binary_train")?;
    let counts = analysis::basic::bin_spike_train(train, steps);
    Ok(counts.into_pyarray(py).into())
}

/// Return the firing rate (Hz) at every step of a train smoothed with a kernel.
/// An unknown kernel and times without a usable step are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, kernel="gaussian", sigma_ms=10.0))]
fn py_instantaneous_rate(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, f64>,
    dt: f64,
    kernel: &str,
    sigma_ms: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let train = binary_train.as_array().to_vec();
    let rate = analysis::rate::instantaneous_rate(&train, dt, kernel, sigma_ms)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(rate.into_pyarray(py).into())
}

/// Two arrays returned together, such as values and the times they belong to.
type ArrayPair = (Py<PyArray1<f64>>, Py<PyArray1<f64>>);

/// Return the mean rate (Hz) of the trials in time bins and the centres of the bins (ms).
/// Times without a usable step are refused.
#[pyfunction]
#[pyo3(signature = (trials, bin_ms=10.0, dt=0.001))]
fn py_psth(
    py: Python<'_>,
    trials: Vec<PyReadonlyArray1<'_, f64>>,
    bin_ms: f64,
    dt: f64,
) -> PyResult<ArrayPair> {
    let vecs: Vec<Vec<f64>> = trials.iter().map(|t| t.as_array().to_vec()).collect();
    let (rates, centers) =
        analysis::rate::psth(&vecs, bin_ms, dt).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        rates.into_pyarray(py).into(),
        centers.into_pyarray(py).into(),
    ))
}

/// Refuse input with a message unless it is valid.
fn require(valid: bool, message: String) -> PyResult<()> {
    if valid {
        Ok(())
    } else {
        Err(PyValueError::new_err(message))
    }
}

/// Refuse a step length that is not a finite number of 0 seconds or more, as Python does.
fn require_dt(dt: f64) -> PyResult<()> {
    require(
        dt.is_finite() && dt >= 0.0,
        format!("dt must be a finite non-negative real number, got {dt:?}"),
    )
}

/// Return the coefficient of variation of the inter-spike intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_cv_isi(binary_train: PyReadonlyArray1<'_, i32>, dt: f64) -> PyResult<f64> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::cv_isi(train, dt))
}

/// Return the local coefficient of variation CV2 of neighbouring intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_cv2(binary_train: PyReadonlyArray1<'_, i32>, dt: f64) -> PyResult<f64> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::cv2(train, dt))
}

/// Return the local variation LV of neighbouring intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_local_variation(binary_train: PyReadonlyArray1<'_, i32>, dt: f64) -> PyResult<f64> {
    require_dt(dt)?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::local_variation(train, dt))
}

/// Return the Fano factor of the spike counts in windows of the whole steps that fit into
/// `window_ms`. A window and a step that are not above zero are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, window_ms=50.0, dt=0.001))]
fn py_fano_factor(
    binary_train: PyReadonlyArray1<'_, i32>,
    window_ms: f64,
    dt: f64,
) -> PyResult<f64> {
    for (value, name) in [(window_ms, "window_ms"), (dt, "dt")] {
        require(
            value.is_finite() && value > 0.0,
            format!("{name} must be a finite positive real number, got {value:?}"),
        )?;
    }
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::fano_factor(train, window_ms, dt))
}

/// Return the Lempel-Ziv (1976) complexity relative to `N / log2(N)`.
#[pyfunction]
fn py_lempel_ziv_complexity(binary_train: PyReadonlyArray1<'_, i32>) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::lempel_ziv_complexity(train))
}

/// Return the permutation entropy, from 0 to 1. An `order` and a `delay` below 1 are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, order=3, delay=1))]
fn py_permutation_entropy(
    binary_train: PyReadonlyArray1<'_, i32>,
    order: i64,
    delay: i64,
) -> PyResult<f64> {
    require(
        order >= 1 && delay >= 1,
        format!("order and delay must be at least 1, got order={order}, delay={delay}"),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::permutation_entropy(
        train,
        order as usize,
        delay as usize,
    ))
}

/// Return the scaling exponent of a detrended fluctuation analysis.
/// A `min_window` below 3 is refused, because a line fits two steps without a remainder.
#[pyfunction]
#[pyo3(signature = (binary_train, min_window=10))]
fn py_hurst_exponent(binary_train: PyReadonlyArray1<'_, i32>, min_window: i64) -> PyResult<f64> {
    require(
        min_window >= 3,
        format!("min_window must be at least 3, got {min_window}"),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::hurst_exponent(
        train,
        min_window as usize,
    ))
}

/// Return the approximate entropy in nats, with a tolerance of `r_factor` standard deviations.
#[pyfunction]
#[pyo3(signature = (binary_train, m=2, r_factor=0.2))]
fn py_approximate_entropy(
    binary_train: PyReadonlyArray1<'_, i32>,
    m: usize,
    r_factor: f64,
) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::approximate_entropy(
        train, m, r_factor,
    ))
}

/// Return the sample entropy in nats, with a tolerance of `r_factor` standard deviations.
/// An `m` and an `r_factor` below zero are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, m=2, r_factor=0.2))]
fn py_sample_entropy(
    binary_train: PyReadonlyArray1<'_, i32>,
    m: i64,
    r_factor: f64,
) -> PyResult<f64> {
    require(
        m >= 0 && r_factor >= 0.0,
        format!("m and r_factor must not be negative, got {m}, {r_factor:?}"),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::variability::sample_entropy(
        train, m as usize, r_factor,
    ))
}

// ── Shared by the wrappers below ────────────────────────────────

/// The number of cases per bin and the centres of the bins.
type Histogram = (Py<PyArray1<i64>>, Py<PyArray1<f64>>);

/// Values and the lags, frequencies or times that they belong to.
fn curve(py: Python<'_>, result: Result<(Vec<f64>, Vec<f64>), String>) -> PyResult<ArrayPair> {
    let (values, positions) = result.map_err(PyValueError::new_err)?;
    Ok((
        values.into_pyarray(py).into(),
        positions.into_pyarray(py).into(),
    ))
}

fn matrix(py: Python<'_>, result: Result<Vec<Vec<f64>>, String>) -> PyResult<Py<PyArray2<f64>>> {
    let rows = result.map_err(PyValueError::new_err)?;
    Ok(PyArray2::from_vec2(py, &rows)?.into())
}

/// Borrow every train of a list.
fn all_contiguous<'a, T: Element>(
    trains: &'a [PyReadonlyArray1<'_, T>],
    name: &str,
) -> PyResult<Vec<&'a [T]>> {
    trains.iter().map(|train| contiguous(train, name)).collect()
}

/// The spike trains of one neuron: a row per trial, or a single train.
#[derive(FromPyObject)]
enum Trials<'py> {
    Many(PyReadonlyArray2<'py, i32>),
    One(PyReadonlyArray1<'py, i32>),
}

impl Trials<'_> {
    fn rows(&self) -> Vec<Vec<i32>> {
        match self {
            Trials::Many(trials) => {
                let rows = trials.as_array();
                rows.rows().into_iter().map(|row| row.to_vec()).collect()
            }
            Trials::One(train) => vec![train.as_array().to_vec()],
        }
    }
}

// ── Correlation PyO3 wrappers (P0-A: spike_stats/correlation) ────

/// Return the normalised cross-correlogram of two trains and its lags (ms).
/// A negative lag and a step that is not above 0 are refused.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, max_lag_ms=50.0, dt=0.001))]
fn py_cross_correlation(
    py: Python<'_>,
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    max_lag_ms: f64,
    dt: f64,
) -> PyResult<ArrayPair> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    curve(
        py,
        analysis::correlation::cross_correlation(a, b, max_lag_ms, dt),
    )
}

/// Return the Pearson correlation of every two trains.
/// NaN for a train that does not vary; no trains give the shape `(1, 0)`.
#[pyfunction]
#[pyo3(signature = (trains, dt=0.001))]
fn py_pairwise_correlation(
    py: Python<'_>,
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    dt: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let trains = all_contiguous(&trains, "trains")?;
    let rows = analysis::correlation::pairwise_correlation(&trains, dt);
    matrix(py, Ok(rows))
}

/// Return the event synchronisation of two trains; 0 when a train has no spike.
/// Spikes at most `tau_ms` apart are a pair, counted in whole steps.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, tau_ms=5.0))]
fn py_event_synchronization(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    tau_ms: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    analysis::correlation::event_synchronization(a, b, dt, tau_ms).map_err(PyValueError::new_err)
}

/// Return the coherence of two trains, averaged over segments, and its frequencies (Hz).
/// `segment` is the number of samples per segment; without it there are eight.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, segment=None))]
fn py_spike_train_coherence(
    py: Python<'_>,
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    segment: Option<usize>,
) -> PyResult<ArrayPair> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    curve(
        py,
        analysis::correlation::spike_train_coherence(a, b, dt, segment),
    )
}

/// Return the spike time tiling coefficient of two trains; 0 when a train has no spike.
/// `delta_ms` is the reach of a tile to each side of a spike, counted in whole steps.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, delta_ms=5.0))]
fn py_spike_time_tiling_coefficient(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    delta_ms: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    analysis::correlation::spike_time_tiling_coefficient(a, b, dt, delta_ms)
        .map_err(PyValueError::new_err)
}

/// Return the sum (s) of the autocorrelation of a train over the lags after 0.
/// A negative lag and a step that is not above 0 are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, max_lag_ms=100.0))]
fn py_autocorrelation_time(
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    max_lag_ms: f64,
) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    analysis::correlation::autocorrelation_time(train, dt, max_lag_ms)
        .map_err(PyValueError::new_err)
}

/// Return the noise correlation of neurons over repeated trials.
/// `trains` holds one int32 array of trials by steps per neuron, with two trials or more.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=50))]
fn py_noise_correlation(
    py: Python<'_>,
    trains: Vec<Trials<'_>>,
    bin_size: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let neurons: Vec<_> = trains.iter().map(Trials::rows).collect();
    matrix(
        py,
        analysis::correlation::noise_correlation(&neurons, bin_size),
    )
}

/// Return the correlation of the neurons' mean responses over time.
/// `trains` holds one int32 array of trials by steps per neuron, or a single train.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=50))]
fn py_signal_correlation(
    py: Python<'_>,
    trains: Vec<Trials<'_>>,
    bin_size: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let neurons: Vec<_> = trains.iter().map(Trials::rows).collect();
    matrix(
        py,
        analysis::correlation::signal_correlation(&neurons, bin_size),
    )
}

/// Return the joint PSTH of two neurons without the part of their rates.
/// Each train is an int32 array of trials by steps with two trials or more; rows are the bins of the
/// first neuron.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, bin_size=10))]
fn py_joint_psth(
    py: Python<'_>,
    train_a: Trials<'_>,
    train_b: Trials<'_>,
    bin_size: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let neurons = [train_a.rows(), train_b.rows()];
    matrix(py, analysis::correlation::joint_psth(&neurons, bin_size))
}

/// Return the correlation index of two trains: 1 for as many coincidences as by chance.
/// Spikes at most `delta_ms` apart are a pair, in whole steps; NaN when a train has no spike.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, delta_ms=2.0))]
fn py_coincidence_index(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    delta_ms: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    analysis::correlation::coincidence_index(a, b, dt, delta_ms).map_err(PyValueError::new_err)
}

// ── Distance PyO3 wrappers (P0-A: spike_stats/distance) ─────────

/// Return the van Rossum distance of two trains; NaN without a positive time constant.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, tau_ms=10.0))]
fn py_van_rossum_distance(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    tau_ms: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    Ok(analysis::distance::van_rossum_distance(a, b, dt, tau_ms))
}

/// Return the Victor-Purpura distance of two arrays of spike times (s).
#[pyfunction]
#[pyo3(signature = (times_a, times_b, cost_per_s=1000.0))]
fn py_victor_purpura_distance(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    cost_per_s: f64,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    Ok(analysis::distance::victor_purpura_distance(
        a, b, cost_per_s,
    ))
}

/// Return the ISI-distance of two trains.
/// A recording without a length is refused.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001))]
fn py_isi_distance(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    analysis::distance::isi_distance(a, b, dt).map_err(PyValueError::new_err)
}

/// Return the SPIKE-distance of two arrays of spike times (s).
/// Times that are not finite and a recording without a length are refused.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, t_start=0.0, t_end=1.0))]
fn py_spike_distance(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    t_start: f64,
    t_end: f64,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    analysis::distance::spike_distance(a, b, t_start, t_end).map_err(PyValueError::new_err)
}

/// Return the SPIKE-synchronisation of two arrays of spike times (s); 1 without spikes.
/// Times that are not finite and a recording without a length are refused.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, t_start=0.0, t_end=1.0))]
fn py_spike_sync(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    t_start: f64,
    t_end: f64,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    analysis::distance::spike_sync(a, b, t_start, t_end).map_err(PyValueError::new_err)
}

/// Return the SPIKE-synchronisation in bins of equal width; NaN in a bin without a spike.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, n_bins=50, t_start=0.0, t_end=1.0))]
fn py_spike_sync_profile(
    py: Python<'_>,
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
    t_start: f64,
    t_end: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    let means = analysis::distance::spike_sync_profile(a, b, n_bins, t_start, t_end)
        .map_err(PyValueError::new_err)?;
    Ok(means.into_pyarray(py).into())
}

/// Return the mean SPIKE-distance in bins of equal width.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, n_bins=50, t_start=0.0, t_end=1.0))]
fn py_spike_profile(
    py: Python<'_>,
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
    t_start: f64,
    t_end: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    let means = analysis::distance::spike_profile(a, b, n_bins, t_start, t_end)
        .map_err(PyValueError::new_err)?;
    Ok(means.into_pyarray(py).into())
}

/// Return the mean ISI-distance in bins of equal width.
#[pyfunction]
#[pyo3(signature = (binary_train_a, binary_train_b, dt=0.001, n_bins=50))]
fn py_isi_profile(
    py: Python<'_>,
    binary_train_a: PyReadonlyArray1<'_, i32>,
    binary_train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    n_bins: usize,
) -> PyResult<Py<PyArray1<f64>>> {
    let a = contiguous(&binary_train_a, "binary_train_a")?;
    let b = contiguous(&binary_train_b, "binary_train_b")?;
    let means = analysis::distance::isi_profile(a, b, dt, n_bins).map_err(PyValueError::new_err)?;
    Ok(means.into_pyarray(py).into())
}

/// Return the adaptive SPIKE-distance of two arrays of spike times (s).
/// `threshold` (s) is the mean interval below which shifts count less; without it, it is the root mean
/// square of all intervals.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, t_start=0.0, t_end=1.0, threshold=None))]
fn py_adaptive_spike_distance(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    t_start: f64,
    t_end: f64,
    threshold: Option<f64>,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    analysis::distance::adaptive_spike_distance(a, b, t_start, t_end, threshold)
        .map_err(PyValueError::new_err)
}

/// Return the similarity of two trains filtered with a Gaussian, between 0 and 1.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, dt=0.001, sigma_ms=5.0))]
fn py_schreiber_similarity(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    dt: f64,
    sigma_ms: f64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    analysis::distance::schreiber_similarity(a, b, dt, sigma_ms).map_err(PyValueError::new_err)
}

/// Return the similarity of two arrays of spike times (s) by their nearest spikes.
/// A pair at the distance `tau` (s) counts `1 / e`.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, tau=0.01))]
fn py_hunter_milton_similarity(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    tau: f64,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    analysis::distance::hunter_milton_similarity(a, b, tau).map_err(PyValueError::new_err)
}

/// Return the earth mover's distance of two arrays of spike times (s).
/// Spikes outside the recording are left out; NaN when only one of the trains has a spike.
/// A recording that ends before its start or never is refused, and an `n_bins` of 0.
#[pyfunction]
#[pyo3(signature = (times_a, times_b, t_start=0.0, t_end=1.0, n_bins=100))]
fn py_earth_movers_distance(
    times_a: PyReadonlyArray1<'_, f64>,
    times_b: PyReadonlyArray1<'_, f64>,
    t_start: f64,
    t_end: f64,
    n_bins: usize,
) -> PyResult<f64> {
    let a = contiguous(&times_a, "times_a")?;
    let b = contiguous(&times_b, "times_b")?;
    analysis::distance::earth_movers_distance(a, b, t_start, t_end, n_bins)
        .map_err(PyValueError::new_err)
}

/// Return the Victor-Purpura distances between all pairs of arrays of spike times (s).
#[pyfunction]
#[pyo3(signature = (spike_times_list, cost_per_s=1000.0))]
fn py_multi_neuron_victor_purpura(
    py: Python<'_>,
    spike_times_list: Vec<PyReadonlyArray1<'_, f64>>,
    cost_per_s: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let trains = all_contiguous(&spike_times_list, "spike_times_list")?;
    let rows = analysis::distance::multi_neuron_victor_purpura(&trains, cost_per_s);
    matrix(py, Ok(rows))
}

/// Return the distances between all pairs of arrays of spike times (s).
/// `metric` is `spike_distance`, `spike_sync` or `victor_purpura`; another name is refused.
#[pyfunction]
#[pyo3(signature = (spike_times_list, metric="spike_distance", t_start=0.0, t_end=1.0))]
fn py_spike_distance_matrix(
    py: Python<'_>,
    spike_times_list: Vec<PyReadonlyArray1<'_, f64>>,
    metric: &str,
    t_start: f64,
    t_end: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let trains = all_contiguous(&spike_times_list, "spike_times_list")?;
    matrix(
        py,
        analysis::distance::spike_distance_matrix(&trains, metric, t_start, t_end),
    )
}

// ── Information PyO3 wrappers (P0-A: spike_stats/information) ────

fn require_bin_size(bin_size: i64) -> PyResult<usize> {
    let message = format!("bin_size must be a positive integer, got {bin_size}");
    require(bin_size >= 1, message)?;
    Ok(bin_size as usize)
}

/// Return the mutual information of the spike counts of two trains in bits.
/// A `bin_size` below 1 is refused.
#[pyfunction]
#[pyo3(signature = (train_a, train_b, bin_size=10))]
fn py_mutual_information(
    train_a: PyReadonlyArray1<'_, i32>,
    train_b: PyReadonlyArray1<'_, i32>,
    bin_size: i64,
) -> PyResult<f64> {
    let a = contiguous(&train_a, "train_a")?;
    let b = contiguous(&train_b, "train_b")?;
    let bin_size = require_bin_size(bin_size)?;
    Ok(analysis::information::mutual_information(a, b, bin_size))
}

/// Return the transfer entropy from the source to the target in bits.
/// A `bin_size` and a `lag` below 1 are refused.
#[pyfunction]
#[pyo3(signature = (source, target, bin_size=10, lag=1))]
fn py_transfer_entropy(
    source: PyReadonlyArray1<'_, i32>,
    target: PyReadonlyArray1<'_, i32>,
    bin_size: i64,
    lag: i64,
) -> PyResult<f64> {
    let s = contiguous(&source, "source")?;
    let t = contiguous(&target, "target")?;
    let bin_size = require_bin_size(bin_size)?;
    require(lag >= 1, format!("lag must be at least 1, got {lag}"))?;
    Ok(analysis::information::transfer_entropy(
        s,
        t,
        bin_size,
        lag as usize,
    ))
}

/// Return the entropy of the binary words of a train in bits per word.
/// A `word_length` outside 1 to 64 and a `bin_size` below 1 are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, bin_size=10, word_length=4))]
fn py_spike_train_entropy(
    binary_train: PyReadonlyArray1<'_, i32>,
    bin_size: i64,
    word_length: i64,
) -> PyResult<f64> {
    require(
        (1..=64).contains(&word_length),
        format!("word_length must be between 1 and 64, got {word_length}"),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    let bin_size = require_bin_size(bin_size)?;
    Ok(analysis::information::spike_train_entropy(
        train,
        bin_size,
        word_length as usize,
    ))
}

/// Return the entropy that the words keep over `n_trials` repeats of one stimulus, in bits per word.
/// Fewer than two repeats and a `word_length` and `bin_size` below 1 are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, n_trials=10, bin_size=10, word_length=4))]
fn py_noise_entropy(
    binary_train: PyReadonlyArray1<'_, i32>,
    n_trials: i64,
    bin_size: i64,
    word_length: i64,
) -> PyResult<f64> {
    require(
        n_trials >= 2 && word_length >= 1,
        format!(
            "n_trials must be at least 2 and word_length at least 1, got {n_trials}, {word_length}"
        ),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    let bin_size = require_bin_size(bin_size)?;
    Ok(analysis::information::noise_entropy(
        train,
        n_trials as usize,
        bin_size,
        word_length as usize,
    ))
}

/// Return for each stimulus, in the order of their numbers, the bits that its responses tell about
/// which stimulus it was. Arrays of different lengths are refused.
#[pyfunction]
fn py_stimulus_specific_information(
    py: Python<'_>,
    spike_counts: PyReadonlyArray1<'_, f64>,
    stimulus_ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let counts = contiguous(&spike_counts, "spike_counts")?;
    let ids = contiguous(&stimulus_ids, "stimulus_ids")?;
    require(
        counts.len() == ids.len(),
        "spike_counts and stimulus_ids must hold one entry per trial".to_string(),
    )?;
    let bits = analysis::information::stimulus_specific_information(counts, ids);
    Ok(bits.into_pyarray(py).into())
}

/// Return the first estimator of the mutual information of Kraskov et al. (2004) in nats.
/// A `k` below 1 and samples that are not finite are refused.
#[pyfunction]
#[pyo3(signature = (x, y, k=3))]
fn py_kozachenko_leonenko_mi(
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    k: i64,
) -> PyResult<f64> {
    require(k >= 1, format!("k must be at least 1, got {k}"))?;
    let k = k as usize;
    let (x, y) = (contiguous(&x, "x")?, contiguous(&y, "y")?);
    let used = x.iter().zip(y);
    require(
        used.len() <= k || used.clone().all(|(a, b)| a.is_finite() && b.is_finite()),
        "the samples must be finite".to_string(),
    )?;
    Ok(analysis::information::kozachenko_leonenko_mi(x, y, k))
}

// ── Network PyO3 wrappers (P0-A: spike_stats/network) ───────────

/// Return the largest absolute cross-correlation of every pair of trains.
/// The matrix has 1 on the diagonal. A useless lag or step is refused for two trains or more.
#[pyfunction]
#[pyo3(signature = (trains, max_lag_ms=20.0, dt=0.001))]
fn py_functional_connectivity(
    py: Python<'_>,
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    max_lag_ms: f64,
    dt: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let mat = analysis::network::functional_connectivity(
        &all_contiguous(&trains, "trains")?,
        max_lag_ms,
        dt,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyArray2::from_vec2(py, &mat)?.into())
}

/// Return the bins in which all trains fire together, if chance does not explain their number.
/// A level outside 0 to 1 and a bin below one step are refused.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=5, alpha=0.05))]
fn py_unitary_events(
    py: Python<'_>,
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    bin_size: i64,
    alpha: f64,
) -> PyResult<Py<PyArray1<i64>>> {
    let events =
        analysis::network::unitary_events(&all_contiguous(&trains, "trains")?, bin_size, alpha)
            .map_err(PyValueError::new_err)?;
    let events: Vec<i64> = events.into_iter().map(|bin| bin as i64).collect();
    Ok(events.into_pyarray(py).into())
}

/// Return the members of each group of neurons that fire in the same bins.
/// A bin below one step and no more bins than trains are refused.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=5, threshold=1.0))]
fn py_cell_assembly_detection(
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    bin_size: i64,
    threshold: f64,
) -> PyResult<Vec<Vec<usize>>> {
    analysis::network::cell_assembly_detection(
        &all_contiguous(&trains, "trains")?,
        bin_size,
        threshold,
    )
    .map_err(PyValueError::new_err)
}

/// Return chains of neurons in the order of the delays at which they follow each other.
/// A level outside 0 to 1 and a useless delay or step are refused.
#[pyfunction]
#[pyo3(signature = (trains, dt=0.001, max_delay_ms=20.0, min_chain_length=3, alpha=0.01))]
fn py_synfire_chain_detection(
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    dt: f64,
    max_delay_ms: f64,
    min_chain_length: usize,
    alpha: f64,
) -> PyResult<Vec<Vec<usize>>> {
    analysis::network::synfire_chain_detection(
        &all_contiguous(&trains, "trains")?,
        dt,
        max_delay_ms,
        min_chain_length,
        alpha,
    )
    .map_err(PyValueError::new_err)
}

// ── Surrogates PyO3 wrappers (P0-A: spike_stats/surrogates) ─────

/// Return the train with the intervals between its spikes in a random order.
#[pyfunction]
#[pyo3(signature = (binary_train, seed=0))]
fn py_surrogate_isi_shuffle(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    seed: u64,
) -> PyResult<Py<PyArray1<i32>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let surrogate = analysis::surrogates::surrogate_isi_shuffle(train, seed);
    Ok(surrogate.into_pyarray(py).into())
}

/// Return the train with every spike moved by up to `dither_ms` to either side.
/// A useless duration is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dither_ms=5.0, dt=0.001, seed=0))]
fn py_surrogate_dither(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dither_ms: f64,
    dt: f64,
    seed: u64,
) -> PyResult<Py<PyArray1<i32>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let surrogate = analysis::surrogates::surrogate_dither(train, dither_ms, dt, seed)
        .map_err(PyValueError::new_err)?;
    Ok(surrogate.into_pyarray(py).into())
}

/// Return a Poisson spike train with a constant rate.
/// A useless duration is refused.
#[pyfunction]
#[pyo3(signature = (rate_hz, duration_s, dt=0.001, seed=0))]
fn py_homogeneous_poisson(
    py: Python<'_>,
    rate_hz: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    let train = analysis::surrogates::homogeneous_poisson(rate_hz, duration_s, dt, seed)
        .map_err(PyValueError::new_err)?;
    Ok(train.into_pyarray(py).into())
}

/// Return a spike train whose intervals are drawn from a gamma distribution.
/// A useless duration and a shape that is not above zero are refused.
#[pyfunction]
#[pyo3(signature = (rate_hz, shape, duration_s, dt=0.001, seed=0))]
fn py_gamma_process(
    py: Python<'_>,
    rate_hz: f64,
    shape: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    let train = analysis::surrogates::gamma_process(rate_hz, shape, duration_s, dt, seed)
        .map_err(PyValueError::new_err)?;
    Ok(train.into_pyarray(py).into())
}

/// Return the bursts of a compound Poisson process as a train of single spikes.
/// A useless duration and a negative or infinite mean burst are refused.
#[pyfunction]
#[pyo3(signature = (rate_hz, burst_mean, duration_s, dt=0.001, seed=0))]
fn py_compound_poisson_process(
    py: Python<'_>,
    rate_hz: f64,
    burst_mean: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    let train =
        analysis::surrogates::compound_poisson_process(rate_hz, burst_mean, duration_s, dt, seed)
            .map_err(PyValueError::new_err)?;
    Ok(train.into_pyarray(py).into())
}

/// Return the train with every spike moved within the joint distribution of its two intervals.
/// A useless duration is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, seed=0, dither_ms=10.0, dt=0.001))]
fn py_surrogate_joint_isi(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    seed: u64,
    dither_ms: f64,
    dt: f64,
) -> PyResult<Py<PyArray1<i32>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let surrogate = analysis::surrogates::surrogate_joint_isi(train, seed, dither_ms, dt)
        .map_err(PyValueError::new_err)?;
    Ok(surrogate.into_pyarray(py).into())
}

/// Return the train with the steps inside every bin in a random order.
/// A bin without a step is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, bin_size=10, seed=0))]
fn py_surrogate_bin_shuffling(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    bin_size: usize,
    seed: u64,
) -> PyResult<Py<PyArray1<i32>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let surrogate = analysis::surrogates::surrogate_bin_shuffling(train, bin_size, seed)
        .map_err(PyValueError::new_err)?;
    Ok(surrogate.into_pyarray(py).into())
}

/// Return the train shifted by up to `max_shift` steps to either side, round the end.
/// A negative shift is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, max_shift=50, seed=0))]
fn py_surrogate_spike_train_shifting(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    max_shift: i64,
    seed: u64,
) -> PyResult<Py<PyArray1<i32>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let surrogate = analysis::surrogates::surrogate_spike_train_shifting(train, max_shift, seed)
        .map_err(PyValueError::new_err)?;
    Ok(surrogate.into_pyarray(py).into())
}

// ── Temporal PyO3 wrappers (P0-A: spike_stats/temporal) ─────────

/// Return the times of the first and last spike (s) and the number of spikes of each burst.
/// A step that is negative or not finite is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, max_isi_ms=10.0, min_spikes=3))]
fn py_burst_detection(
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    max_isi_ms: f64,
    min_spikes: usize,
) -> PyResult<Vec<(f64, f64, usize)>> {
    let train = contiguous(&binary_train, "binary_train")?;
    analysis::temporal::burst_detection(train, dt, max_isi_ms, min_spikes)
        .map_err(PyValueError::new_err)
}

/// Return the time of the first spike (s); NaN without a spike.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_first_spike_latency(binary_train: PyReadonlyArray1<'_, i32>, dt: f64) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::temporal::first_spike_latency(train, dt))
}

/// Return the time (s) of the first step after the baseline that exceeds it; NaN without one.
#[pyfunction]
#[pyo3(signature = (binary_train, baseline_steps=100, dt=0.001, threshold_sigma=3.0))]
fn py_response_onset(
    binary_train: PyReadonlyArray1<'_, i32>,
    baseline_steps: usize,
    dt: f64,
    threshold_sigma: f64,
) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::temporal::response_onset(
        train,
        baseline_steps,
        dt,
        threshold_sigma,
    ))
}

/// Return the first bin of each new firing rate, found with cumulative sums against a baseline.
/// `threshold` and `allowance` are standard deviations of the first `baseline_bins` counts.
/// An empty bin, a baseline of fewer than two bins and one that no bin follows are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, bin_size=50, threshold=5.0, allowance=0.5, baseline_bins=20))]
fn py_change_point_detection(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    bin_size: usize,
    threshold: f64,
    allowance: f64,
    baseline_bins: usize,
) -> PyResult<Py<PyArray1<i64>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let changes = analysis::temporal::change_point_detection(
        train,
        bin_size,
        threshold,
        allowance,
        baseline_bins,
    )
    .map_err(PyValueError::new_err)?;
    let bins: Vec<i64> = changes.into_iter().map(|bin| bin as i64).collect();
    Ok(bins.into_pyarray(py).into())
}

// ── Patterns PyO3 wrappers (P0-A: spike_stats/patterns) ─────────

// ── Spectral PyO3 wrappers (P0-A: spike_stats/spectral) ─────────

/// Return the power spectrum of a train without its mean, and its frequencies (Hz).
/// A step that is not a finite number above 0 is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001))]
fn py_power_spectrum(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
) -> PyResult<ArrayPair> {
    if !(dt > 0.0 && dt.is_finite()) {
        let message = format!("dt must be a finite positive real number, got {dt}");
        return Err(PyValueError::new_err(message));
    }
    let train = contiguous(&binary_train, "binary_train")?;
    curve(py, Ok(analysis::spectral::power_spectrum(train, dt)))
}

// ── Waveform PyO3 wrappers (P0-A: spike_stats/waveform) ─────────

/// Return the time (s) from the lowest sample to the highest one after it.
/// NaN where the waveform has no such part; an empty waveform is refused.
#[pyfunction]
#[pyo3(signature = (waveform, dt=3.3333333333333335e-05))]
fn py_waveform_width(waveform: PyReadonlyArray1<'_, f64>, dt: f64) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_width(samples, dt).map_err(PyValueError::new_err)
}

/// Return the difference of the highest and the lowest sample.
/// An empty waveform is refused.
#[pyfunction]
fn py_waveform_amplitude(waveform: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_amplitude(samples).map_err(PyValueError::new_err)
}

/// Return the steepest rise per second after the lowest sample.
/// NaN where the waveform has no such part; an empty waveform is refused.
#[pyfunction]
#[pyo3(signature = (waveform, dt=3.3333333333333335e-05))]
fn py_waveform_repolarization_slope(waveform: PyReadonlyArray1<'_, f64>, dt: f64) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_repolarization_slope(samples, dt).map_err(PyValueError::new_err)
}

/// Return the steepest fall per second after the peak that follows the trough.
/// NaN where the waveform has no such part; an empty waveform is refused.
#[pyfunction]
#[pyo3(signature = (waveform, dt=3.3333333333333335e-05))]
fn py_waveform_recovery_slope(waveform: PyReadonlyArray1<'_, f64>, dt: f64) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_recovery_slope(samples, dt).map_err(PyValueError::new_err)
}

/// Return how long (s) the trough is deeper than half of its depth.
/// NaN where the waveform has no such part; an empty waveform is refused.
#[pyfunction]
#[pyo3(signature = (waveform, dt=3.3333333333333335e-05))]
fn py_waveform_halfwidth(waveform: PyReadonlyArray1<'_, f64>, dt: f64) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_halfwidth(samples, dt).map_err(PyValueError::new_err)
}

/// Return the size of the peak after the trough divided by that of the trough.
/// An empty waveform is refused.
#[pyfunction]
fn py_waveform_pt_ratio(waveform: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let samples = contiguous(&waveform, "waveform")?;
    analysis::waveform::waveform_pt_ratio(samples).map_err(PyValueError::new_err)
}

// ── Point process PyO3 wrappers (P0-A: spike_stats/point_process) ──

/// Return the conditional intensity (Hz) from the spikes in the time before each step.
/// The first value is NaN. A window or step that is no usable length of time is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, window_ms=50.0))]
fn py_conditional_intensity(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    window_ms: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let intensity = analysis::point_process::conditional_intensity(train, dt, window_ms)
        .map_err(PyValueError::new_err)?;
    Ok(intensity.into_pyarray(py).into())
}

/// Return the hazard (Hz) at each time since the last spike and the centres of the bins (s).
/// Two empty arrays for fewer than five intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, bins=30))]
fn py_isi_hazard_function(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    bins: i64,
) -> PyResult<ArrayPair> {
    let train = contiguous(&binary_train, "binary_train")?;
    curve(
        py,
        analysis::point_process::isi_hazard_function(train, dt, bins),
    )
}

/// Return the share of intervals longer than the centre of each bin and the centres (s).
/// Two empty arrays for fewer than two intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, bins=30))]
fn py_isi_survivor_function(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    bins: usize,
) -> PyResult<ArrayPair> {
    let train = contiguous(&binary_train, "binary_train")?;
    curve(
        py,
        analysis::point_process::isi_survivor_function(train, dt, bins),
    )
}

/// Return the density of any later spike over the mean rate and the centres of the bins (s).
/// Two empty arrays for fewer than five intervals.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, bins=30))]
fn py_renewal_density(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    bins: i64,
) -> PyResult<ArrayPair> {
    let train = contiguous(&binary_train, "binary_train")?;
    curve(
        py,
        analysis::point_process::renewal_density(train, dt, bins),
    )
}

// ── Stimulus PyO3 wrappers (P0-A: spike_stats/stimulus) ─────────

/// Return the average of the stimulus in the steps before a spike, NaN without such a spike.
/// A window below one step is refused.
#[pyfunction]
#[pyo3(signature = (stimulus, binary_train, window_steps=50))]
fn py_spike_triggered_average(
    py: Python<'_>,
    stimulus: PyReadonlyArray1<'_, f64>,
    binary_train: PyReadonlyArray1<'_, i32>,
    window_steps: i64,
) -> PyResult<Py<PyArray1<f64>>> {
    let stimulus = contiguous(&stimulus, "stimulus")?;
    let train = contiguous(&binary_train, "binary_train")?;
    let average = analysis::stimulus::spike_triggered_average(stimulus, train, window_steps)
        .map_err(PyValueError::new_err)?;
    Ok(average.into_pyarray(py).into())
}

/// Return the covariance of the stimulus in the steps before a spike.
/// NaN for fewer than two such spikes. A window below one step is refused.
#[pyfunction]
#[pyo3(signature = (stimulus, binary_train, window_steps=50))]
fn py_spike_triggered_covariance(
    py: Python<'_>,
    stimulus: PyReadonlyArray1<'_, f64>,
    binary_train: PyReadonlyArray1<'_, i32>,
    window_steps: i64,
) -> PyResult<Py<PyArray2<f64>>> {
    let stimulus = contiguous(&stimulus, "stimulus")?;
    let train = contiguous(&binary_train, "binary_train")?;
    let covariance = analysis::stimulus::spike_triggered_covariance(stimulus, train, window_steps)
        .map_err(PyValueError::new_err)?;
    let rows = covariance.len().isqrt();
    Ok(covariance.into_pyarray(py).reshape([rows, rows])?.into())
}

/// Return the information of a spike about the position in bits, NaN without a spike.
/// Steps without a finite position are left out; no bins and no step length are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, positions, n_bins=20, dt=0.001))]
fn py_spatial_information(
    binary_train: PyReadonlyArray1<'_, i32>,
    positions: PyReadonlyArray1<'_, f64>,
    n_bins: i64,
    dt: f64,
) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    let positions = contiguous(&positions, "positions")?;
    analysis::stimulus::spatial_information(train, positions, n_bins, dt)
        .map_err(PyValueError::new_err)
}

/// Return the start and the end of each run of bins with a rate above the threshold.
/// Steps without a finite position are left out; no bins and no step length are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, positions, n_bins=50, threshold_std=2.0, dt=0.001))]
fn py_place_field_detection(
    binary_train: PyReadonlyArray1<'_, i32>,
    positions: PyReadonlyArray1<'_, f64>,
    n_bins: i64,
    threshold_std: f64,
    dt: f64,
) -> PyResult<Vec<(f64, f64)>> {
    let train = contiguous(&binary_train, "binary_train")?;
    let positions = contiguous(&positions, "positions")?;
    analysis::stimulus::place_field_detection(train, positions, n_bins, threshold_std, dt)
        .map_err(PyValueError::new_err)
}

/// Return the rate (Hz) for each stimulus value, NaN where there is none, and the centres.
/// Steps without a finite value are left out; no bins and no step length are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, stimulus_values, n_bins=20, dt=0.001))]
fn py_tuning_curve(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    stimulus_values: PyReadonlyArray1<'_, f64>,
    n_bins: i64,
    dt: f64,
) -> PyResult<ArrayPair> {
    let train = contiguous(&binary_train, "binary_train")?;
    let values = contiguous(&stimulus_values, "stimulus_values")?;
    curve(
        py,
        analysis::stimulus::tuning_curve(train, values, n_bins, dt),
    )
}

// ── LFP PyO3 wrappers (P0-A: spike_stats/lfp) ─────────────────

/// Return the phase-locking value of spikes and the LFP; 0 without spikes.
/// A signal that is constant is refused.
#[pyfunction]
fn py_phase_locking_value(
    binary_train: PyReadonlyArray1<'_, i32>,
    lfp_signal: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let train = contiguous(&binary_train, "binary_train")?;
    let lfp = contiguous(&lfp_signal, "lfp_signal")?;
    analysis::lfp::phase_locking_value(train, lfp).map_err(PyValueError::new_err)
}

/// Return the coherence of a train and the LFP, averaged over segments, and its frequencies (Hz).
/// `segment` is the number of samples per segment; without it there are eight.
#[pyfunction]
#[pyo3(signature = (binary_train, lfp_signal, dt=0.001, segment=None))]
fn py_spike_field_coherence(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    lfp_signal: PyReadonlyArray1<'_, f64>,
    dt: f64,
    segment: Option<usize>,
) -> PyResult<ArrayPair> {
    let train = contiguous(&binary_train, "binary_train")?;
    let lfp = contiguous(&lfp_signal, "lfp_signal")?;
    curve(
        py,
        analysis::lfp::spike_field_coherence(train, lfp, dt, segment),
    )
}

/// Return the number of spikes by LFP phase and the centres of the bins (rad).
/// A signal that is constant and an `n_bins` of 0 are refused.
#[pyfunction]
#[pyo3(signature = (binary_train, lfp_signal, n_bins=36))]
fn py_spike_phase_histogram(
    py: Python<'_>,
    binary_train: PyReadonlyArray1<'_, i32>,
    lfp_signal: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
) -> PyResult<Histogram> {
    let train = contiguous(&binary_train, "binary_train")?;
    let lfp = contiguous(&lfp_signal, "lfp_signal")?;
    let (counts, centres) =
        analysis::lfp::spike_phase_histogram(train, lfp, n_bins).map_err(PyValueError::new_err)?;
    Ok((
        counts.into_pyarray(py).into(),
        centres.into_pyarray(py).into(),
    ))
}

// ── Sorting quality PyO3 wrappers (P0-A: spike_stats/sorting_quality)

/// The rows of a matrix one after the other, whatever its order in memory.
fn by_rows(matrix: &PyReadonlyArray2<'_, f64>) -> Vec<f64> {
    matrix.as_array().iter().copied().collect()
}

/// The rows of two sets of points and the number of their features, which must be the same.
fn feature_rows(
    a: &PyReadonlyArray2<'_, f64>,
    b: &PyReadonlyArray2<'_, f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, usize)> {
    let (one, other) = (a.shape()[1], b.shape()[1]);
    let message = format!("both sets of points need the same features, got {one} and {other}");
    require(one == other, message)?;
    Ok((by_rows(a), by_rows(b), one))
}

/// Return the isolation distance of a cluster, a squared Mahalanobis distance.
/// Features that are not finite and a covariance that is not positive definite are refused.
#[pyfunction]
fn py_isolation_distance(
    cluster: PyReadonlyArray2<'_, f64>,
    noise: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let (c, n, d) = feature_rows(&cluster, &noise)?;
    let (n_c, n_noise) = (cluster.shape()[0], noise.shape()[0]);
    analysis::sorting_quality::isolation_distance(&c, n_c, &n, n_noise, d)
        .map_err(PyValueError::new_err)
}

/// Return the L-ratio of a cluster.
/// Features that are not finite and a covariance that is not positive definite are refused.
#[pyfunction]
fn py_l_ratio(
    cluster: PyReadonlyArray2<'_, f64>,
    noise: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let (c, n, d) = feature_rows(&cluster, &noise)?;
    let (n_c, n_noise) = (cluster.shape()[0], noise.shape()[0]);
    analysis::sorting_quality::l_ratio(&c, n_c, &n, n_noise, d).map_err(PyValueError::new_err)
}

/// Return the mean silhouette of labelled points. One label per point is needed.
#[pyfunction]
fn py_silhouette_score(
    features: PyReadonlyArray2<'_, f64>,
    labels: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    let (n, d) = (features.shape()[0], features.shape()[1]);
    let labels = contiguous(&labels, "labels")?;
    require(
        labels.len() == n,
        format!("{n} points need as many labels, got {}", labels.len()),
    )?;
    let rows = by_rows(&features);
    Ok(analysis::sorting_quality::silhouette_score(
        &rows, n, d, labels,
    ))
}

/// Return the sensitivity index d' between two clusters on the line through their means.
#[pyfunction]
fn py_d_prime(
    cluster_a: PyReadonlyArray2<'_, f64>,
    cluster_b: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let (a, b, d) = feature_rows(&cluster_a, &cluster_b)?;
    let (n_a, n_b) = (cluster_a.shape()[0], cluster_b.shape()[0]);
    Ok(analysis::sorting_quality::d_prime(&a, n_a, &b, n_b, d))
}

/// Return the fraction of the inter-spike intervals that are shorter than the refractory period.
/// A time step that is not above zero is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, dt=0.001, refractory_ms=1.5))]
fn py_isi_violation_rate(
    binary_train: PyReadonlyArray1<'_, i32>,
    dt: f64,
    refractory_ms: f64,
) -> PyResult<f64> {
    require(dt > 0.0, format!("dt must be above zero, got {dt:?}"))?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::sorting_quality::isi_violation_rate(
        train,
        dt,
        refractory_ms,
    ))
}

/// Return the fraction of `n_bins` equal parts of the recording in which a unit fires.
/// An `n_bins` below 1 is refused.
#[pyfunction]
#[pyo3(signature = (binary_train, n_bins=100))]
fn py_presence_ratio(binary_train: PyReadonlyArray1<'_, i32>, n_bins: i64) -> PyResult<f64> {
    require(
        n_bins >= 1,
        format!("n_bins must be at least 1, got {n_bins}"),
    )?;
    let train = contiguous(&binary_train, "binary_train")?;
    Ok(analysis::sorting_quality::presence_ratio(
        train,
        n_bins as usize,
    ))
}

/// Return an estimate of the fraction of spikes that were too small to be detected.
/// Amplitudes that are not finite and `bins` below 1 are refused.
#[pyfunction]
#[pyo3(signature = (amplitudes, bins=100))]
fn py_amplitude_cutoff(amplitudes: PyReadonlyArray1<'_, f64>, bins: i64) -> PyResult<f64> {
    let amplitudes = contiguous(&amplitudes, "amplitudes")?;
    if amplitudes.len() >= 10 {
        require(bins >= 1, format!("bins must be at least 1, got {bins}"))?;
        require(
            amplitudes.iter().all(|v| v.is_finite()),
            "the amplitudes must be finite".to_string(),
        )?;
    }
    Ok(analysis::sorting_quality::amplitude_cutoff(
        amplitudes,
        bins.max(0) as usize,
    ))
}

/// Return the signal-to-noise ratio of spike waveforms.
#[pyfunction]
fn py_snr(waveforms: PyReadonlyArray2<'_, f64>) -> f64 {
    let shape = waveforms.shape();
    analysis::sorting_quality::snr(&by_rows(&waveforms), shape[0], shape[1])
}

/// Return the mean share of the `k` nearest neighbours of a cluster's spikes that are in the cluster.
/// A `k` below 1 is refused.
#[pyfunction]
#[pyo3(signature = (cluster, noise, k=4))]
fn py_nn_hit_rate(
    cluster: PyReadonlyArray2<'_, f64>,
    noise: PyReadonlyArray2<'_, f64>,
    k: i64,
) -> PyResult<f64> {
    require(k >= 1, format!("k must be at least 1, got {k}"))?;
    let (c, n, d) = feature_rows(&cluster, &noise)?;
    let (n_c, n_noise) = (cluster.shape()[0], noise.shape()[0]);
    Ok(analysis::sorting_quality::nn_hit_rate(
        &c, n_c, &n, n_noise, d, k as usize,
    ))
}

/// Return how far the spike amplitude wanders during a recording, relative to its mean.
/// One timestamp per waveform and an `n_bins` of at least 1 are needed.
#[pyfunction]
#[pyo3(signature = (waveforms, timestamps, n_bins=10))]
fn py_drift_metric(
    waveforms: PyReadonlyArray2<'_, f64>,
    timestamps: PyReadonlyArray1<'_, f64>,
    n_bins: i64,
) -> PyResult<f64> {
    let (n, samples) = (waveforms.shape()[0], waveforms.shape()[1]);
    let times = contiguous(&timestamps, "timestamps")?;
    require(
        times.len() == n,
        format!("{n} waveforms need as many timestamps, got {}", times.len()),
    )?;
    require(
        n_bins >= 1,
        format!("n_bins must be at least 1, got {n_bins}"),
    )?;
    let rows = by_rows(&waveforms);
    Ok(analysis::sorting_quality::drift_metric(
        &rows,
        n,
        samples,
        times,
        n_bins as usize,
    ))
}

// ── Dimensionality PyO3 wrappers (P0-A: spike_stats/dimensionality)

#[pyfunction]
#[pyo3(signature = (trains, n_components=3, bin_size=10))]
fn py_spike_train_pca(
    py: Python<'_>,
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    n_components: usize,
    bin_size: usize,
) -> (Py<PyArray1<f64>>, Py<PyArray1<f64>>) {
    let vecs: Vec<Vec<i32>> = trains.iter().map(|t| t.as_array().to_vec()).collect();
    let refs: Vec<&[i32]> = vecs.iter().map(|v| v.as_slice()).collect();
    let (proj, expl) = analysis::dimensionality::spike_train_pca(&refs, n_components, bin_size);
    (proj.into_pyarray(py).into(), expl.into_pyarray(py).into())
}

#[pyfunction]
#[pyo3(signature = (conditions, n_components=3, bin_size=10))]
fn py_demixed_pca(
    py: Python<'_>,
    conditions: Vec<Vec<PyReadonlyArray1<'_, i32>>>,
    n_components: usize,
    bin_size: usize,
) -> PyResult<ArrayPair> {
    let vecs: Vec<Vec<Vec<i32>>> = conditions
        .iter()
        .map(|cond| cond.iter().map(|t| t.as_array().to_vec()).collect())
        .collect();
    let refs: Vec<Vec<&[i32]>> = vecs
        .iter()
        .map(|cond| cond.iter().map(|v| v.as_slice()).collect())
        .collect();
    let (proj, expl) = analysis::dimensionality::demixed_pca(&refs, n_components, bin_size)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((proj.into_pyarray(py).into(), expl.into_pyarray(py).into()))
}

#[pyfunction]
#[pyo3(signature = (trains, n_factors=3, bin_size=10, n_iter=50))]
fn py_factor_analysis(
    py: Python<'_>,
    trains: Vec<PyReadonlyArray1<'_, i32>>,
    n_factors: usize,
    bin_size: usize,
    n_iter: usize,
) -> (Py<PyArray1<f64>>, Py<PyArray1<f64>>) {
    let vecs: Vec<Vec<i32>> = trains.iter().map(|t| t.as_array().to_vec()).collect();
    let refs: Vec<&[i32]> = vecs.iter().map(|v| v.as_slice()).collect();
    let (loadings, psi) =
        analysis::dimensionality::factor_analysis(&refs, n_factors, bin_size, n_iter);
    (
        loadings.into_pyarray(py).into(),
        psi.into_pyarray(py).into(),
    )
}

// Matrix-input wrappers: the caller bins and mean-centres once, so every backend
// (NumPy / Rust / Julia / Go / Mojo) shares an identical input matrix and the
// outputs agree to floating-point round-off.

#[pyfunction]
#[pyo3(signature = (mat, n_components=3))]
fn py_pca_components(
    py: Python<'_>,
    mat: PyReadonlyArray2<'_, f64>,
    n_components: usize,
) -> (Py<PyArray1<f64>>, Py<PyArray1<f64>>) {
    let shape = mat.shape();
    let data: Vec<f64> = mat.as_array().iter().copied().collect();
    let (proj, expl) =
        analysis::dimensionality::pca_from_centered(&data, shape[0], shape[1], n_components);
    (proj.into_pyarray(py).into(), expl.into_pyarray(py).into())
}

#[pyfunction]
#[pyo3(signature = (data, n_components=3))]
fn py_demixed_components(
    py: Python<'_>,
    data: numpy::PyReadonlyArray3<'_, f64>,
    n_components: usize,
) -> (Py<PyArray1<f64>>, Py<PyArray1<f64>>) {
    let shape = data.shape();
    let data: Vec<f64> = data.as_array().iter().copied().collect();
    let (proj, expl) = analysis::dimensionality::demixed_from_centered(
        &data,
        shape[0],
        shape[1],
        shape[2],
        n_components,
    );
    (proj.into_pyarray(py).into(), expl.into_pyarray(py).into())
}

#[pyfunction]
#[pyo3(signature = (mat, n_factors=3, n_iter=50))]
fn py_factor_loadings(
    py: Python<'_>,
    mat: PyReadonlyArray2<'_, f64>,
    n_factors: usize,
    n_iter: usize,
) -> (Py<PyArray1<f64>>, Py<PyArray1<f64>>) {
    let shape = mat.shape();
    let data: Vec<f64> = mat.as_array().iter().copied().collect();
    let (loadings, psi) =
        analysis::dimensionality::fa_from_centered(&data, shape[0], shape[1], n_factors, n_iter);
    (
        loadings.into_pyarray(py).into(),
        psi.into_pyarray(py).into(),
    )
}

// ── GPFA PyO3 wrappers (P0-A: spike_stats/gpfa) ─────────────────

/// Extract latent trajectories from parallel spike trains (Yu et al. 2009).
/// `seed` has no effect, because the start values are not random. `tau` is returned in ms.
#[pyfunction]
#[pyo3(signature = (trains, n_latents=3, bin_ms=20.0, dt=0.001, max_iter=50, tol=1e-4, seed=42))]
fn py_gpfa<'py>(
    py: Python<'py>,
    trains: Vec<PyReadonlyArray1<'py, i32>>,
    n_latents: usize,
    bin_ms: f64,
    dt: f64,
    max_iter: usize,
    tol: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = seed;
    let vecs: Vec<Vec<i32>> = trains.iter().map(|t| t.as_array().to_vec()).collect();
    let refs: Vec<&[i32]> = vecs.iter().map(|v| v.as_slice()).collect();
    let result = analysis::gpfa::gpfa(&refs, n_latents, bin_ms, dt, max_iter, tol)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let dict = PyDict::new(py);
    dict.set_item("trajectories", result.trajectories.into_pyarray(py))?;
    dict.set_item("C", result.c.into_pyarray(py))?;
    dict.set_item("d", result.d.into_pyarray(py))?;
    dict.set_item("R", result.r.into_pyarray(py))?;
    dict.set_item("tau", result.tau.into_pyarray(py))?;
    dict.set_item("log_likelihoods", result.log_likelihoods.into_pyarray(py))?;
    dict.set_item("n_latents", result.n_latents)?;
    dict.set_item("n_bins", result.n_bins)?;
    dict.set_item("n_neurons", result.n_neurons)?;
    Ok(dict)
}

/// Run the GPFA EM loop from a caller-supplied deterministic initialisation.
///
/// Parity contract with `sc_neurocore.analysis.spike_stats.gpfa.gpfa_em`: identical
/// inputs (the PCA init computed once in Python) produce the same trajectories,
/// parameters and exact-marginal log-likelihoods up to floating-point round-off.
/// `tau` counts bins. Arrays that do not have the stated sizes are refused.
#[pyfunction]
#[pyo3(signature = (y, n_neurons, n_bins, c0, d0, r0_diag, tau, n_latents, max_iter, tol))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_gpfa_em<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    n_neurons: usize,
    n_bins: usize,
    c0: PyReadonlyArray1<'py, f64>,
    d0: PyReadonlyArray1<'py, f64>,
    r0_diag: PyReadonlyArray1<'py, f64>,
    tau: PyReadonlyArray1<'py, f64>,
    n_latents: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<f64>,
)> {
    require(
        n_neurons.min(n_bins).min(n_latents) >= 1,
        format!("n_neurons, n_bins and n_latents must be at least 1, got {n_neurons}, {n_bins} and {n_latents}"),
    )?;
    let sizes = [
        matrix_size(n_neurons, n_bins)?,
        matrix_size(n_neurons, n_latents)?,
        n_neurons,
        n_neurons,
        n_latents,
    ];
    // A copy, so that a view such as the diagonal of a matrix is taken too.
    let given = [y, c0, d0, r0_diag, tau].map(|values| values.as_array().to_vec());
    require(
        given.each_ref().map(Vec::len) == sizes,
        format!("the arrays do not fit {n_neurons} neurons, {n_bins} bins and {n_latents} latents"),
    )?;
    let [y, c0, d0, r0_diag, tau] = given;
    let (x_post, c, d, r, log_liks) = analysis::gpfa::gpfa_em_from_init(
        &y, &c0, &d0, &r0_diag, &tau, n_neurons, n_bins, n_latents, max_iter, tol,
    );
    Ok((
        x_post.into_pyarray(py),
        c.into_pyarray(py),
        d.into_pyarray(py),
        r.into_pyarray(py),
        log_liks,
    ))
}

/// Infer the latent trajectories of new spike trains from the parameters of `py_gpfa`.
#[pyfunction]
#[pyo3(signature = (new_trains, c, d, r, tau, n_latents, bin_ms=20.0, dt=0.001))]
#[allow(clippy::too_many_arguments)]
fn py_gpfa_transform(
    py: Python<'_>,
    new_trains: Vec<PyReadonlyArray1<'_, i32>>,
    c: PyReadonlyArray1<'_, f64>,
    d: PyReadonlyArray1<'_, f64>,
    r: PyReadonlyArray1<'_, f64>,
    tau: PyReadonlyArray1<'_, f64>,
    n_latents: usize,
    bin_ms: f64,
    dt: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let vecs: Vec<Vec<i32>> = new_trains.iter().map(|t| t.as_array().to_vec()).collect();
    let refs: Vec<&[i32]> = vecs.iter().map(|v| v.as_slice()).collect();
    let [c, d, r, tau] = [c, d, r, tau].map(|values| values.as_array().to_vec());
    let proj = analysis::gpfa::gpfa_transform(&refs, &c, &d, &r, &tau, n_latents, bin_ms, dt)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(proj.into_pyarray(py).into())
}

// ── SPADE PyO3 wrappers (P0-A: spike_stats/spade) ─────────────

/// Return the spike patterns with fixed lags that repeat more often than by chance.
/// Each is a dictionary with `neurons`, `lags` in bins, `count` and `p_value`. Limits without a
/// possible result are refused.
#[pyfunction]
#[pyo3(signature = (trains, bin_ms=5.0, dt=0.001, min_support=3, max_pattern_size=5, n_surrogates=100, alpha=0.05, seed=42, max_lag=10))]
fn py_spade_detect<'py>(
    py: Python<'py>,
    trains: Vec<PyReadonlyArray1<'py, i32>>,
    bin_ms: f64,
    dt: f64,
    min_support: i64,
    max_pattern_size: i64,
    n_surrogates: i64,
    alpha: f64,
    seed: u64,
    max_lag: i64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let patterns = analysis::spade::spade_detect(
        &all_contiguous(&trains, "trains")?,
        bin_ms,
        dt,
        min_support,
        max_pattern_size,
        n_surrogates,
        alpha,
        seed,
        max_lag,
    )
    .map_err(PyValueError::new_err)?;
    let mut dicts = Vec::new();
    for pattern in patterns {
        let dict = PyDict::new(py);
        dict.set_item("neurons", pattern.neurons)?;
        dict.set_item("lags", pattern.lags)?;
        dict.set_item("count", pattern.count)?;
        dict.set_item("p_value", pattern.p_value)?;
        dicts.push(dict);
    }
    Ok(dicts)
}
