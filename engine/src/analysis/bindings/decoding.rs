// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Population and statistical decoding binding contracts

//! Checked population decoding arrays and admission of actual parallel work.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::arrays::{contiguous, matrix_size, readonly, require_prefix};
use crate::{analysis::decoding, runtime_control_binding::ensure_parallel_runtime};

/// Register the five existing population and statistical decoder functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_population_vector_decode, module)?)?;
    module.add_function(wrap_pyfunction!(py_bayesian_decode, module)?)?;
    module.add_function(wrap_pyfunction!(py_maximum_likelihood_decode, module)?)?;
    module.add_function(wrap_pyfunction!(py_linear_discriminant_decode, module)?)?;
    module.add_function(wrap_pyfunction!(py_naive_bayes_decode, module)?)?;
    Ok(())
}

/// Decode radians from contiguous int32 spike trains and float64 directions.
/// `baseline` holds the expected float64 count of every train in one window. Every train
/// needs its direction and its baseline, and a window one step or more. Workers start only
/// for complete windows of the shortest train.
#[pyfunction]
#[pyo3(signature = (trains, preferred_directions, window=50, baseline=None))]
fn py_population_vector_decode(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    preferred_directions: &Bound<'_, PyArray1<f64>>,
    window: usize,
    baseline: Option<Bound<'_, PyArray1<f64>>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let trains: Vec<_> = trains
        .iter()
        .map(|train| readonly(train, "trains"))
        .collect::<PyResult<_>>()?;
    let refs: Vec<_> = trains
        .iter()
        .map(|train| contiguous(train, "trains"))
        .collect::<PyResult<_>>()?;
    let directions = readonly(preferred_directions, "preferred_directions")?;
    let directions = contiguous(&directions, "preferred_directions")?;
    let baseline = baseline
        .as_ref()
        .map(|b| readonly(b, "baseline"))
        .transpose()?;
    let baseline = baseline
        .as_ref()
        .map(|b| contiguous(b, "baseline"))
        .transpose()?;
    let windows = decoding::complete_windows(&refs, directions, window, baseline)
        .map_err(PyValueError::new_err)?;
    if windows > 0 {
        ensure_parallel_runtime()?;
    }
    let angles = decoding::population_vector_decode(&refs, directions, window, baseline)
        .map_err(PyValueError::new_err)?;
    Ok(angles.into_pyarray(py).into())
}

fn admit_rates(
    counts: &[f64],
    rates: &[f64],
    stimuli: usize,
    neurons: usize,
    prior: Option<&[f64]>,
) -> PyResult<()> {
    if stimuli == 0 {
        return Err(PyValueError::new_err(
            "the tuning table must hold at least one stimulus",
        ));
    }
    let size = matrix_size(stimuli, neurons)?;
    require_prefix(counts, neurons, "spike_counts")?;
    require_prefix(rates, size, "tuning_rates")?;
    if let Some(prior) = prior {
        require_prefix(prior, stimuli, "prior")?;
    }
    ensure_parallel_runtime()
}

/// Decode a MAP stimulus from float64 counts and row-major expected counts.
/// Used prefixes contain `n_neurons` and `n_stimuli * n_neurons` elements.
/// A prior holds a probability for every stimulus; without one all are the same.
/// At least one stimulus is needed; inputs remain unchanged.
#[pyfunction]
#[pyo3(signature = (spike_counts, tuning_rates, n_stimuli, n_neurons, prior=None))]
fn py_bayesian_decode(
    spike_counts: &Bound<'_, PyArray1<f64>>,
    tuning_rates: &Bound<'_, PyArray1<f64>>,
    n_stimuli: usize,
    n_neurons: usize,
    prior: Option<Bound<'_, PyArray1<f64>>>,
) -> PyResult<usize> {
    let counts = readonly(spike_counts, "spike_counts")?;
    let rates = readonly(tuning_rates, "tuning_rates")?;
    let prior = prior.as_ref().map(|p| readonly(p, "prior")).transpose()?;
    let counts = contiguous(&counts, "spike_counts")?;
    let rates = contiguous(&rates, "tuning_rates")?;
    let prior = prior.as_ref().map(|p| contiguous(p, "prior")).transpose()?;
    admit_rates(counts, rates, n_stimuli, n_neurons, prior)?;
    Ok(decoding::bayesian_decode(
        counts,
        rates,
        n_stimuli,
        n_neurons,
        prior.unwrap_or(&[]),
    ))
}

/// Decode maximum likelihood using the Bayesian kernel's uniform-prior path.
/// Validate contiguous float64 buffers and their used prefixes before workers.
/// At least one stimulus is needed; elements beyond the used prefixes are ignored.
#[pyfunction]
fn py_maximum_likelihood_decode(
    spike_counts: &Bound<'_, PyArray1<f64>>,
    tuning_rates: &Bound<'_, PyArray1<f64>>,
    n_stimuli: usize,
    n_neurons: usize,
) -> PyResult<usize> {
    let counts = readonly(spike_counts, "spike_counts")?;
    let rates = readonly(tuning_rates, "tuning_rates")?;
    let counts = contiguous(&counts, "spike_counts")?;
    let rates = contiguous(&rates, "tuning_rates")?;
    admit_rates(counts, rates, n_stimuli, n_neurons, None)?;
    Ok(decoding::maximum_likelihood_decode(
        counts, rates, n_stimuli, n_neurons,
    ))
}

/// Return a linear discriminant class for flat float64 features and int64 labels.
/// Without samples it is zero; a sole used class returns its label without
/// reading feature prefixes or starting workers. Multi-class input and scatter
/// sizes are checked before workers; extra feature and label tails are ignored.
/// A common covariance that is not positive definite is refused.
#[pyfunction]
fn py_linear_discriminant_decode(
    train_data: &Bound<'_, PyArray1<f64>>,
    n_samples: usize,
    n_features: usize,
    labels: &Bound<'_, PyArray1<i64>>,
    test_point: &Bound<'_, PyArray1<f64>>,
) -> PyResult<i64> {
    let data = readonly(train_data, "train_data")?;
    let labels = readonly(labels, "labels")?;
    let point = readonly(test_point, "test_point")?;
    let data = contiguous(&data, "train_data")?;
    let labels = contiguous(&labels, "labels")?;
    let point = contiguous(&point, "test_point")?;
    if n_samples == 0 {
        return Ok(0);
    }
    require_prefix(labels, n_samples, "labels")?;
    if labels[..n_samples].iter().all(|&label| label == labels[0]) {
        return Ok(labels[0]);
    }
    require_prefix(data, matrix_size(n_samples, n_features)?, "train_data")?;
    require_prefix(point, n_features, "test_point")?;
    matrix_size(n_features, n_features)?;
    ensure_parallel_runtime()?;
    decoding::linear_discriminant_decode(data, n_samples, n_features, labels, point)
        .map_err(PyValueError::new_err)
}

/// Return a Gaussian naive Bayes class from contiguous features and int64 labels.
/// Validate every used prefix before the original serial computation.
/// Without samples it is zero. No workers are needed.
#[pyfunction]
fn py_naive_bayes_decode(
    train_data: &Bound<'_, PyArray1<f64>>,
    n_samples: usize,
    n_features: usize,
    labels: &Bound<'_, PyArray1<i64>>,
    test_point: &Bound<'_, PyArray1<f64>>,
) -> PyResult<i64> {
    let data = readonly(train_data, "train_data")?;
    let labels = readonly(labels, "labels")?;
    let point = readonly(test_point, "test_point")?;
    let data = contiguous(&data, "train_data")?;
    let labels = contiguous(&labels, "labels")?;
    let point = contiguous(&point, "test_point")?;
    if n_samples == 0 {
        return Ok(0);
    }
    require_prefix(labels, n_samples, "labels")?;
    require_prefix(data, matrix_size(n_samples, n_features)?, "train_data")?;
    require_prefix(point, n_features, "test_point")?;
    Ok(decoding::naive_bayes_decode(
        data, n_samples, n_features, labels, point,
    ))
}
