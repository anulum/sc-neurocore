// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Causality array shapes and VAR worker admission

//! Serial Granger and parallel VAR boundary contracts.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::arrays::{contiguous, matrix_size, readonly};
use crate::{analysis::causality, runtime_control_binding::ensure_parallel_runtime};

/// Register the five causality functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_pairwise_granger_causality, module)?)?;
    module.add_function(wrap_pyfunction!(py_conditional_granger_causality, module)?)?;
    module.add_function(wrap_pyfunction!(py_spectral_granger_causality, module)?)?;
    module.add_function(wrap_pyfunction!(py_partial_directed_coherence, module)?)?;
    module.add_function(wrap_pyfunction!(py_directed_transfer_function, module)?)?;
    Ok(())
}

fn positive(value: usize, name: &str) -> PyResult<()> {
    if value == 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a positive integer"
        )));
    }
    Ok(())
}

/// The number of bins of a train. One that is shorter than a bin counts as one.
fn bins(length: usize, bin_size: usize) -> usize {
    (length / bin_size).max(1)
}

/// Whether there are more bins than unknowns: one per past bin of each series, and the constant.
fn serial_fit(lengths: &[usize], bin_size: usize, order: usize, series: usize) -> PyResult<bool> {
    positive(bin_size, "bin_size")?;
    positive(order, "order")?;
    let n = bins(lengths.iter().copied().min().unwrap_or(0), bin_size);
    let columns = order.saturating_mul(series).saturating_add(1);
    if n.saturating_sub(order) <= columns {
        return Ok(false);
    }
    matrix_size(n - order, columns)?;
    matrix_size(columns, columns)?;
    Ok(true)
}

/// Return serial pairwise Granger causality for contiguous int32 trains.
/// No more common bins than coefficients return zero. A bin size and an order of zero are refused.
#[pyfunction]
#[pyo3(signature = (source, target, bin_size=10, order=5))]
fn py_pairwise_granger_causality(
    source: &Bound<'_, PyArray1<i32>>,
    target: &Bound<'_, PyArray1<i32>>,
    bin_size: usize,
    order: usize,
) -> PyResult<f64> {
    let source = readonly(source, "source")?;
    let target = readonly(target, "target")?;
    let s = contiguous(&source, "source")?;
    let t = contiguous(&target, "target")?;
    if !serial_fit(&[s.len(), t.len()], bin_size, order, 2)? {
        return Ok(0.0);
    }
    Ok(causality::pairwise_granger_causality(s, t, bin_size, order))
}

/// Return serial conditional Granger causality for contiguous int32 trains.
/// The past of the condition stands in both regressions; otherwise as the pairwise form.
#[pyfunction]
#[pyo3(signature = (source, target, condition, bin_size=10, order=5))]
fn py_conditional_granger_causality(
    source: &Bound<'_, PyArray1<i32>>,
    target: &Bound<'_, PyArray1<i32>>,
    condition: &Bound<'_, PyArray1<i32>>,
    bin_size: usize,
    order: usize,
) -> PyResult<f64> {
    let source = readonly(source, "source")?;
    let target = readonly(target, "target")?;
    let condition = readonly(condition, "condition")?;
    let s = contiguous(&source, "source")?;
    let t = contiguous(&target, "target")?;
    let c = contiguous(&condition, "condition")?;
    if !serial_fit(&[s.len(), t.len(), c.len()], bin_size, order, 3)? {
        return Ok(0.0);
    }
    Ok(causality::conditional_granger_causality(
        s, t, c, bin_size, order,
    ))
}

type SpectralKernel = fn(&[&[i32]], usize, usize, usize) -> (Vec<f64>, usize);

fn spectral(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
    order: usize,
    n_freqs: usize,
    kernel: SpectralKernel,
) -> PyResult<(Py<PyArray1<f64>>, usize, usize)> {
    let trains: Vec<_> = trains
        .iter()
        .map(|train| readonly(train, "trains"))
        .collect::<PyResult<_>>()?;
    let refs: Vec<_> = trains
        .iter()
        .map(|train| contiguous(train, "trains"))
        .collect::<PyResult<_>>()?;
    positive(bin_size, "bin_size")?;
    positive(order, "order")?;
    positive(n_freqs, "n_freqs")?;
    let d = refs.len();
    let Some(first) = refs.first() else {
        return Err(PyValueError::new_err(
            "trains must contain at least one spike train",
        ));
    };
    let t = bins(first.len(), bin_size);
    if refs.iter().any(|train| bins(train.len(), bin_size) != t) {
        return Err(PyValueError::new_err(
            "all trains must have the same number of bins",
        ));
    }
    let square = matrix_size(d, d)?;
    matrix_size(square, n_freqs)?;
    matrix_size(square, 2)?;
    matrix_size(square, order)?;
    if t > order.saturating_add(1) {
        // One column per past bin of each train, and the constant.
        let columns = matrix_size(order, d)? + 1;
        matrix_size(columns, columns)?;
        matrix_size(columns, t - order)?;
        matrix_size(d, t - order)?;
        ensure_parallel_runtime()?;
    }
    let (output, size) = kernel(&refs, bin_size, order, n_freqs);
    Ok((output.into_pyarray(py).into(), size, n_freqs))
}

/// Return flat spectral Granger values in target-by-source-by-frequency order.
/// Every pair has a model of its own; the frequencies run from 0 to half a cycle per bin.
/// All trains need the same number of bins; too few of them for a fit give 0.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=10, order=5, n_freqs=64))]
fn py_spectral_granger_causality(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, usize)> {
    spectral(
        py,
        trains,
        bin_size,
        order,
        n_freqs,
        causality::spectral_granger_causality,
    )
}

/// Return flat partial directed coherence in target-by-source-by-frequency order.
/// All trains need the same number of bins; too few of them for a fit give 1 on the diagonal.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=10, order=5, n_freqs=64))]
fn py_partial_directed_coherence(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, usize)> {
    spectral(
        py,
        trains,
        bin_size,
        order,
        n_freqs,
        causality::partial_directed_coherence,
    )
}

/// Return flat directed transfer values in target-by-source-by-frequency order.
/// All trains need the same number of bins; too few of them for a fit give 1 on the diagonal.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=10, order=5, n_freqs=64))]
fn py_directed_transfer_function(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, usize)> {
    spectral(
        py,
        trains,
        bin_size,
        order,
        n_freqs,
        causality::directed_transfer_function,
    )
}
