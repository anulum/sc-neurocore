// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Covariance matrix array and worker contracts

//! Covariance of spike counts with checked output allocation.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::arrays::{contiguous, matrix_size, readonly};
use crate::runtime_control_binding::ensure_parallel_runtime;
use crate::{analysis::correlation, fixed_point_lif_binding::array_allocation::zeros_2d};

/// Register both covariance entry points.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_covariance_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(py_spike_count_covariance, module)?)?;
    Ok(())
}

fn covariance(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let borrowed: Vec<_> = trains
        .iter()
        .map(|t| readonly(t, "trains"))
        .collect::<PyResult<_>>()?;
    let refs: Vec<_> = borrowed
        .iter()
        .map(|t| contiguous(t, "trains"))
        .collect::<PyResult<_>>()?;
    let n = refs.len();
    matrix_size(n, n)?;
    let output = zeros_2d::<f64>(py, n, n)?;
    if n > 1 {
        ensure_parallel_runtime()?;
    }
    let rows = correlation::covariance_matrix(&refs, bin_size).map_err(PyValueError::new_err)?;
    let mut writer = output.try_readwrite()?;
    let target = writer.as_slice_mut()?;
    for (destination, row) in target.chunks_exact_mut(n).zip(rows.iter()) {
        destination.copy_from_slice(row);
    }
    drop(writer);
    Ok(output.unbind())
}

/// Return the sample covariance of the spike counts of contiguous int32 trains.
/// No trains, and one shorter than two bins, are refused; one train needs no workers.
/// Allocate the final NumPy matrix fallibly before admitting multiple-row workers.
#[pyfunction]
#[pyo3(signature = (trains, bin_size=10))]
fn py_covariance_matrix(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    bin_size: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    covariance(py, trains, bin_size)
}

/// Return the sample covariance of the spike counts in windows of `window` steps.
/// It refuses and allocates as `py_covariance_matrix` does.
#[pyfunction]
#[pyo3(signature = (trains, window=50))]
fn py_spike_count_covariance(
    py: Python<'_>,
    trains: Vec<Bound<'_, PyArray1<i32>>>,
    window: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    covariance(py, trains, window)
}
