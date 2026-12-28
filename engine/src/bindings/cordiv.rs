// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — CORDIV PyO3 bindings

//! Python bindings for CORDIV stochastic division and stream-length planning.

use std::ffi::CString;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;

use crate::cordiv::{adaptive_length_hoeffding, hoeffding_bits};

/// Register CORDIV and adaptive stream-length functions with the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_cordiv, module)?)?;
    module.add_function(wrap_pyfunction!(py_adaptive_length, module)?)?;
    Ok(())
}

/// Divide two byte-encoded stochastic bitstreams with the CORDIV recurrence.
#[pyfunction]
fn py_cordiv(
    py: Python<'_>,
    numerator: PyReadonlyArray1<'_, u8>,
    denominator: PyReadonlyArray1<'_, u8>,
) -> PyResult<Py<PyArray1<u8>>> {
    let numerator = numerator.as_slice()?;
    let denominator = denominator.as_slice()?;
    let quotient = crate::cordiv::cordiv(numerator, denominator);
    Ok(quotient.into_pyarray(py).into())
}

/// Compute a power-of-two stream length from the Hoeffding bound.
///
/// The length is at least 64 and at most 65,536. When the bound needs more bits, a
/// `RuntimeWarning` names the error that 65,536 bits keep. An epsilon that is not finite and
/// above zero and a confidence outside (0, 1) raise a `ValueError`.
#[pyfunction]
fn py_adaptive_length(py: Python<'_>, epsilon: f64, confidence: f64) -> PyResult<usize> {
    if !(epsilon.is_finite() && epsilon > 0.0) {
        let problem = format!("epsilon must be finite and positive, got {epsilon:?}");
        return Err(PyValueError::new_err(problem));
    }
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(PyValueError::new_err("confidence must be in (0.0, 1.0)"));
    }
    let length = adaptive_length_hoeffding(epsilon, confidence);
    if hoeffding_bits(epsilon, confidence) > length as f64 {
        let kept = hoeffding_bits(1.0, confidence).sqrt() / (length as f64).sqrt();
        let text = CString::new(format!(
            "{length} bits are too few for the epsilon that is asked for: the hoeffding bound \
             with {length} bits is {kept:.5}"
        ))?;
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &text, 1)?;
    }
    Ok(length)
}
