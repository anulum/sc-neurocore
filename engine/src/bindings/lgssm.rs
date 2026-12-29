// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — LGSSM Kalman filter PyO3 binding

//! Python binding for the Linear Gaussian state-space model Kalman filter.

use ndarray::{Array1, Array2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::lgssm;

/// Register the LGSSM Kalman filter with the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_lgssm_kalman_filter, module)?)?;
    Ok(())
}

/// Give the flat row-major values of one argument the shape of a matrix.
///
/// # Errors
///
/// Names the argument when its values do not fill that shape.
fn matrix(name: &str, values: Vec<f64>, rows: usize, cols: usize) -> Result<Array2<f64>, String> {
    let given = values.len();
    Array2::from_shape_vec((rows, cols), values)
        .map_err(|_| format!("{name} holds {given} values, but its shape is ({rows}, {cols})"))
}

/// Forward Kalman filter for a Linear Gaussian State-Space Model.
///
/// Parity contract with `sc_neurocore.world_model.predictive_model.KalmanFilter`:
/// for the same model parameters and observation sequence, the
/// returned (means, covariances, log_likelihood) must agree with
/// the Python implementation to within float64 round-off.
///
/// All matrices are passed as flat row-major Vec<f64>; the caller
/// supplies their shapes explicitly. Returns a dict with keys:
///   - "means": Vec<Vec<f64>> shape (T, d)
///   - "covariances": Vec<Vec<Vec<f64>>> shape (T, d, d)
///   - "pred_means": Vec<Vec<f64>> shape (T, d)
///   - "pred_covariances": Vec<Vec<Vec<f64>>> shape (T, d, d)
///   - "log_likelihood": f64
///   - "backend": "rust"
///
/// Raises `ValueError` when an argument does not hold as many values as the
/// given sizes ask for, or when the model observes nothing or has no state.
#[pyfunction]
#[pyo3(signature = (
    obs_flat, controls_flat, t_len, p_dim, m_dim,
    a_flat, b_flat, c_flat, d_flat, q_flat, r_flat,
    mu_0, sigma_0_flat, d_dim,
))]
#[allow(clippy::too_many_arguments)]
fn py_lgssm_kalman_filter<'py>(
    py: Python<'py>,
    obs_flat: Vec<f64>,
    controls_flat: Vec<f64>,
    t_len: usize,
    p_dim: usize,
    m_dim: usize,
    a_flat: Vec<f64>,
    b_flat: Vec<f64>,
    c_flat: Vec<f64>,
    d_flat: Vec<f64>,
    q_flat: Vec<f64>,
    r_flat: Vec<f64>,
    mu_0: Vec<f64>,
    sigma_0_flat: Vec<f64>,
    d_dim: usize,
) -> PyResult<Py<PyAny>> {
    if p_dim == 0 || d_dim == 0 {
        return Err(PyValueError::new_err("p_dim and d_dim must be positive"));
    }
    if mu_0.len() != d_dim {
        return Err(PyValueError::new_err(format!(
            "mu_0 holds {} values, but d_dim is {d_dim}",
            mu_0.len()
        )));
    }
    let shaped = |name: &str, values: Vec<f64>, rows: usize, cols: usize| {
        matrix(name, values, rows, cols).map_err(PyValueError::new_err)
    };
    let obs = shaped("obs_flat", obs_flat, t_len, p_dim)?;
    let controls = shaped("controls_flat", controls_flat, t_len, m_dim)?;
    let a = shaped("a_flat", a_flat, d_dim, d_dim)?;
    let b = shaped("b_flat", b_flat, d_dim, m_dim)?;
    let c = shaped("c_flat", c_flat, p_dim, d_dim)?;
    let d = shaped("d_flat", d_flat, p_dim, m_dim)?;
    let q = shaped("q_flat", q_flat, d_dim, d_dim)?;
    let r = shaped("r_flat", r_flat, p_dim, p_dim)?;
    let mu_0_arr = Array1::from(mu_0);
    let sigma_0 = shaped("sigma_0_flat", sigma_0_flat, d_dim, d_dim)?;

    let result = lgssm::kalman_filter(
        obs.view(),
        controls.view(),
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        q.view(),
        r.view(),
        mu_0_arr.view(),
        sigma_0.view(),
    );

    // Convert to Python-friendly nested Vec
    let means: Vec<Vec<f64>> = (0..t_len)
        .map(|t| (0..d_dim).map(|i| result.means[(t, i)]).collect())
        .collect();
    let covs: Vec<Vec<Vec<f64>>> = (0..t_len)
        .map(|t| {
            (0..d_dim)
                .map(|i| (0..d_dim).map(|j| result.covariances[(t, i, j)]).collect())
                .collect()
        })
        .collect();
    let pred_means: Vec<Vec<f64>> = (0..t_len)
        .map(|t| (0..d_dim).map(|i| result.pred_means[(t, i)]).collect())
        .collect();
    let pred_covs: Vec<Vec<Vec<f64>>> = (0..t_len)
        .map(|t| {
            (0..d_dim)
                .map(|i| {
                    (0..d_dim)
                        .map(|j| result.pred_covariances[(t, i, j)])
                        .collect()
                })
                .collect()
        })
        .collect();

    let dict = PyDict::new(py);
    dict.set_item("means", means)?;
    dict.set_item("covariances", covs)?;
    dict.set_item("pred_means", pred_means)?;
    dict.set_item("pred_covariances", pred_covs)?;
    dict.set_item("log_likelihood", result.log_likelihood)?;
    dict.set_item("backend", "rust")?;
    Ok(dict.into_any().unbind())
}
