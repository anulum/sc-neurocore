# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — LGSSM engine-binding contracts

"""Installed-extension contracts for the LGSSM Kalman-filter binding."""

from __future__ import annotations

import importlib
import sys
from typing import Any, cast

import numpy as np
import pytest

from tests.engine_requirement import require_engine

require_engine()
import sc_neurocore_engine as engine
from sc_neurocore.world_model.predictive_model import KalmanFilter, LinearGaussianSSM

extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")


#: Two observations of one state, with one control input.
ARGUMENTS: dict[str, Any] = {
    "obs_flat": [1.0, 2.0],
    "controls_flat": [0.0, 0.0],
    "t_len": 2,
    "p_dim": 1,
    "m_dim": 1,
    "a_flat": [1.0],
    "b_flat": [0.0],
    "c_flat": [1.0],
    "d_flat": [0.0],
    "q_flat": [0.1],
    "r_flat": [0.2],
    "mu_0": [0.0],
    "sigma_0_flat": [1.0],
    "d_dim": 1,
}


def _direct() -> dict[str, Any]:
    """Return the answer of the engine to :data:`ARGUMENTS`."""
    return cast(dict[str, Any], extension.py_lgssm_kalman_filter(**ARGUMENTS))


@pytest.mark.parametrize("change", [-1, 1])
@pytest.mark.parametrize("name", sorted(n for n, v in ARGUMENTS.items() if isinstance(v, list)))
def test_an_argument_with_another_number_of_values_is_a_value_error(name: str, change: int) -> None:
    """The caller reads which argument does not fit its sizes, as an ordinary exception."""
    values = ARGUMENTS[name][:-1] if change < 0 else [*ARGUMENTS[name], 0.0]
    shape = "but d_dim is 1" if name == "mu_0" else r"but its shape is \([12], 1\)"
    with pytest.raises(ValueError, match=f"^{name} holds {len(values)} values, {shape}$"):
        extension.py_lgssm_kalman_filter(**{**ARGUMENTS, name: values})


@pytest.mark.parametrize(("size", "empty"), [("p_dim", "obs_flat"), ("d_dim", "mu_0")])
def test_a_model_without_observations_or_states_is_a_value_error(size: str, empty: str) -> None:
    """A size of zero would leave the length of the series, and so the memory, without a bound."""
    with pytest.raises(ValueError, match="^p_dim and d_dim must be positive$"):
        extension.py_lgssm_kalman_filter(**{**ARGUMENTS, size: 0, empty: [], "t_len": 2**60})


def test_exported_name_signature_and_identity_are_stable() -> None:
    """The package loads the function that the engine exports under this name and signature."""
    function = extension.py_lgssm_kalman_filter

    assert function.__name__ == "py_lgssm_kalman_filter"
    assert function.__module__ == "sc_neurocore_engine.sc_neurocore_engine"
    assert function.__text_signature__ == (
        "(obs_flat, controls_flat, t_len, p_dim, m_dim, a_flat, b_flat, "
        "c_flat, d_flat, q_flat, r_flat, mu_0, sigma_0_flat, d_dim)"
    )
    assert engine.py_lgssm_kalman_filter is function
    assert "py_lgssm_kalman_filter" in engine.__all__


def test_rectangular_controls_are_read_row_by_row() -> None:
    """Independent control pulses select each column of a two-state input matrix."""
    model = LinearGaussianSSM(
        A=np.zeros((2, 2)),
        B=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        C=np.eye(2),
        D=np.zeros((2, 3)),
        Q=np.eye(2),
        R=np.eye(2),
        mu_0=np.zeros(2),
        Sigma_0=np.eye(2),
    )
    controls = np.eye(4, 3)
    expected = [[0.0, 0.0], [1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    observations = np.array(expected)
    answer = engine.py_lgssm_kalman_filter(
        obs_flat=observations.ravel().tolist(),
        controls_flat=controls.ravel().tolist(),
        t_len=4,
        p_dim=2,
        m_dim=3,
        a_flat=model.A.ravel().tolist(),
        b_flat=model.B.ravel().tolist(),
        c_flat=model.C.ravel().tolist(),
        d_flat=model.D.ravel().tolist(),
        q_flat=model.Q.ravel().tolist(),
        r_flat=model.R.ravel().tolist(),
        mu_0=model.mu_0.tolist(),
        sigma_0_flat=model.Sigma_0.ravel().tolist(),
        d_dim=2,
    )
    assert answer["pred_means"] == expected
    assert answer["means"] == expected
    dispatched = KalmanFilter(model).filter(observations, controls, backend="rust")
    np.testing.assert_array_equal(dispatched.pred_means, expected)
    np.testing.assert_array_equal(dispatched.means, expected)
    np.testing.assert_allclose(dispatched.log_likelihood, answer["log_likelihood"], atol=1e-12)


@pytest.mark.parametrize("length", [0, 3, 5])
def test_process_covariance_must_fill_the_state_square(length: int) -> None:
    """A two-state process needs four entries, even for a diagonal covariance."""
    arguments = {
        **ARGUMENTS,
        "d_dim": 2,
        "mu_0": [0.0, 0.0],
        "a_flat": [1.0, 0.0, 0.0, 1.0],
        "b_flat": [1.0, 0.0],
        "c_flat": [0.0, 1.0],
        "q_flat": [0.1] * length,
        "sigma_0_flat": [1.0, 0.0, 0.0, 1.0],
    }
    with pytest.raises(
        ValueError, match=rf"^q_flat holds {length} values, but its shape is \(2, 2\)$"
    ):
        engine.py_lgssm_kalman_filter(**arguments)


def test_overflowing_observation_shape_is_a_value_error() -> None:
    """A size product outside the address space still names the mismatched input."""
    rows = 2 * sys.maxsize + 1
    message = rf"^obs_flat holds 2 values, but its shape is \({rows}, 2\)$"
    with pytest.raises(ValueError, match=message):
        engine.py_lgssm_kalman_filter(**{**ARGUMENTS, "t_len": rows, "p_dim": 2})


def test_scalar_filter_mapping_is_exact() -> None:
    """The moments and the likelihood of two observations are these numbers."""
    assert _direct() == {
        "means": [[0.8333333333333335], [1.5]],
        "covariances": [
            [[0.16666666666666669]],
            [[0.1142857142857143]],
        ],
        "pred_means": [[0.0], [0.8333333333333335]],
        "pred_covariances": [[[1.0]], [[0.2666666666666667]]],
        "log_likelihood": -3.422967818782874,
        "backend": "rust",
    }


def test_production_rust_dispatcher_matches_python_filter() -> None:
    """A filter asked for Rust gives the numbers of the Python path."""
    model = LinearGaussianSSM(
        A=np.array([[0.8]]),
        B=np.array([[0.3]]),
        C=np.array([[1.1]]),
        D=np.array([[0.2]]),
        Q=np.array([[0.04]]),
        R=np.array([[0.06]]),
        mu_0=np.array([0.1]),
        Sigma_0=np.array([[0.4]]),
    )
    controls = np.linspace(-0.2, 0.3, 32, dtype=np.float64)[:, None]
    observations = np.cos(np.arange(32, dtype=np.float64) / 7.0)[:, None]

    rust = KalmanFilter(model).filter(observations, controls, backend="rust")
    python = KalmanFilter(model).filter(observations, controls, backend="python")

    np.testing.assert_allclose(rust.means, python.means, atol=1e-12)
    np.testing.assert_allclose(rust.covariances, python.covariances, atol=1e-12)
    np.testing.assert_allclose(rust.pred_means, python.pred_means, atol=1e-12)
    np.testing.assert_allclose(
        rust.pred_covariances,
        python.pred_covariances,
        atol=1e-12,
    )
    assert rust.log_likelihood == pytest.approx(python.log_likelihood, abs=1e-12)
