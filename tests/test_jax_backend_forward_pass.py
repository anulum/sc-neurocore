# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — JAX multilayer forward-pass contracts

"""Verify multilayer output shapes and forward-pass validation."""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.jax_backend_support import jax_forward_pass, to_host


def test_jax_forward_pass_returns_layer_spikes_and_final_voltage() -> None:
    """Spikes come for each step, sample and neuron; voltages for the last layer."""
    x = np.array([[0.5, 0.25], [0.0, 1.0]], dtype=np.float64)
    weights = [
        np.array([[0.6, 0.1], [0.2, 0.4]], dtype=np.float64),
        np.array([[0.5, 0.3]], dtype=np.float64),
    ]
    all_spikes, final_v = jax_forward_pass(weights, x, n_steps=3)
    assert len(all_spikes) == 2
    assert to_host(all_spikes[0]).shape == (3, 2, 2)
    assert to_host(all_spikes[1]).shape == (3, 2, 1)
    assert to_host(final_v).shape == (2, 1)


@pytest.mark.parametrize(
    ("v_rest", "v_reset"), [(0.0, 0.0), (0.0, -1.0), (0.0, 0.5), (-0.5, 0.0), (0.3, -0.4)]
)
def test_jax_forward_pass_leaks_to_rest_and_resets_after_a_spike(
    v_rest: float, v_reset: float
) -> None:
    """Two layers follow the equation of the neuron, written out with NumPy."""
    rng = np.random.default_rng(11)
    signal = rng.uniform(0.0, 1.0, (4, 3))
    weights = [rng.uniform(-0.2, 0.7, (5, 3)), rng.uniform(-0.2, 0.9, (2, 5))]
    all_spikes, final_v = jax_forward_pass(
        weights, signal, 7, v_rest=v_rest, v_reset=v_reset, v_threshold=0.8, alpha=0.85
    )
    for matrix, given in zip(weights, all_spikes, strict=True):
        v = np.full((4, len(matrix)), v_rest)
        fired = np.zeros((7, *v.shape))
        for step in range(7):
            v = v_rest + 0.85 * (v - v_rest) + signal @ matrix.T
            fired[step] = v >= 0.8
            v = np.where(v >= 0.8, v_reset, v)
        assert np.array_equal(to_host(given), fired)
        assert 0 < fired.sum() < fired.size
        signal = fired.mean(axis=0)
    np.testing.assert_allclose(to_host(final_v), v, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("weights", "x", "kwargs", "match"),
    [
        ([], np.ones((1, 2), dtype=np.float64), {}, "weights"),
        (
            [np.ones((1, 2), dtype=np.float64)],
            np.ones((1, 2), dtype=np.float64),
            {"n_steps": 0},
            "n_steps",
        ),
        ([np.ones((1, 2), dtype=np.float64)], np.ones(2, dtype=np.float64), {}, "2-D"),
        (
            [np.ones((1, 3), dtype=np.float64)],
            np.ones((1, 2), dtype=np.float64),
            {},
            "input dimension",
        ),
        ([np.ones((1, 2))], np.ones((0, 2)), {}, "x must not have empty dimensions"),
        ([np.ones(2)], np.ones((1, 2)), {}, "must be 2-D, got 1-D"),
        ([np.ones((0, 2))], np.ones((1, 2)), {}, "must not have empty dimensions"),
        (
            [np.ones((1, 2), dtype=np.float64)],
            np.array([[np.nan, 0.0]], dtype=np.float64),
            {},
            "finite",
        ),
        (
            [np.ones((1, 2), dtype=np.float64)],
            np.ones((1, 2), dtype=np.float64),
            {"alpha": 0.0},
            "alpha",
        ),
    ],
)
def test_jax_forward_pass_rejects_invalid_contracts(
    weights: Any, x: Any, kwargs: dict[str, Any], match: str
) -> None:
    """The refusal names the argument."""
    params: dict[str, Any] = {
        "n_steps": 2,
        "v_rest": 0.0,
        "v_reset": 0.0,
        "v_threshold": 1.0,
        "alpha": 0.9,
    }
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        jax_forward_pass(weights, x, **params)
