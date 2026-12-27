# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the two-state chaotic map
"""The lanes of the two-state chaotic map agree in their results and in what they refuse."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.accel import sc_chaotic_map
from sc_neurocore.neurons.models import SCChaoticMapNeuron

_BACKENDS = ("rust", "julia", "go", "mojo")


def _drive() -> np.ndarray:
    index = np.arange(512, dtype=np.float64)
    return 0.15 * np.sin(index * 0.037) - 0.05 * np.cos(index * 0.011)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_complete_trace_parity(backend: str) -> None:
    """Every lane gives the states, events and final values of the Python model."""
    if not sc_chaotic_map.backend_available(backend):
        pytest.skip(f"{backend} SC chaotic-map backend unavailable")
    expected = sc_chaotic_map.simulate_sc_chaotic_map(0.4, -0.2, current=_drive(), backend="python")
    observed = sc_chaotic_map.simulate_sc_chaotic_map(0.4, -0.2, current=_drive(), backend=backend)
    tolerance = sc_chaotic_map.PARITY_ATOL[backend]
    for key in ("x", "y"):
        np.testing.assert_allclose(observed[key], expected[key], rtol=0.0, atol=tolerance)
    np.testing.assert_array_equal(observed["spikes"], expected["spikes"])
    assert observed["spike_count"] == expected["spike_count"]
    assert observed["x_final"] == pytest.approx(expected["x_final"], abs=tolerance)
    assert observed["y_final"] == pytest.approx(expected["y_final"], abs=tolerance)


@pytest.mark.parametrize("backend", ("python", *_BACKENDS))
def test_a_state_beyond_the_floating_point_range_is_no_wrong_argument(backend: str) -> None:
    """Every lane tells the caller by the type of the error which of the two it was."""
    if not sc_chaotic_map.backend_available(backend):
        pytest.skip(f"{backend} SC chaotic-map backend unavailable")
    unit = SCChaoticMapNeuron(x=10.0, k_f=1.0e308)
    with pytest.raises(FloatingPointError, match="candidate"):
        unit.simulate([0.0], backend=backend)
    assert (unit.x, unit.y) == (10.0, 0.0)
    with pytest.raises(ValueError, match="current must"):
        unit.simulate([float("nan")], backend=backend)


def test_model_batch_commits_final_state() -> None:
    """The unit takes over the final state of its batch."""
    neuron = SCChaoticMapNeuron(x=0.4, y=-0.2)
    result = neuron.simulate([0.1, 0.1], backend="python")
    assert result["spike_count"] == 1
    assert (neuron.x, neuron.y) == (result["x_final"], result["y_final"])


def test_empty_receipt_preserves_initial_state() -> None:
    """No step keeps the state."""
    result = sc_chaotic_map.simulate_sc_chaotic_map(0.4, -0.2, current=[], backend="python")
    assert result["x_final"] == 0.4
    assert result["y_final"] == -0.2
    assert result["spike_count"] == 0


def test_result_guard_rejects_level_events() -> None:
    """An event of this map is an upward crossing; a result that counts levels is refused."""
    result = sc_chaotic_map.simulate_sc_chaotic_map(0.4, -0.2, current=[0.1, 0.1], backend="python")
    forged: dict[str, object] = dict(result)
    forged["spikes"] = np.array([1.0, 1.0])
    forged["spike_count"] = 2
    with pytest.raises(FloatingPointError, match="upward-crossing"):
        sc_chaotic_map.normalise_result(
            forged, n_steps=2, initial_x=0.4, initial_y=-0.2, threshold=0.5
        )
