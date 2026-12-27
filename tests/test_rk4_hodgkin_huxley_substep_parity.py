# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — engine RK4 Hodgkin-Huxley sub-step parity tests

"""The engine's RK4 Hodgkin-Huxley lane, through its binding, runs the Python model's sub-steps.

``models/hodgkin_huxley.py`` advances each macro step in ``round(1 / dt)`` sub-steps, and Python
rounds a half to even. ``sc_neurocore_engine.py_rk4_neuron_simulate`` must give the same state
at a dt where 1/dt is a half-integer, where rounding away from zero would run one sub-step
more, and at a dt where truncation would run one fewer.

One macro step is compared. At these large steps explicit RK4 leaves the physical bounds within
one or two more steps, and both then refuse the candidate.
"""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from tests.engine_requirement import require_engine

ENGINE = require_engine()

_CURRENTS = np.array([10.0], dtype=np.float64)


def _python_trace(dt: float) -> tuple[np.ndarray, list[int]]:
    """Return the Python RK4 model's ``(v, m, h, n)`` after each step at ``_CURRENTS``, and its spike steps.

    Parameters
    ----------
    dt : float
        The integration step, in ms.

    Returns
    -------
    tuple[np.ndarray, list[int]]
        One row of the four states for each step, and the indices of the steps that spiked.
    """
    neuron = HodgkinHuxleyNeuron(dt=dt, integrator="rk4")
    states = []
    spikes = []
    for index, current in enumerate(_CURRENTS):
        if neuron.step(float(current)):
            spikes.append(index)
        states.append((neuron.v, neuron.m, neuron.h, neuron.n))
    return np.asarray(states), spikes


@pytest.mark.parametrize(
    "dt", [0.4, 2 / 9, 2 / 13, 0.6, 2.0], ids=["0.4", "2/9", "2/13", "0.6", "2"]
)
def test_engine_rk4_state_after_one_step_equals_the_python_model(dt: float) -> None:
    """The engine's state after one macro step equals the Python model's within 1e-9.

    Parameters
    ----------
    dt : float
        The integration step, in ms; 1/dt is a half-integer for 0.4, 2/9, 2/13 and 2.
    """
    expected, expected_spikes = _python_trace(dt)
    result = ENGINE.py_rk4_neuron_simulate("hodgkinhuxley", _CURRENTS, dt)
    got = np.column_stack([result["v"], result["m"], result["h"], result["n"]])
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-9)
    assert list(result["spikes"]) == expected_spikes
