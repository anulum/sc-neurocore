# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the membrane equation of the spiking ODE layer

"""The leaky integrate-and-fire equation of the spiking ODE layer."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.spike_ode import ODELIFDynamics


def test_the_derivative_is_leak_plus_input() -> None:
    """The voltage falls to rest with the time constant and rises with input / capacitance."""
    dynamics = ODELIFDynamics(tau_mem=20.0, v_rest=0.1, C_mem=2.0)
    slope = dynamics.dvdt(np.array([0.5, 0.1]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(slope, [-0.02 + 0.5, 0.0], atol=1e-15)


@pytest.mark.parametrize("name", ["tau_mem", "C_mem"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_a_scale_has_to_be_positive(name: str, value: float) -> None:
    """A time constant or capacitance that is not finite and positive is refused by name."""
    with pytest.raises(ValueError, match=name):
        ODELIFDynamics(**{name: value})


@pytest.mark.parametrize("name", ["v_rest", "v_threshold", "v_reset"])
def test_a_voltage_has_to_be_finite(name: str) -> None:
    """A voltage that is not a number is refused by name."""
    with pytest.raises(ValueError, match=name):
        ODELIFDynamics(**{name: float("nan")})


@pytest.mark.parametrize("v_reset", [1.0, 1.5])
def test_the_reset_is_below_the_threshold(v_reset: float) -> None:
    """A neuron that is reset to its threshold would spike without end."""
    with pytest.raises(ValueError, match="v_reset must be below v_threshold"):
        ODELIFDynamics(v_threshold=1.0, v_reset=v_reset)
