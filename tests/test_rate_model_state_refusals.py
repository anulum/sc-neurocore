# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the one error for a computed state out of its range

"""Three rate models refuse a computed state in the same way on every backend, and an argument in another."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel import jansen_rit, wilson_cowan, wong_wang
from sc_neurocore.accel.julia import neurons as julia_neurons
from sc_neurocore.accel.state_refusals import state_refusals
from sc_neurocore.neurons.models.jansen_rit import JansenRitUnit
from sc_neurocore.neurons.models.wilson_cowan import WilsonCowanUnit
from sc_neurocore.neurons.models.wong_wang import WongWangUnit
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane

_BACKENDS = ("python", "rust", "julia", "go", "mojo")
_MODULES = {
    WongWangUnit: wong_wang,
    JansenRitUnit: jansen_rit,
    WilsonCowanUnit: wilson_cowan,
}
_Unit = WongWangUnit | JansenRitUnit | WilsonCowanUnit

_LEFT_ITS_RANGE: dict[str, Callable[[], _Unit]] = {
    "Wong-Wang gate above one": lambda: WongWangUnit(s1=1.0, s2=1.0, dt=0.2),
    "Wong-Wang current beyond the numbers": lambda: WongWangUnit(i_0=1.0e308, noise1=1.0e308),
    "Wong-Wang noise beyond the numbers": lambda: WongWangUnit(
        i_0=-1.0e308, noise1=1.0e308, tau_s=1.0e3, tau_ampa=1.0e-3, gamma=1.0e-9, dt=1.0
    ),
    "Wong-Wang current beyond the numbers on the side of silence": lambda: WongWangUnit(
        i_0=-1.0e308, noise1=-1.0e308
    ),
    "Jansen-Rit synaptic input beyond the numbers": lambda: JansenRitUnit(c=1.0e200, y0=1.0e200),
    "Jansen-Rit state beyond the numbers": lambda: JansenRitUnit(y0=1.0e300, a_rate=1.0e100),
    "Jansen-Rit square of a rate beyond the numbers": lambda: JansenRitUnit(a_rate=1.0e200),
    "Jansen-Rit difference beyond the numbers": lambda: JansenRitUnit(y1=1.0e308, y2=-1.0e308),
    "Wilson-Cowan rate above one": lambda: WilsonCowanUnit(tau_e=0.01, dt=50.0),
    "Wilson-Cowan derivative beyond the numbers": lambda: WilsonCowanUnit(tau_e=5.0e-324),
}


def _need(unit: type[_Unit], backend: str) -> None:
    """Skip a backend that this host does not have; a hosted job that builds it refuses instead."""
    if backend == "rust":
        require_engine()
    elif backend == "julia":
        require_julia()
    elif backend != "python":
        require_native_lane(_MODULES[unit], backend, subject=unit.__name__)


def _run(unit: _Unit, backend: str) -> object:
    """Run two steps of the model with a drive of an ordinary size."""
    if isinstance(unit, WongWangUnit):
        return unit.simulate([0.0, 0.0], [0.0, 0.0], [0.5, -0.5, 0.5, -0.5], backend=backend)
    if isinstance(unit, JansenRitUnit):
        return unit.simulate([220.0, 220.0], backend=backend)
    return unit.simulate(2, 1.5, backend=backend)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("case", _LEFT_ITS_RANGE)
def test_a_computed_state_out_of_its_range_is_one_error(case: str, backend: str) -> None:
    """The caller handles one exception, whichever backend ran, and the model keeps its state."""
    unit = _LEFT_ITS_RANGE[case]()
    _need(type(unit), backend)
    before = vars(unit).copy()
    with pytest.raises(FloatingPointError):
        _run(unit, backend)
    assert vars(unit) == before


@pytest.mark.parametrize("backend", _BACKENDS)
def test_an_input_that_the_sigmoid_would_saturate_is_refused(backend: str) -> None:
    """The rate of an infinite input is one, so no later check of the numbers would notice it.

    The Python model refuses it as a value; the four compiled backends refuse it as a state.
    """
    unit = WilsonCowanUnit(e=1.0, i=-0.008, w_ee=1.79e308, w_ei=1.79e308)
    _need(WilsonCowanUnit, backend)
    before = vars(unit).copy()
    with pytest.raises(ValueError if backend == "python" else FloatingPointError):
        _run(unit, backend)
    assert vars(unit) == before


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("unit", [WongWangUnit, JansenRitUnit, WilsonCowanUnit])
def test_a_refused_argument_stays_a_value_error(unit: type[_Unit], backend: str) -> None:
    """A time step that was set to zero afterwards is a fault of the caller, not of the state."""
    _need(unit, backend)
    model = unit()
    model.dt = 0.0
    with pytest.raises(ValueError, match="dt must be positive"):
        _run(model, backend)


@pytest.mark.parametrize(
    ("changed", "reason"),
    [({"dt": 0.0}, "dt must be positive"), ({"current": np.inf}, "current must be finite")],
    ids=["time step", "drive"],
)
def test_the_engine_lane_of_wilson_cowan_checks_its_arguments_first(
    changed: dict[str, float], reason: str
) -> None:
    """Called without the model, it still tells an argument from a state."""
    require_engine()
    arguments: dict[str, Any] = {
        "e": 0.1, "i": 0.05, "w_ee": 10.0, "w_ei": 6.0, "w_ie": 10.0, "w_ii": 1.0,
        "tau_e": 1.0, "tau_i": 2.0, "a": 1.2, "theta": 4.0, "dt": 0.1, "n_steps": 2, "current": 1.5,
    }  # fmt: skip
    assert wilson_cowan.simulate_rust(**arguments)[0].size == 2
    with pytest.raises(ValueError, match=reason):
        wilson_cowan.simulate_rust(**{**arguments, **changed})


def test_the_julia_kernels_tell_a_configuration_from_a_state() -> None:
    """Each module marks its two refusals, also for a caller who takes the entry point itself."""
    require_julia()
    wong = (0.1, 0.1, 0.0, 0.0, 0.1, 0.002, 0.641, 0.2609, 0.0497, 0.3255, 0.02)
    rest = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    jansen = (3.25, 22.0, 100.0, 50.0, 135.0, 2.5, 6.0, 0.56)
    wilson = (0.1, 0.05, 10.0, 6.0, 10.0, 1.0, 1.0, 2.0, 1.2, 4.0)
    with pytest.raises(ValueError, match="invalid Wong-Wang numerical configuration"):
        julia_neurons.simulate_wong_wang(*wong, 0.0, [0.0], [0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="invalid Jansen–Rit numerical configuration"):
        julia_neurons.simulate_jansen_rit(*rest, *jansen, 0.0, [220.0])
    with pytest.raises(ValueError, match="invalid Wilson-Cowan numerical configuration"):
        julia_neurons.simulate_wilson_cowan(*wilson, 0.0, [1.5])


def test_only_refusals_of_a_value_are_translated() -> None:
    """The reason is kept, and an error of another kind passes unchanged."""
    with (
        pytest.raises(FloatingPointError, match="^dt must be positive$") as refusal,
        state_refusals(),
    ):
        WongWangUnit(dt=0.0)
    assert isinstance(refusal.value.__cause__, ValueError)
    with pytest.raises(FloatingPointError) as overflow, state_refusals():
        pow(1.0e200, 2)
    assert isinstance(overflow.value.__cause__, OverflowError)
    with pytest.raises(KeyError), state_refusals():
        {"present": 1}["absent"]
