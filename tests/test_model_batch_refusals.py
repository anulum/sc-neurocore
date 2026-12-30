# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every lane refuses a batch that leaves the range of its model

"""Drive neuron models out of their range on every lane that this host has.

A caller that catches the error of the Python reference must catch the refusal of each lane, and the neuron keeps its
state.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any

import pytest

from tests.julia_requirement import require_julia

#: The variable of the hosted runners that makes the absence of a lane a failure.
_REQUIRED = {
    "rust": "SC_NEUROCORE_REQUIRE_ENGINE",
    "julia": "SC_NEUROCORE_REQUIRE_JULIA",
    "go": "SC_NEUROCORE_REQUIRE_GO",
    "mojo": "SC_NEUROCORE_REQUIRE_MOJO",
}


@dataclass(frozen=True)
class Overrun:
    """A batch that Python refuses.

    Attributes
    ----------
    neuron : str
        Name of the class.
    current : float
        Input current at which 200 steps leave the range.
    settings : dict[str, float]
        Arguments of the constructor.
    refusals : tuple[type[Exception], ...]
        The errors that the Python reference and the compiled lanes raise.
    """

    neuron: str
    current: float
    settings: dict[str, float] = field(default_factory=dict)
    refusals: tuple[type[Exception], ...] = (FloatingPointError,)


#: The batches by the module of the model.
OVERRUNS = {
    "cazelles_map": Overrun("CazellesMapNeuron", 0.1),
    "chialvo_map": Overrun("ChialvoMapNeuron", -1.0e3),
    "coba_lif": Overrun("COBALIFNeuron", -1.0e4, refusals=(ValueError, FloatingPointError)),
    "courage_nekorkin_map": Overrun("CourageNekorkinMapNeuron", 1.0e308),
    "ibarz_tanaka_map": Overrun("IbarzTanakaMapNeuron", -1.7e308, {"v": -1.0e308, "u": -1.7e308}),
    "izhikevich2007": Overrun("Izhikevich2007Neuron", 1.0e8),
    "medvedev_map": Overrun("MedvedevMapNeuron", 1.7e308, {"input_gain": 10.0}),
    "mihalas_niebur": Overrun("MihalasNieburNeuron", 1.7e308),
    "quadratic_if": Overrun(
        "QuadraticIFNeuron", -1.0e10, refusals=(ValueError, FloatingPointError)
    ),
    "sc_scaled_reset_adaptive_if": Overrun(
        "SCScaledResetAdaptiveIFNeuron", 1.7e308, {"tau_v": 1.0e-3}
    ),
    "theta": Overrun("ThetaNeuron", -1.0e10, refusals=(ValueError, FloatingPointError)),
}


def _overrun(model: str, backend: str) -> Exception | None:
    """Run the batch of a model on one backend; return its refusal, or None where this host lacks the lane."""
    batch = OVERRUNS[model]
    module = importlib.import_module(f"sc_neurocore.neurons.models.{model}")
    unit: Any = getattr(module, batch.neuron)(**batch.settings)
    before = dict(vars(unit))
    with pytest.raises((ValueError, ArithmeticError, RuntimeError)) as refusal:
        unit.simulate(200, batch.current, backend=backend)
    assert backend == "python" or vars(unit) == before
    if type(refusal.value) is RuntimeError:
        assert os.environ.get(_REQUIRED[backend]) != "1", refusal.value
        return None
    return refusal.value


@pytest.mark.parametrize("model", OVERRUNS)
def test_python_refuses_a_batch_that_leaves_the_range(model: str) -> None:
    """The reference says what the other lanes are held to."""
    assert isinstance(_overrun(model, "python"), OVERRUNS[model].refusals)


@pytest.mark.parametrize("lane", ["rust", "go", "mojo"])
@pytest.mark.parametrize("model", OVERRUNS)
def test_a_compiled_lane_refuses_it_with_the_same_error(model: str, lane: str) -> None:
    """A state that overflows before the event map is refused, although the map puts the voltage back."""
    refusal = _overrun(model, lane)
    assert refusal is None or isinstance(refusal, OVERRUNS[model].refusals)


@pytest.mark.parametrize("model", OVERRUNS)
def test_julia_refuses_it_with_an_error_of_python(model: str) -> None:
    """The caller sees neither an error type of the bridge nor the stack of Julia."""
    require_julia()
    refusal = _overrun(model, "julia")
    assert isinstance(refusal, OVERRUNS[model].refusals)
    assert "Stacktrace" not in str(refusal)
