# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusals of the population-model wrappers

"""The Go, Mojo and Julia wrappers of the population models refuse a batch before they reach a kernel."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel.finite_vector import C_INT_MAX
from tests.population_kernels import PARAMETERS, TRACES

_COMPILED = ("go", "mojo")
_WRAPPERS = ("go", "mojo", "julia")
#: Names of the traces, in the order of the arguments.
_NAMES = {
    "wilson_cowan": ("ext_input",),
    "jansen_rit": ("p_ext",),
    "wong_wang": ("stim1", "stim2", "xi"),
    "ermentrout_kopell_pop": ("ext_input",),
}
_EVERY_TRACE = [(model, name) for model, names in _NAMES.items() for name in names]
_COUNTED_IN_C_INT = [
    ("go", "wilson_cowan", "ext_input"),
    ("go", "jansen_rit", "p_ext"),
    ("go", "wong_wang", "stim1"),
    ("go", "wong_wang", "stim2"),
    ("go", "ermentrout_kopell_pop", "ext_input"),
    ("mojo", "wilson_cowan", "ext_input"),
    ("mojo", "ermentrout_kopell_pop", "ext_input"),
]


def _wrapper(lane: str, model: str) -> Callable[..., Any]:
    """Return the public batch function of one lane."""
    where = "julia.neurons" if lane == "julia" else f"{lane}.{model}"
    module = importlib.import_module(f"sc_neurocore.accel.{where}")
    function: Callable[..., Any] = getattr(module, f"simulate_{model}")
    return function


def _with(model: str, name: str, trace: object) -> list[object]:
    """Return the valid arguments of a model with one trace replaced."""
    traces: list[object] = list(TRACES[model])
    traces[_NAMES[model].index(name)] = trace
    return [*PARAMETERS[model], *traces]


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "name"), _EVERY_TRACE)
def test_a_table_and_a_value_that_is_not_finite_are_refused(
    lane: str, model: str, name: str
) -> None:
    """The refusal names the argument and needs neither a library nor Julia."""
    simulate = _wrapper(lane, model)
    with pytest.raises(ValueError, match=rf"^{name} must be one-dimensional: got shape \(2, 2\)$"):
        simulate(*_with(model, name, np.zeros((2, 2))))
    with pytest.raises(ValueError, match=f"^{name} must contain only finite values$"):
        simulate(*_with(model, name, [0.0, np.nan]))


@pytest.mark.parametrize(("lane", "model", "name"), _COUNTED_IN_C_INT)
def test_more_steps_than_the_kernel_counts_are_refused(lane: str, model: str, name: str) -> None:
    """A count beyond the C type would reach the kernel as another number."""
    too_long = np.broadcast_to(np.asarray([1.0]), (C_INT_MAX + 1,))
    with pytest.raises(ValueError, match=f"^{name} length must be at most {C_INT_MAX}: got "):
        _wrapper(lane, model)(*_with(model, name, too_long))


@pytest.mark.parametrize("lane", _WRAPPERS)
def test_streams_of_different_lengths_are_refused(lane: str) -> None:
    """Both stimuli have one value per step and the noise has two."""
    simulate = _wrapper(lane, "wong_wang")
    with pytest.raises(ValueError, match="stim1 and stim2 length mismatch: 4 vs 3"):
        simulate(*_with("wong_wang", "stim2", [0.0] * 3))
    with pytest.raises(ValueError, match=r"xi length must be 2 \* n_steps \(8\): got 4"):
        simulate(*_with("wong_wang", "xi", [0.0] * 4))


_RATES = dict(
    zip(
        ("e", "i", "w_ee", "w_ei", "w_ie", "w_ii", "tau_e", "tau_i", "a", "theta", "dt"),
        PARAMETERS["wilson_cowan"],
        strict=True,
    )
)


@pytest.mark.parametrize("lane", _COMPILED)
@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"e": np.nan}, "configuration must be finite"),
        ({"dt": np.inf}, "configuration must be finite"),
        ({"w_ei": -1.0}, "weights must be non-negative"),
        ({"tau_i": 0.0}, "time constants, gain, and dt must be positive"),
        ({"dt": -0.1}, "time constants, gain, and dt must be positive"),
        ({"e": 2.0}, "initial rates are outside the state envelope"),
        ({"i": -0.99, "theta": -2.8}, "initial rates are outside the state envelope"),
    ],
)
def test_wilson_cowan_refuses_a_faulty_configuration(
    lane: str, changed: dict[str, float], reason: str
) -> None:
    """These kernels have one status for every refusal, so the wrapper finds the reason first."""
    arguments = {**_RATES, **changed}
    with pytest.raises(ValueError, match=f"^Wilson-Cowan {reason}"):
        _wrapper(lane, "wilson_cowan")(*arguments.values(), [3.0])
