# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — input checks of the Go and Mojo wrappers of the exact and mapped neuron models
"""The Go and Mojo wrappers of the exact-flow and map models check an input before they reach a kernel."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel import alpha
from sc_neurocore.accel.finite_vector import C_INT_MAX
from tests.native_lane_requirement import require_native_lane
from tests.single_neuron_batches import BATCHES

_LANES = ("go", "mojo")
#: Names of the input traces of each model, in the order of the arguments.
_NAMES = {**dict.fromkeys(BATCHES, ("current",)), "alpha": ("exc_current", "inh_current")}
_EVERY_DRIVE = [(model, name) for model, names in _NAMES.items() for name in names]


def _wrapper(lane: str, model: str) -> Callable[..., Any]:
    """Return the batch function of one lane."""
    module = importlib.import_module(f"sc_neurocore.accel.{lane}.{model}")
    function: Callable[..., Any] = getattr(module, f"simulate_{model}")
    return function


def _with(model: str, name: str, drive: object) -> list[object]:
    """Return the valid arguments of a model with one input trace replaced."""
    drives: list[object] = list(BATCHES[model].drives)
    drives[_NAMES[model].index(name)] = drive
    return [*BATCHES[model].parameters, *drives]


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize(("model", "name"), _EVERY_DRIVE)
def test_a_drive_that_is_no_finite_row_is_refused(lane: str, model: str, name: str) -> None:
    """The refusal names the argument and needs no library."""
    simulate = _wrapper(lane, model)
    with pytest.raises(ValueError, match=rf"^{name} must be one-dimensional: got shape \(2, 2\)$"):
        simulate(*_with(model, name, np.zeros((2, 2))))
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError, match=f"^{name} must contain only finite values$"):
            simulate(*_with(model, name, [0.0, 0.0, 0.0, value]))


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize(("model", "name"), _EVERY_DRIVE)
def test_more_steps_than_the_kernel_counts_are_refused(lane: str, model: str, name: str) -> None:
    """A count beyond the C type would reach the kernel as another number."""
    too_long = np.broadcast_to(np.asarray([1.0]), (C_INT_MAX + 1,))
    with pytest.raises(ValueError, match=f"^{name} length must be at most {C_INT_MAX}: got "):
        _wrapper(lane, model)(*_with(model, name, too_long))


@pytest.mark.parametrize("lane", _LANES)
def test_an_inhibition_of_another_length_is_refused(lane: str) -> None:
    """The alpha model takes one number for all steps or one for each; both are checked."""
    simulate = _wrapper(lane, "alpha")
    with pytest.raises(ValueError, match="^inh_current must be a scalar or match exc_current "):
        simulate(*_with("alpha", "inh_current", [0.5] * 3))
    with pytest.raises(ValueError, match="^inh_current must contain only finite values$"):
        simulate(*_with("alpha", "inh_current", np.nan))


@pytest.mark.parametrize("lane", _LANES)
def test_one_number_is_the_same_inhibition_in_every_step(lane: str) -> None:
    """The kernel gets a row of it, so that the traces are those of the written-out row."""
    require_native_lane(alpha, lane, subject="a constant inhibition")
    simulate = _wrapper(lane, "alpha")
    constant = simulate(*_with("alpha", "inh_current", 0.5))
    written_out = simulate(*_with("alpha", "inh_current", [0.5] * 4))
    assert set(constant) == set(written_out)
    for name, values in written_out.items():
        np.testing.assert_array_equal(constant[name], values)
