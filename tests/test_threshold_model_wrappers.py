# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — checks of the native wrappers of the threshold neuron models
"""The Go, Mojo and Julia wrappers of the threshold models check what they are given."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel.finite_vector import C_INT_MAX
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane
from tests.threshold_model_batches import BATCHES

_COMPILED = ("go", "mojo")
_REFUSED = [(model, name) for model, batch in BATCHES.items() for name in batch.refused]


def _run(lane: str, model: str, drive: object, **changed: float) -> dict[str, Any]:
    """Run the wrapper of one lane with the valid batch of a model and a few other parameters."""
    parameters = {**BATCHES[model].parameters, **changed}
    folder, given, named = f"{lane}.{model}", (*parameters.values(), drive), {}
    if lane == "julia":
        folder, given, named = "julia.neurons", (drive,), parameters
    wrapper = importlib.import_module(f"sc_neurocore.accel.{folder}")
    result: dict[str, Any] = getattr(wrapper, f"simulate_{model}")(*given, **named)
    return result


@pytest.mark.parametrize("lane", [*_COMPILED, "julia"])
@pytest.mark.parametrize("model", BATCHES)
def test_a_drive_that_is_no_finite_row_is_refused(lane: str, model: str) -> None:
    """The refusal names the argument and needs neither a library nor Julia."""
    with pytest.raises(ValueError, match=r"^currents must be one-dimensional: got shape \(2, 2\)$"):
        _run(lane, model, np.zeros((2, 2)))
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="^currents must contain only finite values$"):
            _run(lane, model, [0.0, value])


@pytest.mark.parametrize("model", BATCHES)
def test_more_steps_than_the_go_kernel_counts_are_refused(model: str) -> None:
    """Its count is a C ``int``; a larger number would reach the kernel as another one."""
    too_long = np.broadcast_to(np.asarray([1.0]), (C_INT_MAX + 1,))
    with pytest.raises(ValueError, match=f"^currents length must be at most {C_INT_MAX}: got "):
        _run("go", model, too_long)


@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize("lane", _COMPILED)
@pytest.mark.parametrize(("model", "name"), _REFUSED)
def test_a_library_refuses_every_parameter_out_of_its_range(
    lane: str, model: str, name: str, steps: int
) -> None:
    """The kernel checks its configuration itself, also for a batch without a step."""
    batch = BATCHES[model]
    require_native_lane(
        importlib.import_module(f"sc_neurocore.accel.{model}"), lane, subject=batch.label
    )
    drive = batch.drive[:steps]
    with pytest.raises(FloatingPointError, match=r" batch failed with status 2$"):
        _run(lane, model, drive, **{name: batch.refused[name]})
    accepted = _run(lane, model, drive)
    assert [len(accepted[key]) for key in batch.traces] == [steps] * len(batch.traces)


@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize(("model", "name"), _REFUSED)
def test_the_julia_kernel_refuses_every_parameter_out_of_its_range(
    model: str, name: str, steps: int
) -> None:
    """The module marks the refusal of an argument, so that it arrives as an error of a value."""
    require_julia()
    batch = BATCHES[model]
    drive = batch.drive[:steps]
    with pytest.raises(ValueError, match="invalid .* state or configuration"):
        _run("julia", model, drive, **{name: batch.refused[name]})
    accepted = _run("julia", model, drive)
    assert [len(accepted[key]) for key in batch.traces] == [steps] * len(batch.traces)
