# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusals of the threshold neuron models on every backend
"""The threshold models refuse a computed state alike on every backend, an argument otherwise."""

from __future__ import annotations

import importlib
import re
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane
from tests.threshold_model_batches import BATCHES

_BACKENDS = ("python", "rust", "julia", "go", "mojo")
_LEAVES = [(model, case) for model, batch in BATCHES.items() for case in batch.leaves]
_REFUSED = [(model, name) for model, batch in BATCHES.items() for name in batch.refused]


def _dispatcher(model: str) -> ModuleType:
    """Return the module that chooses the backend of a model."""
    return importlib.import_module(f"sc_neurocore.accel.{model}")


def _run(model: str, drive: object, backend: str, **changed: float) -> dict[str, Any]:
    """Run the valid batch of a model with another drive and a few other parameters."""
    parameters = {**BATCHES[model].parameters, **changed}
    result: dict[str, Any] = getattr(_dispatcher(model), f"simulate_{model}")(
        drive, **parameters, backend=backend
    )
    return result


def _need(model: str, backend: str) -> None:
    """Skip a backend that this host does not have; a hosted job that builds it refuses instead."""
    if backend == "rust":
        require_engine()
    elif backend == "julia":
        require_julia()
    elif backend != "python":
        require_native_lane(_dispatcher(model), backend, subject=BATCHES[model].label)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(("model", "case"), _LEAVES)
def test_a_computed_state_out_of_its_range_is_one_error(
    model: str, case: str, backend: str
) -> None:
    """The caller handles one exception, whichever backend ran."""
    _need(model, backend)
    changed, drive = BATCHES[model].leaves[case]
    with pytest.raises(FloatingPointError):
        _run(model, drive, backend, **changed)
    assert _run(model, [], backend, **changed)["events"].size == 0


@pytest.mark.parametrize(("model", "name"), _REFUSED)
def test_a_parameter_out_of_its_range_stays_a_value_error(model: str, name: str) -> None:
    """It is refused before a backend is chosen, so the refusal does not depend on the host."""
    for value in (BATCHES[model].refused[name], np.nan, np.inf):
        with pytest.raises(ValueError):
            _run(model, BATCHES[model].drive, "auto", **{name: value})


@pytest.mark.parametrize("model", BATCHES)
def test_a_drive_that_is_no_finite_row_stays_a_value_error(model: str) -> None:
    """The input is refused before a backend is chosen."""
    for drive in ([[0.0]], [0.0, np.nan], [0.0, np.inf]):
        with pytest.raises(ValueError, match="finite"):
            _run(model, drive, "auto")


@pytest.mark.parametrize("model", BATCHES)
def test_an_unknown_backend_is_refused_by_name(model: str) -> None:
    """A wrong name is a fault of the caller and not an absent lane."""
    refusal = f"unknown {BATCHES[model].label} backend: undeclared"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        _run(model, [], "undeclared")
