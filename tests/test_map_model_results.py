# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — inputs and results of the four map models
"""Give the four map models wrong drives and unknown lanes, and results that contradict themselves.

A result starts as the one that the Python lane computes, and a test changes one entry of it.
"""

from __future__ import annotations

import importlib
import tracemalloc
from typing import Any

import numpy as np
import pytest

#: Each model with the drive of its batch and the arguments that describe the batch to the check of its result.
_BATCHES: dict[str, tuple[list[float], dict[str, float]]] = {
    "aihara_map": ([0.04, 0.0, -0.4, 0.1], {"n_steps": 4, "initial_y": 0.1, "epsilon": 0.01}),
    "nagumo_sato_map": ([0.05, 0.0, 0.9, 0.1], {"n_steps": 4, "initial_y": 0.1}),
    "sc_adaptive_threshold_map": (
        [0.6, 0.9, 0.0, 0.1],
        {"n_steps": 4, "initial_x": 0.0, "initial_theta": 0.0, "threshold": 0.8},
    ),
    "sc_chaotic_map": (
        [0.15, 0.6, 0.0, 0.1],
        {"n_steps": 4, "initial_x": 0.0, "initial_y": 0.0, "threshold": 0.5},
    ),
}
_SMALLEST_REFUSED = 2**31
_MISSING = object()


def _module(name: str) -> Any:
    """Return the dispatcher of one model."""
    return importlib.import_module(f"sc_neurocore.accel.{name}")


def _simulate(name: str, drive: object, backend: str = "python") -> dict[str, Any]:
    """Run one batch of a model from its default state."""
    function = getattr(_module(name), f"simulate_{name}")
    return dict(function(current=drive, backend=backend))


@pytest.mark.parametrize("name", _BATCHES)
@pytest.mark.parametrize(
    ("drive", "message"),
    (
        ([[0.0]], r"current must be one-dimensional: got shape \(1, 1\)"),
        (0.0, r"current must be one-dimensional: got shape \(\)"),
        ([0.0, float("nan")], "current must contain only finite values"),
        ([float("-inf")], "current must contain only finite values"),
    ),
)
def test_a_wrong_drive_is_refused(name: str, drive: object, message: str) -> None:
    """The dispatcher states what is wrong with the drive."""
    with pytest.raises(ValueError, match=message):
        _simulate(name, drive)


@pytest.mark.parametrize("name", _BATCHES)
def test_more_steps_than_a_kernel_counts_are_refused_before_a_copy(name: str) -> None:
    """The kernels count in 32 bits, and a longer drive is refused without memory for it."""
    drive = np.broadcast_to(np.float64(0.0), (_SMALLEST_REFUSED,))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=f"step limit: {_SMALLEST_REFUSED}$"):
            _simulate(name, drive)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**20


@pytest.mark.parametrize("name", _BATCHES)
def test_a_lane_that_does_not_exist_is_a_wrong_argument(name: str) -> None:
    """A misspelt lane is told from one that this host does not have."""
    with pytest.raises(ValueError, match="unknown .* backend: fortran"):
        _simulate(name, [], backend="fortran")
    assert _module(name).backend_available("fortran") is False


@pytest.mark.parametrize("name", _BATCHES)
def test_the_result_of_the_python_lane_passes_the_check(name: str) -> None:
    """The batch of these tests holds an event and a step without one, and its result is taken as it is."""
    drive, batch = _BATCHES[name]
    result = _simulate(name, drive)
    assert 0 < result["spike_count"] < len(drive)
    checked = _module(name).normalise_result(result, **batch)
    assert checked.keys() == result.keys()
    for key, value in result.items():
        np.testing.assert_array_equal(checked[key], value)


_WRONG_TRACES = {
    "a missing trace": (_MISSING, "invalid"),
    "a trace of text": (["high", "low", "high", "low"], "invalid"),
    "a trace of another length": ([0.0] * 5, "malformed"),
    "a trace of rows": ([[0.0]] * 4, "malformed"),
}
_WRONG_ENTRIES = [
    *[
        pytest.param(name, key, value, message, id=f"{name}: {label} in {key}")
        for name, keys in {
            "aihara_map": ("y", "x", "spikes"),
            "nagumo_sato_map": ("y", "x", "spikes"),
            "sc_adaptive_threshold_map": ("x", "theta", "spikes"),
            "sc_chaotic_map": ("x", "y", "spikes"),
        }.items()
        for key in keys
        for label, (value, message) in _WRONG_TRACES.items()
    ],
    ("aihara_map", "y", [0.0, 0.0, np.nan, 0.0], "non-finite y trace"),
    ("aihara_map", "x", [0.5, 0.5, 0.5, 1.5], "out-of-range logistic output"),
    ("aihara_map", "x", [0.5, 0.5, 0.5, 0.5], "disagrees with the logistic read-out"),
    ("aihara_map", "spikes", [0.0, 0.0, 0.0, 0.5], "non-binary event trace"),
    ("aihara_map", "spikes", [0.0, 0.0, 0.0, 0.0], "disagrees with source waveform shaper"),
    ("nagumo_sato_map", "y", [0.0, 0.0, np.nan, 0.0], "malformed y trace"),
    ("nagumo_sato_map", "x", [0.0, 0.0, 0.0, 0.0], "output disagrees with H"),
    ("nagumo_sato_map", "spikes", [0.0, 0.0, 0.0, 0.0], "output disagrees with H"),
    ("sc_adaptive_threshold_map", "theta", [0.0, 0.0, np.inf, 0.0], "malformed theta"),
    ("sc_adaptive_threshold_map", "x", [0.0, 0.0, 0.0, 5.5], "violated its state clamp"),
    ("sc_adaptive_threshold_map", "theta", [0.0, 0.0, 0.0, -5.5], "violated its state clamp"),
    ("sc_adaptive_threshold_map", "spikes", [0.0, 0.0, 0.0, 0.5], "non-binary events"),
    ("sc_adaptive_threshold_map", "spikes", [0.0, 0.0, 0.0, 0.0], "upward-crossing semantics"),
    ("sc_chaotic_map", "y", [0.0, 0.0, np.inf, 0.0], "malformed y trace"),
    ("sc_chaotic_map", "x", [0.0, 0.0, 0.0, 10.5], "violated the state clamp"),
    ("sc_chaotic_map", "y", [0.0, 0.0, 0.0, -10.5], "violated the state clamp"),
    ("sc_chaotic_map", "spikes", [0.0, 0.0, 0.0, 0.5], "non-binary events"),
    ("sc_chaotic_map", "spikes", [0.0, 0.0, 0.0, 0.0], "upward-crossing semantics"),
    *[
        (name, key, value, f"{message}{key}")
        for name, keys in {
            "aihara_map": ("y_final", "x_final"),
            "nagumo_sato_map": ("y_final", "x_final"),
            "sc_adaptive_threshold_map": ("x_final", "theta_final"),
            "sc_chaotic_map": ("x_final", "y_final"),
        }.items()
        for key in keys
        for value, message in (
            (_MISSING, "returned invalid "),
            ("high", "returned invalid "),
            (np.nan, ""),
            (4.0, ""),
        )
    ],
    *[
        (name, "spike_count", value, message)
        for name in _BATCHES
        for value, message in (
            (_MISSING, "invalid spike_count"),
            (True, "invalid spike_count"),
            (1.0, "invalid spike_count"),
            (9, "spike_count disagrees with its trace"),
        )
    ],
]


@pytest.mark.parametrize(("name", "key", "value", "message"), _WRONG_ENTRIES)
def test_a_result_that_contradicts_itself_is_refused(
    name: str, key: str, value: object, message: str
) -> None:
    """One wrong entry in the result of a lane is enough, and the refusal names it."""
    drive, batch = _BATCHES[name]
    result = _simulate(name, drive)
    if value is _MISSING:
        del result[key]
    else:
        result[key] = value
    with pytest.raises(FloatingPointError, match=message):
        _module(name).normalise_result(result, **batch)
