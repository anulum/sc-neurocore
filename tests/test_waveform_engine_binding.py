# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's shape of a spike against the Python functions

"""Width, amplitude, slopes and ratio of the compiled engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


TIMED = ["width", "repolarization_slope", "recovery_slope", "halfwidth"]
SHAPES = [*TIMED, "amplitude", "pt_ratio"]


def _measure(shape: str, waveform: np.ndarray[Any, Any]) -> tuple[float, float]:
    """Return a value of the engine and that of Python."""
    name = f"waveform_{shape}"
    python = getattr(spike_stats, name)(waveform)
    return getattr(engine, f"py_{name}")(waveform), python


@pytest.mark.parametrize("shape", SHAPES)
def test_random_waveforms_have_the_values_of_python(shape: str) -> None:
    """Smooth waveforms, rough ones and rounded ones with many equal samples agree."""
    rng = np.random.default_rng(37)
    numbers = 0
    for size in (3, 5, 8, 40, 82):
        for _ in range(20):
            rough = rng.normal(size=size)
            smooth = np.convolve(rng.normal(size=size + 4), np.ones(5), mode="valid")
            for waveform in (rough, smooth, np.round(rough)):
                got, python = _measure(shape, waveform)
                assert got == pytest.approx(python, rel=1e-12, abs=1e-15, nan_ok=True)
                numbers += int(np.isfinite(python))
    assert numbers > 100


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(
    "samples",
    [
        [5.0],
        [0.0, -1.0],
        [-1.0, 0.0],
        [0.0, -1.0, 0.5],
        [0.5, 0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, -4.0, 0.0, -3.0, 0.0],
        [0.0, -1.0, np.nan, 0.5, 0.0],
        [0.0, -np.inf, 0.5, np.inf, 0.0],
    ],
)
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_short_flat_and_broken_waveforms_have_the_values_of_python(
    shape: str, samples: list[float]
) -> None:
    """Where the waveform lacks a part or a number, both languages give the same value or NaN."""
    got, python = _measure(shape, np.array(samples))
    assert got == pytest.approx(python, rel=1e-12, nan_ok=True)


def test_the_first_of_two_equal_peaks_counts() -> None:
    """The flat peak begins two samples after the trough."""
    flat = np.array([0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert engine.py_waveform_width(flat, 0.5) == 1.0


def test_the_half_width_is_that_of_a_triangle() -> None:
    """A triangle with a base of seven samples is three and a half wide at half of its depth."""
    steps = np.abs(np.arange(20.0) - 9.0)
    triangle = -np.maximum(0.0, 1.0 - steps / 3.5)
    assert engine.py_waveform_halfwidth(triangle, 2.0) == pytest.approx(7.0)


@pytest.mark.parametrize("shape", SHAPES)
def test_an_empty_waveform_and_one_with_gaps_are_refused(shape: str) -> None:
    """Neither language measures a waveform without a sample; the engine reads without a copy."""
    empty = np.array([])
    with pytest.raises(ValueError):
        getattr(spike_stats, f"waveform_{shape}")(empty)
    with pytest.raises(ValueError, match="waveform must have at least one sample"):
        getattr(engine, f"py_waveform_{shape}")(empty)
    with pytest.raises(ValueError, match="waveform must be contiguous"):
        getattr(engine, f"py_waveform_{shape}")(np.arange(10.0)[::2])
