# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's spike-field measures against the Python functions

"""Phase locking and spike-field coherence of the compiled engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _recording(samples: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Draw a smooth signal with an offset and a train that prefers its high values."""
    rng = np.random.default_rng(samples)
    lfp = np.convolve(rng.normal(size=samples + 8), np.ones(9), mode="valid")
    train = (rng.random(samples) < np.where(lfp > 0.0, 0.3, 0.05)).astype(np.int32)
    return train, lfp + 2.0


@pytest.mark.parametrize("samples", [60, 501, 2000])
def test_phases_have_the_values_of_python(samples: int) -> None:
    """Even and odd numbers of samples give the same phase locking and histogram."""
    train, lfp = _recording(samples)
    python = spike_stats.phase_locking_value(train, lfp)
    assert engine.py_phase_locking_value(train, lfp) == pytest.approx(python, rel=1e-10)
    counts, centres = engine.py_spike_phase_histogram(train, lfp[:-3], 11)
    python_counts, python_centres = spike_stats.spike_phase_histogram(train, lfp[:-3], 11)
    np.testing.assert_array_equal(counts, python_counts)
    np.testing.assert_allclose(centres, python_centres, rtol=1e-12, atol=1e-12)


def test_two_phases_of_one_sign() -> None:
    """Spikes at 18 and 72 degrees give cos(27 degrees); the sign of the signal is the same there."""
    lfp = np.cos(2 * np.pi * np.arange(1000) / 100)
    train = np.zeros(1000, dtype=np.int32)
    train[5::100] = train[20::100] = 1
    wanted = np.cos(np.deg2rad(27.0))
    assert engine.py_phase_locking_value(train, lfp) == pytest.approx(wanted, abs=1e-12)


@pytest.mark.parametrize("samples", [8, 9, 501, 2000])
@pytest.mark.parametrize("segment", [None, 5])
def test_coherence_has_the_values_of_python(samples: int, segment: int | None) -> None:
    """Segments of the default and of a given length agree at every frequency."""
    train, lfp = _recording(samples)
    got = engine.py_spike_field_coherence(train, lfp, 0.002, segment)
    python = spike_stats.spike_field_coherence(train, lfp, 0.002, segment)
    for one, other in zip(got, python, strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-9, atol=1e-9)


def test_a_silent_train_has_no_coherence_and_no_locking() -> None:
    """Without spikes there is no power and no phase to read."""
    _, lfp = _recording(500)
    silent = np.zeros(500, dtype=np.int32)
    assert engine.py_phase_locking_value(silent, lfp) == 0.0
    assert not engine.py_spike_field_coherence(silent, lfp)[0].any()
    assert not engine.py_spike_phase_histogram(silent, lfp)[0].any()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_sample_that_is_not_finite_spoils_every_phase(bad: float) -> None:
    """The phase-locking value is NaN and no spike is counted, as in Python."""
    train, lfp = _recording(300)
    lfp[7] = bad
    with np.errstate(invalid="ignore"):  # Python takes infinity from infinity
        for module, prefix in ((spike_stats, ""), (engine, "py_")):
            assert np.isnan(getattr(module, f"{prefix}phase_locking_value")(train, lfp))
            assert not getattr(module, f"{prefix}spike_phase_histogram")(train, lfp)[0].any()


def test_no_bins_hold_no_counts() -> None:
    """A histogram of no bins is empty in both languages."""
    train, lfp = _recording(300)
    for histogram in (engine.py_spike_phase_histogram, spike_stats.spike_phase_histogram):
        assert [part.size for part in histogram(train, lfp, 0)] == [0, 0]


def test_input_that_python_refuses_is_refused_with_its_message() -> None:
    """A constant signal has no phase, and a coherence needs two segments."""
    train, lfp = _recording(300)
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("phase_locking_value", (train, np.ones(300))),
        ("spike_phase_histogram", (train, np.ones(300))),
        ("spike_field_coherence", (train, lfp, 0.001, 1)),
        ("spike_field_coherence", (train, lfp, 0.001, 201)),
    ]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)


def test_arrays_with_gaps_and_a_step_without_a_length_are_refused() -> None:
    """The engine reads contiguous arrays only, and a frequency needs a time step."""
    train, lfp = _recording(300)
    for name in ("phase_locking_value", "spike_phase_histogram", "spike_field_coherence"):
        with pytest.raises(ValueError, match="lfp_signal must be contiguous"):
            getattr(engine, f"py_{name}")(train, lfp[::2])
        with pytest.raises(ValueError, match="binary_train must be contiguous"):
            getattr(engine, f"py_{name}")(train[::2], lfp)
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        engine.py_spike_field_coherence(train, lfp, dt=0.0)
