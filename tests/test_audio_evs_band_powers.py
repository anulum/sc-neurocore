# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Band powers of the entrainment score

"""The band powers are those of the signal, whatever its length and the band widths."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.audio.evs_engine import EVSConfig, EVSEngine, EVSSnapshot


def _tones(amplitudes: dict[float, float], seconds: float) -> NDArray[np.float64]:
    """Add sine waves, given as frequency and amplitude, at 256 samples per second."""
    times = np.arange(int(seconds * 256)) / 256.0
    waves = [a * np.sin(2.0 * np.pi * hertz * times) for hertz, a in amplitudes.items()]
    return np.sum(waves, axis=0)


def _score(
    baseline: NDArray[np.float64], signal: NDArray[np.float64], target_hz: float
) -> EVSSnapshot:
    """Record a baseline of the given length and score the signal after it."""
    engine = EVSEngine(EVSConfig(baseline_duration_s=baseline.size / 256.0))
    engine.start_baseline()
    engine.set_target(target_hz)
    for voltage in np.concatenate([baseline, signal]):
        engine.add_sample(float(voltage))
    snapshot = engine.compute()
    assert snapshot is not None
    return snapshot


def test_the_powers_are_mean_squares() -> None:
    """A sine wave of amplitude A has the power A squared over two."""
    signal = _tones({2.0: 1.0, 10.0: 2.0, 40.0: 3.0}, seconds=2.0)
    powers = _score(signal, signal, target_hz=10.0).band_powers
    assert powers["delta"] == pytest.approx(0.5, rel=2e-2)
    assert powers["alpha"] == pytest.approx(2.0, rel=2e-2)
    assert powers["gamma"] == pytest.approx(4.5, rel=2e-2)
    assert sum(powers.values()) == pytest.approx(np.mean(signal**2), rel=2e-2)


@pytest.mark.parametrize("target_hz", [2.0, 10.0, 40.0])
def test_the_dominance_is_a_share_of_the_total_power(target_hz: float) -> None:
    """Three equal tones give each band a third, although gamma is far wider than delta."""
    signal = _tones({2.0: 1.0, 10.0: 1.0, 40.0: 1.0}, seconds=2.0)
    assert _score(signal, signal, target_hz).band_dominance == pytest.approx(1 / 3, abs=0.01)


@pytest.mark.parametrize("seconds", [0.5, 1.0, 5.0])
def test_the_same_signal_is_no_increase(seconds: float) -> None:
    """A baseline shorter than the window of two seconds has the same power."""
    tone = {10.0: 1.0}
    snapshot = _score(_tones(tone, seconds), _tones(tone, 2.0), target_hz=10.0)
    assert snapshot.relative_increase == pytest.approx(0.0, abs=0.02)


def test_an_increase_is_relative_to_the_baseline() -> None:
    """An amplitude larger by a tenth has 21 percent more power."""
    snapshot = _score(_tones({10.0: 1.0}, 1.0), _tones({10.0: 1.1}, 2.0), target_hz=10.0)
    assert snapshot.relative_increase == pytest.approx(0.21, abs=0.02)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_score_does_not_depend_on_the_unit(unit: float) -> None:
    """Volts and microvolts give the same scores, for a faint tone of a microvolt too."""
    baseline, signal = _tones({40.0: 1.0, 10.0: 2.0}, 2.0), _tones({40.0: 1.2, 10.0: 2.0}, 2.0)
    plain = _score(baseline, signal, target_hz=40.0)
    scaled = _score(baseline * unit, signal * unit, target_hz=40.0)
    assert plain.relative_increase == pytest.approx(0.44, abs=0.02)
    assert scaled.relative_increase == pytest.approx(plain.relative_increase)
    assert scaled.evs_score == pytest.approx(plain.evs_score)


def test_a_constant_offset_counts_in_no_band() -> None:
    """An amplifier that adds 50 changes neither the powers nor the peak."""
    signal = _tones({10.0: 1.0}, 2.0)
    plain, lifted = _score(signal, signal, 10.0), _score(signal + 50.0, signal + 50.0, 10.0)
    assert lifted.peak_hz == plain.peak_hz == 10.0
    assert lifted.band_powers == pytest.approx(plain.band_powers, abs=1e-9)
    assert lifted.band_dominance == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("amplitude", [0.1, 10.0])
def test_without_a_baseline_there_is_no_increase(amplitude: float) -> None:
    """Fewer than 32 samples give no powers, so that no signal counts as an increase."""
    signal = _tones({10.0: amplitude}, 2.0)
    assert _score(signal[:31], signal, target_hz=10.0).relative_increase == 0.0
