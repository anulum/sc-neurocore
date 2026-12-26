# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Band shares of the sleep-stage detector

"""A signal with the band shares of a stage is detected as this stage."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.sleep import SleepStage, SleepStageDetector
from sc_neurocore.sleep.sleep_stage_detector import EEG_BANDS, STAGE_SIGNATURES

TONES = {"delta": 2.0, "theta": 6.0, "alpha": 10.0, "beta": 20.0, "gamma": 60.0}


def _signal(shares: NDArray[np.float64]) -> NDArray[np.float64]:
    """Give one tone in every band the power that its share asks for."""
    times = np.arange(512) / 256.0
    tones = np.array([np.sin(2.0 * np.pi * TONES[band] * times) for band in EEG_BANDS])
    signal: NDArray[np.float64] = np.sqrt(shares) @ tones
    return signal


@pytest.mark.parametrize("stage", list(SleepStage))
def test_the_signature_of_a_stage_is_recognised(stage: SleepStage) -> None:
    """The shares that the detector reports are those that the signal has."""
    detector = SleepStageDetector()
    detector.add_samples(_signal(STAGE_SIGNATURES[stage]))
    assert detector.detect() is stage
    powers = detector.get_band_powers()
    assert powers is not None
    shares = np.array([powers[band] for band in EEG_BANDS]) / sum(powers.values())
    np.testing.assert_allclose(shares, STAGE_SIGNATURES[stage], atol=1e-3)


def test_a_wide_band_counts_as_much_as_a_narrow_one() -> None:
    """Equal tones in delta, 3.5 Hz wide, and in gamma, 70 Hz wide, have equal powers."""
    detector = SleepStageDetector()
    detector.add_samples(_signal(np.array([0.5, 0.0, 0.0, 0.0, 0.5])))
    detector.detect()
    powers = detector.get_band_powers()
    assert powers is not None
    assert powers["delta"] == pytest.approx(powers["gamma"], rel=1e-2)
    assert max(powers["theta"], powers["alpha"], powers["beta"]) < 1e-3 * powers["gamma"]


@pytest.mark.parametrize("stage", list(SleepStage))
def test_a_constant_offset_changes_no_stage(stage: SleepStage) -> None:
    """An amplifier that adds ten times the signal does not make every stage deep sleep."""
    detector = SleepStageDetector()
    detector.add_samples(_signal(STAGE_SIGNATURES[stage]) + 10.0)
    assert detector.detect() is stage


def test_a_flat_recording_counts_as_awake() -> None:
    """A lost electrode has no power in any band, and no sleep is read into it."""
    detector = SleepStageDetector()
    detector.add_samples(np.full(512, 3.0))
    assert detector.detect() is SleepStage.WAKE
    assert detector.get_band_powers() == dict.fromkeys(EEG_BANDS, 0.0)
