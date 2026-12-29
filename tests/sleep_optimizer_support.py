# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Seeded signals for the sleep optimiser tests

"""Generate a reproducible block of samples for each detector stage."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.sleep import (
    Chronotype,
    CircadianOptimizer,
    SleepOptimizer,
    SleepOptimizerConfig,
    SleepReport,
    SleepReportGenerator,
    SleepStage,
    SleepStageDetector,
    get_protocol,
    list_protocols,
)
from sc_neurocore.sleep.protocol_library import PROTOCOL_REGISTRY, StageAudioParams
from sc_neurocore.sleep.sleep_optimizer import SleepTick
from sc_neurocore.sleep.sleep_stage_detector import EEG_BANDS, STAGE_SIGNATURES, DetectorConfig


def generate_stage_eeg(
    stage: SleepStage, sample_rate: int = 256, n_samples: int = 512, seed: int = 42
) -> NDArray[np.float64]:
    """Combine tones and seeded noise for tests of the detector.

    Parameters
    ----------
    stage : SleepStage
        Stage that the signal is intended to exercise.
    sample_rate : int, default=256
        Samples per second.
    n_samples : int, default=512
        Length of the recording.
    seed : int, default=42
        Seed of the noise generator.

    Returns
    -------
    NDArray[np.float64]
        Single channel of samples for the public detector.
    """
    t = np.arange(n_samples) / sample_rate
    rng = np.random.RandomState(seed)
    if stage == SleepStage.WAKE:
        signal: NDArray[np.float64] = 0.5 * np.sin(2 * np.pi * 10 * t) + 0.3 * np.sin(
            2 * np.pi * 20 * t
        )
    elif stage in (SleepStage.N1, SleepStage.N2):
        # Both stages span all five bands. Two slow tones alone give the
        # detector no way to distinguish N2 from a slow wave.
        tones = np.sin(2 * np.pi * np.outer([2, 6, 10, 20, 44], t))
        fractions = (
            [0.10, 0.30, 0.25, 0.25, 0.10]
            if stage == SleepStage.N1
            else [0.25, 0.25, 0.20, 0.20, 0.10]
        )
        signal = np.sqrt(fractions) @ tones
    elif stage == SleepStage.N3:
        signal = 0.8 * np.sin(2 * np.pi * 1.5 * t) + 0.3 * np.sin(2 * np.pi * 0.8 * t)
    elif stage == SleepStage.REM:
        signal = 0.4 * np.sin(2 * np.pi * 6 * t) + 0.3 * np.sin(2 * np.pi * 15 * t)
    else:
        signal = np.zeros(n_samples)
    return signal + rng.normal(0, 0.15, n_samples)


if __name__ == "__main__":
    unittest.main()

__all__ = [
    "unittest",
    "np",
    "SleepStageDetector",
    "SleepStage",
    "CircadianOptimizer",
    "Chronotype",
    "get_protocol",
    "list_protocols",
    "SleepOptimizer",
    "SleepOptimizerConfig",
    "SleepReportGenerator",
    "SleepReport",
    "DetectorConfig",
    "STAGE_SIGNATURES",
    "EEG_BANDS",
    "StageAudioParams",
    "PROTOCOL_REGISTRY",
    "SleepTick",
    "generate_stage_eeg",
]
