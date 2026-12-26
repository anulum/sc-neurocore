# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demo: closed-loop sleep optimisation with simulated EEG

"""Run the sleep optimiser through a simulated night.

The EEG is noise with the band shares that the detector expects for each stage, no sound
is played, and nothing here says anything about the sleep of a person. The demonstration
compares the detected stages with the simulated ones and prints the report of the night.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle, islice

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.sleep import (
    SleepOptimizer,
    SleepOptimizerConfig,
    SleepReport,
    SleepReportGenerator,
    SleepStage,
)
from sc_neurocore.sleep.sleep_stage_detector import EEG_BANDS, STAGE_SIGNATURES

SAMPLE_RATE = 256
EPOCH_SECONDS = 30
CYCLE_MINUTES = (
    (SleepStage.WAKE, 5),
    (SleepStage.N1, 10),
    (SleepStage.N2, 20),
    (SleepStage.N3, 25),
    (SleepStage.N2, 15),
    (SleepStage.REM, 15),
)


@dataclass(frozen=True)
class SleepDemoResult:
    """Outcome of the simulated night.

    Attributes
    ----------
    agreement : float
        Share of the epochs in which the detected stage is the simulated one.
    report : SleepReport
        Report of the optimiser on the detected stages.
    """

    agreement: float
    report: SleepReport


def simulated_stages(minutes: int) -> list[SleepStage]:
    """Repeat a cycle of 90 minutes, one stage for every epoch of 30 seconds.

    Parameters
    ----------
    minutes : int
        Length of the night.

    Returns
    -------
    list[SleepStage]
        Stages of the epochs.
    """
    pattern = [
        stage for stage, duration in CYCLE_MINUTES for _ in range(duration * 60 // EPOCH_SECONDS)
    ]
    return list(islice(cycle(pattern), minutes * 60 // EPOCH_SECONDS))


def generate_eeg_epoch(
    stage: SleepStage,
    n_samples: int = 256,
    sample_rate: int = 256,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Draw noise with the band shares of a stage.

    Parameters
    ----------
    stage : SleepStage
        Stage whose signature the noise has.
    n_samples : int, default=256
        Length of the epoch. The frequencies of a short one lie far apart, and a band between two of
        them has no part in the noise.
    sample_rate : int, default=256
        Samples per second.
    rng : np.random.Generator | None, default=None
        Source of the random phases. Without one every epoch is another.

    Returns
    -------
    NDArray[np.float64]
        One epoch, with a variance of 1 if every band has a part in it.
    """
    generator = np.random.default_rng(rng)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    spectrum = np.zeros(frequencies.size, dtype=np.complex128)
    for share, (low, high) in zip(STAGE_SIGNATURES[stage], EEG_BANDS.values(), strict=True):
        band = (frequencies >= low) & (frequencies < min(high, sample_rate / 2.0))
        if band.any():
            phases = 2.0 * np.pi * generator.random(band.sum())
            spectrum[band] = np.sqrt(share / band.sum()) * np.exp(1j * phases)
    return np.asarray(np.fft.irfft(spectrum, n_samples) * n_samples / np.sqrt(2.0))


def run_demo(minutes: int = 480) -> SleepDemoResult:
    """Simulate a night with the protocol ``insomnia_relief`` and print its report.

    Parameters
    ----------
    minutes : int, default=480
        Length of the night.

    Returns
    -------
    SleepDemoResult
        The agreement and the report that the lines show.
    """
    interval = SAMPLE_RATE * EPOCH_SECONDS
    optimizer = SleepOptimizer(
        "insomnia_relief",
        SleepOptimizerConfig(
            sample_rate=SAMPLE_RATE, fft_window=interval, stage_check_interval=interval
        ),
    )
    optimizer.start_session()
    rng = np.random.default_rng(42)
    stages = simulated_stages(minutes)
    print("  Time  Simulated  Detected  Target  Binaural beat")
    for epoch, stage in enumerate(stages):
        optimizer.add_samples(generate_eeg_epoch(stage, interval, SAMPLE_RATE, rng))
        tick = optimizer.check_and_adapt()
        if tick is not None and epoch % 60 == 59:
            print(
                f"{tick.elapsed_min:4.0f} min  {stage.name:<9}  {tick.current_stage.name:<8}  "
                f"{tick.target_stage.name:<6}  {tick.audio_params.binaural_hz:4.1f} Hz"
            )
    detected = [tick.current_stage for tick in optimizer.stop_session()]
    agreement = float(np.mean([a is b for a, b in zip(stages, detected, strict=True)]))
    report = SleepReportGenerator.generate(optimizer)

    print(f"Detected stage equals the simulated one in {agreement:.1%} of {len(stages)} epochs")
    for name, share in report.stage_percentages.items():
        print(f"{name:<4} {share:5.1f}% (protocol {report.stage_targets[name]:.0f}%)")
    print(f"Awakenings {report.wakeups}, re-induction sequences {report.reinductions}")
    print(f"Quality score {report.quality_score:.1f} of 100, grade {report.grade}")
    return SleepDemoResult(agreement, report)


if __name__ == "__main__":
    run_demo()
