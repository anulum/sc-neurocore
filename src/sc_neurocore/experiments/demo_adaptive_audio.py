# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Adaptive Audio Demo -- SSGF + EVS Closed-Loop

"""Find the rhythm of a simulated listener by sweeping the target of the audio engine.

The listener has a steady alpha rhythm that is stronger than during the baseline and does
not react to the engine; no sound is played and no measured EEG takes part. In its first
phase the engine moves its target slowly, and the score is highest where the target meets
the rhythm. The profile of the listener keeps this target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.audio.adaptive_engine import AdaptiveAudioEngine, AdaptiveSessionReport
from sc_neurocore.audio.evs_engine import EVSConfig, EVSEngine
from sc_neurocore.audio.ssgf_engine import SSGFConfig, SSGFEngine
from sc_neurocore.audio.user_profile import Chronotype, UserProfile

SAMPLE_RATE = 256
SAMPLES_PER_TICK = 128


@dataclass(frozen=True)
class AudioDemoResult:
    """Outcome of the sweep.

    Attributes
    ----------
    targets : NDArray[np.float64]
        Target frequency of the engine at each tick, in hertz.
    scores : NDArray[np.float64]
        Entrainment score at each tick, from 0 to 100.
    found : float
        Target with the highest score, in hertz.
    report : AdaptiveSessionReport
        Report of the engine.
    profile : UserProfile
        Profile of the listener after the session.
    """

    targets: NDArray[np.float64]
    scores: NDArray[np.float64]
    found: float
    report: AdaptiveSessionReport
    profile: UserProfile


def simulated_eeg(
    rhythm: float, amplitude: float, samples: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Add noise to a sine wave.

    Parameters
    ----------
    rhythm : float
        Frequency of the wave in hertz.
    amplitude : float
        Amplitude of the wave. The noise has a standard deviation of 0.3.
    samples : int
        Number of samples at 256 per second.
    rng : np.random.Generator
        Source of the noise.

    Returns
    -------
    NDArray[np.float64]
        The simulated voltage.
    """
    times = np.arange(samples) / SAMPLE_RATE
    noise = rng.normal(0.0, 0.3, samples)
    return np.asarray(amplitude * np.sin(2.0 * np.pi * rhythm * times) + noise)


def run_demo(rhythm: float = 9.0, ticks: int = 150) -> AudioDemoResult:
    """Run the first phase of an adaptive session and print the sweep.

    Parameters
    ----------
    rhythm : float, default=9.0
        Frequency of the listener in hertz.
    ticks : int, default=150
        Updates of the engine, two per second. After 150 the target has been everywhere
        between 5 and 15 Hz.

    Returns
    -------
    AudioDemoResult
        What the lines show.
    """
    rng = np.random.default_rng(42)
    profile = UserProfile(user_id="demo", chronotype=Chronotype.BEAR)
    scorer = EVSEngine(EVSConfig(sample_rate=SAMPLE_RATE, baseline_duration_s=4.0))
    engine = AdaptiveAudioEngine(SSGFEngine(SSGFConfig(seed=42)), scorer, profile)
    print(f"Target of the profile: {profile.get_best_target_hz():.1f} Hz")

    scorer.start_baseline()
    for voltage in simulated_eeg(rhythm, 0.2, 4 * SAMPLE_RATE, rng):
        scorer.add_sample(voltage)

    snapshots = []
    session = simulated_eeg(rhythm, 1.0, ticks * SAMPLES_PER_TICK, rng)
    for chunk in session.reshape(ticks, SAMPLES_PER_TICK):
        for voltage in chunk:
            scorer.add_sample(voltage)
        snapshot = scorer.compute()
        assert snapshot is not None
        audio = engine.on_evs_update(snapshot)
        snapshots.append(snapshot)
        if len(snapshots) % 15 == 0:
            print(
                f"Tick {len(snapshots):3d}: target {snapshot.target_hz:4.1f} Hz, "
                f"score {snapshot.evs_score:4.1f}, coherence {audio['intensity']:.2f}"
            )

    targets = np.array([snapshot.target_hz for snapshot in snapshots])
    scores = np.array([snapshot.evs_score for snapshot in snapshots])
    found = float(targets[scores.argmax()])
    report = engine.get_session_report()
    profile.update_from_session(report.avg_evs, report.peak_evs, best_target_hz=found)
    print(
        f"Highest score {scores.max():.1f} at {found:.1f} Hz, rhythm of the listener {rhythm:.1f} Hz"
    )
    print(
        f"Verified {report.verified_pct:.0f}% of {report.total_ticks} ticks, grade {report.grade}"
    )
    print(f"New target of the profile: {profile.get_best_target_hz():.1f} Hz")
    return AudioDemoResult(targets, scores, found, report, profile)


if __name__ == "__main__":
    run_demo()
