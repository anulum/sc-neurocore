# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Adaptive audio demonstration

"""The sweep finds the rhythm that the simulated listener has."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.demo_adaptive_audio import run_demo, simulated_eeg


def test_the_signal_has_the_announced_rhythm_and_noise() -> None:
    """Twenty seconds have the power of the wave and the variance of the noise."""
    signal = simulated_eeg(9.0, 1.0, 20 * 256, np.random.default_rng(1))
    spectrum = np.abs(np.fft.rfft(signal)) * 2 / signal.size
    assert spectrum.argmax() == 9 * 20
    assert spectrum.max() == pytest.approx(1.0, abs=0.03)
    assert signal.var() == pytest.approx(0.5 + 0.3**2, rel=0.03)


@pytest.mark.parametrize("rhythm", [8.6, 12.0])
def test_the_sweep_finds_the_rhythm(rhythm: float) -> None:
    """The highest score is near the rhythm, and the profile keeps the target."""
    result = run_demo(rhythm)
    assert np.allclose(np.abs(np.diff(result.targets)), 0.1)
    assert result.targets.min() < 5.5
    assert result.targets.max() > 15.0
    assert result.found == result.targets[result.scores.argmax()]
    assert result.found == pytest.approx(rhythm, abs=0.4)
    assert result.scores[result.targets < 7.0].max() < 50.0 < result.scores.max()
    assert result.report.peak_evs == result.scores.max()
    assert result.report.avg_evs == pytest.approx(result.scores.mean())
    assert result.profile.get_best_target_hz() == result.found


def test_the_lines_show_the_session(capsys: pytest.CaptureFixture[str]) -> None:
    """A short session has two lines of the sweep and three of the outcome."""
    result = run_demo(rhythm=10.0, ticks=30)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Target of the profile: 10.0 Hz"
    for line, tick in zip(lines[1:3], (15, 30), strict=True):
        target, score = result.targets[tick - 1], result.scores[tick - 1]
        assert line.startswith(f"Tick {tick:3d}: target {target:4.1f} Hz, score {score:4.1f}, ")
    verified = result.report.verified_pct
    assert lines[3:] == [
        f"Highest score {result.scores.max():.1f} at {result.found:.1f} Hz, "
        "rhythm of the listener 10.0 Hz",
        f"Verified {verified:.0f}% of 30 ticks, grade {result.report.grade}",
        f"New target of the profile: {result.found:.1f} Hz",
    ]
