# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sleep demonstration

"""The simulated night has the stages and the signals that it announces."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from sc_neurocore.experiments.demo_sleep_optimization import (
    generate_eeg_epoch,
    run_demo,
    simulated_stages,
)
from sc_neurocore.sleep import SleepStage
from sc_neurocore.sleep.sleep_stage_detector import EEG_BANDS, STAGE_SIGNATURES


def test_the_cycle_repeats_until_the_night_ends() -> None:
    """Ninety minutes have every stage; five more are the wakefulness of the next cycle."""
    cycle = Counter(simulated_stages(90))
    minutes = {stage: epochs / 2 for stage, epochs in cycle.items()}
    assert minutes == {
        SleepStage.WAKE: 5,
        SleepStage.N1: 10,
        SleepStage.N2: 35,
        SleepStage.N3: 25,
        SleepStage.REM: 15,
    }
    night = simulated_stages(95)
    assert night[180:] == [SleepStage.WAKE] * 10
    assert len(simulated_stages(480)) == 960


@pytest.mark.parametrize("stage", list(SleepStage))
def test_the_noise_has_the_band_shares_of_its_stage(stage: SleepStage) -> None:
    """Thirty seconds have a variance of 1, divided as the signature says."""
    signal = generate_eeg_epoch(stage, 7680, rng=np.random.default_rng(4))
    assert signal.shape == (7680,)
    assert signal.var() == pytest.approx(1.0)
    power = np.abs(np.fft.rfft(signal)) ** 2
    frequencies = np.fft.rfftfreq(7680, d=1 / 256)
    shares = [
        power[(frequencies >= low) & (frequencies < high)].sum() / power.sum()
        for low, high in EEG_BANDS.values()
    ]
    np.testing.assert_allclose(shares, STAGE_SIGNATURES[stage], atol=1e-12)


def test_a_band_without_a_frequency_has_no_part_in_a_short_epoch() -> None:
    """A quarter of a second has multiples of 4 Hz, and the delta band ends there."""
    signal = generate_eeg_epoch(SleepStage.N3, 64, 256, np.random.default_rng(5))
    delta, *others = STAGE_SIGNATURES[SleepStage.N3]
    assert signal.shape == (64,)
    assert signal.var() == pytest.approx(sum(others) / (delta + sum(others)))


def test_an_epoch_without_a_generator_is_another_each_time() -> None:
    """One second at 256 Hz, as an optimiser takes it by default."""
    first, second = generate_eeg_epoch(SleepStage.WAKE), generate_eeg_epoch(SleepStage.WAKE)
    assert first.shape == second.shape == (256,)
    assert not np.any(first == second)


def test_the_optimiser_follows_the_simulated_night(capsys: pytest.CaptureFixture[str]) -> None:
    """Each of the five changes shows two epochs late, after a majority of five."""
    result = run_demo(minutes=90)
    assert result.agreement == pytest.approx(1 - 5 * 2 / 180)
    report = result.report
    assert report.total_duration_min == 90.0
    assert report.stage_durations_min == {
        "WAKE": 6.0,
        "N1": 10.0,
        "N2": 35.0,
        "N3": 25.0,
        "REM": 14.0,
    }
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:4] for line in lines[1:4]] == [
        ["30", "min", "N2", "N2"],
        ["60", "min", "N3", "N3"],
        ["90", "min", "REM", "REM"],
    ]
    assert lines[4] == "Detected stage equals the simulated one in 94.4% of 180 epochs"
    assert lines[5] == "WAKE   6.7% (protocol 5%)"
    assert lines[-2] == "Awakenings 0, re-induction sequences 0"
    assert lines[-1] == f"Quality score {report.quality_score:.1f} of 100, grade {report.grade}"
