# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Scores and recommendations from recorded sample sequences

"""Feed signals through complete sessions and check the reports against the observed stages."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.sleep import (
    SleepOptimizer,
    SleepOptimizerConfig,
    SleepProtocol,
    SleepReport,
    SleepReportGenerator,
    SleepStage,
)

# One second at 256 Hz. Each row is a tone in a different band.
_TONES = np.sin(2 * np.pi * np.outer([2, 6, 10, 20, 44], np.arange(256) / 256))
_SIGNALS = {
    SleepStage.WAKE: _TONES[2] + _TONES[3],
    SleepStage.N1: np.sqrt([2, 6, 5, 5, 2]) @ _TONES,
    SleepStage.N2: np.sqrt([5, 5, 4, 4, 2]) @ _TONES,
    SleepStage.N3: _TONES[0],
}


def _record(
    blocks: list[tuple[SleepStage, int]], targets: dict[SleepStage, float], seconds: int = 1
) -> SleepReport:
    """Play consecutive blocks of tones through the detector and finish the session.

    Parameters
    ----------
    blocks : list[tuple[SleepStage, int]]
        Signal and number of intervals for each block. The detector votes over five intervals.
    targets : dict[SleepStage, float]
        Fraction of the session assigned to each target.
    seconds : int, default=1
        Duration of one interval.

    Returns
    -------
    SleepReport
        Report of the stages the optimiser detected.
    """
    count = sum(length for _, length in blocks)
    protocol = SleepProtocol(
        name="recording", stage_targets=targets, total_duration_min=count * seconds / 60
    )
    session = SleepOptimizer(
        protocol, SleepOptimizerConfig(fft_window=256, stage_check_interval=seconds * 256)
    )
    session.start_session()
    for stage, intervals in blocks:
        samples = np.tile(_SIGNALS[stage], seconds)
        for _ in range(intervals):
            session.add_samples(samples)
            assert session.check_and_adapt() is not None
    assert len(session.stop_session()) == count
    return SleepReportGenerator.generate(session)


@pytest.mark.parametrize(
    ("interval", "checks", "minutes"),
    [(96, 20, 0.125), (128, 27, 0.225), (192, 14, 0.175), (384, 3, 0.075)],
)
def test_one_stage_lasts_for_the_entire_recording(
    interval: int, checks: int, minutes: float
) -> None:
    """The single stage, onset latency and session end share the same sample clock."""
    session = SleepOptimizer(
        "insomnia_relief",
        SleepOptimizerConfig(sample_rate=256, fft_window=256, stage_check_interval=interval),
    )
    session.start_session()
    for _ in range(checks):
        session.add_samples(np.zeros(interval))
        tick = session.check_and_adapt()
        assert tick is not None and tick.current_stage is SleepStage.WAKE
    history = session.stop_session()
    assert len(history) == checks
    assert history[-1].elapsed_min == minutes
    report = SleepReportGenerator.generate(session)
    assert report.total_duration_min == round(minutes, 2)
    assert report.sleep_onset_latency_min == report.total_duration_min
    assert report.stage_durations_min["WAKE"] == report.total_duration_min
    assert session.get_stage_durations()[SleepStage.WAKE] == minutes


def test_full_agreement_for_the_whole_session() -> None:
    """Ten intervals of N2 meet the only target, earning the full score."""
    report = _record([(SleepStage.N2, 10)], {SleepStage.N2: 1.0})
    assert report.hypnogram == [SleepStage.N2] * 10
    assert (report.quality_score, report.grade) == (100.0, "A")
    assert report.recommendations == ["Excellent session! Keep your current routine."]


def test_a_change_of_target_halfway_costs_twenty_points() -> None:
    """The signal stays in N2 when the target moves to N3."""
    report = _record([(SleepStage.N2, 10)], {SleepStage.N2: 0.5, SleepStage.N3: 0.5})
    assert report.stage_percentages["N2"] == 100.0
    assert (report.quality_score, report.grade) == (80.0, "B")


def test_fifty_percent_efficiency_earns_less_than_the_maximum() -> None:
    """The first five decisions are WAKE and the last five match the target."""
    report = _record([(SleepStage.WAKE, 3), (SleepStage.N3, 7)], {SleepStage.N3: 1.0})
    assert report.hypnogram == [SleepStage.WAKE] * 5 + [SleepStage.N3] * 5
    assert report.sleep_efficiency_pct == 50.0
    # Agreement 20, efficiency 25 × 50/85, onset 20, awakenings 15.
    assert (report.quality_score, report.grade) == (69.71, "C")


@pytest.mark.parametrize("matches,score,grade", [(4, 59.84, "D"), (5, 60.0, "C"), (6, 60.16, "C")])
def test_five_matches_reach_the_exact_grade_boundary(
    matches: int, score: float, grade: str
) -> None:
    """At five matches the two fractional contributions sum to exactly 25 points."""
    # Put the target change halfway between two checks. Only early WAKE checks match.
    wake_target = (matches + 0.5) / 248
    report = _record(
        [(SleepStage.WAKE, 42), (SleepStage.N3, 206)],
        {SleepStage.WAKE: wake_target, SleepStage.N2: 1 - wake_target},
    )
    assert report.hypnogram == [SleepStage.WAKE] * 44 + [SleepStage.N3] * 204
    assert report.wakeups == 0
    # 40 × 5/248 + 25 × (204/248)/(85/100) + 20 + 15 = 60.
    assert (report.quality_score, report.grade) == (score, grade)


@pytest.mark.parametrize(
    "efficiency,score,grade", [(84, 59.71, "D"), (85, 60.0, "C"), (86, 60.0, "C")]
)
def test_efficiency_earns_at_most_twenty_five_points(
    efficiency: int, score: float, grade: str
) -> None:
    """With no matches, the 85 percent cap decides whether the score reaches 60."""
    # The first two slow intervals still have a majority of WAKE votes.
    report = _record(
        [(SleepStage.WAKE, 98 - efficiency), (SleepStage.N3, efficiency + 2)], {SleepStage.N2: 1.0}
    )
    assert report.sleep_efficiency_pct == efficiency
    assert (report.quality_score, report.grade) == (score, grade)


def test_twenty_minutes_awake_then_ten_minutes_of_unmatched_sleep() -> None:
    """A third of the session is asleep, so the efficiency contributes just under ten points."""
    report = _record([(SleepStage.WAKE, 18), (SleepStage.N1, 12)], {SleepStage.N2: 1.0}, 60)
    assert report.hypnogram == [SleepStage.WAKE] * 20 + [SleepStage.N1] * 10
    assert report.sleep_onset_latency_min == 20.0
    assert not any("onset" in note for note in report.recommendations)
    assert (report.quality_score, report.grade) == (41.47, "D")


def test_a_whole_session_awake_has_no_efficiency_points() -> None:
    """Forty minutes without sleep leave only the onset and awakening components."""
    report = _record([(SleepStage.WAKE, 40)], {SleepStage.N2: 1.0}, 60)
    assert (report.sleep_efficiency_pct, report.sleep_onset_latency_min) == (0.0, 40.0)
    assert (report.quality_score, report.grade) == (21.67, "F")


@pytest.mark.parametrize("awake_seconds", [1199, 1200, 1201])
def test_onset_notice_starts_strictly_after_twenty_minutes(awake_seconds: int) -> None:
    """One-second intervals must not accumulate enough drift to cross the boundary."""
    report = _record(
        [(SleepStage.WAKE, awake_seconds - 2), (SleepStage.N3, 5)], {SleepStage.N3: 1.0}
    )
    assert report.sleep_onset_latency_min == round(awake_seconds / 60, 2)
    assert any("onset" in note for note in report.recommendations) == (awake_seconds > 1200)


def test_several_awake_intervals_in_a_row_count_as_one_awakening() -> None:
    """Three sustained returns to wakefulness produce three awakenings and one notice."""
    blocks = [(SleepStage.N2, 5)] + [(SleepStage.WAKE, 5), (SleepStage.N2, 5)] * 3
    report = _record(blocks, {SleepStage.N2: 1.0})
    assert report.hypnogram.count(SleepStage.WAKE) == 15
    assert report.wakeups == 3
    assert report.reinductions == 3
    assert sum("3 awakenings" in note for note in report.recommendations) == 1


def test_an_all_n2_session_misses_both_n3_and_rem_targets() -> None:
    """The report compares the measured fractions with the requested ones."""
    report = _record(
        [(SleepStage.N2, 10)], {SleepStage.N2: 0.5, SleepStage.N3: 0.3, SleepStage.REM: 0.2}
    )
    assert report.stage_percentages["N3"] == report.stage_percentages["REM"] == 0.0
    assert any("N3" in note and "30.0%" in note for note in report.recommendations)
    assert any("REM" in note and "20.0%" in note for note in report.recommendations)


def test_exactly_seventy_percent_of_the_target_does_not_raise_a_shortfall() -> None:
    """The same stage share over four minutes and one minute gives the same advice."""
    for duration in (60, 240):
        slow = duration * 7 // 10 - 2
        report = _record(
            [(SleepStage.N3, slow), (SleepStage.WAKE, duration - slow)], {SleepStage.N3: 1.0}
        )
        assert report.hypnogram.count(SleepStage.N3) * 10 == duration * 7
        assert report.stage_percentages["N3"] == 70.0
        assert not any("N3" in note for note in report.recommendations)
