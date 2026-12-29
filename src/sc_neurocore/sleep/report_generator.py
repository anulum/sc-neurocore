# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Post-session sleep quality report generator

"""Post-session sleep quality report generator.

Analyses the tick history from a :class:`SleepOptimizer` session and
produces a composite quality score, letter grade, and actionable
recommendations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List

from .sleep_optimizer import SleepOptimizer
from .sleep_stage_detector import SleepStage

# ---------------------------------------------------------------------------
# Report data
# ---------------------------------------------------------------------------


@dataclass
class SleepReport:
    """Aggregate report for a completed sleep session.

    Attributes
    ----------
    total_duration_min : float, default=0.0
        Total session length in minutes.
    sleep_onset_latency_min : float, default=0.0
        Minutes from session start until the first non-WAKE epoch.
    sleep_efficiency_pct : float, default=0.0
        Percentage of total time spent asleep (non-WAKE).
    quality_score : float, default=0.0
        Composite quality score in ``[0, 100]``.
    stage_durations_min : Dict[str, float], default=field(default_factory=dict)
        Time (minutes) per stage.
    stage_percentages : Dict[str, float], default=field(default_factory=dict)
        Percentage of total time per stage.
    stage_targets : Dict[str, float], default=field(default_factory=dict)
        Protocol target percentages for comparison.
    hypnogram : List[int], default=field(default_factory=list)
        Stage codes per epoch.
    wakeups : int, default=0
        Number of runs of consecutive WAKE epochs after the first non-WAKE epoch.
    reinductions : int, default=0
        Number of re-induction sequences triggered.
    recommendations : List[str], default=field(default_factory=list)
        Plain-language suggestions.
    grade : str, default="F"
        Letter grade (A-F).
    """

    total_duration_min: float = 0.0
    sleep_onset_latency_min: float = 0.0
    sleep_efficiency_pct: float = 0.0
    quality_score: float = 0.0
    stage_durations_min: Dict[str, float] = field(default_factory=dict)
    stage_percentages: Dict[str, float] = field(default_factory=dict)
    stage_targets: Dict[str, float] = field(default_factory=dict)
    hypnogram: List[int] = field(default_factory=list)
    wakeups: int = 0
    reinductions: int = 0
    recommendations: List[str] = field(default_factory=list)
    grade: str = "F"


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class SleepReportGenerator:
    """Generate a :class:`SleepReport` from a completed optimiser session."""

    @staticmethod
    def generate(optimizer: SleepOptimizer) -> SleepReport:
        """Summarise the stages recorded over one session.

        Parameters
        ----------
        optimizer : SleepOptimizer
            Optimiser that collected the samples.

        Returns
        -------
        SleepReport
            Durations, stage shares and score. Efficiency earns up to 25 points,
            reaching the maximum at 85 percent. An empty session has score zero.
        """
        history = optimizer.get_history()
        if not history:
            return SleepReport()

        config = optimizer.config
        samples_per_minute = config.sample_rate * 60
        interval = config.stage_check_interval

        # --- basic metrics ---------------------------------------------------
        total_min = len(history) * interval / samples_per_minute
        hypnogram = optimizer.get_hypnogram()

        # Count intervals before converting to minutes. Repeated additions of a
        # fraction of a minute can move a session past an exact threshold.
        onset_intervals = 0
        for stage in hypnogram:
            if stage != SleepStage.WAKE:
                break
            onset_intervals += 1
        onset = Fraction(onset_intervals * interval) / Fraction(samples_per_minute)
        sol_min = float(onset)

        counts = Counter(hypnogram)
        dur_named = {
            stage.name: counts[stage] * interval / samples_per_minute for stage in SleepStage
        }
        pct_named = {
            stage.name: (100.0 * counts[stage] / len(history)) if total_min > 0 else 0.0
            for stage in SleepStage
        }

        # target percentages from protocol
        target_named: Dict[str, float] = {
            s.name: v * 100.0 for s, v in optimizer.protocol.stage_targets.items()
        }

        # sleep efficiency
        sleep_intervals = len(history) - counts[SleepStage.WAKE]
        efficiency = Fraction(100 * sleep_intervals, len(history)) if total_min > 0 else Fraction(0)

        # wakeups after sleep onset
        sleep_started = False
        wakeups = 0
        in_wake = False
        for tick in history:
            if not sleep_started:
                if tick.current_stage != SleepStage.WAKE:
                    sleep_started = True
                    in_wake = False
                continue
            if tick.current_stage == SleepStage.WAKE:
                if not in_wake:
                    wakeups += 1
                    in_wake = True
            else:
                in_wake = False

        reinductions = int(optimizer.get_state()["reinduction_count"])

        # Add the four components in points. A score exactly at a grade boundary
        # can fall just below it if we round the component ratios separately.
        match_count = sum(1 for t in history if t.stage_match)
        match_points = Fraction(40 * match_count, len(history)) if history else Fraction(0)
        efficiency_points = min(Fraction(25), 25 * efficiency / 85)
        wakeup_points = max(0, 15 - 3 * wakeups)

        # The first 15 minutes earn all 20 points. The score falls to 10 at
        # 30 minutes and to zero at an hour.
        if onset <= 15:
            onset_points = Fraction(20)
        elif onset <= 30:
            onset_points = 20 - (onset - 15) * 10 / 15
        else:
            onset_points = max(Fraction(0), 10 - (onset - 30) * 10 / 30)

        points = match_points + efficiency_points + onset_points + wakeup_points
        quality = max(Fraction(0), min(Fraction(100), points))

        # --- grade -----------------------------------------------------------
        if quality >= 90:
            grade = "A"
        elif quality >= 75:
            grade = "B"
        elif quality >= 60:
            grade = "C"
        elif quality >= 40:
            grade = "D"
        else:
            grade = "F"

        # --- recommendations -------------------------------------------------
        recs: List[str] = []

        n3_pct = pct_named.get("N3", 0.0)
        n3_target = target_named.get("N3", 0.0)
        if n3_pct < n3_target * 0.7:
            recs.append(
                f"Deep sleep (N3) was {n3_pct:.1f}% vs target {n3_target:.1f}%. "
                "Consider the deep_sleep_boost protocol or earlier bedtime."
            )

        rem_pct = pct_named.get("REM", 0.0)
        rem_target = target_named.get("REM", 0.0)
        if rem_pct < rem_target * 0.7:
            recs.append(
                f"REM sleep was {rem_pct:.1f}% vs target {rem_target:.1f}%. "
                "Try the rem_enhancement protocol or extend sleep duration."
            )

        if sol_min > 20.0:
            recs.append(
                f"Sleep onset took {sol_min:.1f} min. "
                "The insomnia_relief protocol may help reduce latency."
            )

        if wakeups > 2:
            recs.append(
                f"You had {wakeups} awakenings. "
                "Reduce caffeine/alcohol and ensure a dark, cool environment."
            )

        if not recs:
            recs.append("Excellent session! Keep your current routine.")

        # --- assemble --------------------------------------------------------
        return SleepReport(
            total_duration_min=round(total_min, 2),
            sleep_onset_latency_min=round(sol_min, 2),
            sleep_efficiency_pct=round(float(efficiency), 2),
            quality_score=round(float(quality), 2),
            stage_durations_min={k: round(v, 2) for k, v in dur_named.items()},
            stage_percentages={k: round(v, 2) for k, v in pct_named.items()},
            stage_targets={k: round(v, 2) for k, v in target_named.items()},
            hypnogram=hypnogram,
            wakeups=wakeups,
            reinductions=reinductions,
            recommendations=recs,
            grade=grade,
        )
