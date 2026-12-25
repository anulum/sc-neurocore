# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the window of the spike-triggered average

"""Hold the service's spike-triggered average to the rule that the page draws.

``fixtures/studio_sta_cases.json`` states runs with the steps on each side of the window,
the spikes used and left out, and the average. The page is tested with the same file.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.studio.analysis import spike_triggered_average

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "studio_sta_cases.json").read_text(encoding="utf-8")
)
HALF_WINDOW_MS = 10.0


def _series(stated: list[float] | dict[str, Any]) -> list[float]:
    """Return a list of the table, or the ramp that stands for one."""
    if isinstance(stated, list):
        return [float(value) for value in stated]
    return [stated["first"] + stated["step"] * index for index in range(stated["count"])]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_service_agrees_with_the_common_table(case: dict[str, Any]) -> None:
    """The window, both counts and the average are those that the page shows."""
    answer = spike_triggered_average(
        [], _series(case["samples"]), case["spikes"], case["dt"], 2 * HALF_WINDOW_MS
    )

    steps = case["steps"]
    assert (answer["n_spikes"], answer["n_left_out"]) == (case["used"], case["left_out"])
    assert answer["requested_half_window_ms"] == HALF_WINDOW_MS
    assert answer["half_window_ms"] == steps * case["dt"]
    if "average" in case:
        assert answer["average"] == pytest.approx(_series(case["average"]), rel=1e-9, abs=0)
        assert answer["time_ms"] == [(step - steps) * case["dt"] for step in range(2 * steps)]
        assert answer["reason"] is None
        domain = "partial" if case["left_out"] else "complete"
    else:
        assert (answer["average"], answer["time_ms"]) == ([], [])
        assert answer["reason"]
        domain = "empty"
    assert answer["contract"]["domain"] == domain
    assert answer["contract"]["domain_detail"] == {
        "spikes": len(case["spikes"]),
        "windows_used": case["used"],
    }


@pytest.mark.parametrize("dt", [0.01, 0.05])
@pytest.mark.parametrize(("duration_ms", "half_window_ms"), [(100.0, 10.0), (10.0, 2.5)])
def test_the_window_does_not_depend_on_the_step(
    dt: float, duration_ms: float, half_window_ms: float
) -> None:
    """The same run has the same window in milliseconds, however finely it was computed."""
    samples = [math.sin(step * dt) for step in range(round(duration_ms / dt))]
    middle = len(samples) // 2
    answer = spike_triggered_average([], samples, [middle, middle + 1], dt)

    assert answer["half_window_ms"] == pytest.approx(half_window_ms, rel=1e-12)
    assert answer["contract"]["definition"] == (
        f"mean of the trace over ±{half_window_ms:g} ms around each spike whose window lies"
        " inside the trace"
    )


@pytest.mark.parametrize(
    ("steps", "spikes", "reason"),
    [
        (8, [], "The run has 0 spikes, 0 with a whole window of ±2 ms. An average needs two."),
        (8, [4], "The run has 1 spike, 1 with a whole window of ±2 ms. An average needs two."),
        (8, [0, 4], "The run has 2 spikes, 1 with a whole window of ±2 ms. An average needs two."),
        (3, [1, 2], "A run of 3 steps has no room for a window."),
        (1, [0], "A run of 1 step has no room for a window."),
    ],
)
def test_an_answer_without_an_average_says_why(steps: int, spikes: list[int], reason: str) -> None:
    """The sentence names all spikes and those that have a whole window."""
    answer = spike_triggered_average([], [0.0] * steps, spikes, 1.0)
    assert (answer["average"], answer["reason"]) == ([], reason)


@pytest.mark.parametrize("value", [0.0, -0.1, math.inf, math.nan])
def test_a_clock_or_window_that_is_no_length_is_refused(value: float) -> None:
    """Neither can be zero, negative or without an end."""
    for dt, window_ms in ((value, 20.0), (0.1, value)):
        with pytest.raises(ValueError, match="dt and window_ms must be finite and positive"):
            spike_triggered_average([], [0.0] * 8, [2, 4], dt, window_ms)


@given(
    samples=st.lists(st.floats(-1e6, 1e6), min_size=0, max_size=60),
    marks=st.lists(st.booleans(), min_size=60, max_size=60),
    dt=st.floats(1e-3, 40.0),
    window_ms=st.floats(1e-3, 200.0),
)
def test_every_answer_follows_the_rule(
    samples: Sequence[float], marks: Sequence[bool], dt: float, window_ms: float
) -> None:
    """No window leaves the run or passes a quarter of it, and every spike is counted once."""
    spikes = [step for step in range(len(samples)) if marks[step]]
    answer = spike_triggered_average([], samples, spikes, dt, window_ms)

    side = round(answer["half_window_ms"] / dt)
    assert side <= len(samples) // 4
    assert side * dt <= max(window_ms / 2 * (1 + 1e-9) + 1e-9 * dt, dt)
    assert answer["n_spikes"] + answer["n_left_out"] == len(spikes)
    whole = [spike for spike in spikes if side and spike >= side and spike + side <= len(samples)]
    assert answer["n_spikes"] == len(whole)
    expected = 2 * side if len(whole) >= 2 else 0
    assert (len(answer["average"]), len(answer["time_ms"])) == (expected, expected)
    for offset, value in enumerate(answer["average"]):
        column = [samples[spike - side + offset] for spike in whole]
        assert value == pytest.approx(math.fsum(column) / len(column), rel=1e-9, abs=1e-6)
