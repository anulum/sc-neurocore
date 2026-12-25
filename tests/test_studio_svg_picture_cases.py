# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the spikes and the axes of an exported figure

"""An exported figure shows every spike, says how many there are and labels any finite range."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.studio.svg_export import traces_to_svg

_SVG = "{http://www.w3.org/2000/svg}"
_LARGEST = sys.float_info.max
_CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "studio_svg_picture_cases.json").read_text("utf-8")
)
"""What a figure has to show; the tests of the Studio page read the same file."""


def _numbers(given: list[float] | dict[str, float]) -> list[float]:
    """Return a list as it is, and a rule as its equally spaced numbers."""
    if isinstance(given, list):
        return given
    return [given["first"] + given["step"] * index for index in range(int(given["count"]))]


def _marks(figure: str) -> list[str]:
    """Return the places of the spike marks in the order in which they were drawn."""
    lines = ElementTree.fromstring(figure).findall(f"{_SVG}line")
    return [line.attrib["x1"] for line in lines if line.attrib["stroke"] == "#ff5252"]


def _caption(figure: str) -> list[str]:
    """Return what the figure says at its lower right corner."""
    return [text for _, text in _texts(figure, x="780", y="395")]


def _axis(figure: str) -> list[tuple[str, str]]:
    """Return height and text of the labels beside the state axis, the lowest first."""
    return _texts(figure, x="55")


def _texts(figure: str, **place: str) -> list[tuple[str, str]]:
    """Return height and content of the texts that end at a place."""
    return [
        (text.attrib["y"], text.text or "")
        for text in ElementTree.fromstring(figure).findall(f"{_SVG}text")
        if text.get("text-anchor") == "end"
        and all(text.attrib[name] == value for name, value in place.items())
    ]


def _lines(figure: str) -> list[list[list[str]]]:
    """Return the corners of the line of each state."""
    return [
        [corner.split(",") for corner in line.attrib["points"].split()]
        for line in ElementTree.fromstring(figure).findall(f"{_SVG}polyline")
    ]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: str(case["name"]))
def test_a_figure_shows_what_the_common_table_says(case: dict[str, Any]) -> None:
    """The service draws each run of the table in the way that the table states."""
    spikes = _numbers(case["spike_times_ms"]) if "spike_times_ms" in case else None
    states = {name: _numbers(values) for name, values in case["states"].items()}
    figure = traces_to_svg(_numbers(case["time"]), states, spike_times_ms=spikes)
    marks = _marks(figure)
    shown = {
        "marks": marks
        if isinstance(case.get("marks"), list)
        else {"count": len(marks), "first": marks[0], "last": marks[-1]}
        if marks
        else None,
        "caption": next(iter(_caption(figure)), None),
        "axis": [text for _, text in _axis(figure)],
        "lines": dict(zip(states, _lines(figure))),
    }
    expected = {name: case[name] for name in shown.keys() & case.keys()}
    assert expected
    assert {name: shown[name] for name in expected} == expected


def test_the_labels_stand_at_the_grid_lines() -> None:
    """Each of the five texts belongs to one line of the grid, the lowest value below."""
    figure = traces_to_svg([0.0, 1.0], {"v": [1e17, 1e17 + 64]})
    grid = [
        float(line.attrib["y1"])
        for line in ElementTree.fromstring(figure).findall(f"{_SVG}line")
        if line.attrib["stroke"] == "#1a1f2a"
    ]
    assert [float(height) - 3 for height, _ in _axis(figure)] == grid[::-1]


def test_a_figure_that_was_given_no_spikes_does_not_count_them() -> None:
    """Saying that there are none would be a claim that nobody made."""
    figure = traces_to_svg([0.0, 1000.0], {"v": [0.0, 1.0]})
    assert _marks(figure) == _caption(figure) == []


def test_spikes_given_by_their_index_are_all_shown() -> None:
    """An index beyond the samples counts with the time step."""
    time = [0.5 * sample for sample in range(1001)]
    figure = traces_to_svg(time, {"v": [0.0] * 1001}, [*range(0, 1000, 4), 1000], dt=0.5)
    assert _caption(figure) == ["251 spikes"]
    assert _marks(figure)[-1] == "780.0"
    beyond = traces_to_svg([0.0, 10.0], {"v": [0.0, 1.0]}, [1, 4], dt=2.0)
    assert _marks(beyond) == ["780.0", "636.0"]


@pytest.mark.parametrize("fault", [math.nan, math.inf, -math.inf, _LARGEST])
def test_a_spike_without_a_place_is_refused(fault: float) -> None:
    """A mark cannot stand where the figure has no point."""
    with pytest.raises(ValueError, match="^every spike time must have a place on the time axis$"):
        traces_to_svg([0.0, 1.0], {"v": [0.0, 1.0]}, spike_times_ms=[0.5, fault])


@pytest.mark.parametrize(
    ("time", "values", "said"),
    [
        ([0.0, math.inf], [0.0, 1.0], "time values must be finite"),
        ([0.0, 1.0], [0.0], "state series 'v' length does not match time length"),
        ([0.0, 1.0], [0.0, math.nan], "state series 'v' contains non-finite values"),
    ],
)
def test_a_run_that_cannot_be_drawn_is_refused(
    time: list[float], values: list[float], said: str
) -> None:
    """The refusal names what is wrong with the run."""
    with pytest.raises(ValueError, match=f"^{said}$"):
        traces_to_svg(time, {"v": values})


@pytest.mark.parametrize(
    ("width", "height"),
    [(80, 400), (800, 60), (16385, 400), (800, 16385), (800.0, 400), (True, 400)],
)
def test_a_figure_needs_room_for_its_plot(width: Any, height: Any) -> None:
    """Sizes without a plot area, beyond the limit or of another type are refused."""
    with pytest.raises(ValueError, match="^width and height must be integers larger than plot"):
        traces_to_svg([0.0, 1.0], {"v": [0.0, 1.0]}, width=width, height=height)


@pytest.mark.parametrize("size", [(81, 61), (16384, 16384)])
def test_the_smallest_and_the_largest_figure_are_drawn(size: tuple[int, int]) -> None:
    """The limits themselves are allowed."""
    figure = traces_to_svg([0.0, 1.0], {"v": [0.0, 1.0]}, width=size[0], height=size[1])
    assert ElementTree.fromstring(figure).attrib["width"] == str(size[0])


_FINITE = st.floats(allow_nan=False, allow_infinity=False)


@given(
    values=st.lists(_FINITE, min_size=2, max_size=12),
    ends=st.lists(_FINITE, min_size=2, max_size=2, unique=True).map(sorted),
    parts=st.lists(st.floats(0.0, 1.0), max_size=40),
)
def test_every_finite_run_gives_a_whole_figure(
    values: list[float], ends: list[float], parts: list[float]
) -> None:
    """Every number of the figure is finite, inside it, and in the order of the values."""
    first, last = ends
    spikes = [min(max(first * (1.0 - part) + last * part, first), last) for part in parts]
    time = [first] + [last] * (len(values) - 1)
    figure = traces_to_svg(time, {"v": values}, spike_times_ms=spikes)
    ((*corners,),) = _lines(figure)
    drawn = [(float(x), float(y)) for x, y in corners]
    assert len(drawn) == len(values)
    assert all(60.0 <= x <= 780.0 and 20.0 <= y <= 360.0 for x, y in drawn)
    heights = [y for _, y in sorted(zip(values, (y for _, y in drawn)))]
    assert heights == sorted(heights, reverse=True)
    labels = [text for _, text in _axis(figure)]
    assert len(labels) == 5
    assert max(map(len, labels)) <= 10
    assert [float(text) for text in labels] == sorted(map(float, labels))
    marks = _marks(figure)
    assert all(60.0 <= float(x) <= 780.0 for x in marks)
    assert len({math.floor(float(x)) for x in marks}) >= len(marks) - 1
    (said,) = _caption(figure)
    counted = re.fullmatch(r"(no|\d+) spikes?(?:, (\d+) marks?)?", said)
    assert counted is not None
    assert (0 if counted[1] == "no" else int(counted[1])) == len(spikes)
    assert int(counted[2] or len(spikes)) == len(marks)
