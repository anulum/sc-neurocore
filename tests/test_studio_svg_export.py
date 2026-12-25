# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for SVG vector export

"""The Studio SVG trace export: structure, markers, units and downsampling of a recorded run."""

from __future__ import annotations

from xml.etree import ElementTree

import pytest

from sc_neurocore.studio.svg_export import traces_to_svg


Trace = tuple[list[float], dict[str, list[float]], list[int]]


@pytest.fixture()
def sample_trace() -> Trace:
    """Return a periodic voltage trace and its event indices."""
    time = [i * 0.1 for i in range(100)]
    states = {"v": [float(-65 + 30 * (i % 20 > 15)) for i in range(100)]}
    spikes = [i for i in range(100) if i % 20 == 16]
    return time, states, spikes


class TestTracesToSVG:
    """``traces_to_svg`` draws one recorded run as a self-contained SVG document."""

    def test_returns_valid_svg(self, sample_trace: Trace) -> None:
        """The export is one SVG document with its namespace declared."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes, model_name="LIFNeuron")
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")
        assert 'xmlns="http://www.w3.org/2000/svg"' in svg

    def test_contains_polyline(self, sample_trace: Trace) -> None:
        """The state trace is drawn as a polyline in the trace colour."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes)
        assert "<polyline" in svg
        assert 'stroke="#4fc3f7"' in svg

    def test_contains_axes(self, sample_trace: Trace) -> None:
        """The time axis is labelled and the state's unit is shown."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes, state_units={"v": "mV"})
        assert "time (ms)" in svg
        assert "mV" in svg

    def test_contains_spike_markers(self, sample_trace: Trace) -> None:
        """Recorded events are drawn in the marker colour."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes)
        assert 'stroke="#ff5252"' in svg

    def test_contains_legend(self, sample_trace: Trace) -> None:
        """The legend names the plotted state."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes)
        assert ">v</text>" in svg

    def test_model_name_watermark(self, sample_trace: Trace) -> None:
        """A given model name is written into the drawing."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes, model_name="AdExNeuron")
        assert "AdExNeuron" in svg

    def test_description_is_text_of_the_document(self, sample_trace: Trace) -> None:
        """Markup in a description stays text, and no description leaves no element."""
        time, states, spikes = sample_trace
        said = 'a < b & "c" </desc><rect/>'
        figure = ElementTree.fromstring(traces_to_svg(time, states, spikes, description=said))
        stated = figure.findall("{http://www.w3.org/2000/svg}desc")
        assert [element.text for element in stated] == [said]
        assert len(stated[0]) == 0
        assert "<desc>" not in traces_to_svg(time, states, spikes)

    def test_no_model_name_omits_watermark(self, sample_trace: Trace) -> None:
        """Without a model name the drawing carries no watermark."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, spikes, model_name="")
        assert "font-family" in svg  # still has axis labels
        # no model name watermark line at end
        lines = svg.strip().split("\n")
        assert 'text-anchor="end"' not in lines[-2]

    def test_multiple_state_variables(self) -> None:
        """Several states are drawn as separate, named traces."""
        time = [i * 0.1 for i in range(50)]
        states = {
            "v": [float(-65 + i) for i in range(50)],
            "w": [float(0.1 * i) for i in range(50)],
        }
        svg = traces_to_svg(time, states)
        assert svg.count("<polyline") == 2
        assert ">v</text>" in svg
        assert ">w</text>" in svg

    def test_empty_data_returns_no_data_svg(self) -> None:
        """An empty run gives a valid document that says there is no data."""
        svg = traces_to_svg([], {})
        assert "No data" in svg
        assert "<svg" in svg

    def test_custom_dimensions(self, sample_trace: Trace) -> None:
        """The requested width and height set the document size."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states, width=1200, height=600)
        assert 'width="1200"' in svg
        assert 'height="600"' in svg

    def test_no_spikes_omits_markers(self) -> None:
        """A run without events has no event markers."""
        time = [i * 0.1 for i in range(50)]
        states = {"v": [float(-65) for _ in range(50)]}
        svg = traces_to_svg(time, states, spikes=[])
        assert "#ff5252" not in svg

    def test_downsampling_for_large_traces(self) -> None:
        """A long trace is reduced to a bounded number of plotted points."""
        n = 10000
        time = [i * 0.01 for i in range(n)]
        states = {"v": [float(-65 + (i % 100)) for i in range(n)]}
        svg = traces_to_svg(time, states)
        # Should have <=2000 points in the polyline
        points_str = svg.split('points="')[1].split('"')[0]
        point_count = len(points_str.split(" "))
        assert point_count <= 2000

    def test_grid_lines(self, sample_trace: Trace) -> None:
        """Five lines are drawn in the grid colour."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states)
        assert svg.count('stroke="#1a1f2a"') == 5

    def test_y_axis_ticks(self, sample_trace: Trace) -> None:
        """Five text labels use the monospace font."""
        time, states, spikes = sample_trace
        svg = traces_to_svg(time, states)
        assert svg.count('font-family="monospace"') == 5


@pytest.mark.parametrize("length", [2000, 2001, 3999, 5000, 150000])
def test_polyline_fidelity(length: int) -> None:
    """Keep adjacent extrema in chronological order and both endpoints."""
    time = [float(i) for i in range(length)]
    v = [0.0] * length
    v[1], v[2], v[-1] = 10.0, -10.0, 5.0
    svg = traces_to_svg(time, {"v": v})
    points = svg.split('points="')[1].split('"')[0].split()
    assert len(points) <= 2000
    if length == 2000:
        assert len(points) == length
    assert points[0] == "60.0,190.0"
    assert points[-1] == "780.0,105.0"
    heights = [point.split(",")[1] for point in points]
    assert heights.index("20.0") < heights.index("360.0")
    assert ">State value</text>" in svg


def test_axis_units() -> None:
    """Only attribute a unit shared by all plotted states."""
    states = {"x": [1.0], "y": [2.0]}
    for units in ({"x": "mV"}, {"x": "mV", "y": "nA"}, {"x": "", "y": ""}):
        assert ">State value</text>" in traces_to_svg([0.0], states, state_units=units)
    svg = traces_to_svg([0.0], states, state_units={"x": "a&b", "y": "a&b"})
    assert ">a&amp;b</text>" in svg
