# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that the plots show the recording they are given

"""Compare what each plot draws with the recording, the projection or the network behind it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sc_neurocore.network.monitor import SpikeMonitor, StateMonitor
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection
from sc_neurocore.network.stimulus import PoissonInput
from sc_neurocore.viz import plots
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _no_figure_stays_open() -> Iterator[None]:
    """Close what a test has drawn."""
    yield
    plt.close("all")


def _spikes(events: list[tuple[int, int]], *, steps: int, neurons: int = 4) -> SpikeMonitor:
    """Record spikes, each a neuron and a step, in a run of so many steps."""
    monitor = SpikeMonitor(Population("LapicqueNeuron", neurons))
    for neuron, step in events:
        monitor.record_event(neuron, step)
    monitor.advance_to(steps)
    return monitor


@pytest.fixture(name="run", scope="module")
def _run() -> tuple[SpikeMonitor, StateMonitor, StateMonitor]:
    """Run twenty driven neurons and record all of them, and the fifth and seventh alone."""
    population = Population("AdExNeuron", 20)
    drive = PoissonInput(n=20, rate_hz=500.0, weight=2000.0)
    drive.target = population
    spikes = SpikeMonitor(population)
    every = StateMonitor(population, ["v", "w"])
    chosen = StateMonitor(population, ["v", "w"], record=[5, 7])
    Network(population, drive, spikes, every, chosen).run(duration=0.103)
    assert spikes.count > 20
    return spikes, every, chosen


def test_the_raster_has_a_point_for_each_spike(
    run: tuple[SpikeMonitor, StateMonitor, StateMonitor],
) -> None:
    """The points are the recorded steps and neurons, on the axes of the caller."""
    _, own = plt.subplots()
    assert plots.raster_plot(run[0], ax=own) is own
    drawn = np.asarray(own.collections[0].get_offsets())
    np.testing.assert_array_equal(drawn, np.column_stack(run[0].raster_data()))


def test_a_trace_carries_the_number_of_its_neuron(
    run: tuple[SpikeMonitor, StateMonitor, StateMonitor],
) -> None:
    """Neurons that were recorded alone are drawn under their own numbers."""
    _, every, chosen = run
    for monitor, asked, expected in (
        (every, None, list(range(20))),
        (every, [3], [3]),
        (chosen, None, [5, 7]),
        (chosen, [7], [7]),
    ):
        lines = plots.voltage_trace(monitor, neuron_ids=asked).lines
        assert [line.get_label() for line in lines] == [f"N{neuron}" for neuron in expected]
        for line, neuron in zip(lines, expected, strict=True):
            np.testing.assert_array_equal(line.get_xdata(), every.t)
            np.testing.assert_array_equal(line.get_ydata(), every.traces["v"][:, neuron])


def test_a_phase_portrait_shows_the_named_neuron(
    run: tuple[SpikeMonitor, StateMonitor, StateMonitor],
) -> None:
    """The two variables come from the neuron in the title."""
    _, every, chosen = run
    for monitor in (every, chosen):
        axes = plots.phase_portrait(monitor, neuron_id=7)
        np.testing.assert_array_equal(axes.lines[0].get_xdata(), every.traces["v"][:, 7])
        np.testing.assert_array_equal(axes.lines[0].get_ydata(), every.traces["w"][:, 7])
        assert axes.get_title() == "Phase Portrait — Neuron 7"
    assert plots.phase_portrait(every, var_y="u").get_title() == "Phase Portrait (no data)"


@pytest.mark.parametrize("neuron", [0, 6, 20, -1])
def test_a_neuron_that_was_not_recorded_is_refused(
    neuron: int, run: tuple[SpikeMonitor, StateMonitor, StateMonitor]
) -> None:
    """No other neuron is shown in its place."""
    message = f"^neuron {neuron} is not among the 2 recorded neurons of this monitor$"
    with pytest.raises(ValueError, match=message):
        plots.voltage_trace(run[2], neuron_ids=[neuron])
    with pytest.raises(ValueError, match=message):
        plots.phase_portrait(run[2], neuron_id=neuron)
    if neuron in (20, -1):
        with pytest.raises(ValueError, match=" is not among the 20 recorded neurons "):
            plots.voltage_trace(run[1], neuron_ids=[neuron])


def test_a_refused_neuron_leaves_the_axes_empty(
    run: tuple[SpikeMonitor, StateMonitor, StateMonitor],
) -> None:
    """The recorded neurons before it are not drawn either."""
    _, axes = plt.subplots()
    with pytest.raises(ValueError, match="^neuron 6 is not among"):
        plots.voltage_trace(run[2], neuron_ids=[5, 6], ax=axes)
    assert not axes.has_data()


def test_the_histogram_covers_every_observed_step() -> None:
    """A silent end of the run is part of the picture."""
    axes = plots.firing_rate_plot(_spikes([(0, 0), (1, 9), (2, 10), (0, 14)], steps=33), bin_ms=10)
    assert [bar.get_height() for bar in axes.patches] == [2, 2, 0, 0]
    assert [bar.get_x() for bar in axes.patches] == [0, 10, 20, 30]


def test_the_activity_has_a_column_for_the_steps_that_are_left() -> None:
    """Three steps after the second bin are a bin of their own."""
    events = [(0, 0), (0, 4), (3, 9), (1, 10), (1, 19), (2, 20), (2, 22)]
    axes = plots.population_activity(_spikes(events, steps=23), bin_ms=10)
    np.testing.assert_array_equal(
        axes.images[0].get_array(), [[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 0, 0]]
    )


def test_the_intervals_of_one_neuron_are_counted() -> None:
    """Intervals of 3, 3 and 8 steps fill the two ends of the histogram."""
    monitor = _spikes([(1, 2), (1, 5), (0, 6), (1, 8), (1, 16)], steps=20)
    axes = plots.isi_histogram(monitor, 1, bins=5)
    assert [bar.get_height() for bar in axes.patches] == [2, 0, 0, 0, 1]
    assert plots.isi_histogram(monitor, 0).get_title() == "ISI N0 (fewer than two spikes)"


def test_the_correlogram_stands_at_the_lag_of_the_two_neurons() -> None:
    """The second neuron follows the first by three steps, and one bar says so."""
    first = [4, 17, 25, 38, 60]
    events = [(0, step) for step in first] + [(1, step + 3) for step in first]
    axes = plots.cross_correlogram(_spikes(events, steps=80), 0, 1, max_lag_ms=10)
    heights = np.array([bar.get_height() for bar in axes.patches])
    centres = np.array([bar.get_x() + bar.get_width() / 2 for bar in axes.patches])
    np.testing.assert_allclose(centres, np.arange(-10, 11))
    assert abs(centres[int(heights.argmax())]) == 3


def test_the_spectrum_has_its_peak_at_the_rate_of_the_neuron() -> None:
    """One spike in ten steps is a tenth of a cycle in a step, over the whole run."""
    monitor = _spikes([(0, step) for step in range(0, 200, 10)] + [(1, 5)], steps=250)
    line = plots.psd_plot(monitor, 0).lines[0]
    np.testing.assert_allclose(line.get_xdata(), np.arange(1, 126) / 250)
    assert line.get_xdata()[int(np.argmax(line.get_ydata()))] == pytest.approx(0.1)
    assert plots.psd_plot(monitor, 1).get_title() == "PSD N1 (too few spikes)"


@pytest.mark.parametrize("steps", [30, 161, 400])
def test_the_rate_of_one_spike_is_the_kernel_around_it(steps: int) -> None:
    """A recording may be shorter than the kernel, and the curve is as long as the recording."""
    line = plots.instantaneous_rate_plot(_spikes([(0, 12)], steps=steps), 0, sigma_ms=20).lines[0]
    np.testing.assert_array_equal(line.get_xdata(), np.arange(steps))
    distance = np.arange(steps) - 12.0
    kernel = np.exp(-0.5 * (np.arange(-80, 81) / 20.0) ** 2)
    expected = np.where(abs(distance) <= 80, np.exp(-0.5 * (distance / 20.0) ** 2), 0.0)
    np.testing.assert_allclose(line.get_ydata(), expected / kernel.sum(), atol=1e-15)


def test_a_run_without_a_spike_has_a_title_that_says_so() -> None:
    """Nothing is drawn, and the reader sees why."""
    silent = _spikes([], steps=50)
    for axes, title in (
        (plots.firing_rate_plot(silent), "Firing Rate (no spikes)"),
        (plots.population_activity(silent), "Population Activity (no spikes)"),
        (plots.instantaneous_rate_plot(silent, 2), "Rate N2 (no spikes)"),
        (plots.voltage_trace(StateMonitor(silent.population)), "Voltage Traces (no data)"),
    ):
        assert axes.get_title() == title and not axes.has_data()


@pytest.mark.parametrize("width", [0, -5, float("nan")])
def test_a_width_is_above_zero(width: float) -> None:
    """A bin or a kernel without a width has no picture."""
    monitor = _spikes([(0, 3), (0, 9)], steps=20)
    calls: list[tuple[str, Callable[..., Any], tuple[int, ...]]] = [
        ("bin_ms", plots.firing_rate_plot, ()),
        ("bin_ms", plots.population_activity, ()),
        ("sigma_ms", plots.instantaneous_rate_plot, (0,)),
    ]
    for name, plot, arguments in calls:
        with pytest.raises(ValueError, match=f"^{name} must be above zero, got {width!r}$"):
            plot(monitor, *arguments, **{name: width})


def test_the_weights_are_those_the_projection_applies() -> None:
    """Each row is what a spike of that neuron adds, two synapses to one target together."""
    source, target = Population("LapicqueNeuron", 3), Population("LapicqueNeuron", 4)
    synapses = (np.array([0, 3, 3, 5]), np.array([1, 1, 3, 0, 2]), np.array([0.5, 0.25, -1, 2, 3]))
    projection = Projection(source, target, weight=1.0, topology=synapses)
    axes = plots.weight_matrix(projection)
    drawn = np.asarray(axes.images[0].get_array())
    np.testing.assert_array_equal(drawn, [[0, 0.75, 0, -1], [0, 0, 0, 0], [2, 0, 3, 0]])
    for neuron in range(3):
        spike = np.zeros(3)
        spike[neuron] = 1.0
        np.testing.assert_array_equal(drawn[neuron], projection.propagate(spike))


def test_the_graph_has_an_arrow_for_each_projection_of_the_network() -> None:
    """A projection onto the same population is a loop with a size, not a point."""
    first, second = (Population("LapicqueNeuron", 2, label=label) for label in ("in", "out"))
    outside = Population("LapicqueNeuron", 2, label="outside")
    across, back, away = (
        Projection(source, target, weight=1.0)
        for source, target in ((first, second), (second, second), (second, outside))
    )
    network = Network(first, second, across, back)
    network.projections.append(away)
    axes = plots.network_graph(network)
    axes.figure.canvas.draw()
    assert [text.get_text() for text in axes.texts if text.get_text()] == ["in", "out"]
    arrows = [text.arrow_patch.get_window_extent() for text in axes.texts if text.arrow_patch]
    assert len(arrows) == 2
    assert arrows[0].width > 100
    assert arrows[1].width > 5 and arrows[1].height > 5
    assert plots.network_graph(Network()).get_title() == "Network (empty)"


def test_the_loop_of_a_single_population_is_in_the_picture() -> None:
    """The grey of an arrow appears with the projection only, and nothing is cut off."""
    alone = Population("LapicqueNeuron", 2, label="alone")
    grey = []
    for projections in ((), (Projection(alone, alone, weight=1.0),)):
        axes = plots.network_graph(Network(alone, *projections))
        axes.figure.canvas.draw()
        picture = np.asarray(axes.figure.canvas.buffer_rgba())[..., :3]
        grey.append(np.count_nonzero(np.all(picture == 128, axis=-1)))
    assert grey[0] == 0 and grey[1] > 20
    frame = axes.get_window_extent()
    (loop,) = (text.arrow_patch.get_window_extent() for text in axes.texts if text.arrow_patch)
    node = axes.collections[0].get_window_extent()
    for drawn in (loop, node):
        assert frame.x0 < drawn.x0 and drawn.x1 < frame.x1
        assert frame.y0 < drawn.y0 and drawn.y1 < frame.y1


def test_trains_are_compared_line_by_line() -> None:
    """Each train has a height and a label of its own."""
    trains = [np.array([1, 5, 9]), np.array([2, 5])]
    axes = plots.spike_train_comparison(trains, labels=["left", "right"])
    for index, points in enumerate(axes.collections):
        drawn = np.asarray(points.get_offsets())
        np.testing.assert_array_equal(drawn[:, 0], trains[index])
        assert set(drawn[:, 1]) == {index}
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["left", "right"]
    unnamed = plots.spike_train_comparison(trains).get_legend().get_texts()
    assert [text.get_text() for text in unnamed] == ["Train 0", "Train 1"]
    for labels in (["left"], []):
        with pytest.raises(ValueError, match=f"^2 trains need as many labels, got {len(labels)}$"):
            plots.spike_train_comparison(trains, labels=labels)


def test_without_matplotlib_a_plot_names_the_package(tmp_path: Path) -> None:
    """The module can be imported, and a call says what is missing."""
    python = reduced_interpreter(tmp_path / "reduced", withheld=["matplotlib"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "from sc_neurocore.viz import plots\n"
        "try:\n"
        "    plots.spike_train_comparison([])\n"
        "except ImportError as missing:\n"
        "    print(json.dumps({'available': plots.HAS_MPL, 'said': str(missing)}))\n",
    )
    assert answer == {
        "available": False,
        "said": "matplotlib is required for sc_neurocore.viz.plots",
    }
