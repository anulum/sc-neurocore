# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike train visualization (pure matplotlib)

"""Spike train visualization: raster, voltage, ISI, cross-correlogram, PSD, and more."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:  # pragma: no cover
    HAS_MPL = False


def _require_mpl() -> None:
    if not HAS_MPL:
        raise ImportError("matplotlib is required for sc_neurocore.viz.plots")


def _get_ax(ax: Any) -> Any:
    """Return existing axes or create a new figure+axes pair."""
    if ax is not None:
        return ax
    _, ax = plt.subplots()
    return ax


def _positive(name: str, value: float) -> None:
    """Refuse a width in timesteps that is not above zero."""
    if not value > 0:
        raise ValueError(f"{name} must be above zero, got {value!r}")


def _column(state_monitor: Any, neuron_id: int) -> int:
    """Return the column of a neuron in the traces, which hold the recorded neurons only."""
    recorded = state_monitor.record
    if recorded is None:
        recorded = range(state_monitor.population.n)
    if neuron_id not in recorded:
        raise ValueError(
            f"neuron {neuron_id} is not among the {len(recorded)} recorded neurons of this monitor"
        )
    return int(recorded.index(neuron_id))


def raster_plot(
    spike_monitor: Any,
    ax: Any = None,
    color: str = "k",
    marker: str = ".",
    s: float = 1,
) -> Any:
    """Spike raster from a SpikeMonitor."""
    _require_mpl()
    ax = _get_ax(ax)
    times, ids = spike_monitor.raster_data()
    ax.scatter(times, ids, c=color, marker=marker, s=s, linewidths=0)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Neuron ID")
    ax.set_title("Spike Raster")
    return ax


def voltage_trace(state_monitor: Any, neuron_ids: Any = None, ax: Any = None) -> Any:
    """Membrane voltage traces from a StateMonitor.

    ``neuron_ids`` are neurons of the population, all recorded ones by default.
    """
    _require_mpl()
    ax = _get_ax(ax)
    traces = state_monitor.traces
    v = traces.get("v", np.empty((0, 0)))
    if v.size == 0:
        ax.set_title("Voltage Traces (no data)")
        return ax
    t = state_monitor.t
    if neuron_ids is None:
        neuron_ids = range(v.shape[1]) if state_monitor.record is None else state_monitor.record
    columns = {nid: _column(state_monitor, nid) for nid in neuron_ids}
    for nid, column in columns.items():
        ax.plot(t, v[:, column], label=f"N{nid}")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Membrane voltage")
    ax.set_title("Voltage Traces")
    ax.legend(fontsize="small")
    return ax


def firing_rate_plot(spike_monitor: Any, bin_ms: int = 10, ax: Any = None) -> Any:
    """Draw the population firing rate as spikes per bin of ``bin_ms`` timesteps."""
    _require_mpl()
    _positive("bin_ms", bin_ms)
    ax = _get_ax(ax)
    times, _ = spike_monitor.raster_data()
    if times.size == 0:
        ax.set_title("Firing Rate (no spikes)")
        return ax
    bins = np.arange(0, spike_monitor.observed_steps + bin_ms, bin_ms)
    ax.hist(times, bins=bins, color="steelblue", edgecolor="none")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Spike count")
    ax.set_title("Population Firing Rate")
    return ax


def isi_histogram(spike_monitor: Any, neuron_id: int, bins: int = 50, ax: Any = None) -> Any:
    """Inter-spike interval distribution for a single neuron."""
    _require_mpl()
    ax = _get_ax(ax)
    intervals = spike_monitor.isi(neuron_id)
    if intervals.size == 0:
        ax.set_title(f"ISI N{neuron_id} (fewer than two spikes)")
        return ax
    ax.hist(intervals, bins=bins, color="coral", edgecolor="none")
    ax.set_xlabel("ISI (timesteps)")
    ax.set_ylabel("Count")
    ax.set_title(f"ISI Distribution — Neuron {neuron_id}")
    return ax


def cross_correlogram(
    spike_monitor: Any, i: int, j: int, max_lag_ms: int = 50, ax: Any = None
) -> Any:
    """Spike cross-correlation between neurons *i* and *j*."""
    _require_mpl()
    ax = _get_ax(ax)
    corr, lags = spike_monitor.cross_correlation(i, j, max_lag=int(max_lag_ms))
    ax.bar(lags, corr, width=1.0, color="teal", edgecolor="none")
    ax.set_xlabel("Lag (timesteps)")
    ax.set_ylabel("Correlation")
    ax.set_title(f"Cross-Correlogram N{i}–N{j}")
    return ax


def population_activity(spike_monitor: Any, bin_ms: int = 5, ax: Any = None) -> Any:
    """Heatmap of spike counts per neuron in bins of ``bin_ms`` timesteps.

    The last bin holds the steps that are left and may be shorter.
    """
    _require_mpl()
    _positive("bin_ms", bin_ms)
    ax = _get_ax(ax)
    times, ids = spike_monitor.raster_data()
    if times.size == 0:
        ax.set_title("Population Activity (no spikes)")
        return ax
    n_bins = -(-spike_monitor.observed_steps // bin_ms)
    mat = np.zeros((spike_monitor.population.n, n_bins), dtype=np.float64)
    np.add.at(mat, (ids, times // bin_ms), 1)
    ax.imshow(mat, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xlabel(f"Time bin ({bin_ms} steps)")
    ax.set_ylabel("Neuron ID")
    ax.set_title("Population Activity")
    return ax


def phase_portrait(
    state_monitor: Any,
    var_x: str = "v",
    var_y: str = "w",
    neuron_id: int = 0,
    ax: Any = None,
) -> Any:
    """2-D phase-plane trajectory for a single neuron of the population."""
    _require_mpl()
    ax = _get_ax(ax)
    traces = state_monitor.traces
    x = traces.get(var_x, np.empty((0, 0)))
    y = traces.get(var_y, np.empty((0, 0)))
    if x.size == 0 or y.size == 0:
        ax.set_title("Phase Portrait (no data)")
        return ax
    column = _column(state_monitor, neuron_id)
    ax.plot(x[:, column], y[:, column], linewidth=0.8)
    ax.set_xlabel(var_x)
    ax.set_ylabel(var_y)
    ax.set_title(f"Phase Portrait — Neuron {neuron_id}")
    return ax


def weight_matrix(projection: Any, ax: Any = None, cmap: str = "RdBu_r") -> Any:
    """Draw the connectivity weights of a Projection as a heatmap.

    Several synapses between two neurons are added, as the projection adds their currents.
    """
    _require_mpl()
    ax = _get_ax(ax)
    n_src = projection.source.n
    n_tgt = projection.target.n
    dense = np.zeros((n_src, n_tgt), dtype=np.float64)
    sources = np.repeat(np.arange(n_src), np.diff(projection.indptr))
    np.add.at(dense, (sources, projection.indices), projection.data)
    im = ax.imshow(dense, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("Target neuron")
    ax.set_ylabel("Source neuron")
    ax.set_title("Weight Matrix")
    return ax


def network_graph(network: Any, ax: Any = None) -> Any:
    """Node/edge diagram of populations and projections.

    A projection of a population onto itself is a loop above its node.
    """
    _require_mpl()
    ax = _get_ax(ax)
    pops = network.populations
    n = len(pops)
    if n == 0:
        ax.set_title("Network (empty)")
        return ax
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = np.cos(angles), np.sin(angles)
    for idx, pop in enumerate(pops):
        ax.scatter(xs[idx], ys[idx], s=200, zorder=3)
        ax.annotate(pop.label, (xs[idx], ys[idx]), ha="center", va="bottom", fontsize=8)
    pop_index = {id(p): idx for idx, p in enumerate(pops)}
    for proj in network.projections:
        si = pop_index.get(id(proj.source))
        ti = pop_index.get(id(proj.target))
        if si is not None and si == ti:
            # An arrow whose ends lie outside the axes is left out, and arrows set no limits.
            ax.update_datalim([(xs[si] - 0.2, ys[si] - 0.1), (xs[si] + 0.2, ys[si] + 0.2)])
            ax.annotate(
                "",
                xy=(xs[ti] + 0.08, ys[ti]),
                xytext=(xs[si] - 0.08, ys[si]),
                arrowprops=dict(arrowstyle="->", color="gray", connectionstyle="arc3,rad=-1.5"),
            )
        elif si is not None and ti is not None:
            ax.annotate(
                "",
                xy=(xs[ti], ys[ti]),
                xytext=(xs[si], ys[si]),
                arrowprops=dict(arrowstyle="->", color="gray"),
            )
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title("Network Graph")
    ax.axis("off")
    return ax


def psd_plot(spike_monitor: Any, neuron_id: int, ax: Any = None) -> Any:
    """Power spectral density of a single neuron's spike train over all observed steps."""
    _require_mpl()
    ax = _get_ax(ax)
    trains = spike_monitor.spike_trains
    ts = trains.get(neuron_id, np.array([], dtype=np.int64))
    if ts.size < 2:
        ax.set_title(f"PSD N{neuron_id} (too few spikes)")
        return ax
    steps = spike_monitor.observed_steps
    binary = np.zeros(steps, dtype=np.float64)
    binary[ts] = 1.0
    freqs = np.fft.rfftfreq(steps)
    power = np.abs(np.fft.rfft(binary - binary.mean())) ** 2
    ax.semilogy(freqs[1:], power[1:], linewidth=0.7)
    ax.set_xlabel("Frequency (cycles/step)")
    ax.set_ylabel("Power")
    ax.set_title(f"PSD — Neuron {neuron_id}")
    return ax


def instantaneous_rate_plot(
    spike_monitor: Any, neuron_id: int, sigma_ms: int = 20, ax: Any = None
) -> Any:
    """Gaussian-kernel-smoothed instantaneous firing rate over all observed steps.

    ``sigma_ms`` is the width of the kernel in timesteps. Nothing is known before the first and
    after the last step, so the rate falls towards both ends.
    """
    _require_mpl()
    _positive("sigma_ms", sigma_ms)
    ax = _get_ax(ax)
    trains = spike_monitor.spike_trains
    ts = trains.get(neuron_id, np.array([], dtype=np.int64))
    if ts.size == 0:
        ax.set_title(f"Rate N{neuron_id} (no spikes)")
        return ax
    steps = spike_monitor.observed_steps
    binary = np.zeros(steps, dtype=np.float64)
    binary[ts] = 1.0
    kernel_width = int(4 * sigma_ms)
    kernel_x = np.arange(-kernel_width, kernel_width + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kernel_x / sigma_ms) ** 2)
    kernel /= kernel.sum()
    # "same" would have the length of the kernel where the recording is the shorter one.
    rate = np.convolve(binary, kernel, mode="full")[kernel_width : kernel_width + steps]
    ax.plot(np.arange(steps), rate, linewidth=0.8)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Rate (spikes/step)")
    ax.set_title(f"Instantaneous Rate — Neuron {neuron_id}")
    return ax


def spike_train_comparison(
    trains: list[np.ndarray[Any, Any]], labels: list[str] | None = None, ax: Any = None
) -> Any:
    """Overlay multiple spike trains as event plots.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Each element is a 1-D array of spike timesteps.
    labels : list[str] | None, default=None
        One label for each train.
    ax : Any, default=None
        The axes to draw on; new ones by default.

    Returns
    -------
    Any
        The axes with the plot.

    Raises
    ------
    ValueError
        If the number of labels is not the number of trains.
    """
    _require_mpl()
    if labels is not None and len(labels) != len(trains):
        raise ValueError(f"{len(trains)} trains need as many labels, got {len(labels)}")
    ax = _get_ax(ax)
    for idx, tr in enumerate(trains):
        lbl = labels[idx] if labels is not None else f"Train {idx}"
        y_vals = np.full_like(tr, idx, dtype=np.float64)
        ax.scatter(tr, y_vals, s=2, label=lbl, linewidths=0)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Train index")
    ax.set_title("Spike Train Comparison")
    ax.legend(fontsize="small")
    return ax
