#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generated SpikeInterface unit trains

"""Compare lossless raster packets for three sets of simulated unit trains.

Run python examples/codec_benchmark_realistic.py --backend both with the
optional SpikeInterface package and the matching Rust extension installed.
Each column represents one unit. No electrode voltages or recording channels
are generated, encoded or used as the size baseline.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING or __package__:
    from examples._codec_comparison import measure, parser_for, report
else:
    from _codec_comparison import measure, parser_for, report


def raster_from_trains(trains: Sequence[NDArray[np.int64]], frames: int) -> NDArray[np.int8]:
    """Build a binary time-by-unit raster without changing the sample clock.

    Parameters
    ----------
    trains : Sequence[NDArray[np.int64]]
        One strictly increasing sequence of observed, zero-based sample numbers
        per sorted unit. An empty train represents a silent unit.
    frames : int
        Total sample count, including any silence after the last spike.

    Returns
    -------
    NDArray[np.int8]
        One column per supplied train, including empty trains.

    Raises
    ------
    ValueError
        For empty dimensions, missing or invalid indices, or events that would merge.
    """
    if frames <= 0 or not trains:
        raise ValueError("A raster needs frames and units")
    raster = np.zeros((frames, len(trains)), dtype=np.int8)
    for column, samples in enumerate(trains):
        if samples.ndim != 1 or samples.dtype.kind not in ("i", "u"):
            raise ValueError("Spike samples must be a one-dimensional integer array")
        if np.ma.is_masked(samples):
            raise ValueError("Spike samples must be fully observed")
        if np.any(samples < 0) or np.any(samples >= frames):
            raise ValueError("Spike outside the generated interval")
        if np.any(samples[1:] <= samples[:-1]):
            raise ValueError("Expected strictly increasing sample indices per unit")
        raster[samples, column] = 1
    return raster


def generate_realistic_raster(
    n_units: int,
    duration_s: float,
    *,
    fs: float = 30000.0,
    firing_range: tuple[float, float] = (1.0, 5.0),
    seed: int = 42,
) -> NDArray[np.int8]:
    """Use a single simulated SpikeInterface segment as a raster source.

    Parameters
    ----------
    n_units : int
        Number of distinct sorted units.
    duration_s : float
        Duration in seconds on the sample grid.
    fs : float, default=30000.0
        Sampling frequency in hertz.
    firing_range : tuple[float, float], default=(1.0, 5.0)
        Firing rate bounds supplied to SpikeInterface in hertz.
    seed : int, default=42
        Random seed for the sorting.

    Returns
    -------
    NDArray[np.int8]
        Events in SpikeInterface unit order, one row per sample.

    Raises
    ------
    ImportError
        If SpikeInterface or a required dependency is missing.
    ValueError
        If the unit count or clock is invalid or the duration ends between samples.
    """
    if n_units <= 0 or fs <= 0:
        raise ValueError("Unit count and sampling frequency must be positive")
    frames = duration_s * fs
    if frames <= 0 or not float(frames).is_integer():
        raise ValueError("Duration must span a positive whole number of samples")
    try:
        core = import_module("spikeinterface.core")
    except ImportError as exc:
        raise ImportError(f"SpikeInterface is required to generate unit trains ({exc})") from exc
    sorting = core.generate_sorting(
        num_units=n_units,
        sampling_frequency=fs,
        durations=[duration_s],
        firing_rates=firing_range,
        refractory_period_ms=4.0,
        seed=seed,
    )
    trains = [
        sorting.get_unit_spike_train(unit_id=uid, segment_index=0) for uid in sorting.unit_ids
    ]
    return raster_from_trains(trains, int(frames))


def bench_realistic(backend: str = "auto", json_lines: bool = False) -> None:
    """Use the same simulated spike trains in the suite and the standalone command.

    Parameters
    ----------
    backend : str, default="auto"
        Requested route, including "both" for a paired check.
    json_lines : bool, default=False
        Emit one JSON object for each generated raster.
    """
    for units, seconds, rates, seed in (
        (10, 2.0, (1.0, 5.0), 42),
        (50, 2.0, (0.5, 3.0), 43),
        (100, 1.0, (1.0, 10.0), 44),
    ):
        spikes = generate_realistic_raster(units, seconds, firing_range=rates, seed=seed)
        title = (
            f"SpikeInterface {version('spikeinterface')}, {units} units, {seconds:g} s at 30000 Hz, "
            f"{rates[0]:g}-{rates[1]:g} Hz, 4 ms refractory period, seed {seed}"
        )
        report(title, spikes, measure(spikes, backend), json_lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the three sorting cases or exit with the missing dependency name.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments, omitting the script name.
    """
    parser = parser_for("Compare codecs on generated SpikeInterface unit trains.")
    args = parser.parse_args(argv)
    try:
        bench_realistic(args.backend, args.json_lines)
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
