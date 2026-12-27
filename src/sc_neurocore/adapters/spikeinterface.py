# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recorded spike times as bitstreams, currents and probabilities

"""Turn the spike times of a recording into bitstreams, currents and probabilities.

The functions take a table of spike times for each unit and read the time from 0 to the duration;
spikes before and after it are left out. :func:`from_sorting` takes the times from a sorting of the
package SpikeInterface or from any object with the same four methods, so the package itself is not
needed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt


def _times_within(
    times: np.ndarray[Any, Any], duration_ms: float, unit: object
) -> npt.NDArray[np.float64]:
    """Return the times from 0 up to but without the duration, or refuse what is no time."""
    values = np.asarray(times, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"unit {unit!r} has a spike time that is not finite")
    kept: npt.NDArray[np.float64] = values[(values >= 0.0) & (values < duration_ms)]
    return kept


def _positive(name: str, value: float) -> float:
    """Return a positive finite number or refuse it."""
    if not (value > 0.0 and math.isfinite(value)):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


def spike_trains_to_bitstreams(
    spike_times: dict[int, np.ndarray[Any, Any]],
    duration_ms: float,
    dt: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Convert spike times to a matrix of zeros and ones.

    A time that is a multiple of the bin width counts to the bin that begins there, also where the
    floating-point quotient falls just short of the whole number, such as ``0.3 / 0.1``.

    Parameters
    ----------
    spike_times : dict[int, np.ndarray[Any, Any]]
        Spike times in milliseconds by the number of the unit.
    duration_ms : float
        Length of the recording in milliseconds. Spikes before 0 and from this time on are left
        out.
    dt : float, default=1.0
        Width of a time bin in milliseconds.

    Returns
    -------
    np.ndarray[Any, Any]
        Matrix of the shape (units, bins) with the units in ascending order. An entry is 1 when the
        unit has at least one spike in the bin. The last bin is shorter when the duration is no
        multiple of the width.

    Raises
    ------
    ValueError
        If the duration or the width is not positive and finite, or a time is not finite.
    """
    quotient = _positive("duration_ms", duration_ms) / _positive("dt", dt)
    nearest = round(quotient)
    whole = nearest > 0 and math.isclose(quotient, nearest, rel_tol=1e-9)
    n_bins = nearest if whole else math.ceil(quotient)

    matrix = np.zeros((len(spike_times), n_bins), dtype=np.uint8)
    for row, unit in enumerate(sorted(spike_times)):
        bins = _times_within(spike_times[unit], duration_ms, unit) / dt
        multiples = np.rint(bins)
        close = np.isclose(bins, multiples, rtol=1e-9, atol=0.0)
        first = np.where(close, multiples, np.floor(bins)).astype(np.int64)
        matrix[row, np.minimum(first, n_bins - 1)] = 1
    return matrix


def spike_trains_to_population_input(
    spike_times: dict[int, np.ndarray[Any, Any]],
    duration_ms: float,
    dt: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Convert spike times to currents for ``Population.step_all``.

    A bin with a spike is a current of 1.0 for one step.

    Parameters
    ----------
    spike_times : dict[int, np.ndarray[Any, Any]]
        Spike times in milliseconds by the number of the unit.
    duration_ms : float
        Length of the recording in milliseconds. Spikes before 0 and from this time on are left
        out.
    dt : float, default=1.0
        Width of a time bin in milliseconds.

    Returns
    -------
    np.ndarray[Any, Any]
        Currents of the shape (bins, units) with the units in ascending order.
    """
    bitstreams = spike_trains_to_bitstreams(spike_times, duration_ms, dt)
    return bitstreams.T.astype(np.float64)


def firing_rates_to_sc_probs(
    spike_times: dict[int, np.ndarray[Any, Any]],
    duration_ms: float,
    max_rate_hz: float = 100.0,
) -> np.ndarray[Any, Any]:
    """Convert the firing rate of each unit to a probability.

    Parameters
    ----------
    spike_times : dict[int, np.ndarray[Any, Any]]
        Spike times in milliseconds by the number of the unit.
    duration_ms : float
        Length of the recording in milliseconds. Spikes before 0 and from this time on do not
        count.
    max_rate_hz : float, default=100.0
        Rate that becomes probability 1, as every higher one.

    Returns
    -------
    np.ndarray[Any, Any]
        Probabilities of the shape (units,) with the units in ascending order.

    Raises
    ------
    ValueError
        If the duration or the largest rate is not positive and finite, or a time is not finite.
    """
    most = _positive("max_rate_hz", max_rate_hz) * _positive("duration_ms", duration_ms) / 1000.0
    counts = [
        len(_times_within(spike_times[unit], duration_ms, unit)) for unit in sorted(spike_times)
    ]
    return np.minimum(np.array(counts, dtype=np.float64) / most, 1.0)


def from_sorting(sorting: Any, dt: float = 1.0) -> np.ndarray[Any, Any]:
    """Convert a sorting to a matrix of zeros and ones.

    Parameters
    ----------
    sorting : Any
        Sorting of SpikeInterface with one segment and a registered recording, or an object with
        the methods ``get_unit_ids``, ``get_sampling_frequency``, ``get_total_samples`` and
        ``get_unit_spike_train``. The names of its units are whole numbers.
    dt : float, default=1.0
        Width of a time bin in milliseconds.

    Returns
    -------
    np.ndarray[Any, Any]
        Matrix of the shape (units, bins) with the units in ascending order.
    """
    samples_per_ms = sorting.get_sampling_frequency() / 1000.0
    spike_times = {
        int(unit): np.asarray(sorting.get_unit_spike_train(unit)) / samples_per_ms
        for unit in sorting.get_unit_ids()
    }
    return spike_trains_to_bitstreams(spike_times, sorting.get_total_samples() / samples_per_ms, dt)
