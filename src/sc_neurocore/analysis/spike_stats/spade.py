# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SPADE -- Spike Pattern Detection and Evaluation

"""Find spike patterns with fixed lags that repeat more often than independent neurons explain.

The method is SPADE, Spike Pattern Detection and Evaluation:

- Torre, Picado-Muiño, Denker, Borgelt & Grün 2013, Front. Comput. Neurosci. 7:132,
  doi:10.3389/fncom.2013.00132: closed frequent patterns, the test of their size and count on
  surrogates, and the reduction to patterns that do not explain each other.
- Quaglio, Yegenoglu, Torre, Endres & Grün 2017, Front. Comput. Neurosci. 11:41,
  doi:10.3389/fncom.2017.00041: the search in a sliding window, which gives patterns with lags.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from sc_neurocore.utils.steps import steps_within

from .surrogates import surrogate_dither

#: How far a spike moves in a surrogate, in bins to each side.
_DITHER_BINS = 5

#: The corrections h and k of Torre et al. 2013 (section 3.2) for the tests of nested patterns.
_MORE_OCCURRENCES, _MORE_SPIKES = 1, 2


def spade_detect(
    trains: list[np.ndarray[Any, Any]],
    bin_ms: float = 5.0,
    dt: float = 0.001,
    min_support: int = 3,
    max_pattern_size: int = 5,
    n_surrogates: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
    max_lag: int = 10,
) -> list[dict[str, Any]]:
    """Find patterns of spikes with fixed lags that repeat more often than by chance.

    1. Each train is binned to 0 or 1. A pattern is a set of neurons, each with a lag in bins
       behind the first spike; each neuron fires once in it. All patterns with at least
       ``min_support`` occurrences are searched, except those that a larger pattern explains
       because it occurs just as often.
    2. The search runs again on ``n_surrogates`` copies of the data in which every spike has moved
       by a random time of up to five bins. The p-value of ``z`` spikes with ``c`` occurrences is
       the share of copies, the data counted as one of them, with a pattern of at least ``z``
       spikes and ``c`` occurrences.
    3. A pattern is significant with a p-value of at most ``alpha`` divided by the number of
       pattern sizes. The surrogates give the largest count of each size, so the counts need no
       further correction; Torre et al. divide by the number of pairs ``(z, c)`` in the data.
    4. Of a pattern and a part of it, one goes if the other explains it: the part must be
       significant with the occurrences it has in excess, the whole with the spikes it has in
       excess. If neither is, the one with more spikes in all its occurrences stays.
       Patterns that share only some of their spikes do not compete.

    The time grows with the number of frequent patterns. Raise ``min_support`` or lower
    ``max_lag`` for many neurons, high rates or long recordings.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains; a shorter one is silent after its end.
    bin_ms : float, default=5.0
        Width of a bin (ms), at least one step.
    dt : float, default=0.001
        Time step (s).
    min_support : int, default=3
        Fewest occurrences of a pattern, at least 2.
    max_pattern_size : int, default=5
        Most spikes in a pattern, at least 2. Of a larger group its parts of this size are found.
    n_surrogates : int, default=100
        Number of surrogates.
    alpha : float, default=0.05
        Probability that independent neurons give any pattern, between 0 and 1.
    seed : int, default=42
        Seed of the surrogates.
    max_lag : int, default=10
        Longest lag between the first and the last spike of a pattern, in bins; 0 finds only
        synchronous patterns.

    Returns
    -------
    list[dict[str, Any]]
        One entry for each pattern, those with the most spikes in all their occurrences first:
        ``neurons`` in ascending order, their ``lags`` in bins behind the first spike, the
        ``count`` of occurrences and the ``p_value`` before the correction.

    Raises
    ------
    ValueError
        If a limit of the search is too small, ``alpha`` does not lie between 0 and 1, or there
        are too few surrogates for any pattern to be significant.
    """
    if min_support < 2 or max_pattern_size < 2 or max_lag < 0:
        raise ValueError(
            "min_support and max_pattern_size must be at least 2 and max_lag at least 0, "
            f"got {min_support!r}, {max_pattern_size!r} and {max_lag!r}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie between 0 and 1, got {alpha!r}")
    bin_steps = max(1, steps_within(bin_ms, dt * 1000))
    bins = max((train.size for train in trains), default=0) // bin_steps
    if len(trains) < 2 or bins == 0:
        return []
    largest = min(max_pattern_size, len(trains))
    allowed = alpha * (n_surrogates + 1) / (largest - 1)
    if allowed < 1.0:
        raise ValueError(
            f"{n_surrogates} surrogates cannot make a pattern significant: {largest - 1} pattern "
            f"sizes at alpha = {alpha} need at least {np.ceil((largest - 1) / alpha) - 1:.0f}"
        )
    limits = (max_lag, min_support, largest)
    patterns = _closed_patterns(_active_bins(trains, bin_steps, bins), *limits)
    if not patterns:
        return []
    reached = _reached_by_surrogates(trains, bin_steps, bins, n_surrogates, seed, limits)
    significant = reached + 1 <= allowed
    significant[:, :min_support] = False
    found = [(lags, count) for lags, count in patterns if significant[len(lags), count]]
    return [
        {
            "neurons": sorted(lags),
            "lags": [lags[neuron] for neuron in sorted(lags)],
            "count": count,
            "p_value": (int(reached[len(lags), count]) + 1) / (n_surrogates + 1),
        }
        for lags, count in _without_explained(found, significant)
    ]


def _reached_by_surrogates(
    trains: list[np.ndarray[Any, Any]],
    bin_steps: int,
    bins: int,
    n_surrogates: int,
    seed: int,
    limits: tuple[int, int, int],
) -> np.ndarray[Any, Any]:
    """Count the surrogates with at least a pattern size (rows) and a number of occurrences."""
    rng = np.random.default_rng(seed)
    reached = np.zeros((limits[-1] + 1, bins + 1), dtype=np.int64)
    for _ in range(n_surrogates):
        # With a time step of 1 ms the reach in milliseconds is the reach in steps.
        moved = [
            surrogate_dither(train, _DITHER_BINS * bin_steps, 0.001, int(rng.integers(2**32)))
            for train in trains
        ]
        most = _largest_counts(_active_bins(moved, bin_steps, bins), *limits)
        reached += np.arange(bins + 1) <= most[:, None]
    return reached


def _active_bins(
    trains: list[np.ndarray[Any, Any]], bin_steps: int, bins: int
) -> np.ndarray[Any, Any]:
    """Return which trains fire in which bins (trains by bins)."""
    active = np.zeros((len(trains), bins), dtype=bool)
    for row, train in zip(active, trains):
        whole = np.flatnonzero(train > 0) // bin_steps
        row[whole[whole < bins]] = True
    return active


def _expansions(
    active: np.ndarray[Any, Any], max_lag: int, min_support: int, largest: int
) -> Iterator[tuple[tuple[int, ...], int, np.ndarray[Any, Any]]]:
    """Yield each frequent pattern below the largest size with the counts of one more spike.

    A spike is the number ``(lag + max_lag) * neurons + neuron``, the lag counted from the first
    spike of the pattern, so a pattern grows in the order of time. The counts say for every such
    number, also of earlier spikes, how many occurrences of the pattern hold it.
    """
    neurons, bins = active.shape
    padded = np.pad(active, ((0, 0), (max_lag, max_lag)))
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * max_lag + 1, axis=1)
    windows = view.transpose(1, 2, 0).reshape(bins, -1)
    waiting: list[tuple[tuple[int, ...], np.ndarray[Any, Any]]] = [
        ((max_lag * neurons + i,), np.flatnonzero(row)) for i, row in enumerate(active)
    ]
    while waiting:
        spikes, starts = waiting.pop()
        counts = np.count_nonzero(windows[starts], axis=0)
        counts.reshape(-1, neurons)[:, [spike % neurons for spike in spikes]] = 0
        yield spikes, starts.size, counts
        if len(spikes) < largest - 1:
            for spike in np.flatnonzero(counts >= min_support):
                if spike > spikes[-1]:
                    held = starts[windows[starts, spike]]
                    waiting.append(((*spikes, int(spike)), held))


def _closed_patterns(
    active: np.ndarray[Any, Any], max_lag: int, min_support: int, largest: int
) -> list[tuple[dict[int, int], int]]:
    """Return the lag of every neuron and the count of all closed frequent patterns."""
    neurons = active.shape[0]
    patterns: list[tuple[tuple[int, ...], int]] = []
    for spikes, support, counts in _expansions(active, max_lag, min_support, largest):
        # An earlier spike explains the pattern only if both fit into one window.
        newest = spikes[-1]
        span = newest // neurons - max_lag
        if len(spikes) > 1 and counts[span * neurons :].max() < support:
            patterns.append((spikes, support))
        if len(spikes) == largest - 1:
            frequent = np.flatnonzero(counts >= min_support)
            patterns += [((*spikes, int(k)), int(counts[k])) for k in frequent if k > newest]
    return [
        ({k % neurons: k // neurons - max_lag for k in spikes}, count) for spikes, count in patterns
    ]


def _largest_counts(
    active: np.ndarray[Any, Any], max_lag: int, min_support: int, largest: int
) -> np.ndarray[Any, Any]:
    """Return the largest count of a pattern for each size up to the largest."""
    most = np.zeros(largest + 1, dtype=np.int64)
    for spikes, _, counts in _expansions(active, max_lag, min_support, largest):
        size = len(spikes) + 1
        most[size] = max(most[size], counts[spikes[-1] + 1 :].max(initial=0))
    return most


def _is_part(part: dict[int, int], whole: dict[int, int]) -> bool:
    """Say whether a smaller pattern lies in a larger one, moved in time or not."""
    if len(part) >= len(whole) or not part.keys() <= whole.keys():
        return False
    return len({whole[neuron] - lag for neuron, lag in part.items()}) == 1


def _compare(
    kept: tuple[dict[int, int], int],
    pattern: tuple[dict[int, int], int],
    significant: np.ndarray[Any, Any],
) -> tuple[bool, bool]:
    """Say whether a kept pattern and one with no more spikes in all occurrences both stay."""
    kept_is_part = _is_part(kept[0], pattern[0])
    if not kept_is_part and not _is_part(pattern[0], kept[0]):
        return True, True
    (part, often), (whole, seldom) = (kept, pattern) if kept_is_part else (pattern, kept)
    part_stands = bool(significant[len(part), often - seldom + _MORE_OCCURRENCES])
    whole_stands = bool(significant[len(whole) - len(part) + _MORE_SPIKES, seldom])
    kept_stands, stands = (
        (part_stands, whole_stands) if kept_is_part else (whole_stands, part_stands)
    )
    return kept_stands or not stands, stands


def _without_explained(
    patterns: list[tuple[dict[int, int], int]], significant: np.ndarray[Any, Any]
) -> list[tuple[dict[int, int], int]]:
    """Keep patterns that stand beside each other (Torre et al. 2013, section 3.2.4).

    They are taken in the order of the spikes in all their occurrences. A pattern that has gone
    explains no other one, so at least one stays.
    """
    kept: list[tuple[dict[int, int], int]] = []
    for pattern in sorted(patterns, key=lambda p: (-len(p[0]) * p[1], -len(p[0]))):
        verdicts = [_compare(other, pattern, significant) for other in kept]
        if all(stands for _, stands in verdicts):
            kept = [other for other, (stays, _) in zip(kept, verdicts) if stays] + [pattern]
    return kept
