# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Network-level spike train analysis: connectivity,

"""Network-level spike train analysis: connectivity, coincidences, assemblies, chains of delays."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import poisson

from sc_neurocore.utils.steps import steps_within

from .basic import bin_spike_train
from .correlation import cross_correlation

#: Rounds of the component analysis at most, as in the program of Lopes-dos-Santos et al.
_ROUNDS = 500


def functional_connectivity(
    trains: list[np.ndarray[Any, Any]], max_lag_ms: float = 20.0, dt: float = 0.001
) -> np.ndarray[Any, Any]:
    """Compute the largest absolute cross-correlation of every pair of trains.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains with the same time steps.
    max_lag_ms : float, default=20.0
        Longest lag to either side (ms).
    dt : float, default=0.001
        Time step (s).

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with one row per train and 1 on the diagonal.
    """
    n = len(trains)
    mat = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            cc, _ = cross_correlation(trains[i], trains[j], max_lag_ms=max_lag_ms, dt=dt)
            mat[i, j] = mat[j, i] = np.abs(cc).max()
    return mat


def unitary_events(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 5, alpha: float = 0.05
) -> list[int]:
    """Find the bins in which all trains fire together, if that happens more often than by chance.

    A train is active in a bin with the probability ``p_i``, its share of active bins. Independent
    trains are all active in ``n_exp = bins * prod(p_i)`` bins on average. The coincidences are
    unitary events when a Poisson count with this mean reaches the observed number with a
    probability below ``alpha`` (Grün, Diesmann & Aertsen 2002, Neural Comput. 14:43,
    doi:10.1162/089976602753284455). The test speaks about all coincidences at once and not about
    a single bin.

    The rates must be steady over the trains. Cut a recording with changing rates into windows and
    call the function for each.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains; the shortest sets the number of bins.
    bin_size : int, default=5
        Steps per bin.
    alpha : float, default=0.05
        Significance level, between 0 and 1.

    Returns
    -------
    list[int]
        Indices of the bins with a coincidence of all trains; empty when there are no more than
        chance explains, and for fewer than two trains.

    Raises
    ------
    ValueError
        If ``alpha`` does not lie between 0 and 1.
    """
    _require_level(alpha)
    if len(trains) < 2:
        return []
    active = _binned_counts(trains, bin_size) > 0
    together = np.flatnonzero(active.all(axis=0))
    expected = active.shape[1] * active.mean(axis=1).prod()
    if poisson.sf(together.size - 1, expected) >= alpha:
        return []
    return [int(k) for k in together]


def cell_assembly_detection(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 5, threshold: float = 1.0
) -> list[list[int]]:
    """Find groups of neurons that fire in the same bins, by principal and independent components.

    The counts per bin are z-scored. Every eigenvalue of their correlation matrix above
    ``(1 + sqrt(neurons / bins))**2``, the Marčenko-Pastur bound for independent trains, stands for
    one assembly. An independent component analysis inside the space of these eigenvectors gives
    one weight pattern per assembly; the eigenvectors alone mix assemblies of similar strength
    (Lopes-dos-Santos, Ribeiro & Tort 2013, J. Neurosci. Methods 220:149,
    doi:10.1016/j.jneumeth.2013.04.010).

    The authors' program returns the patterns and names no members. Here a pattern has length 1
    and its largest weight is positive, and a member has more than ``threshold`` times the weight
    ``1 / sqrt(n)`` that all ``n`` neurons would have in an even pattern. ``m`` equal members have
    ``1 / sqrt(m)``, so a threshold of 2 misses an assembly of a quarter of the neurons or more.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains; the shortest sets the number of bins.
    bin_size : int, default=5
        Steps per bin.
    threshold : float, default=1.0
        Smallest weight of a member in units of ``1 / sqrt(n)``. Take a lower one for an assembly
        of nearly all neurons.

    Returns
    -------
    list[list[int]]
        Members of each assembly with at least two of them, in ascending order. A neuron can
        belong to several. Fewer than three trains give an empty list.

    Raises
    ------
    ValueError
        If there are not more bins than trains; the bound does not hold then.
    """
    n = len(trains)
    if n < 3:
        return []
    counts = _binned_counts(trains, bin_size)
    bins = counts.shape[1]
    if bins <= n:
        raise ValueError(f"needs more bins than trains, got {bins} bins for {n} trains")
    spread = counts.std(axis=1, keepdims=True)
    scores = (counts - counts.mean(axis=1, keepdims=True)) / np.where(spread > 0.0, spread, 1.0)
    values, vectors = np.linalg.eigh(scores @ scores.T / bins)
    significant = values > (1.0 + np.sqrt(n / bins)) ** 2
    if not significant.any():
        return []
    whitening = vectors[:, significant] / np.sqrt(values[significant])
    patterns = whitening @ _independent_rotation(whitening.T @ scores)
    patterns /= np.linalg.norm(patterns, axis=0)
    largest = np.abs(patterns).argmax(axis=0)
    patterns *= np.sign(patterns[largest, np.arange(largest.size)])
    members = [np.flatnonzero(pattern > threshold / np.sqrt(n)) for pattern in patterns.T]
    return sorted([int(i) for i in group] for group in members if group.size >= 2)


def synfire_chain_detection(
    trains: list[np.ndarray[Any, Any]],
    dt: float = 0.001,
    max_delay_ms: float = 20.0,
    min_chain_length: int = 3,
    alpha: float = 0.01,
) -> list[list[int]]:
    """Order neurons into chains by the delays at which they follow each other.

    Neuron ``j`` follows neuron ``i`` when the most frequent delay between their spikes occurs more
    often than independent trains explain: a Poisson count with the mean ``steps * p_i * p_j``
    reaches the observed number with a probability below ``alpha``, divided by the number of
    delays and ordered pairs that are looked at. A chain goes from each neuron to the one that
    follows it soonest.

    This is a heuristic of this library and not a published detector. In the synfire chain of
    Abeles (1991, Corticonics) whole pools of neurons fire together one after the other; here a
    link is a single pair, and nothing tests that the links of a chain fire in one sweep. Regular
    or bursting trains can exceed the Poisson limit without any connection.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains with the same time steps; they are cut to the shortest.
    dt : float, default=0.001
        Time step (s).
    max_delay_ms : float, default=20.0
        Longest delay of one link (ms).
    min_chain_length : int, default=3
        Fewest neurons in a chain.
    alpha : float, default=0.01
        Probability that independent Poisson trains give any link at all, between 0 and 1.

    Returns
    -------
    list[list[int]]
        Chains of neuron indices in the order of firing, longest first. A chain whose neurons are
        all part of a longer one is left out.

    Raises
    ------
    ValueError
        If ``alpha`` does not lie between 0 and 1, or a duration is no usable length of time.
    """
    _require_level(alpha)
    n = len(trains)
    longest = steps_within(max_delay_ms, dt * 1000)
    if n < max(min_chain_length, 1):
        return []
    longest = min(longest, min(train.size for train in trains) - 1)
    if longest < 1:
        return []
    delays = _significant_delays(trains, longest, alpha)
    chains: list[list[int]] = []
    for chain in sorted((_follow(delays, start) for start in range(n)), key=len, reverse=True):
        if len(chain) >= min_chain_length and not any(set(chain) <= set(c) for c in chains):
            chains.append(chain)
    return chains


def _require_level(alpha: float) -> None:
    """Refuse a significance level that is no probability between 0 and 1."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie between 0 and 1, got {alpha!r}")


def _binned_counts(trains: list[np.ndarray[Any, Any]], bin_size: int) -> np.ndarray[Any, Any]:
    """Return the counts of all trains (trains by bins), cut to the shortest train."""
    binned = [bin_spike_train(train, bin_size) for train in trains]
    bins = min(counts.size for counts in binned)
    return np.array([counts[:bins] for counts in binned], dtype=np.float64)


def _independent_rotation(white: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Rotate white signals (signals by bins) into independent ones; the columns are directions.

    The fixed-point iteration with tanh and symmetric orthogonalisation of Hyvärinen (1999, IEEE
    Trans. Neural Netw. 10:626, doi:10.1109/72.761722), from a fixed random start.
    """
    size, bins = white.shape
    rotation = np.linalg.qr(np.random.default_rng(0).standard_normal((size, size)))[0]
    turn, rounds = 1.0, 0
    while turn > 1e-10 and rounds < _ROUNDS:
        bounded = np.tanh(rotation.T @ white)
        step = white @ bounded.T / bins - rotation * (1.0 - bounded**2).mean(axis=1)
        left, _, right = np.linalg.svd(step)
        turned = left @ right
        turn = float(np.max(1.0 - np.abs(np.sum(turned * rotation, axis=0))))
        rotation = turned
        rounds += 1
    return np.asarray(rotation)


def _significant_delays(
    trains: list[np.ndarray[Any, Any]], longest: int, alpha: float
) -> np.ndarray[Any, Any]:
    """Return the most frequent delay (steps) of each ordered pair, 0 where chance explains it."""
    n = len(trains)
    steps = min(train.size for train in trains)
    spikes = np.array([train[:steps] > 0 for train in trains], dtype=np.float64)
    counts = np.array([spikes[:, :-lag] @ spikes[:, lag:].T for lag in range(1, longest + 1)])
    rates = spikes.mean(axis=1)
    chance = poisson.sf(counts.max(axis=0) - 1, steps * np.outer(rates, rates))
    significant = chance * (longest * n * (n - 1)) < alpha
    np.fill_diagonal(significant, False)
    delays: np.ndarray[Any, Any] = np.where(significant, counts.argmax(axis=0) + 1, 0)
    return delays


def _follow(delays: np.ndarray[Any, Any], start: int) -> list[int]:
    """Walk from ``start`` to the neuron that follows soonest until no new one follows."""
    chain = [start]
    while True:
        ahead = [
            (delay, j) for j, delay in enumerate(delays[chain[-1]]) if delay > 0 and j not in chain
        ]
        if not ahead:
            return chain
        chain.append(min(ahead)[1])
