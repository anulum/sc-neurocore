# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Information-theoretic measures for spike trains

"""Information-theoretic measures for spike trains."""

from __future__ import annotations

import os as _os
from typing import Any, Callable

import numpy as np

from .basic import bin_spike_train

# ---------------------------------------------------------------------------
# Rust Acceleration
# ---------------------------------------------------------------------------

_HAS_RUST = False
_ssc = None

if not _os.environ.get("SC_NEUROCORE_NO_RUST"):
    try:
        from sc_neurocore.analysis.spike_stats import spike_stats_core as _ssc  # type: ignore[attr-defined,no-redef]

        _HAS_RUST = True
    except ImportError:
        pass


def mutual_information(
    train_a: np.ndarray[Any, Any], train_b: np.ndarray[Any, Any], bin_size: int = 10
) -> float:
    """Mutual information between two binned spike trains (bits).

    MI = H(A) + H(B) - H(A,B) using binned spike counts.
    """
    ca = bin_spike_train(train_a, bin_size)
    cb = bin_spike_train(train_b, bin_size)
    n = min(ca.size, cb.size)
    ca, cb = ca[:n], cb[:n]

    def _entropy(x: np.ndarray[Any, Any]) -> float:
        vals, counts = np.unique(x, return_counts=True)
        p = counts / counts.sum()
        return float(-np.sum(p * np.log2(p + 1e-30)))

    ha = _entropy(ca)
    hb = _entropy(cb)
    joint = ca * (cb.max() + 1) + cb
    hab = _entropy(joint)
    return max(0.0, ha + hb - hab)


def transfer_entropy(
    source: np.ndarray[Any, Any], target: np.ndarray[Any, Any], bin_size: int = 10, lag: int = 1
) -> float:
    """Return the transfer entropy from the source to the target.

    It is ``H(T | T') - H(T | T', S')`` for the spike count ``T`` of the target in a bin and the
    counts ``T'`` of the target and ``S'`` of the source ``lag`` bins before (Schreiber 2000,
    doi:10.1103/PhysRevLett.85.461, with one bin of the past of each).

    Parameters
    ----------
    source : np.ndarray[Any, Any]
        Spike train that may drive the other one, one entry per time step.
    target : np.ndarray[Any, Any]
        Spike train that may be driven. The bins that only the longer train has are not used.
    bin_size : int, default=10
        Time steps per bin.
    lag : int, default=1
        Bins from the past to the present, 1 or more.

    Returns
    -------
    float
        Transfer entropy in bits, not below 0; 0 for trains of ``lag`` bins or fewer.

    Raises
    ------
    ValueError
        If ``lag`` or ``bin_size`` is below 1.
    """
    if lag < 1:
        raise ValueError(f"lag must be at least 1, got {lag}")
    cs = bin_spike_train(source, bin_size)
    ct = bin_spike_train(target, bin_size)
    n = min(cs.size, ct.size)
    if n <= lag:
        return 0.0
    cs, ct = cs[:n], ct[:n]
    t_past = ct[:-lag]
    t_future = ct[lag:]
    s_past = cs[:-lag]
    n_pts = t_past.size

    def _cond_entropy(future: np.ndarray[Any, Any], *pasts: np.ndarray[Any, Any]) -> float:
        joint = future.copy()
        for p in pasts:
            joint = joint * (p.max() + 1) + p
        vals, counts = np.unique(joint, return_counts=True)
        h_joint = float(-np.sum(counts / n_pts * np.log2(counts / n_pts + 1e-30)))
        past_joint = pasts[0].copy()
        for p in pasts[1:]:
            past_joint = past_joint * (p.max() + 1) + p
        vals2, counts2 = np.unique(past_joint, return_counts=True)
        h_past = float(-np.sum(counts2 / n_pts * np.log2(counts2 / n_pts + 1e-30)))
        return h_joint - h_past

    h1 = _cond_entropy(t_future, t_past)
    h2 = _cond_entropy(t_future, t_past, s_past)
    return max(0.0, float(h1 - h2))


def _entropy_bits(counts: np.ndarray[Any, Any]) -> float:
    """Return the Shannon entropy in bits of a distribution given by its counts, all above zero."""
    p = counts / counts.sum()
    return float(np.sum(p * np.log2(1.0 / p)))


def spike_train_entropy(
    binary_train: np.ndarray[Any, Any], bin_size: int = 10, word_length: int = 4
) -> float:
    """Return the entropy of the binary words in a spike train.

    A bin with a spike is a 1 and a bin without one a 0; a word is ``word_length`` neighbouring
    bins. The words that begin at each bin give the distribution (Strong et al. 1998,
    doi:10.1103/PhysRevLett.80.197, equation 1). A short train holds few of the possible words, so
    its entropy comes out too low.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train, one entry per time step.
    bin_size : int, default=10
        Time steps per bin.
    word_length : int, default=4
        Bins per word, 1 to 64.

    Returns
    -------
    float
        Entropy in bits per word. NaN when the train is shorter than one word.

    Raises
    ------
    ValueError
        If ``word_length`` is not between 1 and 64 or ``bin_size`` is below 1.
    """
    if not 1 <= word_length <= 64:
        raise ValueError(f"word_length must be between 1 and 64, got {word_length}")
    binned = (bin_spike_train(binary_train, bin_size) > 0).astype(np.uint8)
    if binned.size < word_length:
        return float("nan")
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_spike_train_entropy(np.ascontiguousarray(binned), word_length))
    words = np.lib.stride_tricks.sliding_window_view(binned, word_length)
    return _entropy_bits(np.unique(words, axis=0, return_counts=True)[1])


def noise_entropy(
    binary_train: np.ndarray[Any, Any], n_trials: int = 10, bin_size: int = 10, word_length: int = 4
) -> float:
    """Return the entropy that the words keep when the stimulus is the same.

    The train holds ``n_trials`` repeats of one stimulus, one after the other and equally long. The
    words that the repeats have at the same time ``t`` after their start give one distribution::

        H_noise = < -sum_W P(W|t) log2 P(W|t) >_t

    (de Ruyter van Steveninck et al. 1997, doi:10.1126/science.275.5307.1805; Strong et al. 1998,
    doi:10.1103/PhysRevLett.80.197, equation 9). The entropy of all words, ``spike_train_entropy``,
    minus this one is the information of a word about the stimulus. ``n_trials`` repeats show at
    most ``log2(n_trials)`` bits, so with few of them the value comes out too low.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train with the repeats, one entry per time step. Steps left over after the last
        whole repeat are not used.
    n_trials : int, default=10
        Number of repeats in the train, at least 2.
    bin_size : int, default=10
        Time steps per bin. The bins begin anew with each repeat.
    word_length : int, default=4
        Bins per word.

    Returns
    -------
    float
        Entropy in bits per word. NaN when a repeat is shorter than one word.

    Raises
    ------
    ValueError
        If ``n_trials`` is below 2, or ``word_length`` or ``bin_size`` below 1.
    """
    if n_trials < 2 or word_length < 1:
        raise ValueError(
            f"n_trials must be at least 2 and word_length at least 1, got {n_trials}, {word_length}"
        )
    trial_len = binary_train.size // n_trials
    if trial_len < bin_size * word_length:
        return float("nan")
    trials = binary_train[: n_trials * trial_len].reshape(n_trials, trial_len)
    binned = np.array([bin_spike_train(trial, bin_size) for trial in trials]) > 0
    words = np.lib.stride_tricks.sliding_window_view(binned, word_length, axis=1)
    counts = [np.unique(at_t, axis=0, return_counts=True)[1] for at_t in words.swapaxes(0, 1)]
    return float(np.mean([_entropy_bits(c) for c in counts]))


def stimulus_specific_information(
    spike_counts: np.ndarray[Any, Any], stimulus_ids: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Return for each stimulus how much its responses tell about which stimulus it was.

    A response ``r`` narrows the choice of the stimulus by ``H(S) - H(S|r)`` bits, and the
    stimulus-specific information is the mean of this over the responses to one stimulus::

        SSI(s) = sum_r P(r|s) (H(S) - H(S|r))

    (Butts 2003, doi:10.1088/0954-898X_14_2_301; Butts & Goldman 2006,
    doi:10.1371/journal.pbio.0040092). Weighted with ``P(s)`` the values add up to the mutual
    information of stimulus and response. The probabilities are shares of the trials, so a few
    trials per stimulus give too high values.

    Parameters
    ----------
    spike_counts : np.ndarray[Any, Any]
        Response of each trial. Equal numbers are the same response.
    stimulus_ids : np.ndarray[Any, Any]
        Stimulus of each trial.

    Returns
    -------
    np.ndarray[Any, Any]
        Information in bits, one value per stimulus in the order of ``np.unique(stimulus_ids)``.

    Raises
    ------
    ValueError
        If the two arrays do not hold one entry per trial each.
    """
    if spike_counts.shape != stimulus_ids.shape or spike_counts.ndim != 1:
        raise ValueError("spike_counts and stimulus_ids must hold one entry per trial")
    stimuli, stimulus = np.unique(stimulus_ids, return_inverse=True)
    responses, response = np.unique(spike_counts, return_inverse=True)
    trials = np.zeros((stimuli.size, responses.size))
    np.add.at(trials, (stimulus, response), 1.0)
    if trials.size == 0:
        return np.zeros(0)
    of_stimulus = trials.sum(axis=1)
    left = np.array([_entropy_bits(column[column > 0]) for column in trials.T])
    return np.asarray(trials @ (_entropy_bits(of_stimulus) - left) / of_stimulus)


def _without_ties(values: np.ndarray[Any, Any], rng: np.random.Generator) -> np.ndarray[Any, Any]:
    """Return the values from zero on with noise of 1e-10 of their range, so that no two are equal."""
    shifted = np.asarray(values, dtype=np.float64) - values.min()
    spread = shifted.max() or 1.0
    return np.asarray(shifted + 1e-10 * spread * rng.standard_normal(shifted.size))


def kozachenko_leonenko_mi(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], k: int = 3) -> float:
    """Estimate the mutual information of two variables from the distances to neighbours.

    The first estimator of Kraskov, Stoegbauer & Grassberger (2004,
    doi:10.1103/PhysRevE.69.066138, equation 8), which builds on the entropy estimate of Kozachenko
    and Leonenko::

        I = psi(k) + psi(N) - < psi(n_x + 1) + psi(n_y + 1) >

    ``n_x`` counts the points whose ``x`` is closer than the ``k``-th neighbour of a point in the
    larger of the two distances, ``n_y`` those whose ``y`` is. For whole numbers the digamma
    function ``psi`` is a harmonic number minus a constant that cancels here.

    The estimator needs values without repeats. As the paper advises for data of low resolution,
    noise of 1e-10 of the range, always the same, is added. Spike counts can then be used too, when
    each pair of values that occurs does so many more than ``k`` times.

    Parameters
    ----------
    x : np.ndarray[Any, Any]
        Samples of the first variable.
    y : np.ndarray[Any, Any]
        Samples of the second variable, taken together with those of ``x``. The samples that only
        the longer array has are not used.
    k : int, default=3
        Which neighbour sets the distance. A larger one gives less scatter and more bias.

    Returns
    -------
    float
        Mutual information in nats; an estimate below zero is returned as zero. NaN when there are
        not more than ``k`` samples.

    Raises
    ------
    ValueError
        If ``k`` is below 1 or a sample is not finite.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    n = min(x.size, y.size)
    if n <= k:
        return float("nan")
    if not (np.isfinite(x[:n]).all() and np.isfinite(y[:n]).all()):
        raise ValueError("the samples must be finite")
    rng = np.random.default_rng(0)
    xf, yf = _without_ties(x[:n], rng), _without_ties(y[:n], rng)
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_kozachenko_leonenko_mi(xf, yf, k))
    harmonic = np.concatenate(([0.0], np.cumsum(1.0 / np.arange(1, n))))
    total = 0.0
    for i in range(n):
        dx, dy = np.abs(xf - xf[i]), np.abs(yf - yf[i])
        # The point itself comes first at distance 0, and it is not one of the points counted.
        radius = np.partition(np.maximum(dx, dy), k)[k]
        n_x, n_y = np.count_nonzero(dx < radius) - 1, np.count_nonzero(dy < radius) - 1
        total += harmonic[n_x] + harmonic[n_y]
    return max(0.0, float(harmonic[k - 1] + harmonic[n - 1] - total / n))


def time_rescaling_ks_test(
    times: np.ndarray[Any, Any],
    rate_func: Callable[[float], float],
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> tuple[float, bool]:
    """Test whether a rate explains the times of the spikes.

    With the right rate the integrals of the rate between neighbouring spikes, ``tau_k``, are
    exponential with mean 1, and ``z_k = 1 - exp(-tau_k)`` is uniform on 0 to 1 (Brown et al. 2002,
    doi:10.1162/08997660252741149, equations 2.16 and 2.17). The Kolmogorov-Smirnov statistic of
    the ordered ``z_k`` is the largest distance between their distribution and the uniform one, on
    both sides of each step::

        D = max_k max(k/n - z_k, z_k - (k - 1)/n)

    Parameters
    ----------
    times : np.ndarray[Any, Any]
        Spike times in seconds.
    rate_func : Callable[[float], float]
        Rate in Hz that the model gives at a time in seconds. It may depend on the spikes before
        that time. Its integral is taken with 20 points between two spikes.
    t_start : float, default=0.0
        Start of the recording in seconds.
    t_end : float, default=1.0
        End of the recording in seconds.

    Returns
    -------
    statistic : float
        The statistic ``D``. NaN with fewer than five spikes in the recording.
    passes : bool
        Whether ``D`` is below ``1.36 / sqrt(n)``, the limit of the paper for moderate to large
        numbers of spikes that a right rate exceeds in 5 % of the cases. False without a statistic.
    """
    spikes = np.sort(times[(times >= t_start) & (times <= t_end)])
    n = spikes.size
    if n < 5:
        return float("nan"), False
    grid = np.linspace(np.concatenate(([t_start], spikes[:-1])), spikes, 20, axis=1)
    rates = np.array([[rate_func(t) for t in between] for between in grid])
    z = np.sort(-np.expm1(-np.trapezoid(rates, grid, axis=1)))
    steps = np.arange(n + 1) / n
    statistic = float(max(np.max(steps[1:] - z), np.max(z - steps[:-1])))
    return statistic, statistic < 1.36 / float(np.sqrt(n))
