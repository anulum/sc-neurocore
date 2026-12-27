# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neural population decoding algorithms

"""Decode a direction, a stimulus or a class from the spikes of a population."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def population_vector_decode(
    trains: list[np.ndarray[Any, Any]],
    preferred_directions: np.ndarray[Any, Any],
    window: int = 50,
    baseline: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Decode a direction in every window from the population vector.

    Each neuron votes for its preferred direction ``theta_i`` with the weight
    ``n_i - b_i``, its spike count in the window less its baseline count. The decoded
    direction is the angle of ``sum_i (n_i - b_i) (cos theta_i, sin theta_i)``. This is
    equation 3.24 of Dayan and Abbott (2001), Theoretical Neuroscience, chapter 3, for
    neurons with the same peak rate. The method goes back to Georgopoulos, Schwartz and
    Kettner (1986), doi:10.1126/science.3749885.

    The vector points along the stimulus on average when the counts follow a cosine of the
    angle to ``theta_i`` and the preferred directions are spread evenly over the circle or
    are orthogonal. Without ``baseline`` the raw counts are the weights. That is right for
    neurons without a baseline, or when the baselines are equal and the directions evenly
    spread, because the offsets then cancel. Otherwise the offsets turn the vector.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One train per neuron with the number of spikes of every time step. The shortest
        train sets the length.
    preferred_directions : np.ndarray[Any, Any]
        Preferred direction of every neuron in radians.
    window : int, default=50
        Number of time steps per decoded direction, at least one.
    baseline : np.ndarray[Any, Any] | None, default=None
        Expected spike count of every neuron in one window at the middle of its tuning
        curve. ``None`` stands for zero.

    Returns
    -------
    np.ndarray[Any, Any]
        One angle in radians, from ``-pi`` to ``pi``, per complete window. It is zero where
        the vector vanishes, as in a window without spikes. The array is empty without
        trains and for trains shorter than one window.

    Raises
    ------
    ValueError
        The window is below one step, or there is not one preferred direction or not one
        baseline per train.
    """
    if window < 1:
        raise ValueError(f"window must be at least one time step, got {window}")
    offsets = np.zeros(len(trains)) if baseline is None else baseline
    if len(preferred_directions) != len(trains) or len(offsets) != len(trains):
        raise ValueError(
            f"{len(trains)} trains need as many preferred directions and baselines, "
            f"got {len(preferred_directions)} and {len(offsets)}"
        )
    n_bins = min((t.size for t in trains), default=0) // window
    if n_bins == 0:
        return np.array([])
    counts = np.array([t[: n_bins * window].reshape(n_bins, window).sum(axis=1) for t in trains])
    weights = counts - offsets[:, np.newaxis]
    y = np.sin(preferred_directions) @ weights
    x = np.cos(preferred_directions) @ weights
    angles: np.ndarray[Any, Any] = np.arctan2(y, x)
    return angles


def bayesian_decode(
    spike_counts: np.ndarray[Any, Any],
    tuning_rates: np.ndarray[Any, Any],
    prior: np.ndarray[Any, Any] | None = None,
) -> int:
    """Return the stimulus with the largest posterior probability of Poisson counts.

    Neuron ``j`` fires ``n_j`` spikes in a counting window. For stimulus ``s`` the counts
    are independent Poisson variables with the means ``m_sj``. The decoder maximises
    ``log p(s) + sum_j (n_j log m_sj - m_sj)``, which is the log posterior without the terms
    that do not depend on ``s`` (Dayan and Abbott 2001, Theoretical Neuroscience, equations
    3.30 and 3.35, where the mean is the rate ``f_j(s)`` times the duration ``T``).

    The means are counts, not rates per second. Multiply rates in hertz by the length of
    the counting window in seconds first, or the decoded stimulus can be wrong.

    Parameters
    ----------
    spike_counts : np.ndarray[Any, Any]
        Observed count of every neuron, shape ``(n_neurons,)``.
    tuning_rates : np.ndarray[Any, Any]
        Expected count of every neuron in the same window for every stimulus, shape
        ``(n_stimuli, n_neurons)``. Values below 1e-10 count as 1e-10.
    prior : np.ndarray[Any, Any] | None, default=None
        Prior probability of every stimulus, shape ``(n_stimuli,)``. ``None`` gives all
        stimuli the same probability.

    Returns
    -------
    int
        Index of the stimulus. The lowest index wins a tie.

    Raises
    ------
    ValueError
        The tuning table holds no stimulus, or the counts or the prior do not match its shape.
    """
    n_stim, n_neurons = tuning_rates.shape
    if n_stim == 0:
        raise ValueError("the tuning table must hold at least one stimulus")
    probabilities = np.ones(n_stim) / n_stim if prior is None else prior
    if spike_counts.shape != (n_neurons,) or probabilities.shape != (n_stim,):
        raise ValueError(
            f"a tuning table of shape {tuning_rates.shape} needs {n_neurons} counts and {n_stim} "
            f"prior probabilities, got shapes {spike_counts.shape} and {probabilities.shape}"
        )
    means = np.maximum(tuning_rates, 1e-10)
    log_likelihood = (spike_counts * np.log(means) - means).sum(axis=1)
    return int(np.argmax(np.log(probabilities + 1e-30) + log_likelihood))


def maximum_likelihood_decode(
    spike_counts: np.ndarray[Any, Any], tuning_rates: np.ndarray[Any, Any]
) -> int:
    """Return the stimulus under which Poisson counts are most likely.

    It maximises ``sum_j (n_j log m_sj - m_sj)``, the logarithm of
    ``prod_j m_sj**n_j exp(-m_sj) / n_j!`` without the factorials, which do not depend on the
    stimulus (Dayan and Abbott 2001, Theoretical Neuroscience, equation 3.30). It is
    :func:`bayesian_decode` with equal prior probabilities.

    Parameters
    ----------
    spike_counts : np.ndarray[Any, Any]
        Observed count of every neuron, shape ``(n_neurons,)``.
    tuning_rates : np.ndarray[Any, Any]
        Expected count ``m_sj`` of every neuron in the same counting window for every
        stimulus, shape ``(n_stimuli, n_neurons)``: rates in hertz times the length of the
        window in seconds. Values below 1e-10 count as 1e-10.

    Returns
    -------
    int
        Index of the stimulus. The lowest index wins a tie.
    """
    return bayesian_decode(spike_counts, tuning_rates)


def linear_discriminant_decode(
    train_data: np.ndarray[Any, Any], labels: np.ndarray[Any, Any], test_point: np.ndarray[Any, Any]
) -> int:
    """Classify a point by linear discriminant analysis.

    The classes are normal distributions with means ``mu_c`` and one covariance matrix
    ``S`` in common. The decoder returns the class with the largest

    ``x' S^-1 mu_c - mu_c' S^-1 mu_c / 2 + log(n_c / n)``,

    where ``n_c`` of the ``n`` training points belong to class ``c``. ``S`` is the scatter of
    the points around the means of their classes divided by ``n``. Two classes are separated
    along the direction ``S^-1 (mu_1 - mu_0)`` of Fisher (1936),
    doi:10.1111/j.1469-1809.1936.tb02137.x, and classes of the same size at the midpoint of
    their means. The score is computed as
    ``log(n_c / n) - (x - mu_c)' S^-1 (x - mu_c) / 2``, which differs from the line above by a
    term that all classes share.

    Parameters
    ----------
    train_data : np.ndarray[Any, Any]
        Training points, shape ``(n_samples, n_features)``.
    labels : np.ndarray[Any, Any]
        Class of every training point, shape ``(n_samples,)``, as whole numbers.
    test_point : np.ndarray[Any, Any]
        Point to classify, shape ``(n_features,)``.

    Returns
    -------
    int
        Label of the class. The smallest label wins a tie. A single training class is
        returned as it is, and zero without training points.

    Raises
    ------
    ValueError
        ``S`` is not positive definite, as for one feature given twice with a variance so
        large that the addition to the diagonal is lost.

    Notes
    -----
    1e-8 is added to the diagonal of ``S``, so that features without scatter do not make it
    singular.
    """
    classes, sizes = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        return int(classes[0]) if len(classes) > 0 else 0
    n_samples, n_features = train_data.shape
    means = np.array([train_data[labels == c].mean(axis=0) for c in classes])
    residuals = train_data - means[np.searchsorted(classes, labels)]
    covariance = residuals.T @ residuals / n_samples + 1e-8 * np.eye(n_features)
    try:
        factor = cho_factor(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("the common covariance of the classes is not positive definite") from error
    offsets = test_point - means
    distances = np.sum(offsets * cho_solve(factor, offsets.T).T, axis=1)
    return int(classes[np.argmax(np.log(sizes / n_samples) - 0.5 * distances)])


def naive_bayes_decode(
    train_data: np.ndarray[Any, Any], labels: np.ndarray[Any, Any], test_point: np.ndarray[Any, Any]
) -> int:
    """Classify a point by Gaussian naive Bayes.

    Given its class ``c``, every feature ``f`` is an independent normal variable with a mean
    ``mu_cf`` and a variance ``v_cf`` of its own. The decoder returns the class with the
    largest posterior probability,

    ``log(n_c / n) - sum_f (log(2 pi v_cf) + (x_f - mu_cf)^2 / v_cf) / 2``,

    where ``n_c`` of the ``n`` training points belong to class ``c`` (Mitchell 1997, Machine
    Learning, chapter 6, with normal distributions).

    Parameters
    ----------
    train_data : np.ndarray[Any, Any]
        Training points, shape ``(n_samples, n_features)``.
    labels : np.ndarray[Any, Any]
        Class of every training point, shape ``(n_samples,)``, as whole numbers.
    test_point : np.ndarray[Any, Any]
        Point to classify, shape ``(n_features,)``.

    Returns
    -------
    int
        Label of the class. The smallest label wins a tie, and it is zero without training
        points.

    Notes
    -----
    ``v_cf`` is the mean squared deviation of the training points from ``mu_cf`` plus 1e-10,
    so that a feature without scatter keeps a finite density.
    """
    classes, sizes = np.unique(labels, return_counts=True)
    if len(classes) == 0:
        return 0
    log_posterior = np.log(sizes / len(labels))
    for index, label in enumerate(classes):
        points = train_data[labels == label]
        variance = points.var(axis=0) + 1e-10
        squares = (test_point - points.mean(axis=0)) ** 2 / variance
        log_posterior[index] -= 0.5 * np.sum(np.log(2 * np.pi * variance) + squares)
    return int(classes[np.argmax(log_posterior)])
