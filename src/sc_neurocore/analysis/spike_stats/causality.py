# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Granger causality and directed connectivity measures

"""Granger causality and directed connectivity measures for binned spike trains."""

from __future__ import annotations

from typing import Any

import numpy as np

from .basic import bin_spike_train


#: Share of a scaled combination of regressors below which it is rounding.
_COLLINEAR = 1e-12


def _require_positive_int(name: str, value: int) -> int:
    """Return ``value`` after enforcing a positive integer public contract."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _as_finite_train(train: np.ndarray[Any, Any], *, name: str) -> np.ndarray[Any, Any]:
    """Coerce a spike train to a one-dimensional finite ``float64`` array."""
    try:
        values = np.asarray(train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric spike values") from exc
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not bool(np.all(np.isfinite(values))):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _binned_train(train: np.ndarray[Any, Any], bin_size: int, *, name: str) -> np.ndarray[Any, Any]:
    """Validate and bin a spike train into finite ``float64`` spike counts."""
    values = _as_finite_train(train, name=name)
    return bin_spike_train(values, bin_size).astype(np.float64)


def _binned_population(trains: list[np.ndarray[Any, Any]], bin_size: int) -> np.ndarray[Any, Any]:
    """Validate and stack a population of binned spike trains."""
    if not trains:
        raise ValueError("trains must contain at least one spike train")
    binned = [
        _binned_train(train, bin_size, name=f"trains[{idx}]") for idx, train in enumerate(trains)
    ]
    n_bins = binned[0].size
    if any(train.size != n_bins for train in binned):
        raise ValueError("all trains must have the same number of bins")
    return np.vstack(binned)


def _centred(series: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Subtract the mean of each series."""
    centred: np.ndarray[Any, Any] = series - series.mean(axis=1, keepdims=True)
    return centred


def _history(series: np.ndarray[Any, Any], order: int) -> np.ndarray[Any, Any]:
    """Return one row per bin from ``order`` on: 1 and the ``order`` bins before it of each series.

    The constant takes up what the means of these bins differ from the means of the series.
    """
    n = series.shape[1]
    past = [series[:, order - lag : n - lag].T for lag in range(1, order + 1)]
    return np.hstack([np.ones((n - order, 1)), *past])


def _fit(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the coefficients of a least-squares fit with a very small ridge.

    With regressors that repeat each other and large counts the ridge is lost in rounding and there
    is no single solution. Then it is the smallest one that explains as much: the combinations of
    the scaled regressors that vanish get no weight.
    """
    gram = x.T @ x + 1e-8 * np.eye(x.shape[1])
    size = np.sqrt(np.diag(gram))
    values, vectors = np.linalg.eigh(gram / np.outer(size, size))
    kept = values > _COLLINEAR
    basis = vectors[:, kept]
    scaled = (basis / values[kept]) @ (basis.T @ ((x / size).T @ y))
    solution: np.ndarray[Any, Any] = (scaled.T / size).T
    return solution


def _model(
    series: np.ndarray[Any, Any], order: int, n_freqs: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Fit an autoregressive model; return ``A(f)`` for every frequency and the noise covariance.

    The model is one of the deviations from the means: with its mean a series would predict another
    one just by having a mean.

    ``A(f)`` is ``1 - sum_k A_k exp(-2 pi i f k)``. A recording that is too short for any fit gives
    the model without a past.
    """
    d, n = series.shape
    lags, noise = np.zeros((order, d, d)), np.eye(d)
    if n > order + 1:
        series = _centred(series)
        x, y = _history(series, order), series[:, order:].T
        weights = _fit(x, y)
        lags = weights[1:].reshape(order, d, d).transpose(0, 2, 1)
        residuals = y - x @ weights
        noise = residuals.T @ residuals / len(residuals)
    freqs = np.linspace(0, 0.5, n_freqs)
    phases = np.exp(-2j * np.pi * np.outer(freqs, np.arange(1, order + 1)))
    return np.eye(d) - np.tensordot(phases, lags, axes=1), noise


def _share(size: np.ndarray[Any, Any], axis: int) -> np.ndarray[Any, Any]:
    """Divide by the Euclidean norm along an axis and put the frequencies last."""
    norm = np.sqrt((size**2).sum(axis=axis, keepdims=True))
    share = np.divide(size, norm, out=np.zeros_like(size), where=norm > 0.0)
    last: np.ndarray[Any, Any] = np.moveaxis(share, 0, -1)
    return last


def _granger(source: np.ndarray[Any, Any], known: list[np.ndarray[Any, Any]], order: int) -> float:
    """Return the log ratio of the errors for ``known[0]`` without and with the source."""
    n = min(series.size for series in (source, *known))
    series = _centred(np.array([one[:n] for one in (*known, source)]))
    if n - order <= order * len(series) + 1:
        return 0.0  # more unknowns than bins
    y = series[0, order:]

    def error(used: np.ndarray[Any, Any]) -> float:
        x = _history(used, order)
        return float(np.sum((y - x @ _fit(x, y)) ** 2))

    without = error(series[:-1])
    if without <= 1e-12 * float(y @ y):
        return 0.0  # the past of the known series explains everything
    return float(np.log(without / max(error(series), 1e-30)))


def pairwise_granger_causality(
    source: np.ndarray[Any, Any], target: np.ndarray[Any, Any], bin_size: int = 10, order: int = 5
) -> float:
    """Compute the Granger causality from one spike train to another (Granger, 1969).

    Parameters
    ----------
    source : np.ndarray[Any, Any]
        One-dimensional spike train whose past may help.
    target : np.ndarray[Any, Any]
        One-dimensional spike train that is predicted.
    bin_size : int, default=10
        Number of samples per spike-count bin.
    order : int, default=5
        Number of past bins in the model.

    Returns
    -------
    float
        ``ln(error without the source / error with it)`` of two regressions with a constant. Of
        independent trains it is about ``order`` divided by the number of bins. It is 0 when there
        are not more bins than coefficients, and when the past of the target explains the target.

    Raises
    ------
    ValueError
        If a number is not a positive integer or a train is not one-dimensional and finite.
    """
    bin_size = _require_positive_int("bin_size", bin_size)
    order = _require_positive_int("order", order)
    cs = _binned_train(source, bin_size, name="source")
    return _granger(cs, [_binned_train(target, bin_size, name="target")], order)


def conditional_granger_causality(
    source: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    condition: np.ndarray[Any, Any],
    bin_size: int = 10,
    order: int = 5,
) -> float:
    """Compute the Granger causality that a third spike train does not explain (Geweke, 1984).

    Parameters
    ----------
    source : np.ndarray[Any, Any]
        One-dimensional spike train whose past may help.
    target : np.ndarray[Any, Any]
        One-dimensional spike train that is predicted.
    condition : np.ndarray[Any, Any]
        One-dimensional spike train whose past stands in both regressions.
    bin_size : int, default=10
        Number of samples per spike-count bin.
    order : int, default=5
        Number of past bins in the model.

    Returns
    -------
    float
        ``ln(error without the source / error with it)``, 0 in the cases of
        `pairwise_granger_causality`.

    Raises
    ------
    ValueError
        If a number is not a positive integer or a train is not one-dimensional and finite.
    """
    bin_size = _require_positive_int("bin_size", bin_size)
    order = _require_positive_int("order", order)
    cs = _binned_train(source, bin_size, name="source")
    known = [
        _binned_train(target, bin_size, name="target"),
        _binned_train(condition, bin_size, name="condition"),
    ]
    return _granger(cs, known, order)


def spectral_granger_causality(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 10, order: int = 5, n_freqs: int = 64
) -> np.ndarray[Any, Any]:
    """Compute the Granger causality between every two spike trains by frequency (Geweke, 1982).

    Every pair gets a model of its own, so a third train that drives both of them shows as a
    causality between them. The mean over the frequencies is the pairwise causality, up to the
    number of past bins that the target alone would need.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One-dimensional spike trains; all have to give the same number of bins.
    bin_size : int, default=10
        Number of samples per spike-count bin.
    order : int, default=5
        Number of past bins in the model.
    n_freqs : int, default=64
        Number of frequencies from 0 to half a cycle per bin.

    Returns
    -------
    np.ndarray[Any, Any]
        Causality with the shape target, source, frequency; 0 on the diagonal.

    Raises
    ------
    ValueError
        If a number is not a positive integer, there is no train, a train is not one-dimensional
        and finite, or the numbers of bins differ.
    """
    bin_size = _require_positive_int("bin_size", bin_size)
    order = _require_positive_int("order", order)
    n_freqs = _require_positive_int("n_freqs", n_freqs)
    binned = _binned_population(trains, bin_size)
    d = binned.shape[0]
    gc = np.zeros((d, d, n_freqs))
    for i, j in ((i, j) for i in range(d) for j in range(d) if i != j):
        a, noise = _model(binned[[i, j]], order, n_freqs)
        # The transfer function is [[a11, -a01], ...] / det A; the determinant cancels below.
        own, other = a[:, 1, 1], -a[:, 0, 1]
        power = (
            noise[0, 0] * np.abs(own) ** 2
            + noise[1, 1] * np.abs(other) ** 2
            + 2.0 * noise[0, 1] * np.real(own * other.conj())
        )
        # The part of the source noise that the target noise does not already hold.
        free = noise[1, 1] - noise[0, 1] ** 2 / noise[0, 0] if noise[0, 0] > 0.0 else 0.0
        rest = np.maximum(power - free * np.abs(other) ** 2, 1e-30 * power)
        ratio = np.divide(power, rest, out=np.ones(n_freqs), where=power > 0.0)
        gc[i, j] = np.log(np.maximum(ratio, 1.0))
    return gc


def partial_directed_coherence(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 10, order: int = 5, n_freqs: int = 64
) -> np.ndarray[Any, Any]:
    """Compute the partial directed coherence of spike trains (Baccala and Sameshima, 2001).

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One-dimensional spike trains; all have to give the same number of bins.
    bin_size : int, default=10
        Number of samples per spike-count bin.
    order : int, default=5
        Number of past bins in the model.
    n_freqs : int, default=64
        Number of frequencies from 0 to half a cycle per bin.

    Returns
    -------
    np.ndarray[Any, Any]
        ``|A_ij(f)|`` divided by the norm of its column, with the shape target, source, frequency.

    Raises
    ------
    ValueError
        If a number is not a positive integer, there is no train, a train is not one-dimensional
        and finite, or the numbers of bins differ.
    """
    bin_size = _require_positive_int("bin_size", bin_size)
    order = _require_positive_int("order", order)
    n_freqs = _require_positive_int("n_freqs", n_freqs)
    a, _ = _model(_binned_population(trains, bin_size), order, n_freqs)
    return _share(np.abs(a), axis=1)


def directed_transfer_function(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 10, order: int = 5, n_freqs: int = 64
) -> np.ndarray[Any, Any]:
    """Compute the directed transfer function of spike trains (Kaminski and Blinowska, 1991).

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One-dimensional spike trains; all have to give the same number of bins.
    bin_size : int, default=10
        Number of samples per spike-count bin.
    order : int, default=5
        Number of past bins in the model.
    n_freqs : int, default=64
        Number of frequencies from 0 to half a cycle per bin.

    Returns
    -------
    np.ndarray[Any, Any]
        ``|H_ij(f)|`` with ``H = A^-1``, divided by the norm of its row, with the shape target,
        source, frequency. The square is the share of the power that the paper calls gamma squared.

    Raises
    ------
    ValueError
        If a number is not a positive integer, there is no train, a train is not one-dimensional
        and finite, or the numbers of bins differ.
    """
    bin_size = _require_positive_int("bin_size", bin_size)
    order = _require_positive_int("order", order)
    n_freqs = _require_positive_int("n_freqs", n_freqs)
    a, _ = _model(_binned_population(trains, bin_size), order, n_freqs)
    # The inverse without the division by the determinant, which the norm of the row removes: it
    # has a limit where A(f) is singular, at the frequency of an undamped rhythm.
    left, size, right = np.linalg.svd(a)
    size = size / size[:, :1]
    others = np.stack([np.delete(size, k, axis=1).prod(axis=1) for k in range(len(trains))], axis=1)
    transfer = right.conj().swapaxes(1, 2) * others[:, np.newaxis] @ left.conj().swapaxes(1, 2)
    return _share(np.abs(transfer), axis=2)
