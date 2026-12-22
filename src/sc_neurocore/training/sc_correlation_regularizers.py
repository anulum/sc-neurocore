# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Stochastic-computing correlation regularizers

"""Correlation regularizers for stochastic-computing bitstream training."""

from __future__ import annotations

import math

import torch


def _require_stream_bank(streams: torch.Tensor) -> None:
    if streams.ndim != 2:
        raise ValueError("streams must be a 2D tensor shaped (n_streams, bitstream_length)")
    if streams.shape[0] < 2:
        raise ValueError("streams must contain at least two streams")
    if streams.shape[1] < 2:
        raise ValueError("streams bitstream_length must be at least two")
    if not bool(torch.isfinite(streams.detach()).all()):
        raise ValueError("streams must contain only finite values")


def pearson_correlation(streams: torch.Tensor, eps: float) -> torch.Tensor:
    """Correlate the rows of a finite two-dimensional tensor.

    Parameters
    ----------
    streams : torch.Tensor
        Shape ``(n_streams, bitstream_length)``.
    eps : float
        Largest norm of the centred row that still counts as constant.

    Returns
    -------
    torch.Tensor
        Square matrix with a unit diagonal. A constant row has the correlation 0 with
        every other one and receives no gradient.

    Raises
    ------
    ValueError
        If ``eps`` is not positive and finite.
    """
    if not 0.0 < eps < math.inf:
        raise ValueError("eps must be positive and finite")
    data = streams.to(torch.promote_types(streams.dtype, torch.float32))
    centred = data - data.mean(dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(centred, ord=2, dim=1, keepdim=True)
    # The mean of equal values is rounded, so their centred norm need not be small.
    constant = (data == data[:, :1]).all(dim=1, keepdim=True) | (norm <= eps)
    normalised = centred / norm.masked_fill(constant, math.inf)
    correlation: torch.Tensor = (normalised @ normalised.T).clamp(min=-1.0, max=1.0)
    indices = torch.arange(correlation.shape[0], device=correlation.device)
    correlation[indices, indices] = 1.0
    return correlation


def correlation_matrix(streams: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Return the Pearson correlation matrix across bitstream rows.

    Parameters
    ----------
    streams : torch.Tensor
        At least two finite streams of at least two cycles, one in each row.
    eps : float, default 1e-8
        Largest norm of the centred stream that still counts as constant.

    Returns
    -------
    torch.Tensor
        Shape ``(n_streams, n_streams)`` with a unit diagonal, in single precision or
        that of the streams. A constant stream has the correlation 0 with every other
        one and receives no gradient.

    Raises
    ------
    ValueError
        If the shape, ``eps`` or a value of ``streams`` is out of its domain.
    """
    _require_stream_bank(streams)
    return pearson_correlation(streams, eps)


def pairwise_correlation_penalty(
    streams: torch.Tensor,
    *,
    threshold: float,
    weight: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Penalize off-diagonal stream correlations above ``threshold``.

    Parameters
    ----------
    streams : torch.Tensor
        At least two finite streams of at least two cycles, one in each row.
    threshold : float
        Magnitude from 0 to 1 up to which a correlation costs nothing.
    weight : float, default 1.0
        Finite factor of the penalty, not negative.
    eps : float, default 1e-8
        Largest norm of the centred stream that still counts as constant.

    Returns
    -------
    torch.Tensor
        Weighted mean square of the excess over all pairs of different streams.

    Raises
    ------
    ValueError
        If the streams or a parameter are out of their domain.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in the closed interval [0, 1]")
    if not 0.0 <= weight < math.inf:
        raise ValueError("weight must be nonnegative and finite")

    corr = correlation_matrix(streams, eps=eps)
    mask = ~torch.eye(corr.shape[0], dtype=torch.bool, device=corr.device)
    excess = torch.relu(corr[mask].abs() - threshold)
    return weight * excess.square().mean()


def correlation_penalty(
    observed: torch.Tensor,
    *,
    target: float,
    weight: float = 1.0,
) -> torch.Tensor:
    """Penalize the mean-square distance of correlations from a target.

    Parameters
    ----------
    observed : torch.Tensor
        Finite correlations of any shape, at least one.
    target : float
        Wanted correlation from -1 to 1.
    weight : float, default 1.0
        Finite factor of the penalty, not negative.

    Returns
    -------
    torch.Tensor
        Weighted mean square of the distances, differentiable in ``observed``.

    Raises
    ------
    ValueError
        If ``observed`` is empty or not finite or a parameter is out of its domain.
    """
    if not -1.0 <= target <= 1.0:
        raise ValueError("target must be in the closed interval [-1, 1]")
    if not 0.0 <= weight < math.inf:
        raise ValueError("weight must be nonnegative and finite")
    if observed.numel() == 0:
        raise ValueError("observed must not be empty")
    if not bool(torch.isfinite(observed.detach()).all()):
        raise ValueError("observed must contain only finite values")

    return weight * (observed - target).square().mean()
