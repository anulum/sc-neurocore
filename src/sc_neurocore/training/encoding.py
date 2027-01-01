# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike encoding: convert continuous values to spike trains

"""Spike encoding: convert continuous values to spike trains.

All encoders return ``float32`` tensors with values in {0, 1} and time as the first axis.
"""

from __future__ import annotations

import math

import torch


def rate_encode(x: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    """Draw spikes whose probability per step is the input value.

    Parameters
    ----------
    x : torch.Tensor
        Finite values of any shape. Values outside ``[0, 1]`` are clamped.
    n_timesteps : int
        Number of time steps, at least 1.

    Returns
    -------
    torch.Tensor
        Independent spikes, shape ``(n_timesteps, *x.shape)``.

    Raises
    ------
    ValueError
        If ``x`` holds a NaN or an infinity or ``n_timesteps`` is below 1.
    """
    probability = _finite_values(x, n_timesteps).clamp(0.0, 1.0)
    return (torch.rand(n_timesteps, *x.shape, device=x.device) < probability).float()


def latency_encode(x: torch.Tensor, n_timesteps: int, tau: float = 5.0) -> torch.Tensor:
    """Give each value one spike, the earlier the larger the value is.

    The spike falls into step ``floor(tau * (1 - x))`` after input clamping.
    Values whose step lies beyond the window spike in its last step.
    A value of one always spikes in step zero.

    Parameters
    ----------
    x : torch.Tensor
        Finite values of any shape. Values outside ``[1e-6, 1]`` are clamped.
    n_timesteps : int
        Number of time steps, at least 1.
    tau : float, default=5.0
        Positive, finite spread in steps. Whole and fractional steps use
        the same scale, even beyond the range of a 64-bit integer.

    Returns
    -------
    torch.Tensor
        Exactly one spike for each value, shape ``(n_timesteps, *x.shape)``.

    Raises
    ------
    ValueError
        If ``x`` holds a NaN or an infinity, ``n_timesteps`` is below 1 or ``tau`` is
        not positive and finite.
    """
    if not 0.0 < tau < math.inf:
        raise ValueError(f"tau must be positive and finite, got {tau}")
    values = _finite_values(x, n_timesteps)
    if n_timesteps == 1:
        return torch.ones_like(values.unsqueeze(0), dtype=torch.float32)

    # A whole number of steps may exceed both a tensor integer and the input's range.
    spread = float(min(tau, torch.finfo(values.dtype).max))
    delay = spread * (1.0 - values.clamp(1e-6, 1.0))
    if spread <= n_timesteps:
        spike_step = delay.long()
    else:
        overflow = delay >= torch.iinfo(torch.int64).max
        spike_step = delay.masked_fill(overflow, 0).long()
        # The last index need not be representable in the input's floating type.
        spike_step.masked_fill_(overflow, n_timesteps - 1).clamp_max_(n_timesteps - 1)
    spikes = torch.zeros((n_timesteps, *x.shape), device=x.device, dtype=torch.float32)
    return spikes.scatter_(0, spike_step.unsqueeze(0), 1.0)


def _finite_values(x: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    """Return the values in single precision or better, or refuse them."""
    if n_timesteps < 1:
        raise ValueError(f"n_timesteps must be at least 1, got {n_timesteps}")
    if not torch.isfinite(x).all():
        raise ValueError("x must hold finite values only")
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _integer_spikes(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Compare the higher sample with a saturated sum to keep the full integer distance."""
    highest = torch.iinfo(torch.int64).max
    limit = math.floor(threshold)
    if limit >= 2 * highest + 1:
        return torch.zeros_like(x, dtype=torch.float32)

    signal = x.long()
    if x.dtype == getattr(torch, "uint64", None):
        # Flipping the sign bit maps unsigned order onto signed order without changing gaps.
        signal = signal.bitwise_xor(torch.iinfo(torch.int64).min)
    lower = torch.minimum(signal[:-1], signal[1:])
    upper = torch.maximum(signal[:-1], signal[1:])
    # A distance may need 64 magnitude bits. Add its threshold in at most two signed parts.
    if limit > highest:
        lower = lower.clamp_max(0) + highest
        limit -= highest
    cutoff = lower.clamp_max(highest - limit) + limit
    first = torch.zeros_like(signal[:1], dtype=torch.float32)
    return torch.cat((first, (upper > cutoff).float()))


def delta_encode(x: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
    """Spike where a signal changes by more than a threshold from one step to the next.

    Parameters
    ----------
    x : torch.Tensor
        Finite signal, shape ``(T, *batch)``. Integer and Boolean samples
        are compared exactly even when their distance exceeds the
        largest signed 64-bit value.
    threshold : float, default=0.1
        Change that must be exceeded, in either direction; finite and not negative.

    Returns
    -------
    torch.Tensor
        Spikes in the shape of ``x``. The first step has no predecessor and never spikes.

    Raises
    ------
    ValueError
        If ``x`` holds a NaN or an infinity or ``threshold`` is negative or not finite.
    """
    if not 0.0 <= threshold < math.inf:
        raise ValueError(f"threshold must be finite and not negative, got {threshold}")
    if not torch.isfinite(x).all():
        raise ValueError("x must hold finite values only")
    if not x.is_floating_point():
        return _integer_spikes(x, threshold)
    return (torch.diff(x, dim=0, prepend=x[:1]).abs() > threshold).float()
