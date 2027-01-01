# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantisation observers (per-tensor and per-channel)

"""Range observers that turn weight/activation statistics into quantiser scales.

An observer watches tensors during calibration, tracks their value range, and
converts that range into the ``(scale, zero_point)`` a uniform affine quantiser
needs. Two granularities are provided:

Per-tensor
    One scale for the whole tensor (:class:`MinMaxObserver`).

Per-channel
    One scale per output channel along a chosen axis
    (:class:`PerChannelMinMaxObserver`). Per-channel weight quantisation
    absorbs the wide dynamic-range differences between filters that a single
    per-tensor scale would otherwise clip or under-resolve, which is the
    standard remedy for the accuracy loss of low-bit weight quantisation.

Both support a symmetric scheme (signed weights, ``zero_point == 0``) and an
affine scheme (arbitrary ``[min, max]`` mapped onto the integer grid). The
observed range is a running min/max across every :meth:`observe` call, so a
calibration loop can stream batches through the observer before the scales are
read once via :meth:`calculate_qparams`. The range is part of the ``state_dict``, so a
finished calibration can be stored and loaded into a new observer.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from ._integer_grid import integer_bounds


def _checked(x: torch.Tensor) -> torch.Tensor:
    """Return a calibration tensor without its graph, or refuse it if it has no range."""
    x = x.detach()
    if x.numel() == 0 or not bool(torch.isfinite(x).all()):
        raise ValueError("an observed tensor must hold finite values and must not be empty")
    return x


def _checked_floor(eps: float) -> float:
    """Return the smallest width of a range, which keeps a scale above zero."""
    if not 0.0 < eps < math.inf:
        raise ValueError(f"eps must be positive and finite, got {eps}")
    return eps


def _qparams_from_range(
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    *,
    n_bits: int,
    symmetric: bool,
    unsigned: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive ``(scale, zero_point)`` from an observed range, each of its shape."""
    qmin, qmax = integer_bounds(n_bits, unsigned=unsigned)
    # Zero always belongs to the range, so that it is exactly representable.
    low = min_val.clamp(max=0.0)
    high = max_val.clamp(min=0.0)
    if symmetric:
        if unsigned and bool((low < 0.0).any()):
            raise ValueError(
                "a symmetric unsigned grid starts at zero and cannot hold the negative values "
                "that were observed; use symmetric=False or unsigned=False"
            )
        scale = torch.maximum(-low, high).clamp(min=eps) / qmax
        return scale, torch.zeros_like(scale)
    scale = (high - low).clamp(min=eps) / (qmax - qmin)
    return scale, torch.round(qmin - low / scale).clamp(qmin, qmax)


def fake_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    *,
    n_bits: int,
    unsigned: bool,
) -> torch.Tensor:
    """Quantise then de-quantise ``x`` (simulated quantisation, no STE).

    This is the inference-time / calibration-time fake-quant used to evaluate
    an observer's scales; for training use the learned-step quantisers in
    :mod:`sc_neurocore.qat.lsq`. ``scale`` and ``zero_point`` broadcast against
    ``x``, so per-channel parameters must already be reshaped onto the channel
    axis by the caller.

    Parameters
    ----------
    x : torch.Tensor
        Tensor to fake-quantise.
    scale : torch.Tensor
        Step of the grid, broadcast to the shape of ``x``.
    zero_point : torch.Tensor
        Code of the value 0, broadcast to the shape of ``x``.
    n_bits : int
        Quantiser bit width from 2 to 24.
    unsigned : bool
        Whether the integer grid is unsigned.

    Returns
    -------
    torch.Tensor
        The de-quantised approximation of ``x`` on the integer grid.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24, or if a scale is not positive.
    """
    qmin, qmax = integer_bounds(n_bits, unsigned=unsigned)
    if not bool((scale > 0.0).all()):
        raise ValueError("every scale must be positive")
    codes = torch.round(x / scale + zero_point).clamp(qmin, qmax)
    return (codes - zero_point) * scale


class MinMaxObserver(nn.Module):
    """Per-tensor running min/max range observer.

    Parameters
    ----------
    n_bits : int, default=8
        Quantiser bit width the derived scale targets, from 2 to 24.
    symmetric : bool, default=True
        Use a symmetric (zero-centred) mapping — the default for weights.
    unsigned : bool, default=False
        Target an unsigned integer grid (e.g. non-negative activations). Together with ``symmetric``
        the grid starts at zero, and a negative value in the range is refused.
    eps : float, default=1e-08
        Smallest width of a range; it keeps the scale of a tensor of zeros above zero.

    Attributes
    ----------
    min_val : torch.Tensor
        Smallest value so far.
    max_val : torch.Tensor
        Largest value so far.

    Notes
    -----
    A called function raises ``ValueError`` if the bit width is outside 2 to 24, or if ``eps`` is
    not positive and finite.
    """

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(
        self,
        n_bits: int = 8,
        *,
        symmetric: bool = True,
        unsigned: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        integer_bounds(n_bits, unsigned=unsigned)
        self.n_bits = n_bits
        self.symmetric = symmetric
        self.unsigned = unsigned
        self.eps = _checked_floor(eps)
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))

    def observe(self, x: torch.Tensor) -> torch.Tensor:
        """Fold ``x`` into the running range and return it unchanged.

        Parameters
        ----------
        x : torch.Tensor
            Calibration tensor.

        Returns
        -------
        torch.Tensor
            ``x`` unchanged, so the observer can be dropped into a forward pass.

        Notes
        -----
        A called function raises ``ValueError`` if ``x`` is empty or holds a value that is not
        finite.
        """
        observed = _checked(x)
        self.min_val = torch.minimum(self.min_val, observed.min())
        self.max_val = torch.maximum(self.max_val, observed.max())
        return x

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the ``(scale, zero_point)`` for the observed range.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Scalar scale and zero point.

        Raises
        ------
        RuntimeError
            If no tensor has been observed yet.

        Notes
        -----
        A called function raises ``ValueError`` if a symmetric unsigned grid would have to hold
        negative values.
        """
        if bool(self.min_val > self.max_val):
            raise RuntimeError("MinMaxObserver.calculate_qparams called before any observation")
        return _qparams_from_range(
            self.min_val,
            self.max_val,
            n_bits=self.n_bits,
            symmetric=self.symmetric,
            unsigned=self.unsigned,
            eps=self.eps,
        )

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantise ``x`` with the currently observed scale.

        Parameters
        ----------
        x : torch.Tensor
            Tensor to fake-quantise.

        Returns
        -------
        torch.Tensor
            ``x`` on the integer grid, in its own units.

        Notes
        -----
        A called function raises ``RuntimeError`` if no tensor has been observed yet.
        """
        scale, zero_point = self.calculate_qparams()
        return fake_quantize(x, scale, zero_point, n_bits=self.n_bits, unsigned=self.unsigned)


class PerChannelMinMaxObserver(nn.Module):
    """Per-channel running min/max range observer.

    Tracks an independent min/max — and therefore an independent scale — for
    every slice along ``ch_axis``. For a weight tensor shaped
    ``(out_features, in_features)`` the default ``ch_axis=0`` yields one scale
    per output neuron.

    Parameters
    ----------
    n_bits : int, default=8
        Quantiser bit width the derived scales target, from 2 to 24.
    ch_axis : int, default=0
        Axis whose length is the channel count; a negative one counts from the end.
    symmetric : bool, default=True
        Use a symmetric (zero-centred) mapping — the default for weights.
    unsigned : bool, default=False
        Target an unsigned integer grid. Together with ``symmetric`` the grid starts at zero, and a
        negative value in the range is refused.
    eps : float, default=1e-08
        Smallest width of a range; it keeps the scale of a channel of zeros above zero.

    Attributes
    ----------
    min_vals : torch.Tensor
        Smallest value of each channel so far; empty before the first tensor.
    max_vals : torch.Tensor
        Largest value of each channel so far; empty before the first tensor.

    Notes
    -----
    A called function raises ``ValueError`` if the bit width is outside 2 to 24, or if ``eps`` is
    not positive and finite.
    """

    min_vals: torch.Tensor
    max_vals: torch.Tensor

    def __init__(
        self,
        n_bits: int = 8,
        *,
        ch_axis: int = 0,
        symmetric: bool = True,
        unsigned: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        integer_bounds(n_bits, unsigned=unsigned)
        self.n_bits = n_bits
        self.ch_axis = ch_axis
        self.symmetric = symmetric
        self.unsigned = unsigned
        self.eps = _checked_floor(eps)
        self.register_buffer("min_vals", torch.empty(0))
        self.register_buffer("max_vals", torch.empty(0))

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Take the channel count of a stored calibration before the ranges are copied."""
        for name in ("min_vals", "max_vals"):
            stored = state_dict.get(prefix + name)
            if stored is not None:
                setattr(self, name, getattr(self, name).new_empty(stored.shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def observe(self, x: torch.Tensor) -> torch.Tensor:
        """Fold ``x`` into the running per-channel range and return it unchanged.

        Parameters
        ----------
        x : torch.Tensor
            Calibration tensor whose ``ch_axis`` length is the channel count.

        Returns
        -------
        torch.Tensor
            ``x`` unchanged.

        Notes
        -----
        A called function raises ``ValueError`` if ``x`` is empty, holds a value that is not finite,
        or has another number of channels than the tensors before it.
        """
        channels = _checked(x).movedim(self.ch_axis, 0).reshape(x.shape[self.ch_axis], -1)
        low, high = channels.amin(dim=1), channels.amax(dim=1)
        if self.min_vals.numel() == 0:
            self.min_vals, self.max_vals = low, high
            return x
        self._check_channels(low.numel())
        self.min_vals = torch.minimum(self.min_vals, low)
        self.max_vals = torch.maximum(self.max_vals, high)
        return x

    def _check_channels(self, count: int) -> None:
        """Refuse a tensor whose channels are not the observed ones."""
        if count != self.min_vals.numel():
            raise ValueError(
                f"the tensor has {count} channels, the observed range {self.min_vals.numel()}"
            )

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the per-channel ``(scale, zero_point)`` vectors.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            1-D scale and zero-point tensors, one entry per channel.

        Raises
        ------
        RuntimeError
            If no tensor has been observed yet.

        Notes
        -----
        A called function raises ``ValueError`` if a symmetric unsigned grid would have to hold
        negative values.
        """
        if self.min_vals.numel() == 0:
            raise RuntimeError(
                "PerChannelMinMaxObserver.calculate_qparams called before any observation"
            )
        return _qparams_from_range(
            self.min_vals,
            self.max_vals,
            n_bits=self.n_bits,
            symmetric=self.symmetric,
            unsigned=self.unsigned,
            eps=self.eps,
        )

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantise ``x`` with the observed per-channel scales.

        Parameters
        ----------
        x : torch.Tensor
            Tensor with the observed number of channels along ``ch_axis``.

        Returns
        -------
        torch.Tensor
            ``x`` on the integer grid of each channel, in its own units.

        Notes
        -----
        A called function raises ``RuntimeError`` if no tensor has been observed yet.

        A called function raises ``ValueError`` if ``x`` has another number of channels than the
        observed tensors.
        """
        scale, zero_point = self.calculate_qparams()
        self._check_channels(x.shape[self.ch_axis])
        shape = [1] * x.dim()
        shape[self.ch_axis] = -1
        return fake_quantize(
            x,
            scale.reshape(shape),
            zero_point.reshape(shape),
            n_bits=self.n_bits,
            unsigned=self.unsigned,
        )
