# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learned Step Size Quantization (LSQ)

"""Learned Step Size Quantization for quantisation-aware training.

LSQ makes the quantiser's step size ``s`` a trainable parameter learned jointly
with the weights, rather than a fixed function of the running weight range. The
forward pass quantises ``v`` onto the integer grid ``[qmin, qmax]`` at step
``s``; the backward pass propagates a gradient to ``s`` itself:

    ∂v̂/∂s = round(v/s) - v/s        for qmin < v/s < qmax
    ∂v̂/∂s = qmin                     for v/s <= qmin
    ∂v̂/∂s = qmax                     for v/s >= qmax

and a straight-through gradient to ``v``, which is 1 for qmin < v/s < qmax and 0
elsewhere. The step-size gradient is scaled by ``1 / sqrt(qmax * n)`` (``n`` =
elements per step) so its magnitude matches the weight gradients during joint
optimisation. The step is initialised to ``2 * mean(|v|) / sqrt(qmax)``.

A single scalar step gives per-tensor quantisation, as in the paper; one step per
output channel gives per-channel quantisation, which pairs naturally with the
per-channel observers in :mod:`sc_neurocore.qat.observers`.

The paper leaves two cases open. Weights that are all zero have no step size yet;
they are quantised to zero, and the step is set from the first weights that are
not. A step that the optimiser has moved to zero or below is no step size either
and is set again from the weights.

Reference: Esser et al. 2020 — "Learned Step Size Quantization" (ICLR).
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn

from ._integer_grid import finite_copy, integer_bounds

_SMALLEST_STEP = 1e-8


class _LSQQuantize(torch.autograd.Function):
    """The LSQ quantiser with the gradients of equations 3 and 5 of the paper."""

    @staticmethod
    def forward(
        ctx: Any, v: torch.Tensor, step: torch.Tensor, qmin: int, qmax: int, grad_scale: float
    ) -> torch.Tensor:
        """Quantise ``v`` at the learned ``step`` onto ``[qmin, qmax]``."""
        step = step.clamp(min=_SMALLEST_STEP)
        ctx.save_for_backward(v, step)
        ctx.grid = (qmin, qmax, grad_scale)
        return torch.round((v / step).clamp(qmin, qmax)) * step

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        """Return the gradients of the value and of the step."""
        v, step = ctx.saved_tensors
        qmin, qmax, grad_scale = ctx.grid
        ratio = v / step
        inside = (ratio > qmin) & (ratio < qmax)
        slope = torch.where(inside, torch.round(ratio) - ratio, ratio.clamp(qmin, qmax))
        grad_step = (grad_output * slope * grad_scale).sum_to_size(step.shape)
        return grad_output * inside, grad_step, None, None, None


class LSQQuantizer(nn.Module):
    """Learned-step-size fake quantiser for signed weights.

    Parameters
    ----------
    n_bits : int, default=8
        Quantiser bit width from 2 to 24. The signed grid is
        ``[-2**(n_bits-1), 2**(n_bits-1) - 1]``.
    per_channel : bool, default=False
        Learn one step per channel along ``ch_axis`` instead of a single
        scalar step.
    ch_axis : int, default=0
        Channel axis used when ``per_channel`` is set; a negative one counts
        from the end.
    num_channels : int | None, default=None
        Channel count; required when ``per_channel`` is set.

    Attributes
    ----------
    step : nn.Parameter
        The learned step size(s), set from the first input.
    qmin, qmax : int
        The smallest and the largest code of the grid.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24, or if ``per_channel`` is set without a
        positive channel count.
    """

    step: nn.Parameter
    qmin: int
    qmax: int
    _initialized: torch.Tensor

    def __init__(
        self,
        n_bits: int = 8,
        *,
        per_channel: bool = False,
        ch_axis: int = 0,
        num_channels: int | None = None,
    ) -> None:
        """Initialise the learned-step quantiser and its lazy calibration state."""
        super().__init__()
        self.qmin, self.qmax = integer_bounds(n_bits)
        self.n_bits = n_bits
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        shape: tuple[int, ...] = ()
        if per_channel:
            if num_channels is None or num_channels < 1:
                raise ValueError("per_channel quantisation requires num_channels of at least 1")
            shape = (num_channels,)
        self.step = nn.Parameter(torch.ones(shape))
        self.register_buffer("_initialized", torch.zeros((), dtype=torch.bool))

    def _step_for(self, x: torch.Tensor) -> torch.Tensor:
        """Return the step shaped for ``x``, set from ``x`` where there is no valid one."""
        channels = x.shape[self.ch_axis] if self.per_channel else 1
        if channels != self.step.numel():
            raise ValueError(
                f"the weights have {channels} channels, the quantiser {self.step.numel()}"
            )
        unset = (self.step <= 0.0) | ~self._initialized
        if bool(unset.any()):
            self._set_step(x, unset)
        if not self.per_channel:
            return self.step
        shape = [1] * x.dim()
        shape[self.ch_axis] = channels
        return self.step.reshape(shape)

    @torch.no_grad()
    def _set_step(self, x: torch.Tensor, unset: torch.Tensor) -> None:
        """Set the steps marked in ``unset`` to ``2 * mean(|x|) / sqrt(qmax)``."""
        if x.numel() == 0 or not bool(torch.isfinite(x.abs().sum())):
            raise ValueError("a step size needs weights that are finite and not empty")
        rows = x.movedim(self.ch_axis, 0) if self.per_channel else x
        mean = rows.reshape(self.step.numel(), -1).abs().mean(dim=1).reshape(self.step.shape)
        self.step.copy_(torch.where(unset, 2.0 * mean / math.sqrt(self.qmax), self.step))
        self._initialized.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantise ``x`` at the learned step, with the LSQ gradient.

        Parameters
        ----------
        x : torch.Tensor
            Full-precision weights to quantise.

        Returns
        -------
        torch.Tensor
            The quantised-dequantised weights, differentiable in both ``x`` and
            the step size.

        Raises
        ------
        ValueError
            If ``x`` has another number of channels than the quantiser, or if it is to
            set a step size and is empty or not finite.
        """
        step = self._step_for(x)
        n_elements = max(x.numel() // self.step.numel(), 1)
        grad_scale = 1.0 / math.sqrt(self.qmax * n_elements)
        return cast(
            torch.Tensor,
            _LSQQuantize.apply(x, step, self.qmin, self.qmax, grad_scale),
        )

    def integer_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return integer codes and the step(s) for hardware export.

        Parameters
        ----------
        x : torch.Tensor
            Weights to encode at the learned step. As in :meth:`forward`, they set a
            step that no weights have set before or that is not positive.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Integer codes clamped to the grid, and the per-tensor or
            per-channel effective positive step size(s), clamped to the same
            minimum of ``1e-8`` used by the forward quantiser.

        Raises
        ------
        ValueError
            If the weights or the learned step are not finite, or if ``x`` has another
            number of channels than the quantiser.
        """
        step = self._step_for(x).detach().clamp(min=_SMALLEST_STEP)
        if not bool(torch.isfinite(x).all() and torch.isfinite(step).all()):
            raise ValueError("integer codes need weights and a step size that are finite")
        codes = torch.round((x.detach() / step).clamp(self.qmin, self.qmax))
        return codes.to(torch.int32), step.reshape(self.step.shape)


class LSQLinear(nn.Module):
    """Linear layer whose weights are quantised by a learned step size.

    Per-channel (per output neuron) quantisation is the default, matching the
    granularity that recovers most of the accuracy lost to low-bit weights.

    Parameters
    ----------
    in_features, out_features : int
        Layer dimensions.
    n_bits : int, default=8
        Weight quantiser bit width from 2 to 24.
    per_channel : bool, default=True
        Learn one step per output neuron (default) or a single scalar step.
    bias : bool, default=True
        Whether to include a full-precision bias.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_bits: int = 8,
        per_channel: bool = True,
        bias: bool = True,
    ) -> None:
        """Construct a linear layer with scalar or per-output learned quantisation."""
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.weight_quant = LSQQuantizer(
            n_bits,
            per_channel=per_channel,
            ch_axis=0,
            num_channels=out_features if per_channel else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer with LSQ-quantised weights.

        Parameters
        ----------
        x : torch.Tensor
            Input whose last axis has ``in_features`` values.

        Returns
        -------
        torch.Tensor
            The output, differentiable in the input, the weights, the step and the bias.
        """
        w_q = self.weight_quant(self.linear.weight)
        return nn.functional.linear(x, w_q, self.linear.bias)

    def export_quantized(self) -> dict[str, Any]:
        """Export integer weights, the learned step(s), and the bias.

        Returns
        -------
        dict[str, Any]
            ``weight_int`` (int32 codes), ``step`` (per-tensor or per-channel),
            ``n_bits``, ``per_channel``, and optionally ``bias``, a copy of the trained one.

        Raises
        ------
        ValueError
            If a weight, a step or a bias is not finite.
        """
        codes, step = self.weight_quant.integer_weights(self.linear.weight)
        result: dict[str, Any] = {
            "weight_int": codes,
            "step": step,
            "n_bits": self.weight_quant.n_bits,
            "per_channel": self.weight_quant.per_channel,
        }
        if self.linear.bias is not None:
            result["bias"] = finite_copy(self.linear.bias)
        return result
