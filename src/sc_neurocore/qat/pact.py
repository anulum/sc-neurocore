# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PACT parameterised clipping activation

"""PACT: PArameterized Clipping acTivation for quantisation-aware training.

PACT replaces the unbounded ReLU with a clipping activation whose upper bound
``alpha`` is a trainable parameter, so the network learns the activation range
that minimises quantisation error instead of relying on a fixed clip:

    y = clip(x, 0, alpha)          (parameterised clip)
    y_q = round(y / s) * s,  s = alpha / (2**n_bits - 1)   (uniform quantise)

The backward pass takes the rounding as the identity (straight-through estimator).
The gradient to ``x`` is 1 for ``0 <= x < alpha`` and 0 elsewhere; the gradient to
``alpha`` is 1 where the input saturates the bound (``x >= alpha``) and 0 elsewhere.
Clipping the activation range is what makes low bit-width activation quantisation
viable, complementing the learned-step weight quantiser in
:mod:`sc_neurocore.qat.lsq`.

The gradient of the loss can lower ``alpha`` only while inputs saturate it. The
paper therefore starts from a large bound and adds an L2 penalty for ``alpha`` to
the loss, with the same strength as for the weights (``weight_decay`` of the
optimiser); without it a bound above all inputs stays where it is.

Reference: Choi et al. 2018 — "PACT: Parameterized Clipping Activation for
Quantized Neural Networks".
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn

from ._integer_grid import integer_bounds

_SMALLEST_BOUND = 1e-8


def _codes(x: torch.Tensor, bound: torch.Tensor, n_levels: int) -> torch.Tensor:
    """Return the integer code, as a float, of ``x`` clipped to ``[0, bound]``."""
    clipped = x.clamp(min=0.0).minimum(bound)
    return torch.round(clipped / (bound / n_levels)).clamp(max=n_levels)


class _PACTQuantize(torch.autograd.Function):
    """The PACT activation with the gradients of the paper."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: torch.Tensor, n_levels: int) -> torch.Tensor:
        """Clip ``x`` to ``[0, alpha]`` and round it to ``n_levels`` steps."""
        bound = alpha.clamp(min=_SMALLEST_BOUND)
        ctx.save_for_backward(x, bound)
        return _codes(x, bound, n_levels) * (bound / n_levels)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Return the gradients of the input and of the bound."""
        x, bound = ctx.saved_tensors
        grad_alpha = (grad_output * (x >= bound)).sum()
        return grad_output * ((x >= 0.0) & (x < bound)), grad_alpha, None


class PACTActivation(nn.Module):
    """Parameterised clipping activation with uniform quantisation.

    Parameters
    ----------
    n_bits : int, default=8
        Activation quantiser bit width from 2 to 24. The activation grid has
        ``2**n_bits - 1`` positive levels over ``[0, alpha]``.
    alpha_init : float, default=6.0
        Initial clipping bound.

    Attributes
    ----------
    alpha : torch.nn.Parameter
        The learned clipping bound. A value that the optimiser has moved below
        ``1e-8`` is used as ``1e-8`` and keeps its gradient.

    Raises
    ------
    ValueError
        If the bit width is outside 2 to 24, or if ``alpha_init`` is not positive and
        finite.
    """

    def __init__(self, n_bits: int = 8, alpha_init: float = 6.0) -> None:
        """Check the grid and the bound."""
        super().__init__()
        self.n_levels = integer_bounds(n_bits, unsigned=True)[1]
        if not 0.0 < alpha_init < math.inf:
            raise ValueError(f"alpha_init must be positive and finite, got {alpha_init}")
        self.n_bits = n_bits
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Clip ``x`` to ``[0, alpha]`` and quantise to ``n_bits`` levels.

        Parameters
        ----------
        x : torch.Tensor
            Pre-activation values.

        Returns
        -------
        torch.Tensor
            Clipped, quantised activations, differentiable in ``x`` and
            ``alpha``.
        """
        return cast(torch.Tensor, _PACTQuantize.apply(x, self.alpha, self.n_levels))

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return integer activation codes and the scale for export.

        Parameters
        ----------
        x : torch.Tensor
            Pre-activation values to encode with the learned clip.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Integer codes in ``[0, n_levels]`` and the scalar activation scale.
            Their product is the result of :meth:`forward`.

        Raises
        ------
        ValueError
            If an input is NaN or the learned bound is not finite.
        """
        bound = self.alpha.detach().clamp(min=_SMALLEST_BOUND)
        codes = _codes(x.detach(), bound, self.n_levels)
        if not bool(torch.isfinite(bound)) or bool(torch.isnan(codes).any()):
            raise ValueError("integer codes need a finite bound and inputs that are not NaN")
        return codes.to(torch.int32), bound / self.n_levels

    def extra_repr(self) -> str:
        """Return the bit width and the bound for the text of the module."""
        return f"n_bits={self.n_bits}, alpha={self.alpha.item():.3f}"
