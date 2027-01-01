# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — DelayLinear: trainable per-synapse delays

"""Learnable-delay linear layer for surrogate gradient SNN training.

Implements the DCLS (Dilated Convolutions with Learnable Spacings)
principle applied to fully-connected SNN layers. Each synapse has a
trainable weight AND a trainable delay. During forward pass, the input
spike history is queried at fractional delay positions via linear
interpolation, making delays differentiable.

References
----------
Hammouamri et al. 2023 — "Learning Delays in SNNs using DCLS"
Göltz et al. 2025 — "DelGrad: exact gradients for delays on BrainScaleS-2"
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class DelayLinear(nn.Module):
    """Linear layer with trainable per-synapse delays.

    Call :meth:`step` once for each timestep and :meth:`reset` between sequences. The
    layer keeps the recent inputs of every sample of the batch. For each output ``j`` it
    returns::

        output[j] = sum_i W[j,i] * interp(history[i], t - D[j,i])

    where ``interp`` interpolates linearly between the two neighbouring timesteps, so
    that the loss has a gradient with respect to the delays. The gradient also reaches
    the inputs of the earlier steps, and so the layers in front of this one.

    :attr:`delays_int` and :meth:`to_nir_delay_array` give the rounded delays for the
    hardware and for ``Projection(delay=array)``.

    Parameters
    ----------
    in_features : int
        Number of input neurons.
    out_features : int
        Number of output neurons.
    max_delay : int, default=16
        Maximum delay in timesteps; a delay may lie anywhere in ``[0, max_delay]``.
    bias : bool, default=False
        Include bias term (default False for SNN).
    learn_delay : bool, default=True
        Make delays trainable (default True).
    init_delay : float, default=1.0
        Initial delay value for all synapses (default 1.0).

    Attributes
    ----------
    delay : torch.Tensor
        Delay of each synapse in time steps, one row for each output.

    Raises
    ------
    ValueError
        If a size is not positive, ``max_delay`` is negative, or ``init_delay`` lies
        outside ``[0, max_delay]``.
    """

    delay: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        max_delay: int = 16,
        bias: bool = False,
        learn_delay: bool = True,
        init_delay: float = 1.0,
    ):
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        if max_delay < 0:
            raise ValueError("max_delay must be non-negative")
        if not 0.0 <= init_delay <= max_delay:
            raise ValueError(f"init_delay must lie in [0, {max_delay}], got {init_delay}")
        self.in_features = in_features
        self.out_features = out_features
        self.max_delay = max_delay

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        delay_init = torch.full((out_features, in_features), float(init_delay))
        if learn_delay:
            self.delay = nn.Parameter(delay_init)
        else:
            self.register_buffer("delay", delay_init)

        # The newest input comes first, so that the index of an entry is its delay.
        self._recent: deque[torch.Tensor] = deque(maxlen=max_delay + 1)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for a copy or a pickle, with a history that has no graph."""
        state: dict[str, Any] = self.__dict__.copy()
        state["_recent"] = deque((x.detach() for x in self._recent), maxlen=self.max_delay + 1)
        return state

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Ignore the spike history that checkpoints up to 4.3 hold beside the parameters."""
        state_dict.pop(f"{prefix}_history", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def reset(self) -> None:
        """Clear spike history. Call between sequences."""
        self._recent.clear()

    def detach_history(self) -> None:
        """Keep the recent inputs but cut their gradient.

        Truncated backpropagation through a long sequence calls this after each
        ``backward()``; :meth:`reset` would lose the inputs that are still on their way.
        """
        recent = [x.detach() for x in self._recent]
        self._recent.clear()
        self._recent.extend(recent)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """Process one timestep.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, in_features) or (in_features,).
            Input spikes (binary or continuous).

        Returns
        -------
        torch.Tensor
            Shape (batch, out_features) or (out_features,).
            Weighted, delayed input current of each sample.

        Raises
        ------
        ValueError
            If the input has another shape, or another batch size than the inputs since
            the last :meth:`reset`.
        """
        if x.dim() not in (1, 2) or x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected shape (batch, {self.in_features}) or ({self.in_features},), "
                f"got {tuple(x.shape)}"
            )
        batch = x.reshape(-1, self.in_features).to(self.weight)
        if self._recent and self._recent[0].shape != batch.shape:
            raise ValueError(
                f"the batch size changed from {self._recent[0].shape[0]} to {batch.shape[0]}; "
                "call reset() between sequences"
            )
        self._recent.appendleft(batch)

        history = torch.cat(tuple(self._recent), dim=1)
        kernel = self._delay_kernel()[: len(self._recent)]
        output: torch.Tensor = history @ kernel.transpose(1, 2).flatten(0, 1)
        if self.bias is not None:
            output = output + self.bias
        return output.squeeze(0) if x.dim() == 1 else output

    def _delay_kernel(self) -> torch.Tensor:
        """Return the weight of each synapse at each delay, (max_delay + 1, out, in)."""
        limited = self.delay.detach().clamp(0, self.max_delay)
        # A delay at either end of the range is still trained; clamp() alone may stop there.
        delay = torch.where(self.delay == limited, self.delay, limited)
        lower = limited.long().clamp(max=max(self.max_delay - 1, 0))
        upper = (lower + 1).clamp(max=self.max_delay)
        fraction = delay - lower
        kernel = self.weight.new_zeros(self.max_delay + 1, self.out_features, self.in_features)
        kernel = kernel.scatter_add(0, lower.unsqueeze(0), (self.weight * (1 - fraction))[None])
        return kernel.scatter_add(0, upper.unsqueeze(0), (self.weight * fraction)[None])

    @property
    def delays_int(self) -> torch.Tensor:
        """Quantized integer delays for hardware export; a delay that is NaN raises ``ValueError``."""
        if torch.isnan(self.delay).any():
            raise ValueError("a delay is NaN, so it has no number of steps")
        with torch.no_grad():
            return self.delay.clamp(0, self.max_delay).round().long()

    def to_nir_delay_array(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Export the whole delays for ``Projection(delay=array)``.

        Returns
        -------
        np.ndarray[tuple[int], np.dtype[np.float64]]
            One delay for each synapse in the order of a dense projection: first the
            synapses of input 0 to every output, then those of input 1.
        """
        return np.asarray(self.delays_int.T.reshape(-1).cpu().numpy(), dtype=np.float64)

    def extra_repr(self) -> str:
        """Return the sizes and the delay settings for ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"max_delay={self.max_delay}, learn_delay={isinstance(self.delay, nn.Parameter)}"
        )
