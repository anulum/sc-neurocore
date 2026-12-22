# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Differentiable SNN layers with surrogate gradient support

"""Differentiable SNN layers with surrogate gradient support.

Train in float with PyTorch autograd, deploy to SC bitstreams via to_sc_weights().
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Sequence, Tuple, cast

import torch
import torch.nn as nn

from .surrogate import atan_surrogate

SurrogateFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class SCWeightNoiseModel:
    """Deterministic export-time noise model for SC weight probabilities."""

    mode: str = "binomial"
    bitstream_length: int = 256
    seed: int = 0
    sigma: float = 0.0

    def __post_init__(self) -> None:
        """Refuse an unknown mode, a non-positive bitstream length or a negative sigma."""
        if self.mode not in {"none", "binomial", "gaussian"}:
            raise ValueError(f"unsupported SC weight noise mode: {self.mode}")
        if self.bitstream_length <= 0:
            raise ValueError("bitstream_length must be positive")
        if self.sigma < 0.0:
            raise ValueError("sigma must be non-negative")

    def metadata(self) -> dict[str, Any]:
        """Return the noise model as a plain dictionary for export metadata."""
        return {
            "mode": self.mode,
            "bitstream_length": self.bitstream_length,
            "seed": self.seed,
            "sigma": self.sigma,
        }


SCWeightNoiseSpec = SCWeightNoiseModel | str | Mapping[str, Any] | None


def _coerce_sc_weight_noise_model(noise_model: SCWeightNoiseSpec) -> SCWeightNoiseModel | None:
    if noise_model is None:
        return None
    if isinstance(noise_model, SCWeightNoiseModel):
        return noise_model
    if isinstance(noise_model, str):
        return SCWeightNoiseModel(mode=noise_model)
    return SCWeightNoiseModel(**dict(noise_model))


def _normalise_sc_weight_tensor(weight: torch.Tensor, encoding: str = "unipolar") -> torch.Tensor:
    if encoding not in {"unipolar", "bipolar"}:
        raise ValueError("encoding must be 'unipolar' or 'bipolar'")
    if encoding == "bipolar":
        abs_max = weight.abs().max()
        if abs_max > 0:
            return weight / abs_max
        return torch.zeros_like(weight)

    w_min, w_max = weight.min(), weight.max()
    if w_max > w_min:
        return (weight - w_min) / (w_max - w_min)
    return torch.zeros_like(weight)


def _sc_weight_scale(weight: torch.Tensor, encoding: str = "unipolar") -> torch.Tensor:
    if encoding == "bipolar":
        abs_max = weight.abs().max()
        if abs_max > 0:
            return abs_max
        return torch.ones((), dtype=weight.dtype, device=weight.device)
    return torch.ones((), dtype=weight.dtype, device=weight.device)


def _normalise_sc_bias_tensor(
    bias: torch.Tensor,
    scale: torch.Tensor,
    encoding: str = "unipolar",
) -> torch.Tensor:
    if encoding == "bipolar":
        return bias.detach() / scale
    return bias.detach()


def _apply_sc_weight_noise(
    weight: torch.Tensor,
    model: SCWeightNoiseModel | None,
    layer_index: int,
    encoding: str = "unipolar",
) -> torch.Tensor:
    if model is None or model.mode == "none":
        return weight

    generator = torch.Generator(device=weight.device)
    generator.manual_seed(model.seed + layer_index)
    if encoding == "bipolar":
        probabilities = ((weight.clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)
    else:
        probabilities = weight.clamp(0.0, 1.0)

    if model.mode == "binomial":
        samples = torch.rand(
            (*probabilities.shape, model.bitstream_length),
            generator=generator,
            device=probabilities.device,
            dtype=probabilities.dtype,
        )
        noisy = (samples < probabilities.unsqueeze(-1)).to(probabilities.dtype).mean(dim=-1)
        return 2.0 * noisy - 1.0 if encoding == "bipolar" else noisy

    noise = torch.randn(
        probabilities.shape,
        generator=generator,
        device=probabilities.device,
        dtype=probabilities.dtype,
    )
    noisy = (probabilities + noise * model.sigma).clamp(0.0, 1.0)
    return 2.0 * noisy - 1.0 if encoding == "bipolar" else noisy


def _learnt_decay(beta: float) -> nn.Parameter:
    """Store the log-odds of a decay factor; their sigmoid stays inside (0, 1)."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"a learnt beta must lie in [0, 1], got {beta}")
    inside = max(min(beta, 1.0 - 1e-7), 1e-7)
    return nn.Parameter(torch.tensor(math.log(inside / (1.0 - inside))))


def _learnt_threshold(threshold: float) -> nn.Parameter:
    """Store the logarithm of a threshold; its exponential stays positive."""
    if not 0.0 < threshold < math.inf:
        raise ValueError(f"a learnt threshold must be positive and finite, got {threshold}")
    return nn.Parameter(torch.tensor(math.log(threshold)))


def _exponential_upstroke(
    v: torch.Tensor, beta: torch.Tensor, delta_t: float, v_rh: float
) -> torch.Tensor:
    """Return what the exponential term of Fourcaud-Trocmé et al. 2003 adds in one step.

    The term is a drive like the leak, so one step takes the same share ``1 - beta`` of it.
    """
    exponent = torch.clamp((v - v_rh) / delta_t, max=5.0)
    return (1.0 - beta) * delta_t * torch.exp(exponent)


def _positive_slope(delta_t: float) -> float:
    if not 0.0 < delta_t < math.inf:
        raise ValueError(f"delta_t must be positive and finite, got {delta_t}")
    return delta_t


class LIFCell(nn.Module):
    """Single-step Leaky Integrate-and-Fire with surrogate backward.

    One step computes::

        v[t] = beta * v[t-1] + I[t]
        spike[t] = H(v[t] - threshold)
        v[t] -= spike[t] * threshold  (subtract reset)

    Parameters
    ----------
    beta : float
        Membrane decay of one step.
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not
        positive and finite.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta

        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold

        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(self, current: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one step: leak, integrate, fire against the threshold, subtract-reset.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next)``; the spike carries the surrogate gradient.
        """
        v_next = self.beta * v + current
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * self.threshold
        return spike, v_next


class IFCell(nn.Module):
    """Integrate-and-Fire (no leak, beta=1).

    Simplest spiking model: v[t] = v[t-1] + I[t], fire when v > threshold, then subtract
    the threshold.

    Parameters
    ----------
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``threshold`` is not positive and finite.
    """

    def __init__(
        self,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_threshold: bool = False,
    ):
        super().__init__()
        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(self, current: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one step without leak: integrate, fire, subtract-reset.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next)``; the spike carries the surrogate gradient.
        """
        v_next = v + current
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * self.threshold
        return spike, v_next


class SynapticCell(nn.Module):
    """Dual-exponential synaptic LIF. Two state variables: synapse current + membrane.

    One step computes::

        i_syn[t] = alpha * i_syn[t-1] + I[t]
        v[t] = beta * v[t-1] + i_syn[t]

    A spike subtracts the threshold from the membrane.

    Parameters
    ----------
    alpha : float
        Decay of the synaptic current in one step.
    beta : float
        Membrane decay of one step.
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not
        positive and finite.
    """

    def __init__(
        self,
        alpha: float = 0.9,
        beta: float = 0.8,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta

        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(
        self,
        current: torch.Tensor,
        i_syn: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the synaptic current and the membrane by one step.

        Returns
        -------
        tuple of Tensor
            ``(spike, i_syn_next, v_next)``.
        """
        i_syn_next = self.alpha * i_syn + current
        v_next = self.beta * v + i_syn_next
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * self.threshold
        return spike, i_syn_next, v_next


class ALIFCell(nn.Module):
    """Adaptive LIF. Bellec et al. 2020, equations 6 and 8 to 10.

    Threshold adapts based on recent spiking: theta[t] = theta_0 + beta_adapt * a[t]
    where a[t] = rho * a[t-1] + spike[t-1]. A spike subtracts the constant theta_0 from
    the membrane, not the adapted threshold. The refractory period of the paper is left
    to the caller.

    Parameters
    ----------
    beta : float
        Membrane decay of one step.
    threshold : float
        Threshold ``theta_0`` without adaptation, also the reset step.
    rho : float
        Decay of the adaptation in one step.
    beta_adapt : float
        Rise of the threshold for each unit of adaptation.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        rho: float = 0.99,
        beta_adapt: float = 1.8,
        surrogate_fn: SurrogateFn = atan_surrogate,
    ):
        super().__init__()
        self.beta = beta
        self.threshold_0 = threshold
        self.rho = rho
        self.beta_adapt = beta_adapt
        self.surrogate_fn = surrogate_fn

    def forward(
        self,
        current: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the membrane and the adaptation trace against the adapted threshold.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next, a_next)``.
        """
        v_next = self.beta * v + current
        theta = self.threshold_0 + self.beta_adapt * a
        spike = self.surrogate_fn(v_next - theta)
        v_next = v_next - spike.detach() * self.threshold_0
        a_next = self.rho * a + spike.detach()
        return spike, v_next, a_next


class ExpIFCell(nn.Module):
    """Exponential Integrate-and-Fire. Fourcaud-Trocmé et al. 2003.

    One step computes::

        v[t] = beta * v[t-1] + (1 - beta) * delta_T * exp((v[t-1] - v_rh) / delta_T) + I[t]
        spike[t] = H(v[t] - threshold)
        v[t] = 0 where the cell spiked

    Exponential term creates sharp upstroke near threshold. A constant input makes the
    cell fire when it exceeds ``(1 - beta) * (v_rh - delta_T)``. The exponent is limited
    to 5.

    Parameters
    ----------
    beta : float
        Membrane decay of one step.
    threshold : float
        Voltage at which the upstroke counts as a spike; above ``v_rh``.
    delta_t : float
        Slope factor ``delta_T``: the voltage range of the upstroke.
    v_rh : float
        Highest voltage that a constant input can hold without a spike.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If ``delta_t`` is not positive and finite, a learnt ``beta`` lies outside [0, 1]
        or a learnt ``threshold`` is not positive and finite.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        delta_t: float = 0.5,
        v_rh: float = 0.8,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta
        self.delta_t = _positive_slope(delta_t)
        self.v_rh = v_rh
        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(self, current: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one step with the clamped exponential upstroke term.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next)``; the spike carries the surrogate gradient.
        """
        beta = self.beta
        upstroke = _exponential_upstroke(v, beta, self.delta_t, self.v_rh)
        v_next = beta * v + upstroke + current
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next * (1.0 - spike.detach())
        return spike, v_next


class AdExCell(nn.Module):
    """Adaptive Exponential IF. Brette & Gerstner 2005.

    One step computes::

        v[t] = v_rest + beta * (v[t-1] - v_rest)
               + (1 - beta) * delta_T * exp((v[t-1] - v_rh) / delta_T) - w[t-1] + I[t]
        spike[t] = H(v[t] - threshold)
        v[t] = v_reset where the cell spiked
        w[t] = rho * w[t-1] + a * (v[t-1] - v_rest) + b * spike[t]

    Input and adaptation are voltages per step. The exponent is limited to 5.

    Parameters
    ----------
    beta : float
        Membrane decay of one step.
    threshold : float
        Voltage at which the upstroke counts as a spike; above ``v_rh``.
    delta_t : float
        Slope factor ``delta_T``: the voltage range of the upstroke.
    v_rh : float
        Highest voltage that a constant input can hold without a spike and adaptation.
    a : float
        Adaptation gained in one step for each unit of voltage above rest.
    b : float
        Adaptation gained with each spike.
    rho : float
        Decay of the adaptation in one step.
    v_rest : float
        Resting voltage of the leak.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.
    v_reset : float, optional
        Voltage after a spike, below ``threshold``; ``v_rest`` if not given. Values above
        ``v_rh`` make the cell fire in bursts.

    Raises
    ------
    ValueError
        If ``delta_t`` is not positive and finite, ``v_reset`` is not below ``threshold``,
        a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not positive
        and finite.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        delta_t: float = 0.5,
        v_rh: float = 0.8,
        a: float = 0.01,
        b: float = 0.1,
        rho: float = 0.99,
        v_rest: float = 0.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
        v_reset: float | None = None,
    ):
        super().__init__()
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta
        self.delta_t = _positive_slope(delta_t)
        self.v_rh = v_rh
        self.a = a
        self.b = b
        self.rho = rho
        self.v_rest = v_rest
        if v_reset is not None and not v_reset < threshold:
            raise ValueError(f"v_reset must be below the threshold {threshold}, got {v_reset}")
        self.v_reset = v_rest if v_reset is None else v_reset
        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(
        self,
        current: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one step of membrane and adaptation current.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next, w_next)``; the spike carries the surrogate gradient.
        """
        beta = self.beta
        upstroke = _exponential_upstroke(v, beta, self.delta_t, self.v_rh)
        v_next = self.v_rest + beta * (v - self.v_rest) + upstroke - w + current
        spike = self.surrogate_fn(v_next - self.threshold)
        fired = spike.detach()
        v_next = v_next * (1.0 - fired) + self.v_reset * fired
        w_next = self.rho * w + self.a * (v - self.v_rest) + self.b * fired
        return spike, v_next, w_next


class LapicqueCell(nn.Module):
    """SC hard-reset RC training cell with a historical public name.

    This differentiable recurrent cell preserves the project's later LIF
    compatibility convention; it is not the complete Lapicque 1907
    polarization-threshold experiment.

    tau * dv/dt = -(v - v_rest) + R * I
    Discretised: v[t] = v_rest + (1 - dt/tau) * (v[t-1] - v_rest) + (R * dt / tau) * I[t]
    A spike subtracts ``threshold - v_rest``.

    Parameters
    ----------
    tau : float
        Membrane time constant.
    r : float
        Membrane resistance.
    dt : float
        Length of a step, in the unit of ``tau``.
    threshold : float
        Spike threshold.
    v_rest : float
        Resting voltage.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``threshold`` is not positive and finite.
    """

    def __init__(
        self,
        tau: float = 20.0,
        r: float = 1.0,
        dt: float = 1.0,
        threshold: float = 1.0,
        v_rest: float = 0.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.decay = 1.0 - dt / tau
        self.gain = r * dt / tau
        self.v_rest = v_rest
        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(self, current: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one RC step towards ``v_rest``, fire, and reset by ``threshold - v_rest``.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next)``; the spike carries the surrogate gradient.
        """
        v_next = self.decay * (v - self.v_rest) + self.v_rest + self.gain * current
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * (self.threshold - self.v_rest)
        return spike, v_next


class AlphaCell(nn.Module):
    """Alpha synapse neuron. Rall 1967.

    Two-state alpha function: i_exc and i_inh with separate time constants::

        i_exc[t] = alpha_exc * i_exc[t-1] + I_exc[t]
        i_inh[t] = alpha_inh * i_inh[t-1] + I_inh[t]
        v[t] = beta * v[t-1] + i_exc[t] - i_inh[t]

    A spike subtracts the threshold from the membrane.

    Parameters
    ----------
    alpha_exc : float
        Decay of the excitatory current in one step.
    alpha_inh : float
        Decay of the inhibitory current in one step.
    beta : float
        Membrane decay of one step.
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not
        positive and finite.
    """

    def __init__(
        self,
        alpha_exc: float = 0.9,
        alpha_inh: float = 0.85,
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.alpha_exc = alpha_exc
        self.alpha_inh = alpha_inh
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta

        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(
        self,
        exc_current: torch.Tensor,
        inh_current: torch.Tensor,
        i_exc: torch.Tensor,
        i_inh: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the excitatory and inhibitory currents and the membrane by one step.

        Returns
        -------
        tuple of Tensor
            ``(spike, i_exc_next, i_inh_next, v_next)``.
        """
        i_exc_next = self.alpha_exc * i_exc + exc_current
        i_inh_next = self.alpha_inh * i_inh + inh_current
        v_next = self.beta * v + i_exc_next - i_inh_next
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * self.threshold
        return spike, i_exc_next, i_inh_next, v_next


class SecondOrderLIFCell(nn.Module):
    """Second-order LIF with inertial term. Dayan & Abbott 2001.

    Adds a second state variable (acceleration) for smoother dynamics::

        a[t] = alpha * a[t-1] + I[t]
        v[t] = beta * v[t-1] + a[t]

    A spike subtracts the threshold from the membrane.

    Parameters
    ----------
    alpha : float
        Decay of the acceleration in one step.
    beta : float
        Membrane decay of one step.
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not
        positive and finite.
    """

    def __init__(
        self,
        alpha: float = 0.95,
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        if learn_beta:
            self._beta_logit = _learnt_decay(beta)
        else:
            self.register_buffer("_beta_val", torch.tensor(beta))
        self._learn_beta = learn_beta

        if learn_threshold:
            self._threshold_log = _learnt_threshold(threshold)
        else:
            self.register_buffer("_threshold_val", torch.tensor(threshold))
        self._learn_threshold = learn_threshold
        self.surrogate_fn = surrogate_fn

    @property
    def beta(self) -> torch.Tensor:
        """Return the membrane decay factor: the sigmoid of the learnt logit, or the fixed value."""
        return cast(
            torch.Tensor, self._beta_logit.sigmoid() if self._learn_beta else self._beta_val
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Return the firing threshold: the exponential of the learnt log, or the fixed value."""
        return cast(
            torch.Tensor,
            self._threshold_log.exp() if self._learn_threshold else self._threshold_val,
        )

    def forward(
        self,
        current: torch.Tensor,
        a: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the inertial current and the membrane by one step.

        Returns
        -------
        tuple of Tensor
            ``(spike, a_next, v_next)``.
        """
        a_next = self.alpha * a + current
        v_next = self.beta * v + a_next
        spike = self.surrogate_fn(v_next - self.threshold)
        v_next = v_next - spike.detach() * self.threshold
        return spike, a_next, v_next


class RecurrentLIFCell(nn.Module):
    """LIF with trainable recurrent weights.

    The spikes of the previous step pass through ``recurrent``, an orthogonal matrix of
    gain 0.5 at first, and add to the input of the inner cell ``lif``.

    Parameters
    ----------
    n_neurons : int
        Number of neurons.
    beta : float
        Membrane decay of one step.
    threshold : float
        Spike threshold.
    surrogate_fn : callable
        Heaviside step with a surrogate gradient, applied to ``v - threshold``.
    learn_beta : bool
        Train the decay. It is stored as log-odds and stays inside (0, 1).
    learn_threshold : bool
        Train the threshold. It is stored as a logarithm and stays positive.

    Raises
    ------
    ValueError
        If a learnt ``beta`` lies outside [0, 1] or a learnt ``threshold`` is not
        positive and finite.
    """

    def __init__(
        self,
        n_neurons: int,
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.lif = LIFCell(beta, threshold, surrogate_fn, learn_beta, learn_threshold)
        self.recurrent = nn.Linear(n_neurons, n_neurons, bias=False)
        nn.init.orthogonal_(self.recurrent.weight, gain=0.5)

    def forward(
        self,
        current: torch.Tensor,
        v: torch.Tensor,
        spike_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add the recurrent projection of the previous spikes and step the LIF cell.

        Returns
        -------
        tuple of Tensor
            ``(spike, v_next)`` of the inner :class:`LIFCell`.
        """
        spike, v_next = self.lif(current + self.recurrent(spike_prev), v)
        return spike, v_next


def _hidden_layer_widths(n_hidden: int | Sequence[int], n_layers: int) -> Tuple[int, ...]:
    """Return one width per hidden layer, honouring a sequence exactly.

    Parameters
    ----------
    n_hidden : int or sequence of int
        A single width to repeat, or the widths themselves.
    n_layers : int
        Layer count, used only when ``n_hidden`` is a single width.

    Returns
    -------
    tuple of int
        The hidden layer widths in order.

    Raises
    ------
    ValueError
        A width is not a positive integer, ``n_layers`` is negative, or a
        sequence contradicts an explicit ``n_layers``.
    """
    if isinstance(n_hidden, bool):
        raise ValueError(f"n_hidden must be a width or a sequence of widths, got {n_hidden!r}.")
    if n_layers < 0:
        raise ValueError(f"n_layers must not be negative, got {n_layers}.")
    if isinstance(n_hidden, int):
        widths = (n_hidden,) * n_layers
    else:
        widths = tuple(n_hidden)
        if n_layers != len(widths) and n_layers != 2:
            raise ValueError(
                f"n_hidden names {len(widths)} hidden layers but n_layers is {n_layers}; "
                "pass the widths alone."
            )
    # No hidden layer is a legitimate request: it builds the direct
    # input-to-output spiking layer, which is what n_layers=0 always meant.
    for index, width in enumerate(widths):
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(
                f"hidden layer {index} width must be a positive integer, got {width!r}."
            )
    return widths


class SpikingNet(nn.Module):
    """Multi-layer feedforward SNN for classification.

    Architecture: [Linear -> LIF] x (hidden layers + 1)
    Readout: spike count and membrane accumulation over T timesteps.

    Parameters
    ----------
    n_input : int
        Input feature count.
    n_hidden : int or sequence of int
        One width for every hidden layer, or a single width repeated
        ``n_layers`` times. A sequence is honoured exactly: ``[128, 64]``
        builds a 128-unit layer and then a 64-unit layer, never 128 twice.
    n_output : int
        Output class count.
    n_layers : int
        Hidden layer count when ``n_hidden`` is a single width. Ignored when
        ``n_hidden`` is a sequence, which already states how many layers there
        are; passing a contradicting value is refused rather than silently
        resolved one way. The default 2 beside a sequence counts as not given.
    beta : float
        Membrane decay for every cell.
    surrogate_fn : callable
        Surrogate gradient used by every cell.
    learn_beta, learn_threshold : bool
        Whether the cell parameters are learned.

    Raises
    ------
    ValueError
        ``n_hidden`` names a non-positive width, ``n_layers`` is negative, or
        ``n_hidden`` is a sequence whose length contradicts an explicit
        ``n_layers``. An empty sequence is
        accepted: it builds the direct input-to-output layer.
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int | Sequence[int],
        n_output: int,
        n_layers: int = 2,
        beta: float = 0.9,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.n_output = n_output
        hidden_widths = _hidden_layer_widths(n_hidden, n_layers)
        self.hidden_widths: Tuple[int, ...] = hidden_widths
        sizes = [n_input, *hidden_widths, n_output]
        self.linears = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)
        )
        self.lifs = nn.ModuleList(
            LIFCell(
                beta=beta,
                surrogate_fn=surrogate_fn,
                learn_beta=learn_beta,
                learn_threshold=learn_threshold,
            )
            for _ in range(len(sizes) - 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (T, batch, n_input). Returns (spike_counts, membrane_acc)."""
        T, batch, _ = x.shape
        device = x.device
        n_cells = len(self.lifs)
        v = [
            torch.zeros(batch, cast(torch.nn.Linear, lin).out_features, device=device)
            for lin in self.linears
        ]

        spike_sum = torch.zeros(batch, self.n_output, device=device)
        mem_sum = torch.zeros(batch, self.n_output, device=device)

        for t in range(T):
            h = x[t]
            for i in range(n_cells):
                h = cast(torch.nn.Linear, self.linears[i])(h)
                spike, v[i] = cast(LIFCell, self.lifs[i])(h, v[i])
                h = spike
            spike_sum = spike_sum + spike
            mem_sum = mem_sum + v[-1]

        return spike_sum, mem_sum

    def to_sc_weights(
        self,
        include_bias: bool = True,
        noise_model: SCWeightNoiseSpec = None,
        encoding: str = "unipolar",
    ) -> List[dict[str, Any]]:
        """Export weight matrices for SC bitstream deployment.

        Parameters
        ----------
        include_bias : bool
            If True (default), include bias vectors in the output dicts.
        noise_model : SCWeightNoiseModel | str | Mapping | None
            Optional deterministic export-time SC noise model. ``"binomial"``
            samples Bernoulli bitstreams and stores realised probabilities;
            ``"gaussian"`` adds clamped probability noise with ``sigma``.
        encoding : {"unipolar", "bipolar"}
            ``"unipolar"`` preserves the legacy [0, 1] export. ``"bipolar"``
            preserves sign by normalising weights to [-1, 1] for XNOR SC.

        Returns
        -------
        List of dicts with keys "weight" and optionally "bias" (Tensor).
        """
        layers: list[dict[str, Any]] = []
        model = _coerce_sc_weight_noise_model(noise_model)
        for layer_index, lin in enumerate(self.linears):
            lin_typed = cast(torch.nn.Linear, lin)
            scale = _sc_weight_scale(lin_typed.weight.detach(), encoding=encoding)
            w = _normalise_sc_weight_tensor(lin_typed.weight.detach(), encoding=encoding)
            w = _apply_sc_weight_noise(w, model, layer_index, encoding=encoding)
            entry: dict[str, Any] = {"weight": w, "encoding": encoding}
            if encoding == "bipolar":
                entry["weight_scale"] = scale.detach()
            if model is not None:
                entry["noise_model"] = model.metadata()
            if include_bias and lin_typed.bias is not None:
                entry["bias"] = _normalise_sc_bias_tensor(lin_typed.bias, scale, encoding)
            layers.append(entry)
        return layers


class ConvSpikingNet(nn.Module):
    """Convolutional SNN for image classification.

    Conv2d(1,32,5)→LIF→AvgPool→Conv2d(32,64,5)→LIF→AvgPool→Flatten→Linear→LIF→Linear→LIF
    """

    def __init__(
        self,
        n_output: int = 10,
        beta: float = 0.9,
        surrogate_fn: SurrogateFn = atan_surrogate,
        learn_beta: bool = False,
        learn_threshold: bool = False,
    ):
        super().__init__()
        self.n_output = n_output
        lif_kw: dict[str, Any] = dict(
            beta=beta,
            surrogate_fn=surrogate_fn,
            learn_beta=learn_beta,
            learn_threshold=learn_threshold,
        )
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.lif1 = LIFCell(**lif_kw)
        self.pool1 = nn.AvgPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.lif2 = LIFCell(**lif_kw)
        self.pool2 = nn.AvgPool2d(2)
        # MNIST: 28→conv5→24→pool2→12→conv5→8→pool2→4, so 64*4*4=1024
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.lif3 = LIFCell(**lif_kw)
        self.fc2 = nn.Linear(128, n_output)
        self.lif4 = LIFCell(**lif_kw)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (T, batch, 1, 28, 28). Returns (spike_counts, membrane_acc)."""
        T, batch = x.shape[:2]
        device = x.device

        v1 = torch.zeros(batch, 32, 24, 24, device=device)
        v2 = torch.zeros(batch, 64, 8, 8, device=device)
        v3 = torch.zeros(batch, 128, device=device)
        v4 = torch.zeros(batch, self.n_output, device=device)

        spike_sum = torch.zeros(batch, self.n_output, device=device)
        mem_sum = torch.zeros(batch, self.n_output, device=device)

        for t in range(T):
            h = self.conv1(x[t])
            spk, v1 = self.lif1(h, v1)
            h = self.pool1(spk)

            h = self.conv2(h)
            spk, v2 = self.lif2(h, v2)
            h = self.pool2(spk)

            h = h.flatten(1)
            h = self.fc1(h)
            spk, v3 = self.lif3(h, v3)

            h = self.fc2(spk)
            spk, v4 = self.lif4(h, v4)

            spike_sum = spike_sum + spk
            mem_sum = mem_sum + v4

        return spike_sum, mem_sum

    def to_sc_weights(
        self,
        include_bias: bool = True,
        noise_model: SCWeightNoiseSpec = None,
        encoding: str = "unipolar",
    ) -> List[dict[str, Any]]:
        """Export weight matrices for SC bitstream deployment.

        Returns list of dicts with "weight" and optionally "bias" keys,
        matching SpikingNet.to_sc_weights() format.
        """
        layers: list[dict[str, Any]] = []
        model = _coerce_sc_weight_noise_model(noise_model)
        for layer_index, mod in enumerate([self.conv1, self.conv2, self.fc1, self.fc2]):
            w = (
                mod.weight.detach().flatten(1)
                if isinstance(mod, nn.Conv2d)
                else cast(torch.Tensor, mod.weight).detach()
            )
            scale = _sc_weight_scale(w, encoding=encoding)
            w = _normalise_sc_weight_tensor(w, encoding=encoding)
            w = _apply_sc_weight_noise(w, model, layer_index, encoding=encoding)
            entry: dict[str, Any] = {"weight": w, "encoding": encoding}
            if encoding == "bipolar":
                entry["weight_scale"] = scale.detach()
            if model is not None:
                entry["noise_model"] = model.metadata()
            if include_bias and mod.bias is not None:
                entry["bias"] = _normalise_sc_bias_tensor(
                    cast(torch.Tensor, mod.bias), scale, encoding
                )
            layers.append(entry)
        return layers
