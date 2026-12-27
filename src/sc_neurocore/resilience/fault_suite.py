# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware fault resilience testing suite

"""Damage the weights of a network and measure how much of its accuracy is left.

Every fault acts on copies of the weight matrices: weights that read zero or the largest number,
a flipped bit in the memory, noise, and bitstreams drawn towards a fair coin. A report gives the
accuracy lost over the share of damaged weights and the layer that loses most. Faults in the
membrane or in the logic of a neuron need a test of their own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class FaultType(Enum):
    """What happens to a damaged weight."""

    #: The weight reads 0.
    STUCK_AT_ZERO = "stuck_at_0"
    #: The weight reads the largest number that its memory can hold.
    STUCK_AT_ONE = "stuck_at_1"
    #: One bit of the stored number changes, each with the same chance, the sign included.
    WEIGHT_BIT_FLIP = "weight_bit_flip"
    #: The connection carries nothing. For the network that is a weight of 0.
    DEAD_SYNAPSE = "dead_synapse"
    #: Gaussian noise is added to the weight. The name is older than the suite's limit to weights.
    NOISY_MEMBRANE = "noisy_membrane"
    #: The weight, a probability, moves towards 0.5.
    BITSTREAM_BIAS = "bitstream_bias"


@dataclass
class FaultModel:
    """One experiment: which fault, how much of it and where.

    Attributes
    ----------
    fault_type : FaultType
        The fault.
    rate : float
        Chance of each weight to be damaged, from 0 to 1.
    layer_index : int | None, default=None
        The matrix to damage, or None for all.
    seed : int, default=42
        Start of the random numbers that choose the damaged weights.
    strength : float | None, default=None
        Size of the noise in standard deviations of the matrix, or the part of the way to 0.5 that
        a biased weight moves. None takes the rate. The other faults have no size.
    """

    fault_type: FaultType
    rate: float
    layer_index: int | None = None
    seed: int = 42
    strength: float | None = None

    def __post_init__(self) -> None:
        """Refuse a rate that is no chance and a strength that is no size."""
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must lie between 0 and 1, got {self.rate}")
        if self.strength is not None and not 0.0 <= self.strength < float("inf"):
            raise ValueError(f"strength must be finite and not negative, got {self.strength}")


@dataclass
class FaultResult:
    """Outcome of one experiment.

    Attributes
    ----------
    fault_type : FaultType
        The fault.
    fault_rate : float
        Chance of each weight to be damaged.
    layer_index : int | None
        The damaged matrix, or None for all.
    accuracy_before : float
        Accuracy without damage.
    accuracy_after : float
        Accuracy with the damage.
    degradation : float
        Accuracy lost, ``accuracy_before - accuracy_after``.
    seed : int, default=42
        Start of the random numbers of the experiment.
    """

    fault_type: FaultType
    fault_rate: float
    layer_index: int | None
    accuracy_before: float
    accuracy_after: float
    degradation: float
    seed: int = 42


@dataclass
class ResilienceReport:
    """The outcomes of several experiments.

    Attributes
    ----------
    results : list[FaultResult], default=field(default_factory=list)
        One for each experiment.
    """

    results: list[FaultResult] = field(default_factory=list)

    def degradation_curve(self, fault_type: FaultType) -> list[tuple[float, float]]:
        """Give the accuracy lost at each rate, the mean over its layers and seeds.

        Parameters
        ----------
        fault_type : FaultType
            The fault.

        Returns
        -------
        list[tuple[float, float]]
            Rate and accuracy lost, the smallest rate first.
        """
        lost: dict[float, list[float]] = {}
        for result in self.results:
            if result.fault_type == fault_type:
                lost.setdefault(result.fault_rate, []).append(result.degradation)
        return [(rate, float(np.mean(lost[rate]))) for rate in sorted(lost)]

    def most_vulnerable_layer(self) -> int | None:
        """Return the layer that loses most accuracy on average, or None without such results."""
        layer_deg: dict[int, list[float]] = {}
        for r in self.results:
            if r.layer_index is not None:
                layer_deg.setdefault(r.layer_index, []).append(r.degradation)
        if not layer_deg:
            return None
        return max(layer_deg, key=lambda k: np.mean(layer_deg[k]))

    def summary(self) -> str:
        """Return a text summary: mean and maximum degradation per fault type, and the weakest layer."""
        lines = [f"Fault Resilience Report: {len(self.results)} experiments"]
        by_type: dict[str, list[FaultResult]] = {}
        for r in self.results:
            by_type.setdefault(r.fault_type.value, []).append(r)
        for ft, results in by_type.items():
            mean_deg = np.mean([r.degradation for r in results])
            max_deg = max(r.degradation for r in results)
            lines.append(f"  {ft}: mean_deg={mean_deg:.3f}, max_deg={max_deg:.3f}")
        mvl = self.most_vulnerable_layer()
        if mvl is not None:
            lines.append(f"  Most vulnerable layer: {mvl}")
        return "\n".join(lines)


def _flip_one_bit(
    weights: np.ndarray[Any, Any], largest: float, bits: int, rng: np.random.RandomState
) -> np.ndarray[Any, Any]:
    """Store each weight in two's complement, flip one of its bits and read it back."""
    top = 2 ** (bits - 1) - 1
    step = largest / top
    codes = np.clip(np.rint(weights / step), -top - 1, top).astype(np.int64)
    flipped = (codes & (2**bits - 1)) ^ (1 << rng.randint(bits, size=codes.shape))
    read: np.ndarray[Any, Any] = np.where(flipped > top, flipped - 2**bits, flipped) * step
    return read


class FaultResilienceSuite:
    """Damage the weights of a network in many ways and test it each time.

    Parameters
    ----------
    eval_fn : Callable[[list[np.ndarray[Any, Any]]], float]
        Takes the list of weight matrices and returns the accuracy in [0, 1].
    weights : list[np.ndarray[Any, Any]]
        The weight matrices without damage.
    bits : int, default=8
        Width of a stored weight, a signed number in two's complement, from 2 to 32.
    largest : float | None, default=None
        Largest number that the memory can hold. None takes the largest absolute weight of each
        matrix, or 1 when all are zero. Set 1 for weights that are probabilities.

    Raises
    ------
    ValueError
        If ``bits`` or ``largest`` describes no memory.
    """

    def __init__(
        self,
        eval_fn: Callable[[list[np.ndarray[Any, Any]]], float],
        weights: list[np.ndarray[Any, Any]],
        *,
        bits: int = 8,
        largest: float | None = None,
    ) -> None:
        if not 2 <= bits <= 32:
            raise ValueError(f"bits must lie between 2 and 32, got {bits}")
        if largest is not None and not 0.0 < largest < float("inf"):
            raise ValueError(f"largest must be positive and finite, got {largest}")
        self.bits = bits
        self.largest = largest
        self.eval_fn = eval_fn
        self.weights = [w.copy() for w in weights]
        self._baseline_accuracy: float | None = None

    @property
    def baseline_accuracy(self) -> float:
        """Return the accuracy of the unfaulted weights, evaluated once and then cached."""
        if self._baseline_accuracy is None:
            self._baseline_accuracy = self.eval_fn(self.weights)
        return self._baseline_accuracy

    def inject_fault(self, fault: FaultModel) -> list[np.ndarray[Any, Any]]:
        """Damage copies of the weights.

        Parameters
        ----------
        fault : FaultModel
            The fault, its rate, layer and seed.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            All matrices, the undamaged ones included. Integer weights become floating point.
        """
        rng = np.random.RandomState(fault.seed)
        faulted = [w.copy() if w.dtype.kind == "f" else w.astype(np.float64) for w in self.weights]
        layers = range(len(faulted)) if fault.layer_index is None else [fault.layer_index]
        strength = fault.rate if fault.strength is None else fault.strength

        for i in layers:
            w = faulted[i]
            mask = rng.random(w.shape) < fault.rate
            largest = self.largest or float(np.abs(w).max(initial=0.0)) or 1.0

            if fault.fault_type in (FaultType.STUCK_AT_ZERO, FaultType.DEAD_SYNAPSE):
                w[mask] = 0.0
            elif fault.fault_type == FaultType.STUCK_AT_ONE:
                w[mask] = largest
            elif fault.fault_type == FaultType.WEIGHT_BIT_FLIP:
                w[mask] = _flip_one_bit(w[mask], largest, self.bits, rng)
            elif fault.fault_type == FaultType.NOISY_MEMBRANE:
                w += rng.randn(*w.shape) * strength * np.std(w) * mask
            else:
                w[mask] = w[mask] * (1 - min(strength, 1.0)) + 0.5 * min(strength, 1.0)
        return faulted

    def run_single(self, fault: FaultModel) -> FaultResult:
        """Damage the weights once and test the network.

        Parameters
        ----------
        fault : FaultModel
            The experiment.

        Returns
        -------
        FaultResult
            The accuracy before and after.
        """
        faulted = self.inject_fault(fault)
        acc_after = self.eval_fn(faulted)
        return FaultResult(
            fault_type=fault.fault_type,
            fault_rate=fault.rate,
            layer_index=fault.layer_index,
            accuracy_before=self.baseline_accuracy,
            accuracy_after=acc_after,
            degradation=self.baseline_accuracy - acc_after,
            seed=fault.seed,
        )

    def sweep(
        self,
        fault_type: FaultType,
        rates: list[float] | None = None,
        per_layer: bool = False,
        *,
        seeds: Sequence[int] = (42,),
    ) -> ResilienceReport:
        """Test one fault at several rates.

        Parameters
        ----------
        fault_type : FaultType
            The fault.
        rates : list[float] | None, default=None
            Chances of a weight to be damaged. None takes 1, 5, 10, 20 and 50 percent.
        per_layer : bool, default=False
            Damage one matrix at a time instead of all together.
        seeds : Sequence[int], default=(42,)
            Repeat every experiment with each of these. One draw of the damaged weights can be
            lucky.

        Returns
        -------
        ResilienceReport
            One result for each layer, rate and seed.
        """
        layers = range(len(self.weights)) if per_layer else [None]
        return ResilienceReport(
            [
                self.run_single(FaultModel(fault_type, rate, layer, seed))
                for layer in layers
                for rate in ([0.01, 0.05, 0.1, 0.2, 0.5] if rates is None else rates)
                for seed in seeds
            ]
        )

    def full_audit(self, *, seeds: Sequence[int] = (42,)) -> ResilienceReport:
        """Test every fault in every layer by itself, at 1, 5, 10 and 20 percent.

        Parameters
        ----------
        seeds : Sequence[int], default=(42,)
            Repeat every experiment with each of these.

        Returns
        -------
        ResilienceReport
            One result for each fault, layer, rate and seed.
        """
        report = ResilienceReport()
        for fault_type in FaultType:
            swept = self.sweep(fault_type, [0.01, 0.05, 0.1, 0.2], per_layer=True, seeds=seeds)
            report.results.extend(swept.results)
        return report
