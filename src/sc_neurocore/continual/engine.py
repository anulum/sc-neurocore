# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Continual learning engine with EWC + on-chip plasticity

"""Learning several tasks one after another, and start values for plasticity on the chip.

`ContinualLearner` holds the weights of a trained network and the penalty of elastic weight consolidation
(Kirkpatrick et al. 2017, https://arxiv.org/abs/1612.00796), which keeps the weights that earlier tasks
need. The training itself is done by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PlasticityConfig:
    """Values for the plasticity of one layer on the chip.

    Attributes
    ----------
    layer_name : str
        Name of the layer.
    rule : str, default='stdp'
        Plasticity rule: 'stdp', 'r_stdp', 'homeostatic' or 'none'.
    tau_pre : float, default=20.0
        Time constant of the presynaptic trace (ms).
    tau_post : float, default=20.0
        Time constant of the postsynaptic trace (ms).
    lr_potentiation : float, default=0.01
        Learning rate of potentiation (A+).
    lr_depression : float, default=0.012
        Learning rate of depression (A-).
    w_min : float, default=0.0
        Smallest weight.
    w_max : float, default=1.0
        Largest weight.
    homeostatic_target : float, default=0.1
        Firing rate that homeostatic regulation aims at.
    """

    layer_name: str
    rule: str = "stdp"
    tau_pre: float = 20.0
    tau_post: float = 20.0
    lr_potentiation: float = 0.01
    lr_depression: float = 0.012
    w_min: float = 0.0
    w_max: float = 1.0
    homeostatic_target: float = 0.1


@dataclass
class ContinualReport:
    """Report from a continual learning session.

    Attributes
    ----------
    tasks_trained : int, default=0
        Number of registered tasks.
    ewc_lambda : float, default=0.0
        Weight of the penalty.
    fisher_computed : bool, default=False
        Whether at least one task is protected.
    plasticity_configs : list[PlasticityConfig], default=field(default_factory=list)
        One entry per layer.
    accuracy_per_task : list[float], default=field(default_factory=list)
        Accuracies in the order the tasks were registered.
    """

    tasks_trained: int = 0
    ewc_lambda: float = 0.0
    fisher_computed: bool = False
    plasticity_configs: list[PlasticityConfig] = field(default_factory=list)
    accuracy_per_task: list[float] = field(default_factory=list)

    def summary(self) -> str:
        """Render the report as text.

        Returns
        -------
        str
            Several lines, one per task among them.
        """
        lines = [
            f"Continual Learning Report: {self.tasks_trained} tasks",
            f"  EWC lambda: {self.ewc_lambda}",
            f"  Fisher diagonal: {'computed' if self.fisher_computed else 'not computed'}",
            f"  Plasticity configs: {len(self.plasticity_configs)} layers",
        ]
        for i, acc in enumerate(self.accuracy_per_task):
            lines.append(f"  Task {i}: accuracy = {acc:.4f}")
        return "\n".join(lines)


class ContinualLearner:
    """Weights of a network with the penalty that protects its earlier tasks.

    Parameters
    ----------
    weights : list[np.ndarray[Any, Any]]
        Trained weight matrix of each layer.
    layer_names : list[str] | None, default=None
        Name of each layer; None numbers them.
    ewc_lambda : float, default=1000.0
        Weight of the penalty; 0 protects nothing.
    plasticity_rule : str, default='stdp'
        Plasticity rule on the chip for all layers.
    """

    def __init__(
        self,
        weights: list[np.ndarray[Any, Any]],
        layer_names: list[str] | None = None,
        ewc_lambda: float = 1000.0,
        plasticity_rule: str = "stdp",
    ):
        self.weights = [w.copy() for w in weights]
        self.layer_names = layer_names or [f"layer_{i}" for i in range(len(weights))]
        self.ewc_lambda = ewc_lambda
        self.plasticity_rule = plasticity_rule

        self._fisher = [np.zeros(w.shape) for w in self.weights]
        self._star_weights = [w.copy() for w in self.weights]
        self._protected = False
        self._task_count = 0
        self._accuracy_history: list[float] = []

    def compute_fisher(self, gradients_per_sample: list[list[np.ndarray[Any, Any]]]) -> None:
        """Protect the present weights; call it at the end of each task.

        The importance of a weight is the diagonal of the Fisher information, the mean square of its
        gradients. The penalties of several tasks add up. Their sum is again one penalty: with the sum of
        the importances and the mean of the weights, each counted by its importance.

        Parameters
        ----------
        gradients_per_sample : list[list[np.ndarray[Any, Any]]]
            For each sample of the task the gradient of its log-likelihood, one array per layer.

        Raises
        ------
        ValueError
            If there is no sample, or the gradients of one do not fit the weights or are not finite.
        """
        if not gradients_per_sample:
            raise ValueError("at least one sample is needed")
        shapes = [w.shape for w in self.weights]
        fisher = [np.zeros(shape) for shape in shapes]
        for sample in gradients_per_sample:
            if [np.shape(g) for g in sample] != shapes:
                raise ValueError(f"each sample needs gradients of the shapes {shapes}")
            for total, gradient in zip(fisher, sample, strict=True):
                total += np.square(gradient) / len(gradients_per_sample)
        if not all(np.isfinite(f).all() for f in fisher):
            raise ValueError("gradients must be finite")
        for i, (new, w) in enumerate(zip(fisher, self.weights, strict=True)):
            total = self._fisher[i] + new
            # A weight that no task needs may stay where it is.
            share = np.divide(new, total, out=np.ones_like(total), where=total > 0)
            self._star_weights[i] = self._star_weights[i] + share * (w - self._star_weights[i])
            self._fisher[i] = total
        self._protected = True

    def ewc_penalty(self) -> float:
        """Compute the penalty of the present weights.

        Returns
        -------
        float
            ``ewc_lambda / 2 * sum(F * (w - w_star) ** 2)``; add it to the loss of the new task.
        """
        parts = zip(self._fisher, self.weights, self._star_weights, strict=True)
        return 0.5 * self.ewc_lambda * float(sum(np.sum(f * (w - s) ** 2) for f, w, s in parts))

    def ewc_gradient(self) -> list[np.ndarray[Any, Any]]:
        """Compute the gradient of the penalty with respect to the weights.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            One array per layer; add it to the gradient of the loss of the new task.
        """
        parts = zip(self._fisher, self.weights, self._star_weights, strict=True)
        return [self.ewc_lambda * f * (w - s) for f, w, s in parts]

    def register_task(self, accuracy: float) -> None:
        """Register completion of a task.

        Parameters
        ----------
        accuracy : float
            Its accuracy, for the report.
        """
        self._task_count += 1
        self._accuracy_history.append(accuracy)

    def update_weights(self, new_weights: list[np.ndarray[Any, Any]]) -> None:
        """Replace the weights, for example after a step of the training.

        Parameters
        ----------
        new_weights : list[np.ndarray[Any, Any]]
            Weight matrix of each layer.
        """
        self.weights = [w.copy() for w in new_weights]

    def extract_plasticity_configs(self) -> list[PlasticityConfig]:
        """Suggest start values for the plasticity of each layer on the chip.

        A rule of thumb, not a result of the training: the learning rate of potentiation is a tenth of
        the standard deviation of the weights, at most 0.05, that of depression 1.2 times as much, and
        the weights stay in their present range. Time constants and target rate are fixed values.

        Returns
        -------
        list[PlasticityConfig]
            One entry per layer.
        """
        configs = []
        for w, name in zip(self.weights, self.layer_names, strict=True):
            rate = min(float(np.std(w)) * 0.1, 0.05)
            configs.append(
                PlasticityConfig(
                    layer_name=name,
                    rule=self.plasticity_rule,
                    lr_potentiation=rate,
                    lr_depression=rate * 1.2,
                    w_min=float(w.min()),
                    w_max=float(w.max()),
                )
            )
        return configs

    def report(self) -> ContinualReport:
        """Sum up the tasks and the suggested plasticity.

        Returns
        -------
        ContinualReport
            The report; its `summary` is text for people.
        """
        configs = self.extract_plasticity_configs()
        return ContinualReport(
            tasks_trained=self._task_count,
            ewc_lambda=self.ewc_lambda,
            fisher_computed=self._protected,
            plasticity_configs=configs,
            accuracy_per_task=list(self._accuracy_history),
        )
