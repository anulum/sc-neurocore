# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN knowledge distillation

"""Knowledge distillation for SNNs with temporal spike alignment.

Reference: CVPR 2025 — temporal separation + entropy regularization
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


_TINY = np.finfo(np.float64).tiny


def _log_softmax(logits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Logarithm of the class probabilities of every step."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    result: np.ndarray[Any, Any] = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return result


def _divergence(
    teacher: np.ndarray[Any, Any], student: np.ndarray[Any, Any], temperature: float
) -> float:
    """Mean over the steps of KL(teacher || student) from log-probabilities, scaled back."""
    steps = np.sum(np.exp(teacher) * (teacher - student), axis=-1)
    return float(np.mean(steps) * temperature**2)


def _align(teacher: np.ndarray[Any, Any], steps: int) -> np.ndarray[Any, Any]:
    """Give every student step the teacher's mean logits of the same part of the run."""
    if len(teacher) < steps:
        return teacher[np.arange(steps) * len(teacher) // steps]
    return np.stack([part.mean(axis=0) for part in np.array_split(teacher, steps)])


class TemporalDistillationLoss:
    """Temporal-aware distillation loss for SNN→SNN or ANN→SNN transfer.

    Every step of the student is compared with the same part of the teacher's run, or with
    the one answer of a teacher without steps, and the divergences are averaged. An entropy
    term keeps the student from becoming too sure of knowledge that may be wrong.

    Parameters
    ----------
    temperature : float, default=3.0
        Softmax temperature for logit matching.
    alpha : float, default=0.5
        Weight of distillation loss vs task loss (0=task only, 1=distill only).
    entropy_weight : float, default=0.1
        Entropy regularization strength.
    """

    def __init__(self, temperature: float = 3.0, alpha: float = 0.5, entropy_weight: float = 0.1):
        self.temperature = temperature
        self.alpha = alpha
        self.entropy_weight = entropy_weight

    def compute(
        self,
        student_logits: np.ndarray[Any, Any],
        teacher_logits: np.ndarray[Any, Any],
        targets: np.ndarray[Any, Any] | None = None,
    ) -> dict[str, float]:
        """Compute distillation loss.

        Parameters
        ----------
        student_logits : np.ndarray[Any, Any]
            Shape (T, N_classes) or (N_classes,).
            Student output per timestep, or its one answer.
        teacher_logits : np.ndarray[Any, Any]
            Shape (T, N_classes) or (N_classes,).
            The number of steps may differ from the student's. A student with one answer is
            compared with the mean of the teacher.
        targets : np.ndarray[Any, Any] | None, default=None
            Shape (N_classes,).
            Ground truth for the task loss, which judges the mean of the student's logits.

        Returns
        -------
        dict[str, float]
            The keys ``total_loss``, ``distill_loss``, ``task_loss`` and ``entropy_loss``.
        """
        if teacher_logits.ndim > 1:
            steps = len(student_logits) if student_logits.ndim > 1 else 1
            teacher_logits = _align(teacher_logits, steps)
        student = _log_softmax(student_logits / self.temperature)
        teacher = _log_softmax(teacher_logits / self.temperature)
        distill_loss = _divergence(teacher, student, self.temperature)

        # Entropy regularization
        entropy = -float(np.mean(np.sum(np.exp(student) * student, axis=-1)))
        entropy_loss = -self.entropy_weight * entropy

        # Task loss (cross-entropy with targets)
        task_loss = 0.0
        if targets is not None:
            s_logits = student_logits if student_logits.ndim == 1 else student_logits.mean(axis=0)
            task_loss = -float(np.sum(targets * _log_softmax(s_logits)))

        total = self.alpha * distill_loss + (1 - self.alpha) * task_loss + entropy_loss

        return {
            "total_loss": total,
            "distill_loss": distill_loss,
            "task_loss": task_loss,
            "entropy_loss": entropy_loss,
        }


@dataclass
class SelfDistiller:
    """Self-distillation: use extended-T model as implicit teacher.

    Run the same model at T_teacher timesteps (more accurate) to
    generate soft targets for training at T_student timesteps (faster):
    :meth:`generate_targets` makes the first run and :meth:`student_loss` the second.

    Attributes
    ----------
    T_teacher : int, default=32
        Timesteps for teacher forward pass.
    T_student : int, default=8
        Timesteps for student forward pass.
    temperature : float, default=3.0
        Softmax temperature of both runs.
    """

    T_teacher: int = 32
    T_student: int = 8
    temperature: float = 3.0

    def generate_targets(
        self,
        run_fn: Callable[[np.ndarray[Any, Any], int], np.ndarray[Any, Any]],
        inputs: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Run model at T_teacher steps to generate soft targets.

        Parameters
        ----------
        run_fn : Callable[[np.ndarray[Any, Any], int], np.ndarray[Any, Any]]
            Called with the inputs and the number of steps; returns the logits.
        inputs : np.ndarray[Any, Any]
            Inputs of the model.

        Returns
        -------
        np.ndarray[Any, Any]
            Class probabilities of the teacher, for each step when the model returns steps.
        """
        teacher_logits = run_fn(inputs, self.T_teacher)
        soft_targets: np.ndarray[Any, Any] = np.exp(_log_softmax(teacher_logits / self.temperature))
        return soft_targets

    def student_loss(
        self,
        run_fn: Callable[[np.ndarray[Any, Any], int], np.ndarray[Any, Any]],
        inputs: np.ndarray[Any, Any],
        soft_targets: np.ndarray[Any, Any],
    ) -> float:
        """Run the model at T_student steps and compare it with soft targets.

        Parameters
        ----------
        run_fn : Callable[[np.ndarray[Any, Any], int], np.ndarray[Any, Any]]
            Called with the inputs and the number of steps; returns the logits.
        inputs : np.ndarray[Any, Any]
            Inputs of the model.
        soft_targets : np.ndarray[Any, Any]
            What :meth:`generate_targets` returned for these inputs.

        Returns
        -------
        float
            Divergence of the student from the targets times the squared temperature,
            averaged when the model returns the logits of each step.
        """
        student = _log_softmax(run_fn(inputs, self.T_student) / self.temperature)
        return _divergence(np.log(np.clip(soft_targets, _TINY, None)), student, self.temperature)
