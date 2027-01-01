# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTemporalDistillationLoss from former test_distillation.py

"""Focused suite: TestTemporalDistillationLoss from former test_distillation.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.distillation import (
    TemporalDistillationLoss,
)


class TestTemporalDistillationLoss:
    """The temporal distillation loss."""

    def test_compute(self) -> None:
        """The loss reports its total."""
        loss_fn = TemporalDistillationLoss(temperature=3.0, alpha=0.5)
        result = loss_fn.compute(np.random.randn(10), np.random.randn(10))
        assert "total_loss" in result

    def test_with_targets(self) -> None:
        """With targets the task loss is positive."""
        loss_fn = TemporalDistillationLoss()
        targets = np.zeros(5)
        targets[2] = 1.0
        result = loss_fn.compute(np.random.randn(5), np.random.randn(5), targets)
        assert result["task_loss"] > 0

    def test_temporal(self) -> None:
        """The temporal distillation loss is not negative."""
        loss_fn = TemporalDistillationLoss()
        result = loss_fn.compute(np.random.randn(8, 5), np.random.randn(8, 5))
        assert result["distill_loss"] >= 0

    def test_steps_are_compared_one_by_one(self) -> None:
        """A student that answers in the wrong order is not perfect, though its mean is."""
        loss_fn = TemporalDistillationLoss(temperature=2.0, entropy_weight=0.0)
        teacher = np.array([[4.0, 0.0], [0.0, 4.0]])
        same = loss_fn.compute(teacher, teacher)["distill_loss"]
        swapped = loss_fn.compute(teacher[::-1], teacher)["distill_loss"]
        sure, unsure = np.exp([0.0, -2.0]) / (1.0 + np.exp(-2.0))
        assert same == pytest.approx(0.0, abs=1e-12)
        assert swapped == pytest.approx(4.0 * (sure - unsure) * np.log(sure / unsure))

    def test_a_longer_run_of_the_teacher_is_matched_part_by_part(self) -> None:
        """Student step one is judged by the first half of the teacher's run."""
        loss_fn = TemporalDistillationLoss()
        teacher = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 6.0]])
        student = np.array([[2.0, 0.0], [0.0, 4.0]])
        assert loss_fn.compute(student, teacher)["distill_loss"] == pytest.approx(0.0, abs=1e-12)
        longer = np.repeat(student, 2, axis=0)
        assert loss_fn.compute(longer, student)["distill_loss"] == pytest.approx(0.0, abs=1e-12)

    def test_one_answer_is_compared_with_the_mean_or_with_every_step(self) -> None:
        """A teacher without steps guides every step; a student without steps learns the mean."""
        loss_fn = TemporalDistillationLoss()
        steps, answer = np.array([[1.0, 0.0], [3.0, 0.0]]), np.array([2.0, 0.0])
        assert loss_fn.compute(answer, steps)["distill_loss"] == pytest.approx(0.0, abs=1e-12)
        each = [loss_fn.compute(step, answer)["distill_loss"] for step in steps]
        assert loss_fn.compute(steps, answer)["distill_loss"] == pytest.approx(np.mean(each))

    def test_very_sure_logits_keep_their_loss(self) -> None:
        """A probability too small for a float still counts with its logarithm."""
        result = TemporalDistillationLoss(temperature=1.0).compute(
            np.array([0.0, 1000.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
        )
        assert result["task_loss"] == pytest.approx(1000.0)
        assert result["distill_loss"] == pytest.approx(500.0 - np.log(2.0))
