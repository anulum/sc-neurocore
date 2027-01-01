# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSelfDistiller from former test_distillation.py

"""Focused suite: TestSelfDistiller from former test_distillation.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sc_neurocore.distillation import (
    SelfDistiller,
)


class TestSelfDistiller:
    """Self-distillation targets."""

    def test_generate_targets(self) -> None:
        """Targets form a probability distribution."""
        sd = SelfDistiller(T_teacher=16, T_student=4)
        targets = sd.generate_targets(lambda x, T: np.random.randn(10), np.zeros(8))
        assert targets.shape == (10,)
        assert abs(targets.sum() - 1.0) < 1e-6

    def test_the_student_runs_for_its_own_number_of_steps(self) -> None:
        """Both runs use the same model, each with its number of steps."""
        asked = []

        def run(inputs: np.ndarray[Any, Any], steps: int) -> np.ndarray[Any, Any]:
            asked.append(steps)
            return inputs * steps

        distiller = SelfDistiller(T_teacher=16, T_student=4, temperature=2.0)
        inputs = np.array([0.25, 0.0])
        targets = distiller.generate_targets(run, inputs)
        loss = distiller.student_loss(run, inputs, targets)
        assert asked == [16, 4]
        teacher, student = (1.0 / (1.0 + np.exp(-x)) for x in (2.0, 0.5))
        expected = teacher * np.log(teacher / student) + (1 - teacher) * np.log(
            (1 - teacher) / (1 - student)
        )
        assert loss == pytest.approx(4.0 * expected)
        assert distiller.student_loss(lambda x, _: run(x, 16), inputs, targets) == pytest.approx(0)

    def test_every_step_of_a_model_has_its_own_distribution(self) -> None:
        """Logits of several steps are not mixed into one distribution."""
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 50.0, 0.0]])
        targets = SelfDistiller().generate_targets(lambda x, steps: logits, np.zeros(1))
        np.testing.assert_allclose(targets.sum(axis=1), [1.0, 1.0])
