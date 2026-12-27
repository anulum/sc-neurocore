# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestContinualLearner from former test_continual.py

"""The learner that protects the weights of its earlier tasks."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.continual import ContinualLearner, ContinualReport

Array = npt.NDArray[np.float64]


def _learner(ewc_lambda: float = 4.0) -> ContinualLearner:
    """Return a learner of two layers with random weights."""
    rng = np.random.default_rng(2)
    weights = [rng.normal(size=(5, 3)), rng.normal(size=(2, 5))]
    return ContinualLearner(weights, layer_names=["hidden", "output"], ewc_lambda=ewc_lambda)


def _gradients(seed: int, samples: int = 7) -> list[list[Array]]:
    """Return random gradients for the layers of `_learner`."""
    rng = np.random.default_rng(seed)
    return [[rng.normal(size=(5, 3)), rng.normal(size=(2, 5))] for _ in range(samples)]


def _penalty(weights: list[Array], star: list[Array], gradients: list[list[Array]]) -> float:
    """Write equation 3 of Kirkpatrick et al. (2017) out, weight by weight, for lambda = 4."""
    total = 0.0
    for layer, (w, s) in enumerate(zip(weights, star, strict=True)):
        for place in np.ndindex(w.shape):
            fisher = sum(float(sample[layer][place]) ** 2 for sample in gradients) / len(gradients)
            total += 4.0 / 2 * fisher * float(w[place] - s[place]) ** 2
    return total


def test_the_penalty_is_the_one_of_the_paper() -> None:
    """It is 0 before the first task and at its weights, and follows equation 3 away from them."""
    learner = _learner()
    star = learner.weights
    learner.update_weights([w + 1.0 for w in star])
    assert learner.ewc_penalty() == 0.0
    learner.update_weights(star)
    learner.compute_fisher(_gradients(1))
    assert learner.ewc_penalty() == 0.0
    moved = [w + 0.3 * np.sin(np.arange(w.size)).reshape(w.shape) for w in star]
    learner.update_weights(moved)
    assert learner.ewc_penalty() == pytest.approx(_penalty(moved, star, _gradients(1)))


def test_the_gradient_is_the_slope_of_the_penalty() -> None:
    """Moving one weight a little changes the penalty as the gradient says."""
    learner = _learner()
    learner.compute_fisher(_gradients(1))
    moved = [w + 0.2 for w in learner.weights]
    learner.update_weights(moved)
    gradient = learner.ewc_gradient()
    for layer, w in enumerate(moved):
        slope = np.zeros_like(w)
        for place in np.ndindex(w.shape):
            values = []
            for step in (1e-4, -1e-4):
                near = [m.copy() for m in moved]
                near[layer][place] += step
                learner.update_weights(near)
                values.append(learner.ewc_penalty())
            slope[place] = (values[0] - values[1]) / 2e-4
        np.testing.assert_allclose(gradient[layer], slope, rtol=1e-6)


def test_a_second_task_joins_the_first() -> None:
    """The gradients of both penalties add up; before, the second task replaced the first."""
    learner = _learner()
    star_a = learner.weights
    learner.compute_fisher(_gradients(1))
    star_b = [w * 0.5 for w in star_a]
    learner.update_weights(star_b)
    learner.compute_fisher(_gradients(2))
    here = [w - 0.4 for w in star_a]
    learner.update_weights(here)
    alone = []
    for star, seed in ((star_a, 1), (star_b, 2)):
        one = ContinualLearner(star, ewc_lambda=4.0)
        one.compute_fisher(_gradients(seed))
        one.update_weights(here)
        alone.append(one.ewc_gradient())
    for joined, a, b in zip(learner.ewc_gradient(), *alone, strict=True):
        np.testing.assert_allclose(joined, a + b, atol=1e-12)


def test_a_weight_without_gradient_is_free() -> None:
    """A weight that no task uses gives no penalty wherever it goes."""
    learner = ContinualLearner([np.array([[1.0, 2.0]])])
    learner.compute_fisher([[np.array([[3.0, 0.0]])]])
    learner.update_weights([np.array([[1.0, -50.0]])])
    assert learner.ewc_penalty() == 0.0


@pytest.mark.parametrize(
    ("gradients", "message"),
    [
        ([], "at least one sample"),
        ([[np.ones((5, 3))]], "shapes"),
        ([[np.ones((5, 3)), np.ones((5, 2))]], "shapes"),
        ([[np.full((5, 3), np.inf), np.ones((2, 5))]], "finite"),
    ],
)
def test_gradients_that_do_not_fit_are_refused(gradients: list[list[Array]], message: str) -> None:
    """Missing layers counted as unimportant before, without a word."""
    learner = _learner()
    with pytest.raises(ValueError, match=message):
        learner.compute_fisher(gradients)
    assert not learner.report().fisher_computed


def test_the_learner_keeps_copies() -> None:
    """Later changes of the given arrays do not reach the learner."""
    first, second = np.ones((2, 2)), np.zeros((2, 2))
    learner = ContinualLearner([first])
    first[:] = 9.0
    np.testing.assert_array_equal(learner.weights[0], np.ones((2, 2)))
    learner.update_weights([second])
    second[:] = 9.0
    np.testing.assert_array_equal(learner.weights[0], np.zeros((2, 2)))


def test_the_suggested_plasticity_follows_the_weights() -> None:
    """The rates come from the spread of each layer up to a limit, the bounds from its range."""
    narrow, wide = np.array([[-0.1, 0.1]]), np.array([[-3.0, 5.0]])
    learner = ContinualLearner([narrow, wide], plasticity_rule="r_stdp")
    first, second = learner.extract_plasticity_configs()
    assert (first.layer_name, second.layer_name) == ("layer_0", "layer_1")
    assert first.rule == second.rule == "r_stdp"
    assert first.lr_potentiation == pytest.approx(0.01)
    assert first.lr_depression == pytest.approx(0.012)
    assert (first.w_min, first.w_max) == (-0.1, 0.1)
    assert second.lr_potentiation == 0.05
    assert (second.w_min, second.w_max) == (-3.0, 5.0)


def test_the_report_names_the_tasks() -> None:
    """It counts the registered tasks and says whether one is protected."""
    learner = _learner()
    learner.register_task(0.95)
    assert "Fisher diagonal: not computed" in learner.report().summary()
    learner.compute_fisher(_gradients(1))
    learner.register_task(0.92)
    report = learner.report()
    assert isinstance(report, ContinualReport)
    assert report.tasks_trained == 2 and report.accuracy_per_task == [0.95, 0.92]
    assert [c.layer_name for c in report.plasticity_configs] == ["hidden", "output"]
    text = report.summary()
    assert "2 tasks" in text and "Fisher diagonal: computed" in text
    assert "Task 1: accuracy = 0.9200" in text
