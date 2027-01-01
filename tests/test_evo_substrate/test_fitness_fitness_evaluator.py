# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFitnessEvaluator from former test_fitness.py

"""Focused suite: TestFitnessEvaluator from former test_fitness.py."""

from __future__ import annotations

import pytest

from sc_neurocore.evo_substrate.fitness import (
    FitnessEvaluator,
    FitnessResult,
    FitnessType,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)


class TestFitnessEvaluator:
    """Evaluating organism fitness."""

    def test_evaluate(self) -> None:
        """Evaluation keeps the accuracy and gives a positive composite."""
        ev = FitnessEvaluator()
        g = Genome()
        g.compute_id()
        result = ev.evaluate(g, {"accuracy": 0.9})
        assert result.accuracy == 0.9
        assert result.composite > 0

    def test_energy_penalty(self) -> None:
        """A smaller network scores better on energy."""
        ev = FitnessEvaluator()
        small = Genome()
        small.topology.num_neurons = 16
        small.topology.bitstream_length = 128
        small.compute_id()
        big = Genome()
        big.topology.num_neurons = 1024
        big.topology.bitstream_length = 1024
        big.compute_id()
        r_small = ev.evaluate(small, {"accuracy": 0.8})
        r_big = ev.evaluate(big, {"accuracy": 0.8})
        assert r_small.energy_score > r_big.energy_score

    def test_composite_weights(self) -> None:
        """Weighting a perfect accuracy alone gives a composite of 1."""
        r = FitnessResult("test", accuracy=1.0, energy_score=0.0, latency_score=0.0)
        c = r.compute_composite(w_acc=1.0, w_energy=0.0, w_latency=0.0)
        assert c == 1.0

    @pytest.mark.parametrize(
        ("objective", "weights"),
        [
            (FitnessType.ACCURACY, (1.0, 0.0, 0.0)),
            (FitnessType.ENERGY, (0.0, 1.0, 0.0)),
            (FitnessType.LATENCY, (0.0, 0.0, 1.0)),
            (FitnessType.COMPOSITE, (0.5, 0.3, 0.2)),
        ],
    )
    def test_selection_follows_the_chosen_objective(
        self, objective: FitnessType, weights: tuple[float, float, float]
    ) -> None:
        """The composite holds the score that the evaluator was made for."""
        result = FitnessEvaluator(objective).evaluate(Genome(), {"accuracy": 0.9})
        scores = (result.accuracy, result.energy_score, result.latency_score)
        assert len(set(scores)) == 3
        assert result.composite == pytest.approx(
            sum(w * s for w, s in zip(weights, scores, strict=True))
        )
