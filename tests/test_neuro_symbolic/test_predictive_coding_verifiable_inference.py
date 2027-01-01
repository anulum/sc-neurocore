# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestVerifiableInference from former test_predictive_coding.py

"""Focused suite: TestVerifiableInference from former test_predictive_coding.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.neuro_symbolic.predictive_coding import (
    PredictiveCodingLayer,
    SymbolEncoder,
    VerifiableInference,
)


class TestVerifiableInference:
    """Inference over a symbol library with a reasoning trace."""

    def _make_engine(
        self, symbols: tuple[str, ...] = ("cat", "dog", "bird")
    ) -> VerifiableInference:
        enc = SymbolEncoder(42)
        layer = PredictiveCodingLayer(input_dim=8, hidden_dim=4, seed=0)
        vi = VerifiableInference(enc, layer)
        vi.register_symbols(symbols)
        return vi

    def test_register_symbols(self) -> None:
        """Registering three symbols gives a library of three."""
        vi = self._make_engine()
        assert vi.num_symbols == 3

    def test_infer_returns_results_and_trace(self) -> None:
        """Inference returns the top results and a complete trace."""
        vi = self._make_engine()
        obs = np.random.default_rng(0).normal(0, 0.5, 8).astype(np.float32)
        results, trace = vi.infer(obs, top_k=2)
        assert len(results) == 2
        assert trace.is_complete
        assert trace.length >= 2

    def test_infer_result_has_name_and_score(self) -> None:
        """Each result is a symbol name with a score between minus one and one."""
        vi = self._make_engine()
        obs = np.zeros(8, dtype=np.float32)
        results, _ = vi.infer(obs, top_k=1)
        assert len(results) == 1
        name, score = results[0]
        assert isinstance(name, str)
        assert -1.0 <= score <= 1.0

    def test_infer_empty_library(self) -> None:
        """Inference over an empty library returns no result and a complete trace."""
        enc = SymbolEncoder(42)
        layer = PredictiveCodingLayer(input_dim=8, hidden_dim=4, seed=0)
        vi = VerifiableInference(enc, layer)
        obs = np.zeros(8, dtype=np.float32)
        results, trace = vi.infer(obs)
        assert results == []
        assert trace.is_complete

    def test_trace_records_prediction_error(self) -> None:
        """The trace records the prediction-error step."""
        vi = self._make_engine()
        obs = np.ones(8, dtype=np.float32) * 0.3
        _, trace = vi.infer(obs, top_k=1)
        step_ops = [s.operation for s in trace.steps]
        assert "compute_error" in step_ops

    def test_trace_records_hamming_match(self) -> None:
        """The trace records one Hamming match per returned result."""
        vi = self._make_engine()
        obs = np.ones(8, dtype=np.float32) * 0.1
        _, trace = vi.infer(obs, top_k=2)
        match_steps = [s for s in trace.steps if s.operation == "hamming_match"]
        assert len(match_steps) == 2

    def test_top_k_respects_k(self) -> None:
        """Inference returns exactly the requested number of results."""
        vi = self._make_engine(("a", "b", "c", "d", "e"))
        obs = np.random.default_rng(7).normal(0, 0.5, 8).astype(np.float32)
        results, _ = vi.infer(obs, top_k=3)
        assert len(results) == 3

    def test_observations_are_recognised_by_their_examples(self) -> None:
        """Noisy observations find the symbol of their kind, with a clear lead."""
        rng = np.random.default_rng(5)
        kinds = {name: rng.normal(size=8) for name in ("cat", "dog", "bird", "fish")}
        vi = self._make_engine()
        for name, kind in kinds.items():
            for _ in range(3):
                vi.associate(name, kind + rng.normal(0.0, 0.2, 8))
        assert (vi.num_symbols, vi.num_examples) == (4, 12)
        for name, kind in kinds.items():
            for _ in range(10):
                ((best, score),), trace = vi.infer(kind + rng.normal(0.0, 0.2, 8))
                assert best == name
                assert score > 0.1
                assert trace.steps[-1].confidence > 0.3

    def test_one_example_gives_the_symbol_back_exactly(self) -> None:
        """Unbinding a memory of one example leaves the vector of its symbol."""
        vi = self._make_engine(("cat",))
        seen = np.arange(8.0) - 3.0
        vi.associate("cat", seen)
        ((name, score),), trace = vi.infer(2.5 * seen)
        assert (name, score, trace.steps[-1].confidence) == ("cat", 1.0, 1.0)

    def test_codes_differ_by_the_angle(self) -> None:
        """A right angle changes half of the bits, the opposite direction all of them."""
        vi = self._make_engine()
        x, y = np.eye(8)[:2]
        code = vi.encode_observation(x)
        assert code.hamming_distance(vi.encode_observation(y)) == pytest.approx(0.5, abs=0.02)
        assert code.hamming_distance(vi.encode_observation(x + y)) == pytest.approx(0.25, abs=0.02)
        assert code.hamming_distance(vi.encode_observation(-x)) == 1.0

    def test_scores_without_examples_are_chance(self) -> None:
        """Registered names alone tell nothing about an observation."""
        results, _ = self._make_engine().infer(np.ones(8), top_k=3)
        assert all(abs(score) < 0.05 for _, score in results)
