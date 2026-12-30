# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning and stimulation of a shared spin pool

"""Exercise the learning brain through inputs, steps and state reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.content_indexer import ContentChunk
from sc_neurocore.quantum_cognition.gotm_brain import GOTMBrain, LearningStep
from tests.gotm_brain_support import observe, reference_texts


class TestGOTMBrain:
    """The GOTM brain that learns from indexed repositories."""

    def test_init(self) -> None:
        """A new brain has its neurons and no steps."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        assert brain.n_neurons == 8
        assert len(brain.neurons) == 8
        assert brain.get_learning_state()["total_steps"] == 0

    def test_init_validation(self) -> None:
        """A neuron count out of range is rejected."""
        with pytest.raises(ValueError, match="n_neurons"):
            GOTMBrain(n_neurons=0)

    def test_get_llm_guidance_returns_valid(self) -> None:
        """The guidance is one of the three directives."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        directive = brain.get_llm_guidance("test context")
        assert directive == "STABILIZE"

    def test_process_content(self) -> None:
        """Content gives spike indices within the neuron range."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        vector = np.linspace(0.0, 10.0, 8)
        spikes = brain.process_content(vector, "FOCUS")
        assert spikes == [5, 6, 7]

    def test_process_content_returns_indices_for_spiking_neurons(self) -> None:
        """Spiking neuron steps are returned as their stable indices."""
        brain = GOTMBrain(n_neurons=3, bridge_backend="emulated")
        vector = np.array([0.0, 10.0, 10.0])
        assert brain.process_content(vector, "STABILIZE") == [1, 2]

    def test_import_marks_missing_local_llm_unavailable(self, tmp_path: Path) -> None:
        """Without the optional module a matching context still stabilises."""
        report = observe(reference_texts(tmp_path), "algebra", adapter=None)
        assert report["available"] is False
        assert report["active"] is False
        assert report["directives"] == ["STABILIZE"]

    def test_process_content_padding(self) -> None:
        """Short content is padded before processing."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        short_vector = np.full(4, 10.0)
        spikes = brain.process_content(short_vector, "EXPLORE")
        assert spikes == [0, 1, 2, 3]

    def test_process_content_truncation(self) -> None:
        """Long content is truncated before processing."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        long_vector = np.full(16, 10.0)
        long_vector[:3] = 0.0
        spikes = brain.process_content(long_vector, "STABILIZE")
        assert spikes == [3]

    def test_learn_step(self) -> None:
        """A learning step records its index and directive."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        chunk = ContentChunk("R", "a.py", 0, "test content", "code", 1.0)
        vector = np.linspace(0.0, 10.0, 8)
        step = brain.learn_step(chunk, vector)
        assert isinstance(step, LearningStep)
        assert step.step_index == 0
        assert step.directive == "STABILIZE"
        assert brain.get_learning_state()["total_steps"] == 1

    def test_learn_from_repo(self, tmp_repo: Path) -> None:
        """Learning from a repository stops at the step limit."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        steps = brain.learn_from_repo(str(tmp_repo), max_chunks=5)
        assert len(steps) == 5
        assert brain.get_learning_state()["total_steps"] == len(steps)

    def test_get_learning_state(self) -> None:
        """The learning state reports neurons, steps and the pool."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        chunk = ContentChunk("R", "a.py", 0, "state test", "code", 1.0)
        brain.learn_step(chunk, np.linspace(0.0, 10.0, 4))
        state = brain.get_learning_state()
        assert state["n_neurons"] == 4
        assert state["total_steps"] == 1
        assert "pool_state" in state

    def test_get_history(self) -> None:
        """The history records each step's directive."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        chunk = ContentChunk("R", "a.py", 0, "history test", "code", 1.0)
        brain.learn_step(chunk, np.linspace(0.0, 10.0, 4))
        history = brain.get_history()
        assert len(history) == 1
        assert history[0]["directive"] == "STABILIZE"

    def test_reset(self) -> None:
        """A reset clears the steps and the history."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        brain.learn_step(
            ContentChunk("R", "a.py", 0, "reset test", "code", 1.0),
            np.linspace(0.0, 10.0, 4),
        )
        brain.reset()
        assert brain.get_learning_state()["total_steps"] == 0
        assert brain.get_history() == []

    def test_repr(self) -> None:
        """The representation names the brain and its size."""
        brain = GOTMBrain(n_neurons=4, bridge_backend="emulated")
        r = repr(brain)
        assert "GOTMBrain" in r
        assert "n_neurons=4" in r

    def test_entanglement_evolves(self, tmp_repo: Path) -> None:
        """After learning, entanglement should have structure (non-uniform)."""
        brain = GOTMBrain(n_neurons=8, bridge_backend="emulated")
        initial_ent = brain.pool.entanglement_map.copy()
        steps = brain.learn_from_repo(str(tmp_repo), max_chunks=10)
        assert steps
        chunk = ContentChunk("R", "pulse.md", 0, "Pulse at the first site", "markdown", 1.0)
        pulse = np.zeros(8)
        pulse[0] = 10.0
        assert brain.learn_step(chunk, pulse).n_spikes == 1
        assert brain.get_learning_state()["total_spikes"] > 0
        assert not np.allclose(brain.pool.entanglement_map, initial_ent)
