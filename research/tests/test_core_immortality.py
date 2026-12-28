# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the saved weights and states of an agent

"""The record of an agent keeps weights and states as they were and reads nothing but plain data."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.core.orchestrator import CognitiveOrchestrator
from sc_neurocore.layers.sc_learning_layer import SCLearningLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron
from speculative.core_immortality import DigitalSoul


def _agent() -> tuple[CognitiveOrchestrator, VectorizedSCLayer, StochasticLIFNeuron]:
    layer = VectorizedSCLayer(n_inputs=3, n_neurons=2, length=64, use_gpu=False, seed=1)
    neuron = StochasticLIFNeuron(noise_std=0.0)
    neuron.v = 0.25
    agent = CognitiveOrchestrator()
    agent.register_module("layer", layer)
    agent.register_module("neuron", neuron)
    return agent, layer, neuron


def test_a_file_brings_weights_and_voltage_back(tmp_path: Path) -> None:
    """What changed after the capture returns to the captured values, also in the packed copy."""
    agent, layer, neuron = _agent()
    layer.weights = np.ones((2, 3))
    soul = DigitalSoul("a")
    soul.capture_agent(agent)
    path = str(tmp_path / "soul")
    soul.save_soul(path)
    layer.weights = np.zeros((2, 3))
    neuron.v = 0.75

    loaded = DigitalSoul.load_soul(path)
    loaded.reincarnate(agent)

    assert loaded.agent_id == "a"
    np.testing.assert_array_equal(layer.weights, np.ones((2, 3)))
    assert layer.packed_weights is not None
    assert (layer.packed_weights == np.uint64(2**64 - 1)).all()
    assert neuron.v == 0.25


def test_a_record_does_not_follow_the_modules() -> None:
    """Neither learning after the capture nor learning after the restoration changes the record."""
    agent, layer, _ = _agent()
    weights = layer.weights.copy()
    soul = DigitalSoul("a")
    soul.capture_agent(agent)
    layer.weights[:] = 0.5
    np.testing.assert_array_equal(soul.state_data["layer_weights"], weights)
    soul.reincarnate(agent)
    np.testing.assert_array_equal(layer.weights, weights)
    layer.weights[:] = 0.5
    np.testing.assert_array_equal(soul.state_data["layer_weights"], weights)


def test_a_module_of_another_kind_is_left_alone() -> None:
    """A voltage does not go to a layer that has taken the name of the neuron."""
    agent, layer, _ = _agent()
    soul = DigitalSoul("a")
    soul.capture_agent(agent)
    del soul.state_data["layer_weights"]
    layer.weights = np.zeros((2, 3))
    other = CognitiveOrchestrator({"neuron": layer})
    soul.reincarnate(other)
    assert not hasattr(layer, "v")
    np.testing.assert_array_equal(layer.weights, np.zeros((2, 3)))


def test_weights_of_a_layer_that_hands_them_out() -> None:
    """A layer without an attribute for its weights is recorded through its method."""
    layer = SCLearningLayer(n_inputs=2, n_neurons=2, length=16)
    agent = CognitiveOrchestrator()
    agent.register_module("learning", layer)
    agent.register_module("name", "no weights and no state")
    soul = DigitalSoul("a")
    soul.capture_agent(agent)
    assert set(soul.state_data) == {"learning_weights"}
    np.testing.assert_array_equal(soul.state_data["learning_weights"], layer.get_weights())
    soul.reincarnate(agent)


@pytest.mark.parametrize("protocol", range(3, pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("value", [np.arange(6.0).reshape(2, 3), np.float64(0.5)])
def test_arrays_and_numbers_of_every_protocol_are_read(
    tmp_path: Path, protocol: int, value: object
) -> None:
    """Every form of the file that a Python 3 has written by default is read."""
    path = tmp_path / "soul"
    path.write_bytes(pickle.dumps(DigitalSoul("a", {"x_weights": value}), protocol))
    np.testing.assert_array_equal(DigitalSoul.load_soul(str(path)).state_data["x_weights"], value)


def test_a_file_with_the_former_names_is_read(tmp_path: Path) -> None:
    """NumPy 1 and an earlier release of this project name the same things elsewhere."""
    data = pickle.dumps(DigitalSoul("a", {"x_weights": np.arange(3)}), 3)
    former = data.replace(b"cnumpy._core.multiarray\n", b"cnumpy.core.multiarray\n").replace(
        b"cspeculative.core_immortality\n", b"csc_neurocore.core.immortality\n"
    )
    assert former.count(b"cnumpy.core.multiarray") == former.count(b"core.immortality") == 1
    path = tmp_path / "soul"
    path.write_bytes(former)
    np.testing.assert_array_equal(
        DigitalSoul.load_soul(str(path)).state_data["x_weights"], np.arange(3)
    )


def test_a_file_that_names_a_function_is_refused(tmp_path: Path) -> None:
    """A file cannot make the reader call anything that is not on the list."""
    path = tmp_path / "soul"
    path.write_bytes(pickle.dumps(DigitalSoul("a", {"x": Path.cwd})))
    with pytest.raises(pickle.UnpicklingError, match="Forbidden: "):
        DigitalSoul.load_soul(str(path))


def test_a_file_without_a_record_is_refused(tmp_path: Path) -> None:
    """Plain data alone is no record of an agent."""
    path = tmp_path / "soul"
    path.write_bytes(pickle.dumps({"agent_id": "a"}))
    with pytest.raises(pickle.UnpicklingError, match="No record of an agent"):
        DigitalSoul.load_soul(str(path))


def test_a_missing_folder_is_reported(tmp_path: Path) -> None:
    """Neither writing nor reading hides that the path does not exist."""
    path = str(tmp_path / "missing" / "soul")
    with pytest.raises(FileNotFoundError):
        DigitalSoul("a").save_soul(path)
    with pytest.raises(FileNotFoundError):
        DigitalSoul.load_soul(path)
