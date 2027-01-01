# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for cognitive orchestrator contracts

"""Contracts for CognitiveOrchestrator module registration and pipeline execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.core.orchestrator import CognitiveOrchestrator
from sc_neurocore.core.tensor_stream import TensorStream


class _ForwardModule:
    """A module whose forward pass is a given function."""

    def __init__(self, transform_fn: Callable[[Any], Any]) -> None:
        """Keep the function."""
        self.transform_fn = transform_fn

    def forward(self, values: Any) -> Any:
        """Apply the function."""
        return self.transform_fn(values)


class _StepModule:
    """A module that multiplies each value in a step."""

    def __init__(self, factor: float = 2.0) -> None:
        """Keep the factor."""
        self.factor = factor
        self.v = 0.0

    def step(self, value: float) -> float:
        """Return the value times the factor."""
        return value * self.factor

    def get_state(self) -> dict[str, float]:
        """Return the unused potential."""
        return {"v": self.v}


def test_orchestrator_executes_forward_pipeline_in_order() -> None:
    """The first module adds before the second one doubles."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("add", _ForwardModule(lambda values: values + 0.1))
    orchestrator.register_module("double", _ForwardModule(lambda values: values * 2.0))

    result = orchestrator.execute_pipeline(
        ["add", "double"],
        TensorStream.from_prob(np.array([0.2])),
    )

    np.testing.assert_allclose(result.to_prob(), np.array([0.6]))


def test_orchestrator_skips_missing_modules_without_mutating_stream() -> None:
    """A name without a module is passed over, and the stream goes on unchanged."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("double", _ForwardModule(lambda values: values * 2.0))

    result = orchestrator.execute_pipeline(
        ["missing", "double"],
        TensorStream.from_prob(np.array([0.3])),
    )

    np.testing.assert_allclose(result.to_prob(), np.array([0.6]))


def test_orchestrator_supports_step_interface_modules() -> None:
    """A module with a step gets each value in turn."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("stepper", _StepModule(factor=3.0))

    result = orchestrator.execute_pipeline(
        ["stepper"],
        TensorStream.from_prob(np.array([0.1, 0.2])),
    )

    np.testing.assert_allclose(result.to_prob(), np.array([0.3, 0.6]))


def test_orchestrator_rejects_attention_to_unknown_module() -> None:
    """A name without a module does not become the focus."""
    orchestrator = CognitiveOrchestrator()

    orchestrator.set_attention("missing")

    assert orchestrator.attention_focus is None


class _QuantumModule:
    """A module that returns one complex amplitude."""

    def forward(self, values: Any) -> Any:
        """Return the amplitude."""
        return np.array([0.6 + 0.8j], dtype=complex)


class _Uint8Module:
    """A module that returns bits."""

    def forward(self, values: Any) -> Any:
        """Return four bits."""
        return np.array([0, 1, 1, 0], dtype=np.uint8)


def test_orchestrator_set_attention_focuses_registered_module() -> None:
    """set_attention focuses on a module that has been registered."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("vision", _ForwardModule(lambda values: values))

    orchestrator.set_attention("vision")

    assert orchestrator.attention_focus == "vision"


def test_orchestrator_quantum_module_wraps_complex_output_as_quantum_stream() -> None:
    """A Quantum-named module is fed a bitstream and its complex output wraps as quantum."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("q", _QuantumModule())

    result = orchestrator.execute_pipeline(["q"], TensorStream.from_prob(np.array([0.5])))

    assert result.domain == "quantum"


def test_orchestrator_uint8_output_wraps_as_bitstream_stream() -> None:
    """A uint8 forward output is re-wrapped into the bitstream domain."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("b", _Uint8Module())

    result = orchestrator.execute_pipeline(["b"], TensorStream.from_prob(np.array([0.5])))

    assert result.domain == "bitstream"


def test_orchestrator_step_module_handles_scalar_stream() -> None:
    """A step module processes a 0-d (scalar) stream via the scalar branch."""
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("s", _StepModule(factor=3.0))

    result = orchestrator.execute_pipeline(["s"], TensorStream.from_prob(np.array(0.2)))

    np.testing.assert_allclose(result.to_prob(), np.array(0.6))


class _Returns:
    """A module whose forward pass returns what it was made with."""

    def __init__(self, output: object) -> None:
        self.output = output

    def forward(self, _data: np.ndarray[Any, Any]) -> object:
        """Return the stored output."""
        return self.output


@pytest.mark.parametrize(
    ("output", "domain"),
    [
        ([0.25, 0.75], "prob"),
        (0.5, "prob"),
        (TensorStream(np.array([1, 0], dtype=np.uint8), "spike"), "spike"),
    ],
)
def test_an_output_that_is_no_array_is_passed_on_too(output: object, domain: str) -> None:
    """The input went on in its place before, as if the module had done nothing."""
    orchestrator = CognitiveOrchestrator(modules={"m": _Returns(output)})
    stream = orchestrator.execute_pipeline(["m"], TensorStream.from_prob(np.zeros(3)))
    expected = output.data if isinstance(output, TensorStream) else np.asarray(output)
    assert stream.domain == domain
    np.testing.assert_array_equal(stream.data, expected)


def test_a_module_that_cannot_work_on_the_stream_is_named() -> None:
    """Neither a module without a method nor one without an output is passed over."""
    stream = TensorStream.from_prob(np.zeros(3))
    with pytest.raises(TypeError, match="module 'idle' has neither forward nor step"):
        CognitiveOrchestrator(modules={"idle": object()}).execute_pipeline(["idle"], stream)
    with pytest.raises(TypeError, match="forward of module 'm' returned nothing"):
        CognitiveOrchestrator(modules={"m": _Returns(None)}).execute_pipeline(["m"], stream)


def test_steps_over_a_matrix_keep_its_shape() -> None:
    """Each value is one step, and its result stands at its place."""

    class Halve:
        """A module with a step."""

        def step(self, value: float) -> float:
            """Return half of the value."""
            return value / 2

    data = np.arange(6.0).reshape(2, 3)
    orchestrator = CognitiveOrchestrator(modules={"h": Halve()})
    result = orchestrator.execute_pipeline(["h"], TensorStream.from_prob(data))
    np.testing.assert_array_equal(result.data, data / 2)
