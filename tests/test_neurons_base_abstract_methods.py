# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the BaseNeuron abstract interface

"""BaseNeuron's three methods are abstract, and their base bodies refuse to run.

A neuron must override all three before it can be built, and an explicit call of a base body on a real
neuron raises ``NotImplementedError`` instead of returning ``None`` for a declared ``int`` or ``dict``.
"""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.neurons.base import BaseNeuron


class _Complete(BaseNeuron):
    """A neuron that overrides all three methods."""

    def step(self, input_current: float) -> int:
        """Return no spike."""
        return 0

    def reset_state(self) -> None:
        """Hold no state to reset."""

    def get_state(self) -> dict[str, Any]:
        """Report an empty state."""
        return {}


class _NoStep(BaseNeuron):
    """A neuron without its own step."""

    def reset_state(self) -> None:
        """Hold no state to reset."""

    def get_state(self) -> dict[str, Any]:
        """Report an empty state."""
        return {}


class _NoReset(BaseNeuron):
    """A neuron without its own reset_state."""

    def step(self, input_current: float) -> int:
        """Return no spike."""
        return 0

    def get_state(self) -> dict[str, Any]:
        """Report an empty state."""
        return {}


class _NoState(BaseNeuron):
    """A neuron without its own get_state."""

    def step(self, input_current: float) -> int:
        """Return no spike."""
        return 0

    def reset_state(self) -> None:
        """Hold no state to reset."""


@pytest.mark.parametrize(
    "cls", [_NoStep, _NoReset, _NoState], ids=["step", "reset_state", "get_state"]
)
def test_a_neuron_missing_an_override_cannot_be_built(cls: type[BaseNeuron]) -> None:
    """Each of the three methods is abstract: leaving one out makes the subclass impossible to build.

    Parameters
    ----------
    cls : type of BaseNeuron
        A subclass that leaves exactly one method to the base class.
    """
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_a_neuron_with_all_three_overrides_can_be_built() -> None:
    """A subclass that overrides all three methods builds and runs."""
    neuron = _Complete()
    neuron.reset_state()
    assert neuron.step(1.0) == 0
    assert neuron.get_state() == {}


@pytest.mark.parametrize(
    ("method", "args"),
    [("step", (1.0,)), ("reset_state", ()), ("get_state", ())],
    ids=["step", "reset_state", "get_state"],
)
def test_an_explicit_base_call_refuses_instead_of_returning_none(
    method: str, args: tuple[float, ...]
) -> None:
    """Calling a base body directly on a real neuron raises, it never returns a silent ``None``.

    The call goes through ``BaseNeuron`` itself, as a direct ``BaseNeuron.step(neuron, current)`` would,
    on a neuron whose own overrides work. A ``super()`` call into these bodies is refused statically by
    mypy's ``safe-super`` check, so the runtime refusal is what an untyped caller meets.

    Parameters
    ----------
    method : str
        Name of the abstract method whose base body is called.
    args : tuple of float
        Arguments after ``self``.
    """
    neuron = _Complete()
    with pytest.raises(NotImplementedError):
        getattr(BaseNeuron, method)(neuron, *args)
    assert neuron.step(1.0) == 0
