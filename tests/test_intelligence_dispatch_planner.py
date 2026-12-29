# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Heterogeneous dispatch planner contracts

"""Contracts for heterogeneous compiler dispatch planning."""

import pytest

from sc_neurocore.compiler.intelligence import plan_heterogeneous_dispatch


def test_dispatch_defaults_to_fpga_for_empty_backends() -> None:
    """An empty backend list defaults to a single FPGA backend."""
    plan = plan_heterogeneous_dispatch({"a": "x + 1"}, [])

    assert "fpga" in plan.backends


def test_dispatch_assigns_remainder_neurons_to_first_backend() -> None:
    """Indivisible neuron counts preserve the requested total."""
    plan = plan_heterogeneous_dispatch(
        {"a": "x + 1", "b": "y + 1", "c": "z + 1"},
        ["fpga", "asic"],
        neuron_count=1001,
    )

    assert sum(plan.total_neurons_per_backend.values()) == 1001


_FOUR = {"a": "-a", "b": "-b", "c": "-c", "d": "-d"}


@pytest.mark.parametrize(
    ("times", "backends", "expected"),
    [
        ({"a": 100.0, "b": 1.0, "c": 50.0, "d": 2.0}, ["fpga", "mcu"], [["b", "d"], ["c", "a"]]),
        ({"a": 1.0, "b": 2.0, "c": 50.0, "d": 100.0}, ["fpga", "mcu"], [["a", "b"], ["c", "d"]]),
        ({"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}, ["x", "y", "z"], [["d", "c"], ["b"], ["a"]]),
        ({"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}, ["x"], [["d", "c", "b", "a"]]),
    ],
)
def test_dispatch_gives_the_fastest_variables_to_the_first_backend(
    times: dict[str, float], backends: list[str], expected: list[list[str]]
) -> None:
    """Time constants order the variables and the groups are of nearly equal size."""
    plan = plan_heterogeneous_dispatch(_FOUR, backends, time_constants=times)

    assert plan.backends == dict(zip(backends, expected, strict=True))


def test_dispatch_without_time_constants_goes_round() -> None:
    """The variables go to the backends one after another."""
    plan = plan_heterogeneous_dispatch(_FOUR, ["fpga", "mcu"])

    assert plan.backends == {"fpga": ["a", "c"], "mcu": ["b", "d"]}


@pytest.mark.parametrize(
    ("times", "reason"),
    [
        ({}, "exactly the state variables"),
        ({"a": 1.0, "b": 1.0, "c": 1.0}, "exactly the state variables"),
        ({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 1.0}, "exactly the state variables"),
        ({"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0}, "positive and finite"),
        ({"a": 1.0, "b": float("nan"), "c": 1.0, "d": 1.0}, "positive and finite"),
        ({"a": 1.0, "b": 1.0, "c": float("inf"), "d": 1.0}, "positive and finite"),
    ],
)
def test_dispatch_refuses_time_constants_that_order_nothing(
    times: dict[str, float], reason: str
) -> None:
    """A missing, unknown or impossible time constant is an error."""
    with pytest.raises(ValueError, match=reason):
        plan_heterogeneous_dispatch(_FOUR, ["fpga", "mcu"], time_constants=times)


class TestHeterogeneousDispatch:
    """Multi-backend SNN dispatch."""

    def test_two_backends(self) -> None:
        """Two backends share the work and shorten it."""
        from sc_neurocore.compiler.intelligence import (
            plan_heterogeneous_dispatch,
        )

        plan = plan_heterogeneous_dispatch(
            {"v": "a + b", "u": "c * d"},
            ["fpga", "gpu"],
        )
        assert "fpga" in plan.backends
        assert "gpu" in plan.backends
        assert plan.estimated_speedup > 1.0

    def test_single_backend(self) -> None:
        """One backend needs no barrier and holds every neuron."""
        from sc_neurocore.compiler.intelligence import (
            plan_heterogeneous_dispatch,
        )

        plan = plan_heterogeneous_dispatch(
            {"v": "a + b"},
            ["fpga"],
        )
        assert len(plan.sync_barriers) == 0
        assert plan.total_neurons_per_backend["fpga"] == 1000

    def test_three_backends(self) -> None:
        """Three backends need two barriers and hold every neuron."""
        from sc_neurocore.compiler.intelligence import (
            plan_heterogeneous_dispatch,
        )

        plan = plan_heterogeneous_dispatch(
            {"v": "a", "u": "b", "w": "c"},
            ["fpga", "mcu", "gpu"],
            neuron_count=3000,
        )
        assert len(plan.sync_barriers) == 2
        total = sum(plan.total_neurons_per_backend.values())
        assert total == 3000

    def test_neuron_distribution(self) -> None:
        """An even division keeps the number of neurons."""
        from sc_neurocore.compiler.intelligence import (
            plan_heterogeneous_dispatch,
        )

        plan = plan_heterogeneous_dispatch(
            {"v": "a", "u": "b"},
            ["fpga", "gpu"],
            neuron_count=100,
        )
        total = sum(plan.total_neurons_per_backend.values())
        assert total == 100
