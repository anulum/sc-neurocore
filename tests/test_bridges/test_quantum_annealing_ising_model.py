# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum-annealing Ising model tests

"""Validate Ising normalization, energy dispatch, and malformed inputs."""

from __future__ import annotations

import pytest

from sc_neurocore.bridges.annealing_models import BackendChoice
from sc_neurocore.bridges.quantum_annealing import IsingModel
from tests.engine_requirement import require_engine
from tests.test_bridges.quantum_annealing_test_helpers import simple_ising, unsafe


def test_ising_normalizes_and_infers_bounds() -> None:
    """Reverse duplicate couplings merge and omitted size is inferred."""
    model = IsingModel(
        h={2: 0.5},
        J={(2, 0): -1.0, (0, 2): -0.25},
        qubit_labels={0: "zero", 2: "two"},
    )
    assert model.n_qubits == 3
    assert model.J == {(0, 2): -1.25}
    assert model.energy({0: 1, 2: -1}, backend="python") == pytest.approx(0.75)


def test_ising_energy_partial_defaults_and_validation() -> None:
    """Missing spins default to +1 while malformed assignments are rejected."""
    model = simple_ising()
    assert model.energy({0: 1, 1: 1, 2: -1}, backend="python") == pytest.approx(-1.6)
    assert model.energy({}, backend="python") == pytest.approx(-0.6)
    with pytest.raises(ValueError, match="backend"):
        model.energy({}, backend=unsafe("gpu"))
    with pytest.raises(ValueError, match="spin values"):
        model.energy({0: 0})
    with pytest.raises(ValueError, match="spin index"):
        model.energy({unsafe(-1): 1})


@pytest.mark.parametrize("backend", ["auto", "rust", "python"])
def test_a_large_model_has_the_same_energy_on_the_engine(backend: BackendChoice) -> None:
    """More than twenty qubits go to the engine, with a missing spin as ``+1``."""
    if backend != "python":
        require_engine()
    model = IsingModel(
        h={0: 0.25, 20: -0.5, 7: 0.125},
        J={(20, 0): -1.25, (3, 7): 2.0},
        offset=1.0,
        n_qubits=21,
    )
    assert model.energy({0: -1, 20: 1, 3: -1}, backend=backend) == -0.375
    assert model.energy({}, backend=backend) == 1.625


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"h": {unsafe("x"): 1.0}}, "h index"),
        ({"h": {0: float("nan")}}, "finite"),
        ({"J": {unsafe((0,)): 1.0}}, "two-index"),
        ({"J": {(0, 0): 1.0}}, "distinct"),
        ({"J": {(0, 1): float("inf")}}, "finite"),
        ({"qubit_labels": {unsafe(-1): "x"}}, "label index"),
        ({"qubit_labels": {0: ""}}, "non-empty"),
        ({"qubit_labels": {0: "x", 1: "x"}}, "unique"),
        ({"n_qubits": unsafe(1.5)}, "n_qubits"),
        ({"n_qubits": -1}, "n_qubits"),
        ({"h": {2: 1.0}, "n_qubits": 2}, "smaller"),
        ({"source": unsafe(3)}, "source"),
        ({"offset": float("inf")}, "offset"),
    ],
)
def test_ising_rejects_invalid_models(kwargs: dict[str, object], match: str) -> None:
    """Every malformed structural boundary raises a stable error."""
    with pytest.raises(ValueError, match=match):
        IsingModel(**unsafe(kwargs))
