# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — quantum-annealing energy-landscape contracts

"""Levels, sampling and refusals of the energy landscape, in Python and on the engine."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.bridges.annealing_models import BackendChoice
from sc_neurocore.bridges.quantum_annealing import (
    EnergyLandscape,
    IsingModel,
)
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import changed_installation, run_in_installation
from tests.test_bridges.quantum_annealing_test_helpers import simple_ising, unsafe


#: An engine whose answer lacks the energy of the last state.
_LOST_ENERGY = """
_sound_batch = _rust_batch_energy


def _rust_batch_energy(*arguments):
    return _sound_batch(*arguments)[:-1]
"""

_ANALYSE = """
import json
from sc_neurocore.bridges.quantum_annealing import EnergyLandscape, IsingModel
model = IsingModel(h={0: 0.5}, J={(0, 1): -1.0}, n_qubits=2)
try:
    answer = EnergyLandscape(backend="rust").analyze(model, [{}, {0: -1}])
except RuntimeError as error:
    answer = {"refused": str(error)}
print(json.dumps(answer))
"""


def test_energy_landscape_exhaustive_and_supplied_samples() -> None:
    """Small models enumerate exactly while supplied samples remain bounded."""
    model = simple_ising()
    exhaustive = EnergyLandscape(backend="python").analyze(model)
    assert exhaustive["n_samples"] == 8
    assert exhaustive["min_energy"] <= exhaustive["max_energy"]
    assert exhaustive["degeneracy"] >= 1
    assert exhaustive["n_unique_energies"] >= 1

    supplied = EnergyLandscape().analyze(
        model,
        [{0: 1, 1: 1, 2: 1}, {0: -1, 1: -1, 2: -1}],
    )
    assert supplied["n_samples"] == 2
    assert math.isfinite(supplied["mean_energy"])


def test_energy_landscape_large_sampling_is_deterministic() -> None:
    """Large-model fallback uses the configured finite sample count and seed."""
    model = IsingModel(h={0: -1.0}, n_qubits=21)
    first = EnergyLandscape(backend="python", random_sample_count=101, seed=7).analyze(model)
    second = EnergyLandscape(backend="python", random_sample_count=101, seed=7).analyze(model)
    assert first == second
    assert first["n_samples"] == 101
    assert first["min_energy"] == -1.0
    assert first["max_energy"] == 1.0
    assert first["spectral_gap"] == 2.0


@pytest.mark.parametrize("backend", ["python", "rust", "auto"])
def test_the_levels_are_those_of_exact_arithmetic(backend: BackendChoice) -> None:
    """Weights in tenths give the levels that whole numbers give, though their sums are rounded."""
    if backend == "rust":
        require_engine()
    rng = np.random.default_rng(20261229)
    qubits = range(7)
    pairs = [(first, second) for first in qubits for second in range(first + 1, 7)]
    split = 0
    for _ in range(40):
        offset, *biases = (int(value) for value in rng.integers(-3, 4, 8))
        couplings = {pair: int(value) for pair, value in zip(pairs, rng.integers(-3, 4, 21))}
        exact = [
            offset
            + sum(bias * spin for bias, spin in zip(biases, spins, strict=True))
            + sum(value * spins[i] * spins[j] for (i, j), value in couplings.items())
            for spins in product((-1, 1), repeat=7)
        ]
        levels = sorted(set(exact))
        model = IsingModel(
            h={index: bias / 10 for index, bias in enumerate(biases)},
            J={pair: value / 10 for pair, value in couplings.items()},
            offset=offset / 10,
            n_qubits=7,
        )
        result = EnergyLandscape(backend=backend).analyze(model)
        assert result["n_samples"] == 128
        assert result["n_unique_energies"] == len(levels)
        assert result["degeneracy"] == exact.count(levels[0])
        assert result["spectral_gap"] == pytest.approx((levels[1] - levels[0]) / 10, abs=1e-12)
        assert result["min_energy"] == pytest.approx(levels[0] / 10, abs=1e-12)
        assert result["max_energy"] == pytest.approx(levels[-1] / 10, abs=1e-12)
        assert result["mean_energy"] == pytest.approx(sum(exact) / 1280, abs=1e-12)
        states = [dict(enumerate(spins)) for spins in product((-1, 1), repeat=7)]
        split += len({model.energy(state, backend="python") for state in states}) > len(levels)
    assert split > 20, "the models must meet the rounding that the levels have to bear"


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_a_state_that_is_read_again_does_not_raise_the_degeneracy(backend: BackendChoice) -> None:
    """The lowest level of a coupled pair holds two states, however often each was read."""
    if backend == "rust":
        require_engine()
    model = IsingModel(J={(0, 1): -1.0}, n_qubits=2)
    up, down, split = {0: 1, 1: 1}, {0: -1, 1: -1}, {0: 1, 1: -1}
    result = EnergyLandscape(backend=backend).analyze(model, [up, down, {}, up, {7: -1}, split])
    assert result["n_samples"] == 6
    assert result["degeneracy"] == 2
    assert result["spectral_gap"] == 2.0
    assert EnergyLandscape(backend=backend).analyze(model, [up, {0: 1}])["degeneracy"] == 1


def test_equal_energies_make_one_level_without_a_gap() -> None:
    """A model without a preference has a single level that holds every state."""
    result = EnergyLandscape(backend="python").analyze(IsingModel(offset=0.3, n_qubits=3))
    assert result["n_unique_energies"] == 1
    assert result["degeneracy"] == 8
    assert result["spectral_gap"] == 0.0


def test_a_lost_energy_of_the_engine_is_noticed(tmp_path: Path) -> None:
    """The engine answers each state with one energy; a shorter answer is refused."""
    require_engine()
    source = changed_installation(tmp_path, "bridges/annealing_backends.py", _LOST_ENERGY)
    answer = run_in_installation(source, _ANALYSE)
    assert answer == {"refused": "native batch backend returned the wrong energy count"}


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: EnergyLandscape(backend=unsafe("gpu")), "backend"),
        (lambda: EnergyLandscape(random_sample_count=unsafe(True)), "positive"),
        (lambda: EnergyLandscape(seed=unsafe(1.5)), "seed"),
        (lambda: EnergyLandscape().analyze(unsafe("bad")), "non-empty"),
        (lambda: EnergyLandscape().analyze(IsingModel()), "non-empty"),
        (lambda: EnergyLandscape().analyze(simple_ising(), unsafe("bad")), "sequence"),
        (lambda: EnergyLandscape().analyze(simple_ising(), []), "must not be empty"),
        (lambda: EnergyLandscape().analyze(simple_ising(), [{0: 0}]), "supported domain"),
        (lambda: EnergyLandscape._enumerate_all(-1), "between"),
        (lambda: EnergyLandscape._enumerate_all(21), "between"),
    ],
)
def test_energy_landscape_rejects_invalid_inputs(call: object, match: str) -> None:
    """Landscape configuration and samples fail closed."""
    with pytest.raises(ValueError, match=match):
        unsafe(call)()
