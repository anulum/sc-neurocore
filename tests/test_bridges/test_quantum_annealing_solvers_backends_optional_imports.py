# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (optional_imports) from former test_quantum_annealing_solvers_backends.py

"""The annealing bridge without its optional packages, in an installation that lacks them."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest

from sc_neurocore.bridges import annealing_backends as backends
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_BARE_PROGRAM = """
import json
from sc_neurocore.bridges import annealing_backends as backends
from sc_neurocore.bridges.quantum_annealing import (
    DWaveInterface, EnergyLandscape, IsingModel, SimulatedAnnealer, export_bqm,
)

model = IsingModel(h={0: 0.5}, J={(0, 1): -1.0, (1, 11): 0.25}, n_qubits=12)
large = IsingModel(h={0: 0.5}, J={(0, 24): -1.0}, n_qubits=25)
quick = {"n_sweeps": 3, "seed": 7}


def refusal(call):
    try:
        return repr(call())
    except RuntimeError as error:
        return str(error)


print(json.dumps({
    "flags": [backends.HAS_RUST_QA, backends.HAS_DIMOD, backends.HAS_DWAVE],
    "refusals": {
        "energy": refusal(lambda: model.energy({}, backend="rust")),
        "batch": refusal(lambda: EnergyLandscape(backend="rust").analyze(model, [{}])),
        "solver": refusal(lambda: SimulatedAnnealer(backend="rust", **quick).solve_ising(model, 1)),
        "submission": refusal(backends.require_dwave_components),
    },
    "energy": large.energy({24: -1}),
    "solver": SimulatedAnnealer(**quick).solve_ising(model, 1)["backend"],
    "landscape": EnergyLandscape().analyze(model)["min_energy"],
    "available": DWaveInterface().available,
    "reads": [DWaveInterface(num_reads=n).solve_ising(IsingModel(h={0: 1.0})) for n in (7, 50)],
    "bqm": export_bqm(model),
}))
"""


@pytest.fixture(scope="module")
def bare(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return the answers of the bridge where neither the engine nor dimod is installed."""
    python = reduced_interpreter(
        tmp_path_factory.mktemp("bare") / "environment",
        withheld=["sc-neurocore-engine", "dimod"],
    )
    return run_in_reduced_interpreter(python, _BARE_PROGRAM)


def test_an_installation_without_the_packages_says_so(bare: dict[str, Any]) -> None:
    """No optional package is reported where none is installed."""
    assert bare["flags"] == [False, False, False]
    assert bare["available"] is False
    assert bare["bqm"] is None


def test_without_a_quantum_processor_at_most_twenty_reads_are_annealed(
    bare: dict[str, Any],
) -> None:
    """The interface anneals here, says so, and bounds the reads."""
    assert [answer["num_reads"] for answer in bare["reads"]] == [7, 20]
    assert {answer["backend"] for answer in bare["reads"]} == {"simulated_annealing_fallback"}
    assert {answer["best_energy"] for answer in bare["reads"]} == {-1.0}


def test_an_explicit_choice_of_an_absent_backend_is_refused(bare: dict[str, Any]) -> None:
    """Whoever names a backend is never given another one."""
    assert bare["refusals"] == {
        "energy": "Rust quantum-annealing energy backend is unavailable",
        "batch": "Rust quantum-annealing batch backend is unavailable",
        "solver": "Rust quantum-annealing solver backend is unavailable",
        "submission": "D-Wave Ocean SDK and dimod are required for QPU submission",
    }


def test_the_automatic_choice_works_without_the_engine(bare: dict[str, Any]) -> None:
    """Models that would go to the engine are computed in Python where it is absent."""
    assert bare["energy"] == 1.5
    assert bare["solver"] == "python"
    assert bare["landscape"] == -1.75


def test_the_engine_gives_its_kernels() -> None:
    """With the engine installed, the bridge hands out the three kernels of the engine."""
    require_engine()
    import sc_neurocore_engine.quantum as native

    assert backends.HAS_RUST_QA is True
    assert backends.require_rust_energy() is native.get_ising_energy()
    assert backends.require_rust_batch_energy() is native.get_batch_ising_energy()
    assert backends.require_rust_annealer() is native.get_simulated_annealing()


def test_optional_import_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importable optional modules populate the backend constructors."""
    fake_dimod = types.ModuleType("dimod")
    fake_dwave = types.ModuleType("dwave")
    fake_system = types.ModuleType("dwave.system")

    class FakeSampler:
        pass

    class FakeComposite:
        pass

    fake_system.__dict__["DWaveSampler"] = FakeSampler
    fake_system.__dict__["EmbeddingComposite"] = FakeComposite
    fake_dwave.__dict__["system"] = fake_system
    try:
        monkeypatch.setitem(sys.modules, "dimod", fake_dimod)
        monkeypatch.setitem(sys.modules, "dwave", fake_dwave)
        monkeypatch.setitem(sys.modules, "dwave.system", fake_system)
        module = importlib.reload(backends)
        assert module.HAS_DIMOD is True
        assert module.dimod is fake_dimod
        assert module.HAS_DWAVE is True
        assert module.DWaveSampler is FakeSampler
        assert module.EmbeddingComposite is FakeComposite
    finally:
        sys.modules.pop("dimod", None)
        sys.modules.pop("dwave", None)
        sys.modules.pop("dwave.system", None)
        importlib.reload(backends)
