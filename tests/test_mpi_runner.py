# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the MPI backend refuses before any rank is started

"""What the MPI backend refuses before any rank is started, and a host without ``mpi4py``.

The runs on real ranks are in ``tests/test_mpi_runner_real.py``.
"""

from __future__ import annotations

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest

from sc_neurocore.network import (
    Network,
    Population,
    Projection,
    SpikeMonitor,
    StateMonitor,
    StepCurrent,
)
from tests.mpi_ranks import RUN_ON_MPI
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


def test_without_mpi4py_the_package_loads_and_the_backend_says_what_is_missing(
    tmp_path: Path,
) -> None:
    """The refusal names the package to install, and the driver stays on one rank."""
    python = reduced_interpreter(tmp_path / "environment", withheld=["mpi4py"])
    assert run_in_reduced_interpreter(python, RUN_ON_MPI) == {
        "has_mpi": False,
        "driver_ranks": 1,
        "driver_warning": ["mpi4py not found. Distributed computing disabled. Install 'mpi4py'."],
        "error": "mpi4py is required for MPI backend: pip install mpi4py",
        "cause": "ModuleNotFoundError",
    }


def test_an_mpi4py_that_does_not_load_is_not_called_missing(tmp_path: Path) -> None:
    """Its native module is damaged here, as after an update of the MPI library it was built for."""
    environment = tmp_path / "environment"
    python = reduced_interpreter(environment, withheld=["mpi4py"])
    (site_packages,) = environment.glob("lib/python*/site-packages")
    (site_packages / "mpi4py").mkdir()
    (site_packages / "mpi4py" / "__init__.py").touch()
    (site_packages / "mpi4py" / f"MPI{EXTENSION_SUFFIXES[0]}").touch()
    assert run_in_reduced_interpreter(python, RUN_ON_MPI) == {
        "has_mpi": False,
        "driver_ranks": 1,
        "driver_warning": [
            "mpi4py finds no MPI library. Distributed computing disabled. "
            "Install Open MPI, MPICH or another MPI."
        ],
        "error": (
            "mpi4py is installed but finds no MPI library: install Open MPI, MPICH or another MPI"
        ),
        "cause": "ImportError",
    }


def _make_network() -> Network:
    """Build a minimal 2-population network for testing."""
    pop_a = Population("LapicqueNeuron", 4, label="A")
    pop_b = Population("LapicqueNeuron", 3, label="B")
    proj = Projection(pop_a, pop_b, weight=1.0, probability=0.5)
    mon = SpikeMonitor(pop_a, label="A_spikes")
    return Network(pop_a, pop_b, proj, mon, seed=42)


def test_run_mpi_raises_on_spike_gating() -> None:
    """Network.run(backend='mpi', spike_gating=True) must refuse — MPIRunner does not honour the flag."""
    net = _make_network()
    with pytest.raises(
        NotImplementedError, match="spike_gating is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi", spike_gating=True)


def test_run_mpi_raises_on_fim_lambda() -> None:
    """Network.run(backend='mpi') must refuse when fim_lambda > 0 — MPIRunner does not call _apply_fim."""
    pop = Population("LapicqueNeuron", 4, label="A")
    proj = Projection(pop, pop, weight=1.0, probability=0.5)
    net = Network(pop, proj, seed=42, fim_lambda=0.5)
    with pytest.raises(
        NotImplementedError, match="fim_lambda > 0 .* is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_run_mpi_raises_on_embedded_stimuli_before_mpi_import() -> None:
    """MPI backend must fail closed when stimuli would otherwise be ignored."""
    pop = Population("LapicqueNeuron", 4, label="A")
    stim = StepCurrent(onset=0, offset=5, amplitude=1.0)
    stim.target = pop
    net = Network(pop, stim, seed=42)

    with pytest.raises(
        NotImplementedError, match="embedded stimuli are not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_run_mpi_raises_on_state_monitors_before_mpi_import() -> None:
    """MPI backend must fail closed when state traces would otherwise be dropped."""
    pop = Population("LapicqueNeuron", 4, label="A")
    mon = StateMonitor(pop, variables=["v"])
    net = Network(pop, mon, seed=42)

    with pytest.raises(
        NotImplementedError, match="state monitors are not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_run_mpi_raises_on_plasticity_before_mpi_import() -> None:
    """MPI backend must fail closed when plasticity updates would otherwise be skipped."""
    pop = Population("LapicqueNeuron", 4, label="A")
    proj = Projection(pop, pop, weight=1.0, probability=0.5, plasticity="stdp")
    net = Network(pop, proj, seed=42)

    with pytest.raises(
        NotImplementedError, match="synaptic plasticity is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")
