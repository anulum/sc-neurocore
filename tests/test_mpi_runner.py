# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for MPI distributed simulation runner

"""Tests for sc_neurocore.network.mpi_runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sc_neurocore.network import Network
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


def _make_network() -> Network:
    """Build a minimal 2-population network for testing."""
    from sc_neurocore.network import Network, Population, Projection, SpikeMonitor

    pop_a = Population("LapicqueNeuron", 4, label="A")
    pop_b = Population("LapicqueNeuron", 3, label="B")
    proj = Projection(pop_a, pop_b, weight=1.0, probability=0.5)
    mon = SpikeMonitor(pop_a, label="A_spikes")
    return Network(pop_a, pop_b, proj, mon, seed=42)


def test_partition_populations() -> None:
    """Round-robin partitioning assigns populations to ranks correctly."""
    net = _make_network()

    comm_mock = MagicMock()
    comm_mock.Get_rank.return_value = 0
    comm_mock.Get_size.return_value = 2

    with (
        patch("sc_neurocore.network.mpi_runner.HAS_MPI", True),
        patch("sc_neurocore.network.mpi_runner.MPI") as mpi_mock,
    ):
        mpi_mock.COMM_WORLD = comm_mock
        from sc_neurocore.network.mpi_runner import MPIRunner

        runner = MPIRunner(net)

    assert runner._local_indices == [0]
    assert runner._rank_of == {0: 0, 1: 1}


def test_single_rank_matches_python() -> None:
    """Single-rank MPI simulation produces same spike count as Python backend."""
    net_py = _make_network()
    net_py.run(0.05, dt=0.001, backend="python")
    py_spikes = sum(m.count for m in net_py.spike_monitors)

    net_mpi = _make_network()

    comm_mock = MagicMock()
    comm_mock.Get_rank.return_value = 0
    comm_mock.Get_size.return_value = 1

    def fake_allgather(send: np.ndarray[Any, Any], recv: np.ndarray[Any, Any]) -> None:
        recv[:] = send

    def fake_allgatherv(send: np.ndarray[Any, Any], recv_info: Any) -> None:
        recv_buf = recv_info[0]
        recv_buf[: len(send)] = send

    comm_mock.Allgather = fake_allgather
    comm_mock.Allgatherv = fake_allgatherv

    with (
        patch("sc_neurocore.network.mpi_runner.HAS_MPI", True),
        patch("sc_neurocore.network.mpi_runner.MPI") as mpi_mock,
    ):
        mpi_mock.COMM_WORLD = comm_mock
        mpi_mock.BYTE = 0
        from sc_neurocore.network.mpi_runner import MPIRunner

        runner = MPIRunner(net_mpi)
        runner.run(50, dt=0.001)

    mpi_spikes = sum(m.count for m in net_mpi.spike_monitors)
    assert mpi_spikes == py_spikes


def test_cross_rank_projection_identification() -> None:
    """Projections spanning rank boundaries are classified as cross-rank."""
    net = _make_network()

    comm_mock = MagicMock()
    comm_mock.Get_rank.return_value = 0
    comm_mock.Get_size.return_value = 2

    with (
        patch("sc_neurocore.network.mpi_runner.HAS_MPI", True),
        patch("sc_neurocore.network.mpi_runner.MPI") as mpi_mock,
    ):
        mpi_mock.COMM_WORLD = comm_mock
        from sc_neurocore.network.mpi_runner import MPIRunner

        runner = MPIRunner(net)

    # pop_a (idx 0) -> rank 0, pop_b (idx 1) -> rank 1
    # Projection A->B crosses rank boundary
    assert len(runner._cross_rank_projs) == 1
    assert len(runner._local_projs) == 0


def test_exchange_spikes_mock() -> None:
    """Spike exchange packs/unpacks correctly in single-rank mode."""
    net = _make_network()

    comm_mock = MagicMock()
    comm_mock.Get_rank.return_value = 0
    comm_mock.Get_size.return_value = 1

    def fake_allgather(send: np.ndarray[Any, Any], recv: np.ndarray[Any, Any]) -> None:
        recv[:] = send

    def fake_allgatherv(send: np.ndarray[Any, Any], recv_info: Any) -> None:
        recv_buf = recv_info[0]
        recv_buf[: len(send)] = send

    comm_mock.Allgather = fake_allgather
    comm_mock.Allgatherv = fake_allgatherv

    with (
        patch("sc_neurocore.network.mpi_runner.HAS_MPI", True),
        patch("sc_neurocore.network.mpi_runner.MPI") as mpi_mock,
    ):
        mpi_mock.COMM_WORLD = comm_mock
        mpi_mock.BYTE = 0
        from sc_neurocore.network.mpi_runner import MPIRunner

        runner = MPIRunner(net)
        spikes = {0: np.array([1, 0, 1, 0], dtype=np.int8), 1: np.array([0, 1, 0], dtype=np.int8)}
        result = runner._exchange_spikes(spikes)

    assert 0 in result
    assert 1 in result
    np.testing.assert_array_equal(result[0], [1, 0, 1, 0])
    np.testing.assert_array_equal(result[1], [0, 1, 0])


def test_run_mpi_raises_on_spike_gating() -> None:
    """Network.run(backend='mpi', spike_gating=True) must refuse — MPIRunner does not honour the flag."""
    net = _make_network()
    with pytest.raises(
        NotImplementedError, match="spike_gating is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi", spike_gating=True)


def test_run_mpi_raises_on_fim_lambda() -> None:
    """Network.run(backend='mpi') must refuse when fim_lambda > 0 — MPIRunner does not call _apply_fim."""
    from sc_neurocore.network import Network, Population, Projection

    pop = Population("LapicqueNeuron", 4, label="A")
    proj = Projection(pop, pop, weight=1.0, probability=0.5)
    net = Network(pop, proj, seed=42, fim_lambda=0.5)
    with pytest.raises(
        NotImplementedError, match="fim_lambda > 0 .* is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_run_mpi_raises_on_embedded_stimuli_before_mpi_import() -> None:
    """MPI backend must fail closed when stimuli would otherwise be ignored."""
    from sc_neurocore.network import Network, Population, StepCurrent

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
    from sc_neurocore.network import Network, Population, StateMonitor

    pop = Population("LapicqueNeuron", 4, label="A")
    mon = StateMonitor(pop, variables=["v"])
    net = Network(pop, mon, seed=42)

    with pytest.raises(
        NotImplementedError, match="state monitors are not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_run_mpi_raises_on_plasticity_before_mpi_import() -> None:
    """MPI backend must fail closed when plasticity updates would otherwise be skipped."""
    from sc_neurocore.network import Network, Population, Projection

    pop = Population("LapicqueNeuron", 4, label="A")
    proj = Projection(pop, pop, weight=1.0, probability=0.5, plasticity="stdp")
    net = Network(pop, proj, seed=42)

    with pytest.raises(
        NotImplementedError, match="synaptic plasticity is not supported by the MPI backend"
    ):
        net.run(0.005, dt=0.001, backend="mpi")


def test_step_local_uses_rust_dispatch_when_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supported local populations should step through the Rust per-rank API."""
    import sc_neurocore.network.mpi_runner as mpimod
    from sc_neurocore.network import Network, Population

    class FakeRustRunner:
        def __init__(self) -> None:
            self.added: list[tuple[str, int]] = []
            self.calls: list[tuple[int, np.ndarray[Any, Any]]] = []

        def add_population(self, model: str, n: int) -> int:
            self.added.append((model, n))
            return len(self.added) - 1

        def step_population(
            self, pop_index: int, currents: np.ndarray[Any, Any]
        ) -> dict[str, np.ndarray[Any, Any]]:
            self.calls.append((pop_index, np.asarray(currents, dtype=np.float64).copy()))
            return {
                "spikes": np.array([1, 0, 1], dtype=np.uint8),
                "voltages": np.array([0.25, 0.5, 0.75], dtype=np.float64),
            }

    rust_instances: list[FakeRustRunner] = []

    def fake_rust_engine() -> FakeRustRunner:
        instance = FakeRustRunner()
        rust_instances.append(instance)
        return instance

    comm_mock = MagicMock()
    comm_mock.Get_rank.return_value = 0
    comm_mock.Get_size.return_value = 1

    pop = Population("SCLapicqueLIFNeuron", 3, label="A")
    net = Network(pop, seed=42)

    def forbidden_python_step(_currents: np.ndarray[Any, Any], spike_gating: bool = False) -> None:
        raise AssertionError("MPIRunner used Python step_all despite available Rust dispatch")

    monkeypatch.setattr(pop, "step_all", forbidden_python_step)

    monkeypatch.setattr(mpimod, "HAS_MPI", True)
    monkeypatch.setattr(mpimod, "MPI", MagicMock(COMM_WORLD=comm_mock))
    monkeypatch.setattr(mpimod, "_get_rust_engine", lambda: fake_rust_engine)
    monkeypatch.setattr(mpimod, "_rust_supports_model", lambda _model: True)

    runner = mpimod.MPIRunner(net)
    currents = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    local_spikes = runner._step_local({0: currents}, {})

    assert runner._rust_dispatch_enabled is True
    assert rust_instances[0].added == [("SCLapicqueLIFNeuron", 3)]
    assert len(rust_instances[0].calls) == 1
    call_pop_index, call_currents = rust_instances[0].calls[0]
    assert call_pop_index == 0
    np.testing.assert_allclose(call_currents, currents)
    np.testing.assert_array_equal(local_spikes[0], np.array([1, 0, 1], dtype=np.int8))
    np.testing.assert_allclose(pop.voltages, np.array([0.25, 0.5, 0.75]))
