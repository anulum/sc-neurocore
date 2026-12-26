# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — MPI distributed simulation runner for billion-neuron scale

"""MPI-distributed network simulation.

Each MPI rank owns a subset of populations. Spikes are exchanged
via ``MPI_Allgatherv`` per timestep. The module loads without ``mpi4py``
and without an MPI library; only constructing an :class:`MPIRunner`
needs them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

MPI: Any
_WHY_NO_MPI: Exception | None

try:
    from mpi4py import MPI as _MPI

    MPI = _MPI
    HAS_MPI = True
    _WHY_NO_MPI = None
except Exception as error:
    # Not only ImportError: a wheel of mpi4py loads the MPI library of the host
    # and raises RuntimeError where there is none.
    MPI = None
    HAS_MPI = False
    _WHY_NO_MPI = error

from .rust_dispatch import network_divergences
from .population import Population

if TYPE_CHECKING:
    from .network import Network


def _require_mpi() -> None:
    if _WHY_NO_MPI is None:
        return
    if isinstance(_WHY_NO_MPI, ImportError):
        raise RuntimeError(
            "mpi4py is required for MPI backend: pip install mpi4py"
        ) from _WHY_NO_MPI
    raise RuntimeError(
        "mpi4py is installed but finds no MPI library: install Open MPI, MPICH or another MPI"
    ) from _WHY_NO_MPI


def _get_rust_engine() -> Any:
    from .network import _get_rust_engine as get_network_rust_engine

    return get_network_rust_engine()


def _rust_supports_model(model_name: str) -> bool:
    from .network import _rust_supports_model as network_rust_supports_model

    return network_rust_supports_model(model_name)


class MPIRunner:
    """MPI-distributed network simulation.

    Partitions populations across MPI ranks via round-robin assignment.
    Each rank steps only its local populations; spikes propagate via
    ``MPI_Allgatherv`` every timestep.

    Each rank steps supported local populations through the Rust engine's
    ``step_population`` API when the extension is importable and every
    local model on the rank is supported. Otherwise the runner falls back
    to ``Population.step_all`` for CPU-only environments. ``spike_gating``
    and ``fim_lambda`` are unsupported by this runner — the
    ``Network._run_mpi`` dispatcher raises ``NotImplementedError`` when
    either is requested with ``backend='mpi'``.
    """

    def __init__(self, network: Network) -> None:
        _require_mpi()
        assert MPI is not None
        self.comm = MPI.COMM_WORLD
        self.rank: int = self.comm.Get_rank()
        self.size: int = self.comm.Get_size()
        self.network = network

        self._populations: list[Population] = network.populations
        self._local_indices: list[int] = []
        self._rank_of: dict[int, int] = {}
        self._partition_populations()

        self._index_of = {id(p): i for i, p in enumerate(self._populations)}
        # One rank delivers a projection: the one that steps its target, or the first
        # where the target is no population of the network and only the delay moves on.
        self._projection_owners = [
            (self._rank_of.get(self._index_of.get(id(projection.target), 0), 0), projection)
            for projection in network.projections
        ]

        self._rust_runner: Any | None = None
        self._rust_local_pop_indices: dict[int, int] = {}
        self._rust_dispatch_enabled = False
        self._initialize_rust_dispatch()

    def _initialize_rust_dispatch(self) -> None:
        """Prepare a rank-local Rust runner when the installed engine supports it.

        The rank-local runner is built from model names and neuron counts, so
        it can only stand in for populations whose neurons are exactly what
        those names construct. A rank holding a population built with
        parameters, one whose neurons carry derived seeds, or one whose
        neurons have already moved keeps the Python path for that rank rather
        than stepping default neurons under the caller's parameters.
        """
        if not self._local_indices:
            return
        if not all(
            _rust_supports_model(self._populations[idx].model_name) for idx in self._local_indices
        ):
            return
        if network_divergences(self._populations[idx] for idx in self._local_indices):
            return
        engine_cls = _get_rust_engine()
        if engine_cls is False:
            return
        runner = engine_cls()
        if not hasattr(runner, "step_population"):
            return
        for global_idx in self._local_indices:
            pop = self._populations[global_idx]
            rust_idx = runner.add_population(pop.model_name, pop.n)
            self._rust_local_pop_indices[global_idx] = int(rust_idx)
        self._rust_runner = runner
        self._rust_dispatch_enabled = True

    def _partition_populations(self) -> None:
        """Round-robin assignment of populations to ranks."""
        for i in range(len(self._populations)):
            owner = i % self.size
            self._rank_of[i] = owner
            if owner == self.rank:
                self._local_indices.append(i)

    def _agree(self, count: int, failure: Exception | None) -> np.ndarray[Any, Any]:
        """Tell all ranks how many bytes this one sends, or that it has failed.

        A rank that left the run on its own would leave the others waiting for
        it for ever. So it takes part in the next exchange, reports itself there,
        and all ranks leave together.

        Parameters
        ----------
        count : int
            How many bytes this rank is about to send.
        failure : Exception | None
            What stopped this rank, or None.

        Returns
        -------
        np.ndarray[Any, Any]
            The byte counts of all ranks.

        Raises
        ------
        failure
            What stopped this rank, if anything did.
        RuntimeError
            If another rank has failed.
        """
        counts = np.empty(self.size, dtype=np.int32)
        self.comm.Allgather(np.array(count if failure is None else -1, dtype=np.int32), counts)
        if failure is not None:
            raise failure
        failed = np.flatnonzero(counts < 0)
        if failed.size:
            raise RuntimeError(
                f"rank {int(failed[0])} stopped this run; the error is reported there"
            )
        return counts

    def _exchange_spikes(
        self, local_spikes: dict[int, np.ndarray[Any, Any]], failure: Exception | None
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Bring the spikes of every population to every rank.

        Each rank sends the spike vectors of its populations packed as
        (pop_index, n_neurons, spike_data...).

        Parameters
        ----------
        local_spikes : dict[int, np.ndarray[Any, Any]]
            The spikes of this rank's populations by population index.
        failure : Exception | None
            What stopped this rank in this step, or None.

        Returns
        -------
        dict[int, np.ndarray[Any, Any]]
            The spikes of all populations by population index.
        """
        chunks = [np.empty(0, dtype=np.int8)]
        for idx, spikes in local_spikes.items():
            chunks.append(np.array([idx, spikes.shape[0]], dtype=np.int32).view(np.int8))
            chunks.append(spikes)
        send_buf = np.concatenate(chunks)
        recv_counts = self._agree(send_buf.shape[0], failure)

        total = int(recv_counts.sum())
        recv_buf = np.empty(total, dtype=np.int8)
        displacements = np.cumsum(recv_counts, dtype=np.int32) - recv_counts
        self.comm.Allgatherv(send_buf, [recv_buf, recv_counts, displacements, MPI.BYTE])

        all_spikes: dict[int, np.ndarray[Any, Any]] = {}
        pos = 0
        while pos < total:
            pop_idx, n = recv_buf[pos : pos + 8].view(np.int32).tolist()
            pos += 8
            all_spikes[pop_idx] = recv_buf[pos : pos + n].copy()
            pos += n
        return all_spikes

    def _currents(
        self, last_spikes: dict[int, np.ndarray[Any, Any]]
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Return the input of this rank's populations from the spikes of the step before.

        The projections are added in the order of the network, as the Python
        backend adds them: the order decides the last bit of a sum.
        """
        currents = {
            idx: np.zeros(self._populations[idx].n, dtype=np.float64) for idx in self._local_indices
        }
        for owner, projection in self._projection_owners:
            if owner != self.rank:
                continue
            source = self._index_of.get(id(projection.source))
            target = self._index_of.get(id(projection.target))
            arriving = projection.propagate(
                np.zeros(projection.source.n, dtype=np.int8)
                if source is None
                else last_spikes[source]
            )
            if target is not None:
                currents[target] += arriving
        return currents

    def _step_local(
        self,
        pop_to_currents: dict[int, np.ndarray[Any, Any]],
        last_spikes: dict[int, np.ndarray[Any, Any]],
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Step only this rank's populations, return local spike dict."""
        local_spikes: dict[int, np.ndarray[Any, Any]] = {}
        for idx in self._local_indices:
            pop = self._populations[idx]
            currents = np.asarray(
                pop_to_currents.get(idx, np.zeros(pop.n, dtype=np.float64)),
                dtype=np.float64,
            )
            if currents.shape != (pop.n,):
                raise ValueError(
                    f"current vector for population {idx} has shape {currents.shape}, "
                    f"expected {(pop.n,)}"
                )
            if self._rust_dispatch_enabled:
                assert self._rust_runner is not None
                result = self._rust_runner.step_population(
                    self._rust_local_pop_indices[idx],
                    np.ascontiguousarray(currents, dtype=np.float64),
                )
                spikes = np.asarray(result["spikes"], dtype=np.int8)
                voltages = np.asarray(result["voltages"], dtype=np.float64)
                if spikes.shape != (pop.n,):
                    raise RuntimeError(
                        f"Rust spike vector for population {idx} has shape {spikes.shape}, "
                        f"expected {(pop.n,)}"
                    )
                if voltages.shape != (pop.n,):
                    raise RuntimeError(
                        f"Rust voltage vector for population {idx} has shape {voltages.shape}, "
                        f"expected {(pop.n,)}"
                    )
                pop.set_voltages(voltages)
                spikes = spikes.copy()
            else:
                spikes = pop.step_all(currents)
            local_spikes[idx] = spikes
        return local_spikes

    def _record(self, spikes: dict[int, np.ndarray[Any, Any]], step: int, dt: float) -> None:
        """Give the spikes of a step to the monitors, which are filled on rank 0 only."""
        if self.rank != 0:
            return
        for monitor in self.network.spike_monitors:
            index = self._index_of.get(id(monitor.population))
            if index is not None:
                monitor.record(spikes[index], step)
        for rate_monitor in self.network.rate_monitors:
            index = self._index_of.get(id(rate_monitor.population))
            if index is not None:
                rate_monitor.record(spikes[index], step, dt)

    def _own_draws(self) -> dict[str, Any] | tuple[Any, ...]:
        """Return the generator state this rank starts with: its own stream of the seed."""
        sequence = np.random.SeedSequence(self.network.seed, spawn_key=(self.rank,))
        return np.random.RandomState(np.random.MT19937(sequence)).get_state()

    def run(
        self,
        n_steps: int,
        dt: float = 0.001,
        start_step: int = 0,
        carried_spikes: dict[int, np.ndarray[Any, Any]] | None = None,
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Run the distributed simulation for *n_steps* timesteps.

        Results are recorded via the network's monitors. Global monitors
        aggregate on rank 0 only. Monitors record steps ``start_step`` to
        ``start_step + n_steps - 1``; ``carried_spikes`` (keyed by population
        index) are the spikes of the step before, which the first step's
        projections deliver. Returns the last step's spikes, keyed the same way.

        An error on one rank ends the run on all of them at the next exchange:
        that rank raises its error, the others a ``RuntimeError`` naming the rank.

        A model that draws from the process-wide NumPy generator gets a stream of
        the network's seed for each rank. A later run of the same network goes on
        with it, and the caller's own generator state is put back afterwards.
        """
        all_spikes: dict[int, np.ndarray[Any, Any]] = {
            i: np.zeros(p.n, dtype=np.int8) for i, p in enumerate(self._populations)
        }
        for index, spikes in (carried_spikes or {}).items():
            all_spikes[index] = np.asarray(spikes, dtype=np.int8).copy()

        callers_draws = np.random.get_state()
        np.random.set_state(self.network.rank_draws or self._own_draws())
        failure: Exception | None = None
        try:
            for step in range(start_step, start_step + n_steps):
                local_spikes: dict[int, np.ndarray[Any, Any]] = {}
                if failure is None:
                    try:
                        local_spikes = self._step_local(self._currents(all_spikes), all_spikes)
                    except Exception as error:
                        failure = error
                all_spikes = self._exchange_spikes(local_spikes, failure)
                try:
                    self._record(all_spikes, step, dt)
                except Exception as error:
                    failure = error
            self._agree(0, failure)
        finally:
            self.network.rank_draws = np.random.get_state()
            np.random.set_state(callers_draws)
        return all_spikes
