# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — MPI distributed simulation runner for billion-neuron scale

"""MPI-distributed network simulation.

Every rank builds the whole network and steps a part of its populations. The
spikes of a step reach all ranks through ``MPI_Allgatherv`` before the next one.
After the run every rank holds the state of all populations and projections, so
the network can be read, or continued on any backend, on every rank.

The module loads without ``mpi4py`` and without an MPI library; only
constructing an :class:`MPIRunner` needs them.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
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

from .population import Population
from .population_transfer import PopulationTransfer
from .rust_dispatch import network_divergences, neuron_vector

if TYPE_CHECKING:
    from .network import Network


def _require_mpi() -> None:
    if _WHY_NO_MPI is None:
        return
    if isinstance(_WHY_NO_MPI, ModuleNotFoundError):
        raise RuntimeError(
            "mpi4py is required for MPI backend: pip install mpi4py"
        ) from _WHY_NO_MPI
    raise RuntimeError(
        "mpi4py is installed but finds no MPI library: install Open MPI, MPICH or another MPI"
    ) from _WHY_NO_MPI


def _failure_of(step: Callable[[], object]) -> BaseException | None:
    """Run ``step`` and return what it raised, so that this rank can tell the others before it raises that."""
    try:
        step()
    except BaseException as error:
        return error
    return None


def _get_rust_engine() -> Any:
    from .network import _get_rust_engine as get_network_rust_engine

    return get_network_rust_engine()


def _rust_supports_model(engine: Any, model_name: str) -> bool:
    from .network import _rust_supports_model as network_rust_supports_model

    return network_rust_supports_model(engine, model_name)


class MPIRunner:
    """MPI-distributed network simulation.

    Populations are dealt to the ranks in turn. Each rank steps only its own;
    the spikes travel via ``MPI_Allgatherv`` every timestep.

    A rank steps its populations through the Rust engine's ``step_population``
    when the extension is importable, supports every model of the rank and
    would build exactly these neurons. Otherwise it uses
    ``Population.step_all``. What the runner cannot carry (``spike_gating``,
    ``fim_lambda``, embedded stimuli, state monitors, plasticity) is refused by
    ``Network.run(backend="mpi")``, which gives the refusal to the runner: a rank
    that refused on its own would leave the others waiting for it.

    A :class:`RuntimeError` says that ``mpi4py`` or an MPI library is missing, and a
    :class:`~sc_neurocore.network.population_transfer.StateCannotTravel` that a neuron
    holds state that cannot be sent to the other ranks. If only some ranks have such a
    neuron, the others raise a :class:`RuntimeError` that names one of them.

    Parameters
    ----------
    network : Network
        The network, built alike on every rank.
    refusal : Exception | None, default=None
        Why this rank does not run the network. It is raised here, and the other
        ranks raise a :class:`RuntimeError` that names this one.
    """

    def __init__(self, network: Network, refusal: Exception | None = None) -> None:
        _require_mpi()
        self.comm = MPI.COMM_WORLD
        self.rank: int = self.comm.Get_rank()
        self.size: int = self.comm.Get_size()
        self.network = network

        self._populations: list[Population] = network.populations
        self._index_of = {id(p): i for i, p in enumerate(self._populations)}
        self._local_indices = [
            i for i in range(len(self._populations)) if self._owner_of(i) == self.rank
        ]
        # One rank delivers a projection: the one that steps its target, or the first
        # where the target is no population of the network and only the delay moves on.
        self._projection_owners = [
            (self._owner_of(self._index_of.get(id(projection.target), 0)), projection)
            for projection in network.projections
        ]
        self._transfers: list[PopulationTransfer] = []
        self._rust_runner: Any | None = None
        self._rust_local_pop_indices: dict[int, int] = {}
        failure: BaseException | None = refusal
        if failure is None:
            try:
                if self.size > 1:
                    self._transfers = [PopulationTransfer(p, MPI.pickle) for p in self._populations]
                self._initialize_rust_dispatch()
            except BaseException as error:
                failure = error
        self._agree(0, failure)

    def _owner_of(self, index: int) -> int:
        """Return the rank that steps a population: they are dealt out in turn."""
        return index % self.size

    def _initialize_rust_dispatch(self) -> None:
        """Prepare a rank-local Rust runner when the installed engine supports it.

        The rank-local runner is built from model names and neuron counts, so
        it can only stand in for populations whose neurons are exactly what
        those names construct. A rank holding a population built with
        parameters, one whose neurons carry derived seeds, or one whose
        neurons have already moved keeps the Python path for that rank rather
        than stepping default neurons under the caller's parameters.
        """
        engine = _get_rust_engine()
        local = [self._populations[index] for index in self._local_indices]
        if (
            not local
            or not hasattr(engine, "step_population")
            or not all(_rust_supports_model(engine, population.model_name) for population in local)
            or network_divergences(local)
        ):
            return
        runner = engine()
        for index, population in zip(self._local_indices, local, strict=True):
            self._rust_local_pop_indices[index] = int(
                runner.add_population(population.model_name, population.n)
            )
        self._rust_runner = runner

    def _agree(self, count: int, failure: BaseException | None) -> np.ndarray[Any, Any]:
        """Tell all ranks how many bytes this one sends, or that it has failed.

        A rank that left the run on its own would leave the others waiting for
        it for ever. So it takes part in the next exchange, reports itself there,
        and all ranks leave together. That holds for an exception that would end the
        program as well.

        Parameters
        ----------
        count : int
            How many bytes this rank is about to send.
        failure : BaseException | None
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

    def _packed(self, local_spikes: dict[int, np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        """Return the spike vectors of this rank as (pop_index, n_neurons, spike_data...).

        Parameters
        ----------
        local_spikes : dict[int, np.ndarray[Any, Any]]
            The spikes of this rank's populations by population index.

        Returns
        -------
        np.ndarray[Any, Any]
            The bytes this rank sends.

        Raises
        ------
        ValueError
            If a population gave spikes that do not fit into a byte each.
        """
        chunks = [np.empty(0, dtype=np.int8)]
        for idx, spikes in local_spikes.items():
            population = self._populations[idx]
            name = f"the spikes of population {population.label!r}"
            given = neuron_vector(spikes, population.n, name)
            with np.errstate(invalid="ignore"):
                sent = given.astype(np.int8)
            if not np.array_equal(sent, given):
                raise ValueError(
                    f"{name} are not whole numbers from -128 to 127, "
                    "which is what the ranks exchange; use backend='python'"
                )
            chunks += [np.array([idx, population.n], dtype=np.int32).view(np.int8), sent]
        return np.concatenate(chunks)

    def _exchange_spikes(
        self, send_buf: np.ndarray[Any, Any], failure: BaseException | None
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Bring the spikes of every population to every rank.

        Parameters
        ----------
        send_buf : np.ndarray[Any, Any]
            What :meth:`_packed` returned for the populations of this rank.
        failure : BaseException | None
            What stopped this rank in this step, or None.

        Returns
        -------
        dict[int, np.ndarray[Any, Any]]
            The spikes of all populations by population index.
        """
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
        self, currents: dict[int, np.ndarray[Any, Any]]
    ) -> dict[int, np.ndarray[Any, Any]]:
        """Step only this rank's populations and return their spikes by population index."""
        local_spikes: dict[int, np.ndarray[Any, Any]] = {}
        for idx, vector in currents.items():
            pop = self._populations[idx]
            if self._rust_runner is None:
                local_spikes[idx] = pop.step_all(vector)
                continue
            result = self._rust_runner.step_population(
                self._rust_local_pop_indices[idx], neuron_vector(vector, pop.n, "the currents")
            )
            pop.set_voltages(neuron_vector(result["voltages"], pop.n, "the voltages"))
            local_spikes[idx] = result["spikes"]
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

    def _share_state(self, failure: BaseException | None) -> None:
        """Bring the state of every population and every delay to every rank."""
        packed: dict[int, bytes] = {}
        if failure is None:
            failure = _failure_of(lambda: packed.update(self._pack_own_populations()))
        self._agree(0, failure)
        for index, transfer in enumerate(self._transfers):
            owner = self._owner_of(index)
            data = self.comm.bcast(packed.get(index), root=owner)
            if owner != self.rank and failure is None:
                failure = _failure_of(partial(transfer.unpack, data))
        for owner, projection in self._projection_owners:
            state = self.comm.bcast(projection.delay_state(), root=owner)
            if failure is None:
                failure = _failure_of(partial(projection.restore_delay_state, state))
        self._agree(0, failure)

    def _pack_own_populations(self) -> dict[int, bytes]:
        """Return the state of each population that this rank steps, by its place in the network."""
        return {
            index: transfer.pack()
            for index, transfer in enumerate(self._transfers)
            if self._owner_of(index) == self.rank
        }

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

        An error on one rank ends the run on all of them at the next exchange:
        that rank raises its error, the others a ``RuntimeError`` naming the rank.

        A model that draws from the process-wide NumPy generator gets a stream of
        the network's seed for each rank. A later run of the same network goes on
        with it, and the caller's own generator state is put back afterwards.

        Parameters
        ----------
        n_steps : int
            How many steps to run.
        dt : float, default=0.001
            Length of a step in seconds, for the rate monitors.
        start_step : int, default=0
            Index of the first step in the monitors.
        carried_spikes : dict[int, np.ndarray[Any, Any]] | None, default=None
            Spikes of the step before by population index, which the first step
            delivers. None for a network that has not run.

        Returns
        -------
        dict[int, np.ndarray[Any, Any]]
            The spikes of the last step by population index, the same on every rank.
        """
        spikes = {i: np.zeros(p.n, dtype=np.int8) for i, p in enumerate(self._populations)}
        spikes.update(carried_spikes or {})
        callers_draws = np.random.get_state()
        np.random.set_state(self.network.rank_draws or self._own_draws())
        failure: BaseException | None = None
        try:
            for step in range(start_step, start_step + n_steps):
                send_buf = np.empty(0, dtype=np.int8)
                if failure is None:
                    try:
                        send_buf = self._packed(self._step_local(self._currents(spikes)))
                    except BaseException as error:
                        failure = error
                spikes = self._exchange_spikes(send_buf, failure)
                try:
                    self._record(spikes, step, dt)
                except BaseException as error:
                    failure = error
            self._share_state(failure)
        finally:
            self.network.rank_draws = np.random.get_state()
            np.random.set_state(callers_draws)
        return spikes
