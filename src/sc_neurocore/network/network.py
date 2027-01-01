# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Network: main simulation orchestrator

"""Network: main simulation orchestrator for populations, projections, and monitors."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from ._spike_capture import SpikeCapture
from .population import Population
from .rust_dispatch import network_divergences, projection_divergences
from .projection import Projection
from .monitor import SpikeMonitor, StateMonitor, RateMonitor
from .step_observer import CurrentObserver, StepObserver
from .stimulus import TimedArray, PoissonInput, StepCurrent

_RUST_ENGINE: Any = None


def _load_network_runner_class() -> Any:
    try:
        from sc_neurocore_engine.network import get_network_runner_class
    except ImportError:
        try:
            from sc_neurocore_engine import NetworkRunner
        except (AttributeError, ImportError) as exc:
            raise ImportError("sc_neurocore_engine NetworkRunner is unavailable") from exc
        return NetworkRunner
    return get_network_runner_class()


def _get_rust_engine() -> Any:
    global _RUST_ENGINE
    if _RUST_ENGINE is None:
        try:
            _RUST_ENGINE = _load_network_runner_class()
        except ImportError:
            _RUST_ENGINE = False
    return _RUST_ENGINE


def _rust_supports_model(engine: Any, model_name: str) -> bool:
    """Return whether the runner class of the engine builds a model, also without the suffix of its Python name."""
    supported = engine.supported_models()
    if model_name in supported:
        return True
    return model_name.endswith("Neuron") and model_name[:-6] in supported


class Network:
    """Declarative network: collects objects, runs the simulation loop."""

    def __init__(self, *objects: Any, seed: int = 42, fim_lambda: float = 0.0) -> None:
        self.populations: list[Population] = []
        self.projections: list[Projection] = []
        self.spike_monitors: list[SpikeMonitor] = []
        self.state_monitors: list[StateMonitor] = []
        self.rate_monitors: list[RateMonitor] = []
        self.stimuli: list[TimedArray | PoissonInput | StepCurrent] = []
        self.observers: list[StepObserver] = []
        self.seed = seed
        self.fim_lambda = fim_lambda
        self._spike_gating = False
        # The run clock: a later run continues the step index of the earlier ones,
        # at the same dt, and delivers the spikes of the last step through the
        # projections as a single longer run would.
        self._elapsed_steps = 0
        self._clock_dt: float | None = None
        self._spike_captures: dict[SpikeMonitor, SpikeCapture] = {}
        self._last_spikes: dict[int, np.ndarray[Any, Any]] = {}
        #: Where this rank's draws from the process-wide NumPy generator have got to in
        #: the MPI runs of this network; None before the first one.
        self.rank_draws: dict[str, Any] | tuple[Any, ...] | None = None
        for obj in objects:
            self.add(obj)

    def add(self, obj: Any) -> None:
        """Register a simulation object by type."""
        if isinstance(obj, Population):
            self.populations.append(obj)
        elif isinstance(obj, Projection):
            self.projections.append(obj)
        elif isinstance(obj, SpikeMonitor):
            self.spike_monitors.append(obj)
        elif isinstance(obj, StateMonitor):
            self.state_monitors.append(obj)
        elif isinstance(obj, RateMonitor):
            self.rate_monitors.append(obj)
        elif isinstance(obj, (TimedArray, PoissonInput, StepCurrent)):
            self.stimuli.append(obj)
        elif isinstance(obj, StepObserver):
            self.observers.append(obj)
        else:
            raise TypeError(f"Unknown object type: {type(obj).__name__}")

    @property
    def elapsed_steps(self) -> int:
        """Number of timesteps the network has run."""
        return self._elapsed_steps

    @property
    def clock_dt(self) -> float | None:
        """Timestep the network runs at, in seconds; ``None`` before its first run."""
        return self._clock_dt

    def last_spikes(self, population: Population) -> np.ndarray[Any, Any]:
        """Return the spikes of a population's last timestep, which the next one delivers.

        Parameters
        ----------
        population : Population
            A population of this network.

        Returns
        -------
        np.ndarray[Any, Any]
            A copy with one 0 or 1 for each neuron; all 0 before the first run.

        Raises
        ------
        ValueError
            The population is not in this network.
        """
        if not any(known is population for known in self.populations):
            raise ValueError(f"population {population.label!r} is not in this network")
        spikes = self._last_spikes.get(id(population))
        return np.zeros(population.n, dtype=np.int8) if spikes is None else spikes.copy()

    def continue_from(
        self, elapsed_steps: int, dt: float, last_spikes: dict[Population, np.ndarray[Any, Any]]
    ) -> None:
        """Take over the clock and the undelivered spikes of a network that ran earlier.

        The states of the neurons and the synapses are not part of this; the caller restores them.
        Monitors keep what they have, which in a new network is nothing.

        Parameters
        ----------
        elapsed_steps : int
            Timesteps the earlier network ran; at least one.
        dt : float
            Its timestep in seconds.
        last_spikes : dict[Population, np.ndarray[Any, Any]]
            What :meth:`last_spikes` returned for each population.

        Raises
        ------
        ValueError
            This network has run already, there was no step, or the spikes do not match the
            populations.
        """
        if self._elapsed_steps:
            raise ValueError(f"this network has run {self._elapsed_steps} steps of its own")
        if elapsed_steps < 1 or not dt > 0.0:
            raise ValueError(f"no run to continue: {elapsed_steps} steps at dt={dt}")
        if {id(pop) for pop in last_spikes} != {id(pop) for pop in self.populations}:
            raise ValueError("last_spikes needs exactly the populations of this network")
        for pop, spikes in last_spikes.items():
            if spikes.shape != (pop.n,) or not np.isin(spikes, (0, 1)).all():
                raise ValueError(f"population {pop.label!r} needs {pop.n} spikes of 0 or 1")
        self._last_spikes = {id(pop): s.astype(np.int8) for pop, s in last_spikes.items()}
        self._elapsed_steps = elapsed_steps
        self._clock_dt = dt

    def _can_use_rust(self) -> bool:
        """Return whether this network can preserve semantics on the Rust backend."""
        if self._rust_incompatibilities():
            return False
        engine = _get_rust_engine()
        if engine is False:
            return False
        return all(_rust_supports_model(engine, pop.model_name) for pop in self.populations)

    def _rust_incompatibilities(self) -> list[str]:
        """List what the Rust backend would silently skip or silently replace.

        Two different failures share this list. Python-only *dynamics* the Rust
        loop does not implement, and populations the Rust bridge cannot
        construct: it receives only a model name and a count, so a population
        built with parameters, one whose neurons carry derived seeds, or one
        whose neurons have already moved would be replaced by default neurons
        while every Python object went on reporting the caller's values.
        """
        incompatible: list[str] = []
        if any(np.any(spikes) for spikes in self._last_spikes.values()):
            incompatible.append("spikes of the previous run's last step still to deliver")
        if any(projection.has_pending for projection in self.projections):
            incompatible.append("delayed current of the previous run still in flight")
        if self.stimuli:
            # The runner has no stimulus input: StepCurrent, TimedArray and
            # PoissonInput would be dropped and the run would equal no input.
            names = sorted({type(stim).__name__ for stim in self.stimuli})
            incompatible.append(f"embedded stimuli ({', '.join(names)})")
        if self._spike_gating:
            incompatible.append("spike_gating")
        if self.fim_lambda > 0:
            incompatible.append("fim_lambda")
        if self.state_monitors:
            incompatible.append("StateMonitor")
        if self.rate_monitors:
            incompatible.append("RateMonitor")
        if self.observers:
            names = sorted({type(observer).__name__ for observer in self.observers})
            incompatible.append(f"step observers ({', '.join(names)})")
        incompatible.extend(network_divergences(self.populations))
        incompatible.extend(projection_divergences(self.projections))
        return incompatible

    def _raise_for_rust_incompatibilities(self) -> None:
        """Fail fast when a caller forces Rust for semantics it cannot carry."""
        incompatible = self._rust_incompatibilities()
        if incompatible:
            names = "; ".join(incompatible)
            raise NotImplementedError(
                f"Rust backend does not support {names}; use backend='python' or backend='auto'"
            )

    def run(
        self,
        duration: float,
        dt: float = 0.001,
        progress: bool = False,
        backend: str = "auto",
        spike_gating: bool = False,
    ) -> None:
        """Run the simulation for *duration* seconds at timestep *dt*.

        A later call continues this one: monitors record the step index from
        where the previous run stopped, the spikes of its last step are
        delivered on the next step, and another *dt* is refused.

        *backend* selects execution: ``'auto'`` picks Rust when available
        and all models are supported, ``'rust'`` forces the Rust backend
        (raises if unavailable), ``'python'`` forces pure-Python,
        ``'mpi'`` runs MPI-distributed (requires mpi4py); afterwards every rank
        holds all populations, and rank 0 the monitors.

        *spike_gating*: skip a neuron only where skipping and stepping it are
        the same thing: its input is exactly zero, its model declares a pure
        step (the catalogue models, or ``quiescence_pure = True``), and its
        whole state equals the state the model's zero-input step was measured
        to leave unchanged. Compute then tends to the active neuron count
        without changing the run. Python backend only.

        The Rust backend preserves spike events and final population voltages.
        Per-step traces from ``StateMonitor`` and ``RateMonitor``, step
        observers, FIM feedback, and ``spike_gating`` remain Python-only; ``'auto'`` falls
        back to Python for those cases and forced ``'rust'`` raises.

        The same applies to what the Rust bridge cannot be *told*. It receives
        a model name and a neuron count, so it builds default neurons: a
        population constructed with parameters, one whose neurons carry
        independently derived seeds, or one whose neurons have already moved
        cannot be reproduced there. ``'auto'`` runs those in Python and forced
        ``'rust'`` raises, naming the population and the attributes, rather
        than returning a run of the defaults under the caller's parameters.
        It returns only voltages, so a model with state besides ``v`` (AdEx's
        ``w``) is refused, as are names that mean another model in the engine:
        ``LapicqueNeuron``, ``PerfectIntegratorNeuron``, ``QuadraticIFNeuron``
        and ``TrueNorthNeuron``. It has no stimulus input, and takes a
        projection's CSR arrays with one uniform delay, so embedded stimuli,
        per-synapse delays, ``weight_threshold`` and plasticity are refused too.

        Every backend raises ``ValueError`` for an input or a projection of a
        population that is not in this network, and for a ``PoissonInput`` with
        more channels than its target has neurons.
        """
        if self._elapsed_steps and dt != self._clock_dt:
            raise ValueError(
                f"this network has run {self._elapsed_steps} steps at dt={self._clock_dt}; "
                f"continuing at dt={dt} would break its time index. Build a new Network "
                "for another dt"
            )
        self._refuse_unconnected_parts()
        self._spike_gating = spike_gating
        start_step = self._elapsed_steps
        event_starts = {
            monitor: (monitor.count, monitor._source_revision) for monitor in self.spike_monitors
        }
        mpi_rank = None
        if backend == "mpi":
            mpi_rank = self._run_mpi(duration, dt)
        elif backend == "rust":
            self._raise_for_rust_incompatibilities()
            self._run_rust(duration, dt)
        elif backend == "auto" and self._can_use_rust():
            self._run_rust(duration, dt)
        else:
            self._run_python(duration, dt, progress)
        self._elapsed_steps += int(round(duration / dt))
        self._clock_dt = dt
        monitored_populations = {id(pop) for pop in self.populations}
        for sp_mon in self.spike_monitors:
            if id(sp_mon.population) in monitored_populations:
                sp_mon.advance_to(self._elapsed_steps)
        if self._elapsed_steps > start_step and mpi_rank in (None, 0):
            for monitor, before in event_starts.items():
                if id(monitor.population) in monitored_populations:
                    self._remember_spike_capture(monitor, start_step, before, dt, mpi_rank)

    def _refuse_unconnected_parts(self) -> None:
        """Refuse inputs and projections that would act on no neuron of this network."""
        known = {id(population) for population in self.populations}
        for stimulus in self.stimuli:
            target = self._target_of(stimulus)
            name = type(stimulus).__name__
            if target is None:
                raise ValueError(f"{name} has no population to act on")
            if id(target) not in known:
                raise ValueError(
                    f"{name} acts on population {target.label!r}, which is not in this network"
                )
            if isinstance(stimulus, PoissonInput) and stimulus.n > target.n:
                raise ValueError(
                    f"PoissonInput has {stimulus.n} channels for the {target.n} neurons of "
                    f"population {target.label!r}"
                )
        for projection in self.projections:
            for role, population in (("source", projection.source), ("target", projection.target)):
                if id(population) not in known:
                    raise ValueError(
                        f"the {role} of a projection, population {population.label!r}, "
                        "is not in this network"
                    )

    def _target_of(self, stimulus: TimedArray | PoissonInput | StepCurrent) -> Population | None:
        """Give the population an input acts on, the first one when it names none."""
        if stimulus.target is None and self.populations:
            return self.populations[0]
        return stimulus.target

    def _remember_spike_capture(
        self,
        monitor: SpikeMonitor,
        start_step: int,
        before: tuple[int, int],
        dt: float,
        mpi_rank: int | None,
    ) -> None:
        """Keep the captured interval of a monitor whose source stayed the same.

        Parameters
        ----------
        monitor : SpikeMonitor
            Monitor of a population of this network.
        start_step : int
            Step at which the run started.
        before : tuple[int, int]
            Event count and source revision of the monitor before the run.
        dt : float
            Step length in seconds.
        mpi_rank : int | None
            Rank that gathered the events, or None without MPI.
        """
        event_start, revision = before
        # A step observer can switch sources and switch back within one run.
        if monitor._source_revision != revision:
            return
        capture = SpikeCapture(
            start_step,
            self._elapsed_steps,
            event_start,
            monitor.count,
            float(dt),
            monitor.population.n,
            self.seed,
            mpi_rank,
            monitor._source_revision,
        )
        previous = self._spike_captures.get(monitor)
        self._spike_captures[monitor] = previous.extend(capture) if previous else capture

    def _mpi_refusal(self) -> Exception | None:
        """Return why the MPI backend does not run this network, or None when it does.

        ``MPIRunner`` does not carry these features, so a run would give wrong results
        without a word.

        Returns
        -------
        Exception | None
            The refusal, for the runner to raise once every rank knows of it.
        """
        if self.observers:
            return ValueError("backend='mpi' returns no single steps; step observers need 'python'")
        if self._spike_gating:
            return NotImplementedError(
                "spike_gating is not supported by the MPI backend; "
                "use backend='python' or rebuild without spike_gating"
            )
        if self.fim_lambda > 0:
            return NotImplementedError(
                "fim_lambda > 0 (FIM feedback) is not supported by the MPI backend; "
                "use backend='python'"
            )
        if self.stimuli:
            return NotImplementedError(
                "embedded stimuli are not supported by the MPI backend; "
                "use backend='python' or provide rank-local currents externally"
            )
        if self.state_monitors:
            return NotImplementedError(
                "state monitors are not supported by the MPI backend; use backend='python'"
            )
        if any(proj.plasticity for proj in self.projections):
            return NotImplementedError(
                "synaptic plasticity is not supported by the MPI backend; use backend='python'"
            )
        return None

    def _run_mpi(self, duration: float, dt: float) -> int | None:
        from .mpi_runner import HAS_MPI, MPIRunner

        refusal = self._mpi_refusal()
        if refusal is not None and not HAS_MPI:
            raise refusal
        n_steps = int(round(duration / dt))
        runner = MPIRunner(self, refusal)
        index = {id(pop): i for i, pop in enumerate(self.populations)}
        carried = {index[pid]: s for pid, s in self._last_spikes.items() if pid in index}
        final = runner.run(n_steps, dt, start_step=self._elapsed_steps, carried_spikes=carried)
        self._last_spikes = {id(self.populations[i]): s for i, s in final.items()}
        return runner.rank if self.spike_monitors else None

    def _run_rust(self, duration: float, dt: float) -> None:
        self._raise_for_rust_incompatibilities()
        engine_cls = _get_rust_engine()
        if engine_cls is False:
            raise RuntimeError("Rust engine not available")

        runner = engine_cls()
        pop_indices = {}
        for pop in self.populations:
            idx = runner.add_population(pop.model_name, pop.n)
            pop_indices[id(pop)] = idx

        for proj in self.projections:
            src_idx = pop_indices[id(proj.source)]
            tgt_idx = pop_indices[id(proj.target)]
            runner.add_projection(
                src_idx,
                tgt_idx,
                proj.indptr.tolist(),
                proj.indices.tolist(),
                proj.data.tolist(),
                proj.max_delay,
            )

        n_steps = int(round(duration / dt))
        results = runner.run(n_steps)

        for i, pop in enumerate(self.populations):
            # Sync voltages back from Rust
            if "voltages" in results and i < len(results["voltages"]):
                rust_v = results["voltages"][i]
                if len(rust_v) == pop.n:
                    pop.set_voltages(rust_v)

            # Decode spike events (u64: neuron_id << 32 | timestep)
            spike_arr = results["spike_data"][i]
            for mon in self.spike_monitors:
                if mon.population is pop:
                    for packed in spike_arr:
                        nid = int(packed >> 32)
                        t = int(packed & 0xFFFFFFFF)
                        mon.record_event(nid, self._elapsed_steps + t)
            # The last step's spikes, for a later run's first projection step.
            self._last_spikes[id(pop)] = self._spikes_of_steps(pop, spike_arr, n_steps - 1, 1)[0]

        # The engine keeps the spikes it has not delivered yet. A later run finds them in the
        # delay of the projection, so the last steps go through it once more.
        for proj in self.projections:
            spike_arr = results["spike_data"][pop_indices[id(proj.source)]]
            under_way = min(proj.max_delay, n_steps)
            first = n_steps - under_way - 1
            for spikes in self._spikes_of_steps(proj.source, spike_arr, first, under_way):
                proj.propagate(spikes)

    @staticmethod
    def _spikes_of_steps(
        pop: Population, packed: np.ndarray[Any, Any], first: int, steps: int
    ) -> np.ndarray[Any, Any]:
        """Return the spikes of consecutive steps out of a population's packed events.

        Parameters
        ----------
        pop : Population
            The population that spiked.
        packed : np.ndarray[Any, Any]
            Its events, each ``neuron << 32 | step``.
        first : int
            First step wanted; -1 is the step before the run, which has no spikes.
        steps : int
            How many steps are wanted.

        Returns
        -------
        np.ndarray[Any, Any]
            One row of 0 and 1 per step.
        """
        spikes = np.zeros((steps, pop.n), dtype=np.int8)
        rows = (packed & 0xFFFFFFFF).astype(np.int64) - first
        wanted = (rows >= 0) & (rows < steps)
        spikes[rows[wanted], (packed[wanted] >> 32).astype(np.int64)] = 1
        return spikes

    def _run_python(self, duration: float, dt: float, progress: bool = False) -> None:
        self._rng = np.random.default_rng(self.seed)
        n_steps = int(round(duration / dt))

        pop_to_currents = {id(p): np.zeros(p.n, dtype=np.float64) for p in self.populations}
        last_spikes = {
            id(p): self._last_spikes.get(id(p), np.zeros(p.n, dtype=np.int8)).copy()
            for p in self.populations
        }
        report_interval = max(1, n_steps // 10) if progress else 0
        start = self._elapsed_steps

        for step in range(n_steps):
            t = start + step
            if report_interval and step % report_interval == 0:
                pct = int(100 * step / n_steps)
                sys.stdout.write(f"\r[{pct:3d}%] step {step}/{n_steps}")
                sys.stdout.flush()

            for pid in pop_to_currents:
                pop_to_currents[pid][:] = 0.0

            self._apply_stimuli(pop_to_currents, t, dt)
            self._apply_projections(pop_to_currents, last_spikes)
            self._show_currents(pop_to_currents)

            for pop in self.populations:
                pid = id(pop)
                spikes = pop.step_all(pop_to_currents[pid], spike_gating=self._spike_gating)
                last_spikes[pid] = spikes
                self._record(pop, spikes, t, dt)

            self._update_plasticity(last_spikes)
            if self.fim_lambda > 0:
                self._apply_fim(last_spikes)
            if self.observers:
                emitted = {pop: last_spikes[id(pop)] for pop in self.populations}
                for observer in self.observers:
                    observer.observe_step(emitted)

        self._last_spikes = last_spikes
        if report_interval:
            sys.stdout.write(f"\r[100%] step {n_steps}/{n_steps}\n")
            sys.stdout.flush()

    def _apply_stimuli(
        self, pop_to_currents: dict[int, np.ndarray[Any, Any]], t: int, dt: float
    ) -> None:
        """Inject stimulus currents into target populations."""
        for stim in self.stimuli:
            pid = id(self._target_of(stim))
            if isinstance(stim, PoissonInput):
                pop_to_currents[pid][: stim.n] += stim.get_current(t, dt=dt)
            elif isinstance(stim, TimedArray):
                pop_to_currents[pid] += stim.get_current(t)
            elif isinstance(stim, StepCurrent):
                pop_to_currents[pid] += stim.get_current(t, dt)

    def _apply_projections(
        self,
        pop_to_currents: dict[int, np.ndarray[Any, Any]],
        last_spikes: dict[int, np.ndarray[Any, Any]],
    ) -> None:
        """Propagate spikes through all projections."""
        for proj in self.projections:
            src_spikes = last_spikes.get(id(proj.source), np.zeros(proj.source.n, dtype=np.int8))
            pop_to_currents[id(proj.target)] += proj.propagate(src_spikes)

    def _show_currents(self, pop_to_currents: dict[int, np.ndarray[Any, Any]]) -> None:
        """Hand the input of a step to the observers that want it."""
        for observer in self.observers:
            if isinstance(observer, CurrentObserver):
                observer.observe_currents(
                    {pop: pop_to_currents[id(pop)] for pop in self.populations}
                )

    def _record(self, pop: Population, spikes: np.ndarray[Any, Any], t: int, dt: float) -> None:
        """Feed spikes/states to all monitors attached to this population."""
        for sp_mon in self.spike_monitors:
            if sp_mon.population is pop:
                sp_mon.record(spikes, t)
        for st_mon in self.state_monitors:
            if st_mon.population is pop:
                st_mon.snapshot(t)
        for rt_mon in self.rate_monitors:
            if rt_mon.population is pop:
                rt_mon.record(spikes, t, dt)

    def _update_plasticity(self, last_spikes: dict[int, np.ndarray[Any, Any]]) -> None:
        """Apply plasticity rules to projections that have them."""
        for proj in self.projections:
            if proj.plasticity:
                src_sp = last_spikes.get(id(proj.source), np.zeros(proj.source.n, dtype=np.int8))
                tgt_sp = last_spikes.get(id(proj.target), np.zeros(proj.target.n, dtype=np.int8))
                proj.update_plasticity(src_sp, tgt_sp)

    def _apply_fim(self, last_spikes: dict[int, np.ndarray[Any, Any]]) -> None:
        """Weaken the connections of neurons that are more active than their population.

        The strength of a connection, the size of its weight, falls by
        ``fim_lambda * (activity - mean) / N`` of its source neuron and grows
        for a neuron below the mean. An inhibitory connection stays inhibitory,
        and no strength falls below zero.

        The idea comes from the Fisher-information feedback of coupled phase
        oscillators in scpn-quantum-control (notebooks 26 to 28). There it acts
        on the phases, here on the weights, which is not the same loop.

        Parameters
        ----------
        last_spikes : dict[int, np.ndarray[Any, Any]]
            Spikes of this step for each population, by the id of the population.
        """
        for proj in self.projections:
            n_src = proj.source.n
            spikes = last_spikes.get(id(proj.source), np.zeros(n_src)).astype(np.float64)
            deviation = np.repeat(spikes - spikes.mean(), np.diff(proj.indptr))
            strength = np.abs(proj.data) - self.fim_lambda * deviation / n_src
            # A weight of -0.0 is an inhibitory connection that has lost its strength.
            proj.data[:] = np.copysign(np.maximum(strength, 0.0), proj.data)

    def to_torch(
        self,
        surrogate_fn: Any | None = None,
    ) -> Any:
        """Build an explicit differentiable bridge without altering NumPy/Rust execution.

        The returned module accepts an input current tensor of shape
        ``(T, batch, input_dim)`` and runs the graph with the same
        previous-spike projection semantics used by the NumPy backend.
        """
        if self.stimuli:
            raise NotImplementedError(
                "Network.to_torch() does not support embedded stimuli; pass input currents "
                "through the returned module instead"
            )
        from ._torch_bridge import NetworkTorchBridge

        if surrogate_fn is None:
            from sc_neurocore.training.surrogate import atan_surrogate_custom_op

            surrogate_fn = atan_surrogate_custom_op

        return NetworkTorchBridge(
            self.populations,
            self.projections,
            surrogate_fn=surrogate_fn,
        )
