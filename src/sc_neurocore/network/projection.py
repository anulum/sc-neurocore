# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Projection: synaptic connectivity with CSR storage and delay buffer

"""Projection: synaptic connectivity with per-synapse delay support.

Supports three delay modes:
  - No delay (delay=0): direct propagation, no buffering.
  - Uniform axonal delay (delay=scalar): single circular buffer on
    aggregated current. All synapses in the projection share one delay.
  - Per-synapse delay (delay=array): each connection has its own delay.
    Source spike history is stored and each synapse reads from the
    appropriate past timestep. Enables learnable delays (Masquelier
    DelRec, Hammouamri et al. 2023).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from . import topology as _topo
from .population import Population


def _csr_matvec(
    indptr: np.ndarray[Any, Any],
    indices: np.ndarray[Any, Any],
    data: np.ndarray[Any, Any],
    x: np.ndarray[Any, Any],
    n_out: int,
    weight_threshold: float = 0.0,
) -> np.ndarray[Any, Any]:
    """CSR matrix-vector product: result[j] += data[k] * x[i] for each (i,j).

    Skips source neurons with x[i]==0 (spike-driven) and optionally
    skips synapses with |data[k]| <= weight_threshold (sparse weights).
    """
    out = np.zeros(n_out, dtype=np.float64)
    n_rows = len(indptr) - 1
    for i in range(n_rows):
        if x[i] == 0:
            continue
        for k in range(indptr[i], indptr[i + 1]):
            if weight_threshold > 0.0 and abs(data[k]) <= weight_threshold:
                continue
            out[indices[k]] += data[k] * x[i]
    return out


def _csr_delayed_matvec(
    indptr: np.ndarray[Any, Any],
    indices: np.ndarray[Any, Any],
    data: np.ndarray[Any, Any],
    delay_steps: np.ndarray[Any, Any],
    spike_history: np.ndarray[Any, Any],
    hist_idx: int,
    n_out: int,
    weight_threshold: float = 0.0,
) -> np.ndarray[Any, Any]:
    """CSR matrix-vector product with per-synapse delays.

    For each synapse k connecting source i to target j with delay d_k:
        current[j] += data[k] * spike_history[(hist_idx - d_k) % max_delay, i]
    Synapses with |data[k]| <= weight_threshold are skipped, as in
    :func:`_csr_matvec`.
    """
    out = np.zeros(n_out, dtype=np.float64)
    max_delay = spike_history.shape[0]
    n_rows = len(indptr) - 1
    for i in range(n_rows):
        for k in range(indptr[i], indptr[i + 1]):
            if weight_threshold > 0.0 and abs(data[k]) <= weight_threshold:
                continue
            d = delay_steps[k]
            read_idx = (hist_idx - d) % max_delay
            spike_val = spike_history[read_idx, i]
            if spike_val == 0:
                continue
            out[indices[k]] += data[k] * spike_val
    return out


def validate_csr_topology(
    indptr: np.ndarray[Any, Any],
    indices: np.ndarray[Any, Any],
    data: np.ndarray[Any, Any],
    n_source: int,
    n_target: int,
    *,
    context: str = "Projection",
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Validate and normalize CSR connectivity arrays."""
    indptr = np.asarray(indptr)
    indices = np.asarray(indices)
    data = np.asarray(data)

    if indptr.ndim != 1:
        raise ValueError(f"{context} indptr must be 1-D")
    if indices.ndim != 1:
        raise ValueError(f"{context} indices must be 1-D")
    if data.ndim != 1:
        raise ValueError(f"{context} data must be 1-D")
    if not np.issubdtype(indptr.dtype, np.integer):
        raise ValueError(f"{context} indptr must contain integers")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"{context} indices must contain integers")
    if indptr.shape[0] != n_source + 1:
        raise ValueError(f"{context} indptr length is invalid")
    if indices.shape[0] != data.shape[0]:
        raise ValueError(f"{context} indices/data lengths differ")
    if indptr[0] != 0:
        raise ValueError(f"{context} indptr must start at 0")
    if not np.all(indptr[1:] >= indptr[:-1]):
        raise ValueError(f"{context} indptr must be monotonic")
    if int(indptr[-1]) != indices.shape[0]:
        raise ValueError(f"{context} indptr terminal length is invalid")
    if indices.size and (np.any(indices < 0) or np.any(indices >= n_target)):
        raise ValueError(f"{context} indices are out of bounds")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{context} data must contain only finite values")

    return (
        indptr.astype(np.int64, copy=False),
        indices.astype(np.int64, copy=False),
        data.astype(np.float64, copy=False),
    )


class Projection:
    """Synaptic projection from source to target population.

    Parameters
    ----------
    source : Population
        Neurons whose spikes the projection carries.
    target : Population
        Neurons that receive a current in the step after a spike.
    weight : float
        Current of one spike, in the unit of the target's model; negative for
        inhibition. Connections given as arrays bring their own weights.
    probability : float, default=1.0
        Chance of a connection between two neurons, for the topology "random".
    delay : float | np.ndarray[Any, Any], default=0.0
        Axonal delay **in timesteps**, not in milliseconds. The unit is the
        integration step the network is run at, so the same number means a
        different physical delay at a different ``dt``.

        - 0: no delay (default).
        - scalar > 0: uniform axonal delay, shared by every synapse.
        - 1-D array of length ``n_synapses``: per-synapse delay, for
          heterogeneous axonal delays.

        A non-integral value is **rounded to the nearest whole step** —
        half to even, so both ``1.5`` and ``2.5`` become 2 — and a positive
        value below half a step still occupies one, because a spike that is
        delayed at all cannot arrive in the step it was emitted. Read
        :attr:`delay_steps` for what actually runs; ``delay`` keeps the value
        that was asked for, and the two differ whenever the request was not a
        whole number of steps.

        The two forms round differently, which is stated rather than tidied
        away: a **scalar** below half a step is floored at one, while the same
        value in a **per-synapse array** rounds to zero. Changing either would
        move existing runs, so both are pinned by tests instead.

        The graph surface refuses a non-integral delay outright rather than
        rounding. This facade rounds because it predates that rule and callers
        depend on it; the difference is stated here rather than left to be
        discovered.
    topology : str | tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]], default="random"
        "random", "all_to_all", or the three arrays of compressed rows: the
        starts of the rows, the target neurons and the weights.
    plasticity : str | None, default=None
        "stdp" for weights that learn, see :meth:`update_plasticity`.
    seed : int, default=42
        Seed of the random connections. Two projections with the same seed and
        probability between populations of equal sizes join the same pairs; pass
        each projection of a network its own.
    weight_threshold : float, default=0.0
        Connections up to this strength carry no current; above 0 it makes use
        of weights that were pruned.
    symmetric : bool, default=False
        Whether the two weights of a pair of neurons are averaged after each
        step of learning. Only for a population connected with itself. Such a
        projection cannot learn which of two neurons fires first.

    Raises
    ------
    ValueError
        If the connections do not fit the populations or the delays, if
        `symmetric` is set for two populations, or if no rule has the name in
        `plasticity`.
    """

    TOPOLOGY_MAP = {
        "random": _topo.random_connectivity,
        "all_to_all": _topo.all_to_all,
        "ring": _topo.ring_topology,
        "small_world": _topo.small_world,
        "scale_free": _topo.scale_free,
    }

    def __init__(
        self,
        source: Population,
        target: Population,
        weight: float,
        probability: float = 1.0,
        delay: float | np.ndarray[Any, Any] = 0.0,
        topology: str
        | tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]] = "random",
        plasticity: str | None = None,
        seed: int = 42,
        weight_threshold: float = 0.0,
        symmetric: bool = False,
    ) -> None:
        if symmetric and source is not target:
            raise ValueError("symmetric needs a projection from a population to itself")
        if plasticity not in (None, "stdp"):
            raise ValueError(f"unknown plasticity {plasticity!r}; the one rule is 'stdp'")
        self.source = source
        self.target = target
        self.weight = weight
        self.plasticity = plasticity
        self.seed = seed
        self.weight_threshold = weight_threshold
        self.symmetric = symmetric
        self.delay: float | np.ndarray[Any, Any] = 0.0
        self._delay_mode: str = "none"
        self._delay_buf: np.ndarray[Any, Any] | None = None
        self._per_syn_delays: np.ndarray[Any, Any] | None = None

        self.indptr, self.indices, self.data = self._build_connectivity(topology, probability, seed)

        self._init_delays(delay)

        if plasticity == "stdp":
            self._pre_trace = np.zeros(source.n, dtype=np.float64)
            self._post_trace = np.zeros(target.n, dtype=np.float64)

    def _init_delays(self, delay: float | np.ndarray[Any, Any]) -> None:
        """Set up delay buffers from the delay specification.

        Rounds a non-integral request to whole steps, half to even, and floors
        a positive request at one step. Both are stated in the class docstring
        and pinned by tests, because a delay that silently differs from the one
        asked for is a run whose recorded parameters are not the ones it used.
        A negative delay and one that is not finite are refused.
        """
        delay = np.atleast_1d(np.asarray(delay, dtype=np.float64)).flatten()
        usable = np.isfinite(delay) & (delay >= 0.0)
        if not usable.all():
            refused = delay[int(np.argmin(usable))]
            raise ValueError(f"delay must be finite and not negative, got {refused}")
        n_synapses = len(self.data)

        if delay.size == 1 and delay[0] == 0.0:
            # No delay
            self._delay_mode = "none"
            self.delay = 0.0
            self._delay_buf = None
            self._per_syn_delays = None
            return

        if delay.size == 1:
            # Uniform axonal delay
            self._delay_mode = "uniform"
            self.delay = float(delay[0])
            steps = max(1, int(round(self.delay)))
            self._delay_buf = np.zeros((steps, self.target.n), dtype=np.float64)
            self._delay_idx = 0
            self._delay_steps_uniform = steps
            self._per_syn_delays = None
            return

        # Per-synapse delays
        if delay.size != n_synapses:
            raise ValueError(
                f"Per-synapse delay array length ({delay.size}) must match "
                f"number of connections ({n_synapses})"
            )
        self._delay_mode = "per_synapse"
        self.delay = delay
        steps_each = np.round(delay)
        max_d = int(steps_each.max()) + 1
        # Spike history ring buffer: (max_delay+1, n_source). It comes first, because a delay that
        # no integer holds has no room in memory either.
        self._spike_history = np.zeros((max_d, self.source.n), dtype=np.float64)
        self._per_syn_delays = steps_each.astype(np.int64)
        self._hist_idx = 0
        self._delay_buf = None

    @property
    def n_synapses(self) -> int:
        """Number of synaptic connections."""
        return len(self.data)

    @property
    def has_pending(self) -> bool:
        """Return whether delayed current is still in flight from earlier steps.

        True when the uniform delay buffer holds a non-zero current or the
        per-synapse spike history a spike; a runner that starts with empty
        buffers would drop it.
        """
        if self._delay_buf is not None and bool(np.any(self._delay_buf)):
            return True
        history = getattr(self, "_spike_history", None)
        return self._per_syn_delays is not None and history is not None and bool(np.any(history))

    def delay_state(self) -> tuple[np.ndarray[Any, Any], int] | None:
        """Return what is on its way through the delays and the place of the next step.

        Returns
        -------
        tuple[np.ndarray[Any, Any], int] | None
            A copy of the ring buffer, currents for a uniform delay and spikes for
            delays per synapse, and the row the next step uses. None without a delay.
        """
        if self._delay_buf is not None:
            return self._delay_buf.copy(), self._delay_idx
        if self._per_syn_delays is not None:
            return self._spike_history.copy(), self._hist_idx
        return None

    def restore_delay_state(self, state: tuple[np.ndarray[Any, Any], int] | None) -> None:
        """Continue with what :meth:`delay_state` of an equal projection returned.

        Parameters
        ----------
        state : tuple[np.ndarray[Any, Any], int] | None
            The ring buffer and the row of the next step, None without a delay.

        Raises
        ------
        ValueError
            If the state belongs to a projection with other delays.
        """
        own = self.delay_state()
        if state is None or own is None:
            if state is not own:
                raise ValueError("the state belongs to a projection with other delays")
            return
        buffer, row = state
        if buffer.shape != own[0].shape or not 0 <= row < len(buffer):
            raise ValueError("the state belongs to a projection with other delays")
        if self._delay_buf is not None:
            self._delay_buf, self._delay_idx = buffer.copy(), row
        else:
            self._spike_history, self._hist_idx = buffer.copy(), row

    @property
    def delay_mode(self) -> str:
        """Delay mode: 'none', 'uniform', or 'per_synapse'."""
        return self._delay_mode

    @property
    def delay_steps(self) -> int | np.ndarray[Any, Any]:
        """The delay that actually runs, in whole timesteps.

        ``delay`` holds what the caller asked for; this holds what the buffers
        were built for. They differ whenever the request was not a whole number
        of steps, and reading the wrong one is how a run gets recorded with a
        delay it did not use.

        Returns
        -------
        int | np.ndarray[Any, Any]
            The executed uniform delay, ``0`` when there is none, or the
            per-synapse array.

        Raises
        ------
        RuntimeError
            When per-synapse delays were requested but never initialised.
        """
        if self._delay_mode == "none":
            return 0
        if self._delay_mode == "uniform":
            return self._delay_steps_uniform
        if self._per_syn_delays is None:
            raise RuntimeError("Projection per-synapse delay state is not initialized")
        return self._per_syn_delays

    def active_connections(self) -> np.ndarray[Any, Any]:
        """Return the connections that carry current, with the steps a spike takes.

        Returns
        -------
        np.ndarray[Any, Any]
            One row for each connection: source neuron, target neuron and the steps
            from the source's spike to the current it gives the target, which are one
            more than the delay. Connections whose weight is zero or not above
            ``weight_threshold`` are left out.
        """
        sources = np.repeat(np.arange(self.source.n), np.diff(self.indptr))
        steps = np.broadcast_to(np.asarray(self.delay_steps) + 1, sources.shape)
        rows = np.column_stack((sources, self.indices, steps)).astype(np.int64)
        carrying: np.ndarray[Any, Any] = np.abs(self.data) > max(self.weight_threshold, 0.0)
        active: np.ndarray[Any, Any] = rows[carrying]
        return active

    @property
    def max_delay(self) -> int:
        """Maximum delay in timesteps across all synapses."""
        if self._delay_mode == "none":
            return 0
        if self._delay_mode == "uniform":
            return self._delay_steps_uniform
        if self._per_syn_delays is None:
            raise RuntimeError("Projection per-synapse delay state is not initialized")
        return int(self._per_syn_delays.max())

    def _build_connectivity(
        self,
        topology: str | tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]],
        probability: float,
        seed: int,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Build CSR arrays from topology name or pre-built tuple."""
        if isinstance(topology, tuple) and len(topology) == 3:
            return validate_csr_topology(
                topology[0],
                topology[1],
                topology[2],
                self.source.n,
                self.target.n,
            )
        if topology == "random":
            return _topo.random_connectivity(
                self.source.n, self.target.n, probability, self.weight, seed
            )
        if topology == "all_to_all":
            return _topo.all_to_all(self.source.n, self.target.n, self.weight)
        if topology in ("ring", "small_world", "scale_free"):
            raise ValueError(
                f"Topology '{topology}' requires same-size source/target; "
                "pass pre-built CSR tuple instead."
            )
        raise ValueError(f"Unknown topology '{topology}'")

    def propagate(self, source_spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute target currents from source spikes through CSR connectivity.

        Handles three delay modes:
        - none: direct CSR matvec
        - uniform: aggregated current through circular buffer
        - per_synapse: each synapse reads from spike history at its own delay
        """
        wt = self.weight_threshold
        if self._delay_mode == "none":
            return _csr_matvec(
                self.indptr, self.indices, self.data, source_spikes, self.target.n, wt
            )

        if self._delay_mode == "uniform":
            delay_buf = self._delay_buf
            if delay_buf is None:
                raise RuntimeError("Projection uniform delay buffer is not initialized")
            current = _csr_matvec(
                self.indptr, self.indices, self.data, source_spikes, self.target.n, wt
            )
            output = cast(np.ndarray[Any, Any], delay_buf[self._delay_idx].copy())
            delay_buf[self._delay_idx] = current
            self._delay_idx = (self._delay_idx + 1) % self._delay_steps_uniform
            return output

        # Per-synapse delay
        if self._per_syn_delays is None:
            raise RuntimeError("Projection per-synapse delay state is not initialized")
        self._spike_history[self._hist_idx] = source_spikes.astype(np.float64)
        current = _csr_delayed_matvec(
            self.indptr,
            self.indices,
            self.data,
            self._per_syn_delays,
            self._spike_history,
            self._hist_idx,
            self.target.n,
            wt,
        )
        self._hist_idx = (self._hist_idx + 1) % self._spike_history.shape[0]
        return current

    def update_plasticity(
        self,
        src_spikes: np.ndarray[Any, Any],
        tgt_spikes: np.ndarray[Any, Any],
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        tau: float = 20.0,
        directional_bias: float = 1.0,
    ) -> None:
        """Change the strength of every connection by the spikes of one step.

        A target spike adds the trace of earlier source spikes, a source spike
        takes the trace of earlier target spikes away. The strength is the size
        of the weight: an inhibitory connection stays inhibitory, and no strength
        falls below zero.

        Parameters
        ----------
        src_spikes : np.ndarray[Any, Any]
            Spikes of the source population in this step, 0 or 1.
        tgt_spikes : np.ndarray[Any, Any]
            Spikes of the target population in the same step.
        a_plus : float, default=0.01
            Largest gain for one pair of spikes.
        a_minus : float, default=0.012
            Largest loss for one pair of spikes.
        tau : float, default=20.0
            Time constant of the traces in steps.
        directional_bias : float, default=1.0
            Factor on the gain of this projection.
        """
        if self.plasticity != "stdp":
            return
        decay = np.exp(-1.0 / tau)
        self._pre_trace = self._pre_trace * decay + src_spikes.astype(np.float64)
        self._post_trace = self._post_trace * decay + tgt_spikes.astype(np.float64)

        sources = np.repeat(np.arange(self.source.n), np.diff(self.indptr))
        targets = self.indices
        strength = np.abs(self.data)
        strength -= np.where(src_spikes[sources] != 0, a_minus * self._post_trace[targets], 0.0)
        gain = a_plus * directional_bias * self._pre_trace[sources]
        strength += np.where(tgt_spikes[targets] != 0, gain, 0.0)
        # A weight of -0.0 is an inhibitory connection that has lost its strength.
        self.data[:] = np.copysign(np.maximum(strength, 0.0), self.data)

        if self.symmetric:
            self._enforce_symmetry()

    def _enforce_symmetry(self) -> None:
        """Give both directions between two neurons the mean of their weights.

        A connection without one in the other direction keeps its weight.
        """
        n = self.source.n
        for i in range(n):
            for k in range(self.indptr[i], self.indptr[i + 1]):
                j = self.indices[k]
                if j <= i:
                    continue
                # Find reverse edge j→i
                for k2 in range(self.indptr[j], self.indptr[j + 1]):
                    if self.indices[k2] == i:
                        avg = (self.data[k] + self.data[k2]) / 2.0
                        self.data[k] = avg
                        self.data[k2] = avg
                        break
