# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike trace analysis: divergence detection, causal chains

"""Analyze execution traces to debug SNN behavior.

- find_divergence: compare two traces, find first timestep where spikes differ
- causal_chain: trace backward from a spike to find which input spikes caused it
- spike_diff: summary of differences between two traces
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .tracer import ExecutionTrace


@dataclass
class DivergencePoint:
    """First point where two traces diverge."""

    timestep: int
    neuron_id: int
    trace_a_spike: int
    trace_b_spike: int
    trace_a_voltage: float
    trace_b_voltage: float
    voltage_diff: float


@dataclass
class CausalEvent:
    """One event in a causal spike chain."""

    timestep: int
    neuron_id: int
    input_current: float
    voltage: float
    spiked: bool


def find_divergence(
    trace_a: ExecutionTrace,
    trace_b: ExecutionTrace,
) -> DivergencePoint | None:
    """Find the first timestep where two traces produce different spikes.

    Useful for comparing ANN-converted SNN vs directly-trained SNN,
    or Python simulation vs hardware output.

    Returns None if traces are identical.
    """
    n_steps = min(trace_a.n_steps, trace_b.n_steps)
    n_neurons = min(trace_a.n_neurons, trace_b.n_neurons)

    for t in range(n_steps):
        for n in range(n_neurons):
            if trace_a.spikes[t, n] != trace_b.spikes[t, n]:
                return DivergencePoint(
                    timestep=t,
                    neuron_id=n,
                    trace_a_spike=int(trace_a.spikes[t, n]),
                    trace_b_spike=int(trace_b.spikes[t, n]),
                    trace_a_voltage=float(trace_a.voltages[t, n]),
                    trace_b_voltage=float(trace_b.voltages[t, n]),
                    voltage_diff=abs(float(trace_a.voltages[t, n]) - float(trace_b.voltages[t, n])),
                )
    return None


def spike_diff(
    trace_a: ExecutionTrace,
    trace_b: ExecutionTrace,
) -> dict[str, Any]:
    """Summary of spike differences between two traces.

    Parameters
    ----------
    trace_a : ExecutionTrace
        The first trace.
    trace_b : ExecutionTrace
        The second trace.

    Returns
    -------
    dict[str, Any]
        With the keys:
        total_mismatches: int
        mismatch_rate: float (fraction of timestep*neuron pairs)
        first_divergence: DivergencePoint or None
        per_neuron_mismatches: ndarray
    """
    n_steps = min(trace_a.n_steps, trace_b.n_steps)
    n_neurons = min(trace_a.n_neurons, trace_b.n_neurons)

    diff = trace_a.spikes[:n_steps, :n_neurons] != trace_b.spikes[:n_steps, :n_neurons]
    total = int(diff.sum())
    per_neuron = diff.sum(axis=0)

    return {
        "total_mismatches": total,
        "mismatch_rate": total / max(n_steps * n_neurons, 1),
        "first_divergence": find_divergence(trace_a, trace_b),
        "per_neuron_mismatches": per_neuron,
    }


def _event(trace: ExecutionTrace, timestep: int, neuron_id: int) -> CausalEvent:
    """Return what the trace holds about a neuron at a step."""
    return CausalEvent(
        timestep=timestep,
        neuron_id=neuron_id,
        input_current=float(trace.currents[timestep, neuron_id]),
        voltage=float(trace.voltages[timestep, neuron_id]),
        spiked=bool(trace.spikes[timestep, neuron_id]),
    )


def causal_chain(
    trace: ExecutionTrace,
    neuron_id: int,
    timestep: int,
    max_depth: int = 10,
) -> list[CausalEvent]:
    """Trace backward from a spike to the spikes that reached its neuron.

    A spike belongs to the chain when a connection took its current to a neuron
    of the chain, at the step of that neuron's event or before it: a membrane
    remembers earlier input. The sign of the current plays no part, so a spike
    that held the neuron back is listed too.

    Parameters
    ----------
    trace : ExecutionTrace
        The recorded run. One without ``connections`` cannot tell which spikes
        reached the neuron, and every earlier spike is listed.
    neuron_id : int
        Target neuron.
    timestep : int
        Timestep of the spike to explain.
    max_depth : int, default=10
        Number of steps to look back.

    Returns
    -------
    list[CausalEvent]
        The event to explain, then the spikes behind it, the latest first.
    """
    chain = [_event(trace, timestep, neuron_id)]
    latest = np.full(trace.n_neurons, -1)
    latest[neuron_id] = timestep
    for t in range(timestep - 1, max(timestep - max_depth, 0) - 1, -1):
        spiking = np.flatnonzero(trace.spikes[t] > 0)
        if trace.connections is not None:
            sources, targets, steps = trace.connections.T
            arrived = sources[t + steps <= latest[targets]]
            spiking = np.intersect1d(spiking, arrived)
        chain += [_event(trace, t, int(n)) for n in spiking]
        latest[spiking] = np.maximum(latest[spiking], t)
    return chain
