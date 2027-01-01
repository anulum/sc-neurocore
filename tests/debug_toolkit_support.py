# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Support for former test_debug_toolkit.py

"""Shared names and a trace maker for the debug-toolkit tests."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from sc_neurocore.debug.tracer import ExecutionTrace
from sc_neurocore.debug.analyzer import (
    find_divergence,
    spike_diff,
    causal_chain,
    DivergencePoint,
    CausalEvent,
)


def _make_trace(
    n_neurons: int = 5,
    n_steps: int = 10,
    spikes: npt.NDArray[np.int8] | None = None,
    voltages: npt.NDArray[np.float64] | None = None,
    currents: npt.NDArray[np.float64] | None = None,
) -> ExecutionTrace:
    if spikes is None:
        spikes = np.zeros((n_steps, n_neurons), dtype=np.int8)
    if voltages is None:
        voltages = np.random.randn(n_steps, n_neurons) * 0.1
    if currents is None:
        currents = np.random.randn(n_steps, n_neurons) * 0.05
    return ExecutionTrace(
        n_neurons=n_neurons,
        n_steps=n_steps,
        spikes=spikes,
        voltages=voltages,
        currents=currents,
        population_labels=["pop_a", "pop_b"],
        population_ranges=[(0, 3), (3, n_neurons)],
    )


__all__ = [
    "np",
    "pytest",
    "ExecutionTrace",
    "find_divergence",
    "spike_diff",
    "causal_chain",
    "DivergencePoint",
    "CausalEvent",
    "_make_trace",
]
