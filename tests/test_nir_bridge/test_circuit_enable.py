# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Enable of a compiled network

"""A compiled network waits, with everything it holds, for the next clock with ``en``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from tests.neuron_rtl_support import needs_icarus
from tests.nir_circuit_runs import circuit_spikes


def _graph(width: int, delay: int) -> Any:
    """Return two spiking populations and a leaky one between them.

    Parameters
    ----------
    width : int
        Neurons of every population.
    delay : int
        Steps that the first population's spikes wait.
    """
    one = np.ones(width)
    ring = np.roll(np.eye(width), 1, axis=1)
    nodes = {
        "input": nir.Input(np.array([width])),
        "first": nir.LIF(tau=8 * one, r=one, v_leak=0 * one, v_threshold=one),
        "wait": nir.Delay(delay * one),
        "spread": nir.Affine(3.0 * np.eye(width) + ring, 0.125 * one),
        "mean": nir.LI(tau=4 * one, r=one, v_leak=0 * one),
        "gain": nir.Linear(2.0 * np.eye(width)),
        "last": nir.LIF(tau=2 * one, r=one, v_leak=0 * one, v_threshold=0.5 * one),
        "output": nir.Output(np.array([width])),
    }
    names = list(nodes)
    return nir.NIRGraph(nodes=nodes, edges=list(zip(names, names[1:])), type_check=False)


@needs_icarus
@pytest.mark.parametrize(
    ("interconnect", "width", "delay"), [("direct", 2, 2), ("folded", 2, 2), (None, 22, 0)]
)
def test_idle_clocks_change_no_spike(
    tmp_path: Path, interconnect: Literal["direct", "folded"] | None, width: int, delay: int
) -> None:
    """Inputs that arrive slower than the clock give the spikes of a run without a pause."""
    graph = _graph(width, delay)
    drive = np.random.default_rng(5).integers(0, 25, size=(30, width)) / 4.0
    steady = circuit_spikes(graph, drive, tmp_path / "steady", interconnect)
    paused = circuit_spikes(graph, drive, tmp_path / "paused", interconnect, idle_clocks=3)
    assert paused == steady
    assert np.any(steady["first"]) and np.any(steady["last"])
