# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the installed NIR version can and cannot hold

"""Export and import with whichever supported NIR version is installed.

NIR 1.0.4 knows neither reset potentials nor the CubaLI neuron, and it returns a
single stored node where NIR 1.0.8 refuses to read it. The hosted interoperability
job runs this file with both versions; each version is asked what it can hold.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir, to_nir
from sc_neurocore.nir_bridge.node_map import (
    SCCubaLIFNode,
    SCCubaLINode,
    SCIFNode,
    SCInputNode,
    SCLIFNode,
    SCOutputNode,
)
from sc_neurocore.nir_bridge.parser import SCNetwork
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes

HOLDS_RESET = "v_reset" in {field.name for field in fields(nir.LIF)}
HOLDS_CUBALI = hasattr(nir, "CubaLI")


def _network(node: Any) -> SCNetwork:
    """Return a network with one population between its input and its output."""
    return SCNetwork(
        nodes={
            "input": SCInputNode("input", (2,)),
            "cells": node,
            "output": SCOutputNode("output", (2,)),
        },
        edges=[("input", "cells"), ("cells", "output")],
        input_nodes=["input"],
        output_nodes=["output"],
    )


def _spiking(kind: str, reset: float) -> Any:
    """Return two neurons of one spiking type with a common reset potential."""
    one = np.ones(2)
    common: dict[str, Any] = {"name": "cells", "n_neurons": 2, "r": one, "v_threshold": one}
    if kind == "IF":
        return SCIFNode(**common, v_reset=one * reset)
    leaky = {**common, "v_leak": one * 0, "v_reset": one * reset}
    if kind == "LIF":
        return SCLIFNode(**leaky, tau=one * 2)
    return SCCubaLIFNode(**leaky, tau_syn=one * 2, tau_mem=one * 4, w_in=one)


SPIKING = ["LIF", "IF", "CubaLIF"]


@pytest.mark.parametrize("kind", SPIKING)
def test_a_reset_potential_is_kept_or_refused(kind: str, tmp_path: Path) -> None:
    """A reset potential that the installed version cannot hold is not dropped."""
    network = _network(_spiking(kind, -0.5))
    if not HOLDS_RESET:
        with pytest.raises(ValueError, match="^This NIR version cannot preserve nonzero reset "):
            to_nir(network)
        return
    path = tmp_path / "reset.nir"
    to_nir(network, path)
    assert from_nir(path).nodes["cells"].v_reset.tolist() == [-0.5, -0.5]


@pytest.mark.parametrize("kind", SPIKING)
def test_a_reset_to_zero_goes_through_every_version(kind: str, tmp_path: Path) -> None:
    """Zero is what a version without the field means, so the run stays the same."""
    network = _network(_spiking(kind, 0.0))
    path = tmp_path / "zero.nir"
    to_nir(network, path)
    drive = {"input": np.array([1.0, 3.0])}
    expected = [step.tolist() for step in network.run(drive, 8)["output"]]
    assert [step.tolist() for step in from_nir(path).run(drive, 8)["output"]] == expected
    assert any(any(step) for step in expected)


def test_a_cubali_population_is_kept_or_refused(tmp_path: Path) -> None:
    """A neuron type that the installed version lacks is named, not replaced."""
    one = np.ones(2)
    network = _network(
        SCCubaLINode(
            name="cells",
            n_neurons=2,
            tau_syn=one * 2,
            tau_mem=one * 4,
            r=one,
            v_leak=one * 0,
            w_in=one,
        )
    )
    if not HOLDS_CUBALI:
        with pytest.raises(ValueError, match="^This NIR version cannot represent CubaLI; use "):
            to_nir(network)
        return
    path = tmp_path / "cubali.nir"
    to_nir(network, path)
    assert from_nir(path).nodes["cells"].tau_syn.tolist() == [2.0, 2.0]


def test_a_single_stored_node_is_no_network(tmp_path: Path) -> None:
    """Whether the version reads the node or not, it does not become a network."""
    path = tmp_path / "single.nir"
    nir.write(path, nir.Linear(np.eye(1)))
    message = "^Failed to read NIR file .*single.nir$|^Expected NIRGraph, got .*Linear'>$"
    with pytest.raises((TypeError, ValueError), match=message):
        from_nir(path)


def test_the_studio_refuses_a_single_stored_node(tmp_path: Path) -> None:
    """The caller of the Studio reads a sentence of this package, not the message of NIR."""
    path = tmp_path / "single.nir"
    nir.write(path, nir.Linear(np.eye(1)))
    message = "^NIR cannot read this file as a graph: |^The file holds one node and no graph$"
    with pytest.raises(NirRefusal, match=message):
        compile_nir_file_bytes(path.read_bytes())
