# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSCToPhotonic from former test_photonic_noc.py

"""Focused suite: TestSCToPhotonic from former test_photonic_noc.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.bridges.photonic_noc import (
    SCToPhotonic,
)


class TestSCToPhotonic:
    """Top-level photonic compiler tests."""

    def test_compile_basic(self, simple_adjacency: np.ndarray) -> None:
        """The mesh compiles to waveguides and MZI gates."""
        design = SCToPhotonic().compile(simple_adjacency, name="test")
        assert design.n_nodes == 4
        assert len(design.waveguides) > 0
        assert len(design.mzi_gates) > 0
        assert len(design.wdm_channels) == 4

    def test_with_labels(self, simple_adjacency: np.ndarray) -> None:
        """Signal labels name the WDM channels."""
        design = SCToPhotonic().compile(simple_adjacency, node_labels=["A", "B", "C", "D"])
        assert design.wdm_channels[0].signal_name == "A"

    def test_area_positive(self, simple_adjacency: np.ndarray) -> None:
        """The compiled design has a positive area."""
        design = SCToPhotonic().compile(simple_adjacency)
        assert design.total_area_um2 > 0

    def test_a_single_input_is_not_inverted(self) -> None:
        """A node with one input multiplies it with its weight like every other node."""
        design = SCToPhotonic().compile(np.eye(3, k=1))
        assert [(gate.operation, gate.input_ports) for gate in design.mzi_gates] == [
            ("MUL", [0]),
            ("MUL", [1]),
        ]

    def test_with_custom_gates(self, simple_adjacency: np.ndarray) -> None:
        """A custom gate list gives one MZI gate."""
        gates = [{"type": "MUL", "inputs": [0, 1], "output": 2}]
        design = SCToPhotonic().compile(simple_adjacency, gate_specs=gates)
        assert len(design.mzi_gates) == 1
