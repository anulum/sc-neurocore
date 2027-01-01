# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CPPN developmental genome tests

"""CPPN developmental genome tests."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.evo_substrate.development import (
    ActivationFunc,
    CPPNEdge,
    CPPNGenome,
    CPPNNode,
)


class TestCPPN:
    """Weights that a small network generates from coordinates."""

    def test_query(self) -> None:
        """The output is a sigmoid."""
        cppn = CPPNGenome()
        val = cppn.query(0.5, 0.5)
        assert 0.0 <= val <= 1.0  # sigmoid output

    def test_weight_matrix(self) -> None:
        """The matrix has the shape asked for."""
        cppn = CPPNGenome()
        w = cppn.generate_weight_matrix(4, 4)
        assert w.shape == (4, 4)

    def test_structure(self) -> None:
        """A new network has two inputs and one output."""
        cppn = CPPNGenome()
        assert cppn.num_nodes == 3
        assert cppn.num_edges == 2

    @pytest.mark.parametrize(
        ("activation", "value", "expected"),
        [
            (ActivationFunc.SIN, np.pi / 2.0, 1.0),
            (ActivationFunc.GAUSS, 0.0, 1.0),
            (ActivationFunc.STEP, -0.1, 0.0),
            (ActivationFunc.LINEAR, 1.25, 1.25),
        ],
    )
    def test_activation_functions(
        self,
        activation: ActivationFunc,
        value: float,
        expected: float,
    ) -> None:
        """Each function gives its value at a known point."""
        cppn = CPPNGenome()
        cppn.nodes[2].activation = activation
        cppn.edges[1].enabled = False
        cppn.edges[0].weight = 1.0

        assert cppn.query(value, 0.0) == pytest.approx(expected)

    def test_hidden_nodes_work_before_the_output(self) -> None:
        """A hidden node that was added last still shapes the output."""
        cppn = CPPNGenome()
        cppn.nodes[2].activation = ActivationFunc.LINEAR
        cppn.nodes += [
            CPPNNode(4, ActivationFunc.SIN, bias=0.25),
            CPPNNode(3, ActivationFunc.GAUSS),
        ]
        cppn.edges += [CPPNEdge(0, 3, 2.0), CPPNEdge(3, 4, 0.5), CPPNEdge(4, 2, 3.0)]
        hidden = np.sin(0.25 + 0.5 * np.exp(-((2.0 * 0.3) ** 2)))
        assert cppn.query(0.3, 0.2) == pytest.approx(0.3 + 0.2 + 3.0 * hidden)
        weights = cppn.generate_weight_matrix(3, 2)
        assert weights[0, 1] == pytest.approx(cppn.query(-1.0, 1.0))

    def test_disabled_and_dangling_edges_carry_nothing(self) -> None:
        """An edge needs two nodes that exist."""
        cppn = CPPNGenome()
        before = cppn.query(0.3, 0.2)
        cppn.edges += [CPPNEdge(7, 2, 9.0), CPPNEdge(0, 7, 9.0), CPPNEdge(0, 2, 9.0, enabled=False)]
        assert cppn.query(0.3, 0.2) == before

    def test_nodes_that_feed_each_other_are_refused(self) -> None:
        """A circle has no order of evaluation."""
        cppn = CPPNGenome()
        cppn.nodes.append(CPPNNode(3))
        cppn.edges += [CPPNEdge(3, 2), CPPNEdge(2, 3)]
        with pytest.raises(ValueError, match="cycle"):
            cppn.query(0.0, 0.0)
