# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Phase shift of every photonic gate

"""Every operation compiles to one interferometer with the documented phase shift."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.bridges.photonic_noc import MZICompiler


@pytest.mark.parametrize(
    ("operation", "phase"),
    [
        ("AND", math.pi / 2),
        ("MUL", math.pi / 2),
        ("OR", math.pi / 4),
        ("ADD", math.pi / 4),
        ("NOT", math.pi),
        ("THRESHOLD", math.pi / 3),
    ],
)
def test_a_gate_has_the_phase_of_its_operation(operation: str, phase: float) -> None:
    """Lower case names the same operation, and the gate keeps its ports."""
    for name in (operation, operation.lower()):
        gate = MZICompiler(arm_length_um=120.0).compile_gate(name, [0, 1], 3)
        assert (gate.operation, gate.phase_shift_rad) == (operation, phase)
        assert (gate.input_ports, gate.output_port, gate.arm_length_um) == ([0, 1], 3, 120.0)
        assert gate.gate_id == f"mzi_{name}_3"


def test_a_network_keeps_the_order_of_its_gates() -> None:
    """The gates are numbered as they were given."""
    gates = [
        {"type": "NOT", "inputs": [0], "output": 1},
        {"type": "ADD", "inputs": [1, 2], "output": 3},
    ]
    compiled = MZICompiler().compile_network(gates)
    assert [(gate.gate_id, gate.operation) for gate in compiled] == [
        ("mzi_0", "NOT"),
        ("mzi_1", "ADD"),
    ]
