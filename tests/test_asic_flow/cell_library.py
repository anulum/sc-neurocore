# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Small cell library for the ASIC flow tests
"""A small library of cells, written as a process does, for tests that run Yosys."""

from __future__ import annotations


def _gate(name: str, inputs: str, function: str) -> str:
    """Return one combinational cell."""
    pins = "".join(f"    pin({pin}) {{ direction : input; }}\n" for pin in inputs.split())
    return (
        f"  cell({name}) {{\n    area : {len(inputs.split())};\n{pins}"
        f'    pin(X) {{ direction : output; function : "{function}"; }}\n  }}\n'
    )


def _register(name: str, *, reset: bool) -> str:
    """Return one register, with an active-low reset or without any."""
    clear = """ clear : "RESET_B'";""" if reset else ""
    pin = "    pin(RESET_B) { direction : input; }\n" if reset else ""
    return f"""  cell({name}) {{
    area : 4;
    ff(IQ, IQ_N) {{ next_state : "D"; clocked_on : "CLK";{clear} }}
    pin(CLK) {{ direction : input; clock : true; }}
    pin(D) {{ direction : input; }}
{pin}    pin(Q) {{ direction : output; function : "IQ"; }}
  }}
"""


_LATCH = """  cell(dlxtp_1) {
    area : 3;
    latch(IQ, IQ_N) { data_in : "D"; enable : "GATE"; }
    pin(D) { direction : input; }
    pin(GATE) { direction : input; }
    pin(Q) { direction : output; function : "IQ"; }
  }
"""
_WITHOUT_A_FUNCTION = """  cell(gate_1) {
    area : 1;
    pin(CLK) { direction : input; }
    pin(GCLK) { direction : output; }
  }
"""

LIBRARY = (
    "library(small) {\n"
    + _gate("inv_1", "A", "!A")
    + _gate("nand2_1", "A B", "!(A & B)")
    + "".join(_gate(f"buf_{size}", "A", "A") for size in (1, 4))
    + "".join(_gate(f"and2_{size}", "A B", "A & B") for size in (1, 2))
    + _gate("or2_1", "A B", "A | B")
    + _gate("and3_1", "A B C", "(A & B) & C")
    + _gate("or3_1", "A B C", "(A | B) | C")
    + _gate("a21o_1", "A1 A2 B1", "(A1 & A2) | B1")
    + "".join(_register(f"dfrtp_{size}", reset=True) for size in (1, 2))
    + _register("dfxtp_1", reset=False)
    + _LATCH
    + _WITHOUT_A_FUNCTION
    + "}\n"
)
