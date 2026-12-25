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
    + "".join(_gate(f"buf_{size}", "A", "A") for size in (1, 2, 4))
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


def _arc(related: str, kind: str, early_late: str) -> str:
    """Return one timing group whose value does not depend on slope or load."""
    names: tuple[str, ...]
    values: tuple[str, ...]
    if kind == "delay":
        names = ("cell_rise", "cell_fall", "rise_transition", "fall_transition")
        values = (early_late, early_late, "0.01", "0.01")
        head = f'related_pin : "{related}";'
    elif kind in ("recovery_rising", "removal_rising"):
        names = ("rise_constraint",)
        values = (early_late,)
        head = f'related_pin : "{related}"; timing_type : {kind};'
    else:
        names = ("rise_constraint", "fall_constraint")
        values = (early_late, early_late)
        head = f'related_pin : "{related}"; timing_type : {kind};'
    tables = " ".join(
        f'{name}(scalar) {{ values("{value}"); }}' for name, value in zip(names, values)
    )
    return f"      timing() {{ {head} {tables} }}\n"


def _timed_gate(name: str, inputs: str, function: str, delay: str) -> str:
    """Return one combinational cell with a fixed delay from every input."""
    pins = "".join(
        f"    pin({pin}) {{ direction : input; capacitance : 0.001; }}\n" for pin in inputs.split()
    )
    arcs = "".join(_arc(pin, "delay", delay) for pin in inputs.split())
    return (
        f"  cell({name}) {{\n    area : 1;\n{pins}"
        f'    pin(X) {{ direction : output; function : "{function}"; max_capacitance : 10.0;\n{arcs}    }}\n  }}\n'
    )


def _timed_latch(name: str, gate: str, *, active_low: bool) -> str:
    """Return a latch with a reset, open while its gate has the active level."""
    opens, closes = ("falling", "rising") if active_low else ("rising", "falling")
    tables = " ".join(
        f'{table}(scalar) {{ values("{value}"); }}'
        for table, value in (
            ("cell_rise", "0.3"),
            ("cell_fall", "0.3"),
            ("rise_transition", "0.01"),
            ("fall_transition", "0.01"),
        )
    )
    return (
        f"  cell({name}) {{\n    area : 4;\n"
        f"""    latch(IQ, IQ_N) {{ data_in : "D"; enable : "{gate}{"'" * active_low}";"""
        """ clear : "RESET_B'"; }\n"""
        f"    pin({gate}) {{ direction : input; clock : true; capacitance : 0.001; }}\n"
        "    pin(RESET_B) { direction : input; capacitance : 0.001;\n"
        + _arc(gate, "recovery_rising", "0.15")
        + "    }\n    pin(D) { direction : input; capacitance : 0.001;\n"
        + _arc(gate, f"setup_{closes}", "0.1")
        + _arc(gate, f"hold_{closes}", "0.05")
        + '    }\n    pin(Q) { direction : output; function : "IQ"; max_capacitance : 10.0;\n'
        + _arc("D", "delay", "0.2")
        + f'      timing() {{ related_pin : "{gate}"; timing_type : {opens}_edge; {tables} }}\n'
        '      timing() { related_pin : "RESET_B"; timing_type : clear;'
        ' timing_sense : positive_unate; cell_fall(scalar) { values("0.4"); }'
        ' fall_transition(scalar) { values("0.01"); } }\n    }\n  }\n'
    )


#: A cell that passes its clock on while GATE is high, an antenna diode, a cell of which the
#: library names the pins alone, and a register with one such pin.
_OTHER_CELLS = (
    "  cell(dlclkp_1) {\n    area : 4;\n"
    '    clock_gating_integrated_cell : "latch_posedge";\n'
    "    pin(CLK) { direction : input; clock : true; capacitance : 0.001; }\n"
    "    pin(GATE) { direction : input; clock_gate_enable_pin : true; capacitance : 0.001;\n"
    + _arc("CLK", "setup_rising", "0.1")
    + _arc("CLK", "hold_rising", "0.05")
    + "    }\n    pin(GCLK) { direction : output; clock_gate_out_pin : true;"
    " max_capacitance : 10.0;\n" + _arc("CLK", "delay", "0.1") + "    }\n  }\n"
    "  cell(diode_1) { area : 1; pin(DIODE) { direction : input; capacitance : 0.001; } }\n"
    "  cell(unknown_1) {\n    area : 1;\n"
    "    pin(A) { direction : input; capacitance : 0.001; }\n"
    "    pin(X) { direction : output; }\n  }\n"
    "  cell(dfmtp_1) {\n    area : 4;\n"
    """    ff(IQ, IQ_N) { next_state : "D"; clocked_on : "CLK"; }\n"""
    "    pin(CLK) { direction : input; clock : true; capacitance : 0.001; }\n"
    "    pin(MODE) { direction : input; capacitance : 0.001; }\n"
    "    pin(D) { direction : input; capacitance : 0.001;\n"
    + _arc("CLK", "setup_rising", "0.1")
    + _arc("CLK", "hold_rising", "0.05")
    + '    }\n    pin(Q) { direction : output; function : "IQ"; max_capacitance : 10.0;\n'
    + _arc("CLK", "delay", "0.3")
    + "    }\n  }\n"
)


def timed_library(name: str = "timed", *, gate: str = "0.2", reset_checks: bool = True) -> str:
    """Return a library with fixed delays, so that a slack can be worked out by hand.

    In nanoseconds: a gate needs ``gate``, a register 0.3 from its clock to its output, 0.1
    of setup, 0.05 of hold, 0.15 of recovery and 0.25 of removal. The last two are missing
    without ``reset_checks``.
    """
    register = (
        "  cell(dfrtp_1) {\n    area : 4;\n"
        """    ff(IQ, IQ_N) { next_state : "D"; clocked_on : "CLK"; clear : "RESET_B'"; }\n"""
        "    pin(CLK) { direction : input; clock : true; capacitance : 0.001; }\n"
        "    pin(D) { direction : input; capacitance : 0.001;\n"
        + _arc("CLK", "setup_rising", "0.1")
        + _arc("CLK", "hold_rising", "0.05")
        + "    }\n    pin(RESET_B) { direction : input; capacitance : 0.001;\n"
        + (_arc("CLK", "recovery_rising", "0.15") if reset_checks else "")
        + (_arc("CLK", "removal_rising", "0.25") if reset_checks else "")
        + '    }\n    pin(Q) { direction : output; function : "IQ"; max_capacitance : 10.0;\n'
        '      timing() { related_pin : "RESET_B"; timing_type : clear;'
        ' timing_sense : positive_unate; cell_fall(scalar) { values("0.4"); }'
        ' fall_transition(scalar) { values("0.01"); } }\n'
        '      timing() { related_pin : "CLK"; timing_type : rising_edge;'
        ' cell_rise(scalar) { values("0.3"); } cell_fall(scalar) { values("0.3"); }'
        ' rise_transition(scalar) { values("0.01"); } fall_transition(scalar) { values("0.01"); } }\n'
        "    }\n  }\n"
    )
    return (
        f'library({name}) {{\n  delay_model : table_lookup;\n  time_unit : "1ns";\n'
        '  capacitive_load_unit(1, pf);\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  leakage_power_unit : "1nW";\n'
        "  nom_process : 1.0;\n  nom_temperature : 25.0;\n  nom_voltage : 1.8;\n"
        "  slew_lower_threshold_pct_rise : 20;\n  slew_upper_threshold_pct_rise : 80;\n"
        "  slew_lower_threshold_pct_fall : 20;\n  slew_upper_threshold_pct_fall : 80;\n"
        "  input_threshold_pct_rise : 50;\n  input_threshold_pct_fall : 50;\n"
        "  output_threshold_pct_rise : 50;\n  output_threshold_pct_fall : 50;\n"
        + _timed_gate("buf_1", "A", "A", gate)
        + _timed_gate("buf_2", "A", "A", gate)
        + _timed_gate("inv_1", "A", "!A", gate)
        + _timed_gate("and2_1", "A B", "A & B", gate)
        + '  cell(conb_1) { area : 1; pin(LO) { direction : output; function : "0"; } }\n'
        + register
        + _timed_latch("dlrtp_1", "GATE", active_low=False)
        + _timed_latch("dlrtn_1", "GATE_N", active_low=True)
        + _OTHER_CELLS
        + "}\n"
    )


def extracted_wires(
    design: str, nets: dict[str, tuple[str, ...]], resistance_ohm: dict[str, float] | None = None
) -> str:
    """Write wires as an extraction does, each a star with a load of 1 pF at every end.

    ``nets`` names the driver of each net and then the pins that it reaches, a pin of a cell
    as ``cell:pin`` and a port by its name. A net without a resistance has none.
    """
    text = (
        f'*SPEF "IEEE 1481-1998"\n*DESIGN "{design}"\n*DATE ""\n*VENDOR ""\n*PROGRAM ""\n'
        '*VERSION ""\n*DESIGN_FLOW ""\n*DIVIDER /\n*DELIMITER :\n*BUS_DELIMITER [ ]\n'
        "*T_UNIT 1 NS\n*C_UNIT 1 PF\n*R_UNIT 1 OHM\n*L_UNIT 1 HENRY\n"
    )
    for net, (driver, *ends) in nets.items():
        resistance = (resistance_ohm or {}).get(net, 0.0)
        pins = [(driver, "O" if ":" in driver else "I")]
        pins += [(end, "I" if ":" in end else "O") for end in ends]
        text += f"\n*D_NET {net} {len(ends)}\n*CONN\n"
        text += "".join(f"*{'I' if ':' in pin else 'P'} {pin} {way}\n" for pin, way in pins)
        text += "*CAP\n" + "".join(f"{i} {end} 1\n" for i, end in enumerate(ends, 1))
        text += "*RES\n" + "".join(
            f"{i} {driver} {end} {resistance}\n" for i, end in enumerate(ends, 1)
        )
        text += "*END\n"
    return text
