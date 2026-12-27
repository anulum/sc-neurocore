# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SystemVerilog Assertion (SVA) generation

"""Assertions for a compiled neuron, readable by open and commercial formal tools.

The checks are plain clocked statements, because the open edition of Yosys reads
neither ``default clocking`` nor ``disable iff``. It attaches no module with
``bind`` either, so for Yosys the file also holds a module that contains the neuron
and its checks; every other tool gets the ``bind`` line.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sc_neurocore.hdl_gen._ident import sanitize_ident

#: Clock cycles after which a state that rests at its largest code is reported.
_STUCK_CYCLES = 100


def _literal(code: int, width: int, signed: bool) -> str:
    """Return a code as a literal; the sign stands before the width.

    The most negative code has no positive counterpart in its width and is written as bits.
    """
    if signed and code == -(1 << (width - 1)):
        return f"{width}'sh{1 << (width - 1):x}"
    base = f"{width}'{'sd' if signed else 'd'}{abs(code)}"
    return f"-{base}" if code < 0 else base


def _within(name: str, low: int, high: int, width: int, signed: bool) -> str:
    """Return the condition that a signal lies in an inclusive range of codes."""
    upper = f"{name} <= {_literal(high, width, signed)}"
    return f"{name} >= {_literal(low, width, signed)} && {upper}" if signed or low else upper


def _checked_bounds(
    input_bounds: Mapping[str, tuple[float, float]], word: tuple[int, int]
) -> dict[str, tuple[int, int]]:
    """Return the bounds of the inputs as codes, or refuse those that no word can hold."""
    checked = {}
    for name, (low, high) in input_bounds.items():
        if not (word[0] <= low <= high <= word[1] and low == int(low) and high == int(high)):
            raise ValueError(
                f"bounds of input {name!r} must be two whole codes from {word[0]} to {word[1]}, "
                f"the smaller first; got ({low}, {high})"
            )
        checked[sanitize_ident(name, context="input")] = (int(low), int(high))
    return checked


def _port_list(declarations: Sequence[str]) -> str:
    """Return the ports of a module, one to a line."""
    return ",\n".join(f"    {declaration}" for declaration in declarations)


def generate_sva(
    state_vars: list[str],
    *,
    data_width: int = 16,
    fraction: int = 8,
    signed: bool = True,
    input_bounds: dict[str, tuple[float, float]] | None = None,
    module_name: str = "sc_equation_neuron",
    raw_width: int | None = None,
) -> str:
    """Generate SystemVerilog checks for a neuron from ``compile_to_verilog``.

    The file holds four kinds of checks, all at the rising clock edge outside reset:

    1. **Overflow**: the next state ``<name>_raw``, before it is fitted to the word, lies
       inside the word. Products and quotients inside the equation are narrowed earlier
       and are not visible here; ``prove_no_overflow`` covers them.
    2. **Reachability**: the neuron can spike, can stay silent and can leave the state zero.
    3. **Input assumptions**: the inputs stay inside the given bounds.
    4. **Stability**: no state rests at its largest code for 100 cycles.

    Parameters
    ----------
    state_vars : list[str]
        Names of state variables (e.g. ``["v"]``).
    data_width : int, default=16
        Bit width of the fixed-point format.
    fraction : int, default=8
        Fractional bits.
    signed : bool, default=True
        True for signed format.
    input_bounds : dict[str, tuple[float, float]] | None, default=None
        Mapping from input names to (min, max) bounds, given as whole codes of the format.
    module_name : str, default="sc_equation_neuron"
        Name of the target module.
    raw_width : int | None, default=None
        Width of the wires ``<name>_raw``. The compiler uses one bit more than the word,
        which is the default, and twice the word width for a discrete map.

    Returns
    -------
    str
        A module ``<module_name>_sva`` with the checks, a module ``<module_name>_formal``
        that joins it to the neuron for Yosys, and a ``bind`` line for other tools.

    Raises
    ------
    ValueError
        If a name is no plain HDL identifier, or the bounds of an input are not two whole
        codes of the format, the smaller first.
    """
    module = sanitize_ident(module_name, context="module name")
    states = [sanitize_ident(name, context="state variable") for name in state_vars]
    magnitude = data_width - int(signed)
    word = (-(1 << magnitude) if signed else 0, (1 << magnitude) - 1)
    bounds = _checked_bounds(input_bounds or {}, word)
    raw = data_width + 1 if raw_width is None else raw_width

    sign = "signed " if signed else ""
    inputs = ["clk", "rst_n", *dict.fromkeys(["I_t", *bounds])]
    widths = {
        name: "" if name in ("clk", "rst_n") else f"{sign}[{data_width - 1}:0] " for name in inputs
    }
    watched = {"spike_out": ""}
    for name in states:
        watched[f"{name}_reg"] = f"{sign}[{data_width - 1}:0] "
        watched[f"{name}_raw"] = f"{sign}[{raw - 1}:0] "
    signals = widths | watched

    lines = [
        f"// Checks of {module}, generated by SC-NeuroCore",
        f"// Fixed-point: Q{magnitude - fraction}.{fraction} "
        f"({data_width}-bit {'signed' if signed else 'unsigned'})",
        "",
        f"module {module}_sva (",
        _port_list([f"input wire {width}{name}" for name, width in signals.items()]),
        ");",
    ]
    largest = _literal(word[1], data_width, signed)
    lines += [f"    reg [6:0] {name}_at_max = 7'd0;" for name in states]
    lines += ["", "    always @(posedge clk) begin"]
    for name in states:
        lines += [
            f"        if (!rst_n || {name}_reg != {largest}) {name}_at_max <= 7'd0;",
            f"        else if ({name}_at_max != 7'd{_STUCK_CYCLES}) "
            f"{name}_at_max <= {name}_at_max + 7'd1;",
        ]
    lines.append("        if (rst_n) begin")
    checks = [
        f"m_{name}_bound: assume ({_within(name, low, high, data_width, signed)});"
        for name, (low, high) in bounds.items()
    ]
    for name in states:
        checks += [
            f"a_no_overflow_{name}: assert ({_within(f'{name}_raw', *word, raw, signed)});",
            f"a_{name}_not_stuck_max: assert ({name}_at_max != 7'd{_STUCK_CYCLES});",
            f"c_{name}_nonzero: cover ({name}_reg != {_literal(0, data_width, signed)});",
        ]
    checks += ["c_spike_reachable: cover (spike_out);", "c_no_spike: cover (!spike_out);"]
    lines += [f"            {check}" for check in checks]
    lines += ["        end", "    end", "endmodule", ""]

    connected = ", ".join(f".{name}({name})" for name in signals)
    lines += [
        "`ifdef YOSYS",
        "// Yosys attaches no module with bind, so this one holds the neuron and its checks.",
        f"module {module}_formal (",
        _port_list([f"input wire {width}{name}" for name, width in widths.items()]),
        ");",
        *(f"    wire {width}{name};" for name, width in watched.items()),
        "    initial assume (!rst_n);",
        f"    {module} dut ({connected});",
        f"    {module}_sva checks ({connected});",
        "endmodule",
        "`else",
        f"bind {module} {module}_sva checks ({connected});",
        "`endif",
        "",
    ]
    return "\n".join(lines)
