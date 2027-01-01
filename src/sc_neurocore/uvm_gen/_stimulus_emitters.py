# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Transactions and sequences of a generated UVM bench

"""Emit what a generated test bench sends to the module under test."""

from __future__ import annotations

import math
from typing import List, Tuple

from sc_neurocore.uvm_gen._config import SPDX_HEADER, StimulusConfig
from sc_neurocore.uvm_gen._rtl import ModulePort, RTLModule


def _ones_window(width: int, stimulus: StimulusConfig) -> Tuple[int, int]:
    """Return the smallest and largest number of ones in a random word.

    Parameters
    ----------
    width : int
        Bits of the word.
    stimulus : StimulusConfig
        Density range and run lengths.

    Returns
    -------
    Tuple[int, int]
        Both numbers are inside the density range. A word too short for the range gets the
        number nearest to its middle.

    Raises
    ------
    ValueError
        No word of this width meets the density range and both run lengths.
    """
    lower, upper = stimulus.bitstream_density_range
    # Nine digits: 0.07 * 100 is a little more than 7 in binary
    low = math.ceil(round(lower * width, 9))
    high = math.floor(round(upper * width, 9))
    if low > high:
        low = high = round((lower + upper) / 2 * width)
    ones, zeros = stimulus.max_consecutive_ones, stimulus.max_consecutive_zeros
    for count in range(low, high + 1):
        # The zeros part the ones into at most one group more than there are zeros, and back
        if count <= ones * (width - count + 1) and width - count <= zeros * (count + 1):
            return low, high
    raise ValueError(
        f"no word of {width} bits has {low} to {high} ones, at most {ones} of them and at most"
        f" {zeros} zeros in a row; widen bitstream_density_range or the run lengths"
    )


def _port_constraints(port: ModulePort, stimulus: StimulusConfig) -> List[str]:
    """Return the constraints of one input word of more than one bit."""
    low, high = _ones_window(port.width, stimulus)
    lines = [
        f"    constraint c_{port.name}_density {{",
        f"        $countones({port.name}) inside {{[{low}:{high}]}};",
        "    }",
    ]
    runs = [
        f"        {port.name}[{first + longest}:{first}] != '{bit};"
        for bit, longest in (
            (1, stimulus.max_consecutive_ones),
            (0, stimulus.max_consecutive_zeros),
        )
        for first in range(port.width - longest)
    ]
    if runs:
        lines += [f"    constraint c_{port.name}_runs {{", *runs, "    }"]
    return lines


def _declaration(port: ModulePort) -> str:
    """Return type, width, name and array bounds of a port as a class member has them."""
    signed = " signed" if port.is_signed else ""
    width = f" [{port.width - 1}:0]" if port.width > 1 else ""
    array = f" [0:{port.array_size - 1}]" if port.is_array else ""
    return f"logic{signed}{width} {port.name}{array};"


def _emit_transaction(rtl: RTLModule, stimulus: StimulusConfig) -> str:
    """Return the class that holds every input and output of one clock edge.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    stimulus : StimulusConfig
        Density range and run lengths of the random words.

    Returns
    -------
    str
        SystemVerilog.
    """
    name = rtl.name
    fields = [f"    rand {_declaration(port)}" for port in rtl.input_ports]
    fields += [f"    {_declaration(port)}" for port in rtl.output_ports]
    words = [port for port in rtl.input_ports if port.width > 1 and not port.is_array]
    constraints = [line for port in words for line in _port_constraints(port, stimulus)]
    shown = [port.name for port in rtl.input_ports if not port.is_array]
    text = f'"{name}_txn"'
    if shown:
        form = " ".join(f"{port}=%0h" for port in shown)
        text = f'$sformatf("{name}_txn: {form}",\n            {", ".join(shown)})'
    return "\n".join(
        [
            SPDX_HEADER,
            f"// SC-NeuroCore UVM — Transaction for {name}",
            "",
            f"class {name}_transaction extends uvm_sequence_item;",
            f"    `uvm_object_utils({name}_transaction)",
            "",
            *(fields or ["    // no inputs and no outputs"]),
            "",
            *constraints,
            "",
            f'    function new(string name = "{name}_transaction");',
            "        super.new(name);",
            "    endfunction",
            "",
            "    function string convert2string();",
            f"        return {text};",
            "    endfunction",
            "endclass",
            "",
        ]
    )


def _sequence(module: str, kind: str, members: List[str], methods: List[str]) -> List[str]:
    """Return one sequence class with its members and its methods."""
    return [
        f"class {module}_{kind}_seq extends uvm_sequence #({module}_transaction);",
        f"    `uvm_object_utils({module}_{kind}_seq)",
        "",
        *members,
        f'    function new(string name = "{module}_{kind}_seq");',
        "        super.new(name);",
        "    endfunction",
        "",
        *methods,
        "endclass",
        "",
    ]


def _random_sequence(rtl: RTLModule, stimulus: StimulusConfig) -> List[str]:
    """Return the sequence of constrained random transactions."""
    return _sequence(
        rtl.name,
        "random",
        [f"    int num_transactions = {stimulus.num_transactions};", ""],
        [
            "    task body();",
            f"        {rtl.name}_transaction txn;",
            "        for (int i = 0; i < num_transactions; i++) begin",
            f'            txn = {rtl.name}_transaction::type_id::create($sformatf("txn_%0d", i));',
            "            start_item(txn);",
            "            if (!txn.randomize())",
            '                `uvm_fatal("SEQ", "Randomization failed")',
            "            finish_item(txn);",
            "        end",
            "    endtask",
        ],
    )


def _corner_sequence(rtl: RTLModule) -> List[str]:
    """Return the sequence that sets every bit of every input to 0, then to 1."""
    fills = []
    for port in rtl.input_ports:
        word = f"{{{port.width}{{level}}}}"
        fills.append(
            f"            txn.{port.name} = "
            + (f"'{{default: {word}}};" if port.is_array else f"{word};")
        )
    return _sequence(
        rtl.name,
        "corner",
        [],
        [
            "    task body();",
            f"        {rtl.name}_transaction txn;",
            "        bit level = 0;",
            "        repeat (2) begin",
            f"            txn = {rtl.name}_transaction::type_id::create("
            'level ? "txn_ones" : "txn_zeros");',
            "            start_item(txn);",
            *fills,
            "            finish_item(txn);",
            "            level = !level;",
            "        end",
            "    endtask",
        ],
    )


def _lfsr_sequence(rtl: RTLModule, stimulus: StimulusConfig) -> List[str]:
    """Return the sequence whose input bits come from a 16-bit shift register."""
    fills = []
    for port in rtl.input_ports:
        each = f"            foreach (txn.{port.name}[i])" if port.is_array else ""
        place = f"txn.{port.name}{'[i]' if port.is_array else ''}"
        if each:
            fills.append(each)
        indent = "                " if each else "            "
        if port.width > 1:
            fills.append(f"{indent}for (int b = 0; b < {port.width}; b++) {place}[b] = next_bit();")
        else:
            fills.append(f"{indent}{place} = next_bit();")
    low, high = stimulus.lfsr_seed_range
    return _sequence(
        rtl.name,
        "lfsr",
        [
            "    // Draw a start value with randomize() before start()",
            f"    rand bit [15:0] seed = 16'd{low};",
            "    int length = 256;",
            "    bit [15:0] lfsr;",
            "",
            f"    constraint c_seed {{ seed inside {{[16'd{low}:16'd{high}]}}; }}",
            "",
        ],
        [
            "    // x^16 + x^14 + x^13 + x^11 + 1 visits every state but zero",
            "    function bit next_bit();",
            "        lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};",
            "        return lfsr[0];",
            "    endfunction",
            "",
            "    task body();",
            f"        {rtl.name}_transaction txn;",
            "        lfsr = seed;",
            "        for (int i = 0; i < length; i++) begin",
            f'            txn = {rtl.name}_transaction::type_id::create($sformatf("lfsr_%0d", i));',
            "            start_item(txn);",
            *fills,
            "            finish_item(txn);",
            "        end",
            "    endtask",
        ],
    )


def _emit_sequence(rtl: RTLModule, stimulus: StimulusConfig) -> str:
    """Return the sequences that the tests of the bench start.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    stimulus : StimulusConfig
        Number of random transactions, start values of the shift register and whether there
        is a sequence of corner cases.

    Returns
    -------
    str
        SystemVerilog.
    """
    lines = [SPDX_HEADER, f"// SC-NeuroCore UVM — Sequences for {rtl.name}", ""]
    lines += _random_sequence(rtl, stimulus)
    if stimulus.enable_corner_cases:
        lines += _corner_sequence(rtl)
    lines += _lfsr_sequence(rtl, stimulus)
    return "\n".join(lines)
