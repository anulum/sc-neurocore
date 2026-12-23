# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CDC synchroniser

"""Write a Verilog module that brings a signal or a word into another clock."""

from __future__ import annotations

from typing import Literal

from ...hdl_gen._ident import sanitize_ident

_RESETS = """\
    // The reset begins at once and ends in step with each clock.
    (* ASYNC_REG = "TRUE" *) reg [1:0] src_reset, dst_reset;
    wire src_rst = src_reset[1], dst_rst = dst_reset[1];
    always @(posedge {src} or posedge rst)
        if (rst) src_reset <= 2'b11;
        else src_reset <= {{src_reset[0], 1'b0}};
    always @(posedge {dst} or posedge rst)
        if (rst) dst_reset <= 2'b11;
        else dst_reset <= {{dst_reset[0], 1'b0}};
"""

_HANDSHAKE = """\
    // The word stays in this register until the other clock has taken it.
    reg {word}held;
    reg request;
    always @(posedge {src} or posedge src_rst)
        if (src_rst) begin
            held <= 0;
            request <= 1'b0;
        end else if ({name}_in_valid && {name}_in_ready) begin
            held <= {name}_in;
            request <= ~request;
        end

{request_chain}
    // A changed request announces a word; the changed answer lets the next one in.
    reg {word}taken;
    reg answer, arrived;
    always @(posedge {dst} or posedge dst_rst)
        if (dst_rst) begin
            taken <= 0;
            answer <= 1'b0;
            arrived <= 1'b0;
        end else begin
            arrived <= request_{last} != answer;
            answer <= request_{last};
            if (request_{last} != answer) taken <= held;
        end

{answer_chain}
    assign {name}_in_ready = !src_rst && answer_{last} == request;
    assign {name}_out = taken;
    assign {name}_out_valid = arrived;
"""


def _chain(source: str, name: str, word: str, stages: int, clock: str, reset: str) -> str:
    """Return the registers that take ``source`` into a clock, one behind the other."""
    registers = [f"{name}_{stage}" for stage in range(stages)]
    sources = [source, *registers]
    return "\n".join(
        [
            f'    (* ASYNC_REG = "TRUE" *) reg {word}{", ".join(registers)};',
            f"    always @(posedge {clock} or posedge {reset})",
            f"        if ({reset}) begin",
            *(f"            {register} <= 0;" for register in registers),
            "        end else begin",
            *(f"            {a} <= {b};" for a, b in zip(registers, sources, strict=False)),
            "        end",
            "",
        ]
    )


def generate_cdc_synchroniser(
    signal_name: str,
    *,
    width: int = 1,
    stages: int = 2,
    src_clock: str = "clk_src",
    dst_clock: str = "clk_dst",
    crossing: Literal["gray_coded", "handshake"] | None = None,
) -> str:
    """Write a module that brings a signal or a word into another clock.

    A register in the source clock feeds the crossing, so that no gate can send a glitch,
    and at least two registers in the destination clock follow. This is enough for one bit
    that keeps its level for more than one period of the destination clock. A shorter
    pulse can be missed, and the bits of a word can arrive in different cycles. For both,
    ``crossing`` names a safe way.

    Parameters
    ----------
    signal_name : str
        Name of the signal. The module is called ``cdc_sync_<signal_name>``.
    width : int, default=1
        Number of bits.
    stages : int, default=2
        Registers in each synchroniser: at least 2, more for a longer mean time between
        failures.
    src_clock : str, default="clk_src"
        Port of the source clock.
    dst_clock : str, default="clk_dst"
        Port of the destination clock.
    crossing : Literal["gray_coded", "handshake"] | None, default=None
        How a word crosses. ``"gray_coded"``: the caller guarantees that at most one bit of
        the word changes in each source cycle, as in a Gray code; the module cannot check
        it. ``"handshake"``: the module holds each accepted word until the other clock has
        taken it. This also suits a pulse of one bit. A word needs one of them.

    Returns
    -------
    str
        Verilog source with the ports ``<signal_name>_in`` and ``<signal_name>_out``. With
        ``"handshake"``, a word is accepted in a source cycle in which both
        ``<signal_name>_in_valid`` and ``<signal_name>_in_ready`` are high, and
        ``<signal_name>_out_valid`` is high for one destination cycle when it arrives. The
        output keeps the word until the next one.

    Raises
    ------
    ValueError
        If a word has no stated crossing, ``stages`` is below 2, ``width`` is below 1,
        ``crossing`` is unknown, or a name is not usable in Verilog or used twice.

    Notes
    -----
    The input ``rst`` resets both sides, whatever clock it comes from. The constraints of
    the design have to bound the paths between the clocks, for example with
    ``set_max_delay -datapath_only`` at the shorter clock period.
    """
    sanitize_ident(signal_name, context="signal name")
    sanitize_ident(src_clock, context="source clock")
    sanitize_ident(dst_clock, context="destination clock")
    if width < 1:
        raise ValueError(f"a signal needs at least one bit, got width={width}")
    if stages < 2:
        raise ValueError(f"a synchroniser needs at least two registers, got stages={stages}")
    if crossing not in (None, "gray_coded", "handshake"):
        raise ValueError(f"crossing must be 'gray_coded' or 'handshake', got {crossing!r}")
    if width > 1 and crossing is None:
        raise ValueError(
            f"the {width} bits of {signal_name} can arrive in different cycles: state "
            "crossing='gray_coded' if at most one of them changes at a time, or use "
            "crossing='handshake'"
        )
    word = f"[{width - 1}:0] " if width > 1 else ""
    chains = {"handshake": ("request", "answer")}.get(crossing or "", ("sync",))
    inner = ["src_reset", "dst_reset", "src_rst", "dst_rst", "source"]
    inner += ["held", "request", "taken", "answer", "arrived"]
    inner += [f"{chain}_{stage}" for chain in chains for stage in range(stages)]
    ports = [f"input  wire {src_clock}", f"input  wire {dst_clock}", "input  wire rst"]
    ports += [f"input  wire {word}{signal_name}_in", f"output wire {word}{signal_name}_out"]
    if crossing == "handshake":
        ports += [f"input  wire {signal_name}_in_valid", f"output wire {signal_name}_in_ready"]
        ports += [f"output wire {signal_name}_out_valid"]
    names = [port.split()[-1] for port in ports] + inner
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"the module would use a name twice: {', '.join(repeated)}")

    if crossing == "handshake":
        body = _HANDSHAKE.format(
            word=word,
            name=signal_name,
            src=src_clock,
            dst=dst_clock,
            last=stages - 1,
            request_chain=_chain("request", "request", "", stages, dst_clock, "dst_rst"),
            answer_chain=_chain("answer", "answer", "", stages, src_clock, "src_rst"),
        )
    else:
        body = "\n".join(
            [
                "    // The other clock samples this register, never a gate that could glitch.",
                f"    reg {word}source;",
                f"    always @(posedge {src_clock} or posedge src_rst)",
                "        if (src_rst) source <= 0;",
                f"        else source <= {signal_name}_in;",
                "",
                _chain("source", "sync", word, stages, dst_clock, "dst_rst"),
                f"    assign {signal_name}_out = sync_{stages - 1};",
                "",
            ]
        )
    kind = {None: "one bit", "gray_coded": "Gray-coded word", "handshake": "handshake"}[crossing]
    return "\n".join(
        [
            f"// Auto-generated CDC synchroniser for '{signal_name}'",
            "// SC-NeuroCore multi-clock domain support",
            f"// Stages: {stages}, Width: {width}-bit, Crossing: {kind}",
            "",
            f"module cdc_sync_{signal_name} (",
            ",\n".join(f"    {port}" for port in ports),
            ");",
            _RESETS.format(src=src_clock, dst=dst_clock),
            body,
            "endmodule",
            "",
        ]
    )
