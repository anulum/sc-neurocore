# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HDL identifier validation helpers

"""Shared identifier policy used by the public HDL generation interface."""

from __future__ import annotations

import re
from collections.abc import Iterable

from sc_neurocore.refusals import AuthoredRefusal

_LONGEST_QUOTED = 80
_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")

# Equation state and parameter stems retain the original input contract.
# The complete keyword set applies to identifiers emitted verbatim.
_EQUATION_RESERVED = frozenset(
    (
        "always",
        "and",
        "assign",
        "automatic",
        "begin",
        "buf",
        "bufif0",
        "bufif1",
        "case",
        "casex",
        "casez",
        "deassign",
        "default",
        "disable",
        "edge",
        "else",
        "end",
        "endcase",
        "endfunction",
        "endgenerate",
        "endmodule",
        "endprimitive",
        "endspecify",
        "endtable",
        "endtask",
        "for",
        "force",
        "forever",
        "fork",
        "function",
        "generate",
        "genvar",
        "highz0",
        "highz1",
        "if",
        "initial",
        "inout",
        "input",
        "integer",
        "join",
        "localparam",
        "module",
        "nand",
        "negedge",
        "nor",
        "not",
        "notif0",
        "notif1",
        "or",
        "output",
        "parameter",
        "posedge",
        "primitive",
        "pull0",
        "pull1",
        "real",
        "realtime",
        "reg",
        "release",
        "repeat",
        "rtran",
        "rtranif0",
        "rtranif1",
        "scalared",
        "signed",
        "specify",
        "strong0",
        "strong1",
        "supply0",
        "supply1",
        "table",
        "task",
        "time",
        "tran",
        "tranif0",
        "tranif1",
        "tri",
        "tri0",
        "tri1",
        "triand",
        "trior",
        "trireg",
        "unsigned",
        "vectored",
        "wait",
        "wand",
        "weak0",
        "weak1",
        "while",
        "wire",
        "wor",
        "xnor",
        "xor",
    )
)

# IEEE 1364-2005 and IEEE 1800-2017, Annex B.
_VERILOG_RESERVED = _EQUATION_RESERVED | frozenset(
    (
        "accept_on",
        "alias",
        "always_comb",
        "always_ff",
        "always_latch",
        "assert",
        "assume",
        "before",
        "bind",
        "bins",
        "binsof",
        "bit",
        "break",
        "byte",
        "cell",
        "chandle",
        "checker",
        "class",
        "clocking",
        "cmos",
        "config",
        "const",
        "constraint",
        "context",
        "continue",
        "cover",
        "covergroup",
        "coverpoint",
        "cross",
        "defparam",
        "design",
        "dist",
        "do",
        "endchecker",
        "endclass",
        "endclocking",
        "endconfig",
        "endgroup",
        "endinterface",
        "endpackage",
        "endprogram",
        "endproperty",
        "endsequence",
        "enum",
        "event",
        "eventually",
        "expect",
        "export",
        "extends",
        "extern",
        "final",
        "first_match",
        "foreach",
        "forkjoin",
        "global",
        "iff",
        "ifnone",
        "ignore_bins",
        "illegal_bins",
        "implements",
        "implies",
        "import",
        "incdir",
        "include",
        "inside",
        "instance",
        "int",
        "interconnect",
        "interface",
        "intersect",
        "join_any",
        "join_none",
        "large",
        "let",
        "liblist",
        "library",
        "local",
        "logic",
        "longint",
        "macromodule",
        "matches",
        "medium",
        "modport",
        "nettype",
        "new",
        "nexttime",
        "nmos",
        "noshowcancelled",
        "null",
        "package",
        "packed",
        "pmos",
        "priority",
        "program",
        "property",
        "protected",
        "pulldown",
        "pullup",
        "pulsestyle_ondetect",
        "pulsestyle_onevent",
        "pure",
        "rand",
        "randc",
        "randcase",
        "randsequence",
        "rcmos",
        "ref",
        "reject_on",
        "restrict",
        "return",
        "rnmos",
        "rpmos",
        "s_always",
        "s_eventually",
        "s_nexttime",
        "s_until",
        "s_until_with",
        "sequence",
        "shortint",
        "shortreal",
        "showcancelled",
        "small",
        "soft",
        "solve",
        "specparam",
        "static",
        "string",
        "strong",
        "struct",
        "super",
        "sync_accept_on",
        "sync_reject_on",
        "tagged",
        "this",
        "throughout",
        "timeprecision",
        "timeunit",
        "type",
        "typedef",
        "union",
        "unique",
        "unique0",
        "until",
        "until_with",
        "untyped",
        "use",
        "uwire",
        "var",
        "virtual",
        "void",
        "wait_order",
        "weak",
        "wildcard",
        "with",
        "within",
    )
)


class HardwareNameRefused(AuthoredRefusal):
    """A name that generated hardware source cannot carry, with the reason for its author."""


def comment_text(text: str) -> str:
    """Return a text of the caller so that it stays inside a comment of generated source.

    Parameters
    ----------
    text : str
        Any text, such as the name of a node in a file that somebody sent.

    Returns
    -------
    str
        The text on one line. For a line break, another character without a printed form or
        a backslash stand a backslash, an ``x`` and the hexadecimal code. A blank parts the
        two characters that would end a block comment.

    Notes
    -----
    Write a word of your own in front of the text. Synthesis and lint tools read a comment
    that begins with certain words, such as ``synthesis``, as an instruction.
    """
    shown = "".join(
        character if character.isprintable() and character != "\\" else f"\\x{ord(character):02x}"
        for character in text
    )
    return shown.replace("*/", "* /")


def sanitize_ident(name: str, context: str = "identifier") -> str:
    """Validate an HDL identifier and return it unchanged.

    Parameters
    ----------
    name : str
        Case-sensitive ASCII name of one to 64 characters. The first must
        be a letter or underscore; the rest may also be digits. Names in
        the generator's reserved-word set are refused.
    context : str, default="identifier"
        Description included in the message of the refusal, such as
        ``"state variable"`` or ``"module name"``.

    Returns
    -------
    str
        The original name, without replacement, escaping or normalisation.

    Raises
    ------
    HardwareNameRefused
        If the name is outside the accepted syntax or is reserved. It is a
        ``ValueError``, and its text is written for the author of the name.

    Notes
    -----
    This is the shared project policy for generated HDL names, not a
    complete parser for escaped Verilog identifiers. It has no side effects
    and does not qualify the generated circuit or a synthesis target.
    """
    return _checked_ident(name, context, _VERILOG_RESERVED)


def equation_ident(name: str, *, state: bool) -> str:
    """Check a model stem and the derivative wire that can itself form a keyword.

    Parameters
    ----------
    name : str
        State or parameter name in the equation.
    state : bool
        Whether the compiler creates a derivative wire for this name.

    Returns
    -------
    str
        The unchanged name before the compiler adds a prefix or suffix.

    Raises
    ------
    HardwareNameRefused
        If the model name is invalid or its derivative is a keyword.
    """
    context = "state variable" if state else "parameter name"
    stem = _checked_ident(name, context, _EQUATION_RESERVED)
    # P_NAME, name_reg, name_next and name_out cannot be keywords.
    if state and f"d{stem}" in _VERILOG_RESERVED:
        raise HardwareNameRefused(
            f"Invalid state variable: {stem!r}. The derivative wire 'd{stem}' "
            "is a reserved word of Verilog."
        )
    return stem


def _checked_ident(name: str, context: str, reserved: frozenset[str]) -> str:
    """Enforce the syntax and the reserved words of the given use."""
    if not _IDENT_RE.fullmatch(name):
        shown = name if len(name) <= _LONGEST_QUOTED else f"{name[:_LONGEST_QUOTED]}…"
        raise HardwareNameRefused(
            f"Invalid {context}: {shown!r}. A hardware name has 1 to 64 ASCII letters, digits "
            "and underscores, and no digit comes first."
        )
    if name in reserved:
        raise HardwareNameRefused(f"Invalid {context}: {name!r}. It is a reserved word of Verilog.")
    return name


def checked_states(states: Iterable[str]) -> list[str]:
    """Return the names of the states, each of them a name that generated source can carry.

    A name that is no hardware identifier, or that is a keyword as it is or as a derivative,
    raises :class:`HardwareNameRefused` like :func:`equation_ident`.

    Parameters
    ----------
    states : Iterable[str]
        Names of the state variables, such as the keys of the equations.

    Returns
    -------
    list[str]
        The unchanged names in their order.
    """
    return [equation_ident(state, state=True) for state in states]
