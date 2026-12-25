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

from sc_neurocore.refusals import AuthoredRefusal

_LONGEST_QUOTED = 80
_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")

_VERILOG_RESERVED = frozenset(
    {
        "module",
        "always",
        "begin",
        "end",
        "assign",
        "wire",
        "reg",
        "input",
        "output",
        "inout",
        "parameter",
        "localparam",
        "generate",
        "genvar",
        "if",
        "else",
        "case",
        "endcase",
        "for",
        "while",
        "function",
        "task",
        "automatic",
        "initial",
        "posedge",
        "negedge",
        "edge",
        "or",
        "and",
        "not",
        "xor",
        "nand",
        "nor",
        "xnor",
        "buf",
        "bufif0",
        "bufif1",
        "notif0",
        "notif1",
        "tran",
        "tranif0",
        "tranif1",
        "rtran",
        "rtranif0",
        "rtranif1",
        "supply0",
        "supply1",
        "strong0",
        "strong1",
        "pull0",
        "pull1",
        "weak0",
        "weak1",
        "highz0",
        "highz1",
        "wait",
        "disable",
        "fork",
        "join",
        "repeat",
        "forever",
        "default",
        "casex",
        "casez",
        "deassign",
        "force",
        "release",
        "primitive",
        "endprimitive",
        "table",
        "endtable",
        "specify",
        "endspecify",
        "endmodule",
        "endfunction",
        "endtask",
        "endgenerate",
        "integer",
        "real",
        "realtime",
        "time",
        "tri",
        "tri0",
        "tri1",
        "triand",
        "trior",
        "trireg",
        "wand",
        "wor",
        "scalared",
        "vectored",
        "signed",
        "unsigned",
    }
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
    if not _IDENT_RE.fullmatch(name):
        shown = name if len(name) <= _LONGEST_QUOTED else f"{name[:_LONGEST_QUOTED]}…"
        raise HardwareNameRefused(
            f"Invalid {context}: {shown!r}. A hardware name has 1 to 64 ASCII letters, digits "
            "and underscores, and no digit comes first."
        )
    if name in _VERILOG_RESERVED:
        raise HardwareNameRefused(f"Invalid {context}: {name!r}. It is a reserved word of Verilog.")
    return name
