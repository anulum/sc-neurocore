# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SymbiYosys formal verification flow

"""SymbiYosys formal verification utilities for compiled neuron modules.

Generates .sby configuration files for bounded model checking (BMC),
induction proofs, and reachability (cover) analysis.

For an end-to-end *machine-checked* equivalence proof — building the miter,
invoking ``sby``, and parsing the verdict — use
:func:`sc_neurocore.compiler.equivalence_check.prove_equivalence`, which drives
this flow to completion rather than only emitting the script.
"""

from __future__ import annotations

import re
from typing import Literal

from sc_neurocore.hdl_gen._ident import sanitize_ident

#: A file the script names: one path component of letters, digits, dots, underscores or hyphens.
_SCRIPT_FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
#: A solver or engine token.
_SCRIPT_TOKEN = re.compile(r"[a-z][a-z0-9_]{0,31}")


def generate_sby_script(
    module_name: str,
    *,
    sva_file: str | None = None,
    depth: int = 20,
    mode: Literal["bmc", "prove", "cover"] = "bmc",
    solver: str = "smtbmc",
    engine: str = "boolector",
    top: str | None = None,
    systemverilog: bool = False,
    assertions: int | None = None,
) -> str:
    """Generate a SymbiYosys ``.sby`` script for a circuit and its checks.

    Without ``top`` the job is for a neuron: it reads ``<module_name>.v`` from
    ``compile_to_verilog`` and the file of ``generate_sva``, makes the state registers and
    the next states of the neuron visible and takes ``<module_name>_formal``, which joins
    both, as its top.

    Parameters
    ----------
    module_name : str
        Module whose source file ``{module}.v`` the script reads.
    sva_file : str | None, default=None
        SystemVerilog assertions file. Defaults to ``{module}_sva.sv``.
    depth : int, default=20
        BMC / induction depth in clock cycles.
    mode : Literal["bmc", "prove", "cover"], default="bmc"
        ``"bmc"`` (bounded), ``"prove"`` (induction), ``"cover"``.
    solver : str, default="smtbmc"
        Solver backend (``"smtbmc"``, ``"aiger"``).
    engine : str, default="boolector"
        SMT engine (``"boolector"``, ``"z3"``, ``"yices"``).
    top : str | None, default=None
        Module that the proof starts from, where another module than ``<module_name>_formal``
        holds the design and its monitors. The design is then read as it is, with no register
        made visible.
    systemverilog : bool, default=False
        Read the source of the module as SystemVerilog instead of Verilog.
    assertions : int | None, default=None
        Number of assertions that the design has to hold. The run then ends with an error,
        and with no verdict, when the tools read more or fewer.

    Returns
    -------
    str
        Complete ``.sby`` configuration file.

    Raises
    ------
    ValueError
        If ``module_name`` or ``top`` is not a plain HDL identifier, ``sva_file`` is not a single
        file name, ``mode`` is none of the three, or ``solver`` or ``engine`` is not a lowercase
        token, so no argument can add a line or a directive to the script.
    """
    module_name = sanitize_ident(module_name, context="module name")
    expose = ""
    if top is None:
        top = f"{module_name}_formal"
        expose = f"hierarchy -check -top {module_name}\nproc\nexpose w:*_reg w:*_raw\n"
    top = sanitize_ident(top, context="top module name")
    if sva_file is not None and not _SCRIPT_FILE_NAME.fullmatch(sva_file):
        raise ValueError(f"Invalid SVA file name: {sva_file!r}")
    if mode not in ("bmc", "prove", "cover"):
        raise ValueError(f"Invalid mode: {mode!r}. It is 'bmc', 'prove' or 'cover'.")
    for label, token in (("solver", solver), ("engine", engine)):
        if not _SCRIPT_TOKEN.fullmatch(token):
            raise ValueError(f"Invalid {label}: {token!r}")
    if sva_file is None:
        sva_file = f"{module_name}_sva.sv"
    verilog_file = f"{module_name}.v"
    read_source = "read_verilog -sv -formal" if systemverilog else "read_verilog -formal"
    count = (
        ""
        if assertions is None
        else f"select -assert-count {assertions:d} t:$assert r:FLAVOR=assert %u\n"
    )

    return (
        f"# Auto-generated SymbiYosys script for {module_name}\n"
        f"# SC-NeuroCore formal verification flow\n"
        f"# Run: sby {module_name}.sby\n"
        f"\n"
        f"[options]\n"
        f"mode {mode}\n"
        f"depth {depth}\n"
        f"\n"
        f"[engines]\n"
        f"{solver} {engine}\n"
        f"\n"
        f"[script]\n"
        f"{read_source} {verilog_file}\n"
        f"{expose}"
        f"read_verilog -sv -formal {sva_file}\n"
        f"prep -top {top}\n"
        f"{count}"
        f"\n"
        f"[files]\n"
        f"{verilog_file}\n"
        f"{sva_file}\n"
    )
