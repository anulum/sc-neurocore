# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Machine-checked RTL property runner

"""Machine-check that an RTL module satisfies the assertions of its SystemVerilog checker.

Where :mod:`sc_neurocore.compiler.equivalence_check` proves two modules produce
identical outputs, this runner proves a *single* module satisfies its own safety
obligations: the SVA file holds a checker module with ``assume`` constraints on
the environment and ``assert`` obligations, and the design instantiates it on its
internal state, for example in an ``ifdef FORMAL`` block, a macro that ``read
-formal`` defines. A ``bind`` statement does not work: Yosys 0.33 ignores it and Yosys 0.70
refuses it. Given the RTL source, the assertion source, and the top module name,
the runner emits a ``.sby`` script, invokes ``sby``
(:mod:`sc_neurocore.compiler._sby_runner`), and parses the verdict into a
:class:`PropertyProofResult`. A design that no assertion reaches is an error, not
a proof.

A ``PASS`` is a real proof — for every environment behaviour allowed by the
``assume`` constraints, the ``assert`` obligations hold to the checked depth. A
``FAIL`` returns the failing assertion and the counterexample-trace path.

Bounded model checking (``mode="bmc"``) is the default and is *complete* for a
design that reaches a stationary state within the checked depth — for a bounded
accumulator that stops updating after a fixed number of steps, a BMC depth past
that step count exhausts the reachable state space. k-induction (``mode="prove"``)
proves an *unbounded* property in a way that does not scale with the step count,
but needs an inductive invariant: ``acc <= BOUND`` alone is not inductive (the
successor ``acc + step`` can exceed ``BOUND`` from an unreachable predecessor), so
without a strengthening reachable-state invariant such as
``acc <= step_count * per_step`` the induction step does not converge and the run
comes back *inconclusive* (``proven=False``, ``verdict="UNKNOWN"``, no
counterexample) rather than proved or disproved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ._sby_runner import formal_tools_available, raise_for_incomplete, run_sby_task

__all__ = ["PropertyProofResult", "formal_tools_available", "prove_property"]

#: Yosys ends with an error unless the elaborated design holds an assertion. Its versions
#: keep one as an ``$assert`` cell or as a ``$check`` cell of the flavour ``assert``.
_ASK_FOR_ASSERTION = "select -assert-min 1 t:$assert t:$check r:FLAVOR=assert %i %u"


@dataclass
class PropertyProofResult:
    """Outcome of a machine-checked RTL property proof.

    Attributes
    ----------
    proven : bool
        ``True`` when the checker proved that every assertion holds to ``depth``
        cycles under the SVA environment assumptions.
    verdict : str
        The raw SymbiYosys verdict (``"PASS"``, ``"FAIL"``, ``"ERROR"``, ...).
    mode : str
        ``"bmc"`` (bounded) or ``"prove"`` (k-induction).
    depth : int
        Checked depth in clock cycles.
    engine : str
        SMT engine used (e.g. ``"z3"``).
    returncode : int
        ``sby`` process exit code.
    counterexample : str | None, default=None
        Failing-assertion description on a ``FAIL`` verdict, else ``None``.
    trace_path : str | None, default=None
        Path to the counterexample VCD trace on ``FAIL``, else ``None``.
    summary : list[str], default=field(default_factory=list)
        The ``sby`` summary lines, retained for diagnostics.
    """

    proven: bool
    verdict: str
    mode: str
    depth: int
    engine: str
    returncode: int
    counterexample: str | None = None
    trace_path: str | None = None
    summary: list[str] = field(default_factory=list)


def _generate_property_sby(
    top: str,
    rtl_file: str,
    sva_file: str,
    *,
    depth: int,
    mode: str,
    engine: str,
) -> str:
    """Render a ``.sby`` script that reads the RTL and its checker and checks it.

    ``prep -top`` keeps only what the design instantiates. The script then asks for an
    assertion, because a run without one would pass and prove nothing.
    """
    return (
        "[tasks]\n"
        f"{mode}\n"
        "\n"
        "[options]\n"
        f"{mode}: mode {mode}\n"
        f"{mode}: depth {depth}\n"
        "\n"
        "[engines]\n"
        f"smtbmc {engine}\n"
        "\n"
        "[script]\n"
        f"read -formal {rtl_file}\n"
        f"read -sv -formal {sva_file}\n"
        f"prep -top {top}\n"
        f"{_ASK_FOR_ASSERTION}\n"
        "\n"
        "[files]\n"
        f"{rtl_file}\n"
        f"{sva_file}\n"
    )


def prove_property(
    rtl_verilog: str,
    sva_verilog: str,
    *,
    top: str,
    mode: Literal["bmc", "prove"] = "bmc",
    depth: int = 32,
    engine: str = "z3",
    timeout_s: float = 300.0,
    workdir: str | Path | None = None,
) -> PropertyProofResult:
    """Prove ``rtl_verilog`` satisfies the assertions in ``sva_verilog`` via SymbiYosys.

    Parameters
    ----------
    rtl_verilog : str
        Synthesisable Verilog source defining ``top``.
    sva_verilog : str
        SystemVerilog source of the checker module with the environment ``assume``
        constraints and the ``assert`` obligations. ``top`` or a module below it
        instantiates the checker; a ``bind`` statement does not reach the proof.
    top : str
        The RTL module name under verification.
    mode : Literal["bmc", "prove"], default="bmc"
        Bounded model checking (default, complete for state-stationary designs) or
        k-induction.
    depth : int, default=32
        BMC / induction depth in clock cycles.
    engine : str, default="z3"
        SMT engine of the ``smtbmc`` backend.
    timeout_s : float, default=300.0
        Wall-clock limit for the ``sby`` process.
    workdir : str | Path | None, default=None
        Directory for the generated sources and ``sby`` run tree. A temporary
        directory is created and left in place if omitted (caller cleans up).

    Returns
    -------
    PropertyProofResult
        The parsed verdict.

    Raises
    ------
    RuntimeError
        If the formal tools are absent, no assertion reaches the design, the
        ``sby`` run errors out (a tool or setup failure, distinct from a ``FAIL``
        disproof), or times out.
    """
    if not formal_tools_available(engine):
        raise RuntimeError(
            f"SymbiYosys ('sby'), Yosys ('yosys') and the '{engine}' SMT solver must be on PATH"
        )

    work = Path(workdir) if workdir is not None else Path.cwd() / f"{top}_property_work"
    work.mkdir(parents=True, exist_ok=True)

    rtl_file, sva_file = f"{top}.v", f"{top}_sva.sv"
    (work / rtl_file).write_text(rtl_verilog, encoding="utf-8")
    (work / sva_file).write_text(sva_verilog, encoding="utf-8")
    sby_name = f"{top}.sby"
    (work / sby_name).write_text(
        _generate_property_sby(top, rtl_file, sva_file, depth=depth, mode=mode, engine=engine),
        encoding="utf-8",
    )

    run = run_sby_task(work, sby_name, timeout_s=timeout_s)
    if "selection contains 0 elements" in run.stdout:
        raise RuntimeError(
            f"no assertion reaches the design '{top}', so there is nothing to prove: "
            "instantiate the checker module in it, for example in an ifdef FORMAL block"
        )
    raise_for_incomplete(run, what="property proof")
    if run.verdict == "PASS":
        return PropertyProofResult(
            proven=True,
            verdict=run.verdict,
            mode=mode,
            depth=depth,
            engine=engine,
            returncode=run.returncode,
            summary=run.summary,
        )
    if run.verdict == "FAIL":
        return PropertyProofResult(
            proven=False,
            verdict=run.verdict,
            mode=mode,
            depth=depth,
            engine=engine,
            returncode=run.returncode,
            counterexample=run.counterexample or "assertion failed",
            trace_path=run.trace_path,
            summary=run.summary,
        )
    # Inconclusive k-induction: the base case held but induction did not converge,
    # so nothing was proved and no counterexample exists — the property may hold.
    return PropertyProofResult(
        proven=False,
        verdict=run.verdict,
        mode=mode,
        depth=depth,
        engine=engine,
        returncode=run.returncode,
        summary=run.summary,
    )
