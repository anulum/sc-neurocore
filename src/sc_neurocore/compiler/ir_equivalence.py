# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bounded equivalence for compiler-emitted user IR

"""Prove the emitted graph boundary against an independent fixed-point reference."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sc_neurocore.hdl.binding import RtlReplay, verification_source

from ._ir_equivalence_reference import (
    ARITHMETIC_OPERATIONS,
    BIT_OBSERVATION_OPERATIONS,
    CONSTANT_KERNELS,
    MODEL_OPERATIONS,
    RESET_CYCLES,
    Reference,
    build_reference,
)
from .equivalence_check import formal_tools_available, prove_equivalence
from .equivalence_miter import parse_module_interface
from .guarantee_summary import summarize_ir_text

# Small graph checks must bound the caller's wait because solver cost can
# grow rapidly with the graph and the requested number of frames.
DEFAULT_GRAPH_PROOF_TIMEOUT_SECONDS = 300.0
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


@dataclass(frozen=True)
class GraphEquivalence:
    """A graph proof outcome bound to the exact reference and DUT sources.

    When requested, replay_inputs maps the four filenames from a passing job
    to the bytes SymbiYosys read. The ordinary proof record omits these bytes.
    """

    depth: int
    minimum_depth: int
    verdict: str
    dut_sha256: str
    reference_sha256: str
    reason: str | None = None
    counterexample: str | None = None
    engine: str = "abc bmc3"
    runtime_checks: int = 0
    replay_inputs: dict[str, bytes] = field(default_factory=dict, repr=False, compare=False)

    @property
    def proven(self) -> bool:
        """Return whether the asserted graph outputs passed the full requested bound."""
        return self.verdict == "PASS"

    def to_json(self) -> dict[str, object]:
        """Return the proof record stored in the guarantee summary."""
        return {
            "mode": "bmc",
            "engine": self.engine,
            "flattened": True,
            "depth": self.depth,
            "minimum_depth": self.minimum_depth,
            "reset_cycles": RESET_CYCLES,
            "verdict": self.verdict,
            "dut_sha256": self.dut_sha256,
            "reference_sha256": self.reference_sha256,
            "reason": self.reason,
            "counterexample": self.counterexample,
            **(
                {"scope": "synthesized_outputs", "simulation_runtime_checks": self.runtime_checks}
                if self.runtime_checks
                else {}
            ),
        }


def _admit_operations(summary: dict[str, Any]) -> None:
    """Refuse any computation outside the exact parameters of its library evidence."""
    for entry in summary["operations"]:
        operation = entry["operation"]
        if operation in MODEL_OPERATIONS and not any(
            evidence["class"] == "FORMAL" for evidence in entry["guarantees"]
        ):
            raise ValueError(f"{operation} is outside the library's exact formal parameters")


def _digest(text: str) -> str:
    """Return the source identity exactly as passed to the proof runner."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_graph_reference(name: str, ir: str, verilog: str) -> Reference:
    """Admit a canonical IR graph and match its entire emitted port list.

    Parameters
    ----------
    name : str
        Verified graph's module name.
    ir : str
        Canonical text emitted by the native IR printer.
    verilog : str
        Exact emitted top-level source.

    Returns
    -------
    Reference
        Independent graph model, its interface, and its generated reference RTL.

    Raises
    ------
    ValueError
        A name, operation, parameter or port falls outside the reference domain.
    """
    if not _IDENTIFIER.fullmatch(name) or name == "equiv_miter":
        raise ValueError("bounded IR equivalence requires an unreserved SystemVerilog module name")
    _admit_operations(summarize_ir_text(name, ir, verilog))
    reference = build_reference(name, ir)
    if parse_module_interface(verilog, name) != list(reference.ports):
        raise ValueError("the emitted port list differs from the independent graph interface")
    return reference


def check_graph_equivalence(
    name: str,
    ir: str,
    verilog: str,
    *,
    depth: int,
    timeout_s: float = DEFAULT_GRAPH_PROOF_TIMEOUT_SECONDS,
    retain_replay_inputs: bool = False,
    replay: RtlReplay | None = None,
) -> GraphEquivalence:
    """Check all visible outputs of a verified canonical IR graph with SymbiYosys.

    Parameters
    ----------
    name : str
        The verified graph's module name.
    ir : str
        Canonical IR text from the native graph printer.
    verilog : str
        The exact SystemVerilog to check and emit as the graph top.
    depth : int
        Number of frames the bounded model checker examines, including reset.
    timeout_s : float
        Limit for external proof execution, in seconds. Defaults to 300.
    replay : RtlReplay or None
        Independent binding for device-specific RTL.
    retain_replay_inputs : bool, default False
        Retain the exact job, miter, DUT and reference from a successful run.

    Returns
    -------
    GraphEquivalence
        A proof, counterexample, unavailable tool, or inconclusive result.

    Raises
    ------
    ValueError
        If the graph or bounds cannot establish an observable comparison.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("the equivalence timeout must be positive and finite")
    reference = prepare_graph_reference(name, ir, verilog)
    # The miter samples registered outputs after the transition has taken effect.
    minimum = reference.minimum_depth
    if depth < minimum:
        raise ValueError(
            f"equivalence depth {depth} is too short to observe this graph; need {minimum}"
        )

    if replay is not None and replay.ir != ir:
        raise ValueError("proof graph differs from bound graph")
    source = verification_source(verilog, replay)
    source_digest, reference_digest = _digest(source), _digest(reference.verilog)
    runtime_checks = len(reference.checks)
    if not reference.outputs:
        return GraphEquivalence(
            depth,
            minimum,
            "UNAVAILABLE",
            source_digest,
            reference_digest,
            reason="the simulation checks have no synthesised data output to compare",
            engine="none",
            runtime_checks=runtime_checks,
        )
    # ABC bmc3 rejects combinational networks.
    use_smt = (
        runtime_checks > 0
        or any(node.kind in {"word", "state", "dense_forward"} for node in reference.operations)
        or (
            reference.delay == 0
            and any(
                node.kind in CONSTANT_KERNELS | BIT_OBSERVATION_OPERATIONS | ARITHMETIC_OPERATIONS
                for node in reference.operations
            )
        )
    )
    solver = "yices" if use_smt else "yosys-abc"
    engine = "smtbmc yices" if use_smt else "abc bmc3"
    if not formal_tools_available(solver):
        executable = "yices-smt2" if use_smt else solver
        return GraphEquivalence(
            depth,
            minimum,
            "UNAVAILABLE",
            source_digest,
            reference_digest,
            reason=f"SymbiYosys, Yosys and {executable} are required on PATH",
            engine=engine,
            runtime_checks=runtime_checks,
        )
    replay_inputs: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="scn-ir-equivalence-") as workdir:
        work = Path(workdir)
        try:
            result = prove_equivalence(
                source,
                reference.verilog,
                list(reference.ports),
                dut_top=name,
                ref_top=reference.top,
                engine=solver,
                depth=depth,
                reset_cycles=RESET_CYCLES,
                timeout_s=timeout_s,
                workdir=work,
                flatten=True,
                abc_bmc=not use_smt,
                synthesis_dut=bool(runtime_checks),
            )
        except (OSError, RuntimeError) as error:
            reason = str(error).split("\n", 1)[0] or type(error).__name__
            return GraphEquivalence(
                depth,
                minimum,
                "INCONCLUSIVE",
                source_digest,
                reference_digest,
                reason=reason,
                engine=engine,
                runtime_checks=runtime_checks,
            )
        if retain_replay_inputs and result.proven and result.returncode == 0:
            replay_inputs = {
                filename: (work / filename).read_bytes()
                for filename in (
                    "equiv_miter.sby",
                    "equiv_miter.v",
                    f"{name}.v",
                    f"{reference.top}.v",
                )
            }
    if result.verdict not in {"PASS", "FAIL"} or (
        result.verdict == "PASS" and result.returncode != 0
    ):
        return GraphEquivalence(
            depth,
            minimum,
            "INCONCLUSIVE",
            source_digest,
            reference_digest,
            reason=f"solver returned {result.verdict} with exit status {result.returncode}",
            engine=engine,
            runtime_checks=runtime_checks,
        )
    return GraphEquivalence(
        depth,
        minimum,
        result.verdict,
        source_digest,
        reference_digest,
        counterexample=result.counterexample,
        engine=engine,
        runtime_checks=runtime_checks,
        replay_inputs=replay_inputs,
    )
