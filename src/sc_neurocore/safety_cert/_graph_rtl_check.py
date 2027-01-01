# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Graph RTL qualification for evidence packets

"""Qualify a graph's RTL against its independent reference by co-simulation and bounded proof."""

from __future__ import annotations

from typing import Any

from sc_neurocore.compiler._ir_equivalence_reference import Reference
from sc_neurocore.compiler.ir_equivalence import (
    DEFAULT_GRAPH_PROOF_TIMEOUT_SECONDS,
    check_graph_equivalence,
)
from sc_neurocore.safety_cert.dense_cosim import CosimError
from sc_neurocore.safety_cert.evidence_toolchain import _sha256
from sc_neurocore.safety_cert.graph_cosim import GraphCosimulation, cosimulate_graph

__all__ = ["check_graph_rtl"]


def check_graph_rtl(
    name: str,
    ir_text: str,
    verilog: str,
    reference: Reference,
    proof_limit: str | None,
    *,
    cycles: int,
    equivalence_depth: int | None,
    formal_timeout_s: float,
) -> tuple[GraphCosimulation, dict[str, Any], dict[str, bytes]]:
    """Co-simulate RTL against a graph's independent reference and run its bounded proof.

    Parameters
    ----------
    name : str
        Module name of the graph.
    ir_text : str
        Canonical IR text of the graph.
    verilog : str
        SystemVerilog under test.
    reference : Reference
        Independent reference prepared from the graph's ordinary compiler output.
    proof_limit : str | None
        Why bounded equivalence cannot run, or None when it can.
    cycles : int
        Cycles of the co-simulation stimulus.
    equivalence_depth : int | None
        Requested bounded proof frames, or None for the depth that observes every output.
    formal_timeout_s : float
        Wall-clock limit of the graph proof, capped by the compiler's proof deadline.

    Returns
    -------
    tuple[GraphCosimulation, dict[str, Any], dict[str, bytes]]
        The agreeing co-simulation, its proof record and any retained proof inputs.

    Raises
    ------
    ValueError
        The requested depth cannot run or cannot observe the graph's outputs.
    CosimError
        If the circuit differs from the reference in a cycle, or its bounded proof fails.

    Notes
    -----
    A called function raises ``sc_neurocore.safety_cert.dense_cosim.CosimError``: the simulator
    fails, the traces differ, or the bounded proof fails.
    """
    if proof_limit is not None and equivalence_depth is not None:
        raise ValueError(f"cannot run the requested bounded equivalence: {proof_limit}")
    depth = reference.minimum_depth if equivalence_depth is None else equivalence_depth
    if depth < reference.minimum_depth:
        raise ValueError(f"equivalence depth {depth} is too short; need {reference.minimum_depth}")
    result = cosimulate_graph(name, reference, verilog, cycles=cycles)
    if result.first_difference is not None:
        raise CosimError(f"graph co-simulation differs at cycle {result.first_difference}")
    if proof_limit is not None:
        return (
            result,
            {
                "verdict": "UNAVAILABLE",
                "reason": proof_limit,
                "mode": None,
                "depth": None,
                "engine": "none",
                "dut_sha256": _sha256(result.simulation_source.encode("utf-8")),
                "reference_sha256": _sha256(reference.verilog.encode("utf-8")),
            },
            {},
        )
    proof = check_graph_equivalence(
        name,
        ir_text,
        verilog,
        depth=depth,
        timeout_s=min(formal_timeout_s, DEFAULT_GRAPH_PROOF_TIMEOUT_SECONDS),
        retain_replay_inputs=True,
    )
    if proof.verdict == "FAIL":
        raise CosimError(f"the generated graph fails bounded equivalence at depth {proof.depth}")
    return result, proof.to_json(), proof.replay_inputs
