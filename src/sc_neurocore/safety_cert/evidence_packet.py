# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hash-bound evidence packet for one generated design

"""Export and verify a hash-bound evidence packet for one generated design.

:func:`export_evidence_packet` accepts the dense layer shape or a graph admitted
by the compiler's independent reference for its supported operations. It writes:

``design.sc``, ``design.sv``
    The IR text exactly as given and the SystemVerilog the engine emits from it.
``design.guarantees.json``, ``design.guarantees.txt``
    The guarantee summary of :mod:`sc_neurocore.compiler.guarantee_summary`.
``parameters.json``
    Q formats, seeds of every encoder, geometry and constants read from the IR.
``cosim/``
    The stimulus, the Python reference trace, the RTL trace, the testbench and the
    verdict with the first differing cycle. The standalone Dense packet carries the
    exact simulated primitive sources. Dense and admitted graph packets record
    their Icarus testbench top and compilation order.
``formal/``
    For every library module the summary classifies ``FORMAL`` or ``PROVEN AT OTHER
    PARAMETERS``, and for every library module inside a ``CO-SIMULATED ONLY`` module,
    its committed SymbiYosys job run in a scratch copy outside the checkout, with
    verdict, mode, depth, engine, assumptions and digests of the log and job sources.
    The exact declared inputs, original layout and invocation metadata support replay;
    a job that cannot run here is recorded as unavailable with the reason. Each
    co-simulated-only module is recorded with that boundary. An admitted graph
    also records a bounded top-level verdict and the exact reference source.
    For a passing graph proof it retains the generated SymbiYosys job and its inputs.
``synthesis/``
    The Yosys report of :func:`sc_neurocore.studio.synthesis.run_synthesis` for the
    top level with its primitives, or the reason it is unavailable. The iCE40
    and ECP5 targets include a place-and-route report and comparison against
    applicable engine estimates. Calibrated Zynq parts capture Vivado synthesis
    and route reports. ECP5 and Zynq packets include the exact target RTL.
    Completed iCE40 and ECP5 routes retain the original Yosys and nextpnr inputs.
``tools.json``, ``source.json``
    Tool, Python, package and engine versions; the package version and, from a Git
    checkout, its commit and whether the tree is dirty.
``evidence.json``, ``evidence.txt``
    The verdicts and the boundary statement: what the packet establishes and what it
    does not.
``manifest.json``
    Every other member with its SHA-256 and size, and the content digest of that list
    computed by :class:`sc_neurocore.safety_cert.evidence.EvidenceBag`.

:func:`verify_evidence_packet` re-reads and re-hashes every member and refuses a missing
member, an extra file, an altered member, a symbolic link or a manifest whose digest
does not match its list. Retained formal inputs must match their replay metadata.
With an independently supplied manifest digest, it also
checks that the verified member list belongs to that exact export.

The toolchain runs a packet records live in
:mod:`sc_neurocore.safety_cert.evidence_toolchain`; this module re-exports their public
names as the same objects.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from sc_neurocore.compiler.guarantee_summary import (
    render_guarantee_text,
    summarize_ir_text,
    verilog_value,
)
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._cosim_packet_evidence import (
    COSIM_FILES,
    cosimulation_established,
    cosimulation_problem,
    cosimulation_summary_line,
)
from sc_neurocore.safety_cert._formal_replay import (
    FORMAL_REPORT,
    GRAPH_FORMAL_REPORT,
    _formal_log_problem,
    formal_replay_problem,
    write_graph_replay,
)
from sc_neurocore.safety_cert._graph_rtl_check import check_graph_rtl
from sc_neurocore.safety_cert._route_replay import (
    ECP5_RAW_REPORT,
    ICE40_RAW_REPORT,
    ROUTE_REPORT,
    route_replay_problem,
)
from sc_neurocore.safety_cert._route_summary import (
    EVIDENCE_SUMMARY,
    EVIDENCE_TEXT,
    SUMMARY_FILES,
    route_summary_problem,
    routing_outcome,
    routing_statement,
)
from sc_neurocore.safety_cert._vivado_replay import VIVADO_REPLAY_REPORTS
from sc_neurocore.safety_cert._vivado_route_evidence import ZYNQ_TARGETS
from sc_neurocore.safety_cert.dense_cosim import (
    TESTBENCH_MODULE,
    CosimResult,
    UnsupportedDesignError,
    cosimulate,
    parse_dense_design,
)
from sc_neurocore.safety_cert.evidence import EvidenceBag, EvidenceItem
from sc_neurocore.safety_cert.evidence_toolchain import (
    TOOLS as TOOLS,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    FormalTarget as FormalTarget,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    _sha256,
    _write_json,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    checkout_root as checkout_root,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    place_and_route as place_and_route,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    run_formal_job as run_formal_job,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    source_identity as source_identity,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    synthesize as synthesize,
)
from sc_neurocore.safety_cert.evidence_toolchain import (
    tool_versions as tool_versions,
)
from sc_neurocore.safety_cert.graph_cosim import (
    GraphCosimulation,
    prepare_graph_simulation,
)

__all__ = [
    "CONTAINED_MODULES",
    "MANIFEST",
    "SCHEMA",
    "FormalTarget",
    "PacketExport",
    "PacketVerification",
    "boundary_statement",
    "checkout_root",
    "export_evidence_packet",
    "formal_targets",
    "place_and_route",
    "run_formal_job",
    "source_identity",
    "synthesize",
    "tool_versions",
    "verify_evidence_packet",
]

SCHEMA = "sc-neurocore.evidence-packet.v1"
"""Schema identifier of the manifest and the evidence summary."""

MANIFEST = "manifest.json"
"""File name of the manifest inside a packet."""

CONTAINED_MODULES: Mapping[str, tuple[str, ...]] = {
    "sc_dense_matrix_layer": (
        "sc_bitstream_encoder",
        "sc_bitstream_synapse",
        "sc_dotproduct_to_current",
        "sc_lif_neuron",
    ),
}
"""Library modules instantiated under the default elaboration used by packet export."""


_CATEGORIES = (
    ("design.", "design", "Design artefact"),
    ("parameters.json", "design", "Q formats, seeds and constants read from the IR"),
    ("cosim/", "test", "Co-simulation of the emitted top level against the Python reference"),
    ("formal/", "formal", "Formal job record or log"),
    ("synthesis/target.sv", "design", "Target RTL used for out-of-context routing"),
    ("synthesis/route.tcl", "design", "Vivado script used for out-of-context routing"),
    ("synthesis/pnr_report.json", "report", "Place-and-route resource and timing feedback"),
    (
        "synthesis/estimate_vs_real.json",
        "report",
        "Engine static estimate against the routed result",
    ),
    ("synthesis/", "report", "Synthesis record or report"),
    ("tools.json", "report", "Tool, Python, package and engine versions"),
    ("source.json", "report", "Package version and source checkout identity"),
    ("evidence.", "report", "Verdicts and boundary statement"),
)


@dataclass(frozen=True)
class PacketExport:
    """Outcome of :func:`export_evidence_packet`.

    Attributes
    ----------
    directory : Path
        The packet directory.
    manifest_sha256 : str
        Content digest of the manifest's member list.
    members : int
        Number of members listed in the manifest.
    cosim_agrees : bool
        Whether the RTL trace equalled the reference on every cycle.
    first_difference : int or None
        First differing cycle, or ``None``.
    """

    directory: Path
    manifest_sha256: str
    members: int
    cosim_agrees: bool
    first_difference: int | None


@dataclass(frozen=True)
class PacketVerification:
    """Outcome of :func:`verify_evidence_packet`.

    Attributes
    ----------
    directory : Path
        The checked directory.
    ok : bool
        Whether no problem was found.
    problems : tuple of str
        Every problem found, one per line.
    members : int
        Number of members the manifest lists.
    manifest_sha256 : str or None
        The digest the manifest records, when it could be read.
    """

    directory: Path
    ok: bool
    problems: tuple[str, ...]
    members: int
    manifest_sha256: str | None


def formal_targets(summary: Mapping[str, Any]) -> tuple[list[FormalTarget], list[dict[str, Any]]]:
    """Return the formal jobs a summary calls for and the co-simulated-only boundaries.

    Parameters
    ----------
    summary : Mapping[str, Any]
        A guarantee summary of :func:`sc_neurocore.compiler.guarantee_summary.summarize_ir_text`.

    Returns
    -------
    tuple
        The jobs to run, one per module, and one boundary record per co-simulated-only
        operation.
    """
    targets: dict[str, FormalTarget] = {}
    boundaries: list[dict[str, Any]] = []
    for entry in summary["operations"]:
        for guarantee in entry["guarantees"]:
            kind = guarantee["class"]
            test = None
            if kind in {"FORMAL", "PROVEN AT OTHER PARAMETERS"}:
                targets.setdefault(
                    entry["module"],
                    FormalTarget(
                        entry["module"],
                        guarantee["job"],
                        f"named by the guarantee summary for {entry['id']} {entry['operation']}",
                        guarantee,
                    ),
                )
                test = guarantee.get("cosimulation_test")
            elif kind == "CO-SIMULATED ONLY":
                test = guarantee["test"]
            if test is None:
                continue
            module = entry["module"]
            formal_children = CONTAINED_MODULES.get(module, ())
            contained = formal_children
            if (
                module == "sc_dense_matrix_layer"
                and verilog_value(
                    guarantee.get("instance_parameters", {}).get("USE_CONSTANT_CURRENT", "0")
                )
                != 0
            ):
                formal_children = tuple(
                    child for child in formal_children if child != "sc_dotproduct_to_current"
                )
                contained = tuple(sorted((*formal_children, "sc_dense_current_lookup")))
            if kind != "FORMAL":
                boundaries.append(
                    {
                        "module": module,
                        "operation": f"{entry['id']} {entry['operation']}",
                        "class": "CO-SIMULATED ONLY",
                        "test": test,
                        "contained_modules": list(contained),
                        "statement": (
                            f"The composition of this {module} instance is covered by "
                            "co-simulation. The named formal jobs use their stated harnesses "
                            "and parameters."
                        ),
                    }
                )
            for name in formal_children:
                targets.setdefault(
                    name,
                    FormalTarget(name, f"hdl/formal/{name}.sby", f"instantiated inside {module}"),
                )
    return list(targets.values()), boundaries


def boundary_statement(
    cosim: Mapping[str, Any],
    formal: Sequence[Mapping[str, Any]],
    boundaries: Sequence[Mapping[str, Any]],
    synthesis: Mapping[str, Any],
    *,
    graph_proof: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Say what a packet establishes and what it does not.

    Parameters
    ----------
    cosim : Mapping[str, Any]
        Co-simulation verdict of :meth:`CosimResult.verdict`.
    formal : Sequence[Mapping[str, Any]]
        Formal job records of :func:`run_formal_job`.
    boundaries : Sequence[Mapping[str, Any]]
        Co-simulated-only records of :func:`formal_targets`.
    synthesis : Mapping[str, Any]
        Synthesis record of :func:`synthesize`, with the record of
        :func:`place_and_route` under ``place_and_route`` when one was made.
    graph_proof : Mapping[str, Any] or None, optional
        Bounded equivalence verdict for the exact simulated top level, when requested.

    Returns
    -------
    dict
        ``establishes`` and ``does_not_establish``, each a list of sentences.
    """
    establishes = [
        "design.sc is the IR text given to the exporter and design.sv is the SystemVerilog "
        "this installation's engine emitted from it; manifest.json binds every member by "
        "its SHA-256 and size.",
    ]
    checks = cosim.get("runtime_checks")
    establishes.extend(cosimulation_established(cosim, graph=graph_proof is not None))
    missing: list[str] = []
    if graph_proof is not None and graph_proof["verdict"] == "PASS":
        proof_scope = " for synthesised outputs" if checks else ""
        establishes.append(
            f"The exact simulated top level passed bounded equivalence{proof_scope} at "
            f"depth {graph_proof['depth']} with {graph_proof['reset_cycles']} reset frames."
        )
    for record in formal:
        if record.get("status") != "run":
            missing.append(
                f"No formal result for {record['module']}: {record['job']} was not run "
                f"({record['reason']})."
            )
        elif record.get("verdict") != "PASS":
            missing.append(
                f"No formal result for {record['module']}: {record['job']} ran with verdict "
                f"{record.get('verdict')}, which proves nothing."
            )
        else:
            finding = (
                f"{record['job']} ran for {record['module']} with verdict PASS "
                f"({record['mode']}, depth {record['depth']}, engine "
                f"{record['engine'] or 'default'}), in its own harness at the harness's "
                "parameters, under the recorded assumptions."
            )
            if record["mode"] == "prove":
                finding += " The proved harness properties apply for arbitrary cycle counts."
            if "property_scope" in record:
                finding += f" {record['property_scope']}"
            establishes.append(finding)
        if record.get("proved_source_equals_simulated_primitive") is False:
            missing.append(
                f"No formal result for the simulated {record['module']}: {record['job']} "
                f"reads hdl/{record['module']}.v, which differs from the packaged "
                f"{record['module']}.v primitive the co-simulation used."
            )
    if synthesis["status"] == "completed":
        if synthesis.get("tool") == "vivado":
            establishes.append(
                f"Vivado synthesised the {synthesis['target']} core out of context. "
                f"Resource counts are in {synthesis['report']}."
            )
        else:
            establishes.append(
                f"Yosys synthesis for the {synthesis['target']} target completed; its resource "
                "counts are in synthesis/yosys_report.json."
            )
    else:
        missing.append(
            f"No synthesis result: synthesis {synthesis['status']} ({synthesis['reason']})."
        )
    routed = synthesis.get("place_and_route")
    established, statement = routing_statement(routed)
    (establishes if established else missing).append(statement)
    formal_limit = (
        "No formal proof of the generated top level, nor of a library module at "
        "parameters other than those its harness proves."
        if graph_proof is None
        else "No formal result extends a library module's guarantee beyond its harness parameters."
    )
    if graph_proof is not None and graph_proof["verdict"] != "PASS":
        missing.append(f"No formal proof of the generated top level ({graph_proof['reason']}).")
    excluded = [
        *missing,
        "Formal results apply to the stated harness parameters and assumptions. "
        "Bounded checks apply through their stated depth.",
        formal_limit,
        "Co-simulation covers the recorded inputs, cycles and seeds. Stochastic "
        "bitstream estimates have no established error bound.",
        "No measured power, timing or behaviour on hardware. Routed timing describes "
        "the tool's static analysis of the routed design. The iCE40 report compares "
        "the core's port count against package pins.",
        "Synthesis figures are estimates of the named tool and version for the named "
        "target, not measurements.",
        "No authenticity: the manifest is a digest list, not a signature. Verification "
        "detects a changed, missing or added member, but anyone can rewrite a packet "
        "together with its manifest; compare manifest_sha256 with a copy held "
        "independently of the packet.",
    ]
    if checks:
        excluded.append(
            "Runtime check evidence covers the recorded stimulus through its first termination. "
            "An available bounded graph proof covers synthesised outputs."
        )
    for boundary in boundaries:
        excluded.append(boundary["statement"])
    return {"establishes": establishes, "does_not_establish": excluded}


_ESTABLISHES_HEADING = "This packet establishes:"
_LIMITATIONS_HEADING = "This packet does not establish:"


def _render_boundary(boundary: Mapping[str, Sequence[str]]) -> str:
    """Render both guarantee sections from the machine-readable boundary."""
    return "\n".join(
        [
            _ESTABLISHES_HEADING,
            *(f"- {sentence}" for sentence in boundary["establishes"]),
            "",
            _LIMITATIONS_HEADING,
            *(f"- {sentence}" for sentence in boundary["does_not_establish"]),
        ]
    )


def _text_boundary_problem(members: Mapping[str, bytes]) -> str | None:
    """Check the placement and order of every established claim and limitation."""
    if EVIDENCE_SUMMARY not in members:
        return None

    summary = json.loads(members[EVIDENCE_SUMMARY])
    boundary = summary["boundary"]
    if any(not isinstance(boundary[key], list) for key in ("establishes", "does_not_establish")):
        return "evidence.json guarantee sections must be ordered lists"
    expected = _render_boundary(boundary).splitlines()
    text = members[EVIDENCE_TEXT].decode("utf-8").splitlines()
    if (
        text.count(_ESTABLISHES_HEADING) != 1
        or text.count(_LIMITATIONS_HEADING) != 1
        or text[text.index(_ESTABLISHES_HEADING) :] != expected
    ):
        return "evidence.txt guarantee sections do not match evidence.json"
    return None


def _formal_headlines(summary: Mapping[str, Any]) -> list[str]:
    """Render the retained library and top-level formal outcomes."""
    lines: list[str] = []
    for record in summary["formal"]:
        outcome = record.get("verdict") or f"unavailable ({record.get('reason')})"
        lines.append(f"Formal {record['module']}: {outcome}")
    if graph_proof := summary.get("graph_equivalence"):
        detail = (
            graph_proof["reason"]
            if graph_proof["depth"] is None
            else f"depth {graph_proof['depth']}"
        )
        lines.append(f"Top-level bounded equivalence: {graph_proof['verdict']} ({detail})")
    return lines


def _formal_publication_problem(
    report_bytes: bytes | None,
    graph_bytes: bytes | None,
    members: Mapping[str, bytes],
    logs: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Require published formal outcomes to agree with the retained records."""
    if EVIDENCE_SUMMARY not in members:
        return None
    if report_bytes is None:
        return "evidence summary has no formal report"

    library = json.loads(report_bytes)
    graph = json.loads(graph_bytes) if graph_bytes is not None else None
    summary = json.loads(members[EVIDENCE_SUMMARY])
    limited = library.get("co_simulated_only")
    if (
        summary.get("formal") != library["jobs"]
        or not isinstance(limited, list)
        or summary.get("co_simulated_only") != limited
        or summary.get("graph_equivalence") != graph
    ):
        return "evidence summary does not match the retained formal reports"
    for record in library["jobs"]:
        if problem := _formal_log_problem(record, logs, manifest):
            return problem

    text = members[EVIDENCE_TEXT].decode("utf-8").splitlines()
    try:
        headlines = "\n".join(_formal_headlines(summary)).splitlines()
    except (KeyError, TypeError):
        return "formal report cannot be rendered"
    end = 2 + len(headlines)
    if end >= len(text) or text[2:end] != headlines or not text[end].startswith("Synthesis ("):
        return "evidence.txt does not match the retained formal outcomes"
    return None


def _render_text(summary: Mapping[str, Any]) -> str:
    """Render the evidence summary for people."""
    lines = [
        f"Evidence packet of {summary['graph']} ({summary['schema']})",
        cosimulation_summary_line(summary["cosim"]),
    ]
    lines.extend(_formal_headlines(summary))
    synthesis = summary["synthesis"]
    lines.append(f"Synthesis ({synthesis['target']}): {synthesis['status']}")
    lines.append(routing_outcome(synthesis["place_and_route"]))
    lines.extend(("", _render_boundary(summary["boundary"])))
    return "\n".join(lines) + "\n"


def _category(path: str) -> tuple[str, str]:
    """Return the evidence category and description of a member path."""
    return next((c, d) for prefix, c, d in _CATEGORIES if path.startswith(prefix))


def _write_cosim(directory: Path, result: CosimResult) -> dict[str, Any]:
    """Write the co-simulation members and return the verdict."""
    cosim = directory / "cosim"
    _write_json(cosim / "stimulus.json", [list(words) for words in result.stimulus])
    _write_json(cosim / "reference_trace.json", [row.to_json() for row in result.reference])
    _write_json(cosim / "rtl_trace.json", [row.to_json() for row in result.rtl])
    (cosim / "testbench.sv").write_bytes(result.testbench.encode("utf-8"))
    primitives = cosim / "primitives"
    primitives.mkdir()
    for name, data in result.primitive_sources.items():
        (primitives / name).write_bytes(data)
    verdict = result.verdict()
    verdict["replay"] = {
        "top": TESTBENCH_MODULE,
        "sources": [
            "design.sv",
            "cosim/testbench.sv",
            *(f"cosim/primitives/{name}" for name in result.primitive_sources),
        ],
    }
    _write_json(cosim / "verdict.json", verdict)
    return verdict


def export_evidence_packet(
    graph_text: str,
    out_dir: Path,
    *,
    cycles: int = 256,
    synthesis_target: str = "ice40",
    clock_mhz: int = 12,
    formal_timeout_s: float = 1800.0,
    equivalence_depth: int | None = None,
    repository: Path | None = None,
    pnr_timeout_s: float,
) -> PacketExport:
    """Write a dense layer or admitted graph's evidence packet into a new directory.

    Parameters
    ----------
    graph_text : str
        IR text for a Dense layer or a graph with an independent reference.
    out_dir : Path
        Directory to create; an existing one must be empty.
    cycles : int, default 256
        Cycles of the co-simulation stimulus.
    synthesis_target : str, default "ice40"
        Yosys synthesis and place-and-route target.
    clock_mhz : int, default 12
        Clock the routed timing is judged at; must be positive.
    formal_timeout_s : float, default 1800.0
        Wall-clock limit of each formal job. The graph solver also has the
        compiler's bounded equivalence deadline.
    equivalence_depth : int or None, optional
        Requested bounded proof frames for a graph with an independent
        reference. By default use the depth required to observe its outputs.
    repository : Path or None, optional
        Source checkout holding the formal jobs and the Git identity; the checkout this
        package runs from when omitted, if any.
    pnr_timeout_s : float
        Limit for each Yosys and nextpnr run of the place and route, set for the
        executing host.

    Returns
    -------
    PacketExport
        Directory, manifest digest, member count and co-simulation outcome.

    Raises
    ------
    ValueError
        The text is not valid IR, fails verification, contains an unsupported operation,
        or ``out_dir`` exists and is not an empty directory.
    sc_neurocore.safety_cert.dense_cosim.SimulatorUnavailableError
        Icarus Verilog is not installed.
    sc_neurocore.safety_cert.dense_cosim.CosimError
        The simulator fails, or top-level evidence demonstrates a mismatch.
    """
    from sc_neurocore_engine import parse_ir

    graph = parse_ir(graph_text)
    problems = graph.verify()
    if problems:
        raise ValueError("the graph fails IR verification: " + "; ".join(problems))
    if clock_mhz <= 0:
        raise ValueError("clock_mhz must be positive")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"{out_dir} exists and is not an empty directory")
    artifact = RtlArtifact.emit(graph)
    canonical, verilog = artifact.ir_text, artifact.verilog
    summary = summarize_ir_text(artifact.name, canonical, artifact)
    graph_proof: dict[str, Any] | None = None
    graph_replay: dict[str, bytes] = {}
    result: CosimResult | GraphCosimulation
    design = None
    if any(entry["operation"] == "sc.dense_forward" for entry in summary["operations"]):
        try:
            design = parse_dense_design(canonical)
        except UnsupportedDesignError:
            # The standalone trace needs internal probes. Composed graphs use their
            # actual output ports and simulation checks as observability boundaries.
            pass
    if design is not None:
        if equivalence_depth is not None:
            raise ValueError("the dense packet uses its library proofs without a graph proof depth")
        result = cosimulate(design, verilog, cycles=cycles)
        parameters = design.to_parameters()
        source = verilog + b"".join(result.primitive_sources.values()).decode("utf-8")
    else:
        try:
            reference, proof_limit = prepare_graph_simulation(artifact)
        except ValueError as error:
            raise UnsupportedDesignError(str(error)) from error
        result, graph_proof, graph_replay = check_graph_rtl(
            graph.name,
            canonical,
            verilog,
            reference,
            proof_limit,
            cycles=cycles,
            equivalence_depth=equivalence_depth,
            formal_timeout_s=formal_timeout_s,
        )
        parameters = result.parameters()
        source = result.simulation_source
    repository = checkout_root(Path(__file__)) if repository is None else repository.resolve()
    # Read before any member exists, so a packet written inside the checkout does not
    # mark it dirty.
    identity = source_identity(repository)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "design.sc").write_bytes(graph_text.encode("utf-8"))
    (out_dir / "design.sv").write_bytes(verilog.encode("utf-8"))
    _write_json(out_dir / "design.guarantees.json", summary)
    (out_dir / "design.guarantees.txt").write_text(render_guarantee_text(summary), encoding="utf-8")
    _write_json(out_dir / "parameters.json", parameters)
    cosim = (
        result.write_members(out_dir / "cosim")
        if isinstance(result, GraphCosimulation)
        else _write_cosim(out_dir, result)
    )
    if graph_proof is not None and isinstance(result, GraphCosimulation):
        if graph_replay:
            write_graph_replay(out_dir, graph_proof, graph_replay)
        _write_json(out_dir / GRAPH_FORMAL_REPORT, graph_proof)
        (out_dir / "formal" / "graph_reference.sv").write_bytes(
            result.graph.verilog.encode("utf-8")
        )

    targets, boundaries = formal_targets(summary)
    formal_records = [
        run_formal_job(repository, target, out_dir, timeout_s=formal_timeout_s)
        for target in targets
    ]
    _write_json(
        out_dir / FORMAL_REPORT,
        {"jobs": formal_records, "co_simulated_only": boundaries},
    )

    zynq = synthesis_target in ZYNQ_TARGETS
    synthesis = {} if zynq else synthesize(source, out_dir, synthesis_target)
    route = place_and_route(
        graph, out_dir, synthesis_target, clock_mhz, timeout_seconds=pnr_timeout_s
    )
    if zynq:
        synthesis = route.pop("synthesis")
    synthesis["place_and_route"] = route
    _write_json(out_dir / "synthesis" / "synthesis.json", synthesis)

    versions = tool_versions()
    if zynq:
        available = synthesis["status"] != "unavailable"
        versions["tools"]["vivado"] = {
            "available": available,
            "version": synthesis.get("version", "available-version-unreported")
            if available
            else None,
        }
    _write_json(out_dir / "tools.json", versions)
    _write_json(out_dir / "source.json", identity)
    evidence = {
        "schema": SCHEMA,
        "graph": graph.name,
        "cosim": cosim,
        "formal": formal_records,
        "co_simulated_only": boundaries,
        "synthesis": synthesis,
        "boundary": boundary_statement(
            cosim, formal_records, boundaries, synthesis, graph_proof=graph_proof
        ),
    }
    if graph_proof is not None:
        evidence["graph_equivalence"] = graph_proof
    _write_json(out_dir / "evidence.json", evidence)
    (out_dir / "evidence.txt").write_text(_render_text(evidence), encoding="utf-8")

    bag = EvidenceBag()
    members: list[dict[str, Any]] = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        name = path.relative_to(out_dir).as_posix()
        category, description = _category(name)
        data = path.read_bytes()
        bag.add(EvidenceItem(name, category, description, _sha256(data)))
        members.append(
            {
                "path": name,
                "category": category,
                "description": description,
                "sha256": _sha256(data),
                "size": len(data),
            }
        )
    digest = bag.content_sha256()
    _write_json(
        out_dir / MANIFEST,
        {"schema": SCHEMA, "graph": graph.name, "members": members, "manifest_sha256": digest},
    )
    return PacketExport(
        out_dir, digest, len(members), result.first_difference is None, result.first_difference
    )


def _read_manifest(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Return the parsed manifest, or the reason it cannot be used."""
    if path.is_symlink() or not path.is_file():
        return None, f"{MANIFEST} is missing or not a regular file"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"{MANIFEST} is not valid JSON: {error}"
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != SCHEMA
        or not isinstance(manifest.get("members"), list)
    ):
        return None, f"{MANIFEST} does not follow schema {SCHEMA}"
    return manifest, None


def verify_evidence_packet(
    directory: Path, *, expected_manifest_sha256: str | None = None
) -> PacketVerification:
    """Re-read and re-hash every member of an evidence packet.

    Parameters
    ----------
    directory : Path
        The packet directory.
    expected_manifest_sha256 : str or None, optional
        Digest recorded independently of the supplied directory. Accepts exactly
        64 hexadecimal characters, with either letter case.

    Returns
    -------
    PacketVerification
        ``ok`` only when the manifest's digest matches its member list, every listed
        member is a regular file with the listed SHA-256 and size, and the directory
        holds no other file, no directory that holds no member, no entry that is not a
        regular file (such as a FIFO or a socket) and no symbolic link. No such entry is
        ever opened. An independently supplied digest must match the recomputed
        digest. Formal and FPGA route replay records must agree with the retained inputs. A
        malformed expected digest is refused before reading the directory. The text
        guarantee sections must agree with the machine-readable boundary. The
        published formal outcomes must agree with the retained reports and library
        job logs.
    """
    if expected_manifest_sha256 is not None and (
        not isinstance(expected_manifest_sha256, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_manifest_sha256) is None
    ):
        return PacketVerification(
            directory,
            False,
            ("expected manifest SHA-256 must be 64 hexadecimal characters",),
            0,
            None,
        )
    if directory.is_symlink() or not directory.is_dir():
        return PacketVerification(directory, False, (f"{directory} is not a directory",), 0, None)
    manifest, reason = _read_manifest(directory / MANIFEST)
    if manifest is None:
        return PacketVerification(directory, False, (str(reason),), 0, None)
    problems: list[str] = []
    recorded = manifest.get("manifest_sha256")
    bag = EvidenceBag()
    listed: dict[str, Mapping[str, Any]] = {}
    for entry in manifest["members"]:
        try:
            bag.add(
                EvidenceItem(
                    entry["path"], entry["category"], entry["description"], entry["sha256"]
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"invalid manifest entry {entry!r}: {error}")
            continue
        listed[entry["path"]] = entry
    computed = bag.content_sha256()
    if computed != recorded:
        problems.append(f"{MANIFEST} digest does not match its member list")
    if expected_manifest_sha256 is not None and computed != expected_manifest_sha256.lower():
        problems.append("packet does not match the expected manifest SHA-256")
    folders_of_members = {
        parent.as_posix()
        for name in listed
        for parent in PurePosixPath(name).parents
        if parent != PurePosixPath(".")
    }
    present: set[str] = set()
    for current, folders, files in os.walk(directory, followlinks=False):
        for name in folders:
            path = Path(current) / name
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                problems.append(f"symbolic link: {relative}")
            elif relative not in folders_of_members:
                problems.append(f"extra directory: {relative}")
        for name in files:
            path = Path(current) / name
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                problems.append(f"symbolic link: {relative}")
            elif not path.is_file():
                problems.append(f"extra entry that is not a regular file: {relative}")
            elif relative != MANIFEST:
                present.add(relative)
    for name in sorted(present - set(listed)):
        problems.append(f"extra file: {name}")
    formal_report: bytes | None = None
    graph_formal_report: bytes | None = None
    formal_logs: dict[str, bytes] = {}
    route_report: bytes | None = None
    raw_reports: dict[str, bytes] = {}
    summary_members: dict[str, bytes] = {}
    for name, entry in sorted(listed.items()):
        path = directory.joinpath(*PurePosixPath(name).parts)
        if name not in present:
            if not path.is_symlink():
                problems.append(f"missing member: {name}")
            continue
        data = path.read_bytes()
        if _sha256(data) != entry["sha256"] or len(data) != entry.get("size"):
            problems.append(f"altered member: {name}")
        elif name == FORMAL_REPORT:
            formal_report = data
        elif name == GRAPH_FORMAL_REPORT:
            graph_formal_report = data
        elif name.startswith("formal/") and name.endswith(".log"):
            formal_logs[name] = data
        elif name == ROUTE_REPORT:
            route_report = data
            summary_members[name] = data
        elif name in (*SUMMARY_FILES, *COSIM_FILES):
            summary_members[name] = data
        elif name in {ICE40_RAW_REPORT, ECP5_RAW_REPORT, *VIVADO_REPLAY_REPORTS}:
            raw_reports[name] = data
    if not problems:
        replay_problem = formal_replay_problem(
            formal_report, graph_formal_report, listed
        ) or route_replay_problem(route_report, raw_reports, listed, manifest.get("graph"))
        if replay_problem is not None:
            problems.append(replay_problem)
        elif summary_problem := route_summary_problem(
            summary_members, listed, manifest.get("graph")
        ):
            problems.append(summary_problem)
        elif cosim_problem := cosimulation_problem(summary_members, listed):
            problems.append(cosim_problem)
        elif boundary_problem := _text_boundary_problem(summary_members):
            problems.append(boundary_problem)
        elif formal_problem := _formal_publication_problem(
            formal_report, graph_formal_report, summary_members, formal_logs, listed
        ):
            problems.append(formal_problem)
    return PacketVerification(
        directory, not problems, tuple(problems), len(manifest["members"]), recorded
    )
