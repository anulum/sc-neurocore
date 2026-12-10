# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Co-simulation evidence in transferred compiler packets

"""Derive the published co-simulation verdict from the recorded stimulus and traces."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sc_neurocore.safety_cert.dense_cosim import SCHEMA as DENSE_SCHEMA

_VERDICT = "cosim/verdict.json"
_STIMULUS = "cosim/stimulus.json"
_REFERENCE = "cosim/reference_trace.json"
_RTL = "cosim/rtl_trace.json"
COSIM_FILES = (_VERDICT, _STIMULUS, _REFERENCE, _RTL)
_GRAPH_SCHEMA = "sc-neurocore.graph-cosimulation.v1"
_EVIDENCE_JSON = "evidence.json"
_EVIDENCE_TEXT = "evidence.txt"
_SUMMARY_PREFIXES = (
    "Simulated by Icarus Verilog with the packaged library primitives,",
    "The emitted top level and the Python bit-true reference DIFFER,",
    "Icarus Verilog and the independent reference matched",
    "The runtime checks completed the recorded",
    "Icarus Verilog matched the expected runtime failure",
)


def cosimulation_summary_line(cosim: Mapping[str, Any]) -> str:
    """Render the verdict above the evidence boundary."""
    checks = cosim.get("runtime_checks")
    failure = checks["observed_failure"] if checks else None
    if failure is None:
        return f"Co-simulation: {cosim['verdict']} over {cosim['cycles']} cycles"
    kinds = ", ".join(failure["kinds"])
    return (
        f"Matched runtime termination ({kinds}) at cycle {failure['cycle']} "
        f"({failure['phase']}) after {cosim['rtl_rows']} complete cycles."
    )


def cosimulation_established(cosim: Mapping[str, Any], *, graph: bool) -> list[str]:
    """Describe the actual comparisons and any expected runtime termination."""
    if cosim["verdict"] != "AGREE":
        return [
            "The emitted top level and the Python bit-true reference DIFFER, first at "
            f"cycle {cosim['first_difference']} of the recorded stimulus."
        ]
    checks = cosim.get("runtime_checks")
    if not checks:
        observed = (
            "every declared output word"
            if graph
            else "spikes, every membrane word, running and run_done"
        )
        return [
            "Simulated by Icarus Verilog with the packaged library primitives, the emitted "
            f"top level matched the Python bit-true reference exactly ({observed}) "
            f"on all {cosim['cycles']} cycles of the recorded stimulus."
        ]
    claims = []
    if checks["observes_outputs"]:
        claims.append(
            "Icarus Verilog and the independent reference matched every declared output word "
            f"on {cosim['rtl_rows']} completed cycles."
        )
    actual = checks["observed_failure"]
    if actual is None:
        claims.append(
            f"The runtime checks completed the recorded {cosim['cycles']}-cycle stimulus."
        )
    else:
        kinds = ", ".join(actual["kinds"])
        claims.append(
            f"Icarus Verilog matched the expected runtime failure ({kinds}) at "
            f"cycle {actual['cycle']} ({actual['phase']}) and stopped with exit status "
            f"{checks['exit_status']}."
        )
    return claims


def _completed_cycles(checks: object, stimulus_cycles: int) -> int:
    """Return the complete output rows before the independently expected termination."""
    if checks is None:
        return stimulus_cycles
    if (
        not isinstance(checks, dict)
        or type(checks.get("declared")) is not int
        or checks["declared"] < 1
        or type(checks.get("observes_outputs")) is not bool
        or type(checks.get("exit_status")) is not int
    ):
        raise ValueError("invalid runtime check verdict")
    expected, observed = checks["expected_failure"], checks["observed_failure"]
    if expected is None and observed is None and checks["exit_status"] == 0:
        return stimulus_cycles
    if (
        checks["exit_status"] != 1
        or not isinstance(expected, dict)
        or not isinstance(observed, dict)
    ):
        raise ValueError("runtime termination is inconsistent")
    cycle, phase = expected["cycle"], expected["phase"]
    kinds, predicates = observed["kinds"], expected["checks"]
    if (
        type(cycle) is not int
        or not 0 <= cycle < stimulus_cycles
        or phase not in ("before_edge", "after_edge")
        or type(observed["cycle"]) is not int
        or (observed["cycle"], observed["phase"]) != (cycle, phase)
        or not isinstance(predicates, list)
        or not 1 <= len(predicates) <= checks["declared"]
        or not isinstance(kinds, list)
        or not kinds
        or set(kinds) - {predicate["kind"] for predicate in predicates}
    ):
        raise ValueError("runtime termination is inconsistent")
    return cycle


def _trace_difference(reference: list[Any], rtl: list[Any]) -> int | None:
    """Return the first differing row or the index of the first missing row."""
    for cycle, (expected, actual) in enumerate(zip(reference, rtl, strict=False)):
        if expected != actual:
            return cycle
    return min(len(reference), len(rtl)) if len(reference) != len(rtl) else None


def _row_at(rows: list[Any], cycle: int) -> object:
    """Read a trace row, with a missing row represented by null."""
    return rows[cycle] if cycle < len(rows) else None


def _check_verdict(record: dict[str, Any], members: Mapping[str, bytes], *, graph: bool) -> None:
    """Require the reported number of cycles, verdict and discrepancy to match the traces."""
    stimulus = json.loads(members[_STIMULUS])
    reference = json.loads(members[_REFERENCE])
    rtl = json.loads(members[_RTL])
    if not stimulus or not all(isinstance(rows, list) for rows in (stimulus, reference, rtl)):
        raise ValueError("co-simulation records require a nonempty stimulus and array traces")
    checks = record.get("runtime_checks")
    if not graph and checks is not None:
        raise ValueError("Dense trace does not carry runtime check verdicts")
    completed = _completed_cycles(checks, len(stimulus))
    if len(reference) != completed or (graph and len(rtl) != completed):
        raise ValueError("trace length does not match the stimulus")
    difference = _trace_difference(reference, rtl)
    expected = {
        "cycles": len(stimulus),
        "reference_rows": len(reference),
        "rtl_rows": len(rtl),
        "first_difference": difference,
        "rows_at_first_difference": (
            None
            if difference is None
            else {"reference": _row_at(reference, difference), "rtl": _row_at(rtl, difference)}
        ),
        "verdict": "AGREE" if difference is None else "DIFFER",
    }
    if any(
        type(record[key]) is not type(value) or record[key] != value
        for key, value in expected.items()
    ):
        raise ValueError("the recorded verdict does not match the traces")


def _claims(lines: list[str]) -> list[str]:
    """Select the co-simulation sentences from a guarantee boundary."""
    return [line for line in lines if line.startswith(_SUMMARY_PREFIXES)]


def _check_summary(record: dict[str, Any], members: Mapping[str, bytes], *, graph: bool) -> None:
    """Check both rendered summaries against the same verdict and claim wording."""
    summary = json.loads(members[_EVIDENCE_JSON])
    text = members[_EVIDENCE_TEXT].decode("utf-8").splitlines()
    established = cosimulation_established(record, graph=graph)
    boundary = summary["boundary"]
    if (
        summary["cosim"] != record
        or text[1] != cosimulation_summary_line(record)
        or _claims(boundary["establishes"]) != established
        or _claims(boundary["does_not_establish"])
        or _claims([line.removeprefix("- ") for line in text]) != established
    ):
        raise ValueError("the published co-simulation summary does not match the verdict")


def cosimulation_problem(
    members: Mapping[str, bytes], manifest: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """Report the first disagreement between the co-simulation evidence and its summaries."""
    if not any(name in members for name in (*COSIM_FILES, _EVIDENCE_JSON)):
        return None
    try:
        record = json.loads(members[_VERDICT])
        if not isinstance(record, dict) or record.get("schema") not in (
            DENSE_SCHEMA,
            _GRAPH_SCHEMA,
        ):
            return "packet co-simulation verdict has an unsupported schema"
        graph = record["schema"] == _GRAPH_SCHEMA
        if (
            graph
            and record["simulation_source_sha256"] != manifest["cosim/simulation.sv"]["sha256"]
        ):
            return "graph co-simulation source does not match the manifest"
        _check_verdict(record, members, graph=graph)
        _check_summary(record, members, graph=graph)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return "packet co-simulation traces or summaries are incomplete or inconsistent"
    return None
