# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Published evidence packet summaries


"""Render and verify the published guarantee boundaries and formal outcomes."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from sc_neurocore.safety_cert._formal_replay import _formal_log_problem
from sc_neurocore.safety_cert._route_summary import EVIDENCE_SUMMARY, EVIDENCE_TEXT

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
