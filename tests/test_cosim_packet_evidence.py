# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Consistent co-simulation evidence on the public packet path

"""Verify recorded traces and the summaries exported for actual compiler designs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from tests.test_evidence_packet import (
    DESIGNS,
    TOOL_TIMEOUT_S,
    dense_text,
    read_json,
    require_simulator,
)
from tests.test_formal_replay_integrity import _rebind
from tests.test_ir_equivalence import _DUAL_ENCODER
from tests.test_runtime_check_evidence_packet import _BEFORE_EDGE, _EFFECT_ONLY, _PASS


@pytest.fixture(scope="module", params=["dense", "graph", "complete", "failure", "effect-only"])
def cosimulation_packet(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Compile, simulate and verify a selectable Dense, graph or runtime-check design."""
    require_simulator()
    source = {
        "dense": dense_text(*DESIGNS["2x2"]),
        "graph": _DUAL_ENCODER,
        "complete": _PASS,
        "failure": _BEFORE_EDGE,
        "effect-only": _EFFECT_ONLY,
    }[request.param]
    work = tmp_path_factory.mktemp(str(request.param))
    design, packet = work / "design.sc", work / "packet"
    design.write_text(source, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--target",
                "gowin",
                "--cycles",
                "12",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    return packet


@pytest.mark.parametrize("part", ["stimulus", "verdict", "trace", "json", "text", "boundary"])
def test_verifier_requires_consistent_simulation_evidence(
    cosimulation_packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], part: str
) -> None:
    """The public verifier checks the exported reports as a joint record."""
    packet = tmp_path / "packet"
    shutil.copytree(cosimulation_packet, packet)
    report_path = packet / "cosim/verdict.json"
    summary_path = packet / "evidence.json"
    text_path = packet / "evidence.txt"
    report = read_json(report_path)
    summary = read_json(summary_path)
    if part == "stimulus":
        (packet / "cosim/stimulus.json").unlink()
    elif part == "verdict":
        report["cycles"] += 1
        summary["cosim"] = report
        report_path.write_text(json.dumps(report), encoding="utf-8")
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    elif part == "trace":
        path = packet / "cosim/rtl_trace.json"
        rows = read_json(path)
        if rows:
            rows.pop()
        else:
            rows.append([])
        path.write_text(json.dumps(rows), encoding="utf-8")
    elif part == "json":
        summary["cosim"]["rtl_rows"] += 1
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    elif part == "text":
        lines = text_path.read_text(encoding="utf-8").splitlines()
        lines[1] += " (1000 additional cycles)"
        text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        sentences = summary["boundary"]["establishes"]
        line = sentences[1]
        sentences[1] += " 1000 additional cycles also passed."
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        text_path.write_text(
            text_path.read_text(encoding="utf-8").replace(line, sentences[1]),
            encoding="utf-8",
        )
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    diagnostic = (
        "required member not listed: cosim/stimulus.json"
        if part == "stimulus"
        else "packet co-simulation traces or summaries are incomplete or inconsistent"
    )
    assert diagnostic in capsys.readouterr().out


@pytest.mark.parametrize(
    ("cosimulation_packet", "change", "diagnostic"),
    [
        ("dense", "unknown-schema", "co-simulation verdict has an unsupported schema"),
        ("dense", "non-array-trace", "co-simulation traces or summaries are incomplete"),
        ("graph", "empty-stimulus", "co-simulation traces or summaries are incomplete"),
        ("dense", "unexpected-checks", "co-simulation traces or summaries are incomplete"),
        ("graph", "simulation-source", "co-simulation source does not match the manifest"),
        ("graph", "first-row", "co-simulation traces or summaries are incomplete"),
        ("failure", "empty-checks", "co-simulation traces or summaries are incomplete"),
        ("failure", "absent-termination", "co-simulation traces or summaries are incomplete"),
        ("failure", "observed-cycle", "co-simulation traces or summaries are incomplete"),
    ],
    indirect=["cosimulation_packet"],
)
def test_verifier_compares_trace_sources_and_termination_records(
    cosimulation_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    diagnostic: str,
) -> None:
    """Check the format, source, first differing value and completed termination prefix."""
    packet = tmp_path / "packet"
    shutil.copytree(cosimulation_packet, packet)
    report_path = packet / "cosim/verdict.json"
    trace_path = packet / "cosim/rtl_trace.json"
    summary_path = packet / "evidence.json"
    report = read_json(report_path)
    if change == "unknown-schema":
        report["schema"] = "unsupported"
    elif change == "non-array-trace":
        trace_path.write_text("{}", encoding="utf-8")
    elif change == "empty-stimulus":
        (packet / "cosim/stimulus.json").write_text("[]", encoding="utf-8")
        (packet / "cosim/reference_trace.json").write_text("[]", encoding="utf-8")
        trace_path.write_text("[]", encoding="utf-8")
        report.update(cycles=0, reference_rows=0, rtl_rows=0)
    elif change == "unexpected-checks":
        report["runtime_checks"] = {"declared": 1}
    elif change == "simulation-source":
        report["simulation_source_sha256"] = "0" * 64
    elif change == "first-row":
        trace = read_json(trace_path)
        trace[0][0] ^= 1
        trace_path.write_text(json.dumps(trace), encoding="utf-8")
    elif change == "empty-checks":
        report["runtime_checks"]["declared"] = 0
    elif change == "absent-termination":
        report["runtime_checks"]["observed_failure"] = None
    else:
        report["runtime_checks"]["observed_failure"]["cycle"] += 1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    summary = read_json(summary_path)
    if change == "empty-stimulus":
        cycles = summary["cosim"]["cycles"]
        established = summary["boundary"]["establishes"]
        original = established[1]
        revised = original.replace(f"on all {cycles} cycles", "on all 0 cycles")
        assert revised != original
        established[1] = revised
        text_path = packet / "evidence.txt"
        text = text_path.read_text(encoding="utf-8").replace(original, revised)
        text_path.write_text(
            text.replace(
                f"Co-simulation: AGREE over {cycles} cycles", "Co-simulation: AGREE over 0 cycles"
            ),
            encoding="utf-8",
        )
    summary["cosim"] = report
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "verify",
                str(packet),
                "--expected-manifest-sha256",
                _rebind(packet),
            ]
        )
        == 1
    )
    assert diagnostic in capsys.readouterr().out
