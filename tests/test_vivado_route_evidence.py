# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recorded Vivado route runs for the Zynq evidence

"""Qualify the Zynq route evidence against real Vivado runs recorded on the build host.

``tests/fixtures/vivado_route`` holds three real runs of the composed Dense graph, recorded with the
route module's own Tcl script and emitted RTL: XC7Z020 at 100 MHz (routed, setup violation), XCZU3EG
at 12 MHz (routed, timing met) and a run whose top module does not exist (synthesis fails). Each
``capture.json`` names the command, the Vivado build, the exit status and the sha256 of every file.
The route script and the target RTL carry the repository's SPDX header, which each capture records
as a normalisation over the bytes Vivado ran; the loader strips it and checks those bytes.
Every refusal below is driven by those bytes, by a truncation of them, or by one recorded report
read for another part, through ``record_vivado_run``: the function that receives a run's bytes in
production. Its public entry, ``place_and_route`` on a Zynq target, needs Vivado, which hosted CI
does not have. The runner tests run real Vivado where it is installed and check its absence
where it is not.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.safety_cert._vivado_diagnostics import vivado_log_excerpt
from sc_neurocore.safety_cert._vivado_route_evidence import (
    _REPORTS,
    _TCL,
    ZYNQ_TARGETS,
    record_vivado_run,
    route_record_fields,
    route_result,
)
from sc_neurocore.safety_cert._vivado_runner import run_vivado
from sc_neurocore.studio.resource_feedback import PASS, UNDETERMINED, VIOLATION, overall_verdict
from tools.host_limits import time_limit

FIXTURES = Path(__file__).parent / "fixtures" / "vivado_route"
ZYNQ7, ZU3EG = "zynq7:xc7z020clg400-1", "zynq-ultrascale-plus:ZU3EG"
HEADED = "SPDX header prepended"


def _ran_bytes(root: Path, name: str, entry: dict[str, Any]) -> bytes:
    """Return the bytes Vivado ran for one recorded input: the fixture less its SPDX header.

    Parameters
    ----------
    root : Path
        Case directory.
    name : str
        Input file name in the case.
    entry : dict[str, Any]
        The file's capture entry, which must record the header normalisation.

    Returns
    -------
    bytes
        The fixture's bytes after its seven header lines.
    """
    assert entry["normalised"] == HEADED, name
    lines = (root / name).read_bytes().split(b"\n")
    # REUSE-IgnoreStart
    assert lines[0].endswith(b" SPDX-License-Identifier: AGPL-3.0-or-later"), name
    # REUSE-IgnoreEnd
    assert lines[4].endswith(b" ORCID: 0009-0009-3560-0851"), name
    assert lines[6].endswith(b"the bytes Vivado ran follow this header"), name
    return b"\n".join(lines[7:])


def _case(name: str) -> tuple[dict[str, Any], dict[str, bytes], dict[str, bytes]]:
    """Load one recorded run: its provenance, its exact inputs and the reports it wrote.

    Parameters
    ----------
    name : str
        Case directory under the fixture root.

    Returns
    -------
    record : dict[str, Any]
        Capture metadata for this run.
    inputs : dict[str, bytes]
        Exact bytes of ``target.sv`` and ``route.tcl`` as read by Vivado.
    reports : dict[str, bytes]
        Each existing report by file name.
    """
    root = FIXTURES / name
    record = json.loads((root / "capture.json").read_text(encoding="utf-8"))
    inputs = {
        name: _ran_bytes(root, name, record["files"][name]) for name in ("target.sv", "route.tcl")
    }
    reports = {name: (root / name).read_bytes() for name in _REPORTS if (root / name).is_file()}
    return record, inputs, reports


def _checks(result: dict[str, Any]) -> dict[str, str]:
    """Map each check name of a route result to its verdict."""
    return {check["name"]: check["verdict"] for check in result["checks"]}


def _record(
    target: str,
    inputs: dict[str, bytes],
    run: tuple[str | None, dict[str, bytes]] | None,
    directory: Path,
    estimate: dict[str, Any] | None = None,
    *,
    clock: int | None = None,
) -> dict[str, Any]:
    """Record a run for ``target`` into ``directory``, as ``run_vivado_feedback`` does after Vivado.

    Parameters
    ----------
    target : str
        Zynq target of the run.
    inputs : dict[str, bytes]
        The run's exact inputs.
    run : tuple[str | None, dict[str, bytes]] | None
        Failure diagnosis and reports, or None for an absent Vivado.
    directory : Path
        Packet directory that receives the files.
    estimate : dict[str, Any] | None, default=None
        The result uses an empty estimate when this is None.
    clock : int | None, default=None
        Use the recorded clock when no frequency is requested.

    Returns
    -------
    dict[str, Any]
        The completed route result.
    """
    requested = clock if clock is not None else 100 if target == ZYNQ7 else 12
    part, prefix = ZYNQ_TARGETS[target]
    result = route_result(target, requested, estimate or {})
    return record_vivado_run(
        result, directory, inputs, run, part=part, prefix=prefix, clock_mhz=requested
    )


@pytest.mark.parametrize("name", ["zynq7_100mhz", "zu3eg_12mhz", "zynq7_unknown_top"])
def test_recorded_runs_are_the_bytes_their_provenance_names(name: str) -> None:
    """Each fixture file has the digest and size its capture names, made with this module's script.

    The headed inputs, less their header, have the digest and size recorded for the run.

    Parameters
    ----------
    name : str
        Recorded case.
    """
    record, inputs, _ = _case(name)
    root = FIXTURES / name
    for file_name, entry in record["files"].items():
        data = (root / file_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], file_name
        assert len(data) == entry["bytes"], file_name
    for file_name, ran in inputs.items():
        recorded = record["files"][file_name]["recorded"]
        assert hashlib.sha256(ran).hexdigest() == recorded["sha256"], file_name
        assert len(ran) == recorded["bytes"], file_name
    assert inputs["route.tcl"] == _TCL.encode("utf-8")
    part, _ = ZYNQ_TARGETS[record["target"]]
    assert record["part"] == part
    assert record["command"] == [
        "vivado",
        "-mode",
        "batch",
        "-nojournal",
        "-nolog",
        "-source",
        "route.tcl",
        "-tclargs",
        part,
        record["top"],
        str(record["clock_mhz"]),
    ]
    assert record["vivado_version"].startswith("vivado v2025.2 (64-bit)")


def test_zynq7_run_records_routed_resources_and_a_setup_violation(tmp_path: Path) -> None:
    """The routed XC7Z020 run fits the device and misses its 100 MHz setup requirement.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    record, inputs, reports = _case("zynq7_100mhz")
    result = _record(ZYNQ7, inputs, (None, reports), tmp_path)
    synthesis = result["synthesis"]
    assert synthesis["status"] == "completed" and synthesis["version"] == "2025.2"
    assert synthesis["report"] == "synthesis/vivado_synthesis.txt"
    assert synthesis["report_sha256"] == record["files"]["vivado_synthesis.txt"]["sha256"]
    assert result["toolchain"] == {"vivado": "2025.2"}
    assert _checks(result) == {"logic_fits_device": PASS, "timing": VIOLATION}
    route = result["place_and_route"]
    assert route["utilisation"]["Slice LUTs"] == {"used": 1336.0, "available": 53200.0}
    assert route["utilisation"]["DSPs"] == {"used": 10.0, "available": 220.0}
    clock = route["fmax"]["design_clk"]
    assert clock["slack_ns"] == -13.141 and clock["requirement_ns"] == 10.0
    assert math.isclose(clock["achieved"], 1000.0 / 23.141)
    assert route["timing_met"] is False and result["core_logic_cells"] == 1336
    assert result["estimate_comparison"] == "no calibrated bounds for this graph"
    assert result["verdict"] == overall_verdict(result["checks"]) == VIOLATION
    for file_name, content in (*inputs.items(), *reports.items()):
        assert (tmp_path / file_name).read_bytes() == content
    assert result["target_rtl_sha256"] == record["files"]["target.sv"]["recorded"]["sha256"]
    assert result["tool_script_sha256"] == record["files"]["route.tcl"]["recorded"]["sha256"]


def test_zu3eg_run_meets_timing_with_clb_resources(tmp_path: Path) -> None:
    """The routed XCZU3EG run reads CLB resources and meets its 12 MHz requirement.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    _, inputs, reports = _case("zu3eg_12mhz")
    result = _record(ZU3EG, inputs, (None, reports), tmp_path)
    assert _checks(result) == {"logic_fits_device": PASS, "timing": PASS}
    route = result["place_and_route"]
    assert route["utilisation"]["CLB LUTs"] == {"used": 1255.0, "available": 70560.0}
    assert route["fmax"]["design_clk"]["slack_ns"] == 72.292 and route["timing_met"] is True
    assert result["verdict"] == PASS


def test_failed_synthesis_keeps_vivado_s_own_diagnosis(tmp_path: Path) -> None:
    """A run whose top module does not exist leaves no report and keeps Vivado's own exit text.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    record, inputs, reports = _case("zynq7_unknown_top")
    assert record["exit_status"] == 1 and reports == {}
    log = FIXTURES / "zynq7_unknown_top" / "vivado_log_tail.txt"
    assert b"no_such_top" not in log.read_bytes()[-600:]
    failure = f"Vivado exited {record['exit_status']}: {vivado_log_excerpt(log)}"
    result = _record(ZYNQ7, inputs, (failure, reports), tmp_path)
    assert result["synthesis"]["status"] == "failed"
    assert result["synthesis"]["reason"] == failure
    assert result["checks"][0]["detail"] == failure
    assert failure.startswith(
        "Vivado exited 1: ERROR: [Synth 8-439] module 'no_such_top' not found"
    )
    assert "synth_design failed" in failure
    assert result["verdict"] == UNDETERMINED
    assert _checks(result) == {"synthesis": UNDETERMINED} and "toolchain" not in result
    assert sorted(path.name for path in tmp_path.iterdir()) == ["route.tcl", "target.sv"]


def test_without_vivado_the_route_is_unavailable_and_writes_nothing(tmp_path: Path) -> None:
    """An absent Vivado is recorded as an undetermined toolchain, with no packet file.

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directory that must not appear.
    """
    _, inputs, _ = _case("zynq7_100mhz")
    result = _record(ZYNQ7, inputs, None, tmp_path / "synthesis")
    assert result["synthesis"] == {
        "target": ZYNQ7,
        "tool": "vivado",
        "status": "unavailable",
        "reason": "Vivado is not installed",
    }
    assert _checks(result) == {"toolchain": UNDETERMINED}
    assert not (tmp_path / "synthesis").exists()


def test_a_route_failure_after_synthesis_is_undetermined(tmp_path: Path) -> None:
    """A run stopped after synthesis keeps its synthesis and leaves the route undetermined.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    synthesised = {name: reports[name] for name in ("vivado_design.tsv", "vivado_synthesis.txt")}
    result = _record(ZYNQ7, inputs, ("Vivado exceeded 300.0 seconds", synthesised), tmp_path)
    assert result["synthesis"]["status"] == "completed"
    assert result["checks"][-1]["name"] == "place_and_route"
    assert result["checks"][-1]["verdict"] == UNDETERMINED
    assert result["checks"][-1]["detail"] == "Vivado exceeded 300.0 seconds"
    assert "place_and_route" not in result


def test_a_completed_run_without_its_route_reports_is_refused(tmp_path: Path) -> None:
    """A clean exit that left no route status cannot stand in for a routed core.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    synthesised = {name: reports[name] for name in ("vivado_design.tsv", "vivado_synthesis.txt")}
    result = _record(ZYNQ7, inputs, (None, synthesised), tmp_path)
    assert result["checks"][-1]["detail"] == "Vivado wrote no vivado_timing.tsv"


def test_a_design_report_from_another_part_is_refused(tmp_path: Path) -> None:
    """The XCZU3EG run's reports cannot qualify a requested XC7Z020 core.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    _, inputs, reports = _case("zu3eg_12mhz")
    result = _record(ZYNQ7, inputs, (None, reports), tmp_path)
    assert result["synthesis"]["status"] == "failed"
    assert result["synthesis"]["reason"] == "Vivado reported a different part"


def _with_report(reports: dict[str, bytes], name: str, text: str) -> tuple[None, dict[str, bytes]]:
    """Return a clean run whose report ``name`` is replaced by ``text``.

    Parameters
    ----------
    reports : dict[str, bytes]
        The recorded run's reports.
    name : str
        Report to replace.
    text : str
        Its altered content.

    Returns
    -------
    failure : None
        The recorded run has no process error.
    changed : dict[str, bytes]
        The reports with the selected file replaced.
    """
    return None, {**reports, name: text.encode("utf-8")}


def test_key_and_value_reports_hold_each_field_once_with_a_value(tmp_path: Path) -> None:
    """Repeated, empty or unpaired fields fail synthesis (design report) or routing (timing report).

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directories.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    design = reports["vivado_design.tsv"].decode("utf-8")
    first = design.splitlines()[0]
    key = first.split("\t")[0]
    for label, text, reason in (
        ("repeated", f"{design}{first}\n", "incomplete or duplicate field in vivado_design.tsv"),
        ("empty", f"{key}\t\n", "incomplete or duplicate field in vivado_design.tsv"),
        ("unpaired", f"{key}\n", None),
    ):
        result = _record(
            ZYNQ7, inputs, _with_report(reports, "vivado_design.tsv", text), tmp_path / label
        )
        assert result["synthesis"]["status"] == "failed", label
        assert _checks(result) == {"synthesis": UNDETERMINED}, label
        if reason is not None:
            assert result["synthesis"]["reason"] == reason
        else:
            assert "unpack" in result["synthesis"]["reason"]
    timing = reports["vivado_timing.tsv"].decode("utf-8")
    repeated = f"{timing}{timing.splitlines()[0]}\n"
    result = _record(
        ZYNQ7, inputs, _with_report(reports, "vivado_timing.tsv", repeated), tmp_path / "timing"
    )
    assert result["synthesis"]["status"] == "completed"
    assert result["checks"][-1] == {
        "name": "place_and_route",
        "verdict": UNDETERMINED,
        "detail": "incomplete or duplicate field in vivado_timing.tsv",
    }
    assert "place_and_route" not in result


def test_only_complete_consistent_tables_of_the_family_are_read_as_resources(
    tmp_path: Path,
) -> None:
    """Damaged or foreign utilisation tables are refused and half Block RAM tiles are read.

    Truncated, other-family, conflicting, malformed and quarter-tile tables leave routing
    undetermined; a count above the device's is a fit violation; a truncated synthesis table
    fails synthesis.

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directories.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    _, _, zu3eg = _case("zu3eg_12mhz")
    routed = reports["vivado_utilization.txt"].decode("utf-8")
    synthesised = reports["vivado_synthesis.txt"].decode("utf-8")
    row = next(line for line in routed.splitlines() if line.startswith("| DSPs"))
    tile = next(line for line in routed.splitlines() if line.startswith("| Block RAM Tile"))
    for label, text, detail in (
        (
            "truncated",
            routed[: routed.index("| DSPs")],
            "Vivado returned incomplete resource counts",
        ),
        (
            "foreign",
            zu3eg["vivado_utilization.txt"].decode("utf-8"),
            "Vivado returned incomplete resource counts",
        ),
        ("conflicting", routed + synthesised, "conflicting Vivado utilisation rows: Slice LUTs"),
        (
            "malformed",
            routed + row.rsplit("|", 2)[0] + "|\n",
            "malformed Vivado utilisation row: DSPs",
        ),
        (
            "quarter",
            routed.replace(tile, tile.replace("|    0 |", "| 0.25 |", 1)),
            "invalid Vivado utilisation counts: Block RAM Tile",
        ),
    ):
        result = _record(
            ZYNQ7, inputs, _with_report(reports, "vivado_utilization.txt", text), tmp_path / label
        )
        assert result["synthesis"]["status"] == "completed", label
        assert result["checks"][-1] == {
            "name": "place_and_route",
            "verdict": UNDETERMINED,
            "detail": detail,
        }, label
        assert "place_and_route" not in result, label
    over = routed.replace(row, row.replace("|   10 |", "|  300 |", 1))
    result = _record(
        ZYNQ7, inputs, _with_report(reports, "vivado_utilization.txt", over), tmp_path / "over"
    )
    assert result["place_and_route"]["utilisation"]["DSPs"] == {"used": 300.0, "available": 220.0}
    assert {"name": "logic_fits_device", "verdict": VIOLATION, "detail": ["DSPs"]} in result[
        "checks"
    ]
    assert result["verdict"] == VIOLATION
    half = routed.replace(tile, tile.replace("|    0 |", "|  0.5 |", 1))
    result = _record(
        ZYNQ7, inputs, _with_report(reports, "vivado_utilization.txt", half), tmp_path / "half"
    )
    assert result["place_and_route"]["utilisation"]["Block RAM Tile"] == {
        "used": 0.5,
        "available": 140.0,
    }
    truncated = synthesised[: synthesised.index("| DSPs")]
    result = _record(
        ZYNQ7,
        inputs,
        _with_report(reports, "vivado_synthesis.txt", truncated),
        tmp_path / "synthesis",
    )
    assert result["synthesis"]["status"] == "failed"
    assert result["synthesis"]["reason"] == "Vivado returned incomplete resource counts"


def test_routing_must_be_complete_and_agree_with_the_requested_clock(tmp_path: Path) -> None:
    """An unrouted core, a path at another clock and a run without a path are each reported.

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directories.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    timing = reports["vivado_timing.tsv"].decode("utf-8")
    unrouted = timing.replace("fully_routed\t1", "fully_routed\t0")
    result = _record(
        ZYNQ7, inputs, _with_report(reports, "vivado_timing.tsv", unrouted), tmp_path / "unrouted"
    )
    assert result["checks"][-1]["detail"] == "Vivado did not report a fully routed core"
    other = _record(ZYNQ7, inputs, (None, reports), tmp_path / "other", clock=50)
    assert other["clock_mhz"] == 50 and other["synthesis"]["status"] == "completed"
    assert other["checks"][-1] == {
        "name": "place_and_route",
        "verdict": UNDETERMINED,
        "detail": "Vivado internal path disagrees with the requested clock",
    }
    pathless = timing.splitlines(keepends=True)[0]
    result = _record(
        ZYNQ7, inputs, _with_report(reports, "vivado_timing.tsv", pathless), tmp_path / "pathless"
    )
    assert _checks(result)["timing"] == UNDETERMINED and result["place_and_route"]["fmax"] == {}


def test_calibrated_bounds_are_compared_only_for_the_same_tool_and_units(tmp_path: Path) -> None:
    """Routed resources pass or exceed calibrated bounds only when tool and units match.

    A count equal to its bound passes; another Vivado build or other resource units leave the
    comparison undetermined.

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directories.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    bounds = {
        "toolchain": "Vivado 2025.2",
        "logic_unit": "Slice LUT",
        "memory_unit": "BRAM36 tile",
        "logic_upper_bound": 1400,
        "register_upper_bound": 500,
        "memory_upper_bound": 0,
        "dsp_upper_bound": 10,
    }

    def compared(label: str, calibrated: dict[str, Any]) -> dict[str, Any]:
        """Record the run with ``calibrated`` as the emitter's bounds."""
        return _record(
            ZYNQ7, inputs, (None, reports), tmp_path / label, {"calibrated_estimate": calibrated}
        )

    at_bounds = compared("at-bounds", bounds)
    assert at_bounds["place_and_route"]["utilisation"]["DSPs"]["used"] == 10.0
    assert _checks(at_bounds)["estimate"] == PASS
    assert at_bounds["estimate_comparison"] == "within routed bounds"
    tight = compared("tight", {**bounds, "logic_upper_bound": 1300})
    assert tight["estimate_comparison"] == ["Slice LUTs: 1336.0 > 1300"]
    assert _checks(tight)["estimate"] == VIOLATION
    for label, changed in (
        ("toolchain", {"toolchain": "Vivado 2024.1"}),
        ("logic-unit", {"logic_unit": "CLB LUT"}),
        ("memory-unit", {"memory_unit": "BRAM18 tile"}),
    ):
        other = compared(label, {**bounds, **changed})
        assert _checks(other)["estimate"] == UNDETERMINED, label
        assert other["estimate_comparison"] == "calibration toolchain or resource units differ"


def test_the_runner_reports_vivado_s_real_exit_or_its_absence() -> None:
    """Real Vivado's exit for an unknown top comes back with no report; without Vivado, no run."""
    record, inputs, _ = _case("zynq7_unknown_top")
    run = run_vivado(inputs, (record["part"], record["top"], "100"), _REPORTS, time_limit(900))
    if shutil.which("vivado") is None:
        assert run is None
        return
    assert run is not None
    failure, reports = run
    assert failure is not None and failure.startswith("Vivado exited 1: ERROR:")
    assert record["top"] in failure.splitlines()[0]
    assert "synth_design failed" in failure and reports == {}


def test_the_runner_stops_vivado_at_its_time_limit() -> None:
    """A real Vivado run that outlives its limit is stopped and reported by that limit."""
    record, inputs, _ = _case("zynq7_100mhz")
    run = run_vivado(
        inputs,
        (record["part"], record["top"], "100"),
        _REPORTS,
        1.0,  # expires: stop an actual Vivado run
    )
    if shutil.which("vivado") is None:
        assert run is None
        return
    assert run is not None and run[0] == "Vivado exceeded 1.0 seconds"


def test_the_packet_states_a_completed_vivado_route(tmp_path: Path) -> None:
    """The boundary statement names a completed route with its target, clock, verdict and checks.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the recorded run.
    """
    from sc_neurocore.safety_cert.evidence_packet import boundary_statement

    _, inputs, reports = _case("zynq7_100mhz")
    report = _record(ZYNQ7, inputs, (None, reports), tmp_path)
    checks = {check["name"]: check["verdict"] for check in report["checks"]}
    synthesis = dict(report["synthesis"])
    synthesis["place_and_route"] = {
        "tool": "vivado",
        "target": ZYNQ7,
        "clock_mhz": 100,
        "status": "run",
        "router_completed": report["place_and_route"]["success"],
        "verdict": report["verdict"],
        "checks": checks,
    }
    statement = boundary_statement({"verdict": "AGREE", "cycles": 20}, [], [], synthesis)
    expected = (
        f"Vivado routed the {ZYNQ7} core out of context at a 100 MHz constraint with verdict "
        f"{report['verdict']} ({', '.join(f'{name} {verdict}' for name, verdict in checks.items())})."
    )
    assert any(sentence.startswith(expected) for sentence in statement["establishes"])


def test_the_packet_states_a_vivado_route_that_did_not_complete(tmp_path: Path) -> None:
    """A run stopped after synthesis is stated as synthesised but without a completed route.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the recorded run.
    """
    from sc_neurocore.safety_cert.evidence_packet import boundary_statement

    _, inputs, reports = _case("zynq7_100mhz")
    synthesised = {name: reports[name] for name in ("vivado_design.tsv", "vivado_synthesis.txt")}
    report = _record(ZYNQ7, inputs, ("Vivado exceeded 300.0 seconds", synthesised), tmp_path)
    checks = {check["name"]: check["verdict"] for check in report["checks"]}
    synthesis = dict(report["synthesis"])
    synthesis["place_and_route"] = {
        "tool": "vivado",
        "target": ZYNQ7,
        "clock_mhz": 100,
        "status": "run",
        "router_completed": False,
        "verdict": report["verdict"],
        "checks": checks,
    }
    statement = boundary_statement({"verdict": "AGREE", "cycles": 20}, [], [], synthesis)
    assert any(
        sentence.startswith(f"Vivado synthesised the {ZYNQ7} core out of context.")
        for sentence in statement["establishes"]
    )
    assert any(
        sentence.startswith("Out-of-context Vivado routing produced no completed result")
        for sentence in statement["does_not_establish"]
    )


@pytest.mark.parametrize("name", ["zynq7_100mhz", "zynq7_unknown_top"])
def test_the_route_record_carries_the_script_only_when_vivado_ran(
    name: str, tmp_path: Path
) -> None:
    """A run binds route.tcl's digest into the route record; an absent Vivado binds only synthesis.

    Parameters
    ----------
    name : str
        Recorded case.
    tmp_path : Path
        Packet directory of the run.
    """
    record, inputs, reports = _case(name)
    failure = None if record["exit_status"] == 0 else "Vivado exited 1"
    report = _record(ZYNQ7, inputs, (failure, reports), tmp_path / "ran")
    assert route_record_fields(report) == {
        "synthesis": report["synthesis"],
        "tool_script": "synthesis/route.tcl",
        "tool_script_sha256": record["files"]["route.tcl"]["recorded"]["sha256"],
    }
    absent = _record(ZYNQ7, inputs, None, tmp_path / "absent")
    assert route_record_fields(absent) == {"synthesis": absent["synthesis"]}


def test_the_runner_reports_a_command_that_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Distinguish losing execute permission after lookup from a missing Vivado.

    Parameters
    ----------
    tmp_path : Path
        Isolated location of the launcher's private copy.
    monkeypatch : pytest.MonkeyPatch
        Keep command discovery inside the temporary directory.
    """
    installed = shutil.which("vivado")
    launcher = tmp_path / "vivado"
    monkeypatch.setenv("PATH", str(tmp_path))
    if installed is not None:
        shutil.copy2(installed, launcher)

        def revoke_permission(event: str, args: tuple[object, ...]) -> None:
            """Lose permission on this copy between discovery and the real exec."""
            if event == "subprocess.Popen" and args[0] == str(launcher):
                launcher.chmod(0o644)

        revoke_permission.__dict__["__cantrace__"] = True
        sys.addaudithook(revoke_permission)
    run = run_vivado({"route.tcl": b"exit 0\n"}, (), ("vivado.log",), time_limit(60))
    if installed is None:
        assert run is None
        return
    assert run is not None
    failure, reports = run
    assert failure is not None and "Permission denied" in failure
    assert reports == {"vivado.log": b""}


def test_the_runner_returns_a_real_process_exit_and_its_output_tail() -> None:
    """Keep the final 600 bytes when a real batch exits without an ERROR line."""
    script = b'puts "build=[version -short]"\nexit 0\n'
    run = run_vivado({"route.tcl": script}, (), ("vivado.log",), time_limit(120))
    if shutil.which("vivado") is None:
        assert run is None
        return
    assert run is not None
    failure, reports = run
    assert failure is None
    assert re.search(rb"^build=\d+\.\d+", reports["vivado.log"], re.MULTILINE)

    script = b'puts "[string repeat x 700]tail"\nflush stdout\nexit 3\n'
    run = run_vivado({"route.tcl": script}, (), ("vivado.log",), time_limit(120))
    assert run is not None
    failure, reports = run
    log = reports["vivado.log"]
    assert len(log) > 600
    assert failure is not None
    assert failure == f"Vivado exited 3: {log[-600:].decode('utf-8', errors='replace').strip()}"
    assert "x" * 100 + "tail" in failure


def test_the_runner_stops_the_whole_process_group_at_its_limit() -> None:
    """Require a real Tcl child to start before the deadline and disappear with Vivado.

    A busy host may need longer than the first deadline to start Vivado at all, so the run is
    repeated with a longer one until the child has reported itself.
    """
    script = b'set child [exec sleep 600 &]\nputs "child-pid=$child"\nflush stdout\nafter 600000\n'
    marker = None
    for reference in (20, 80, 320):
        seconds = time_limit(reference)
        run = run_vivado({"route.tcl": script}, (), ("vivado.log",), seconds)
        if shutil.which("vivado") is None:
            assert run is None
            return
        assert run is not None
        failure, reports = run
        assert failure == f"Vivado exceeded {seconds} seconds"
        marker = re.search(rb"child-pid=(\d+)", reports["vivado.log"])
        if marker is not None:
            break
    assert marker is not None
    child = int(marker.group(1))
    deadline = time.monotonic() + time_limit(30)
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


@pytest.mark.parametrize(
    ("clock", "timeout"), [(0, 60.0), (-5, 60.0), (100, 0.0), (100, math.inf), (100, math.nan)]
)
def test_vivado_route_arguments_must_be_positive_and_finite(
    clock: int, timeout: float, tmp_path: Path
) -> None:
    """A clock or a time limit that is not positive and finite is refused before anything runs.

    Parameters
    ----------
    clock : int
        Requested clock.
    timeout : float
        Requested time limit.
    tmp_path : Path
        Packet directory that must stay empty.
    """
    from sc_neurocore.safety_cert._vivado_route_evidence import run_vivado_feedback
    from tests.engine_requirement import require_engine
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    require_engine()
    from sc_neurocore_engine import parse_ir

    graph = parse_ir(_COMPOSED_DENSE)
    with pytest.raises(ValueError, match="positive and finite"):
        run_vivado_feedback(
            graph, tmp_path / "synthesis", ZYNQ7, clock_mhz=clock, timeout_seconds=timeout
        )
    assert not (tmp_path / "synthesis").exists()
