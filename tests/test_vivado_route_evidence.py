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
read for another part. The runner tests run real Vivado where it is installed and check its absence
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

from sc_neurocore.safety_cert._vivado_route_evidence import (
    _REPORTS,
    _TCL,
    ZYNQ_TARGETS,
    _clock_measurement,
    _estimate_check,
    _metadata,
    _resources,
    record_vivado_run,
    route_result,
)
from sc_neurocore.safety_cert._vivado_runner import run_vivado
from sc_neurocore.studio.resource_feedback import PASS, UNDETERMINED, VIOLATION, overall_verdict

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
    entry : dict
        The file's capture entry, which must record the header normalisation.

    Returns
    -------
    bytes
        The fixture's bytes after its seven header lines.
    """
    assert entry["normalised"] == HEADED, name
    lines = (root / name).read_bytes().split(b"\n")
    assert lines[0].endswith(b" SPDX-License-Identifier: AGPL-3.0-or-later"), name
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
    tuple
        The capture record, the bytes Vivado ran as ``target.sv`` and ``route.tcl`` by name, and
        each report by name.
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
) -> dict[str, Any]:
    """Record a run for ``target`` at its recorded clock into ``directory``.

    Parameters
    ----------
    target : str
        Zynq target of the run.
    inputs : dict
        The run's exact inputs.
    run : tuple or None
        Failure diagnosis and reports, or None for an absent Vivado.
    directory : Path
        Packet directory that receives the files.
    estimate : dict or None
        Emitter estimate placed in the result; empty when None.

    Returns
    -------
    dict
        The completed route result.
    """
    clock = 100 if target == ZYNQ7 else 12
    part, prefix = ZYNQ_TARGETS[target]
    result = route_result(target, clock, estimate or {})
    return record_vivado_run(
        result, directory, inputs, run, part=part, prefix=prefix, clock_mhz=clock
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
    tail = (FIXTURES / "zynq7_unknown_top" / "vivado_log_tail.txt").read_bytes()
    failure = f"Vivado exited 1: {tail.decode('utf-8').strip()}"
    result = _record(ZYNQ7, inputs, (failure, reports), tmp_path)
    assert result["synthesis"]["status"] == "failed"
    assert result["synthesis"]["reason"] == failure and "synth_design failed" in failure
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


def test_metadata_refuses_duplicate_empty_and_unpaired_fields() -> None:
    """The tool script's key and value file must hold each field once, with a value."""
    _, _, reports = _case("zynq7_100mhz")
    design = reports["vivado_design.tsv"].decode("utf-8")
    assert _metadata(design, "vivado_design.tsv") == {
        "part": "xc7z020clg400-1",
        "version": "2025.2",
    }
    first = design.splitlines()[0]
    with pytest.raises(ValueError, match="duplicate field in vivado_design.tsv"):
        _metadata(f"{design}{first}\n", "vivado_design.tsv")
    with pytest.raises(ValueError, match="incomplete or duplicate field"):
        _metadata(first.split("\t")[0] + "\t\n", "vivado_design.tsv")
    with pytest.raises(ValueError):
        _metadata(first.split("\t")[0], "vivado_design.tsv")


def test_resources_refuse_truncated_foreign_and_inconsistent_tables() -> None:
    """Only one complete, consistent table of the requested family is read as core resources."""
    _, _, zynq7 = _case("zynq7_100mhz")
    _, _, zu3eg = _case("zu3eg_12mhz")
    routed = zynq7["vivado_utilization.txt"].decode("utf-8")
    assert _resources(routed, "Slice")["Block RAM Tile"] == {"used": 0.0, "available": 140.0}
    truncated = routed[: routed.index("| DSPs")]
    with pytest.raises(ValueError, match="incomplete resource counts"):
        _resources(truncated, "Slice")
    with pytest.raises(ValueError, match="incomplete resource counts"):
        _resources(zu3eg["vivado_utilization.txt"].decode("utf-8"), "Slice")
    synthesised = zynq7["vivado_synthesis.txt"].decode("utf-8")
    with pytest.raises(ValueError, match="conflicting Vivado utilization rows: Slice LUTs"):
        _resources(routed + synthesised, "Slice")
    row = next(line for line in routed.splitlines() if line.startswith("| DSPs"))
    with pytest.raises(ValueError, match="malformed Vivado utilization row: DSPs"):
        _resources(routed + row.rsplit("|", 2)[0] + "|\n", "Slice")
    tile = next(line for line in routed.splitlines() if line.startswith("| Block RAM Tile"))
    quarter = tile.replace("|    0 |", "| 0.25 |", 1)
    with pytest.raises(ValueError, match="invalid Vivado utilization counts: Block RAM Tile"):
        _resources(routed.replace(tile, quarter), "Slice")


def test_routing_must_be_complete_and_agree_with_the_requested_clock(tmp_path: Path) -> None:
    """An unrouted core, a path at another clock and a run without a path are each reported.

    Parameters
    ----------
    tmp_path : Path
        Parent of the packet directories.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    timing = reports["vivado_timing.tsv"].decode("utf-8")
    unrouted = {
        **reports,
        "vivado_timing.tsv": timing.replace("fully_routed\t1", "fully_routed\t0").encode(),
    }
    result = _record(ZYNQ7, inputs, (None, unrouted), tmp_path / "unrouted")
    assert result["checks"][-1]["detail"] == "Vivado did not report a fully routed core"
    values = _metadata(timing, "vivado_timing.tsv")
    with pytest.raises(ValueError, match="disagrees with the requested clock"):
        _clock_measurement(values, 50)
    pathless = {**reports, "vivado_timing.tsv": timing.splitlines(keepends=True)[0].encode()}
    result = _record(ZYNQ7, inputs, (None, pathless), tmp_path / "pathless")
    assert _checks(result)["timing"] == UNDETERMINED and result["place_and_route"]["fmax"] == {}


def test_calibrated_bounds_are_compared_only_for_the_same_tool_and_units(tmp_path: Path) -> None:
    """Routed resources pass or exceed calibrated bounds only when tool and units match.

    Parameters
    ----------
    tmp_path : Path
        Packet directory of the run.
    """
    _, inputs, reports = _case("zynq7_100mhz")
    resources = _resources(reports["vivado_utilization.txt"].decode("utf-8"), "Slice")
    bounds = {
        "toolchain": "Vivado 2025.2",
        "logic_unit": "Slice LUT",
        "memory_unit": "BRAM36 tile",
        "logic_upper_bound": 1400,
        "register_upper_bound": 500,
        "memory_upper_bound": 0,
        "dsp_upper_bound": 10,
    }
    assert _estimate_check(bounds, "Slice", "2025.2", resources)["verdict"] == PASS
    tight = {**bounds, "logic_upper_bound": 1300}
    exceeded = _estimate_check(tight, "Slice", "2025.2", resources)
    assert exceeded["verdict"] == VIOLATION and exceeded["detail"] == ["Slice LUTs: 1336.0 > 1300"]
    other = _estimate_check(bounds, "Slice", "2024.1", resources)
    assert other["verdict"] == UNDETERMINED
    result = _record(ZYNQ7, inputs, (None, reports), tmp_path, {"calibrated_estimate": tight})
    assert result["estimate_comparison"] == ["Slice LUTs: 1336.0 > 1300"]
    assert _checks(result)["estimate"] == VIOLATION


def test_the_runner_reports_vivado_s_real_exit_or_its_absence() -> None:
    """Real Vivado's exit for an unknown top comes back with no report; without Vivado, no run."""
    record, inputs, _ = _case("zynq7_unknown_top")
    run = run_vivado(inputs, (record["part"], record["top"], "100"), _REPORTS, 900)
    if shutil.which("vivado") is None:
        assert run is None
        return
    assert run is not None
    failure, reports = run
    assert failure is not None and failure.startswith("Vivado exited 1: ")
    assert "synth_design failed" in failure and reports == {}


def test_the_runner_stops_vivado_at_its_time_limit() -> None:
    """A real Vivado run that outlives its limit is stopped and reported by that limit."""
    record, inputs, _ = _case("zynq7_100mhz")
    run = run_vivado(inputs, (record["part"], record["top"], "100"), _REPORTS, 1.0)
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
    """A run stopped after synthesis is stated as synthesized but without a completed route.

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
        sentence.startswith(f"Vivado synthesized the {ZYNQ7} core out of context.")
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
    from sc_neurocore.safety_cert.evidence_toolchain import _bind_vivado_inputs

    record, inputs, reports = _case(name)
    failure = None if record["exit_status"] == 0 else "Vivado exited 1"
    report = _record(ZYNQ7, inputs, (failure, reports), tmp_path / "ran")
    bound: dict[str, Any] = {}
    _bind_vivado_inputs(bound, report)
    assert bound == {
        "synthesis": report["synthesis"],
        "tool_script": "synthesis/route.tcl",
        "tool_script_sha256": record["files"]["route.tcl"]["recorded"]["sha256"],
    }
    absent = _record(ZYNQ7, inputs, None, tmp_path / "absent")
    unbound: dict[str, Any] = {}
    _bind_vivado_inputs(unbound, absent)
    assert unbound == {"synthesis": absent["synthesis"]}


def test_the_runner_reports_a_command_that_cannot_start(tmp_path: Path) -> None:
    """A path that exists but is not executable is reported with the operating system's refusal.

    Parameters
    ----------
    tmp_path : Path
        Holds the non-executable file and the run's log.
    """
    from sc_neurocore.safety_cert._vivado_runner import _execute

    blocked = tmp_path / "vivado"
    blocked.write_text("not a program\n", encoding="utf-8")
    blocked.chmod(0o644)
    failure = _execute([str(blocked)], tmp_path, 60)
    assert failure is not None and "Permission denied" in failure


def test_the_runner_returns_a_real_process_exit_and_its_output_tail(tmp_path: Path) -> None:
    """A clean exit is no failure; another exit status keeps the last 600 bytes of the output.

    Parameters
    ----------
    tmp_path : Path
        Working directory and log of each run.
    """
    from sc_neurocore.safety_cert._vivado_runner import _execute

    assert _execute([sys.executable, "-c", "print('routed')"], tmp_path, 120) is None
    assert "routed" in (tmp_path / "vivado.log").read_text(encoding="utf-8").splitlines()
    output = "x" * 700 + "tail\n"
    script = f"import sys; sys.stdout.write({output!r}); sys.exit(3)"
    failure = _execute([sys.executable, "-c", script], tmp_path, 120)
    log = (tmp_path / "vivado.log").read_bytes()
    assert len(log) > 600
    assert failure == f"Vivado exited 3: {log[-600:].decode('utf-8', errors='replace').strip()}"
    assert failure.endswith("x" * 100 + "tail")


def test_the_runner_stops_the_whole_process_group_at_its_limit(tmp_path: Path) -> None:
    """At the limit the command and the process it started are both stopped.

    Parameters
    ----------
    tmp_path : Path
        Working directory and log of the run.
    """
    from sc_neurocore.safety_cert._vivado_runner import _execute

    script = (
        "import subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); "
        "print(f'child-pid={child.pid}', flush=True); time.sleep(600)"
    )
    assert (
        _execute([sys.executable, "-c", script], tmp_path, 20.0) == "Vivado exceeded 20.0 seconds"
    )
    marker = re.search(r"child-pid=(\d+)", (tmp_path / "vivado.log").read_text(encoding="utf-8"))
    assert marker is not None
    child = int(marker.group(1))
    deadline = time.monotonic() + 30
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
