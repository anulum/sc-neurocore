# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ECP5 route evidence refusals

"""Drive every ECP5 route evidence refusal with real tools, compiler output and a recorded route.

``tests/fixtures/ecp5_route/routed_50mhz/route.json`` is the router report of a real out-of-context
route of the composed Dense graph on LFE5U-25F at 50 MHz, recorded with the module's own ``_route``;
its ``capture.json`` names the Yosys and nextpnr-ecp5 builds. The packed-resource, clock and
calibration checks pass that report, or an altered copy of it, through ``record_ecp5_run``, the
function ``run_ecp5_feedback`` hands every router report to. The router and version refusals run the real tools: a compiled graph with four Dense
layers needs more MULT18X18D than the part has, and a limit no process can meet stops the version
query. Where the tools are not installed, the same tests check the not-installed record instead.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from sc_neurocore.safety_cert._ecp5_route_evidence import (
    ECP5_DEVICE,
    record_ecp5_run,
    run_ecp5_feedback,
)
from sc_neurocore.studio.resource_feedback import PASS, UNDETERMINED, VIOLATION
from sc_neurocore.studio.synthesis import _resolve_eda_tool
from tests.engine_requirement import require_engine
from tests.test_evidence_packet import TOOL_TIMEOUT_S, read_json, require_simulator
from tests.test_formal_replay_integrity import _bind_route_report, _rebind

ROUTED = Path(__file__).parent / "fixtures" / "ecp5_route" / "routed_50mhz"
_DSP_HEAVY = (
    "sc.graph @dsp_heavy_dense {\n"
    '  %0 = sc.input "features" : vec<fixed<5,3>,3>\n'
    '  %1 = sc.input "weight_words" : vec<fixed<6,4>,6>\n'
    '  %2 = sc.input "leak_word" : i10\n'
    '  %3 = sc.input "gain_word" : fixed<10,8>\n'
    + "".join(
        f"  %{5 + k} = sc.dense_forward %0, weights=%1, leak=%2, gain=%3, ni=3, nn=2, len=7, dw=10, "
        f"input_seed={2 * k + 1}, weight_seed={2 * k + 2}, y_min=-128, y_max=499 : vec<bool,2>\n"
        for k in range(4)
    )
    + "".join(f'  sc.output "spikes_{k}" %{5 + k}\n' for k in range(4))
    + "}\n"
)


def _tools_installed() -> bool:
    """Return whether both the synthesis tool and the ECP5 router are installed."""
    return _resolve_eda_tool("yosys") is not None and _resolve_eda_tool("nextpnr-ecp5") is not None


def _graph(text: str) -> Any:
    """Compile an IR graph with the native engine."""
    require_engine()
    from sc_neurocore_engine import parse_ir

    return parse_ir(text)


def _recorded() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the recorded router report and its capture record."""
    report = json.loads((ROUTED / "route.json").read_text(encoding="utf-8"))
    capture = json.loads((ROUTED / "capture.json").read_text(encoding="utf-8"))
    return report, capture


def _budgets() -> dict[str, Any]:
    """Return the emitter's LFE5U-25F budgets for the composed Dense graph at 50 MHz."""
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    _, estimate = _graph(_COMPOSED_DENSE).emit_sv_with_report(f"ecp5:{ECP5_DEVICE}", 50)
    return dict(estimate)


def test_a_graph_that_needs_more_multipliers_than_the_part_is_refused_by_the_router(
    tmp_path: Path,
) -> None:
    """Four Dense layers do not fit the part's MULT18X18D blocks, and nextpnr's own refusal is kept.

    Parameters
    ----------
    tmp_path : Path
        Receives the routed RTL.
    """
    result = run_ecp5_feedback(
        _graph(_DSP_HEAVY), tmp_path / "target.sv", clock_mhz=50, timeout_seconds=TOOL_TIMEOUT_S
    )
    if not _tools_installed():
        assert result["checks"][0]["name"] == "toolchain"
        return
    (check,) = result["checks"]
    assert check["name"] == "place_and_route" and check["verdict"] == UNDETERMINED
    assert check["detail"].startswith("nextpnr-ecp5 exited 255: ")
    assert "MULT18X18D" in check["detail"] and "place_and_route" not in result
    assert result["verdict"] == UNDETERMINED and (tmp_path / "target.sv").is_file()


def test_the_packet_states_an_ecp5_route_that_did_not_complete(tmp_path: Path) -> None:
    """A packet for the same graph lists the incomplete route among what it does not establish.

    Parameters
    ----------
    tmp_path : Path
        Owns the IR source and the packet.
    """
    require_engine()
    assert shutil.which("iverilog") and shutil.which("vvp"), "a packet export needs Icarus Verilog"
    source, packet = tmp_path / "graph.sc", tmp_path / "packet"
    source.write_text(_DSP_HEAVY, encoding="utf-8")
    arguments = ["evidence-packet", "export", str(source), "-o", str(packet), "--cycles", "20"]
    arguments += ["--target", "ecp5", "--clock-mhz", "50"]
    arguments += ["--pnr-timeout-seconds", str(int(TOOL_TIMEOUT_S))]
    assert main(arguments) == 0
    boundary = (packet / "evidence.txt").read_text(encoding="utf-8")
    if not _tools_installed():
        assert "No place and route" in boundary
        return
    assert "Out-of-context ECP5 routing produced no completed route" in boundary
    assert not (packet / "synthesis/ecp5_replay").exists()


@pytest.fixture(scope="module")
def ecp5_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export the routed implementation of a real composed Dense graph."""
    require_engine()
    require_simulator()
    if not _tools_installed():
        pytest.skip("This replay requires Yosys and nextpnr-ecp5")
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    root = tmp_path_factory.mktemp("ecp5-packet")
    source, packet = root / "graph.sc", root / "packet"
    source.write_text(_COMPOSED_DENSE, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(source),
                "-o",
                str(packet),
                "--cycles",
                "20",
                "--target",
                "ecp5",
                "--clock-mhz",
                "12",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert read_json(packet / "synthesis/pnr_report.json")["place_and_route"]["success"]
    return packet


@pytest.mark.parametrize("rebuild", [False, True], ids=["mapped-netlist", "from-target-rtl"])
def test_ecp5_packet_replays_the_original_route(
    ecp5_packet: Path, tmp_path: Path, rebuild: bool
) -> None:
    """Route the retained netlist or regenerate it byte for byte before routing."""
    manifest = read_json(ecp5_packet / "manifest.json")
    packet = tmp_path / "packet"
    shutil.copytree(ecp5_packet, packet)
    assert (
        main(
            [
                "evidence-packet",
                "verify",
                str(packet),
                "--expected-manifest-sha256",
                manifest["manifest_sha256"],
            ]
        )
        == 0
    )
    recipe = read_json(packet / "synthesis/pnr_report.json")["replay"]
    retained = packet / recipe["root"]
    work = tmp_path / "replay"
    work.mkdir()
    if rebuild:
        shutil.copyfile(packet / "synthesis/target.sv", work / "design.sv")
        (script,) = recipe["yosys_scripts"]
        subprocess.run(
            ["yosys", "-q", "-p", (retained / script).read_text(encoding="utf-8")],
            cwd=work,
            capture_output=True,
            check=True,
            timeout=TOOL_TIMEOUT_S,
        )
    else:
        shutil.copyfile(retained / "design.json", work / "design.json")
    assert (work / "design.json").read_bytes() == (retained / "design.json").read_bytes()
    subprocess.run(
        [recipe["router"], *recipe["arguments"]],
        cwd=work,
        capture_output=True,
        check=True,
        timeout=TOOL_TIMEOUT_S,
    )
    original, routed = read_json(retained / "route.json"), read_json(work / "route.json")
    assert original["fmax"] and original["fmax"] == routed["fmax"]
    assert original["utilization"] == routed["utilization"]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("legacy", ""),
        ("mixed-target", "packet mixes iCE40 and ECP5"),
        ("wrong-seed", "ECP5 replay recipe does not match"),
        ("wrong-device", "ECP5 replay recipe does not match"),
        ("invalid-route", "ECP5 replay raw report does not match"),
        ("route-not-complete", "ECP5 replay raw report does not match"),
        ("invalid-estimate", "ECP5 replay raw report does not match"),
        ("incomplete-resources", "ECP5 replay raw report does not match"),
        ("invalid-clocks", "ECP5 replay raw report does not match"),
        ("unrepresentable-clock", "ECP5 replay raw report does not match"),
        ("changed-rtl", "ECP5 replay target RTL does not match"),
        ("missing-rtl", "ECP5 replay target RTL does not match"),
        ("invalid-json", "ECP5 replay raw report is not valid JSON"),
        ("invalid-object", "ECP5 replay raw report does not match"),
        ("missing-resources", "ECP5 replay raw report does not match"),
        ("changed-timing", "ECP5 replay raw report does not match"),
        ("completion-summary", "packet synthesis or route summary is incomplete or inconsistent"),
        ("source-summary", "packet synthesis or route summary is incomplete or inconsistent"),
    ],
)
def test_ecp5_replay_bindings_hold_even_when_rehashed(
    ecp5_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    problem: str,
) -> None:
    """Validate integrity using the public verifier with internally rehashed variations."""
    packet = tmp_path / "packet"
    shutil.copytree(ecp5_packet, packet)
    route = packet / "synthesis/pnr_report.json"
    report = read_json(route)
    replay = report["replay"]
    root = packet / replay["root"]
    if change == "legacy":
        report.pop("replay")
        shutil.rmtree(root)
    elif change == "wrong-seed":
        replay["arguments"][replay["arguments"].index("--seed") + 1] = "2"
    elif change == "wrong-device":
        report["device"] = "LFE5U-45F-CABGA381-6"
    elif change == "invalid-route":
        report["place_and_route"] = []
    elif change == "route-not-complete":
        report["place_and_route"]["success"] = False
    elif change == "invalid-estimate":
        report["estimate"] = {}
    elif change == "changed-rtl":
        rtl = packet / "synthesis/target.sv"
        rtl.write_bytes(rtl.read_bytes() + b"\n")
    elif change == "missing-rtl":
        (packet / "synthesis/target.sv").unlink()
    elif change == "changed-timing":
        next(iter(report["place_and_route"]["fmax"].values()))["achieved"] *= 2
    elif change in ("completion-summary", "source-summary"):
        synthesis_path = packet / "synthesis/synthesis.json"
        synthesis = read_json(synthesis_path)
        summary = synthesis["place_and_route"]
        if change == "completion-summary":
            summary["router_completed"] = False
        else:
            summary["target_rtl"] = "design.sv"
        synthesis_path.write_text(json.dumps(synthesis), encoding="utf-8")
        evidence_path = packet / "evidence.json"
        evidence = read_json(evidence_path)
        evidence["synthesis"] = synthesis
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    elif change == "mixed-target":
        path = packet / "synthesis/ice40_replay/report.json"
        path.parent.mkdir()
        shutil.copyfile(root / "route.json", path)
        manifest_path = packet / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["members"].append(
            {
                "path": path.relative_to(packet).as_posix(),
                "category": "report",
                "description": "Another real route report",
            }
        )
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        raw = root / "route.json"
        if change in {"invalid-json", "invalid-object"}:
            raw.write_bytes(b"[" if change == "invalid-json" else b"[]")
        else:
            data = read_json(raw)
            if change == "missing-resources":
                del data["utilization"]
            elif change == "incomplete-resources":
                data["utilization"] = {}
                report["place_and_route"]["utilisation"] = {}
            elif change == "invalid-clocks":
                data["fmax"] = []
                report["place_and_route"]["fmax"] = {}
            else:
                next(iter(data["fmax"].values()))["achieved"] = 10**400
            raw.write_text(json.dumps(data), encoding="utf-8")
        replay["sha256"]["route.json"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    if change not in ("completion-summary", "source-summary"):
        route.write_text(json.dumps(report), encoding="utf-8")
    if change == "legacy":
        _bind_route_report(packet)
    expected = _rebind(packet)
    assert main(
        ["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", expected]
    ) == bool(problem)
    if problem:
        assert problem in capsys.readouterr().out


def test_ecp5_replay_does_not_replace_a_retained_route(ecp5_packet: Path, tmp_path: Path) -> None:
    """Preserve a verified packet when retention is repeated at its target RTL path."""
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    packet = tmp_path / "packet"
    shutil.copytree(ecp5_packet, packet)
    target = packet / "synthesis/target.sv"
    with pytest.raises(FileExistsError):
        run_ecp5_feedback(
            _graph(_COMPOSED_DENSE),
            target,
            clock_mhz=12,
            timeout_seconds=TOOL_TIMEOUT_S,
            retain_inputs=True,
        )
    digest = read_json(ecp5_packet / "manifest.json")["manifest_sha256"]
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )


def test_tool_versions_that_cannot_answer_in_time_leave_the_toolchain_undetermined(
    tmp_path: Path,
) -> None:
    """A limit no process can meet stops the version query before any route is attempted.

    Parameters
    ----------
    tmp_path : Path
        Would receive the routed RTL, which is never written.
    """
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    target = tmp_path / "target.sv"
    result = run_ecp5_feedback(
        _graph(_COMPOSED_DENSE),
        target,
        clock_mhz=50,
        timeout_seconds=1e-9,  # expires: record an incomplete route
    )
    (check,) = result["checks"]
    assert check["name"] == "toolchain" and check["verdict"] == UNDETERMINED
    if _tools_installed():
        assert "exceeded 1e-09 s" in check["detail"]
    else:
        assert check["detail"].startswith("not installed: ")
    assert "toolchain" not in result and not target.exists()


@pytest.mark.parametrize(
    ("clock", "timeout"), [(0, 60.0), (-5, 60.0), (50, 0.0), (50, math.inf), (50, math.nan)]
)
def test_route_arguments_must_be_positive_and_finite(
    clock: int, timeout: float, tmp_path: Path
) -> None:
    """A clock or a time limit that is not positive and finite is refused before any tool runs.

    Parameters
    ----------
    clock : int
        Requested router clock.
    timeout : float
        Requested time limit.
    tmp_path : Path
        Would receive the routed RTL.
    """
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    with pytest.raises(ValueError, match="positive and finite"):
        run_ecp5_feedback(
            _graph(_COMPOSED_DENSE),
            tmp_path / "target.sv",
            clock_mhz=clock,
            timeout_seconds=timeout,
        )


def _record(
    report: Any, estimate: dict[str, Any], versions: dict[str, str], clock: int = 50
) -> dict[str, Any]:
    """Pass one router report through ``record_ecp5_run``, as ``run_ecp5_feedback`` does after a route.

    Parameters
    ----------
    report : Any
        The router report, recorded or altered.
    estimate : dict[str, Any]
        The emitter's report: the part's budgets and the calibrated bounds.
    versions : dict[str, str]
        The tool version lines the run reports.
    clock : int, default=50
        The routing constraint in MHz.

    Returns
    -------
    dict[str, Any]
        The completed route result.
    """
    return record_ecp5_run({"checks": []}, estimate, versions, report, clock_mhz=clock)


def _named(result: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the one check of ``result`` with ``name``.

    Parameters
    ----------
    result : dict[str, Any]
        A completed route result.
    name : str
        The check's name.

    Returns
    -------
    dict[str, Any]
        That check.
    """
    matches: list[dict[str, Any]] = [c for c in result["checks"] if c["name"] == name]
    (check,) = matches
    return check


def test_packed_resources_are_read_only_for_the_selected_part() -> None:
    """The recorded utilisation fits LFE5U-25F; against another part's budget it is incomplete."""
    report, capture = _recorded()
    budgets, versions = _budgets(), capture["versions"]
    routed = _record(report, budgets, versions)
    assert _named(routed, "logic_fits_device")["verdict"] == PASS
    used = routed["place_and_route"]["utilisation"]
    assert used["MULT18X18D"] == {"used": 19, "available": 28}
    assert routed["core_logic_cells"] == used["TRELLIS_COMB"]["used"]
    larger = _record(report, {**budgets, "dsp_budget": 156}, versions)
    assert "MULT18X18D" not in larger["place_and_route"]["utilisation"]
    partial = _named(larger, "logic_fits_device")
    assert partial["verdict"] == UNDETERMINED and partial["detail"] == "incomplete ECP5 utilisation"
    over = json.loads(json.dumps(report))
    over["utilization"]["MULT18X18D"]["used"] = 29
    exceeded = _named(_record(over, budgets, versions), "logic_fits_device")
    assert exceeded["verdict"] == VIOLATION and exceeded["detail"] == ["MULT18X18D"]
    absent = _record({**report, "utilization": report["critical_paths"]}, budgets, versions)
    assert _named(absent, "logic_fits_device")["detail"] == "incomplete ECP5 utilisation"
    assert absent["core_logic_cells"] is None


def test_routed_clocks_accept_only_complete_measurements_at_the_requested_clock() -> None:
    """The recorded clock holds at its 50 MHz constraint; another clock or a bad value is refused."""
    report, capture = _recorded()
    budgets, versions = _budgets(), capture["versions"]
    routed = _record(report, budgets, versions)
    assert routed["place_and_route"]["fmax"] == report["fmax"]
    assert _named(routed, "timing")["detail"] == report["fmax"]
    (name,) = report["fmax"]
    altered = [
        (report, 25),
        ({**report, "fmax": report["critical_paths"]}, 50),
        *(
            ({**report, "fmax": {name: {**report["fmax"][name], "achieved": achieved}}}, 50)
            for achieved in (0, -1.0, math.inf, True, "20")
        ),
    ]
    for damaged, clock in altered:
        refused = _record(damaged, budgets, versions, clock)
        assert refused["place_and_route"]["fmax"] == {}
        assert _named(refused, "timing")["verdict"] == UNDETERMINED


def test_calibrated_bounds_need_the_calibrated_tools_units_and_every_resource() -> None:
    """Packed counts are compared only with calibrated tools and units and complete utilisation."""
    report, capture = _recorded()
    budgets, versions = _budgets(), capture["versions"]
    bounds = {
        "logic_unit": "TRELLIS_COMB",
        "memory_unit": "DP16KD",
        "logic_upper_bound": 2000,
        "register_upper_bound": 500,
        "memory_upper_bound": 0,
        "dsp_upper_bound": 19,
    }

    def compare(
        estimate: dict[str, Any], tools: dict[str, str], dsp_budget: int = budgets["dsp_budget"]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Route the recorded report with these bounds; return its estimate check and result."""
        routed = _record(
            report,
            {**budgets, "dsp_budget": dsp_budget, "calibrated_estimate": estimate},
            tools,
        )
        return _named(routed, "estimate"), routed

    within, routed = compare(bounds, versions)
    assert within["verdict"] == PASS
    assert (
        routed["estimate_comparison"] == "packed core resources compared with the calibrated bounds"
    )
    tight, _ = compare({**bounds, "dsp_upper_bound": 18}, versions)
    assert tight["verdict"] == VIOLATION and tight["detail"] == ["MULT18X18D: 19 > 18"]
    older = {**versions, "nextpnr-ecp5": "nextpnr-ecp5 -- (Version 0.5)"}
    other_yosys = {**versions, "yosys": "Yosys 0.9 (git sha1 1979e0b)"}
    for estimate, tools in (
        ({**bounds, "logic_unit": "LUT4"}, versions),
        ({**bounds, "memory_unit": "EBR"}, versions),
        (bounds, older),
        (bounds, other_yosys),
    ):
        refused, routed = compare(estimate, tools)
        assert refused["verdict"] == UNDETERMINED
        assert refused["detail"] == "calibration toolchain or resource units differ"
        assert routed["estimate_comparison"] == refused["detail"]
    incomplete, _ = compare(bounds, versions, dsp_budget=156)
    assert incomplete["verdict"] == UNDETERMINED
    assert incomplete["detail"] == "incomplete packed core utilisation"
    uncalibrated = _record(report, {**budgets, "calibrated_estimate": None}, versions)
    assert not [c for c in uncalibrated["checks"] if c["name"] == "estimate"]
    assert uncalibrated["estimate_comparison"] == budgets["static_estimate_reason"]


def test_a_report_without_its_sections_leaves_the_route_undetermined() -> None:
    """A report missing its clocks or utilisation, or not a mapping, records no route at all."""
    report, capture = _recorded()
    budgets, versions = _budgets(), capture["versions"]
    no_clocks = {key: value for key, value in report.items() if key != "fmax"}
    for damaged, detail in ((no_clocks, "'fmax'"), ([report], None)):
        result = _record(damaged, budgets, versions)
        (check,) = result["checks"]
        assert check["name"] == "place_and_route" and check["verdict"] == UNDETERMINED
        assert detail is None or check["detail"] == detail
        assert "place_and_route" not in result and "verdict" not in result
