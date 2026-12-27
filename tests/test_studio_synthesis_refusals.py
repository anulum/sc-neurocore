# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synthesis refusals: inputs, evidence, tools and netlist reads

"""Refusals of the Studio synthesis module that a healthy host never produces.

Each case gives the public entry points one broken input, or lets a routed design
disappear or grow between the router's success and the terminal's reading of it,
and checks the bounded, path-free answer.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio import synthesis
from sc_neurocore.studio.synthesis import (
    multi_target_synthesis,
    run_pnr,
    run_synthesis,
    run_synthesis_terminal,
)
from sc_neurocore.studio.synthesis_profiles import _TARGETS
from tests.test_studio_synthesis_terminal import selected_request
from tests.traced_interpreter import NO_TRACER, TRACER, run_with_a_pause

_MODULE = "module top(input wire a, output wire y); assign y = a; endmodule\n"


@pytest.fixture(scope="module")
def selected() -> dict[str, Any]:
    """Return real compile and co-simulation evidence, shared read-only."""
    return selected_request()


def _netlist(tmp_path: Path) -> Path:
    """Write the smallest netlist that is a JSON object and return its path."""
    path = tmp_path / "design.json"
    path.write_text('{"modules": {}}', encoding="utf-8")
    return path


def test_a_target_naming_an_unlisted_tool_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only allowlisted executables are resolved, whatever a target profile names."""
    monkeypatch.setitem(_TARGETS, "probe", dict(_TARGETS["ice40"], pnr="unlisted-tool"))
    with pytest.raises(ValueError, match="Unsupported EDA tool: unlisted-tool"):
        run_pnr(str(_netlist(tmp_path)), "probe")


def test_a_target_without_a_device_cannot_build_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile that names a router but no device is refused before any launch."""
    monkeypatch.setitem(_TARGETS, "probe", dict(_TARGETS["ice40"], device=None))
    (tmp_path / "nextpnr-ice40").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="PnR target device is not configured"):
        run_pnr(str(_netlist(tmp_path)), "probe")


def test_place_and_route_reports_its_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A router that does not end within its time is stopped and reported.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the router's real deadline is 120 seconds, which no test may
    spend, so the outcome replaces the router launch.
    """
    netlist = str(_netlist(tmp_path))
    (tmp_path / "nextpnr-ice40").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(tmp_path))

    def timed_out(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(synthesis, "_run_eda_command", timed_out)
    assert run_pnr(netlist, "ice40") == {"success": False, "error": "PnR timed out (120s)"}


@pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs Yosys and nextpnr-ice40",
)
def test_place_and_route_refuses_a_missing_folder_and_keeps_a_blocking_destination(
    tmp_path: Path,
) -> None:
    """A missing output folder is refused before routing; a blocked destination is kept.

    A real Yosys run writes the iCE40 netlist and the real router routes it. When
    the routed design's destination is a folder, promotion fails, the answer is
    bounded and the folder is left as it was.
    """
    (tmp_path / "top.v").write_text(_MODULE, encoding="utf-8")
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    netlist = str(tmp_path / "design.json")
    unavailable = run_pnr(netlist, "ice40", output_dir=tmp_path / "missing")
    assert unavailable == {"success": False, "error": "PnR working directory is unavailable"}
    destination = tmp_path / "design.asc"
    destination.mkdir()
    (destination / "kept").write_bytes(b"earlier")
    blocked = run_pnr(netlist, "ice40", output_dir=tmp_path)
    assert blocked == {"success": False, "error": "PnR command or output failed"}
    assert (destination / "kept").read_bytes() == b"earlier"
    routed = run_pnr(netlist, "ice40", output_dir=tmp_path / "fresh")
    assert routed == {"success": False, "error": "PnR working directory is unavailable"}
    (tmp_path / "fresh").mkdir()
    assert run_pnr(netlist, "ice40", output_dir=tmp_path / "fresh")["success"] is True
    assert (tmp_path / "fresh" / "design.asc").stat().st_size > 0


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (7, "must be a string"),
        ("  \n", "must not be empty"),
        ("// " + "x" * (2 * 1024 * 1024), "exceeds 2 MiB"),
    ],
    ids=["type", "empty", "size"],
)
def test_source_text_is_checked_before_any_tool_runs(source: Any, message: str) -> None:
    """Single-target and multi-target synthesis refuse the same malformed source.

    Parameters
    ----------
    source : Any
        Source that is not text, is blank, or is too large.
    message : str
        A pattern the refusal must match.
    """
    with pytest.raises(ValueError, match=message):
        run_synthesis(source, "ice40")
    with pytest.raises(ValueError, match=message):
        multi_target_synthesis(source)


@pytest.mark.parametrize(
    ("source", "target", "message"),
    [
        ("  \n", "ecp5", "non-empty string"),
        ("// " + "x" * (2 * 1024 * 1024), "ecp5", "exceeds 2 MiB"),
        (_MODULE, "no-such-target", "Unknown target"),
    ],
    ids=["empty", "size", "target"],
)
def test_terminal_checks_source_and_target_before_the_evidence(
    selected: dict[str, Any], source: str, target: str, message: str
) -> None:
    """The terminal refuses a malformed source or target before reading evidence.

    Parameters
    ----------
    selected : dict[str, Any]
        Real compile and co-simulation evidence.
    source : str
        RTL text given to the terminal.
    target : str
        Requested target.
    message : str
        A pattern the refusal must match.
    """
    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(
            source,
            target,
            compile_traceability=selected["compile_traceability"],
            cosim_parity=selected["cosim_parity"],
        )


@pytest.mark.parametrize(
    ("record", "path", "value", "message"),
    [
        ("compile_traceability", ("schema_version",), "other.v9", r"compile-traceability\.v1"),
        ("compile_traceability", ("status",), "failed", "not completed"),
        ("compile_traceability", ("output",), None, "compile evidence is malformed"),
        ("compile_traceability", ("input_sha256",), "0" * 64, "input digest is invalid"),
        ("compile_traceability", ("source_payload", "dt"), "0.1", "source dt is invalid"),
        ("compile_traceability", ("source_payload", "params"), [], "parameters are invalid"),
        (
            "compile_traceability",
            ("source_payload", "params", "delta_theta"),
            True,
            "parameters are invalid",
        ),
        ("cosim_parity", ("configuration",), None, "co-simulation evidence is malformed"),
        ("cosim_parity", ("module_name",), "another_module", "module does not match"),
    ],
    ids=[
        "schema",
        "status",
        "output",
        "input-digest",
        "dt",
        "params",
        "param-value",
        "configuration",
        "module",
    ],
)
def test_terminal_refuses_each_malformed_evidence_field(
    selected: dict[str, Any], record: str, path: tuple[str, ...], value: object, message: str
) -> None:
    """One malformed field of either evidence record is refused by name.

    Parameters
    ----------
    selected : dict[str, Any]
        Real compile and co-simulation evidence.
    record : str
        Which evidence record is altered.
    path : tuple[str, ...]
        Keys leading to the altered field.
    value : object
        The malformed value.
    message : str
        A pattern the refusal must match.
    """
    evidence = {key: deepcopy(selected[key]) for key in ("compile_traceability", "cosim_parity")}
    holder = evidence[record]
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(selected["verilog"], "ecp5", **evidence)


_ROUTE = """
import json, sys
from pathlib import Path
from sc_neurocore.studio.synthesis import run_synthesis_terminal
request = json.loads(Path(sys.argv[1]).read_text())
execution = run_synthesis_terminal(
    request["verilog"],
    "ecp5",
    compile_traceability=request["compile_traceability"],
    cosim_parity=request["cosim_parity"],
)
print(json.dumps([execution.report, execution.netlist_json is None, execution.routed_design is None]))
"""


@pytest.mark.skipif(TRACER is None, reason=NO_TRACER)
@pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("nextpnr-ecp5") is None,
    reason="needs Yosys and nextpnr-ecp5",
)
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (Path.unlink, "Place-and-route completed without a routed-design artefact"),
        (
            lambda routed: os.truncate(routed, 16 * 1024 * 1024 + 1),
            "Routed design exceeds 16 MiB artefact limit",
        ),
    ],
    ids=["removed", "grown"],
)
def test_terminal_does_not_report_a_routed_design_it_cannot_keep(
    selected: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], None],
    message: str,
) -> None:
    """A route is a success only while its design is there and within the limit.

    The installed Yosys and nextpnr finish the design. The process stops at the
    moment the routed design is in its final place, and the file changes there
    before the terminal reads it.

    Parameters
    ----------
    selected : dict[str, Any]
        Real compile and co-simulation evidence.
    tmp_path : Path
        Folder for the request and every temporary file of the run.
    monkeypatch : pytest.MonkeyPatch
        Sets the folder for temporary files.
    change : Callable[[Path], None]
        What happens to the routed design.
    message : str
        The reason the terminal must report.
    """
    request = tmp_path / "request.json"
    request.write_text(json.dumps(selected), encoding="utf-8")
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    def meanwhile() -> None:
        (routed,) = tmp_path.glob("sc_silicon_terminal_*/design.config")
        assert routed.stat().st_size > 0
        change(routed)

    done = run_with_a_pause(tmp_path, _ROUTE, str(request), calls="rename", meanwhile=meanwhile)
    report, no_netlist, no_routed_design = json.loads(done.stdout)
    assert no_netlist is False
    assert no_routed_design is True
    assert report["status"] == "failed"
    assert report["place_and_route"] == {"success": False, "error": message}
    assert report["artifacts"]["routed_design_sha256"] is None
