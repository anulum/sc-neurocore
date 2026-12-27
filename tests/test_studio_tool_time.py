# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — time limits of the Studio's FPGA tools

"""A tool that reaches a time limit is stopped, and the answer names the limit.

The limits here really expire: the installed Yosys gets a design that needs about a
minute of processor time and a limit of about a second.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.safety_cert.evidence_toolchain import synthesize
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.synthesis import (
    EdaProcessLimits,
    multi_target_synthesis,
    run_pnr,
    run_synthesis,
    supported_targets,
)
from sc_neurocore.studio.tool_time import ToolTime
from tools.host_limits import time_limit

_YOSYS = shutil.which("yosys")
needs_yosys = pytest.mark.skipif(_YOSYS is None, reason="needs Yosys")
needs_router = pytest.mark.skipif(
    _YOSYS is None or shutil.which("nextpnr-ice40") is None,
    reason="needs Yosys and nextpnr-ice40",
)

_SMALL = "module top(input wire a, output wire y); assign y = a; endmodule\n"
_LARGE = """module top(input clk, input [47:0] a, input [47:0] b, output reg [95:0] y);
always @(posedge clk) y <= a * b + (a ^ (b << 3)) * (b + a);
endmodule
"""


def _wall(tool: str, seconds: str) -> str:
    """Return the answer for a tool that was still running when its time was over."""
    return (
        f"{tool} did not finish within the {seconds} s this run may take. "
        "In the Studio the limit follows SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS; "
        "a Python caller sets wall_seconds of EdaProcessLimits."
    )


def _processor(tool: str, seconds: str) -> str:
    """Return the answer for a tool that used up its processor time."""
    return (
        f"{tool} used up the {seconds} s of processor time it may take. "
        "In the Studio SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS sets the limit; "
        "a Python caller sets cpu_seconds of EdaProcessLimits."
    )


def _tool(folder: Path, name: str, script: str) -> None:
    """Write an executable shell script as one tool."""
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(f"#!/bin/sh\n{script}", encoding="utf-8")
    (folder / name).chmod(0o755)


@needs_yosys
@pytest.mark.parametrize(
    ("limits", "answer"),
    [
        # expires: Yosys needs about a minute for this design.
        (EdaProcessLimits(wall_seconds=0.5), _wall("yosys", "0.5")),
        (EdaProcessLimits(cpu_seconds=1.0, wall_seconds=600.0), _processor("yosys", "1")),
        (EdaProcessLimits(cpu_seconds=0.5, wall_seconds=600.0), _processor("yosys", "1")),
    ],
    ids=["time", "processor-time", "processor-time-rounded-up"],
)
def test_a_stopped_synthesis_names_its_limit_and_the_setting(
    limits: EdaProcessLimits, answer: str
) -> None:
    """The real Yosys is stopped at the limit that comes first, and the answer says which.

    Parameters
    ----------
    limits : EdaProcessLimits
        Limits of the run.
    answer : str
        The whole expected error.
    """
    result = run_synthesis(_LARGE, "ice40", process_limits=limits)
    assert (result["success"], result["timed_out"]) == (False, True)
    assert result["error"] == answer
    assert result["target"] == "ice40"
    assert "resources" not in result


@needs_router
def test_a_stopped_router_names_its_limit_and_the_setting(tmp_path: Path) -> None:
    """The real router cannot load its device in a thousandth of a second; it can without a limit.

    Parameters
    ----------
    tmp_path : Path
        Folder for the real netlist.
    """
    (tmp_path / "top.v").write_text(_SMALL, encoding="utf-8")
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    netlist = str(tmp_path / "design.json")
    # expires: nextpnr reads a device database of several megabytes first.
    stopped = run_pnr(netlist, "ice40", process_limits=EdaProcessLimits(wall_seconds=0.001))
    assert stopped == {"success": False, "error": _wall("nextpnr-ice40", "0.001")}
    over = ToolTime(seconds=600.0, ends_at=time.monotonic())
    late = run_pnr(netlist, "ice40", tool_time=over)
    assert late == {"success": False, "error": _wall("nextpnr-ice40", "600")}
    assert run_pnr(netlist, "ice40")["success"] is True


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX signals")
def test_a_tool_ended_from_outside_is_not_said_to_have_used_up_its_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same signal ends a tool at its ceiling and by an operator's hand.

    Parameters
    ----------
    tmp_path : Path
        Folder of the tool that kills itself.
    monkeypatch : pytest.MonkeyPatch
        Makes that folder the whole search path.
    """
    _tool(tmp_path / "bin", "yosys", 'echo "reading"\nkill -9 $$\n')
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    result = run_synthesis(_SMALL, "ice40", process_limits=EdaProcessLimits(cpu_seconds=60.0))
    assert result["success"] is False
    assert result["error"] == "Synthesis failed. Log:\nreading\n"
    assert "timed_out" not in result


@needs_yosys
def test_the_tools_of_one_request_share_its_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once one target has used up the time, no further one gets a time of its own.

    The first Yosys on the search path hangs; every later start is the installed Yosys,
    which could finish the small design at once.

    Parameters
    ----------
    tmp_path : Path
        Folder of the hanging tool and of its mark.
    monkeypatch : pytest.MonkeyPatch
        Puts the tool first on the search path.
    """
    _tool(
        tmp_path / "bin",
        "yosys",
        f"[ \"$1\" = --version ] || ! mkdir '{tmp_path}/hung' 2>/dev/null || "
        f"exec /bin/sleep 86400\nexec '{_YOSYS}' \"$@\"\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    # expires: the first tool never ends by itself.
    results = multi_target_synthesis(_SMALL, process_limits=EdaProcessLimits(wall_seconds=1.0))
    assert (tmp_path / "hung").is_dir()
    assert {name: row["error"] for name, row in results["targets"].items()} == dict.fromkeys(
        supported_targets(), _wall("yosys", "1")
    )
    assert run_synthesis(_SMALL, "ice40")["success"] is True


def test_a_time_that_is_over_has_nothing_left() -> None:
    """The time runs from its beginning and never turns negative."""
    begun = ToolTime.from_now(3600.0)
    assert begun.seconds == 3600.0
    assert 0.0 < begun.left() <= 3600.0
    assert ToolTime(seconds=5.0, ends_at=time.monotonic() - 100.0).left() == 0.0


def test_a_limit_that_cannot_be_kept_is_refused() -> None:
    """A tool time must be a positive number of seconds."""
    for seconds in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="EDA process time limit must be positive"):
            EdaProcessLimits(wall_seconds=seconds)


@needs_yosys
def test_the_evidence_record_keeps_the_limit_it_was_given(tmp_path: Path) -> None:
    """An evidence packet's synthesis ends at the limit of its caller and says so.

    Parameters
    ----------
    tmp_path : Path
        The packet folder.
    """
    record = synthesize(_LARGE, tmp_path, timeout_seconds=0.5)  # expires: Yosys needs a minute
    assert (record["status"], record["reason"]) == ("failed", _wall("yosys", "0.5"))
    report = json.loads((tmp_path / record["report"]).read_text(encoding="utf-8"))
    assert report["error"] == record["reason"]


@pytest.mark.parametrize(
    ("route", "body"),
    [
        ("/api/synth/run", {"verilog": _SMALL}),
        ("/api/synth/multi-target", {"verilog": _SMALL}),
        ("/api/synth/pnr", {"job_id": "sj_absent"}),
        ("/api/synth/pnr", {"json_path": "sj_absent/design.json"}),
        ("/api/pipeline/run", {"graph": {}}),
    ],
    ids=["run", "multi-target", "pnr-job", "pnr-path", "pipeline"],
)
def test_every_tool_route_hands_its_job_the_larger_part_of_the_job_time(
    tmp_path: Path, route: str, body: dict[str, Any]
) -> None:
    """The tools must end before the job does, so that their answer still gets out.

    Parameters
    ----------
    tmp_path : Path
        The job root.
    route : str
        The route that starts the job.
    body : dict[str, Any]
        A request it accepts.
    """
    seconds = time_limit(400.0)
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=seconds
    )
    client = TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )
    assert client.post(route, json=body).status_code == 200
    (request,) = (tmp_path / "jobs").glob("*/.studio_process_payload.json")
    handed = json.loads(request.read_text(encoding="utf-8"))
    assert handed["eda_process_wall_seconds"] == pytest.approx(0.9 * seconds)
    assert settings.eda_process_wall_seconds == pytest.approx(0.9 * seconds)
