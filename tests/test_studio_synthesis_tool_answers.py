# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synthesis with tools that are absent or cannot start

"""What the Studio says when an EDA tool is absent or cannot start.

The tools are found through ``PATH``, so each case sets a search path of its own:
an empty folder, a program whose interpreter was removed, or a file that is no
program at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sc_neurocore.studio.app import app
from sc_neurocore.studio.synthesis import check_tools, run_pnr, run_synthesis

_MODULE = "module top(input wire a, output wire y); assign y = a; endmodule\n"
_TOOLS = {
    "yosys": "yosys",
    "nextpnr_ice40": "nextpnr-ice40",
    "nextpnr_ecp5": "nextpnr-ecp5",
    "firtool": "firtool",
}
_ABSENT = {name: {"available": False, "version": None} for name in _TOOLS}
_REMOVED_INTERPRETER = "#!/nonexistent/interpreter\n"
_NO_PROGRAM = "not a program\n"


def _path_of(folder: Path, content: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make one folder the whole search path and lay every tool out there, or none."""
    folder.mkdir()
    for program in _TOOLS.values() if content is not None else ():
        (folder / program).write_text(str(content), encoding="utf-8")
        (folder / program).chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))


def _netlist(folder: Path) -> str:
    """Write the smallest netlist that is a JSON object and return its path."""
    path = folder / "design.json"
    path.write_text('{"modules": {}}', encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    "content",
    [None, _REMOVED_INTERPRETER, _NO_PROGRAM],
    ids=["absent", "interpreter-removed", "no-program"],
)
def test_tools_that_cannot_start_are_reported_as_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None
) -> None:
    """A tool that is absent or cannot be started is unavailable, on the page too.

    Parameters
    ----------
    tmp_path : Path
        Folder for the search path.
    monkeypatch : pytest.MonkeyPatch
        Sets the search path.
    content : str | None
        What every tool's file holds, or ``None`` for an empty folder.
    """
    _path_of(tmp_path / "bin", content, monkeypatch)
    assert check_tools() == _ABSENT
    answer = TestClient(app, base_url="http://127.0.0.1").get("/api/synth/tools-status")
    assert answer.status_code == 200
    assert answer.json() == _ABSENT


@pytest.mark.parametrize(
    ("content", "synthesis_error", "routing_error"),
    [
        (
            None,
            "yosys not found. Install: https://github.com/YosysHQ/yosys",
            "nextpnr-ice40 not found",
        ),
        (_REMOVED_INTERPRETER, "yosys not found", "nextpnr-ice40 not found"),
        (_NO_PROGRAM, "Synthesis command or output failed", "PnR command or output failed"),
    ],
    ids=["absent", "interpreter-removed", "no-program"],
)
def test_a_run_whose_tool_cannot_start_names_no_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
    synthesis_error: str,
    routing_error: str,
) -> None:
    """Synthesis and routing end with a bounded answer that holds no host path.

    Parameters
    ----------
    tmp_path : Path
        Folder for the search path and the netlist.
    monkeypatch : pytest.MonkeyPatch
        Sets the search path.
    content : str | None
        What every tool's file holds, or ``None`` for an empty folder.
    synthesis_error : str
        The answer of the synthesis.
    routing_error : str
        The answer of place and route.
    """
    _path_of(tmp_path / "bin", content, monkeypatch)
    synthesis = run_synthesis(_MODULE, "ice40")
    assert synthesis["success"] is False
    assert synthesis["error"] == synthesis_error
    assert "resources" not in synthesis
    assert str(tmp_path) not in json.dumps(synthesis)
    assert run_pnr(_netlist(tmp_path), "ice40") == {"success": False, "error": routing_error}
