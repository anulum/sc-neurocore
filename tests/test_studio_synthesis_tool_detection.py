# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synthesis tool detection

"""Check that discovered tools can compile a circuit from a Studio job directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

from tools.host_limits import time_limit

if TYPE_CHECKING:
    from starlette.testclient import TestClient

from tests.studio_synthesis_support import (
    check_tools,
)
from tests.studio_synthesis_support import client as client


class TestToolDetection:
    """Detection of the EDA tools."""

    def test_check_tools_returns_dict(self) -> None:
        """Tool detection reports availability and version for Yosys and nextpnr."""
        result = check_tools()
        assert "yosys" in result
        assert "nextpnr_ice40" in result
        for tool_info in result.values():
            assert "available" in tool_info
            assert "version" in tool_info

    def test_check_tools_has_all_expected(self) -> None:
        """Tool detection reports exactly the expected tools."""
        result = check_tools()
        expected = {"yosys", "nextpnr_ice40", "nextpnr_ecp5", "firtool"}
        assert set(result.keys()) == expected

    def test_tools_status_endpoint(self, client: TestClient) -> None:
        """The tools-status endpoint reports Yosys availability as a boolean."""
        r = client.get("/api/synth/tools-status")
        assert r.status_code == 200
        data = r.json()
        assert "yosys" in data
        assert isinstance(data["yosys"]["available"], bool)


def test_relative_search_path_survives_the_synthesis_working_directory(tmp_path: Path) -> None:
    """Compile a gate with the same Yosys installation that discovery reports."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("yosys", "gcc"):
        installed = shutil.which(name)
        assert installed is not None, f"The Studio toolchain requires {name}"
        (tools / name).symlink_to(Path(installed).absolute())
    source = Path(__file__).resolve().parents[1] / "src"
    environment = dict(os.environ, PYTHONPATH=str(source), PATH="bin" + os.pathsep + os.defpath)
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            """import json
from sc_neurocore.studio.bit_true_execution import resolve_native_tool
from sc_neurocore.studio.synthesis import check_tools, run_synthesis

status = check_tools()
result = run_synthesis("module top(input a,b,output y); assign y=a & b; endmodule",
                       "ice40", tool_status=status)
print(json.dumps([status["yosys"], result, resolve_native_tool("gcc")]))
""",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(90),
    )
    status, result, compiler = json.loads(run.stdout)
    assert status["available"] and status["version"]
    assert result["success"], result
    assert result["resources"]["luts"] == 1
    assert Path(compiler) == tools / "gcc"
