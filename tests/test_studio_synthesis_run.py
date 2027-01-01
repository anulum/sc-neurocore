# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2027 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2027 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio synthesis run

"""Focused suite: TestRunSynthesis from former test_studio_synthesis.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from typing import Any, cast

import pytest

from sc_neurocore.studio import synthesis
from tests.resource_limits_support import file_size_limit
from tests.studio_linked_installation import REPOSITORY, run_in_installation
from tests.studio_synthesis_support import run_synthesis
from tests.test_studio_synthesis_terminal import selected_request


class TestRunSynthesis:
    """Running synthesis directly."""

    def test_unknown_target_raises(self) -> None:
        """An unknown target raises ValueError."""
        with pytest.raises(ValueError, match="Unknown target"):
            run_synthesis("module t(); endmodule", "nonexistent")

    def test_non_string_verilog_raises(self) -> None:
        """Non-string Verilog raises ValueError."""
        with pytest.raises(ValueError, match="verilog_source must be a string"):
            run_synthesis(cast(Any, 123), "ice40")

    def test_empty_verilog_raises(self) -> None:
        """Empty Verilog raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            run_synthesis("   ", "ice40")

    def test_returns_target_field(self) -> None:
        """A run reports its target."""
        result = run_synthesis("module t(); endmodule", "ice40")
        assert result["target"] == "ice40"


@pytest.mark.skipif(shutil.which("yosys") is None, reason="yosys is not installed")
def test_a_log_that_is_no_utf_8_does_not_stop_the_synthesis() -> None:
    """Yosys prints the bytes a design displays, and any byte may be displayed."""
    plain = "module top(input wire a, output wire y); assign y = a; endmodule\n"
    source = plain.replace("assign", 'initial $display("\\351t\\351"); assign')
    result = run_synthesis(source, "ice40")
    assert result["success"] is True
    assert result["resources"] == run_synthesis(plain, "ice40")["resources"]


@pytest.mark.skipif(shutil.which("yosys") is None, reason="yosys is not installed")
@pytest.mark.parametrize("target", ["ice40", "ecp5", "gowin", "xilinx"])
def test_a_display_and_an_assertion_are_no_hardware(target: str) -> None:
    """Statements for a simulator add no cell, so nextpnr has none that it cannot place.

    Parameters
    ----------
    target : str
        Family of the device.
    """
    plain = "module top(input clk, a, output reg y); always @(posedge clk) y <= a; endmodule\n"
    source = plain.replace("y <= a;", 'begin y <= a; $display("%b", a); assert(a == a); end')
    result = run_synthesis(source, target)
    assert result["success"] is True
    assert result["resources"] == run_synthesis(plain, target)["resources"]
    assert result["resources"]["ffs"] == 1


def test_failed_yosys_discards_written_netlist(tmp_path: Path) -> None:
    """A complete netlist written before a fatal Yosys error must never reach routing.

    The production script ends with ``write_json``, so no source and no host condition can make a
    real Yosys run finish the netlist and then fail. The profiles of the new process therefore have
    a script that goes on: after a second, complete ``write_json`` it asks for a module that
    does not exist. The real Yosys writes the whole netlist and then exits with its own error. The
    nearest case without a changed profile, a netlist the kernel cuts short, is
    ``test_a_netlist_cut_short_by_the_file_size_limit_never_reaches_routing``.
    """
    request = selected_request()
    asked = tmp_path / "request.json"
    asked.write_text(json.dumps(request), encoding="utf-8")
    answer = run_in_installation(
        REPOSITORY / "src",
        """
import json, sys
from pathlib import Path
from sc_neurocore.studio.synthesis import run_synthesis, run_synthesis_terminal
from sc_neurocore.studio.synthesis_profiles import _TARGETS
for profile in _TARGETS.values():
    profile["synth_cmd"] += "; write_json design.json; hierarchy -top missing_top"
request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
verilog, target = request["verilog"], request["target"]
execution = run_synthesis_terminal(
    verilog,
    target,
    compile_traceability=request["compile_traceability"],
    cosim_parity=request["cosim_parity"],
)
print(json.dumps({
    "result": run_synthesis(verilog, target, tool_status={}),
    "report": execution.report,
    "kept": [name for name in ("netlist_json", "routed_design") if getattr(execution, name) is not None],
}))
""",
        str(asked),
    )
    result, report = answer["result"], answer["report"]
    assert result["success"] is False
    assert "missing_top" in result["error"]
    assert "resources" not in result
    assert report["status"] == "failed"
    assert "missing_top" in report["synthesis"]["error"]
    assert report["place_and_route"] is None
    assert answer["kept"] == []
    assert report["artifacts"] == {"netlist_sha256": None, "routed_design_sha256": None}


def test_a_netlist_cut_short_by_the_file_size_limit_never_reaches_routing() -> None:
    """A netlist Yosys could not finish writing is discarded and routing never starts.

    The soft file-size limit is lowered below the netlist for the two calls only.
    Yosys inherits it, the kernel stops it with ``SIGXFSZ`` part-way through
    ``write_json`` and part of the file stays on disk. Neither entry point reports
    resources, routes or keeps a digest; without the limit the same request
    synthesises.
    """
    request = selected_request()
    verilog, target = request["verilog"], request["target"]
    limit = 256 * 1024
    assert len(verilog.encode("utf-8")) < limit
    with file_size_limit(limit):
        cut = run_synthesis(verilog, target, tool_status={})
        execution = synthesis.run_synthesis_terminal(
            verilog,
            target,
            compile_traceability=request["compile_traceability"],
            cosim_parity=request["cosim_parity"],
        )
    assert cut["success"] is False
    assert "resources" not in cut
    assert execution.report["status"] == "failed"
    assert execution.report["place_and_route"] is None
    assert execution.netlist_json is execution.routed_design is None
    assert execution.report["artifacts"] == {"netlist_sha256": None, "routed_design_sha256": None}
    whole = run_synthesis(verilog, target, tool_status={})
    assert whole["success"] is True
    assert whole["resources"]


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "truncated",
        "absent_modules",
        "library",
        "top_level",
        "module",
        "cell",
        "netnames",
        "symlink",
        "hardlink",
        "oversize",
    ],
)
def test_invalid_yosys_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Reject damaged tool output before reporting resources or storing artefacts.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: a released Yosys that exits with success leaves a complete,
    regular netlist, so an empty, cut, module-less or black-box netlist, a link in
    its place, a second name for it, or one over the size limit after a successful
    exit means a faulty or replaced tool. The wrapper runs the real Yosys and only
    then damages its output. The nearest real case, a netlist the kernel cuts short
    while Yosys writes it, is
    ``test_a_netlist_cut_short_by_the_file_size_limit_never_reaches_routing``.
    """
    request = selected_request()
    yosys = shutil.which("yosys")
    assert yosys is not None
    monkeypatch.setenv("REAL_YOSYS", yosys)
    monkeypatch.setenv("NETLIST_DAMAGE", damage)
    marker = tmp_path / "produced"
    monkeypatch.setenv("NETLIST_RECEIPT", str(marker))
    wrapper = tmp_path / "yosys"
    wrapper.write_text(
        """#!/bin/sh
set -eu
"$REAL_YOSYS" "$@"
if [ "$1" = "-s" ]; then
    test -s design.json
    echo generated >> "$NETLIST_RECEIPT"
    case "$NETLIST_DAMAGE" in
        empty) : > design.json ;;
        truncated) printf '{' > design.json ;;
        absent_modules) printf '{}' > design.json ;;
        library) printf '{"modules":{"lib":{"attributes":{"blackbox":1}}}}' > design.json ;;
        top_level) printf '[]' > design.json ;;
        module) printf '{"modules":{"top":[]}}' > design.json ;;
        cell) printf '{"modules":{"top":{"cells":{"u0":[]}}}}' > design.json ;;
        netnames) printf '{"modules":{"top":{"cells":{},"netnames":[]}}}' > design.json ;;
        symlink) mv design.json original; ln -s original design.json ;;
        hardlink) ln design.json original ;;
        oversize) printf '%*s' 16777216 '' >> design.json ;;
    esac
fi
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    result = run_synthesis(request["verilog"], "ecp5", tool_status={})
    assert marker.read_text().splitlines() == ["generated"]
    if damage == "oversize":
        assert result["success"] is True
    else:
        assert result["success"] is False
        assert "resources" not in result
        assert "netlist" in result["error"]
    execution = synthesis.run_synthesis_terminal(
        request["verilog"],
        "ecp5",
        compile_traceability=request["compile_traceability"],
        cosim_parity=request["cosim_parity"],
    )
    assert marker.read_text().splitlines() == ["generated", "generated"]
    assert execution.report["status"] == "failed"
    assert "netlist" in execution.report["synthesis"]["error"]
    assert execution.report["place_and_route"] is None
    assert execution.netlist_json is execution.routed_design is None
    assert execution.report["artifacts"] == {"netlist_sha256": None, "routed_design_sha256": None}
