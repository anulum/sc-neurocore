# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native synthesis resource report contracts

"""Check synthesis status, source closures and native resource table formats."""

from __future__ import annotations

import importlib.util
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest


def _load_tool() -> Any:
    """Load the production synthesis command without starting synthesis.

    Returns
    -------
    Any
        Command module exposing the resource reader and CLI entry point.
    """
    repo_root = Path(__file__).resolve().parents[2]
    tool_path = repo_root / "tools" / "yosys_synth.py"
    spec = importlib.util.spec_from_file_location("yosys_synth", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_yosys_synth_allow_skips_rejects_zero_synthesis_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse an artifact run when every native synthesis attempt fails.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Scoped command arguments, discovery and native-result substitutions.
    """
    tool = _load_tool()

    monkeypatch.setattr(
        tool.shutil, "which", lambda name: "/usr/bin/yosys" if name == "yosys" else None
    )
    monkeypatch.setattr(tool, "preprocess_hdl", lambda _module: [])
    monkeypatch.setattr(tool, "MODULES", ["sc_lif_neuron"])
    monkeypatch.setattr(
        tool,
        "run_synth",
        lambda module, sources: tool.SynthResult(
            module, 0, 0, 0, 0, False, "synthesis timed out (120s)"
        ),
    )

    monkeypatch.setattr(sys, "argv", ["yosys_synth.py"])
    assert tool.main() == 1

    monkeypatch.setattr(sys, "argv", ["yosys_synth.py", "--allow-skips"])
    assert tool.main() == 1


def test_yosys_synth_allow_skips_accepts_partial_synthesis_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain partial results only under the explicit artifact skip policy.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Scoped discovery and one successful plus one failed synthesis result.
    """
    tool = _load_tool()

    monkeypatch.setattr(
        tool.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"yosys", "sv2v"} else None,
    )
    monkeypatch.setattr(tool, "preprocess_hdl", lambda _module: [])
    monkeypatch.setattr(tool, "MODULES", ["working", "unsupported"])

    def _run_synth(module: str, _sources: list[Path]) -> Any:
        if module == "working":
            return tool.SynthResult(module, 1, 2, 0, 0, True)
        return tool.SynthResult(module, 0, 0, 0, 0, False, "unsupported")

    monkeypatch.setattr(tool, "run_synth", _run_synth)
    monkeypatch.setattr(sys, "argv", ["yosys_synth.py", "--allow-skips"])
    assert tool.main() == 0


def test_yosys_synth_uses_top_specific_dependency_closures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect exactly the HDL dependencies of each requested top.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Scoped discovery without an external SystemVerilog converter.
    """
    tool = _load_tool()
    monkeypatch.setattr(tool.shutil, "which", lambda _name: None)

    encoder_sources = tool.preprocess_hdl("sc_bitstream_encoder")
    assert [source.name for source in encoder_sources] == ["sc_bitstream_encoder.v"]

    top_sources = tool.preprocess_hdl("sc_neurocore_top")
    assert [source.stem for source in top_sources] == [
        "sc_bitstream_encoder",
        "sc_bitstream_synapse",
        "sc_dotproduct_to_current",
        "sc_lif_neuron",
        "sc_axil_cfg",
        "sc_dense_layer_core",
        "sc_firing_rate_bank",
        "sc_neurocore_top",
    ]


def test_yosys_synth_parses_cell_name_before_count_from_last_stat_block() -> None:
    """Read only the final legacy table and aggregate each FPGA cell family."""
    tool = _load_tool()
    output = """
1. Printing statistics.
     LUT6                          999
2. Printing statistics.
     LUT2                           20
     LUT3                           16
     LUT4                            1
     LUT6                           44
     FDCE                           17
     FDPE                           16
     RAMB36E1                        2
     DSP48E1                         3
"""

    assert tool.parse_stat_output(output) == {
        "luts": 81,
        "ffs": 33,
        "bram": 2,
        "dsp": 3,
    }


@pytest.mark.parametrize(
    ("output", "luts"),
    [
        (
            # Final sc_lif_neuron table from native Yosys 0.33.
            "3. Printing statistics.\n"
            "     DSP48E1                         2\n"
            "     FDCE                           49\n"
            "     LUT2                           21\n"
            "     LUT3                            3\n"
            "     LUT4                           35\n"
            "     LUT5                            2\n"
            "     LUT6                           48\n",
            109,
        ),
        (
            # Same source and synth_xilinx command under official Yosys 0.70.
            "3. Printing statistics.\n"
            "        2   DSP48E1\n"
            "       49   FDCE\n"
            "       25   LUT2\n"
            "       22   LUT3\n"
            "       36   LUT4\n"
            "        3   LUT5\n"
            "       40   LUT6\n",
            126,
        ),
    ],
)
def test_yosys_synth_reads_both_native_lif_resource_tables(output: str, luts: int) -> None:
    """Preserve measured LIF resources across the native table format change.

    Parameters
    ----------
    output : str
        Resource rows captured from the two native synthesis versions.
    luts : int
        Independently summed LUT count for that measured netlist.
    """
    assert _load_tool().parse_stat_output(output) == {
        "luts": luts,
        "ffs": 49,
        "bram": 0,
        "dsp": 2,
    }


def test_native_synthesis_cli_records_converted_axi_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Synthesise the repository AXI slave and reconcile the table with its native report."""
    runner = Path(__file__).resolve().parents[2] / "tools/yosys_synth.py"
    report = tmp_path / "reports" / "resources.json"
    module = "sc_axil_cfg"
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        sys, "argv", [str(runner), "--module", module, "--json", str(report), "--markdown"]
    )
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(runner), run_name="__main__")
    assert status.value.code == 0
    output = capsys.readouterr().out
    assert f"sv2v: {module} preprocessed" in output
    data = json.loads(report.read_text())
    assert data["yosys_version"] and data["sv2v_version"]
    (row,) = data["modules"]
    assert row["module"] == module and row["ok"] and not row["error"]
    assert row["ffs"] > 0 and row["luts"] > 0
    counts = " | ".join(str(row[key]) for key in ("luts", "ffs", "bram", "dsp"))
    assert f"| `{module}` | {counts} | OK |" in output


def test_missing_synthesis_tools_cannot_yield_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Distinguish missing Yosys from a missing SystemVerilog converter."""
    tool = _load_tool()
    module = "sc_axil_cfg"
    yosys = shutil.which("yosys")
    assert yosys is not None
    report = tmp_path / "skipped.json"
    monkeypatch.setattr(
        sys, "argv", ["yosys_synth.py", "--module", module, "--json", str(report), "--allow-skips"]
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    assert tool.main() == 1
    assert "yosys not found" in capsys.readouterr().out
    assert not report.exists()
    missing = tool.run_synth(module, tool.preprocess_hdl(module))
    assert not missing.ok and "yosys not found" in missing.error
    (tmp_path / "yosys").symlink_to(yosys)
    assert tool.main() == 1
    data = json.loads(report.read_text())
    assert data["yosys_version"] and data["sv2v_version"] == ""
    (row,) = data["modules"]
    assert not row["ok"] and "needs sv2v" in row["error"]


def test_broken_axi_closure_preserves_native_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject missing dependency closures and keep the native fallback diagnostic.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the wrapper takes its repository root from its own location
    and has no option for another one, so the root is pointed at a real partial
    tree; every file the wrapper then reads and every tool it runs is real. The
    complete tree is synthesised for real in
    ``test_native_synthesis_cli_records_converted_axi_resources``.
    """
    tool = _load_tool()
    module = "sc_axil_cfg"
    rtl = (tool.REPO_ROOT / "hdl" / f"{module}.v").read_text()
    monkeypatch.setattr(tool, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ValueError, match="no HDL dependency closure"):
        tool.preprocess_hdl("sc_axil_cfg_unknown")
    with pytest.raises(FileNotFoundError, match="sc_axil_cfg.v"):
        tool.preprocess_hdl(module)
    source = tmp_path / "hdl" / f"{module}.v"
    source.parent.mkdir()
    source.write_text(rtl.split("endmodule")[0])
    sources = tool.preprocess_hdl(module)
    assert sources == [source]
    assert "sv2v failed" in capsys.readouterr().out
    result = tool.run_synth(module, sources)
    assert not result.ok and "ERROR" in result.error
    assert result.error in tool.format_markdown([result])
    assert tool.parse_stat_output(result.error) == dict.fromkeys(("luts", "ffs", "bram", "dsp"), 0)


def test_native_yosys_timeout_keeps_the_failed_top(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expire a real synthesis process early and retain the configured deadline and top."""
    tool = _load_tool()
    module = "sc_lif_neuron"
    sources = tool.preprocess_hdl(module)
    run = subprocess.run

    def constrained(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        """Apply a shorter outer budget to the actual Yosys command.

        Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here
        and in the review record: the wrapper fixes its deadline at 120 seconds,
        which no test may spend, so the real Yosys run gets a shorter budget and
        expires for real; the 120-second figure in the report is the wrapper's own.
        """
        assert command[0] == "yosys" and options["timeout"] == 120
        options["timeout"] = 0.001
        return run(command, **options)

    monkeypatch.setattr(subprocess, "run", constrained)
    result = tool.run_synth(module, sources)
    assert result.module == module and not result.ok
    assert "timed out (120s)" in result.error
    assert not any((result.luts, result.ffs, result.bram, result.dsp))
