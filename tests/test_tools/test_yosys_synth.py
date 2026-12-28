# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native synthesis resource report contracts

"""Check synthesis status, source closures and native resource table formats."""

from __future__ import annotations

import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from tools import yosys_synth as tool


def test_yosys_synth_uses_top_specific_dependency_closures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect exactly the HDL dependencies of each requested top.

    Parameters
    ----------
    tmp_path : Path
        Empty search path for native tools.
    monkeypatch : pytest.MonkeyPatch
        Scoped discovery without an external SystemVerilog converter.
    """
    monkeypatch.setenv("PATH", str(tmp_path))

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
    assert tool.parse_stat_output(output) == {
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


def test_yosys_synth_allow_skips_accepts_partial_synthesis_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allow a missing converter alongside a real successful synthesis."""
    yosys = shutil.which("yosys")
    assert yosys is not None
    (tmp_path / "yosys").symlink_to(yosys)
    report = tmp_path / "partial.json"
    with monkeypatch.context() as context:
        context.setenv("PATH", str(tmp_path))
        context.setattr(
            sys, "argv", ["yosys_synth.py", "--module", "sc_axil_cfg", "--json", str(report)]
        )
        assert tool.main() == 1
    skipped = tool.SynthResult(**json.loads(report.read_text())["modules"][0])
    assert not skipped.ok and "needs sv2v" in skipped.error
    encoder = "sc_bitstream_encoder"
    measured = tool.run_synth(encoder, tool.preprocess_hdl(encoder))
    assert measured.ok
    assert tool.exit_code([measured, skipped], allow_skips=True) == 0
    assert tool.exit_code([measured, skipped], allow_skips=False) == 1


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
    monkeypatch.setattr(sys, "argv", ["yosys_synth.py", "--module", module, "--markdown"])
    assert tool.main() == 1
    output = capsys.readouterr().out
    assert "ERROR" in output and "TIMEOUT" not in output
    assert tool.parse_stat_output(result.error) == dict.fromkeys(("luts", "ffs", "bram", "dsp"), 0)


def test_native_yosys_timeout_keeps_the_failed_top() -> None:
    """Reject an expired real synthesis even beside a successful module."""
    top = "sc_lif_neuron"
    expired = tool.run_synth(top, tool.preprocess_hdl(top), reference_seconds=1e-9)
    assert expired.module == top and not expired.ok
    assert "timed out" in expired.error
    assert not any((expired.luts, expired.ffs, expired.bram, expired.dsp))
    assert "TIMEOUT:" in tool.format_markdown([expired])
    encoder = "sc_bitstream_encoder"
    measured = tool.run_synth(encoder, tool.preprocess_hdl(encoder))
    assert measured.ok and measured.ffs > 0
    for allow in (False, True):
        assert tool.exit_code([expired], allow_skips=allow) == 1
        assert tool.exit_code([measured, expired], allow_skips=allow) == 1
        assert tool.exit_code([measured], allow_skips=allow) == 0


def test_yosys_synth_allow_skips_rejects_zero_synthesis_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report real process expiry on the console, in Markdown and in JSON."""
    report = tmp_path / "timeout.json"
    args = ["yosys_synth.py", "--module", "sc_lif_neuron", "--markdown", "--json", str(report)]
    for flags in ([], ["--allow-skips"]):
        monkeypatch.setattr(sys, "argv", [*args, *flags])
        assert tool.main(reference_seconds=1e-9) == 1
        output = capsys.readouterr().out
        assert "TIMEOUT (" in output and "TIMEOUT:" in output and "SKIP" not in output
        (row,) = json.loads(report.read_text())["modules"]
        assert row["module"] == "sc_lif_neuron" and not row["ok"]
        assert "timed out" in row["error"] and "120s" not in row["error"]
