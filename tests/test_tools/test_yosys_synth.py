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
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import host_limits
from tools import yosys_synth as tool
from tools.json_sidecar import sidecar_problems


def _invoke(
    directory: Path, *args: str, script: Path | None = None, expire: bool = False
) -> subprocess.CompletedProcess[str]:
    """Invoke the unmodified runner with its own temporary directory and real tools."""
    entry = script or tool.REPO_ROOT / "tools/yosys_synth.py"
    command = [sys.executable, str(entry)]
    if expire:
        command = [
            sys.executable,
            "-c",
            "from tools.yosys_synth import main; raise SystemExit(main(reference_seconds=1e-9))",
        ]
    return subprocess.run(
        [*command, *args],
        env={
            **os.environ,
            "TMPDIR": str(directory),
            "PYTHONPATH": os.pathsep.join((str(tool.REPO_ROOT), str(tool.REPO_ROOT / "src"))),
        },
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=host_limits.time_limit(240),
    )


def test_native_cdc_fifo_uses_shared_source(tmp_path: Path) -> None:
    """Synthesise the actual FIFO from the source also containing two synchronisers.

    Parameters
    ----------
    tmp_path : Path
        Destination for the standalone FIFO report.
    """
    report = tmp_path / "fifo.json"
    assert tool.main(["--module", "sc_async_fifo", "--json", str(report)]) == 0
    (fifo,) = json.loads(report.read_text())["modules"]
    assert fifo["module"] == "sc_async_fifo" and fifo["ok"] and fifo["ffs"] > 0


def test_yosys_synth_uses_top_specific_dependency_closures() -> None:
    """Collect exactly the HDL dependencies of each requested top."""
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


def test_native_synthesis_cli_records_converted_axi_resources(tmp_path: Path) -> None:
    """Synthesise the repository AXI slave and reconcile the table with its native report.

    Parameters
    ----------
    tmp_path : Path
        Output location and temporary conversion directory.
    """
    report = tmp_path / "reports" / "resources.json"
    module = "sc_axil_cfg"
    run = _invoke(tmp_path, "--module", module, "--json", str(report), "--markdown")
    assert run.returncode == 0, run.stdout + run.stderr
    assert not list(tmp_path.glob("yosys_*"))
    output = run.stdout
    assert f"sv2v: {module} preprocessed" in output
    data = json.loads(report.read_text())
    assert not sidecar_problems(report, "Xilinx 7-series synthesis results")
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
    args = ["--module", module, "--json", str(report), "--allow-skips"]
    monkeypatch.setenv("PATH", str(tmp_path))
    assert tool.main(args) == 1
    assert "yosys not found" in capsys.readouterr().out
    assert not report.exists()
    missing = tool.run_synth(module, tool.preprocess_hdl(module))
    assert not missing.ok and "yosys not found" in missing.error
    (tmp_path / "yosys").symlink_to(yosys)
    assert tool.main(args) == 1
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
        assert tool.main(["--module", "sc_axil_cfg", "--json", str(report)]) == 1
    skipped = tool.SynthResult(**json.loads(report.read_text())["modules"][0])
    assert not skipped.ok and "needs sv2v" in skipped.error
    encoder = "sc_bitstream_encoder"
    measured = tool.run_synth(encoder, tool.preprocess_hdl(encoder))
    assert measured.ok
    assert tool.exit_code([measured, skipped], allow_skips=True) == 0
    assert tool.exit_code([measured, skipped], allow_skips=False) == 1


def test_broken_axi_closure_preserves_native_errors(tmp_path: Path) -> None:
    """Run the real CLI from an incomplete checkout, then give it a truncated AXI file.

    Parameters
    ----------
    tmp_path : Path
        Partial source tree containing a byte-identical copy of the runner.
    """
    module = "sc_axil_cfg"
    memory = "sc_mem"
    measured = tool.run_synth(memory, tool.preprocess_hdl(memory))
    assert measured.ok and measured.bram > 0
    with pytest.raises(ValueError, match="no HDL dependency closure"):
        tool.preprocess_hdl("sc_axil_cfg_unknown")
    original = tool.REPO_ROOT / "tools/yosys_synth.py"
    script = tmp_path / "partial/tools/yosys_synth.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(original, script)
    assert script.read_bytes() == original.read_bytes()
    missing = _invoke(tmp_path, "--module", module, "--allow-skips", script=script)
    assert missing.returncode == 1
    assert "missing HDL source" in missing.stdout and "sc_axil_cfg.v" in missing.stdout
    source = tmp_path / "partial/hdl" / f"{module}.v"
    source.parent.mkdir()
    rtl = (tool.REPO_ROOT / "hdl" / source.name).read_text()
    source.write_text(rtl.split("endmodule")[0])
    result = tool.run_synth(module, [source])
    assert not result.ok and "sv2v failed" in result.error
    assert tool.exit_code([measured, result], allow_skips=True) == 1
    assert "ERROR:" in tool.format_markdown([result])
    assert "SKIP" not in tool.format_markdown([result])
    assert result.error.replace("\n", " ") in tool.format_markdown([result])
    broken = _invoke(tmp_path, "--module", module, "--markdown", script=script)
    assert broken.returncode == 1
    assert (
        "ERROR" in broken.stdout and "TIMEOUT" not in broken.stdout and "SKIP" not in broken.stdout
    )
    assert not list(tmp_path.glob("yosys_*"))
    assert "sv2v failed" in broken.stdout
    assert tool.parse_stat_output(result.error) == dict.fromkeys(("luts", "ffs", "bram", "dsp"), 0)
    encoder = "sc_bitstream_encoder"
    (native,) = tool.preprocess_hdl(encoder)
    truncated = source.with_name(native.name)
    truncated.write_text(native.read_text().split("endmodule")[0])
    direct = tool.run_synth(encoder, [truncated])
    assert not direct.ok and "ERROR" in direct.error
    assert "sv2v" not in direct.error and direct.status == "ERROR"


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
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report real process expiry on the console, in Markdown and in JSON."""
    report = tmp_path / "timeout.json"
    args = ["--module", "sc_lif_neuron", "--markdown", "--json", str(report)]
    for flags in ([], ["--allow-skips"]):
        assert tool.main([*args, *flags], reference_seconds=1e-9) == 1
        output = capsys.readouterr().out
        assert "TIMEOUT (" in output and "TIMEOUT:" in output and "SKIP" not in output
        (row,) = json.loads(report.read_text())["modules"]
        assert row["module"] == "sc_lif_neuron" and not row["ok"]
        assert "timed out" in row["error"] and "120s" not in row["error"]


def test_expired_router_leaves_no_converted_hdl(tmp_path: Path) -> None:
    """Release the router and priority queue translation after native expiry.

    Parameters
    ----------
    tmp_path : Path
        Fresh child-process workspace for the converted HDL.
    """
    run = _invoke(tmp_path, "--module", "sc_aer_router", expire=True)
    assert run.returncode == 1, run.stderr
    assert "sv2v: sc_aer_router preprocessed 2 file(s)" in run.stdout
    assert "TIMEOUT" in run.stdout
    assert not list(tmp_path.glob("yosys_*"))


def test_trained_shd_rom_workspace_expires_with_synthesis(tmp_path: Path) -> None:
    """Create the trained ROMs before invoking Yosys and remove them on expiry.

    Parameters
    ----------
    tmp_path : Path
        Clean directory for ROMs and a checkout without the fixture.
    """
    top = "sc_shd_int_core"
    expired = _invoke(tmp_path, "--module", top, expire=True)
    assert expired.returncode == 1 and "TIMEOUT" in expired.stdout
    assert not list(tmp_path.glob("yosys_*"))
    script = tmp_path / "partial/tools/yosys_synth.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(tool.REPO_ROOT / "tools/yosys_synth.py", script)
    hdl = tmp_path / "partial/hdl"
    hdl.mkdir()
    (source,) = tool.preprocess_hdl(top)
    shutil.copyfile(source, hdl / source.name)
    missing = _invoke(tmp_path, "--module", top, script=script)
    assert missing.returncode == 1 and "shd_int_network.json" in missing.stdout
    assert not list(tmp_path.glob("yosys_*"))


@pytest.mark.parametrize("module", ["sc_mem", "adc_to_spike_quantiser", "missing_top"])
def test_tcl_synthesis_entrypoint(module: str, tmp_path: Path) -> None:
    """Exercise the Tcl entry point outside the source tree.

    Parameters
    ----------
    module : str
        Xilinx memory, sensor, or an unregistered top that must be refused.
    tmp_path : Path
        Working directory without HDL sources or include files.
    """
    script = tool.REPO_ROOT / "tools" / "yosys_synth.tcl"
    run = subprocess.run(
        ["yosys", "-q", "-c", str(script)],
        cwd=tmp_path,
        env={**os.environ, "MODULE": module, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=host_limits.time_limit(180),
    )
    if module == "missing_top":
        assert run.returncode != 0
        assert module in run.stderr
    else:
        assert run.returncode == 0, run.stderr
        assert f"| `{module}` |" in run.stdout and "| OK |" in run.stdout
    assert not list(tmp_path.iterdir())


def test_native_clock_buffer_stat_requires_the_complete_cell_table(tmp_path: Path) -> None:
    """Reject a truncated or misdirected report even if its resource counts are zero.

    Parameters
    ----------
    tmp_path : Path
        Directory for the native clock buffer report.
    """
    module = "OPENROAD_CLKGATE"
    (source,) = tool.preprocess_hdl(module)
    subprocess.run(
        [
            "yosys",
            "-q",
            "-p",
            f'read_verilog "{source}"; synth_xilinx -flatten -top {module}; tee -o clock.stat stat',
        ],
        cwd=tmp_path,
        check=True,
        timeout=host_limits.time_limit(120),
    )
    complete = (tmp_path / "clock.stat").read_text()
    good = tool.SynthResult.from_stat(module, complete)
    assert good.ok and not any((good.luts, good.ffs, good.bram, good.dsp))
    for name, report in (
        (module, ""),
        ("sc_cg", complete),
        ("sc_lif_neuron", complete.replace(module, "sc_lif_neuron")),
        (module, complete + "\n=== sc_cg ===\n"),
        (module, complete.rstrip().rsplit("\n", 1)[0]),
        (module, complete + "\n4. Printing statistics.\n"),
    ):
        broken = tool.SynthResult.from_stat(name, report)
        assert not broken.ok
        assert "statistics" in broken.error
        assert tool.exit_code([good, broken], allow_skips=True) == 1


def test_unusable_converter_stops_before_mapping(tmp_path: Path) -> None:
    """Fail before any synthesis if the installed sv2v runtime cannot start.

    Parameters
    ----------
    tmp_path : Path
        Directory in which no successful report should appear.
    """
    report = tmp_path / "unavailable.json"
    script = tool.REPO_ROOT / "tools/yosys_synth.py"
    run = subprocess.run(
        [sys.executable, str(script), "--module", "sc_axil_cfg", "--json", str(report)],
        env={**os.environ, "GHCRTS": "--bad-option", "TMPDIR": str(tmp_path)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=host_limits.time_limit(240),
    )
    assert run.returncode == 1
    assert "sv2v" in run.stderr and "Traceback" not in run.stderr
    assert "Synthesising" not in run.stdout and not report.exists()
