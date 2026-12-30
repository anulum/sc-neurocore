# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Headless synthesis and ABC lifetime

"""Check the emitted netlists, reported resources and cancellation of real Yosys runs."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Literal

import pytest

from sc_neurocore.hdl.yosys import run_yosys
from tests.toolchain_support import require_executable
from tools.host_limits import time_limit
from tools.yosys_synth_report import final_cell_count

ROOT = Path(__file__).resolve().parents[1]
MUX = ROOT / "hdl" / "sc_mux_add.v"


def _headless(directory: Path) -> dict[str, str]:
    """Give a child a narrow display and a script path wider than the display."""
    env = {**os.environ, "COLUMNS": "80", "TMPDIR": str(directory)}
    env.pop("TERM", None)
    return env


def test_headless_priority_queue_mapping(tmp_path: Path) -> None:
    """Map the priority queue and compare its report with Yosys's design total.

    Parameters
    ----------
    tmp_path : Path
        Directory for the measured report, reference run and private scratch.
    """
    scratch = tmp_path / ("long-" * 20)
    scratch.mkdir()
    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/bench_aer_priority_queue.py",
            "--events",
            "128",
            "--repeats",
            "2",
            "--json",
            str(report),
        ],
        cwd=ROOT,
        env=_headless(scratch),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )
    assert result.returncode == 0, result.stderr
    measured = json.loads(report.read_text(encoding="utf-8"))
    assert measured["priority_violations"] == measured["fifo_tie_violations"] == 0
    assert measured["yosys"]["exit_code"] == 0
    assert measured["yosys"]["version"].startswith("Yosys ")
    assert measured["hardware_measurement_claimed"] is False
    assert measured["host_context"]["runtime_cpuset_shield_claimed"] is False
    assert not list(scratch.iterdir())

    source = "sc_aer_priority_queue.v"
    shutil.copyfile(ROOT / "hdl" / source, tmp_path / source)
    script = (
        f"read_verilog -sv {source}; synth -top sc_aer_priority_queue; "
        "tee -q -o counts.json stat -json"
    )
    run_yosys(
        [require_executable("yosys"), "-p", script],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(300),
    )
    counts = json.loads((tmp_path / "counts.json").read_text(encoding="utf-8"))
    assert measured["yosys"]["cell_count"] == counts["design"]["num_cells"] > 0


def test_formal_evidence_can_map_before_checking_a_property(tmp_path: Path) -> None:
    """Map the actual multiplexer, then prove its equal-input property.

    Parameters
    ----------
    tmp_path : Path
        Separate directories for the job, its short-lived files and the packet.
    """
    for tool in ("sby", "yosys", "cvc5"):
        require_executable(tool)
    source = tmp_path / "source"
    source.mkdir()
    scratch = tmp_path / ("mapping-" * 15 + "proof files")
    scratch.mkdir()
    shutil.copyfile(MUX, source / MUX.name)
    (source / "check.v").write_text(
        "module check_mux(input wire a,b,sel);\n"
        "  wire out; sc_mux_add gate(a,b,sel,out);\n"
        "  always @* if (a == b) assert(out == a);\nendmodule\n",
        encoding="ascii",
    )
    (source / "mux.sby").write_text(
        "[options]\nmode bmc\ndepth 2\n\n[engines]\nsmtbmc cvc5\n\n"
        "[script]\nread -formal sc_mux_add.v\nsynth -top sc_mux_add\n"
        "read -formal check.v\nprep -top check_mux\n\n[files]\nsc_mux_add.v\ncheck.v\n",
        encoding="ascii",
    )
    program = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from sc_neurocore.safety_cert.evidence_packet import FormalTarget, run_formal_job\n"
        "from tools.host_limits import time_limit\n"
        "root = Path(sys.argv[1])\n"
        "target = FormalTarget('sc_mux_add', 'mux.sby', 'equal inputs')\n"
        "record = run_formal_job(root / 'source', target, root / 'packet', timeout_s=time_limit(60))\n"
        "print(json.dumps(record))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        cwd=ROOT,
        env=_headless(scratch),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    assert run.returncode == 0, run.stderr
    record = json.loads(run.stdout)
    assert (record["status"], record["verdict"], record["returncode"]) == ("run", "PASS", 0)
    assert "DONE (PASS, rc=0)" in (tmp_path / "packet" / record["log"]).read_text(encoding="utf-8")
    assert not list(scratch.iterdir())


def test_stat_counts_every_instance_in_a_hierarchy(tmp_path: Path) -> None:
    """Count both multiplexers when Yosys prints one table per module.

    Parameters
    ----------
    tmp_path : Path
        Working directory for a pair of independently selectable outputs.
    """
    shutil.copyfile(MUX, tmp_path / MUX.name)
    (tmp_path / "pair.v").write_text(
        "module pair(input [1:0] a,b,sel, output [1:0] out);\n"
        "  sc_mux_add left(a[0], b[0], sel[0], out[0]);\n"
        "  sc_mux_add right(a[1], b[1], sel[1], out[1]);\n"
        "endmodule\n",
        encoding="ascii",
    )
    script = (
        "read_verilog sc_mux_add.v pair.v; synth -top pair; tee -q -o counts.json stat -json; stat"
    )
    mapped = run_yosys(
        [require_executable("yosys"), "-p", script],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(60),
    )
    counts = json.loads((tmp_path / "counts.json").read_text(encoding="utf-8"))
    assert len(counts["modules"]) == 2
    assert final_cell_count(mapped.stdout) == counts["design"]["num_cells"] == 2


@pytest.mark.parametrize("target", ["ice40", "ecp5"])
def test_makefile_produces_a_mapped_mux(target: Literal["ice40", "ecp5"], tmp_path: Path) -> None:
    """Build each standalone recipe under a non-interactive shell.

    Parameters
    ----------
    target : str
        FPGA family to map to.
    tmp_path : Path
        Standalone project containing only the RTL and generated recipe.
    """
    from sc_neurocore.compiler.intelligence import generate_oss_makefile

    shutil.copyfile(MUX, tmp_path / MUX.name)
    recipe = generate_oss_makefile("sc_mux_add", target=target)
    (tmp_path / "Makefile").write_text(recipe, encoding="utf-8")
    netlist = "sc_mux_add.json"
    scratch = tmp_path / "mapping files"
    scratch.mkdir()
    result = subprocess.run(
        [require_executable("make"), netlist],
        cwd=tmp_path,
        env={**_headless(scratch), "TERM": "dumb"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
    )
    assert result.returncode == 0, result.stderr
    assert not list(scratch.iterdir())
    mapped = json.loads((tmp_path / netlist).read_text(encoding="utf-8"))["modules"]["sc_mux_add"]
    assert set(mapped["ports"]) == {"a", "b", "sel", "out"}
    primitive = "SB_LUT4" if target == "ice40" else "LUT4"
    assert [cell["type"] for cell in mapped["cells"].values()].count(primitive) == 1


def test_mapping_with_and_without_a_time_budget(tmp_path: Path) -> None:
    """Run the installed mapper and cancel a second job with no time remaining.

    Parameters
    ----------
    tmp_path : Path
        Directory for the two designs and their requested netlists.
    """
    yosys = require_executable("yowasp-yosys" if os.name == "nt" else "yosys")
    shutil.copyfile(MUX, tmp_path / MUX.name)
    script = "read_verilog sc_mux_add.v; synth -top sc_mux_add; write_json mux.json"
    run_yosys([yosys, "-p", script], cwd=tmp_path, timeout=time_limit(180), check=True)
    mapped = json.loads((tmp_path / "mux.json").read_text(encoding="utf-8"))
    cells = mapped["modules"]["sc_mux_add"]["cells"]
    assert [cell["type"] for cell in cells.values()] == ["$_MUX_"]

    source = "sc_aer_priority_queue.v"
    shutil.copyfile(ROOT / "hdl" / source, tmp_path / source)
    script = f"read_verilog -sv {source}; synth -top sc_aer_priority_queue; write_json queue.json"
    with pytest.raises(subprocess.TimeoutExpired):
        run_yosys(
            [yosys, "-p", script],
            cwd=tmp_path,
            timeout=0,  # expires: the exhausted budget must stop the mapper before it writes
            check=True,
        )
    assert not (tmp_path / "queue.json").exists()


@pytest.mark.parametrize(
    ("benchmark", "size"),
    [("adc_to_spike_quantiser", "--samples"), ("aer_priority_queue", "--events")],
)
def test_reference_without_synthesis_tools(tmp_path: Path, benchmark: str, size: str) -> None:
    """Keep the measured CPU results distinct from unavailable synthesis and proof results.

    Parameters
    ----------
    tmp_path : Path
        Directory for the report and the empty executable search path.
    benchmark : str
        Benchmark entry point to run.
    size : str
        Argument that controls the number of samples or events.
    """
    report = tmp_path / "reference.json"
    script = ROOT / "benchmarks" / f"bench_{benchmark}.py"
    result = subprocess.run(
        [sys.executable, str(script), size, "128", "--repeats", "2", "--json", str(report)],
        cwd=tmp_path,
        env={**_headless(tmp_path), "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=True,
    )
    measured = json.loads(report.read_text(encoding="utf-8"))
    assert measured == json.loads(result.stdout)
    assert report.with_suffix(".json.license").is_file()
    assert measured["hardware_measurement_claimed"] is False
    assert measured["yosys"]["available"] is False
    assert measured["yosys"]["elapsed_ns"] == 0
    if benchmark == "adc_to_spike_quantiser":
        assert measured["total_samples"] == 256 and measured["total_spikes"] == 30
        assert measured["yosys"]["cells"] == -1
        assert measured["formal"]["available"] is measured["formal"]["passed"] is False
    else:
        assert measured["priority_violations"] == measured["fifo_tie_violations"] == 0
        assert measured["yosys"]["cell_count"] is None


def test_benchmarks_reject_an_empty_timing_sample() -> None:
    """A missing timing distribution must never yield a per-sample median."""
    from benchmarks.bench_adc_to_spike_quantiser import run as measure_adc
    from benchmarks.bench_dcls_q88_rtl import run as measure_dcls

    with pytest.raises(ValueError, match="samples"):
        measure_adc(samples=0, repeats=1)
    with pytest.raises(ValueError, match="repeats"):
        measure_dcls(samples=10, repeats=0, taps=16)
    with pytest.raises(ValueError, match="taps"):
        measure_dcls(samples=10, repeats=1, taps=0)


def test_synthesis_error_retains_the_tool_diagnostic(tmp_path: Path) -> None:
    """Keep a failed design's diagnostic separate from valid statistics.

    Parameters
    ----------
    tmp_path : Path
        Empty working directory in which the requested module is absent.
    """
    command = [require_executable("yosys"), "-p", "hierarchy -check -top missing_mux"]
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run_yosys(command, cwd=tmp_path, check=True, timeout=time_limit(60))
    assert "missing_mux" in failure.value.stderr
    assert final_cell_count(failure.value.stdout) is None


@pytest.mark.parametrize("tool", ["yosys", "sby"])
def test_timeout_releases_the_child_input(tmp_path: Path, tool: str) -> None:
    """Prove the mapper or formal reader started and let go of its pipe on timeout.

    Parameters
    ----------
    tmp_path : Path
        Working directory for the command, netlist and named pipe.
    tool : str
        Yosys and ABC share a process group. SymbiYosys starts a separate one for Yosys.
    """
    shutil.copyfile(MUX, tmp_path / MUX.name)
    pipe = tmp_path / "next.v"
    os.mkfifo(pipe)
    if tool == "sby":
        (tmp_path / "proof.sby").write_text(
            "[options]\nmode bmc\ndepth 2\n\n[engines]\nsmtbmc cvc5\n\n"
            "[script]\nread -formal sc_mux_add.v\nwrite_json ../ready.json\n"
            "read -formal ../../next.v\nprep -top sc_mux_add\n\n[files]\nsc_mux_add.v\n",
            encoding="ascii",
        )
        command = [require_executable(tool), "-f", "proof.sby"]
        product = tmp_path / "proof" / "ready.json"
    else:
        (tmp_path / "map.abc").write_text(
            "write_blif mapped.blif;\nsource next.v;\n", encoding="ascii"
        )
        script = "read_verilog sc_mux_add.v; synth -top sc_mux_add -noabc; abc -script map.abc"
        command = [require_executable(tool), "-p", script]
        product = tmp_path / "mapped.blif"
    with pytest.raises(subprocess.TimeoutExpired):
        run_yosys(command, cwd=tmp_path, timeout=time_limit(5))
    assert product.stat().st_size > 0
    # A non-blocking writer can only open the pipe while the reader is alive.
    with pytest.raises(OSError) as gone:
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
    assert gone.value.errno == errno.ENXIO
