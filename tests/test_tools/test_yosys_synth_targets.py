# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Xilinx target coverage and mapping parameters

"""Verify the deployable designs, selected shapes and mapping evidence."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools import host_limits
from tools import yosys_synth as tool
from tools.yosys_synth_report import merge_reports


def test_synthesis_inventory_covers_xilinx_hdl() -> None:
    """Match each production declaration to its file, including shared sources."""
    hdl = Path(__file__).resolve().parents[2] / "hdl"
    declarations: dict[str, Path] = {}
    # Formal harnesses, equivalence models, the frames of measurements and other technology
    # bindings have their own entry points. The Xilinx list uses the generic clock leaf.
    alternatives = {
        "ice40/sc_dense_matrix_layer.v",
        "shd_event/tech/generic/sc_mem.v",
        "shd_event/tech/generic/sc_sram_macro.v",
        "shd_event/tech/ihp_sg13g2/cells_clkgate.v",
        "shd_event/tech/ihp_sg13g2/macro_stubs.v",
        "shd_event/tech/ihp_sg13g2/sc_sram_macro.v",
    }
    for path in sorted(hdl.rglob("*")):
        if path.suffix not in {".v", ".sv"} or path.name.startswith("tb_"):
            continue
        relative = path.relative_to(hdl)
        if (
            relative.parts[0] in {"formal", "equiv", "fixtures"}
            or relative.as_posix() in alternatives
        ):
            continue
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.DOTALL)
        names = re.findall(r"\bmodule\s+(?:automatic\s+)?(\w+)", source)
        assert names, path
        for name in names:
            assert name not in declarations, name
            declarations[name] = path
    filelist = hdl / "shd_event" / "xilinx_7series.f"
    event = [hdl.parent / line for line in filelist.read_text().splitlines() if line.endswith(".v")]
    assert set(tool.preprocess_hdl("sc_shd_event_p")) == set(event)
    assert set(tool.EXCLUDED_MODULES) == {
        "sc_dense_int8_sparse",
        "sc_shd_top",
        "sc_shd_axi_wrapper",
    }
    assert set(tool.MODULES) | set(tool.EXCLUDED_MODULES) == set(declarations)
    assert len(tool.MODULES) + len(tool.EXCLUDED_MODULES) == len(declarations)
    for name in tool.MODULES:
        sources = tool.preprocess_hdl(name)
        assert sources[-1] == declarations[name]
        assert len(sources) == len(set(sources))
        assert all(path.is_file() for path in sources)


def test_priority_router_mapping_records_the_measured_design(tmp_path: Path) -> None:
    """Require matching parameters from synthesis to the merged report.

    Parameters
    ----------
    tmp_path : Path
        Directory for the native router report and invalid submissions.
    """
    name = "sc_aer_router"
    report = tmp_path / "router.json"
    script = tool.REPO_ROOT / "tools" / "yosys_synth.py"
    run = subprocess.run(
        [sys.executable, str(script), "--module", name, "--json", str(report), "--markdown"],
        cwd=tmp_path,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=host_limits.time_limit(240),
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "N_SRC=4" in run.stdout and "PRIORITY_ENABLED=1" in run.stdout
    assert not list(tmp_path.glob("yosys_*"))
    data = json.loads(report.read_text())
    (row,) = data["modules"]
    assert row["ok"] and row["luts"] > 0 and row["ffs"] > 0
    assert row["configuration"]["parameters"] == {
        "N_SRC": 4,
        "N_TGT": 16,
        "MAX_FANOUT": 8,
        "DATA_WIDTH": 8,
        "TIMESTAMP_WIDTH": 8,
        "PRIO_WIDTH": 2,
        "PRIORITY_ENABLED": 1,
        "QUEUE_DEPTH": 4,
        "MAX_LATENCY_CYCLES": 1000,
    }
    combined = merge_reports({report: [name]}, [name])
    combined.write(tmp_path / "combined.json")
    assert json.loads((tmp_path / "combined.json").read_text()) == data
    for damaged in (
        {**row, "luts": 0, "ffs": 0, "dsp": 0, "bram": 0},
        {**row, "ok": False, "error": "invalid measurement"},
    ):
        report.write_text(json.dumps({**data, "modules": [damaged]}))
        with pytest.raises(ValueError, match="counts"):
            merge_reports({report: [name]}, [name])
    for wrong in (0, True):
        row["configuration"]["parameters"]["PRIORITY_ENABLED"] = wrong
        report.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="configuration"):
            merge_reports({report: [name]}, [name])
    del row["configuration"]
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="configuration"):
        merge_reports({report: [name]}, [name])


def test_dense_shapes_and_graph_mapping_match_the_native_results() -> None:
    """A smaller measured circuit must never be mistaken for the default shape."""
    baseline = tool.REPO_ROOT / "benchmarks/results/yosys_synth.json"
    result = json.loads(baseline.read_text())
    rows = {row["module"]: row for row in result["modules"]}
    dense = {"N_INPUTS": 5, "N_OUTPUTS": 2}
    for name, parameters in {
        "sc_block_floating_dense": {**dense, "BLOCK_SIZE": 3},
        "sc_mixed_precision_dense": dense,
        "sc_dense_folded_q88_core": {"N_INPUTS": 8, "N_NEURONS": 8},
    }.items():
        row = rows[name]
        assert row["configuration"]["parameters"] == parameters
        assert row["ok"] and min(row["luts"], row["dsp"], row["ffs"]) > 0
    for name in ("sc_graph_forward", "sc_dcls_layer_core"):
        assert "&if " in rows[name]["configuration"]["abc9_script"]
        assert rows[name]["dsp"] and rows[name]["luts"]
    assert (
        rows["sc_shd_int_core"]["configuration"]["network"] == "hdl/fixtures/shd_int_network.json"
    )


@pytest.mark.parametrize(
    ("name", "setting"),
    [("sc_mixed_precision_dense", "parameters"), ("sc_graph_forward", "abc9_script")],
)
def test_native_arithmetic_mapping(
    name: str, setting: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Map real arithmetic and retain the configuration in the table and JSON.

    Parameters
    ----------
    name : str
        Dense or graph module from the RTL inventory.
    setting : str
        The part of the mapping configuration that changes for this module.
    tmp_path : Path
        Destination of the native report.
    capsys : pytest.CaptureFixture[str]
        Human-readable table for the same synthesis run.
    """
    path = tmp_path / "result.json"
    assert tool.main(["--module", name, "--json", str(path), "--markdown"]) == 0
    output = capsys.readouterr().out
    (row,) = json.loads(path.read_text())["modules"]
    assert row["module"] == name and row["ok"]
    assert row["luts"] > 0 and row["dsp"] > 0
    assert f"| `{name}` | {row['luts']} | {row['ffs']} |" in output
    if setting == "parameters":
        assert "N_INPUTS=5" in output and "N_OUTPUTS=2" in output
        assert row["configuration"][setting] == {"N_INPUTS": 5, "N_OUTPUTS": 2}
        assert row["ffs"] > 0
    else:
        assert row["configuration"][setting] in output
        assert row["ffs"] == 0
    (restored,) = merge_reports({path: [name]}, [name]).modules
    assert restored.luts == row["luts"] and restored.dsp == row["dsp"]
