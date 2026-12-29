# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the cortical column

"""The program states which backends it measured, why the others are absent, and what it was run with."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from benchmarks import bench_cortical_column as program
from sc_neurocore.network.cortical_column import POPULATIONS
from tests.bare_host import BareHost
from tests.model_lane_reports import other_source
from tests.studio_linked_installation import linked_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

PROGRAM = Path(program.__file__)
#: The two workloads of 1544 cells.
SMALL = program.WORKLOADS[:2]
#: Ask for the Go library before it is built.
_REFUSAL = """
import json

from sc_neurocore.network.cortical_column import CorticalColumn

try:
    CorticalColumn(scale=0.02, backend="go")
except RuntimeError as error:
    print(json.dumps({"refusal": str(error)}))
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a repository without compiled libraries, on a host without the engine and Julia."""
    root = tmp_path_factory.mktemp("repository")
    source = linked_installation(
        root,
        real_files=["network/_cortical_column_backends.py"],
        withheld=[
            "accel/go/cortical_column/libcortical_column.so",
            "accel/go/cortical_column/libcortical_column.h",
            "accel/mojo/kernels/libcortical_column.so",
        ],
    )
    (root / "benchmarks").mkdir()
    shutil.copy2(PROGRAM, root / "benchmarks" / PROGRAM.name)
    interpreter = reduced_interpreter(
        tmp_path_factory.mktemp("environment"), withheld=["sc-neurocore-engine", "juliacall"]
    )
    folders = {"go": "go/cortical_column", "mojo": "mojo/kernels"}
    return BareHost("cortical_column", source, interpreter, folders)


def _start(host: BareHost, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Start the program with these arguments; it finds the packages of its repository only."""
    return subprocess.run(
        [str(host.interpreter), "-B", str(host.source.parent / "benchmarks" / PROGRAM.name)]
        + list(arguments),
        env={**os.environ, "PYTHONPATH": str(host.source)},
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )


def test_the_record_says_which_backends_were_absent_and_why(host: BareHost, tmp_path: Path) -> None:
    """SciPy has both workloads; every native backend is absent for its own reason."""
    output = tmp_path / "new" / "record.json"
    run = _start(host, "--largest-scale", "0.02", "--output", str(output))
    assert run.returncode == 0, run.stderr
    record: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
    status = {name: state["status"] for name, state in record["backends"].items()}
    assert status == {name: "absent" for name in program.BACKENDS} | {"python": "measured"}
    reasons = {
        name: state["reason"].split(" is unavailable. ")[1]
        for name, state in record["backends"].items()
        if name != "python"
    }
    assert reasons["rust"] == "No module named 'sc_neurocore_engine'"
    assert reasons["julia"].startswith("The Julia backend needs juliacall")
    for lane in ("go", "mojo"):
        host.expect_the_command(lane, reasons[lane])
    assert [(entry["backend"], entry["delay_distribution"]) for entry in record["runs"]] == [
        ("python", False),
        ("python", True),
    ]
    for entry in record["runs"]:
        assert (entry["scale"], entry["n_total"]) == (0.02, 1544)
        assert min(entry["build_seconds"], entry["simulate_seconds"]) > 0
        # 100 ms are 1000 steps.
        assert entry["per_step_ms"] == pytest.approx(entry["simulate_seconds"])
        for name in POPULATIONS:
            expected = entry["rates_hz"][name] / entry["potjans_table4_hz"][name]
            assert entry["rate_ratio_to_table4"][name] == pytest.approx(expected)
    assert set(record["source_sha256"]) >= {f"benchmarks/{PROGRAM.name}"}
    for name, digest in record["source_sha256"].items():
        assert hashlib.sha256((PROGRAM.parents[1] / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("changed", [False, True], ids=["as it is", "with another product"])
def test_a_backend_that_is_built_is_measured_and_compared(
    host: BareHost, tmp_path: Path, changed: bool
) -> None:
    """The Go library is measured with stacked matrices; one that computes otherwise ends the run."""
    if shutil.which("go") is None:
        pytest.skip("the go command is not installed")
    output = tmp_path / "record.json"
    library = host.folder("go") / "libcortical_column.so"
    written = "sum += dataBlock[k] * xBlock[col]"
    refusal = host.run(_REFUSAL)["refusal"]
    try:
        with other_source(host, "go", written, written + (" * 0.5" if changed else "")):
            host.build("go", refusal)
        run = _start(host, "--largest-scale", "0.02", "--output", str(output))
    finally:
        library.unlink(missing_ok=True)
    if changed:
        assert run.returncode == program.DIFFERENCE
        assert run.stderr == "go at the scale 0.02 has other firing rates than SciPy\n"
        assert not output.exists()
        return
    assert run.returncode == 0, run.stderr
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["backends"]["go"] == {"status": "measured", "notes": program.BACKENDS["go"]}
    assert [
        entry["delay_distribution"] for entry in record["runs"] if entry["backend"] == "go"
    ] == [True]


def test_a_scale_below_every_workload_is_refused(host: BareHost, tmp_path: Path) -> None:
    """The program names the smallest workload and writes no empty record."""
    run = _start(host, "--largest-scale", "0.01", "--output", str(tmp_path / "record.json"))
    assert run.returncode == 2
    assert run.stderr.endswith("error: the smallest workload has the scale 0.02\n")
    assert list(tmp_path.iterdir()) == []


def test_another_network_activity_is_named() -> None:
    """Each native run is compared with the SciPy run of its own workload."""
    alone, distributed = (program.measure("python", workload) for workload in SMALL)
    assert alone["rates_hz"] != distributed["rates_hz"]
    same = {**distributed, "backend": "go"}
    assert program.differences([alone, distributed, same]) == []
    other = {**distributed, "backend": "mojo", "rates_hz": alone["rates_hz"]}
    assert program.differences([alone, distributed, same, other]) == [
        "mojo at the scale 0.02 has other firing rates than SciPy"
    ]
