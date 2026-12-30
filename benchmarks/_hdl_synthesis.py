# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synthesis and bounded proofs for RTL benchmarks

"""Measure generic Yosys mappings and formal checks for the benchmark reports."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Literal

from benchmarks._benchmark_context import _read_text, load_average
from sc_neurocore.hdl.yosys import run_yosys
from tools.host_limits import time_limit
from tools.yosys_synth_report import final_cell_count

ROOT = Path(__file__).resolve().parents[1]


def synthesis_context(load_before: list[float] | None) -> dict[str, object]:
    """Record the host conditions of a reference run alongside its Yosys report.

    Parameters
    ----------
    load_before : list[float] | None
        Load averages at the start of the run, where available.

    Returns
    -------
    dict[str, object]
        Observed Linux affinity, control group, current clock and load. The
        benchmark does not reserve CPUs. Affinity alone cannot prove isolation.
    """
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    membership = _read_text(Path("/proc/self/cgroup")) or ""
    group = next(
        (row.removeprefix("0::/") for row in membership.splitlines() if row.startswith("0::/")),
        None,
    )
    cpuset = effective = None
    if group is not None and ".." not in Path(group).parts:
        directory = Path("/sys/fs/cgroup") / group
        cpuset = _read_text(directory / "cpuset.cpus")
        effective = _read_text(directory / "cpuset.cpus.effective")
    root = Path("/sys/devices/system/cpu")
    governors = {
        str(cpu): policy
        for cpu in affinity[:8]
        if (policy := _read_text(root / f"cpu{cpu}/cpufreq/scaling_governor"))
    }
    clock = _read_text(root / "cpu0/cpufreq/scaling_cur_freq")
    after = load_average()
    return {
        "python_version": platform.python_version(),
        "cpu_affinity": affinity,
        "affinity_cpus": affinity,
        "affinity_cpu_count": len(affinity),
        "cgroup_cpuset": cpuset or "",
        "cgroup_effective_cpuset": effective,
        "kernel_isolated_cpus": _read_text(root / "isolated") or "",
        "kernel_nohz_full_cpus": _read_text(root / "nohz_full") or "",
        "load_average_before": load_before,
        "load_average_after": after,
        "load_average": after,
        "cpu_governors_sample": governors,
        "cpu0_governor": _read_text(root / "cpu0/cpufreq/scaling_governor") or "unknown",
        "cpu0_frequency_khz": int(clock) if clock and clock.isdecimal() else None,
        "runtime_cpuset_shield_claimed": False,
        "kernel_isolated_core_claimed": False,
    }


def source_hashes(*sources: Path) -> dict[str, str]:
    """Bind a benchmark to its inputs and the tools that interpret the measured results.

    Parameters
    ----------
    *sources : Path
        Paths of the driver, reference implementation and RTL or proof inputs.

    Returns
    -------
    dict
        SHA-256 digests indexed by path relative to the repository root.
    """
    common = (
        Path(__file__),
        ROOT / "benchmarks/_benchmark_context.py",
        ROOT / "src/sc_neurocore/hdl/yosys.py",
        ROOT / "tools/host_limits.py",
        ROOT / "tools/yosys_synth_report.py",
    )
    return {
        path.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (*sources, *common)
    }


def measure_yosys(
    script: str, *, count_key: Literal["cell_count", "cells"] = "cells"
) -> dict[str, object]:
    """Time synthesis separately from the version query and report the full design.

    Parameters
    ----------
    script : str
        Commands for the shipped RTL, ending with a statistics table.
    count_key : Literal["cell_count", "cells"], default="cells"
        The cell count field of the benchmark's existing JSON format.

    Returns
    -------
    dict
        Version, time and status. A missing tool or failed run retains the
        benchmark's original sentinel for an unavailable count.
    """
    yosys = shutil.which("yosys")
    missing = None if count_key == "cell_count" else -1
    if yosys is None:
        return {
            "available": False,
            "exit_code": -1 if count_key == "cell_count" else 127,
            "elapsed_ns": 0,
            count_key: missing,
        }
    version = run_yosys([yosys, "-V"], check=True, timeout=time_limit(60)).stdout.strip()
    start = time.perf_counter_ns()
    result = run_yosys([yosys, "-p", script], cwd=ROOT, timeout=time_limit(300))
    elapsed = time.perf_counter_ns() - start
    cells = final_cell_count(result.stdout) if result.returncode == 0 else None
    return {
        "available": True,
        "version": version,
        "exit_code": result.returncode,
        "elapsed_ns": elapsed,
        count_key: cells if cells is not None else missing,
    }


def measure_proof(job: Path, *, multiple_tasks: bool = False) -> dict[str, object]:
    """Run SymbiYosys in a private directory and require an explicit passing result.

    Parameters
    ----------
    job : Path
        Job with source paths relative to the repository root.
    multiple_tasks : bool, default=False
        Give the individual tasks separate output directories under one prefix.

    Returns
    -------
    dict
        Availability, exit status, elapsed time in nanoseconds and proof verdict.
    """
    sby = shutil.which("sby")
    if sby is None or shutil.which("cvc5") is None:
        return {"available": False, "exit_code": 127, "elapsed_ns": 0, "passed": False}
    with tempfile.TemporaryDirectory(prefix="scn-sby-") as directory:
        option = "--prefix" if multiple_tasks else "-d"
        command = [sby, "-f", option, str(Path(directory) / "proof"), str(job)]
        start = time.perf_counter_ns()
        result = run_yosys(command, cwd=ROOT, timeout=time_limit(900))
        elapsed = time.perf_counter_ns() - start
    return {
        "available": True,
        "exit_code": result.returncode,
        "elapsed_ns": elapsed,
        "passed": result.returncode == 0 and "DONE (PASS" in result.stdout + result.stderr,
    }
