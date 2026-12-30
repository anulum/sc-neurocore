# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the reports of the benchmark programs have in common
"""Compare the parts that every report of a benchmark program has with what the test reads from the host itself."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tests.benchmark_program import LIBRARY_LANES, BenchmarkHost, ProgramRun
from tests.studio_linked_installation import REPOSITORY
from tools.host_limits import time_limit

#: The command that prints the version of each tool, by its name in the report.
_VERSION_COMMANDS = {
    "rust": ("rustc", "--version"),
    "julia": ("julia", "--version"),
    "go": ("go", "version"),
    "mojo": ("mojo", "--version"),
}
#: The module of the engine that holds its machine code.
_ENGINE = "sc_neurocore_engine.sc_neurocore_engine"


def committed_record(name: str) -> dict[str, Any]:
    """Read a stored measurement of the repository.

    Parameters
    ----------
    name : str
        File name below ``benchmarks/results``.

    Returns
    -------
    dict[str, Any]
        The decoded record.
    """
    text = (REPOSITORY / "benchmarks/results" / name).read_text(encoding="utf-8")
    record: dict[str, Any] = json.loads(text)
    return record


def expect_gated_sources(name: str, declared: Iterable[str]) -> None:
    """Check that every gate of a stored record compares exactly the sources that its program declares.

    Parameters
    ----------
    name : str
        File name below ``benchmarks/results``. A record without a gate has nothing to compare.
    declared : Iterable[str]
        The paths that the program declares.
    """
    manifest = REPOSITORY / "benchmarks/benchmark_regression_gates.json"
    gates = json.loads(manifest.read_text(encoding="utf-8"))["gates"]
    compared = [gate for gate in gates if gate["artefact"] == f"benchmarks/results/{name}"]
    expected = {source: f"source_hashes.{source}" for source in declared}
    assert [gate["source_hashes"] for gate in compared] == [expected] * len(compared)


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str
        The digest in hexadecimal digits.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _host_text(path: str) -> str:
    """Return the text of a host file, or the word that the reports use where the host has no such file."""
    file = Path(path)
    return file.read_text(encoding="utf-8").strip() if file.is_file() else "unavailable"


def tool_answer(command: Sequence[str], folder: Path) -> str:
    """Return what a tool says about its version, as the programs record it.

    An installed tool need not work: a processor may lack an instruction that it uses. Then it ends without a word, and
    its exit code is all that a report can name.

    Parameters
    ----------
    command : Sequence[str]
        The tool and its option.
    folder : Path
        The working directory, whose files may choose the version of a tool.

    Returns
    -------
    str
        The first line of the answer, or ``"exit"`` with the exit code of a silent tool.
    """
    answer = subprocess.run(
        command, cwd=folder, capture_output=True, text=True, timeout=time_limit(120), check=False
    )
    lines = (answer.stdout.strip() or answer.stderr.strip()).splitlines()
    return lines[0] if lines else f"exit {answer.returncode}"


def tool_version(host: BenchmarkHost, tool: str) -> str:
    """Return what an installed tool says about its version on a host.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    tool : str
        ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``.

    Returns
    -------
    str
        The first line of the answer, or ``"unavailable"`` where the tool is not installed.
    """
    command = _VERSION_COMMANDS[tool]
    if shutil.which(command[0]) is None:
        return "unavailable"
    return tool_answer(command, host.repository)


def expect_this_host(host: BenchmarkHost, run: ProgramRun) -> None:
    """Check that a report describes the host on which its program ran.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program. Its tools are the ones on the ``PATH`` of the test.
    run : ProgramRun
        A run that wrote a report.
    """
    meta = run.written()["meta"]
    bound = len(run.processors) == 1
    names = re.findall(r"^model name\s*:\s*(.*?)\s*$", _host_text("/proc/cpuinfo"), re.MULTILINE)
    assert meta["cpu"] == (names[0] if names else platform.processor() or "unknown")
    assert meta["platform"] == platform.platform()
    assert meta["affinity"] == run.processors
    assert meta["single_cpu_pinned"] is bound
    assert meta["governor"] == (
        _host_text(f"/sys/devices/system/cpu/cpu{run.processors[0]}/cpufreq/scaling_governor")
        if bound
        else "mixed-or-unpinned"
    )
    assert meta["kernel_isolated_cpus"] == _host_text("/sys/devices/system/cpu/isolated")
    for moment in ("load_average_start", "load_average_end"):
        assert len(meta[moment]) == 3
        assert min(meta[moment]) >= 0.0
    versions = {tool: tool_version(host, tool) for tool in _VERSION_COMMANDS}
    assert meta["runtime_versions"] == {
        "python": platform.python_version(),
        "numpy": np.__version__,
        **versions,
    }


def without_tools(
    root: Path, place: str, tool: str, *, rust: bool = False
) -> tuple[dict[str, str], dict[str, str]]:
    """Prepare the variables of a user who lacks the tools of the lanes and has one that is switched off.

    The Go command of this user is a file that was cut off. One tool lies only in the folder of its installer, where the
    administrator has replaced it by a link to the command ``false``.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    place : str
        The folder of the installer below the home folder.
    tool : str
        The name of the tool that lies there.
    rust : bool, default=False
        Whether the user has the Rust tools and the linker that they need.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        The variables, and what a report has to say about the version of each tool.
    """
    commands, home = root / "commands", root / "home"
    commands.mkdir()
    (commands / "go").write_bytes(b"\x7fELF")
    (commands / "go").chmod(0o755)
    (home / place).mkdir(parents=True)
    disabled = shutil.which("false")
    assert disabled is not None
    (home / place / tool).symlink_to(disabled)
    versions = dict.fromkeys(_VERSION_COMMANDS, "unavailable")
    versions[tool] = tool_answer([disabled, "--version"], root)
    environment = {"PATH": str(commands), "HOME": str(home)}
    if rust:
        versions["rust"] = tool_answer(_VERSION_COMMANDS["rust"], root)
        for command in ("cargo", "rustc", "cc", "as", "ld"):
            installed = shutil.which(command)
            assert installed is not None, command
            (commands / command).symlink_to(installed)
        # The installer of Rust keeps its toolchains below the home folder unless these variables name another place.
        for variable, folder in (("RUSTUP_HOME", ".rustup"), ("CARGO_HOME", ".cargo")):
            environment[variable] = os.environ.get(variable) or str(Path.home() / folder)
    return environment, versions


def expect_digests(recorded: Mapping[str, Any], folder: Path, declared: Iterable[str]) -> None:
    """Check that a report names the SHA-256 of every declared file, under its path and in its group.

    A group holds the files that differ only in their suffix, under their common name.

    Parameters
    ----------
    recorded : Mapping[str, Any]
        The ``source_hashes`` of a report.
    folder : Path
        The repository of the program.
    declared : Iterable[str]
        The paths below it.
    """
    expected = {path: file_digest(folder / path) for path in declared}
    assert expected
    assert {path: recorded.get(path) for path in expected} == expected
    names = {path: path.rpartition(".") for path in expected}
    grouped = {path: recorded[stem].get(suffix) for path, (stem, _, suffix) in names.items()}
    assert grouped == expected


def expect_source_digests(host: BenchmarkHost, run: ProgramRun, declared: Iterable[str]) -> None:
    """Check that a report names the SHA-256 of every file that its program declares.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run that wrote a report.
    declared : Iterable[str]
        The paths below the repository.
    """
    sources = list(declared)
    assert f"benchmarks/{host.program.name}" in sources
    expect_digests(run.written()["source_hashes"], host.repository, sources)


def expect_binary_digests(host: BenchmarkHost, run: ProgramRun) -> None:
    """Check that a report names the engine and the libraries of the lanes that it measured, and no other file.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run that wrote a report.
    """
    report = run.written()
    used = {lane for lane, row in report["backends"].items() if row["used"]}
    files = {f"{lane}_shared_library": host.library(lane) for lane in LIBRARY_LANES if lane in used}
    if "rust" in used:
        engine = importlib.util.find_spec(_ENGINE)
        assert engine is not None and engine.origin is not None
        files["rust_extension"] = Path(engine.origin)
    recorded = report["binary_hashes"]
    assert set(recorded) == set(files)
    for name, file in files.items():
        assert (host.repository / recorded[name]["path"]).samefile(file)
        assert recorded[name]["sha256"] == file_digest(file)
        assert recorded[name]["size_bytes"] == file.stat().st_size


def expect_measured_lanes(run: ProgramRun) -> list[str]:
    """Check the timings of the measured lanes and their order from fast to slow.

    Parameters
    ----------
    run : ProgramRun
        A run that wrote a report.

    Returns
    -------
    list[str]
        The measured lanes in the order of the report.
    """
    report = run.written()
    lanes: Mapping[str, dict[str, Any]] = report["backends"]
    assert set(lanes) == {"python", "rust", "julia", "go", "mojo"}
    measured = {name: row for name, row in lanes.items() if row["used"]}
    order: list[str] = report["measured_order"]
    assert sorted(order) == sorted(measured)
    medians = [measured[name]["median_call_ms"] for name in order]
    assert medians == sorted(medians)
    reference = measured["python"]["median_call_ms"]
    for row in measured.values():
        assert row["available"] is True
        assert 0.0 < row["minimum_call_ms"] <= row["median_call_ms"]
        assert row["speedup_vs_python"] == reference / row["median_call_ms"]
    return order


def expect_only_local_claims(report: Mapping[str, Any]) -> None:
    """Check that a report says it is a diagnostic measurement of one host and claims no speed for another.

    Parameters
    ----------
    report : Mapping[str, Any]
        A report or a stored record.
    """
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["evidence_class"] == "local_regression_single_cpu_affinity_non_exclusive"
    assert report["production_speed_claim"] is False
    assert report["hardware_measurement_claimed"] is False
    assert report["meta"]["exclusive_cpu_isolation_claimed"] is False


__all__ = [
    "committed_record",
    "expect_binary_digests",
    "expect_digests",
    "expect_gated_sources",
    "expect_measured_lanes",
    "expect_only_local_claims",
    "expect_source_digests",
    "expect_this_host",
    "file_digest",
    "tool_answer",
    "tool_version",
    "without_tools",
]
