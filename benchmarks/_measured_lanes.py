# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Binaries, tools and safety module behind a batch benchmark
"""Describe what the batch benchmark of one neuron model ran on.

A program may be allowed to measure without some of its lanes. Everything here
that belongs to a lane is therefore read only when that lane was measured: a
host without the engine, Julia, Go or Mojo still gets a complete record of the
lanes that it has.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
import hashlib
import importlib
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

import numpy as np

_UNAVAILABLE = "unavailable"


def _display_path(path: Path, repository: Path) -> str:
    """Return a path below the repository without the folder of the host."""
    try:
        return str(path.resolve().relative_to(repository.resolve()))
    except ValueError:
        return str(path.resolve())


def _binary_record(path: Path, shown: str) -> dict[str, object]:
    """Return the digest and size of a loaded native object under its shown path."""
    content = path.resolve().read_bytes()
    return {
        "path": shown,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }


def _library(repository: Path, kernel: str, lane: str) -> Path:
    """Return where the shared library of the Go or the Mojo lane belongs.

    A batch model has a folder of its own for each lane. The libraries of the other models stand in shared folders.
    """
    accel = repository / "src/sc_neurocore/accel"
    folder = accel / lane / kernel
    if not folder.is_dir():
        folder = accel / {"go": f"go/neurons/{kernel}", "mojo": "mojo/kernels"}[lane]
    return folder / f"lib{kernel}.so"


def measured_lanes(backends: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Return the lanes that were measured, in the order of the measurement.

    Parameters
    ----------
    backends : Mapping[str, Mapping[str, object]]
        The row of each lane.

    Returns
    -------
    list[str]
        The names of the rows that hold a measurement.
    """
    return [name for name, row in backends.items() if row["used"]]


def binary_hashes(
    repository: Path, kernel: str, measured: Collection[str]
) -> dict[str, dict[str, object]]:
    """Bind the machine code of the measured lanes.

    Parameters
    ----------
    repository : Path
        The top folder of the repository.
    kernel : str
        Name of the neuron model, which names its libraries.
    measured : Collection[str]
        The measured lanes.

    Returns
    -------
    dict[str, dict[str, object]]
        Path, SHA-256 and size of the engine and of each library that was used. The
        engine stands under the folder of its installation, which differs by host.
    """
    records: dict[str, dict[str, object]] = {}
    if "rust" in measured:
        extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")
        path = Path(str(extension.__file__))
        records["rust_extension"] = _binary_record(
            path, f"$WHEEL_SITE/sc_neurocore_engine/{path.name}"
        )
    for lane in ("go", "mojo"):
        if lane in measured:
            library = _library(repository, kernel, lane)
            records[f"{lane}_shared_library"] = _binary_record(
                library, _display_path(library, repository)
            )
    return records


def _tool_version(command: list[str]) -> str:
    """Return the first line that a tool prints about its version."""
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=300
        )
    except OSError:
        return _UNAVAILABLE
    output = (completed.stdout or completed.stderr).strip().splitlines()
    return output[0] if output else f"exit {completed.returncode}"


def _go_binary(repository: Path, kernel: str) -> dict[str, object] | str:
    """Return what the Go command reads out of the measured library, where it is installed."""
    library = _library(repository, kernel, "go")
    try:
        completed = subprocess.run(
            ["go", "version", "-m", str(library)],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except OSError:
        return _UNAVAILABLE
    first, *lines = completed.stdout.splitlines()
    version = first.rpartition(": ")[2].strip()
    fields: dict[str, str] = {}
    settings: dict[str, str] = {}
    for line in lines:
        key, *values = line.strip().split("\t")
        if key == "build" and values and "=" in values[0]:
            setting, _, value = values[0].partition("=")
            settings[setting] = value
        elif key in {"path", "mod"} and values:
            fields[key] = values[0]
    return {
        "binary": _display_path(library, repository),
        "go_version": version if re.fullmatch(r"go\d+\.\d+(?:\.\d+)?", version) else _UNAVAILABLE,
        "package": fields.get("path", _UNAVAILABLE),
        "module": fields.get("mod", _UNAVAILABLE),
        "cgo_enabled": settings.get("CGO_ENABLED", _UNAVAILABLE),
        "build_settings": settings,
    }


def _julia_runtime() -> str:
    """Return the version of the Julia that this process has loaded."""
    juliacall = importlib.import_module("juliacall")
    return str(juliacall.Main.seval("string(VERSION)"))


def _pinned_mojo(repository: Path) -> str:
    """Return the version of the Mojo that the repository pins, where its environment is installed.

    Asking for it elsewhere would download the environment.
    """
    folder = repository / "src/sc_neurocore/accel/mojo"
    if not (folder / ".pixi").is_dir():
        return _UNAVAILABLE
    manifest = str(folder / "pixi.toml")
    return _tool_version(["pixi", "run", "--manifest-path", manifest, "mojo", "--version"])


def runtime_environment(
    repository: Path, kernel: str, measured: Collection[str]
) -> dict[str, object]:
    """Describe the host, the loaded runtimes and the tools on the search path.

    Parameters
    ----------
    repository : Path
        The top folder of the repository.
    kernel : str
        Name of the neuron model, which names its libraries.
    measured : Collection[str]
        The measured lanes.

    Returns
    -------
    dict[str, object]
        The runtime of a lane that was not measured is ``"unavailable"``, and so is a
        tool that is not installed.
    """
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else [],
        "rustc": _tool_version(["rustc", "--version"]),
        "julia_runtime": _julia_runtime() if "julia" in measured else _UNAVAILABLE,
        "julia_cli": _tool_version(["julia", "--version"]),
        "go_binary": _go_binary(repository, kernel) if "go" in measured else _UNAVAILABLE,
        "go_cli": _tool_version(["go", "version"]),
        "mojo_pixi": _pinned_mojo(repository),
        "mojo_cli": _tool_version(["mojo", "--version"]),
    }


def verify_rust_safety(repository: Path, kernel: str) -> dict[str, object]:
    """Compile the standalone Rust safety module of a model and run its tests.

    Parameters
    ----------
    repository : Path
        The top folder of the repository.
    kernel : str
        Name of the neuron model, which names the module.

    Returns
    -------
    dict[str, object]
        The command, whether it passed, its exit code and the end of its output. Where
        the compiler cannot be started, the module has not passed and the code is -1.
    """
    source = repository / "src/sc_neurocore/accel/rust/safety" / f"{kernel}.rs"
    command = ["rustc", "--edition", "2021", "--test"]
    record: dict[str, object] = {
        "command": [*command, _display_path(source, repository), "-o", f"<temporary>/{kernel}"]
    }
    with tempfile.TemporaryDirectory(prefix="rust-safety-") as folder:
        binary = Path(folder) / kernel
        for step in ([*command, str(source), "-o", str(binary)], [str(binary)]):
            try:
                completed = subprocess.run(
                    step, check=False, capture_output=True, text=True, timeout=600
                )
            except OSError as error:
                return {**record, "passed": False, "returncode": -1, "output_tail": [str(error)]}
            if completed.returncode:
                break
    return {
        **record,
        "passed": completed.returncode == 0,
        "returncode": completed.returncode,
        "output_tail": (completed.stdout + completed.stderr).splitlines()[-20:],
    }
