# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Source and binary-bound five-runtime neuron benchmarks

"""Shared source/binary-bound benchmark runner for the Model 50 identity pair."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from functools import partial
import importlib
import json
import os
from pathlib import Path
import platform
import statistics
import shutil
import subprocess
from typing import Any, TypeAlias, cast

import numpy as np
import numpy.typing as npt

from benchmarks._benchmark_context import load_average, measurement_context
from benchmarks._repeated_measurements import (
    RepetitionSummary,
    compare_trajectories,
    measure_repetitions,
    summarize_repetitions,
)

REPOSITORY = Path(__file__).resolve().parents[1]
BACKENDS = ("python", "rust", "julia", "go", "mojo")
FloatArray: TypeAlias = npt.NDArray[np.float64]


@dataclass(frozen=True)
class BenchmarkSpec:
    """Complete evidence-writing contract for one explicit model identity."""

    benchmark: str
    model: str
    output: Path
    current: float
    steps: int
    repeats: int
    simulate: Callable[..., Mapping[str, object]]
    backend_available: Callable[[str], bool]
    parity_atol: Mapping[str, float]
    state_keys: tuple[str, ...]
    final_keys: tuple[str, ...]
    source_paths: tuple[str, ...]
    go_library: str
    mojo_library: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes(paths: Sequence[str]) -> dict[str, object]:
    hashes: dict[str, object] = {}
    for relative in paths:
        digest = _sha256(REPOSITORY / relative)
        hashes[relative] = digest
        stem, suffix = relative.rsplit(".", 1)
        aliases = hashes.setdefault(stem, {})
        if not isinstance(aliases, dict):
            raise RuntimeError(f"source-hash alias collision at {stem}")
        aliases[suffix] = digest
    return hashes


def _binary_hashes(spec: BenchmarkSpec) -> dict[str, dict[str, Any]]:
    extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")
    paths = {
        "rust_extension": Path(str(extension.__file__)),
        "go_shared_library": REPOSITORY / spec.go_library,
        "mojo_shared_library": REPOSITORY / spec.mojo_library,
    }
    return {
        name: {
            "path": (
                str(path.resolve().relative_to(REPOSITORY.resolve()))
                if path.resolve().is_relative_to(REPOSITORY.resolve())
                else f"$WHEEL_SITE/sc_neurocore_engine/{path.name}"
            ),
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in paths.items()
    }


def _trace_hash(result: Mapping[str, object], state_keys: Sequence[str]) -> str:
    states = np.ascontiguousarray(
        np.column_stack([np.asarray(result[key], dtype="<f8") for key in state_keys]),
        dtype="<f8",
    )
    events = np.ascontiguousarray(result["events"], dtype=np.uint8)
    digest = hashlib.sha256(states.tobytes())
    digest.update(events.tobytes())
    return digest.hexdigest()


def _row(
    spec: BenchmarkSpec,
    backend: str,
    samples: list[int],
    result: Mapping[str, object],
    reference: Mapping[str, object],
    steps: int,
) -> RepetitionSummary:
    maximum, event_match, trace_match = compare_trajectories(
        result, reference, spec.state_keys, spec.parity_atol[backend]
    )
    median_ns = float(statistics.median(samples))
    event_count = int(np.asarray(result["events"]).sum())
    return {
        "available": True,
        "samples_ns": samples,
        "median_ns_per_step": median_ns / steps,
        "min_ns_per_step": min(samples) / steps,
        "max_ns_per_step": max(samples) / steps,
        "trace_sha256": _trace_hash(result, spec.state_keys) if trace_match else None,
        "parity_atol": spec.parity_atol[backend],
        "parity_max_abs_diff": maximum,
        "trace_matches_python": trace_match,
        "events": event_count,
        "spikes": event_count,
        "event_vector_matches_python": event_match,
        "final_state": [float(cast(float, result[key])) for key in spec.final_keys],
    }


def _toolchain_command(tool: str, *arguments: str) -> list[str]:
    """Return the argv that asks *tool* for its version.

    A shim under ``.venv/bin`` is preferred when it exists, because a project
    that pins a toolchain pins it there and the recorded version must be the
    one that actually built the lane. Otherwise the tool is resolved on
    ``PATH``, which is how every other benchmark in this repository finds it.

    Resolving only through the shim is what made this record lose its
    provenance: three of the four shims are absent from the environment that
    produced the committed evidence, so every rerun silently recorded
    ``unavailable`` for compilers that were installed and in use.

    Parameters
    ----------
    tool : str
        Executable name, for example ``"rustc"``.
    *arguments : str
        Arguments that make the tool print its version.

    Returns
    -------
    list of str
        The argv to run, using the shim when present and the bare name
        otherwise; a bare name that resolves nowhere is reported as
        ``unavailable`` by :func:`_version`.
    """
    shim = REPOSITORY / ".venv" / "bin" / tool
    return [str(shim) if shim.exists() else tool, *arguments]


#: The Go accelerator module. ``GOTOOLCHAIN`` resolves a toolchain per module,
#: so ``go version`` asked at the repository root reports the *installed* Go
#: while a build inside this directory uses the one ``go.mod`` requires. Asking
#: at the root recorded a compiler that did not build the lane.
GO_MODULE = REPOSITORY / "src" / "sc_neurocore" / "accel" / "go"


#: The Mojo toolchain is pinned by ``accel/mojo/pixi.toml`` and hosted CI
#: exposes it through ``pixi run`` for exactly that reason. Asking ``mojo`` on
#: ``PATH`` finds whatever is installed there — a prerelease on this host —
#: which is not the compiler the pinned build uses.
MOJO_MANIFEST = REPOSITORY / "src" / "sc_neurocore" / "accel" / "mojo" / "pixi.toml"


def _mojo_command() -> list[str]:
    """Return the argv that asks the *pinned* Mojo for its version.

    The pin is preferred because it is what the build and hosted CI use. It is
    asked only where its environment is installed: elsewhere ``pixi`` would
    begin to download it, and without a network its warning would stand in the
    record as a version. A ``.venv`` shim and then ``PATH`` answer there.
    """
    if (MOJO_MANIFEST.parent / ".pixi").is_dir() and shutil.which("pixi"):
        return ["pixi", "run", "--manifest-path", str(MOJO_MANIFEST), "mojo", "--version"]
    return _toolchain_command("mojo", "--version")


def _version(command: list[str], *, cwd: Path | None = None) -> str:
    """Return the first line a tool prints for its version, or ``unavailable``.

    Parameters
    ----------
    command : list of str
        The argv to run.
    cwd : Path or None
        Directory to ask from. It matters for Go, whose toolchain is resolved
        per module: the answer at the repository root is not the compiler that
        built the lane.
    """
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=300, check=False, cwd=cwd
        )
    except OSError:
        return "unavailable"
    lines = (completed.stdout or completed.stderr).strip().splitlines()
    return lines[0] if lines else f"exit {completed.returncode}"


def _julia_runtime_version() -> str:
    """Return the Julia version loaded by the measured neuron backend."""
    runtime = importlib.import_module("sc_neurocore.accel.julia.neurons._runtime")
    return f"julia version {runtime.JULIA_MAIN.seval('string(VERSION)')}"


def _go_library_version(library: Path) -> str:
    """Read the compiler version embedded in the measured Go shared library."""
    line = _version(_toolchain_command("go", "version", "-m", str(library)), cwd=GO_MODULE)
    return line.rsplit(": ", 1)[-1]


def toolchain_versions(go_library: Path) -> dict[str, str]:
    """Record observed tools and the loaded Julia and Go runtime identities.

    Parameters
    ----------
    go_library : pathlib.Path
        Shared library actually used by the measured Go dispatcher.

    Returns
    -------
    dict
        Compiler CLI versions, the Go compiler embedded in the library and
        the Julia version loaded in this process. CLI observations do not
        establish the build provenance of the separately hashed Rust image.
    """
    return {
        "rustc": _version(_toolchain_command("rustc", "--version")),
        "go": _go_library_version(go_library),
        "go_cli": _version(_toolchain_command("go", "version"), cwd=GO_MODULE),
        "julia": _julia_runtime_version(),
        "julia_cli": _version(_toolchain_command("julia", "--version")),
        "mojo": _version(_mojo_command()),
    }


def run(spec: BenchmarkSpec, argv: list[str] | None = None) -> int:
    """Measure all five runtimes and require parity for every repetition.

    Parameters
    ----------
    spec : BenchmarkSpec
        Model dispatcher, state contract, native identities and full protocol.
    argv : list of str or None
        Command-line arguments, or the process arguments when omitted.

    Returns
    -------
    int
        Zero after writing complete evidence, two for an unavailable runtime,
        or three for a mismatched trajectory. Invalid arguments are refused by
        the argument parser before measurements begin.
    """
    parser = argparse.ArgumentParser(description=spec.benchmark)
    parser.add_argument("--steps", type=int, default=spec.steps)
    parser.add_argument("--repeats", type=int, default=spec.repeats)
    parser.add_argument("--output", type=Path, default=spec.output)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.repeats <= 0:
        parser.error("steps and repeats must be positive")
    unavailable = [backend for backend in BACKENDS if not spec.backend_available(backend)]
    if unavailable:
        print(f"unavailable {spec.model} backends: {', '.join(unavailable)}")
        return 2
    currents = np.full(args.steps, spec.current, dtype=np.float64)
    load_before = load_average()
    measurements = {
        backend: measure_repetitions(spec.simulate, currents, backend=backend, repeats=args.repeats)
        for backend in BACKENDS
    }
    reference = measurements["python"][1][0]
    rows = {
        backend: summarize_repetitions(
            samples, results, partial(_row, spec, backend, reference=reference, steps=args.steps)
        )
        for backend, (samples, results) in measurements.items()
    }
    if not all(row["trace_matches_python"] for row in rows.values()):
        print(f"{spec.model} parity failed; evidence was not written")
        return 3
    payload = {
        "schema_version": "sc-neurocore.polyglot-benchmark.v1",
        "benchmark": spec.benchmark,
        "model": spec.model,
        "evidence_class": "local_regression_non_isolated",
        "production_speed_claim": False,
        "hardware_measurement_claimed": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else [],
        "steps": args.steps,
        "repeats": args.repeats,
        "current": spec.current,
        "backend_summary": rows,
        "measurement_context": measurement_context(load_before),
        "source_hashes": _source_hashes(
            (
                *spec.source_paths,
                "benchmarks/_repeated_measurements.py",
                "benchmarks/_benchmark_context.py",
            )
        ),
        "binary_hashes": _binary_hashes(spec),
        "tool_versions": toolchain_versions(REPOSITORY / spec.go_library),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0
