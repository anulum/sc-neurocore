# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary substrate multi-language benchmark evidence

"""Measure equivalent evolutionary kernels across Rust, Julia, Go, Mojo, and Python."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from _benchmark_context import load_average, measurement_context
from numpy.typing import NDArray

from sc_neurocore.accel.mojo.isa_baseline import pin_isa

_SCHEMA_VERSION = "sc-neurocore.evo-substrate-multilang-benchmark.v2"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT = _REPO_ROOT / "benchmarks" / "results" / "bench_evo_substrate_multilang.json"
_ITERS = 100_000
_DIM = 19
_EPSILON = 1e-10
_KERNELS = (
    "genomic_distance_ns_per_call",
    "crossover_uniform_ns_per_call",
    "point_mutation_ns_per_call",
)
_BACKENDS = ("rust", "julia", "go", "mojo", "python")
Samples = dict[str, float]


class RustKernels(Protocol):
    """Typed boundary for the optional PyO3 evolutionary kernels."""

    def py_genomic_distance(
        self,
        left: NDArray[np.float64],
        right: NDArray[np.float64],
    ) -> float:
        """Return normalised genomic distance."""
        ...

    def py_crossover_uniform(
        self,
        left: NDArray[np.float64],
        right: NDArray[np.float64],
        mask: NDArray[np.uint8],
    ) -> NDArray[np.float64]:
        """Apply uniform crossover."""
        ...

    def py_point_mutation(
        self,
        gene: NDArray[np.float64],
        mask: NDArray[np.uint8],
        noise: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply masked multiplicative point mutation."""
        ...


def _parser() -> argparse.ArgumentParser:
    """Build the benchmark command parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument(
        "--go-binary",
        type=Path,
        help="Use a specific Go benchmark executable instead of building in a fresh directory.",
    )
    parser.add_argument(
        "--mojo-binary",
        type=Path,
        help="Source-built Mojo benchmark executable; avoids recompiling each sample.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Record unavailable backends instead of failing.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Reject invalid sample and warm-up counts."""
    if args.samples <= 0:
        raise ValueError("samples must be positive")
    if args.warmups < 0:
        raise ValueError("warmups must be non-negative")
    for name, path in (("go", args.go_binary), ("mojo", args.mojo_binary)):
        if path is not None and (not path.is_file() or not os.access(path, os.X_OK)):
            raise ValueError(f"{name} binary must be an executable file")


def _vectors() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.uint8],
    NDArray[np.float64],
]:
    """Return the fixed 19-dimensional benchmark vectors."""
    left = (np.arange(_DIM, dtype=np.float64) + 1) * 0.1
    right = (np.arange(_DIM, dtype=np.float64) + 1) * 0.2
    mask = (np.arange(_DIM, dtype=np.uint8) % 2).astype(np.uint8)
    noise = np.full(_DIM, 0.01, dtype=np.float64)
    return left, right, mask, noise


def _ns_per_call(function: Callable[[], object], iterations: int = _ITERS) -> float:
    """Return nanoseconds per call across a fixed inner loop."""
    started = time.perf_counter_ns()
    for _ in range(iterations):
        function()
    return (time.perf_counter_ns() - started) / iterations


def _python_distance(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
) -> float:
    """Return the NumPy reference genomic distance, its terms added from the first gene to the last."""
    terms = np.abs(left - right) / (np.abs(left) + np.abs(right) + _EPSILON)
    return float(np.add.accumulate(terms)[-1] / terms.size)


def _python_crossover(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    mask: NDArray[np.uint8],
) -> NDArray[np.float64]:
    """Return the NumPy reference uniform crossover."""
    return np.where(mask.astype(bool), left, right)


def _python_mutation(
    gene: NDArray[np.float64],
    mask: NDArray[np.uint8],
    noise: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the NumPy reference masked point mutation."""
    output = gene.copy()
    selected = mask.astype(bool)
    output[selected] += noise[selected] * (np.abs(output[selected]) + 1e-8)
    return output


def _rust() -> Samples | None:
    """Time the extension from the measured checkout, including the PyO3 calls."""
    try:
        module = importlib.import_module("sc_neurocore.evo_substrate.evo_substrate_core")
    except ImportError:
        return None
    if not module.__file__ or Path(module.__file__).resolve().parent != (
        _REPO_ROOT / "src/sc_neurocore/evo_substrate"
    ):
        raise RuntimeError("Rust benchmark imported an extension outside this checkout")
    kernels = cast(RustKernels, module)
    left, right, mask, noise = _vectors()
    kernels.py_genomic_distance(left, right)
    kernels.py_crossover_uniform(left, right, mask)
    kernels.py_point_mutation(left, mask, noise)
    return {
        "genomic_distance_ns_per_call": _ns_per_call(
            lambda: kernels.py_genomic_distance(left, right)
        ),
        "crossover_uniform_ns_per_call": _ns_per_call(
            lambda: kernels.py_crossover_uniform(left, right, mask)
        ),
        "point_mutation_ns_per_call": _ns_per_call(
            lambda: kernels.py_point_mutation(left, mask, noise)
        ),
    }


def _parse_lines(output: str) -> Samples | None:
    """Parse language-runner key/value timing lines."""
    results: Samples = {}
    for line in output.splitlines():
        match = re.fullmatch(
            r"(\S+_ns_per_call)\s+([\d.]+)(?:\s+ns)?",
            line.strip(),
        )
        if match:
            results[match.group(1)] = float(match.group(2))
    return results if set(results) == set(_KERNELS) else None


def _julia() -> Samples | None:
    julia = shutil.which("julia") or str(Path.home() / ".juliaup" / "bin" / "julia")
    if not Path(julia).is_file():
        return None
    directory = _REPO_ROOT / "src" / "sc_neurocore" / "accel" / "julia" / "evo_substrate"
    completed = subprocess.run(
        [
            julia,
            "--startup-file=no",
            f"--project={directory}",
            str(directory / "evo_substrate_bench.jl"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    return _parse_lines(completed.stdout) if completed.returncode == 0 else None


def _build_go(folder: Path) -> Path | None:
    """Build this checkout once without using or overwriting an old executable."""
    go = shutil.which("go")
    if go is None:
        return None
    binary = folder / "evo_substrate_bench"
    subprocess.run(
        [go, "build", "-o", str(binary), "."],
        cwd=_REPO_ROOT / "src/sc_neurocore/accel/go/evo_substrate",
        check=True,
        timeout=120,
    )
    return binary


def _go(binary: Path | None) -> Samples | None:
    """Collect one sample from the binary prepared before the warm-ups."""
    if binary is None:
        return None
    completed = subprocess.run(
        [str(binary.resolve())],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        return None
    try:
        parsed = json.loads(completed.stderr.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None
    if not isinstance(parsed, dict):
        return None
    results = {
        key: float(value)
        for key, value in parsed.items()
        if key in _KERNELS and isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    return results if set(results) == set(_KERNELS) else None


def _mojo(binary: Path | None) -> Samples | None:
    """Sample the pinned source-built executable or run the pinned compiler."""
    mojo = shutil.which("mojo")
    pixi = shutil.which("pixi")
    directory = _REPO_ROOT / "src" / "sc_neurocore" / "accel" / "mojo"
    if binary is not None:
        command = [str(binary.resolve())]
    elif mojo is not None:
        command = pin_isa([mojo, "run", "kernels/evo_substrate_bench.mojo"])
    elif pixi is not None and (directory / "pixi.toml").is_file():
        command = pin_isa(
            [pixi, "run", "--locked", "mojo", "run", "kernels/evo_substrate_bench.mojo"]
        )
    else:
        return None
    completed = subprocess.run(
        command,
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    return _parse_lines(completed.stdout) if completed.returncode == 0 else None


def _python() -> Samples:
    left, right, mask, noise = _vectors()
    return {
        "genomic_distance_ns_per_call": _ns_per_call(lambda: _python_distance(left, right)),
        "crossover_uniform_ns_per_call": _ns_per_call(lambda: _python_crossover(left, right, mask)),
        "point_mutation_ns_per_call": _ns_per_call(lambda: _python_mutation(left, mask, noise)),
    }


def _source_digest() -> tuple[str, int]:
    """Hash the measured sources, build inputs and benchmark driver."""
    roots = (
        _REPO_ROOT / "src" / "sc_neurocore" / "evo_substrate",
        _REPO_ROOT / "crates" / "evo_substrate_core",
        _REPO_ROOT / "src" / "sc_neurocore" / "accel" / "go" / "evo_substrate",
        _REPO_ROOT / "src" / "sc_neurocore" / "accel" / "julia" / "evo_substrate",
    )
    files = [
        Path(__file__).resolve(),
        _REPO_ROOT / "benchmarks/_benchmark_context.py",
        _REPO_ROOT / "crates/evo_substrate_core/Cargo.lock",
        _REPO_ROOT / "src/sc_neurocore/accel/go/go.mod",
        _REPO_ROOT / "src/sc_neurocore/accel/mojo/isa_baseline.py",
        _REPO_ROOT / "src/sc_neurocore/accel/mojo/pixi.lock",
        _REPO_ROOT / "src/sc_neurocore/accel/mojo/pixi.toml",
    ]
    for root in roots:
        files.extend(
            path
            for path in root.rglob("*")
            if path.is_file()
            and "target" not in path.parts
            and path.suffix in {".py", ".rs", ".go", ".jl", ".toml"}
        )
    mojo = _REPO_ROOT / "src" / "sc_neurocore" / "accel" / "mojo" / "kernels"
    files.extend(mojo / name for name in ("evo_substrate_bench.mojo", "evo_runner.mojo"))
    unique = sorted(set(files))
    digest = hashlib.sha256()
    for path in unique:
        digest.update(path.relative_to(_REPO_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), len(unique)


def _summarise(values: list[float]) -> dict[str, object]:
    """Retain raw samples and compute descriptive timing statistics."""
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise RuntimeError("multi-language benchmark produced invalid samples")
    return {
        "sample_count": len(values),
        "samples_ns_per_call": values,
        "min_ns_per_call": min(values),
        "median_ns_per_call": statistics.median(values),
        "mean_ns_per_call": statistics.fmean(values),
        "max_ns_per_call": max(values),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    """Run interleaved backend samples and return source-bound evidence."""
    _validate_args(args)
    with tempfile.TemporaryDirectory() as tmp:
        binary = args.go_binary or _build_go(Path(tmp))
        return _measure_backends(args, binary)


def _measure_backends(args: argparse.Namespace, go_binary: Path | None) -> dict[str, object]:
    """Keep the executable and the recorded digest tied to the same run."""
    samplers: dict[str, Callable[[], Samples | None]] = {
        "rust": _rust,
        "julia": _julia,
        "go": lambda: _go(go_binary),
        "mojo": lambda: _mojo(args.mojo_binary),
        "python": _python,
    }
    unavailable: set[str] = set()
    for _ in range(args.warmups):
        for name, sampler in samplers.items():
            if sampler() is None:
                unavailable.add(name)
    raw: dict[str, dict[str, list[float]]] = {
        backend: {kernel: [] for kernel in _KERNELS} for backend in _BACKENDS
    }
    load_before = load_average()
    for _ in range(args.samples):
        for name, sampler in samplers.items():
            sample = sampler()
            if sample is None:
                unavailable.add(name)
                continue
            for kernel in _KERNELS:
                raw[name][kernel].append(sample[kernel])
    if unavailable and not args.allow_missing:
        raise RuntimeError(f"required backends unavailable: {sorted(unavailable)}")
    summaries = {
        backend: {kernel: _summarise(values) for kernel, values in kernels.items() if values}
        for backend, kernels in raw.items()
        if any(kernels.values())
    }
    digest, file_count = _source_digest()
    extension = sys.modules.get("sc_neurocore.evo_substrate.evo_substrate_core")
    command = (
        f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'random')} "
        'JULIA_DEPOT_PATH=build/julia-depot PYTHONPATH=src taskset -c "$CPU" '
        ".venv/bin/python benchmarks/bench_evo_substrate_multilang.py "
        f"--samples {args.samples} --warmups {args.warmups}"
    )
    if args.go_binary is not None:
        command += ' --go-binary "$GO_BINARY"'
    if args.mojo_binary is not None:
        command += ' --mojo-binary "$MOJO_BINARY"'
    if args.allow_missing:
        command += " --allow-missing"
    return {
        "schema_version": _SCHEMA_VERSION,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "protocol": {
            "samples": args.samples,
            "warmups": args.warmups,
            "inner_iterations": _ITERS,
            "dimension": _DIM,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "go_binary_sha256": (
                hashlib.sha256(go_binary.read_bytes()).hexdigest()
                if go_binary is not None
                else None
            ),
            "rust_library_sha256": (
                hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest()
                if extension is not None and extension.__file__
                else None
            ),
            "mojo_binary_sha256": (
                hashlib.sha256(args.mojo_binary.read_bytes()).hexdigest()
                if args.mojo_binary is not None
                else None
            ),
        },
        "source": {
            "git_head": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip(),
            "source_sha256": digest,
            "source_file_count": file_count,
        },
        "measurement_context": measurement_context(load_before),
        "backends": summaries,
        "unavailable": sorted(unavailable),
    }


def _print_summary(payload: dict[str, object]) -> None:
    """Print median kernel latency for every measured backend."""
    backends = payload["backends"]
    if not isinstance(backends, dict):
        raise RuntimeError("benchmark payload has no backend summaries")
    print(f"\n{'Kernel':<28} " + " ".join(f"{name:>12}" for name in _BACKENDS))
    print("-" * 94)
    for kernel in _KERNELS:
        row = [kernel.removesuffix("_ns_per_call")]
        for backend in _BACKENDS:
            backend_data = backends.get(backend)
            value = None
            if isinstance(backend_data, dict):
                kernel_data = backend_data.get(kernel)
                if isinstance(kernel_data, dict):
                    value = kernel_data.get("median_ns_per_call")
            row.append("—" if not isinstance(value, (int, float)) else f"{value:.1f}")
        print(f"{row[0]:<28} " + " ".join(f"{value:>12}" for value in row[1:]))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark and write its JSON evidence file."""
    args = _parser().parse_args(argv)
    payload = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _print_summary(payload)
    print(f"Results written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
