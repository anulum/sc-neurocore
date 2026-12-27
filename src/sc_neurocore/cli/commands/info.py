# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime information command

"""Report package, Python, engine, optional dependency versions and execution lanes."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import sys
from types import ModuleType

from sc_neurocore.runtime_lanes import LaneStatus, lane_statuses


def add_info_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the runtime information command.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    parser = subparsers.add_parser(
        "info",
        help="Show package, Python, engine, optional dependency versions and execution lanes",
        description="Inspect the installed SC-NeuroCore runtime before compiling a model.",
    )
    parser.set_defaults(handler=run_info)


def run_info(args: argparse.Namespace) -> int:
    """Print runtime information without importing optional dependencies.

    The execution-lane report reads this installation's packages and files; it
    does not start Julia or load a native library.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``info`` arguments.

    Returns
    -------
    int
        Always zero after the status report is emitted.
    """
    del args
    from sc_neurocore import __version__

    # Read before the engine is imported, so the report rests on the files alone.
    lanes = lane_statuses()
    engine_present = any(lane.lane == "rust" and lane.resources_present for lane in lanes)
    print(f"sc-neurocore {__version__}")
    print(f"Python {sys.version}")
    print(_format_engine_status(__version__, engine_present))
    _print_optional_dependency_version("numpy", "NumPy")
    _print_optional_dependency_version("jax", "JAX")
    _print_execution_lanes(lanes)
    return 0


def _print_execution_lanes(lanes: tuple[LaneStatus, ...]) -> None:
    print("Execution lanes:")
    for status in lanes:
        state = "present" if status.resources_present else "absent"
        print(f"  {status.lane} ({status.distribution}): {state}. {status.detail}")


def _print_optional_dependency_version(module_name: str, label: str) -> None:
    loaded_module = sys.modules.get(module_name)
    if loaded_module is not None:
        version = getattr(loaded_module, "__version__", None)
        if version is not None:
            print(f"{label}: {version}")
        return
    try:
        version = importlib.metadata.version(module_name)
    except importlib.metadata.PackageNotFoundError:
        return
    print(f"{label}: {version}")


def _format_engine_status(expected_version: str, engine_present: bool) -> str:
    engine: ModuleType | None = None
    with contextlib.suppress(ImportError):
        engine = importlib.import_module("sc_neurocore_engine")
    if engine is None:
        if engine_present:
            return "Rust engine: installed, but this Python cannot load it"
        return "Rust engine: not available"

    version = getattr(engine, "__version__", "unknown")
    simd_tier = _safe_simd_tier(engine)
    if version != expected_version:
        return (
            f"Rust engine: {version} ({simd_tier}) [version mismatch: expected {expected_version}]"
        )
    return f"Rust engine: {version} ({simd_tier})"


def _safe_simd_tier(engine: object) -> str:
    simd_tier = getattr(engine, "simd_tier", None)
    if not callable(simd_tier):
        return "unknown"
    try:
        return str(simd_tier())
    except Exception:
        return "unknown"
