# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Maintenance commands

"""Delegate benchmark and preflight maintenance commands."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def add_maintenance_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register benchmark and preflight delegates.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    benchmark = subparsers.add_parser(
        "benchmark",
        help="Run the repository benchmark suite",
        description="Run benchmarks/benchmark_suite.py of a source checkout in its quick mode.",
    )
    benchmark.set_defaults(handler=run_benchmark)

    preflight = subparsers.add_parser(
        "preflight",
        help="Run the repository preflight gate with the whole test suite",
        description=(
            "Delegate to tools/preflight.py --full-suite --all-gates from a source checkout: "
            "every gate and the whole test suite, as this command always ran."
        ),
    )
    preflight.set_defaults(handler=run_preflight)


def run_benchmark(args: argparse.Namespace) -> int:
    """Run the quick mode of the repository benchmark suite in a child interpreter.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``benchmark`` arguments.

    Returns
    -------
    int
        Child process exit status, or two outside a source checkout.
    """
    del args
    return _run_from_checkout("benchmarks/benchmark_suite.py")


def run_preflight(args: argparse.Namespace) -> int:
    """Run the repository preflight script in a child interpreter, every gate and the suite.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``preflight`` arguments.

    Returns
    -------
    int
        Child process exit status, or two outside a source checkout.
    """
    del args
    return _run_from_checkout("tools/preflight.py", "--full-suite", "--all-gates")


def _run_from_checkout(script: str, *options: str) -> int:
    """Run a script of the checkout that is the working directory.

    Parameters
    ----------
    script : str
        Path of the script below the root of a source checkout.
    *options : str
        Options of the script.

    Returns
    -------
    int
        Exit status of the script, or two where the script is not there.
    """
    if not Path(script).is_file():
        print(
            f"Error: {script} is not below this directory. "
            "Run the command in the root of a source checkout of SC-NeuroCore.",
            file=sys.stderr,
        )
        return 2
    return subprocess.run([sys.executable, script, *options], check=False).returncode
