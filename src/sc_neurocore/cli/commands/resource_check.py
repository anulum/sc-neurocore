# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Resource and timing check command

"""Synthesise, place and route one IR graph and judge it against its FPGA device."""

from __future__ import annotations

import argparse
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path

#: Exit status for each overall verdict; an undetermined run is never success.
#: The keys are verdict names; bandit B105 reads the "pass" key as a password.
EXIT_CODES = {"pass": 0, "violation": 1, "undetermined": 2}  # nosec B105


def add_resource_check_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``resource-check`` command.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    from sc_neurocore.safety_cert.evidence_toolchain import ROUTE_TARGETS

    parser = subparsers.add_parser(
        "resource-check",
        help="Synthesise, place and route an IR graph and judge capacity, I/O, timing and the estimate",
        description=(
            "Synthesise, place and route one IR graph out of context with Yosys and nextpnr "
            "or Vivado. Judge logic capacity, timing at the given clock, package I/O where "
            "supported, and comparable calibrated estimates. "
            "Exit 0 when every check passes, 1 on any violation, 2 when a check is undetermined."
        ),
    )
    parser.add_argument("graph", help="IR text file (sc.graph)")
    parser.add_argument("--clock-mhz", type=int, required=True, help="Target clock in MHz")
    parser.add_argument("--target", default="ice40", choices=ROUTE_TARGETS, help="FPGA target")
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        required=True,
        help="Limit in seconds for each tool run, chosen for this host",
    )
    parser.add_argument("--output", "-o", default=None, help="Write the JSON report to this file")
    parser.set_defaults(handler=run_resource_check)


def run_resource_check(args: argparse.Namespace) -> int:
    """Run the resource and timing check of one IR graph.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``resource-check`` arguments.

    Returns
    -------
    int
        0 when every check passes, 1 on a violation, 2 when a check is
        undetermined or the graph cannot be read, parsed or verified.
    """
    from sc_neurocore_engine import parse_ir

    from sc_neurocore.safety_cert.evidence_toolchain import run_target_feedback

    source = Path(args.graph)
    try:
        graph = parse_ir(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Error: cannot read IR graph {source}: {error}")
        return EXIT_CODES["undetermined"]
    problems = graph.verify()
    if problems:
        print(f"Error: {source} fails IR verification:")
        for problem in problems:
            print(f"  {problem}")
        return EXIT_CODES["undetermined"]
    timeout = args.timeout_seconds
    if args.clock_mhz <= 0 or not math.isfinite(timeout) or timeout <= 0:
        print("Error: --clock-mhz and --timeout-seconds must be positive and finite")
        return EXIT_CODES["undetermined"]
    with TemporaryDirectory(prefix="scn-resource-check-") as scratch:
        report = run_target_feedback(
            graph,
            Path(scratch),
            target=args.target,
            clock_mhz=args.clock_mhz,
            timeout_seconds=timeout,
        )
    if "synthesis" in report:
        # The standalone JSON retains the report hash. Only a packet retains the raw file.
        report["synthesis"].pop("report", None)
    if args.output is not None:
        Path(args.output).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
        )
    for check in report["checks"]:
        print(f"{check['verdict']:>12}  {check['name']}: {check['detail']}")
    if "estimate_comparison" in report:
        print(f"estimate: {report['estimate_comparison']}")
    print(f"verdict: {report['verdict']}")
    return EXIT_CODES[report["verdict"]]
