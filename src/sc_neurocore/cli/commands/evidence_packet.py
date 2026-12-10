# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evidence packet export and verification commands

"""Compile and verify hardware evidence, and compare recorded rail captures."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory


def add_evidence_packet_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register packet export, verification, design-space exploration and capture reduction.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    parser = subparsers.add_parser(
        "evidence-packet",
        help="Export or verify the evidence packet of a supported IR graph",
        description=(
            "Write, for one supported IR graph, its IR and SystemVerilog, guarantee "
            "summary, parameters, co-simulation against the Python reference, formal job "
            "results, synthesis report, place-and-route report with the estimate set "
            "against it, and tool versions into one hash-bound directory, or check such "
            "a directory."
        ),
    )
    actions = parser.add_subparsers(dest="evidence_action", metavar="ACTION", required=True)
    export = actions.add_parser(
        "export",
        help="Write the evidence packet of one IR graph",
        description=(
            "Accepts one dense layer or an IR graph admitted by the independent "
            "simulation reference. Bounded equivalence runs within its formal envelope."
        ),
    )
    export.add_argument("graph", help="IR text file (sc.graph)")
    export.add_argument("--output", "-o", required=True, help="New or empty packet directory")
    export.add_argument(
        "--cycles", type=int, default=256, help="Co-simulation cycles (default 256)"
    )
    export.add_argument(
        "--equivalence-depth",
        type=int,
        help="Bounded proof frames for a graph with an independent reference (default: observable depth)",
    )
    export.add_argument(
        "--target", default="ice40", help="Synthesis and place-and-route target (default ice40)"
    )
    export.add_argument(
        "--clock-mhz", type=int, default=12, help="Clock routed timing is judged at (default 12)"
    )
    export.add_argument(
        "--pnr-timeout-seconds",
        type=float,
        required=True,
        help="Limit in seconds for each place-and-route tool run, chosen for this host",
    )
    export.set_defaults(handler=run_evidence_packet_export)
    verify = actions.add_parser(
        "verify",
        help="Re-hash every member of a packet",
        description=(
            "Require the core files of an exported packet in the manifest. Refuse a "
            "missing, extra, altered or symbolically linked member and an incorrect "
            "manifest digest. An independently supplied expected digest must also match. "
            "Exit status 1 on any mismatch."
        ),
    )
    verify.add_argument("directory", help="Packet directory")
    verify.add_argument(
        "--expected-manifest-sha256",
        help="Manifest SHA-256 from an independent export record",
    )
    verify.set_defaults(handler=run_evidence_packet_verify)
    sweep = actions.add_parser(
        "sweep", help="Measure stochastic dot-product error, routing and estimated power"
    )
    sweep.add_argument("workload", help="JSON with Q8.8 inputs and weights and optional labels")
    sweep.add_argument("--output", "-o", required=True, help="Sweep JSON output file")
    sweep.add_argument("--lengths", type=int, nargs="+", required=True, help="Bitstream lengths")
    sweep.add_argument("--trials", type=int, default=16, help="Seed draws for each configuration")
    sweep.add_argument("--seed", type=int, default=37315, help="Seed for the sampling schedule")
    sweep.add_argument(
        "--seed-policies",
        nargs="+",
        metavar="POLICY",
        help="Compare separate, shared or phase-spaced seeds in the given order",
    )
    sweep.add_argument("--confidence", type=float, default=0.95, help="Per-interval confidence")
    sweep.add_argument("--max-encoder-bias", type=float, default=0.10, help="Empirical bias limit")
    sweep.add_argument(
        "--minimum-accuracy", type=float, help="Minimum seed-mean accuracy for labelled inputs"
    )
    sweep.add_argument("--target", default="ecp5", help="FPGA resource-check target")
    sweep.add_argument("--clock-mhz", type=int, default=12, help="Routing and modelled power clock")
    sweep.add_argument("--voltage", type=float, default=1.1, help="Power model supply voltage")
    sweep.add_argument("--process-nm", type=int, default=40, help="Power model process size")
    sweep.add_argument("--timeout-seconds", type=float, default=180, help="Limit for each tool run")
    sweep.add_argument(
        "--binary-baseline",
        action="store_true",
        help="Compile and route an exact fixed-point baseline for the same workload",
    )
    sweep.add_argument(
        "--measurement-harness",
        action="store_true",
        help="Verify the same serial measurement interface around both FPGA score cores",
    )
    sweep.set_defaults(handler=run_evidence_packet_sweep)
    power = actions.add_parser(
        "reduce-power", help="Compare repeated rail captures against a compiled measurement harness"
    )
    power.add_argument("sweep", help="Sweep JSON generated with --measurement-harness")
    power.add_argument("manifest", help="Capture metadata and relative CSV paths")
    power.add_argument("--point", type=int, default=0, help="Zero-based stochastic sweep point")
    power.add_argument("--output", "-o", required=True, help="New JSON report file")
    power.set_defaults(handler=run_evidence_packet_reduce_power)

    frontier = actions.add_parser(
        "power-frontier", help="Find the rail-energy frontier of an entire compiled sweep"
    )
    frontier.add_argument("sweep", help="Sweep JSON generated with --measurement-harness")
    frontier.add_argument("campaign", help="One capture manifest per passing stochastic point")
    frontier.add_argument("--output", "-o", required=True, help="New JSON report file")
    frontier.set_defaults(handler=run_evidence_packet_power_frontier)


def run_evidence_packet_export(args: argparse.Namespace) -> int:
    """Export one evidence packet.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``evidence-packet export`` arguments.

    Returns
    -------
    int
        Zero when the packet was written and the co-simulation agreed; one when the
        file cannot be read, the graph is invalid or unsupported, the output directory
        is not empty, the simulator is missing or fails, or the co-simulation differs.
    """
    from sc_neurocore.safety_cert.dense_cosim import CosimError, SimulatorUnavailableError
    from sc_neurocore.safety_cert.evidence_packet import export_evidence_packet

    source = Path(args.graph)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        print(f"Error: cannot read IR graph {source}: {error}")
        return 1
    try:
        export = export_evidence_packet(
            text,
            Path(args.output),
            cycles=args.cycles,
            synthesis_target=args.target,
            clock_mhz=args.clock_mhz,
            equivalence_depth=args.equivalence_depth,
            pnr_timeout_s=args.pnr_timeout_seconds,
        )
    except (ValueError, SimulatorUnavailableError, CosimError) as error:
        print(f"Error: no evidence packet for {source}: {error}")
        return 1
    difference = export.first_difference
    print(f"Evidence packet:  {export.directory}")
    print(f"Members:          {export.members}")
    print(f"Manifest SHA-256: {export.manifest_sha256}")
    print(
        "Co-simulation:    "
        + ("AGREE" if export.cosim_agrees else f"DIFFER (first at cycle {difference})")
    )
    return 0 if export.cosim_agrees else 1


def run_evidence_packet_verify(args: argparse.Namespace) -> int:
    """Verify one evidence packet.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``evidence-packet verify`` arguments.

    Returns
    -------
    int
        Zero when every member matches the manifest and any independently supplied
        digest matches the recomputed manifest digest. One on refusal.
    """
    from sc_neurocore.safety_cert.evidence_packet import verify_evidence_packet

    report = verify_evidence_packet(
        Path(args.directory), expected_manifest_sha256=args.expected_manifest_sha256
    )
    if not report.ok:
        print(f"Error: evidence packet {report.directory} does not verify:")
        for problem in report.problems:
            print(f"  {problem}")
        return 1
    print(f"Evidence packet {report.directory} verifies: {report.members} members")
    print(f"Manifest SHA-256: {report.manifest_sha256}")
    return 0


def run_evidence_packet_sweep(args: argparse.Namespace) -> int:
    """Write the measured sweep and return its feasibility status.

    Parameters
    ----------
    args : argparse.Namespace
        Workload, sampling and routing arguments from the command line.

    Returns
    -------
    int
        Zero when the report has a feasible design, one on disagreement
        or when all points violate a check, two when feasibility cannot be
        determined or the input, tool or output is unavailable.
    """
    from sc_neurocore.safety_cert._stochastic_seed_model import DEFAULT_SEED_POLICIES
    from sc_neurocore.safety_cert.dense_cosim import CosimError, SimulatorUnavailableError
    from sc_neurocore.safety_cert.stochastic_sweep import (
        DotProductWorkload,
        SweepConfig,
        sweep_stochastic_dot_product,
    )

    try:
        raw = json.loads(Path(args.workload).read_bytes())
        workload = DotProductWorkload.from_json(raw)
        config = SweepConfig(
            lengths=tuple(args.lengths),
            trials=args.trials,
            seed=args.seed,
            confidence=args.confidence,
            max_encoder_bias=args.max_encoder_bias,
            target=args.target,
            clock_mhz=args.clock_mhz,
            voltage=args.voltage,
            process_nm=args.process_nm,
            timeout_seconds=args.timeout_seconds,
            minimum_accuracy=args.minimum_accuracy,
            binary_baseline=args.binary_baseline,
            measurement_harness=args.measurement_harness,
            seed_policies=(
                tuple(args.seed_policies)
                if args.seed_policies is not None
                else DEFAULT_SEED_POLICIES
            ),
        )
        report = sweep_stochastic_dot_product(workload, config)
        output = Path(args.output)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except CosimError as error:
        print(f"Error: {error}")
        return 1
    except (OSError, ValueError, SimulatorUnavailableError) as error:
        print(f"Error: {error}")
        return 2
    print(f"Stochastic sweep: {output} ({len(report['pareto_indices'])} Pareto points)")
    if args.binary_baseline or args.measurement_harness:
        verdict = report["binary_baseline"]["verdict"]
        if verdict != "pass":
            print(f"Fixed-point baseline route: {verdict}")
            return 1 if verdict == "violation" else 2
    if report["pareto_indices"]:
        return 0
    return 2 if any(point["verdict"] == "undetermined" for point in report["points"]) else 1


def run_evidence_packet_reduce_power(args: argparse.Namespace) -> int:
    """Write a power comparison for one exact FPGA workload.

    Parameters
    ----------
    args : argparse.Namespace
        Sweep path, acquisition manifest, stochastic point and output path.

    Returns
    -------
    int
        Zero on success, two on invalid evidence or a file error.
    """
    from sc_neurocore.safety_cert.power_capture import reduce_power_captures

    output = Path(args.output)
    try:
        report = reduce_power_captures(Path(args.sweep), Path(args.manifest), point=args.point)
        _write_power_report(output, report)
    except (OSError, ValueError, OverflowError) as error:
        print(f"Error: {error}")
        return 2
    print(f"Power comparison ({report['source_kind']}): {output}")
    return 0


def run_evidence_packet_power_frontier(args: argparse.Namespace) -> int:
    """Write the rail-energy frontier of a complete capture campaign.

    Parameters
    ----------
    args : argparse.Namespace
        Sweep path, campaign manifest and output path.

    Returns
    -------
    int
        Zero on success, two on invalid evidence or a file error.
    """
    from sc_neurocore.safety_cert.power_frontier import compare_power_frontier

    output = Path(args.output)
    try:
        report = compare_power_frontier(Path(args.sweep), Path(args.campaign))
        _write_power_report(output, report)
    except (OSError, ValueError, OverflowError) as error:
        print(f"Error: {error}")
        return 2
    print(f"Power frontier ({report['source_kind']}): {output}")
    return 0


def _write_power_report(output: Path, report: Mapping[str, object]) -> None:
    """Publish complete comparison JSON exclusively at a new path."""
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(prefix=".sc-neurocore-power-", dir=output.parent) as directory:
        pending = Path(directory) / "report.json"
        pending.write_text(payload, encoding="utf-8", newline="\n")
        link(pending, output)
