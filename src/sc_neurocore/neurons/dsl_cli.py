# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CLI entry point for UniversalNeuron DSL

"""Command-line interface for the UniversalNeuron DSL.

Subcommands
-----------
list
    List the bundled model schemas with state variables and DOIs.  A model that is
    described and cannot be run is marked.

validate [model]
    Validate all schemas (or a specific one) against the JSON meta-schema.  A
    specific one that is no mere description must also build.

info <model>
    Display model metadata, equations, parameters, threshold, and reset rules, and
    why the model cannot be run where it is a description only.

compile <model> [-p mode | -t target] [-o output.v]
    Compile a model schema to synthesizable Verilog RTL.  The ``-p`` flag
    selects the fixed-point precision mode (default: ``q88``), ``-t`` a hardware
    target with its format, overflow and rounding.

simulate <model> [-n steps] [-I current]
    Run the Python simulation for N steps with constant input current.

precision <model>
    Analyse how each parameter and the integration timestep encode in every
    precision mode, with overflow/underflow warnings and a recommended mode.

platforms
    List the hardware targets.

A model is the name of a bundled schema or the path of a ``.toml`` or ``.json`` file.
A request that cannot be met ends with the reason on the error stream and status 1,
a command line that cannot be read with status 2.

Usage::

    python -m sc_neurocore.neurons list
    python -m sc_neurocore.neurons compile lif -p q1616 -o lif_hd.v
    python -m sc_neurocore.neurons precision lif
    python -m sc_neurocore.neurons simulate lif -n 200 -I 50.0
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.neurons.model_profile import resolve_profile
from sc_neurocore.neurons.schema_validator import (
    SchemaError,
    validate_all_bundled,
    validate_schema,
    validate_schema_dict,
)
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, list_bundled_schemas, load_schema
from sc_neurocore.refusals import AuthoredRefusal

# The sections of a schema that this program reads by name.
_SECTIONS = (
    "metadata",
    "state",
    "parameters",
    "integration",
    "dynamics",
    "threshold",
    "reset",
    "extensions",
)


def _refuse(reason: str) -> NoReturn:
    """End the program with the reason on the error stream."""
    print(f"error: {reason}", file=sys.stderr)
    sys.exit(1)


def _described(source: str) -> dict[str, Any]:
    """Read the schema of a model, which need not be one that can be run."""
    try:
        schema = load_schema(source)
        if all(isinstance(schema.get(name, {}), dict) for name in _SECTIONS):
            return schema
        _refuse(f"{source!r} is not a model schema: one of its sections is not a table")
    except FileNotFoundError:
        _refuse(
            f"there is no model {source!r}; 'list' names the bundled ones, "
            "and a file is named with its ending"
        )
    except (OSError, ValueError, AttributeError, TypeError):
        _refuse(f"{source!r} is not a TOML or JSON file with a schema this version reads")


def _built(schema: dict[str, Any]) -> UniversalNeuron:
    """Build the described model, or raise an ``EquationRefusal`` that says why not."""
    try:
        return UniversalNeuron.from_dict(schema)
    except EquationRefusal:
        raise
    except (OverflowError, TypeError, ValueError) as exc:
        raise EquationRefusal(
            "the model cannot be built from its schema; 'validate' names the faults"
        ) from exc


def _obstacle(schema: dict[str, Any]) -> str | None:
    """Say why a described model cannot be run, or nothing where it can."""
    try:
        _built(schema)
    except EquationRefusal as refusal:
        return str(refusal)
    return None


def cmd_list(args: argparse.Namespace) -> None:
    """List all bundled schemas."""
    schemas = list_bundled_schemas()
    print(f"Bundled model schemas: {len(schemas)}")
    for name in schemas:
        schema = _described(name)
        vars_ = ", ".join(schema.get("state", {}))
        doi = schema["metadata"].get("doi") or "—"
        note = "  (description only)" if _obstacle(schema) else ""
        print(f"  {name:20s}  state=[{vars_}]  doi={doi}{note}")


def _faults(source: str) -> list[SchemaError]:
    """Validate one model, and build it where no fault was found and it is one to run."""
    schema = _described(source)
    if Path(source).suffix:
        faults = validate_schema_dict(schema, source)
    else:
        faults = validate_schema(source)
    if not any(e.level == "error" for e in faults) and resolve_profile(schema).is_executable:
        obstacle = _obstacle(schema)
        if obstacle:
            faults.append(SchemaError("error", obstacle, "model"))
    return faults


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate the named schema, or every bundled schema, and print the problems."""
    if args.model:
        errors = _faults(args.model)
        real_errors = [e for e in errors if e.level == "error"]
        warnings = [e for e in errors if e.level == "warning"]
        for e in errors:
            print(f"  {e}")
        if real_errors:
            print(f"\n✗ {args.model}: {len(real_errors)} error(s)")
            sys.exit(1)
        print(f"\n✓ {args.model}: OK ({len(warnings)} warning(s))")
    else:
        results = validate_all_bundled()
        total_errors = 0
        total_warnings = 0
        for name, errors in sorted(results.items()):
            real_errors = [e for e in errors if e.level == "error"]
            warnings = [e for e in errors if e.level == "warning"]
            status = "✓" if not real_errors else "✗"
            print(f"  {status} {name:20s}  {len(real_errors)} error(s), {len(warnings)} warning(s)")
            for e in errors:
                if e.level == "error":
                    print(f"      {e}")
            total_errors += len(real_errors)
            total_warnings += len(warnings)
        print(
            f"\nTotal: {len(results)} schemas, {total_errors} error(s), {total_warnings} warning(s)"
        )
        if total_errors > 0:
            sys.exit(1)


def cmd_info(args: argparse.Namespace) -> None:
    """Show model information."""
    schema = _described(args.model)
    meta = schema.get("metadata", {})

    print(f"Model: {meta.get('name', 'UnnamedModel')}")
    print(f"Author: {meta.get('author', '—')}")
    print(f"Year: {meta.get('year', '—')}")
    print(f"DOI: {meta.get('doi', '—')}")
    print(f"Description: {meta.get('description', '—')}")
    print()
    print(f"State variables: {list(schema.get('state', {}))}")
    print(f"Parameters: {list(schema.get('parameters', {}))}")
    print()
    print("ODEs:")
    for var, eq in schema.get("dynamics", {}).items():
        print(f"  d{var}/dt = {eq}")

    if schema.get("threshold"):
        print(f"\nThreshold: {schema['threshold'].get('condition', '—')}")
    if schema.get("reset"):
        print("Reset:")
        for var, expr in schema["reset"].items():
            print(f"  {var} ← {expr}")
    if schema.get("extensions"):
        print(f"\nExtensions: {schema['extensions']}")
    obstacle = _obstacle(schema)
    if obstacle:
        print(f"\nDescription only: {obstacle}")


# ── Precision mode registry ─────────────────────────────────────────────
# Each entry: cli_name → (data_width, fraction, display_name, description)
# Ordered by data_width then fraction for display consistency.
PRECISION_MODES: dict[str, tuple[int, int, str, str]] = {
    # 8-bit tier
    "q17": (8, 7, "Q1.7", "8-bit ultra-compact (Loihi/TrueNorth-class)"),
    # 16-bit tier
    "q88": (16, 8, "Q8.8", "16-bit default (mV-scale models)"),
    "q412": (16, 12, "Q4.12", "16-bit high precision (normalised dynamics)"),
    "q115": (16, 15, "Q1.15", "16-bit DSP fractional (ARM CMSIS standard)"),
    # 18-bit tier (DSP48-native)
    "q99": (18, 9, "Q9.9", "18-bit DSP48-native (zero-waste Xilinx/Lattice)"),
    # 24-bit tier
    "q1212": (24, 12, "Q12.12", "24-bit audio-grade (Loihi-2 native)"),
    # 27-bit tier (Intel Stratix DSP-native)
    "q1413": (27, 13, "Q14.13", "27-bit Stratix-native (Intel 27×27 DSP)"),
    # 32-bit tier
    "q2012": (32, 12, "Q20.12", "32-bit network-level (10K synapse accumulation)"),
    "q1616": (32, 16, "Q16.16", "32-bit gold standard"),
    "q824": (32, 24, "Q8.24", "32-bit ultra-precision (EP training)"),
    # 36-bit tier (DSP48E2-native)
    "q1818": (36, 18, "Q18.18", "36-bit DSP48E2-native (UltraScale)"),
}


def cmd_compile(args: argparse.Namespace) -> None:
    """Compile model to Verilog with optional hardware target profile."""
    from sc_neurocore.compiler.platforms import get_profile

    n = _built(_described(args.model))

    # The parser admits a target or a precision, not both.
    if args.target:
        try:
            profile = get_profile(args.target)
        except KeyError:
            _refuse(f"there is no hardware target {args.target!r}; 'platforms' names them")
        dw = profile.data_width
        frac = profile.fraction
        display = f"{profile.q_format_label} ({profile.name})"
        overflow = args.overflow or profile.overflow
        rounding = args.rounding or profile.rounding
    else:
        dw, frac, display, _desc = PRECISION_MODES[args.precision]
        overflow = args.overflow or "saturate"
        rounding = args.rounding or "truncate"

    try:
        verilog = n.to_verilog(
            module_name=args.module_name,
            data_width=dw,
            fraction=frac,
            overflow=overflow,
            rounding=rounding,
        )
    except (ValueError, NotImplementedError) as refusal:
        _refuse(f"the model does not compile: {refusal}")

    if args.output:
        content = verilog.encode("utf-8")
        try:
            Path(args.output).write_bytes(content)
        except OSError as failure:
            _refuse(f"cannot write {args.output!r}: {failure.strerror}")
        print(
            f"Written: {args.output} ({len(content)} bytes, {display}, "
            f"overflow={overflow}, rounding={rounding})"
        )
    else:
        print(verilog)


def cmd_simulate(args: argparse.Namespace) -> None:
    """Simulate model for N steps."""
    n = _built(_described(args.model))
    spikes = 0
    for step in range(args.steps):
        fired = n.step(I=args.current)
        if fired:
            spikes += 1
            if not args.quiet:
                print(f"  SPIKE at step {step}")

    print(f"\nModel: {n.name}")
    print(f"Steps: {args.steps}, Current: {args.current}")
    print(f"Spikes: {spikes}")
    print(f"Final state: {n.state}")


def cmd_precision(args: argparse.Namespace) -> None:
    """Show precision diagnostics for a model at every supported format.

    Analyses every precision mode, checking parameter range,
    dt encoding, and providing a recommended mode.
    """
    from sc_neurocore.compiler.equation_compiler import Q88

    n = _built(_described(args.model))
    schema = n.schema
    dt = n.admitted_overrides.dt
    params = {
        **schema.get("parameters", {}),
        **schema.get("state", {}),
    }

    # Build analysis modes from registry
    modes = [
        (display, Q88(data_width=dw, fraction=frac))
        for _cli, (dw, frac, display, _desc) in PRECISION_MODES.items()
    ]

    print(f"Precision analysis for: {n.name}")
    print(f"{'=' * 72}")

    compatible: list[tuple[str, int, int]] = []  # (display, dw, frac)

    for mode_name, q in modes:
        print(f"\n{mode_name} ({q.data_width}-bit, {q.fraction} frac):")
        report = q.precision_report(dt, params)
        print(report)

        # Check compatibility: dt in range and not underflowing, all params in range
        dt_raw = q.exact_code(dt)
        range_ok = all(q.min_value <= v <= q.max_value for v in (dt, *params.values()))
        if dt_raw > 0 and range_ok:
            compatible.append((mode_name, q.data_width, q.fraction))

    # Recommendation engine
    print(f"\n{'=' * 72}")
    print(f"Compatible modes: {', '.join(c[0] for c in compatible) or 'NONE'}")

    if not compatible:
        print("Recommendation: Use custom (data_width, fraction) via API")
    else:
        # Prefer smallest data_width that works, then most fraction bits
        best = min(compatible, key=lambda c: (c[1], -c[2]))
        print(f"Recommendation: {best[0]} (smallest compatible format)")

        # Also suggest the most precise compatible
        precise = max(compatible, key=lambda c: c[2])
        if precise[0] != best[0]:
            print(f"  For max precision: {precise[0]}")


def cmd_platforms(args: argparse.Namespace) -> None:
    """List all available hardware target profiles."""
    from sc_neurocore.compiler.platforms import HardwareProfile, list_profiles

    profiles = list_profiles()

    # Group by platform_class
    classes: dict[str, list[HardwareProfile]] = {
        "fpga": [],
        "neuromorphic": [],
        "accelerator": [],
        "dsp": [],
        "asic": [],
        "emerging": [],
        "simulation": [],
    }
    for p in profiles:
        classes.setdefault(p.platform_class, []).append(p)

    for cls_name, cls_profiles in classes.items():
        if not cls_profiles:
            continue
        print(f"\n{cls_name.upper()} ({len(cls_profiles)} targets):")
        print(
            f"  {'Name':18s} {'Vendor':12s} {'Family':18s} {'Format':10s} "
            f"{'Bits':>4s} {'OVF':>8s} {'RND':>10s}  Notes"
        )
        print(f"  {'-' * 110}")
        for p in cls_profiles:
            print(
                f"  {p.name:18s} {p.vendor:12s} {p.family:18s} "
                f"{p.q_format_label:10s} {p.data_width:4d} "
                f"{p.overflow:>8s} {p.rounding:>10s}  {p.notes[:50]}"
            )

    print(f"\nTotal: {len(profiles)} hardware profiles")
    print("Usage: python -m sc_neurocore.neurons compile lif --target loihi2")


def _steps(text: str) -> int:
    """Read a number of steps from the command line."""
    try:
        steps = int(text)
    except ValueError:
        steps = 0
    if steps < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number from 1 on")
    return steps


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the requested subcommand.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Arguments after the name of the program, those of this process by default.
    """
    parser = argparse.ArgumentParser(
        prog="sc_neurocore.neurons.dsl_cli",
        description="SC-NeuroCore UniversalNeuron DSL command-line interface",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    sub.add_parser("list", help="List all bundled model schemas")

    # validate
    p_val = sub.add_parser("validate", help="Validate model schemas")
    p_val.add_argument("model", nargs="?", help="Specific model to validate (default: all)")

    # info
    p_info = sub.add_parser("info", help="Show model information")
    p_info.add_argument("model", help="Model name (e.g. 'lif')")

    # compile
    p_comp = sub.add_parser("compile", help="Compile model to Verilog RTL")
    p_comp.add_argument("model", help="Model name")
    p_comp.add_argument("--output", "-o", help="Output file (default: stdout)")
    p_comp.add_argument("--module-name", help="Verilog module name (default: auto)")
    number_format = p_comp.add_mutually_exclusive_group()
    number_format.add_argument(
        "--precision",
        "-p",
        default="q88",
        choices=list(PRECISION_MODES.keys()),
        help="Fixed-point format (default: q88). Options: "
        + ", ".join(f"{k} ({v[2]})" for k, v in PRECISION_MODES.items()),
    )
    number_format.add_argument(
        "--target",
        "-t",
        default=None,
        help="Hardware target profile (e.g. 'loihi2', 'artix7') with its format, overflow "
        "and rounding, in place of --precision.",
    )
    p_comp.add_argument(
        "--overflow",
        default=None,
        choices=["saturate", "wrap", "trap"],
        help="Overflow mode (default: saturate, or from target profile)",
    )
    p_comp.add_argument(
        "--rounding",
        default=None,
        choices=["truncate", "nearest", "bankers", "stochastic"],
        help="Rounding mode (default: truncate, or from target profile)",
    )

    # simulate
    p_sim = sub.add_parser("simulate", help="Simulate model for N steps")
    p_sim.add_argument("model", help="Model name")
    p_sim.add_argument("--steps", "-n", type=_steps, default=100, help="Number of steps")
    p_sim.add_argument("--current", "-I", type=float, default=10.0, help="Input current")
    p_sim.add_argument("--quiet", "-q", action="store_true", help="Suppress per-spike output")

    # precision
    p_prec = sub.add_parser("precision", help="Show precision diagnostics for a model")
    p_prec.add_argument("model", help="Model name")

    # platforms
    sub.add_parser("platforms", help="List all available hardware target profiles")

    args = parser.parse_args(argv)

    commands = {
        "list": cmd_list,
        "validate": cmd_validate,
        "info": cmd_info,
        "compile": cmd_compile,
        "simulate": cmd_simulate,
        "precision": cmd_precision,
        "platforms": cmd_platforms,
    }
    try:
        commands[args.command](args)
    except AuthoredRefusal as refusal:
        _refuse(str(refusal))


if __name__ == "__main__":
    main()
