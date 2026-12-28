# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys FPGA Synthesis Runner

"""Run FPGA synthesis and read native resource counts.

Invokes Yosys on each SC-NeuroCore HDL module and parses LUT/FF/BRAM counts.

SystemVerilog ports need sv2v. The integer SHD core uses the trained network
in hdl/fixtures and the same ROM row layout as the hardware testbench.

Usage::

    python tools/yosys_synth.py                     # all modules
    python tools/yosys_synth.py --module sc_lif_neuron
    python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json
    python tools/yosys_synth.py --shard 1/8 --json parts/1.json
    python tools/yosys_synth.py --merge parts --markdown
    python tools/yosys_synth.py --allow-skips       # local partial report
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit
from tools.yosys_synth_report import (
    MISSING_CONVERTER,
    SynthesisReport,
    merge_reports,
    SynthResult as SynthResult,
    SynthTimeout as SynthTimeout,
    exit_code as exit_code,
    format_markdown as format_markdown,
    parse_stat_output as parse_stat_output,
)
from tools.yosys_synth_targets import (
    ABC9_SCRIPTS,
    EVENT_RAM,
    EXCLUDED_MODULES as EXCLUDED_MODULES,
    MODULES as MODULES,
    MODULE_SOURCE_STEMS as _MODULE_SOURCE_STEMS,
    PARAMETERS,
    SHD_NETWORK,
    SV_MODULES as _SV_MODULES,
    synthesis_shard as synthesis_shard,
)

REFERENCE_SECONDS = 120
_BUDGETS = {
    "sc_block_floating_dense": 240,
    "sc_dcls_layer_core": 240,
    "sc_dcls_tent_kernel": 600,
    "sc_dense_folded_q88_core": 300,
    "sc_dense_matrix_layer": 240,
    "sc_graph_forward": 300,
    "sc_lanes": 300,
    "sc_shd_int_core": 600,
    "sc_shd_event_p": 600,
    "sc_shd_event_axi": 900,
    "sc_softmax_attention": 900,
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def preprocess_hdl(module: str) -> list[Path]:
    """Resolve the source files before per-run conversion.

    Parameters
    ----------
    module : str
        Registered synthesis top.

    Returns
    -------
    list[Path]
        Inputs in dependency order, ending with the top's source file.

    Raises
    ------
    ValueError
        The top has no registered source files.
    FileNotFoundError
        A file in the closure is missing.
    """
    hdl_dir = REPO_ROOT / "hdl"
    try:
        source_stems = _MODULE_SOURCE_STEMS[module]
    except KeyError as exc:
        raise ValueError(f"no HDL dependency closure registered for {module}") from exc
    sources = [hdl_dir / f"{stem}.v" for stem in source_stems]
    missing = [source for source in sources if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"missing HDL source(s): {', '.join(map(str, missing))}")

    return sources


def _read_commands(module: str, sources: list[Path]) -> list[str]:
    """Apply design sizes before elaborating the single-source dense designs."""
    read = "read_verilog -sv -DSYNTHESIS"
    settings = PARAMETERS.get(module, {})
    if settings and module != "sc_aer_router":
        (source,) = sources
        overrides = " ".join(f"-chparam {name} {value}" for name, value in settings.items())
        return [f'{read} -defer "{source}"', f"hierarchy -check -top {module} {overrides}"]
    commands = [f'{read} "{path}"' for path in sources]
    if settings:
        # sv2v emits the priority queue and the router in one unit. Apply
        # overrides to the router only, leaving the queue as its dependency.
        overrides = " ".join(f"-set {name} {value}" for name, value in settings.items())
        commands.append(f"chparam {overrides} {module}")
    return commands


def _synthesis_commands(module: str, sources: list[Path], work: Path) -> tuple[str, str]:
    """Stage only this design's converted RTL and trained ROMs."""
    sv2v = shutil.which("sv2v")
    if sv2v and module in _SV_MODULES:
        converted = work / f"{module}.v"
        result = subprocess.run(
            [sv2v, "-DSYNTHESIS", *map(str, sources), "-w", str(converted)],
            capture_output=True,
            text=True,
            timeout=time_limit(REFERENCE_SECONDS),
        )
        if result.returncode:
            raise subprocess.CalledProcessError(
                result.returncode, result.args, stderr=f"sv2v failed: {result.stderr[:400].strip()}"
            )
        print(f"  sv2v: {module} preprocessed {len(sources)} file(s) -> {converted.name}")
        sources = [converted]

    cmds = _read_commands(module, sources)
    mapping = f"synth_xilinx -top {module} -flatten"
    if module in ABC9_SCRIPTS:
        cmds.append(f'scratchpad -set abc9.script "{ABC9_SCRIPTS[module]}"')
        # Older Yosys versions use ABC unless ABC9 is explicitly selected.
        mapping += " -abc9"
    network_sha256 = ""
    if EVENT_RAM in _MODULE_SOURCE_STEMS[module]:
        shutil.copyfile(REPO_ROOT / "hdl/shd_event/sc_shapes.vh", work / "sc_shapes.vh")
    if module == "sc_shd_int_core":
        from tools.cosim_shd_event_core import write_network
        from tools.shd_int_reference import IntNetwork

        fixture = (REPO_ROOT / SHD_NETWORK).read_bytes()
        network_sha256 = hashlib.sha256(fixture).hexdigest()
        net = IntNetwork.from_json(fixture.decode("utf-8"))
        write_network(net, work)
        cmds.append(
            f"chparam -set FRAC_BITS {net.frac_bits} -set THETA1 {net.theta1} "
            f"-set THETA2 {net.theta2} -set V1_WIDTH {net.membrane_width(1)} "
            f"-set V2_WIDTH {net.membrane_width(2)} {module}"
        )
    cmds.extend([mapping, "tee -o resources.stat stat"])
    return "; ".join(cmds), network_sha256


def _map_design(commands: str, work: Path, seconds: float) -> str:
    """Keep ABC in the synthesis process group and collect only the final table."""
    with subprocess.Popen(
        ["yosys", "-q", "-p", commands],
        cwd=work,
        env={**os.environ, "TMPDIR": str(work), "COLUMNS": "4096"},
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            _, errors = process.communicate(timeout=seconds)
        except BaseException:
            # A new session isolates ABC from Ctrl+C as well as from timeout.
            # Reap the group before the temporary directory is removed.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args, stderr=errors)
    return (work / "resources.stat").read_text(encoding="utf-8")


def run_synth(
    module: str, sources: list[Path], *, reference_seconds: float | None = None
) -> SynthResult:
    """Synthesise a source closure and preserve native failure details.

    Parameters
    ----------
    module : str
        Top-level HDL module to synthesise for Xilinx 7-series.
    sources : list[Path]
        Ordered HDL dependency closure for the requested top.
    reference_seconds : float | None, default=None
        Time allowed on an idle host before scaling for current load.

    Returns
    -------
    SynthResult
        Final resource counts, or the native failure and timeout reason.

    Raises
    ------
    FileNotFoundError
        A required source, trained network or output file is missing.
    """
    budget = (
        reference_seconds
        if reference_seconds is not None
        else _BUDGETS.get(module, REFERENCE_SECONDS)
    )
    try:
        with tempfile.TemporaryDirectory(prefix=f"yosys_{module}_") as workspace:
            work = Path(workspace)
            commands, network_sha256 = _synthesis_commands(module, sources, work)
            stats = _map_design(commands, work, time_limit(budget))
    except FileNotFoundError as exc:
        if exc.filename != "yosys":
            raise
        return SynthResult(module, 0, 0, 0, 0, False, "yosys not found in PATH")
    except subprocess.TimeoutExpired as exc:
        return SynthTimeout(module, 0, 0, 0, 0, False, f"synthesis timed out ({exc.timeout:g}s)")
    except subprocess.CalledProcessError as e:
        err = e.stderr[-500:] if e.stderr else "unknown error"
        return SynthResult(module, 0, 0, 0, 0, False, err)

    result = SynthResult.from_stat(module, stats)
    result.network_sha256 = network_sha256
    return result


def _run_modules(modules: list[str], reference_seconds: float | None) -> SynthesisReport:
    """Map one ordered set of designs using a shared toolchain."""
    has_sv2v = shutil.which("sv2v") is not None
    yosys_ver = subprocess.run(
        ["yosys", "-V"],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(REFERENCE_SECONDS),
    ).stdout.strip()
    sv2v_ver = ""
    if has_sv2v:
        sv2v_ver = subprocess.run(
            ["sv2v", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=time_limit(REFERENCE_SECONDS),
        ).stdout.strip()

    results: list[SynthResult] = []
    for mod in modules:
        if not has_sv2v and mod in _SV_MODULES:
            print(f"  Synthesising {mod}... SKIP (needs sv2v)")
            results.append(SynthResult(mod, 0, 0, 0, 0, False, MISSING_CONVERTER))
            continue
        print(f"  Synthesising {mod}...", end=" ", flush=True)
        try:
            sources = preprocess_hdl(mod)
            r = run_synth(mod, sources, reference_seconds=reference_seconds)
        except (OSError, ValueError, KeyError) as error:
            r = SynthResult(mod, 0, 0, 0, 0, False, str(error))
        if r.ok:
            print(f"{r.luts} LUTs, {r.ffs} FFs")
        else:
            print(f"{r.status} ({r.error})")
        results.append(r)

    return SynthesisReport(yosys_ver, sv2v_ver, results)


def _collect(directory: Path) -> SynthesisReport:
    """Match numbered files to the same deterministic plan used by the workers."""
    count = len(list(directory.glob("*.json")))
    if count > len(MODULES):
        raise ValueError("more shard files than registered modules")
    parts = {
        directory / f"{index}.json": synthesis_shard(f"{index}/{count}")
        for index in range(1, count + 1)
    }
    report = merge_reports(parts, MODULES)
    if not report.sv2v_version.strip() and any(
        row.ok and row.module in _SV_MODULES for row in report.modules
    ):
        raise ValueError("no sv2v version for converted SystemVerilog")
    return report


def main(argv: list[str] | None = None, *, reference_seconds: float | None = None) -> int:
    """Run the requested synthesis tops and write their optional report.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Options to parse, or the process arguments when omitted.
    reference_seconds : float | None, default=None
        Idle-host budget for each module, scaled at the start of each run.

    Returns
    -------
    int
        Zero when the results satisfy the selected skip policy.
    """
    ap = argparse.ArgumentParser(description="Yosys FPGA synthesis for SC-NeuroCore HDL")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--module", choices=MODULES, help="single module to synthesise")
    selection.add_argument(
        "--shard", type=synthesis_shard, metavar="N/M", help="run partition N of M"
    )
    selection.add_argument(
        "--merge", type=Path, metavar="DIR", help="combine numbered shards 1.json through N.json"
    )
    ap.add_argument("--json", type=str, help="write results to JSON file")
    ap.add_argument("--markdown", action="store_true", help="print markdown table")
    ap.add_argument(
        "--allow-skips",
        action="store_true",
        help="allow skipped SystemVerilog modules when sv2v is missing",
    )
    args = ap.parse_args(argv)

    if args.merge is not None:
        try:
            report = _collect(args.merge)
        except (OSError, ValueError) as error:
            print(f"Invalid synthesis reports: {error}", file=sys.stderr)
            return 1
    else:
        if not shutil.which("yosys"):
            print("WARNING: yosys not found in PATH")
            print("Install: https://github.com/YosysHQ/yosys")
            return 1
        modules = [args.module] if args.module else args.shard or MODULES
        try:
            report = _run_modules(modules, reference_seconds)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Cannot run synthesis tools: {error}", file=sys.stderr)
            return 1

    if args.markdown:
        print("\n" + format_markdown(report.modules))

    if args.json:
        report.write(Path(args.json))
        print(f"\nResults written to {args.json}")

    return exit_code(report.modules, allow_skips=args.allow_skips)


if __name__ == "__main__":
    sys.exit(main())
