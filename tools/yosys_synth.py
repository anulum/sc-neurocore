# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys FPGA Synthesis Runner

"""Run FPGA synthesis and read native resource counts.

Invokes Yosys on each SC-NeuroCore HDL module and parses LUT/FF/BRAM counts.

When ``sv2v`` is on PATH, SystemVerilog sources (unpacked-array ports) are
preprocessed to plain Verilog first.  Without sv2v the five SV-dependent
modules are skipped.

Usage::

    python tools/yosys_synth.py                     # all modules
    python tools/yosys_synth.py --module sc_lif_neuron
    python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json
    python tools/yosys_synth.py --allow-skips       # CI artifact mode
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit

REFERENCE_SECONDS = 120

MODULES = [
    "sc_bitstream_encoder",
    "sc_lif_neuron",
    "sc_bitstream_synapse",
    "sc_dotproduct_to_current",
    "sc_firing_rate_bank",
    "sc_axil_cfg",
    "sc_dense_layer_core",
    "sc_dense_layer_top",
    "sc_dense_matrix_layer",
    "sc_neurocore_top",
]

# Yosys cannot parse SV unpacked-array ports (issue #2717, open since 2021).
# These modules are skipped when sv2v is not available.
_SV_MODULES = frozenset(
    {
        "sc_axil_cfg",
        "sc_firing_rate_bank",
        "sc_dense_layer_core",
        "sc_dense_layer_top",
        "sc_neurocore_top",
    }
)

_DENSE_PRIMITIVES = (
    "sc_bitstream_encoder",
    "sc_bitstream_synapse",
    "sc_dotproduct_to_current",
    "sc_lif_neuron",
)

# Every synthesis top receives only its transitive HDL dependencies. Feeding
# every repository HDL file to every top makes synth_xilinx flatten unrelated
# designs and can exhaust the per-module timeout before producing any resource
# evidence.
_MODULE_SOURCE_STEMS = {
    "sc_bitstream_encoder": ("sc_bitstream_encoder",),
    "sc_lif_neuron": ("sc_lif_neuron",),
    "sc_bitstream_synapse": ("sc_bitstream_synapse",),
    "sc_dotproduct_to_current": ("sc_dotproduct_to_current",),
    "sc_firing_rate_bank": ("sc_firing_rate_bank",),
    "sc_axil_cfg": ("sc_axil_cfg",),
    "sc_dense_layer_core": (*_DENSE_PRIMITIVES, "sc_dense_layer_core"),
    "sc_dense_layer_top": (*_DENSE_PRIMITIVES, "sc_dense_layer_top"),
    "sc_dense_matrix_layer": (*_DENSE_PRIMITIVES, "sc_dense_matrix_layer"),
    "sc_neurocore_top": (
        *_DENSE_PRIMITIVES,
        "sc_axil_cfg",
        "sc_dense_layer_core",
        "sc_firing_rate_bank",
        "sc_neurocore_top",
    ),
}

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class SynthResult:
    """Measured FPGA resources and native synthesis completion for one top."""

    module: str
    luts: int
    ffs: int
    bram: int
    dsp: int
    ok: bool
    error: str = ""


class SynthTimeout(SynthResult):
    """A started synthesis that exhausted its time limit."""


def parse_stat_output(text: str) -> dict[str, int]:
    """Extract resources from the last Yosys statistics block.

    Yosys prints intermediate stats during synth_xilinx; only the final
    block (from the explicit ``stat`` command) is authoritative.
    Accept both the cell-first table in Yosys 0.33 and the count-first table
    in the official Yosys 0.70 release.

    Parameters
    ----------
    text : str
        Native Yosys standard output containing intermediate and final tables.

    Returns
    -------
    dict[str, int]
        LUT, flip-flop, block-RAM and DSP totals from the final table.
    """
    blocks = text.split("Printing statistics.")
    if len(blocks) < 2:
        return {"luts": 0, "ffs": 0, "bram": 0, "dsp": 0}
    last_block = blocks[-1]

    counts: dict[str, int] = {"luts": 0, "ffs": 0, "bram": 0, "dsp": 0}
    for line in last_block.splitlines():
        m = re.match(r"\s*(?P<cell>\S+)\s+(?P<count>\d+)\s*$", line)
        if m is None:
            m = re.match(r"\s*(?P<count>\d+)\s+(?P<cell>\S+)\s*$", line)
        if not m:
            continue
        cell, n = m.group("cell"), int(m.group("count"))
        if cell in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"):
            counts["luts"] += n
        elif cell in ("FDRE", "FDSE", "FDCE", "FDPE"):
            counts["ffs"] += n
        elif cell.startswith("RAMB"):
            counts["bram"] += n
        elif cell.startswith("DSP48"):
            counts["dsp"] += n

    return counts


def preprocess_hdl(module: str) -> list[Path]:
    """Collect one top's dependency closure and preprocess SV when required."""
    hdl_dir = REPO_ROOT / "hdl"
    try:
        source_stems = _MODULE_SOURCE_STEMS[module]
    except KeyError as exc:
        raise ValueError(f"no HDL dependency closure registered for {module}") from exc
    sources = [hdl_dir / f"{stem}.v" for stem in source_stems]
    missing = [source for source in sources if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"missing HDL source(s): {', '.join(map(str, missing))}")

    sv2v = shutil.which("sv2v")
    if sv2v and module in _SV_MODULES:
        converted = Path(tempfile.mkdtemp(prefix=f"yosys_{module}_")) / f"{module}.v"
        result = subprocess.run(
            [sv2v, *[str(source) for source in sources], "-w", str(converted)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"  sv2v: {module} preprocessed {len(sources)} file(s) -> {converted.name}")
            return [converted]
        print(f"  sv2v failed ({result.stderr[:200]}), falling back to filtered sources")

    return sources


def _build_yosys_commands(module: str, sources: list[Path]) -> str:
    """Generate inline Yosys commands.

    The SYNTHESIS define excludes simulation-only initialisers. Designs
    requiring trained weights need a synthesis-visible source for them.
    """
    cmds = [f"read_verilog -DSYNTHESIS {f}" for f in sources]
    cmds.append(f"synth_xilinx -top {module} -flatten")
    cmds.append("stat")
    return "; ".join(cmds)


def run_synth(
    module: str, sources: list[Path], *, reference_seconds: float = REFERENCE_SECONDS
) -> SynthResult:
    """Synthesize a source closure and preserve native failure details.

    Parameters
    ----------
    module : str
        Top-level HDL module to synthesize for Xilinx 7-series.
    sources : list[Path]
        Ordered HDL dependency closure for the requested top.
    reference_seconds : float, default=REFERENCE_SECONDS
        Time allowed on an idle host before scaling for current load.

    Returns
    -------
    SynthResult
        Final resource counts, or the native failure and timeout reason.
    """
    yosys_cmds = _build_yosys_commands(module, sources)
    try:
        result = subprocess.run(
            ["yosys", "-p", yosys_cmds],
            capture_output=True,
            text=True,
            timeout=time_limit(reference_seconds),
            cwd=str(REPO_ROOT),
            check=True,
        )
    except FileNotFoundError:
        return SynthResult(module, 0, 0, 0, 0, False, "yosys not found in PATH")
    except subprocess.TimeoutExpired as exc:
        return SynthTimeout(module, 0, 0, 0, 0, False, f"synthesis timed out ({exc.timeout:g}s)")
    except subprocess.CalledProcessError as e:
        err = e.stderr[:500] if e.stderr else "unknown error"
        return SynthResult(module, 0, 0, 0, 0, False, err)

    counts = parse_stat_output(result.stdout)
    return SynthResult(
        module=module,
        luts=counts["luts"],
        ffs=counts["ffs"],
        bram=counts["bram"],
        dsp=counts["dsp"],
        ok=True,
    )


def exit_code(results: list[SynthResult], *, allow_skips: bool) -> int:
    """Require measured evidence and reject every timeout.

    Parameters
    ----------
    results : list[SynthResult]
        Results for all selected modules.
    allow_skips : bool
        Accept a partial report when some modules were skipped.

    Returns
    -------
    int
        One for missing evidence, a timeout or a disallowed skip, otherwise zero.
    """
    if not any(row.ok for row in results) or any(isinstance(row, SynthTimeout) for row in results):
        return 1
    return 0 if allow_skips or all(row.ok for row in results) else 1


def format_markdown(results: list[SynthResult]) -> str:
    """Format resource counts and native failures as a Markdown table.

    Parameters
    ----------
    results : list[SynthResult]
        Ordered synthesis results, including any failed module.

    Returns
    -------
    str
        Table retaining each module's counts and completion status.
    """
    lines = [
        "| Module | LUTs | FFs | BRAM | DSP | Status |",
        "|--------|-----:|----:|-----:|----:|--------|",
    ]
    for r in results:
        failure = "TIMEOUT" if isinstance(r, SynthTimeout) else "SKIP"
        status = "OK" if r.ok else f"{failure}: {r.error}"
        lines.append(f"| `{r.module}` | {r.luts} | {r.ffs} | {r.bram} | {r.dsp} | {status} |")
    return "\n".join(lines)


def main(*, reference_seconds: float = REFERENCE_SECONDS) -> int:
    """Run the requested synthesis tops and write their optional report.

    Parameters
    ----------
    reference_seconds : float, default=REFERENCE_SECONDS
        Idle-host budget for each module, scaled at the start of each run.

    Returns
    -------
    int
        Zero when the results satisfy the selected skip policy.
    """
    ap = argparse.ArgumentParser(description="Yosys FPGA synthesis for SC-NeuroCore HDL")
    ap.add_argument("--module", type=str, help="single module to synthesize")
    ap.add_argument("--json", type=str, help="write results to JSON file")
    ap.add_argument("--markdown", action="store_true", help="print markdown table")
    ap.add_argument(
        "--allow-skips",
        action="store_true",
        help="accept partial synthesis results unless a module timed out",
    )
    args = ap.parse_args()

    if not shutil.which("yosys"):
        print("WARNING: yosys not found in PATH")
        print("Install: https://github.com/YosysHQ/yosys")
        return 1

    has_sv2v = shutil.which("sv2v") is not None
    modules = [args.module] if args.module else MODULES

    results: list[SynthResult] = []
    for mod in modules:
        if not has_sv2v and mod in _SV_MODULES:
            print(f"  Synthesizing {mod}... SKIP (needs sv2v)")
            results.append(SynthResult(mod, 0, 0, 0, 0, False, "needs sv2v for SV features"))
            continue
        print(f"  Synthesizing {mod}...", end=" ", flush=True)
        sources = preprocess_hdl(mod)
        r = run_synth(mod, sources, reference_seconds=reference_seconds)
        if r.ok:
            print(f"{r.luts} LUTs, {r.ffs} FFs")
        elif isinstance(r, SynthTimeout):
            print(f"TIMEOUT ({r.error})")
        else:
            print(f"SKIP ({r.error})")
        results.append(r)

    if args.markdown:
        print("\n" + format_markdown(results))

    if args.json:
        yosys_ver = subprocess.run(["yosys", "-V"], capture_output=True, text=True).stdout.strip()
        sv2v_ver = ""
        if has_sv2v:
            sv2v_ver = subprocess.run(
                ["sv2v", "--version"], capture_output=True, text=True
            ).stdout.strip()
        payload = {
            "tool": "yosys",
            "yosys_version": yosys_ver,
            "sv2v_version": sv2v_ver,
            "target": "Xilinx 7-series (synth_xilinx -flatten)",
            "modules": [asdict(r) for r in results],
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nResults written to {args.json}")

    return exit_code(results, allow_skips=args.allow_skips)


if __name__ == "__main__":
    sys.exit(main())
