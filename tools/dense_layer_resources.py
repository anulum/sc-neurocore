# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measured FPGA resources of the dense layer behind the energy estimate

"""Measure the FPGA resources of the shipped dense layer and fit the costs of the energy estimate.

``--measure`` synthesises ``sc_dense_matrix_layer`` in several sizes with Yosys for three device
families, synthesises the blocks beside it, routes some of the layers with nextpnr and writes the
cell counts and clocks to ``benchmarks/results/dense_layer_resources.json``. It takes Yosys, sv2v,
nextpnr-ice40 and nextpnr-ecp5, and about half an hour of one processor for each family.

``--check`` needs none of them. It fits the costs again from that record and compares them with
``sc_neurocore.energy.fpga_costs``, and it compares the Verilog sources with those that were
measured.

The look-up tables of a layer grow by a fixed amount for the layer, each input, each neuron and each
weight. The amounts are the least-squares fit of the relative error over the fitted sizes. The two
largest sizes are held out: they show how far the fit carries.

Usage::

    python tools/dense_layer_resources.py --check
    python tools/dense_layer_resources.py --measure --jobs 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_neurocore.energy.fpga_costs import (
    FAMILY_COSTS,
    FFS_ENCODER,
    FFS_LAYER,
    BlockCost,
    FamilyCosts,
)
from sc_neurocore.hdl.yosys import run_yosys
from tools.host_limits import time_limit
from tools.json_sidecar import write_and_date_sidecar
from tools.yosys_synth import preprocess_hdl
from tools.yosys_synth_targets import PARAMETERS

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks" / "results" / "dense_layer_resources.json"
SCHEMA = "sc-neurocore.dense-layer-resources.v1"
LAYER = "sc_dense_matrix_layer"
HARNESS = "hdl/fixtures/dense_layer_clock_harness.v"

#: Yosys command of each device family.
SYNTHESIS = {
    "ice40": "synth_ice40 -flatten",
    "ecp5": "synth_ecp5",
    "xc7": "synth_xilinx -flatten -family xc7",
}
#: Inputs and neurons of the layers behind the fit, and of the two that only test it.
FITTED = ((1, 1), (2, 2), (4, 2), (2, 4), (4, 4), (8, 2), (8, 4), (4, 8), (16, 4))
HELD_OUT = ((16, 10), (32, 16))
#: Layers that nextpnr places and routes on the device of the estimate.
ROUTED = {"ice40": ((1, 1), (2, 2), (4, 2)), "ecp5": ((1, 1), (4, 4), (16, 10))}
ROUTERS = {
    "ice40": "nextpnr-ice40 --hx8k --package ct256 --pcf-allow-unconstrained",
    "ecp5": "nextpnr-ecp5 --85k --package CABGA756 --lpf-allow-unconstrained",
}
BLOCKS = {
    "clocked_neuron": "sc_lif_neuron",
    "event_neuron": "sc_event_neuron",
    "registers": "sc_axil_cfg",
    "event_encoder": "sc_aer_encoder",
    "event_router": "sc_aer_router",
}
#: Look-up tables whose place another cell takes. A small memory of an ECP5 lies in four of them
#: and its write port in the slice of two more, as nextpnr places it; one of a Xilinx device lies
#: in four.
IN_PLACE_OF_TABLES: dict[str, dict[str, int]] = {
    "ice40": {},
    "ecp5": {"CCU2C": 2, "TRELLIS_DPR16X4": 6},
    "xc7": {"RAM32M": 4, "RAM64M": 4},
}
_CONVERTED = ("sc_axil_cfg", "sc_aer_router")
_REFERENCE_SECONDS = 1200

Cells = Mapping[str, int]


def look_up_tables(family: str, cells: Cells) -> int:
    """Return the look-up tables that a design takes from its device.

    Parameters
    ----------
    family : str
        Device family, a key of ``SYNTHESIS``.
    cells : Cells
        Number of cells of each type after the synthesis.

    Returns
    -------
    int
        Look-up tables of every width, and those that a carry cell of an ECP5 or a small memory
        takes the place of. The carry chains of the other two families lie beside their tables.
    """
    tables = sum(n for name, n in cells.items() if re.fullmatch(r"(SB_LUT4|LUT[1-6])", name))
    return tables + sum(n * cells.get(name, 0) for name, n in IN_PLACE_OF_TABLES[family].items())


def flip_flops(cells: Cells) -> int:
    """Return the flip-flops among the cells of a design.

    Parameters
    ----------
    cells : Cells
        Number of cells of each type after the synthesis.

    Returns
    -------
    int
        Flip-flops of every kind.
    """
    return sum(n for name, n in cells.items() if re.match(r"SB_DFF|TRELLIS_FF$|FD[CPRS]", name))


def multipliers(cells: Cells) -> int:
    """Return the hardware multipliers among the cells of a design.

    Parameters
    ----------
    cells : Cells
        Number of cells of each type after the synthesis.

    Returns
    -------
    int
        Multipliers of an ECP5 or DSP slices of a Xilinx device; none on an iCE40 HX.
    """
    return cells.get("MULT18X18D", 0) + cells.get("DSP48E1", 0)


def _layers(record: Mapping[str, Any], family: str) -> dict[tuple[int, int], Cells]:
    """Return the cells of the measured layers of a family by their size."""
    return {
        (row["n_inputs"], row["n_neurons"]): row["cells"]
        for row in record["layers"]
        if row["family"] == family
    }


def fitted_costs(record: Mapping[str, Any], family: str) -> tuple[float, float, float, float]:
    """Fit the look-up tables of a layer.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.
    family : str
        Device family, a key of ``SYNTHESIS``.

    Returns
    -------
    tuple[float, float, float, float]
        Look-up tables for the layer, an input, a neuron and a weight, to one decimal.
    """
    layers = _layers(record, family)
    tables = np.array([look_up_tables(family, layers[size]) for size in FITTED], dtype=float)
    terms = np.array([[1, i, n, i * n] for i, n in FITTED], dtype=float)
    fit = np.linalg.lstsq(terms / tables[:, None], np.ones(len(tables)), rcond=None)[0]
    layer, for_input, for_neuron, for_weight = (round(float(value), 1) for value in fit)
    return layer, for_input, for_neuron, for_weight


def relative_errors(
    record: Mapping[str, Any], family: str, sizes: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], float]:
    """Compare the fit with the synthesis.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.
    family : str
        Device family, a key of ``SYNTHESIS``.
    sizes : Sequence[tuple[int, int]]
        Inputs and neurons of the layers to compare.

    Returns
    -------
    dict[tuple[int, int], float]
        Share by which the fit is above the synthesis for each size; negative when it is below.
    """
    layer, for_input, for_neuron, for_weight = fitted_costs(record, family)
    layers = _layers(record, family)
    return {
        (i, n): (layer + for_input * i + for_neuron * n + for_weight * i * n)
        / look_up_tables(family, layers[i, n])
        - 1
        for i, n in sizes
    }


def _sources() -> list[str]:
    """Return the Verilog files behind the record, relative to the repository."""
    files = {
        path.relative_to(ROOT).as_posix()
        for m in (LAYER, *BLOCKS.values())
        for path in preprocess_hdl(m)
    }
    return sorted(files | {HARNESS})


def _digests() -> dict[str, str]:
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in _sources()}


def routed_clock(
    family: str, top: str, sources: Sequence[Path], settings: Mapping[str, object], work: Path
) -> float:
    """Synthesise a design, place and route it with nextpnr, and return the clock it reaches.

    Parameters
    ----------
    family : str
        Device family, a key of ``ROUTERS``.
    top : str
        Name of the outermost module.
    sources : Sequence[Path]
        Its Verilog files.
    settings : Mapping[str, object]
        Parameters of the outermost module that differ from their defaults.
    work : Path
        Folder for the netlist.

    Returns
    -------
    float
        Megahertz for the only clock of the design, after the routing.
    """
    synthesise(family, top, sources, settings, work)
    router = [*ROUTERS[family].split(), "--json", "netlist.json", "--seed", "1"]
    report = _run([*router, "--timing-allow-fail"], work)
    return float(re.findall(r"Max frequency for clock[^:]*: ([0-9.]+) MHz", report)[-1])


def _run(command: Sequence[str], work: Path) -> str:
    """Return both streams from a tool and end the measurement if it fails."""
    if command[0] == "yosys":
        result = run_yosys(command, cwd=work, timeout=time_limit(_REFERENCE_SECONDS))
    else:
        result = _run_support_tool(command, work)
    if result.returncode:
        detail = (result.stderr or result.stdout)[-600:]
        raise SystemExit(f"{' '.join(command)[:200]} failed:\n{detail}")
    return result.stdout + result.stderr


def _run_support_tool(command: Sequence[str], work: Path) -> subprocess.CompletedProcess[str]:
    """Run a converter or router with its intermediate files in the work directory."""
    with subprocess.Popen(
        command,
        cwd=work,
        env={**os.environ, "TMPDIR": str(work)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, errors = process.communicate(timeout=time_limit(_REFERENCE_SECONDS))
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
    return subprocess.CompletedProcess(command, process.returncode, output, errors)


def synthesise(
    family: str, top: str, sources: Sequence[Path], settings: Mapping[str, object], work: Path
) -> dict[str, int]:
    """Synthesise a design with Yosys and leave its netlist in a folder.

    Parameters
    ----------
    family : str
        Device family, a key of ``SYNTHESIS``.
    top : str
        Name of the outermost module.
    sources : Sequence[Path]
        Its Verilog files.
    settings : Mapping[str, object]
        Parameters of the outermost module that differ from their defaults.
    work : Path
        Folder for the netlist, ``netlist.json``.

    Returns
    -------
    dict[str, int]
        Number of cells of each type, in the order of their names.
    """
    script = [f'read_verilog -sv "{source}"' for source in sources]
    if settings:
        changes = " ".join(f"-set {name} {value}" for name, value in settings.items())
        script.append(f"chparam {changes} {top}")
    script += [
        f"{SYNTHESIS[family]} -top {top}",
        "tee -q -o s stat -json",
        "delete t:$scopeinfo",  # notes on the source, which an older nextpnr cannot place
        "write_json netlist.json",
    ]
    _run(["yosys", "-q", "-p", "; ".join(script)], work)
    cells = json.loads((work / "s").read_text(encoding="utf-8"))["design"]["num_cells_by_type"]
    return {str(name): int(count) for name, count in sorted(cells.items())}


def _measured_layer(family: str, size: tuple[int, int]) -> dict[str, object]:
    settings = {"N_INPUTS": size[0], "N_NEURONS": size[1]}
    with tempfile.TemporaryDirectory(prefix="dense_layer_") as folder:
        cells = synthesise(family, LAYER, preprocess_hdl(LAYER), settings, Path(folder))
    return {"family": family, "n_inputs": size[0], "n_neurons": size[1], "cells": cells}


def _measured_block(family: str, module: str) -> dict[str, object]:
    settings = PARAMETERS.get(module, {})
    with tempfile.TemporaryDirectory(prefix="dense_block_") as folder:
        work, sources = Path(folder), preprocess_hdl(module)
        if module in _CONVERTED:
            _run(["sv2v", *map(str, sources), "-w", str(work / "converted.v")], work)
            sources = [work / "converted.v"]
        cells = synthesise(family, module, sources, settings, work)
    return {"family": family, "module": module, "parameters": settings, "cells": cells}


def _measured_clock(family: str, size: tuple[int, int]) -> dict[str, object]:
    """Route a layer whose inputs come from registers, and return the clock it reaches."""
    settings = {"N_INPUTS": size[0], "N_NEURONS": size[1]}
    with tempfile.TemporaryDirectory(prefix="dense_clock_") as folder:
        sources = [*preprocess_hdl(LAYER), ROOT / HARNESS]
        clock = routed_clock(family, "dense_layer_clock_harness", sources, settings, Path(folder))
    return {"family": family, "n_inputs": size[0], "n_neurons": size[1], "clock_mhz": clock}


def versions(*tools: str) -> dict[str, str]:
    """Ask tools for their versions.

    Parameters
    ----------
    *tools : str
        Names among ``yosys``, ``sv2v``, ``nextpnr-ice40`` and ``nextpnr-ecp5``.

    Returns
    -------
    dict[str, str]
        What each tool answers.
    """
    asked = {
        "yosys": ["yosys", "-V"],
        "sv2v": ["sv2v", "--version"],
        "nextpnr-ice40": ["nextpnr-ice40", "--version"],
        "nextpnr-ecp5": ["nextpnr-ecp5", "--version"],
    }
    return {name: _run(asked[name], ROOT).strip() for name in tools}


def measure(jobs: int) -> dict[str, object]:
    """Run every synthesis and every routing of the record.

    Parameters
    ----------
    jobs : int
        How many tools may run at the same time.

    Returns
    -------
    dict[str, object]
        The record.
    """
    with ThreadPoolExecutor(jobs) as pool:
        # The largest layers first: the short runs then fill the processors beside them.
        layers = [
            pool.submit(_measured_layer, family, size)
            for size in reversed((*FITTED, *HELD_OUT))
            for family in SYNTHESIS
        ]
        blocks = [
            pool.submit(_measured_block, family, module)
            for module in BLOCKS.values()
            for family in SYNTHESIS
        ]
        clocks = [
            pool.submit(_measured_clock, family, size)
            for family, sizes in ROUTED.items()
            for size in sizes
        ]
        return {
            "schema_version": SCHEMA,
            "measured": datetime.now(UTC).date().isoformat(),
            "toolchain": versions("yosys", "sv2v", "nextpnr-ice40", "nextpnr-ecp5"),
            "synthesis": SYNTHESIS,
            "routing": ROUTERS,
            "sources": _digests(),
            "layers": [task.result() for task in layers],
            "blocks": [task.result() for task in blocks],
            "clocks": [task.result() for task in clocks],
        }


def fastest_clock(record: Mapping[str, Any], family: str) -> float | None:
    """Return the highest clock that a routed design of a family reached.

    Parameters
    ----------
    record : Mapping[str, Any]
        A measured record with ``clocks``.
    family : str
        Device family, a key of ``SYNTHESIS``.

    Returns
    -------
    float | None
        Megahertz; None for a family that was not routed.
    """
    return max((r["clock_mhz"] for r in record["clocks"] if r["family"] == family), default=None)


def measured_costs(record: Mapping[str, Any], family: str) -> FamilyCosts:
    """Return the costs of a family as the estimate needs them.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.
    family : str
        Device family, a key of ``SYNTHESIS``.

    Returns
    -------
    FamilyCosts
        The fit of the layer, its multipliers and the cost of each block.
    """
    cells = {row["module"]: row["cells"] for row in record["blocks"] if row["family"] == family}
    layer, for_input, for_neuron, for_weight = fitted_costs(record, family)
    return FamilyCosts(
        luts_layer=layer,
        luts_input=for_input,
        luts_neuron=for_neuron,
        luts_weight=for_weight,
        multipliers_neuron=multipliers(_layers(record, family)[1, 1]),
        clock_mhz=fastest_clock(record, family),
        **{
            name: BlockCost(
                look_up_tables(family, cells[module]),
                flip_flops(cells[module]),
                multipliers(cells[module]),
            )
            for name, module in BLOCKS.items()
        },
    )


def problems(record: Mapping[str, Any]) -> list[str]:
    """Compare a record with the sources and with the costs of the estimate.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.

    Returns
    -------
    list[str]
        One sentence for each difference; empty when the estimate follows from the record.
    """
    found = [
        f"{name} is not the file that was measured"
        for name, digest in _digests().items()
        if record["sources"].get(name) != digest
    ]
    for family in SYNTHESIS:
        stated, measured = FAMILY_COSTS[family], measured_costs(record, family)
        found += [
            f"{family}, {field.name}: {getattr(stated, field.name)} in the estimate, "
            f"{getattr(measured, field.name)} in the record"
            for field in fields(FamilyCosts)
            if getattr(stated, field.name) != getattr(measured, field.name)
        ]
        found += [
            f"{family}, {i} by {n}: the estimate does not have its {what}"
            for (i, n), cells in _layers(record, family).items()
            for what, holds in (
                (
                    "flip-flops",
                    flip_flops(cells)
                    == FFS_LAYER + FFS_ENCODER * (i + i * n) + stated.clocked_neuron.ffs * n,
                ),
                ("multipliers", multipliers(cells) == stated.multipliers_neuron * n),
            )
            if not holds
        ]
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Measure or check the costs of the energy estimate.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Arguments of the command line; those of the process by default.

    Returns
    -------
    int
        0, or 1 when the estimate does not follow from the record.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="fit the record again and compare")
    action.add_argument("--measure", action="store_true", help="run the tools and write the record")
    parser.add_argument("--jobs", type=int, default=1, help="tools that run at the same time")
    arguments = parser.parse_args(argv)
    if arguments.measure:
        write_and_date_sidecar(RECORD, json.dumps(measure(arguments.jobs), indent=1) + "\n")
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    for family in SYNTHESIS:
        for kind, sizes in (("fitted", FITTED), ("held out", HELD_OUT)):
            errors = relative_errors(record, family, sizes)
            worst = max(errors, key=lambda size: abs(errors[size]))
            print(f"{family}, {kind}: at most {errors[worst]:+.1%}, for {worst[0]} by {worst[1]}")
    found = problems(record)
    print("\n".join(found) or "the estimate follows from the record")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
