# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measurement behind the area estimate of folded networks

"""Measure the FPGA resources of folded networks and fit the costs of their estimate.

``--measure`` compiles networks of two populations with ``compile_network_to_fpga``, synthesises
them with Yosys for three device families, routes some of them with nextpnr and writes the cell
counts and clocks to ``benchmarks/results/folded_network_resources.json``. The weights are uniform
random numbers, so that a synthesis cannot shorten their tables. It takes Yosys, nextpnr-ice40 and
nextpnr-ecp5, and some hours of one processor.

``--check`` needs no tool. It fits the costs again from that record and compares them with
``sc_neurocore.energy.fpga_costs``, and it compares the circuits, without their comments, with
those that were measured.

The look-up tables grow by a fixed amount for the network, each source column that a multiplier
serves, each spiking source column and each word of the weights. The amounts are the least-squares
fit of the relative error over the fitted networks. The others are held out: they show how far the
fit carries. On a device without multipliers the products are counted beside the fit. One product is
synthesised alone for several widths of its words.

``--keep`` names a folder for the result of each finished run. A measurement that was interrupted
goes on from there with the same folder.

Usage::

    python tools/folded_network_resources.py --check
    python tools/folded_network_resources.py --measure --jobs 3 --keep DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_neurocore.energy.fpga_costs import FOLDED_COSTS, FoldedCosts
from sc_neurocore.nir_bridge import compile_network_to_fpga
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec
from tools.dense_layer_resources import (
    ROUTERS,
    SYNTHESIS,
    Cells,
    fastest_clock,
    look_up_tables,
    multipliers,
    routed_clock,
    synthesise,
    versions,
)
from tools.json_sidecar import write_and_date_sidecar

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks" / "results" / "folded_network_resources.json"
SCHEMA = "sc-neurocore.folded-network-resources.v1"
TOP = "sc_nir_network"

#: External inputs, neurons of the first and neurons of the second population.
Size = tuple[int, int, int]
_SMALL: tuple[Size, ...] = (
    (1, 4, 2),
    (2, 4, 3),
    (4, 4, 8),
    (2, 8, 8),
    (8, 8, 4),
    (4, 16, 16),
    (1, 16, 32),
    (2, 32, 8),
)
#: The networks of the fit. An iCE40 gets none of the three largest, here and below: its products
#: are look-up tables, Yosys takes more than half an hour for each of these networks, and no such
#: device could hold the result.
FITTED: dict[str, tuple[Size, ...]] = {
    "ice40": _SMALL,
    "ecp5": (*_SMALL, (6, 24, 12)),
    "xc7": (*_SMALL, (6, 24, 12)),
}
#: Networks that the fit does not see.
HELD_OUT: dict[str, tuple[Size, ...]] = {
    "ice40": ((3, 12, 12),),
    "ecp5": ((3, 12, 12), (2, 64, 10), (8, 32, 16)),
    "xc7": ((3, 12, 12), (2, 64, 10), (8, 32, 16)),
}

#: Networks that nextpnr places and routes on the device of the estimate.
ROUTED: dict[str, tuple[Size, ...]] = {
    "ice40": ((1, 4, 2), (2, 4, 3)),
    "ecp5": ((1, 4, 2), (2, 4, 3), (4, 16, 16)),
}

#: One signed product of two words.
PRODUCT = """module signed_product #(parameter integer WIDTH = 16) (
    input signed [WIDTH-1:0] a, input signed [WIDTH-1:0] b, output signed [2*WIDTH-1:0] p);
  assign p = a * b;
endmodule
"""
WIDTHS = (8, 12, 16, 24)
#: Widths of the signed words that a multiplier of an ECP5 and of a 7-series device takes.
MULTIPLIER_INPUTS = {"ice40": None, "ecp5": (18, 18), "xc7": (25, 18)}


def network(size: Size) -> NeuronGraph:
    """Return a network with two populations of leaky integrate-and-fire neurons.

    Parameters
    ----------
    size : Size
        External inputs, neurons of the first and neurons of the second population.

    Returns
    -------
    NeuronGraph
        The network. Its weights follow from its size.
    """
    external, first, second = size
    rng = np.random.default_rng(size)
    populations = [
        NeuronSpec(name=name, neuron_type="lif", n_neurons=neurons, params={}, dt=1.0)
        for name, neurons in (("first", first), ("second", second))
    ]
    connections = [
        ConnectionSpec(src="stim", dst="first", weights=rng.uniform(-1, 1, (first, external))),
        ConnectionSpec(src="first", dst="second", weights=rng.uniform(-1, 1, (second, first))),
    ]
    return NeuronGraph(populations, connections, input_pop="stim", output_pop="second", dt=1.0)


def circuit(size: Size) -> str:
    """Compile a network and return the Verilog of its folded circuit.

    Parameters
    ----------
    size : Size
        External inputs, neurons of the first and neurons of the second population.

    Returns
    -------
    str
        The network and its processing element.
    """
    compiled = compile_network_to_fpga(network(size), interconnect="folded")
    return compiled.top_module + "\n" + compiled.neuron_modules["lif_pe"]


def _digest(size: Size) -> str:
    """Digest the lines that a synthesis reads: a comment also names settings without effect."""
    code = [line for line in circuit(size).split("\n") if not line.lstrip().startswith("//")]
    return hashlib.sha256("\n".join(code).encode()).hexdigest()


def _networks(record: Mapping[str, Any], family: str) -> dict[Size, Cells]:
    """Return the cells of the measured networks of a family by their size."""
    return {tuple(r["size"]): r["cells"] for r in record["networks"] if r["family"] == family}


def _terms(size: Size) -> list[int]:
    """Return what the estimate counts: the network, both kinds of columns and the weights."""
    external, first, second = size
    return [1, external, first, first * external + second * first]


def _product(record: Mapping[str, Any], family: str, width: int) -> Cells:
    """Return the cells of one product of a family."""
    rows: list[dict[str, Any]] = record["products"]
    cells: Cells = next(r["cells"] for r in rows if (r["family"], r["width"]) == (family, width))
    return cells


def fitted_costs(record: Mapping[str, Any], family: str) -> FoldedCosts:
    """Fit the look-up tables of a folded network.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.
    family : str
        Device family, a key of ``SYNTHESIS``.

    Returns
    -------
    FoldedCosts
        Look-up tables to one decimal. None is below zero.
    """
    networks = _networks(record, family)
    sizes = FITTED[family]
    tables = np.array([look_up_tables(family, networks[size]) for size in sizes], dtype=float)
    product = look_up_tables(family, _product(record, family, 16))
    products = np.array([product * external for external, _, _ in sizes], dtype=float)
    terms = np.array([_terms(size) for size in sizes], dtype=float)
    fit, _ = nnls(terms / tables[:, None], 1 - products / tables)
    network, multiplied, spiking, weight = (round(float(value), 1) for value in fit)
    return FoldedCosts(
        network,
        multiplied,
        spiking,
        weight,
        product,
        MULTIPLIER_INPUTS[family],
        fastest_clock(record, family),
    )


def relative_errors(
    record: Mapping[str, Any], family: str, sizes: Sequence[Size]
) -> dict[Size, float]:
    """Compare the fit with the synthesis.

    Parameters
    ----------
    record : Mapping[str, Any]
        The measured record.
    family : str
        Device family, a key of ``SYNTHESIS``.
    sizes : Sequence[Size]
        The networks to compare.

    Returns
    -------
    dict[Size, float]
        Share by which the fit is above the synthesis for each network; negative when it is below.
    """
    costs, networks = fitted_costs(record, family), _networks(record, family)
    each = (costs.network, costs.multiplied_column, costs.spiking_column, costs.weight)
    fitted = {
        size: sum(cost * count for cost, count in zip(each, _terms(size), strict=True))
        for size in sizes
    }
    return {
        size: (tables + costs.product * size[0]) / look_up_tables(family, networks[size]) - 1
        for size, tables in fitted.items()
    }


def _measured_network(family: str, size: Size) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="folded_network_") as folder:
        source = Path(folder) / "network.v"
        source.write_text(circuit(size), encoding="utf-8")
        cells = synthesise(family, TOP, [source], {}, Path(folder))
    return {"family": family, "size": list(size), "cells": cells}


def _measured_clock(family: str, size: Size) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="folded_clock_") as folder:
        source = Path(folder) / "network.v"
        source.write_text(circuit(size), encoding="utf-8")
        clock = routed_clock(family, TOP, [source], {}, Path(folder))
    return {"family": family, "size": list(size), "clock_mhz": clock}


def _measured_product(family: str, width: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="product_") as folder:
        source = Path(folder) / "product.v"
        source.write_text(PRODUCT, encoding="utf-8")
        cells = synthesise(family, "signed_product", [source], {"WIDTH": width}, Path(folder))
    return {"family": family, "width": width, "cells": cells}


def finished_once(
    keep: Path, run: Callable[..., dict[str, object]], *what: object, of: str
) -> dict[str, object]:
    """Run one measurement, unless its result for the same design is in a folder.

    Parameters
    ----------
    keep : Path
        Folder of the finished runs.
    run : Callable[..., dict[str, object]]
        The measurement.
    *what : object
        Its arguments.
    of : str
        Verilog of the design.

    Returns
    -------
    dict[str, object]
        The result, as it stands in the folder.
    """
    design = hashlib.sha256(f"{SYNTHESIS} {ROUTERS} {what} {of}".encode()).hexdigest()
    path = keep / f"{run.__name__.strip('_')}-{design[:16]}.json"
    if not path.exists():
        path.write_text(json.dumps(run(*what)), encoding="utf-8")
    row: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return row


def measure(jobs: int, keep: Path) -> dict[str, object]:
    """Run every synthesis of the record.

    Parameters
    ----------
    jobs : int
        How many syntheses may run at the same time.
    keep : Path
        Folder of the finished runs. The result of a run that is there is taken from it.

    Returns
    -------
    dict[str, object]
        The record.
    """
    # The networks of a family, the largest first: the short runs then fill the processors.
    pairs = [(family, size) for family in SYNTHESIS for size in FITTED[family] + HELD_OUT[family]]
    pairs.sort(key=lambda pair: -_terms(pair[1])[-1])
    sizes = list(dict.fromkeys(size for _, size in pairs))
    with ThreadPoolExecutor(jobs) as pool:
        networks = [
            pool.submit(finished_once, keep, _measured_network, family, size, of=circuit(size))
            for family, size in pairs
        ]
        products = [
            pool.submit(finished_once, keep, _measured_product, family, width, of=PRODUCT)
            for family in SYNTHESIS
            for width in WIDTHS
        ]
        clocks = [
            pool.submit(finished_once, keep, _measured_clock, family, size, of=circuit(size))
            for family, routed in ROUTED.items()
            for size in routed
        ]
        return {
            "schema_version": SCHEMA,
            "measured": datetime.now(UTC).date().isoformat(),
            "toolchain": versions("yosys", "nextpnr-ice40", "nextpnr-ecp5"),
            "synthesis": SYNTHESIS,
            "routing": ROUTERS,
            "circuits": [{"size": list(size), "sha256": _digest(size)} for size in sizes],
            "networks": [task.result() for task in networks],
            "products": [task.result() for task in products],
            "clocks": [task.result() for task in clocks],
        }


def problems(record: Mapping[str, Any]) -> list[str]:
    """Compare a record with the circuits of today and with the costs of the estimate.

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
        f"the circuit of {row['size']} is not the one that was measured"
        for row in record["circuits"]
        if row["sha256"] != _digest(tuple(row["size"]))
    ]
    for family in SYNTHESIS:
        stated, measured = FOLDED_COSTS[family], fitted_costs(record, family)
        if stated != measured:
            found.append(f"{family}: {stated} in the estimate, {measured} in the record")
        found += [
            f"{family}, a product of {width} bits: the estimate does not have its multipliers"
            for width in WIDTHS
            if multipliers(_product(record, family, width)) != stated.multipliers(width)
        ]
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Measure or check the costs of the estimate for folded networks.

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
    action.add_argument("--measure", action="store_true", help="run Yosys and write the record")
    parser.add_argument("--jobs", type=int, default=1, help="syntheses that run at the same time")
    parser.add_argument("--keep", type=Path, help="folder for the results of finished runs")
    arguments = parser.parse_args(argv)
    if arguments.measure:
        with tempfile.TemporaryDirectory(prefix="folded_results_") as folder:
            keep: Path = arguments.keep or Path(folder)
            keep.mkdir(parents=True, exist_ok=True)
            record = measure(arguments.jobs, keep)
        write_and_date_sidecar(RECORD, json.dumps(record, indent=1) + "\n")
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    for family in SYNTHESIS:
        for kind, sizes in (("fitted", FITTED[family]), ("held out", HELD_OUT[family])):
            errors = relative_errors(record, family, sizes)
            worst = max(errors, key=lambda size: abs(errors[size]))
            print(f"{family}, {kind}: at most {errors[worst]:+.1%}, for {worst}")
    found = problems(record)
    print("\n".join(found) or "the estimate follows from the record")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
