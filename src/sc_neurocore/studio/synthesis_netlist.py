# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio netlist resources and portable source locations

"""Count Yosys design resources and prepare the exact netlist for routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sc_neurocore.studio.synthesis_cell_costs import cell_cost


def _keep_coordinates(record: object) -> None:
    """Keep each filename and range in a merged source location without host directories."""
    if not isinstance(record, dict):
        raise ValueError("Invalid Yosys JSON record for export")
    attributes = record.get("attributes", {})
    if not isinstance(attributes, dict):
        raise ValueError("Invalid Yosys attributes for export")
    if "src" in attributes:
        source = attributes["src"]
        if not isinstance(source, str):
            raise ValueError("Invalid Yosys source location for export")
        attributes["src"] = "|".join(
            point.replace("\\", "/").rsplit("/", 1)[-1] for point in source.split("|")
        )


def _export(data: dict[str, Any], path: Path) -> None:
    """Write a new router input with portable source locations, including library modules."""
    for module in data.get("modules", {}).values():
        _keep_coordinates(module)
        for group in ("cells", "netnames", "memories"):
            objects = module.get(group, {})
            if not isinstance(objects, dict):
                raise ValueError(f"Invalid Yosys {group} for export")
            for record in objects.values():
                _keep_coordinates(record)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _accumulate_cells(
    name: str,
    cells: object,
    target: str,
    resources: dict[str, int],
    uncounted: dict[str, int],
) -> None:
    """Charge every cell to its device resources or count its unpriced type."""
    if not isinstance(cells, dict):
        raise ValueError(f"Invalid Yosys JSON payload: module '{name}.cells' must be an object")
    resources["cells"] += len(cells)
    for cell_name, cell in cells.items():
        if not isinstance(cell, dict):
            raise ValueError(
                f"Invalid Yosys JSON payload: module '{name}.cells.{cell_name}' must be an object"
            )
        cell_type = str(cell.get("type", ""))
        cost = cell_cost(target, cell_type)
        if cost is None:
            uncounted[cell_type] = uncounted.get(cell_type, 0) + 1
            continue
        for key, amount in cost.items():
            resources[key] += amount


def read_resources(
    json_path: str,
    target: str,
    *,
    require_design: bool = False,
    portable_path: Path | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Count a synthesised design's resources from Yosys JSON output.

    Only the design's own modules are read: Yosys also writes the family's
    cell library (blackbox and whitebox modules holding timing cells), which
    counted towards "cells" and "wires".

    Parameters
    ----------
    json_path : str
        The netlist Yosys wrote.
    target : str
        Target identifier, selecting the family's cell table.
    require_design : bool, default=False
        Reject empty and library-only results from a synthesis run.
    portable_path : Path | None, default=None
        When set, write the validated design with portable source locations
        to this new file. Keep the original output untouched.

    Returns
    -------
    tuple[dict[str, int], dict[str, int]]
        The counted resources, and the cells whose cost is unknown by type.

    Raises
    ------
    OSError
        Reading the input or creating the requested output failed.
    ValueError
        A level of the netlist is malformed, or a required design is missing.
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid Yosys JSON payload: expected top-level object")
    modules = data.get("modules", {})
    if not isinstance(modules, dict):
        raise ValueError("Invalid Yosys JSON payload: 'modules' must be an object")

    resources = {"luts": 0, "ffs": 0, "brams": 0, "dsps": 0, "cells": 0, "wires": 0}
    uncounted: dict[str, int] = {}

    has_design = False
    for mod_name, mod in modules.items():
        if not isinstance(mod, dict):
            raise ValueError(f"Invalid Yosys JSON payload: module '{mod_name}' must be an object")
        attributes = mod.get("attributes", {})
        if isinstance(attributes, dict) and ("blackbox" in attributes or "whitebox" in attributes):
            continue
        has_design = True
        _accumulate_cells(mod_name, mod.get("cells", {}), target, resources, uncounted)
        netnames = mod.get("netnames", {})
        if not isinstance(netnames, dict):
            raise ValueError(
                f"Invalid Yosys JSON payload: module '{mod_name}.netnames' must be an object"
            )
        resources["wires"] += len(netnames)

    if require_design and not has_design:
        raise ValueError("Yosys netlist has no design module")
    if portable_path is not None:
        _export(data, portable_path)
    return resources, uncounted
