# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — iCE40 out-of-context routing inputs

"""Describe and retain the commands and inputs of a completed iCE40 route."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

ICE40_REPLAY_ROOT = "synthesis/ice40_replay"
ICE40_REPLAY_FILES = (
    "design.v",
    "harness.v",
    "core_stub.v",
    "harness.json",
    "report.json",
)
ICE40_SYNTHESIS_FILES = ("synth_core.ys", "synth_harness.ys", "merge_harness.ys")


def synthesis_scripts(top: str) -> tuple[str, str, str]:
    """Return the core, harness and merge scripts in execution order."""
    return (
        f"read_verilog -sv design.v; synth_ice40 -top {top}; "
        "delete t:$scopeinfo; write_json design.json",
        "read_verilog -lib core_stub.v; read_verilog -sv harness.v; "
        "synth_ice40 -top sc_ooc_harness; delete t:$scopeinfo; select sc_ooc_harness; "
        "write_json -selected harness_only.json",
        "read_json design.json; read_json harness_only.json; hierarchy -top sc_ooc_harness; "
        "flatten; delete t:$scopeinfo; write_json harness.json",
    )


def router_arguments(clock_mhz: int) -> list[str]:
    """Return the arguments passed to nextpnr for the UP5K SG48 harness."""
    return [
        "--up5k",
        "--package",
        "sg48",
        "--json",
        "harness.json",
        "--freq",
        str(clock_mhz),
        "--timing-allow-fail",
        "--report",
        "report.json",
        "--asc",
        "harness.asc",
    ]


def retain_ice40_replay(
    scratch: Path, output: Path, scripts: Sequence[str], clock_mhz: int
) -> dict[str, object]:
    """Copy the measured routing inputs and return their packet-relative recipe.

    Parameters
    ----------
    scratch : Path
        The finished tool run with the original RTL, merged netlist and raw report.
    output : Path
        Directory that receives the retained files.
    scripts : Sequence[str]
        The three Yosys commands executed before routing.
    clock_mhz : int
        Clock constraint passed to nextpnr.

    Returns
    -------
    dict[str, object]
        The relative recipe, exact command arguments and per-file digests.

    Notes
    -----
    A called function raises ``FileExistsError`` if the replay destination has already been
    reserved.
    """
    payload = {name: (scratch / name).read_bytes() for name in ICE40_REPLAY_FILES}
    payload.update(
        (name, script.encode("utf-8"))
        for name, script in zip(ICE40_SYNTHESIS_FILES, scripts, strict=True)
    )
    output.mkdir(parents=True)
    for name, data in payload.items():
        (output / name).write_bytes(data)
    return {
        "root": ICE40_REPLAY_ROOT,
        "yosys_scripts": list(ICE40_SYNTHESIS_FILES),
        "router": "nextpnr-ice40",
        "arguments": router_arguments(clock_mhz),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()},
    }
