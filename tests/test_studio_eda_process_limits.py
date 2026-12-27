# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio EDA process-limit contracts

"""Contract tests for Studio EDA child-process resource ceilings."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.synthesis import EdaProcessLimits, run_pnr, run_synthesis

_SOURCE = (
    "module top(input wire clk, input wire a, output reg y);\n"
    "  always @(posedge clk) y <= ~a;\n"
    "endmodule\n"
)


def _written(folder: Path) -> Path:
    """Write the small registered design as ``top.v`` and return its folder."""
    (folder / "top.v").write_text(_SOURCE, encoding="utf-8")
    return folder


def test_eda_process_limits_reject_non_positive_values() -> None:
    """Configured EDA process ceilings must be positive when present."""
    with pytest.raises(ValueError, match="CPU limit"):
        EdaProcessLimits(cpu_seconds=0)
    with pytest.raises(ValueError, match="memory limit"):
        EdaProcessLimits(address_space_bytes=0)


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("yosys") is None,
    reason="needs POSIX process limits and Yosys",
)
def test_run_synthesis_applies_the_configured_limits_to_the_real_yosys() -> None:
    """The configured address-space ceiling reaches the Yosys process.

    The same small design synthesises with no limits and with a generous CPU
    ceiling. With a 16 MiB address-space ceiling the real Yosys cannot load its
    libraries, so synthesis fails and reports no resources: the ceiling was
    applied to the child process and not to this one.
    """
    source = _SOURCE
    assert run_synthesis(source, "ice40")["success"] is True
    generous = EdaProcessLimits(cpu_seconds=60.0)
    assert run_synthesis(source, "ice40", process_limits=generous)["success"] is True
    tight = EdaProcessLimits(address_space_bytes=16 * 1024 * 1024)
    limited = run_synthesis(source, "ice40", process_limits=tight)
    assert limited["success"] is False
    assert "resources" not in limited


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs POSIX process limits, Yosys and nextpnr-ice40",
)
def test_run_pnr_applies_the_configured_limits_to_the_real_router(tmp_path: Path) -> None:
    """The configured address-space ceiling reaches the router process.

    A real iCE40 netlist routes with no limits and with a generous CPU ceiling.
    With a 64 MiB address-space ceiling the real router cannot load its device
    database, so the route fails and leaves no routed design: the ceiling was
    applied to the child process and not to this one.
    """
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=_written(tmp_path),
        check=True,
        capture_output=True,
    )
    netlist = str(tmp_path / "design.json")
    folders = {name: tmp_path / name for name in ("open", "cpu", "memory")}
    for folder in folders.values():
        folder.mkdir()
    assert run_pnr(netlist, "ice40", output_dir=folders["open"])["success"] is True
    generous = EdaProcessLimits(cpu_seconds=60.0)
    assert run_pnr(netlist, "ice40", process_limits=generous, output_dir=folders["cpu"])["success"]
    tight = EdaProcessLimits(address_space_bytes=64 * 1024 * 1024)
    limited = run_pnr(netlist, "ice40", process_limits=tight, output_dir=folders["memory"])
    assert limited["success"] is False
    assert not (folders["memory"] / "design.asc").exists()


_GIB = 1 << 30
_ROUTE_BELOW_HARD_CEILINGS = """
import json, resource, sys
from sc_neurocore.studio.synthesis import EdaProcessLimits, run_pnr
netlist, ceilings, limits = sys.argv[1], *map(json.loads, sys.argv[2:])
for name, ceiling in ceilings.items():
    resource.setrlimit(getattr(resource, name), (ceiling, ceiling))
print(json.dumps(run_pnr(netlist, "ice40", process_limits=EdaProcessLimits(**limits))))
"""


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs POSIX process limits, Yosys and nextpnr-ice40",
)
@pytest.mark.parametrize(
    ("ceilings", "limits", "applied"),
    [
        ({"RLIMIT_CPU": 500, "RLIMIT_AS": 6 * _GIB}, {}, (500, 6 * _GIB)),
        ({}, {"cpu_seconds": 100.5, "address_space_bytes": 3 * _GIB}, (101, 3 * _GIB)),
        (
            {"RLIMIT_CPU": 500, "RLIMIT_AS": 6 * _GIB},
            {"cpu_seconds": 100.5, "address_space_bytes": 3 * _GIB},
            (101, 3 * _GIB),
        ),
        (
            {"RLIMIT_CPU": 500, "RLIMIT_AS": 6 * _GIB},
            {"cpu_seconds": 900.0, "address_space_bytes": 9 * _GIB},
            (500, 6 * _GIB),
        ),
    ],
    ids=["no-limits", "no-ceiling", "below-the-ceiling", "above-the-ceiling"],
)
def test_limits_reach_the_router_and_stay_under_the_hosts_hard_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ceilings: dict[str, int],
    limits: dict[str, float],
    applied: tuple[int, int],
) -> None:
    """A set limit is rounded up and applied; a hard ceiling of the host is never passed.

    A process cannot raise a hard ceiling again, so a child process takes it on and
    routes. The router on its search path notes the limits it was started with and
    then becomes the installed nextpnr.

    Parameters
    ----------
    tmp_path : Path
        Folder for the netlist and the search path.
    monkeypatch : pytest.MonkeyPatch
        Puts the noting router first on the search path.
    ceilings : dict[str, int]
        Hard ceilings of the process that routes.
    limits : dict[str, float]
        Limits given to the router.
    applied : tuple[int, int]
        Processor seconds and bytes the router must have.
    """
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=_written(tmp_path),
        check=True,
        capture_output=True,
    )
    noted, folder = tmp_path / "limits.txt", tmp_path / "bin"
    folder.mkdir()
    (folder / "nextpnr-ice40").write_text(
        f"#!/bin/sh\n(ulimit -Ht; ulimit -Hv; ulimit -St; ulimit -Sv) > '{noted}'\n"
        f"exec '{shutil.which('nextpnr-ice40')}' \"$@\"\n",
        encoding="utf-8",
    )
    (folder / "nextpnr-ice40").chmod(0o755)
    monkeypatch.setenv("PATH", str(folder), prepend=os.pathsep)
    done = subprocess.run(
        [sys.executable, "-B", "-c", _ROUTE_BELOW_HARD_CEILINGS, str(tmp_path / "design.json")]
        + [json.dumps(ceilings), json.dumps(limits)],
        capture_output=True,
        check=True,
        text=True,
    )
    assert json.loads(done.stdout)["success"] is True
    seconds, bytes_ = applied
    kibibytes = str(bytes_ // 1024)
    assert noted.read_text().split() == [str(seconds), kibibytes, str(seconds), kibibytes]
