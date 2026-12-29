# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SHD event completion at the first idle clock

"""Check completion on the live event wrapper and prove its CTRL response contract."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from tools import cosim_shd_event_axi as axi_cosim
from tools import cosim_shd_event_core as core_cosim
from tools import shd_int_reference as ref
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]
EVENT_DIR = REPO_ROOT / "hdl" / "shd_event"
AXI_RTL = EVENT_DIR / "sc_shd_event_axi.v"
COMPLETION_SBY = REPO_ROOT / "hdl" / "formal" / "sc_shd_event_completion.sby"
FIXTURE_NETWORK = REPO_ROOT / "hdl" / "fixtures" / "shd_int_network.json"


@pytest.mark.parametrize("latch", [False, True], ids=["direct", "latch"])
def test_ctrl_completion_edge(latch: bool, tmp_path: Path) -> None:
    """Read CTRL on the cycle busy drops and hold its response for three clocks."""
    net = ref.IntNetwork.from_json(FIXTURE_NETWORK.read_text(encoding="utf-8"))
    core_cosim.write_network(net, tmp_path)
    (tmp_path / "expected_crc32.hex").write_text(
        f"{axi_cosim.network_crc32(net):08x}\n", encoding="ascii"
    )
    sources = [
        REPO_ROOT / line
        for line in (EVENT_DIR / "generic.f").read_text(encoding="utf-8").splitlines()
        if line.startswith("hdl/")
    ]
    if latch:
        gate = EVENT_DIR / "tech/generic/cells_clkgate.v"
        sources[sources.index(gate)] = EVENT_DIR / "tech/ihp_sg13g2/cells_clkgate.v"
        sources.append(REPO_ROOT / "tests/fixtures/shd_event/sg13g2_lgcp_1.v")
    top = "tb_sc_shd_event_axi"
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            top,
            "-I",
            str(EVENT_DIR),
            f"-P{top}.MAX_WORDS=32",
            f"-P{top}.THETA1=72",
            f"-P{top}.THETA2=51",
            "-o",
            "edge.vvp",
            *sources,
            AXI_RTL,
            EVENT_DIR / f"{top}.v",
        ],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(90.0),
    )
    result = subprocess.run(
        ["vvp", "edge.vvp", "+completion_edge"],
        cwd=tmp_path,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        timeout=time_limit(240.0),
    )
    assert result.returncode == 0 and "ERROR:" not in result.stdout, result.stdout
    assert "PASS_CTRL_COMPLETION" in result.stdout.splitlines()


@pytest.mark.parametrize("task", ["prove", "cover"])
def test_ctrl_completion_formal(task: str, tmp_path: Path) -> None:
    """Check CTRL response induction and reachability in an isolated work directory."""
    subprocess.run(
        ["sby", "-f", "-d", str(tmp_path / task), COMPLETION_SBY.name, task],
        cwd=COMPLETION_SBY.parent,
        check=True,
        timeout=time_limit(600.0),
    )
