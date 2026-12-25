# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A small design in the open processes for the tests of the layout tools

"""A small design, the processes that can lay it out here, and a finished run of it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from sc_neurocore.asic_flow.asic_flow import DesignParams, PDKConfig, PDKType
from tools.asic_flow_record import Case
from tools.host_limits import time_limit

#: Registers with both reset values, an adder, and two outputs that never change.
BANK = """\
module bank (input logic clk, rst_n, load, input logic [7:0] a,
             output logic [7:0] q, output logic one, zero);
  logic [7:0] seed, total;
  assign one = 1'b1;
  assign zero = 1'b0;
  assign q = total;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      seed <= 8'h1;
      total <= 8'h0;
    end else begin
      seed <= load ? a : {seed[6:0], seed[7] ^ seed[5]};
      total <= total + seed;
    end
endmodule
"""
OPEN_PROCESSES = [PDKType.SKY130, PDKType.GF180MCU]


def yosys_version() -> tuple[int, ...]:
    """Return the version of the Yosys that runs these tests."""
    printed = subprocess.run(["yosys", "-V"], capture_output=True, text=True, check=True).stdout
    found = re.match(r"Yosys (\d+)\.(\d+)", printed)
    assert found is not None, printed
    return tuple(int(part) for part in found.groups())


def rules_missing_here(process: PDKType) -> str:
    """Name what a check with the rules of this process lacks here; empty for nothing."""
    if not shutil.which("klayout"):
        return "klayout not installed"
    rules = PDKConfig.from_pdk_type(process).with_pdk_root(os.environ.get("PDK_ROOT", ""))
    assert rules.physical_rules is not None and rules.physical_rules.rule_deck is not None
    if not Path(rules.physical_rules.rule_deck.script).is_file():
        return f"PDK_ROOT holds no rules of {process.value}"
    said = subprocess.run(
        ["klayout", "-v"], capture_output=True, text=True, timeout=time_limit(60)
    ).stdout
    if process is PDKType.GF180MCU and said.startswith("KLayout 0.2"):
        return f"{said.strip()} cannot run the rules of {process.value} to their end"
    return ""


def missing_here(process: PDKType) -> str:
    """Name what a layout in this process lacks here; empty when nothing is missing."""
    absent = [tool for tool in ("yosys", "openroad", "sta", "make") if not shutil.which(tool)]
    if absent:
        return f"{', '.join(absent)} not installed"
    started = subprocess.run(
        ["openroad", "-version"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=time_limit(60),
    )
    if started.returncode:
        return "openroad is installed but does not start"
    liberty = PDKConfig.from_pdk_type(process).with_pdk_root(os.environ.get("PDK_ROOT", ""))
    if not Path(liberty.liberty_file).is_file():
        return f"PDK_ROOT holds no files of {process.value}"
    return rules_missing_here(process)


def process_files(process: PDKType) -> PDKConfig:
    """Return the process with its files, or skip the test when it cannot run here."""
    if reason := missing_here(process):
        pytest.skip(reason)
    return PDKConfig.from_pdk_type(process)


def bank_design(side_um: float = 120.0) -> DesignParams:
    """Ask for ``bank`` on a square die."""
    return DesignParams(
        top_module="bank",
        rtl_files=["bank.sv"],
        target_frequency_mhz=50.0,
        die_area_um=(0, 0, side_um, side_um),
        core_area_um=(10, 10, side_um - 10, side_um - 10),
        utilisation=0.6,
    )


class Layout(NamedTuple):
    """A finished run: its folder, what was asked for, the source and the record."""

    folder: Path
    pdk: PDKConfig
    case: Case
    source: Path
    record: dict[str, Any]
