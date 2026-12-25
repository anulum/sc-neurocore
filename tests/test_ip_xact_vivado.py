# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the IP-XACT packages in Vivado

"""Place the generated IP blocks in a block design and let Vivado synthesise it."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.hdl_gen.bus_interface import generate_bus_wrapper
from sc_neurocore.hdl_gen.ip_xact import generate_ip_xact
from tests.wrapped_neuron_support import leaky
from tools.host_limits import time_limit

_PART = "xc7z020clg400-1"
_FLOW = """
create_project design design -part %(part)s
set_property ip_repo_paths {none axi_lite wishbone} [current_project]
update_ip_catalog
create_bd_design blocks
foreach bus {none axi_lite wishbone} {
  create_bd_cell -type ip -vlnv anulum.li:$bus:leaky:1.0 $bus
  make_bd_pins_external [get_bd_cells $bus]
  make_bd_intf_pins_external [get_bd_cells $bus]
}
assign_bd_address
validate_bd_design
save_bd_design
puts "RESULT protocol [get_property CONFIG.PROTOCOL [get_bd_intf_ports]]"
foreach clock [lsort [get_bd_ports -filter {TYPE == clk}]] {
  puts "RESULT $clock [get_property CONFIG.ASSOCIATED_RESET $clock]"
}
foreach reset [lsort [get_bd_ports -filter {TYPE == rst}]] {
  puts "RESULT $reset [get_property CONFIG.POLARITY $reset]"
}
foreach segment [get_bd_addr_segs -of_objects [get_bd_intf_ports]] {
  puts "RESULT segment [expr [get_property OFFSET $segment]] [expr [get_property RANGE $segment]]"
}
add_files -norecurse [make_wrapper -files [get_files blocks.bd] -top]
set_property top blocks_wrapper [current_fileset]
set_property synth_checkpoint_mode None [get_files blocks.bd]
set options {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS}
set_property -name $options -value {-mode out_of_context} -objects [get_runs synth_1]
launch_runs synth_1 -jobs 2
wait_on_run synth_1
open_run synth_1
foreach bus {none axi_lite wishbone} {
  set found [get_cells -hierarchical -filter "NAME =~ *$bus/* && REF_NAME =~ FD*"]
  puts "RESULT registers of $bus [llength $found]"
}
puts "RESULT black boxes [llength [get_cells -quiet -hierarchical -filter IS_BLACKBOX]]"
"""


@pytest.mark.skipif(shutil.which("vivado") is None, reason="Vivado imports the packages")
def test_vivado_connects_and_synthesises_the_blocks(tmp_path: Path) -> None:
    """The neuron and both wrappers pass from the catalogue to a netlist without black boxes."""
    neuron = leaky("E_L", "tau_m")
    widths = neuron.ports.parameter_widths
    words = neuron.ports.parameters
    sources = {
        "none": {},
        "axi_lite": {"leaky_axi_lite.v": generate_bus_wrapper("leaky", widths, reset_values=words)},
        "wishbone": {
            "leaky_wb.v": generate_bus_wrapper("leaky", widths, bus="wishbone", reset_values=words)
        },
    }
    components = {
        "none": generate_ip_xact("leaky", library="none", params=widths),
        "axi_lite": generate_ip_xact("leaky", library="axi_lite", params=widths, bus="axi_lite"),
        "wishbone": generate_ip_xact("leaky", library="wishbone", params=widths, bus="wishbone"),
    }
    for bus, files in sources.items():
        (tmp_path / bus).mkdir()
        contents = {"leaky.v": neuron.verilog, "component.xml": components[bus], **files}
        for name, text in contents.items():
            (tmp_path / bus / name).write_text(text, encoding="utf-8")
    (tmp_path / "flow.tcl").write_text(_FLOW % {"part": _PART}, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    run = subprocess.run(
        ["vivado", "-mode", "batch", "-nojournal", "-tempDir", str(home), "-source", "flow.tcl"],
        cwd=tmp_path,
        env={**os.environ, "HOME": str(home), "TMPDIR": str(home)},
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(1800),
    )
    assert run.returncode == 0, run.stdout[-4000:]
    shown = [line[7:] for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    *connected, single, axi, wishbone, boxes = shown
    assert connected == [
        "protocol AXI4LITE",
        "/S_AXI_ACLK_0 S_AXI_ARESETN_0",
        "/clk_0 rst_0",
        "/wb_clk_i_0 wb_rst_i_0",
        "/S_AXI_ARESETN_0 ACTIVE_LOW",
        "/rst_0 ACTIVE_HIGH",
        "/wb_rst_i_0 ACTIVE_HIGH",
        "segment 0 4096",
    ]
    assert (single, boxes) == ("registers of none 17", "black boxes 0")
    assert all(int(line.split()[-1]) > 17 for line in (axi, wishbone))
