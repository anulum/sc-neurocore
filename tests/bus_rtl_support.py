# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a simulated neuron behind its bus
"""Reach a wrapped neuron through the registers of its bus while Icarus simulates it."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import NamedTuple

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.neuron_ports import neuron_ports
from sc_neurocore.hdl_gen.bus_interface import BusProtocol, generate_bus_wrapper
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.neuron_rtl_support import build

_AXI_LITE = """
reg [7:0] aw = 0, ar = 0; reg awv = 0, wv = 0, arv = 0; reg [31:0] wd = 0;
wire awr, wr, bv, arr, rv; wire [1:0] bresp, rresp; wire [31:0] rd;
neuron_axi_lite dut(
  .S_AXI_ACLK(clk), .S_AXI_ARESETN(!reset), .S_AXI_AWADDR(aw), .S_AXI_AWVALID(awv),
  .S_AXI_AWREADY(awr), .S_AXI_WDATA(wd), .S_AXI_WSTRB(4'hF), .S_AXI_WVALID(wv),
  .S_AXI_WREADY(wr), .S_AXI_BRESP(bresp), .S_AXI_BVALID(bv), .S_AXI_BREADY(1'b1),
  .S_AXI_ARADDR(ar), .S_AXI_ARVALID(arv), .S_AXI_ARREADY(arr), .S_AXI_RDATA(rd),
  .S_AXI_RRESP(rresp), .S_AXI_RVALID(rv), .S_AXI_RREADY(1'b1), .irq_spike(irq));
task store(input [7:0] address, input [31:0] word);
begin
  aw = address; wd = word; awv = 1; wv = 1;
  @(negedge clk); while (!(awr && wr)) @(negedge clk);
  @(negedge clk); awv = 0; wv = 0;
  while (!bv) @(negedge clk);
  @(negedge clk);
end endtask
task load(input [7:0] address);
begin
  ar = address; arv = 1;
  @(negedge clk); while (!arr) @(negedge clk);
  @(negedge clk); arv = 0;
  while (!rv) @(negedge clk);
  answer = rd; @(negedge clk);
end endtask
"""

_WISHBONE = """
reg [7:0] adr = 0; reg we = 0, stb = 0; reg [31:0] wd = 0; wire ack; wire [31:0] rd;
neuron_wb dut(
  .wb_clk_i(clk), .wb_rst_i(reset), .wb_adr_i(adr), .wb_dat_i(wd), .wb_dat_o(rd),
  .wb_we_i(we), .wb_stb_i(stb), .wb_cyc_i(stb), .wb_ack_o(ack), .irq_spike(irq));
task store(input [7:0] address, input [31:0] word);
begin
  adr = address; wd = word; we = 1; stb = 1;
  @(negedge clk); while (!ack) @(negedge clk);
  stb = 0; @(negedge clk);
end endtask
task load(input [7:0] address);
begin
  adr = address; we = 0; stb = 1;
  @(negedge clk); while (!ack) @(negedge clk);
  answer = rd; stb = 0; @(negedge clk);
end endtask
"""


def _bench(bus: BusProtocol, width: int, state: str) -> str:
    """Write a bench that serves one bus command per line of its input.

    The module ``reference`` steps on every clock that the wrapper enables, from the
    same reset and with the same current.
    """
    return f"""
module bench;
reg clk = 0, reset = 0, stepping = 0;
wire irq, reference_spike;
wire signed [{width - 1}:0] reference_state;
integer file, count, steps, spikes, differences;
reg [7:0] command; reg [31:0] address, word, answer;
always #2 clk = !clk;
{_AXI_LITE if bus == "axi_lite" else _WISHBONE}
always @(negedge clk) stepping = dut.neuron_en === 1'b1;
wire step = clk && stepping;
reference compared(.clk(step), .rst_n(!dut.neuron_rst), .I_t(dut.reg_i_t[{width - 1}:0]),
  .spike_out(reference_spike), .{state}(reference_state));
always @(posedge clk) #1 begin
  steps = steps + stepping;
  spikes = spikes + (stepping && reference_spike);
  if (dut.u_neuron.{state} !== reference_state) differences = differences + 1;
  if (irq !== (stepping && reference_spike)) differences = differences + 1;
end
initial begin
  file = $fopen("/dev/stdin", "r");
  @(negedge clk) reset = 1; repeat (2) @(negedge clk); reset = 0; @(negedge clk);
  steps = 0; spikes = 0; differences = 0;
  count = $fscanf(file, " %c %h %h", command, address, word);
  while (count == 3) begin
    answer = 0;
    case (command)
      "w": store(address[7:0], word);
      "r": load(address[7:0]);
      default: repeat (word) @(negedge clk);
    endcase
    $display("%0d %0d %0d %0d %0d", answer, reference_state, steps, spikes, differences);
    $fflush;
    count = $fscanf(file, " %c %h %h", command, address, word);
  end
  $finish(0);
end
endmodule
"""


class Seen(NamedTuple):
    """What the bench reports after a command."""

    answer: int
    state: int
    steps: int
    spikes: int
    differences: int


class WrappedNeuron:
    """A compiled neuron behind a generated bus wrapper, simulated beside a reference.

    Parameters
    ----------
    directory : Path
        Folder for the files of the simulation.
    neuron : EquationNeuron
        Model whose module the wrapper drives.
    reference : EquationNeuron
        Model of the standalone module that must agree on every clock.
    param_ports : sequence of str
        Parameters that the registers of the wrapper supply.
    data_width, fraction : int
        Format of both modules.
    bus : {"axi_lite", "wishbone"}
        Bus of the wrapper.
    """

    def __init__(
        self,
        directory: Path,
        neuron: EquationNeuron,
        reference: EquationNeuron,
        param_ports: Sequence[str],
        data_width: int = 18,
        fraction: int = 9,
        bus: BusProtocol = "axi_lite",
    ) -> None:
        self.ports = neuron_ports(neuron, data_width, fraction, param_ports=param_ports)
        module = compile_to_verilog(
            neuron, "neuron", data_width, fraction, control_ports=True, param_ports=param_ports
        )
        wrapper = generate_bus_wrapper(
            "neuron", self.ports.parameter_widths, bus=bus, data_width=data_width
        )
        compared = compile_to_verilog(reference, "reference", data_width, fraction)
        bench = _bench(bus, data_width, f"{self.ports.states[0]}_out")
        command = build(directory, bench, wrapper, module, compared)
        self._process = subprocess.Popen(
            command, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.seen = Seen(0, 0, 0, 0, 0)

    def __enter__(self) -> WrappedNeuron:
        """Return the running neuron."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """End the simulation by the end of its input."""
        self._process.communicate(timeout=60)

    def transfer(self, command: str, address: int, word: int) -> int:
        """Run one command of the bench: ``w`` stores, ``r`` loads, ``t`` lets time pass."""
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        self._process.stdin.write(f"{command} {address:x} {word:x}\n")
        self._process.stdin.flush()
        self.seen = Seen(*map(int, self._process.stdout.readline().split()))
        return self.seen.answer

    def read(self, address: int) -> int:
        """Return the word of the register at ``address``."""
        return self.transfer("r", address, 0)

    def write(self, address: int, word: int) -> None:
        """Store ``word`` in the register at ``address``."""
        self.transfer("w", address, word)

    def wait(self, clocks: int) -> Seen:
        """Let ``clocks`` pass without a transfer and return the report."""
        self.transfer("t", 0, clocks)
        return self.seen
