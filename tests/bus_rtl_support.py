# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a simulated neuron behind its bus
"""Reach generated circuits through the registers of their bus while Icarus simulates them."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import NamedTuple, Self

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.live_control import MMIOUpdateSpec
from sc_neurocore.compiler.neuron_ports import NeuronPorts, neuron_ports
from sc_neurocore.hdl_gen.bus_interface import (
    BusProtocol,
    generate_bus_wrapper,
    generate_live_parameter_bank,
)
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.neuron_rtl_support import build
from tools.host_limits import time_limit

_AXI_LITE = """
reg [31:0] aw = 0, ar = 0; reg awv = 0, wv = 0, arv = 0, br = 0, rr = 0; reg [31:0] wd = 0;
wire awr, wr, bv, arr, rv; wire [1:0] bresp, rresp; wire [31:0] rd;
%(circuit)s dut(
  .S_AXI_ACLK(clk), .S_AXI_ARESETN(!reset), .S_AXI_AWADDR(awv ? aw[%(top)d:0] : {%(top)d + 1{1'bx}}), .S_AXI_AWVALID(awv),
  .S_AXI_AWREADY(awr), .S_AXI_WDATA(wv ? wd : 32'bx), .S_AXI_WSTRB(wv ? strobe : 4'bx), .S_AXI_WVALID(wv),
  .S_AXI_WREADY(wr), .S_AXI_BRESP(bresp), .S_AXI_BVALID(bv), .S_AXI_BREADY(br),
  .S_AXI_ARADDR(arv ? ar[%(top)d:0] : {%(top)d + 1{1'bx}}), .S_AXI_ARVALID(arv), .S_AXI_ARREADY(arr), .S_AXI_RDATA(rd),
  .S_AXI_RRESP(rresp), .S_AXI_RVALID(rv), .S_AXI_RREADY(rr), %(others)s);
reg eager = 0; reg [1:0] order = 0;
reg addressed = 0, filled = 0, asked = 0, owed = 0, due = 0;
always @(posedge clk) begin
  if ((bv && !(addressed && filled)) || (rv && !asked)) $fatal(1, "answer before the handshake");
  if ((owed && !bv) || (due && !rv)) $fatal(1, "answer withdrawn before it was taken");
  if ((addressed && awr) || (filled && wr) || (asked && arr)) $fatal(1, "taken twice");
  owed = bv && !br; due = rv && !rr;
  if (bv && br) begin addressed = 0; filled = 0; end
  if (rv && rr) asked = 0;
  if (awv && awr) addressed = 1;
  if (wv && wr) filled = 1;
  if (arv && arr) asked = 1;
end
task pass;
begin
  @(posedge clk); taken = {arr, wr, awr};
  @(negedge clk); if (taken[0]) awv = 0; if (taken[1]) wv = 0; if (taken[2]) arv = 0;
end endtask
reg [2:0] taken;
task store(input [31:0] address, input [31:0] word);
begin
  aw = address; wd = word; br = eager;
  awv = order != 2; wv = order != 1;
  while (awv || wv) pass;
  awv = order == 2; wv = order == 1;
  while (awv || wv) pass;
  while (!bv) @(negedge clk);
  response = bresp; br = 1; @(negedge clk); br = eager;
end endtask
task load(input [31:0] address);
begin
  ar = address; arv = 1; rr = eager;
  while (arv) pass;
  while (!rv) @(negedge clk);
  answer = rd; response = rresp; rr = 1; @(negedge clk); rr = eager;
end endtask
"""

_MASTER = """
      "e": eager = word[0];
      "o": order = word[1:0];
"""

_PCIE = """
reg [31:0] wa = 0, ra = 0, wd = 0; reg wv = 0, arv = 0;
wire wr, bv, be, arr, rv, re; wire [31:0] rd;
%(circuit)s dut(
  .pcie_clk(clk), .pcie_resetn(!reset), .pcie_mmio_write_addr(wa), .pcie_mmio_write_data(wd),
  .pcie_mmio_write_strobe(strobe), .pcie_mmio_write_valid(wv), .pcie_mmio_write_ready(wr),
  .pcie_mmio_write_response_valid(bv), .pcie_mmio_write_error(be), .pcie_mmio_read_addr(ra),
  .pcie_mmio_read_valid(arv), .pcie_mmio_read_ready(arr), .pcie_mmio_read_data(rd),
  .pcie_mmio_read_data_valid(rv), .pcie_mmio_read_error(re), %(others)s);
task store(input [31:0] address, input [31:0] word);
begin
  if (!wr) $fatal(1, "an idle window takes no write");
  wa = address; wd = word; wv = 1; @(negedge clk); wv = 0;
  if (wr) $fatal(1, "a write is taken before the last one is answered");
  while (!bv) @(negedge clk);
  response = be; @(negedge clk);
end endtask
task load(input [31:0] address);
begin
  if (!arr) $fatal(1, "an idle window takes no read");
  ra = address; arv = 1; @(negedge clk); arv = 0;
  if (arr) $fatal(1, "a read is taken before the last one is answered");
  while (!rv) @(negedge clk);
  answer = rd; response = re; @(negedge clk);
end endtask
"""

_WISHBONE = """
reg [31:0] adr = 0; reg we = 0, stb = 0; reg [31:0] wd = 0; wire ack; wire [31:0] rd;
%(circuit)s dut(
  .wb_clk_i(clk), .wb_rst_i(reset), .wb_adr_i(adr[7:0]), .wb_dat_i(wd), .wb_dat_o(rd),
  .wb_we_i(we), .wb_stb_i(stb), .wb_cyc_i(stb), .wb_ack_o(ack), .irq_spike(irq));
task store(input [31:0] address, input [31:0] word);
begin
  adr = address; wd = word; we = 1; stb = 1;
  @(negedge clk); while (!ack) @(negedge clk);
  stb = 0; @(negedge clk);
end endtask
task load(input [31:0] address);
begin
  adr = address; we = 0; stb = 1;
  @(negedge clk); while (!ack) @(negedge clk);
  answer = rd; stb = 0; @(negedge clk);
end endtask
"""


_SERVER = """
module bench;
reg clk = 0, reset = 0;
integer file, count;
reg [7:0] command; reg [31:0] address, word, answer;
reg [3:0] strobe = 4'hF; reg [1:0] response = 0;
always #2 clk = !clk;
integer clocks = 0, limit = 1000;
always @(posedge clk) begin
  clocks = clocks + 1;
  if (clocks > limit) $fatal(1, "no answer within the clocks of a command");
end
%(circuit)s
initial begin
  file = $fopen("/dev/stdin", "r");
  @(negedge clk) reset = 1; repeat (2) @(negedge clk); reset = 0; @(negedge clk);
  %(start)s
  count = $fscanf(file, " %%c %%h %%h", command, address, word);
  while (count == 3) begin
    answer = 0; response = 0; clocks = 0; limit = 1000 + (command == "t" ? word : 0);
    case (command)
      "w": if (address >= 32'd%(base)d) store(address - 32'd%(base)d, word);
      "r": if (address >= 32'd%(base)d) load(address - 32'd%(base)d);
      "t": repeat (word) @(negedge clk);
      "s": strobe = word[3:0];
      %(command)s
    endcase
    $display(%(report)s);
    $fflush;
    count = $fscanf(file, " %%c %%h %%h", command, address, word);
  end
  $finish(0);
end
endmodule
"""


class SimulatedBus:
    """Registers of a circuit that Icarus simulates, reached by one line per transfer.

    Parameters
    ----------
    directory : Path
        Folder for the files of the simulation.
    bench : str
        Module ``bench`` that serves the lines and answers each with numbers, the
        word that was read first.
    *sources : str
        Verilog sources of the circuit.
    """

    def __init__(self, directory: Path, bench: str, *sources: str) -> None:
        self._process = subprocess.Popen(
            build(directory, bench, *sources),
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.report: list[int] = []

    def __enter__(self) -> Self:
        """Return the running circuit."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """End the simulation by the end of its input."""
        self._process.communicate(timeout=time_limit(60))
        assert kind is not None or self._process.returncode == 0

    def transfer(self, command: str, address: int, word: int) -> int:
        """Run one command of the bench: ``w`` stores, ``r`` loads, ``t`` waits, ``s`` sets strobes."""
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        self._process.stdin.write(f"{command} {address:x} {word:x}\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        assert line[:1].isdigit(), line + self._process.stdout.read()
        self.report = [int(number) for number in line.split()]
        return self.report[0]

    def read(self, address: int) -> int:
        """Return the word of the register at ``address``."""
        return self.transfer("r", address, 0)

    def write(self, address: int, word: int) -> None:
        """Store ``word`` in the register at ``address``."""
        self.transfer("w", address, word)


def _reference(width: int, state: str) -> str:
    """Write the standalone module beside the wrapper and the comparison of both."""
    return f"""
reg stepping = 0;
wire reference_spike;
wire signed [{width - 1}:0] reference_state;
integer steps, spikes, differences;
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
"""


class Seen(NamedTuple):
    """What the bench reports after a command."""

    answer: int
    state: int
    steps: int
    spikes: int
    differences: int


class BusNeuron(SimulatedBus):
    """A neuron module and its bus wrapper as they were written, beside a reference.

    The module ``reference`` steps on every clock that the wrapper enables, from the
    same reset and with the same current.

    Parameters
    ----------
    directory : Path
        Folder for the files of the simulation.
    name : str
        Name of the neuron module, from which the wrapper takes its own.
    ports : NeuronPorts
        Format and states of the neuron module.
    wrapper, module : str
        Verilog sources of the wrapper and of the neuron module.
    reference : EquationNeuron
        Model of the standalone module that must agree on every clock.
    bus : {"axi_lite", "wishbone"}
        Bus of the wrapper.
    base_address : int
        Address of its first register; a transfer below it reaches nothing.
    """

    def __init__(
        self,
        directory: Path,
        name: str,
        ports: NeuronPorts,
        wrapper: str,
        module: str,
        reference: EquationNeuron,
        bus: BusProtocol = "axi_lite",
        base_address: int = 0,
    ) -> None:
        self.ports = ports
        compared = compile_to_verilog(reference, "reference", ports.data_width, ports.fraction)
        side = (
            _AXI_LITE % {"circuit": f"{name}_axi_lite", "top": 7, "others": ".irq_spike(irq)"}
            if bus == "axi_lite"
            else _WISHBONE % {"circuit": f"{name}_wb"}
        )
        state = f"{ports.states[0]}_out"
        bench = _SERVER % {
            "circuit": f"wire irq;\n{side}\n{_reference(ports.data_width, state)}",
            "start": "steps = 0; spikes = 0; differences = 0;",
            "base": base_address,
            "command": '"z": begin reset = 1; @(negedge clk) reset = 0; @(negedge clk); end',
            "report": '"%0d %0d %0d %0d %0d", answer, reference_state, steps, spikes, differences',
        }
        super().__init__(directory, bench, wrapper, module, compared)

    def reset_bus(self) -> None:
        """Hold the reset line of the bus for one clock."""
        self.transfer("z", 0, 0)

    @property
    def seen(self) -> Seen:
        """What the bench reported after the last command."""
        return Seen(*self.report)

    def wait(self, clocks: int) -> Seen:
        """Let ``clocks`` pass without a transfer and return the report."""
        self.transfer("t", 0, clocks)
        return self.seen


class WrappedNeuron(BusNeuron):
    """A neuron that is compiled and wrapped here, simulated beside a reference.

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
    base_address : int
        Address of its first register; a transfer below it reaches nothing.
    loaded : bool
        Whether a bus reset gives the registers the values of the model, not zero.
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
        base_address: int = 0,
        loaded: bool = False,
    ) -> None:
        ports = neuron_ports(neuron, data_width, fraction, param_ports=param_ports)
        module = compile_to_verilog(
            neuron, "neuron", data_width, fraction, control_ports=True, param_ports=param_ports
        )
        wrapper = generate_bus_wrapper(
            "neuron",
            ports.parameter_widths,
            bus=bus,
            data_width=data_width,
            reset_values=ports.parameters if loaded else None,
        )
        super().__init__(directory, "neuron", ports, wrapper, module, reference, bus, base_address)


_PULSES = (
    "update",
    "apply",
    "rollback",
    "trap_clear",
    "checksum_mismatch",
    "invalid_selection",
    "read_only_bank",
    "partial_write",
)


class BankReport(NamedTuple):
    """What a live bank shows after a command."""

    answer: int
    refused: int
    words: int
    traps: int
    shadow_loaded: int
    overflow: int
    underflow: int


class LiveBank(SimulatedBus):
    """A generated live parameter bank with the trap inputs of a datapath.

    Parameters
    ----------
    directory : Path
        Folder for the files of the simulation.
    spec : MMIOUpdateSpec
        Banks, registers, traps and the bus in front of them.
    base_address : int
        Address of the peripheral; a transfer below it reaches nothing.
    """

    def __init__(self, directory: Path, spec: MMIOUpdateSpec, base_address: int = 0) -> None:
        width = spec.effective_trap_width
        bits = sum(bank.parameter_count * bank.entry_width_bits for bank in spec.banks)
        lines = ", ".join(f".{name}_pulse(pulse[{index}])" for index, name in enumerate(_PULSES))
        others = (
            ".trap_vector(raised), .trap_status_vector(latched), .trap_latched(trapped),\n"
            ".parameter_words(words), .shadow_loaded(shadow), .staged_overflow(over),\n"
            f".staged_underflow(under), {lines}"
        )
        side = _PCIE if spec.bus_protocol == "pcie" else _AXI_LITE
        circuit = {"circuit": "sc_live_parameter_bank", "top": 31, "others": others}
        count = len(_PULSES)
        bench = _SERVER % {
            "circuit": f"reg [{width - 1}:0] raised = 0; wire [{width - 1}:0] latched;\n"
            f"wire trapped, shadow, over, under; wire [{bits - 1}:0] words;\n"
            f"wire [{count - 1}:0] pulse; integer line; integer pulses [0:{count - 1}];\n"
            f"always @(posedge clk) for (line = 0; line < {count}; line = line + 1)\n"
            "  pulses[line] = reset ? 0 : pulses[line] + pulse[line];\n"
            f"always @(negedge clk) if (!reset && trapped !== |latched) $fatal(1);\n"
            f"{side % circuit}",
            "start": "",
            "base": base_address,
            "command": f'"x": begin raised = word[{width - 1}:0]; @(negedge clk) raised = 0; end'
            + ("" if spec.bus_protocol == "pcie" else _MASTER),
            "report": '"%0d %0d %0d %0d %0d %0d %0d' + " %0d" * count + '", answer, response != 0,'
            " words, latched, shadow, over, under, "
            + ", ".join(f"pulses[{index}]" for index in range(count)),
        }
        super().__init__(directory, bench, generate_live_parameter_bank(spec))

    @property
    def seen(self) -> BankReport:
        """What the bank showed after the last command."""
        return BankReport(*self.report[: len(BankReport._fields)])

    @property
    def pulses(self) -> dict[str, int]:
        """How many clocks each event line was high since the reset, without idle lines."""
        counts = zip(_PULSES, self.report[len(BankReport._fields) :], strict=True)
        return {name: count for name, count in counts if count}

    @property
    def words(self) -> int:
        """The committed words that the bank hands to its datapath, the first one lowest."""
        return self.seen.words

    @property
    def traps(self) -> int:
        """The traps that the bank has latched, one bit for each."""
        return self.seen.traps

    def raise_traps(self, traps: int) -> None:
        """Report ``traps`` from the datapath for one clock."""
        self.transfer("x", 0, traps)
