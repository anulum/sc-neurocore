<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Deployment guide -->

# Deployment Guide

This guide covers the FPGA preparation path for selected compiled neurons:
resource estimation, timing constraints, Cocotb testbenches, project
automation, CDC synchronisers, posit arithmetic and bitstream generation.
Physical board deployment requires separate target-specific validation.

## Resource Estimation (Without Synthesis)

Estimate LUT/FF/DSP/BRAM usage in milliseconds — no Vivado/Quartus needed:

```python
from sc_neurocore.compiler.deployment import estimate_resources
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

# Generate Verilog first
neuron = UniversalNeuron.from_schema("lif")
verilog = neuron.to_verilog(module_name="sc_lif", data_width=16, fraction=8)

# Estimate resources
est = estimate_resources(verilog, data_width=16, has_dsp=True)
print(f"LUTs:  {est.luts}")
print(f"FFs:   {est.ffs}")
print(f"DSPs:  {est.dsps}")
print(f"BRAMs: {est.brams}")
print(f"Multipliers: {est.mul_count}")
print(f"Adders:      {est.add_count}")
print(f"Register bits: {est.reg_bits}")
```

### With vs Without DSP Blocks

```python
# Target with DSP (Artix-7) — multiplies map to DSP48E1
est_dsp = estimate_resources(verilog, has_dsp=True)
# → DSPs=3, LUTs=~120

# Target without DSP (QuickLogic EOS S3) — multiplies use LUTs
est_lut = estimate_resources(verilog, has_dsp=False)
# → DSPs=0, LUTs=~500
```

---

## Timing Constraints (SDC / XDC)

Generate timing constraint files matched to your target frequency. A tool
refuses a constraint whose port does not exist, so the source of the top module
is given with it: every port of its header gets a delay of a fifth of the clock
period.

### Xilinx (XDC)

```python
from sc_neurocore.compiler.deployment import generate_constraints
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

neuron = UniversalNeuron.from_schema("lif")
verilog = neuron.to_verilog(module_name="sc_lif", data_width=16, fraction=8)

xdc = generate_constraints(
    "sc_lif",
    format="xdc",
    target_freq_mhz=100.0,  # 100 MHz → 10 ns period
    reset_port="rst_n",
    verilog=verilog,
)

with open("sc_lif.xdc", "w") as f:
    f.write(xdc)
```

Generated contents:

```tcl
create_clock -period 10.000 -name clk [get_ports clk]
set_input_delay -clock clk 2.000 [get_ports rst_n]
set_input_delay -clock clk 2.000 [get_ports {I_t[*]}]
set_output_delay -clock clk 2.000 [get_ports spike_out]
set_output_delay -clock clk 2.000 [get_ports {v_out[*]}]
set_false_path -from [get_ports rst_n]
```

Without `verilog` the text names the ports of a neuron compiled with
`control_ports=True`: `clk`, `rst`, `I_t`, `en` and `spike_out`. Its state
outputs then have no delay.

### Intel (SDC)

```python
sdc = generate_constraints(
    "sc_lif", format="sdc", target_freq_mhz=450, reset_port="rst_n", verilog=verilog
)
```

---

## Cocotb Testbenches

Use `control_ports=True` when compiling the neuron so the generated
testbench can drive `rst` and `en`. Match the module's signed `I_t` width
and fraction. For Q8.8 the current must lie in [−128, 127.99609375].
The generator checks that interval before rounding. A current of 128
would otherwise drive the bit pattern for −128. The testbench checks
the input width again when the simulator loads the design.

```python
from sc_neurocore.compiler.deployment import generate_cocotb_testbench

tb = generate_cocotb_testbench(
    "sc_lif",
    data_width=16,
    fraction=8,
    n_steps=200,
    input_current=50.0,
)

with open("test_sc_lif.py", "w") as f:
    f.write(tb)
```

### Generated Tests

| Test | Verifies |
|------|----------|
| `test_sc_lif_spikes` | Neuron fires with constant current |
| `test_sc_lif_no_spike_zero_current` | No spikes with zero input |
| `test_sc_lif_reset_clears_state` | No spike on release from reset at zero drive |

### Running

```bash
# With Icarus Verilog
make SIM=icarus TOPLEVEL=sc_lif MODULE=test_sc_lif

# With Verilator
make SIM=verilator TOPLEVEL=sc_lif MODULE=test_sc_lif
```

---

## Project Automation (TCL)

### Xilinx Vivado

```python
from sc_neurocore.compiler.intelligence import generate_tcl_project

tcl = generate_tcl_project(
    "sc_lif",
    tool="vivado",
    part="xc7a35tcpg236-1",
    verilog_files=["sc_lif.v", "lfsr16.v"],
    constraint_file="sc_lif.xdc",
)

with open("build.tcl", "w") as f:
    f.write(tcl)
```

Run: `vivado -mode batch -source build.tcl`

Generated flow: `create_project` → `add_files` → `synth_design` →
`opt_design` → `place_design` → `route_design` → `write_bitstream` →
reports (utilisation, timing, power).

### Intel Quartus

```python
tcl = generate_tcl_project(
    "sc_lif",
    tool="quartus",
    part="5CSEMA5F31C6",
    constraint_file="sc_lif.sdc",
)
```

Run: `quartus_sh -t build.tcl`

---

## CDC Synchronisers (Multi-Clock Domain)

A signal that goes from one clock to another needs a module of its own, for example
between a neuron at 100 MHz and a bus at 50 MHz. How it may cross depends on the signal:

| Signal | `crossing` | Guarantee |
|--------|------------|-----------|
| One bit that keeps its level for more than one period of the reading clock | none | every level arrives |
| A counter in Gray code, or another word of which one bit changes at a time | `"gray_coded"` | the reader sees the old or the new word |
| Any other word, and every pulse such as a spike | `"handshake"` | each accepted word arrives once and in order |

```python
from sc_neurocore.compiler.intelligence import generate_cdc_synchroniser

# A level, such as an enable
enable = generate_cdc_synchroniser("enable", src_clock="clk_bus", dst_clock="clk_neuron")

# A spike of one cycle: spike_in_valid takes the spike, spike_out_valid shows it
spike = generate_cdc_synchroniser(
    "spike", src_clock="clk_neuron", dst_clock="clk_bus", crossing="handshake"
)

# A membrane voltage
voltage = generate_cdc_synchroniser(
    "v_reg",
    width=16,
    stages=3,  # at least 2; more for a longer mean time between failures
    src_clock="clk_neuron",
    dst_clock="clk_bus",
    crossing="handshake",
)
```

With a handshake, the source offers a word with `v_reg_in_valid`. The module takes it in a
cycle in which `v_reg_in_ready` is high too. `v_reg_out_valid` is high for one cycle of the
reading clock when the word arrives, and `v_reg_out` keeps it until the next one. The next
word can follow after about one trip there and back: `stages` cycles of each clock and one
or two more. For a stream of words, use the FIFO described in the
[hardware guide](SC_FOR_HARDWARE_ENGINEERS.md#crossing-between-clocks).

A register in the source clock feeds each crossing, and the synchroniser registers carry
`ASYNC_REG`, so that Vivado places them next to each other. The constraints of the design
have to bound the paths between the clocks, for example with
`set_max_delay -datapath_only` at the shorter clock period.

*Added 2026-12-23:* from release 3.15.0 to 4.3.0 this section was wrong. It recommended
three stages for a 16-bit membrane voltage. More stages do not help: the bits of a word can
arrive in different cycles, and the reader then sees a value that never existed. It also
sent a spike of one 100 MHz cycle to a 50 MHz clock as a level, where about half of such
spikes go unseen. The generated module had no register in the source clock. A design
with such a module for a word or a pulse should be generated again with
`crossing="handshake"`.

---

## Posit Arithmetic

Posit numbers offer better dynamic range than fixed-point at the same bit
width. Useful for ultra-compact neurons (8-bit) and parameter transfer to
AI accelerators.

### Configurations

| Config | Bits | es | Max Value | Min Positive | Use Case |
|--------|:----:|:--:|:---------:|:------------:|----------|
| `POSIT8_0` | 8 | 0 | 64 | 1/64 | Compact neuron weights |
| `POSIT8_1` | 8 | 1 | 4096 | ~0.0002 | Wider range parameters |
| `POSIT16_1` | 16 | 1 | ~16M | ~6×10⁻⁸ | High-precision transfer |
| `POSIT16_2` | 16 | 2 | ~10¹⁸ | ~10⁻¹⁸ | Extreme dynamic range |

### API

```python
from sc_neurocore.compiler.intelligence import posit_decode, posit_encode
from sc_neurocore.compiler.intelligence.posit_arithmetic import POSIT8_1

# Encode a membrane parameter
encoded = posit_encode(-65.0, POSIT8_1)
decoded = posit_decode(encoded, POSIT8_1)  # → -64.0, the nearest value of eight bits
```

---

## Open-Source Bitstream Flow (iCE40 / ECP5)

For Lattice iCE40 and ECP5 FPGAs, generate a complete Makefile using
Yosys, nextpnr and the bitstream packer for the target family.

### iCE40

```python
from sc_neurocore.compiler.intelligence import generate_oss_makefile

mk = generate_oss_makefile(
    "sc_lif",
    target="ice40",
    device="hx8k",
    package="ct256",
    freq_mhz=12.0,
    verilog_files=["sc_lif.v", "lfsr16.v"],
)

with open("Makefile", "w") as f:
    f.write(mk)
```

```bash
make       # Write sc_lif.bin and print timing during place and route.
make prog  # Program the connected board with iceprog.
```

### ECP5

```python
mk = generate_oss_makefile(
    "sc_lif",
    target="ecp5",
    device="um5g-85k",
    package="CABGA381",
    freq_mhz=50.0,
)
```

### Tool Requirements

Both flows use Make and Yosys for the build. CI uses Yosys 0.70.
On Ubuntu 24.04, install the router, chip database and packer for your
target family.

| Family | Place and route | Bitstream packer |
|--------|-----------------|------------------|
| iCE40 | `apt install nextpnr-ice40 nextpnr-ice40-chipdb` | `apt install fpga-icestorm` (`icepack`) |
| ECP5 | `apt install nextpnr-ecp5 nextpnr-ecp5-chipdb` | `apt install fpga-trellis` (`ecppack`) |

With `generate_oss_makefile`, run `make` beside the Verilog sources and
the pin constraints (`.pcf` for iCE40 or `.lpf` for ECP5). In a project
created by `sc-neurocore deploy`, run `make bitstream` in the output
directory. Both commands build the bitstream without programming a board.

### Running synthesis without a terminal

The compiler, deployment command and Studio set `COLUMNS=4096` for Yosys.
The Makefiles generated for iCE40 and ECP5 set it on the synthesis command
alone. This lets ABC read a long script path when a build runs over SSH or
as a service. The terminal settings of the calling process stay unchanged.

ABC also splits a script path at spaces. On Linux, the Python runner
opens the temporary directory and gives the tools a path through
`/proc`. Generated Makefiles use `/dev/fd/3` when `TMPDIR` contains
whitespace. Both keep the files on the disk you selected. If these
paths are unavailable, set `TMPDIR` to a writable path without spaces.

The Python runner keeps the mapper's temporary files separate from the
netlist. If synthesis exceeds its time limit, it stops Yosys and its child
processes before removing those temporary files. Formal checks, including
those in safety evidence packets, can also map a design before proving
a property. They use the same settings. On POSIX the runner gives
SymbiYosys up to three seconds to stop the separate process groups it
created for Yosys and the solvers. A standalone Makefile uses the time
limit of the job that runs it.

Studio sends the router a netlist with filenames and line ranges in its
`src` attributes. A cell can refer both to `design.v` and to a Yosys
library. Studio keeps both locations and drops their directory prefixes.
The netlist digest in the terminal report covers the bytes passed to the
router. Re-export the netlist and its report together when comparing
artefacts across versions.

---

## Complete Deployment Workflow

A typical deployment flow using all the tools:

```python
from pathlib import Path

from sc_neurocore.compiler.deployment import generate_constraints, generate_host_driver
from sc_neurocore.compiler.intelligence import generate_tcl_project
from sc_neurocore.compiler.neuron_ports import neuron_ports
from sc_neurocore.compiler.platforms import get_profile
from sc_neurocore.hdl_gen.bus_interface import generate_bus_wrapper
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

# 1. Compile neuron to Verilog, with the ports that the wrapper drives
profile = get_profile("artix7")
neuron = UniversalNeuron.from_schema("lif")
verilog = neuron.to_verilog(
    module_name="sc_lif",
    data_width=profile.data_width,
    fraction=profile.fraction,
    control_ports=True,
    param_ports=["v_rest"],
)
Path("sc_lif.v").write_text(verilog)
ports = neuron_ports(
    neuron.to_equation_neuron(), profile.data_width, profile.fraction, param_ports=["v_rest"]
)

# 2. Generate AXI wrapper; its register P_V_REST starts with the value of the model
wrapper = generate_bus_wrapper(
    "sc_lif",
    ports.parameter_widths,
    bus="axi_lite",
    data_width=ports.data_width,
    reset_values=ports.parameters,
)
Path("sc_lif_axi_lite.v").write_text(wrapper)

# 3. Generate constraints for the wrapper, which is the top of the design
xdc = generate_constraints(
    "sc_lif_axi_lite",
    format="xdc",
    target_freq_mhz=100,
    clock_port="S_AXI_ACLK",
    reset_port="S_AXI_ARESETN",
    verilog=wrapper,
)
Path("sc_lif.xdc").write_text(xdc)

# 4. Generate Vivado project
tcl = generate_tcl_project(
    "sc_lif_axi_lite",
    part="xc7a35tcpg236-1",
    verilog_files=["sc_lif.v", "sc_lif_axi_lite.v"],
    constraint_file="sc_lif.xdc",
)
Path("build.tcl").write_text(tcl)

# 5. Generate host driver for the same registers and the same number format
driver = generate_host_driver(
    "sc_lif",
    ports.parameter_widths,
    language="python",
    data_width=ports.data_width,
    fraction=ports.fraction,
)
Path("sc_lif_driver.py").write_text(driver)
```

```bash
# 6. Build
vivado -mode batch -source build.tcl
```

Host-driver generation sanitises module names and parameter names before
emitting Python or C source. Empty sanitised module names and sanitised
parameter-name collisions are rejected before any driver text is returned.
For the rounding and rejection rules used by runtime register writes, see the
[SoC integration guide](soc_integration_guide.md).

---

## Cross-References

- [Hardware Profiles Guide](hardware_profiles.md) — 65 platform profiles
- [Static Analysis Guide](static_analysis_guide.md) — guard bits, overflow proof, SVA
- [SoC Integration Guide](soc_integration_guide.md) — bus wrappers + drivers
- [Co-Simulation Guide](cosimulation_guide.md) — Python↔Verilog verification
- [Precision Modes Guide](precision_modes.md) — 11 Q-format modes
