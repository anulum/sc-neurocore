<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->

# SoC Integration Guide

This guide covers integrating compiled SC-NeuroCore neurons into
System-on-Chip (SoC) designs: bus wrappers, mixed-precision, host drivers,
and IP packaging.

## Bus Interface Generation

Every compiled neuron is a standalone Verilog module. To integrate it into a
real SoC (Zynq, Nios, RISC-V), it needs a bus wrapper that maps parameters
to memory-mapped registers.

### A Neuron That Fits the Wrapper

The wrapper drives the inputs `clk`, `rst` (active high), `en`, `I_t` and one
input per parameter, and reads `spike_out`. A module has these ports when it is
compiled with `control_ports=True`; `param_ports` names the parameters that
become registers. `neuron_ports` describes that module, so the wrapper and the
driver take the widths, the format and the words of the model from it:

```python
from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.neuron_ports import neuron_ports
from sc_neurocore.neurons.equation_builder import from_equations

neuron = from_equations(
    "dv/dt = -(v - v_rest)/tau_m + I",
    threshold="v > v_thresh",
    reset="v = v_rest",
    params={"v_rest": -65.0, "v_thresh": -50.0, "tau_m": 10.0},
    init={"v": -65.0},
    dt=1.0,
)
registers = ("v_rest", "v_thresh", "tau_m")
ports = neuron_ports(neuron, data_width=16, fraction=8, param_ports=registers)
params = ports.parameter_widths
# → {'P_V_REST': 16, 'P_V_THRESH': 16, 'P_TAU_M': 16}

with open("sc_lif.v", "w") as f:
    f.write(
        compile_to_verilog(
            neuron,
            "sc_lif",
            data_width=16,
            fraction=8,
            control_ports=True,
            param_ports=registers,
        )
    )
```

### AXI4-Lite (Xilinx / AMD)

```python
from sc_neurocore.hdl_gen.bus_interface import generate_bus_wrapper

axi = generate_bus_wrapper(
    "sc_lif",
    params=params,
    bus="axi_lite",
    data_width=ports.data_width,
    reset_values=ports.parameters,
)

with open("sc_lif_axi_lite.v", "w") as f:
    f.write(axi)
```

### Wishbone B4 (LiteX / Open-Source RISC-V)

```python
wb = generate_bus_wrapper(
    "sc_lif",
    params=params,
    bus="wishbone",
    data_width=ports.data_width,
    reset_values=ports.parameters,
)

with open("sc_lif_wb.v", "w") as f:
    f.write(wb)
```

`reset_values` gives each parameter register the word of the model at a bus
reset, so the neuron runs with the parameters above as soon as software enables
it. Without it the registers start at zero. A model that divides by a parameter,
such as `tau_m` here, then has no defined result until software has written it.

### Register Map

All wrappers share the same register layout. The offsets below are for 8-,
16- and 32-bit buses. On a 64-bit bus each register owns a whole 8-byte bus
word, so the offsets double (`0x00`, `0x08`, `0x10`, ...). Pass the same
`bus_data_width` to `generate_register_map` as to the wrapper.

| Offset | Register | Access | Description |
|:------:|----------|:------:|-------------|
| `0x00` | `CTRL` | R/W | bit 0 = enable, bit 1 = reset |
| `0x04` | `I_T` | R/W | Input current (Q-format) |
| `0x08` | `SPIKE_COUNT` | R | Spike counter (auto-increment) |
| `0x0C` | `P_V_REST` | R/W | Resting potential |
| `0x10` | `P_V_THRESH` | R/W | Threshold voltage |
| `0x14` | `P_TAU_M` | R/W | Membrane time constant |

```python
from sc_neurocore.hdl_gen.bus_interface import generate_register_map

rmap = generate_register_map(
    params,
    base_address=0x4000_0000,
)
# → {'CTRL': 0x40000000, 'I_T': 0x40000004, 'SPIKE_COUNT': 0x40000008, ...}

rmap64 = generate_register_map(
    params,
    base_address=0x4000_0000,
    bus_data_width=64,
)
# → {'CTRL': 0x40000000, 'I_T': 0x40000008, 'SPIKE_COUNT': 0x40000010, ...}
```

### Features

- **Spike interrupt**: `irq_spike` output — connect to GIC/NVIC
- **Control register**: enable/disable/reset via software. The reset bit returns
  the neuron to its first state and clears the spike counter; the parameter
  registers keep their words
- **Spike counter**: auto-incrementing, read-only, reset-clearable

---

## Mixed-Precision Per Variable

Different state variables can use different bit widths within the same module,
saving 30–50% of FPGA resources for multi-variable models.

### Dict API (Explicit Control)

```python
from sc_neurocore.compiler.mixed_precision import MixedPrecisionSpec, PrecisionConfig

spec = MixedPrecisionSpec({
    "v": PrecisionConfig(16, 8),   # Q7.8 for membrane voltage
    "u": PrecisionConfig(8, 4),    # Q3.4 for recovery variable
})

print(spec.total_bits)    # 24 (vs 32 for uniform Q8.8)
print(spec.summary())
# Mixed-Precision Allocation (24 bits total):
#   v            → Q7.8      (16-bit)  range=[-128.0, 127.0]  res=0.003906
#   u            → Q3.4      (8-bit)   range=[-8.0, 7.0]      res=0.062500
```

### Constraint Solver (Automatic)

```python
from sc_neurocore.compiler.mixed_precision import solve_precision

spec = solve_precision(
    bounds={"v": (-128, 127), "u": (-10, 10)},
    min_resolution={"v": 0.01, "u": 0.1},
    max_total_bits=24,          # Budget constraint
    align_to=8,                 # Byte-align
)

for var in spec.variables:
    cfg = spec.get(var)
    print(f"{var}: {cfg.q_label} ({cfg.data_width}-bit)")
```

### Preset Shorthand

```python
from sc_neurocore.compiler.mixed_precision import from_preset

spec = from_preset({"v": "q88", "u": "q44"})
```

Available presets: `q17`, `q44`, `q88`, `q412`, `q115`, `q99`, `q1212`,
`q1413`, `q2012`, `q1616`, `q824`, `q1818`.

---

## Host Driver Generation

Auto-generate C/Python host-side drivers that match the bus wrapper register
map. Includes Q-format encoding/decoding.
Module and parameter names are sanitised before source emission. Names that
sanitise to empty or collide after sanitisation are rejected, preserving valid
Python classes, C include guards, register constants, and setter functions.

### Python Driver

```python
from sc_neurocore.compiler.deployment import generate_host_driver

drv = generate_host_driver(
    "sc_lif",
    params=params,
    language="python",
    base_address=0x4000_0000,
    data_width=ports.data_width,
    fraction=ports.fraction,
)

with open("sc_lif_driver.py", "w") as f:
    f.write(drv)
```

The driver reaches the registers through two functions. On the SoC they are
`mmio.read` and `mmio.write` of PYNQ, for example. To try the driver without a
board, let a dictionary hold the registers. No neuron runs then, and the spike
count stays 0:

```python
registers_of_the_core = {}


def read(address):
    return registers_of_the_core.get(address, 0)


def write(address, value):
    registers_of_the_core[address] = value
```

Generated driver usage. `reset()` returns the neuron to its first state and
leaves it stopped until `enable()`, so it never steps with parameters that are
not yet written:

```python
from sc_lif_driver import ScLifDriver

drv = ScLifDriver(read_fn=read, write_fn=write)
drv.reset()
drv.set_v_rest(-65.0)
drv.set_v_thresh(-50.0)
drv.set_tau_m(10.0)
drv.enable()
drv.set_current(50.0)
print(f"Spikes: {drv.get_spike_count()}")
```

### C Driver

```python
c_drv = generate_host_driver("sc_lif", params, language="c")
with open("sc_lif_driver.h", "w") as f:
    f.write(c_drv)
```

Generated C usage:

```c
#include "sc_lif_driver.h"

sc_lif_reset();
sc_lif_set_current(50.0f);
sc_lif_set_v_rest(-65.0f);
sc_lif_set_v_thresh(-50.0f);
sc_lif_set_tau_m(10.0f);
sc_lif_enable();
uint32_t spikes = sc_lif_get_spikes();
```

The generated Python, C and RISC-V setters round to the nearest integer code,
choosing the even code on a tie. They check the result against the signed width
of the destination register. A one-bit parameter holds codes −1 and 0.
In units of one quantisation step, +0.5 rounds to 0 and −1.5 rounds to −2.
Only the first write succeeds. On rejection the register keeps its previous
word. Python raises `ValueError`. C returns −1 on rejection and 0 on success.

---

## Wrappers Around the Same Neuron

The module `sc_lif` above also fits wrappers without a bus. Each takes the
states and the parameter inputs from `ports` and has the same inputs as the
neuron.

### Triple Redundancy

```python
from sc_neurocore.compiler.intelligence import generate_tmr_wrapper

tmr = generate_tmr_wrapper(
    "sc_lif",
    data_width=ports.data_width,
    state_vars=list(ports.states),
    voter="majority",  # or "median" for the middle value of each state
    params=params,
)

with open("sc_lif_tmr.v", "w") as f:
    f.write(tmr)
```

`sc_lif_tmr` runs three copies of the neuron and votes on the outputs `v_voted`
and `spike_out`. A flipped register bit in one copy does not reach them, and
`seu_detected` is high while the outputs of the copies differ. The copies are
not aligned again by themselves: a second flip in another copy can win the vote,
so reset the neuron after an upset when its state has to stay exact. The voter
exists once.

The instances carry the attributes `keep_hierarchy` and `dont_touch`, because a
synthesis tool may merge equal copies. Without the attributes Vivado 2025.2 built
one neuron for all three: 17 flip-flops instead of 51 for a neuron with one 16-bit
state. Yosys 0.33 merged only registers that depend on the inputs alone. With the
attributes both kept all 51. Set the equivalent in a tool that does not know these
names, count the registers after synthesis, and place each copy in a region of its
own. The wrapper alone does not certify a design.

### Clock Gating

```python
from sc_neurocore.compiler.intelligence import generate_power_domain_wrapper

gated = generate_power_domain_wrapper(
    "sc_lif",
    data_width=ports.data_width,
    state_vars=list(ports.states),
    wakeup_cycles=4,
    params=params,
)

with open("sc_lif_pg.v", "w") as f:
    f.write(gated)
```

The clock of the neuron in `sc_lif_pg` runs only in clocks in which it steps. While
`en` is low or `power_down` is high its registers keep their words, and the neuron
goes on where it stopped. After a sleep request or a reset, `power_state` falls after
`wakeup_cycles` rising edges without `power_down`; the first step follows one edge
later. Drive the inputs from registers on the rising edge of `clk`.

The supply stays on, so the wrapper saves switching power and no leakage. On an FPGA
the gate is a lookup table in the clock path: let the synthesis tool turn it into a
clock enable, or leave the module as it is and use `en`.

### Registers Around the Neuron

```python
from sc_neurocore.compiler.intelligence import generate_pipeline_wrapper

piped = generate_pipeline_wrapper(
    "sc_lif",
    neuron.equations,
    data_width=ports.data_width,
    stages=2,
    params=params,
)

with open("sc_lif_pipe.v", "w") as f:
    f.write(piped)
```

`sc_lif_pipe` takes a sample in every clock with `en` and `valid_in` high and makes
one step of the neuron with it. The result appears with `valid_out` after `latency`
rising edges, which is `stages + 2`. Clocks without a sample do not step the neuron,
and samples under way come out while `en` is low. The parameter inputs are delayed
with the current, so a new word counts from the sample that it arrives with.

The registers help when the paths from and to the logic around the neuron are too
long. They do not make the neuron itself faster: its next state depends on the
present one, and that path has to fit into one clock.

---

## IP-XACT Packaging (Vivado IP Integrator)

`generate_ip_xact` writes the `component.xml` with which Vivado IP Integrator shows a
circuit as a block. The folder of the IP holds that file and the Verilog files that it
names: the neuron and, for a bus, the wrapper from above.

```python
import shutil
from pathlib import Path

from sc_neurocore.hdl_gen.ip_xact import generate_ip_xact

folder = Path("ip")
folder.mkdir()
for source in ("sc_lif.v", "sc_lif_axi_lite.v"):
    shutil.copy(source, folder)

xml = generate_ip_xact(
    "sc_lif",
    vendor="anulum.li",
    version="1.0",
    data_width=ports.data_width,
    params=params,
    bus="axi_lite",
)
(folder / "component.xml").write_text(xml, encoding="utf-8")
```

In the Tcl console of a project with a block design:

```tcl
set_property ip_repo_paths ip [current_project]
update_ip_catalog
create_bd_cell -type ip -vlnv anulum.li:sc_neurocore:sc_lif:1.0 neuron
```

| `bus` | Top module | What the block shows |
|-------|------------|----------------------|
| `"axi_lite"` | `sc_lif_axi_lite` | the slave `S_AXI` with its clock, its active-low reset and the registers of the [register map](#register-map) |
| `"wishbone"` | `sc_lif_wb` | single ports with clock and reset, because Vivado has no Wishbone interface |
| `"none"` | `sc_lif` | `I_t`, one input per parameter, `spike_out` and one output per name in `state_vars` |

Vivado offers a block only for parts of the device families that the component names.
The default covers the 7 series, UltraScale and UltraScale+; pass `families` with
Vivado's names for others. The widths are fixed in the component: write a new one when
the neuron or the bus changes.

---

## VHDL-2008 Output (Aerospace/Defense)

For DO-254 / IEC 61508 compliance where VHDL is required:

```python
from sc_neurocore.compiler.intelligence import verilog_to_vhdl_wrapper

vhdl = verilog_to_vhdl_wrapper("sc_lif", data_width=16, signed=True)
with open("sc_lif_vhdl.vhd", "w") as f:
    f.write(vhdl)
```

The wrapper instantiates the Verilog module as a VHDL component, enabling
mixed-language simulation (Vivado, Questa, GHDL + Verilator).

---

## Cross-References

- [Hardware Profiles Guide](hardware_profiles.md) — 65 platform profiles
- [Static Analysis Guide](static_analysis_guide.md) — guard bits, overflow proof, SVA
- [Deployment Guide](deployment_guide.md) — constraints, TCL, bitstream
- [Precision Modes Guide](precision_modes.md) — 11 Q-format modes
