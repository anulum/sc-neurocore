<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Stochastic Computing for Hardware Engineers

A guide for FPGA/ASIC designers who want to understand SC-NeuroCore's
hardware architecture, synthesis flow, and design trade-offs.

## SC arithmetic on silicon

Stochastic computing replaces complex arithmetic circuits with
trivial logic gates:

| Operation | Conventional (16-bit) | SC | Gate reduction |
|-----------|----------------------|------|----------------|
| Multiply | 256 LUTs (array mult) | 1 LUT (AND) | 256× |
| Add (scaled) | 16 LUTs (ripple adder) | 2 LUTs (MUX) | 8× |
| Integrate | ~50 LUTs (accumulator) | ~4 LUTs (counter) | 12× |
| Square | 256 LUTs | 0 (wire, auto-correlation) | ∞ |

Note on the Square row: with the same stream on both inputs of an AND gate,
P(A AND A) = P(A), not P(A)². Squaring in SC needs a decorrelated copy of the
stream (for example a delayed copy), which costs at least one flip-flop.

The trade-off: SC requires L clock cycles per operation (L = bitstream
length). For L=256, an SC multiplier is 256 cycles × 1 LUT vs 1 cycle
× 256 LUTs. The SC multiplier takes 256 times less area and 256 times as many
cycles, so area multiplied by time is the same. SC pays off where area is the
limit and time is not. The table leaves out the encoders that make the streams.

## SC-NeuroCore HDL modules

All Verilog modules are in `hdl/` and have been synthesised with
Yosys for Lattice iCE40 and ECP5:

| Module | Function | LUTs (iCE40) | FFs |
|--------|----------|-------------|-----|
| `sc_lif_neuron.v` | Q8.8 LIF neuron | ~120 | ~48 |
| `sc_bitstream_encoder.v` | LFSR + threshold → bitstream | ~40 | ~16 |
| `sc_bitstream_synapse.v` | AND-gate multiply | 1 | 0 |
| `sc_mux_add.v` | 2-input MUX (scaled add) | 2 | 0 |
| `sc_cordiv.v` | CORDIV stochastic divider | ~10 | ~2 |
| `sc_dotproduct_to_current.v` | Popcount → membrane current | ~N×4 | ~16 |
| `sc_firing_rate_bank.v` | Population rate measurement | ~M×8 | ~M×8 |
| `sc_dense_layer_core.v` | Dense layer datapath FSM | ~N×M×2 | ~M×48 |
| `sc_dense_layer_top.v` | Top-level with AXI config | ~N×M×2+200 | ~M×48+64 |
| `sc_dense_matrix_layer.v` | N×M weight matrix layer | ~N×M×2 | ~M×48 |
| `sc_axil_cfg.v` | AXI-Lite register file | ~200 | ~64 |
| `sc_axil_cfg_param.v` | Parameterized AXI-Lite register file | ~250 | ~80 |
| `sc_axis_interface.v` | AXI-Stream bulk bitstream I/O | ~150 | ~48 |
| `sc_dma_controller.v` | DMA for weight upload and output readback | ~300 | ~96 |
| `sc_cdc_primitives.v` | Clock domain crossing (2-FF sync, Gray counter, async FIFO) | ~60 | ~32 |
| `sc_neurocore_top.v` | System top (DMA + AXI + layers) | varies | varies |

No source was found for the iCE40 figures in this table; they are kept as
written. Measured on 2026-11-10 with Yosys 0.33 (`synth_ice40`, iCE40 HX
without DSP, default module parameters, source at commit a42345c26), as
SB_LUT4 / flip-flops:

| Module | Measured |
|--------|----------|
| `sc_lif_neuron.v` | 1,403 / 49 (with `-dsp`: 234 / 49 plus 2 SB_MAC16) |
| `sc_bitstream_synapse.v` | 1 / 0 |
| `sc_mux_add.v` | 1 / 0 |
| `sc_cordiv.v` | 1 / 1 |
| `sc_axil_cfg_param.v` | 400 / 548 |
| `sc_axis_interface.v` | 5 / 132 |
| `sc_dma_controller.v` | 143 / 88 |

Not measured: `sc_bitstream_encoder.v` (its flip-flops with asynchronous set
and reset are not legalised for iCE40), `sc_axil_cfg.v` (not parsed by Yosys
0.33) and `sc_cdc_primitives.v` (no top module of that name).

*Added 2026-12-23:* the asynchronous FIFO of `sc_cdc_primitives.v`, measured in the
same way with `-top sc_async_fifo` (16 words of 64 bits), takes 753 / 1,062. Of its
flip-flops, 1,024 hold the words.

`sc_axis_interface.v` propagates the accepted slave-side `s_axis_tlast` marker
to `m_axis_tlast` on the corresponding layer output word. This keeps frame
boundaries explicit for DMA and host-side packet accounting.

## Crossing between clocks

`sc_cdc_primitives.v` holds the parts for a design with more than one clock. All other
modules of the table have a single clock.

| Module | Use |
|--------|-----|
| `sc_sync_2ff` | brings one bit into the clock `clk_dst` through two registers |
| `sc_gray_counter` | counts in binary and in a Gray code that another clock may sample |
| `sc_async_fifo` | hands words from `wr_clk` to `rd_clk` |

`sc_async_fifo` holds `2 ** DEPTH_LOG2` words of `DATA_WIDTH` bits. `DEPTH_LOG2` is at least
1, which gives two words. Below that, elaboration fails and names the parameter. The tests
run the FIFO at the values 1 to 5; no upper limit was looked for. The proof job
`hdl/formal/async_fifo.sby` shows for the values 1 to 3 that no order of clock edges loses,
repeats or changes a word. *Added 2026-12-23:* up to
release 4.3.0 the smallest usable value was 2. With 1, Icarus refused the source, while
Yosys went on with an undefined bit in the full flag.

Three rules make a crossing safe:

- A signal that another clock samples comes straight from a register. A gate can glitch
  while its inputs change, and the other clock can sample the glitch.
- Bits that belong together cross only as a Gray code, of which one bit changes at a time,
  or stay still while the other clock reads them. More synchroniser stages do not make
  a changing word safe.
- Both sides of a FIFO are reset together, and each reset is released in its own clock.

The registers of each synchroniser carry the attribute `ASYNC_REG`. Vivado then places the
two of a pair next to each other, which leaves the first one the longest time to settle.
Other tools ignore the attribute; keep the pairs together there by a placement constraint.

The constraints of the design have to bound the crossing paths, for example with
`set_max_delay -datapath_only` at the shorter of the two clock periods, as the generated
chiplet package does.

*Added 2026-12-23:* up to release 4.3.0 the FIFO broke the first rule. Gates formed the
Gray code of its pointers behind the binary counter. A sampled glitch can stand for a
pointer that the FIFO never had: a word can be lost, or one read that was not yet written.
The structure was found by a check of the netlist, not by a failure on a device. A design
that uses `sc_async_fifo` or a bridge from `ChipletGenerator` between two clocks should be
built again with the repaired file. Vivado's `report_cdc` shows the old structure as
CDC-10.

## Architecture: `sc_dense_layer_top.v`

The core building block is a fully-connected layer:

```text
                ┌─────────────────────────────────┐
  N inputs ──►  │  N×M AND gates (weight multiply) │
                │  M MUX trees (weighted sum)       │
                │  M LIF neurons (integrate-fire)   │
                │  M spike outputs                  │
                └─────────────────────────────────┘
```

### Port map

```verilog
module sc_dense_layer_top #(
    parameter N_INPUTS  = 50,
    parameter N_NEURONS = 128,
    parameter BIT_WIDTH = 16    // Q8.8
)(
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire [BIT_WIDTH-1:0]    I_in     [0:N_INPUTS-1],
    input  wire [BIT_WIDTH-1:0]    weights  [0:N_NEURONS*N_INPUTS-1],
    output wire                    spike_out[0:N_NEURONS-1],
    output wire [BIT_WIDTH-1:0]    V_out    [0:N_NEURONS-1]
);
```

The port map above does not match `hdl/sc_dense_layer_top.v`: that module has
the parameters `N_INPUTS = 3`, `N_NEURONS = 5`, `STREAM_LEN = 4096` and
`DATA_WIDTH = 16`, and the ports `clk`, `rst_n`, `start`, `done`, `x_inputs`,
`weight_values`, `y_min`, `y_max`, `spike_out` and `spike_valid`.

### Timing

- **Latency**: 2 clock cycles (1 for multiply+MUX, 1 for LIF update)
- **Throughput**: 1 result per L clocks (L = bitstream length)
- **Clock rate**: 100-200 MHz on iCE40, up to 400 MHz on ECP5
  - No source was found for these figures. Measured on 2026-11-10 for
    `sc_lif_neuron.v` alone, every port on I/O, seed 1: 32.05 MHz on iCE40
    HX8K (Yosys 0.33, nextpnr-ice40, package ct256) and 45.83 MHz on ECP5-85
    (Yosys 0.33 `synth_ecp5`: 189 LUT4, 2 MULT18X18D, 49 flip-flops;
    nextpnr-ecp5, package CABGA381).

## Synthesis flow

SC-NeuroCore uses Yosys (open-source) for synthesis:

```bash
# Step 1: Synthesise for iCE40
yosys -p "read_verilog hdl/sc_lif_neuron.v; synth_ice40 -top sc_lif_neuron; stat"

# Step 2: Place and route
nextpnr-ice40 --hx8k --json sc_lif_neuron.json --asc sc_lif_neuron.asc

# Step 3: Generate bitstream
icepack sc_lif_neuron.asc sc_lif_neuron.bin

# Step 4: Program FPGA
iceprog sc_lif_neuron.bin
```

For ECP5:

```bash
yosys -p "read_verilog hdl/sc_dense_layer_top.v; synth_ecp5 -top sc_dense_layer_top; stat"
nextpnr-ecp5 --85k --json sc_dense_layer_top.json --lpf constraints.lpf --textcfg sc_dense_layer_top.config
ecppack sc_dense_layer_top.config sc_dense_layer_top.bit
```

## Co-simulation verification

Before deploying to hardware, verify the Verilog against the Python
bit-true model using Verilator:

```bash
# Build testbench
verilator -Wall --cc hdl/sc_lif_neuron.v --exe tb_cosim.cpp --build

# Generate test vectors from Python
python -c "from sc_neurocore import FixedPointLIFNeuron; ..."

# Run and compare
./obj_dir/Vsc_lif_neuron
python compare_outputs.py  # cycle-by-cycle comparison
```

The Python `FixedPointLIFNeuron` is bit-exact to the Verilog. Every
intermediate value (multiply, shift, clamp) matches. If co-simulation
fails, the hardware will not reproduce the software.

See Tutorial 09 for the complete co-simulation flow.

## Q8.8 fixed-point design

All hardware arithmetic uses Q8.8 (16-bit signed, 8 fractional bits):

```text
Multiply: (A × B) >> 8
  - A, B are int16 (Q8.8)
  - Product is int32
  - Right-shift by 8 realigns the binary point
  - Saturate to int16 range [-32768, 32767]

Add: A + B
  - Direct int16 addition
  - Overflow handled by saturation

Compare: A >= THRESHOLD
  - Simple signed comparison
  - THRESHOLD = 256 = 1.0 in Q8.8
```

### Overflow prevention

The LIF neuron's voltage can grow without bound under sustained
input. The hardware clamps voltage to the int16 range:

```verilog
// Saturation logic in sc_lif_neuron.v
wire signed [31:0] product = leak_k * V_mem;
wire signed [15:0] leak_term = (product > 32'sh7FFF_FF) ? 16'sh7FFF :
                                (product < -32'sh8000_00) ? -16'sh8000 :
                                product[23:8];
```

## LFSR random number generation

SC requires random bitstreams. The `sc_lfsr_16bit.v` module generates
pseudo-random sequences using a 16-bit linear feedback shift register:

(There is no separate `sc_lfsr_16bit.v` in `hdl/`; this LFSR is implemented
inside `hdl/sc_bitstream_encoder.v`, which uses the polynomial and taps below.
The period of 65,535 was checked by stepping those taps from the seed 0xACE1.)

```text
Polynomial: x¹⁶ + x¹⁴ + x¹³ + x¹¹ + 1
Period: 65,535 (2¹⁶ - 1)
Taps: bits 15, 13, 12, 10
```

Each encoder needs its own LFSR with a different seed to ensure
independence. Correlated random numbers cause systematic errors in
SC arithmetic.

## Resource scaling

For an N-input, M-neuron network:

| Resource | Formula | 50→128 example |
|----------|---------|---------------|
| LUTs (AND gates) | N × M | 6,400 |
| LUTs (MUX trees) | M × log₂(N) | ~768 |
| LUTs (LIF neurons) | M × ~120 | ~15,360 |
| FFs (LIF state) | M × 48 | 6,144 |
| LFSRs | N + M | 178 |
| **Total LUTs** | | **~22,500** |

An iCE40 HX8K has 7,680 LUTs → fits a 20→32 layer.
An ECP5-85K has 83,640 LUTs → fits a 100→256 layer.

## Power estimation

SC power is dominated by switching activity (toggle rate ≈ 50%):

```text
P = C_eff × V² × f × N_gates × activity

For iCE40 at 100 MHz, 1.2V:
  C_eff ≈ 5 fF per LUT
  Activity ≈ 0.5 (stochastic bitstreams toggle ~50%)
  N_gates = 22,500
  P ≈ 5e-15 × 1.44 × 1e8 × 22,500 × 0.5
  P ≈ 8.1 mW
```

This is an estimate of the switching in the logic only, with an assumed capacitance.
It leaves out routing, clock tree, memory and leakage. No power was measured on a
device, and no fixed-point network was estimated in the same way, so the figure
does not say how much SC saves.

## Design rules for SC hardware

1. **One LFSR per encoder** — shared LFSRs create correlation
2. **Minimum L=64 for meaningful computation** — the standard deviation of a
   stream is at most 1/(2√L), which is 0.063 or 4 bits at L=64
3. **L=256 is a common compromise** — 0.031 or 5 bits; each further bit of
   precision needs four times the length
4. **Clock gating on idle neurons** — neurons that haven't spiked recently
   can be clock-gated to save power
5. **Weight memory**: store Q8.8 weights in BRAM, not LUT-based registers,
   for networks larger than ~1K weights

## Further reading

- Tutorial 09: Hardware Co-simulation
- Tutorial 13: Fixed-Point Arithmetic
- Tutorial 14: Network Export & Deployment
- Hardware Guide: `docs/hardware/HARDWARE_GUIDE.md`
- FPGA Toolchain: `docs/hardware/FPGA_TOOLCHAIN_GUIDE.md`
