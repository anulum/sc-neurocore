<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 41: Estimate an FPGA Design

`estimate` turns the sizes of a network into look-up tables, block RAM, power and energy for
four FPGA targets. It needs no synthesis tool and answers at once. The answer is a rough one:
it compares variants of a network with each other, and it is no substitute for a synthesis. The
section [What the numbers are worth](#what-the-numbers-are-worth) gives the measured distance.

## A first estimate

```python
from sc_neurocore.energy import estimate

report = estimate([(64, 32), (32, 10)], target="artix7", bitstream_length=256)
print(report.summary())
```

```text
SC-NeuroCore Energy Estimate — artix7
=======================================================

  layer_0: 64->32 (2048 syn, L=256) -> 8640 LUTs, 1.51 mW
  layer_1: 32->10 (320 syn, L=256) -> 2850 LUTs, 0.50 mW

  Infrastructure: 200 LUTs

  Total LUTs:     11,690
  Total FFs:      3,552
  Total BRAM:     4.0 KB
  Dynamic power:  2.05 mW
  Latency:        516 cycles
  Energy/inf:     10.56 nJ
  Clock:          100 MHz
  Utilization:    18.4%
  Fits on target: YES
```

A layer is given by its inputs and its neurons. The clock is 100 MHz unless you pass
`clock_mhz`. One inference takes the bitstream length and two more cycles for each layer.

## Which target is large enough

```python
network = [(64, 32), (32, 10)]
for target in ("ice40", "ecp5", "artix7", "zynq"):
    r = estimate(network, target=target)
    print(f"{target:7} {r.total_luts:5} LUTs  {r.utilization_pct:5.1f} %  "
          f"{r.total_dynamic_power_mw:5.2f} mW  {r.energy_per_inference_nj:5.1f} nJ  fits: {r.fits_on_target}")
```

```text
ice40   11690 LUTs  152.2 %   4.21 mW   21.7 nJ  fits: False
ecp5    11690 LUTs   14.0 %   2.83 mW   14.6 nJ  fits: True
artix7  11690 LUTs   18.4 %   2.05 mW   10.6 nJ  fits: True
zynq    11690 LUTs   22.0 %   2.05 mW   10.6 nJ  fits: True
```

`fits_on_target` asks three questions: do the look-up tables suffice, does the block RAM, and
is the clock at most the maximum of the target. `utilization_pct` is the share of the look-up
tables only. The summary names what is exceeded:

```python
large = estimate([(784, 128), (128, 10)], target="artix7")
print(large.summary().splitlines()[-1].strip())
print(f"{large.total_luts:,} LUTs, {large.total_bram_kb:.0f} KB of block RAM")
```

```text
Fits on target: NO — exceeds the LUT budget
156,094 LUTs, 198 KB of block RAM
```

Every weight of this layer gets a gate of its own, so a network with 100,000 weights does not fit.
[Network compilation](../guides/network_compilation.md) describes the folded design, which computes
the neurons one after another.

## A design that works on events

`event_driven=True` takes the smaller event-driven neuron and adds the encoder and the router for
address events. Its gates count as switching in 10 % of the cycles instead of 50 %.

```python
clocked = estimate(network, target="artix7")
events = estimate(network, target="artix7", event_driven=True)
for name, r in (("clocked", clocked), ("events", events)):
    print(f"{name:8} {r.total_luts:5} LUTs  {r.total_dynamic_power_mw:.3f} mW")
```

```text
clocked  11690 LUTs  2.046 mW
events   10380 LUTs  0.363 mW
```

The two shares of 10 % and 50 % are fixed. How often your network really spikes does not enter the
estimate, so the saving says nothing about your data.

## The bitstream length

A longer bitstream is more exact and takes more time. The power stays, so the energy grows with it:

```python
for length in (64, 256, 1024):
    r = estimate(network, target="artix7", bitstream_length=length)
    print(f"L={length:5}  {r.total_latency_cycles:5} cycles  {r.energy_per_inference_nj:6.1f} nJ")
```

```text
L=   64    132 cycles     2.7 nJ
L=  256    516 cycles    10.6 nJ
L= 1024   2052 cycles    42.0 nJ
```

## What is counted

| Part | Look-up tables | Flip-flops |
|------|----------------|------------|
| Neuron | 120, or 85 when event-driven | 48, or 32 |
| Encoder of an input | 40 | 16 |
| Weight | 1 | 0 |
| Sum over the inputs of a neuron | base-2 logarithm of the inputs | 0 |
| Register interface | 200, and 160 more when event-driven | not counted |

- **Block RAM:** 16 bits for each weight of a layer with more than 1,024 weights.
- **Dynamic power:** capacitance of a look-up table × voltage² × clock × look-up tables × share of
  the cycles in which they switch.
- **Not counted:** static power, multipliers, routing, and the memory traffic of the block RAM.

## What the numbers are worth

The costs in the table are assumptions. Set beside a synthesis of the shipped modules with Yosys
0.33 and `synth_ice40`, for 16-bit words, they are far too low on a device without multipliers:

| Design | Estimate | Synthesis for iCE40 |
|--------|----------|---------------------|
| `sc_lif_neuron` | 120 | 1,403 |
| `sc_dense_matrix_layer`, 4 inputs and 2 neurons | 412 | 3,472 |
| `sc_dense_matrix_layer`, 8 inputs and 4 neurons | 844 | 7,527 |
| `sc_dense_matrix_layer`, 16 inputs and 4 neurons | 1,200 | 8,615 |

For Artix-7 the neuron alone comes close, with 109 look-up tables and two DSP slices. The block that
turns the sum of a neuron into a current needs 729 more there, already with three inputs, and the
estimate leaves it out. [Energy Estimation](../api/energy.md) lists the blocks for each target.

Use the estimate to compare: twice the neurons, another bitstream length, another target. Before you
choose a device, run the synthesis:

```bash
yosys -p "read_verilog -sv hdl/sc_lif_neuron.v; synth_ice40 -top sc_lif_neuron; stat"
```

The power is as rough as the look-up tables it is made of. Only a measurement on the board, or the
power report of the vendor's tool with the activity of your design, gives a number to publish.

## Wrong input

Unknown targets, sizes that are not positive integers, and a clock that is not positive are refused:

```python
for wrong in ({"target": "stratix"}, {"clock_mhz": 0.0}, {"bitstream_length": 0}):
    try:
        estimate(network, **wrong)
    except ValueError as error:
        print(error)
```

```text
Unknown target 'stratix'. Options: ['ice40', 'ecp5', 'artix7', 'zynq']
clock_mhz must be finite and positive
bitstream_length must be a positive integer
```

## See also

- [Tutorial 43: Compare Platforms](43_platform_profiler.md)
- [Tutorial 72: Energy Accounting](72_energy_accounting.md)
- M. Horowitz: Computing's energy problem (and what we can do about it). ISSCC 2014.
