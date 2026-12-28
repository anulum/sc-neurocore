<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 41: Estimate an FPGA Design

`estimate` turns the sizes of a network into look-up tables, multipliers, block RAM, power and energy
for four FPGA targets. It needs no synthesis tool and answers at once. The answer is a rough one:
it compares variants of a network with each other, and it is no substitute for a synthesis. The
section [What the numbers are worth](#what-the-numbers-are-worth) says what is measured and what is
assumed.

## A first estimate

```python
from sc_neurocore.energy import estimate

report = estimate([(64, 32), (32, 10)], target="artix7", bitstream_length=256)
print(report.summary())
```

```text
SC-NeuroCore Energy Estimate — artix7
=======================================================

  layer_0: 64->32 (2048 syn, L=256) -> 36702 LUTs, 6.42 mW
  layer_1: 32->10 (320 syn, L=256) -> 6648 LUTs, 1.16 mW

  Infrastructure: 272 LUTs

  Total LUTs:     43,622
  Total FFs:      44,325
  Multipliers:    168
  Total BRAM:     4.0 KB
  Dynamic power:  7.63 mW
  Latency:        516 cycles
  Energy/inf:     39.39 nJ
  Clock:          100 MHz
  Utilization:    68.8%
  Fits on target: YES
```

A layer is given by its inputs and its neurons. The clock is 100 MHz unless you pass
`clock_mhz`. One inference takes the bitstream length and two more cycles for each layer.

## Which target is large enough

```python
network = [(64, 32), (32, 10)]
for target in ("ice40", "ecp5", "artix7", "zynq"):
    r = estimate(network, target=target)
    print(f"{target:7} {r.total_luts:6} LUTs  {r.utilization_pct:6.1f} %  "
          f"{r.total_multipliers:3} multipliers  {r.energy_per_inference_nj:5.1f} nJ  fits: {r.fits_on_target}")
```

```text
ice40   138514 LUTs  1803.6 %    0 multipliers  257.3 nJ  fits: False
ecp5     69337 LUTs    82.9 %  168 multipliers   86.6 nJ  fits: False
artix7   43622 LUTs    68.8 %  168 multipliers   39.4 nJ  fits: True
zynq     43622 LUTs    82.0 %  168 multipliers   39.4 nJ  fits: True
```

`fits_on_target` asks four questions: do the look-up tables suffice, do the multipliers, does the
block RAM, and is the clock at most the maximum of the target. `utilization_pct` is the share of the
look-up tables only. The summary names what is exceeded:

```python
large = estimate([(784, 128), (128, 10)], target="artix7")
print(large.summary().splitlines()[-1].strip())
print(f"{large.total_luts:,} LUTs, {large.total_multipliers} multipliers")
```

```text
Fits on target: NO — exceeds the LUT and multiplier budget
1,635,431 LUTs, 552 multipliers
```

Every weight of this layer gets a random number generator and a gate of its own, so a network with
100,000 weights does not fit.
[Network compilation](../guides/network_compilation.md) describes the folded design, which computes
the neurons one after another.

## A design that works on events

`event_driven=True` puts the smaller event-driven neuron in the place of the clocked one and adds the
encoder and the router for address events. Its gates count as switching in 10 % of the cycles instead of
50 %. No shipped layer is built that way, so this row is a sum of measured blocks and no measured design.

```python
clocked = estimate(network, target="artix7")
events = estimate(network, target="artix7", event_driven=True)
for name, r in (("clocked", clocked), ("events", events)):
    print(f"{name:8} {r.total_luts:6} LUTs  {r.total_dynamic_power_mw:.3f} mW")
```

```text
clocked   43622 LUTs  7.634 mW
events    42547 LUTs  1.489 mW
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
L=   64    132 cycles    10.1 nJ
L=  256    516 cycles    39.4 nJ
L= 1024   2052 cycles   156.6 nJ
```

## What is counted

| Part | Look-up tables, multipliers and flip-flops |
|------|--------------------------------------------|
| Layer | the counter of the run |
| Input | its bitstream encoder |
| Weight | its bitstream encoder, its gate and its share of the sum |
| Neuron | the block that turns the sum into a current, and `sc_lif_neuron` |
| Once | the register interface; with `event_driven=True` also the encoder and the router of address events |

- **Block RAM:** 16 bits for each weight of a layer with more than 1,024 weights.
- **Dynamic power:** capacitance of a look-up table × voltage² × clock × look-up tables × share of
  the cycles in which they switch.
- **Not counted:** static power, the power of the multipliers, routing, and the memory traffic of the
  block RAM.

## What the numbers are worth

The look-up tables are fitted to syntheses of `sc_dense_matrix_layer`, the layer that the package ships.
[Energy Estimation](../api/energy.md#what-the-block-costs-are-worth) has the costs of each target and how
far they lie beside the measured layers. The flip-flops and the multipliers agree exactly. Take another
word length, another neuron or a layer of your own, and the estimate no longer describes your design.

The clock is the weak point. The estimate counts with the one you pass, and no routed layer reached
100 MHz. The line `Clock` says so, and you can count with a clock that a layer did reach:

```python
reached = estimate(network, target="ecp5").routed_clock_mhz
slow = estimate(network, target="ecp5", clock_mhz=reached)
print(slow.clock_text())
print(f"{slow.total_latency_cycles / slow.clock_freq_mhz:.1f} µs, "
      f"{slow.total_dynamic_power_mw:.2f} mW, {slow.energy_per_inference_nj:.1f} nJ")
```

```text
39 MHz
13.2 µs, 6.56 mW, 86.6 nJ
```

A slower clock needs less power for a longer time, so the energy stays the same.

The power is rougher than the look-up tables it is made of. Only a measurement on the board, or the
power report of the vendor's tool with the activity of your design, gives a number to publish. Before you
choose a device, run the synthesis of your design:

```bash
cd hdl
yosys -p "read_verilog -sv sc_bitstream_encoder.v sc_bitstream_synapse.v sc_dotproduct_to_current.v \
          sc_lif_neuron.v sc_dense_matrix_layer.v; synth_ecp5 -top sc_dense_matrix_layer; stat"
```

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
