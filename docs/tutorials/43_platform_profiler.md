<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 43: Compare Platforms

`compare` sets a network in Python, in the Rust engine and on an FPGA side by side. **It measures
nothing.** The processor rows come from a rule of thumb and the FPGA rows from the
[estimate of Tutorial 41](41_energy_estimation.md). The table shows which order of magnitude to
expect. This page also shows how to measure your own network.

## The table

```python
import sc_neurocore_engine  # for the Rust row

from sc_neurocore.profiler import compare
from sc_neurocore.profiler.platform_profiler import format_table

network = [(64, 32), (32, 10)]
print(format_table(compare(network, bitstream_length=256)))
```

```text
Platform            Latency   Throughput      Power     Energy Notes
                       (ms)      (inf/s)       (mW)       (nJ)
---------------------------------------------------------------------------
fpga_artix7            0.01     193798.4       7.63      39.39 fits, 69% of the LUTs, at 100 MHz
fpga_ice40             0.01     193798.4      48.96     252.63 exceeds the LUT budget, 1771% of the LUTs, at 100 MHz (no routed layer reached more than 36 MHz)
rust                   0.42       2381.0   10000.00 4200000.00 assumes 0.1 µs per neuron and step
python                 4.20        238.1   10000.00 42000000.00 assumes 1 µs per neuron and step
```

The rows are sorted by energy. The Rust row needs the engine; without it, the row stands last and
says so. Each platform can be asked for by name, and every FPGA target of the
estimate has one:

```python
for r in compare(network, platforms=["fpga_ice40", "fpga_ecp5", "fpga_artix7", "fpga_zynq"]):
    print(f"{r.platform:12} {r.latency_ms * 1000:5.2f} µs  {r.energy_per_inf_nj:5.1f} nJ")
    print("            ", r.notes)
```

```text
fpga_artix7   5.16 µs   39.4 nJ
             fits, 69% of the LUTs, at 100 MHz
fpga_zynq     5.16 µs   39.4 nJ
             fits, 82% of the LUTs, at 100 MHz
fpga_ecp5     5.16 µs   87.4 nJ
             exceeds the multiplier budget, 84% of the LUTs, at 100 MHz (no routed layer reached more than 38 MHz)
fpga_ice40    5.16 µs  252.6 nJ
             exceeds the LUT budget, 1771% of the LUTs, at 100 MHz (no routed layer reached more than 36 MHz)
```

A name that is not known gives a row that says so, and no error:

```python
unknown = compare(network, platforms=["tpu"])[0]
print(unknown.available, unknown.notes)
```

```text
False Unknown platform 'tpu'
```

## Where the numbers come from

| Row | Time | Power |
|-----|------|-------|
| `python` | 1 µs for each neuron and time step | 10 W |
| `rust` | a tenth of the Python time | 10 W |
| `fpga_…` | bitstream length + 2 cycles for each layer, at 100 MHz | from the look-up tables |

Three things follow from that:

- **The weights do not count on the processor.** A layer with 10 inputs and one with 10,000 get the
  same time.
- **The rows do different work.** The processor rows run `duration / dt` time steps, 100 by default.
  The FPGA rows run one bitstream through each layer. The factor between them is therefore no
  advantage of the FPGA.
- **The FPGA rows are as rough as the estimate.** Its look-up tables follow from syntheses, but no
  routed layer reached the clock of 100 MHz, as the notes say.

```python
few, many = (compare([(inputs, 32)], platforms=["python"])[0] for inputs in (10, 10_000))
print(f"{few.latency_ms:.1f} ms, {many.latency_ms:.1f} ms")
```

```text
3.2 ms, 3.2 ms
```

## Measure your own network

For the processor a measurement takes a few lines. Run the network once before the clock starts, so
that imports and compilation do not count, and take the best of several runs:

```python
from time import perf_counter

from sc_neurocore.network import Network, Population, Projection, SpikeMonitor
from sc_neurocore.neurons import StochasticLIFNeuron


def build():
    source = Population(StochasticLIFNeuron, n=64, label="source")
    target = Population(StochasticLIFNeuron, n=32, label="target")
    return Network(source, target, Projection(source, target, weight=0.5, probability=0.5, seed=1), SpikeMonitor(target))


def seconds(backend, runs=3):
    build().run(0.1, dt=0.001, backend=backend)
    best = float("inf")
    for _ in range(runs):
        network = build()
        start = perf_counter()
        network.run(0.1, dt=0.001, backend=backend)
        best = min(best, perf_counter() - start)
    return best


measured = seconds("python")
print(measured > 0)
```

```text
True
```

`measured` holds the seconds for 100 steps on your machine. Use the same function with another
backend, and state the processor, the versions and the number of runs with every number you publish.
For an FPGA the time follows from the number of cycles and from the clock that place and route
reaches, and the power from a measurement on the board.

## How to choose

- **Python** while the network still changes: it is the reference for every other backend, and
  learning rules run there.
- **Rust** for long runs and large networks on a server, when the engine supports the model.
- **An FPGA** when the time of a step must be the same every time, or when there is no room or power
  for a processor. Check first with a synthesis that the network fits.

## See also

- [Tutorial 41: Estimate an FPGA Design](41_energy_estimation.md)
- [Platform Profiler](../api/profiler.md)
