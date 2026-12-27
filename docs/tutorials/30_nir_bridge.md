<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 30: Exchange Networks With Other Programs

[NIR](https://neuroir.org/) is a file format in which programs for spiking networks exchange their models. A
network is a graph: its nodes are layers and neurons with their parameters, its edges say what is connected.
Several training programs write it. SC-NeuroCore reads such a graph, runs it, writes it again, and turns graphs
of supported nodes into Verilog.

The examples build on one another; run them in order. They need the reference package of the format:

```bash
pip install "sc-neurocore[nir]"
```

## 1. Read a graph

Usually another program gives you the graph or the file. Here it is made by hand:

```python
import nir
import numpy as np
from sc_neurocore.nir_bridge import from_nir, to_nir

graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(input_type={"input": np.array([3])}),
        "weights": nir.Affine(weight=np.array([[0.8, 0.4, 0.2], [0.3, 0.9, 1.0]]), bias=np.zeros(2)),
        "neurons": nir.LIF(tau=np.full(2, 20.0), r=np.ones(2), v_leak=np.zeros(2), v_threshold=np.full(2, 0.7)),
        "output": nir.Output(output_type={"output": np.array([2])}),
    },
    edges=[("input", "weights"), ("weights", "neurons"), ("neurons", "output")],
)
network = from_nir(graph, dt=1.0)
print(network.summary())
for note in network.interchange_notes:
    print(f"{note.kind}: {note.detail}")
```

```text
SCNetwork: 4 nodes, 3 edges
  input: SCInputNode
  weights: SCAffineNode
  neurons: SCLIFNode
  output: SCOutputNode
  inputs: ['input']
  outputs: ['output']
assumed: NIR stores no timestep; dynamics use dt=1.0 supplied to the importer
assumed: NIR stores no reset rule; spiking nodes use 'reset' (this bridge defaults to 'reset' to v_reset)
```

A graph says how neurons behave in continuous time. It says neither which time step to use nor what exactly happens
at a spike. The notes tell what the import has assumed. `from_nir` also takes the path of a file.

## 2. Run it

`step` advances the network by one step and `run` by many with the same input. The state stays until `reset`:

```python
current = {"input": np.array([1.0, 0.5, 0.2])}
spikes = np.array(network.run(current, steps=100)["output"])
for neuron in range(2):
    print(f"neuron {neuron} fires at", np.flatnonzero(spikes[:, neuron]))
```

```text
neuron 0 fires at [21 43 65 87]
neuron 1 fires at [26 53 80]
```

The potential follows `v += ((v_leak - v) + r * input) * dt / tau`. A neuron fires when it is above the threshold,
not at it.

## 3. Write it

```python
to_nir(network, "network.nir")
again = from_nir("network.nir")

same = np.array_equal(np.array(again.run(current, steps=100)["output"]), spikes)
print("the same spikes from the file:", same)
print("time constants:", nir.read("network.nir").nodes["neurons"].tau)
```

```text
the same spikes from the file: True
time constants: [20. 20.]
```

The file also holds the time step and the kind of reset, as extra data of SC-NeuroCore. Do not expect another program
to use them. The state is not in the file: a network that is read from it starts at rest.

## 4. Feedback

When the edges form a circle, the edge that closes it gets a delay of one step:

```python
nodes = {
    "input": nir.Input(input_type={"input": np.array([2])}),
    "neurons": nir.CubaLIF(
        tau_mem=np.full(2, 20.0), tau_syn=np.full(2, 10.0), r=np.ones(2),
        v_leak=np.zeros(2), v_threshold=np.ones(2), w_in=np.ones(2),
    ),
    "output": nir.Output(output_type={"output": np.array([2])}),
}
for strength in (0.0, -2.0):
    circle = nir.NIRGraph(
        nodes={**nodes, "inhibition": nir.Linear(weight=strength * (1 - np.eye(2)))},
        edges=[
            ("input", "neurons"), ("neurons", "inhibition"), ("inhibition", "neurons"), ("neurons", "output"),
        ],
    )
    recurrent = from_nir(circle, dt=1.0)
    counts = np.sum(recurrent.run({"input": np.array([1.6, 1.5])}, steps=200)["output"], axis=0)
    print(f"mutual inhibition {strength}: spikes {counts.astype(int)}")
print(recurrent.summary().splitlines()[-3])
```

```text
mutual inhibition 0.0: spikes [9 8]
mutual inhibition -2.0: spikes [8 7]
  recurrent: ['inhibition']
```

## 5. From another program

The same numbers do not mean the same thing everywhere. Compare a few runs of both programs before you rely on an
import, and look at three points:

- **The time step.** `dt` has to be the step of the program that wrote the graph, in the unit of its time constants.
- **The reset.** By default a neuron goes to `v_reset`. `reset_mode="subtract"` takes the threshold away instead, and
  `"snntorch-subtract"` does it as snnTorch does.
- **The resistance `r`.** Some programs put a factor with the time step into it.

For snnTorch there are two functions that settle these points themselves, `from_snntorch` and `to_snntorch`, for
chains of its layers `Linear`, `Leaky` and `Synaptic` in double precision. The [integration
guide](../guides/nir_integration.md) shows them. It also names the programs and versions with which the exchange is
tested, and what is known to differ.

## 6. All kinds of nodes

| Node | What it does |
|------|--------------|
| `Input`, `Output` | where values enter and leave |
| `Affine`, `Linear`, `Scale` | weights with a bias, weights, one factor for each value |
| `Conv1d`, `Conv2d`, `SumPool2d`, `AvgPool2d` | convolutions and pooling |
| `Flatten` | changes the shape |
| `Delay` | holds values back; the time is rounded to whole steps |
| `Threshold` | gives a one above the threshold |
| `IF`, `LIF`, `CubaLIF` | neurons without a leak, with a leak, and with a filter for the input |
| `I`, `LI`, `CubaLI` | the same without spikes |

`from_nir` reads all eighteen kinds of version 1.0.8 of the format, and graphs within graphs.

## 7. To Verilog

`to_hardware` turns the network into Verilog with numbers in fixed point:

```python
result = network.to_hardware(module_name="small_network", data_width=16, fraction=8)
print(result.q_format, "-", result.total_neurons, "neurons,", result.total_synapses, "synapses,", result.interconnect)
print("modules of neurons:", list(result.neuron_modules))
print("notes:", result.warnings)

with open("small_network.v", "w", encoding="utf-8") as stream:
    stream.write(result.top_module)
```

```text
Q8.8 - 2 neurons, 6 synapses, direct
modules of neurons: ['lif']
notes: []
```

The result holds more than the top module: `neuron_modules`, `weight_rom` and the modules of the bitstream sources.
From the shell, `sc-neurocore compile-nir network.nir --target artix7 -o build/` writes all of them. Only the reset
to `v_reset` can be built; the two others are refused.

The Verilog computes with rounded numbers, so its spikes can differ from those above. Compare them in a simulation,
and see the [compilation guide](../guides/nir_fpga_compilation.md) for the number formats and the ways to connect
the neurons.

## Further reading

- [NIR bridge](../api/nir_bridge.md) lists the parameters, the notes and the files that are refused.
- `examples/nir_roundtrip_demo.py` in a source checkout is a complete program.
- [Tutorial 09: Compare the Python Model With the Hardware](09_hardware_cosimulation.md) shows such a simulation.
- J. E. Pedersen and others: Neuromorphic intermediate representation: A unified instruction set for interoperable
  brain-inspired computing. Nature Communications 15, 8122, 2024.
