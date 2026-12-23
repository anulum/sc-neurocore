<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 14: Exporting a Network

This tutorial saves the weights of a small network, loads them into the Rust engine and writes
Verilog for its layers and for a neuron.

The examples build on one another; run them in order.

## 1. Save and load the weights

A NumPy archive holds the weights and the stream length. `from_exported_weights` checks shape and
range and encodes the weights as streams:

```python
import numpy as np
from sc_neurocore import VectorizedSCLayer

layers = [
    VectorizedSCLayer(n_inputs=4, n_neurons=3, length=512, seed=1),
    VectorizedSCLayer(n_inputs=3, n_neurons=2, length=512, seed=2),
]
np.savez("network.npz", length=512, layer0=layers[0].weights, layer1=layers[1].weights)

with np.load("network.npz") as stored:
    loaded = [
        VectorizedSCLayer.from_exported_weights(
            {"weight": stored[name]}, length=int(stored["length"]), seed=seed
        )
        for seed, name in enumerate(("layer0", "layer1"))
    ]
print([layer.weights.shape for layer in loaded])
print(all(np.array_equal(old.weights, new.weights) for old, new in zip(layers, loaded, strict=True)))
```

```text
[(3, 4), (2, 3)]
True
```

## 2. Use the weights in the Rust engine

The engine is a Python package. Give its layer the same weights:

```python
from sc_neurocore_engine import DenseLayer

engine = DenseLayer(4, 3, 4096, seed=1)
engine.set_weights(loaded[0].weights.tolist())
x = np.array([0.2, 0.4, 0.6, 0.8])
result = np.asarray(engine.forward(x.tolist(), seed=7))
print("close to the exact product:", np.abs(result - loaded[0].weights @ x).max() < 0.2)
```

```text
close to the exact product: True
```

## 3. Verilog for the layers

`VerilogGenerator` connects dense layers to a top module. A matrix with one row per neuron gives
every neuron weights of its own. They are unsigned 16-bit words, and 65535 stands for the
probability 1:

```python
from sc_neurocore.hdl_gen import VerilogGenerator

generator = VerilogGenerator(module_name="network_top", bus_width=4)
for number, layer in enumerate(loaded):
    words = np.round(layer.weights * 65535).astype(int).tolist()
    generator.add_layer("Dense", f"layer{number}", {"n_neurons": len(words), "weights": words})
generator.save_to_file("network_top.v")
verilog = generator.generate()
print(verilog.count("sc_dense_matrix_layer #("), "matrix layers in", verilog.split()[1])
```

```text
2 matrix layers in network_top
```

The layers of the generated module end in LIF neurons and pass spikes on, while a Python layer
returns the sums of its products. The two are therefore not the same network: simulate the Verilog
before you rely on it. The modules that it needs lie in the package under `hdl/primitives`:

```python
from sc_neurocore.hdl.resources import baseline_primitive_text

source = baseline_primitive_text("sc_dense_matrix_layer.v")
print("module sc_dense_matrix_layer" in source)
```

```text
True
```

## 4. Verilog for a neuron

`equation_to_fpga` translates the equation of a neuron. It returns a Python neuron and the
Verilog text:

```python
from sc_neurocore.compiler.equation_compiler import equation_to_fpga

neuron, verilog = equation_to_fpga(
    "dv/dt = -(v - v_rest) / tau + I",
    threshold="v >= v_threshold",
    reset="v = v_reset",
    params={"tau": 20.0, "v_rest": 0.0, "v_threshold": 1.0, "v_reset": 0.0},
    module_name="exported_neuron",
)
print(type(neuron).__name__, "module exported_neuron" in verilog)
```

```text
EquationNeuron True
```

## 5. Before you deploy

- Simulate the Verilog against its Python model: [Tutorial 09](09_hardware_cosimulation.md).
- Take area and clock rate from the reports of the synthesis tool for your device, and the power
  from a measurement on the board. This tutorial names no figures, because it runs neither.
- Choose the stream length by the error that your application allows:
  [Tutorial 19](19_sc_theory_deep_dive.md).

## Further reading

- [API: HDL Generation](../api/hdl_gen.md)
- [Deployment guide](../guides/deployment_guide.md)
- [NIR integration](../guides/nir_integration.md), for the exchange with other frameworks
