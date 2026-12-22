<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Tutorial 66: optimiser passes for spiking networks
-->

# Tutorial 66: Optimiser Passes for Spiking Networks

A trained network can hold neurons that do no work. The optimiser removes them before you generate hardware from
the network, so that the design has fewer weights to store. This tutorial shows the three passes and what each of
them can change.

The output under each example is what the example prints. `tests/test_docs_printed_examples.py` compares it.

## Describe the network

`SNNGraph` is a list of layers. The weights of a layer have one row for each neuron and one column for each input.
The firing rates come from a run of the network on data that resembles its later use.

```python
import numpy as np
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, optimize

rng = np.random.default_rng(42)
hidden = rng.normal(0.0, 0.1, size=(64, 100))
hidden[40] = hidden[8]  # two neurons with the same weights
rates = rng.uniform(0.02, 0.2, size=64)
rates[:6] = 0.0  # six neurons never fired

graph = SNNGraph(
    layers=[
        LayerNode("hidden", 100, 64, hidden, firing_rates=rates),
        LayerNode("output", 64, 10, rng.normal(0.0, 0.2, size=(10, 64))),
    ]
)
smaller, report = optimize(graph)
print(report.summary())
```

```text
SNN Optimizer: 7040 -> 6270 params (1.12x compression)
  Neurons: 74 -> 67
  [dead_neuron_elimination] removed 6 neurons, fused 0 layers
  [redundancy_elimination] removed 1 neurons, fused 0 layers
  [layer_fusion] removed 0 neurons, fused 0 layers
```

`optimize` works on a copy. The given graph stays as it is.

## The passes

| Pass | What it removes | When the output stays the same |
| --- | --- | --- |
| `dead_neuron_elimination` | Neurons with a firing rate of at most 0.001 | They never fire on the later data either |
| `redundancy_elimination` | Neurons whose weights nearly equal those of another one | The weights are equal and the neurons draw no noise of their own |
| `layer_fusion` | Layers without a threshold (`neuron_type="linear"`) | Always, up to rounding |

The last layer holds the outputs of the network. No pass removes neurons from it.

A pass that computes new weights stores them in double precision, also when the network held small integers. Bring
them back to the number format of your hardware after the last pass: two merged 8-bit weights can need nine bits.

### Dead neurons

A neuron that did not fire on your data can fire on other data. Measure the rates on data that covers the later use,
and compare the accuracy of both networks before you replace one by the other. The pass leaves linear layers alone:
their neurons do not spike, so a rate says nothing about them.

### Neurons with the same weights

Two neurons with equal weights receive the same input and fire together. One of them stays, and the next layer adds
the outgoing weights of both:

```python
import numpy as np
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, redundancy_elimination

graph = SNNGraph(
    layers=[
        LayerNode("hidden", 2, 3, np.array([[0.6, 0.1], [0.6, 0.1], [1.2, 0.2]])),
        LayerNode("output", 3, 1, np.array([[1.0, 0.9, 0.5]])),
    ]
)
redundancy_elimination(graph)
print(graph.layers[0].weights)
print(graph.layers[1].weights)
```

```text
[[0.6 0.1]
 [1.2 0.2]]
[[1.9 0.5]]
```

The third neuron stays. Its weights point the same way, but they are twice as large, so it fires more often. For
weights that are nearly equal the pass keeps their mean, and the output can change a little.
`correlation_threshold` sets how close they have to be.

### Linear layers

A layer without a threshold hands on its weighted sum. Two matrix products then become one:

```python
import numpy as np
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, layer_fusion

graph = SNNGraph(
    layers=[
        LayerNode("projection", 3, 2, np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]]), "linear"),
        LayerNode("spiking", 2, 2, np.array([[0.5, 0.5], [1.0, 0.0]])),
    ]
)
layer_fusion(graph)
print([layer.name for layer in graph.layers])
print(graph.layers[0].weights)
```

```text
['projection+spiking']
[[0.5 1.  0.5]
 [1.  0.  1. ]]
```

A layer of spiking neurons is never fused, whether it fires or not. A silent layer passes nothing on, while the
product of the weights would.

## Choose the passes

Name the passes in the order in which they shall run. Another name is refused:

```python
import numpy as np
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, optimize

graph = SNNGraph(layers=[LayerNode("output", 2, 2, np.eye(2))])
_, report = optimize(graph, passes=["dead_neuron_elimination"])
print([result.name for result in report.pass_results])
try:
    optimize(graph, passes=["prune"])
except ValueError as refusal:
    print("refused:", str(refusal).split(";")[0])
```

```text
['dead_neuron_elimination']
refused: unknown optimiser pass 'prune'
```

## What a smaller network saves

The report counts weights and neurons. How many logic cells, memory blocks or milliwatts a design saves depends on the
device and on the generated architecture: generate the hardware for both networks and compare the reports of the
synthesis tool. The [hardware guide](../guides/SC_FOR_HARDWARE_ENGINEERS.md) shows the way there.
