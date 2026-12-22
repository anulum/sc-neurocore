<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Reference of the optimiser
-->

# SNN Optimiser

Passes that remove neurons and layers without work from a spiking network: neurons that never fire, neurons that
repeat another one, and linear layers that can be multiplied into the next one.

```python
import numpy as np
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, optimize

rates = np.array([0.2, 0.0, 0.1])  # the second neuron never fired
graph = SNNGraph(
    layers=[
        LayerNode("hidden", 2, 3, np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]), firing_rates=rates),
        LayerNode("output", 3, 1, np.ones((1, 3))),
    ]
)
smaller, report = optimize(graph)
print(report.summary())
```

```text
SNN Optimizer: 9 -> 6 params (1.50x compression)
  Neurons: 4 -> 3
  [dead_neuron_elimination] removed 1 neurons, fused 0 layers
  [redundancy_elimination] removed 0 neurons, fused 0 layers
  [layer_fusion] removed 0 neurons, fused 0 layers
```

[Tutorial 66](../tutorials/66_snn_optimizer.md) explains each pass and when it leaves the output unchanged.

::: sc_neurocore.snn_optimizer
    options:
      show_root_heading: true
