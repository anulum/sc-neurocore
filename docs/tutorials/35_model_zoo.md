<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Tutorial 35: ready networks of the model zoo
-->

# Tutorial 35: Model Zoo

The model zoo holds ten ready networks. Each builder returns a `Network` with its populations, connections, Poisson
input and spike monitors, so it runs at once. The builders follow the structure of a published network at a smaller size.
None of them is trained, and none reproduces the results of its source.

| Builder | Neurons | Structure | After |
|---|---:|---|---|
| `mnist_classifier` | 922 | 784 → 128 → 10 | Zenke & Ganguli 2018 |
| `shd_speech_classifier` | 976 | 700 → 256 (recurrent) → 20 | Cramer et al. 2022 |
| `dvs_gesture_classifier` | 523 | 256 → 256 → 11 | Amir et al. 2017 |
| `brunel_balanced_network` | 1000 | sparse excitation and inhibition, 4:1 | Brunel 2000 |
| `cortical_column` | 250 | four layers, excitatory and inhibitory | Potjans & Diesmann 2014 |
| `central_pattern_generator` | 40 | four pairs of half-centres in a ring | Ijspeert 2008 |
| `decision_making_circuit` | 580 | two competing pools with shared inhibition | Wang 2002 |
| `working_memory_circuit` | 500 | ring with slow excitation | the project's own |
| `auditory_processing` | 80 | cochlea → onset → integration | Goodman & Brette 2010 |
| `visual_cortex_v1` | 600 | eight orientations, simple → complex | Hubel & Wiesel 1962 |

The [Model Zoo API page](../api/model_zoo.md) lists the parameters and connections of each network.

## 1. Run a Network

```python
from sc_neurocore.model_zoo import brunel_balanced_network

network = brunel_balanced_network(n_exc=80, n_inh=20)
network.run(duration=0.1, dt=0.001)  # seconds

for monitor in network.spike_monitors:
    print(monitor.label, monitor.count)
```

```text
exc_spikes 489
inh_spikes 111
```

Each builder sets the seed, so two runs of the same network give the same spikes. The parameter `eta` sets the external
input of this network and `g` the strength of its inhibition; the rate rises with the first and falls with the second.

The inputs of other networks do not fit as well. The outputs of the three classifiers fire in almost every step, at
about 980 spikes per second. In `cortical_column` the opposite holds: only one of its eight populations fires in the first
tenth of a second. Set the inputs yourself before you compare a network with its source.

## 2. Look Inside

```python
from sc_neurocore.model_zoo import central_pattern_generator

network = central_pattern_generator(n_oscillators=2)
print([(population.label, population.n) for population in network.populations])
print(len(network.projections), "projections,", len(network.stimuli), "inputs")
```

```text
[('cpg0_flex', 5), ('cpg0_ext', 5), ('cpg1_flex', 5), ('cpg1_ext', 5)]
6 projections, 4 inputs
```

## 3. Add a Monitor

A returned network can be extended before it runs:

```python
from sc_neurocore.model_zoo import dvs_gesture_classifier
from sc_neurocore.network import SpikeMonitor

network = dvs_gesture_classifier()
hidden = SpikeMonitor(network.populations[1], label="hidden")
network.add(hidden)
network.run(duration=0.02, dt=0.001)
print(hidden.count > 0)
```

```text
True
```

## 4. The Shipped Weights Are Random, Not Trained

`load_pretrained` builds one of the three classifiers and sets its weights from a file. Its name promises more than the
files hold: they are initial weights, drawn once from a uniform distribution within half the limit of Glorot and
Bengio, `0.5 * sqrt(6 / (inputs + outputs))`. No data set was used, and the networks do not classify anything.

```python
import numpy as np

from sc_neurocore.model_zoo import load_pretrained

network = load_pretrained("mnist")
for projection in network.projections:
    limit = 0.5 * np.sqrt(6 / (projection.source.n + projection.target.n))
    print(projection.source.n, projection.target.n, bool(np.abs(projection.data).max() <= limit))
```

```text
784 128 True
128 10 True
```

They serve as a fixed starting point, for example for a test that needs the same dense weights on every machine. The
repository does hold a network trained on MNIST, the convolutional `weights/conv_spiking_net_mnist.safetensors` with 98.91 % on
the test set. It is not in the installed package; `examples/12_load_pretrained_model.py` in a source checkout loads it.
The [model cards](../model_cards/index.md) describe every weight file of the repository.

## 5. Which Backend

All ten networks carry a `PoissonInput`, and the Rust network runner does not support an input inside the network. With
`backend="rust"` they raise `NotImplementedError`; the default, `backend="auto"`, runs them in Python:

```python
from sc_neurocore.model_zoo import mnist_classifier

try:
    mnist_classifier().run(duration=0.01, dt=0.001, backend="rust")
except NotImplementedError as error:
    print(str(error).split(";")[0])
```

```text
Rust backend does not support embedded stimuli (PoissonInput)
```

A Hodgkin-Huxley or Wang-Buzsáki neuron needs about half a millisecond of computing time for each step, so a tenth of a
second of `decision_making_circuit` takes about half a minute.

## Further Reading

- [Tutorial 31: Network Simulation Engine](31_network_simulation_engine.md) — populations, projections and backends
- [Tutorial 06: Brunel Network Translation](06_brunel_network_translation.md) — the same network in Brian2
- [Tutorial 03: Surrogate Gradient Training](03_surrogate_gradient_training.md) — how to train a network
