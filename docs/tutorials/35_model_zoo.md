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

The inputs and weights of all ten networks are chosen so that every population fires and none fires in every step. The
[API page](../api/model_zoo.md) lists the rates. They are not those of the sources, whose neurons, sizes and synapses
differ.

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

## 4. Reproduce the Starting Connections

Call the same builder twice. Its seeds determine which neurons connect and the
weights of those connections. Each projection stores a row of outgoing
connections for each source neuron. Compare the row boundaries, target
indices and weights, since equal weights alone could hide different wiring.

```python
import numpy as np

from sc_neurocore.model_zoo import dvs_gesture_classifier, mnist_classifier, shd_speech_classifier

for build in (mnist_classifier, shd_speech_classifier, dvs_gesture_classifier):
    first, second = build(), build()
    for a, b in zip(first.projections, second.projections, strict=True):
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.data, b.data)
        assert not np.shares_memory(a.data, b.data)
    print(build.__name__, len(first.projections))
```

```text
mnist_classifier 2
shd_speech_classifier 3
dvs_gesture_classifier 2
```

The third connection in the speech network is needed because the middle
layer also feeds back into itself. These builders initialise sparse
connections. A run that used the dense initial weights from earlier
releases will have a different starting point.

For digit recognition, use the [MNIST model card](../model_cards/mnist_conv.md).
It gives the digest of the trained convolutional network and the command
to run it from a source checkout. The wheel contains the network builders.
The trained checkpoints stay in the source repository.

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
