<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Ready networks of the model zoo -->

# Model Zoo

**Module:** `sc_neurocore.model_zoo`

Ten functions build ready spiking networks: each returns a `Network` with its populations, projections, inputs and
monitors, ready for `network.run`. The structure follows a published network or circuit at a smaller size. The sizes,
weights and inputs are chosen here, so that every population fires and none fires in every step. The rates are not those
of the source, and no network is trained.

```python
from sc_neurocore.model_zoo import brunel_balanced_network

net = brunel_balanced_network(n_exc=800, n_inh=200)
net.run(1.0)  # one second
print(net.spike_monitors[0].count)
```

**One step is 1 ms.** Run the networks with the default `dt=0.001`. The neuron models have steps of different lengths,
so a population takes as many of them as make 1 ms: ten of `PospischilNeuron`, `GolombFSNeuron` and, with the step of
0.1 ms set here, `CompteWMNeuron`, two of `WangBuzsakiNeuron`, one of `HodgkinHuxleyNeuron` and `StochasticLIFNeuron`.
`HindmarshRoseNeuron` has no unit of time; its step is 0.1 of its own time.

**A synapse acts for one step.** A spike adds the weight of the connection to the input current of the target for one
step. There are no slow synaptic currents, so circuits whose source needs them do not show its behaviour.

## Rates

Spikes per second and neuron in the first 200 ms of each network with its default parameters, backend `python`.

| Network | Population | Rate |
|---|---|---:|
| `mnist_classifier` | input, hidden, output | 99, 53, 72 |
| `dvs_gesture_classifier` | input, hidden, output | 99, 53, 61 |
| `shd_speech_classifier` | input, recurrent, output | 50, 25, 25 |
| `brunel_balanced_network` | excitatory, inhibitory | 61, 57 |
| `cortical_column` | excitatory of L2/3, L4, L5, L6 | 6, 5, 7, 7 |
| | inhibitory of L2/3, L4, L5, L6 | 34, 34, 34, 35 |
| `central_pattern_generator` | flexors, extensors | 17 to 19, 17 to 20 |
| `decision_making_circuit` | pool A, pool B | 56, 60 |
| | nonselective, inhibitory | 36, 67 |
| `working_memory_circuit` | excitatory, inhibitory | 38, 38 |
| `auditory_processing` | cochlear, onset, integration | 43, 52, 37 |
| `visual_cortex_v1` | simple, complex cells | 42 to 46, 56 to 63 |

`tests/test_model_zoo_rates.py` holds every rate between 2 and 150.

---

## Architectures

### 1. mnist_classifier

**Structure:** 784 → `n_hidden` → 10, no connections within a layer
**Neurons:** `StochasticLIFNeuron` with a time constant of 10 ms and a threshold of 1, without noise
**Learning in networks of this kind:** Zenke & Ganguli, Neural Computation 30(6), 2018

- `n_hidden` (int, default=128): neurons of the layer in the middle
- `input_rate_hz` (float, default=100.0): rate of every input
- Connection probability: 0.3 (input → hidden), 0.5 (hidden → output)
- All connections between two layers have the same weight. With inputs of 100 Hz, or a hidden layer of 50 Hz, their mean
  current holds the next layer 20 % above its threshold: `w = 1000 · 1.2 / (connections · rate · 10 ms)`

Every input fires at the same rate, so the network shows no image. To show one, replace the input by one with a rate for
each pixel, and train the weights before you read a digit from the output.

---

### 2. dvs_gesture_classifier

**Structure:** 256 → 256 → `n_classes`
**Neurons:** as in the network for digits
**Data the sizes are meant for:** the gestures of Amir et al., CVPR 2017, seen through 16 × 16 fields of the camera

- `n_classes` (int, default=11): neurons of the output, one for each gesture
- `input_rate_hz` (float, default=100.0): rate of every input
- Connection probability: 0.2 (input → hidden), 0.4 (hidden → output)
- Weights by the same rule as above

Amir et al. classify the gestures with a convolutional network. This one is not theirs.

---

### 3. shd_speech_classifier

**Structure:** 700 → 256 with recurrent connections → 20, the channels and classes of the Spiking Heidelberg Digits
**Neurons:** `StochasticLIFNeuron`; the recurrent and the output layer have a time constant of 20 ms
**Data the sizes are meant for:** Cramer et al., IEEE TNNLS 33(7), 2022

- `input_rate_hz` (float, default=50.0): rate of every input
- Connection probability: 0.15 (input → recurrent), 0.1 (recurrent → recurrent), 0.3 (recurrent → output)
- With inputs of 50 Hz their mean current brings the recurrent layer to its threshold; at 30 Hz the layer adds a fifth of
  the threshold to itself and holds the output 20 % above its own

---

### 4. brunel_balanced_network

**Reference:** Brunel, J. Comput. Neurosci. 8(3), 2000, Sec. 2
**Topology:** Sparse random E/I with 4:1 ratio
**Neuron model:** StochasticLIFNeuron (excitatory and inhibitory)

| Component | Count | Notes |
|-----------|-------|-------|
| Populations | 2 | excitatory (n_exc), inhibitory (n_inh) |
| Projections | 4 | E→E, E→I, I→E, I→I (full 2×2 matrix) |
| Stimuli | 2 | `PoissonInput` for E and I, 1,000 sources for each neuron |
| Monitors | 2 | exc_spikes, inh_spikes |

**Parameters:**

- `n_exc` (int, default=800): Excitatory neurons
- `n_inh` (int, default=200): Inhibitory neurons
- `g` (float, default=5.0): Inhibitory strength ratio (|J_I| = g × J_E)
- `eta` (float, default=2.0): Rate of the external sources relative to the threshold rate, at which their mean current
  alone would hold a neuron at its threshold

Voltages are in units of the threshold: 1 stands for 20 mV, the reset of 0.5 for 10 mV. The time constant is 20 ms, the
rest after a spike two steps of 1 ms. Each pair of neurons is connected with probability 0.1. The delay of 1.5 is rounded
to two steps.

**What this network shows, and what not.** The paper has 12,500 neurons and an excitatory weight of 0.005 of the
threshold; this network has 1,000 and a weight of 0.1. The rates below are those of the excitatory neurons in half a
second. The first four rows are the pairs of `g` and `eta` of the paper's figure 8. CV is the mean coefficient of
variation of the intervals between spikes, 0 for a clock and 1 for a Poisson process.

| g | eta | Rate (Hz) | CV |
|--:|----:|----------:|---:|
| 3 | 2 | 240 | 0.26 |
| 4.5 | 0.9 | 51 | 0.75 |
| 5 | 2 | 61 | 0.76 |
| 6 | 4 | 67 | 0.88 |
| 5 | 0 | 0 | |

Strong inhibition makes the neurons fire less often and less regularly. Without external input the network is silent.
The global oscillations of the paper need its size, its weak connections and a step below 1 ms;
`benchmarks/brunel_translator.py` in a source checkout builds that network.

---

### 5. cortical_column

**After:** Potjans & Diesmann, Cerebral Cortex 24(3), 2014
**Structure:** four layers (L2/3, L4, L5, L6), each with an excitatory and an inhibitory population
**Neurons:** `PospischilNeuron` (excitatory, regular spiking), `GolombFSNeuron` (inhibitory, fast spiking)

- `n_layers` (int, default=6): layers to build, counted from the surface; at most four are there
- 50 excitatory neurons in each layer; 15 inhibitory ones in L2/3 and L4, 10 in L5 and L6
- Within a layer: E→I weight 2 with probability 0.2, I→E weight −3 with 0.2, E→E weight 1 with 0.1
- Between layers: L4→L2/3, L2/3→L5 and L5→L6, excitatory, weight 1.5 with probability 0.1
- Background: 1,500 to 2,900 sources of 8 Hz for each neuron, the numbers of the paper. Their weight is chosen here: the
  mean current is 2 for an excitatory and 3 for an inhibitory neuron, in the unit of the models

The neurons, the sizes and the connections are not those of the paper. [`CorticalColumn`](cortical_column.md) has its
connection probabilities, neurons and synapses, at any scale.

---

### 6. central_pattern_generator

**After:** models of walking with half-centres; review by Ijspeert, Neural Networks 21(4), 2008
**Structure:** pairs of a flexor and an extensor that inhibit each other; the flexors excite each other in a ring
**Neurons:** `HindmarshRoseNeuron` with b = 3, r = 0.005 and s = 4, five in each population

- `n_oscillators` (int, default=4): pairs of flexor and extensor
- Within a pair: weight −2 with probability 0.8, both ways
- Along the ring: weight 1 with probability 0.5
- Input of every population: 800 Hz, weight 5

The phases between the pairs follow from the weights. No gait is set, and none was looked for in the activity.

---

### 7. decision_making_circuit

**After:** Wang, Neuron 36(5), 2002
**Structure:** two selective pools with strong connections within, a nonselective pool, common inhibitory neurons
**Neurons:** `HodgkinHuxleyNeuron` (excitatory), `WangBuzsakiNeuron` (inhibitory)

- `n_per_pool` (int, default=240): neurons of each selective pool. The nonselective pool has a sixth of them and at least
  10, the inhibitory population a fourth and at least 15
- Within a pool weight 3, pool → inhibitory 0.2, inhibitory → pool −4, nonselective → all others 1
- Input of the three excitatory populations: 800 Hz, weight 5

In the paper slow excitation through NMDA receptors lets one pool win and stay active. The synapses here act for one step,
so both pools keep firing at similar rates and no decision is made. Give the pools different inputs to see the inhibition
between them at work.

---

### 8. working_memory_circuit

**After:** ring models of spatial memory; this network is the project's own and not the one of Compte et al. (2000)
**Structure:** excitatory neurons connected with their neighbours on a ring, inhibitory neurons connected at random
**Neurons:** `CompteWMNeuron` (excitatory), `WangBuzsakiNeuron` (inhibitory)

- `n_neurons` (int, default=500): four fifths of them excitatory
- On the ring: up to 20 neighbours on each side, weight 0.2
- E→I weight 0.4 with probability 0.3, I→E −0.1 with 0.3, I→I −2 with 0.2
- Input of the excitatory neurons: 800 Hz, weight 0.6. The model refuses voltages outside its range, which stronger
  inputs reach

Every excitatory neuron has the same input: there is no cue, and no bump of activity that would remember one. The page
[SC Compte Working Memory Network](sc_compte_wm_network.md) describes the approach to the published network.

---

### 9. auditory_processing

**After:** the first stages of hearing, in outline
**Structure:** cochlear → onset → integration; the onset population inhibits itself
**Neurons:** `HodgkinHuxleyNeuron` (cochlear, integration), `WangBuzsakiNeuron` (onset)

- `n_channels` (int, default=32): neurons of the first and of the second population; the third has half
- Cochlear → onset weight 3 with probability 0.4, within onset −2 with 0.2, onset → integration 3 with 0.3
- Input of the cochlear population: 800 Hz, weight 6

The connections are random and do not follow the order of the channels, so the network has no frequency selectivity. The
names of the populations say what they stand for in the pathway, not what was measured here.

---

### 10. visual_cortex_v1

**After:** Hubel & Wiesel, J. Physiol. 160, 1962; Carandini & Heeger, Nat. Rev. Neurosci. 13, 2012
**Structure:** for each orientation simple cells that excite complex cells; simple cells of different orientations
inhibit each other
**Neurons:** `HodgkinHuxleyNeuron` (simple), `WangBuzsakiNeuron` (complex)

- `n_orientation` (int, default=8): orientations between 0 and 180 degrees
- `n_per_orientation` (int, default=50): simple cells of an orientation; it has half as many complex cells
- Simple → complex: weight 1 with probability 0.5
- Between orientations: weight −1/(1 + d) with probability 0.1, d being the distance on the circle of orientations:
  −1/2 for neighbours, −1/5 for the farthest of eight
- Input of every population of simple cells: 800 Hz, weight 6

All orientations get the same input, so no population prefers one. Give them different rates to show an edge.

---

## Loading the Fixed Initial Weights

**Module:** `sc_neurocore.model_zoo.pretrained`
**Function:** `load_pretrained(name: str) → Network`

Despite its name, the function loads no trained weights. The `.npz` files in
`sc_neurocore/model_zoo/weights/` hold random initial weights, drawn once; no
data set was used, and the networks do not classify anything. The architecture is built via the
corresponding builder function, then the Projection CSR data is overwritten
with dense-to-sparse converted weight matrices.

### Available weight files

| Name | Builder | Weight file | Projections loaded |
|------|---------|-------------|-------------------|
| `"mnist"` | `mnist_classifier()` | `mnist_784_128_10.npz` | W0 (784→128), W1 (128→10) |
| `"shd"` | `shd_speech_classifier()` | `shd_700_256_20.npz` | W0 (700→256), W_rec (256→256), W1 (256→20) |
| `"dvs_gesture"` | `dvs_gesture_classifier()` | `dvs_256_256_11.npz` | W0 (256→256), W1 (256→11) |

**Weight format:** Dense numpy arrays stored in `.npz`, shape `(fan_in, fan_out)`.
Converted to CSR via `scipy.sparse.csr_matrix` for efficient sparse-matrix
vector multiplication during projection propagation.

The archives are loaded with NumPy's pickle support disabled. The
loader rejects missing or unexpected archive members, non-2-D arrays,
shape mismatches, complex or object arrays, and non-finite values before
overwriting projection weights.

The Python loader also validates model-zoo wiring before archive data is
applied: the built network must expose exactly the expected number of
projections, and each projection's source/target population sizes must match
the registered archive matrix shape. These checks fail closed before any CSR
arrays are overwritten, so a stale builder or registry entry cannot partially
mutate a network.

The generated Julia and Mojo mirror files under `src/sc_neurocore/accel/` are
not dispatched weight loaders. The supported runtime boundary for the
archives is this Python API, backed by the committed `.npz` files
and the contract tests documented here.

**Distribution:** Each matrix is uniform within ±0.5 · √(6 / (inputs + outputs)),
half the limit of Glorot and Bengio (2010).

```python
from sc_neurocore.model_zoo.pretrained import load_pretrained

net = load_pretrained("mnist")
net.run(0.1)
print(net.spike_monitors[0].count)
```

About half of the weights are negative and their currents nearly cancel. The function therefore sets faster inputs than the
builders do, 500 Hz for `"mnist"` and `"shd"` and 800 Hz for `"dvs_gesture"`, so that the output fires.

**Error handling:**

- Unknown name → `ValueError` with list of available models
- Missing weight file → `FileNotFoundError`
- Registry/schema or projection-layout mismatch → `ValueError` before weight mutation

---

## Legacy Plugin API

**Module:** `sc_neurocore.model_zoo.model_zoo`
**Classes:** `NeuronPlugin`, `LIFPlugin`, `IzhikevichPlugin`, `AdExPlugin`,
`HodgkinHuxleyPlugin`, `PluginRegistry`, `VerilogGenerator`, `DocGenerator`

The legacy plugin API remains the supported extension point for lightweight
single-neuron dynamics and generated plugin documentation. `NeuronPlugin`
subclasses expose metadata, default state, default parameters, one-step ODE
dynamics, threshold checks, reset behaviour, and a public `simulate()` helper
for one-dimensional current traces.

`simulate()` now validates the public runtime contract before integration:

- `current_trace` must be a one-dimensional numeric `numpy.ndarray`;
- all current samples must be finite;
- `dt` must be finite and positive;
- parameter mappings must have string keys and finite real values.

Invalid input raises `ValueError` before neuron state is advanced, so malformed
traces or parameters cannot partially mutate a simulation. The built-in plugin
tests cover LIF input validation, AdEx dynamics/threshold/reset behaviour, and
Hodgkin-Huxley threshold/reset copy semantics through the public plugin classes.

The plugin API is Python-owned. `VerilogGenerator` compiles the equations that a
plugin states into a circuit that computes one step per clock; a plugin without
equations is refused by name. See [Model Zoo](model_zoo_v2.md) for an example. No
Rust, Go, Julia, or Mojo runtime dispatch path consumes these plugin objects, and
this lane does not change benchmark-dispatched execution.

See `tests/test_model_zoo_plugin_contracts.py`.

---

## Infrastructure Pipeline

All 10 architectures produce a `Network` object with the standard pipeline:

```text
model_zoo.configs.<builder>()
├── Population(NeuronModel, n, label, params)
│   └── step_all(current) → binary spike vector
├── Projection(source, target, weight, probability, ...)
│   └── propagate(src_spikes) → target_currents (CSR matrix-vector)
├── PoissonInput(n, rate_hz, weight)
│   └── get_current(t, dt) → stochastic current array
├── SpikeMonitor(population, label)
│   ├── .count → total spikes
│   ├── .spike_times → timestep array
│   └── .spike_trains → per-neuron timestep dict
└── Network.run(duration, dt, backend)
    ├── backend="python": pure-Python event loop
    ├── backend="rust": Rust engine (if all models supported)
    └── backend="auto": Rust when available, else Python
```

**Simulation loop (per timestep):**

1. Zero all current buffers
2. Apply stimuli (PoissonInput → target population current)
3. Propagate spikes through projections (CSR matrix-vector)
4. Step all populations (current → spikes)
5. Record spikes in monitors
6. Update plasticity (if any)
7. Apply FIM feedback (if fim_lambda > 0)

---

## Neuron Model Summary

| Architecture | Excitatory | Inhibitory |
|-------------|------------|------------|
| mnist | StochasticLIFNeuron | — |
| dvs | StochasticLIFNeuron | — |
| shd | StochasticLIFNeuron | — |
| brunel | StochasticLIFNeuron | StochasticLIFNeuron |
| cortical | PospischilNeuron (RS) | GolombFSNeuron (FS) |
| cpg | HindmarshRoseNeuron | HindmarshRoseNeuron |
| decision | HodgkinHuxleyNeuron | WangBuzsakiNeuron |
| wm | CompteWMNeuron (NMDA) | WangBuzsakiNeuron |
| auditory | HodgkinHuxleyNeuron | WangBuzsakiNeuron |
| v1 | HodgkinHuxleyNeuron | WangBuzsakiNeuron |

---

## Good to Know

- **The seeds are fixed, and each random part has its own.** Two calls of a builder give the same spikes. Within one
  network no input repeats another, and no two connections between populations of the same sizes join the same pairs. When
  you add a `PoissonInput` or a `Projection`, pass a `seed` of its own: without one, both classes draw with seed 42.
- **The networks run in Python.** Each has a `PoissonInput`, which the Rust runner of networks does not support.
  `backend="rust"` raises `NotImplementedError`, and `backend="auto"` runs the network in Python.
- **The conductance models take time.** A step of a Hodgkin-Huxley neuron costs far more than one of a leaky
  integrate-and-fire neuron. Start with a tenth of a second and few neurons.
- **Tests:** `tests/test_model_zoo_*.py` check the structure, the weights, the clocks and the rates of every network.
