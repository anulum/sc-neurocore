<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 24: Biological Circuit Primitives

Seven classes model mechanisms that a plain network of leaky integrate-and-fire neurons and
weights leaves out: electrical coupling, astrocytes, dendritic cables, a cortical microcircuit,
two forms of competition and a gamma rhythm. Each has its own time step and can be used alone.

The examples build on one another; run them in order.

## 1. Gap junctions

A gap junction is an electrical connection: the current is proportional to the difference of the
two membrane voltages and flows without a synaptic delay,

$$I_{ij} = g \cdot (V_j - V_i), \qquad I_{ij} = -I_{ji}.$$

`current_matrix` sums it over the neighbours of each neuron:

```python
import numpy as np
from sc_neurocore.synapses.gap_junction import GapJunction

junction = GapJunction(conductance=0.1)
all_to_all = np.ones((5, 5)) - np.eye(5)
voltages = np.array([-65.0, -60.0, -70.0, -55.0, -68.0])
print(junction.current_matrix(voltages, all_to_all).round(2))
```

```text
[ 0.7 -1.8  3.2 -4.3  2.2]
```

The neuron at -55 mV loses current to the others and the one at -70 mV gains most.

## 2. Tripartite synapse

An astrocyte listens to the synapse. Spikes release glutamate, glutamate raises the IP3 of the
astrocyte, IP3 releases calcium from its stores, and calcium above a threshold raises the weight:

```python
from sc_neurocore.synapses.tripartite import TripartiteSynapse

synapse = TripartiteSynapse(glut_per_spike=0.2, ca_threshold=0.3)
for step in range(8001):
    weight = synapse.step(pre_spike=step % 200 == 0, post_spike=False, dt=0.001)
    if step % 2000 == 0:
        print(f"{step / 1000:.0f} s: IP3 {synapse.ip3:.2f} µM, Ca {synapse.ca:.2f} µM, weight {weight:.2f}")
```

```text
0 s: IP3 0.50 µM, Ca 0.05 µM, weight 0.50
2 s: IP3 0.71 µM, Ca 1.09 µM, weight 1.00
4 s: IP3 0.88 µM, Ca 1.04 µM, weight 1.00
6 s: IP3 1.01 µM, Ca 0.84 µM, weight 1.00
8 s: IP3 1.11 µM, Ca 0.70 µM, weight 1.00
```

The effect builds up over seconds. While the calcium stays above the threshold the weight rises
until it reaches `w_max`; below the threshold it returns to `base_weight` at the slow rate
`depression_rate`. The IP3 has no upper limit in this model, so choose `glut_per_spike` for the
spike rate you use.

Reference: Araque et al. 1999, "Tripartite synapses: glia, the unacknowledged partner".

## 3. Dendrite with Rall's rule

`RallDendrite` is a set of passive cables. An input enters at the far end of a branch, spreads from
compartment to compartment and arrives at the soma smaller and later. Rall's rule relates the
diameters at a branch point,

$$d_p^{3/2} = d_1^{3/2} + d_2^{3/2},$$

and gives each of n equal branches the share 1/n at the soma:

```python
from sc_neurocore.layers.rall_dendrite import RallDendrite

def peak(inputs):
    """Highest voltage at the soma for a pulse of 60 steps on each branch."""
    dendrite = RallDendrite(n_branches=4, branch_length=5, coupling=0.3)
    silent = [0.0] * 4
    return max(dendrite.step(branch_inputs=inputs if step < 60 else silent) for step in range(200))

first, second = peak([3.0, 0.0, 0.0, 0.0]), peak([0.0, 0.0, 2.5, 0.0])
print(f"alone: {first:.4f} and {second:.4f}, sum {first + second:.4f}")
print(f"together: {peak([3.0, 0.0, 2.5, 0.0]):.4f}")
```

```text
alone: 0.0897 and 0.0747, sum 0.1644
together: 0.1644
```

The cables are linear, so inputs add up exactly, on one branch or on several. For a dendrite with
a calcium plateau that amplifies strong input see the [Dendrify model](../api/models/dendrify.md).

## 4. Cortical microcircuit

`CorticalColumn` is the model of Potjans and Diesmann (2014): an excitatory and an inhibitory
population in each of the layers 2/3, 4, 5 and 6, with the published connection probabilities and
a Poisson background. `scale` reduces the number of neurons:

```python
from sc_neurocore.network.cortical_column import CorticalColumn

column = CorticalColumn(scale=0.02, seed=42)
rasters = column.simulate(duration_ms=300.0, dt=0.1)
rates = column.population_rates(rasters, dt=0.1, burn_in_ms=100.0)
for name, raster in rasters.items():
    print(f"{name}: {raster.shape[1]} neurons, active: {rates[name] > 0}")
```

```text
L23e: 414 neurons, active: True
L23i: 117 neurons, active: True
L4e: 438 neurons, active: True
L4i: 110 neurons, active: True
L5e: 97 neurons, active: True
L5i: 21 neurons, active: True
L6e: 288 neurons, active: True
L6i: 59 neurons, active: True
```

The weights of the remaining connections are divided by `scale`, so that the mean drive of a cell
stays the same. The rates of a column this small still differ from the published ones: use at
least `scale=0.1`, the default, before you compare them. The [API page](../api/cortical_column.md) names the parameters and the compiled backends.

## 5. Lateral inhibition

Each neuron subtracts a part of the activity of its neighbours, weighted by a Gaussian of their
distance. The neurons form a ring:

```python
from sc_neurocore.layers.circuit_primitives import LateralInhibition

activity = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 0.7, 0.5, 0.3, 0.1])
inhibition = LateralInhibition(n_neurons=10, inhibition_strength=0.5, radius=2)
print(inhibition.apply(activity).round(2))
```

```text
[0.   0.   0.1  0.15 0.24 0.47 0.17 0.12 0.06 0.  ]
```

The peak stays and its surroundings fall faster. `radius` is the reach in neurons and
`inhibition_strength` the largest weight of a neighbour.

## 6. Winner-take-all

Only the `k` strongest neurons keep their activity:

```python
from sc_neurocore.layers.circuit_primitives import WinnerTakeAll

print(WinnerTakeAll(n_neurons=10, k=3).apply(activity))
```

```text
[0.  0.  0.  0.  0.8 1.  0.7 0.  0.  0. ]
```

This gives a sparse code, or with `k=1` the decision of a classifier.

## 7. Gamma rhythm

In a pyramidal-interneuron circuit the excitatory cells drive the inhibitory ones, which silence
them until the inhibition decays; then the cycle starts again:

```python
from sc_neurocore.network.gamma_oscillation import PINGCircuit

circuit = PINGCircuit(n_excitatory=80, n_inhibitory=20, seed=42)

# 500 ms in steps of 0.1 ms, after 100 ms in which the rhythm sets in
for _ in range(1000):
    circuit.step(dt=0.1)
spikes = [circuit.step(dt=0.1)[0] for _ in range(5000)]
print(f"Mean rate: {np.mean(circuit.population_rate(spikes, dt=0.1)):.1f} Hz")
print(f"Rhythm: {circuit.dominant_frequency(spikes, dt=0.1):.1f} Hz")
```

```text
Mean rate: 40.0 Hz
Rhythm: 40.5 Hz
```

The frequency depends on the drive and on the decay of the inhibition: `i_drive_e_mean=3.0` gives a
mean rate of about 83 Hz, `tau_gaba=18.0` one of about 26 Hz. The mean rate counts whole volleys
in the 500 ms; `dominant_frequency` reads the rhythm from the spectrum, so the two differ a little.

## Combine them

The classes do not know each other. Your own loop passes the output of one to the next, here a
winner-take-all decision after lateral inhibition:

```python
winner = WinnerTakeAll(n_neurons=10, k=1)
print("winner:", winner.winners(inhibition.apply(activity)))
```

```text
winner: [5]
```

## Further reading

- [Tutorial 02: Building Your First SNN](02_building_your_first_snn.md)
- [Tutorial 31: Network Simulation Engine](31_network_simulation_engine.md)
- [API: Bio](../api/bio.md)
- Notebook: [`notebooks/11_biological_circuits.ipynb`](https://github.com/anulum/sc-neurocore/blob/main/notebooks/11_biological_circuits.ipynb)
