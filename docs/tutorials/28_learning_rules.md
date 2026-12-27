<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 28: Learning Rules

SC-NeuroCore has plasticity rules for single synapses, gradient learners for a small network and
rules that change a running network. This tutorial runs each of them once and says what it needs.

| If you need... | Use | Section |
|---|---|---|
| Unsupervised learning from spike times | `StochasticSTDPSynapse`, `TripletSTDP`, `ClopathSTDP` | 1 to 3 |
| A threshold that follows the activity | `BCMSynapse` | 4 |
| Supervised learning on one projection | `BPTTLearner`, `TBPTTLearner` | 5 |
| Fast adaptation to a new task | `MetaLearner` | 6 |
| Online learning from an error signal | `EligibilityTrace` | 7 |
| Learning from a reward | `RewardModulatedLearner` | 8 |
| A stable firing rate | `HomeostaticPlasticity` | 9 |
| Synapses that tire or facilitate | `ShortTermPlasticity` | 10 |
| New synapses for lost ones | `StructuralPlasticity` | 11 |
| Several tasks one after another | `EWC_SCLayer` | 12 |

For deep networks train with PyTorch, see [Tutorial 03](03_surrogate_gradient_training.md). The
examples build on one another; run them in order.

## 1. Pair STDP

A postsynaptic spike shortly after a presynaptic one strengthens the synapse; a presynaptic spike
without a postsynaptic one weakens it (after Bi and Poo 1998):

```python
from sc_neurocore.synapses.stochastic_stdp import StochasticSTDPSynapse

synapse = StochasticSTDPSynapse(
    w_min=0.0, w_max=1.0, w=0.5, length=64, learning_rate=0.01, window_size=20, ltd_ratio=1.2
)
for step in range(100):
    synapse.process_step(pre_bit=int(step == 10), post_bit=int(step == 15))
print(f"weight after one pair: {synapse.w:.3f}")
```

```text
weight after one pair: 0.498
```

The presynaptic spike alone cost 0.012 and the pair gained 0.010, so a single pair weakens the
synapse with `ltd_ratio=1.2`. Several postsynaptic spikes in the window strengthen it.

## 2. Triplet STDP

Pfister and Gerstner (2006) add slow traces, so that the result depends on the rate of the pairs and
not only on their order:

```python
from sc_neurocore.synapses.triplet_stdp import TripletSTDP

for period in (200, 20):
    synapse = TripletSTDP()
    for step in range(10 * period):
        synapse.step(pre_spike=step % period == 0, post_spike=step % period == 5, dt=1.0)
    print(f"ten pairs at {1000 // period} Hz: {synapse.weight:.3f}")
```

```text
ten pairs at 5 Hz: 0.510
ten pairs at 50 Hz: 0.589
```

## 3. Voltage-based STDP

The rule of Clopath et al. (2010) reads the postsynaptic membrane voltage instead of spikes:

```python
import numpy as np
from sc_neurocore.synapses.clopath_stdp import ClopathSTDP

for peak in (-50.0, -20.0):
    synapse = ClopathSTDP()
    for step in range(500):
        phase = step % 50
        voltage = -65.0 + (peak + 65.0) * np.exp(-((phase - 5) ** 2) / 10.0)
        synapse.step(pre_spike=phase == 0, u_post=voltage, dt=0.5)
    print(f"peak at {peak:.0f} mV: weight {synapse.weight:.3f}")
```

```text
peak at -50 mV: weight 0.492
peak at -20 mV: weight 0.521
```

A weak depolarisation after the presynaptic spike weakens the synapse, a strong one strengthens it.
The averages of the voltage start at `u_rest`, so set it to the resting voltage of your neuron. Take a
step that resolves the postsynaptic spike, 0.5 ms or less.

## 4. BCM

Activity above a threshold strengthens the synapse, activity below weakens it, and the threshold
follows the square of the activity (Bienenstock, Cooper and Munro 1982). Give the rates as numbers
of the order of one, not in Hz:

```python
from sc_neurocore.synapses.bcm import BCMSynapse

for activity in (0.2, 0.8):
    synapse = BCMSynapse(eta=0.001, tau_theta=1000.0, theta_init=0.25)
    for _ in range(300):
        synapse.step(pre_rate=0.5, post_rate=activity, dt=1.0)
    print(f"activity {activity}: weight {synapse.weight:.3f}, threshold {synapse.theta_m:.3f}")
```

```text
activity 0.2: weight 0.499, threshold 0.196
activity 0.8: weight 0.560, threshold 0.351
```

## 5. Backpropagation through time

`BPTTLearner` trains the one projection of a network with an input and an output population. It
replaces the derivative of a spike by that of a smooth function and follows the voltage back through
the steps, so an input also learns from a spike that comes later. The output neurons have to be
`StochasticLIFNeuron` or `SCLapicqueLIFNeuron`. The gradient is always that of the squared error; the
loss function that you pass is only reported:

```python
from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.learning.advanced import BPTTLearner
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection

def direct_network(weight):
    """Three inputs that project onto two outputs, without noise."""
    source = Population(StochasticLIFNeuron, n=3, params={"noise_std": 0.0})
    target = Population(StochasticLIFNeuron, n=2, params={"noise_std": 0.0})
    projection = Projection(source, target, weight=weight, probability=1.0)
    return Network(source, target, projection), projection

def squared_error(spikes, wanted):
    return float(np.mean((spikes - wanted) ** 2))

network, projection = direct_network(weight=0.5)
currents = np.full((100, 3), 30.0)
wanted = np.zeros((100, 2))
learner = BPTTLearner(network, squared_error, lr=0.1)
losses = [learner.train_step(currents, wanted) for _ in range(40)]
print(f"loss {losses[0]:.2f} -> {losses[-1]:.2f}, mean weight {projection.data.mean():.3f}")
```

```text
loss 0.99 -> 0.00, mean weight -0.064
```

`TBPTTLearner` takes the same arguments and `k`: it goes back over at most `k` steps and changes the
weights after each such window, which keeps the memory small for long sequences.

## 6. Meta-learning

`MetaLearner` looks for weights from which a few steps suffice for each of several tasks. It moves
the weights towards the mean of the adapted ones, which is the first-order method Reptile (Nichol et
al. 2018):

```python
from sc_neurocore.learning.advanced import MetaLearner

network, projection = direct_network(weight=0.5)
learner = MetaLearner(network, inner_lr=0.03, outer_lr=0.5)
for _ in range(10):
    learner.outer_step([(currents, wanted), (currents[:50], wanted[:50])])
print(f"mean weight: {projection.data.mean():.3f}")
```

```text
mean weight: 0.298
```

## 7. Eligibility traces

A trace per synapse remembers which pairs of neurons fired together; an error signal that comes
later turns it into a weight change. The traces of e-prop are others, see
[Tutorial 55](55_online_learning.md):

```python
from sc_neurocore.learning.advanced import EligibilityTrace

trace = EligibilityTrace(tau_e=20.0)
fired, silent = np.array([1, 0]), np.zeros(2)
trace.update(fired, np.array([0, 1]), error_signal=np.zeros(2))
print(trace.update(silent, silent, error_signal=np.array([1.0, 1.0])).round(3))
```

```text
[[0.    0.951]
 [0.    0.   ]]
```

Only the synapse from the first input to the second output changes.

## 8. Learning from a reward

`RewardModulatedLearner` joins a network and collects the coincidences of every step. `step` then
moves the weights by the reward; a negative one weakens the synapses that were active:

```python
from sc_neurocore.learning.advanced import RewardModulatedLearner
from sc_neurocore.network.stimulus import PoissonInput

def driven_network(weight):
    """Twenty driven neurons that project onto ten others."""
    source = Population(StochasticLIFNeuron, n=20)
    target = Population(StochasticLIFNeuron, n=10)
    projection = Projection(source, target, weight=weight, probability=1.0)
    drive = PoissonInput(n=20, rate_hz=200.0, weight=30.0, dt=0.001, seed=9)
    return Network(source, target, projection, drive), target, projection

network, _, projection = driven_network(weight=2.0)
learner = RewardModulatedLearner(network, tau_reward=100.0)
for reward in (0.01, -0.02):
    network.run(0.05, dt=0.001)
    learner.step(reward)
    print(f"reward {reward:+.2f}: mean weight {projection.data.mean():.2f}")
```

```text
reward +0.01: mean weight 2.15
reward -0.02: mean weight 1.41
```

## 9. Homeostatic scaling

`HomeostaticPlasticity` scales all weights onto a population until it fires at the target rate
(Turrigiano 2008):

```python
from sc_neurocore.learning.advanced import HomeostaticPlasticity
from sc_neurocore.network.monitor import SpikeMonitor

network, target, projection = driven_network(weight=0.5)
monitor = SpikeMonitor(target)
network.add(monitor)
HomeostaticPlasticity(target_rate=20.0, tau=500.0).attach(network, target)
for second in range(6):
    before = monitor.count
    network.run(1.0, dt=0.001)
    print(f"second {second + 1}: {(monitor.count - before) / target.n:.0f} Hz")
```

```text
second 1: 548 Hz
second 2: 107 Hz
second 3: 22 Hz
second 4: 21 Hz
second 5: 22 Hz
second 6: 20 Hz
```

## 10. Short-term plasticity

The model of Tsodyks and Markram (1997) scales the release of a synapse. Each spike uses up
resources, which recover within `tau_d`, and raises their use, which falls back within `tau_f`:

```python
from sc_neurocore.learning.advanced import ShortTermPlasticity

for name, tau_d, tau_f, use in (("depressing", 800.0, 20.0, 0.5), ("facilitating", 50.0, 600.0, 0.1)):
    synapse = ShortTermPlasticity(tau_d=tau_d, tau_f=tau_f, u_se=use)
    release = [synapse.update(np.array([step % 20 == 0]))[0] for step in range(100)][::20]
    print(f"{name}: {np.round(release, 2)}")
```

```text
depressing: [0.75 0.21 0.06 0.03 0.03]
facilitating: [0.19 0.23 0.25 0.26 0.27]
```

## 11. Structural plasticity

`StructuralPlasticity` sets weights below a threshold to zero and starts new weak synapses in the
places of pruned ones. The number of possible connections stays the same:

```python
from sc_neurocore.learning.advanced import StructuralPlasticity

_, projection = direct_network(weight=0.5)
projection.data[:] = [0.5, 0.005, 0.4, 0.002, 0.3, 0.001]
StructuralPlasticity(growth_rate=0.2, prune_threshold=0.01, rng=1).update(projection)
print(projection.data.round(3))
```

```text
[0.5   0.    0.4   0.048 0.3   0.   ]
```

## 12. Several tasks one after another

`EWC_SCLayer` keeps the weights that the earlier tasks need (elastic weight consolidation,
Kirkpatrick et al. 2017). At the end of a task it takes the gradient of the log-likelihood for each
sample; the mean of their squares is the Fisher information and says how much the task depends on
each weight. During the next task `apply_ewc_penalty` pulls the weights back by that measure.

Here the first task uses only two of the four inputs. A linear readout with Gaussian noise has the
gradient `error * input`:

```python
from sc_neurocore.learning.lifelong import EWC_SCLayer

rng = np.random.default_rng(0)
layer = EWC_SCLayer(n_inputs=4, n_neurons=2, ewc_lambda=10.0)

def set_weights(value):
    """Stand for a task that ends with this value in every synapse."""
    for row in layer.synapses:
        for synapse in row:
            synapse.update_weight(value)

set_weights(0.5)
inputs = rng.random((1000, 4)) * [1, 1, 0, 0]
errors = rng.normal(size=(1000, 2))
layer.consolidate_task(errors[:, :, None] * inputs[:, None, :])
print("importance", layer.fisher_info[0].round(1))

set_weights(1.0)
for _ in range(200):
    layer.apply_ewc_penalty(step_size=0.01)
print("weights   ", layer.get_weights()[0].round(1))
```

```text
importance [0.3 0.3 0.  0. ]
weights    [0.5 0.5 1.  1. ]
```

The weights of the two inputs in use go back to 0.5. The others are free for the new task. Without
gradients, `consolidate_task()` protects all weights alike.

## Further reading

- [Tutorial 03: Surrogate Gradient Training](03_surrogate_gradient_training.md)
- [Tutorial 08: Online Learning](08_online_learning_stdp.md)
- [Tutorial 34: ArcaneNeuron](34_arcane_neuron.md)
- [API: Learning](../api/learning.md)
- Notebook: [`notebooks/12_learning_rules.ipynb`](https://github.com/anulum/sc-neurocore/blob/main/notebooks/12_learning_rules.ipynb)
