<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 68: Keep a Network Active, but Not Too Active

When the input or the weights of a spiking network change, it can fall silent or fire without pause. In
both cases it computes nothing. Nerve cells counter this slowly: a neuron that fires too much becomes
less excitable. `sc_neurocore.homeostasis` has two simple tools of this kind. `NetworkRegulator` moves
the thresholds of a layer, and `SleepConsolidation` draws weights that grew too far back to a normal size.

The examples build on one another; run them in order.

## 1. One correction

The regulator compares the mean rate of a population with a target and moves all thresholds by one step
when the rate has left the band around it:

```python
import numpy as np
from sc_neurocore.homeostasis import NetworkRegulator

regulator = NetworkRegulator(
    target_rate=0.1,      # spikes per neuron and step
    rate_tolerance=0.5,   # the band is 0.05 to 0.15
    threshold_step=0.02,
)

rng = np.random.default_rng(42)
rates = rng.uniform(0.16, 0.36, 128)
weights = [0.1 * rng.standard_normal((64, 128))]
thresholds, learning_rate, metrics = regulator.regulate(
    rates, thresholds=np.ones(128), learning_rate=0.001, weights=weights
)
print(metrics.summary())
print("thresholds now", np.unique(thresholds))
```

```text
Network Stability: UNSTABLE
  Mean firing rate: 0.2578
  Rate variance: 0.0030
  E/I ratio: 0.98
  Weight norm: 9.0837
  Adjustments: thresholds +0.020
thresholds now [1.02]
```

The weights are only measured: the ratio of the positive to the negative ones and their size. The regulator
returns new thresholds and a new learning rate, and it is up to you to put them into the network.

## 2. A network that keeps its rate

Here 200 leaky neurons get a random input that becomes three times as strong in the middle of the run.
One copy has fixed thresholds, the other asks the regulator after every 20 steps:

```python
def run(regulator, rounds=120, steps=20):
    """Return the mean rate in every round."""
    rng = np.random.default_rng(1)
    potential, thresholds, history = np.zeros(200), np.ones(200), []
    for number in range(rounds):
        strength = 0.1 if number < rounds // 2 else 0.3
        spikes = np.zeros(200)
        for _ in range(steps):
            potential = 0.9 * potential + strength * rng.random(200) * 2
            fired = potential >= thresholds
            spikes += fired
            potential[fired] = 0.0
        rates = spikes / steps
        history.append(rates.mean())
        if regulator is not None:
            thresholds, _, _ = regulator.regulate(rates, thresholds, learning_rate=0.0)
    return history


fixed, regulated = run(None), run(regulator)
for number in (0, 20, 59, 60, 80, 119):
    print(f"round {number:3}: fixed {fixed[number]:.2f}, regulated {regulated[number]:.2f}")
```

```text
round   0: fixed 0.01, regulated 0.01
round  20: fixed 0.04, regulated 0.05
round  59: fixed 0.04, regulated 0.06
round  60: fixed 0.22, regulated 0.26
round  80: fixed 0.22, regulated 0.17
round 119: fixed 0.22, regulated 0.15
```

- The regulator stops at the edge of the band, not at the target. A smaller `rate_tolerance` brings the
  rate closer, and too small a band lets the thresholds swing to and fro.
- All thresholds move together. A neuron that is silent among busy ones stays silent.
- A population without input gets lower thresholds in every call until they reach `min_threshold`, 0.01
  unless you choose another one. At 0 a neuron at rest would fire without input. Thresholds in millivolts
  are negative; give the lowest one your neurons may have.

The regulator also multiplies the learning rate by `lr_scale_factor` when the rates of the neurons lie far
apart: when their standard deviation exceeds `max_spread` times their mean, 2 unless you choose another
number. That happens when fewer than a fifth of the neurons fire all the spikes. Count the spikes over
enough steps: with less than one spike for every four neurons, chance alone spreads the rates that far.

## 3. Sleep for the weights

After a long phase of learning some weights are far too large. The synaptic homeostasis
hypothesis (Tononi & Cirelli 2003) says that sleep scales them back. `SleepConsolidation` does it with
the power law of Massey et al. (2026): every weight goes a part of the way to a target size.

```python
from sc_neurocore.homeostasis import SleepConsolidation

sleep = SleepConsolidation(
    decay_exponent=0.9,       # 1 changes nothing, 0 gives every weight the target size
    noise_amplitude=0.0,      # standard deviation of noise added to the weights
    duration_fraction=0.1,    # share of the epochs that end with a sleep phase
    target_weight=0.2,        # size to which the weights are drawn
)

weights = [np.array([0.02, 0.2, 2.0, -2.0])]
for epoch in range(31):
    # train_one_epoch(model, data) comes here
    if sleep.should_sleep(epoch, total_epochs=31):
        weights = sleep.apply(weights, seed=epoch)
        print(f"after epoch {epoch}: {np.round(weights[0], 3)}")
```

```text
after epoch 10: [ 0.025  0.2    1.589 -1.589]
after epoch 20: [ 0.031  0.2    1.291 -1.291]
after epoch 30: [ 0.037  0.2    1.072 -1.072]
```

Large weights shrink, small ones grow, and their order and signs stay:

```text
w_new = sign(w) * target_weight * (|w| / target_weight)^decay_exponent + noise
```

### When to sleep

`duration_fraction` sets how often the network sleeps, not how strongly:

```text
interval = max(1, int(1.0 / duration_fraction))
```

With `duration_fraction=0.1` a sleep phase follows the epochs 10, 20, 30 and so on. In the paper the
network also runs during the sleep, driven by noise alone, and may go on learning. That needs the
network itself and is not part of `apply`.

## 4. In a training with PyTorch

`SpikeMonitor` records the spikes of every layer, and each layer of `SpikingNet` has one threshold. The
regulator takes one number for each neuron, so hand it the threshold once for every neuron and take any
of the results:

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from sc_neurocore.training import SpikingNet, train_epoch
from sc_neurocore.training.utils import SpikeMonitor

torch.manual_seed(0)
labels = torch.arange(240) % 4
images = (torch.rand(4, 64)[labels] + 0.1 * torch.randn(240, 64)).clamp(0, 1)
loader = DataLoader(TensorDataset(images, labels), batch_size=20, shuffle=True)

model = SpikingNet(n_input=64, n_hidden=32, n_output=4)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
monitor = SpikeMonitor(model)

for epoch in range(3):
    train_epoch(model, loader, optimizer, n_timesteps=25, device=torch.device("cpu"))
    for name, cell in zip(monitor.layer_names[:-1], model.lifs):  # the last layer is the answer
        rates = monitor.get(name).mean(dim=(0, 1)).double().numpy()
        moved, _, metrics = regulator.regulate(
            rates, np.full(rates.shape, float(cell.threshold)), learning_rate=0.01
        )
        cell.threshold.fill_(float(moved[0]))
        print(f"epoch {epoch}, {name}: rate {metrics.mean_firing_rate:.2f}, threshold {moved[0]:.2f}")
    monitor.reset()
```

Compare the accuracy with and without the regulator. A layer in its band is not a goal of its own.

## Further reading

- [Homeostasis](../api/homeostasis.md) lists the parameters.
- [Tutorial 58: Continual Learning](58_continual_learning.md) protects what a network has learned.
- G. G. Turrigiano: The self-tuning neuron: synaptic scaling of excitatory synapses. Cell 135, 422–435, 2008.
- G. Tononi, C. Cirelli: Sleep and synaptic homeostasis: a hypothesis. Brain Research Bulletin 62, 143–150, 2003.
- Massey, Hubin, Nichele, Sæbø: Sleep-based homeostatic regularization for stabilizing spike-timing-dependent
  plasticity in recurrent spiking neural networks. arXiv:2601.08447, 2026.
