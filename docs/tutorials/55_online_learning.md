<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 55: Learn While the Sequence Runs

The usual way to train a spiking network stores the state of every time step and walks back through
them at the end. The memory grows with the length of the sequence. An online rule keeps one trace for
each synapse instead and changes the weights in every step, so a sequence may go on for ever.

This tutorial trains `OnlineTrainer` and `EpropTrainer` to tell three kinds of spike streams apart.
The examples build on one another; run them in order.

## 1. Three kinds of streams

Each kind drives 20 inputs with its own rates. The target says in every step which kind it is:

```python
import numpy as np

RATES = 0.6 * np.random.default_rng(99).random((3, 20))

def stream(seed, steps=60):
    """Return one stream, its target for every step and its kind."""
    rng = np.random.default_rng(seed)
    kind = rng.integers(3)
    spikes = (rng.random((steps, 20)) < RATES[kind]).astype(float)
    return spikes, np.tile(np.eye(3)[kind], (steps, 1)), kind

spikes, target, kind = stream(0)
print(spikes.shape, target.shape, f"kind {kind}")
```

```text
(60, 20) (60, 3) kind 2
```

## 2. A stack of layers

`OnlineTrainer` takes the sizes of the layers. The spikes of the output layer are the answer, and the
kind whose neuron fires most often wins:

```python
from sc_neurocore.online_learning import OnlineTrainer

def accuracy(trainer):
    """Share of 60 new streams whose kind is recognised."""
    right = 0
    for seed in range(1000, 1060):
        spikes, _, kind = stream(seed)
        trainer.reset()
        fired = sum(trainer.step(step)["output"] for step in spikes)
        right += fired.argmax() == kind
    return right / 60

trainer = OnlineTrainer([20, 40, 3], lr=0.01)
for layer in trainer.layers:
    layer.W *= 4
print(f"before: {accuracy(trainer):.0%}")

for seed in range(150):
    spikes, target, _ = stream(seed)
    trainer.train_sequence(spikes, target)
print(f"after:  {accuracy(trainer):.0%}")
```

```text
before: 25%
after:  100%
```

A third of the answers is right by chance. The factor 4 matters: with the weights as they are drawn
hardly any neuron reaches its threshold, and a network without spikes has little to learn from.
`trainer.step(x, target)` learns from a single step; `train_sequence` clears the state, runs all steps
and returns the mean loss.

## 3. A recurrent layer

`EpropTrainer` has one layer whose neurons also feed each other, and a readout that averages their
spikes over `tau_trace`. It follows e-prop: the trace of a synapse holds how much its weight has
changed the voltage of its neuron, times how close that voltage was to the threshold. The error of
the readout, sent back through the readout weights, turns the trace into a change of the weight:

```python
from sc_neurocore.online_learning import EpropTrainer

recurrent = EpropTrainer(n_inputs=20, n_neurons=40, n_outputs=3, lr=0.001)
recurrent.W_in *= 4
print(f"before: {accuracy(recurrent):.0%}")
for repeat in range(3):
    for seed in range(150):
        spikes, target, _ = stream(seed)
        recurrent.train_sequence(spikes, target)
    print(f"after {150 * (repeat + 1)} streams: {accuracy(recurrent):.0%}")
```

```text
before: 25%
after 150 streams: 58%
after 300 streams: 80%
after 450 streams: 95%
```

The rate `lr` decides much. The target is the same during a whole stream, so a learner that is too
fast just learns the present answer within a few steps and forgets the last stream:

```python
for lr in (0.01, 10.0):
    learner = EpropTrainer(n_inputs=20, n_neurons=40, n_outputs=3, lr=lr)
    learner.W_in *= 4
    losses = [learner.train_sequence(*stream(seed)[:2]) for seed in range(150)]
    print(f"rate {lr}: loss {np.mean(losses[-10:]):.2f}, accuracy {accuracy(learner):.0%}")
```

```text
rate 0.01: loss 0.24, accuracy 100%
rate 10.0: loss 0.06, accuracy 25%
```

A small loss during online training is no proof of learning. Test on new streams without a target,
as `accuracy` does.

## 4. The memory

`memory_per_step` counts the numbers that are kept from one step to the next. The length of the
stream does not appear in it. Going back through time needs the spikes and voltages of all neurons for
every step:

```python
kept = recurrent.memory_per_step
for steps in (100, 10_000, 1_000_000):
    print(f"{steps:9,} steps: online {kept:,}, through time {steps * (20 + 2 * 40):,}")
```

```text
      100 steps: online 2,583, through time 10,000
   10,000 steps: online 2,583, through time 1,000,000
1,000,000 steps: online 2,583, through time 100,000,000
```

There are traces for each synapse, not for each neuron, so for a sequence of fewer than 26 steps this
network needs more memory online than through time. The online rule pays off when sequences are long
or have no end.

## 5. What an online rule gives up

The update is an approximation of the gradient. It ignores how a spike changes later spikes of other
neurons, so it can miss causes that lie far back. When the sequences are short and the memory is
there, train through time ([Tutorial 03](03_surrogate_gradient_training.md)) and compare.

The trained weights are the arrays `W` of each entry of `trainer.layers`, and `W_in`, `W_rec` and
`W_out` of `EpropTrainer`.

## Further reading

- [Online Learning](../api/online_learning.md) lists the parameters.
- G. Bellec et al.: A solution to the learning dilemma for recurrent networks of spiking neurons.
  Nature Communications 11, 3625, 2020.
