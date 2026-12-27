<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 74: Train Only the Last Layer

A reservoir is a network with random weights that stay as they are. An input stirs it, and a linear readout
learns to find the answer in the spikes. Only the readout is trained, with one system of equations and no
gradients. `AutoCriticalReservoir` builds such a network from leaky neurons and chooses the size of its
recurrent weights from a formula.

The examples build on one another; run them in order.

## 1. Build one and look at it

```python
import numpy as np
from sc_neurocore.reservoir import AutoCriticalReservoir

rng = np.random.default_rng(0)
reservoir = AutoCriticalReservoir(n_inputs=4, n_neurons=200)
noise = rng.standard_normal((300, 4))
for strength in (1, 5, 20, 100):
    print(f"input times {strength:3}: {reservoir.metrics(strength * noise).summary()}")
```

```text
input times   1: Reservoir: firing=0.001, branching=0.01, criticality_err=0.99, kernel_q=0.087, spectral_r=9.009
input times   5: Reservoir: firing=0.147, branching=0.29, criticality_err=0.71, kernel_q=0.667, spectral_r=9.009
input times  20: Reservoir: firing=0.416, branching=0.10, criticality_err=0.90, kernel_q=0.667, spectral_r=9.009
input times 100: Reservoir: firing=0.490, branching=0.01, criticality_err=0.99, kernel_q=0.667, spectral_r=9.009
```

- `firing` is the share of neurons that fire in a step.
- `branching` tells how many spikes of the next step appear or vanish when the spike of one neuron does, and
  `criticality_err` is its distance from 1.
- `kernel_q` is the number of independent patterns in the states, divided by the number of steps. It cannot
  exceed neurons divided by steps, here 0.67.
- `spectral_r` is the largest absolute eigenvalue of the recurrent weights.

The first line shows the most common mistake: with inputs around 1 the reservoir is almost silent and has
nothing to say. The last line shows the opposite one: a strong input alone decides who fires, and the
recurrent connections change nothing. Look for the scale between them where `branching` is largest.

## 2. What "critical" means here

With `threshold / (leak * n_neurons * connectivity)` as mean of the recurrent weights, one spike causes one
more on average when the membranes are spread evenly below the threshold. This value is `w_critical`, and the
constructor takes nine tenths of it. Above it the activity runs away:

```python
drive = 5 * rng.random((300, 1))
for share in (0, 0.5, 0.9, 1.3):
    built = AutoCriticalReservoir(n_inputs=1, n_neurons=200, relative_weight=share)
    measured = built.metrics(drive)
    rate, branching = measured.firing_fraction, measured.branching_ratio
    print(f"{share:3} of the critical weight: firing {rate:.2f}, branching {branching:.2f}")
```

```text
  0 of the critical weight: firing 0.10, branching 0.13
0.5 of the critical weight: firing 0.13, branching 0.23
0.9 of the critical weight: firing 0.17, branching 0.43
1.3 of the critical weight: firing 0.78, branching 0.50
```

Up to nine tenths the branching grows and the activity stays low. The measured branching is below 1 because this
input pushes half of the neurons away from the threshold. So the formula gives a good start and does not free
you from trying: change `relative_weight`, `leak`, `connectivity` and the scale of the input, and compare the
results on data that you kept back.

## 3. What do the spikes remember?

Feed random numbers and ask a readout for the number that came some steps before. The correlation with the
truth, on steps that the readout has not seen, tells how much is left. A second reservoir has no recurrent
connections:

```python
signal = rng.random(600)

for name, recurrence in (("recurrent", 1.0), ("without recurrence", 0.0)):
    reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=200)
    reservoir.W_res *= recurrence
    states = reservoir.run(5 * signal[:, None])
    found = []
    for delay in (0, 1, 2, 3):
        target = np.roll(signal, delay)[:, None]
        reservoir.fit_readout(states[20:400], target[20:400], ridge=1.0)
        answer = reservoir.predict(states[400:])
        found.append(np.corrcoef(answer[:, 0], target[400:, 0])[0, 1])
    print(f"{name:19}", "  ".join(f"{delay} back: {r:.2f}" for delay, r in zip((0, 1, 2, 3), found)))
```

```text
recurrent           0 back: 0.94  1 back: 0.62  2 back: 0.17  3 back: 0.07
without recurrence  0 back: 0.97  1 back: 0.50  2 back: 0.03  3 back: -0.04
```

The present input can be read well, the one before it in part, and older ones hardly. The recurrent
connections lengthen the memory a little; the rest of it sits in the membranes of the neurons. For a task that
needs a long memory test this first.

## 4. Classify waves

Three classes of noisy waves differ in frequency, and each wave starts at a random phase. The mean rate of
every neuron over a wave is its description, and the readout learns three outputs from 60 waves:

```python
steps = np.arange(80)
labels = np.arange(120) % 3


def wave(label):
    frequency = (0.02, 0.05, 0.1)[label]  # periods in each step
    clean = np.sin(2 * np.pi * (frequency * steps + rng.random()))
    return 10 * (clean + 0.5 * rng.standard_normal(80))


waves = np.stack([wave(label) for label in labels])
reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=100, n_outputs=3)
rates = np.stack([reservoir.run(one[:, None]).mean(axis=0) for one in waves])

for name, description in (("rates of the reservoir", rates), ("the waves themselves", waves)):
    readout = AutoCriticalReservoir(n_inputs=1, n_neurons=description.shape[1], n_outputs=3)
    readout.fit_readout(description[:60], np.eye(3)[labels[:60]], ridge=0.01)
    correct = np.mean(readout.predict(description[60:]).argmax(axis=1) == labels[60:])
    print(f"{name:23} {correct:.0%} of the other 60 waves correct")
```

```text
rates of the reservoir  92% of the other 60 waves correct
the waves themselves    47% of the other 60 waves correct
```

A linear readout cannot tell the classes from the raw values, because the phase is random. The leaky neurons
answer differently to slow and fast waves whatever the phase, and that is enough.

`fit_readout` replaces the readout each time. `run` starts from silence, so every wave is described by itself;
`train_and_predict` joins the three calls for one long training sequence.

## 5. On an FPGA

A reservoir suits a circuit, since the large part of its weights never changes and can be stored in a ROM. The
package does not export it: `W_in`, `W_res` and `W_out` are NumPy arrays that you can write to a file and use in a
design of your own.

## Further reading

- [Reservoir](../api/reservoir.md) lists the parameters.
- [Tutorial 10: Reservoir Computing](10_reservoir_computing.md) builds a reservoir from the layers of the package.
- W. Maass, T. Natschläger, H. Markram: Real-time computing without stable states. Neural Computation 14,
  2531–2560, 2002.
- N. Bertschinger, T. Natschläger: Real-time computation at the edge of chaos in recurrent neural networks.
  Neural Computation 16, 1413–1436, 2004.
- M. Lukoševičius, H. Jaeger: Reservoir computing approaches to recurrent neural network training. Computer
  Science Review 3, 127–149, 2009.
- [Notebook 17](https://github.com/anulum/sc-neurocore/blob/main/notebooks/17_reservoir_computing.ipynb) works with
  reservoirs step by step.
