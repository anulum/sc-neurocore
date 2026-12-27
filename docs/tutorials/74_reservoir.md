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
input times   1: Reservoir: firing=0.001, criticality_err=0.4989, kernel_q=0.083, spectral_r=1.175
input times   5: Reservoir: firing=0.066, criticality_err=0.4336, kernel_q=0.657, spectral_r=1.175
input times  20: Reservoir: firing=0.244, criticality_err=0.2558, kernel_q=0.667, spectral_r=1.175
input times 100: Reservoir: firing=0.428, criticality_err=0.0716, kernel_q=0.667, spectral_r=1.175
```

- `firing` is the share of neurons that fire in a step, and `criticality_err` its distance from 0.5.
- `kernel_q` is the number of independent patterns in the states, divided by the number of steps. It cannot
  exceed neurons divided by steps, here 0.67.
- `spectral_r` is the largest absolute eigenvalue of the recurrent weights.

The first line shows the most common mistake: with inputs around 1 the reservoir is almost silent and has
nothing to say. Scale the inputs until a tenth to a half of the neurons fire.

## 2. What "critical" means here

The spread of the recurrent weights is `threshold / (2 * leak * n_neurons * connectivity)`. A mean-field
argument gives this value for a network in which half of the neurons fire in each step. The constructor
computes the formula and does not look at the activity. Whether the network gets there depends on the input,
as section 1 shows, and the eigenvalue depends on the size:

```python
for neurons in (100, 200, 400):
    built = AutoCriticalReservoir(n_inputs=4, n_neurons=neurons)
    print(f"{neurons} neurons: spread {built.w_critical:.3f}, eigenvalue {built.spectral_radius:.2f}")
```

```text
100 neurons: spread 0.500, eigenvalue 1.68
200 neurons: spread 0.250, eigenvalue 1.18
400 neurons: spread 0.125, eigenvalue 0.81
```

So the name does not free you from trying. Change `leak`, `connectivity`, the scale of the input and, when
you want stronger recurrence, `reservoir.W_res` itself, and compare the result on data that you kept back.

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
    for delay in (0, 1, 2, 4):
        target = np.roll(signal, delay)[:, None]
        reservoir.fit_readout(states[20:400], target[20:400], ridge=1.0)
        answer = reservoir.predict(states[400:])
        found.append(np.corrcoef(answer[:, 0], target[400:, 0])[0, 1])
    print(f"{name:19}", "  ".join(f"{delay} back: {r:.2f}" for delay, r in zip((0, 1, 2, 4), found)))
```

```text
recurrent           0 back: 0.97  1 back: 0.56  2 back: 0.19  4 back: 0.10
without recurrence  0 back: 0.98  1 back: 0.40  2 back: 0.08  4 back: 0.04
```

The present input can be read well, the one before it in part, and older ones hardly. With these settings
the recurrent connections add little: most of what is remembered sits in the membrane of the neurons. For a
task that needs a long memory test this first.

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
rates of the reservoir  83% of the other 60 waves correct
the waves themselves    30% of the other 60 waves correct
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
