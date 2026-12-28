<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 32: Identity Substrate — a Spiking Network That Survives Its Session

The identity substrate is a spiking network whose state can be saved, restored and merged. It takes
text as input: the text becomes spikes, the spikes drive the network, and spike-timing-dependent
plasticity (STDP) changes the weights on the way. A controller, the Director, measures the activity
and changes weights when it leaves its bounds.

The package is an experiment in keeping a network alive between sessions. It is not a text memory:
section 7 measures how much of a text can be found again in the network.

## The network

| Population | Model | Default size | Input from |
|------------|-------|-------------:|------------|
| cortical | Hodgkin-Huxley | 500 | outside, itself, inhibitory, memory |
| inhibitory | Wang-Buzsáki | 200 | cortical, itself |
| memory | Hindmarsh-Rose | 100 | cortical |

The cortical neurons are connected with each other as a small world, all other connections are
random. STDP acts on the connections between cortical neurons only; the other weights change when the
Director corrects them.

Every step integrates the ion channels of every neuron in Python. The examples therefore use a small
network; the default size takes many times longer. They build on one another; run them in order.

## 1. Create and run

```python
from sc_neurocore.identity import IdentitySubstrate

substrate = IdentitySubstrate(n_cortical=20, n_inhibitory=8, n_memory=4, seed=42)
spikes = substrate.run(duration=0.05)  # 50 steps of 1 ms
print(spikes.shape, "cortical spikes:", spikes.sum())
```

```text
(50, 20) cortical spikes: 0
```

Without input the network stays silent.

## 2. From text to spikes

`TraceEncoder` cuts the text into sentences and gives each its share of the time. The words of a
sentence are counted in 64 bins, a fixed random projection turns the bins into one rate for each
neuron, and spikes are drawn at these rates. Averaged over all neurons, a rate is 5 Hz times a factor
between 0.3 and 1.5: the first and the last sentence, and sentences with many different words, get
more:

```python
from sc_neurocore.identity import TraceEncoder

encoder = TraceEncoder(n_neurons=20, hash_dims=64, seed=42)
pattern = encoder.encode("The Euler method converges as O(dt)", duration_ms=200)
print("neurons, steps:", pattern.shape, "spikes:", int(pattern.sum()))
```

```text
neurons, steps: (20, 200) spikes: 14
```

The same text always gives the same pattern. The opposite does not hold: the order of the words does
not count, and two words that fall into the same of the 64 bins are the same to the encoder. Give a
larger `hash_dims` when you compare texts with many words.

## 3. Give the network a text

`inject_experience` encodes a text over 200 ms and drives the cortical neurons with it:

```python
import numpy as np

before = substrate.ee_weights
for text in (
    "The Euler method converges as O(dt)",
    "The formal inventory lists every proof job",
):
    earlier = len(substrate.spike_history)
    substrate.inject_experience(text)
    fired = np.sum(substrate.spike_history[earlier:])
    change = np.abs(substrate.ee_weights - before).max()
    print(f"{fired:3} spikes, largest change of a weight so far: {change:.4f} of {before.max()}")
```

```text
 11 spikes, largest change of a weight so far: 0.0091 of 0.5
 13 spikes, largest change of a weight so far: 0.0131 of 0.5
```

Two short texts move no weight by more than three percent. The sentences of a text share 200 ms; give
a long one more with `duration_ms`.

## 4. Read the state

`StateDecoder` describes the last 1000 steps. The principal components and the connectivity use the
first 50 and the first 30 cortical neurons; they need `sc_neurocore.analysis`, which only a source
checkout contains.

```python
from sc_neurocore.identity import StateDecoder

decoder = StateDecoder(substrate)
print("components, bins of 10 steps:", decoder.extract_dominant_patterns(n_components=5).shape)
print("connectivity:", decoder.extract_connectivity_signature().shape)
print("groups of neurons that fire together:", len(decoder.extract_attractor_states(threshold=0.8)))
print(decoder.generate_priming_context())
```

```text
components, bins of 10 steps: (5, 45)
connectivity: (20, 20)
groups of neurons that fire together: 0
Substrate active: 450 steps. Dominant patterns: 5. Stable attractors: 0. Mean rate: 2.7 Hz, CV: 0.55. Health: OK. E-E weights: mean=0.4999, std=0.0019.
```

What the decoder calls an attractor state is a group of neurons whose spike trains correlate by at
least `threshold`. It is found in the recording; nothing tests whether the network returns to it.

## 5. Save, restore, merge

A checkpoint is one `.npz` file with the state variables of every neuron, all weights, the traces of
the STDP, the spikes that are still on their way and the last 2000 steps of the history. A restored
substrate goes on as the saved one does:

```python
from sc_neurocore.identity import Checkpoint

Checkpoint.save(substrate, "first.npz")
restored = Checkpoint.load("first.npz")

current = np.full((20, 20), 12.0)  # 20 steps, 20 neurons
going_on, again = (network.run(0.02, stimuli_sequence=current) for network in (substrate, restored))
print("spikes:", going_on.sum(), "- the same after a restore:", np.array_equal(going_on, again))

Checkpoint.save(substrate, "second.npz")
merged = Checkpoint.merge(["first.npz", "second.npz"])
middle = (Checkpoint.load("first.npz").ee_weights + substrate.ee_weights) / 2
print("merged weights are the mean:", np.allclose(merged.ee_weights, middle))
```

```text
spikes: 40 - the same after a restore: True
merged weights are the mean: True
```

`merge` averages the weights and joins the histories; the neurons continue from the first file. All
files must come from substrates with the same sizes and the same seed, otherwise the weights belong to
different connections and `merge` refuses them.

## 6. The Director

`DirectorController` measures the last 500 steps, names what is out of bounds and changes weights.
Here each neuron first gets 40 strong currents a second at random:

```python
from sc_neurocore.identity import DirectorController

director = DirectorController(substrate)
print("before:", director.diagnose())
noise = 15.0 * (np.random.default_rng(0).random((500, 20)) < 0.04)
substrate.run(0.5, stimuli_sequence=noise)
print(director.report())

inhibition = substrate.proj_ie.data.copy()
director.correct()
print(f"inhibition of the cortical neurons times {np.mean(substrate.proj_ie.data / inhibition):.2f}")
```

```text
before: []
Rate: 26.1 Hz (target: 5.0-20.0)
CV: 0.65 (target: 0.5-1.5)
Fano: 0.50 (target: 0.5-2.0)
Permutation entropy: 0.825
Corrections applied: 0
Diagnosis: rate_too_high
inhibition of the cortical neurons times 1.10
```

- Rate, CV and Fano factor are measured for each cortical neuron and averaged. A Poisson process has a
  CV, the variation of the intervals between spikes, and a Fano factor of 1.
- The permutation entropy describes the number of spikes from step to step. It has no bounds.
- A rate that is too high makes the inhibition 10 % stronger, one that is too low 10 % weaker.
- A network without input is silent, and each correction weakens its inhibition further. Correct only
  a network that is being driven.

One call makes one small step. Measure again before you call it once more.

## 7. What the network remembers

A memory would answer differently to the beginning of a text that it has seen. Restore the network
twice, let one copy see a text twice, and give both the same first words:

```python
seen, unseen = Checkpoint.load("first.npz"), Checkpoint.load("first.npz")
for _ in range(2):
    seen.inject_experience("Spikes travel along sparse connections to their targets")
unseen.run(0.4)  # the same time without input

answers = []
for network in (seen, unseen):
    earlier = len(network.spike_history)
    network.inject_experience("Spikes travel along")
    answers.append(np.array(network.spike_history[earlier:]))
print("spikes of the answers:", [int(answer.sum()) for answer in answers])
print("steps with a different answer:", int(np.any(answers[0] != answers[1], axis=1).sum()))
print(f"largest difference of a weight: {np.abs(seen.ee_weights - unseen.ee_weights).max():.4f}")
```

```text
spikes of the answers: [7, 7]
steps with a different answer: 0
largest difference of a weight: 0.0101
```

Both copies answer with the same spikes in the same steps. The weights differ, but by too little to
move a single spike. What outlives a session is the state of the network; the texts cannot be read
back from it, so keep them elsewhere when you need them.

## Further reading

- [Identity substrate](../api/identity.md) lists the classes and what an installed package lacks.
- [Tutorial 24: Biological Circuits](24_biological_circuits.md) builds circuits from neuron models.
- [Tutorial 08: Online Learning](08_online_learning_stdp.md) explains STDP.
