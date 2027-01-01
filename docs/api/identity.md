# Identity Substrate

Persistent spiking neural network for identity continuity.

**Module**: `sc_neurocore.identity`

## Architecture

Three-population network with STDP-driven small-world connectivity:

| Population | Neuron Model | Size (default) | Role |
|-----------|-------------|:--------------:|------|
| cortical | HodgkinHuxley | 500 | Main processing, sensory input |
| inhibitory | WangBuzsaki | 200 | Fast-spiking balance/stability |
| memory | HindmarshRose | 100 | Bursting pattern storage via attractors |

Six projections: E->E (small-world STDP), E->I, I->E, E->M, M->E, I->I. `step` runs the substrate's `Network` for one
timestep, so every projection delivers the spikes of one timestep in the next.

## Installed wheel and source checkout

`IdentitySubstrate.health_check` and the `DirectorController` methods measure
spike trains with
[`sc_neurocore.spike_train_statistics`](spike_train_statistics.md), which ships
in the wheel, so they work from an installed copy. `IdentitySubstrate.extract_state`
and the `StateDecoder` methods also use PCA and functional connectivity from
`sc_neurocore.analysis`, which ships only in a source checkout; from an installed
wheel they raise `ModuleNotFoundError` naming the method.

## Classes

### IdentitySubstrate

```python
from sc_neurocore.identity import IdentitySubstrate

substrate = IdentitySubstrate(n_cortical=100, n_inhibitory=40, n_memory=20)
substrate.inject_experience("The proof relies on Cauchy's integral formula.")
substrate.run(duration=0.05)
state = substrate.extract_state()
health = substrate.health_check()
```

### TraceEncoder

Turns a text into spikes. The words of a sentence are counted in `hash_dims` bins by
a hash of all their letters, and a random projection of the counts gives each neuron
its rate. The rates average 5 Hz times the salience of the sentence, whatever the
number of neurons. Sentences with common words drive mostly the same neurons.

```python
from sc_neurocore.identity import TraceEncoder

encoder = TraceEncoder(n_neurons=500, hash_dims=64)
pattern = encoder.encode("concept to encode", duration_ms=200)
```

### StateDecoder

Extracts cognitive state for session priming: dominant PCA patterns,
stable attractors via correlation clustering, functional connectivity.

```python
from sc_neurocore.identity import StateDecoder

decoder = StateDecoder(substrate)
context = decoder.generate_priming_context()
attractors = decoder.extract_attractor_states(threshold=0.8)
```

### Checkpoint (Lazarus Protocol)

Save/restore/merge complete network state: the state variables of every neuron, CSR weights,
STDP traces, the network clock and its undelivered spikes, spike history, metadata. Stored as `.npz`.
A restored substrate gives the same spikes for the same input as the saved one. Its spike monitors
start empty, and its spike history holds the last 2000 steps.

Files of earlier versions hold the voltages but not the other state variables. `load` restores their weights,
traces and history, starts the neurons from rest, and warns about it.

`merge` averages the weights of sessions and joins their spike histories. The sessions must come from substrates
with the same sizes and seed; files of another network are refused, because their weights belong to other synapses.

```python
from sc_neurocore.identity import Checkpoint

Checkpoint.save(substrate, "session_01.npz")
restored = Checkpoint.load("session_01.npz")
restored.run(duration=0.05)
Checkpoint.save(restored, "session_02.npz")
merged = Checkpoint.merge(["session_01.npz", "session_02.npz"])
```

### DirectorController (L16)

Measures the firing rate, the CV of the intervals and the Fano factor of each cortical
neuron, averages them, and compares the means with bounds. It also finds a network in
which nearly all pairs are connected or nearly all built connections have lost their
weight. `correct` makes one small change of the weights for each finding.

```python
from sc_neurocore.identity import DirectorController

director = DirectorController(substrate)
problems = director.diagnose()
director.correct()
print(director.report())
```
