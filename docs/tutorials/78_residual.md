<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 78: Shortcuts Through a Deep Network

A shortcut adds the input of a block of layers to its result, so that a deep spiking network loses less of its
input on the way. Without it every layer passes on only what makes its neurons fire, and after many layers
little is left. With it a block has to learn only what should be different. `sc_neurocore.residual` shows two
ways to build it with spikes, in NumPy and with random weights.

The examples build on one another; run them in order.

## 1. The input is added to the spikes

`SEWBlock` follows the spike-element-wise block of Fang et al. Its neurons add up the weighted input, and each
output is 1 where the neuron fires or the input was 1:

```python
import numpy as np
from sc_neurocore.residual import SEWBlock

rng = np.random.default_rng(42)
x = (rng.random(64) < 0.5).astype(float)

block = SEWBlock(n_features=64, threshold=1.0)
out = block.forward(x)
print(f"input {x.sum():.0f}, output {out.sum():.0f} of {out.size}")
print("every spike of the input is in the output:", bool(np.all(out[x == 1] == 1)))
```

```text
input 31, output 38 of 64
every spike of the input is in the output: True
```

The paper adds, so an output can be 2. The block here cuts the sum at 1, which keeps the output a spike train.
The price shows in a deep stack: a spike that is there never disappears, and more are added.

```python
from sc_neurocore.residual import DeepSNNStack

stack = DeepSNNStack(n_features=64, n_blocks=20, block_type="sew")
signal, counts = x, []
for block in stack.blocks:
    signal = block.forward(signal)
    counts.append(int(signal.sum()))
print("spikes after each block:", counts)
```

```text
spikes after each block: [38, 42, 44, 49, 54, 56, 58, 59, 59, 59, 62, 62, 63, 63, 63, 63, 63, 63, 64, 64]
```

After some twenty blocks almost all outputs are 1, and different inputs look the same. Weights from a training
can hold a neuron back, random ones do not.

## 2. The input is added to the membrane

`MembraneShortcutBlock` follows the idea of MS-ResNet by Hu et al.: the shortcut ends in the membrane of the
last neurons and not behind their spikes. One call is one time step:

```text
hidden = spike((1 - a) * W1 @ x)
v      = a * v + (1 - a) * (W2 @ hidden + x)
output = spike(v), and v loses the threshold where it fires      with a = exp(-1 / tau_mem)
```

The potential is a running mean, and an input spike adds only `1 - a`, about a tenth with the default
`tau_mem`. So the threshold must be far below 1:

```python
from sc_neurocore.residual import MembraneShortcutBlock

for threshold in (1.0, 0.5, 0.2, 0.1):
    block = MembraneShortcutBlock(n_features=64, threshold=threshold)
    counts = [int(block.forward(x).sum()) for _ in range(12)]
    print(f"threshold {threshold}: {counts}")
```

```text
threshold 1.0: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
threshold 0.5: [0, 0, 0, 0, 0, 0, 31, 0, 0, 0, 0, 0]
threshold 0.2: [0, 0, 31, 0, 31, 0, 31, 0, 0, 31, 0, 31]
threshold 0.1: [15, 27, 30, 27, 27, 30, 29, 28, 29, 25, 31, 29]
```

- At 1.0, the default, a block that gets zeros and ones cannot fire through its shortcut, and the hidden
  neurons do not fire either.
- At 0.5 only the shortcut works: the neurons with an input fire together every seventh step.
- At 0.2 they fire more often, and still only the shortcut works.
- At 0.1 the hidden neurons take part, and the output is no longer a copy of the input.

`DeepSNNStack(..., block_type="ms")` builds its blocks with the default threshold, so it is silent. Build a stack
with a threshold of your own:

```python
def spikes_after(blocks, steps=50):
    """Mean number of spikes for each step after each block."""
    totals = np.zeros(len(blocks))
    for _ in range(steps):
        signal = x
        for number, block in enumerate(blocks):
            signal = block.forward(signal)
            totals[number] += signal.sum()
    return totals / steps


silent = DeepSNNStack(n_features=64, n_blocks=20, block_type="ms")
blocks = [MembraneShortcutBlock(64, threshold=0.1, seed=number) for number in range(20)]
print("default threshold:", spikes_after(silent.blocks)[[0, 4, 9, 19]])
print("threshold 0.1:    ", spikes_after(blocks)[[0, 4, 9, 19]].round(0))
```

```text
default threshold: [0. 0. 0. 0.]
threshold 0.1:     [28. 15.  8.  0.]
```

The four numbers belong to the blocks 1, 5, 10 and 20. With random weights the signal fades here in spite of the
shortcut, while it fills up in section 1. A shortcut keeps a way open; the weights still have to be trained.

## 3. Training

The blocks have no gradients and no training. `W1`, `W2` and `W` are NumPy arrays that you can replace. To
train a deep network write the same lines with the cells of `sc_neurocore.training`, which have surrogate
gradients, and compare it with a network of the same size without shortcuts.

`stack.depth` counts two layers for each block. That is right for the membrane block; the spike-element-wise block
has one weight matrix.

| | Spikes added (`SEWBlock`) | Membrane (`MembraneShortcutBlock`) |
|---|---|---|
| weight matrices | 1 | 2 |
| state between steps | the potential | the potential of the last neurons |
| shortcut in a circuit | an OR gate for each output | one more addend for each neuron |

Call `reset()` on a block or a stack before a new sample.

## Further reading

- [Residual blocks](../api/residual.md) lists the parameters.
- W. Fang et al.: Deep residual learning in spiking neural networks. NeurIPS 2021.
- Y. Hu et al.: Advancing spiking neural networks toward deep residual learning. IEEE Transactions on Neural
  Networks and Learning Systems, 2024.
- K. He et al.: Deep residual learning for image recognition. CVPR 2016.
