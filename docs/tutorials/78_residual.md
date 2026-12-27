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

## 2. The input is added to the summed input

`MembraneShortcutBlock` is the basic block of MS-ResNet by Hu et al. The neurons stand at the beginning of the
branch and not behind the sum, so nothing on the shortcut has to pass a threshold. One call is one time step:

```text
u1 = a * u1 + x             first  = spike(u1)
u2 = a * u2 + W1 @ first    second = spike(u2)
output = x + W2 @ second
```

Here `a = exp(-1 / tau_mem)`, and a potential starts again at zero after a spike. The output holds numbers and
not spikes: it is the summed input of the next block. A layer of neurons behind the last block turns it into
spikes.

What the branch adds is its weights. The example measures how much of the input is left in the output of the
blocks 1, 5, 10 and 20, as the correlation with the input over 50 steps, for branches of different strength:

```python
def likeness(strength, steps=50):
    """Correlate the input with the sum of the outputs of four blocks."""
    stack = DeepSNNStack(n_features=64, n_blocks=20, block_type="ms")
    for block in stack.blocks:
        block.W2 *= strength
    totals = np.zeros((20, 64))
    for _ in range(steps):
        signal = x
        for number, block in enumerate(stack.blocks):
            signal = block.forward(signal)
            totals[number] += signal
    return [f"{np.corrcoef(x, totals[number])[0, 1]:.2f}" for number in (0, 4, 9, 19)]


for strength in (0.0, 0.1, 0.3, 1.0):
    print(f"branch times {strength}: {likeness(strength)}")
```

```text
branch times 0.0: ['1.00', '1.00', '1.00', '1.00']
branch times 0.1: ['0.99', '0.98', '0.96', '0.93']
branch times 0.3: ['0.91', '0.81', '0.71', '0.58']
branch times 1.0: ['0.49', '0.24', '0.12', '0.07']
```

- A branch without weight changes nothing, whatever the depth. That is the way through that the paper wants.
- Small branches change the input a little in each block. A training starts well from there.
- Random weights of full size, the default, bury the input under what twenty branches add. The paper keeps the
  sums in bounds with a batch normalisation, which these blocks do not have.

The paper uses a threshold of 0.5 and keeps a quarter of the potential from step to step. That is
`threshold=0.5, tau_mem=0.72` here; the defaults are 1.0 and 10.

## 3. Training

The blocks have no gradients and no training. `W1`, `W2` and `W` are NumPy arrays that you can replace. To
train a deep network write the same lines with the cells of `sc_neurocore.training`, which have surrogate
gradients, and compare it with a network of the same size without shortcuts.

`stack.depth` counts the weight matrices: two for each membrane block, one for each spike-element-wise block.

| | Spikes added (`SEWBlock`) | Summed input (`MembraneShortcutBlock`) |
|---|---|---|
| weight matrices | 1 | 2 |
| state between steps | one potential for each output | two potentials for each output |
| output | spikes | numbers, the input of the next neurons |
| shortcut in a circuit | an OR gate for each output | an adder for each output |

Call `reset()` on a block or a stack before a new sample.

## Further reading

- [Residual blocks](../api/residual.md) lists the parameters.
- W. Fang et al.: Deep residual learning in spiking neural networks. NeurIPS 2021.
- Y. Hu et al.: Advancing spiking neural networks toward deep residual learning. IEEE Transactions on Neural
  Networks and Learning Systems, 2024.
- K. He et al.: Deep residual learning for image recognition. CVPR 2016.
