<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Stochastic Computing for ML Engineers

A guide for deep learning practitioners familiar with PyTorch/JAX who
want to understand how SC-NeuroCore relates to conventional neural
networks and where stochastic computing offers unique advantages.

## SC vs conventional deep learning

| Aspect | Conventional DNN | SC-NeuroCore |
|--------|-----------------|-------------|
| Representation | float32/float16 tensors | Bitstream probabilities ∈ [0, 1] |
| Multiply | FMA instruction | AND gate |
| Activation | ReLU, sigmoid, etc. | LIF spike (threshold) |
| Training | Backprop (autograd) | Surrogate gradient or rate-level pseudo-gradient |
| Inference | GPU batch | CPU/FPGA bitstream |
| Precision | 32/16/8 bit | ½·log₂(L) + 1 bits (standard deviation at most 1/(2√L)) |

## Mapping DNN concepts to SC

### Linear layer → VectorizedSCLayer

```python
import numpy as np
import torch

from sc_neurocore import VectorizedSCLayer

pixels = np.random.default_rng(0).random(784)

# PyTorch
layer = torch.nn.Linear(784, 128)
output = layer(torch.from_numpy(pixels).float())  # matrix multiply + bias

# SC-NeuroCore
layer = VectorizedSCLayer(n_inputs=784, n_neurons=128, length=256)
output = layer.forward(pixels)  # bitwise AND + MUX + LIF
```

Weights in SC are probabilities [0, 1] — analogous to sigmoid-constrained
weights. There is no bias term; the threshold of the LIF neuron serves
a similar role.

### Activation → LIF neuron

The LIF neuron is the SC equivalent of an activation function. It
integrates input over the bitstream length and fires when a threshold
is crossed. The output firing rate is a non-linear function of the
input — similar to a soft threshold or sigmoid.

```text
Input probability p → LIF → Output firing rate f(p)

For typical parameters:
  f(p) ≈ 0           for p < 0.1
  f(p) ≈ 2.5·(p-0.1) for 0.1 < p < 0.5
  f(p) ≈ 1           for p > 0.5
```

This is roughly a clipped-ReLU. The exact shape depends on leak,
gain, and threshold parameters.

### Dropout → SC noise

SC has built-in stochasticity. A bitstream with probability p will
randomly produce 0s and 1s — this acts like multiplicative noise
(similar to dropout). Shorter bitstreams (smaller L) increase the
noise variance, equivalent to stronger regularisation.

```python
# Effective dropout rate from SC noise
# Standard deviation of bitstream estimate = sqrt(p(1-p)/L)
# For p=0.5, L=256: std = 0.031 ≈ 3% noise
# For p=0.5, L=64:  std = 0.063 ≈ 6% noise
```

### BatchNorm → not needed

SC values are inherently bounded to [0, 1] and the stochastic encoding
provides normalisation. Internal covariate shift is less of an issue
because the bitstream representation is already normalised.

### Attention → StochasticAttention

```python
rng = np.random.default_rng(0)
Q, K, V = rng.random((3, 10, 64))  # ten tokens, values in [0, 1]

# PyTorch
attn = torch.nn.MultiheadAttention(embed_dim=64, num_heads=4)
output, weights = attn(*(torch.from_numpy(part).float() for part in (Q, K, V)))

# SC-NeuroCore
from sc_neurocore import StochasticAttention
attn = StochasticAttention(dim_k=64, temperature=1.0)
output = attn.forward_softmax(Q, K, V)  # proper softmax
# or
output = attn.forward(Q, K, V)  # row-sum normalised (SC-native, cheaper)
```

## Training SC networks

### Approach 1: Rate-level pseudo-gradient (recommended)

Treat the network as a continuous function of its weights, ignoring
the stochastic bitstream during backpropagation. Compute gradients
at the rate (probability) level, update weights in float, then
re-encode weights as bitstreams.

```python
layer1 = VectorizedSCLayer(n_inputs=16, n_neurons=32, length=256)
layer2 = VectorizedSCLayer(n_inputs=32, n_neurons=4, length=256)
x, label, lr = rng.random(16), 2, 0.01

# Forward: SC bitstream inference (stochastic)
h1 = layer1.forward(x)
h1 = np.clip(h1, 0.01, 0.99)
scores = layer2.forward(h1)

# Backward: float gradient (deterministic)
grad_out = np.exp(scores) / np.exp(scores).sum() - np.eye(4)[label]  # of the cross entropy
dW2 = np.outer(grad_out, h1)
layer2.weights -= lr * dW2
layer2.weights = np.clip(layer2.weights, 0.01, 0.99)
layer2._refresh_packed_weights()  # re-encode bitstreams
```

This is similar to straight-through estimator (STE) used in
quantisation-aware training.

### Approach 2: Surrogate gradient (snnTorch-style)

Use a differentiable surrogate for the LIF spike function:

```python
import torch
from sc_neurocore.training import SpikingNet, fast_sigmoid

model = SpikingNet(n_input=16, n_hidden=32, n_output=4, surrogate_fn=fast_sigmoid)
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)

inputs = (torch.rand(25, 8, 16) < 0.3).float()  # time steps, batch, inputs
labels = torch.randint(0, 4, (8,))
for _ in range(10):
    spikes, _ = model(inputs)
    loss = torch.nn.functional.cross_entropy(spikes, labels)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

sc_weights = model.to_sc_weights()  # weights in [0, 1] for the bitstream layers
```

See Tutorial 03 for the full surrogate gradient flow.

### Approach 3: STDP (unsupervised)

For feature extraction without labels:

```python
from sc_neurocore import StochasticSTDPSynapse
# STDP operates on individual bitstream steps
# No gradient computation needed — fully local
```

See Tutorial 08 for STDP details.

## Performance comparison

### Digits of 8 x 8 pixels (16 PCA features, 10 outputs)

`examples/mnist_fpga/demo.py` trains one linear classifier on the digits that come
with scikit-learn and computes it in three ways. The recorded run
(`benchmarks/results/mnist_fpga_demo.json`) gives:

| Computation | Accuracy | Test images |
|-------------|----------|-------------|
| Floating point | 94.2% | 360 |
| Fixed point Q8.8 | 94.2% | 360 |
| Bitstreams, L=1024 | 94.0% | the first 100 of them |

[Tutorial 07](../tutorials/07_mnist_sc_classification.md) measures the same digits for
stream lengths from 64 to 4,096 bits. The results of a spiking network on MNIST stand
in [Training](../benchmarks/training.md). No power was measured, neither on a processor
nor on an FPGA.

*Corrected 2026-12-27:* until release 4.3.0 this section named accuracies of 85 to 88%
and a power of 0.05 W on an FPGA. No record of such a run exists.

### Where SC wins

1. **Fault tolerance**: Random bit flips in SC cause graceful degradation,
   not catastrophic failure. A stuck-at-0 fault in one AND gate
   slightly reduces one weight — the network still works.
2. **Hardware cost**: an SC multiplier is one gate. The encoders and the
   neuron cost far more than that; measured figures stand in
   [the guide for hardware engineers](SC_FOR_HARDWARE_ENGINEERS.md).
3. **Noise robustness**: SC inherently operates on noisy signals.
   Sensor noise is just more randomness in the bitstream.

### Where SC loses

1. **Precision**: about 5 bits at L=256 vs 16-32 bits float
2. **Training speed**: Bitstream simulation is slow in software
3. **Correlation sensitivity**: Reusing random numbers breaks SC
   arithmetic (must use independent LFSRs)
4. **Sequential nature**: L cycles per operation (mitigated by
   massive parallelism on FPGA)

## Converting a PyTorch model

```python
import torch
import numpy as np
from sc_neurocore import VectorizedSCLayer

# Trained PyTorch model
pytorch_model = torch.nn.Sequential(
    torch.nn.Linear(50, 128),
    torch.nn.ReLU(),
    torch.nn.Linear(128, 10),
)
# ... training ...

# Extract weights, normalise to [0, 1]
w1 = pytorch_model[0].weight.detach().numpy()
w2 = pytorch_model[2].weight.detach().numpy()

def normalise_weights(w):
    """Map float weights to SC probability range [0.01, 0.99]."""
    w_min, w_max = w.min(), w.max()
    return 0.01 + 0.98 * (w - w_min) / (w_max - w_min)

# Create SC layers with converted weights
sc_layer1 = VectorizedSCLayer(n_inputs=50, n_neurons=128, length=512)
sc_layer1.weights = normalise_weights(w1)
sc_layer1._refresh_packed_weights()

sc_layer2 = VectorizedSCLayer(n_inputs=128, n_neurons=10, length=512)
sc_layer2.weights = normalise_weights(w2)
sc_layer2._refresh_packed_weights()

# Quantisation can affect accuracy; measure it for this model.
# FPGA power and deployment need target-specific board evidence.
```

## SC-native architectures

Instead of converting from conventional DNNs, design architectures
that exploit SC properties:

1. **Wide-and-shallow**: SC noise favours wider layers (more averaging)
   over deeper networks (noise compounds)
2. **Ensemble averaging**: Run the same network multiple times with
   different LFSR seeds and average the outputs — reduces noise by √N
3. **Progressive precision**: Start with L=64 for early layers (feature
   detection is noise-tolerant), increase to L=512 for final layers
   (classification needs precision)
4. **Reservoir + readout**: Fixed random SC reservoir (no training noise) +
   linear readout (no SC noise in training)

## Importing models from other SNN frameworks

SC-NeuroCore supports importing pre-trained models from Norse, snnTorch,
and Lava-DL via the [NIR](https://neuroir.org/) standard. Export your model
to NIR, then import with one line:

```python
import nir

from sc_neurocore.nir_bridge import from_nir

# Norse writes such a file with nir.write(path, graph)
graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(np.array([2])),
        "weights": nir.Linear(np.eye(2)),
        "output": nir.Output(np.array([2])),
    },
    edges=[("input", "weights"), ("weights", "output")],
)
nir.write("norse_model.nir", graph)

network = from_nir("norse_model.nir")
```

See the [NIR Integration Guide](nir_integration.md) for supported primitives
and interop examples.

## Further reading

- Tutorial 03: Surrogate Gradient Training
- [Tutorial 07: Classifying Digits with Bitstreams](../tutorials/07_mnist_sc_classification.md)
- Tutorial 10: Reservoir Computing
- Guide: [NIR Integration](nir_integration.md)
- Guide: Performance Tuning
- Research: Foundational Whitepaper
