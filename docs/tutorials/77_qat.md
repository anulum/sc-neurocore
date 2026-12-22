# Tutorial 77: Quantisation-Aware Training

Standard SNN training uses float32/64 weights. Deploying to FPGA
requires fixed-point (Q8.8, Q4.4, or even ternary). Post-training
quantisation drops 3-8% accuracy because the model never learned to
operate with quantised weights.

Quantisation-Aware Training (QAT) simulates quantisation during the
forward pass using Straight-Through Estimators (STE) for gradients.
The model learns to compensate for quantisation noise — closing the
accuracy gap between training and deployment.

## The Problem

```text
Train (float32) → Quantise (Q8.8) → Deploy (FPGA)
                  ↑ accuracy drops here
```

With QAT:

```text
Train (float32 + simulated Q8.8) → Deploy (Q8.8 FPGA)
                                   ↑ no surprise accuracy drop
```

## Quantised SNN Layer

```python
import numpy as np
from sc_neurocore.qat import QuantizedSNNLayer, quantize_aware_train_step

layer = QuantizedSNNLayer(
    n_inputs=784,
    n_neurons=128,
    weight_bits=8,     # 8-bit grid during the forward pass
    threshold=1.0,
    tau_mem=20.0,
)

# Forward pass quantises weights to 8-bit, but gradients flow through
# via STE (straight-through estimator)
x = np.random.default_rng(0).normal(size=784)
target = np.zeros(128)
target[42] = 1.0

result = quantize_aware_train_step(layer, x, target, lr=0.01)
print(f"Loss: {result['loss']}")
print(f"Spikes: {int(result['output'].sum())}")

# Export weights — already at target precision
hw_weights = layer.export_weights()
codes = np.round(hw_weights / np.abs(hw_weights).max() * 127)
print(f"Codes: {codes.min():.0f} to {codes.max():.0f}")
```

```text
Loss: 0.5
Spikes: 0
Codes: -127 to 127
```

The grid is symmetric around zero, so 8 bits give up to 255 values.

### How STE Works

During the forward pass, weights are quantised:

```text
w_q = round(w * 2^fraction_bits) / 2^fraction_bits
```

During the backward pass, the quantisation step is ignored — gradients
pass through as if quantisation didn't happen:

```text
dL/dw = dL/dw_q   (straight-through)
```

The layers of this package set the size of a level from the largest weight
instead of a power of two: `max(|w|) / (2^(bits-1) - 1)`.

This works because the quantisation error is small relative to the
gradient signal. The model learns weight values that are close to
quantisation grid points.

## Precision Levels

| Bits | Format | Unique Values | Memory vs Float32 | Accuracy Gap |
|------|--------|--------------|-------------------|--------------|
| 16 | Q8.8 | 65,536 | 2× reduction | <0.1% |
| 8 | Q4.4 | 256 | 4× reduction | 0.5–1.0% |
| 4 | Q2.2 | 16 | 8× reduction | 1–3% |
| 2 | Ternary | 3 ({-1,0,+1}) | 16× reduction | 3–5% |
| 1 | Binary | 2 ({-1,+1}) | 32× reduction | 5–8% |

Gap measured on MNIST SNN (784→128→10) with QAT vs without QAT.
Without QAT, post-training quantisation adds another 2-5% on top.

Added on 2026-12-22: the table counts all codes of a width. The symmetric grid
of the weights leaves out the most negative one, which gives 65,535, 255, 15 and
3 values. The quantisers for PyTorch below take 2 to 24 bits.

## Ternary Weights

Each weight is constrained to {-1, 0, +1}. No multipliers needed in
hardware — multiply becomes conditional negate or zero.

```python
import numpy as np
from sc_neurocore.qat import TernaryWeights

ternary = TernaryWeights(threshold_ratio=0.7)

# Quantise trained weights
weights = np.random.default_rng(0).normal(scale=0.1, size=(128, 784))
t_weights = ternary.quantize(weights)

print(f"Sparsity: {ternary.sparsity(weights):.1%}")
print(f"Unique values: {np.unique(t_weights)}")
print(f"Memory: {weights.size * 4:,} bytes as float32, {weights.size * 2 // 8:,} with 2 bits per weight")
```

```text
Sparsity: 42.3%
Unique values: [-1.  0.  1.]
Memory: 401,408 bytes as float32, 25,088 with 2 bits per weight
```

### Ternary FPGA Implementation

On FPGA, ternary weights require only 2 bits of storage and zero
multiplier LUTs:

```text
if weight == +1: output += input
if weight == -1: output -= input
if weight ==  0: (skip)
```

A 784×128 layer with ternary weights uses ~1600 LUTs on iCE40 vs
~8000 LUTs with Q8.8 multipliers. That's a **5× resource reduction**.

## Training Loop with QAT

`quantize_aware_train_step` trains one layer towards its own target. A network
of several layers needs the gradients of PyTorch. `QuantizedLIFNet` takes the
arguments of `SpikingNet` and the bit width, and rounds the weights of every
layer in every forward pass:

```python
import torch
from sc_neurocore.qat import QuantizedLIFNet

torch.manual_seed(0)
net = QuantizedLIFNet(20, [32, 16], 2, n_bits=8)
optimiser = torch.optim.Adam(net.parameters(), lr=0.01)

# Two classes: one drives the first half of the inputs, the other the second half
labels = torch.arange(32) % 2
half = torch.nn.functional.one_hot(labels, 2).repeat_interleave(10, dim=1)
x = 0.8 * half * torch.rand(25, 32, 20)  # (T, batch, features)

for epoch in range(30):
    optimiser.zero_grad()
    spikes, membrane = net(x)
    loss = torch.nn.functional.cross_entropy(membrane / 25, labels)
    loss.backward()
    optimiser.step()

correct = (net(x)[1].argmax(dim=1) == labels).float().mean()
print(f"Training accuracy: {correct:.0%}")

# Export — no post-training quantisation needed
for i, layer in enumerate(net.export_quantized()):
    codes = layer["weight_int"]
    print(f"Layer {i}: {tuple(codes.shape)}, {codes.dtype}, up to {codes.abs().max()}")
```

```text
Training accuracy: 100%
Layer 0: (32, 20), torch.int8, up to 127
Layer 1: (16, 32), torch.int8, up to 127
Layer 2: (2, 16), torch.int8, up to 127
```

`weight_int * scale` are the weights of the forward pass. The codes come as
`int8` for up to 8 bits, as `int16` for up to 16 and as `int32` above.

### Training for bitstreams

`SCAwareLIFNet` trains for stochastic computing. A bipolar bitstream of `L` bits
that carries the weight `w` reads back as `w` on average, with a standard
deviation of `sqrt((1 - w²) / L)`. In training mode each weight gets fresh normal
noise of that size; evaluation mode uses the weights themselves. The weights stay
between -1 and 1, the range that a bipolar bitstream can carry.

```python
import torch
from sc_neurocore.qat import SCAwareLIFNet

net = SCAwareLIFNet(784, 128, 10, bitstream_length=256)
spikes, membrane = net(torch.rand(25, 32, 784))
print(tuple(spikes.shape))

for layer in net.export_bipolar_weights():
    weight = layer["weight"]
    print(weight.shape, -1.0 <= weight.min() and weight.max() <= 1.0)
```

```text
(32, 10)
(128, 784) True
(128, 128) True
(10, 128) True
```

## Learned Quantisers: LSQ, PACT, and Per-Channel Observers

STE with a fixed per-tensor scale leaves accuracy on the table at low bit
widths. Three PyTorch quantisers close most of the remaining gap and compose
with the surrogate-gradient SNN modules.

### LSQ — learned step size

`LSQLinear` learns the quantiser step size jointly with the weights instead of
deriving it from the running weight range (Esser et al. 2020). Per-output-neuron
(per-channel) steps are the default.

```python
import torch
from sc_neurocore.qat import LSQLinear

layer = LSQLinear(784, 128, n_bits=4, per_channel=True)
out = layer(torch.randn(32, 784))
out.sum().backward()                 # gradients reach both weights and the step
export = layer.export_quantized()    # int32 codes + per-channel step for FPGA
print(tuple(export["weight_int"].shape), tuple(export["step"].shape))
```

```text
(128, 784) (128,)
```

### PACT — parameterised activation clipping

`PACTActivation` learns the activation clipping bound `alpha` (Choi et al. 2018),
so low-bit activation quantisation no longer needs a hand-tuned range. Useful for
the continuous input current feeding the first layer.

```python
import torch
from sc_neurocore.qat import PACTActivation

act = PACTActivation(n_bits=4, alpha_init=6.0)
y = act(torch.tensor([-1.0, 2.1, 9.0]))    # clipped to [0, alpha] then quantised
codes, scale = act.quantize(torch.tensor([-1.0, 2.1, 9.0]))
print(codes.tolist(), f"{scale:.1f}")
```

```text
[0, 5, 15] 0.4
```

The loss moves `alpha` only through the inputs that saturate it. The paper starts
from a large bound and lets an L2 penalty lower it, so train `alpha` with weight
decay:

```python
import torch
from sc_neurocore.qat import PACTActivation

act = PACTActivation(n_bits=4)
optimiser = torch.optim.SGD(act.parameters(), lr=0.1, weight_decay=0.01)
for _ in range(100):
    loss = act(torch.tensor([1.0, 2.0])).sum()    # no input reaches the bound
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
print(f"{act.alpha.item():.2f}")
```

```text
5.43
```

### Per-channel observers

Observers derive quantiser scales from calibration statistics. A per-channel
observer gives each output neuron its own scale, which recovers the accuracy a
single per-tensor scale loses when channels have very different magnitudes.

```python
import torch
from sc_neurocore.qat import PerChannelMinMaxObserver

weight = torch.tensor([[0.7, -0.2], [7.0, 3.1]])   # two channels, far apart
obs = PerChannelMinMaxObserver(n_bits=4, ch_axis=0, symmetric=True)
obs.observe(weight)
scale, zero_point = obs.calculate_qparams()   # one scale per output channel
print([f"{value:.1f}" for value in scale.tolist()])
w_fake_quant = obs.quantize(weight)
print([[f"{value:.1f}" for value in row] for row in w_fake_quant.tolist()])
```

```text
['0.1', '1.0']
[['0.7', '-0.2'], ['7.0', '3.0']]
```

### End-to-end: `LSQPACTLIFNet`

`LSQPACTLIFNet` wires LSQ per-channel weight quantisation and a PACT-quantised
analogue input into a feedforward LIF SNN:

```python
import torch
from sc_neurocore.qat import LSQPACTLIFNet

net = LSQPACTLIFNet(784, 128, 10, weight_bits=4, act_bits=4)
spikes, mem = net(torch.rand(25, 32, 784))     # (T, batch, features)
export = net.export_quantized()                # per-layer LSQ codes + input scale
print(tuple(spikes.shape), len(export["layers"]), f"{export['input_scale']:.1f}")
```

```text
(32, 10) 3 0.4
```

The clip of the input starts at zero, so a negative input current is cut off.

## Integration with Studio

In the Visual SNN Studio:

1. Train your network in the Training Monitor (float32)
2. Open the FPGA synthesis view
3. Select target bit-width (8, 4, 2, or 1)
4. The Studio applies QAT-style quantisation and shows the accuracy
   impact before synthesis
5. Click Synthesise to see resource usage with quantised weights

## Comparison

| Feature | SC-NeuroCore QAT | snnTorch | Norse | Brevitas |
|---------|:----------------:|:--------:|:-----:|:--------:|
| STE training | Yes | No | No | Yes (ANN) |
| Ternary weights | Yes | No | No | Yes (ANN) |
| Binary weights | Yes | No | No | Yes (ANN) |
| LSQ (learned step) | Yes | No | No | Yes (ANN) |
| PACT (learned clip) | Yes | No | No | Yes (ANN) |
| Per-channel observers | Yes | No | No | Yes (ANN) |
| FPGA-aware | Yes | No | No | Partial |
| SNN-specific | Yes | — | — | No (ANN only) |

SC-NeuroCore is the only framework providing quantisation-aware training
specifically for spiking neural networks with direct FPGA deployment.

## References

- Hubara et al. (2016). "Binarized Neural Networks." NeurIPS 2016.
- Li & Liu (2016). "Ternary Weight Networks." arXiv:1605.04711.
- Jacob et al. (2018). "Quantization and Training of Neural Networks
  for Efficient Integer-Arithmetic-Only Inference." CVPR 2018.
- Deng et al. (2021). "Comprehensive SNN Compressed Accelerator on
  FPGA." IEEE TCAS-I 68(7):2889-2901.
- Esser et al. (2020). "Learned Step Size Quantization." ICLR 2020.
- Choi et al. (2018). "PACT: Parameterized Clipping Activation for
  Quantized Neural Networks." arXiv:1805.06085.
