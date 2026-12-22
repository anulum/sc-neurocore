# Quantisation-Aware Training — STE for Hardware Deployment

Train SNNs through quantisation using straight-through estimators (STE). The missing link between training and FPGA deployment: weights are quantised in the forward pass but maintain full precision in the backward pass.

## How STE Works

Standard quantisation is non-differentiable (rounding has zero gradient almost everywhere). The straight-through estimator passes the gradient through quantisation as if it weren't there:

- **Forward:** `W_q = round(W / scale) * scale` (quantized)
- **Backward:** `∂L/∂W = ∂L/∂W_q` (identity, as if no quantization)

Training in this way makes the weights tolerate their own quantisation noise. At export time, weights are already at target precision.

## Components

- **`QuantizedSNNLayer`** — SNN layer with quantisation-aware forward pass.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_inputs` | (required) | Input dimension |
| `n_neurons` | (required) | Output dimension |
| `weight_bits` | 8 | Target weight precision (2, 4, 8, 16) |
| `threshold` | 1.0 | LIF spike threshold |
| `tau_mem` | 20.0 | Membrane time constant |

- **`TernaryWeights`** — Ternary quantisation: {-1, 0, +1}. 94% memory reduction. Weights with `|w| < threshold_ratio * mean(|w|)` become 0.
- **`quantize_aware_train_step`** — One QAT training step with STE gradient flow. Returns `{'output', 'loss'}`.
- **`_ste_quantize`** — Core quantisation function. Supports symmetric and asymmetric modes.

### Learned quantisers (PyTorch)

The PyTorch quantisers take bit widths from 2 to 24. A `float32` number keeps 24 significant bits, so a wider grid
would have codes that cannot be told apart.

Higher-accuracy quantisers that learn their parameters during training instead of fixing them from the running range:

- **`LSQLinear` / `LSQQuantizer`** — Learned Step Size Quantization (Esser et al. 2020). The quantiser step size is a trainable parameter, per-tensor or per-output-channel, learned jointly with the weights. `export_quantized()` returns integer codes plus the learned step(s).
  Weights that are all zero are quantised to zero, and the first weights that are not set the step. A step that the
  optimiser moves to zero or below is set again from the weights. Weights that are not finite are refused by the export.
- **`PACTActivation`** — PArameterized Clipping acTivation (Choi et al. 2018). A learnable clipping bound `alpha` bounds the activation range before uniform quantisation, so low-bit activations no longer need a hand-tuned clip.
  Only inputs at or above `alpha` give `alpha` a gradient, so it grows where it cuts the signal and shrinks through an L2
  penalty alone. The paper uses the strength of the weights for it: pass `weight_decay` to the optimiser.
- **`MinMaxObserver` / `PerChannelMinMaxObserver`** — Range observers that turn calibration statistics into `(scale, zero_point)`, per-tensor or per-channel. Per-channel weight scales recover the accuracy a single per-tensor scale loses across channels of differing magnitude.
  The range is part of the `state_dict`, so a calibration can be stored and loaded. A tensor that is empty or holds NaN
  or infinity is refused, and so is a negative value on a grid that is symmetric and unsigned, because that grid starts
  at zero; use `symmetric=False` for such data.
- **`fake_quantize`** — Quantise/de-quantise helper (no STE) used to evaluate observer scales.
- **`LSQPACTLIFNet`** — Feedforward LIF SNN wiring LSQ per-channel weight quantisation and a PACT-quantised analogue input end to end.

### Networks (PyTorch)

Three feedforward networks take the widths of `SpikingNet`, `n_hidden` as one width or a sequence of widths, and return
the same readout: spike counts and summed membranes.

- **`QuantizedLIFNet`**, made of **`QuantizedLinear`** — Rounds the weights to a grid of 2 to 24 bits up to the largest
  weight. `export_quantized()` gives each layer its codes as `int8` for up to 8 bits, as `int16` for up to 16 and as
  `int32` above, and `weight_int * scale` are the weights of the forward pass.
- **`SCAwareLIFNet`**, made of **`SCAwareLinear`** — Gives each weight, in training mode, the noise that it has when a
  bipolar bitstream of `L` bits carries it: normal noise with a standard deviation of `sqrt((1 - w²) / L)`. The noise
  takes no part in the gradient. The weights count as limited to [-1, 1], and a weight outside this range keeps the
  gradient that leads it back.
- **`LSQPACTLIFNet`** — Learns the steps of the weights and the bound of the input, as above.
- **`ste_quantize`** — Rounds a tensor to a grid over its own range and passes the gradient through.

The exports are copies, so further training does not change them. A network whose weights or biases are not finite is
not exported.

## Usage

```python
from sc_neurocore.qat import QuantizedSNNLayer, quantize_aware_train_step, TernaryWeights
import numpy as np

# Create QAT layer
layer = QuantizedSNNLayer(n_inputs=784, n_neurons=128, weight_bits=8)

# One pattern and the neurons that should answer it
x_train = np.random.default_rng(0).random(784)
y_target = np.zeros(128)
y_target[:10] = 1.0

# Training loop with STE
for epoch in range(100):
    result = quantize_aware_train_step(layer, x_train, y_target, lr=0.01)
print(f"Loss: {result['loss']}")

# Export hardware-ready weights (already quantised to 8-bit)
hw_weights = layer.export_weights()

# Ternary quantisation for extreme compression
tw = TernaryWeights(threshold_ratio=0.7)
ternary = tw.quantize(layer.W)
print(f"Zeros: {tw.sparsity(layer.W):.0%}, values: {np.unique(ternary)}")
```

```text
Loss: 0.0
Zeros: 43%, values: [-1.  0.  1.]
```

**References:** QP-SNN (ICLR 2025), SpikeFit (EurIPS 2025).

See [Tutorial 77: QAT](../tutorials/77_qat.md).

::: sc_neurocore.qat.quantize
    options:
      show_root_heading: true
      members:
        - QuantizedSNNLayer
        - TernaryWeights
        - quantize_aware_train_step

## Quantised Spiking Networks

::: sc_neurocore.qat.torch_qat
    options:
      show_root_heading: true
      members:
        - QuantizedLIFNet
        - QuantizedLinear
        - SCAwareLIFNet
        - SCAwareLinear
        - LSQPACTLIFNet
        - ste_quantize

## Learned Step Size Quantisation

::: sc_neurocore.qat.lsq
    options:
      show_root_heading: true
      members:
        - LSQLinear
        - LSQQuantizer

## PACT Activation

::: sc_neurocore.qat.pact
    options:
      show_root_heading: true
      members:
        - PACTActivation

## Quantisation Observers

::: sc_neurocore.qat.observers
    options:
      show_root_heading: true
      members:
        - MinMaxObserver
        - PerChannelMinMaxObserver
        - fake_quantize
