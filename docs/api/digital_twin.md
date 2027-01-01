<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Digital twin fixed-point weights and timing
-->

# Digital Twin — Weights on Imperfect Hardware

Change trained weights and thresholds the way hardware does, to measure how much a network bears, or to train it with
those changes.

## Which hardware does what

| Imperfection | Where it occurs | Setting |
|--------------|-----------------|---------|
| Rounding to a fixed-point number | every digital circuit | `quantization_bits` |
| Every weight a little different | analogue and mixed-signal synapses | `weight_cv` |
| Every threshold a little different | analogue and mixed-signal neurons | `threshold_cv` |
| Time steps of unequal length | circuits without an exact clock | `clock_jitter_pct` |

An FPGA only rounds: the weights of a design are the same in every chip. The random settings describe analogue and
mixed-signal chips. Their defaults are examples, not measurements of a device; take the values from the data of yours.

## Components

- **`FPGAMismatchModel`** — Rounds and varies weights, thresholds and time steps.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `quantization_bits` | 16 | Bits of a signed fixed-point number, half of them fraction bits (16 = Q8.8) |
| `weight_cv` | 0.02 | Weight perturbation coefficient of variation |
| `threshold_cv` | 0.05 | Per-neuron threshold variation |
| `clock_jitter_pct` | 0.01 | Clock period variation |
| `seed` | 42 | RNG seed for reproducibility |

**Methods:**

- `quantize(values)` — Round to the format and limit to its range
- `perturb_weights(weights)` — Multiply every weight by its own random factor, then `quantize`
- `perturb_thresholds(thresholds)` — The same for thresholds
- `jitter_timing(n_steps)` — Relative length of every time step, limited to [0.9, 1.1]
- `apply_to_network_weights(weights)` — `perturb_weights` for a list of matrices
- `mismatch_report(weights)` — Compare the weights with those of a newly drawn chip

## Checking a fixed-point weight

For a signed word of *b* bits the scale is `2**(b // 2)`. The smallest
code is `-2**(b - 1)` and the largest is `2**(b - 1) - 1`. Divide these
codes by the scale to get the limits in the units of the weight.
`quantize` limits the input before multiplication and rounds half steps
to the even code. In Q8.8, an integer input of 128 gives 127.99609375.

Supply finite real arrays. Integer inputs use floating point arithmetic
and narrow floating inputs gain precision if needed. The largest supported
word has one sign bit plus the significant bits of NumPy's `longdouble`
on the host. A wider grid raises `ValueError`.

## Usage

```python
from sc_neurocore.digital_twin import FPGAMismatchModel
import numpy as np

model = FPGAMismatchModel(quantization_bits=16, weight_cv=0.02)

# Apply to trained weights
weights = [np.random.randn(64, 32) * 0.1, np.random.randn(10, 64) * 0.1]
faulted = model.apply_to_network_weights(weights)

# Get error report
report = model.mismatch_report(weights)
print(f"MAE: {report['mean_absolute_error']:.6f}")
print(f"Max error: {report['max_absolute_error']:.6f}")
```

See [Tutorial 48: Digital Twin](../tutorials/48_digital_twin.md).

::: sc_neurocore.digital_twin
    options:
      show_root_heading: true

## Compiler-Service Sync Contract

The digital-twin replay boundary used by compiler-service planning lives in
`sc_neurocore.compiler_service`. It records checkpoint cadence, drift budget,
event channels, and replay-verification requirements before any live FPGA
update package is accepted. See [Compiler Service Contract](compiler_service.md).
