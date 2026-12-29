<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Utility functions and model import
-->

# Utilities

Core utility modules for bitstream encoding/decoding, random number
generation, and signal analysis.

## Bitstream Encoding

::: sc_neurocore.utils.bitstreams.generate_bernoulli_bitstream

::: sc_neurocore.utils.bitstreams.generate_sobol_bitstream

::: sc_neurocore.utils.bitstreams.bitstream_to_probability

::: sc_neurocore.utils.bitstreams.value_to_unipolar_prob

::: sc_neurocore.utils.bitstreams.unipolar_prob_to_value

::: sc_neurocore.utils.bitstreams.BitstreamEncoder

### BitstreamEncoder in chaotic mode

`BitstreamEncoder(mode="chaotic")` uses `sc_neurocore.chaos.rng.ChaoticRNG`
for `encode()`.

- Inputs are first mapped into unipolar probability.
- Output is produced with the same bitstream interface as Bernoulli/Sobol.
- The encode/decode API and output semantics remain unchanged.
- Equal seeds give the same stream and different seeds another one; without a seed
  the stream is that of the default start of the generator.
- Neighbouring bits depend on one another; see the page of the generators.

For chaotic-rng test coverage and implementation details:

- `src/sc_neurocore/utils/bitstreams.py`
- `src/sc_neurocore/chaos/rng.py`
- `tests/test_chaotic_encoder.py`
- [`docs/api/chaos.md`](chaos.md)

::: sc_neurocore.utils.bitstreams.BitstreamAverager

### Bipolar Encoding

::: sc_neurocore.utils.bitstreams.generate_bipolar_bitstream

::: sc_neurocore.utils.bitstreams.bipolar_to_value

### SC Division (CORDIV, Chen and Hayes 2016)

::: sc_neurocore.utils.bitstreams.sc_divide

#### `sc_divide` contract

- Inputs must have the same shape (`numerator.shape == denominator.shape`).
- Output is a binary stream (`uint8` values in `{0, 1}`) with the same shape.
- Per-bit rule:
  - `x[t] = 1` -> `z[t] = 1`
  - `x[t] = 0` and `y[t] = 1` -> `z[t] = 0`
  - `x[t] = 0` and `y[t] = 0` -> `z[t] = z[t-1]` (hold)

See the hardware state-machine contract for the implementation-backed version:
[`docs/hardware/sc_cordiv.md`](../hardware/sc_cordiv.md).

CORDIV estimates `P(numerator=1) / P(denominator=1)` only for correlated
inputs: both streams compared against one shared random sequence whose
successive values are independent, with the numerator probability not larger
than the denominator probability. A 16-bit LFSR read every clock does not
qualify (see the hardware contract page). For
independent streams it converges to `P(x) / (P(x) + P(y) - P(x) P(y))`
instead, and short streams add sampling error. Use this function as a
bitstream contract, not as a floating-point division replacement.

### Adaptive Bitstream Length

Compute minimum bitstream length for target precision via Hoeffding,
Chebyshev, or variance bounds.

::: sc_neurocore.utils.bitstreams.adaptive_length

#### `adaptive_length` contract

- Supported methods: `hoeffding`, `chebyshev`, `variance`.
- Output is at least `min_length` and at most `max_length`.
- When more than `max_length` bits are needed, the function returns `max_length`
  and warns with a `RuntimeWarning` that names the error these bits keep.
- The bounds hold for independent bits. The output of `sc_divide` needs longer
  streams, see [the divider's page](../hardware/sc_cordiv.md#stream-length).
- Returned length is rounded up to a power of two (Sobol compatibility).
- Invalid parameters (`epsilon <= 0`, unknown methods, `confidence >= 1`) raise
  `ValueError`.

The method controls the precision/speed tradeoff:

| Method | Use when |
|--------|----------|
| `hoeffding` | Distribution-free confidence bound for Bernoulli streams. |
| `chebyshev` | Variance-aware confidence bound where `p` matters. |
| `variance` | Quick sizing from `p(1-p)/epsilon^2` without confidence input. |

Validation:

- `tests/test_adaptive_length.py`
- `tests/test_cordiv_division_sc_divide.py` and
  `tests/test_cordiv_division_adaptive_length.py` (empirical check of division
  with generated stream lengths)

## LDS Decorrelation (Sobol/Halton)

Multi-dimensional low-discrepancy sequences for per-synapse decorrelation.

::: sc_neurocore.utils.lds_decorrelation.generate_decorrelated_bitstreams

::: sc_neurocore.utils.lds_decorrelation.star_discrepancy_estimate

## Random Number Generation

::: sc_neurocore.utils.rng.RNG

### `RNG` contract

- `RNG(seed=None)` delegates entropy selection to NumPy; integer seeds must be
  non-negative. Boolean seeds are rejected because they alias integer seeds.
- Scalar `random`, `normal`, `uniform`, and `bernoulli` calls return Python
  `float`/`bool` values. Calls with `size` return dtype-stable NumPy arrays.
- `normal` requires finite `mean` and strictly positive finite `std`.
- `uniform` requires finite bounds with `low < high`.
- `bernoulli` requires finite `p` in the closed interval `[0, 1]`.
- Invalid distribution parameters fail before a draw, so rejected calls do not
  advance the instance stream.

## Adaptive Utilities

::: sc_neurocore.utils.adaptive

## Connectome Generation

::: sc_neurocore.utils.connectomes

## Decorrelators

::: sc_neurocore.utils.decorrelators

## Fault Injection

::: sc_neurocore.utils.fault_injection

## FSM Activations

::: sc_neurocore.utils.fsm_activations

## Model Bridge

`SCBridge.load_from_state_dict` scales each matching dense matrix according
to the receiving layer's `sc_mode`.

- In unipolar mode, the minimum maps to 0 and the maximum to 1. A constant
  matrix gives every connection probability 0.5. The bridge measures integer
  distances before converting them to floating point, even when the span
  exceeds the range of the original type.
- In bipolar mode, each weight is divided by the largest absolute value
  in the matrix, as in `export_sc_layers`. An all-zero matrix stays zero.
  For example, `[-4, 0, 2]` becomes `[-1, 0, 0.5]`. You can also call
  `normalize_weights(weights, encoding="bipolar")` directly.

Use `VectorizedSCLayer.from_exported_weights` to restore a trained layer
that already carries an encoding and scaled weights. Loading raw weights
through the bridge always scales them again.

```python
import numpy as np

from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.utils.model_bridge import SCBridge

layer = VectorizedSCLayer(n_inputs=3, n_neurons=1, length=64, seed=7)
layers = {"fc": layer}
checkpoint = {"fc.weight": np.array([[-128, 0, 127]], dtype=np.int8)}
SCBridge.load_from_state_dict(checkpoint, layers)
stored = SCBridge.export_to_numpy(layers)["fc.weight"]
np.testing.assert_array_equal(stored, [[0, 128 / 255, 1]])
np.testing.assert_array_equal(layer.forward([0.0, 0.0, 1.0]), [1.0])
```

Use Boolean, integer or finite real floating point arrays. For a PyTorch
state dictionary, supply detached CPU tensors that NumPy can read. The
bridge checks all matching matrices before it writes to any layer. A NaN
or an infinity raises `ValueError`, so a rejected matrix leaves the earlier
layers unchanged. A missing key, a different shape or a sparse layer
leaves that layer alone. To preserve the connections of a sparse layer,
use `store_layer_weights` with a sparse matrix that has the same nonzero positions.

::: sc_neurocore.utils.model_bridge
