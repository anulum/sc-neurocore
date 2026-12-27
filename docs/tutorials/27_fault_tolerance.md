<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 27: Fault Tolerance — SC's Fundamental Advantage

Stochastic computing has inherent fault tolerance: a single bit-flip
in a bitstream changes the encoded probability by only $1/L$. In contrast,
a bit-flip in a fixed-point register can corrupt the MSB and cause
catastrophic error. This property makes SC circuits naturally suited for
radiation-hardened, memristive, and other unreliable hardware substrates.

## Why SC is Fault-Tolerant

In fixed-point arithmetic, bit position determines significance. A flip
in bit 15 (MSB) of a Q8.8 value changes the result by 128.0. A flip in
bit 0 (LSB) changes it by 0.004. The expected error from a random bit-flip
is large: averaged over the 16 positions, one flip changes the value by 16.0.

In SC, every bit has equal weight: $1/L$. A flip in any position changes
the encoded probability by exactly $1/L$. With $L=1024$, the worst-case
single-bit error is 0.001 — always small, regardless of which bit flipped.

| Metric | Fixed-point Q8.8 | SC (L=1024) |
|--------|:---:|:---:|
| Worst-case single-bit error | 128.0 | 0.001 |
| Mean single-bit error | 16.0 | 0.001 |
| Graceful degradation | No (MSB flip = catastrophe) | Yes (linear) |
| Mean error of 0.7 when 10% of the bits flip | 23 | 0.04 |

The range of Q8.8 reaches from -128 to 128, that of a unipolar stream from 0 to 1. A number
that saturates at 1 after a fault, or a word with a parity bit, would be off by less than the
plain register of this comparison.

## 1. SC vs Fixed-Point Under Bit Flips

```python
import numpy as np
from sc_neurocore.utils.bitstreams import generate_bernoulli_bitstream, bitstream_to_probability
from sc_neurocore.utils.rng import RNG
from sc_neurocore.utils.fault_injection import FaultInjector

np.random.seed(0)
rng = RNG(seed=0)
p_true = 0.7
N_TRIALS = 1000

for error_rate in [0.01, 0.05, 0.10, 0.20]:
    sc_errors = []
    fp_errors = []

    for _ in range(N_TRIALS):
        # SC: flip bits in a 1024-bit stream
        bs = generate_bernoulli_bitstream(p_true, 1024, rng)
        corrupted = FaultInjector.inject_bit_flips(bs, error_rate)
        sc_errors.append(abs(bitstream_to_probability(corrupted) - p_true))

        # Fixed-point Q8.8: flip bits in a 16-bit register
        q_val = int(round(p_true * 256))
        bits = q_val
        for pos in range(16):
            if np.random.random() < error_rate:
                bits ^= (1 << pos)
        if bits >= 32768:
            bits -= 65536
        fp_errors.append(abs(bits / 256.0 - p_true))

    print(f"Error rate {error_rate*100:4.0f}%: "
          f"SC={np.mean(sc_errors):.3f}  FP={np.mean(fp_errors):.1f}")
```

```text
Error rate    1%: SC=0.012  FP=3.6
Error rate    5%: SC=0.021  FP=13.6
Error rate   10%: SC=0.040  FP=23.0
Error rate   20%: SC=0.080  FP=42.8
```

If a share `r` of the bits flips, a stream of probability `p` moves to `p + r (1 - 2 p)`: 0.7
becomes 0.66 at 10%. At 1% the noise of the stream itself, 0.014 for 1,024 bits, is larger than
that shift.

## 2. Degradation Curves

Plot how accuracy degrades with increasing fault rate:

```python
import numpy as np
from sc_neurocore.utils.bitstreams import generate_bernoulli_bitstream, bitstream_to_probability
from sc_neurocore.utils.rng import RNG
from sc_neurocore.utils.fault_injection import FaultInjector

np.random.seed(0)
rng = RNG(seed=0)
p_true = 0.8
error_rates = np.linspace(0, 0.3, 31)
sc_degradation = []
fp_degradation = []

for rate in error_rates:
    sc_err, fp_err = [], []
    for _ in range(200):
        # SC
        bs = generate_bernoulli_bitstream(p_true, 512, rng)
        c = FaultInjector.inject_bit_flips(bs, rate)
        sc_err.append(abs(bitstream_to_probability(c) - p_true))

        # Fixed-point
        val = int(round(p_true * 256))
        for pos in range(16):
            if np.random.random() < rate:
                val ^= (1 << pos)
        if val >= 32768:
            val -= 65536
        fp_err.append(abs(val / 256.0 - p_true))

    sc_degradation.append(np.mean(sc_err))
    fp_degradation.append(np.mean(fp_err))

# SC degrades linearly, fixed-point degrades catastrophically
print(f"At 5%:  SC={sc_degradation[5]:.3f}  FP={fp_degradation[5]:.1f}")
print(f"At 15%: SC={sc_degradation[15]:.3f}  FP={fp_degradation[15]:.1f}")
print(f"At 30%: SC={sc_degradation[30]:.3f}  FP={fp_degradation[30]:.1f}")
```

```text
At 5%:  SC=0.030  FP=15.9
At 15%: SC=0.091  FP=28.9
At 30%: SC=0.179  FP=47.7
```

Do not take 0.5 for such a test: flipping bits of a stream that holds as many ones as zeros
does not change its probability at all.

## 3. Hardware-Aware Training (Memristive Defects)

Real memristive crossbar arrays have stuck-at faults. SC-NeuroCore's
`HardwareAwareSCLayer` masks stuck synapses during training — the network
learns to route information around defects. A stuck synapse shows 0 or 1; every
other one shows its programmed weight plus a small error of its own.

```python
import numpy as np
from sc_neurocore.layers.hardware_aware import HardwareAwareSCLayer

# Each synapse is stuck with a probability of 10%
np.random.seed(0)
layer = HardwareAwareSCLayer(
    n_inputs=8, n_neurons=4, length=1024,
    stuck_rate=0.10,
    seed=42,
)
print(f"Stuck synapses: {layer.n_stuck} of {8 * 4}")

inputs = np.full(8, 0.5)
target = np.full(4, 2.5)
before = np.abs(layer.weights @ inputs - target).max()

# Gradient descent on the squared error; stuck synapses keep their value
for _ in range(100):
    error = layer.forward(inputs) - target
    layer.update_weights(np.outer(error, inputs), lr=0.1)

after = np.abs(layer.weights @ inputs - target).max()
print(f"Largest error before: {before:.1f}, after: {after:.1f}")
```

```text
Stuck synapses: 3 of 32
Largest error before: 0.7, after: 0.0
```

The healthy synapses of each neuron make up for the stuck ones.

## 4. Adaptive Bitstream Length

Longer bitstreams give higher precision but take more cycles. Use analytical
bounds to compute the minimum length for a target precision:

```python
from sc_neurocore.utils.bitstreams import adaptive_length

# Hoeffding bound (distribution-free)
L_h = adaptive_length(p=0.5, epsilon=0.01, confidence=0.95, method="hoeffding")
print(f"Hoeffding: L={L_h} for 1% precision at 95% confidence")

# Chebyshev bound (uses variance)
L_c = adaptive_length(p=0.5, epsilon=0.01, confidence=0.95, method="chebyshev")
print(f"Chebyshev: L={L_c}")

# One standard deviation (no confidence): two of three streams stay within 1%
L_v = adaptive_length(p=0.5, epsilon=0.01, method="variance")
print(f"Variance:  L={L_v}")
```

```text
Hoeffding: L=32768 for 1% precision at 95% confidence
Chebyshev: L=65536
Variance:  L=4096
```

### Precision-latency tradeoff

| Bitstream length L | Effective bits | Error (two standard deviations at p = 0.5) | Cycles |
|---|---|---|---|
| 64 | ~3 | ±0.125 | 64 |
| 256 | ~4 | ±0.063 | 256 |
| 1024 | ~5 | ±0.031 | 1024 |
| 4096 | ~6 | ±0.016 | 4096 |

Error scales as $O(1/\sqrt{L})$ — doubling precision requires 4x the bits.

## 5. Radiation Hardening

SC's fault tolerance makes it a candidate for space and nuclear environments
where single-event upsets (SEUs) flip random bits. Combined with triple
modular redundancy (TMR):

```python
from sc_neurocore import VectorizedSCLayer
from sc_neurocore.utils.fault_injection import FaultInjector
import numpy as np

# TMR: three copies with the same weights, one of them hit by a fault
rng = np.random.default_rng(0)
weights = rng.uniform(0.0, 1.0, (2, 4))
inputs = np.array([0.3, 0.5, 0.7, 0.9])
outputs = []
for replica in range(3):
    layer = VectorizedSCLayer.from_exported_weights(
        {"weight": weights}, length=4096, seed=replica
    )
    outputs.append(layer.forward(inputs))
outputs[1] = np.zeros(2)  # the second copy no longer answers

# Majority vote (median)
voted = np.median(outputs, axis=0)
print(f"Largest error without a vote: {np.abs(np.array(outputs) - weights @ inputs).max():.1f}")
print(f"Largest error after the vote: {np.abs(voted - weights @ inputs).max():.1f}")
```

```text
Largest error without a vote: 1.8
Largest error after the vote: 0.0
```

The three copies draw different streams, so their answers differ a little even without a fault.
The median takes the middle one and leaves out a copy that is far off.

## Applications

| Domain | Why SC fault tolerance matters |
|--------|-------------------------------|
| **Space** | SEU tolerance without heavy shielding |
| **Medical implants** | Graceful degradation, no catastrophic failure |
| **Memristive hardware** | Works around stuck-at defects |
| **Edge AI** | Tolerates cheap, less reliable hardware |

None of these uses has been tried on a device with this library, and no part of it is certified for
functional safety.

## Further Reading

- [Tutorial 13: Fixed-Point Arithmetic](13_fixed_point_design.md) — Q8.8 details
- [Tutorial 26: Predictive Coding](26_predictive_coding.md) — another SC advantage
- [Safety: FMEA](../safety/FMEA_SNN_COMPILER.md) — failure mode analysis

## Interactive Notebook

Run the hands-on notebook: [`notebooks/15_fault_tolerance.ipynb`](https://github.com/anulum/sc-neurocore/blob/main/notebooks/15_fault_tolerance.ipynb)
