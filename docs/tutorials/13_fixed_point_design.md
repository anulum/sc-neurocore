<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 13: Fixed-Point Arithmetic for Hardware

The Verilog neuron of SC-NeuroCore calculates with 16-bit integers. This tutorial explains the
number format, steps the Python model that repeats this arithmetic bit by bit, and shows what
rounding and overflow do.

The examples build on one another; run them in order.

## 1. The Q8.8 format

A Q8.8 number is a signed 16-bit integer that stands for its value divided by 256. The range is
-128 to 127.996 and the step 1/256, so rounding to the nearest number is wrong by at most 1/512:

```python
import numpy as np

def to_q8(value):
    """Round to Q8.8 and limit to the range of 16 bits."""
    return int(np.clip(np.round(value * 256), -32768, 32767))

for value in (1.5, -1.0, 0.7, 200.0):
    print(f"{value} -> {to_q8(value)} -> {to_q8(value) / 256}")
```

```text
1.5 -> 384 -> 1.5
-1.0 -> -256 -> -1.0
0.7 -> 179 -> 0.69921875
200.0 -> 32767 -> 127.99609375
```

The last value does not fit and is limited. That is a decision of `to_q8`; the neuron below does not
limit.

## 2. The neuron

`FixedPointLIFNeuron` is the bit-true model of `hdl/sc_lif_neuron.v`. In each clock cycle

```text
v_next = v + (((v_rest - v) * leak_k) >> 8) + ((I_t * gain_k) >> 8) + noise_in
```

and reaching the threshold gives a spike and a reset. `leak_k` is the share of the distance to
rest that is lost per cycle: 16 means 1/16, and 240 would remove almost everything at once.

```python
from sc_neurocore import FixedPointLIFNeuron

neuron = FixedPointLIFNeuron(refractory_period=0)
trace = [neuron.step(leak_k=16, gain_k=256, I_t=to_q8(0.1)) for _ in range(20)]
print("voltages:", [v for _, v in trace])
print("spikes at", [cycle for cycle, (spike, _) in enumerate(trace) if spike])
```

```text
voltages: [26, 50, 72, 93, 113, 131, 148, 164, 179, 193, 206, 219, 231, 242, 252, 0, 26, 50, 72, 93]
spikes at [15]
```

The Python class waits two cycles after a spike by default, the Verilog module none. Set
`refractory_period` and `REFRACTORY_PERIOD` to the same number when you compare them.

## 3. Compare with floating point

The same equation without rounding shows what the integers cost. The shift rounds towards minus
infinity, so small steps get lost in one direction:

```python
def float_spikes(current, cycles):
    """Spikes of the same neuron in floating point."""
    v, spikes = 0.0, 0
    for _ in range(cycles):
        v += -v / 16 + current
        if v >= 1.0:
            v, spikes = 0.0, spikes + 1
    return spikes

def fixed_spikes(current, cycles):
    """Spikes of the fixed-point neuron."""
    neuron = FixedPointLIFNeuron(refractory_period=0)
    return sum(neuron.step(16, 256, to_q8(current))[0] for _ in range(cycles))

for current in (0.064, 0.07, 0.1, 0.3):
    print(f"I={current}: float {float_spikes(current, 1000)}, fixed {fixed_spikes(current, 1000)}")
```

```text
I=0.064: float 16, fixed 0
I=0.07: float 28, fixed 26
I=0.1: float 62, fixed 62
I=0.3: float 250, fixed 250
```

Near the threshold current the rounding decides whether the neuron fires at all. Test a design with
the currents that it will meet, not only with strong ones.

## 4. Overflow

The registers of the neuron do not saturate. A sum outside 16 bits wraps to the other end of the
range, in Python as in Verilog:

```python
neuron = FixedPointLIFNeuron(v_threshold=32767)
print(neuron.step(leak_k=0, gain_k=256, I_t=30000))
print(neuron.step(leak_k=0, gain_k=256, I_t=30000))
```

```text
(0, 30000)
(0, -5536)
```

The second voltage is negative although both currents were positive. Keep the threshold and the
largest input so small that their sum stays below 32768.

## 5. Quantise the weights

Rounding the weights of a layer changes its output less than the noise of the bitstreams does:

```python
from sc_neurocore import VectorizedSCLayer

weights = np.random.default_rng(0).uniform(size=(10, 50))
rounded = np.round(weights * 256) / 256
x = np.random.default_rng(1).uniform(size=50)
layer = VectorizedSCLayer.from_exported_weights({"weight": rounded}, length=512, seed=0)

print(f"largest change of an output by rounding: {np.abs((rounded - weights) @ x).max():.3f}")
print(f"largest error with streams of 512 bits: {np.abs(layer.forward(x) - rounded @ x).max():.3f}")
```

```text
largest change of an output by rounding: 0.013
largest error with streams of 512 bits: 0.170
```

## 6. Write the weights for Verilog

`$readmemh` reads one hexadecimal number per line. Convert to a Python integer before masking, so
that negative values become their 16-bit pattern:

```python
from pathlib import Path

matrix = np.array([[0.5, -0.25], [1.0, 0.0]])
words = [f"{to_q8(value) & 0xFFFF:04X}" for value in matrix.ravel()]
Path("weights.hex").write_text("\n".join(words) + "\n", encoding="ascii")
print(words)
```

```text
['0080', 'FFC0', '0100', '0000']
```

```verilog
reg signed [15:0] weights [0:3];
initial $readmemh("weights.hex", weights);
```

## Further reading

- [Tutorial 09: Hardware Co-simulation](09_hardware_cosimulation.md) compares the Python model with
  the simulated Verilog.
- [Co-simulation guide](../guides/cosimulation_guide.md)
- [Formal verification](../guides/formal_verification.md)
