<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 64: Turn Numbers Into Spikes

A spiking network needs spikes at its input, and `sc_neurocore.encoding` has seven ways to turn numbers into
them. This tutorial shows what each of them writes, measures how well the numbers can be read back, and explains
the ranking that `EncodingOptimizer` gives.

The examples build on one another; run them in order.

## 1. Five codes for a value

These take values between 0 and 1 and a number of time steps, and return one row for each step and one
column for each value. Here every value is printed as a line in time:

```python
import numpy as np
from sc_neurocore.encoding import (
    burst_encode, latency_encode, phase_encode, rank_order_encode, rate_encode,
)

values = np.array([0.2, 0.5, 0.8])
for encode in (rate_encode, latency_encode, phase_encode, burst_encode, rank_order_encode):
    spikes = encode(values, 20)
    print(encode.__name__)
    for value, line in zip(values, spikes.T):
        print(f"   {value}  {''.join('|' if spike else '.' for spike in line)}")
```

```text
rate_encode
   0.2  ..|..|.|......|....|
   0.5  .|.|||||..|.||.||..|
   0.8  |||.|||||||.||||..||
latency_encode
   0.2  ...............|....
   0.5  .........|..........
   0.8  ...|................
phase_encode
   0.2  .|.......|.......|..
   0.5  ...|.......|.......|
   0.8  .....|.......|......
burst_encode
   0.2  |...................
   0.5  ||..................
   0.8  ||||................
rank_order_encode
   0.2  ..|.................
   0.5  .|..................
   0.8  |...................
```

| Code | Where the value is |
|------|--------------------|
| rate | in the probability of a spike in each step; the draws depend on `seed` |
| latency | in the time of the single spike: the larger the value, the earlier |
| phase | in the place within a cycle of `n_phases` steps, 8 unless you change it |
| burst | in the number of spikes at the start, at most `max_burst`, 5 unless you change it |
| rank order | nowhere: only the order of the values is kept, the largest first |

A value of 0 gives no spike, except in the phase code. In the rank order code all values beyond the
number of steps share the last step.

## 2. How well can the value be read back?

Read each code the way it was written and compare with the values, for short and long windows:

```python
values = np.random.default_rng(0).random(2000)

for steps in (8, 32, 128):
    first = latency_encode(values, steps).argmax(axis=0)
    phase = phase_encode(values, steps).argmax(axis=0)
    read = {
        "rate": rate_encode(values, steps).mean(axis=0),
        "latency": 1 - first / (steps - 1),
        "phase": phase / 7,
        "burst": burst_encode(values, steps).sum(axis=0) / 5,
    }
    errors = "  ".join(f"{name} {np.abs(got - values).mean():.3f}" for name, got in read.items())
    print(f"{steps:3} steps: {errors}")
```

```text
  8 steps: rate 0.112  latency 0.071  phase 0.072  burst 0.102
 32 steps: rate 0.054  latency 0.017  phase 0.072  burst 0.102
128 steps: rate 0.027  latency 0.004  phase 0.072  burst 0.102
```

- The error of the rate code falls with the square root of the number of steps, that of the latency
  code with the number itself.
- Phase and burst have as many levels as you give them. More steps do not help; `n_phases` and
  `max_burst` do.
- The latency code puts the value into one spike. When that spike is lost, so is the value. In the rate
  code one spike of many hardly matters.

## 3. Two codes for a signal

`delta_encode` and `sigma_delta_encode` take a signal in time and mark the steps in which something
happens. With `signed=True` a spike is 1 for a rise and -1 for a fall:

```python
from sc_neurocore.encoding import delta_encode, sigma_delta_encode

time = np.linspace(0, 1, 60)
step = np.where(time < 0.5, 0.0, 1.0)
wave = np.sin(2 * np.pi * time)
for name, signal in (("step", step), ("slow wave", wave)):
    for encode in (delta_encode, sigma_delta_encode):
        spikes = encode(signal, threshold=0.2, signed=True)[:, 0]
        print(f"{name:10}{encode.__name__:19}{''.join('.+-'[spike] for spike in spikes)}")
```

```text
step      delta_encode       ..............................+.............................
step      sigma_delta_encode ..............................+++++.........................
slow wave delta_encode       ............................................................
slow wave sigma_delta_encode ..+.+..+.+..............-.-.-.-.-.-.-..-.............+..+.+.
```

`delta_encode` compares each step with the one before. A signal that changes by less than `threshold`
in one step never gives a spike, however far it moves in the end. `sigma_delta_encode` compares the signal with
what its spikes have sent so far, one `threshold` for each, so it follows slow changes too. A jump takes one spike for
each threshold.

The receiver adds the same sum up and gets the signal back, less than one threshold wrong as long as the signal moves
by at most a threshold in a step:

```python
threshold = 0.05
fine = np.sin(2 * np.pi * np.linspace(0, 1, 600))
spikes = sigma_delta_encode(fine, threshold=threshold, signed=True)[:, 0]
received = threshold * np.cumsum(spikes)
print("spikes in 600 steps:", np.count_nonzero(spikes))
print("within one threshold:", bool(np.abs(received - fine).max() < threshold))
```

```text
spikes in 600 steps: 75
within one threshold: True
```

Without `signed` both write 0 and 1 and leave out whether the signal went up or down. A network sees that something
changed, but the signal cannot be computed back from the spikes.

## 4. The ranking

`EncodingOptimizer` ranks the five codes for values:

```python
from sc_neurocore.encoding import EncodingOptimizer

data = np.random.default_rng(42).random((100, 32))
for advice in EncodingOptimizer(T=32).recommend(data):
    print(f"{advice.encoding:11} score {advice.score:.2f}, {advice.sparsity:.0%} of the steps silent, "
          f"read back {advice.info_preserved:.2f}")
```

```text
rate        score 0.94, 46% of the steps silent, read back 0.98
latency     score 0.90, 97% of the steps silent, read back 1.00
burst       score 0.88, 93% of the steps silent, read back 0.97
phase       score 0.79, 88% of the steps silent, read back 0.99
rank_order  score 0.76, 97% of the steps silent, read back 0.72
```

The score is a rule of thumb with three parts:

- One half is a fixed preference for the code, moved a little by properties of the data: the share of
  values near 0, their spread and how much a row resembles the one before.
- `info_preserved` counts 30 %. It is the correlation between the values and what is read from their spikes: the
  number of spikes for rate and burst, the step of the first spike for the other three. It is measured on up to 100
  values from the whole of the data. Rank order loses here because 100 values share 32 steps.
- The share of silent steps counts 20 %.

Half of the score is thus an opinion. Take it as an order in which to try, train your network with the first candidates
and keep the one that does best.

## 5. On an FPGA

`hdl/sc_bitstream_encoder.v` is a rate encoder: a shift register makes a pseudo-random number in every
clock and a comparator sets it against the value. The repository has no hardware for the other codes.

## Further reading

- [Encodings](../api/encoding_zoo.md) lists the parameters.
- [Tutorial 12: Signal Processing](12_neuromorphic_signal_processing.md) encodes signals for a network.
- W. Guo et al.: "Neural coding in spiking neural networks: a comparative study for robust neuromorphic systems".
  Frontiers in Neuroscience 15, 638474, 2021.
