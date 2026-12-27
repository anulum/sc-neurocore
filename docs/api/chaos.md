# Chaos: sequences of the logistic and the tent map

`sc_neurocore.chaos` makes number sequences from two chaotic maps, and bitstreams from those
numbers. It is part of the source checkout and not of the installed package.

The maps are deterministic: each value fixes the next one. The values are spread over (0, 1) like
random draws, but neighbouring values depend on one another, and so do the bits of a stream. Use
the generators to study such streams. Where independent draws are needed, take
`numpy.random.default_rng`.

## What the dependence means for a bitstream

A stream of `ChaoticRNG` has the wanted share `p` of ones. Two neighbouring bits are both 1 with the
probability `p / 2` for `p ≤ 2/3` and `2p - 1` above; for independent bits it is `p²`. The two agree
at `p = 1/2` only. Error bounds for independent bits therefore do not hold, and a stream may not be
multiplied with a delayed copy of itself. Streams from two different start values can be
multiplied.

Rounding leads every sequence into a cycle. From the default start the logistic map repeats 14.6
million values after the first 1.4 million, and the tent map 28.9 million after the first 123
million.

## `ChaoticRNG`: logistic map

`x_{n+1} = r x_n (1 - x_n)`. At `r = 4` the values have the density `1 / (π √(x (1 - x)))`, so most of
them lie near 0 and 1. `generate_bitstream` first makes them uniform by `(2/π) arcsin(√x)` and
compares the result with `p`. The transform holds at `r = 4` only, and another `r` is refused there.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `r` | 4.0 | Parameter of the map, above 3.57 and not above 4. |
| `x` | 0.37 | Start value between 0 and 1. A start that leads to a fixed point, as 1/4 and 3/4 do, is refused. |
| `burn_in` | 100 | Number of values left out before the first one. |

- `lyapunov_exponent(n_steps)` estimates the exponent; at `r = 4` it is `ln 2 ≈ 0.693`.
- `shannon_entropy(n_samples, n_bins)` estimates the entropy of the values in equal bins; at `r = 4`
  and 100 bins it is 6.35 bits, against 6.64 bits for uniform values.
- `autocorrelation(n_samples, max_lag)` is 0 at every lag above 0 for `r = 4`, although each value
  fixes the next. It is no test of independence.
- `random_vectorized(size, n_maps)` takes values from `n_maps` separate sequences in turn, so values
  that are less than `n_maps` apart do not depend on one another.

## `TentMapRNG`: tent map

`x_{n+1} = μ min(x_n, 1 - x_n)`. For a slope just below 2 the values are uniform to about 0.001. At 2
itself a sequence is over after some 50 steps, because each step takes one bit from a binary number,
and that slope is refused.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `mu` | 1.9999 | Slope, above 1 and below 2. |
| `x` | 0.37 | Start value between 0 and 1. |
| `burn_in` | 100 | Number of values left out before the first one. |

## Usage

```python
from sc_neurocore.chaos import ChaoticRNG, TentMapRNG

rng = ChaoticRNG(x=0.37)
bits = rng.generate_bitstream(p=0.3, length=100_000)
print(f"share of ones: {bits.mean():.2f}")
print(f"both neighbours 1: {(bits[1:] & bits[:-1]).mean():.2f}")

other = ChaoticRNG(x=0.61).generate_bitstream(p=0.5, length=100_000)
print(f"product of two streams: {(bits & other).mean():.2f}")

print(f"mean of the tent map: {TentMapRNG().random(100_000).mean():.2f}")
```

```text
share of ones: 0.30
both neighbours 1: 0.15
product of two streams: 0.15
mean of the tent map: 0.50
```

## Reference

S. C. Phatak and S. Suresh Rao, "Logistic map: a possible random-number generator", Physical Review E
51 (1995) 3670-3678, doi:10.1103/PhysRevE.51.3670. They take every fourth value or fewer to remove the
dependence.

::: sc_neurocore.chaos.rng
    options:
      show_root_heading: true
      members:
        - ChaoticRNG
        - TentMapRNG
