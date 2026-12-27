<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Checks of equations and formats before hardware is generated -->

# Static Analysis Guide

SC-NeuroCore provides compile-time static analysis for guard bits, overflow
proofs, Q-format envelope proofs, formal assertions, pipeline depth, and power
estimation. All of them work on the equations or on the generated Verilog, before
synthesis.

## 1. Guard-Bit Auto-Computation

A sum of several words can leave the word although each term fits. Guard bits
are the extra bits that hold every such sum.

### Theory

For N additions, the accumulator needs `⌈log₂(N+1)⌉` extra MSBs:

| Additions | Terms | Guard Bits | Example |
|:---------:|:-----:|:----------:|---------|
| 0 | 1 | 0 | `a * b` |
| 1 | 2 | 1 | `a + b` |
| 3 | 4 | 2 | `a + b + c + d` |
| 7 | 8 | 3 | 8-term sum |
| 15 | 16 | 4 | 16-term sum |

### API

```python
from sc_neurocore.compiler.static_analysis import (
    compute_guard_bits,
    compute_guard_bits_multi,
)

# Single expression
bits = compute_guard_bits("-(v - v_rest) / tau_m + R * I / C")
print(f"Guard bits needed: {bits}")  # → 2

# Multi-ODE system (e.g. Izhikevich)
guard = compute_guard_bits_multi({
    "v": "0.04 * v * v + 5 * v + 140 - u + I",
    "u": "a * (b * v - u)",
})
print(f"v needs {guard['v']} guard bits")
print(f"u needs {guard['u']} guard bits")
```

### How It Works

The function parses the expression into a Python AST and counts `Add` and
`Sub` nodes. `⌈log₂(count + 1)⌉` bits suffice for sums of terms that each fit the
word. A product or a quotient that leaves the word by itself is not counted:
`a * b` needs 0 guard bits here and can still overflow. Section 2 follows such
values with the bounds of the variables.

---

## 2. Formal Overflow Proof (Interval Arithmetic)

A simulation shows an overflow only for the inputs that it happens to use. An
interval proof covers every input inside the bounds that you give.

### Theory

Interval arithmetic propagates value bounds through every operation:

```text
[a, b] + [c, d] = [a+c, b+d]
[a, b] − [c, d] = [a−d, b−c]
[a, b] × [c, d] = [min(ac,ad,bc,bd), max(ac,ad,bc,bd)]
[a, b] / [c, d] = [a,b] × [1/d, 1/c]  (if 0 ∉ [c,d])
```

The intervals are carried through the datapath that the compiler generates, as
integer codes and with its rounding. The proof holds when every one of these
values fits:

| Value | Must fit in |
|-------|-------------|
| a name (state, input, parameter) or a constant | the word |
| a product or a quotient | the word, and before its shift twice the word width |
| a sum, a difference or a turned sign inside the expression | twice the word width |
| the result | the word |

In an unsigned format, none of them may be negative.

### API

```python
from sc_neurocore.compiler.static_analysis import prove_no_overflow

result = prove_no_overflow(
    "-(v - v_rest) / tau_m + R * I / C",
    bounds={
        "v": (-128, 127),       # Q8.8 range
        "v_rest": (-65, -65),   # Constant
        "tau_m": (10, 10),      # Constant
        "R": (1, 1),            # Constant
        "I": (0, 100),          # Input range
        "C": (1, 1),            # Constant
    },
    data_width=16, fraction=8,
)

if result.proven_safe:
    print("Proven: no value of the expression leaves its width at Q8.8")
    print(f"   Output range: [{result.expr_interval.lo:.2f}, {result.expr_interval.hi:.2f}]")
    print(f"   Q8.8 range:   [{result.q_min:.2f}, {result.q_max:.2f}]")
    print(f"   Margin:       lo={result.margin_lo:.2f}, hi={result.margin_hi:.2f}")
else:
    print(f"Not proven: {result.limiting_term} can leave its width")
    print(f"   Expression can reach [{result.expr_interval.lo:.2f}, {result.expr_interval.hi:.2f}]")
    print(f"   Q8.8 only covers [{result.q_min:.2f}, {result.q_max:.2f}]")
```

### Result Fields

| Field | Type | Description |
|-------|------|-------------|
| `proven_safe` | `bool` | `True` if no value of the datapath, the result included, can leave its width |
| `limiting_term` | `str` | The first part of the expression that can leave its width; empty when the proof holds |
| `expr_interval` | `Interval` | Range of the result in real numbers `[lo, hi]` |
| `q_min` | `float` | Minimum representable Q-format value |
| `q_max` | `float` | Maximum representable Q-format value |
| `margin_lo` | `float` | Distance from output min to Q-format min (positive = safe) |
| `margin_hi` | `float` | Distance from output max to Q-format max (positive = safe) |

The two margins describe the result only. A term inside the expression can fail
while both are positive: at Q8.8, `a * b / c` with all three at 100 has the result
100, but the product 10,000 wraps in the circuit before the division.

```python
result = prove_no_overflow("a * b / c", {"a": (100, 100), "b": (100, 100), "c": (100, 100)})
assert not result.proven_safe
assert result.limiting_term == "a * b"
```

### The update of a state

The proof covers the expression that you give and nothing beyond it. The right-hand
side of an equation can be safe while the state it changes leaves the word. Prove
the update as an expression of its own, with the time step as a constant:

```python
rhs = "-(v - v_rest) / tau_m + I"
bounds = {"v": (-80, 30), "v_rest": (-65, -65), "tau_m": (10, 10), "I": (0, 100)}

assert prove_no_overflow(rhs, bounds).proven_safe
assert prove_no_overflow(f"v + 0.5 * ({rhs})", bounds).proven_safe

bounds["v"] = (-80, 100)
assert prove_no_overflow(rhs, bounds).proven_safe
assert not prove_no_overflow(f"v + 0.5 * ({rhs})", bounds).proven_safe
```

The bounds of a state are an assumption. The proof does not show that the state
stays inside them over many steps.

### Limitations

- The operations are `+`, `-`, `*` and `/`. Any other one is refused.
- Division by an interval that contains zero, or by a number whose code is zero,
  fails the proof.
- The proof is sound but not complete: it treats every occurrence of a variable as
  independent, so it can refuse an expression that is safe.
- Bounds must be two finite numbers, the smaller first. Other bounds are refused.

---

## 3. Fixed-Point Envelope Width Proofs

Mixed Q8.8/Q16.16 and block-floating dense layers compute conservative
absolute Q-code bounds per output lane.  A realised dot product can be small
because positive and negative terms cancel, but the hardware accumulator still
needs enough width for the absolute product envelope.  `prove_fixed_point_envelope`
turns those bounds into a static, machine-checkable Q-format safety proof.

### API

```python
from sc_neurocore.compiler.static_analysis import prove_fixed_point_envelope

proof = prove_fixed_point_envelope(
    [531_400],          # conservative absolute Q16.16 bound codes
    total_bits=32,
    fractional_bits=16,
)

assert proof.static_overflow_proven_safe
assert proof.required_total_bits == 21
assert proof.required_integer_bits == 5
assert proof.width_headroom_bits == 11
```

For a saturating mixed-dense probe:

```python
probe = prove_fixed_point_envelope(
    [17_454_214_414_336],
    total_bits=32,
    fractional_bits=16,
)

assert probe.saturation_required
assert probe.required_total_bits == 45
assert probe.required_integer_bits == 29
assert probe.width_headroom_bits == -13
```

### Result Fields

| Field | Type | Description |
|-------|------|-------------|
| `proof_kind` | `str` | `signed_symmetric_fixed_point_width` for signed Q formats |
| `output_format` | `str` | Human-readable Q format, e.g. `Q16.16` |
| `conservative_safe_bound_code` | `int` | Largest signed or unsigned code representable without saturation |
| `max_abs_bound_code` | `int` | Largest conservative absolute output bound supplied to the proof |
| `min_headroom_code` | `int` | Remaining code headroom; negative means saturation is required |
| `required_total_bits` | `int` | Total width needed by the conservative bound, including sign when signed |
| `required_integer_bits` | `int` | Integer-side Q-format width needed after fractional bits are reserved |
| `width_headroom_bits` | `int` | `total_bits - required_total_bits` |
| `saturation_required` | `bool` | True when the conservative bound exceeds the target format |
| `static_overflow_proven_safe` | `bool` | True when no saturation is required by the static bound |

The `manifest()` method returns the same fields as plain JSON-compatible
values.  Benchmark evidence gates use those manifest fields to lock Python and
Rust Q16.16 proof parity.  `PrecisionEnvelopeReport` in the quantizer delegates
its proof fields to this API, so dense mixed-precision and block-floating
deployment manifests cannot drift from the standalone static-analysis proof.

### Safety Boundary

- Signed proofs use absolute magnitudes and reserve one sign bit.
- Unsigned proofs reject negative Q-code inputs.
- Empty bound vectors, invalid widths, and non-integer Q-code values are
  rejected before any manifest is produced.
- The proof is conservative by design: it does not infer safety from
  cancellation in the realised output value.

---

## 4. Checks for Formal Tools and Simulators

`generate_sva()` writes checks for a neuron from `compile_to_verilog()`: that the
update of each state fits the word, that the neuron can spike and can stay silent,
and that no state rests at its largest code.

```python
from pathlib import Path

from sc_neurocore.compiler.static_analysis import generate_sva

sva = generate_sva(
    state_vars=["v", "u"],
    data_width=16,
    fraction=8,
    module_name="sc_izh",
    input_bounds={"I_t": (-1000, 25600)},
)
Path("sc_izh_sva.sv").write_text(sva)
```

The bounds of an input are whole codes of the format: 25600 is 100 in Q8.8. They
become assumptions, so a proof says nothing about inputs outside them.

The [formal verification guide](formal_verification.md) lists every statement, runs
the file with SymbiYosys and reads a proof and a counterexample. Verilator reads the
same file. No commercial formal tool has been tried.

---

## Cross-References

- [Hardware Profiles Guide](hardware_profiles.md) — 65 platform profiles
- [Precision Modes Guide](precision_modes.md) — 11 Q-format modes
- [Co-Simulation Guide](cosimulation_guide.md) — Python↔Verilog verification
- [SoC Integration Guide](soc_integration_guide.md) — bus wrappers + drivers
- [Deployment Guide](deployment_guide.md) — constraints, TCL, bitstream
