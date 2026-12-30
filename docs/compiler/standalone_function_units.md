<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Standalone fixed-point function units -->

# Standalone fixed-point function units

Generate a single combinational function through the public compiler API:

```python
from pathlib import Path
from sc_neurocore.compiler import (
    emit_function_unit_verilog,
    function_unit_functions,
)

print(function_unit_functions("v2"))
source = emit_function_unit_verilog(
    "atan2", data_width=32, fraction=16, function_lowering="v2"
)
Path("function_unit.v").write_text(source, encoding="utf-8")
```

The module is named `function_unit`. It reuses the equation compiler's existing
function arithmetic and lookup tables. Its interface contains no neuron state,
integration step, clock or reset.

## Ports and fixed-point encoding

Every port is a signed `data_width`-bit word with `fraction` fractional bits.
An integer input code `n` represents `n / 2**fraction`; decode the result with
the same scale. Input codes span `-2**(data_width-1)` through
`2**(data_width-1)-1`.

| Port | Direction | Meaning |
| --- | --- | --- |
| `argument0` | input | First argument, or the sole argument of a unary function. |
| `argument1` | input | Independent second argument, present only for binary functions. |
| `result` | output | Encoded result using the selected lowering's rounding and saturation. |

For `atan2(y, x)`, `argument0` carries `y` and `argument1` carries `x`.
Binary arguments are separate ports; neither argument is tied to the other.
The returned source records the function, lowering, format and port contract
beside the module declaration.

The interface has zero cycles of sequential latency. Combinational propagation
delay, achievable clock frequency, area and power require synthesis or physical
measurements of the generated design.

## Function discovery and modes

`function_unit_functions("v2")` returns the sorted canonical functions supported
by the integer function-unit lowering. `function_unit_functions("lut-v1")`
returns the legacy table functions and the exact functions shared by both modes.
Use these returned inventories rather than assuming that a function exists in
both modes.

`emit_function_unit_verilog("expit", ...)` selects the canonical `sigmoid`
function. Discovery lists `sigmoid` once. Cube root uses the equation grammar's
power-one-third lowering. Random draws and inline arithmetic constructs such
as `rand`, `abs`, `clip` and `max` are not standalone catalogue entries and are
refused.

This API defaults to `function_lowering="v2"`. It does not change the legacy
default of the existing equation compiler. Specify `"lut-v1"` explicitly to
generate a legacy unit. Domain restrictions, table endpoints, range reduction,
rounding and saturation remain those of the selected equation-compiler
lowering; this wrapper introduces no new numerical approximation or accuracy
guarantee.

### Wide cube root, exponential, logarithm, activation and circular units

With `v2`, `cbrt`, `cos`, `cosh`, `exp`, `exprel`, `log`, `sigmoid`, `sin`, `sqrt` and `tanh`
support signed words from 33 through 64 bits with any fractional width below the word
size, and the 32-bit formats Q2.30 and Q1.31. The standalone API and equation compiler emit the same signed 128-bit programs. Each wide unit has
an absolute error bound of one output LSB over the full input word, including
after saturation. Other `v2` functions can refuse wider formats.

The exponential, logarithm and circular methods use Q56.72 internally. A rounded product splits each operand
at bit 36. The high product is integral in Q56.72 units. The two cross products
and the upper half of the low product contribute the remaining units.

- The cube root processes the exact radicand `abs(code) * 2**(2 * fraction)`
  in base-eight digits. Each digit appends one root bit by testing the
  difference between consecutive integer cubes. Two 64-bit limbs retain the
  exact remainder. The running root square fits in the signed 128-bit word.
  A final comparison with the cube at the half-code boundary rounds the
  magnitude to the nearest integer, then restores the input sign and clips
  to the signed output rails. The error over all encoded inputs is at most
  half an output LSB after clipping.
- The square root processes the exact radicand `code * 2**fraction`, which is
  below `2**126`, two bits at a time. The exact remainder decides the rounding:
  a remainder larger than the root lies above the square at the half-code
  boundary. The error is at most half an output LSB, no positive input leaves
  the word, and a negative input gives zero.
- Exponential reduction uses the nearest multiple of `ln(2)`. The reduced
  argument has magnitude below 0.35 after limiting the input to ±48. At
  most 70 times the half-unit quantisation error of `ln(2)` enters the
  reduced input. The derivative there is below 1.42. The degree-23 Taylor
  tail is below one internal unit, and the geometric sum of coefficient
  and product roundings is below two units. Together these contribute
  fewer than 64 internal units before exponent reconstruction. The
  largest reconstructed mantissa scale uses at least 512 internal units
  per output LSB. Final rounding adds at most half an output LSB.
- Hyperbolic cosine reduces the magnitude once to `abs(x) = k * ln(2) + r`.
  The degree-22 even and degree-23 odd Taylor terms share the rounded square
  of `r`. Their sum and difference evaluate `exp(r)` and `exp(-r)` within
  64 internal units each. A rounded right shift by `2 * k` aligns the negative
  exponential and adds at most half an internal unit. The mantissa sum thus
  contributes fewer than 129 internal units of error. Its output scale
  includes the factor of one half and uses at least 512 internal units per
  LSB before saturation. Final rounding adds at most half an output LSB.
  The input limit of 48 is already past the positive output rail in every
  supported format. [NIST DLMF §4.28.2](https://dlmf.nist.gov/4.28.E2).
- The relative exponential is `(exp(x) - 1) / x`, with the continuous
  value 1 at zero. On `|x| <= 0.5`, a degree-23 series evaluates this
  limit directly. The truncation tail is below one internal unit, and
  coefficient and product rounding contribute fewer than two.
  For `0.5 < x < 48`, subtracting the exactly scaled unit from the
  exponential mantissa leaves at least 0.278 in Q56.72. The mantissa
  error of fewer than 64 internal units is then amplified by at most
  the output rail divided by `0.278 * 2**72`, contributing under 0.451
  output LSB. At and above 48 the relative exponential exceeds the
  output rail in every supported format. For `x < -0.5`, the exponential
  is at most half the mantissa before scaling. Rounding that shift and
  dividing by `|x|` leave at most 65 internal error units. Limiting the
  exponential input to -48 changes the output by less than 0.0003 LSB.
  Final rounding adds at most half an output LSB in each interval.
- The natural logarithm returns the signed minimum for nonpositive codes.
  For a positive code, normalisation forms an exact binary mantissa in
  `[1/√2, √2]` and a signed exponent. With
  `r = (mantissa - 1) / (mantissa + 1)`, the logarithm of the mantissa is
  evaluated through degree 27 of the [odd logarithm series](https://dlmf.nist.gov/4.6.E4).
  The magnitude of `r` is below 0.172. The remainder of the series contributes
  fewer than 0.023 internal units, and rounding the ratio, its square, the
  coefficients and products contributes fewer than three. The exponent has
  magnitude at most 63, giving at most 31.5 internal units of error from
  quantising `ln(2)`. At up to 63 output fractional bits this accumulated
  error contributes less than 0.068 output LSB. Final rounding adds at most
  half an output LSB before clipping to either signed rail.
- Sigmoid uses the Q56.72 value `t = exp(-abs(x))` and divides either
  `t` or 1 by `1 + t` according to the sign. Hyperbolic tangent uses
  `t = exp(-2 * abs(x))` and restores the sign of `(1 - t) / (1 + t)`.
  The exponential reconstruction only shifts right, leaving fewer than
  65 internal units of error, including rounding the shift. Both ratios
  have derivative magnitude at most 2 with respect to `t`. Clipping the
  exponential argument at -48 contributes fewer than 0.027 output LSB.
  At 63 fractional bits there are 512 internal units per output LSB.
  The quotient retains its exact remainder when extracting more than 54
  fractional bits, so rounding adds at most half an output LSB in any format.
- Circular reduction forms the fractional turn with a split, format-dependent
  reciprocal of 2π. Reciprocal quantisation and the reduction shift
  contribute under two internal turn units. The nearest quadrant keeps
  the angle within ±π/4. The degree-21 sine and degree-22 cosine tails
  contribute less than one internal unit apiece. Conversion to radians,
  rounding the square and Horner evaluation bring the combined bound
  below 32 internal units. At up to 63 fractional bits, the internal error
  and final rounding sum to less than one output LSB.

Numeric contracts report a sampled maximum against a 96-digit decimal
reference alongside the arithmetic bound. The error is subtracted in
output code units before conversion for display.

## Accepted formats and refusals

Narrow units accept integer word widths from 2 through 32. The fractional width
must be a non-negative integer smaller than the word width, and the sum of the
two widths must not exceed 61, which leaves out Q2.30 and Q1.31. The wide `v2` units
for `cbrt`, `cos`, `cosh`, `exp`, `exprel`, `log`, `sigmoid`, `sin`, `sqrt` and `tanh` accept
these two formats, widths from 33 through 64 and any non-negative fractional width below
the word width. Boolean and floating-point geometry
values raise `TypeError`.

Unknown functions, unavailable legacy functions, unsupported formats and
unknown lowerings raise `ValueError`. A non-string function name or non-integer
geometry raises `TypeError`. Function names are admitted against the canonical
inventory before an expression is parsed.

## Simulate a generated unit

For the default Q8.8 sine unit, input code `256` represents one radian:

```verilog
module tb;
  reg signed [15:0] argument0;
  wire signed [15:0] result;
  function_unit dut(.argument0(argument0), .result(result));
  initial begin
    argument0 = 16'sd256;
    #1;
    $display("%0d", $signed(result));
    $finish;
  end
endmodule
```

Save `emit_function_unit_verilog("sin")` as `function_unit.v` and the testbench
as `tb.v`, then run an installed Icarus Verilog toolchain:

```bash
iverilog -g2012 -s tb -o sim function_unit.v tb.v
vvp sim
```

The repository's owning tests execute the emitted RTL for both lowerings over
Q8.8, Q4.12, Q16.16, Q9.9, Q8.24 and Q1.15. They compare actual simulator output
with the existing integer reference at signed endpoints, domain boundaries,
independent binary operands and seeded interior inputs. These differential
checks also exhaust every signed input combination for selected two-, three-
and four-bit words, including LUT indices wider than their argument ports.
They establish the tested numerical behaviour; they are not a formal proof
over every possible input word or a measurement on a physical device.

## Clocked circular CORDIC

Use `emit_cordic_verilog` to generate the serial `cordic_unit` for `sin`,
`cos`, `arctan` or `atan2`. It accepts the same signed word geometries. Only
`atan2` has a second input. The operands are `argument0 = y` and `argument1 = x`.

```python
from sc_neurocore.compiler import cordic_latency, emit_cordic_verilog, evaluate_cordic

source = emit_cordic_verilog("atan2", data_width=16, fraction=8)
latency = cordic_latency("atan2", data_width=16, fraction=8)
expected = evaluate_cordic("atan2", 256, argument1=256, data_width=16, fraction=8)
```

The unit accepts an input on a rising edge with `in_valid` and `in_ready`
asserted. `out_valid` first asserts after the number of additional rising edges
reported by `cordic_latency`. The unit holds `out_valid` and the result through
backpressure. A rising edge with `out_valid` and `out_ready` retires the result.
The next input can be accepted on the following edge. Active-high `rst` aborts
any pending transaction on a rising edge and clears the result. Both handshake
outputs are deasserted while `rst` is high.

The latency is independent of the input for each geometry and operation.
The general rotation schedule spends `data_width + 44` cycles on serial wide angle reduction, three
on phase conversion and the quadrant fold, `fraction + 11` on rotation and one
on result capture.

For signed Q8.8 sine and cosine, 40 edges process the last three magnitude
bits and 17 trailing zeros in two steps per bit. Two more edges fold the
phase, one rounds it and one selects the quadrant. Each of 19 rotations
stores the shifted coordinates on one edge and updates the accumulators
on the next. Result capture brings the total to 83 edges, as before.

Vectoring spends `fraction + 10` cycles on shared coordinate scaling,
`fraction + 11` on iteration and one on result capture. Exact axis results
follow the same schedule. The origin maps to zero and the negative horizontal
axis maps to positive pi, subject to half-up rounding and signed saturation.

`evaluate_cordic` gives the bit-true Python result. `emit_cordic_c` generates a
portable C11 evaluator that returns false for an invalid input code or null
result pointer. `emit_cordic_rust` emits a standard-library Rust evaluator that
returns `None` for an out-of-range code. The native evaluators implement the
numerical result in a single call. Their signatures include a second operand
for `atan2` only.

See [the fixed-point accuracy bound](../validation/cordic_accuracy.md) for
the constant enclosures, angle reduction and output rounding analysis.

### Choose a paired pipeline for a deadline

For a continuous burst of sine and cosine pairs, `max_first_ns` bounds
the first transfer and `max_burst_ns` bounds the final transfer. Both
start at acceptance of the first angle. The last transfer takes
`pair_transfer_cycles(profile) + downstream_cycles + pairs - 1` cycles
when the consumer stays ready. Stalls extend the elapsed time.

For example, suppose a deep implementation uses 3,700 logic cells and
runs at 80 MHz. With two downstream registers, three consecutive angles
take 64 cycles to deliver all three pairs. A budget of 800 ns admits this
route. A budget of 799 ns raises `ValueError` even though the first pair
arrives at 775 ns. Use measurements from your own routed design.

```python
from sc_neurocore.compiler.cordic_pair import PairRoute, select_pair_route

route = PairRoute("deep", 80_000_000, 3700)
selected = select_pair_route([route], pairs=3, downstream_cycles=2, max_burst_ns=800)
assert selected == route
```

### Q8.8 synthesis and timing

Yosys mapped the standalone tops with `synth_ice40 -device u -dsp`. The
clock estimates are from nextpnr on an iCE40 UP5K SG48 with unconstrained
pins and seed 1. The three routed units all missed the 100 MHz target.

| Operation | Implementation | LUT4 | Carry | Flip-flops | DSP | Result latency (edges) | Routed clock estimate (MHz) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sin | CORDIC | 911 | 334 | 258 | 0 | 83 | 42.62 |
| cos | CORDIC | 911 | 334 | 258 | 0 | 83 | 40.98 |
| arctan | CORDIC | 715 | 180 | 113 | 0 | 38 | 29.95 |
| atan2 | CORDIC | 806 | 214 | 117 | 0 | 38 | |
| sin | lut-v1 | 345 | 13 | 0 | 0 | 0 | |
| cos | lut-v1 | 353 | 13 | 0 | 0 | 0 | |
| sin | v2 | 2,016 | 404 | 0 | 18 | 0 | |
| cos | v2 | 2,016 | 404 | 0 | 18 | 0 | |
| arctan | v2 | 4,550 | 1,165 | 0 | 14 | 0 | |
| atan2 | v2 | 5,364 | 1,469 | 0 | 14 | 0 | |

The direct `atan2` top needs more I/O pins than the measured package
provides, so its row reports mapping only. The combinational rows report
mapped resources and have no clock. The `v2` angle cases require a longer
synthesis allowance than the default 240 seconds. The `lut-v1` API supports
sine and cosine among these four operations.

The inverse gain is a signed constant with the accumulator's width. This
avoids truncation of large coefficients in tools that limit unsized literals
to 32 bits. The shifters use only the bits needed to select a micro-rotation. For Q8.8,
the iteration index runs from 0 through 18, so the shifters need five bits
even though the shared counter also handles a longer range reduction.
Rotation mode combines phase rounding and sign correction in one addition.
For a negative phase with whole magnitude `m` and rounding bit `r`,
`~m + (1 - r)` gives `-(m + r)` at the accumulator width. The rounding
decision still uses the original sign so that half-way cases round upward.

The signed Q8.8 rotation output also combines sign correction and rounding.
Write the raw coordinate as `1024*q + r`, where `0 <= r < 1024`. The result
is `q + (r >= 512)` in the original quadrant and `~q + (r <= 512)` when
the quadrant requires negation. At a tie the latter expression yields
`-q`, so both cases round toward positive infinity. A single 12-bit
addition preserves the high bits of the original 22-bit computation.
The unit sign-extends the sum before the existing saturation check.

With continuous readiness, the clocked unit can accept a new request
once every result latency plus two edges. These estimates characterise
the emitted designs before board-level validation.

Replay the measurement on a POSIX host after installing the project, Yosys
and nextpnr.

```sh
python benchmarks/bench_cordic.py --timeout 1800 --output /tmp/cordic-q8-8.json
```

The reference run is recorded in `benchmarks/results/bench_cordic_q8_8.json`.
Pass `--artifacts` with a new directory to retain the raw tool output.

#### What limits the clock?

The 100 MHz target allows 10 ns per cycle. In six of nine default routes,
the logic alone exceeded that budget. In the other three, routing added
15.2 to 16.4 ns to the critical path. The table
shows the median clock across seeds 1, 2 and 3 with Yosys 0.70+post
(`0c11ea098`) and nextpnr-ice40 0.6-3build5. Each column uses the same
mapped design for each operation. The two optional switches were tested
separately.

| Operation | Packed logic cells | Default (MHz) | `--opt-timing` (MHz) | `--router router2` (MHz) |
| --- | ---: | ---: | ---: | ---: |
| sin | 1,022 | 42.62 | 40.04 | 42.37 |
| cos | 1,022 | 42.00 | 39.03 | 40.98 |
| arctan | 745 | 30.07 | 27.86 | 27.99 |

All three configurations kept the same packed cell counts and latencies.
The estimates assume unconstrained pins. With continuous readiness,
sine and cosine accept one request every 85 edges. At the median default
clock estimates this gives about 501,000 and 494,000 requests per second,
respectively. Before combining output sign correction and rounding, the
same schedule used 1,057 packed cells and reached about 456,000 and
458,000 requests per second under the same conditions.

Five of the six default sine and cosine paths end at the residual angle
register `z`. The remaining cosine path ends at the result register.
The three arctangent paths still end at cells named for `shift_x` or
`shift_y`. Neither optional switch improves the median clock for any
of the three units.

To reproduce a route, enter the `cordic-sin`, `cordic-cos` or
`cordic-arctan` directory saved by `--artifacts`. Repeat with each seed
and optional switch. Use a distinct report name for each run.

```sh
nextpnr-ice40 --up5k --package sg48 --pcf-allow-unconstrained \
  --seed 1 --freq 100 --timing-allow-fail --json mapped.json \
  --report default-1.json
```

Read the final clock estimate from `fmax` and the packed cell count from
`utilization.ICESTORM_LC.used`. In `critical_paths`, select the path whose
source and destination are both the rising edge of the design clock.
Sum the delays of its `routing` entries and subtract that sum from the
total path delay to recover the logic time. The timing flag allows the
tool to write a report even when the clock constraint fails.
