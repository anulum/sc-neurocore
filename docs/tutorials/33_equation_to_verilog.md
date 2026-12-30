<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Equation-to-Verilog compiler tutorial -->

# Tutorial 33: Equation-to-Verilog Compiler

SC-NeuroCore lowers validated `EquationNeuron` models to fixed-point Verilog.
The registered emitter owns state and clocking. The folded emitter exposes
state and selected parameters on ports so one processing element can be
time-multiplexed across a population.

The examples build on one another; run them in order. They write their files into
the current folder.

## 1. Compile a registered neuron

```python
from sc_neurocore.compiler.equation_compiler import equation_to_fpga

neuron, verilog = equation_to_fpga(
    "dv/dt = (-v + R * I) / tau",
    threshold="v > 1.0",
    reset="v = 0.0",
    params={"R": 1.0, "tau": 20.0},
    init={"v": 0.0},
    dt=0.1,
    module_name="custom_lif",
)

print("spikes at steps", [step for step in range(200) if neuron.step(I=2.0)])

with open("custom_lif.v", "w", encoding="utf-8") as stream:
    stream.write(verilog)
print([line.strip() for line in verilog.splitlines() if "output" in line])
```

```text
spikes at steps [138]
['output reg spike_out,', 'output reg signed [15:0] v_out']
```

The generated module has `clk`, active-low `rst_n`, fixed-point `I_t`,
`spike_out`, and one `<state>_out` port per state variable. Every emitted
registered and folded module starts with the repository's seven-line licence
header.

### Choose the function arithmetic

The helper and the CLI default to `lut-v1`. Pass `v2` to use structured
function units or to compile a function such as `softplus` that requires them.
The choice affects the generated hardware. The returned Python model still
evaluates the original equation.

If Studio's ODE editor reports `Function 'softplus' needs function_lowering='v2'.`,
choose the Equation IR profile with `function_lowering` set to `v2` or pass
`--function-lowering v2` on the command line. This choice applies to every
function in the model, including functions supported in both modes.

```python
trial, trial_verilog = equation_to_fpga(
    "dv/dt = exp(I) - v", dt=1.0, module_name="trial", function_lowering="v2"
)
```

The equivalent CLI command writes `build/trial.v`.

```bash
sc-neurocore compile "dv/dt = exp(I) - v" --module-name trial --function-lowering v2 -o build
```

The command says how far each function of the circuit is from the exact one, in units
of the model and in steps (LSB) of the chosen format. It tries every value that the
argument can take, or says how many of them it tried:

```text
  equation v: exp(I): largest error 13.1 (3.36e+03 LSB) at 4.74609
  Fixed tables (lut-v1). --function-lowering v2 computes these functions
  more closely; compare the spikes of both circuits with your model.
```

An error of this size can change when a model fires. The
[co-simulation guide](../guides/cosimulation_guide.md) has a measured case: in 200
steps at a drive of 20, `resonate_fire` fires 64 times in Python and with `v2` in
Q16.16, and once with the tables.

To see the difference, drive `I_t` with signed code −3 (−3/256 in Q8.8)
after reset. At the first active clock edge, `v_out` takes code 253 with
`v2` and 226 with `lut-v1`. Use the same mode when generating a reference
kernel or compiling the model to native IR.

## 2. Choose an integration method

`equation_to_fpga()` builds the default simultaneous Euler model. Construct an
`EquationNeuron` directly when another maintained recurrence is required.

A condition counts as a spike on every step on which it holds. A model without
a reset, such as FitzHugh-Nagumo, stays above its threshold for many steps in
one spike. Pass `detection="crossing"` to `equation_to_fpga()` to count only
the step on which the condition begins to hold; the neuron and the module
follow the same rule.

| `method` | Emitted recurrence | Constraint |
| --- | --- | --- |
| `euler` | Simultaneous forward Euler | Every derivative reads the committed pre-step state. |
| `gauss_seidel` | Sequential Euler | Later equations read already-updated earlier variables in declaration order. |
| `rk4` | Classical four-stage RK4 | All stages use the same fixed-point expression emitter. |
| `exp_euler` | Diagonal exponential Euler | Uses the symbolic diagonal Jacobian and the shared `exprel` LUT. |
| `map` | Direct discrete recurrence | Assigns `state[n+1] = f(state[n])` without a `dt` multiply. |

```python
from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron

fhn = EquationNeuron(
    equations={
        "v": "v - v * v * v / 3.0 - w + I",
        "w": "epsilon * (v + a - b * w)",
    },
    parameters={"a": 0.7, "b": 0.8, "epsilon": 0.08},
    state={"v": -1.0, "w": -0.5},
    threshold="v >= 1.0",
    detection="crossing",
    dt=0.1,
    method="rk4",
)

fhn_verilog = compile_to_verilog(fhn, module_name="sc_fhn_rk4")
print("spikes at steps", [step for step in range(1000) if fhn.step(I=0.8)])
fhn.reset()
```

```text
spikes at steps [18, 403, 769]
```

Unsupported integration methods are rejected by `EquationNeuron` before
compilation.

`exp_euler` differentiates each right-hand side symbolically. Every smooth
function of the vocabulary has its derivative in the same grammar (`tan`,
`arctan`, `arcsin`, `arccos`, `exp2`, `log2`, `log10`, `expm1`, `log1p` and
`erf` included, with their constant factors written as numbers). A dependence on
`abs`, `clip`, `min`, `max`, `floor`, `ceil`, `trunc`, `sign`, `round` or `heaviside` is refused;
random draws do not depend on the state and stay as coefficients.

## 3. Candidate, previous-state, and event semantics

Dynamics read the committed state at the beginning of an integration step.
Threshold and reset expressions read the integrated candidate. The reserved
`<state>_prev` alias reads the committed macro-boundary value.

This distinction supports wrapped maps and edge detection without conflating a
backward wrap with an upward threshold crossing:

```python
from sc_neurocore.neurons.equation_builder import EquationNeuron

candidate = (
    "theta_prev + dt * ((1.0 - cos(theta_prev)) + "
    "(1.0 + cos(theta_prev)) * gain * I)"
)
theta = EquationNeuron(
    equations={
        "theta": (
            "(theta + dt * ((1.0 - cos(theta)) + "
            "(1.0 + cos(theta)) * gain * I)) % 6.283185307179586"
        )
    },
    parameters={"dt": 0.1, "gain": 1.0, "threshold": 3.141592653589793},
    state={"theta": 0.0},
    threshold=f"theta_prev < threshold <= ({candidate})",
    detection="crossing",
    dt=1.0,
    method="map",
)
print("spikes at steps", [step for step in range(200) if theta.step(I=0.5)])
```

```text
spikes at steps [22, 66, 111, 155]
```

A resetting model uses level-style commit logic even if its detection marker is
`crossing`. A non-resetting crossing model stores one threshold-history bit
and fires only on the inactive-to-active transition.

## 4. Fixed-point configuration

The default is signed Q8.8: 16 total bits, 8 fractional bits, range
`[-128, 127.99609375]`, and resolution `1/256`.

```python
for data_width, fraction in ((16, 8), (16, 12), (32, 16)):
    source = compile_to_verilog(fhn, data_width=data_width, fraction=fraction)
    print(next(line for line in source.splitlines() if "Fixed-point" in line))
```

```text
// Fixed-point: Q8.8 (16-bit signed), function_lowering=lut-v1
// Fixed-point: Q4.12 (16-bit signed), function_lowering=lut-v1
// Fixed-point: Q16.16 (32-bit signed), function_lowering=lut-v1
```

A non-zero `dt` that quantises to zero is rejected. Increase the fractional
width or choose a representable timestep. `dt=0.0` is a legal frozen-state
recurrence. A `dt` outside the format is rejected by every emitter wherever the
step multiplies by it (every method but `map`): the word would hold it wrapped,
and `dt=1.0` at Q1.15 would integrate with -1.0.

A comparison is a truth value; used as a number — in arithmetic or as an
operand of another comparison, as in `(v > 0.25) > 0.5` — it is 1.0 or 0.0 in
the Q-format, as in the Python model, on RTL, C and Rust alike.

Both Verilog emitters currently require `signed=True`. Earlier unsigned output
mixed signed ports and expression arithmetic with unsigned next-state clamps;
that mode now fails closed instead of emitting an invalid UQ contract.

Overflow modes are explicit:

| Mode | Generated behaviour |
| --- | --- |
| `saturate` | Clamp candidate state to the selected word range. |
| `wrap` | Keep the low `data_width` bits. |
| `trap` | Keep the low bits and emit a simulation-only `$fatal` overflow check. |

Product rounding is explicit and signed:

| Mode | Generated integer behaviour |
| --- | --- |
| `truncate` | Arithmetic right shift; negative non-integral products round towards negative infinity. |
| `nearest` | Nearest code with exact half-way cases away from zero. |
| `bankers` | Nearest code with exact half-way cases to even. |
| `stochastic` | Rejected because neither public emitter owns a product-rounding LFSR. |

With `fraction=0`, multiplication results narrow directly without a rounding
bias. Stochastic model thresholds use their own explicit RNG contract; they do
not enable stochastic product rounding.

## 5. Expression lowering

| Equation form | Verilog role |
| --- | --- |
| `v + I` | State-register addition with `I_t`. |
| `v * 0.04` | Widened fixed-point multiply followed by the configured truncation. |
| `v ** 2` through `v ** 8` | Bounded integer-power multiply chain. |
| `v > 1.0` | Candidate-state comparison in threshold/reset context. |
| `a < b <= c` | Ordered conjunction retaining Python comparison order. |
| `x % 6.283185307179586` | Floored remainder for a finite positive literal divisor. |
| `max(a, b, c)`, `min(a, b, c)` | Select chain over every argument (at least two), folded left. |
| `clip(x, lo, hi)` | Two selects; exactly three arguments. |
| `2 * pi * v` | `pi` is encoded as a literal unless a state variable or parameter is named `pi`. |

Use ordered comparisons to describe intervals. For example, the RTL
compiler accepts `0 < v < 1 or (v >= 2 and v <= 3)`. A numeric operand
such as `v` in `v or 1` can propagate a non-Boolean value in Python.
Studio rejects that expression, `==`, `!=`, `not`, lists, tuples and
non-real scalar literals before creating an RTL job.

Dynamic, non-finite, zero, negative, underflowed, or out-of-range modulo
divisors fail compilation. For floor division, use a representable integer
power of two such as `v // 4`. Studio rejects `v % v`, `v // 3` and
`v / 1e-320` before queuing a job. The last expression overflows when the
compiler computes the reciprocal.

Unsupported AST nodes and function calls also fail
closed, and so does a call whose arguments the Python model would not evaluate
as written: keyword arguments, `max`/`min` with one argument, `clip` without
both bounds, or a second argument to a one-argument function. The Verilog, C++
(HLS) and bit-true C/Rust lowerers share these rules
(`expr_lut_tables.FUNCTION_ARITY`, `check_call_arguments`, `NAMED_CONSTANTS`).
Before 2026-10-18 these calls were lowered silently: `max`/`min` used only
their first two arguments, and `clip(x)`/`max(x)` returned `x`.

### Choosing a format for a quotient

The default Alpha-Synapse model divides by the squared difference
`(1 / tau_v - 1 / tau_inh) * (1 / tau_v - 1 / tau_inh)`. With truncation
in Q8.8, the reciprocal codes are 12 and 25. Their difference squared is
169, which shifts right by eight bits to zero. The compiler rejects that
format. Q16.16 retains a nonzero divisor.

```python
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

alpha = UniversalNeuron.from_schema("alpha")
alpha_verilog = alpha.to_verilog(
    "alpha_filter", data_width=32, fraction=16, function_lowering="v2"
)
try:
    alpha.to_verilog("alpha_filter")
except ValueError as reason:
    print(reason)
```

```text
equation v: divisor '(1.0 / tau_v - 1.0 / tau_inh) * (1.0 / tau_v - 1.0 / tau_inh)' encodes zero in Q8.8; use a nonzero divisor or a format that preserves it
```

Check the [equation compiler contract](../api/compiler.md#41-equation-compiler)
when a divisor depends on a live input or a streamed parameter.

### Transcendental tables

The table geometry is explicit and shared with the integer C/Rust expression
lowerer:

| Family | Entries | Domain | Step |
| --- | ---: | --- | ---: |
| `exp`, `tanh`, `cosh`, `exprel`, `sigmoid`/`expit`, `sin`, `cos`, cube root | 256 | `[-16, 16)` | `1/8` |
| `log` | 256 | `[1/256, 8 + 1/256)` | `1/32` |
| `sqrt` | 16 | `[0, 7.5]` | `1/2` |

Each table returns the function's value at the sample point at or below the argument; there is no interpolation, and
an argument outside the domain reads the nearest endpoint. The approximation error therefore depends on the argument
range a model reaches. The bit-true co-simulation does not measure it, because the C/Rust kernel reads the same
tables; `sc_neurocore.compiler.lut_accuracy` measures it against the Python model per function and format, the
hardware numeric contract reports it for every table a neuron uses, and [the lut-v1 accuracy
report](../validation/lut_accuracy_v1.md) lists it. Model-level co-simulation against the Python model defines the
accepted state and event envelope.

The index is `(x - lo) >> shift`, computed in a signed width that holds every
argument plus the table offset (`expr_lut_tables.lut_offset_width`): `data_width +
1` bits where that suffices, wider at formats whose integer range is narrower
than 16 (Q4.12, Q1.15, Q4.4, Q1.7). Before 2026-10-18 those formats wrapped the
offset, and both the RTL and the C kernel read wrong entries (for example
`exp(0) = 0` at Q4.12).

### Function lowering v2

`compile_to_verilog(..., function_lowering="v2")` (also `equation_to_fpga`, `compile_to_datapath`,
`generate_bittrue_kernel_from_neuron` and `hardware_numeric_contract`) replaces
the tables with function units that reduce the argument and interpolate:

| Unit | Reduction and table |
| --- | --- |
| `exp` | `x·log2(e) = k + f`; `2^f` from a quadratic table on `[0, 1)`; shift by `k` |
| `log` | leading one of the input; `log2` of the mantissa on `[1, 2)`; times `ln 2` |
| `sqrt`, `x ** 0.5` | exact integer square root, rounded to nearest |
| `sin`, `cos` | argument in turns, reduced modulo one turn; quarter-wave table and quadrant symmetry |
| `sigmoid`/`expit`, `tanh` | table on `[0, 32)`, `σ(-x) = 1 - σ(x)`, `tanh x = 2σ(2x) - 1` |
| `cosh`, `sinh` | two exponentials, summed before one rounding |
| `exprel` | quartic series for `|x| < 1/8`, otherwise `(e^x - 1)/x` |
| `x ** (1/3)` | `2^(log2|x|/3)` with the sign of `x` |
| `exp2`, `log2`, `log10` | the `exp` and `log` reductions without the `log2(e)` and `ln 2` factors (`log10 = log2 · log10 2`) |
| `expm1`, `log1p` | the exponential minus an exact one; the logarithm of the exact integer `1 + x` |
| `softplus` | stable `max(x, 0) + log1p(exp(-abs(x)))`, retaining 30-bit intermediate precision |
| `atan2(y, x)` | quadrant-aware angle, reduced to the arctangent table; the origin returns zero |
| `tan` | sine and cosine of the reduced turn, divided and rounded once; saturated at the poles |
| `arctan` | quadratic table on `[0, 1]`, `arctan x = π/2 - arctan(1/x)` above 1 |
| `arcsin`, `arccos` | `arctan(x / sqrt(1 - x²))` with an exact square root; `arccos = π/2 - arcsin` |
| `erf` | table on `[0, 4)`, odd symmetry, 1 beyond |
| `round`, `heaviside(x, at_zero)` | exact ties-to-even rounding or sign selection with a dynamic zero value (v2 only) |
| `floor`, `ceil`, `trunc`, `sign` | exact integer arithmetic, no table (also used by `lut-v1`) |

Each unit is written once as a 64-bit integer program (`sc_neurocore.compiler.function_unit_programs`) and emitted
as Verilog wires and as C or Rust statements, so the RTL and the bit-true kernel are identical; both equal the
separately written integer reference `sc_neurocore.compiler.function_units` (checked by Icarus, gcc with
undefined-behaviour checks, and rustc with overflow checks). The units accept words of at most 32 bits with
`data_width + fraction <= 61`. Ten functions also run at Q2.30, Q1.31 and in words of 33 to 64 bits
([list](../compiler/standalone_function_units.md#accepted-formats-and-refusals)); other formats are refused. `sinh`, `tan`, `arctan`, `arcsin`, `arccos`, `exp2`,
`log2`, `log10`, `expm1`, `log1p`, `softplus`, `atan2`, `erf`, `round` and `heaviside` exist only in `v2`; the exact
`floor`, `ceil`, `trunc` and `sign` work in both lowerings. Most names are bound in the Python model to the NumPy
functions of the same name (`erf` to `scipy.special.erf`). `softplus` uses `numpy.logaddexp(0, x)` for finite real
inputs, and `atan2` canonicalises signed zeros. `log` of a non-positive input is the most negative code, `sqrt` of a
negative input is 0, and `x ** (1/3)` of a negative input is `-(|x| ** (1/3))`; `log2`, `log10` and `log1p` follow
`log`, and `arcsin`/`arccos` of `|x| > 1` take their values at `±1`. The Python model raises or returns NaN for
these inputs.

At every code of the 16-bit formats every unit is correctly rounded (0.5 LSB),
except `cosh` and `sinh` (0.63 LSB) and `tan` (0.52 LSB). Near a pole of `tan` the
error follows the function's conditioning, about `(1 + tan² x)·2π·2^-30`: 2.4 LSB
at Q16.16 where `|tan x| <= 100`. At 32-bit formats the exponential family is
limited by the 30-bit internal fraction, a few LSB at the top of the range.
[The v2 accuracy report](../validation/function_units_v2_accuracy.md) lists every
unit and format. `lut-v1` remains the default. The `v2` units use 64-bit
intermediates and coefficient tables, and 128-bit ones in the wide formats.

To confirm the selected mode after compilation, look for the fixed-point
header before the module declaration. With `--data-width 32 --fraction 12`
and `--function-lowering v2`, the compiler writes the following line.

```verilog
// Fixed-point: Q20.12 (32-bit signed), function_lowering=v2
```

`softplus(x)` has no beta or threshold arguments. Its derivative is the stable
`sigmoid(x)`, including in exponential Euler. The integer error bound is
`0.5 * 2**-fraction + 16 * 2**-30` against the clipped real function. The
accuracy report derives that bound independently of its measured maxima.
Calls require one positional argument; derivative construction refuses extra
arguments instead of silently ignoring them. Portable C++ uses the stable
identity above, with its target math library rather than the integer tables.

### Random draws

`rand()` (uniform on `[0, 1)`), `randn()` (standard normal) and `poisson(lam)`
(a Poisson count) may appear in equations, thresholds, reset rules and rate
expressions:

```python
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron

noisy = EquationNeuron(
    equations={"v": "-v + I + 0.5*randn()"},
    state={"v": 0.0},
    dt=0.1,
    threshold="v > 1.0",
    reset={"v": "rand() - 0.5"},
    rng_seed=2026,
    random_stream=3,
)
print(noisy.equations)
noisy_verilog = compile_to_verilog(noisy, "noisy_lif", 16, 8)
```

```text
{'v': '-v + I + 0.5*randn(0)'}
```

Every call draws one Philox4x32-10 block at counter `(site, step, stream)` with
the 64-bit `rng_seed` as key. The neuron numbers each bare call when it is
built (`rand()` becomes `rand(<site>)`, `poisson(lam)` becomes
`poisson(lam, <site>)`), so the Python model and the compiler read the same
site; a literal written by hand is kept and may not repeat.
`step` advances once per `EquationNeuron.step` and returns to 0 on `reset()`;
`random_stream` separates instances that share a seed. A draw is a function of
its counter only, so a site evaluated twice in one step returns the same number.

In RTL the module gains parameters `P_RNG_SEED` and `P_RNG_STREAM` (defaults from the neuron) and a 64-bit
`rng_step` register, cleared by reset and advanced on every step. The bit-true C and Rust kernels carry `rng_step`
in their state and the constants `SC_RNG_SEED` and `SC_RNG_STREAM`. `rand()` is `floor(rand·2^fraction)` of the
model's value exactly; `randn()` is an integer Box–Muller (`sqrt(-2 ln u1)·cos(2π u2)` with the v2 logarithm, square
root and quarter-wave cosine; near `u1 = 1`, where the radius is steep, `-ln u1` is summed as a series), saturated
to the word. Its code is within half an LSB plus the transform's own error, `NORMAL_TRANSFORM_ERROR = 2^-24`
(measured, largest seen 3.1·10^-8), of the model's value clipped to the word, so at most `0.5 + 2^(fraction-24)`
LSB: about 0.504 LSB at a 16-bit fraction, but up to 32.5 LSB at Q3.29; a high fraction gains resolution, not
accuracy. Where the full fraction matters, `random_precision="exact"` (on `compile_to_verilog`,
`compile_to_datapath`, the bit-true kernels, `hardware_numeric_contract` and the CLI flag `--random-precision
exact`) lowers `randn()` with 60-bit internals (`sc_neurocore.compiler.exact_normal`: 31-bit-limb products, a
table-and-series logarithm, Newton inverse square root, a 32-bit-turn cosine) and rounds once, so every code is
within `0.5 + 2^(fraction-45)` LSB of the exact transform (measured transform error 1.4·10^-14): 0.50002 LSB at
Q3.29. It is an option, not the default — the unit is larger — and the standard RTL is unchanged. RTL, C and Rust
equal the integer reference (`tests/test_exact_randn.py`). `poisson(lam)` inverts the distribution on word 0: the
count is the number of thresholds `ceil(2^32·CDF(k))` at or below the word, so the model, the RTL and the kernel
return the same count, the exact inversion of a 32-bit uniform. Its mean must be a constant in `[0, 100]` in
compiled expressions (the thresholds, at most 168, are built with the unit); the Python model also accepts a
variable mean for `poisson()`. A variable mean compiles as `poisson_grid(lam)`: the mean (any expression, evaluated
as a word) is floored to a multiple of 1/16 and clamped to `[0, 16]`, and word 0 is compared with the exact
thresholds of that grid mean, held in tables of 257 rows (47 thresholds, packed three to a row); the model applies
the same grid, so the count is the exact inversion for the grid mean in the model, the RTL and both kernels. All of
them are built from the same integer programs in either function lowering, and the RTL equals the kernel bit for
bit.

A folded processing element (`compile_to_datapath`) takes the step counter and
stream on the inputs `rng_step` and `P_RNG_STREAM` (with the parameter
`P_RNG_SEED`), so the sequencer that streams a neuron's state also supplies
its counter; given the same values it draws exactly what the per-instance
module draws. In a pipelined module `rng_step` advances on the valid cycle, so
the draws stay fixed while the multiply stages fill and each logical step
draws what the unpipelined module draws; in a multi-substep module it advances
on the macro boundary, so every sub-step of a macro step draws the same
numbers, as the Python model does. The HLS C++ lowering refuses draws.

### Graded spikes

`spike_value` makes a spike carry a value, as the graded spikes of Loihi 2 and
the `graded` processes of Lava do:

```python
from sc_neurocore.neurons.equation_builder import EquationNeuron

graded = EquationNeuron(
    equations={"v": "v + I"},
    state={"v": 0.0},
    dt=1.0,
    method="map",
    threshold="abs(v) > 0.5",
    reset={"v": "0.0"},
    spike_value="v",
)
for current in (0.25, 0.5, 0.125):
    print(graded.step(I=current), graded.last_spike_value)
```

```text
0 0.0
1 0.75
0 0.0
```

On a spike the expression is evaluated where the reset rules are (the
integrated state before reset, with `<var>_prev` for the previous state) and
kept as `neuron.last_spike_value`; on other steps that value is 0. The
registered RTL adds the output `spike_value_out` (a word of the data format,
committed under the overflow policy like a reset value and registered with
`spike_out`), the folded processing element drives it combinationally, and the
bit-true C and Rust kernels keep it in `spike_value_out` of their state. A
graded spike needs a threshold or a stochastic spike mechanism, and a state
named `spike_value` is refused with it (its output would be `spike_value_out`).
In the multi-substep datapath the value is set on the macro boundary from the
state after the last sub-step. The C and Rust kernels evaluate the value and the
reset rules only on a spike, as the model does, so an expression undefined off
the spike (a reciprocal of a zero state) does not trap them.

In a network compiled by `compile_network_to_fpga()`, a population whose
template has `spike_value` passes the value on: its connections add
`(value · weight) >>> fraction` in both the direct and the folded interconnect
(see `docs/api/nir_bridge.md`).

## 6. Folded combinational datapaths

`compile_to_datapath()` emits the same arithmetic core without state
registers. State arrives on `<state>_reg` ports and leaves on
`<state>_next_out` ports.

```python
from sc_neurocore.compiler.equation_compiler import compile_to_datapath

pe = compile_to_datapath(
    fhn,
    module_name="sc_fhn_pe",
    param_ports=("a", "b", "epsilon"),
)
print("clocked:", "posedge" in fhn_verilog, "posedge" in pe)
```

```text
clocked: True False
```

Named `param_ports` must exist in the model. Unlisted parameters remain module
parameters. A folded stochastic model receives an already-advanced
`rng_sample` port because the population scheduler owns one RNG state per
neuron. A crossing-detection model without reset (rising-edge spikes) needs
the condition of the previous step: the PE takes it on `thr_prev_in` and
returns the new one on `thr_cond_out`, which the caller stores per neuron and
resets to `neuron.initial_threshold_active()`, as the module's `_thr_prev`
register does.

Folded datapaths are combinational and do not accept multiplier pipeline
stages.

## 7. Registered pipelines and macro substeps

`pipeline_stages > 0` registers expression-multiply outputs. The registered
module exposes a constant `latency` port and holds recurrent state until the
pipeline has drained.

A model with `substeps > 1` advances state on each inner clock and evaluates a
single crossing at the macro boundary. This mode is restricted to non-resetting
crossing models without multiplier pipelining. Unsupported combinations raise
instead of emitting a recurrence that differs from the Python model.

Poisson and escape-rate trials use a signed datapath. Registered RTL requires
zero pipeline stages and owns a seeded 16-bit LFSR. The folded form receives
its sample from the scheduler. Generated C and Rust own the same stream in
`threshold_lfsr`. Call the generated reset routine before the first step and
again to replay a run. Each step advances the stream even when the encoded
probability is zero or one.

`EquationNeuron(..., threshold_rng="philox")` replaces the LFSR by the counter-based draws: a step fires when
`rand()` of the reserved call site `STOCHASTIC_SITE = 2**31` is below the probability (`p`, or `1 - exp(-rate·dt)`
for an escape rate), keyed by `rng_seed` and `random_stream`, so every neuron has its own stream and the trial
resolves `p` to `2**-32`. The compiler (`compiler.philox_threshold`) lowers it as the level threshold `rand(S) < p`:
the registered and folded RTL, the C kernel and the Rust kernel all compile it. In a format with `f` fraction bits
the comparison is `floor(word0 / 2**(32 - f)) < P`, the model's decision whenever `p` is the code `P / 2**f` exactly
(`tests/test_philox_threshold.py`). The LFSR stays the default.

## 8. Generate and compile a testbench

```python
from sc_neurocore.compiler.equation_compiler import generate_testbench

testbench = generate_testbench(
    fhn,
    module_name="sc_fhn_rk4",
    n_steps=200,
    input_current=0.8,
)
for name, source in (("sc_fhn_rk4.v", fhn_verilog), ("tb_sc_fhn_rk4.v", testbench)):
    with open(name, "w", encoding="utf-8") as stream:
        stream.write(source)
```

The first rising edge after reset starts step one. For pipelined RTL pass
`cycles_per_step=latency + 1` using the module’s latency output. For an
adaptive wrapper pass `adaptive=True` and set `data_width` and `fraction` to
the HP port format. The extra clock for its output register precedes the
measurement window. The CLI handles these choices automatically.

Compile the real emitted files with Icarus Verilog:

```bash
iverilog -g2012 -o tb_sc_fhn sc_fhn_rk4.v tb_sc_fhn_rk4.v
vvp tb_sc_fhn
```

The bit-true test runners check that the simulator and generated C and Rust
programs exit successfully. Each step must produce a spike word and one
signed decimal word per state. An unknown value such as `X` or `Z`, a missing
sample or an extra column invalidates the trace. Icarus and Verilator may print a final
`$finish` notice after the last sample.

Repository co-simulation tests compare Python state/event sequences with
registered and folded RTL, including pipelines, macro substeps, stochastic
full-period streams, map semantics, and candidate-based resets:

```bash
python -m pytest \
  tests/test_bit_true_cosim_bit_true_cosim.py \
  tests/test_bit_true_cosim_rust_matches_c.py \
  tests/test_bit_true_cosim_trace.py \
  tests/test_cosim_emitters_co_simulation.py \
  tests/test_cosim_emitters_exp_euler_emitter.py \
  tests/test_cosim_emitters_macro_step_substep_emitter.py \
  tests/test_cosim_emitters_multi_precision.py \
  tests/test_cosim_emitters_rk4_emitter.py \
  tests/test_cosim_poisson.py \
  tests/test_folded_datapath.py \
  tests/test_pipeline_cosim.py \
  tests/test_lut_index_offset_width.py \
  tests/test_verilog_expr_emitter_calls.py \
  tests/test_function_lowering_v2_cosim.py
```

## 9. Compiler architecture

```text
verilog_compiler.py                 stable two-function facade
├── _verilog_registered_module.py  clocked state-owning module emission
└── _verilog_folded_datapath.py    combinational folded-PE emission
    both -> _verilog_neuron_core.py
            ├── _verilog_integrators.py -> verilog_expr_emitter.py
            └── verilog_expr_emitter.py
```

The dependency graph is acyclic. Architecture tests pin the two public
signatures, historical module identity, definition ownership, dependency
direction, and responsibility-specific size ceilings.

## 10. Measured local compiler timings

The committed `benchmarks/results/bench_verilog_compiler.json` artefact contains
25 rotating samples per workload, source hashes, output hashes, CPU affinity,
governor, and host load.

| Workload | Median compile time |
| --- | ---: |
| Euler registered | 0.836436 ms |
| Euler folded with parameter port | 0.874971 ms |
| RK4 registered | 1.958950 ms |
| Four-substep RK4 registered | 3.577361 ms |
| Escape-rate registered | 5.923318 ms |
| Square-root map registered | 0.634265 ms |
| Negative half-LSB nearest map registered | 0.536245 ms |
| Quadrant-aware angle map registered | 5.209811 ms |
| Softplus exponential Euler registered | 24.917728 ms |
| DPI Neuron Q32.32, Verilog | 14.325104 ms |
| Medvedev Map Q32.32, Verilog | 10.317484 ms |
| Morris–Lecar Q32.32, Verilog | 30.403246 ms |
| Escape Rate Q32.32, Verilog | 10.792632 ms |
| Escape Rate Q32.32, C | 13.813693 ms |
| Escape Rate Q32.32, Rust | 12.690498 ms |
| Poisson Q32.32, Verilog | 3.571073 ms |
| Poisson Q32.32, C | 4.300368 ms |
| Poisson Q32.32, Rust | 3.962132 ms |

The run used an Intel Xeon E5-2640 server with 24 logical CPUs, 251.85 GiB of RAM
and Python 3.14.10. The compiler ran on one logical CPU of the shared host.
The record holds the hardware, the governor, the
frequency and the load of the host before and after the run.
These measurements serve as local regression evidence.

## 11. CLI and hardware profiles

The compiler CLI writes RTL and can invoke synthesis tools when installed:

```bash
sc-neurocore compile "dv/dt = -(v - E_L)/tau_m + I/C" \
  --threshold "v > -50" \
  --reset "v = -65" \
  --params "E_L=-65,tau_m=10,C=1" \
  --init "v=-65" \
  --target ice40 \
  --testbench \
  -o build/my_lif
```

If the CLI reports `Q8.8: literal equation v=140.0 becomes -116.0`,
increase the integer range before generating hardware. Try
`--data-width 32 --fraction 16` and check the simulated trajectory.
For the Izhikevich equation the constant 140 alone rules out Q8.8.
In Python use `compile_to_verilog(izh, data_width=32, fraction=16)`.
Check spike times as well as counts. Try Q9.7 to see why the constant
check alone is insufficient. The compiler warns that the voltage square
at reset changes from 4225 to 129. To check other states, pass
`--arithmetic-range v=-65:-50` and set the ranges of the other live
inputs. Add `--require-arithmetic-fit` to stop before writing any files
when the [proof](../api/compiler.md#check-intermediate-arithmetic) fails.

To compile coupled states, pass one quoted model such as
`"dv/dt = I; du/dt = v - u"` and supply initial values with `--init "v=1,u=0"`.
Use `--threshold "v >= 3" --reset "v = 0; u = u + v"` to update both states
on a spike. Both reset expressions read the integrated state before writeback.

`--testbench-current` generates a bench with a chosen constant input.
The default of 1.0 must fit the input word. Use 0.5 for Q1.15.

`--data-width` and `--fraction` set the standard and pipelined formats,
`--method` the integrator, `--function-lowering lut-v1|v2` the transcendental
lowering, `--rng-seed` and `--random-stream` the key and stream of `rand()`,
`randn()` and `poisson()`, `--random-precision exact` the exact `randn()`
unit, and `--spike-value` a graded spike output. `--control-ports` and
`--param-ports` write the [ports of a wrapper](../api/compiler.md#ports-for-a-wrapper).
For `I / (gain * gain)`, the CLI checks the encoded product when `gain` is
fixed. With `--param-ports gain`, drive `P_GAIN` so that the product stays
nonzero after rounding. A fixed zero divisor stops compilation before
the command writes RTL, a testbench or an HLS companion.

With `--adaptive-precision`
both datapaths are compiled with the given `--function-lowering` and
`--random-precision` (recorded in the manifest); `--pipeline` is refused there,
since the wrapper times single-cycle datapaths.

Use `--emit-hls` with Euler integration for a C++ companion. The kernel
matches the RTL input width and fraction. It takes a timestep at runtime
and subtracts `--hls-threshold` from the first state on a spike. See the
[CLI example](../api/cli.md) for the adaptive precision and threshold limits.

Hardware profiles provide checked default widths, fractions, overflow modes,
and rounding modes. They are configuration inputs, not evidence that a design
meets timing, area, power, or certification requirements. Those claims require
a named synthesis/place-and-route flow and its retained reports.

## 12. Current boundaries

- The whole-neuron integer C/Rust generator mirrors every integrator
  (`euler`, `map`, `rk4`, `exp_euler`, `gauss_seidel`) and the macro steps of
  sub-stepped crossing models. It supports both LFSR16 and Philox trials
  and refuses the rounding modes the RTL alone supports.
- The integrator scalings (`dt`, the RK4 stage factors, `dt/6`) round under the
  format's rounding mode like every product; before 2026-10-19 the RTL
  truncated them while the kernel rounded the Euler `dt` product.
- Registered and folded Verilog emission currently requires signed state.
- The diffusion-noise symbol `xi` is the counter-based normal draw of the
  reserved call site `XI_SITE = 2**32 - 1` times `1/sqrt(dt)` (so `xi * dt` has
  variance `dt`), shared by every occurrence in a step and by the Runge–Kutta
  stages; the compiler lowers it as `randn(XI_SITE) * (1/sqrt(dt))` on RTL, C and
  Rust (`compiler.diffusion_noise`), in either `random_precision`. Refused: `xi`
  drawn from a caller's `noise_rng` (Python only) and `xi` with `substeps > 1`.
  Positive timesteps, including values below `1e-12`, retain their exact noise
  scale. A zero Euler timestep keeps the state frozen.
  Explicit call sites must lie below `2**31`. Before 2026-10-19 `xi` came from
  NumPy's global generator and was `N(0, 1)` regardless of `dt`.
- Folded datapaths do not support multiplier pipeline registers.
- Stochastic-threshold registered RTL is signed and unpipelined.
- Stochastic product rounding is rejected until the caller can provide and own
  a rounding RNG stream.
- `rand()`, `randn()` and `poisson()` compile to registered modules (also
  pipelined or multi-substep), folded processing elements and the bit-true
  kernels; a compiled `poisson()` needs a constant mean, and
  `poisson_grid()` takes a variable one on the 1/16 grid. The folded
  network's neuron templates have no draws, and its sequencer does not yet
  assign step counters and streams.
- A loaded-host compiler timing is not an FPGA timing, area, power, or energy
  measurement.
- Generated RTL must still pass the target toolchain, co-simulation envelope,
  and the project's hardware evidence gates.

## Further reading

- [Compiler API](../api/compiler.md)
- [Compiler Surface Policy](../api/compiler_surface.md)
- [Co-Simulation Guide](../guides/cosimulation_guide.md)
- [Precision Modes](../guides/precision_modes.md)
- [Hardware Guide](../hardware/HARDWARE_GUIDE.md)
