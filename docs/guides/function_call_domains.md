<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Function-call domains in fixed-point numeric contracts -->

# Function-call domains

The numeric contract reports each approximation call separately. Two calls
can share a unit implementation while accepting different encoded arguments.

```python
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron

model = EquationNeuron({"v": "exp(I)+exp(I/4)"}, method="map")
contract = hardware_numeric_contract(model, QFormat(4, 4), function_lowering="v2")
assert len(contract.function_units) == 1
assert len(contract.function_calls) == 2
assert [
    (call.ranges[0].minimum, call.ranges[0].maximum)
    for call in contract.function_calls
] == [(-128, 127), (-32, 31)]
assert [
    call.accuracy.codes_evaluated
    for call in contract.function_calls
    if call.accuracy is not None
] == [256, 64]
```

`QFormat(4, 4)` has eight total bits: four integer bits including the sign,
and four fractional bits. The first call admits the full signed word,
`[-8, 7.9375]`. Division by the literal four multiplies by its encoded
reciprocal and narrows the product, giving `[-2, 1.9375]` for the second call.
Both measurements compare the existing generated unit with the real
exponential clipped to the output word. A narrower argument range need not
reduce the measured maximum error.

## What the intervals mean

Parameters and constants are encoded before analysis. Base literals follow
the compiler's binary64 conversion; general literal power exponents retain
their independent precision. Sums remain wide until the datapath narrows them.
Products use the configured rounding and intermediate width. Division by a
bare numeric literal uses the encoded reciprocal. A signed literal or
expression denominator uses its encoded value, with a quotient that truncates
towards zero before narrowing.
Modulo, floor division, comparisons, conditional expressions, clipping and
minimum/maximum follow the expression emitters' fixed-point rules.

Every state and input starts at the complete signed-word range, regardless
of its initial value. Unknown subexpressions and wrapping discontinuities
widen the interval conservatively. Bounds apply to defined evaluations;
a possibly zero dynamic divisor is explicitly noted. These records do not
prove that such a divisor is avoided.

Each record retains its equation, Jacobian, event or integration location,
one-based line and zero-based UTF-8 byte column. Root aliases are reported as
their existing units; repeated-multiply integer powers are arithmetic, not
extra function units. General powers distinguish independently encoded
literal exponents from dynamic exponent words. Exponential Euler includes
its implicit `exprel` call. Integration stages can replicate an authored call;
the source interval covers their unconstrained state words.

A function can receive an in-range word after a product has wrapped.
Use the [arithmetic report](../api/compiler.md#check-intermediate-arithmetic)
to locate that conversion. The function measurement below compares the
selected implementation with a mathematical reference on its own inputs.

## Numerical evidence

The measured domain is the Cartesian product of the inclusive argument
intervals, intersected with the real function's mathematical domain. It can
contain holes and combinations the neuron never produces. `domain_cardinality`
counts valid tuples in this hull; `excluded_domain_codes` counts tuples
outside the unit's declared real-function domain. Dynamic powers measure strictly
positive bases for every signed exponent. Literal integral powers also admit
negative bases, excluding zero when the exponent is negative. An empty domain has `max_error=None`,
not zero error. Outside-domain hardware sentinels are not approximation evidence.

Products of at most 65,536 valid tuples are exhausted; powers use a 4,096-tuple
limit. Wider domains use deterministic samples with endpoints and critical
codes. `codes_evaluated`, `exhaustive` and the complete worst-input tuple state
what was actually measured. Power references use 96-digit Decimal arithmetic;
other calls use the Python model's functions. References are clipped to the
output word. An existing declared arithmetic bound is reported separately
and a measured violation is refused.

The measurements concern unit error on encoded arguments. They do not include
input quantisation error, propagation through the model, state reachability,
timing, synthesis area or board behaviour. The report does not specialise the
generated datapath or change the `lut-v1` default. Legacy table calls retain
their old grids. Banker product rounding is supported by the RTL; the
generated bit-true C/Rust neuron kernel retains its existing refusal of that
rounding policy.

A comparison that supplies a numeric value encodes true as fixed-point
`1.0` and false as zero. This applies to arithmetic operands, complete
state equations, reset values and graded spike values. The generated
Rust kernel uses the signed accumulator type for the true code. For
example, the Q32.32 Amari profile uses `4294967296`, and its Rust and C
state words match direct SystemVerilog on its scalar-drive traces.

Thresholds and conditional tests use truth values. A numeric test is
true when its encoded word is nonzero, and a conditional threshold
selects between the truth values of its branches. A format such as
Q1.63 can evaluate these predicates even though it cannot encode a
numeric `1.0`.

## Replaying catalogue models

The native compiler serialises each equation graph, reconstructs it
from its recorded source and emits SystemVerilog. The tests compare
every sampled state and event against direct Verilog **within each**
lowering. A match does not imply that `lut-v1` and `v2` give the same
trajectory.

Compare the `// Fixed-point:` header in the direct Verilog, native
SystemVerilog and MLIR. The co-simulation receipts for these five profiles
retain the checked native header value in their JUnit properties under
`equation.<module_name>`. Each run records its own value, so a receipt
can include both `function_lowering=lut-v1` and `function_lowering=v2`.

| Model | Format | Trace checked in both modes |
| --- | --- | --- |
| AdaptiveThresholdIF | Q32.32 | Voltage, threshold and spike words for 256 varying inputs and 512 steps at current 20 |
| Amari neural field | Q16.16 | Four site states and the inactive spike output over 64 steps at each of −0.5 and +0.5 |
| Brunel–Wang | Q16.16 | 128 samples with the seven-edge gate protocol |
| Lapicque | Q32.32 | 1,000 samples for each of four voltages, including first attainment and the excitation latch |
| ResonateAndFire | Q32.32 | State and reset events on a 64-step oscillating drive |

For the [Lapicque source model](../api/models/lapicque.md#hardware-boundary),
choose `function_lowering="v2"` in Q32.32 to reproduce the reference
event times. The default table selects the exponential at −0.125 for
an argument near −0.01. That changes the first event even though
direct and replayed RTL agree. At source voltages 12 and 22, the
zero-based event indices are 19 and 5 with `lut-v1`, compared with
248 and 69 with `v2`. Neither mode emits an event at 5.5 or 11 in
the 1,000-sample window.

The Q32.32 `v2` replay also applies a source voltage of 22 for 100 steps,
−22 for 140 steps and 22 for 180 steps. The polarisation crosses the
threshold from below at indices 69 and 356. Only the first crossing produces
an event. The negative excursion leaves the excitation latch set until
the explicit reset that starts the second replay.

The Amari equation broadcasts one scalar to all four sites. A second
64-step replay starts the sites at 0.25, 0, −0.125 and −0.0625. It drives
them with 0 for eight steps, 0.5 for 16, −1 for 24 and 0.75 for 16.
Each site crosses zero. The unequal states distinguish the two neighbours
from the opposite site, which equal states cannot do. The integer reference
takes the active sites (strictly positive) from the previous step, divides
by the time constant toward zero and applies the time step with an
arithmetic right shift. A separate catalogue circuit takes four independent inputs
and reports a mean rate. The kernel replay tests drive the same signed input words through
generated C, generated Rust, direct Verilog and replayed SystemVerilog.
They compare the spike output and every state word after each rising edge,
then reset each implementation and repeat the drive. This includes the
intermediate state on all seven Brunel–Wang edges and the varying current
in AdaptiveThresholdIF.

For the five profiles above, use `v2` to run all four targets at the
recorded precision. The Q16.16 Amari and Brunel–Wang cases also run with
`lut-v1` on all four targets. At Q32.32, the legacy C and Rust emitters
reject the required 128-bit intermediate. The two RTL paths still support
the legacy mode at that width.

With the native engine, Icarus Verilog, GCC and Rust installed, run

```bash
python -m pytest -q tests/test_native_equation.py tests/test_native_equation_division.py \
  -k 'native_adaptive_threshold or native_amari or native_brunel_wang or native_lapicque or native_resonate_and_fire'
python -m pytest -q tests/test_catalogue_kernel_replay.py
```

## Measuring analysis time

Run the metadata benchmark from the repository root:

```bash
python benchmarks/bench_function_call_domains.py --calls 100 --repeats 7
```

The recorded [benchmark result](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/bench_function_call_domains.json)
uses a fresh interpreter for each authored model. Imports and model construction
are outside timing. The first collector invocation includes numerical sweeps;
later invocations can reuse accuracy caches. Every repeat compares the complete
serialised contract outside timing. Each cached sample averages 100 calls, and
the table gives the median of seven samples.

| Model | First collector call (ms) | Cached median per call (µs) |
| --- | ---: | ---: |
| Paired exponentials | 10.74 | 476.98 |
| Clipped hypot | 410.02 | 661.78 |
| Literal and dynamic powers | 3392.79 | 905.21 |
| Exponential Euler with events | 29.94 | 1230.59 |

The collector ran on one logical CPU of a shared host. The record lists
the CPU, memory, affinity, versions and host load. Source hashes are checked before and
after capture and bound to the committed result by the benchmark evidence gate.
They measure Python analysis cost, not generated hardware throughput. No native
implementation of this metadata analysis is asserted; generated C, Rust and RTL
remain separate numerical validation targets.

The [native equation IR measurement](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_graph_proof_call_domain_equation_ir.json) records eleven transactions after two warmups for each of ten call-domain workloads from the [complete 34-workload result](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_native_denominator_equation_ir.json). It includes source replay, both native emitters and per-sample output checks. The capture binds the compiler source to the measured 5.0.0 native engine build.

The [earlier measurement before literal sharing](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_wide_function_equation_ir.json) kept the output checksums of the twelve existing workloads and added three
Q32.32 workloads. AdaptiveThresholdIF produced 1,907 native graph operations
with `lut-v1` and 1,142 with `v2`. The wide periodic map exercised both `sin` and
`cos` in a 1,072-operation graph. The measured median transactions were 206.81,
54.98 and 40.11 ms, respectively. These are shared-host compilation, replay and
emission times. The operation counts describe the native graphs.

Native compilation admits the encoded denominators in the maintained Lapicque,
ResonateAndFire and Brunel–Wang profiles. The catalogue replay compares the
native and direct Verilog state and event traces under both function lowerings.
The exponential term in Brunel–Wang is bounded over the complete signed input
word, so the proof does not depend on reachable voltage states.

The [current native equation IR benchmark](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_native_denominator_equation_ir.json)
measures 34 workloads, including Connor–Stevens and Wang–Buzsáki at two
word widths with truncating products. The output checksums include the
Q format and function lowering in both hardware headers. Each
transaction includes compilation, source replay, both native hardware
emitters and output checksums on a shared host.

The default layout reuses same-width literals within a graph and selects
coefficients by the bits of a clamped row index for power-of-two tables
with at least 16 rows. For example, a 512-row table uses nine shared bit
tests after clamping. Negative indices read the first row and indices
above 511 read the last. The comparison tree used 511 threshold tests.

Four of the 34 graphs became smaller with bit selection. The other 30
retained identical serialised graphs and hardware output. Connor–Stevens
Q16.16 took 219,254 operations with per-call literals, 117,712 with shared
literals and 91,655 with shared literals and bit selection. To reproduce
the first layout, pass `share_program_constants=False` to `compile_to_ir`.
To reproduce the second, pass `bit_select_tables=False`. These counts
describe compiler output. Circuit size and timing require synthesis.

| Q32.32 workload | Native graph operations | Median (ms) |
| --- | ---: | ---: |
| Cube-root map | 2,016 | 53.48 |
| SC Lapicque LIF with `exprel` | 1,035 | 39.18 |
| Sigmoid Rate with `sigmoid` | 1,420 | 49.07 |
| Terman–Wang with `tanh` | 2,148 | 85.22 |
| Natural logarithm map | 539 | 18.07 |
| Morris–Lecar with `cosh` | 5,767 | 222.17 |

Wide `sigmoid` and `tanh` share a stable exponential and an exact rounded
quotient. Q32.32 simulations match state and event codes across native and
direct Verilog, generated C and generated Rust for the Aihara Map, SC
Adaptive Threshold Map, SC Chaotic Map, Sigmoid Rate and Terman–Wang
profiles. Wide `cosh` enables the authored Morris–Lecar RK4 recurrence in
those four outputs. With constant input 100, the four paths emit identical
Q32.32 state and spike codes through the first source crossing at step 140.
The native SystemVerilog trace executes in Icarus and with the default
optimisation in Verilator 5.020.

For data words at least 64 bits wide, native SystemVerilog checks the full
shift count and carries an out-of-range flag alongside its low bits. A
shift at or above the word width produces zeros for logical shifts and sign
fill for arithmetic right shifts. The MLIR emitter implements wide
arithmetic right shifts by shifting logically and filling the vacated bits
with the input sign. CIRCT keeps that behaviour when exporting SystemVerilog.

Wide `log` follows the same signed-minimum convention for nonpositive codes
as the narrow structured unit. DPI Neuron and Medvedev Map preserve their
Q32.32 state and event traces across direct Verilog, C and Rust. The native
compiler also admits the original Medvedev map. Its fast return is selected
only between two encoded cutoffs. Within that branch the accumulated
denominator stays positive after fixed-point rounding. Both cutoffs are
evaluated in the same wide comparison context as the emitted equations.
The native output port remains `u_out`, the name used by the direct
Verilog compiler. The Q16.16 graph applies the bounded shift-count encoding
to its 64-bit intermediate products for default Verilator 5.020 simulation.

For 100 steps at constant input 2, direct Verilog, native SystemVerilog
and the CIRCT export produce identical state and event codes within each
format. Both native outputs were run with the default Verilator optimiser.
All three formats and lowering combinations match the 75 authored
events. The compilation benchmark includes graph replay and both
hardware emissions on the shared host.

| Medvedev format | Native graph operations | Median transaction (ms) |
| --- | ---: | ---: |
| Q16.16 with `lut-v1` | 2,023 | 76.83 |
| Q16.16 with `v2` | 6,698 | 159.53 |
| Q32.32 with `v2` | 1,312 | 66.74 |

The proof starts from the whole signed word for each live state and input.
It intersects bounds when conditions must hold together and takes a
conservative interval covering all alternatives otherwise. The encoded
cutoff and comparison direction determine whether equality is included.
The native logarithm map exercises the shared unit in a graph with a single
function call.

The native compiler rejects the DPI Neuron quotient even from the default
reset state. With signed inputs, structured `v2` functions and truncating
products, a single step can set `i_mem = -1` without a spike. The default
gain is one and the refractory timer stays at zero. The next step would
therefore evaluate `(i_rest + I) / (1.0 + i_mem / i_g)` with a zero
denominator, regardless of the second input.

| Format | First input code | Last input code | Consecutive codes |
| --- | ---: | ---: | ---: |
| Q16.16 | −1368995045 | −1368974361 | 20,685 |
| Q32.32 | −87621997335554 | −87621997315355 | 20,200 |

To reproduce either interval, divide the signed input code by two raised
to the number of fractional bits. Start each trial from reset and stop
after **one** update. The generated C kernel reached the singular state
for every code in the two inclusive intervals. At both ends, direct
Verilog and generated Rust matched all C state and event outputs. One
code below and above each interval produced a next divisor of −1 and +1
in encoded units, respectively. The test
`test_dpi_reset_reaches_zero_divisor` checks these four points per format
and the native compiler's refusal. The signed input port admits these
drives. A restricted physical current range would need its own proof.

The conditional threshold remains a predicate in Lapicque. Its comparison against the earlier
graphs yielded the same 8,000 state and event rows across both lowering modes.

| Model and format | LUT median (ms) | Structured median (ms) |
| --- | ---: | ---: |
| Lapicque Q32.32 | 45.49 | 27.55 |
| ResonateAndFire Q32.32 | 153.05 | 113.39 |
| Brunel–Wang Q16.16 | 128.59 | 217.31 |

For table-based `exp` and `exprel`, the compiler examines every cell
between the two endpoint indices after clamping. In structured Q8.8 it
evaluates the integer reference on all 65,536 signed input codes once
per process and checks the active program against an independent build.
The full `exprel` range is 2 through 32,767. The minimum `exp` code is
zero, so a quotient involving `exp` still needs a proof for its own
input interval. At smaller fractional precisions even `exprel` can
round to zero.

For wide `exp` and `exprel` the native compiler bounds the mathematical
reference with rational inequalities and includes the wide unit's
one-output-LSB error bound. In Q16.16 it takes the coefficient and
scaling bounds from the narrow integer exponential programs. A wide
`exprel` denominator can still encode zero when its fractional precision
is too low.

For a nonlinear denominator controlled by one live word, the compiler can
split the signed code interval and prove each resulting interval separately.
An exact integer product retains its power-of-two divisibility after
signed narrowing. When the other term has a fixed different residue,
the sum or difference cannot be zero. This proves the original
Wang–Buzsáki sodium-activation denominator for both table and structured
lowering at Q8.8, Q16.16 and Q32.32, including codes where the product
wraps. The subdivision has a bounded compile-time cost. The compiler
refuses cases the available bounds cannot resolve.

### Clipped rational recovery

In a discrete map, an outer `clip` bounds every write to a state register
when both limits resolve to ordered, representable codes. The compiler
checks the initial word separately when it falls outside that interval.
For a divisor controlled by one register it intersects each possible
range with the selected branch. A reset that can write
the register invalidates this reasoning. The compiler also excludes
pipelined products and integrated derivatives from this proof.

In `sc_clipped_rational_recovery_map`, division by `1 + alpha*x` occurs
only for nonnegative `x`. With `alpha = 3`, the product narrows to the
signed word before the wide addition. In each format below, the first
nonnegative code that cancels the unit is
`(2**data_width - 2**fraction) / 3`. Splitting the interval at product
wraps lets the compiler exclude that code.

| Format | Largest stored x | First nonnegative x with a zero divisor |
| --- | ---: | ---: |
| Q8.8 | 64 | 85 |
| Q16.16 | 16960 | 21845 |
| Q32.32 | 1000000 | 1431655765 |

The Q8.8 and Q16.16 rows use explicit `clip_bound` overrides of 64 and
16960 respectively. The Q8.8 replay also sets `beta = 1/256` because
the default 0.001 rounds to zero. The compiler rejects the original
million-unit limit in both narrower formats. Q32.32 retains the authored
parameters. The division proof applies to each configured recurrence.

### Fourth powers in Connor–Stevens

The A-current equation divides by `(1 + exp(x)) ** 4`. A mathematical
lower bound of one does not rule out a zero after fixed-point wrapping.
The compiler checks the left-associated products with signed narrowing
after each multiplication. This proof requires an encoded literal offset
of one, the integer exponent four and truncating signed products from
the same sample. It checks all 256 exponential table entries for
`lut-v1` and the entire signed input range for structured Q8.8.
At Q4.4 the table returns one for an input of zero, and the fourth
power of two wraps to zero. That quotient is refused.

In Q16.16 the compiler evaluates each of the 1,638,401 codes from
−13 through 12, including both endpoints. Outside that interval the
exponential is constant at zero or the positive rail. The scan of
the reference arithmetic runs once per process. Each subsequent check
compares the active program with a separately built reference, including
its result wire and coefficient tables. A mismatch invalidates the bound.

In Q32.32 the proof uses three overlapping intervals.

- Up to 5, the base is at least one and the upper bound on its real
  fourth power stays below the first signed overflow.
- From 5 through 22, the complete generated C kernel scan covers
  73,014,444,033 codes. The compiler checks the digest of the integer
  exponential program before applying this result.
- From 22 upward, the exponential can only be the positive rail or the
  preceding code. The compiler checks both with signed narrowing.

To repeat the middle interval check, generate a map neuron and append
a driver in the same C translation unit. The driver accepts inclusive
integer endpoints, so separate processes can check disjoint intervals.

```python
from pathlib import Path

from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.neurons.equation_builder import EquationNeuron

model = EquationNeuron({"v": "(1 + exp(I)) ** 4"}, method="map")
kernel = generate_bittrue_kernel_from_neuron(
    model, "base", data_width=64, fraction=32, rounding="truncate", function_lowering="v2"
)
Path("power.c").write_text(kernel + "\n", encoding="utf-8")
```

```c
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    char *end;
    int64_t first = strtoll(argv[1], &end, 10);
    if (*end || first < (5LL << 32)) return 2;
    int64_t last = strtoll(argv[2], &end, 10);
    if (*end || last < first || last > (22LL << 32)) return 2;
    base_state_t state = {0};
    for (int64_t code = first; code <= last; ++code) {
        base_step(&state, code);
        if (state.v == 0) return 1;
    }
    return 0;
}
```

Compile the combined file with `cc -std=c11 -O3 -fwrapv power.c -o power`.
The full invocation is `./power 21474836480 94489280512`. Exit status
zero means that no input in the specified interval produced zero.
When running in parallel, verify that the intervals cover both endpoints
and that each interval starts one code after the previous interval ends.

| Model and format | Native graph operations | Median transaction (ms) |
| --- | ---: | ---: |
| Connor–Stevens Q16.16 | 91,655 | 3547.62 |
| Connor–Stevens Q32.32 | 30,123 | 1377.65 |
| Wang–Buzsáki Q16.16 | 14,227 | 458.51 |
| Wang–Buzsáki Q32.32 | 4,439 | 354.84 |
