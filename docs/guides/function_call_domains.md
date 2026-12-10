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
| Paired exponentials | 5.12 | 286.31 |
| Clipped hypot | 244.73 | 388.30 |
| Literal and dynamic powers | 2134.41 | 542.42 |
| Exponential Euler with events | 16.24 | 689.32 |

These are local measurements on a shared host, with CPU, memory, affinity,
versions and load recorded in the result. Source hashes are checked before and
after capture and bound to the committed result by the benchmark evidence gate.
They measure Python analysis cost, not generated hardware throughput. No native
implementation of this metadata analysis is asserted; generated C, Rust and RTL
remain separate numerical validation targets.

The [native equation IR measurement](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_graph_proof_call_domain_equation_ir.json) records eleven transactions after two warmups for each of ten call-domain workloads from the [complete twelve-workload result](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_graph_proof_equation_ir.json). It includes source replay, both native emitters and per-sample output checks. That capture pairs the compiler source with the released 4.3.0 native engine.

The [refresh after the wide-function change](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_wide_function_equation_ir.json) keeps the output checksums of the twelve existing workloads and adds three
Q32.32 workloads. AdaptiveThresholdIF produces 1,907 native graph operations
with `lut-v1` and 1,142 with `v2`. The wide periodic map exercises both `sin` and
`cos` in a 1,072-operation graph. The measured median transactions were 206.81,
54.98 and 40.11 ms, respectively. These are shared-host compilation, replay and
emission times. The operation counts describe the native graphs.

Native compilation admits the encoded denominators in the maintained Lapicque,
ResonateAndFire and Brunel–Wang profiles. The catalogue replay compares the
native and direct Verilog state and event traces under both function lowerings.
The exponential term in Brunel–Wang is bounded over the complete signed input
word, so the proof does not depend on reachable voltage states.

The [current native equation IR benchmark](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_native_denominator_equation_ir.json)
measures all 27 workloads with the native engine built from the measured
source. The intermediate graph and operation count agree with the previous
capture in every case. The wide shift lowering updates 13 SystemVerilog
outputs and 13 MLIR outputs. The medians include compilation, source
replay, emission and output checksums on a shared host.

| Q32.32 workload | Native graph operations | Median (ms) |
| --- | ---: | ---: |
| Cube-root map | 2,016 | 330.66 |
| SC Lapicque LIF with `exprel` | 1,035 | 79.95 |
| Sigmoid Rate with `sigmoid` | 1,530 | 127.48 |
| Terman–Wang with `tanh` | 2,478 | 321.44 |
| Natural logarithm map | 539 | 31.79 |
| Morris–Lecar with `cosh` | 7,019 | 2059.17 |

Wide `sigmoid` and `tanh` share a stable exponential and an exact rounded
quotient. Q32.32 simulations match state and event codes across native and
direct Verilog, generated C and generated Rust for the Aihara Map, SC
Adaptive Threshold Map, SC Chaotic Map, Sigmoid Rate and Terman–Wang
profiles. Wide `cosh` enables the authored Morris–Lecar RK4 recurrence in
those four outputs. With constant input 100, the four paths emit identical
Q32.32 state and spike codes through the first source crossing at step 140.
The native SystemVerilog trace executes in Icarus and with the default
optimisation in Verilator 5.020.

For data words wider than 64 bits, native SystemVerilog checks the full
shift count and carries an out-of-range flag alongside its low bits. A
shift at or above the word width produces zeros for logical shifts and sign
fill for arithmetic right shifts. The MLIR emitter implements wide
arithmetic right shifts by shifting logically and filling the vacated bits
with the input sign. CIRCT keeps that behaviour when exporting SystemVerilog.

Wide `log` follows the same signed-minimum convention for nonpositive codes
as the narrow structured unit. DPI Neuron and Medvedev Map preserve their
Q32.32 state and event traces across direct Verilog, C and Rust. Their native
profiles still encounter denominator expressions that may encode zero.
The native logarithm map exercises the shared unit in a graph with a
single function call.

The conditional threshold remains a predicate in Lapicque. Its comparison against the earlier
graphs yielded the same 8,000 state and event rows across both lowering modes.

| Model and format | LUT median (ms) | Structured median (ms) |
| --- | ---: | ---: |
| Lapicque Q32.32 | 149.22 | 51.25 |
| ResonateAndFire Q32.32 | 2163.23 | 496.58 |
| Brunel–Wang Q16.16 | 391.93 | 2584.14 |

For wide `exprel` in a denominator, the native compiler uses
`exprel(-t) >= 1 / (1 + t)` for nonnegative `t` and includes the unit's
one-LSB error bound. A Q32.32 signed input word gives a strictly positive
encoded result throughout the word range. Formats whose result may round to
zero still require a separate denominator proof.
