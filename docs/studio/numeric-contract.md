<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Hardware numeric contract -->

# Hardware Numeric Contract

The equation compiler turns a catalogue model into fixed-point RTL. Every
encoded operand maps to a signed word using `round(value * 2**fraction)`.
The compiler checks the original value against the inclusive range before
rounding. The report shows the projected word even for rejected formats.

- a value outside the format's range can wrap and change sign. In Q8.8 the
  AdEx capacitance `C = 200` becomes `-56`;
- a small non-zero value can round to zero. In Q8.8 a
  conductance of `0.000381` disappears.

The equation emitters reject both examples before generating hardware.
For an out-of-range operand, add integer bits. For a nonzero operand that
rounds to zero, add fractional bits. If both occur, widen both parts of the
word. Changing the input current cannot repair a fixed model constant.
The compiler reports the smallest signed word that passes the stored operand
checks for the whole model. It counts the sign bit in the integer part. If
several splits have the same width, it reports the one with the fewest
fractional bits. For example, a map with a gain of 128 and a bias of 1/512
needs at least Q9.9. Q9.8 rounds the bias to zero, and Q8.9 cannot hold 128.

This is a lower bound. The selected target must also support the format,
and input currents, intermediate products and divisions need their own
checks. Keep at least the current precision when widening a working model
and check the trajectory separately.

## Read the arithmetic report

Open **Arithmetic** in the Verilog preview after compiling an equation or
catalogue model. Studio checks one complete step at zero drive from the
initial state. For each affected location it shows the expression,
operation and signed codes before and after the first loss. If the
conversion overflows again, the same row gives the total count and
the largest width required at that location. Divide the codes
by two raised to the reported fraction to recover their units. A wrapped
product can change the sign even when the last register uses saturation.

The compile response carries this result as `numeric_contract.arithmetic_analysis`.
The check covers signed RTL through 64 bits, including formats the C and Rust
kernels cannot emit. An unavailable report is `null`. A model that needs a
random history can return `unknown`. A suggested word width retains the fractional bits and
covers only that step. Check the rounding of stored coefficients separately.
For later states or nonzero drives use the
[compiler's range analysis](../api/compiler.md#check-intermediate-arithmetic).

## Regenerating a circuit after an operand refusal

Choose a format that also works for the operations in the model. For example,
Q8.9 holds the stored values of the bundled Connor–Stevens and Hodgkin–Huxley
models. At that precision the native compiler still cannot rule out division by
zero, for Hodgkin–Huxley in `v2` and for Connor–Stevens in both function modes.
The same issue affects the Medvedev map at Q13.9, in both modes too.
Q16.16 allows all three models to generate Verilog, native IR and bit-true
C and Rust source in both function modes.

For `sc_clipped_rational_recovery_map`, the clip bound of 1,000,000 needs
21 integer bits including the sign. To retain 16 fractional bits, select
`v2` with `data_width=37` and `fraction=16`. For a 32-bit target, Q21.11
fits across both modes but loses five fractional bits compared with Q16.16.
Compare the new state trace and spike times with the reference model before
using the generated circuit.

## What the contract states

`sc_neurocore.compiler.hardware_numeric_contract.hardware_numeric_contract`
takes the neuron the compiler lowers and one Q-format. It returns:

- **Every encoded value.** For each value it gives what the neuron declares,
  what the RTL word represents, and a status: `exact`, `rounded`,
  `underflows_to_zero` or `out_of_range`.
  - Values are read the way the Verilog emitter reads them.
  - A literal divisor is stored as its reciprocal.
  - A modulo period is stored as it stands.
  - Small integer powers and constant root exponents select the operation.
    In Q2.14, `I**2` multiplies the input by itself and `I**(2/4)` selects
    the square root. Neither expression stores the number 2 in a state word.
    The base of `2**2` would require that word and is rejected.
  - A floor divisor selects a shift and must be a positive power of two
    within the format's range.
  - A discrete map omits the integration step. A map with an escape-rate
    threshold still encodes `dt` for the spike probability.
  - RK4 adds its `dt/2` and `dt/6` scales.
  - Exponential Euler adds the literals of its Jacobian terms.
- **Whether the format is representable.** It is not when any value falls out
  of range, or when a parameter, constant, initial state, step, literal
  divisor or modulo period rounds to zero. It is also not representable when
  a divisor built only from parameters evaluates to zero in the datapath. The
  contract computes such a divisor the way the RTL does. For example,
  AlphaNeuron's `(1/tau_v - 1/tau_inh)**2` is 0.0025 in the model and 0 at
  Q8.8, so the RTL would divide by zero. A plain literal below the
  resolution, such as a `1e-12` floating-point round-off guard, is reported
  but does not block, because the fixed-point comparison it guards is exact.
  Both `/api/precision` and `/api/ir/cosim` identify the field containing a
  fixed zero divisor in the HTTP 422 response. Check `detail.field` for
  `equations`, `threshold` or `reset`. For example, with `g = 1/64`, the
  reset `v = 1/(g*g)` divides by zero in Q8.8. In Q16.16 the product
  retains 1/4096 and the reset writes 4096.
  Parameters and initial states use paths such as `params.g` and `init.v`.
  When the compiler reports several operands together, `detail.field`
  points to the first and `detail.reason` lists the rejected operands.
- **The look-up tables the datapath uses.** Each table comes with its sample
  grid. Arguments outside the grid are clamped to the first or last entry.
- **Timing.** Studio compiles without pipeline stages, so every state register
  and the spike output take their next value on each rising clock edge. A model
  with inner steps takes one clock cycle for each of them: `cycles_per_step` is 4
  for COBA LIF, and its spike output is decided on the fourth.
- **Whether a generated bit-true C kernel mirrors the RTL.** Where one does,
  the contract includes its arithmetic statement. Where none does, it says
  why, for example that the method is not Euler or map. The mirror rests on a
  finite Icarus Verilog co-simulation, which checks the stimuli it runs; it is
  not a proof.
- **Function accuracy.** Alongside the measurements for whole tables
  (`lut-v1`) and function units (`v2`), `function_calls` keeps each use of a
  function in its own equation. The compiler works out a range for each
  encoded argument. It checks every valid input combination in those ranges
  or reports how many it sampled. A sample can miss a larger error.

The contract leaves four questions open.

- What range does the state reach during a run? It can still saturate or wrap.
- Which argument combinations does the model reach? Gaps in an argument
  range and correlations between operands can leave some combinations unreachable.
- How does the error propagate through the model to its state and spikes?
- Does the circuit meet timing after placement and routing, and how does it behave on the board?

## How Studio uses it

Studio compiles at Q8.8 and Q16.16. These are the word geometries that every
Studio stage handles: the RTL compile, the bit-true kernel and the
co-simulation harness. A model's detail (`GET /api/models/{name}`) carries:

- `compile_configuration.q_formats`: only the formats the model is
  representable in, smallest word first;
- `default_q_format`: the first of those, or `null` when there is none;
- `numeric_contracts`: the contract of every candidate format, including the
  refused ones and the reason each was refused.

Constructor controls also read `parameter_kinds` (`float` or `int`) and
`timestep_parameter`, the constructor field bound to the run's `dt` in
milliseconds. Derived observed state is displayed without being submitted as
an override. Missing input metadata keeps model fields read-only. These input
contracts apply before compilation; they do not imply RTL representability.

The RTL configuration panel lists each refused format together with its
reason.

Two format checks can stop a compile request.

- its format is not one Studio compiles at;
- the neuron, with the requested parameter overrides, step and integrator, is
  not representable in that format.

The catalogue describes the defaults. For the submitted parameters, step
and integrator, read `compile_configuration.numeric_contract` in the
`POST /api/models/compile` response. The co-simulation report carries
its own contract in `configuration.numeric_contract`.

### Choose the circuit for each function

Open **RTL Configuration → Functions** for a catalogue model. The default
`v2` uses function units. Choose `lut-v1` for lookup tables, for example
when reproducing a table implementation. The choice applies to every
supported call in this circuit. It can change both the size of the circuit
and the values it emits.

To compare the two choices, select **ResonateAndFireNeuron** at **Q16.16**.
Generate RTL, read the sine errors in **Function accuracy** and run
co-simulation. Change only **Functions** and repeat. Each circuit should
agree with its own C reference. The two circuits can produce different
traces for the same input.

For the API, send `"function_lowering": "v2"` or
`"function_lowering": "lut-v1"` to both `POST /api/models/compile` and
`POST /api/models/cosim`. Omitting the field selects `v2`. An unsupported
choice returns HTTP 422. The resolved choice appears in the configuration,
its numeric contract and the compile record's `source_payload`. Include
the choice when replaying a request across compiler versions.

### Read a function error

After **Generate RTL**, expand **Function accuracy** in the RTL panel.
With the heading focused, press Enter or Space to show or hide the measurements.
The heading gives the format and the implementation used for this circuit.
The list appears when the compiler reports calls. Changing a compilation
input clears the old report together with the RTL.

Each row identifies an expression by its location, line (starting at 1)
and UTF-8 byte offset within the line (starting at 0). For the largest
absolute error found, it shows the decoded inputs, the reference used,
the error in model units and the same error in least significant bits
(LSB). Divide the absolute error by the format's resolution to get LSB.
The comparison uses the encoded inputs. Quantising the arguments can
introduce a separate error.

Check how many valid inputs were examined. If just one input is possible,
the result describes that point. For a sample, the largest error found
applies only to the points checked. The list counts excluded inputs
separately. A refused measurement gives a reason. When no valid reference
input exists, the error is unknown.

An error above one LSB is flagged even when the circuit compiled.
For a table, compare the circuit with one compiled using **Functions → v2**
or [`--function-lowering v2`](../tutorials/33_equation_to_verilog.md).
Check both spike trains against the model. The warning leaves the circuit
and its evidence unchanged.

At the time of writing, 23 catalogue models compile only at Q16.16. One model,
`SCClippedRationalRecoveryMapNeuron`, has a clip bound of `1e6` that no Studio
format can hold, so it is offered no format.

## Equations of your own

The precision comparison runs the bit-true C kernel of the equations that you
type. A divisor made of numbers and parameters only is judged before the run. A
divisor that reads a state, the input or a random number can become zero during
it, even where the floating-point run never divides by zero: at an input of 2,
`I - 1.999` is zero in Q8.8. The comparison then ends with a refusal that names
every such divisor and its place. A finer format, or a limit such as `max(x,
0.01)` for a positive divisor `x`, avoids it.

## Co-simulation

Co-simulation compares the Icarus Verilog RTL with the generated bit-true C
kernel, both at the model's contract. This comparison is named
`rtl_vs_bittrue`. The floating-point model is not part of it.

Each run has two parts. First comes the requested constant current. Then comes
a fixed stress schedule, run in the same simulation:

1. the most negative input word, from a reset neuron;
2. the most positive input word;
3. a reset in the middle of the run, followed by the requested input again;
4. zero input.

Both parts count model steps, and the traces hold one row per step. The report
names the clock cycles of a step in `cycles_per_step`. For a model with inner
steps the RTL is read after the last of them, when the kernel has finished its
step too, so its state words between them are not compared. Its spike output has
to be zero there: the RTL trace counts 2 for every earlier clock with a spike, which
no value of the kernel equals.

The first two phases drive the saturating commit in both directions. The
report's `bit_exact` holds only when both traces agree. `stress` records the
schedule, its trace digests and its first mismatch, if any. The current must
lie inside the format's range before rounding.

Studio checks that each reported run has matching reference and RTL trace
digests and no recorded mismatch before accepting a pass. Older reports
without a stress schedule establish agreement only for the requested run.
These checks verify consistency within the report. They do not replay it.

The report does not cover a state landing exactly on the threshold, which
needs a stimulus specific to the model, or any stimulus beyond the two
schedules.

Studio offers co-simulation for Euler and discrete maps when the bit-true
kernel mirrors the selected configuration. For example, select Poisson,
Q16.16 and a seed of 123, then run 64 steps at an input of 500 Hz. The
requested and stress traces compare the event bit on every step. The
16 steps after the mid-run reset repeat the first 16 requested events.

The numeric contract records the LFSR16 seed and trial rule separately
from any counter-based draws in the equations. The standalone compiler
also supports the exponential Euler integrator used by Escape Rate.

## What the stress schedule found in the RTL

The first stress runs showed the RTL and the kernel disagreeing whenever a
value left the word. The kernel carries sums at full precision and commits
them through the overflow policy. The RTL now does the same:

- **Map right-hand sides.** A discrete map's next state is held at twice the
  word width before it saturates. Before this fix it was wrapped at the word
  width, so the saturating clamp could never act.
- **Reset values.** A reset value is committed through the overflow policy,
  saturating or wrapping. It is no longer assigned directly.
- **Division.** Numerator and divisor keep twice the word width.
- **Comparisons.** Comparisons, including those inside `abs`, `clip`, `max`
  and `min`, compare the unwrapped values.
- **Look-up tables.** An argument below a table's grid now clamps to the
  first entry. The sign extension used to be unsigned, so such an argument
  read the last entry instead.
- **Truth values.** A comparison used as a number (`w * (u > 0)`) is `1.0` or
  `0.0` in the format, as it is in the model, not one least-significant bit.
  `and` and `or` are lowered over comparisons.

The kernel gained the constructs the RTL already had:

- conditional expressions;
- floor division by a power of two;
- crossing detection, whose edge tracker starts at the condition's value on
  the initial state, as in the RTL.

The kernel now multiplies as unsigned 64-bit words and never shifts a
negative value left, because both are undefined in C.

With these changes, all 67 configurations Studio offers for co-simulation
agree bit for bit under the stress schedule. Each configuration is a model,
an integrator and a format.

Studio offered 69 configurations on 25 December 2026. All of them were run
again, 128 model steps each at a constant input of 1.0, and RTL and kernel
agreed bit for bit in every one. COBA LIF takes four clock cycles for a model
step and was compared after whole steps.

Release 4.3.0 read the RTL on every clock cycle, also for a model with inner
steps. Its report of COBA LIF therefore compared different moments and said
`bit_exact: false`, although RTL and kernel agree. A report that names
`cycles_per_step` compares whole steps.

The compiler refuses an expression whose unwrapped sum could exceed twice the
word width, because the datapath would then no longer match the kernel
exactly.

## Which silicon operations a model has here

`GET /api/models/{name}/capabilities` (`sc-neurocore.studio.model-capabilities.v1`)
states, for one catalogue model, which operations this installation can run,
and gives every disabled one its reason. The model panel shows it as a short
list under the model's badges.

| Operation | Enabled when | Disabled with a reason when |
| --- | --- | --- |
| compile | the model has a canonical schema with an executable profile, and a Studio format holds it | there is no such schema, or no format holds the model |
| co-simulate | a generated bit-true C kernel mirrors the RTL for at least one offered integrator and format, and `iverilog`, `vvp` and a C compiler are installed | no integrator is mirrored (every RK profile today), or a tool is missing |
| synthesise | co-simulation is enabled and Yosys is installed; synthesis of a selected model runs only on RTL whose co-simulation was bit-exact | either is missing |
| place and route | synthesis is enabled and the target's place-and-route tool is installed; it reports the design's maximum frequency | per target: no tool in the Studio flow (Gowin, Xilinx) or the tool is not installed |
| formal | never, in the Studio | the Studio has no route that runs a formal job; the model's catalogue job, when it has one, is named with what it asserts and does not establish |

Co-simulation is listed per integrator and format, because a kernel can mirror
one format and not another. Every combination the matrix enables for a map
model and an adaptive Euler model is executed by the test suite and must be
bit-exact; an RK model compiles and has co-simulation disabled by name.
