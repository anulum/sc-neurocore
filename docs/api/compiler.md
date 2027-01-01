<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Compiler API reference -->

# Compiler API Reference

Reference for the maintained SC-NeuroCore compiler surfaces documented here.
It covers the ODE-to-Verilog equation compiler, MLIR/CIRCT emitter, weight
quantiser, adaptive precision, IR type checker, static analysis, and deployment
orchestrator. Module-level APIs outside this page retain their own source and
surface-policy contracts.

The root package boundary is defined in
[Compiler Surface Policy](compiler_surface.md). That page states which
`sc_neurocore.compiler` modules are package-facade exports, direct public
modules, compatibility facades, or internal build tools.

Native compute-graph text and its hardware parameter roundtrip are described
in [Compute graph text](sc-ir.md).

Generate isolated combinational function hardware with
`emit_function_unit_verilog()` and discover supported functions with
`function_unit_functions()` from `sc_neurocore.compiler`. See
[Standalone fixed-point function units](../compiler/standalone_function_units.md)
for signed ports, format limits and lowering semantics.

For a clocked implementation of `sin`, `cos`, `arctan` or `atan2`, use
[`emit_cordic_verilog()`](../compiler/standalone_function_units.md#clocked-circular-cordic).
The same compiler facade provides the integer reference, exact latency,
and C11 and Rust emitters for those functions.

---

## 1. Mathematical Formalism

### 1.1 ODE Discretisation

The equation compiler lowers the integration method selected by
`EquationNeuron`. Simultaneous forward Euler uses:

$$
x[n+1] = x[n] + \Delta t \cdot f(x[n], I[n])
$$

Five recurrence families share the same fixed-point expression emitter:

| Method | State update |
| --- | --- |
| `euler` | Simultaneous Euler; every derivative reads the committed state. |
| `gauss_seidel` | Sequential Euler; later equations read earlier candidate states. |
| `rk4` | Classical four-stage Runge–Kutta. |
| `exp_euler` | Diagonal exponential Euler using the symbolic Jacobian and `exprel`. |
| `map` | Direct discrete recurrence $x[n+1]=f(x[n])$ without a timestep multiply. |

#### Initial and held state

With `units="none"`, an initial-state mapping can omit equation variables:
each omitted variable starts at zero, as with the empty/default mapping.
Supplied values are copied; compilation preserves the caller's live state and
random sequence and uses the initial values for hardware reset and source replay.
Strict units require an explicit quantity for every equation variable.

An initial-state entry without its own equation is held during integration and
may be updated by event reset rules. Python retains these bindings at every
Runge–Kutta stage. Shared compiler preparation represents them by an identity
map or zero derivative, with a zero diagonal Jacobian for exponential Euler.
Native IR, registered RTL and fixed C/Rust kernels expose their state outputs;
folded processing elements carry the words on state ports. The adaptive wrapper
and generated testbench include them too. For example:

```python
from sc_neurocore.compiler import compile_to_ir
from sc_neurocore.neurons.equation_builder import EquationNeuron

model = EquationNeuron(
    {"v": "I**1.5 + clip(I, .25, 1)**clip(w, -1, 1)"},
    state={"w": 0.5}, method="map", dt=1.0,
)
compiled = compile_to_ir(model, function_lowering="v2")
```

Here `v` starts at zero and `w` remains 0.5 unless a reset assigns it. The
general powers select the explicit `v2` function-lowering mode.

### 1.2 Fixed-Point Encoding

Registered Verilog and folded processing elements declare the requested
arithmetic in the header, even for linear equations. For example, the model
above produces this line in both native SystemVerilog and MLIR.

```verilog
// Fixed-point: Q8.8 (16-bit signed), function_lowering=v2
```

The integer width includes the sign bit. The native emitters read the
declaration from the equation source bound to the graph. A graph without
that declaration receives no inferred mode. Use `recompile_ir` to check
that the recorded source reproduces the graph.

When two integer programs in the same equation use the same word width,
`compile_to_ir` can reuse literal nodes across calls. For example,
`exp(v) + exp(I)` in `v2` shares coefficient values while retaining
separate lookup decisions for the two inputs. Random sites keep their
own draw instructions. No identifier crosses a graph boundary.

For tables with a power-of-two row count of at least 16, the compiler
clamps the signed index to the first or last row before reading its bits.
Each bit selects between pairs of candidates, starting with the low bit.
The three coefficient columns share these decisions within one program.
Smaller and irregular tables retain the comparison tree.

Use `bit_select_tables=False` to keep shared literals with the comparison
tree. Setting `share_program_constants=False` alone restores the original
per-call layout. An explicit `bit_select_tables=True` enables bit selection
independently of sharing. The source records `"program_constants": "shared"`
when a later program uses a populated pool and `"table_selection": "index_bits"`
when it uses bit selection. On replay each absent field disables its
optimisation. Every layout requires exact graph equality on replay.
Changing layouts can change value identifiers and output hashes.

Parameters and states are encoded in Q$m$.$f$ signed format:

$$
Q(v) = \text{round}(v \cdot 2^f)
$$

The range is $[-2^{m-1}, 2^{m-1} - 2^{-f}]$ with precision $2^{-f}$.

Verilog, bit-true C and Rust, and native IR generation reject source operands
outside this range. Parameters, constants and initial states must also retain
a nonzero encoding when nonzero. A small ordinary literal can round to zero.
For a literal divisor the stored operand is its reciprocal. A successful
check does not guarantee that intermediate results fit. Compare the state
and event traces as described in the [co-simulation guide](../guides/cosimulation_guide.md).

| Format | Total Bits | Integer | Fraction | Range | Precision |
|--------|:----------:|:-------:|:--------:|:-----:|:---------:|
| Q8.8 | 16 | 8 | 8 | $[-128,127.99609375]$ | 0.00390625 |
| Q16.16 | 32 | 16 | 16 | $[-32768,32767.9999847412]$ | 0.0000152588 |
| Q12.20 | 32 | 12 | 20 | $[-2048,2047.9999990463]$ | 0.000000953674 |

A discrete map updates state directly. For example, `v + I` with
`method="map"` uses no integration word for `dt`. An escape-rate threshold
still stores `dt` to convert the rate into a spike probability. Both LFSR
and Philox trials reject a step that wraps or rounds from nonzero to zero.
Diffusion noise uses its own derived scale, which is checked as a literal.

#### Signed numeric literals

A chain of unary signs is evaluated before fixed-point encoding. In Q8.8,
`-128.0`, `-(128.0)` and `---128.0` all encode as the signed word `-32768`.
The hardware numeric contract and Studio precision validation check that signed
value. A positive `128.0` remains outside the format.

The compiler checks the signed interval before rounding. For example, the
Q8.8 upper endpoint `127.99609375` is valid. The parameter `127.997` would
round to that same word, but the numeric contract reports `out_of_range`
and compilation refuses it. A parameter of `127.996` rounds to the endpoint
and remains valid.

Binary operands keep their own encoding. For example, `0 - 128.0` still has
an out-of-range positive operand. Division by a bare numeric literal retains
the existing reciprocal multiplication. A divisor with an authored unary sign,
such as `I / -128.0`, uses the encoded signed denominator in the quotient path.
Studio precision comparison rejects a literal or fixed binding used as a
denominator if it rounds to zero in the requested format. Native equation
compilation also uses the encoded comparison boundary when checking whether
an authored branch excludes zero from a denominator.

Quotients truncate towards zero and then narrow to the output word. At a
64-bit intermediate width the signed minimum divided by minus one wraps
before narrowing, yielding the same word in SystemVerilog, C and Rust.

#### Equation-to-Verilog product rounding

| Mode | Signed integer semantics |
| --- | --- |
| `truncate` | Arithmetic right shift; negative non-integral products round towards negative infinity. |
| `nearest` | Round to nearest; exact half-way cases round away from zero using a sign-aware bias. |
| `bankers` | Round to nearest; exact half-way cases round to the even output code. |
| `stochastic` | Rejected: the public emitters do not own the rounding LFSR required by this policy. |

With `fraction=0`, the emitter performs direct narrowing without a shift or
rounding bias. Stochastic threshold sampling is a separate model feature and
does not provide an implicit product-rounding random source.

### 1.3 Guard Bit Computation

The static-analysis helper estimates the extra width required to add
$N_{\text{terms}}$ same-scale terms:

$$
G = \lceil \log_2(N_{\text{terms}}) \rceil
$$

This $W+G$ planning bound does not describe every generated wire. Expression
multiplications use a signed $2W$ product before rounding back to $W$, while
next-state overflow checks use a signed $W+1$ candidate before applying
`saturate`, `wrap`, or the simulation-only `trap` policy.

### 1.4 Piecewise LUT Approximation

Transcendental functions use explicit, shared power-of-two LUT geometries so
the Verilog and generated integer C/Rust paths select the same table entry:

| Function family | Entries | Input domain | Step |
|---|---:|---:|---:|
| `exp`, `tanh`, `cosh`, `exprel`, `sigmoid`/`expit`, `sin`, `cos`, cube root | 256 | $[-16,16)$ | $1/8$ |
| `log` | 256 | $[1/256,8+1/256)$ | $1/32$ |
| `sqrt` | 16 | $[0,7.5]$ | $1/2$ |

The RTL index calculation reserves enough signed bits for the shifted offset
and the positive last-entry bound. Even a two-bit input therefore uses at
least five index-calculation bits for the sixteen-entry square-root table.
The generated C and Rust kernels apply the same clamp in their existing
full-width integer arithmetic. For example, signed two-bit `sqrt(0)` returns
zero rather than selecting the last table entry. The 256-entry logarithm
table similarly needs nine signed index-calculation bits, including when
the input word has fewer bits. Logarithm inputs must still be positive.

The logarithm table is deliberately positive-domain: non-positive arguments
fail the expression contract rather than being folded into an unrelated
symmetric bin. Its lower endpoint and step are exactly representable in binary,
which keeps Q-format indexing deterministic. Model-level co-simulation remains
the authority for the acceptable state and event envelope; a table size alone
is not an accuracy claim.

---

## 2. Architecture

### 2.1 Compilation Pipeline

```mermaid
flowchart TB
    subgraph Input
        A["ODE string<br/>'dv/dt = -(v-E_L)/tau + I/C'"]
    end
    subgraph Lower
        B["Validated EquationNeuron"]
        C["Integrator lowerer"]
        D["_VerilogExprEmitter"]
    end
    subgraph Core
        E["Q-format parameters"]
        F["Multiply pipelines and LUTs"]
        G["Candidate state"]
        H["Threshold, stochastic event, reset"]
    end
    subgraph Output
        I["Registered Verilog module"]
        J["Folded combinational PE"]
    end

    A --> B --> C --> D
    D --> E & F & G & H
    E & F & G & H --> I & J

    style Input fill:#e1f5fe
    style Output fill:#e8f5e9
```

### 2.2 Module Dependency Graph

```text
sc_neurocore.compiler
├── equation_compiler               # Public equation-to-FPGA facade
│   └── verilog_compiler            # Historical two-function facade
│       ├── _verilog_registered_module
│       ├── _verilog_folded_datapath
│       └── _verilog_neuron_core
│           └── _verilog_integrators
│               └── verilog_expr_emitter
├── pipeline            # Yosys → nextpnr → bitstream
├── mlir_emitter        # MLIR/CIRCT backend
├── quantizer           # Float → Q-format
├── adaptive_precision  # Dynamic width switching
├── ir_type_checker     # Stochastic IR validation
├── static_analysis     # Guard bits, SVA, power
└── deployment          # Constraints, drivers, multi-target
```

---

## 3. CLI Interface

### Check intermediate arithmetic

A multiplier narrows its result after shifting the binary point. A sum can
stay wide until the state register. In Q8.8, `(I + 100) - 100` therefore fits
for every signed input, even though storing `I + 100` alone would saturate at
the upper rail. Use the equation report to see where a value changes.

```python
from sc_neurocore.compiler.arithmetic_analysis import analyse_arithmetic
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron

model = EquationNeuron({"v": "10 * I"}, method="map")
word = QFormat(8, 8)
safe = analyse_arithmetic(model, word, bounds={"I": (-12, 12)})
safe.require_fit()
assert safe.next_state["v"] == (-30720, 30720)

bad = analyse_arithmetic(model, word, bounds={"I": (13, 13)})
assert bad.verdict == "witnessed_loss"
assert bad.witnessed_losses[0].before == (33280, 33280)
assert bad.next_state["v"] == (-32256, -32256)
```

Pass inclusive bounds in model units for each state, drive `I` and live
parameter named in `param_ports`. The compiler rounds endpoints to the
nearest code, ties to even. Use `fractions.Fraction` for exact endpoints
near a wide rail. An unspecified input spans the complete signed word.
Fixed coefficients retain their stored values. For disjoint domains check
each box separately. A box admits all combinations of the supplied inputs.
Use `from_reset=True` without bounds for the initial states, parameter
defaults and zero drive.

Each result covers **one model step**, including internal substeps,
integration stages, the threshold and selected event assignments.
Match the circuit's `rounding`, `overflow`, `function_lowering` and pipeline
settings. For a native graph, `analyse_ir_arithmetic(graph.to_text(), bounds=...)`
uses the saved settings after verifying that the source reproduces the graph.

| Verdict | Meaning |
|---|---|
| `proven_fit` | Every checked conversion fits the declared code box. |
| `possible_loss` | A conservative bound crosses a rail. Correlations may prevent the loss. |
| `witnessed_loss` | The input codes in `witness` cause the changes in `witnessed_losses`. |
| `unknown` | A missing bound or execution history prevents a proof. See `unknown`. |

`require_fit()` raises `ValueError` for any verdict other than `proven_fit`.
Signed endpoints in `to_public_dict()` are decimal strings so a browser
can read every bit. Each loss gives the source expression, stage, substep,
operation, policy, scale and codes before and after the first such conversion.
When a site crosses the limit repeatedly, `occurrences` counts the conversions
and `peak_required_bits` gives the largest signed width they need. Identical
expressions at different source offsets stay separate. For an interval,
these counts describe the bounds that crossed a rail. They do not count
failures in a simulation.
The report also records live parameter names, rounding, writeback policy
and function lowering.
`required_bits` describes that value alone. A non-null `wider_bits` means
that the compiler checked the entire step again and emitted a wider
datapath at the same fractional precision for the original input box.
It leaves the requested circuit unchanged.

A proof at reset says nothing about later input words. For a trajectory
check that the initial states and inputs satisfy the bounds and every
possible next state stays inside them. Check coefficient rounding,
[function approximation](../guides/function_call_domains.md) and agreement
with the reference model separately.

### 3.1 Main Compilation Command

```bash
sc-neurocore compile "dv/dt = -(v-E_L)/tau_m + I/C" \
    --threshold "v > -50" --reset "v = -65" \
    --params "E_L=-65,tau_m=10,C=1" --init "v=-65" \
    --target ice40 --testbench --synthesize -o build/
```

Pass a coupled system as one quoted argument, for example
`"dv/dt = I; du/dt = v - u"`. Semicolons and newlines separate derivatives
and reset assignments. The CLI keeps declaration order and rejects duplicate
derivatives and repeated assignments within an option. See the
[CLI simulation example](cli.md) for a two-state reset.

The CLI rejects quantities that wrap when encoded, and nonzero parameters,
initial states, reset constants, integration steps, literal reciprocals and
modulo periods that quantise to zero. Ordinary small literals may round to
zero. A map does not multiply by the timestep. The CLI also warns when
it witnesses loss on the first step at zero drive. To check a larger
input domain, use the [range options](cli.md#check-a-range-before-writing-rtl).
The Python Verilog compiler also checks the integration step against the
exact fixed-point interval. For example, Q1.63 admits `-1.0` and rejects
`+1.0`, which would encode the same sign bit. For external inputs, call
`Q88.require_in_range(value, label)` before `Q88.encode(value)`. The raw
encoder masks its result to the word width.

### 3.2 CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--arithmetic-range NAME=LOW:HIGH` | None | Declare an inclusive range. Repeat once per live name. |
| `--arithmetic-report` | Off | Print a JSON object per datapath on standard error. |
| `--require-arithmetic-fit` | Off | Refuse to write output unless conversions provably fit. |
| `--threshold` | None | Spike condition (e.g. `"v > -50"`) |
| `--reset` | None | Reset expression (e.g. `"v = -65; w = 0"`) |
| `--params` | None | Comma-separated `key=val` pairs |
| `--init` | None | Initial state `key=val` pairs |
| `--target` | `ice40` | FPGA target (`ice40`, `ecp5`, `artix7`, `zynq`) |
| `--function-lowering` | `v2` | Choose `v2` function units or the smaller, less exact `lut-v1` tables for both fixed and adaptive precision. |
| `--module-name` | `sc_equation_neuron` | Generated Verilog module name |
| `--testbench` | off | Generate `tb_MODULE.v` for 200 logical steps. Run `vvp sim +vcd` to write `tb_MODULE.vcd`. |
| `--testbench-current` | 1.0 | Generate a bench with this finite constant current. It must fit the signed input word, which uses the HP format for adaptive RTL. |
| `--emit-hls` | off | Emit an Euler C++ companion with the RTL input format (HP for adaptive precision). |
| `--hls-tool` | `vitis` | Select `vitis` or `catapult` output directives. |
| `--hls-threshold` | 1.0 | Finite threshold within the signed input range. The HLS kernel subtracts it from the first state on a spike. |
| `--synthesize` | off | Run Yosys synthesis (requires Yosys in PATH) |
| `-o` / `--output` | `build` | Output directory |

### 3.3 NIR Network Compilation

```bash
sc-neurocore compile-nir model.nir --target artix7 -o build/
```

### 3.4 Multi-Target Compilation

The CLI accepts one target per invocation. This loop emits RTL in separate
directories. Use the [deployment API](../guides/multi_target_deployment.md)
for comparisons across hardware profiles.

```bash
for target in artix7 ecp5 ice40; do
    sc-neurocore compile "dv/dt = -v/tau + I" --params "tau=10" \
        --target "$target" -o "build/$target"
done
```

---

### 3.5 IR Graph Compilation and Guarantee Summary

`sc-neurocore compile-ir GRAPH.ir --output DIR` verifies one IR graph, emits its
SystemVerilog top level and writes a guarantee summary beside it
(`NAME.guarantees.json` and `NAME.guarantees.txt`). For every operation the
summary names what the emitted hardware rests on:

| Class | Meaning |
| --- | --- |
| `FORMAL` | The operation instantiates a library module with its own tracked SymbiYosys job, and the instance's effective parameters equal those the job's harness proves; the entry gives the job, mode, depth, engine, assertion count, harness assumptions and parameters. Modules with a job include `sc_bitstream_encoder`, `sc_lif_neuron`, `sc_dcls_layer_core`, and `sc_dense_matrix_layer`. |
| `PROVEN AT OTHER PARAMETERS` | The module has its own job, but the instance differs from the harness in at least one parameter (for example another LFSR seed or threshold), so the proof does not cover it; the entry gives both parameter sets and the differing names. |
| `CO-SIMULATED ONLY` | The library module has no formal job of its own, but a committed test simulates the emitted RTL against its Python reference. Today: `sc_graph_forward`, `sc_softmax_attention`, `sc_kuramoto_step`. |
| `PROBABILISTIC` | The value is a stochastic-bitstream estimate (encode, AND, XOR, popcount, decode); the entry records the stream length and seed. No error bound is established for LFSR streams yet, so `bound` is empty. |
| `NONE` | Inline logic or wiring the compiler writes itself (ports, constants, registers, fixed-point arithmetic, checks), with no separate proof or receipt. |

Instance parameters are read from the emitted top level; a parameter the
instance does not set takes the module's default. Literals compare by value, so
`16'sd256` equals `256`. An encoder carries a formal class and `PROBABILISTIC`. The Python API is
`sc_neurocore.compiler.guarantee_summary` (`summarize_graph`,
`summarize_ir_text`, `write_guarantee_summary`). The repository tests fail when
an IR operation has no classification, when the table names a module the emitter
does not instantiate, when a formal entry no longer matches its committed job,
harness parameters or module defaults, and, where SymbiYosys and its solvers are installed, when a named job does not
pass.

The JSON field `proof_transforms` records applications in order. It is empty
for ordinary compiler output and `null` when the summary receives raw RTL
without provenance. Each application names the transform and records the
SHA-256 of its input and output RTL. The final output digest matches
`sv_sha256` in the same summary. The summary replays each tracked transform
with its recorded parameters, starting from ordinary compiler output for that
graph, and checks the resulting RTL byte for byte. Library-module guarantees still
describe the library jobs and their assumptions.

To record a proof-only transformation in Python, capture the ordinary output
with `RtlArtifact.emit(graph)` from `sc_neurocore.compiler`.
Call `artifact.with_proof_transform(kind, taps=...)` for state taps or
`artifact.with_proof_transform(kind, signals=...)` for free inputs. Write the
returned artefact's `verilog` as UTF-8 and pass the artefact to
`write_guarantee_summary(graph, path, verilog=artifact)`. The writer checks
that the saved RTL and graph match the artefact. Its transform entries are
`ProofTransformApplication` records from the same compiler API.

The Dense matrix job proves the run window, row-major bitstream sampling,
signed current mapping and Q8 membrane and spike transitions by k-induction.
It covers the emitted three-input, seven-neuron instance with 16-bit state
and probabilities, seed bases `0xACE1` and `0xACE2`, a fixed stream length
from 1 to 4,294,967,295, and an initial reset. The depth of five is the
induction depth. The summary reports the harness and property scope for other
parameter sets and also cites the emitted-RTL co-simulation for Dense.
Co-simulation continues to cover the graph wiring and the recorded stimuli.

### 3.6 Evidence Packet for a Generated Design

`sc-neurocore evidence-packet export GRAPH.sc --output DIR` writes one
hash-bound directory of evidence for one generated design, and
`sc-neurocore evidence-packet verify DIR` checks that the manifest lists the
required design files, co-simulation files, reports, and tool and source records.
It checks the SHA-256 and size of every listed file. Use
`--expected-manifest-sha256` with a digest held independently of the packet to
verify the identity of a particular export as well as its contents.

Retain the exported packet and the independently stored digest with the
design review records. In a regulated-use review, the packet supports
traceability to the exact inputs, toolchain and verification scope it records.
The [deployment evidence boundary](../applications_and_market.md#commercial-boundaries)
describes the additional validation required for a deployment decision.

The standalone Dense path accepts
one `sc.input` of type `vec<rate,N>`, constants for the weight matrix, leak and
gain, one `sc.dense_forward` and one `sc.output` of its spikes. The graph path
covers composed Dense layers, including live weight, leak and gain operands,
and other operations within their
[bounded equivalence domains](formal_equivalence.md#bounded-user-ir-equivalence).

| Member | Content |
| --- | --- |
| `design.sc`, `design.sv` | The IR text exactly as given, and the SystemVerilog the installed engine emits from it. |
| `design.guarantees.json`, `.txt` | The guarantee summary of §3.5. |
| `parameters.json` | The Dense geometry, fixed-point formats and seeds, or the admitted graph's ordered port layouts, operation parameters, constants, delay offsets and seeds. |
| `cosim/` | The stimulus, the Python bit-true reference trace, the Icarus Verilog trace, the testbench and the verdict. The standalone Dense path includes the exact Icarus primitive files in `primitives/` and the compilation order under `replay` in the verdict. The admitted graph path retains `simulation.sv` and records its testbench top and compilation order in `replay`. A checked graph can reproduce an expected early termination from those files. |
| `formal/` | The applicable committed SymbiYosys library jobs with verdict, mode, depth, engine, assumptions and source digests. The declared inputs retain their source layout under `replay/` and the verifier checks their paths and digests against the manifest. Passing top-level graph checks include the generated job and all its inputs. For each retained job, verification compares the reported mode, depth and engine with the job settings. Unavailable jobs include their reasons. |
| `synthesis/` | The Yosys report, plus out-of-context place and route and the estimate comparison when the selected target and tools support it. |
| `tools.json`, `source.json` | Versions of Icarus Verilog, Yosys, SymbiYosys, the SMT solvers, Python, the package and the engine; the package version and, from a Git checkout, the commit and whether the tree is dirty. |
| `evidence.json`, `evidence.txt` | The verdicts and the boundary statement. |
| `manifest.json` | Every other member with its SHA-256 and size, and the content digest of that list computed by `safety_cert.evidence.EvidenceBag`. |

The synthesis summary records whether the router completed separately from
the resource and timing verdict. When iCE40 packing shows that the core
exceeds the UP5K device capacity, the packet keeps the packed result and
records that no completed route was established. Verification checks the
completion claim against the retained report.

Use `--target ecp5 --clock-mhz 12` to include the ECP5 route in a packet.
The exporter routes the core on `LFE5U-25F-CABGA381-6` in nextpnr's pinless
out-of-context mode. It records the exact input to Yosys in `synthesis/target.sv`
and reports actual packed cells, registers, memory and DSP use. The internal
clock result is compared with the requested constraint. When the graph and
tool versions match the calibration, the packet compares packed resources
against its bounds. The calibration's timing bound describes its registered
measurement harness. The ECP5 packet reports the pinless core's timing separately.

Select `--target zynq7:xc7z020clg400-1` or
`--target zynq-ultrascale-plus:ZU3EG` for the two device-specific Vivado
flows. The packet retains `synthesis/target.sv`, `synthesis/route.tcl` and
the vendor's synthesis utilisation, routed utilisation, route status and
internal setup measurements. Vivado can complete synthesis while routing
fails or times out. The two stages retain their own outcomes. The internal
setup verdict uses the requested clock constraint. Available calibrated
resource bounds apply to their named part and Vivado version. The
calibration's timing bound describes its separate measurement harness.

The reference in `sc_neurocore.safety_cert.dense_cosim` models the emitted
`sc_dense_matrix_layer` cycle by cycle from the RTL and emitter sources it
cites: input encoder `i` is seeded with `INPUT_SEED_BASE + 7 i` and weight
encoder `(j, i)` with `WEIGHT_SEED_BASE + 13 N j + 13 i` (16-bit); a probability
word at or below zero never fires, a word at or above one fires on every LFSR
state but `0xFFFF`, and any other word becomes bits `[F +: 16]` of
`word * 65535`; the current is `y_min + (y_max - y_min) * count / N`, divided
toward zero; the neuron is `sc_lif_neuron` with threshold 256 and no refractory
period. The standalone packet compares the spikes, each membrane word and
the controller's `running` and `run_done` after each edge.

For graphs containing admitted Dense layers, encoders, refractory LIF, DCLS, bit
observations, arithmetic, typed words, register transactions, runtime checks
or Q8.16 kernels with constant operands, the Python reference evaluates each operation from its
declared operands. Each Dense layer has its own encoder and membrane state.
The packet records its operand bindings and geometry. The testbench compares
every visible output word after each rising edge, including the first two
reset cycles. `parameters.json` defines the port order used by the trace arrays.
A recorded stimulus seed makes the sampled inputs repeatable. The default
bounded proof depth reaches the first observable output. Pass
`--equivalence-depth` for a deeper proof. A cycle mismatch or a bounded
counterexample causes the graph exporter to refuse the packet. A legal encoder
seed outside the formal envelope can still be co-simulated. The packet records
the exact traces and source digests and reports bounded equivalence as unavailable.
An explicit `--equivalence-depth` request for such a graph fails.

For bit operations the packet records the physical width and the temporal
window where present. Packed popcount and decode operate on the current
bits. Temporal observations sample before the rising edge and hold the last
completed window's result until the next window completes. Reset clears the
partial and committed counts. Decode scales the count to Q8.8 and truncates
by the total number of observations in the window.

Arithmetic packets cover `sc.scale`, `sc.offset`, `sc.div_const` and `sc.reduce`.
Coefficients are encoded in Q8.8 with truncation toward zero. Scale uses an
arithmetic right shift to drop eight fractional bits, and offset adds the
encoded coefficient to the input word. Constant division uses the full unsigned
input word. Packed reductions interpret each lane's declared signedness. The
maximum compares full-width lanes, and the sum adds all lanes. The packet
compares the low 64 bits of each result and records the operand layouts.

A typed word record retains the opcode, result type and literal attributes.
The references check modular arithmetic, signed division and comparison,
physical shift counts, explicit rounding and width changes. Register records
give the reset constant, next word and optional Boolean enable in that order.
The simulation evaluates every next word from the same pre-edge state and
compares outputs after all enabled stores have committed. A word delay
samples on the same edge with a zero reset word.

A runtime-check packet compares the normal process exit or the first expected
failure. The reference evaluates each Boolean condition and its optional
enable before the rising edge and after the registered updates. A failure
must match the expected cycle, phase and error category. The packet retains
all eligible checks at that phase, the categories Icarus reported and the
words from completed cycles. A discrepancy refuses export.

The boundary statement says what the packet establishes: the exact artefacts,
bit-exact agreement of the emitted top level with the reference over the
recorded stimulus and cycles, and each formal verdict within its harness.
A passing bounded job checks through its stated depth. A passing induction job
establishes its specific harness properties for arbitrary cycle counts under
its recorded assumptions. For admitted graphs the top-level proof and the
co-simulation are each reported with their own bounds. A passing graph proof
retains the exact SymbiYosys job, miter, DUT and reference inputs for replay.
The verifier checks those source digests against the accompanying graph
simulation and reference. The verifier derives the co-simulation verdict
from the retained stimulus, reference trace and RTL trace, then checks the
first difference and both summaries. For graphs with runtime checks it verifies the expected and
observed termination and the count of completed cycles. The simulated
graph source is bound to the manifest.

The verifier compares the published library job records, co-simulation-only
boundaries and top-level proof result with their retained formal reports.
Completed library jobs are also checked against the recorded SymbiYosys
log. A result of `PASS` requires a passing solver outcome and a successful
process exit.

The packet gives synthesis and optional routing
estimates for its named tools and targets. Stochastic error bounds, physical
power, timing and hardware measurements remain separate. Verify provenance by
comparing the reported `manifest_sha256` with an independently held digest.

For a retained job, SC-NeuroCore counts both the common engines and those
selected by its mode. Exactly one engine must be active. For example, a
`prove` job may use `[engines prove]` while `[engines cover]` describes a
different run. The job retains inline comments on options, engines and source
paths. The recorded settings and paths contain their values without comments.
If a bounded or induction job omits `depth`, the report records the SymbiYosys
default of 20. A liveness job without a depth records zero, indicating that it
has no bound.
Replay requires a static SymbiYosys job. Jobs that embed Python to generate
their configuration cannot be retained or verified as replay evidence.

Completed iCE40 routing packets retain the target RTL, the three synthesis and
merge scripts, the original mapped harness netlist and the raw nextpnr report.
The verifier checks the recipe and ties the raw timing and usage fields to the
recorded route. The resource evidence concerns the out-of-context UP5K SG48 flow.
ECP5 packets with complete measurements retain the target RTL, synthesis
script, mapped netlist and raw report. The verifier checks packed counts,
part capacities and clock values against the recorded LFE5U-25F route.

Completed Zynq packets record the Vivado batch invocation and bind the
retained RTL, Tcl and five original reports. The verifier checks the part,
tool version, packed resource counts and internal setup measurements against
the recorded route. If Vivado completes synthesis only, the packet still
retains the available synthesis evidence.

The verifier checks the recorded clock, verdict and estimate comparison
against the retained route report. The corresponding statements in
`evidence.json` and `evidence.txt` must agree with the synthesis record.
Older packets with a report but no replay recipe still verify against that
report. A packet without a route cannot claim that routing ran.

The two guarantee sections in `evidence.txt` must match the ordered
`establishes` and `does_not_establish` lists in `evidence.json`. Moving a
claim or limitation to a different section invalidates the text report.

Only a formal job that ran with verdict `PASS` is listed as established. A job
that did not run, or ran with any other verdict (`FAIL`, `TIMEOUT`, `UNKNOWN`,
`ERROR`), is listed under what the packet does not establish, and so is a job
whose `hdl/<module>.v` differs from the packaged primitive the co-simulation
used. `source.json` is read before any member is written, so a packet written
inside the checkout does not mark it dirty.

`verify_evidence_packet(DIR)` re-reads and re-hashes every member and refuses a
missing member, an extra file, a directory that holds no member, an entry that
is not a regular file (such as a FIFO, which is never opened), an altered
member, a symbolic link and a manifest whose digest does not match its list.
Verification covers packet membership and byte integrity. The export records
its proof transform history in the guarantee summary. The Python API is
`sc_neurocore.safety_cert.evidence_packet` (`export_evidence_packet`,
`verify_evidence_packet`) and `sc_neurocore.safety_cert.dense_cosim`
(`parse_dense_design`, `reference_trace`, `run_rtl`, `cosimulate`). The
toolchain runs a packet records are in
`sc_neurocore.safety_cert.evidence_toolchain` (`run_formal_job`,
`synthesize`, `place_and_route`, `tool_versions`, `source_identity`); the
packet module re-exports them as the same objects.

### 3.7 One-Command Hardware Path of a Catalogue Model

`sc-neurocore hardware-path MODEL -o DIR` runs one catalogue model from its
canonical schema to synthesis; the Python API is
`sc_neurocore.studio.hardware_path.run_hardware_path(model_name, *, out_dir,
q_format=None, integrator=None, function_lowering="v2", params=None, dt=None,
current=10.0, n_steps=128, target="ecp5", module_name=None)`.
Set `function_lowering="lut-v1"` for lookup tables. Both the RTL and its
reference kernel use the selected method. The request, compile trace and
numeric contract record it so that a run can be repeated. A catalogue
model's name alone does not establish that its RTL matches a formal job.

The command composes the Studio
functions that already exist, in this order, and each stage refuses with a
`HardwarePathRefusal(stage, code, message)` naming the model, parameter, tool
or operation:

| Stage | Composed function | Refusal codes |
| --- | --- | --- |
| `output` | — | `output-not-empty`, `output-not-directory`, `output-is-symlink` (nothing is written) |
| `capabilities` | `studio.model_capabilities.model_capabilities` | `unknown-model`, `compile-refused`, `cosimulate-refused`, `synthesise-refused` (with the matrix's reason, including a missing `gcc`, `iverilog`, `vvp` or Yosys), `unknown-target`, `integrator-not-declared`, `integrator-not-cosimulated`, `q-format-not-offered`, `combination-not-mirrored` |
| `configuration` | `studio.model_compile_configuration.resolve_model_compile_configuration`, `studio.compile_traceability.build_model_compile_traceability` | `configuration-refused` (unknown parameter, unsupported function choice, invalid step, a value the format cannot hold) |
| `cosimulation` | `studio.model_cosim.run_model_cosim` | `cosim-refused` (current outside the format, step count), `cosim-failed` (a tool fails), `cosim-not-bit-exact` |
| `guarantees` | `compiler.guarantee_summary.GUARANTEE_CLASSES`, the formal inventory, `studio.readiness_seal.sealed_detail` | — |
| `synthesis`, `place_and_route` | `studio.synthesis.run_synthesis_terminal` for `ice40`/`ecp5` with nextpnr installed, else `studio.synthesis.run_synthesis` | `terminal-refused`, `synthesis-failed`, `place-and-route-failed` |

Compile, co-simulation and synthesis are mandatory, so a host without the
co-simulation tools or Yosys is refused at the capability gate rather than
given a partial path. Place and route is optional: for `gowin` and `xilinx`,
or when the target's nextpnr is not installed, it is recorded as not run with
the reason. A co-simulation that is not bit-exact writes `cosim/report.json`
and stops: RTL that disagrees with its reference is never synthesised. The
place-and-route terminal checks the co-simulation evidence itself, and the
Yosys-only stage repeats the bit-exact check before it runs.

The output directory holds `rtl/MODULE.v`, `rtl/compile_traceability.json`,
`rtl/configuration.json`, `cosim/report.json` (`studio.cosim-parity.v1`) with
the C reference and testbench it compiled, `guarantees.json` and
`guarantees.txt`, `synthesis/report.json` (the Yosys result, or the
`studio.silicon-terminal.v1` report with `netlist.json` and the routed design),
and `hardware_path.json` with `hardware_path.txt`. The manifest records every
stage, the request, the SHA-256 and size of every other artefact, the tool
versions the composed functions report, the refusal if any, and the boundary
statement. A refused run writes the same manifest with status `refused` and
the artefacts written up to the refusal.

The guarantee summary (`sc-neurocore.studio.model-guarantee-summary.v1`) uses
the classes of §3.5:

| Aspect | Class |
| --- | --- |
| Co-simulation | `CO-SIMULATED ONLY`: bit-exact against the generated bit-true C kernel at this Q format for the recorded stimuli; the report's boundary statement and `not_covered` cases are quoted. |
| Formal | The model's job in `hdl/formal/catalogue/inventory.json`. `FORMAL` only when the job's RTL file holds exactly the bytes the catalogue emitter writes for this RTL (the compiler's text, terminated by one newline), where the function lowering named in the comment may differ, because a circuit that depends on it differs in its body; `PROVEN AT OTHER PARAMETERS` otherwise, with the job's module, profile and format beside this run's module, schema, format, integrator, step and overrides; `NONE` when the model has no job, the inventory is not installed, or the job's RTL file is missing. No job is run. |

The summary also carries the model's verified readiness labels from the
sealed `verified_readiness.json`; an installation without the seal records
`unsealed` with the reason.

The boundary statement identifies the exact RTL bytes and their bit-exact
agreement with the generated C kernel at the chosen format for the recorded
stimuli. When a catalogue job matches, it reports any difference in the
header's function choice. It records synthesis and any placement and routing
of the emitted RTL, with the tools' estimates of resource counts and maximum
frequency. It makes no claim about floating-point equivalence, untested
stimuli or cases the report excludes. The formal result covers only bounded
safety on the job's own RTL. The statement distinguishes a route that ran
from one that did not. No run measures hardware behaviour, timing, power
or resource use on a device.

`supported_models()` gives, for every catalogue model, the model-level verdict
(it compiles and a bit-true C kernel mirrors at least one integrator and
format) and the verdict on this host, each with the refusing operation and its
reason, derived from the capability matrix. `tools/hardware_path_support.py
--write` renders the model-level verdicts into the
[supported-set table](../_generated/hardware_path_support.md), and a test fails
when that file is not the current derivation.

### 3.8 One-Command Hardware Path of an Authored Equation

Supply the ordered model declaration as JSON. This example uses Euler
integration and resets the membrane at the threshold.

```json
{
  "equations": [{"name": "v", "expression": "I - 0.5 * v"}],
  "dt": {"value": 0.5},
  "threshold": "v >= 1",
  "reset": [{"name": "v", "expression": "0"}]
}
```

```sh
sc-neurocore hardware-path --equation model.json -o build/lif \
  --q-format Q8.8 --target ice40 --current 1 --steps 8
```

The Python entry point is
`sc_neurocore.studio.equation_hardware_path.run_equation_hardware_path(model, out_dir=...)`
with an `AuthoredEquationModel` from `sc_neurocore.studio.equation_ir_schema`.
The authored declaration supplies the integration method, timestep and
parameters. The selected signed word must be 8, 16 or 32 bits and its
numeric contract must admit both RTL and a generated C mirror. Refusals
identify the unsupported input or the failing stage.

The output records the exact source, fixed-point configuration, RTL,
C reference, requested and stress traces, guarantee summary and synthesis
report. Synthesis starts only after both traces agree. Where available,
nextpnr runs for iCE40 and ECP5 using the digest-bound compile and parity
records. The guarantee covers the recorded fixed-point comparisons.
Board measurements and formal proofs have their own evidence.

## Stochastic dot-product design space

`sc_neurocore.safety_cert.stochastic_sweep.sweep_stochastic_dot_product`
measures a normalised unipolar dot product
implemented as native SC-IR encoders, ANDs and temporal popcounts. It keeps
the operands fixed over a window and resets between workload vectors. Each
reported output uses the second committed popcount, which contains exactly
one window of post-reset registered bits. The latency objective therefore
includes two windows after reset. Input and weight rows contain raw Q8.8
words in [0, 256], and a weight row defines one output.

The error budget compares the actual AND density with the product of the
requested probabilities. It decomposes signed error into the effect of the
observed marginal densities, the covariance contribution from the two
bitstreams, and any disagreement of the AND output with their intersection.
It reports signed operand bias and stochastic correlation coefficient
alongside these terms. The empirical bias limit applies to the absolute
mean over seed draws for each workload row and operand. For a two-row
workload, biases of −0.25 and +0.25 average to zero across rows. Both exceed
a limit of 0.125. The representative compiler guarantee report associates
each stochastic AND with this empirical budget and retains the original
formal scope.

The optional `phase-spaced` policy draws one uniformly selected phase on the
16-bit encoder orbit. Consecutive input and weight encoders are initialised
at intervals of the integer quotient of 65,535 and the encoder count.
A fixed offset links each input encoder to its matching weight encoder.
Separate seeding draws the encoder states independently. Shared seeding
uses the same state for the input and weight of a term.

For each product and input case, the report gives an exact rational signed
mean error under the declared recurrence and policy. As the full orbit
visits each nonzero state once, separate seeds give the product of the two
threshold densities. Shared and phase-spaced seeds give the simultaneous
threshold count at the declared lag. A uniform base phase stays uniform
after any fixed advance, so the expectation applies at every window length.
The empirical intervals describe measured error over seed draws, including
absolute error and classification metrics. The exact signed expectation
does not bound individual windows or confer a formal RTL guarantee.

The confidence intervals are two-sided Hoeffding intervals for a fixed
workload under independent draws of its uniform base-seed schedule. Each trial
contributes one statistic. Bits within the LFSR stream are dependent and do
not increase the sample count. Intervals apply per reported statistic for
the sampled workload and seed policy. They make no claim across all input
vectors or across all reported intervals jointly.

A `DotProductWorkload` can also declare one expected class index per input.
The sum of committed hardware popcounts for each output is its integer
score. The classifier selects the lowest output index among tied maxima.
The report includes the per-draw scores, predictions, tie cases and
accuracy, alongside a baseline calculated with exact products of the input
and weight words before stochastic encoding. `SweepConfig.minimum_accuracy`
compares the requested floor with the seed-mean accuracy interval. The
interval conditions on the supplied labelled inputs and sampled seed policy.

The sweep routes the first draw of every length and seed policy using the
same FPGA route evaluator as `resource-check`. The compact RTL accepts raw
Q8.8 operands [0, 256] through nine-bit ports. It sums the product counts
and exposes one raw score per output with enough bits to represent
fan-in times window length. The port list, emitted sources and hashes
are retained in the route record. Icarus checks every compact score
against the diagnostic RTL on the same edge, including reset and warm-up.
Dynamic power is estimated from the compact RTL VCD at the chosen voltage,
process assumption and clock.
The estimate includes activity during reset and warm-up. The energy
objective scales that rate to one window. Feasible points satisfy the
representative route and the empirical encoder bias limit. The Pareto
front minimises the upper mean absolute dot error, post-reset latency
and modelled window energy. With labels, it also minimises the upper
classification error independently of numerical error. Hardware power
measurement requires a board.
See the [sweep command](cli.md#stochastic-design-space-sweep).

With `SweepConfig.binary_baseline`, the native compiler emits a parallel
integer dot product with registered operands, balanced addition and
registered scores. Both designs take the supplied weights as runtime operands. The baseline multiplies
unsigned raw Q8.8 words at full precision, adds into an accumulator wide
enough for the entire fan-in and returns a score with 16 fractional bits
on the second rising edge after reset. The two stages give the router
an internal register-to-register path. Icarus checks the reference
on every edge and the exact integer scores at each output.

The baseline is an explicit reference design outside the stochastic
Pareto front. Both routes expose score ports. The diagnostic graph observes
encoder and product errors during simulation. The route records describe
the two score implementations.
Each VCD covers its own execution and reset duration. The estimates
require a common on-board harness and instrument for a physical
energy comparison.

### Common instrument interface

`SweepConfig.measurement_harness` includes standalone RTL and a replay
testbench for each core in the comparison. Each wrapper uses a common
clock, active-low reset and nine external signals. Keep the alternative
designs in separate synthesis units because they share a top module name.

- With `busy` low, present one `serial_in` bit per rising edge with
  `load` asserted. Pack raw nine-bit operands with lane zero least
  significant. Shift the whole frame most-significant bit first. The
  operands are the inputs followed by the row-major weights.
- Pulse `start` once the full frame has been loaded. Short frames do not
  start. The wrapper holds the operands and ignores load, start and read
  while busy.
- High `busy` defines the measured execution window. It starts at accepted
  start and falls when the score is captured, one edge after the core's
  latency. `done` pulses on that capture edge. Read the result while idle,
  sampling `serial_out` before each rising edge with `read` asserted.
- Result words keep lane zero least significant and use the same width
  for both cores. Binary scores retain 16 fractional bits. Stochastic
  scores are raw counts zero-extended to the common width.

The generated testbench checks the score words, edge count, incomplete
frames and isolation of the load and read controls during computation.
It runs on the exact emitted RTL. An instrument must separately establish
board voltage, current, trigger alignment and measurement uncertainty.

### Reduce repeated rail captures

Capture voltage, current and the digital `busy` signal on the same time
base. Export a UTF-8 CSV with the header `time_s,voltage_v,current_a,busy`.
Use strictly increasing seconds, non-negative volts and amperes, and
`0` or `1` for busy. Each repeat starts and ends idle, with enough
pre-trigger and post-trigger samples to cover the declared timing error.
Run each workload row once, in order, in each repeat.

```sh
sc-neurocore evidence-packet reduce-power sweep.json capture.json --point 0 -o energy.json
```

The capture manifest uses the schema `sc-neurocore.power-capture/v1`.
Set these fields before reduction.

| Field | Value |
|---|---|
| `schema` | `sc-neurocore.power-capture/v1` |
| `sweep_sha256` | SHA-256 of the original sweep JSON bytes |
| `source_kind` | `instrument` for an acquisition or `synthetic` for a generated test waveform |
| `board_id`, `rail_id`, `instrument_id` | Board, measured rail and acquisition identifiers |
| `calibration_reference` | Reference to the applied calibration and its uncertainty record |
| `clock_hz`, `max_sample_gap_s` | Capture clock in hertz and largest allowed sample interval in seconds |
| `voltage_error_v`, `current_error_a`, `trigger_error_s` | Absolute error limits in volts, amperes and seconds |
| `binary`, `stochastic` | At least two repeat objects per design. Each object has the relative CSV `path`, a unique `capture_id`, the CSV `sha256` and the corresponding wrapper `rtl_sha256`. |

Use the same board, rail, instrument, clock and calibration for both
alternatives. The reducer checks the supplied hashes, transaction counts
and cycle durations. Each `instrument` repeat must also contain a
`readback` object with exactly the following seven fields.

| Field | Value |
|---|---|
| `schema` | `sc-neurocore.serial-readback/v1` |
| `capture_id`, `rail_sha256`, `rtl_sha256` | The containing repeat's capture ID, CSV SHA-256 and wrapper RTL SHA-256 |
| `program_image_sha256` | Lowercase SHA-256 of the image used to program the board, shared by every repetition of this design |
| `operand_words` | One array of observed unsigned words per transaction. List input lanes first, then weight lanes in row-major order. |
| `score_words` | One array of observed result words per transaction, in result lane order. Record each word as an unsigned integer. |

Record the serial inputs and outputs of the same acquisition as the rail
CSV. Decode words in lane order, starting with the least-significant lane
of the frame. Keep transaction order in both arrays. The reducer compares
the words with the sweep's compiled operands and co-simulated scores and
reports the readback digest, programming image digest and verified
transaction count. Distinct wrapper RTL digests must use distinct
programming-image digests. The operator's acquisition record establishes the
connection to the physical board, programming image and calibration.

The output gives per-transaction joules, per-repeat and across-repeat
means, and the binary-minus-stochastic interval. The nominal integral
uses the midpoints of the sampled busy transitions and linear interpolation
of sample power. The bounds incorporate the declared channel errors and
the full transition brackets under that interpolation model. They do not
capture unknown between-sample excursions or establish a statistical
confidence level.

Results cover gross energy on the declared rail while busy. This includes
the rail's idle contribution during execution and excludes serial load and
read. Synthetic traces are useful for validating reduction and carry no
physical energy claim.

### Find the rail-energy frontier

Use the same binary reference captures, board, measured rail, clock,
instrument, calibration and declared error limits for the complete campaign.
For instrument evidence, reuse the same binary serial readback records.
Across the campaign, a programming image digest may be reused only for
the same wrapper RTL digest.
Collect each passing stochastic point with its exact wrapped RTL and unique
acquisition identifiers. The campaign maps zero-based point indices to
capture manifests, relative to the campaign file.

```json
{
  "schema": "sc-neurocore.power-campaign/v1",
  "sweep_sha256": "<SHA-256 of the exact sweep JSON>",
  "captures": {
    "0": "length-8/captures.json",
    "1": "length-16/captures.json"
  }
}
```

```sh
sc-neurocore evidence-packet power-frontier sweep.json campaign.json -o frontier.json
```

For each passing point, the command combines the bounded gross rail energy
with the busy cycles and the dot error of the representative seed tuple
implemented by that wrapper. With labels, it also compares classification
error for the same trial. The scores come from bit-true co-simulation.
The compiler's seed-mean estimates remain in the original sweep.

A point dominates another when its energy upper bound is at or below the
other's lower bound and its cycle and error objectives are at least as good,
with a strict improvement in at least one objective. Overlapping energy
intervals leave the ordering unresolved. The report keeps the measured-rail
scope and labels the source as instrument or synthetic. The fixed-point
energy is a separate reference.

## 4. Python API

### 4.1 Equation Compiler

```python
from sc_neurocore.neurons.equation_builder import from_equations
from sc_neurocore.compiler.equation_compiler import compile_to_verilog

neuron = from_equations(
    "dv/dt = -(v - E_L)/tau_m + I/C",
    threshold="v > -50",
    reset="v = -65",
    params=dict(E_L=-65, tau_m=10, C=1),
    init=dict(v=-65),
)

verilog = compile_to_verilog(
    neuron,
    module_name="sc_lif",
    data_width=16,
    fraction=8,
)
```

In equation expressions, `min` and `max` take at least two positional
arguments, `abs` takes one and `clip` takes three. For example,
`min(v, max())` fails at the inner call with
`Function max takes at least 2 argument(s), got 0`. Studio returns HTTP 422
with that reason before creating a compile job. The random draws `rand()`
and `randn()` remain valid without arguments.

Compiled equations operate on scalar values. Use the state name `v`
directly, since indexing (`v[0]`) and slicing (`v[1:2]`) require a sequence.
Studio rejects these expressions and unsupported powers such as `v ** 9`
with HTTP 422 before creating a job. To compile general powers in a
fixed-point target, select `function_lowering="v2"` in the Python API.
Boolean and nonfinite exponents remain invalid.

Use ordered comparisons (`<`, `<=`, `>`, `>=`) in compiled equations.
A chain such as `0 < v < 1` works across the fixed-point and C++ emitters.
RTL, native equation IR and bit-true C and Rust also accept `and` and `or`
between comparisons. The C++ expression emitter does not support these joins.
Python can return a numeric operand from `v or 1`, so compiling that expression
as a one-bit condition would change its value.

Studio returns HTTP 422 before queuing RTL for `==`, `!=`, `not`, numeric
operands of `and` or `or`, and list or tuple expressions. A literal used as
a scalar must be numeric and real. For example, `v > 1j` is rejected because
replacing the imaginary constant with zero would change the comparison.

For Euler equations, `equation_to_fpga(*equations)` returns the Python model
and registered Verilog in one call. Its default `v2` matches
`compile_to_verilog` and the CLI; pass `function_lowering="lut-v1"` for the
smaller circuit with fixed tables, which was the default before 5.0.0. The
[worked example](../tutorials/33_equation_to_verilog.md#choose-the-function-arithmetic)
compares output codes for the two modes.

Studio's `POST /api/compile` uses `v2`, so equations, thresholds and resets may
call `arctan`, `softplus` or `atan2`. For the fixed tables in Studio, send an
Equation IR model with `"profile": {"function_lowering": "lut-v1"}` to
`POST /api/ir/build`, then pass the returned `ir_text` to `POST /api/ir/emit-sv`.

The stable facade exposes two forms:

| Function | State ownership | Intended consumer |
| --- | --- | --- |
| `compile_to_verilog` | Internal registers and clocked commit logic | Direct/AER instances and standalone modules. |
| `compile_to_datapath` | State and selected parameters on ports | Folded populations with scheduler-owned BRAM state. |

#### Ports for a wrapper

A registered module has the active-low reset `rst_n`, and the parameters of the
model are Verilog parameters. A generated wrapper needs more: an active-high
reset, an enable, and inputs for the parameters that software sets. Ask for them
with `control_ports=True` and `param_ports`:

```python
from sc_neurocore.compiler.neuron_ports import neuron_ports

wrapped = compile_to_verilog(
    neuron, module_name="sc_lif", control_ports=True, param_ports=("E_L",)
)
ports = neuron_ports(neuron, param_ports=("E_L",))
print(ports.states, dict(ports.parameters))  # ('v',) {'P_E_L': 48896}
```

| Port | Direction | Meaning |
| --- | --- | --- |
| `clk` | input | One step per rising edge while `en` is high. |
| `rst` | input | Active high. The state returns to its initial value at once, without a clock. |
| `en` | input | While low, a clock keeps the state and ends a spike pulse. |
| `P_<NAME>` | input | One signed word for each name in `param_ports`. The other parameters stay Verilog parameters. |
| `I_t` | input | Signed input current. |
| `spike_out` | output | High for one clock after a step that fires. |
| `<state>_out` | output | Each state after the step. |

`neuron_ports` lists the states and the parameter inputs with the words that
encode the values of the model, for example to reset the registers of a bus.
Both forms compute the same: `tests/test_neuron_ports.py` runs them side by side
in Icarus Verilog, with idle clocks between the steps. A name that is not a
parameter of the model is refused. The generated testbench and the
adaptive-precision pair drive `rst_n`, so they use the standalone form.

A standalone module steps on every clock. `clock_enable=True` adds the input `en`
beside `rst_n`: a clock without it changes no register, so the outputs of a step,
the spike among them, stay until the next one. The network compiler uses this form
for its neurons, whose spikes other neurons read in the next step.

The CLI option `--param-ports gain` and the Python argument
`param_ports=("gain",)` make `gain` a runtime input. Its declared default
must fit the word for register initialisation. A divisor that reads the port
uses the supplied word even when the default would yield a zero divisor.
The wrapper must ensure the encoded denominator remains nonzero at each step.

Both forms call the same `_verilog_neuron_core` arithmetic builder. Registered
modules may insert multiply pipeline registers. Folded processing elements are
combinational and expose an `rng_sample` input for stochastic models.

Both Verilog forms and the bit-true C and Rust kernel generators reject
a divisor proven to encode zero before emitting source. The diagnostic
identifies the equation or event, the divisor and the fixed-point format.
Studio returns HTTP 422 with this diagnostic before creating a compile job.
For example, a parameter set to 0.001 rounds to zero in Q8.8. Writing
`v / 0.001` directly takes a different path because a numeric literal on
the right of `/` uses reciprocal multiplication.
An expression divisor uses a double-width intermediate and retains the
rounding and narrowing of each product in that expression.
For example, the numeric contract rejects `I / (pi - 3.14)` in Q8.8
because both terms encode as 804. Q16.16 keeps them distinct. A model
parameter or state named `pi` takes precedence over the built-in constant.
The contract uses the parameter value and leaves a live state for runtime
evaluation.

With `function_lowering="v2"`, the direct RTL and bit-true generators
also check fixed power expressions. For example, `I / (16 ** -3)` has
a denominator of 1/4096, which rounds to zero in Q8.8. If the base or
exponent comes from a datapath port, the caller must ensure that the
actual denominator stays nonzero after quantisation.

For fixed function arguments, the numeric report and direct generators
evaluate the selected table or arithmetic unit before allowing division.
For example, the first positive inputs of the `lut-v1` sine and hyperbolic
tangent tables can still select the zero entry. Check the denominator
after quantisation when supplying live arguments.

Root divisors use the selected implementation. At Q8.8 with `g = 1/64`,
the `lut-v1` square-root table returns zero for `sqrt(g)`. With `v2`,
`sqrt(g)` survives, but `sqrt(g*g)` receives zero because the product
rounds to zero first. The same input rounding applies to cube roots.

A real-domain error such as `sqrt(-1)` has no finite real value to round.
Inspect `function_calls` for excluded argument codes. A call with
`domain_cardinality = 0` has no valid input in its reported range, even
when the fixed-point format can store all authored operands.
A fixed denominator that evaluates to the hardware zero sentinel still
blocks emission. For example, `I / sqrt(-1)` sets `representable` to
`false` and explains the zero in `refusal` without inventing a rounded
real quantity. In `I / (sqrt(-1) + 1)` the hardware denominator is one.
The domain error remains visible in the call report.

Studio also returns HTTP 422 before queuing RTL when a literal reciprocal
overflows, a modulo period cannot be encoded, or a floor division cannot
be lowered to a shift. Use a finite positive literal for `%` that fits
the format and rounds to a nonzero word. Use a positive integer literal
that fits the format and is a power of two for `//`. A parameter or state
variable cannot replace either literal.

A parameter streamed through a folded input port can differ from its
declared default. The caller must exclude zero divisors for live inputs,
including those ports. Native equation IR additionally requires proof
that the selected branch excludes zero. For example, use
`1 / I if I < 0 or I > 0 else 0` to return zero at zero input. The
comparison operators supported here are `<`, `<=`, `>` and `>=`.
When this proof fails,
`POST /api/ir/build` returns HTTP 422 with `invalid_input` at the
`lowering` stage. The completed job receipt records the check. Direct
requests to `/api/compile` and `/api/ir/emit-sv-direct` reject a known
zero denominator before admitting a job.

For `exprel` divisors, the native graph uses the encoded lookup cells
in `lut-v1` and the integer program in structured Q8.8. For example,
`compile_to_ir` accepts Wang–Buzsáki in both modes at Q8.8.
Hodgkin–Huxley and Connor–Stevens require more fractional bits because
`dt/6` rounds to zero. In Wong–Wang, `dt` itself rounds to zero and
`a=270` exceeds the signed range. All four equations compile in both
modes at Q16.16. After proving the divisor stays nonzero, check the
model trajectory against a reference. See the
[function-domain proofs](../guides/function_call_domains.md#fourth-powers-in-connorstevens).

For Poisson and escape-rate detection, the registered module and generated
C and Rust kernels start from the same 16-bit seed. Reset restores
`threshold_lfsr` to the initial seed (zero selects `0xACE1`). Each logical
step shifts right eight times, feeding the XOR of bits 0, 2, 3 and 5 into
bit 15. The resulting sample visits all 65,535 nonzero words before repeating.

The trial uses the candidate before reset. For Poisson it evaluates the
probability expression directly. For escape rate it evaluates
`1 - exp(-rate * dt)`. After narrowing to the signed word, a probability
code `P` with `f` fractional bits fires when
`sample * 2**f <= 65535 * P`. Codes at or below zero never fire and codes
at or above one always fire. The stream advances in both cases. Expression
draws keep their independent Philox counter. Selecting
`threshold_rng="philox"` uses a reserved Philox site for the trial instead.

Both emitters require `signed=True`. The former unsigned option mixed signed
ports and expression arithmetic with unsigned next-state clamps; it now fails
closed rather than attaching an invalid unsigned fixed-point contract to RTL.

#### Supported Functions

| Category | Functions |
|----------|-----------|
| Transcendental | `exp`, `log`, `sqrt`, `tanh`, `cosh`, `exprel`, `sigmoid`/`expit`, `sin`, `cos` |
| Stable activation, angle and discrete functions (v2 only) | `softplus(x)`, `atan2(y, x)`, `round(x)`, `heaviside(x, at_zero)` |
| Euclidean magnitude (v2 only) | `hypot(x, y)` |
| Reciprocal square root (v2 only) | `rsqrt(x)` |
| Arithmetic | `abs`, `clip(x, lo, hi)`, `max(a, b)`, `min(a, b)` |
| Polynomial | `x**2` through `x**8` |
| General power (v2 only in fixed targets) | `x**-3`, `x**1.5`, `x**y` |
| Operators | `+`, `-`, `*`, `/`, `%` by a finite positive numeric literal, unary `-` |
| Comparison | `>`, `>=`, `<`, `<=` |

`hypot` takes two finite real coordinates with compatible physical dimensions.
Strict-units models convert their display units to a common base unit; the
result preserves that dimension. The fixed-point unit returns the nearest code
of the Euclidean norm, saturated at the positive signed-word maximum, with a
declared error of at most half an output LSB against the clipped real norm.
It uses an integer restoring square root and does not overflow on two
most-negative input words. Source-bound native IR retains both operands and
the original unit metadata. Exponential Euler requires a provably nonzero
coordinate before differentiating a state-dependent norm; it refuses an
unproven origin rather than inventing a derivative there.

The portable C++ expression uses `std::hypot` when `math_ns="std"`;
the default HLS namespace maps to the documented
[`hls::hypot` math function](https://docs.amd.com/r/en-US/ug1399-vitis-hls/HLS-Math-Library).
C++ library lowering is separate from the exact fixed-point C/Rust/RTL unit.
Library availability does not attest a target-specific HLS synthesis result.

#### Candidate and previous-state expressions

Dynamics always read the committed state at the start of the integration step.
Threshold and reset expressions use a two-view namespace:

- an ordinary state name such as `theta` resolves to the integrated candidate;
- `theta_prev` resolves to the committed value at the start of the macro step.

The `<state>_prev` form is reserved for every declared state and cannot also be
used as a state, parameter, or constant name. It is useful when event semantics
depend on a candidate that is transformed before commit. A wrapped phase map,
for example, can test the unwrapped candidate without mistaking a backward wrap
for an upward event:

```python
candidate = (
    "theta_prev + dt * ((1.0 - cos(theta_prev)) + "
    "(1.0 + cos(theta_prev)) * gain * I)"
)
neuron = EquationNeuron(
    equations={
        "theta": (
            "(theta + dt * ((1.0 - cos(theta)) + "
            "(1.0 + cos(theta)) * gain * I)) % 6.283185307179586"
        )
    },
    parameters={"dt": 0.1, "gain": 1.0, "threshold": 3.141592653589793},
    state={"theta": 0.0},
    threshold=f"theta_prev < threshold <= ({candidate})",
    dt=1.0,
    method="map",
)
```

Chained comparisons retain Python ordering, so `a < b <= c` lowers as
`a < b && b <= c`. The generated Verilog and integer C/Rust kernels map every
`<state>_prev` read to the state register and every ordinary threshold/reset
state read to the candidate wire.

Modulo support is deliberately narrow. The divisor must be a finite positive
numeric literal that is representable in the selected Q format. Python uses a
floored remainder for a positive divisor, while Verilog, C, and Rust keep the
dividend's sign; all three generated backends therefore add one period when the
raw remainder is negative. Zero, negative, dynamic, non-finite, underflowed, and
out-of-range divisors fail compilation.

The whole-neuron bit-true C/Rust generator mirrors `method="euler"`, `"map"`,
`"rk4"`, `"exp_euler"` and `"gauss_seidel"`. It rejects other integrators rather
than attaching a bit-identity claim to a recurrence it does not lower. A name in
an equation, threshold, reset or graded value that is not a state, a parameter
or a constant of the neuron is refused by this generator and by the RTL compile;
`generate_bittrue_kernel`, which lowers bare derivatives, takes such a name as an
argument of the step.

The equation builder validates every equation, threshold, and reset expression
through an AST allowlist and runs the checked tree as a program of plain
function calls. No authored expression is passed to the interpreter's
`compile` or `eval`. The grammar is closed: arithmetic, comparison and choice;
names; calls of a function under a plain name; the attributes `real` and
`imag`; indexing; tuples and lists. Calling the result of an attribute, an
index or another call, and reading any other attribute, are refused: the
values an expression holds (array scalars, unit quantities, the supplied
functions) carry methods that write files and expose their classes.

Six focused responsibilities are split into sibling modules that
`EquationNeuron` composes: the reader of equation and reset texts
(`equation_text.py`), the AST gate (`equation_safety.py`), the translator
from a checked tree to a program (`equation_program.py`), the spelling of names
(`equation_names.py`), the numpy evaluation namespace with clipped `sigmoid`, `exprel`, and checked `sqrt`
(`equation_namespace.py`), and the strict pint-backed unit runtime
(`equation_units_runtime.py`). A program costs more per evaluation than
bytecode. `benchmarks/bench_equation_program.py` times fourteen expressions as
programs and as the same arithmetic written as Python functions; its committed
receipt `benchmarks/results/bench_equation_program.json`, recorded on a loaded
development host, puts a program at between 0.9 and 2.8 times the function,
and records the time of whole neuron steps for three configurations. The
interpreter path that programs replaced can no longer be measured; one
measurement made while both existed gave 1 % to 22 % more per neuron step.
The numerical results are identical.

A name may use letters of any alphabet. Python's grammar reads several
characters as one letter, for example the micro sign of most keyboards
(U+00B5) as the Greek mu (U+03BC). `EquationNeuron` keeps the names of
equations, parameters, constants, states and resets in the spelling that the
expressions read (`equation_names.py`), and refuses two names of one mapping
that are the same name in an expression. Hardware names are narrower: a
generated circuit takes ASCII letters, digits and underscores only.

`from_equations` reads each text whole or raises `EquationRefusal`. An
equation may continue on another line only inside parentheses, as in Python.
A second equation or a second reset for one variable is refused, and so is a
reset part that is no assignment, such as `w += 1`. `EquationNeuron` refuses
a reset of a name that is no state, and a name with two values: a parameter
or constant named as a state, a constant named as a parameter, and any of
them named `I`, which is the input current. A number assigned by a reset is
kept as the constant `<var>_reset_val`, a name that the caller cannot use
beside it.

Three rules bound what an accepted expression can request. An array function
of the equation namespace cannot be handed an output array: a positional
argument after its inputs must be the literal `None`. A tuple or list that
the expression built cannot be repeated or concatenated, however it is
wrapped: the operation itself refuses such an operand when the program runs.
An integer power longer than 4,096 bits is refused before it is computed,
wherever its base is itself a power or its exponent is anything but a
numeric literal. The last two bounds are applied to values, not to the shape of the
text, and only operations that could meet such a value carry the check.

The grammar bounds the form of an expression, not what its bindings allow. An
expression can call every bound function with positional arguments and index
every bound value. A function that a caller binds under its own name is called
as written, with whatever arguments the expression builds; the gate guards
the output position of the array functions of the equation namespace only. Each sibling owns its own test surface;
the combined focused verification gate is:

```bash
PYTHONPATH=src .venv/bin/python -m coverage run --rcfile=/dev/null \
    --source=src/sc_neurocore/neurons -m pytest \
    tests/test_equation_builder*.py \
    tests/test_equation_builder_adversarial*.py \
    tests/test_equation_units.py \
    tests/test_equation_builder_contracts.py \
    tests/test_exp_euler_golden.py \
    tests/test_edge_crossing_detection*.py \
    tests/test_universal_dsl*.py \
    tests/test_equation_namespace.py \
    tests/test_equation_names.py \
    tests/test_equation_text.py \
    tests/test_equation_safety_acceptance.py \
    tests/test_equation_safety_structure.py \
    tests/test_equation_safety_capabilities.py \
    tests/test_equation_safety_numeric_limits.py \
    tests/test_equation_program.py \
    tests/test_equation_evaluation.py \
    tests/test_equation_units_runtime.py -q
PYTHONPATH=src .venv/bin/python -m coverage report --rcfile=/dev/null \
    --include='src/sc_neurocore/neurons/equation_builder.py,src/sc_neurocore/neurons/equation_names.py,src/sc_neurocore/neurons/equation_namespace.py,src/sc_neurocore/neurons/equation_program.py,src/sc_neurocore/neurons/equation_safety.py,src/sc_neurocore/neurons/equation_text.py,src/sc_neurocore/neurons/equation_units_runtime.py' \
    --fail-under=100 -m
PYTHONPATH=src .venv/bin/python -m mypy --strict \
    src/sc_neurocore/neurons/equation_builder.py \
    src/sc_neurocore/neurons/equation_names.py \
    src/sc_neurocore/neurons/equation_text.py \
    src/sc_neurocore/neurons/equation_namespace.py \
    src/sc_neurocore/neurons/equation_program.py \
    src/sc_neurocore/neurons/equation_safety.py \
    src/sc_neurocore/neurons/equation_units_runtime.py \
    tests/test_equation_builder_contracts.py \
    tests/test_equation_names.py \
    tests/test_equation_text.py \
    tests/test_equation_namespace.py \
    tests/test_equation_safety_acceptance.py \
    tests/test_equation_safety_structure.py \
    tests/test_equation_safety_capabilities.py \
    tests/test_equation_safety_numeric_limits.py \
    tests/test_equation_units_runtime.py
```

### 4.2 MLIR Emitter

```python
from sc_neurocore.compiler import MLIREmitter, generate_mlir_bundle

emitter = MLIREmitter("sc_lfsr_pair")
lhs = emitter.emit_lfsr(8, 0x5A)
rhs = emitter.emit_lfsr(8, 0xC3)
emitter.emit_and(lhs, rhs)

bundle = generate_mlir_bundle(emitter, "build/mlir/sc_lfsr_pair")
print(bundle.mlir_path)
print(bundle.manifest_path)
```

The manifest records operation counts and whether the emitter found
`circt-opt`. This call writes the MLIR and manifest without running the tool.
If both files already match byte for byte, the emitter leaves them in place.
A request to run CIRCT always verifies and exports the module again.

Use a separate directory for each design. This example declares `sc_lfsr`
as an external module. To simulate or synthesize the exported Verilog,
supply its RTL with `WIDTH` and `SEED` parameters, `clk` and `rst` inputs,
and a one-bit `out` port. The XOR example in section 5.3 is self-contained.

Module names, instance names and parameter names follow the
[HDL identifier rules](hdl_gen.md). Each instance has its own parameter
bindings, so the emitter checks their names even when the module has
already been declared. If a name is rejected, the exporter leaves the
destination untouched. The emitter also rejects any operation it cannot
translate before writing a file. This keeps the operation counts in the
manifest consistent with the emitted graph.

### 4.3 Weight Quantiser

```python
import numpy as np

from sc_neurocore.compiler.quantizer import (
    PrecisionEnvelopeReport,
    PrecisionTrapReport,
    QFormatMixed,
    compile_dense_block_floating,
    compile_dense_mixed_precision,
    dequantize_weights,
    quantize_weights,
)

weights = np.array([[0.5, -0.3], [1.2, 0.0]], dtype=np.float64)

# Canonical fixed-point Q8.8 path: returns the integer tensor only.
q_weights = quantize_weights(weights, fmt="Q8.8", rounding="nearest")
restored = dequantize_weights(q_weights, fmt="Q8.8")

# Mixed hardware path: Q8.8 stored weights with Q16.16 accumulation metadata.
mixed = QFormatMixed()
q_mixed, tensor_scale = quantize_weights(weights, fmt=mixed)
restored_mixed = dequantize_weights(q_mixed, fmt=mixed, scale=tensor_scale)
```

`QFormatMixed` defaults to Q8.8 weights, a Q16.16 accumulator, nearest rounding,
and per-tensor scale maximisation.  Its accumulator format must be at least as
wide as the weight format, preserve the weight fractional precision, and cover
the full weight dynamic range.  The returned `tensor_scale` is deterministic
metadata for reconstructing values and for hardware emitters that need the
scale alongside compact stored weights.

Dense deployment can compile a two-dimensional weight matrix into the same
bit-true Q8.8-weight/Q16.16-accumulator contract used by the Rust and HDL
reference paths:

```python
inputs = np.array([0.75, -0.5])
compiled = compile_dense_mixed_precision(weights, fmt=QFormatMixed())
outputs_q1616, overflow = compiled.forward_with_overflow(inputs)
outputs = compiled.forward_float(inputs)
trap_report: PrecisionTrapReport = compiled.precision_trap_report(inputs)
envelope_report: PrecisionEnvelopeReport = compiled.precision_envelope_report(inputs)
manifest = compiled.manifest()
```

The mixed-dense HDL reference exposes the same lane-level overflow contract as
the Python `overflow` mask and Rust `overflow_count`: `overflow_vector[i]`
identifies output channel `i`, while the aggregate `overflow` line is asserted
when any lane saturates.

The block-floating dense HDL reference uses the same lane convention, with
`overflow_vector[i]` identifying the output channel that saturated after the
shared-exponent product shift and Q16.16 accumulation.
Both dense HDL references also export `abs_bounds_q1616[i]`, an unsigned
64-bit conservative absolute Q16.16 bound for output channel `i`.  This mirrors
Python `PrecisionEnvelopeReport.abs_bound_codes` and Rust
`MixedDenseResult.abs_bounds_q1616`, including cancellation cases where the
realised output is small but the absolute product envelope is large.

`PrecisionEnvelopeReport.manifest()` also exposes the signed fixed-point width
proof used by the Python and Rust deployment surfaces:

| Field | Meaning |
|-------|---------|
| `proof_kind` | Fixed string `signed_symmetric_fixed_point_width` for this contract. |
| `required_total_bits` | Sign bit plus the bit length required by the largest conservative absolute Q16.16 bound. |
| `required_integer_bits` | `required_total_bits - 16`, clamped to at least one signed integer bit for Q16.16 reporting. |
| `width_headroom_bits` | `32 - required_total_bits`; negative values mean Q16.16 saturation is required. |
| `saturation_required` | True when the conservative bound cannot fit in signed 32-bit Q16.16. |
| `static_overflow_proven_safe` | Alias of the conservative overflow proof used by safety-gate callers. |

These fields are static envelope claims over absolute product magnitudes.  They
do not rely on cancellation in the realised dot product, so a small output code
does not weaken the predeployment overflow proof.  The quantiser delegates
these manifest fields to
`sc_neurocore.compiler.static_analysis.prove_fixed_point_envelope()`, so the
standalone static-analysis API and dense deployment reports share one Python
proof authority.

### Live-Control Parameter Banks

The live-control schema decouples long-lived parameters from static logic
fabric. `ParameterBankSpec` describes writable Q-format or block-floating
entries in BRAM/distributed RAM, including byte span, entry addresses, and raw
encoded-word bounds. `MMIOUpdateSpec` adds a deterministic AXI4-Lite/PCIe
control window with fixed registers for bank select, entry select, write-data
low/high words, status, trap status, and trap clear. Host code uses
`build_update_sequence(...)` to stage a bank/index/value update with a
deterministic CRC32 checksum, reject mismatches through a sticky
`checksum_mismatch` trap, load it into a shadow bank, and then apply it explicitly,
so operators can update weights or Kuramoto phase-coupling parameters without
resynthesising the bitstream.
Successful shadow loads latch the bank and entry identity at load time. Apply
and rollback use that latched identity rather than the mutable selection
registers, so a later `bank_select` or `entry_index` write cannot retarget an
in-flight transaction. The generated bus surface requires full-word writes; a
partial write strobe is rejected with a sticky `partial_write` trap before any
control or staged-data register is modified.

The status map exposes `ready`, `busy`, `update_ack`, `trap_latched`,
`shadow_loaded`, `applied`, `rollback_ack`, `checksum_valid`, and sticky
`checksum_mismatch`/`invalid_selection`/`read_only_bank`/`partial_write` trap bits.
A commit that applied a loaded word sets `update_ack` and `applied`, and a rollback sets
`rollback_ack`; they stay set until the control register is written again. The generated
bank carries out each request on the clock that takes it, so its `busy` stays clear. Generated
parameter-bank RTL reserves deterministic trap lanes for staged overflow,
staged underflow, checksum mismatch, invalid bank/entry selection, and
read-only bank or partial-write rejection before shadow loading: if a host payload cannot be represented as either a
zero-extended raw word or a valid signed extension for the selected bank width,
if the CRC32 guard does not match the staged payload, or if the selected
bank/index pair is not writable, the trap vector latches and the shadow bank is
not modified.
Trap clearing is a separate two-write sequence that records the intended flag
width before asserting the clear command, preserving deterministic host
intervention semantics.
`sc_neurocore.hdl_gen.bus_interface.generate_live_parameter_bank(...)` consumes
the same manifest and emits the corresponding AXI4-Lite parameter-bank RTL with
active/shadow memories, checksum-gated shadow loading, generated staged-range,
CRC32-mismatch, invalid-selection, read-only-bank, and partial-write traps, explicit apply, rollback, and active-only
`parameter_words`, so the Python control schema and hardware register map
remain one contract.

`forward_with_overflow` returns saturated accumulator-format integer codes and
per-output overflow flags.  In canonical `scale_per_tensor=False` mode the
division from Q8.8×Q16.16 products to Q16.16 outputs uses the same signed
arithmetic shift as the hardware reference.  With per-tensor scaling enabled,
the host path carries `tensor_scale` in the manifest so deployment code can
reconstruct compact stored weights without silently changing the physical
output scale.

`precision_trap_report` packages the same saturated output codes and overflow
mask into deterministic telemetry for host validation and HDL trap registers.
The report manifest includes `output_format`, `output_count`,
`overflow_count`, `underflow_count`, `saturated_min_count`,
`saturated_max_count`, `has_overflow`, and `has_underflow`.  Overflow means the
realised output saturated at the configured Q-format bound.  Underflow means a
nonzero fixed-point product or BFP output collapsed below one output-code LSB
and therefore produced a zero code that remains visible to safety review.

`precision_envelope_report` adds conservative predeployment range evidence.  It
returns realised output codes, realised overflow and underflow flags,
per-output absolute bound codes, and a manifest containing
`observed_overflow_free`, `observed_underflow_free`,
`conservative_overflow_free`, `max_abs_output_code`, `max_abs_bound_code`, and
`min_headroom_code`.

Block-floating dense deployment uses shared-exponent weight blocks with
Q16.16 inputs and outputs:

```python
compiled_bfp = compile_dense_block_floating(weights, fmt="BFP16E3X32")
outputs_q1616, overflow = compiled_bfp.forward_with_overflow(inputs)
outputs = compiled_bfp.forward_float(inputs)
trap_report = compiled_bfp.precision_trap_report(inputs)
envelope_report = compiled_bfp.precision_envelope_report(inputs)
```

`BFP16E3X32` stores 16-bit signed mantissas and one 3-bit biased exponent per
32-weight block.  The exponent range is the full encoded biased range: for
three exponent bits, the unbiased range is `[-3, +4]`.  The Python deployment
path preserves the shared exponent metadata, saturates final Q16.16 output
codes, and exposes overflow and sub-LSB underflow flags for hardware telemetry
parity.
Compiler manifests record the exact exponent bias (`3` for `BFP16E3X32`),
encoded exponent range `[0, 7]`, maximum signed mantissa magnitude `32767`,
minimum quantum `0.125`, maximum absolute value `524272.0`, and the contiguous
flattened block-alignment rule required by downstream RTL emitters.  When the
parameter count is known, manifests also carry an exact `block_exponent_layout`
with `parameter_count`, `block_size`, `exponent_count`, `last_block_size`, and
the exponent-index formula.  The Python and Rust BFP surfaces reject mismatched
exponent-vector lengths before accumulation, preventing an emitter from
silently applying a shared exponent to the wrong parameter block.

Scalar parameter encoding is fixed-point only. `BlockFloatingPrecisionConfig`
raises `BlockFloatingScalarEncodingError` when `encode()` is called without the
required shared-exponent stream. Scalar-only consumers should resolve presets
with `from_preset(..., scalar_only=True)` or use `encode_scalar_value(...)` so
block-floating selections fail before metadata can be dropped. Metadata-aware
BFP consumers should continue to use `quantize_block_floating(...)`,
`compile_dense_block_floating(...)`, or manifests carrying `block_exponent_layout`.
The maintained comparison benchmark also exercises a seeded `BFP16E3X2`
edge-sweep contract: exponent codes `[0, 7, 0, 7]` must produce exact safe
Q16.16 codes `[1056736, -1069024]` with zero overflow/underflow, while a
max-exponent saturating payload must raise one overflow trap and clamp to
`2147483647` rather than wrapping.

#### Tensor quantiser rounding modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `nearest` | Round to nearest, ties to even (`numpy.rint`) | Default |
| `stochastic` | Choose the adjacent floor/ceiling code probabilistically | Training |
| `floor` | Round towards negative infinity (`numpy.floor`) | Conservative lower bound |

These modes belong to array weight quantisation. They are distinct from the
equation-to-Verilog product-rounding contract in Section 1.2.

### 4.4 Adaptive Precision

```python
import numpy as np
from sc_neurocore.compiler.adaptive_precision import assign_lengths

rng = np.random.default_rng(42)
plan = assign_lengths(
    [rng.random((32, 16)), rng.random((8, 32))],
    layer_names=["hidden", "output"],
    max_length=1024,
    target_error=0.05,
)
for layer in plan:
    print(layer.name, layer.bitstream_length, layer.error_bound)
```

`assign_lengths` gives each layer its own bitstream length, a power of two
between `min_length` and `max_length`. A layer whose target needs more bits than
`max_length` receives the longest allowed stream and a `RuntimeWarning` with the
error that this stream keeps. In this example that is so for both layers.

### 4.5 IR Type Checker

```python
from sc_neurocore.compiler.ir_type_checker import IREdge, IRNode, SignalType, check_ir_types

nodes = {
    "input": IRNode("input", "input", [], SignalType.RATE),
    "and": IRNode("and", "and", [SignalType.BITSTREAM], SignalType.BITSTREAM),
}
for error in check_ir_types(nodes, [IREdge("input", "and")]):
    print(error.message)
```

Signal types: `BITSTREAM`, `RATE`, `SPIKE`, `FIXED`, `ANY`.

### 4.6 Static Analysis

```python
from pathlib import Path

from sc_neurocore.compiler.static_analysis import (
    prove_fixed_point_envelope,
    prove_no_overflow,
    generate_sva,
    estimate_power,
)

# Overflow proof of an expression through every value of its datapath
proof = prove_no_overflow(
    "-(v - E_L)/tau_m + I/C",
    bounds={"v": (-128, 127), "E_L": (-65, -65), "tau_m": (10, 10), "I": (0, 100), "C": (1, 1)},
    data_width=16,
    fraction=8,
)
print(f"Safe: {proof.proven_safe}, output range: {proof.expr_interval}")
print(f"First term that can leave its width: {proof.limiting_term or 'none'}")

# Conservative Q16.16 width proof for dense precision envelopes
envelope = prove_fixed_point_envelope(
    [531_400],
    total_bits=32,
    fractional_bits=16,
)
assert envelope.static_overflow_proven_safe
assert envelope.required_total_bits == 21
assert envelope.width_headroom_bits == 11

# SVA assertion generation
sva = generate_sva(
    state_vars=["v"],
    module_name="sc_lif",
    data_width=16,
    fraction=8,
)

# Power estimation
pe = estimate_power(
    verilog,
    data_width=16,
    freq_mhz=200.0,
    process_nm=28,
)

# Use measured VCD switching activity when a simulation has written it
if Path("build/sc_lif.vcd").is_file():
    pe = estimate_power(
        verilog,
        activity_vcd="build/sc_lif.vcd",
        vcd_time_units_per_cycle=5,
        freq_mhz=200.0,
    )
```

### 4.7 Deployment

```python
from sc_neurocore.compiler.deployment import (
    generate_constraints,
    generate_cocotb_testbench,
    generate_host_driver,
    generate_riscv_driver,
    generate_sby_script,
    compile_multi_target,
    format_comparison_table,
    estimate_resources,
)

# Timing constraints for every port of the module
xdc = generate_constraints(
    "sc_lif", target_freq_mhz=200, reset_port="rst_n", verilog=verilog
)

# For RTL compiled with control_ports=True. Match its signed input format.
# Currents outside the representable interval raise ValueError before emission.
tb = generate_cocotb_testbench("sc_lif", data_width=16, fraction=8)

# Python/C MMIO host drivers
host_driver = generate_host_driver(
    "sc_lif",
    params={"P_V_REST": 16, "P_V_THRESH": 16, "P_TAU_M": 16},
    language="python",
)

# RISC-V driver
driver = generate_riscv_driver(
    "sc_lif",
    params={"E_L": 16, "tau_m": 16},
    rtos="freertos",
)

# SymbiYosys formal
sby = generate_sby_script("sc_lif", mode="bmc", depth=20)

# Resource estimation
res = estimate_resources(verilog)
print(f"LUTs: {res.luts}, DSPs: {res.dsps}")
```

`generate_sby_script` starts the proof from the module itself. `top` names another
module that holds it together with its assertion modules, `systemverilog=True` reads
`<module>.v` as SystemVerilog, and `assertions` ends the run with an error when Yosys
has read more or fewer assertions than that.

`generate_constraints` gives every input and output that the header of `verilog`
declares a delay of a fifth of the clock period. The clock and the reset must be
inputs of the module, otherwise the call raises `ValueError`; a frequency that is
not above zero and an unknown `format` are refused in the same way. Without
`verilog` the text names the ports `clk`, `rst`, `I_t`, `en` and `spike_out` of a
neuron compiled with `control_ports=True`.

Generated Python and C host drivers sanitize module and parameter names before
emitting source. Module identifiers that sanitize to empty fail closed, and
parameter names that collide after sanitization are rejected instead of
generating ambiguous register constants or setter functions. Every setter rounds
its value to the word that the compiler uses. A value without a word of the
register's width is refused: the Python method raises `ValueError`, the C function
returns -1, and the register keeps its former word. Hardware-style
parameter names such as `P_V_REST` keep their `REG_P_V_REST` constants while
Python and C setter names use `set_v_rest`/`sc_lif_set_v_rest` suffixes.

---

## 5. Pipeline Orchestration

### 5.1 Full Synthesis Flow

```python
import shutil

from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError

Path("build").mkdir(exist_ok=True)
Path("build/sc_lif.v").write_text(verilog, encoding="utf-8")
if shutil.which("yosys") and shutil.which("nextpnr-ice40"):
    pipeline = CompilerPipeline(work_dir="build")
    netlist = pipeline.run_synthesis("build/sc_lif.v", target_fpga="ice40")
    try:
        print(pipeline.run_pnr(netlist, target_device="up5k"))
    except SCCompilerError as error:
        print(error)
```

Both steps return the path of the file they wrote and raise `SCCompilerError` when a tool is missing, times
out or fails. They need `yosys` and `nextpnr-ice40`. `nextpnr` also fails when the clock stays below its
target of 12 MHz, as it does for this neuron, which computes a whole step in one clock.

### 5.2 Pipeline Stages

| Stage | Tool | Input | Output |
|-------|------|-------|--------|
| Parse | Python AST | ODE string | IR graph |
| Emit | `_VerilogExprEmitter` | IR graph | Verilog RTL |
| Synthesis | Yosys | Verilog | BLIF/JSON |
| P&R | nextpnr | BLIF | Bitstream |

### 5.3 MLIR/CIRCT Path

```python
from sc_neurocore.compiler import MLIREmitter, generate_mlir_bundle

emitter = MLIREmitter("sc_native_top")
emitter.emit_xor("%clk", "%rst")
bundle = generate_mlir_bundle(emitter, "build/mlir/sc_native_top", run_circt=True)
print(bundle.verilog_path)
```

With `run_circt=True`, the emitter runs `circt-opt --verify-diagnostics`
and then `circt-opt --export-verilog`. After both succeed, the directory
contains `sc_native_top.mlir`, `sc_native_top.v` and
`mlir_bundle_manifest.json`. The Verilog refers to the source by file name
so the two files can travel together.

If `circt-opt` is missing, either step fails, or the exporter emits no
Verilog module, the caller receives an
`SCCompilerError` identifying the failed step. A first failure leaves the
input MLIR for diagnosis. If this module already has a bundle, a failed
lowering leaves that bundle intact. Check the return value of this call
before using existing files. For example, to reproduce a verifier error
on the first attempt, run the following in the bundle directory.

```bash
circt-opt --verify-diagnostics sc_native_top.mlir
```

---

## 6. Data Types and Structures

### 6.1 CompilationResult

```pyi
# sc_neurocore.compiler.multi_target
@dataclass
class CompilationResult:
    target: str
    verilog_lines: int
    data_width: int
    fraction: int
    overflow: str
    rounding: str
    estimated_luts: int
    estimated_dsps: int
    estimated_ffs: int
    guard_bits: int
    max_freq_mhz: int | None
```

### 6.2 OverflowProofResult

```pyi
# sc_neurocore.compiler.overflow_proof
@dataclass
class OverflowProofResult:
    proven_safe: bool
    expr_interval: Interval
    q_min: float
    q_max: float
    margin_lo: float
    margin_hi: float
    limiting_term: str = ""
```

### 6.3 PowerEstimate

```pyi
# sc_neurocore.compiler.power_estimator
@dataclass
class PowerEstimate:
    dynamic_mw: float
    static_mw: float
    total_mw: float
    energy_per_spike_nj: float
    toggle_rate: float
```

### 6.4 ResourceEstimate

```pyi
# sc_neurocore.compiler.resource_estimator
@dataclass
class ResourceEstimate:
    luts: int
    ffs: int
    dsps: int
    brams: int
    mul_count: int
    add_count: int
    reg_bits: int
```

---

## 7. Performance Evidence

### 7.1 Loaded-host compiler timings

`benchmarks/results/bench_verilog_compiler.json` contains 25 rotating samples
per case plus source/output hashes, affinity, governor, and load context.

| Workload | Median compile time | Output lines |
| --- | ---: | ---: |
| Euler registered | 0.753917 ms | 50 |
| Euler folded with parameter port | 0.806134 ms | 38 |
| RK4 registered | 1.820891 ms | 92 |
| Four-substep RK4 registered | 3.255401 ms | 136 |
| Escape-rate registered | 9.945181 ms | 1873 |
| Square-root map registered | 1.408392 ms | 256 |
| Negative half-LSB nearest map registered | 0.520194 ms | 45 |
| Quadrant-aware angle map registered | 4.679933 ms | 1875 |
| Softplus exponential Euler registered | 22.435044 ms | 11290 |
| Ties-to-even round map registered | 0.575332 ms | 64 |
| Heaviside map registered | 0.767849 ms | 62 |
| Euclidean norm map registered | 1.289244 ms | 210 |
| Reciprocal square-root map registered | 2.108927 ms | 410 |
| Constant power map registered | 7.547833 ms | 1692 |
| Dynamic power map registered | 7.697226 ms | 1698 |
| Partial initial state with powers, registered | 15.448245 ms | 3356 |
| Partial initial state with powers, folded | 16.101492 ms | 3342 |
| Held-state RK4 registered | 2.605532 ms | 100 |
| DPI Neuron Q32.32, Verilog | 13.470134 ms | 1730 |
| DPI Neuron Q32.32, C | 15.836262 ms | 1671 |
| DPI Neuron Q32.32, Rust | 15.671526 ms | 1656 |
| Medvedev Map Q32.32, Verilog | 10.092919 ms | 918 |
| Medvedev Map Q32.32, C | 11.459764 ms | 866 |
| Medvedev Map Q32.32, Rust | 11.294614 ms | 851 |
| Morris–Lecar Q32.32, Verilog | 29.366958 ms | 5689 |
| Morris–Lecar Q32.32, C | 37.460390 ms | 5508 |
| Morris–Lecar Q32.32, Rust | 36.208865 ms | 5493 |
| Escape Rate Q32.32, Verilog | 10.174484 ms | 1873 |
| Escape Rate Q32.32, C | 13.033627 ms | 1846 |
| Escape Rate Q32.32, Rust | 13.181383 ms | 1831 |
| Poisson Q32.32, Verilog | 3.278363 ms | 512 |
| Poisson Q32.32, C | 3.896067 ms | 519 |
| Poisson Q32.32, Rust | 3.865805 ms | 504 |

The run used an Intel Xeon E5-2640 server with 24 logical CPUs, 251.85 GiB of RAM
and Python 3.14.11. The compiler ran on one logical CPU. The records capture the shared host's load before and after the run. These are local regression measurements.

The [native equation IR measurement](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/local_python_2026-12-10_native_denominator_equation_ir.json)
records eleven transactions after two warmups for each of 34 workloads.
Each transaction compiles the model, replays its source and emits SystemVerilog
and MLIR. The run used a release build of the 5.0.0 engine. Each sample checks
the graph and the emitted outputs.

The C and Rust rows measure source emission from the same Python compiler
that supplies the direct Verilog rows. Execution parity is verified separately
with the generated code.

### 7.2 Hardware evidence boundary

Generated line counts and compiler wall time do not establish FPGA or ASIC
area, timing, power, or energy. Those properties depend on the model, Q format,
target, tool versions, constraints, and physical flow. Retain named synthesis,
place-and-route, timing, and power reports before making any such claim.

### 7.3 LUT accuracy boundary

The exact table geometries are documented in Section 1.4. They do not imply a
single global error percentage across functions, Q formats, or model state
envelopes. Bit-true model co-simulation supplies the applicable error and event
contract.

---

## 8. Test Suite and Verification

### 8.1 Equation compiler verification

```bash
python -m pytest \
  tests/test_verilog_compiler_architecture.py \
  tests/test_verilog_compiler_contracts*.py \
  tests/test_equation_compiler*.py \
  tests/test_equation_compiler_cli.py \
  tests/test_cosim_emitters*.py \
  tests/test_cosim_poisson.py \
  tests/test_folded_datapath.py \
  tests/test_pipeline_cosim.py \
  tests/test_pipeline_stages*.py

python benchmarks/bench_verilog_compiler.py \
  --samples 25 --warmup 5 \
  --json benchmarks/results/bench_verilog_compiler.json \
  --other-heavy-jobs-running unknown \
  --other-heavy-jobs-note "disclose the current workstation load"
```

### 8.2 Multi-Target Compilation Test

```bash
python -c "
from sc_neurocore.compiler.deployment import compile_multi_target

equations = {'v': '-(v - E_L)/tau_m + I/C'}
results = compile_multi_target(equations, ['artix7', 'ice40'], 'test')
assert len(results) == 2
print('Multi-target: PASS')
"
```

### 8.3 Quantiser Test

For signed formats, the integer width includes the sign bit. The maximum
reported by `QFormat.max_value` is a safe binary64 input. For wide words,
keep the saturated integer code to preserve the exact endpoint. See
[Wide words and saturation](../guides/precision_modes.md#wide-words-and-saturation).

```bash
python -c "
from sc_neurocore.compiler.quantizer import quantize_weights
import numpy as np
q = quantize_weights(np.array([1.0, -0.5, 0.25]), fmt='Q8.8')
assert q[0] == 256   # 1.0 * 256
assert q[1] == -128   # -0.5 * 256
assert q[2] == 64     # 0.25 * 256
print('Quantizer: PASS')
"
```

### 8.4 Static Analysis Test

```bash
python -c "
from sc_neurocore.compiler.static_analysis import prove_no_overflow
r = prove_no_overflow(
    '-(v - E_L)/tau_m + I/C',
    bounds={'v': (-128, 127), 'E_L': (-65, -65), 'tau_m': (10, 10), 'I': (0, 100), 'C': (1, 1)},
    data_width=16, fraction=8,
)
assert r.proven_safe
print('Overflow proof: PASS')
"
```

### 8.5 SVA Generation Test

```bash
python -c "
from sc_neurocore.compiler.static_analysis import generate_sva
sva = generate_sva(['v'], module_name='sc_lif')
assert 'a_no_overflow_v' in sva
assert 'c_spike_reachable' in sva
print('SVA generation: PASS')
"
```

### 8.6 Power Estimation Test

```bash
python -c "
from sc_neurocore.compiler.static_analysis import estimate_power
v = 'wire signed [15:0] _mul0 = a * b; reg signed [15:0] v_reg;'
pe = estimate_power(v, data_width=16, freq_mhz=200, process_nm=28)
assert pe.total_mw > 0
print(f'Power: {pe.total_mw:.6f} mW — PASS')
"
```

### 8.7 Deployment Functions Test

```bash
python -c "
from sc_neurocore.compiler.deployment import (
    generate_constraints,
    generate_cocotb_testbench,
    generate_riscv_driver,
    generate_sby_script,
)

xdc = generate_constraints('test', target_freq_mhz=200)
assert 'create_clock' in xdc

tb = generate_cocotb_testbench('test', data_width=16, fraction=8)
assert 'cocotb' in tb

d = generate_riscv_driver('test', {'v': 16}, rtos='freertos')
assert 'xTaskCreate' in d

sby = generate_sby_script('test', mode='bmc', depth=10)
assert 'mode bmc' in sby

print('All deployment: PASS')
"
```

### 8.8 E2E Pipeline Test

```bash
python -m pytest tests/e2e/test_e2e_pipeline*.py -v
```

### 8.9 CompilerPipeline Boundary Contract

`CompilerPipeline` is the lightweight Python orchestrator for the external EDA
chain. It resolves CIRCT, Yosys and nextpnr through the configured tool search
path. Input files must resolve inside the working directory. Each run removes
old output entries before invoking its tool, including symbolic links. Use a
separate working directory for concurrent builds.

CIRCT must emit a Verilog module. A banner alone is insufficient. Yosys must
create a fresh JSON netlist and nextpnr must create an ASC file for iCE40 or
a configuration file for ECP5. Each file must be a nonempty regular file with
a single link. Missing tools, timeouts, process failures and missing or invalid
outputs raise SCCompilerError. These checks establish file presence and
freshness. Design correctness still requires simulation and timing checks.

### 8.10 Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `compile_to_verilog` fails | Invalid ODE syntax | Check equation string format |
| Overflow in simulation | Guard bits insufficient | Increase data width |
| Yosys synthesis fails | Unsupported Verilog construct | Check target compatibility |
| Power estimate zero | Empty Verilog source | Verify compilation output |
| MLIR bundle cannot find `circt-opt` | Executable absent from PATH | Set `circt_opt` to the installed executable path |
| Pipeline path rejected | Artefact path escapes `work_dir` | Write artefacts beneath the configured work directory |

---

## References

1. **Fixed-point arithmetic:**
   Yates, R.B. "Fixed-Point Arithmetic: An Introduction."
   Digital Signal Labs, Technical Report, 2013.

2. **Yosys synthesis framework:**
   Wolf, C. "Yosys Open SYnthesis Suite."
   <https://yosyshq.net/yosys/>, 2024.

3. **CIRCT project:**
   LLVM Foundation. "Circuit IR Compilers and Tools."
   <https://circt.llvm.org/>, 2024.

---

## Further Reading

- [Equation to Verilog Tutorial](../tutorials/33_equation_to_verilog.md) — ODE syntax guide
- [Static Analysis Guide](../guides/static_analysis_guide.md) — Guard bits, SVA
- [Formal Verification Guide](../guides/formal_verification.md) — SymbiYosys
- [Deployment Guide](../guides/deployment_guide.md) — Constraints, drivers
- [Multi-Target Deployment](../guides/multi_target_deployment.md) — 194 profiles

## Live-control MMIO Parameter Banks

`MMIOUpdateSpec` supports `axi4_lite` and `pcie` bus contracts for live parameter
updates. Both protocols use the same deterministic register map:

| Register | Offset | Purpose |
|----------|-------:|---------|
| `control` | `0x00` | update, apply, rollback, and trap-clear control bits |
| `status` | `0x04` | ready, update acknowledgement, checksum, shadow, and trap status |
| `bank_select` | `0x08` | selected live parameter bank |
| `entry_index` | `0x0C` | selected entry inside the bank |
| `write_data_lo` | `0x10` | low 32 bits of the staged encoded parameter word |
| `write_data_hi` | `0x14` | high 32 bits for 64-bit staged words |
| `trap_status` | `0x18` | sticky generated and external trap bits |
| `trap_clear` | `0x1C` | sticky trap clear register |
| `write_checksum` | `0x20` | IEEE CRC32 guard over bank, entry, and staged value |

`generate_live_parameter_bank()` emits the AXI4-Lite core directly for
`bus_protocol="axi4_lite"`. For `bus_protocol="pcie"` it emits a PCIe-MMIO
register-window adapter over that same core. The PCIe wrapper is deliberately a
register-window contract: upstream PCIe hard IP or a board integration wrapper
must decode posted writes and reads into the generated single-clock MMIO strobes.
It is not a generated PCIe endpoint PHY.

Valid updates are fail-closed. The host must write bank select, entry index,
low/high staged data, and the `crc32-ieee-le-4x32` guard before asserting
`CONTROL_UPDATE_VALID`; the active parameter output changes only after a
separate `CONTROL_COMMIT`. The CRC32 payload is four little-endian 32-bit words:
bank select, entry index, low data word, and high data word. Range traps latch
staged overflow or underflow attempts and prevent shadow mutation.
The bank judges the range of a word when `CONTROL_UPDATE_VALID` is written. A word
that is still staged while the host selects another bank raises no trap, and a
cleared range trap stays cleared until the next request. The outputs
`staged_overflow` and `staged_underflow` show at any time whether the staged word
fits the selected entry.
Active readback is fail-closed as well: invalid bank or entry selections on
`read_data_lo` or `read_data_hi` return a bus error and latch
`invalid_selection` rather than returning an ambiguous zero coefficient.

## Function-unit integer programs

`sc_neurocore.compiler.function_unit_ir.Program` represents shared signed
arithmetic for Python evaluation and emission to Verilog, C and Rust.
The default intermediate width is 64 bits. Wide v2 programs use 128-bit
intermediates for signed input words of 33 to 64 bits and for Q2.30 and
Q1.31. The wide function list in `kernel_arithmetic_contract` comes from the
implementation registry and includes `cbrt`, `cos`, `cosh`, `exp`, `exprel`,
`log`, `sigmoid`, `sin`, `sqrt` and `tanh`. The accuracy report compares integer output codes with a
high-precision Decimal reference before converting the error to binary64.
Operands have zero-based indices; repeated references read the same operand.
The original `input()` and first positional argument retain index zero.

```python
from sc_neurocore.compiler.function_unit_ir import Program, emit_c, emit_verilog

unit = Program()
unit.output = unit.sub(unit.input(), unit.input(1))
assert unit.evaluate(7, additional_inputs=(2,)) == 5

rtl, rtl_output = emit_verilog(unit, "u", "x", additional_arguments=("y",))
c, tables, c_output = emit_c(unit, "u", "x", additional_arguments=("y",))
rust, tables, rust_output = emit_c(
    unit, "u", "x", "rust", additional_arguments=("y",)
)
```

The highest referenced index fixes the exact operand count, including any
intervening indices. Evaluation and emission raise `ValueError` for missing
or extra operands. A constant program still takes its original single input.
Named `extern()` bindings, including random seed, stream and step values, are
separate from indexed operands. Evaluation checks every referenced input and
intermediate against the chosen signed word width, even in unselected
branches. Generated targets rely on the unit builder to preserve that invariant.

This IR interface does not add equation functions: each function still needs
its numerical contract, grammar entry and complete backend implementation.

## Quadrant-aware angles

`atan2(y, x)` returns an angle in radians, with the vertical coordinate first.
The Python equation runtime accepts finite real coordinates and broadcasts
arrays through NumPy. Both zeros are canonical positive zeros, matching the
single zero code of fixed-point datapaths; the origin returns zero. Complex
coordinates and NaN or infinity raise an equation refusal.

```python
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog

neuron = EquationNeuron(
    equations={"v": "atan2(I, x)", "x": "-x"},
    state={"v": 0.0, "x": 2.0}, method="map", dt=1.0,
)
rtl = compile_to_verilog(neuron, "angle", function_lowering="v2")
```

The fixed C and Rust kernels mirror the same v2 unit and operand order.
`lut-v1` refuses this function explicitly. Calls take exactly two positional
arguments; compiled expressions refuse keywords and output-array arguments.
Each fixed operand is narrowed to its declared signed word before the unit;
the angle is rounded half up and saturated to that word.

The unit reduces to a quadratic arctangent table on [0, 1], restores the
quadrant, and has a conservative arithmetic error bound of
`0.5 * 2**-fraction + 8 * 2**-30` radians against the clipped real angle.
[The accuracy report](../validation/function_units_v2_accuracy.md) states the
actual measured maxima. Numeric contracts include both operand ranges and
the complete worst measured pair. A sampled Cartesian grid is labelled as
sampled, including at 16-bit widths; it is not an exhaustive global maximum.

Symbolic differentiation accepts state-dependent calls only when a positive
horizontal coordinate or a nonzero vertical coordinate is provable. It refuses
unproven domains that could cross the origin or negative horizontal axis.
State-independent angle terms can still serve as coefficients. The portable
C++ expression path uses the target math library with the same zero convention;
its floating result is distinct from the bit-true fixed unit approximation.

## Stable softplus

`softplus(x)` means `log(1 + exp(x))`, with no beta or threshold parameter.
The unitless Python equation runtime evaluates finite real inputs with
`numpy.logaddexp(0, x)`, including broadcast arrays. Complex or nonfinite
inputs are refused. Negligible negative tails may underflow to zero without
overriding the caller's other floating-point error settings.

```python
neuron = EquationNeuron(
    equations={"v": "softplus(v) - v + I"}, state={"v": -0.25},
    method="exp_euler", dt=0.125,
)
rtl = compile_to_verilog(neuron, "softplus_neuron", function_lowering="v2")
```

The v2 RTL and bit-true C/Rust kernels use the stable identity
`max(x, 0) + log1p(exp(-abs(x)))` with shared 30-bit internal arithmetic.
They retain the full intermediate exponential and logarithm precision before
one final format rounding and saturation. The input is narrowed to the
declared signed word first. The conservative error bound is
`0.5 * 2**-fraction + 16 * 2**-30` against the word-clipped real result;
[the accuracy report](../validation/function_units_v2_accuracy.md) gives its
arithmetic derivation and separately labelled exhaustive or sampled maxima.
Numeric contracts report the scalar word domain and complete worst measured input.

Symbolic differentiation preserves the `softplus` call and uses `sigmoid(x)`
for its derivative, keeping exponential Euler stable at large positive states.
Recognised smooth unary functions require exactly one positional argument;
extra arguments and keywords are refused instead of being silently discarded.
`lut-v1` refuses `softplus`; the default `v2` computes it.
Portable C++ expressions use the same stable identity with the target math
library. A captureless C++14 lambda evaluates each argument once, preserving
its type and keeping nested output growth linear. Those floating results differ from fixed-point approximations;
portable C++ execution does not establish vendor HLS synthesis or FPGA timing.

## Rounding and Heaviside step

`round(x)` rounds to the nearest integer with exact ties to even: `round(-1.5) = -2`, `round(-0.5) = 0`, and `round(2.5) = 2`. It takes one operand; decimal-place and output-array arguments are refused. `heaviside(x, at_zero)` takes two operands: negative inputs return zero, zero returns the complete second operand, and positive inputs return one. Both operands use the model's signed fixed-point format. Results saturate to that word, including formats that cannot represent positive one.

Both require `function_lowering="v2"` in the Verilog, C/Rust kernel and native IR compilers. Python models use NumPy `rint` and `heaviside`. The shared integer programs use comparisons, shifts and selection, with no approximation tables or new native instructions. Numeric contracts report zero arithmetic error against the word-clipped reference. Unary widths up to 16 bits and binary widths up to 8 bits are measured exhaustively; wider measurements are sampled and labelled accordingly.

```python
from sc_neurocore.compiler import compile_to_ir, recompile_ir
from sc_neurocore.neurons.equation_builder import EquationNeuron

model = EquationNeuron(
    {"v": "heaviside(round(I), zero)", "zero": "-zero"},
    state={"v": 0.0, "zero": 0.25}, method="map", dt=1.0,
)
compiled = compile_to_ir(model, function_lowering="v2")
assert recompile_ir(compiled.graph.to_text()).graph.to_text() == compiled.graph.to_text()
```

In strict-unit models, `round` rounds the magnitude in base units and retains the physical dimension; a display value of 1250 mV therefore rounds to 1 V. `heaviside` may compare a physical quantity with zero, but its second operand and result must be dimensionless. A symbolic derivative through either discontinuity is refused when it depends on the differentiation variable; independent step coefficients remain supported.

## Reciprocal square root

`rsqrt(x)` computes `1/sqrt(x)` for finite positive real inputs. It takes exactly
one positional argument. Python models refuse zero, negative, complex and
non-finite inputs before evaluating the root. Taking the square root before the
reciprocal preserves subnormal floating inputs. Strict units produce the
inverse square root of the argument's physical dimension, after conversion to
base units. Portable C++ emits `1 / std::sqrt(x)` with `math_ns="std"`; callers
must keep its argument in the same positive finite domain.

Verilog, fixed C/Rust kernels and native equation IR use the default
`function_lowering="v2"` for `rsqrt`. Selecting `lut-v1` refuses the function.
With fractional width `f`, a positive input code `a` produces the
nearest code to `sqrt(2**(3*f)/a)`, ties rounded up, saturated at the positive
signed-word maximum. The argument is narrowed to its signed word before the
unit. Nonpositive codes return an explicit zero sentinel outside the mathematical
domain; this is not a real reciprocal-root result or a hardware exception.
Models must preserve positivity after quantisation and wrapping.

The datapath compares split products in base `2**32`, so it needs neither a
wide integer division nor an overflowing `2**(3*f)` temporary. Every eagerly
evaluated intermediate fits signed 64 bits at all admitted v2 formats. An
independent arbitrary-precision reference checks the rounded result. Numeric
contracts report only positive codes, with at most half an output LSB of error
against the saturated real reference. Measurements are exhaustive through
16-bit input words; wider measurements are sampled and labelled accordingly.

The symbolic derivative is `-rsqrt(x)**3/2`. State-dependent differentiation
requires a provably positive argument, such as `v*v+1`; `rsqrt(v)` and
`rsqrt(v*v)` refuse an unproven domain. State-independent calls remain opaque
coefficients. Native source replay retains the authored function and units;
the same integer program drives direct RTL and native SCIR/CIRCT lowering.

## General real powers

With `function_lowering="v2"`, fixed C/Rust, Verilog and source-bound native
IR admit `base**exponent`. Python and portable C++ use their real arithmetic;
C++ emits the target math library's `pow`. The equation grammar's existing
literal-magnitude, exponent and resource limits still apply.

The base and result use the configured signed Q word. A dynamic exponent uses
that same word and requires a strictly positive base. Every compound operand
is narrowed before domain selection. A numeric literal or folded literal-arithmetic exponent instead has its own
precision, up to 56 fractional bits; it never wraps into the base's format.
Unshadowed `pi` retains this independent precision. Declared states or
parameters with those names remain dynamic word operands.

Integral constants admit negative bases and preserve odd/even signs. Positive
constants admit a zero base; negative constants exclude it. A literal zero
produces saturated one, including `0**0`. Inputs outside these domains return
a zero sentinel in fixed targets, outside the approximation claim. Preserve
the mathematical domain after quantisation and wrapping. Floating targets
retain their language and math-library behaviour outside it.

The datapath evaluates `exp2(exponent*log2(abs(base)))` internally at Q56. It
uses a normalised atanh logarithm and a degree-20 exponential polynomial,
split products and restoring fractional division. All eagerly evaluated
intermediates fit signed 64 bits at admitted formats (2–32 word bits,
`fraction <= 30`, `data_width + fraction <= 61`). The final magnitude is
rounded to nearest, ties up, then signed and saturated. This approximates the
real power; it does not claim universally correct rounding.

`hardware_numeric_contract` retains each distinct constant specialisation and
the dynamic specialisation separately. Each records its actual mathematical
domain, independent literal encoding, measured worst input, sampled versus
exhaustive status, and a separate conservative global arithmetic bound.
Literal domains through eight word bits and dynamic domains through four
bits are exhaustive; wider deterministic measurements are samples. See the
[generated accuracy report](../validation/function_units_v2_accuracy.md).

With `lut-v1`, a general power is refused. Existing integer powers 2–8 keep their
repeated-multiply behaviour, including intermediate word rounding and wrap;
canonical square/cube roots keep their existing units. These legacy paths do
not inherit the general power approximation bound. In v2, constants merely
near one half or one third use their actual exponent in the general unit.
Strict units and symbolic differentiation keep the original equation's
power semantics; runtime inputs must satisfy the real domain.

### Function-call argument domains

`hardware_numeric_contract(...).function_calls` retains each approximation call
at its source location. Its argument bounds follow encoded constants, product
rounding, reciprocal division and signed-word narrowing. Separate calls to the
same unit retain separate measurements; `function_units` remains the shared
unit inventory with its whole-format accuracy. State and input words begin
unconstrained. The reported Cartesian interval hull can include unreachable
codes and combinations; it is not a state-trajectory proof.

See [Function-call domains](../guides/function_call_domains.md) for an executable
example, mathematical-domain exclusions and measurement limits. Direct APIs:

::: sc_neurocore.compiler.fixed_expression_ranges

::: sc_neurocore.compiler.function_call_accuracy

::: sc_neurocore.compiler.function_call_domains
