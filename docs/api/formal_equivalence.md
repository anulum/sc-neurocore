<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->

# Machine-Checked RTL Equivalence & Properties

**Modules:** `sc_neurocore.compiler.equivalence_miter`,
`sc_neurocore.compiler.equivalence_check`,
`sc_neurocore.compiler.formal_property_check`,
`sc_neurocore.compiler.formal_evidence`
**Shared runner:** `sc_neurocore.compiler._sby_runner`
**Tools:** [SymbiYosys](https://github.com/YosysHQ/sby) (`sby`) + Yosys + an SMT
engine (`z3` by default)

Two complementary machine-checked flows share one SymbiYosys spine. The
**equivalence** flow proves the compiler's **generated Verilog** computes the same
function as an **independent reference** module — not for a sampled set of
stimuli, but for *every* input sequence up to a bounded depth. The **property**
flow proves a *single* RTL module satisfies its own safety obligations (bounded
error, bounded length, no overflow) expressed as bound SystemVerilog assertions.
Both replace the prior text-only equivalence *sketch*
(`intelligence.equivalence_sketch`) and the standalone `.sby` script generator
(`sby_formal`) with a runnable proof that returns a real verdict.

The single subprocess boundary — write the `.sby`, invoke `sby`, parse the
verdict, extract the counterexample — lives in `_sby_runner` so both runners
interpret `sby` output identically.

---

## 1. Method — sequential miter + bounded model checking

A **miter** instantiates the device-under-test (DUT) and the reference side by
side, drives both with identical free inputs and a shared reset, and asserts
that their outputs agree on every post-reset cycle:

```text
        ┌──────────── free inputs (checker explores all values) ────────────┐
   clk ─┤                                                                    │
        │   ┌───────────┐  outputs_dut                                       │
        ├──▶│    DUT     ├──────────────┐                                    │
        │   └───────────┘               ▼                                    │
 rst_n ─┤                          assert(==) ── every post-reset cycle      │
 (gen.) │   ┌───────────┐               ▲                                    │
        └──▶│ reference  ├──────────────┘                                    │
            └───────────┘  outputs_ref                                       │
```

Feeding the miter to bounded model checking (BMC) asks the SMT solver whether
*any* input sequence of up to `depth` cycles can drive the two outputs apart.
`PASS` means none can — a proof of equivalence to that depth. `FAIL` returns a
concrete counterexample trace.

### Reset discipline

The miter uses neither an `initial` block nor a simulation-only `always #5 clk`
construct — both over-constrain the formal initial state into `PREUNSAT`.
Instead a free-running counter (initialised to zero, the one initial value the
checker honours) holds the active-low reset asserted for `reset_cycles` clocks,
and the equivalence assertions are gated on the post-reset window so the two
modules are compared only once both have been driven into their reset state.

The first comparison lies at depth `reset_cycles + 2`. A bounded check that ends
earlier would compare nothing and pass for any two modules, so `prove_equivalence`
refuses it with `ValueError`. The counter and the reset duration are both unsigned eight-bit values.
The counter stops at 255, the largest `reset_cycles` that
`build_equivalence_miter` accepts.

### Bounded user IR equivalence

`sc-neurocore compile-ir --equivalence-depth DEPTH GRAPH.ir` checks the actual
emitted top level and its packaged RTL dependencies against a reference built
from canonical IR. Both sides see identical free input sequences. The proof
asserts every output, including the zero-extended spike word at a LIF graph
port. Library classifications still apply to individual operations and the
optional `graph_equivalence` result applies to the whole output interface.
The graph checker flattens the miter and uses ABC's bounded model checker.
For combinational output paths containing a constant-operand Q8.16 kernel,
packed bit observations or arithmetic, it uses Yices through `smtbmc`.
Typed word, explicit register and Dense graphs also use Yices. The interface reader
expands grouped ANSI declarations emitted by CIRCT and compares every port.
The solver deadline defaults to 300 seconds to bound how long a caller waits
when the graph or checked horizon makes the proof expensive.

The verifier admits encoder, LIF and DCLS instances only at the parameter sets
marked `FORMAL` in the library summary. Structural input, output and constant
operations are included in the independent reference. It uses the Python LFSR
transition, signed fixed-point LIF arithmetic and the Python Q8.8 DCLS
contraction with independent tap history. Non-positive DCLS sigma yields zero
weighted output as specified by the emitted hardware.

For `sc.dense_forward`, the reference uses each layer's declared matrix
geometry, signed probability words, encoder seeds and Q8 state width. Inputs
and weights register their encoder samples on one edge. The neuron consumes
those samples on the following edge, with the leak and gain applied at that
edge. Weight, leak and gain operands can be live graph values. The bounded
proof compares the declared outputs and any downstream observations of those
spikes. The individual library proofs retain their stated parameters and scope.

The verifier also admits the Q8.16 kernels with constant operands. It checks
every packed word for `sc.graph_forward` in node-major order,
`sc.kuramoto_step` in oscillator order and `sc.softmax_attention` in
query-row and value-column order. The Kuramoto reference uses the
single-correction phase wrap, and attention uses signed scores and the
quantised exponential table. A zero fixed-point normalisation sum in
attention cannot produce numeric evidence. Each bounded result applies to the
concrete graph instance. The general primitives keep their library
co-simulation classifications.

The bit reference supports AND, XOR, popcount and decode for packed and
temporal operands. On temporal paths the proof depth accounts for the
window and any upstream registration. The assertions check raw hardware
results and window timing. The probabilistic entries describe the separate
stochastic-estimation boundary.

For `sc.scale`, `sc.offset`, `sc.div_const` and `sc.reduce`, the symbolic
reference checks the 64-bit result words. It uses the declared input
signedness for scale, offset and packed reductions. Constant division treats
the full input word as unsigned. Lane comparisons precede the narrowing of
a maximum to the output width.

The `sc.word` reference checks the declared output width against independent
word relationships, including signed quotient and remainder with a defined
zero divisor and the selected rounding rule. The register reference captures
`sc.store` expressions from the pre-edge state, with reset taking priority
over enable. Outputs are compared over the requested bounded sequence.

For graphs with `sc.check`, the formal reader defines `SYNTHESIS` on the
recorded DUT source. The miter proves the declared synthesised data outputs.
The packet compares the simulation effects separately at the first failing
phase of the recorded stimulus. An effect-only graph reports the bounded
data proof as unavailable.

The requested depth includes two leading reset clocks. The check rejects a
depth that cannot observe the longest declared path, including registered
steps, chained operations and delayed taps. `PASS` covers the compared
post-reset outputs within that bound. `FAIL` reports the assertion falsified
by a solver counterexample.
`UNAVAILABLE` and `INCONCLUSIVE` carry a diagnostic and count as failures at
the command line. The report binds the DUT, including primitive dependencies,
and the independent reference by SHA-256.

### Bounded vs unbounded

BMC establishes equivalence up to `depth` cycles from reset. Unbounded proof by
k-induction (`mode="prove"`) is available but is **not** the default: the
induction step starts from an arbitrary state where the outputs agree yet the two
instances' *hidden* state may differ (an unreachable configuration), and then
diverges. It converges only when a **reachable-state invariant** ties the internal
states together.

The library jobs `hdl/formal/sc_dense_layer_core.sby` and
`hdl/formal/sc_firing_rate_bank.sby` prove their clocked transition contracts
by induction. The Dense controller starts at zero, advances the counter on
active edges and pulses completion at the terminal count. An uninterrupted
run with a fixed positive length produces that many valid steps.
The rate bank counts valid active spikes modulo its counter width, captures
the low 32 bits of count times scale on completion, and clears the counters
for the next run. Its proof checks every lane at both 16-bit and 32-bit
counter widths. The induction depth is the solver window. The assertions
hold across arbitrary cycle counts under the stated reset assumption.
The user graph command still reports its own bounded equivalence result.

### Unbounded equivalence via whitebox state taps

The invariant one wants is a hierarchical reference — `dut.v_reg == ref.v`. yosys
0.33 does not resolve hierarchical references (it parses `dut.v_reg` as one
escaped, undriven identifier) and silently ignores SystemVerilog `bind`, so
neither route reaches an instance's internal state. The working alternative is to
**expose** that state: `whitebox_taps.expose_state_taps` instruments each module
with continuous-assign taps that surface the relevant registers as extra output
ports. The miter then compares those taps like any other output, and the tap
equality *is* the state-matching invariant that makes k-induction converge.

Taps are pure observation (an `output wire` plus one `assign`; no new register, no
rewritten logic), so the instrumented module is behaviourally identical on its
original ports; a tap whose source is a constant lets two structurally different
modules (e.g. one with a refractory counter, one without) present the same tap
interface. With the membrane register and refractory counter tapped, the LIF miter
proves **unbounded** by k-induction.

### Multiplier abstraction for full-width proofs

Taps make k-induction *converge*, but bit-blasting the fixed-point multiplier
keeps it tractable only at a narrow (4-bit) datapath — `z3` stalls as the
multiplier widens. `operator_abstraction.abstract_to_free_inputs` removes the
multiplier from the solver: it drops the signal that carries a product and exposes
it as a free input port. When the device-under-test and the reference lift the
same product to the same input name, the miter drives both instances from one
shared free wire, so the two products are equal by construction (congruence) and
the solver never reasons about multiplication.

The abstraction is a sound over-approximation *for a `PASS`*: proving equivalence
for every value of the free product proves it for the real product in particular.
(A `FAIL` may be spurious, so abstraction is opt-in.) A blackbox uninterpreted
function would be the textbook route, but yosys 0.33's `smtbmc` crashes on a
blackbox submodule — lifting to a free input is the working alternative here.

Proof pipelines discover and dispatch both proof-only transforms through
`sc_neurocore.compiler.list_proof_transforms()` and
`sc_neurocore.compiler.apply_proof_transform(...)`. Ordinary compiler emission
does not enable either transform by default.

With the multipliers abstracted and the state tapped, the LIF proves equivalent
**unbounded at full width**: ≈1 s at 16-bit, ≈4 s at 32-bit, ≈22 s at 64-bit
(`z3`, k-induction). The residual growth is the datapath adders and comparators,
not the (now-abstracted) multiplier.

### Beyond the LIF — two more neuron shapes

The same flow generalises to the **quadratic integrate-and-fire** (QIF), a second
neuron shape whose update carries a ``v*v`` *self*-multiply (the LIF only
multiplied state by a free input). Abstracting that product to a shared free input
— both instances see the same value, so the self-multiply drops out by congruence
— and tapping the single membrane state proves a structurally-distinct QIF DUT and
golden reference equivalent unbounded. The QIF declares its product inline
(``wire v_sq = v * v;``) rather than as a separate ``assign``, so
`abstract_to_free_inputs` handles both the inline-initialiser and the
declaration-plus-``assign`` forms.

**Izhikevich** is the third shape and the first with **two coupled states**:
membrane ``v`` and recovery ``u`` evolve together, the quadratic ``(v-VR)*(v-VT)``
product drives ``v``, and a spike resets *both* (``v <- C``, ``u <- u + D``). One
product still abstracts away, but the state-matching invariant now needs *both*
registers: because ``u`` feeds ``v``'s next value, tapping only ``v`` lets the
induction step start from a state where the membranes agree but the recovery
variables differ, and it cannot converge. Passing a `StateTap` for ``v`` **and**
``u`` supplies the coordinated two-register invariant, and the structurally-distinct
DUT and reference prove equivalent unbounded (≈8 s, `z3`). The point is empirically
pinned: with only the ``v`` tap the same proof returns `UNKNOWN` (inconclusive — the
modules are equivalent, the invariant is merely too weak), not `PASS`. The lesson
generalises — tap every coupled state register, not just the observable output.

---

## 2. Usage

```python
from sc_neurocore.compiler.equivalence_miter import parse_module_interface
from sc_neurocore.compiler.equivalence_check import (
    formal_tools_available,
    prove_equivalence,
)

dut_verilog = open("hdl/sc_lif_neuron.v").read()
ref_verilog = open("hdl/equiv/sc_lif_reference.v").read()

# Resolve the shared interface (parameter-dependent widths need their values).
ports = parse_module_interface(ref_verilog, "sc_lif_reference", params={"DATA_WIDTH": 16})

if formal_tools_available():
    result = prove_equivalence(
        dut_verilog,
        ref_verilog,
        ports,
        dut_top="sc_lif_neuron",
        ref_top="sc_lif_reference",
        dut_params={"DATA_WIDTH": 16, "FRACTION": 8, "V_THRESHOLD": 256, "REFRACTORY_PERIOD": 0},
        ref_params={"DATA_WIDTH": 16, "FRACTION": 8, "V_THRESHOLD": 256},
        depth=4,
    )
    if result.proven:
        print(f"equivalent to depth {result.depth}")
    else:
        print(f"counterexample: {result.counterexample}\ntrace: {result.trace_path}")
```

`prove_equivalence` also accepts a `list[MiterPort]` of your own if you prefer
not to parse the header; `build_equivalence_miter` returns the miter Verilog
directly for inspection or a custom flow.

---

## 3. Reference

### `equivalence_miter` (pure)

| Symbol | Description |
|--------|-------------|
| `MiterPort(name, width, signed, direction)` | One port of the shared interface. |
| `parse_module_interface(verilog, top, *, params=None)` | Parse the ANSI port list; resolve parameter-dependent widths. |
| `build_equivalence_miter(dut_top, ref_top, io_ports, *, ...)` | Emit the sequential-equivalence miter Verilog. |

### `equivalence_check` (runner)

| Symbol | Description |
|--------|-------------|
| `formal_tools_available()` | `True` when `sby` and `yosys` are on `PATH`. |
| `prove_equivalence(dut_verilog, ref_verilog, io_ports, *, ...)` | Build the miter, run `sby`, return an `EquivalenceResult`. |
| `EquivalenceResult` | `proven`, `verdict`, `mode`, `depth`, `engine`, `returncode`, `counterexample`, `trace_path`, `summary`. |

A `PASS` sets `proven=True`; a `FAIL` sets `proven=False` with the failing
assertion and counterexample-trace path. An `sby` tool/setup failure (as opposed
to a disproof) raises `RuntimeError`, as does a timeout or absent toolchain.
Both proof APIs check the final `DONE` line and the process exit status.
For the generated single-task scripts, both codes must be 0 for `PASS`, 2 for
`FAIL` or 4 for `UNKNOWN`. A mismatch raises `RuntimeError` with both codes,
including when a launcher fails after printing a successful proof.

---

## 4. Property proofs — adaptive-precision evidence

An adaptive-precision plan assigns each synapse a bit width and a stochastic
bitstream length under a total-error budget. `formal_evidence` renders that
budget into a **bounded-error monitor** (a synthesisable datapath, the RTL `.v`)
and a **bound assertion checker** (the SVA `.sv`) whose immediate `assert` /
`assume` statements encode three obligations:

1. **bounded error** — the accumulated quantisation-plus-stochastic error never
   exceeds the claimed total error bound over the bitstream length;
2. **bounded length** — the length sequencer never runs past the declared
   bitstream length;
3. **no overflow** — the error accumulator is wide enough that the next
   accumulation never wraps, which keeps obligation 1 sound.

`formal_property_check.prove_property` proves the RTL satisfies the bound SVA the
same way the equivalence runner proves a miter: emit a `.sby`, run it through
`_sby_runner`, parse the verdict. Because the accumulator stops updating after
`max_bitstream_length` steps, a BMC to `max_bitstream_length + 2` cycles exhausts
the reachable state space — the bounded proof is *complete*, not merely bounded.

### What the monitor proves

The monitor starts with a zero accumulator and counter. It uses the largest
total error budget and the longest bitstream across all assignments. It rounds
the budget **down** to unsigned Q16.16, then divides that integer by the
bitstream length, again rounding down. The checker assumes each unsigned
increment is at most this quotient. Budgets must be below 65536 and the length
and operand width must fit positive signed 32-bit integers.

For example, a budget of 7.75 Q16.16 units over four steps permits one unit
per step. With only three units over four steps, `monitor.zero_only` is true.
A passing proof in that case covers only zero increments. In every case the
proof is conditional on the input assumption. It establishes neither individual
synapse error bounds nor agreement with a floating-point neuron model.

### Unbounded k-induction

The checker also carries a **strengthening lemma**,
`err_acc <= step_count * per_step`, which — unlike the bound `err_acc <= total`
on its own — is **1-inductive**. With it, `unbounded=True` (or
`prove_property(mode="prove")`) proves the obligations by **k-induction**, an
*unbounded* proof whose depth is a small constant **independent of the bitstream
length** (BMC completeness, by contrast, scales with the length). The lemma is
trivially true under BMC too, so both modes share one checker.

k-induction has a third outcome besides proved and disproved: when the base case
holds but the induction step does not converge, the run is **inconclusive** —
`proven=False`, `verdict="UNKNOWN"`, no counterexample — the property may well
hold but was not proved. This is recorded honestly (never as a pass); it is *not*
a `RuntimeError` (which is reserved for tool/setup failures).

> **Toolchain note.** yosys 0.33 silently ignores SystemVerilog `bind`
> directives and yosys 0.70 refuses them, so the checker is instantiated explicitly inside the monitor under
> `` `ifdef FORMAL `` (a macro `read -formal` defines) rather than bound in. Plain
> synthesis strips it; formal builds elaborate it. The yosys frontend also rejects
> concurrent `assert property (@(posedge clk) …)`, so the obligations are written
> as **immediate** `assert`/`assume` in a clocked `always` block.

```python
import numpy as np

from sc_neurocore.compiler.adaptive_precision import (
    assign_synapse_precisions,
    write_precision_formal_evidence_bundle,
)

layer_weights = np.array([[0.5, -0.25], [0.75, 0.125]])
assignments = assign_synapse_precisions(layer_weights, target_error=0.05)

# execute=False (default): write the bundle only — deterministic, no tools.
# execute=True: machine-check it when sby/yosys/z3 are present, and record the
# real verdict (a skip reason is recorded instead when the toolchain is absent —
# never a fabricated pass).
# unbounded=True: prove by k-induction (mode prove) instead of bounded BMC.
manifest = write_precision_formal_evidence_bundle(
    "build/precision_proof", assignments, execute=True, unbounded=True
)
claim = manifest["formal_claim"]
print(claim["symbiyosys_executed"], claim["formal_proof_passed"], claim.get("proof_verdict"))
```

The manifest reserves a report filename even for generation alone. The file
appears only after an executed check. The report records the ordered plan,
verdict, return code, proof method, depth, engine and SHA-256 digests of the
RTL, checker and runnable script. The manifest also hashes the report.
`proof_unbounded` is true only when k-induction succeeds. Check
`symbiyosys_executed` before reading the verdict. Reusing the same module
name retires old receipts before replacing inputs. Use separate directories
for concurrent runs and for results that must be retained.

`prove_property(rtl_verilog, sva_verilog, *, top, mode="bmc", depth=..., ...)`
returns a `PropertyProofResult` (`proven`, `verdict`, `mode`, `depth`, `engine`,
`returncode`, `counterexample`, `trace_path`, `summary`) with the same
`PASS → proven`, `FAIL → counterexample`, inconclusive → `proven=False` with an
`UNKNOWN` verdict and no counterexample, tool-failure → `RuntimeError` contract as
the equivalence runner. The design has to instantiate the checker module. A run whose
design holds no `assert` raises `RuntimeError` too: it would pass without proving anything.

---

## 5. Limitations

1. **Bounded depth (BMC).** BMC proves a property only up to `depth` cycles. It
   is *complete* when the design reaches a stationary state within that depth (the
   precision monitor's saturating accumulator); otherwise unbounded proof needs
   k-induction with an inductive invariant.
2. **k-induction needs an invariant.** k-induction is unbounded but only converges
   with an inductive invariant. The precision monitor ships the strengthening
   lemma it needs; the equivalence miter needs a reachable-state invariant, which
   is supplied by exposing the internal state as whitebox taps (yosys 0.33 cannot
   reference an instance's internals directly). The invariant must cover *every*
   coupled state register: for the two-state Izhikevich, tapping only the observable
   membrane leaves the induction unable to converge (an `UNKNOWN`, not a proof) —
   the recovery variable must be tapped too. BMC stays the equivalence default
   because the taps require instrumenting the modules.
3. **Interface-compatible modules.** DUT and reference must share the same I/O
   ports (parameters may differ per instance).
4. **Toolchain required.** Proofs need `sby` + `yosys` + a solver; without them
   `formal_tools_available()` is `False` and the proof functions raise.
5. **SMT tractability.** A bit-blasted fixed-point multiplier bounds the practical
   depth (BMC) and, without abstraction, the practical width (k-induction) on
   general-purpose SMT engines. Abstracting the multipliers to free inputs removes
   that bound: the LIF proves unbounded at full width (≈1/4/22 s at 16/32/64-bit),
   after which the datapath adders and comparators — not the multiplier — set the
   residual growth.

---

*© 2020–2026 Miroslav Šotek / ANULUM. AGPL-3.0-or-later.*
