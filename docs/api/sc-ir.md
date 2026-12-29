<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Compute graph text and hardware parameter preservation
-->

# Compute graph text

The Rust `ir::printer::print` and `ir::parser::parse` functions serialise
the native compute graph. The Python engine bridge exposes these as
`ScGraph.to_text()` and `sc_neurocore_engine.ir.parse_ir(text)`.

For compound neuron operations, the text retains every hardware parameter:

| Operation | Parameter attributes |
|---|---|
| `sc.lif_step` | `dw`, `frac`, `vr` (rest voltage), `reset`, `vt`, `rp` |
| `sc.dense_forward` | `ni`, `nn`, `len`, `dw`, `input_seed`, `weight_seed`, `y_min`, `y_max` |
| `sc.dcls_layer` | `taps`, `depth`, `dw`, `frac`, `ptr`, `offsets` |

The operand attributes (`leak`, `gain`, `noise`, `weights`, `centre`,
`sigma`) remain SSA value references. Voltage and current-mapping values
are signed integer words; seeds are unsigned decimal integers. Ordered DCLS
offsets use semicolons, for example `offsets=[7;0;7]`. Order and repeated
offsets are preserved. Saving and loading a graph retains the emitted
SystemVerilog and its target resource report for the same target.

Older LIF text omitted rest and reset voltages; older dense text omitted
word width, encoder seeds and current mapping. Omitted attributes retain
their historical defaults. Values that an old producer omitted cannot be
recovered from that text: regenerate it from the original configured graph.
Explicit malformed, overflowing, duplicate or unknown attributes are errors,
and required operands cannot be omitted.

Older DCLS text omitted pointer width and tap offsets and was not accepted
by the parser. The parser now supports DCLS, requires its offset list, and
uses the historical `DclsParams` defaults for any omitted scalar parameter.
Regenerate old DCLS text from the original graph to retain its configuration.

These operations describe hardware compute primitives. This serialisation
contract does not establish arbitrary equation lowering or physical hardware
validation. Graph verification, numerical equivalence and board measurements
are separate checks.

For source-backed scalar/state graphs, use the
[equation native IR compiler](equation-native-ir.md). Its bound model contract
and recompilation check are separate from the compound primitive attributes
described here.

## Dense hardware words

`sc.dense_forward` lowers to `sc_dense_matrix_layer`, with one shared input
encoder per input and a separate row of weight encoders for each neuron.
Inputs are a vector of `ni` probabilities; weights are a row-major vector of
`nn * ni` probabilities. Each operand may use `rate` (signed Q8.8) or its own
signed `fixed<width,frac>` element type. A scalar is not a matrix and is not
broadcast. The Python `constant_f64_vec(values, ty)` accepts an element type
and infers the vector length, or accepts an explicit vector type whose length
must match.

Before the 16-bit encoder, each signed probability word is converted to
`floor(clamp(raw / 2**frac, 0, 1) * 65535)`. Intermediate products retain the
full declared width. The existing encoder compares its 16-bit LFSR state
strictly below that threshold; it is not a new random-number generator or a
claim of independent samples. Over a complete 65535-state LFSR period, the
realised fraction of ones is `max(T - 1, 0) / 65535`, where
`T = floor(clamp(raw / 2**frac, 0, 1) * 65535)`. Thus an input probability of
1 produces 65534 ones per period, not an all-ones stream; a threshold of 1
produces no ones. This retains the existing strict comparator. Finite windows
and the reset-prefix pipeline can differ from the full-period fraction.
Inputs and weights retain their separate binary points even when the neuron
word has another width.

State, leak, gain and current endpoints use signed words with eight fractional
bits. `dw` may be 10 through 64, so the fixed threshold 256 is representable.
Leak and gain must be matching `fixed<dw,8>` or raw `i<dw>` words (`rate` also
matches at `dw=16`). For a raw `i16` state coefficient, integer 256 means 1.0
in Q8, not a physical coefficient of 256; no implicit integer-to-Q8 scaling is
performed. Both current endpoints must fit the signed word; ascending
and descending ranges use signed division toward zero. Stream lengths must
fit a positive 32-bit count. Invalid shapes, formats, endpoints and absorbing
zero seeds are diagnostics from both graph verification and HDL emission.

Input seeds are `(input_seed + 7*i) mod 65536`; row-major weight seeds are
`(weight_seed + 13*(row*ni+i)) mod 65536`. Every generated seed must be nonzero.
The Python `seed_base` retains its existing mapping: input base is `seed_base`
and weight base is its 16-bit successor. Legacy direct RTL consumers retain
their seed defaults; generated IR selects a 16-bit probability bus independently
of the neuron word width.

The generated Dense circuit runs continuously. Encoders register their next
bits on each rising edge; the LIF neurons consume the previous registered bits
on that edge. `len` controls the existing running/done counter, not a pause or
reset of neuron state. An asynchronous reset restores all declared encoder
seeds and neuron state, including reset pulses between clock edges. This graph interface does not introduce an AXI input
commit handshake. The separate SHD board-validation interface is unchanged.

Python's default `y_max` is now 256, matching Rust's signed Q8 default and the
previous actual hardware mapping. The earlier Python default 65535 was stored
in text but ignored by the emitter. Explicit 65535 with `dw=16` now produces an
error; regenerate the graph with the intended signed current endpoint rather
than relying on truncation.

## Compound hardware lowering

The native `emit_mlir` and `emit_sv` entry points verify the graph before
constructing hardware ports. CIRCT output uses typed HW, Comb and Seq
operations for the complete supported computation and asynchronous reset.
The direct SystemVerilog backend instantiates the maintained neuron/kernel
RTL where appropriate. Both entry points refuse malformed operand formats,
dimensions, constants and delay addresses.

| Operation | Runtime contract |
| --- | --- |
| `lif_step` | Four runtime current/leak/gain/noise words, signed `dw`-bit state, `frac` fractional bits, declared rest/reset/threshold and refractory count. Products wrap at `2*dw`; shifted increments and additions wrap at `dw`. |
| `dense_forward` | All input probabilities, row-major weights, leak and gain remain runtime operands. Encoder and neuron timing follows the Dense contract above. |
| `dcls_layer` | One Boolean or temporal spike, runtime signed weights/centre/sigma and configured tap history. See [DCLS RTL](../compiler/dcls_rtl.md). |
| `scale`, `offset` | One numeric scalar. The coefficient is quantised toward zero to signed Q8.8. Scale returns bits 8 through 71 of the 128-bit product; offset adds the encoded coefficient modulo 64 bits. The result type is `i64`, with the input's encoded units retained. |
| `reduce` | All homogeneous packed numeric lanes participate. Sum wraps at 64 bits. Max compares at the full declared lane width before retaining the low 64 result bits. Signedness follows the element type; Boolean lanes produce `u64`. |
| `graph_forward` | Constant node features and square adjacency, signed Q8.16 lanes. Each row accumulates full products before degree normalisation. A zero signed degree retains the unnormalised sum shifted by 16. |
| `softmax_attention` | Constant complete query/key/value rows, scaled dot products, stable row-maximum subtraction, the maintained 256-entry exponential grid and fixed-point weighted values. |
| `kuramoto_step` | Constant phase/frequency/coupling vectors, the maintained 64-entry sine grid, quantised Euler timestep and one-modulus phase correction. |

The historical `: rate` text suffix on arithmetic and constant-vector kernel
operations is retained. Verification and hardware emission infer the physical
result formats listed above from the opcode and its operands.

The Python wheel bundles the direct Verilog backend's required RTL cores.
Use `sc_neurocore.hdl.resources.list_baseline_primitive_rtl()` and
`baseline_primitive_path(name)` to locate the installed sources for the
Verilog compiler or simulator. DCLS and the graph, attention and phase cores
are included with the existing stochastic primitives. Native MLIR lowering
produces self-contained HW/Comb/Seq modules.

LIF uses a Boolean internal result. Its legacy external output remains a
zero-padded `dw`-bit bus. A spike can therefore feed a Boolean operation or be
explicitly resized to an integer word before a typed delay. Dense produces a
packed vector of Boolean lanes, which may feed `reduce` and then a `u64`
delay. Clocked consumers read the preceding registered producer value on
the same edge.

LIF operands require matching signed widths and binary points; explicitly
encoded `i<dw>` words are accepted without rescaling. Graph, attention and
phase kernels retain their existing constant-operand Q8.16 contract, with
nearest rounding and ties away from zero. They do not accept arbitrary
runtime matrices. The lookup grids and wrap rules define quantised behaviour;
they do not establish a continuous-model approximation bound.
For these three kernels, `F64Vec` and `I64Vec` entries denote real-unit
numbers, which the kernel quantises to signed Q8.16.

The release benchmark uses 144 circuits from three Rust integration suites.
`test_ir_compound_runtime` supplies 118 circuits, including degree cancellation
and every sine grid index. `test_ir_streaming` adds 25 encoder, packed word
and temporal cases. `test_ir_type_geometry` adds the nested vector at the
supported depth limit. Each suite checks the public graph roundtrip and
compares simulated RTL with independent integer results.

Run the following from the repository root with Icarus Verilog and
`circt-opt` on the path. The subshell removes its temporary corpus on exit
and leaves the raw timing report in `compound-ir-benchmark.json`.

```bash
(
  set -e
  corpus_dir="$(mktemp -d)"
  trap 'rm -rf -- "$corpus_dir"' EXIT
  SCN_IR_CIRCT_RECEIPT_DIR="$corpus_dir" \
    cargo test --release --locked --manifest-path engine/Cargo.toml \
    --test test_ir_compound_runtime --test test_ir_streaming \
    --test test_ir_type_geometry -- --test-threads=1
  test "$(find "$corpus_dir" -name graph.scir -type f | wc -l)" -eq 144
  python3 tools/check_ir_circt.py "$corpus_dir"
  export SCN_BENCH_BUILD_SCOPE='Cargo default-feature release example'
  cargo run --release --locked --manifest-path engine/Cargo.toml \
    --example bench_compound_ir -- "$corpus_dir" 10 7 > compound-ir-benchmark.json
)
```

Expect `Checked 144 circuits, 10730 exact observations` and a report
with `case_count` equal to 144. A smaller corpus can pass its own trace
checks. The benchmark compiles every graph in the supplied directory and
requires canonical graph text and exact agreement with both saved outputs
before timing. Each of seven samples averages ten compilations including
parsing, verification, text roundtrip and both emitters. File input and
CIRCT execution are outside the timed region. The report retains the samples,
source and output digests, build profile and host scheduling context.
Reserve isolated CPUs before making throughput claims.

Run `python tools/benchmark_evidence_gate.py --output /tmp/compiler-evidence.json`
from the repository root to verify the committed records. The gate checks
the exact case set and recomputes each median. Compound IR retains seven
positive per-iteration durations in nanoseconds. Equation IR retains eleven
positive integer nanosecond readings per case and reports milliseconds.
Both checks apply to saved measurements without rerunning the compiler.

### Compare streaming workloads separately

A change that saves time on large lookup tables can hide a slowdown in
small graphs. Check the nine encoder, six packed word and ten temporal
cases separately. They exercise the primitive emitters without constructing
the attention or phase lookup tables.

On Linux, build `bench_compound_ir` at both revisions using the same Rust
toolchain, features and release settings. Keep `SCN_BENCH_BUILD_SCOPE`
identical for both builds. The executable embeds this label. Record both
binary digests and confirm the reports agree on `rustc` and `build_scope`
with `debug_assertions` false.

Set `BINARIES` to the directory
containing the executables named `before` and `after`, `REPORTS` to a new
directory path and `CPU` to one available logical CPU number. Run this Bash
example from the candidate checkout. Both binaries must reproduce the same
qualified outputs. Use the full benchmark above to check the other circuits.

```bash
(
  set -eu
  corpus="$(mktemp -d)"
  trap 'rm -rf -- "$corpus"' EXIT
  SCN_IR_CIRCT_RECEIPT_DIR="$corpus" \
    cargo test --release --locked --manifest-path engine/Cargo.toml \
    --test test_ir_streaming -- --test-threads=1
  test "$(find "$corpus" -name graph.scir -type f | wc -l)" -eq 25
  python3 tools/check_ir_circt.py "$corpus"
  mkdir "$REPORTS"
  for pair in {1..12}; do
    order=(before after)
    if (( pair % 2 == 0 )); then order=(after before); fi
    for version in "${order[@]}"; do
      taskset -c "$CPU" "$BINARIES/$version" "$corpus" 50 9 \
        > "$REPORTS/$pair-$version.json"
    done
  done
)
```

For each pair, check that case names and source, SystemVerilog and MLIR
digests match. Sum the `median_ns` values within each family for each
binary. Divide the before sum by the after sum, then report the median
and range of the twelve ratios. A ratio below one means the candidate
took longer. Each case uses nine samples of fifty compilations. Alternating
order reduces bias from running one version first. CPU affinity still
allows other processes to share that CPU. If the range crosses one, repeat
on an isolated CPU before attributing a change to the compiler. To locate a
slowdown, time parsing, verification, canonical printing and both emitters
separately. Keep those instrumented times separate from the release ratios.

## Ordered scalar simulation

For a graph of scalar words, call `graph.emit_simulation_sv()` in Python or
`ir::emit_sv::emit_simulation(&graph)` in Rust. The simulator evaluates
combinational words in definition order. Clocked stores and delays retain their
original reset and sample edges. Compare settled outputs at each clock.
Vector ports, stream operators and compound kernels require the ordinary
emitter. See [native equation graphs](equation-native-ir.md) for an example.

## Device targets and resource reports

`ScGraph.emit_sv_with_report(target, clock_mhz)` returns target SystemVerilog and
the device's resource report. The iCE40 and ECP5 emitters add a target header to
the generic RTL. Zynq can emit device-specific synthesis attributes.
`clock_mhz` must be positive.

| Target | Report |
| --- | --- |
| `ice40:UP5K` | `Ice40ResourceReport`: device `iCE40UP5K-SG48`, budgets (5280 logic cells, 30 RAM blocks, 8 DSPs) and, where calibrated, a static estimate. |
| `ecp5:LFE5U-25F-CABGA381-6` | `Ecp5ResourceReport` with the part's logic, register, memory and DSP capacities. |
| `zynq-ultrascale-plus:ZU3EG`, `zynq-ultrascale-plus:ZU9EG`, `zynq7:<device>` | `HeuristicResourceReport` with the existing heuristic and dense fold plan. The optional `calibrated_estimate` field is specific to a measured part and graph domain. |

Any other target, including `generic`, `ice40` and `ecp5`, raises `ValueError`.

**ECP5 and Zynq estimates.** A calibrated estimate names the pinned toolchain
and the reference clock used for routing. Zynq calibration covers
`zynq7:xc7z020clg400-1` and `zynq-ultrascale-plus:ZU3EG` for
`xczu3eg-sbva484-1-e`. ZU9EG and other Zynq-7000 parts use the heuristic
report. Core resource counts exclude the
timing harness. ECP5 uses packed `TRELLIS_COMB` elements and whole `DP16KD`
blocks. Vivado uses Slice LUTs on Zynq-7000 and CLB LUTs on UltraScale+, with
BRAM reported in BRAM36 tiles, including half tiles. The optional internal
timing bound describes the reference constraint. XCZU3EG constant-division
synapses use a minimum period derived from the measured training designs and
checked against a fresh independent cohort. A graph can have a resource
estimate without an internal timing bound. Dense estimates require the measured
dimensions and the same constant weights after quantisation. Outside the
measured domain the ECP5 report gives `static_estimate_reason` and the Zynq
report has only its heuristic fields.

The Rust counterparts are `emit_systemverilog_for_ecp5` and
`emit_systemverilog_with_calibration` in `ir::emit_sv`. Both use the same
embedded calibration as the Python report. The existing
`emit_systemverilog_with_target` continues to return the heuristic planning
report.

Run `python -m tools.fpga_calibration_export --help` for regeneration from
complete ECP5 and Vivado study directories. Supply the pinned corpus,
selection, engine and tool digests from the measurement record. For synapse
calibration, provide the plan digest for the separately measured non-power-of-two
stream lengths. The exporter verifies the original and supplemental receipts
before fitting and checks the independent measurements before replacing the
formatted Rust table. For the XCZU3EG division timing bound, pass the pinned
holdout plan and receipt with `--timing-floor-plan-sha256` and
`--timing-floor-receipt-sha256`.

Pass `--dense-supplement DIR PLAN_SHA256 RECEIPT_SHA256` to fit the Vivado
Dense logic and timing estimates with the signed dot-product and neuron word
widths. The supplement uses separate fitting and held designs. The exporter
checks each native measurement's digest and rejects overlapping geometries.

**The iCE40 estimate.** The original iCE40 models cover the following
structural forms.

| Block | Domain |
| --- | --- |
| `dense_forward` | 2-12 inputs, 2-8 neurons, data width 12-24 |
| `lif_step` | data width 12-32 |
| two encoders, `bitwise_and`, `decode` | stream length a power of two, 64-4096 |
| integer word `add`, `sub` | signed or unsigned width 8–32 |

The block must also be in the form the calibration measured, because
synthesis follows constants and ports:

| Block | Required form |
| --- | --- |
| dense | inputs an input port of `vec<rate,n>`; weights a constant rate vector; leak 16 and gain 256 as constants of `fixed<width,8>`; stream length 7, seeds 4660 and 4661, `y_min` 0 and `y_max` 300 |
| LIF | four distinct input ports of `fixed<width,8>`; fraction 8, rest 0, reset 0, threshold 256, refractory period 7 |
| synapse stream | two distinct `rate` input ports; seeds `0xACE1` and `0xBEEF`; both encoder outputs feed the AND, whose output feeds the decoder |
| integer word arithmetic | One wrapping operation whose result drives a single output. Operands are equal-width input ports, one input used twice, or one input and one in-range integer literal. |

A weight vector or leak/gain on a port builds a runtime multiplier, and other
constants can change the logic. Shapes outside the measured domain receive an
explanation such as `"operand source, type or parameter outside the calibration"`.
The calibrated block's result must drive the graph's only output. Rewiring the
calibrated block or exposing an additional output makes the estimate unavailable
(`"graph wiring outside the calibration"`).

Use the iCE40 Dense primitive when assembling RTL emitted for `ice40:UP5K`.
The resource feedback pipeline selects it from the emitted target header.
Manual bundling can pass `ice40=True` to `baseline_primitive_path` or
`baseline_primitive_text`. ECP5 and Zynq use the baseline Dense primitive
whose source was used to establish their calibration.

For Dense operations outside the calibrated form, `ice40:UP5K` uses a
constant-current lookup when the operation has at most 16 inputs. Each
population count selects the signed current obtained by interpolation
with division towards zero, even when the endpoints are reversed.
The lookup is evaluated during HDL elaboration.

At 12 MHz on the iCE40UP5K-SG48, the report also recognises exact measured
Dense, LIF and synapse graphs outside the original forms. The graph identity
includes the graph name, its port names, wiring, types, constants and
parameters. Valid source provenance annotations do not change that identity.
Exact graphs measured beyond capacity before routing have no timing estimate.
Changes to a measured graph or a different clock can require a new
synthesis and placement run. The original forms keep their existing estimates.

With an estimate, the report carries `logic_cells_estimated`,
`critical_path_estimate_ns`, `fits_logic_cells` and `meets_timing_estimate`.
Otherwise it carries none of these numbers, only `static_estimate_reason`.
Compositions, other word operations and graphs outside these domains use the
routed resource and timing checks.

**Calibration measurements.** The static estimate describes the empirical
envelope of the sampled out-of-context routes. The calibration uses Yosys 0.70
and nextpnr-ice40 0.6-3build5. Its measurements are recorded in
`benchmarks/results/ice40_up5k_calibration/designs.json`. Run
`tools/ice40_up5k_calibration.py --check` to refit the models and report their
coverage of the original recorded designs. The exact-graph estimates at
12 MHz are recorded in `engine/src/ir/ice40_qualified.tsv`, with the frozen
model and independent score digests in its header. The expanded study
covered 872 graph configurations and three placement seeds per configuration.
The estimates characterise the registered measurement harness. Package I/O
limits and final circuit timing are checked by resource feedback on the
actual emitted design.

- **Measurement:** each design is synthesised, wrapped in a five-pin
  shift-register harness, and placed and routed with seeds 1, 2 and 3.
  - Core logic cells are the routed logic cells minus the harness flip-flops.
  - A design whose harness does not fit the device is sized by its packed logic
    cells minus the harness flip-flops.
  - The critical path is the worst of the three seeds.
- **Dense weights:** constant rate weights quantise to Q8 by truncation, and
  synthesis removes a synapse whose code is zero (including negative weights,
  which clamp to zero). Every non-zero code costs the same. So the dense bound
  is fitted with every weight non-zero, the worst case, and smaller or zero
  weights only reduce logic. This is measured on the recorded geometries and
  weight probes, not proven.
- **Dense logic cells:**
  - a fit on n_in, n_out, n_in·n_out and n_out·width, scaled by its largest
    measured/fit ratio and an explicit 1.03 margin;
  - with each fitted design left out in turn, the refitted bound misses it by at
    most the leave-one-out figure that `--check` prints;
  - a fresh held-out set of off-grid geometries validates it.
- **Dense critical path:**
  - a fit on 1, n_in and n_in²;
  - the regressors were chosen on the fitted designs by leave-one-out coverage,
    then the tightest mean bound, then the fewest regressors;
  - this choice was made after the held-out margins of every candidate had been
    seen, and every candidate passes that held-out set (`--check` prints the
    table).
- **LIF:** the fit set touches the bound by construction, and the held-out
  widths validate it.
- **Synapse streams:** they are measured at every calibrated length, so their
  bound is checked on the whole domain. Their explicit 1.03 logic-cell margin
  was set after the length-512 result was seen. Other lengths are outside the
  domain: they measured up to 1.7x larger and 5x slower.
- **Timing:** it is nextpnr's static timing analysis of the core in its harness,
  not a measurement on hardware.
- **Integer word arithmetic:** separate width models for wrapping addition and
  subtraction use the largest fitted resource counts and worst routed paths.
  Fitting uses widths 8, 16, 24 and 32 and placement seeds 1, 2 and 3.
  Held-out runs vary literals, widths and seeds across signed and unsigned
  words and both operand orders. Addition used its full estimated cell
  count in some held-out designs. Use the routed checks for each placement
  and literal to detect any use above the sampled envelope.
- **Fit verdict:** `fits_logic_cells` compares the estimated core cell count
  with the device capacity. `meets_timing_estimate` compares the estimated
  path with the requested clock period. The routed checks evaluate logic utilisation,
  timing and direct package pin capacity for the actual design.

Use the [`resource-check` command](cli.md#hardware-mode) to judge a graph
against actual Yosys and nextpnr runs on iCE40 and ECP5, or Vivado on Zynq.

## Constant representation

Floating constants are scaled using their declared binary point and truncated
toward zero. Signed and unsigned integer constants already denote encoded raw
words. Scalar widths, vector element widths and vector lengths are preserved
in generated buses. Non-finite floats, overflow, malformed scalar/vector shapes
and invalid word geometry are rejected instead of being saturated or silently
narrowed to 16 bits. `rate` retains its Q8.8 storage; probability clipping occurs
at the encoder boundary.

When a raw integer constructor could otherwise be read as a float or another
integer variant, the printer uses `i64(N)` or `u64(N)`. In particular,
`sc.constant i64(1) : rate` means the raw Q8.8 word 1; legacy
`sc.constant 1 : rate` retains its historical real-valued meaning of 1.0,
encoded as 256. Both explicit tags preserve their constructor across text
round-trips and refuse malformed or overflowing literals.

## Clocked streams and packed words

`bitstream<N>` denotes one physical bit per clock with a positive observation
window of N clocks. Its length is temporal, not a 64-bit packed storage width.
`u<W>`, `i<W>` and `bool` denote packed words; vectors concatenate their element
buses. AND and XOR preserve the operand type and require identical shapes,
including identical temporal window lengths.

`sc.popcount %input : u64` counts the actual physical width of a packed word
combinationally. The MLIR emitter adds adjacent bits in a balanced tree.
At an odd level, the last operand moves to the next level unchanged.
For example, five bits require two pairwise adds, one add of the two
sums and one final add of the fifth bit. A single bit needs no adder.
The emitter writes each level directly with constant auxiliary space
for the tree, excluding the generated text.

For a temporal stream, `sc.popcount` accumulates samples present immediately
before rising clock edges over consecutive, non-overlapping windows. The completed
count becomes visible after the final edge and holds until the next completed
window. A vector of temporal streams counts all its lanes on each edge.
Asserting active-low reset clears phase, the partial sum and the held result
asynchronously, including between clock edges. The first window begins at the
first rising edge following reset release.

`sc.decode %input : rate`, exposed as Rust `ScGraphBuilder::decode` and Python
`ScGraphBuilder.decode`, performs the same observation and returns signed Q8.8
storage containing `floor(count * 256 / observations)`, from 0 through 256.
The denominator is the packed bus width, or the number of stream lanes times
its temporal window length. Counting and scaling preserve all intermediate bits;
the result is a normalised probability, not integer division of a count by its
window. A decoded Rate can feed another encoder without losing its binary point.
`div_const` retains unsigned integer division of a finite packed integer word,
returning the low 64 quotient bits after full-width division. It rejects a zero
divisor, invalid bus geometry and probability or temporal-stream operands.
Signed integer storage is interpreted as an unsigned bit pattern.
Count or decode a temporal stream before dividing its result. Integer division
does not perform fixed-point normalisation.

Encoders register their output bit on the rising edge. A downstream counter
on that same edge therefore consumes the preceding registered bit. The first
encoder-fed window includes the reset-defined zero prefix; subsequent windows
are contiguous. This pipeline latency also applies when a decoded result feeds
a new encoder. The encoder retains its existing deterministic 16-bit LFSR and
strict comparison; decoding does not establish independent random samples.

The Rust public builder, text parser/printer, Python bridge and direct
SystemVerilog emitter share these contracts. Primitive CIRCT lowering uses
HW/Comb/Seq operations, with signed probability clipping and asynchronous
register resets. Compound neuron lowering and complete compiler acceptance
remain separate from the primitive numerical checks.

Target resource reports remain compiler planning estimates. Temporal counting
includes the declared phase, accumulator and held-count storage before synthesis
optimisation. Packed counting is combinational. LUT and critical-path heuristics
are not post-synthesis utilisation or timing measurements; use synthesis and
post-route reports for platform capacity or clock-frequency decisions.

## Explicit scalar words

`ScGraphBuilder.word(WordOp)` in Rust and the Python `word_*` builder methods
construct typed scalar circuits. Both SystemVerilog and CIRCT emission implement
the same operations. A stored instruction retains its operands, result geometry,
rounding mode and saturation bounds:

```text
sc.graph @square_q8 {
  %0 = sc.input "x" : i16
  %1 = sc.word resize %0 : i32
  %2 = sc.word mul %1, %1 : i32
  %3 = sc.word round %2, 8, half_even : i32
  %4 = sc.word clamp %3, -32768, 32767 : i32
  %5 = sc.word resize %4 : i16
  %6 = sc.word bitcast %5 : fixed<16,8>
  sc.output "square" %6
}
```

Arithmetic requires identically typed raw integers (`iN` or `uN`). `add`, `sub`,
`mul` and `neg` retain the low N bits; they do not saturate. To preserve a full
product, resize both operands before multiplication. `div` truncates toward
zero for signed integers; `rem` has the numerator's sign. Both return zero for
a zero divisor. Signed minimum divided by minus one wraps to the same minimum.
Variable division uses an exact restoring circuit, including words wider than
64 bits; it does not approximate division using a rounded reciprocal.

`and`, `or`, `xor`, `not`, `shl`, `lshr` and signed-only `ashr` operate on bits.
Shift counts are unsigned physical words, even when the input type is signed.
A count at least N yields zero for logical shifts or sign fill for `ashr`.
`cmp_eq`, `cmp_ne`, `cmp_lt`, `cmp_le`, `cmp_gt`, `cmp_ge` produce `bool`; ordering
uses operand signedness. Python spells these `word_compare("lt", lhs, rhs)`.

| Operation | Python method | Meaning |
|---|---|---|
| `resize` | `word_resize(input, ty)` | Sign/zero extend according to the input type, or discard high bits |
| `bitcast` | `word_bitcast(input, ty)` | Preserve physical width and bits, changing scalar interpretation |
| `select` | `word_select(condition, true, false, ty)` | Boolean condition, identical scalar branch types |
| `round` | `word_round(input, shift, mode, ty)` | Divide by `2**shift` with explicit rounding and no intermediate overflow |
| `clamp` | `word_clamp(input, min, max, ty)` | Inclusive saturation at ordered, representable signed-64-bit literal bounds |

A bitcast does not rescale fixed-point data. Arithmetic on `fixed<width,frac>`
or `rate` therefore requires a bitcast to an integer first, followed by explicit
rescaling at the source-defined boundary. Temporal bitstreams and vectors are
not scalar words. Boolean conditions must be `bool`, not a numeric 0/1 word.

Rounding names are `floor`, `toward_zero`, `half_up` (ties toward positive
infinity), `half_away` (ties away from zero), and `half_even`. A zero shift is
identity; otherwise the shift is less than N. `clamp` is separate from arithmetic
so that the equation frontend can preserve the original commit boundaries.
An evidence packet can bind these word operations to the emitted RTL and its
independent bounded reference.
These word operations provide arithmetic circuits; they do not by themselves
establish arbitrary equation, integration-method or state-machine lowering.
Word add and subtract graphs within a measured device domain can receive
calibrated resource bounds. Use synthesis and post-route reports for actual
utilisation and timing of the complete FPGA design.

Module and port names must be ASCII HDL identifiers. SystemVerilog
keywords match the entire name and are case-sensitive. For example,
`wire` is invalid, while `WIRE` and `wire_in` are valid. CIRCT reserves
the exact name `SYNTHESIS` for both modules and ports.

Ports must be unique across inputs and outputs. The compiler reserves
`clk`, `rst_n`, names starting with `sc_`, `encode_`, `decode_` or `dense_`,
and names starting with `v` or `c` immediately followed by a digit.
A name starting with `u_` is reserved when the part after the last
underscore consists of one or more digits. For example, `u_enc_0` is
reserved and `u_out` is valid. Verification and both emitters report
collisions and preserve accepted names.

Clamp bounds use the signed-64-bit literal interface even for a wider data
word. Bounds above `2**63 - 1` or below `-2**63` cannot be supplied; the Python
native boundary raises `OverflowError` before appending an operation. A wide
word can still be clamped to a representable interval. Wider bound literals
require a future width-tagged constant interface.

All declared input, constant and word-result types are checked even when the
value is unused. Widths and vector counts must be positive, fixed-point
fractions must be smaller than their width, and the total physical width must
fit positive Verilog indexing. Vector nesting is limited to 64 wrappers and
checked before either text constructor recurses. Exhausted parsed value IDs
produce a parse diagnostic instead of wrapping the parser allocator.

## Native identifier allocation

Rust `ScGraph::try_fresh_id()` returns `Result<ValueId, ValueIdExhausted>`.
It reserves an identifier without appending an operation. Identifiers run from
zero through `u32::MAX - 1`; the counter value `u32::MAX` represents exhaustion
and is never allocated. A sparse graph loaded from text can reach this boundary
without containing billions of operations. Refusal leaves the counter and every
operation unchanged, so the graph remains printable, verifiable and emit-ready.

The existing `ScGraph::fresh_id()` and builder method signatures are retained.
`fresh_id()` panics with `SC IR value ID space exhausted` before mutation if
no identifier remains, consistently in debug and release builds. Callers that
extend externally supplied graphs should use `try_fresh_id()` and handle its
error. A panic-aborting application cannot recover from the legacy call.
The Python graph API does not expose either allocator or a builder resumed from
a parsed graph; this addition is a native Rust API, not a new Python method.

Division by the constant one preserves the unsigned physical input bits, even
for a signed constant. Both backends lower this identity to explicit zero
extension or low-bit extraction for the destination width. This also applies
to the scaling division in a one-tick decode; it does not change reset or
window-completion timing.

## Scalar register transactions

Rust `ScGraphBuilder::state(initial, ty)` and Python `state(initial, ty)`
declare current register storage. The initial value must be an earlier scalar
constant of exactly the same type. Supported storage types are `bool`, `rate`,
`fixed<width,frac>`, `iN` and `uN`, with widths from 1 to 64 bits. Floating reset
constants use the existing quantisation toward zero; integer constants are
already raw words. Wider arithmetic intermediates remain available through
explicit word operations and must be converted to the state type before storage.

Each register requires exactly one `store(state, next, enable)` binding.
Python defaults enable to `None`; Rust uses `Option<ValueId>`. A present control
must be `bool`: false holds the current value and true permits the update.
The next value must match the complete state type, including binary point and
signedness. A store returns a unique terminator identifier, which cannot feed
an output, arithmetic, another store or a state declaration. Outputs also remain
non-value terminators. Missing or duplicate drivers, non-State targets and
malformed types are errors from verification and both emitters.

All registers capture their next values simultaneously on the rising edge of
`clk`. Each expression observes the preceding committed state until that edge;
a two-state swap therefore exchanges both values without sequential overwrite.
Active-low `rst_n` restores every initial word asynchronously, including pulses
between edges, and takes priority over enable. Direct SystemVerilog uses
nonblocking assignments; CIRCT uses `seq.firreg` and an explicit hold mux when
enabled. Register feedback does not introduce combinational SSA cycles.
The evidence packet checks enabled updates, holds and reset values at clock
edges against the independent reference. Its proof depth bounds the checked
input sequences.

```python
from sc_neurocore_engine.ir import ScGraphBuilder

b = ScGraphBuilder("accumulator")
enabled = b.input("enabled", "bool")
zero = b.constant_i64(0, "i16")
one = b.constant_i64(1, "i16")
current = b.state(zero, "i16")
next_value = b.word_binary("add", current, one, "i16")
b.store(current, next_value, enabled)
b.output("count", current)
graph = b.build()
assert graph.verify() is None
```

The lossless text records every binding and the absence of enable explicitly:

```text
%0 = sc.constant -320 : fixed<16,8>
%1 = sc.state %0 : fixed<16,8>
%2 = sc.store %1, %1, enable=none
```

Resource planning adds each declared register's width to the flip-flop estimate
and one width of mux logic for an enabled store. These are static estimates;
board resource usage, clock frequency and routed timing require actual synthesis
and implementation reports. Register transactions provide an IR building block;
they do not establish general equation, integrator, event or RNG lowering.

## Runtime checks

Use `ScGraphBuilder.runtime_check` in Rust or Python to attach a simulation check to a Boolean predicate.

```text
%0 = sc.input "condition" : bool
%1 = sc.input "enabled" : bool
%2 = sc.check overflow, %0, enable=%1
```

The check runs when its optional Boolean enable is true. Use `enable=none`
for an unconditional check. A false active predicate terminates simulation
with the declared `overflow` or `domain` category. The instruction produces
no data value. The direct Verilog and CIRCT emitters guard the check under
`SYNTHESIS`, which leaves the compiled data interface available for a bounded
equivalence proof. The evidence packet records the observed simulation exit
and its agreement with the independent reference.
