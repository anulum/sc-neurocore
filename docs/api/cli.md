<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — The command-line interface -->

# Command-Line Interface (`sc-neurocore`)

The SC-NeuroCore command-line interface is an `argparse` package rooted at
`src/sc_neurocore/cli/`. The installed entry point remains
`sc_neurocore.cli:main`, so existing console-script integrations do not change.
The equivalent module invocation is:

```bash
python -m sc_neurocore.cli
```

The CLI is a Python control plane. It validates input, dispatches work, writes
artefacts, and reports downstream status. Numerical kernels and hardware
generators retain their own Python/Rust/Julia/Mojo/Go parity obligations; the
argument parser itself has no compute-kernel counterpart.

## First successful path

Start by inspecting the installed runtime:

```bash
sc-neurocore info
```

The command reports the package and Python versions, the optional Rust engine
version and SIMD tier, and installed NumPy/JAX versions without importing
optional dependencies merely to discover their metadata.

Top-level help groups the product into five modes:

```text
Model     info, compile, compile-nir, compile-ir, evidence-packet, hardware-path, serve,
          map-nir
Hardware  deploy, collect-synthesis, resource-check, scnir, formal, hub-init
Studio    studio and studio-* operator commands
Data      dataset manifest, dataset verify, dataset split, dataset verify-dvs-projection, codec
Maintain  benchmark, preflight
```

Only top-level command names are shown initially. Use progressive disclosure
for command-specific options:

```bash
sc-neurocore compile-nir --help
sc-neurocore formal --help
sc-neurocore studio-bootstrap-admin --help
```

## Installation and entry-point contract

`pyproject.toml` registers:

```toml
[project.scripts]
sc-neurocore = "sc_neurocore.cli:main"
```

The three supported invocation forms are equivalent:

```bash
sc-neurocore --version
python -m sc_neurocore.cli --version
python -c 'from sc_neurocore.cli import main; raise SystemExit(main(["--version"]))'
```

`main()` returns an integer status and accepts an optional explicit argument
sequence for embedding and tests. With no sequence it reads `sys.argv`,
preserving the original console-script contract.

## Command reference

### Model mode

| Command | Purpose | Primary downstream surface |
| --- | --- | --- |
| `info` | Report runtime and optional-engine status | package metadata and `sc_neurocore_engine.simd_tier()` |
| `compile` | Lower an ODE system into Verilog and optional HLS C++ | equation builder/compiler, HLS exporter, optional Yosys adapter |
| `compile-nir` | Lower NIR/ONNX into RTL, SC-NIR metadata, manifests, and optional handoff audit | NIR bridge and SC-NIR writers |
| `compile-ir` | Emit one IR graph as SystemVerilog with its guarantee summary | engine IR verifier and emitter, `sc_neurocore.compiler.guarantee_summary` |
| `evidence-packet export`, `evidence-packet verify` | Write or check a hash-bound evidence packet for a supported IR graph | `sc_neurocore.safety_cert.evidence_packet` |
| `hardware-path` | Take one catalogue model through its capability gate, RTL, bit-exact co-simulation, guarantee summary and synthesis, or list the supported set | `sc_neurocore.studio.hardware_path` |
| `serve` | Serve a NIR graph over the spike-stream protocol | `sc_neurocore.serve.SpikeServer` |
| `map-nir` | Emit deterministic target-mapping evidence | NIR silicon-mapping writer |

Compile an equation:

```bash
sc-neurocore compile \
  'dv/dt = -(v - E_L) / tau_m + I / C' \
  --threshold 'v > -50' \
  --reset 'v = -65' \
  --params 'E_L=-65,tau_m=10,C=1' \
  --init 'v=-65' \
  --module-name lif_demo \
  --testbench \
  --output build/lif
```

Before writing any output, `compile` checks the encoded quantities in
the selected format. For adaptive RTL it checks both datapaths. For
example, a Q8.8 word would turn the constant 140 into −116. The command
reports that change and exits with status 1. Use a wider format such as
`--data-width 32 --fraction 16` for that model.

For coupled states, quote the whole system as one argument. Separate
derivatives and reset assignments with semicolons or newlines. Use commas
for finite parameter and initial values. Declare each derivative once and
assign each name at most once per option.

```bash
sc-neurocore compile 'dv/dt = I; du/dt = v - u' \
  --threshold 'v >= 3' --reset 'v = 0; u = u + v' --init 'v=1,u=0' \
  --module-name pair --testbench -o build/pair
```

At the default timestep of 1, the pair spikes 67 times in 200 steps.
The last reset reads both integrated values, so the final states are
`v = 0` and `u = 5` (raw Q8.8 words 0 and 1280).

With `--testbench`, `tb_lif_demo.v` reports the spike count and final state
after 200 logical steps. In `build/lif`, run `iverilog -o sim lif_demo.v tb_lif_demo.v && vvp sim`.
The default current is 1.0. Use `--testbench-current -0.5` to generate the
bench with a different constant input. The current must be finite and fit
the signed input format. For example, Q1.15 accepts −1 but excludes +1.
Add the plusarg `+vcd` (`vvp sim +vcd`) to also write the waveform
`tb_lif_demo.vcd` in the working directory; without it the run writes no file.

Use `--control-ports` for a module that a generated wrapper drives. It has an
active-high reset `rst` and an enable `en` in place of `rst_n`.
`--param-ports E_L,tau_m` carries the named parameters on the inputs `P_E_L`
and `P_TAU_M`. The [port table](compiler.md#ports-for-a-wrapper) describes every
port. Both options exclude `--testbench` and `--adaptive-precision`, which drive
the standalone module.

### Check a range before writing RTL

The equation compiler warns about loss it can demonstrate at zero input
from the initial state. Requesting a report, an input range or a proof
switches to range analysis. Any state, drive or parameter port left
unspecified can then take any value of its signed word.

```bash
sc-neurocore compile 'dv/dt = 10 * I' --method map \
    --arithmetic-range I=-12:12 --require-arithmetic-fit \
    --arithmetic-report -o build/
```

In Q8.8 the product fits for this whole interval. Extend it to `I=-13:12`
and the proof fails before any output file is replaced. Without the strict
flag the compiler still writes RTL. Each report is one line of JSON on
standard error, with separate entries for the two adaptive datapaths.
For repeated losses at the same location, the first substep and codes
appear with the count and the largest required width.
The low-precision drive follows the wrapper's signed shift and saturation.
A registered product needs the history of the pipeline, so its report is
`unknown`. A pipeline request that inserts no registers still allows a proof.
Rounded operands appear separately from overflow. See the
[verdicts and examples](compiler.md#check-intermediate-arithmetic).

### Datapath modes

`compile` supports three explicit datapath modes:

- Standard RTL (default).
- Pipelined RTL via `--pipeline auto|N` or named
  `--pipeline-points _mul0,_mul1`.
- Dual-datapath adaptive precision via `--adaptive-precision` and LP/HP
  width/fraction or named precision options.

Optional `--emit-hls` produces `MODULE.hls.cpp` beside the Verilog source.
This separate Euler template takes the timestep and free parameters as
inputs. It applies `--hls-threshold` to the first declared state and
subtracts it on a spike. The RTL options `--threshold` and `--reset` only
control the Verilog path.

The C++ type matches the signed RTL input word. For example, the following
command emits `ap_fixed<24,14>` with ten fractional bits.

```bash
sc-neurocore compile 'dv/dt = I - v' --data-width 24 --fraction 10 \
  --emit-hls --hls-tool vitis --hls-threshold 0.5 -o build/hls
```

For adaptive RTL, the companion uses the HP input format, including the
mantissa format for a block precision. The C++ kernel runs at this single
precision. It does not model switching or pipeline latency. Select
`--method euler` (the default) and a finite threshold in the signed range.
For Q1.15, use a threshold such as 0.5 because the default 1.0 is outside
the range. A refused HLS conversion exits with status 1 before writing RTL,
C++ or a testbench.

`--synthesize` runs Yosys on the `MODULE.v` it wrote, for the open-source
targets (`ice40`, `ecp5`), and writes `MODULE.json`; when nextpnr is installed
it also places and routes. A Yosys run that fails exits with status 1; a host
without Yosys skips synthesis and says so. Vivado targets report that they
require their vendor flow. A tool takes the time it needs; `--timeout-seconds`
ends one that runs longer, and the command then exits with status 1.

Compile a NIR graph with an explicit fixed-point format:

```bash
sc-neurocore compile-nir model.nir \
  --module-name cortical_network \
  --data-width 16 \
  --fraction 8 \
  --interconnect auto \
  --source-kind lfsr \
  --T 512 \
  --audit-handoff \
  --output build/cortical_network
```

`compile-nir` accepts `.nir` files; it does not read ONNX models. It rejects `data-width <= 1`, negative
fractions, and `fraction >= data-width` before loading the graph. Generated
bundles include the top module, neuron modules, weight ROM, stochastic source
modules, hierarchy boundary modules when present, `scnir_document.json`,
`scnir_source_manifest.json`, and `circuit_timing.json`, which says how many steps the
spikes come behind their input and which loops are late. Folded builds additionally write
`folded_metrics.json`.

Compile an IR graph and record what each operation is guaranteed by:

```bash
sc-neurocore compile-ir encoder_demo.ir --output build/encoder_demo
```

`compile-ir` reads IR text (`sc.graph @name { ... }`), refuses a graph that does
not parse or fails IR verification, and writes `NAME.sv` with
`NAME.guarantees.json` and `NAME.guarantees.txt` beside it. The summary gives each
operation one or two classes: `FORMAL` (a library module with its own tracked
SymbiYosys job whose harness proves exactly the instance's parameters, with mode,
depth, engine, assertion count, assumptions and parameters), `PROVEN AT OTHER
PARAMETERS` (the module's job proves other parameters than the instance uses; both
sets and the differing names are given), `CO-SIMULATED ONLY` (a library module whose emitted RTL is simulated against its
Python reference by a committed test), `PROBABILISTIC` (a stochastic-bitstream
estimate with its stream length and seed; no error bound is established for LFSR
streams yet) or `NONE` (inline logic or wiring). The same summary is available from
Python through `sc_neurocore.compiler.guarantee_summary.summarize_graph`.

Ordinary compilation leaves proof transforms off. Its JSON summary records an
empty `proof_transforms` list beside the SHA-256 of the emitted SystemVerilog.
The text summary reports that no proof transforms were applied.

To prove the graph outputs through a bounded sequence of input frames, add
`--equivalence-depth` and put SymbiYosys, Yosys and `yosys-abc` on `PATH`.

```bash
sc-neurocore compile-ir encoder_demo.ir --output build/encoder_demo --equivalence-depth 10
```

The check accepts inputs, outputs and constants joined by encoders, LIF steps or
DCLS layers at their exact formal library parameters. The frame depth includes
two reset clocks. It must allow the longest input-to-output delay to become
observable. The solver has 300 seconds by default. Use `--equivalence-timeout`
to change that limit for a particular graph.
The two summaries carry the graph verdict, checked bound and reset convention.
The JSON also records the exact DUT and reference hashes. A failed or
inconclusive proof, or a missing tool, writes its verdict and exits with status
one. Invalid graphs and depths are rejected before writing output. See
[bounded user IR equivalence](formal_equivalence.md#bounded-user-ir-equivalence).

Write and check the evidence packet of a supported graph:

```bash
sc-neurocore evidence-packet export dense.sc --output build/dense_packet \
  --pnr-timeout-seconds 900
sc-neurocore evidence-packet verify build/dense_packet
```

Verification requires the core files written by every export in the manifest
and checks every listed file against its recorded SHA-256 and size.
When transferring a particular export, keep its printed manifest SHA-256
in a separate trusted record. Pass that digest to verify both the packet
contents and the export identity.

```bash
sc-neurocore evidence-packet verify build/dense_packet \
  --expected-manifest-sha256 "$EXPECTED_MANIFEST_SHA256"
```

`evidence-packet export` accepts a single Dense layer or graphs accepted by
its independent simulation reference. These graphs can include encoders, refractory LIF,
DCLS, packed and temporal bit operations, arithmetic, typed words, register
transactions, runtime checks and the three Q8.16 kernels with constant operands. Arithmetic
packets record signed layouts, encoded coefficients, divisors and reduction
modes. Typed word records include result types and opcode attributes. A
temporal packet records its window size and the number of observations per count.
For longer windows, use `--cycles` to reach the minimum reported by the
exporter. That minimum includes reset and upstream clock latency.
It refuses an output directory that
exists and is not empty, and it needs Icarus Verilog. The packet holds the IR and
SystemVerilog, the guarantee summary, `parameters.json`, a co-simulation of the
emitted top level against the Python bit-true reference (`--cycles`, default
256), the committed formal jobs of the modules involved run in a scratch copy, a
synthesis report (`--target`, default `ice40`), tool and source versions, a
boundary statement and `manifest.json`.

A standalone Dense packet includes the exact simulated primitive files.
An admitted graph packet includes the complete simulation source and testbench.
Verify the packet with `evidence-packet verify --expected-manifest-sha256`
and the independently recorded digest before running the following Bash
commands from the packet directory:

```bash
(
  set -e
  top=$(jq -r '.replay.top' cosim/verdict.json)
  mapfile -t sources < <(jq -r '.replay.sources[]' cosim/verdict.json)
  binary=$(mktemp)
  trap 'rm -f -- "$binary"' EXIT
  iverilog -g2012 -s "$top" -o "$binary" "${sources[@]}"
  vvp -n "$binary"
)
```

Dense `ROW` records contain the spike vector, signed membrane words,
`running` and `run_done`. Graph `SCN_GRAPH_TRACE` records contain the cycle
index and hexadecimal words in output-port order. Compare the replayed
rows with `cosim/rtl_trace.json`. For a checked graph, compare the simulator
exit status with `runtime_checks.exit_status` in `cosim/verdict.json`. On
an expected failure, the final `SCN_GRAPH_PHASE` marker and fatal diagnostics
identify the phase and check kinds recorded in `runtime_checks.observed_failure`.

On iCE40, ECP5 and both Zynq profiles the exporter
also places and routes the design out of context using the same backend as
`resource-check`. Timing is judged at `--clock-mhz` (default 12), and the required
`--pnr-timeout-seconds` limits each routing tool run. The packet records
`synthesis/pnr_report.json` and `synthesis/estimate_vs_real.json` where the
routing flow is available. Verification checks the routing verdict, clock,
resources and estimate comparison against the retained report and checks that
the JSON and text summaries agree. Each claim and limitation must appear
under the corresponding heading and in the order recorded in JSON.
The synthesis summary records `router_completed` separately from the budget
verdict. An iCE40 design that exceeds device capacity retains its measured
packed count and violation, with the missing completed route listed under
`This packet does not establish`. Use `resource-check` as the build gate. Packet verification
checks the integrity and consistency of the exported observations.
The verifier also derives co-simulation
agreement and the first difference from the saved traces. It checks
published formal outcomes against the retained reports and library solver
logs, and matches the reported mode, depth and engine to each retained
SymbiYosys job. A packet for a graph with an independent reference records the exact
elaborated simulation source and the outcome of bounded equivalence. The
default proof depth reaches the first observable result.
Use `--equivalence-depth` to request more frames. A legal encoder seed outside
the formal envelope still gets co-simulation and an unavailable proof record.
An explicit proof depth for such a graph makes export fail.

A completed iCE40 route records `replay` in `synthesis/pnr_report.json`.
Verify the packet against its independently recorded digest and copy
`replay.root` into an empty working directory. Use the recorded tool
versions. To reproduce synthesis, run each of the three scripts in order:

```bash
yosys -q -s synth_core.ys
yosys -q -s synth_harness.ys
yosys -q -s merge_harness.ys
```

Run the recorded `replay.router` with the ordered `replay.arguments` to route
the rebuilt `harness.json`. For a router-only replay, start with the retained
`harness.json`. Compare the new `report.json` utilisation and clock fields
with the original measurements for the out-of-context UP5K SG48 harness.

For a completed ECP5 route with complete measurements, the replay directory
holds `synth.ys`, `design.json` and `route.json`. The packet also retains the
exact target RTL at `synthesis/target.sv`. After verification, copy the replay
files to a new directory and copy the target RTL there as `design.sv`. Run
`yosys -q -s synth.ys` to regenerate the mapped netlist, or use the retained
`design.json` directly. Run the ordered arguments from `replay.arguments`
with the recorded `nextpnr-ecp5` version, then compare the packed resources
and clock fields against the original `route.json`. This is the pinless
LFE5U-25F-CABGA381-6 flow with seed 1.

For a completed Vivado route on Zynq-7000 or Zynq UltraScale+, verify the
packet against its independently recorded digest. Copy `target.sv` and
`route.tcl` from `replay.root` into an empty working directory. Run
`replay.tool` with the ordered `replay.arguments` from that directory using
the Vivado version in `toolchain.vivado`. Compare the part in
`vivado_design.tsv`, packed resource counts in `vivado_utilization.txt` and
setup results in `vivado_timing.tsv` with the original capture. Vivado runs
out of context, without a board.

When a graph contains `sc.check`, the packet records its Boolean conditions
and enable signals. If the reference predicts a failure, Icarus must stop
with the matching category and phase. The traces contain the completed
cycles preceding that exit. Bounded proof covers synthesised outputs when
present. A packet for a graph with effects only records the simulation result
and an unavailable graph proof.
A formal job, synthesis or place and route whose tools are
missing is recorded as unavailable with the reason. When the declared
files can be resolved, the packet retains the SymbiYosys job and its inputs.
In each job record in `formal/formal.json`, `replay.root` is relative to the
packet. Copy that directory into an empty working area. From the copied
`replay.workdir` run `sby -f` with `replay.job` as the argument, using the
recorded tool versions. Verify the packet against the export digest before
running the sources. Replay requires literal, checkout-relative input paths
that can be reproduced by the retained files. An unavailable or timed-out
result still describes the original run conditions.

A passing bounded graph proof records its replay in
`formal/graph_equivalence.json`. Copy that record's `replay.root` into
an empty working area and run the same SymbiYosys command from its
`replay.workdir`. The four files are the job, miter, DUT and reference used
in the original proof. The verifier binds the retained copies to
`cosim/simulation.sv` and `formal/graph_reference.sv`. Compare the replay
verdict at the recorded depth with the recorded tools.

`evidence-packet verify`
re-hashes every member and exits with status 1 on a missing, extra, altered or
symbolically linked member, a directory that holds no member, an entry that is
not a regular file, a manifest digest mismatch, or a mismatch with the
independently supplied digest. For retained formal replays, each job path and
declared source digest must match the manifest. A given replay member belongs
to one job, and hash-only formal reports remain readable. Export exits with
status 1 when the input cannot be read, is refused, the co-simulation differs,
or the graph has a bounded counterexample.

Take one catalogue model from its schema to synthesis:

```bash
sc-neurocore hardware-path LapicqueNeuron --q-format Q16.16 --integrator map \
  --target ecp5 -o build/lapicque
sc-neurocore hardware-path --list
```

`hardware-path` checks the model's capability matrix, writes its RTL and
compile traceability, co-simulates the RTL against the generated bit-true C
kernel (`--current`, default 10.0; `--steps`, default 128; then a fixed stress
schedule), writes `guarantees.json` and `guarantees.txt`, and synthesises with
Yosys (`--target`, default `ecp5`). For `ice40` and `ecp5` with nextpnr
installed it also places and routes; otherwise place and route is recorded as
not run with the reason. `--q-format` and `--integrator` default to the
model's own defaults; `--params name=value,...`, `--dt` and `--module-name`
are passed to the configuration. The output directory must be new or empty.

Catalogue runs use `--function-lowering v2` by default. To reproduce an older
circuit with lookup tables, add `--function-lowering lut-v1`. The setting
applies to both the RTL and the reference kernel. The command rejects an
explicit function choice with `--list` or `--equation`.

It exits with status 0 when every stage completed and 1 on any refusal, which
it prints with its stage and code; except for an occupied output directory,
the refusal is also recorded in `hardware_path.json` and `hardware_path.txt`.
`--list [MODEL ...]` prints, for the named models or the whole catalogue,
whether this host can run the path and, if not, the operation and reason;
deriving the whole catalogue takes minutes. The model-level supported set is
generated into the [supported-set table](../_generated/hardware_path_support.md).
See the
[compiler API](compiler.md#37-one-command-hardware-path-of-a-catalogue-model)
for the stages and the boundary statement.

Use `hardware-path --equation model.json -o DIR` for an ordered authored
model declaration. The JSON supplies the equations, parameters, step and
integration method. See the [authored equation example](compiler.md#38-one-command-hardware-path-of-an-authored-equation)
for the supported fixed-point contract and artefacts.

Serve and map a graph:

```bash
sc-neurocore serve model.nir --port 8123 --dt 1.0
sc-neurocore map-nir model.nir \
  --hardware-targets loihi2,spinnaker2,akida \
  --T 256 \
  --output build/silicon-map
```

`serve` answers until Ctrl-C ends it; it then says so and exits with zero.

### Stochastic design-space sweep

`evidence-packet sweep` compiles a unipolar dot-product workload for each
requested bitstream length and seed policy. Separate and shared seeds are
the defaults. Include `--seed-policies separate shared phase-spaced` to
compare deterministic phase offsets from a uniform base phase. Prepare a workload JSON
with fixed input vectors and one weight vector per output. For example,
`{"inputs":[[128,192],[32,224]],"weights":[[192,64]]}` represents Q8.8
probabilities. The raw word 256 encodes one.

```bash
sc-neurocore evidence-packet sweep workload.json -o sweep.json \
  --lengths 16 64 256 --trials 32 --target ecp5 --clock-mhz 12 \
  --max-encoder-bias 0.1 --timeout-seconds 180
```

For classification, include one zero-based label per input row and at least
two output weight rows. For example, use
`{"inputs":[[256,0],[0,256]],"weights":[[256,0],[0,256]],"labels":[0,1]}`.
Add `--minimum-accuracy 0.80` to require 80 percent seed-mean accuracy
on this fixed workload. A point passes that check when the confidence
interval's lower bound reaches the floor. Its upper bound falling below
the floor is a violation. An interval spanning the floor leaves the point
undetermined. A larger trial count narrows the interval.

Add `--binary-baseline` to compile, simulate and route the same workload
as fixed-point hardware on the same target and clock. The report includes
raw registered scores, the emitted IR and RTL, digests and the route and
switching estimates. A requested baseline must pass routing for a zero exit.
A definite baseline routing violation exits 1. An unresolved route exits 2.

The sweep routes a compact interface with nine bits per raw Q8.8 operand
and one minimum-width integer score per output. The report includes the
representative score IR and RTL and digest. Every simulated score is checked
against the full diagnostic circuit on the same rising edge.

Add `--measurement-harness` to include the binary baseline and generate
the same serial transaction interface for it and each representative
stochastic core. The report contains standalone RTL and an executable
Icarus testbench for each wrapper. The wrapper check confirms the exact
serial score, the trigger window and the capture edge. The existing
routing verdicts describe the score cores.

The JSON records trial seeds and source digests, correlated and marginal
error contributions, exact model expectations and sampled seed-mean
confidence intervals. It also records the route verdict for
the first draw of each configuration, and estimates of dynamic power and
energy from the simulated VCD. `--seed` makes the sampling schedule repeatable.
`--max-encoder-bias` limits the absolute observed mean bias of each operand
for each workload row. A mean signed product error of zero can still hide
opposite biases in different rows, so each row has its own check.
`--confidence` applies to each interval. `--voltage` and `--process-nm`
set assumptions of the power model. Pareto indices refer to feasible points
in the report. The command exits 0 when at least one point is feasible, 1 on
RTL disagreement or when all points violate a check, and 2 when feasibility
cannot be determined or execution cannot start.

### Compare repeated FPGA rail captures

Use a sweep exported with `--measurement-harness` and a capture manifest
that identifies the sweep, the acquisition setup and the CSV captures.

```bash
sc-neurocore evidence-packet reduce-power sweep.json capture.json --point 0 -o energy.json
```

The command integrates the declared rail's gross energy during each verified
busy window, then compares the means and their acquisition bounds. It
requires a new output file and exits 2 on invalid evidence or a file
error. A report retains the capture's declared source kind, so a synthetic
waveform stays distinguishable from an instrument acquisition. Each
instrument repeat also requires the observed serial words and the declared
programming-image digest. See the
[manifest, CSV and readback contract](compiler.md#reduce-repeated-rail-captures).

### Compare the rail-energy frontier

Use `evidence-packet power-frontier` with the exact sweep and a campaign
JSON mapping every passing stochastic point to its capture manifest.

```bash
sc-neurocore evidence-packet power-frontier sweep.json campaign.json -o frontier.json
```

All points use the same acquisition setup and verified binary reference.
The frontier compares latency, representative score quality and energy
bounds. Overlapping energy intervals can leave multiple points on the
frontier. The command requires a new output path and exits 2 on invalid
evidence or a file error. See the [campaign contract](compiler.md#find-the-rail-energy-frontier).

### Hardware mode

| Command | Purpose | Primary downstream surface |
| --- | --- | --- |
| `deploy` | Build FPGA or browser deployment artefacts | NIR bridge, trusted checkpoint loader, ANN-to-SNN conversion, web deployer |
| `collect-synthesis` | Convert vendor reports into optimiser evidence | optimiser report parsers and evidence writer |
| `resource-check` | Synthesise, place and route one IR graph and judge capacity, I/O, timing and the static estimate | Yosys and nextpnr or Vivado, by target |
| `scnir` | Validate, upgrade, export, or audit SC-NIR evidence | `sc_neurocore.ir` schema/conversion/audit APIs |
| `formal verify-network` | Emit RTL/SVA/SBY/report evidence and replay traces | network formal contracts and optional SymbiYosys |
| `hub-init` | Generate a self-hosted hub Compose bundle | hub bundle generator |

Use a routed resource and timing check as a build gate. The default target is
`ice40`.

```bash
sc-neurocore resource-check dense.sc --clock-mhz 12 --timeout-seconds 900 \
  --output build/dense_resources.json
```

With `--target ice40`, the command emits the graph for `ice40:UP5K`, synthesises it with Yosys,
wraps the core in a five-pin shift-register harness and places and routes it
on the SG48 package with nextpnr-ice40. It reports a pass, a violation or
undetermined for each check:

- `io_fits_package`: the core's port bits against the 39 user pins nextpnr
  places on the SG48. Most emitted top levels have more port bits than that,
  so they report an I/O violation and exit 1; the logic, timing and estimate
  checks are still run and reported on the core in its harness;
- `logic_fits_device`: the core's logic cells. When the core with its harness
  does not fit, the core is sized from the packed logic cells: above the
  device's 5280 it is a violation, otherwise undetermined, since nothing was
  routed. Any other placement or routing failure is undetermined;
- `timing`: every clock's achieved frequency against `--clock-mhz`;
- `estimate`: the routed core logic cells and worst path against the engine's
  static estimate. This check runs only when the
  [estimate](sc-ir.md#device-targets-and-resource-reports) exists, and it is
  undetermined unless the tools are the calibration's Yosys 0.70 and
  nextpnr-ice40 0.6-3build5.

Use `--target ecp5` to run Yosys and nextpnr on the ECP5 LFE5U-25F. Use
`--target zynq7:xc7z020clg400-1` or `--target zynq-ultrascale-plus:ZU3EG`
to run Vivado. These flows check packed core resources and internal timing
out of context. Package I/O requires a separate board-level check. An estimate
check runs when calibrated bounds are available for the graph and the report
states whether the toolchain and resource units are comparable.

A missing tool, a timeout or a tool error is undetermined, never a pass. The
command exits with status 0 when every check passes, 1 on any violation and 2
when a check is undetermined or the graph cannot be read, parsed or verified.
`--timeout-seconds` (required) limits each tool run; choose it for the host
that runs the tools, since there is no host-independent default. `--output`
writes the JSON report. Use `evidence-packet export` to retain the raw Vivado
reports and their inputs.

If Vivado exits with a nonzero status, the failed check's `detail` includes
that status and up to 600 bytes of output. For a synthesis failure,
`synthesis.reason` carries the same message. The first distinct `ERROR:` lines take
priority, followed by the failed design command and the final lines that fit.
For example, a missing top module appears before the synthesis summary.
If Vivado prints no `ERROR:` line, the report keeps the last 600 bytes.

Deploy a NIR graph:

```bash
sc-neurocore deploy model.nir --target ice40 --output build/deploy
```

The command stops before it writes when the output directory holds a project
file or a module of `hdl/` with another text than it would write, and names
these files. `--overwrite` replaces them. Other files of the directory stay as
they are. Give each target a directory of its own.

PyTorch checkpoints are treated as untrusted input. `.pt`/`.pth` deployment
requires an explicit SHA-256 digest and either a dense ReLU chain `state_dict`
(bounded, finite, floating-point, composition-compatible, rebuilt in registration
order with its biases; any other parameter is refused) or a Studio
`qcfs_conversion` checkpoint, rebuilt from its recorded configuration:

```bash
sc-neurocore deploy model.pt \
  --checkpoint-sha256 "$EXPECTED_SHA256" \
  --calibration samples.npy \
  --target artix7 \
  --output build/deploy
```

The converted network is written to `converted_network.npz` with a manifest
`converted_network.json` (source checkpoint digest, layers, T, network digest).
`--calibration` samples calibrate the ReLU thresholds and, for a target with a
registered fixed-point profile, produce `target_report.json`
([target calibration](conversion.md#target-fixed-point-calibration)). The
generated `sc_deploy_lif.sv` is a generic LIF template and does not carry the
network's weights.

Supported targets are `ice40`, `ecp5`, `artix7`, `zynq`, and `web`. The first
two emit Yosys/nextpnr build files, Artix-7/Zynq emit a Vivado Tcl project, and
`web` delegates to the browser-deployment builder.

With Yosys installed, `deploy` also synthesises an `ice40` or `ecp5` project,
and with nextpnr it places and routes it. It prints how many cells the circuit
has. A step that fails is shown with the error its tool names, the project is
kept, and the command exits with status 1. A tool takes the time it needs;
`--timeout-seconds` ends one that runs longer.
nextpnr asks for a clock of 12 MHz by default. On `ice40` the generated neuron
meets it with Yosys 0.70 and misses it with Yosys 0.33, the version of Ubuntu
24.04, which writes a larger circuit for the division by the time constant.

Collect synthesis evidence:

```bash
sc-neurocore collect-synthesis \
  --design build/design.json \
  --utilisation build/utilisation.rpt \
  --power build/power.rpt \
  --timing build/timing.rpt \
  --accuracy-score 0.99 \
  --out build/synthesis_evidence.json
```

The collector parses existing reports; it never launches vendor tools.

SC-NIR operations:

```bash
sc-neurocore scnir validate model.scnir.json
sc-neurocore scnir upgrade legacy.scnir.json --output current.scnir.json
sc-neurocore scnir export model.nir --output model.scnir.json
sc-neurocore scnir audit-hdl build/network --output build/scnir_handoff_audit.json
sc-neurocore scnir compatibility . --output build/scnir_compatibility.json
sc-neurocore scnir closure-audit . --output build/scnir_closure_audit.json
```

Upgrade and export require an explicit `--output`; neither command overwrites
or invents a destination implicitly. Compatibility and closure audits default
their evidence root to the current working directory.

Formal verification:

```bash
sc-neurocore formal verify-network \
  --module-name dense_lif_frontier \
  --input-width 3 \
  --output-width 2 \
  --window-cycles 16 \
  --max-spikes 3 \
  --refractory-cycles 2 \
  --antagonistic-pair 0,1 \
  --coactivation-cap 1 \
  --output build/formal
```

Optional constraints cover refractory intervals, antagonistic outputs,
temporal separation, population coactivation, silence after coactivation, and
maximum population inactivity. `--spike-trace` replays a JSON trace against
the same contracts. `--run-symbiyosys` proves the contracts with SymbiYosys, Yosys
and the solver of `--formal-engine`, prints each refuted contract with its trace,
and records in the evidence report whether the run passed, failed or gave no
verdict, or that a tool is not installed.
See [Network Formal Verification](formal_network_verification.md) for what a pass
says.

Generate a hub bundle:

```bash
sc-neurocore hub-init --host 127.0.0.1 --port 8765 --output build/hub
```

### Studio mode

Launch the local application:

```bash
sc-neurocore studio --port 8001
```

Operator commands are deliberately separate from the launcher:

| Command | Purpose |
| --- | --- |
| `studio-backup-plan` | Emit a durable-state backup/restore manifest |
| `studio-deployment-profile` | Emit `local`, `lab`, or `server` settings as JSON or env lines |
| `studio-preflight` | Evaluate release-readiness posture |
| `studio-bootstrap-admin` | Create the first service-account identity file |
| `studio-add-browser-user` | Add a password-authenticated browser user from stdin |

Identity commands require an explicit identity path. Browser-user creation also
requires a username, at least one role, and `--password-stdin`; passwords are
never accepted as command-line arguments.

### Data mode

`sc-neurocore codec` discovers and operates the installed codec catalogue.
The [recording codec guide](../guides/spike_codec_cli.md) gives commands for
NumPy arrays, PCM16 recordings, event CSV files and legacy BCI RLE recordings.

Record which event-dataset files a study used, check a directory against that
record, and divide a published split so that no speaker or recording is on
both sides. Nothing is downloaded; the files must already be on disk in the
layout the dataset's loader reads.

```bash
sc-neurocore dataset manifest shd data/shd --version 1.0 -o shd.manifest.json
sc-neurocore dataset verify shd.manifest.json data/shd
sc-neurocore dataset split shd.manifest.json --part train=0.8 --part validation=0.2 --seed 0 -o shd.split.json
```

`manifest` hashes every file and prints the licence, the citation, the sample
and group counts per published split, and any group the publisher's own splits
share. `verify` lists missing, changed and unlisted files and exits with status
1 when there are any. `split` assigns whole groups to the new parts and prints
the share each part received. Refused input exits with status 2 and writes no
file. The formats are described in [Neuromorphic Datasets](datasets.md).

Use `sc-neurocore dataset verify-dvs-projection` to admit ordered dense camera batches
from Spike Format Bridge. Supply the independently selected receipt SHA-256,
the total input budget and private scratch directory. The command emits a
complete consumer receipt after every batch passes. See the
[DVS recording guide](../guides/dvs_pipeline.md#read-a-verified-bridge-projection).

### Train mode

Run one Studio training request from the command line through the same
contract, job manager and worker as `POST /api/training/start`. The job ledger,
sandboxes and sealed artefacts stay under `--job-root`.

```bash
sc-neurocore train request.json --job-root runs/
```

`request.json` is the body the route takes, optionally with a
[preregistered criterion](../studio/training-monitor.md#a-run-can-be-judged-against-a-criterion-declared-before-it-starts)
or `"model_kind": "qcfs_conversion"` for the
[conversion route](../studio/training-monitor.md#a-conversion-run-is-judged-on-the-network-it-converts-to).
The command waits for the run and prints its status, final metrics, verdict and
weight checkpoint as JSON. Exit status: 0 completed with its criterion met or
none declared, 1 failed or stopped (including a run the manager timed out after
`--timeout` seconds), 2 request refused or unreadable, 3 completed but the
criterion was missed. A refused request writes the reason to stderr and starts
no job.

### Maintenance mode

```bash
sc-neurocore benchmark
sc-neurocore preflight
```

These commands run the benchmark and preflight tools of a source checkout and
return the status of the tool unchanged. They have to be started in the root of
the checkout; elsewhere they say so and return 2. `sc-neurocore benchmark` runs
the quick mode of `benchmarks/benchmark_suite.py`, which prints its timings and
stores nothing; the script itself takes `--full`, `--markdown` and `--json`.
`sc-neurocore preflight` runs
`tools/preflight.py --full-suite --all-gates`: every gate and the whole test
suite, as it always has. For the gates that guard what a change touched, and no
test suite, run `make preflight` (see the contributor guide).

*Correction, 27 December 2026.* Up to release 4.3.0 `sc-neurocore benchmark` ended
with a usage error of pytest and measured nothing.

## Package architecture

`src/sc_neurocore/cli/parser.py` is the composition root. It creates the
top-level parser, asks each command module to register its parser, and dispatches
the selected handler. Command modules import heavyweight optional dependencies
inside handlers, keeping top-level help and `--version` lightweight.

| Module | Responsibility |
| --- | --- |
| `parser.py` | top-level help, version handling, parser composition, dispatch |
| `commands/info.py` | runtime and optional-engine status |
| `commands/compile.py` | ODE and NIR compilation |
| `commands/dataset.py` | event-dataset manifests, verification and group splits |
| `commands/serve.py` | spike-stream server launch |
| `commands/mapping.py` | NIR silicon-mapping report |
| `commands/deploy.py` | trusted model deployment and target project generation |
| `commands/synthesis.py` | synthesis-report evidence collection |
| `commands/scnir.py` | SC-NIR document and audit operations |
| `commands/formal.py` | network formal contracts, replay, and SymbiYosys adapter |
| `commands/hub.py` | self-hosted hub bundle generation |
| `commands/studio.py` | Studio launch and local operator state commands |
| `commands/maintenance.py` | benchmark and preflight delegation |

The parser imports command registrars, while command handlers do not import the
parser. The only command-to-command dependency is compilation's reuse of the
deployment target table and Yosys adapter. No cyclic import is permitted.

The former generated files named `cli.rs`, `cli.jl`, and `cli.mojo` were not
runtime implementations: they embedded Python as comments or returned constant
values, had no callable entry point, and were not referenced by builds or tests.
They were removed rather than presented as false parity. Real downstream
compute surfaces retain their language-specific implementations and benchmarks.

## Wiring and regression ownership

| Public path | Downstream contract | Focused regression surface |
| --- | --- | --- |
| parser/help/version | all command registrars and `sc_neurocore.cli:main` | `tests/test_cli_dispatch.py`, `tests/test_cli_architecture.py` |
| equation compilation | equation builder/compiler, HLS, pipeline/adaptive precision, Yosys | `tests/test_cli_equation.py`, focused equation-compiler CLI tests |
| NIR compilation | NIR bridge, FPGA compiler, SC-NIR writers and handoff audit | `tests/test_cli_nir.py`, `tests/cli_nir_test_support.py` |
| deployment | trusted checkpoint loader, conversion, web/FPGA project adapters | `tests/test_cli_deploy*.py` |
| formal verification | network contracts, replay, SBY runner | `tests/test_cli_formal*.py` |
| SC-NIR operations | schema, conversion, compatibility, closure, HDL audit | `tests/test_cli_scnir.py` and focused `tests/test_scnir_*.py` CLI cases |
| Studio | app factory and platform state APIs | `tests/test_cli_studio.py` and focused Studio CLI cases |
| synthesis evidence | optimiser report reader/writer | `tests/test_cli_synthesis.py`, `tests/test_optimizer/test_synthesis_evidence_cli.py` |
| dataset | manifest builder and verifier, group splits | `tests/test_cli_dataset.py` |
| serve/map/hub | server, mapping writer, hub generator | `tests/test_cli_serve.py`, `tests/test_cli_mapping.py`, `tests/test_cli_hub.py` |

The NIR co-simulation oracle records post-threshold, post-reset membrane output,
matching both generated RTL non-blocking assignments and the bit-true fixed-point
Python model. Direct, recurrent, AER, and mixed-signal networks are compared
against that reference through real Icarus Verilog simulations.

## Error and security boundaries

- Missing required command inputs return status `1` with actionable usage.
- Parser syntax and unsupported option choices remain `argparse` errors.
- NIR/ONNX extensions and fixed-point formats are validated before graph work.
- PyTorch deployment requires an exact SHA-256 and bounded tensor payload.
- Dense tensors must be finite, floating-point, non-empty, and
  composition-compatible.
- Studio identity paths and password-stdin intent must be explicit.
- SC-NIR export/upgrade outputs must be explicit.
- Formal compound constraints reject missing, non-integer, negative, or
  self-conflicting fields.
- External tool failures are converted to bounded status/report evidence; no
  `shell=True` command construction is used.

## Performance evidence

`benchmarks/bench_cli_startup.py` measures two source trees in fresh Python
processes. Each child imports `sc_neurocore.cli`, dispatches `--version`, and
reports import time and maximum RSS. The harness also records end-to-end process
wall time, raw samples, medians, source hashes, Git state, Python/platform data,
CPU affinity, governor/frequency, and load averages.

The 2026-07-12 local result is
`benchmarks/results/local_python_2026-07-12_cli_startup.json`:

| Metric (median, 30 runs after 5 warmups) | Parent flat module | CLI package | Delta |
| --- | ---: | ---: | ---: |
| CLI import | 114.633 ms | 89.100 ms | -22.27% |
| fresh-process wall time | 198.215 ms | 198.189 ms | -0.013% |
| maximum RSS | 20,568 KiB | 20,568 KiB | 0% |

The child processes were pinned to CPU 0 with `taskset`, but the CPU was not
exclusively isolated. The workstation used the `powersave` governor and had load
averages near 11–12 during capture. These values are local regression context,
not publication-grade throughput claims. Rerun on reserved isolated cores before
citing performance externally.

Rust, Julia, Mojo, and Go are marked `not_applicable` in this artefact because
argument parsing and process dispatch are Python-only. This does not waive
polyglot parity for any numerical kernel reached after dispatch.

## Tests, typing, and coverage

The modular production package and its command tests are checked with Ruff and
strict mypy. The focused CLI cohort is module-scoped; the repository-wide local
suite is not required or recommended for this change.

```bash
python -m pytest -q tests/test_cli_*.py

python -m mypy --strict \
  src/sc_neurocore/cli \
  tests/cli_test_support.py \
  tests/cli_nir_test_support.py \
  tests/test_cli_*.py
```

Combined CLI and linked command-contract coverage reaches 100% statement and
branch coverage: 1,172 statements and 294 branches, with no CLI coverage omit,
test skip, or coverage suppression.

```bash
COVERAGE_FILE=/tmp/sc_neurocore_cli.coverage \
python -m coverage run --branch --source=sc_neurocore.cli \
  -m pytest -q tests/test_cli_*.py

COVERAGE_FILE=/tmp/sc_neurocore_cli.coverage \
python -m coverage run --append --branch --source=sc_neurocore.cli \
  -m pytest -q \
  tests/test_scnir_schema*.py \
  tests/test_nir_bridge/test_scnir_export.py \
  tests/test_scnir_handoff_audit*.py \
  tests/test_scnir_compatibility*.py \
  tests/test_studio_backup_plan.py \
  tests/test_studio_deployment_profiles.py \
  tests/test_studio_identity_bootstrap*.py \
  tests/test_optimizer/test_synthesis_evidence_cli.py \
  tests/test_equation_compiler_cli.py \
  -k cli

COVERAGE_FILE=/tmp/sc_neurocore_cli.coverage \
python -m coverage report -m
```

The benchmark harness has its own real-subprocess contract test:

```bash
python -m pytest -q tests/test_bench_cli_startup.py
```

## Auto-rendered API

The generated symbol reference in `docs/API_REFERENCE.md` is produced by
`scripts/generate_docs.py`. Public command handlers and parser functions carry
complete parameter and return documentation; command-specific details belong in
this guide and `COMMAND --help` rather than in the top-level help screen.
