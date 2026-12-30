<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — SNN Studio user manual -->

# Hardware, compilation and target catalogue

## Start with the claim you need

| Evidence | Establishes for its recorded scope | Does not establish by itself |
|---|---|---|
| Float simulation | The numerical run returned these states/spikes | Fixed-point equivalence or hardware execution |
| Precision comparison | Differences between float and a supported fixed-point kernel | RTL execution or physical timing |
| Compile output and traceability | Which inputs produced particular source bytes | Correct translation of every equation or synthesis success |
| RTL / bit-true C co-simulation | Agreement for the compared signals and bounded stimuli | Scientific model fidelity, unbounded proof or board behaviour |
| Yosys synthesis | A netlist and its counted resources | Placement, routing, timing closure or power |
| Place and route | The selected device/tool/constraint result | Programming a board or measuring latency/power |
| Physical measurement | What the specified device/operator/instrumentation observed | Other boards, tool versions, stimuli or deployments |

Keep the model, parameters, initial state, method, timestep, Q-format,
function implementation, generated source digest, tool versions and target
together. Changing a setting can invalidate the results that depend on it.

## Compile a catalogue model

1. Select **Models** and a model with a canonical schema and compiler capability.
2. Read the supported integrators and signed Q-formats offered for that model.
3. Set the parameters, timestep, method and format. In **RTL Configuration → Functions**,
   choose `v2` for function units or `lut-v1` for lookup tables. Studio starts
   with `v2`. The same choice applies to the RTL and its C reference.
4. Choose **Generate RTL** and inspect the traceability strip and emitted source.
   When **Function accuracy** appears in the RTL panel, expand it before
   comparing spike trains.
5. If **Run RTL co-sim** is available, run it and inspect the actual parity result.
6. For supported targets, continue with **Synthesise + Route** only after the
   current RTL and current parity report meet the panel's prerequisites.
7. Export the compile/parity/synthesis artefacts for that exact configuration.

Models without canonical schemas are refused rather than matched by name to
another equation. Euler/map parity support is narrower than compile-only
integrators; read the model's capability message. The parity report compares
RTL with the generated bit-true C kernel, not directly with a biological source.
See [Model readiness](../model-readiness.md) and
[Numeric contract](../numeric-contract.md).

### Check a table against the model

Choose `ResonateAndFireNeuron`, set `dt` to 0.01, `omega` to 10 and the
format to Q8.8. Select **Functions → lut-v1** and choose **Generate RTL**.
Under **Function accuracy**, find
`sin(omega * dt)` in both equations. The encoded argument is 30/256.
At that point the fixed table returns zero. The error is about 0.117
in model units, or 29.93 LSB. Set `omega` to 5 and generate RTL again.
The new argument is 15/256 and the error falls to about 14.99 LSB.

Now select **Functions → v2**. Studio clears the earlier result. Generate RTL
again at each frequency. At `omega` 5 the unit returns 15/256, with an error
of about 0.009 LSB. At `omega` 10 it returns 30/256, with an error of about
0.069 LSB. These errors compare the sine with its value at the encoded
argument. They do not measure the error in the argument itself.

The circuit and the bit-true kernel can agree while both use the same
coarse table. Compare the spikes with the floating-point model too.
The [co-simulation guide](../../guides/cosimulation_guide.md) shows
what changes with the format and function implementation.

## Custom equations and the compiler inspector

ODE mode exposes a direct Python equation compiler and a separate native IR
compiler. They are distinct paths with distinct supported operations.

**Build IR** lowers the authored equations, initial state, parameters, event
rules and compiler settings through the native equation compiler. Inspect its
actual port widths and clock cadence. **Check graph structure** validates the
graph; **Replay source** reconstructs its bound model and requires the same
graph. **Emit SV** uses the native emitter and enforces source replay. Changing
an input withdraws previous compilation results and evidence.

The direct **Generate RTL** / Python compiler path carries source-to-RTL
traceability and its own supported expression/numeric contract. Inspect that
output and qualify its behaviour independently. Native source replay establishes
source consistency, rather than scientific or physical qualification. Keep failed emission
or tool diagnostics with the result; generated text is not synthesis evidence.
[Compiler Inspector](../compiler-inspector.md) describes both routes.

## Read fixed-point settings

A signed Q-format sets width, fractional precision and representable range.
For example Q8.8 here uses 16 signed bits with 8 fractional bits: resolution
`1/256`, range `-128` through `127.99609375`. Values outside that range and
operations near its limits depend on the declared overflow and rounding policy.

The precision summary reports the maximum, mean and root mean square of
the absolute error across all steps of the primary state. The chart uses
the displayed samples and shows small nonzero errors in significant digits.
For example, in Q8.24 half a least significant bit is about
2.98 × 10⁻⁸. The first divergence marks the first error *above* that value.
A smaller error can therefore be visible even when no divergence is reported.

Use precision comparisons with the actual format and inspect error traces,
spike differences, resets and stress conditions. A lower numerical error on
one trace does not establish all-input equivalence. See the
[numeric contract](../numeric-contract.md) for supported operations and stress
coverage; formats/integrators are not interchangeable just because they emit RTL.

## FPGA target profiles

Open **Hardware catalogue** from the main toolbar to browse registrations,
including on installations without synthesis tools. The native dialog keeps
keyboard focus inside it; Escape or **Close hardware catalogue** returns to
the workbench. The same browser is available in **FPGA synthesis** when that
panel's tool requirements are met. Search by name or target identity, or filter
device planning profiles, FPGA synthesis profiles and board drivers. The
catalogue combines the core device registry, NIR capability manifests, current
synthesis configurations and the PYNQ-Z2 driver registration. Distinct hardware
generations retain their own identities.

Each entry names its registration source, required software and limitations.
NIR entries retain declared nodes, transport and precision constraints; an
adapter handoff package is identified separately from vendor runtime execution.
Core planning assumptions are not presented as measured device specifications.
No physical measurement receipts are attached to these registration entries.
Measured behaviour requires the device/operator/image and instrument-bound
experiment report rather than a profile declaration.

**Use … target** selects an FPGA profile in the existing synthesis controls;
it starts no tool or board operation. Catalogue-model mode retains its admitted
routing targets. Browsing other categories leaves the selected target and
experiment unchanged. A catalogue request failure remains visible and can be
retried; it is not shown as an empty supported-hardware inventory.

The read-only `GET /api/hardware/catalogue` response uses
`studio.hardware-catalogue.v1`. It describes registration only and performs no
device detection, vendor SDK invocation or EDA tool probe. Current tool
reachability remains in the synthesis tool status; current compile/synthesis
reports retain their own source-bound evidence.

This table is a catalogue of the **synthesis profiles exposed by Studio**.
It is not a list of qualified physical boards or a guarantee that every model
can be deployed on them.

| Target key | Capacity device used by the profile | Synthesis | Routing offered here | Evidence boundary |
|---|---|---|---|---|
| `ice40` | iCE40 UP5K | Yosys `synth_ice40` | nextpnr-ice40 | Tool/profile result; inspect fit, package, I/O and timing |
| `ecp5` | ECP5 LFE5U-25F | Yosys `synth_ecp5` | nextpnr-ecp5 | Tool/profile result; inspect fit, package, I/O and timing |
| `gowin` | Gowin GW2A-18 | Yosys `synth_gowin` | Not offered by this profile | Synthesis counts against the named capacity device |
| `xilinx` | Artix-7 XC7A35T | Yosys `synth_xilinx` | Not offered by this profile | Synthesis counts against the named capacity device |

Read the [Synthesis Dashboard](../synthesis-dashboard.md#supported-fpga-targets)
for resource capacities, primitive counting and provenance. The active
deployment's tool status decides whether an operation can actually run.

Use these terms when evaluating an additional hardware target:

- **Supported for an operation:** the named model/numeric/toolchain/version
  combination has current evidence for that operation. State the operation.
- **Experimental:** a profile or adapter exists, but the required target
  qualification is incomplete. Preserve its reported limitations.
- **Planned/unavailable:** no executable supported path is established in this
  deployment. Do not infer one from a vendor name or framework integration.

Studio does not currently provide a complete physically qualified device
catalogue. A driver, framework bridge or four synthesis choices are insufficient
to claim supported Loihi, SpiNNaker, GPU or FPGA board execution in this UI.
Require model/Q-format/toolchain/version and device evidence for that claim.

## Synthesise and inspect

1. Confirm that the source belongs to your current experiment.
2. Open **FPGA synthesis**, inspect tool availability and choose a target.
3. Use **Estimate** for a heuristic when the IR path is appropriate. Label it
   as an estimate; it is not measured resource use or hardware power.
4. Use **Synthesise** for the admitted equation source, or the catalogue model's
   qualified **Synthesise + Route** path.
5. Read success, timeout, capacity and uncounted-cell information. A netlist
   that exceeds capacity does not fit the device.
6. Preserve the report, exact source and job artefacts in an evidence bundle.

**All Targets** compares synthesis profiles. It does not run one model on four
boards. Resource fit by count is necessary but does not ensure placement or
routing. Missing tools, unsupported targets, I/O limits and real synthesis
failures should remain visible, not be replaced by the heuristic estimate.

## Network pipeline

The canvas **Pipeline** validates the graph, simulates it, lowers supported
networks, co-simulates and synthesises. Its supported hardware subset is narrower
than graph simulation, including supported LIF/perfect-integrator populations
and constant drives under the lowering contract. Unsupported models, connectivity
or numeric configurations are refused with reasons; there is no licence to
replace the graph by a convenient template.

Read the step where the pipeline stopped. A failed simulation, unsupported
lowering, failed parity, overflow or capacity result prevents a successful
end-to-end claim. Keep the full graph and pipeline report. The
[integration reference](../integration.md#full-pipeline) describes the sequence.

Physical programming, calibrated power/latency measurements and a device
operator remain separate from this workflow. Record device revision, bitstream,
clock, stimulus, instrumentation and conditions when those measurements exist.

Next: [Troubleshooting](troubleshooting.md).
