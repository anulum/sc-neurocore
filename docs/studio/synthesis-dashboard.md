# Synthesis Dashboard

The Synthesis Dashboard provides one-click FPGA synthesis from the Visual
SNN Studio. Generate Verilog from your neuron equations, then synthesise
to any supported FPGA target to see resource usage and timing estimates.

These reports describe the generated RTL and selected tool targets;
physical board deployment needs separate validation.

The expandable **Hardware catalogue** lists the running backend's device and
NIR planning registrations, FPGA synthesis configurations and board-driver
registration. Search and category filters preserve the current experiment.
FPGA selection and the main target dropdown consume the same registered
profiles; selection starts no synthesis or programming. Required tools, device
selectors, capacity references and routing availability are explicit. Tool
reachability, source-bound synthesis results and physical measurement receipts
remain separate from registration. See the
[hardware user guide](manual/hardware.md#fpga-target-profiles) for the evidence
boundary and the read-only catalogue API.

## Quick Start

1. Start with a schema-backed catalogue model or a supported direct Python
   equation compilation; inspect the current RTL and traceability.
2. For catalogue models, obtain the current bit-exact RTL/C parity report.
3. Open **FPGA synthesis** and read tool availability and prerequisites.
4. Choose a target profile (ice40, ECP5, Gowin or Xilinx).
5. Run the admitted **Synthesise** / **Synthesise + Route** workflow and read
   its actual outcome, fit and artifact report.
6. Use **Estimate** only as a labelled heuristic for the applicable IR source.

**Build IR** lowers authored equations and their selected constructor/numeric
profile through the native compiler. **Replay source** checks that its bound
source reconstructs the graph; native **Emit SV** requires that replay.
These results do not replace synthesis or physical-device checks. See the
[hardware user guide](manual/hardware.md) before interpreting IR, precision,
synthesis or physical-device claims.

## Workflows

### Single-Target Synthesis

Select a target from the dropdown, click **Synthesise**. Yosys runs the
target-specific synthesis pass and returns resource counts with utilisation
bars.

In catalogue-model mode the same button is labelled **Synthesise + Route**.
Studio requires the current `studio.compile-traceability.v1` object and a
bit-exact `studio.cosim-parity.v1` report for the same RTL bytes, then runs
Yosys and nextpnr in one isolated job. The browser does not submit a host
filesystem path. This terminal is available for iCE40 and ECP5; a wide design
can still exceed the selected device/package I/O or logic capacity and fails
with the real tool result.

### Multi-Target Comparison

For an equation, click **All Targets** to run Yosys on each supported
target. The table compares LUTs, flip-flops, block RAMs and DSPs, each with
its share of the named device, and says whether that device holds the design.
Where a netlist has cells without a counted cost, the row names them and is not
judged: its counts are a floor. A failed row shows the diagnostic returned by
the server in place of resource counts.
Long component names wrap within the row.

### Resource Estimation (No Yosys Required)

If Yosys is not installed, click **Estimate** after building the IR. The
estimator uses a heuristic based on IR operation count:

- Each IR op maps to ~2 LUTs + 1 FF
- LIF step op maps to ~12 LUTs + 8 FFs + 1 DSP

You can also click **Estimate** after synthesis. The labelled estimate
appears above the measured counts. The export still refers to the synthesis
job. Changing the FPGA target clears both results and the export selection.

### End-to-End Pipeline

```text
Schema-backed catalogue model
  → [Generate RTL] source plus traceability
  → [Run RTL co-sim] current bit-exact RTL/C report
  → [Synthesise + Route] Yosys resource report
  → [same isolated job] nextpnr routing/timing report (ice40/ECP5 only)
```

Direct ODE synthesis has its own admitted-source path. Neither source emission
nor a resource estimate establishes timing closure or operation on a board.

## Supported FPGA Targets

| Target | Judged against | Synth Tool | PnR Tool | LUTs | FFs | BRAMs | DSPs |
|--------|--------|-----------|----------|------|-----|-------|------|
| ice40 | iCE40 UP5K | `synth_ice40` | nextpnr-ice40 | 5,280 | 5,280 | 30 | 8 |
| ECP5 | ECP5 LFE5U-25F | `synth_ecp5` | nextpnr-ecp5 | 24,288 | 24,288 | 56 | 28 |
| Gowin | Gowin GW2A-18 | `synth_gowin` | — | 20,736 | 15,552 | 46 | 48 |
| Xilinx | Artix-7 XC7A35T | `synth_xilinx -flatten` | — | 20,800 | 41,600 | 100 (RAMB18) | 90 |

Sources: the iCE40 and ECP5 rows are what `nextpnr-ice40 --up5k` and
`nextpnr-ecp5 --25k` report for the device (the ECP5 data sheet rounds to
"24K"); Gowin from data sheet DS102 (GW2A-18: 20,736 LUT4, 15,552 flip-flops,
46 B-SRAM, 48 18×18 multipliers); Xilinx from DS180 (XC7A35T: 50 RAMB36, counted
as 100 RAMB18 halves so an 18 Kb block counts once). Gowin and Xilinx
synthesis here is not bound to one device, so every verdict names the device
it was judged against. Each target's netlist is written with `write_json`:
`synth_xilinx` has no `-json` option (the Xilinx target failed on every design
until this was corrected), and `synth_gowin -json` withholds block RAM for
nextpnr-gowin, which this target does not run.

## Resource Metrics

The dashboard shows four resource bars:

- **LUTs** — Look-Up Tables (combinational logic)
- **Flip-Flops** — Sequential elements (registers)
- **Block RAMs** — On-chip memory blocks
- **DSPs** — Digital Signal Processing blocks (multipliers)

Each bar shows absolute count and percentage utilisation against the
target device's capacity; a share above 100 % is shown as it is and marked
over capacity. Every synthesis and estimate result carries `fits_device` and
`exceeds_capacity` (per resource, what the design needs and what the device
has), and the view says whether the device holds the design: a netlist that
synthesises is not a design that fits. The network pipeline stops at a `fit`
step when it does not. When synthesis itself fails the pipeline stops at
`synthesise` with Yosys's own `ERROR:` lines (the end of its log is usually
the help text it prints after an error); when Yosys reaches a time limit
(`timed_out: true`), the stop names the limit, the setting that raises it and
the network's size, and says the fit is unknown. The iCE40 capacity is the UltraPlus UP5K's: 5280
LUTs and flip-flops, 30 EBR blocks and 8 SB_MAC16 DSP blocks. The
multi-target comparison table shows all four metrics across all targets.

Resources are counted from each family's own primitives, in the design's
modules only (Yosys also writes the family's cell library, which is not the
design): an ECP5 `CCU2C` carry cell is two LUT4s, a Gowin `MUX2_LUT5`–`8`
wide multiplexer and an iCE40 `SB_CARRY` take no LUT, Xilinx distributed RAM
counts its LUTs (a `RAM256X1S` is four) and not block RAM, and `SB_MAC16`,
`DP16KD` and `RAMB36E1` are counted where substring matching missed them.
A cell whose cost is not known (ECP5 and Gowin distributed RAM such as
`TRELLIS_DPR16X4` or `RAM16SDP4`, a hand-placed primitive) is listed in
`uncounted_cells`; the counts are then a floor, so `fits_device` is `null`
unless they already overflow. `capacity_device` names the device.

A fit is by count: necessary, not sufficient. On iCE40 and ECP5 a LUT and a
flip-flop share a logic cell (a design of 708 LUTs and 98 flip-flops took
752 UP5K cells), and placement and routing can still fail; `/api/synth/pnr`
decides that for iCE40 and ECP5.

## Tool Installation

The synthesis pipeline uses open-source FPGA tools:

```bash
# macOS (Homebrew)
brew install yosys nextpnr

# Ubuntu/Debian
apt install yosys nextpnr-ice40

# Windows (MSYS2)
pacman -S mingw-w64-x86_64-yosys

# Verify installation
yosys --version
nextpnr-ice40 --version
```

The `/api/synth/tools-status` endpoint reports which tools are available.
The dashboard calls each tool available or unavailable, with version
strings when available.
If the check fails, a notice at the top of the page gives the reason and a
**Retry** button. The answers of an earlier check stay and may be out of date.

## Target Provenance

Synthesis responses include `target_provenance` using the
`studio.synthesis-target-provenance.v1` schema. The payload records the target
ID, Yosys synthesis command, optional nextpnr command and device selector,
static capacity metadata, tool availability, tool version strings when
available, readiness booleans, the `synthesis` evidence classification, and a
`provenance_grade` claim grade. The grade is `tool_backed` only when every
required tool for the target was detected and reported a version; otherwise it
is `unverified` (missing tool, missing version, or no required tools). An
`unverified` result must not be presented as release-grade PPA evidence — it
records that synthesis ran without confirmed tool provenance.
The serializer validates the class and the `completed` terminal status
through the shared Studio evidence-classification contract before returning
public metadata. It is path-free and suitable for operator logs and evidence
bundles.

Multi-target responses additionally include
`target_provenance_matrix` with schema
`studio.synthesis-target-provenance-matrix.v1`. The matrix captures the same
target records for every supported target, top-level `synthesis` evidence
classification, top-level `completed` terminal status, an aggregate
`provenance_grade` that is `tool_backed` only when every target is
`tool_backed`, and a stable
`matrix_sha256` digest so operators can compare target-support evidence across
runs without relying on local filesystem paths. The Studio dashboard renders
that matrix after an all-target run, showing each target's device selector,
synthesis readiness, PnR readiness, tool command, evidence classification,
status, and shortened matrix digest without exposing host-local paths.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/synth/tools-status` | Detect installed EDA tools |
| POST | `/api/synth/run` | Verilog + target → Yosys synthesis |
| POST | `/api/synth/terminal` | Selected RTL + compile/co-sim evidence → same-job Yosys + nextpnr |
| POST | `/api/synth/multi-target` | Verilog → all targets comparison |
| POST | `/api/synth/estimate` | IR op count → heuristic estimate |
| POST | `/api/synth/pnr` | JSON netlist → nextpnr place & route |

`/api/synth/run`, `/api/synth/terminal`, `/api/synth/multi-target`, and
`/api/synth/pnr` execute
through the Studio local worker manager. They preserve the synchronous response
payloads shown below and additionally create Admin queue records with result
artifacts at `synthesis/result.json`,
`synthesis/terminal-result.json`, `synthesis/multi-target-result.json`, and
`synthesis/pnr-result.json`. A successful terminal job also retains
`synthesis/terminal-netlist.json` and `synthesis/terminal-routed.config`; the
result identifies both artifacts by SHA-256 rather than returning host paths.
Yosys must produce a regular JSON file containing at least one design module.
Synthesis rejects symbolic links, files with multiple hard links, invalid JSON
and library-only netlists before reporting resource counts.
The terminal also rejects netlists larger than 16 MiB before routing or
retaining either artefact. Standalone resource analysis has no such limit.
Routing succeeds only when nextpnr exits successfully and produces a nonempty
routed design of at most 16 MiB. If routing fails, the terminal keeps the
synthesised netlist and omits the routed design and its digest.
On POSIX hosts, Yosys and nextpnr child processes receive configured CPU and
address-space ceilings from `SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS` and
`SC_NEUROCORE_STUDIO_EDA_PROCESS_MEMORY_BYTES`; unsupported hosts keep only the
wall-clock limit.

All tools of one request share nine tenths of the job's time,
`SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS`: 270 of the default 300 seconds. What
one tool leaves goes to the next, and the remaining tenth starts the worker and
writes the result, so a design that takes too long is answered and not lost with
its job. A tool that reaches this limit or its processor-time ceiling is
stopped, and the error names the limit that applied and the setting that raises
it. The same functions called from Python take the limit as `wall_seconds` of
`EdaProcessLimits`; without one a tool that hangs is stopped after 30 minutes.

### GET /api/synth/tools-status

Returns availability and version for each tool. A tool counts as available
when it starts and answers with its version; a file that cannot be started is
reported like an absent tool:

```json
{
  "yosys": {"available": true, "version": "Yosys 0.40"},
  "nextpnr_ice40": {"available": true, "version": "nextpnr-ice40 0.7"},
  "nextpnr_ecp5": {"available": false, "version": null},
  "firtool": {"available": false, "version": null}
}
```

### POST /api/synth/run

```json
{
  "verilog": "module sc_lif(...); ... endmodule",
  "target": "ice40"
}
```

Returns:

```json
{
  "success": true,
  "target": "ice40",
  "resources": {"luts": 42, "ffs": 18, "brams": 0, "dsps": 0, "cells": 60, "wires": 85},
  "capacity": {"luts": 5280, "ffs": 5280, "brams": 30, "dsps": 8},
  "utilisation": {"luts": 0.8, "ffs": 0.3, "brams": 0.0, "dsps": 0.0},
  "fits_device": true,
  "exceeds_capacity": {},
  "capacity_device": "iCE40 UP5K",
  "uncounted_cells": {},
  "log_excerpt": "...",
  "target_provenance": {
    "schema_version": "studio.synthesis-target-provenance.v1",
    "target": "ice40",
    "synthesis_command": "synth_ice40",
    "pnr_tool": "nextpnr-ice40",
    "device": "up5k",
    "synthesis_ready": true,
    "pnr_ready": true,
    "provenance_grade": "tool_backed",
    "evidence_classification": "synthesis",
    "status": "completed",
    "tools": [
      {"key": "yosys", "executable": "yosys", "role": "synthesis", "available": true, "version": "Yosys 0.40"}
    ]
  }
}
```

### POST /api/synth/multi-target

```json
{"verilog": "module sc_lif(...); ... endmodule"}
```

Returns synthesis results for all supported targets:

```json
{
  "targets": {
    "ice40": {"success": true, "target": "ice40", "resources": {...}, ...},
    "ecp5": {"success": true, "target": "ecp5", "resources": {...}, ...},
    "gowin": {"success": true, ...},
    "xilinx": {"success": true, ...}
  },
  "target_provenance_matrix": {
    "evidence_classification": "synthesis",
    "provenance_grade": "tool_backed",
    "schema_version": "studio.synthesis-target-provenance-matrix.v1",
    "status": "completed",
    "matrix_sha256": "<64 lowercase hex characters>",
    "targets": {"ice40": {...}, "ecp5": {...}, "gowin": {...}, "xilinx": {...}}
  },
  "supported": ["ice40", "ecp5", "gowin", "xilinx"]
}
```

### POST /api/synth/terminal

The Admin-only selected-model terminal accepts the generated RTL plus the
complete compile traceability and co-simulation parity objects returned by the
Studio compiler routes:

```json
{
  "verilog": "module sc_adaptive_threshold_if_neuron(...); ... endmodule",
  "target": "ecp5",
  "compile_traceability": {"schema_version": "studio.compile-traceability.v1", "...": "..."},
  "cosim_parity": {"schema_version": "studio.cosim-parity.v1", "bit_exact": true, "...": "..."}
}
```

Before invoking EDA tools, the backend checks the compile input and
traceability digests, source, module, configuration and co-simulated RTL.
Studio requires a completed bit-exact report. The reference and RTL traces
must have matching SHA-256 digests for the requested run and separately
for any reported stress run. A recorded mismatch blocks synthesis even
when the report claims success.

Records that do not fit are answered with HTTP 422 and one sentence that
names the fault, for example `Selected RTL co-simulation is not bit-exact
and completed.` The check runs before a job is admitted, so a refused
request leaves nothing in the job history.

The path-free `studio.silicon-terminal.v1` response contains the
validated source-chain digests, exact Yosys resource result, nextpnr timing
result, target/tool provenance, and SHA-256 digests for the retained Yosys JSON
netlist and routed design.

This report is pre-bitstream FPGA implementation evidence. It does not claim a
board-ready bitstream, pin-constrained board integration, hardware deployment,
power, GDSII, or ASIC physical closure.

### POST /api/synth/estimate

Quick heuristic estimate without running Yosys:

```json
{"ir_op_count": 10, "target": "ice40"}
```

Returns:

```json
{
  "target": "ice40",
  "estimated": true,
  "resources": {"luts": 32, "ffs": 18, "brams": 0, "dsps": 1},
  "capacity": {"luts": 5280, "ffs": 5280, "brams": 30, "dsps": 8},
  "utilisation": {"luts": 0.6, "ffs": 0.3, "brams": 0.0, "dsps": 12.5},
  "fits_device": true,
  "exceeds_capacity": {},
  "capacity_device": "iCE40 UP5K",
  "uncounted_cells": {}
}
```

### POST /api/synth/pnr

Place-and-route a Yosys JSON netlist stored below the Studio jobs root (iCE40 and ECP5 only), addressed by opaque synthesis `job_id` or a confined relative POSIX `json_path`:

```json
{"job_id": "sj_synthesis_01", "target": "ice40"}
```

Absolute host paths, parent traversals (`..`), hidden segments, and symlinks are refused. Outputs are written inside a fresh ephemeral temporary directory so sibling artefacts are never overwritten.

Returns timing analysis:

```json
{
  "success": true,
  "max_freq_mhz": 48.3,
  "critical_path": "Info: Critical path report for clock 'clk$SB_IO_IN_$glb_clk' (posedge -> posedge):",
  "log_excerpt": "..."
}
```

`max_freq_mhz` is the frequency of the slowest clock after routing, because a
design with several clocks runs only as fast as that one allows.
`critical_path` is the router's heading for the longest path of the same clock.
A design without a clock has no frequency (`null`) and names its longest path.

*Note, 27 December 2026.* Up to version 4.3.0 `max_freq_mhz` was the last clock
that the router's log lists. For a design with several clocks that could be a
quicker one, so the reported frequency was too high. Designs with one clock are
not affected.
