<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Guide to the visual design studio -->

# Visual SNN Design Studio

The Studio is a web-based research workbench for designing, simulating, and
analysing spiking neurons interactively. It combines <!-- count:studio_catalogue_models -->185<!-- /count --> catalogue models,
custom ODE editing, 16 analysis views, and Verilog RTL generation in a single
interface.

The main toolbar opens a searchable **Hardware catalogue** without requiring
optional synthesis tools. The **FPGA synthesis** workbench includes the same browser
for registered device-planning profiles, NIR capability manifests, FPGA targets
and board drivers. It shows required software, constraints and registration
sources while keeping tool reachability and physical evidence separate.
Selecting a registered FPGA target updates the existing synthesis controls
without running a tool. See the [hardware manual](../studio/manual/hardware.md)
and read-only `GET /api/hardware/catalogue` API.

## Installation

```bash
pip install sc-neurocore[studio]
```

This installs FastAPI and Uvicorn alongside the core package. A published
wheel also carries the built user interface in
`sc_neurocore/studio/frontend_dist/`, so no Node.js toolchain is needed to run
the Studio.

An installation from a source checkout carries the interface only if
`studio/frontend/dist/` has been built first (see
[Development](#development)); without it the build still
succeeds, and `sc-neurocore studio` says that there is no interface and opens
the API documentation at `/docs` instead in development. Lab/production disables
the interactive `/docs` and `/redoc` pages to avoid loading documentation scripts
from external CDNs; the launcher falls back to `/openapi.json` when the UI is
absent. The OpenAPI schema remains available in every profile. Release builds set
`SC_NEUROCORE_STUDIO_UI=required`, which makes a build without the interface
fail. Before the wheel can be published, the release workflow installs it into
a clean environment, launches `sc-neurocore studio` from that installation and
checks the root redirect and downloads every asset named on the interface
page. It compares the model names from the running API with the registry
inside the wheel. Each name must appear exactly once, in any order.

To repeat the check from the repository, choose a free loopback port and
point the tool at the Python interpreter of a separate installation.

```bash
python tools/studio_installed_acceptance.py --python /path/to/venv/bin/python --port 8765
```

The command prints a JSON report. On success it includes the package path
and the counts of assets and models. On failure it returns exit code 1 and
names the failed check. Network errors include the GET address and the
time limit in seconds. Limits scale with the load on the host. The command
stops its own server after the check, forcing it to exit if necessary.

## Quick Start

```bash
sc-neurocore studio
```

Opens `http://127.0.0.1:8001/studios/sc-neurocore/` in your browser; the
root `http://127.0.0.1:8001/` redirects there. The Studio starts in **Model
mode** with <!-- count:studio_catalogue_models -->185<!-- /count --> neuron models browsable by category. Switch to **ODE mode** to
write custom equations.

The launcher opens the selected page after the local server is listening. If
the port is already in use, startup fails without opening a browser.

The first screen opens on an operator workbench rather than a landing page. It
shows the saved-project/session state, selected model or ODE mode, simulation
state, audit/capability evidence health, compile/synthesis readiness, and
evidence-bundle export availability. The export card targets synthesis evidence
first, then compile evidence, then saved-project evidence, and opens the owning
surface when that scoped bundle is already available for artefact download; for
a project, that is its entry under **Projects** in the left panel.
Each card links to the production Studio surface that owns the action. The next
left-panel section is a readiness panel derived from
`/api/studio/operator/status`; it turns route-policy, identity, audit, job
root, runtime-limit, and capability gaps into `ready`, `warning`, and
`blocked` rows before the operator opens Admin or runs release preflight.
In a deployment that requires sign-in, Studio reloads this status after
restoring your session. **Logout** asks whether to save the open work to a
project or to close it, then loads the page afresh, without that work and
without the previous session's operator status and evidence links. Sign in and
use **Refresh** to read the current status.

If the model, experiment or template library cannot load, Studio shows a separate alert
with a **Retry** button for that library. Previously loaded entries remain
visible and may be out of date. A successful retry replaces the list and clears
its alert; retrying the model library also retries an initial model-detail
request that failed. A library refresh does not switch an equation experiment
to a catalogue model.

If one model or experiment cannot load, Studio names it and gives the reason;
choose it again to retry. If you have chosen something else meanwhile, Studio
does not report the failure.

To use a different port:

```bash
sc-neurocore studio --port 9000
```

## Project directory and recovery

Server projects use `~/.sc-neurocore/studio/projects` by default. To select a
different directory, set `SC_NEUROCORE_STUDIO_PROJECT_ROOT` before launching
Studio. Choose a [local filesystem on the Studio host](../studio/workspaces.md#one-writer-at-a-time). For example, on Linux:

```bash
export SC_NEUROCORE_STUDIO_PROJECT_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/sc-neurocore/studio/projects"
sc-neurocore studio
```

The configured value must be a nonempty absolute directory path; a literal
`~/projects` value is refused. Studio resolves filesystem aliases and refuses
an existing file or an unresolvable path before creating runtime state.
Selecting a directory leaves existing projects in their original location;
move or restore them deliberately while Studio is stopped.

`sc-neurocore studio-backup-plan` uses the same configured directory. Add
`--include-local-paths` to inspect the exact local locations. When restoring
projects to a different directory, set the same environment variable before
relaunching and check the saved-project list. Browser session storage remains
separate from server projects.

## Recording formats that wait for the Spike Format Bridge

Status of 2026-12-23: the Spike Format Bridge has one release, 0.1.0. It holds
the package foundation without any reader or converter, and it needs CPython
3.13, while this package needs 3.14. The sections below on NWB Units, AEDAT 2.0,
3.1 and 4.0, event tables, N-MNIST and Prophesee recordings, and on signed
datasets and their export, describe the Studio's side. No released Bridge
completes them yet. `GET /api/recordings/catalogue` says what an installation
can read, and an upload of any other format is refused with HTTP 503 before
anything is stored.

## Import NWB Units

Open **Recordings** and select an original Neurodata Without Borders (`.nwb`)
file. **Inspect** shows the Units count, spike count, epoch and exact tick rate
when available. It also reports other source members outside the Units conversion.
Studio needs the Spike Format Bridge and its HDF5 runtime installed in the
environment that runs the Studio worker. If either provider is unavailable,
Studio refuses the request before reserving an upload.

Choose **Import NWB Units** to convert the selected Units to Spike Log.
Studio looks up the uploaded file's SHA-256 in the operator-pinned evidence
catalogue. The entry supplies the manifest, selection, verification declaration,
registry and referenced evidence for that exact original. You can inspect a
supported recording before its evidence is configured. A missing or nonmatching
entry prevents import. In the supervised launcher, select the catalogue with
`spike_log_input`. Its `root` contains `catalogue.json` and the selected
per-source closures. Pin the catalogue's SHA-256 with `catalogue_sha256` and
set `closure_max_bytes` to cover the exact controls and referenced objects,
including original bytes when cited by the manifest. Set the Studio recording
byte ceiling separately for upload and ZIP download.

After a successful import, **Download verified recording** serves a ZIP with
the native Spike Log package in `native/` and the conversion report in
`conversion/`. The report verifies the selected Units event payload and
includes its source verification scope. The ZIP is accessible through the
owner's recording job.

With a saved project open and signed approvals configured, **Import NWB Units
into project** also attaches the verified evidence to the revision selected
when you start the import. **Project datasets** lists the recording owner's
attachments with the signed manifest and conversion identities. **Download
Spike Log** checks the saved native file against the signed target reference
before sending it. **Current eligibility** states what the selected policy said
of the conversion when it was attached. Saving a later project revision keeps
the earlier attachments, and opening the project again reads the list anew.
A competing save before attachment asks you to retry against
the current revision. If the signature or approval is unavailable, the job
still offers its verified import ZIP.

Dataset actions require access to the saved project. Within an accessible
project, attachments and their downloads stay scoped to the actor who attached
the recording.

Select the operator-prepared approval catalogue with
`SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT` and pin the raw SHA-256 of
`catalogue.json` with `SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256`. The Bridge
catalogue uses the independently selected registry and each conversion's
policy, trust context and signed inventory digest. The app needs read access
to the selected evidence store and write access to the Studio project root.
Dataset evidence is stored beside the workspace revisions. Project backup
must include that directory. Project JSON export transfers the workspace
state. The stored evidence retains the evaluation time and eligibility from
the selected verification policy.

## Export a signed DVS dataset

Choose **Export NPZ with evidence**, **Export NPY with evidence** or
**Export CSV with evidence** next to an attached DVS dataset. Studio
checks the actor's saved revision and stored recording before submitting the
job. The worker verifies the selected source approval and replays the native
Spike Log before making the ZIP available. The result records the exact
revision digest that was checked at admission.

Before packaging, Studio checks the output directories for the selected
format and records each file's relative name, byte length and SHA-256.
Studio compares the recording's byte length and SHA-256 with the target
in the converter's receipt. The target must describe the raw bytes of the
selected format. This catches a recording changed after conversion, even
when its size stays the same. The check reuses the recorded digest.
Studio then reopens the completed ZIP and compares every member with that list.
A missing, duplicate, empty, additional or changed file fails the job
before the new download replaces the previous one. If verification fails,
check the converter output and the recording job's byte limits, then retry
the export. The receipt check covers the recording. The archive check covers
all packaged files from the moment Studio inventories them. Source approval
is checked separately.

To exercise the publication checks in a dedicated Linux test process,
install the Studio wheel and the approved Bridge provider together. Set
`STUDIO_TEST_APPROVAL` to a signed N-MNIST project artefact JSON file and
configure the matching approval and Spike Log catalogues as for the worker.
Use a disposable test deployment with a 256 MiB job budget. Run
`python -IB -m pytest tests/acceptance/studio_dataset_archive.py` from the
checkout. The tests export NPZ, NPY and CSV, and check refusal of damaged
evidence and archives as well as cancellation. The process uses Python
audit hooks to time changes inside its temporary job directories. Exit
the test process after the run.

### Verify a signed dataset during release checks

The standard codec release script runs this suite in a separate process
after the paired recording checks when a dataset is configured. Use the
installed wheel interpreter with the compatible provider and pytest.
Set `STUDIO_TEST_APPROVAL`, `SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT`,
`SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256`, `SC_NEUROCORE_STUDIO_SPIKE_LOG_ROOT`,
`SC_NEUROCORE_STUDIO_SPIKE_LOG_CATALOGUE_SHA256` and
`SC_NEUROCORE_STUDIO_SPIKE_LOG_CLOSURE_MAX_BYTES`. Use absolute paths and
a fresh report directory. To run just this check from the source checkout
on Linux, use the following commands.

```bash
mkdir "$REPORT_DIR"
bash .github/scripts/accept-studio-dataset.sh "$INSTALLED_PYTHON" "$REPORT_DIR"
```

With no approval file or dataset catalogue configured, the report
`codecs-studio-dataset.json` records `unconfigured` and zero cases.
This leaves signed dataset qualification open. Setting any of those three
dataset variables requires all six settings. A missing prerequisite, a
failed case or an incomplete run fails the configured check. A passing
report identifies the test source by SHA-256 and lists all 18 cases.
The local `--installed-only` codec check does not run the Studio suite.

For isolated deployments, configure both `spike_log_input` and
`dataset_approval_input` in the launcher JSON. Set the latter's `root` and
`catalogue_sha256` to the same approval catalogue selected for the API by
`SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT` and
`SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256`. Both catalogues must be
readable by the compute identity. Project files stay with the API. The worker
uses the admitted recording receipt and the operator-pinned catalogues.

The ZIP contains `recording.npz`, a `conversion/` directory with the sealed
lossless report and its objects, and `source-approval/` with the separately
signed input conversion. NPZ preserves the exact tick values, geometry,
original occurrence order and repeated events. The export verifier
reconstructs the complete native Spike Log byte for byte.

The NPY ZIP contains `recording.npy` and uses the standalone structured
NPY 1.0 layout. Its `conversion/` closure proves NPY-to-NPZ recovery, and
its `native-conversion/` closure proves recovery of the exact Spike Log.
The attached `source-approval/` applies to the original recording. Studio
binds the requested format to the admitted job and its download receipt.

The CSV ZIP contains `recording.csv` and the same two conversion closures.
It uses signed decimal integer ticks in the columns
`t,x,y,p,stream,kind,side_payload`. The evidence includes the exact rational
tick period, stream geometry, polarity and coordinate origins. The approved
original stays in `source-approval/` with its auxiliary records. Decode
ticks using the sealed clock profile to preserve their exact values.

After extracting the ZIP, Spike Format Bridge's `verify-npz-csv-bundle`
command can check the downloaded CSV against the included NPZ and
`conversion/` closure. For the structured NPY download, use
`verify-npz-npy-export` with the included NPZ, `recording.npy` and that
export's `conversion/` directory. Select the expected NPZ and inventory
digests from the trusted export receipt and use its corresponding Toolkit
registry. Both commands check the physical download and reconstruct the
exact NPZ.

`SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES` bounds both the signed input and
the compressed download. Each conversion closure can use twice that
allowance for the exact source, output and decoded evidence together.
Studio also bounds total decoded ZIP entries. Provision worker scratch for
the candidates and configure the job timeout for the selected recording
size.

## Import a DVS event table

Choose **DVS event table** for a selected event CSV, structured DVS NPY or
stored DVS NPZ. Studio retains the ordinary CSV and NPY sample options.
A stored NPZ selects the DVS event table format directly.

The deployment must select a profile pinned to the exact original digest.
The preview shows the physical format, source time unit, exact tick rate
and origin, per-stream geometry and retained CSV IMU rows. Import opens
the event table with its selected schema and converts its clock exactly.
The conversion retains occurrence order and duplicates. The original
retains any selected CSV IMU records and all five NPZ context members.

Download the verified conversion ZIP or attach the result to a saved project
using the selected signing authority. An attached dataset exposes its signed
evidence and exact Spike Log download.

## Import an AEDAT 2.0 recording

Choose **AEDAT 2.0 recording** after uploading a legacy `.aedat` file.
The extension can identify several AEDAT versions. The file's SHA-256
selects the independently configured DAVIS240C, DVS128 specification or
DVS128 jAER profile. **Inspect** displays the selected layout, lower-left
coordinates, counts and retained stream inventory.

**Import AEDAT 2.0 recording** verifies every DVS occurrence in its
original order at the signed microsecond clock. The package retains the
complete original, including any explicitly selected APS, IMU or trigger
words, alongside the native Spike Log and closed conversion report.
Attach the conversion to a saved project revision using the matching
signed approval.

The evidence descriptor pins `aedat2.json` with the manifest, selection,
registry, declaration and limits. The profile specifies `address_layout`,
`header_bytes` and `stream_id`, along with a unique list of
`retained_streams` selected from `aps`, `imu` and `trigger` for the camera.
Use an empty list for a DVS-only original. It also pins
`maximum_source_bytes`, `maximum_source_records`, `maximum_header_bytes`,
`block_records`, `elapsed_ns`, `maximum_replay_bytes` and
`maximum_audit_bytes`.

## Import an AEDAT 3.1 recording

Select **AEDAT 3.1 recording** for an original `.aedat` file. The file extension
is shared with earlier versions, so Studio asks for a version when it receives
`.aedat`. Studio recognises `.aedat31` directly.

Inspect the file to see the camera sources, packet counts, per-stream geometry
and the original side streams. The Studio deployment must supply a selected
profile bound to the original file's digest, including its source and packet
mapping and invalid-slot disposition. Import preserves valid polarity events
in physical order with the packet's exact microsecond epoch and upper-left
coordinates.

The available conversion ZIP contains the native Spike Log and independently
verified conversion evidence. The source audit and original recording retain
all selected frame, IMU, special, hardware spike and invalid records. A saved
project can attach the result when the selected signing authority approves its
complete conversion. The signed dataset then exposes the verified Spike Log
download.

## Import AEDAT 4.0 DVS events

In **Recordings**, select an original `.aedat4` file. **Inspect** shows the
source compression, the recorded microsecond tick rate and the complete stream
roster, including empty streams. **Import AEDAT 4.0 DVS events** converts the
ordered DVS occurrences to Spike Log, preserving timestamps, pixel coordinates,
polarity, stream identity and duplicates. The conversion retains the original
file, including frame, IMU and trigger data. Those streams remain outside the
native DVS replay. Compressed input also requires the host LZ4 or Zstandard
library used by the recording.

Use the same `spike_log_input` catalogue as for NWB, with a separate closure for
each selected original. In the AEDAT 4.0 closure, add the raw SHA-256 of
`aedat4.json` as `controls.aedat4`. This operator-selected JSON object has
`source_limits` (every limit of the AEDAT 4.0 conversion), `block_records`,
`elapsed_ns`, `maximum_replay_bytes` and `maximum_audit_bytes`. Select the
same limits that produced the approved conversion evidence. The recording
ceiling must accommodate both the selected byte bounds and the complete ZIP.
An original without a matching catalogue entry is available for inspection.

**Download verified recording** serves the native package and conversion
report. With a saved project open and signed approval for the exact
conversion, **Import AEDAT 4.0 DVS events into project** also attaches it
to the selected revision. **Project datasets** identifies its source format
and serves the verified Spike Log file.

## Import a labelled N-MNIST sample

Open **Recordings**, select the original `.bin` file and choose
**N-MNIST sample (.bin)** in **Format**. A `.bin` extension is also used by
other formats, so the selection is explicit. The upload's SHA-256 selects
the sample identifier, digit label, stream ID and timestamp interpretation
from the operator's evidence catalogue. **Inspect** shows the selected
sample and the verified event and clock-marker counts. A recording without
a matching sample selection cannot be inspected or imported as N-MNIST.

Add the raw SHA-256 of the selected profile file `nmnist.json` as
`controls.nmnist` in the per-source `spike_log_input` closure. The profile
contains `sample_id`, `label` (0 through 9), `stream_id`, `timestamp_mode`
(`plain` or `orchard-y240`), `maximum_source_bytes`,
`maximum_decoded_bytes`, `block_records`, `elapsed_ns`,
`maximum_replay_bytes` and `maximum_audit_bytes`. Use the original values
from approved conversion evidence and include its exact native manifest,
selection, verification declaration and associated object store in the
closure.

**Import N-MNIST sample** verifies the ordered DVS payload and retains the
original file and selected label in the evidence. For a saved project,
**Import N-MNIST sample into project** also attaches the dataset to the
selected revision if the signed approval catalogue admits that exact
conversion. A verified import without signed approval remains available
as a ZIP download.

## Import a Prophesee RAW recording

In **Recordings**, select an original `.raw` file and choose
**Prophesee RAW recording (.raw)**. The pinned evidence catalogue uses the
upload's SHA-256 to select its EVT2 or EVT3 profile. **Inspect** displays
the encoding, sensor geometry, DVS event count, clock wraps, unclocked words
and stream roster.

Include the SHA-256 of `prophesee_raw.json` as `controls.prophesee_raw` in the
per-source Spike Log evidence closure. Use the exact `encoding`, `geometry`
(a width/height pair or `null` for header geometry), `byte_order` and
`retain_external_triggers` from the approved conversion. The profile also
requires `maximum_source_bytes`, `maximum_header_bytes`, `maximum_words`,
`block_words`, `block_records`, `elapsed_ns`, `maximum_replay_bytes` and
`maximum_audit_bytes`. Include the matching native manifest, selection,
verification declaration, limits and object store.

**Import Prophesee RAW recording** verifies contrast events in original
occurrence order, including repeated timestamps. The recording evidence
retains the original RAW and accounts for trigger edges and unclocked words.
The Spike Log stores the clock-resolved DVS events. Download the complete
native package and conversion report as a compressed ZIP. The import can
also attach a signed dataset to a saved project revision if the approval
catalogue admits the exact conversion.

For large approved inputs, set `SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES` to
cover the selected native package and the compressed download, up to 1 GiB.
Set `SC_NEUROCORE_STUDIO_SPIKE_LOG_CLOSURE_MAX_BYTES` to cover the supplied
evidence and `SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS` to allow native
conversion, independent replay and packaging to finish.

## Import a Prophesee HDF5 recording

Select **Prophesee HDF5 recording** and upload a Prophesee event recording
with the `.hdf5` or `.h5` extension. The optional Bridge HDF5 runtime must
be available. Studio selects the HDF5 profile by the exact uploaded SHA-256.
**Inspect** shows the layout, sensor geometry, DVS events, trigger edges
and stream census. **Import Prophesee HDF5 recording** independently
replays the contrast events at the native microsecond clock, retaining
repeat occurrences and the complete HDF5 original with its indexes.
The ZIP contains the native package and its closed conversion report.
Attach it to a saved project revision through a matching signed approval.

The evidence inventory pins `prophesee_hdf5.json` alongside the native
manifest, selection, registry, verification declaration and limits.
The profile specifies `geometry` as two integer dimensions and
`retain_external_triggers` as a boolean. If trigger edges are present, set
it to true to retain the edges in the original. The lossless native
conversion covers the DVS contrast dataset. The profile also pins
`maximum_source_bytes`, `maximum_source_records`, `maximum_source_indexes`,
`maximum_source_chunks`, `maximum_source_chunk_bytes`,
`maximum_source_decoded_bytes`, `block_records`, `elapsed_ns`,
`maximum_replay_bytes` and `maximum_audit_bytes`.

## Two Modes

### Model Mode

Browse all sc-neurocore neuron models grouped by category (Conductance, IF,
Oscillator, Bursting, Hardware, Network, Statistical, AI). Each model's
parameters appear as sliders. Models are auto-classified by firing pattern
(tonic, bursting, adapting, irregular, chaotic, silent) with colour-coded
badges.

When a model has a canonical bundled schema, the sidebar also exposes its
schema-declared, compiler-supported integrator choices and supported signed
Q-formats. In **RTL Configuration → Functions**, choose `v2` (the default
function units) or `lut-v1` (lookup tables). [Compare their errors](../studio/numeric-contract.md#choose-the-circuit-for-each-function)
before choosing a circuit for the device.

Projects and sessions keep this choice. When you open older work without it,
Studio tells you it selected `v2`. Choose `lut-v1` to reproduce a table
circuit. An unavailable saved option stays visible until you replace it.
Changing the choice clears the previous RTL and its measurements.

**Generate RTL** compiles the selected model, parameter overrides, timestep,
integrator, Q-format and function implementation in an isolated job.
The response includes
`studio.compile-traceability.v1` provenance with the exact model/schema and
configuration used, including the canonical schema digest. Models without a
canonical schema fail closed: Studio does not infer a fuzzy schema match or
silently substitute an ODE.
If a fixed-point configuration is refused, the guided compile step shows the
reason. Choose a representable Q-format or adjust the model parameters before
compiling again.

For `euler` and `map` configurations, **Run RTL co-sim** advances the guided
workflow through a real bit-exact parity gate before synthesis. The guided
action becomes available when the workspace is idle. The isolated
job generates the maintained bit-true C reference and the same configured RTL,
compiles them with GCC and Icarus Verilog, executes the RTL with VVP, and
compares `spike_out` plus every state output as signed integers after every
model step, which takes `cycles_per_step` clock cycles of the RTL.
The path-free `studio.cosim-parity.v1` report records the exact model/schema
configuration, bounded stimulus, signal set, source and trace digests, tool
versions, and the first mismatch when parity fails. Complete sources and traces
remain path-confined job artefacts. `exp_euler`, `rk4`, and `gauss_seidel` are
compile-only until a maintained bit-true reference lowerer exists; Studio
disables the parity action and blocks model-mode guided synthesis rather than
claiming an approximate pass.

The panel of the model gives the number of **steps** that the service makes in
the duration that is set. A model whose step is in seconds, or combines many
small steps in one, is counted in the time that one of its steps lasts. A run may
take 100,000 steps; for a longer one the panel names that limit, and the service
refuses it instead of shortening it.

**Pattern filter:** click a pattern badge in the model list to filter.

**Reference documentation** in the sidebar opens the selected model's page from
the installed documentation. It says so when the model has none. When the page
could not be loaded, it says why; open the section again to try once more.

### ODE Mode (custom equations)

Write ODEs in Brian2-style syntax in the Monaco editor:

```text
dv/dt = -(v - E_L) / tau_m + I / C

# threshold: v > -50
# reset: v = -65
```

Five built-in templates: LIF, Izhikevich, AdEx, Hodgkin-Huxley, FitzHugh-Nagumo.
The last two have no reset. They carry the line `# detection: crossing` and count
one spike for each time the voltage reaches the threshold. Without it, every step
above the threshold counts. See
[Which Steps Count as a Spike](../studio/ode-editor.md#which-steps-count-as-a-spike).

## Analysis Views

The Studio provides 16 view tabs, each showing a different analysis of the
current simulation:

| View | Tab | What it shows |
|------|-----|---------------|
| Trace | Trace | Voltage + current + spike raster with zoom/pan |
| Phase portrait | Phase | v vs w trajectory with nullcline overlay |
| ISI histogram | ISI | Interspike interval distribution |
| f-I curve | f-I | Firing rate vs input current |
| Bifurcation | Bif | Parameter sweep → voltage attractor scatter |
| 2D Heatmap | 2D | Two-parameter sweep → firing rate colour map |
| Sensitivity | Sens | Parameter importance bar chart |
| Spike-triggered average | STA | Mean first recorded state over complete windows around spikes |
| Frequency response | Freq | Bode plot: gain and phase lag of the rate vs the frequency of a modulated drive |
| Characterisation | Char | One-click dashboard: pattern, rheobase, f-I, sensitivity |
| Multi-model overlay | Multi | Compare 2-4 models in one plot, each with its own default parameters and step, under the drive of the page |
| A/B Comparison | A/B | Split-view of two configurations |
| E-I Network | E-I | Excitatory-inhibitory network raster + population rates |
| Code generator | Code | Python script + one-liner for notebooks |
| Precision | Fixed-point precision | Float64 vs bit-true fixed-point kernel run + parameter-quantisation run, error traces |
| Verilog RTL | RTL | Generated Verilog from the selected schema-backed model or custom ODE |

A bifurcation or heatmap sweeps a parameter from a fifth to three times its value, in 40 points or in 15 along each
axis. The sweep stays within the range that the model declares for the parameter, and a parameter that counts whole
things is swept in whole numbers, which can take fewer points. The whole sweep is refused when the model cannot take
one of its values together with the other settings. A saved project keeps the settings and not the results: after it is
opened, the sweep has to be run again.

### Trace View

The main view shows:

- **Voltage traces** for all state variables (colour-coded)
- **Current injection** subplot showing the input protocol
- **Spike raster** with red tick marks
- **Zoom/pan**: mouse wheel zooms the time axis centred on cursor, drag to pan,
  double-click to reset. The time axis names the interval on display. If the
  plot becomes too small to draw, the interval stays fixed until the trace fits again.
- **Crosshair cursor** with the time and the step of the sample and the value of
  each variable, small ones with three significant digits
- **Axis labels**: time in ms, the states by name or by the unit a run declares
  for them, the drive in the model's own units
- **Imported data overlay**: paste CSV data to compare with simulation

In every view the numbers of an axis have the decimal places its gridlines
need, or a power of ten where that is shorter, and its name stands on a row of
its own below them. A number that would touch its neighbour on a narrow plot is
left out; its gridline stays.

Legends and sentences stand on rows of their own, above the panel they belong
to and clear of the curves. On a narrow plot they take more rows. Where a panel
would get too low for that, a view leaves out whole sentences and never half of
one: the dashboard of a characterisation then points to the data table, and the
elasticities say how many of the parameters have a bar.

The class, the source and the digests of the result stand in a row above the
plot. Only the reading beside the pointer and an open data table lie over it.

The canvas is pixels, so it names itself with a sentence a screen reader
reads: the variables, the run's length and step, its spike count, and each
variable's range and final value. **Data table** (above the plot, on the right)
shows the same numbers as a table. Both are read from the display projection
the server sends, whose bucket extrema keep every minimum and maximum and whose
last sample is the run's last, so they are the run's own values. Other views
name themselves by title and point to the CSV and JSON exports for their
numbers.
Below the table of an analysis stands how it was computed, what it rests on and
what it does not say, in the words that the service returns with the result.

A result stays on the page when the settings change. The plot then says that it
was computed with other settings than those on the page now: above the plot, in
its name for a screen reader and in the caption of the data table. Setting the
values back, or running the analysis again, removes the remark. This holds for
every view that draws a result of the experiment, the multi-model overlay and
the E-I network included. An A/B comparison also depends on the model that is
chosen as model B, and a sweep on the parameters that are chosen for its axes:
with others, or none, it is outdated. Such a result is not saved as a file
either: JSON, CSV and SVG are offered again as soon as the settings are its own
or it has been computed again. These files hold the run on the page, also in the
view of an analysis, and their buttons say so there. Only the frequency response
and the picture of a characterisation are files of their own view.

Every run takes the settings as they are when it starts: an analysis, a
compilation, a synthesis or a run of the network. If they change during the run,
its outcome belongs to none on the page and is not shown. Its view says so until
the run is started again or another experiment is opened.

A chosen model runs with its own parameters and time step. While they load, or
when they could not be loaded, the status bar says so, and **Run** and the
analyses stay closed. To load a model once more, choose it again.

A series with more samples than the plot has pixel columns is stroked as each
column's first, lowest, highest and last sample, plus one sample either side of
the visible window, so every visible extreme survives while the path the
browser draws stays bounded. The result data are not changed; this applies
wherever a series is longer than the server's own display projection, such as
an imported trace. A series whose horizontal values do not increase (a phase
portrait) is drawn in full. Every parameter slider carries its name and unit
and states its value for assistive technology. A value that an example, a
project or a link brings may lie outside a slider's usual bounds or between its
steps. The slider then reaches as far again beyond the value and takes finer
steps, so that its thumb stands at the value.

### Spike-Triggered Average

`sc_neurocore.studio.analysis.spike_triggered_average` averages a trace around the spikes of a
run:

```python
from sc_neurocore.studio.analysis import spike_triggered_average

trace = [0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 3.0, 8.0]
answer = spike_triggered_average([], trace, spikes=[2, 6], dt=5.0, window_ms=20.0)
print(answer["time_ms"])  # [-10.0, -5.0, 0.0, 5.0]
print(answer["average"])  # [0.0, 2.0, 2.0, 4.0]
```

- The window is stated in milliseconds, 10 ms on each side unless `window_ms` says otherwise,
  and does not depend on the step of the run. Each side is at least one step and at most a
  quarter of the run.
- A spike counts when its whole window lies inside the run. `n_spikes` spikes were averaged
  and `n_left_out` were not.
- `requested_half_window_ms` and `half_window_ms` state the side that was asked for and the one
  that was used.
- An average needs two whole windows. Without them `average` is empty and `reason` says how many
  spikes the run has and how many of them have a whole window.

*Changed 2026-12-23:* up to version 4.3.0 one whole window was enough for an average, and a
window wider than the run gave none.

### Characterisation Dashboard

Click **Characterize** to run a one-click analysis that produces:

- Firing pattern classification
- Threshold current (rheobase estimate)
- f-I curve
- The five parameters that change the firing rate the most, of the first 15 of the
  request; the dashboard says how many others were not tried, and the data table has
  all of them by name, tried or not; in the answer, `sensitivity_untried` names those
  that were not
- State variable ranges

### E-I Network

Simulates a balanced excitatory-inhibitory LIF network. When the Rust engine
is installed, the entire simulation runs in compiled Rust — connectivity
construction, Poisson input generation, Euler integration, spike detection,
and rate binning happen in a single `py_simulate_ei_network()` call with zero
Python per-timestep overhead. The clock counts complete decimal steps. A
duration of 0.3 ms and a timestep of 0.1 ms therefore run three steps. Studio
uses NumPy when the engine is unavailable or an older wheel would compute a
different step count.

Parameters (adjustable via sidebar sliders):

- Neuron counts (N exc, N inh)
- Synaptic weights (E→E, E→I, I→E, I→I)
- Connection probability
- External Poisson drive rate (Hz)

Displays a spike raster (blue = excitatory, red = inhibitory) and population
firing rate traces below it on the same time axis. A rate holds for its whole
bin and stands under the spikes that made it.

## Current Injection Protocols

Five injection protocols for all simulations:

| Protocol | Description |
|----------|-------------|
| Constant | Steady current for full duration |
| Step | I from 20 % to 80 % of the run, 0 before and after |
| Ramp | Linear increase from 0 to I |
| Pulse train | Five pulses per run at amplitude I, each on for a fifth of its period (at least 10 steps per period, 2 on) |
| Sine | `I · sin(2π f t)` at `frequency_hz`; the frequency response adds a `bias` it oscillates about |

The HTTP API, Python equation simulator and Python precision comparison
reject unknown protocol values before starting a simulation. Direct Python
simulation accepts a nonzero `bias` only with the `sine` protocol.

## Interactive Features

- **Auto-simulate**: simulation reruns 250ms after any slider change
- **Keyboard shortcuts**: Space=run, 1-5=switch between the first analysis
  views, arrow keys/Home/End=move within the view switcher, ?=help overlay.
  Space runs once per press. Browser commands and text composition retain
  their keyboard input.
- **Session save/load**: save named sessions to localStorage
- **Shareable URLs**: state encoded in URL hash (click **Share link**)
- **10 preset experiments**: threshold exploration, adaptation, bursting, chaos,
  hardware comparison, and more. Each is simulated once with the settings that
  the sliders then show; an f-I curve or a precision comparison that it suggests
  follows. Nothing computed for the former experiment stays on the page. A
  current, duration, protocol or seed that you change while an example is
  loading stands. If you change the equations or parameters meanwhile, the
  example is not opened, and the page says so
- **CSV export** saves the recorded scalar traces at their post-step sample
  times, together with the input current. The toolbar warns when the state
  record is incomplete. A file headed `time,current` has no voltage column
  for **Import trace**. On **A/B compare**, both **CSV** and **JSON** save
  the run on the **Trace** tab. If the service omits full-resolution samples,
  choose **CSV** to see why. Studio saves no CSV in that case.
- **JSON export** saves the response with path-free
  `studio.simulation-run.v2` reproducibility metadata. It includes the
  display projection, available snapshots and any raw scalar and vector
  traces the service returned. Check `state_layout.incomplete_reasons` for
  gaps in the state record and `raw.reason` for omitted scalar samples.
  A vector named in `raw.vector_snapshots_only` has only its initial and
  final values, even when `raw.included` is true.
- **Evidence labels**: trace and analysis plots surface evidence
  classification, source, input digest, and result digest labels
- **PNG export**: screenshot the current plot
- **Code export**: a standalone script built from the resolved experiment. It
  re-resolves the request, refuses if this installation would resolve a
  different experiment, and runs it through the public runner — so the time
  step, drive protocol, initial state, parameters and randomness travel with
  the export instead of being guessed from the model's constructor
- **Replay pack**: a sealed `studio.replay-pack.v4` document with the
  re-resolvable request, the specification, its identity digest, the complete
  expectation (every spike event, full scalar/vector state samples bound to
  trace digests, initial and final state, drive digest) and the environment
  that sealed it. Replay it with
  `python -m sc_neurocore.studio.replay_pack <pack.json>`. Historical
  `studio.replay-pack.v1` packs remain readable; packs without state samples
  support exact digest agreement only, so a differing digest is a mismatch
  even with a positive tolerance. See
  [Replay and code export](../studio/replay-and-export.md).

The **Sessions** list stores named experiment snapshots in this browser;
**Save session** does not create a server project. A successful write is
announced beside the list. If storage is full, unavailable or refuses a write,
an alert explains that the session-list changes remain in this page only.
The last stored list stays intact, so reloading may bring back a session whose
deletion could not be saved, or omit a newly added session. The current page
keeps those changes usable; saving a session again after storage recovers
writes the current list. Use **Save project** for a separate server copy of
the current experiment.

## One effective experiment per run

The resolved Python specification owns immutable snapshots of its inputs.
Editing a returned dictionary or a result's experiment metadata cannot change
a subsequent execution or its cache identity.

Before anything runs, a simulation request (`/api/simulate`,
`/api/models/simulate`, `/api/multi-simulate`, or the `simulate` kind of
`/api/analysis/jobs`) is resolved into one `experiment`
(`studio.experiment-spec.v2`) that the response returns and whose digest keys
the result cache:

- `model` — class, module SHA-256, descriptor SHA-256 and contract digest,
  canonical schema profile and its SHA-256 (or `equations` with the equation
  digest and the declared variables for the playground).
- `numerical` — method, family, effective `dt` with its source (`override`,
  `model_default`, `model_attribute`, `studio_default`), sub-steps and time
  unit; `steps` — the exact step count and effective duration. A synchronous
  run of more than 100 000 steps is refused with
  `execution_mode = job_required` and the job route, never shortened. One run
  of a job may take 2 000 000 steps; a longer one is refused on every route
  with `execution_mode = refused`. The same answer is given at the synchronous
  limit where no job can replace the route: for a classification, a
  characterisation, a precision comparison, a comparison of two runs, several
  runs in one request, a figure and a replay pack or notebook. A single run of
  a comparison can go to a job of its own.
- `initial_state` — typed initial values (descriptor-declared for models;
  playground equation variables default to 0.0, and additional initial values
  declare held state). Held variables keep their value between steps unless
  an authored reset changes it. Both equation and held states enter the
  experiment digest and the recorded state traces.
- `protocol` — kind, amplitude, the explicit sine `frequency_hz`, the fixed
  step/ramp/pulse fractions and the SHA-256 of the drive samples.
  When the duration-to-timestep quotient exceeds the numeric range,
  simulation, replay export and job admission return a duration refusal.
  Calls to the lower-level Python simulators can execute the bounded
  prefix of a finite request when a step cap applies.
  Analysis cost projection refuses an unrepresentable clock in synchronous
  requests, progress streams and job submissions. Adjust the duration or
  timestep before retrying. Requests above a synchronous work budget receive
  the job route when a job of the same kind exists.
  Ordinary sine requests retain their established sample bytes. If an
  intermediate product overflows, the sampler rescales the phase before
  deciding whether it can be represented. Zero modulation preserves the
  bias, and unrepresentable phases or samples cause a field-specific refusal.
- `randomness` — `kind` (`none`, `seeded-model`, `diffusion-noise`), the
  effective `seed` and its source (`request`, `model-default`,
  `playground-default`, `drawn`), the requested `trial` (`replay` or `fresh`)
  and the effective one. A seed on a deterministic model or on noise-free
  equations is rejected; a fresh trial draws a seed, reports it so the trial
  can be replayed, and is never cached. Playground diffusion noise (`xi`) is
  the counter-based normal draw keyed by the run's seed, like `rand()` and
  `randn()`, not the process-global stream.
- `backend` — the selected backend and the rejected alternatives with their
  reasons; `runtime` — package, Python and NumPy versions and the equation
  builder digest.

Explicit request defaults resolve to the same experiment as omitted ones, so
the GUI, the API and a replay from an exported response share one effective
configuration; `cache.hit` says whether a replay came from the cache and the
run manifest carries `experiment_sha256` and `trial`.

## Complete state and raw-result custody

Every simulation response (`/api/simulate`, `/api/models/simulate`,
`/api/multi-simulate`) returns the complete run next to a bounded display
projection:

- `state_layout` — the state the model declares (its committed descriptor
  `[state]` table for catalogue models, the equations for the playground),
  each variable with its role from the canonical schema profile
  (`biological`, `auxiliary` or `unassigned`), unit, meaning, declared initial
  value, observed kind (`scalar` or `vector`) and shape. A declared variable
  the instance does not expose is listed with its reason; attributes that
  change without being declared are listed under `undeclared_mutable`.
  `complete` is `true` only when every declared variable was recorded at every
  step and nothing undeclared changed; `incomplete_reasons` says why not.
  Name heuristics are not a state source.
- `observation` — the clock: the initial snapshot is at 0 ms, sample `i` is the
  state after step `i` at `(i + 1) * dt`, and drive sample `i` applies over
  `[i * dt, (i + 1) * dt)`.
- `initial_state` and `final_state` — exact snapshots of every observable
  declared variable (vectors as lists).
- `raw` — full-resolution per-step traces of every recorded scalar state
  (`states`), vector states within the element budget (`vector_states`), the
  drive, spike step indices and spike times. When the scalar traces alone
  would exceed `element_budget` the block says so in `reason` instead of
  shortening anything; vectors beyond the budget are recorded in the snapshots
  only and named in `vector_snapshots_only`.
- `time`, `states`, `current_trace` — the display projection, at most 5,000
  points chosen as the per-bucket extrema of every scalar trace and the drive
  plus the first and the last sample, with `display.sample_index` mapping each
  point to its raw step. Peaks, resets and the final sample survive
  reduction; `spikes` are raw step indices and are never decimated. Analyses,
  exports and the spike-triggered average read `raw`, not the projection.
- `effective_inputs` — the effective run inputs receipt; `state_recording` lists the
  recorded and excluded declared variables and `display_points` the size of
  the projection.

For a catalogue model with per-unit spike flags, the spike trace records one
event at each step with at least one firing unit. Continuous model outputs
are observed through the state layout and do not count as discrete spikes.
The experiment runtime includes the catalogue simulator digest so its
event interpretation travels with the recorded result.

`run_metadata` carries the `studio.simulation-run.v2` manifest: the digests of
the request, of the returned payload and of the raw block, the layout source,
whether custody is complete, whether raw traces are included and the
observation clock. Evidence bundles accept both v1 (history) and v2 manifests.

The catalogue routes run on the Python custody backend so every declared
variable is observed. The optional Rust batch backend can be used by analysis
sweeps and catalogue scans when the model declares discrete spike events.
It exports the membrane voltage and no initial snapshot, as recorded in
`state_layout`. Studio runs graded models through the Python reference so
their continuous state is observed and a network threshold is never counted
as a model spike.

The synchronous HTTP and streamed scans use the same catalogue budget.
Studio counts the samples on each model's own clock up to the scan runner's
step cap, then weights them by the model's integration substeps and state
variables. The budget checks both the largest model cost and the sum. Use
`POST /api/models/scan/jobs` when the scan exceeds a synchronous limit. You follow and
cancel [your own analysis and scan jobs](../studio/job-ledger.md#own-analysis-and-scan-jobs)
at the address on the receipt.

## Analysis validity and metric contracts

Every analysis response (`/api/fi-curve`, `/api/bifurcation`,
`/api/sensitivity`, `/api/heatmap`, `/api/freq-response`, `/api/precision`,
`/api/nullclines`, `/api/ir/cosim` and the analysis job kinds) carries a
`contract` block (`studio.metric-contract.v1`): the `kind` of metric, its
`definition`, the `units` of every reported quantity (`model-defined` where
the equation system declares none), the `applicability` conditions, the
`limitations` of the computation and a `domain` verdict — `complete` when
every requested point was evaluated, `partial` when some points were invalid
and are reported, `empty` when none could be. The `analysis_metadata`
manifest repeats the contract kind and the domain so an evidence bundle can
tell a partial result apart without opening it. An invalid point is never a
zero:

- **f-I curve, heatmap** — the rate is the spike count over the whole
  simulated duration (transient included); the contract says so, together
  with the drive protocol.
- **Frequency response** — measured over the largest whole number of drive
  cycles in the run (transient included); a frequency without one whole
  cycle is not measured (`null`, domain `partial`).
- **Sensitivity** — the dimensionless rate elasticity
  `|rate(p+δ) − rate(p−δ)| / (2δ) · |p| / rate(p)` with δ = 10 % of `p`. A
  zero base rate or a zero parameter makes the elasticity undefined; the row
  reports `sensitivity: null` with a `reason` and the domain is `partial` or
  `empty`.
- **Bifurcation** — labelled `numerical-extrema-sweep`: the late-run
  extrema of the analysed `variable` (request field `variable`, first trace
  by default) under the route's drive `protocol`. It is not a bifurcation
  continuation: no branch is followed and no stability is computed;
  `attractor_kinds` says per point whether extrema, a fixed-point mean or an
  insufficient trace was found. A model whose runs record no scalar state is
  refused with HTTP 422, as is a `variable` that the run does not record; the
  refusal lists the recorded names.
- **Nullclines** — each component of the drift field is evaluated at every
  grid sample with NumPy floating-point errors raised; a sample that raises
  or is non-finite is invalid and reported in `validity_0` / `validity_1`
  (rows follow `y`, columns `x`). A contour cell needs four valid corners.
  The field is evaluated at the request's `current` (default 0) with every
  variable outside the two swept ones held at `held` (default: its initial
  value) and the diffusion-noise symbol at zero; `domain.status` and the
  invalid fractions are returned, and the phase view labels a partial domain.
  Under a drive that changes the Studio asks for the nullclines at zero
  current. The phase view then names that current and the range of the drive,
  and for more than two variables the plane in which the nullclines lie.

### Precision comparison

The Python comparison rejects invalid timing and runs exceeding its step
limit. Each run also needs room for the full state and drive traces. If the
requested step count and number of states would exceed the raw trace budget,
the comparison rejects the duration before simulation.

`/api/precision` (and `/api/ir/cosim`) compares three runs of the same
experiment and keeps them apart:

- `float_result` — the float64 explicit-Euler playground run;
- `fixed_result` — the **bit-true fixed-point run**: the generated C kernel
  of the equation system (`sc_neurocore.compiler.intelligence.bit_true_kernel`,
  compared word by word with the emitted RTL in Icarus co-simulations),
  compiled with the host C compiler and driven with one encoded input word
  per step. Its `words` block holds the raw integer state words; `arithmetic`
  states the value encoding, multiply width collapse and rounding, accumulate
  overflow policy, division/modulo/LUT lowering, threshold/reset sequencing
  and the kernel and compiler digests. `backend` is `bit-true-kernel`.
- `parameter_quantisation_result` — float64 with parameters and initial
  state rounded to the word resolution, so parameter rounding can be told
  apart from the fixed-point operations (wrap-truncate multiplies,
  saturation, look-up tables) that only the bit-true run performs. The
  time-step word the kernel applies is reported under `encoding.dt`; all
  three runs receive the same drive samples.

`comparison.bit_true` and `comparison.parameter_quantisation` report, for
every state variable, the per-step absolute error (`trace`, full resolution,
and `display` aligned with the float result's display samples), its maximum,
mean, RMS and final value and the first step beyond half a word resolution;
the spike trains are compared in order (`events`); `saturation` counts the
steps each word spent at the format limits. `error` and `quantized_params`
keep the former summary for the first declared variable (bit-true error).

The request names the word (`q_format`, `Q8.8` = 16 bits with 8 fractional,
8 to 32 bits), the accumulate `overflow` (`saturate` or `wrap`) and product
`rounding` (`truncate` or `nearest`), the `protocol` and `frequency_hz`. A
parameter, expression constant, initial value, time step or drive sample the
word cannot hold is rejected with its field (HTTP 422 `invalid_model_input`)
instead of being clamped — a clamped parameter is a different model, not a
precision effect — as are integrators the kernel does not mirror. Random
draws and the diffusion noise `xi` run in both arithmetics from the same
counter-based generator (default seed), and the arithmetic block states its
key and stream. When the host has no C compiler the route answers HTTP 503
`native_tool_unavailable`; nothing is estimated in its place.

When a reset contains several assignments separated by semicolons, the
precision and co-simulation endpoints validate each assignment against the
requested word format. A refusal identifies the offending assignment in the
`reset` field.

## API Reference

The Studio backend exposes a REST API. All POST endpoints accept JSON.
Replayable simulations are cached (LRU, 64 slots) by the digest of their
resolved experiment; fresh stochastic trials are never cached.

### Core Simulation

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/simulate` | Run ODE simulation |
| POST | `/api/classify` | Run an ODE experiment and classify its firing pattern |
| POST | `/api/models/simulate` | Run named model simulation |
| POST | `/api/compare` | A/B comparison of two configs |
| POST | `/api/multi-simulate` | Simulate 2-4 models in parallel |
| POST | `/api/network/ei` | E-I balanced network simulation |

Equation classification accepts the same request as `/api/simulate`.
The classification response includes the raw run, firing pattern and resolved
`experiment`. For a fresh stochastic classification, resubmit with
`trial: "replay"` and `experiment.randomness.seed` as the request seed to
reproduce its trace and pattern.

Catalogue simulation, replay export and characterisation charge the
synchronous budget using the model's effective sample interval, integrator
substeps and declared state count. The model default or a supplied constructor
timebase takes effect when the request omits its top-level timestep.
Comparisons and multi-simulation apply the per-run limit to the largest cost
and the request limit to the sum of the costs.

#### Model-run contract (`/api/models/simulate`, `/api/export/svg`)

A catalogue model run is fail-closed. The request body rejects unknown keys,
non-numeric or non-finite `params` values and `dt`, non-positive `dt` and
`duration`, and any `protocol` outside `constant`, `step`, `ramp`, `pulse`,
`sine`. The run contract then validates the request against the model class
itself and never substitutes a default:

- every `params` key must be a numerically overridable constructor field of the
  model; private state, derived (`init=False`) fields, factory-initialised
  fields and non-numeric fields (integrator or profile literals, arrays) are
  rejected with the reason;
- integer constructor fields preserve exact Python/NumPy integers without a
  floating-point conversion, including seeds above 2^53; fractional values
  are rejected and model-specific seed domains still apply. Integer-drive models reject
  protocols whose samples are not integral;
- a model with a fixed class-level step (for example `IntegerQIFNeuron`,
  1.0 ms) accepts only that `dt`; a model without any timestep accepts only the
  Studio default of 0.1 ms per step;
- a model whose profile declares a macro step (`HodgkinHuxleyNeuron` and
  `ConnorStevensNeuron`: 1 ms of 100 sub-steps of 0.01 ms; `WangBuzsakiNeuron`:
  0.5 ms of 50) is clocked by that macro step: one sample per `step()` call,
  `duration / macro step` calls, and the response `dt` is the macro step. Its
  `dt` is the sub-step, accepted only at the profile's value, because the class
  chooses its own sub-step count from `dt` and nothing declares how long a call
  lasts at another one. Even an adjacent floating-point sub-step is refused
  before simulation, export or job admission. Such a model cannot form a
  network population, since a network advances every population once per
  `dt`;
- a model whose `step` needs inputs the current protocol cannot supply (for
  example `DendriticNMDANeuron`, which needs glutamate) is rejected before any
  step runs;
- a constructor failure is reported as-is instead of falling back to defaults.

Rejections return HTTP 422 with `detail = {"error": "invalid_model_input",
"model", "field", "reason"}`; body-schema failures return the usual list of
validation errors, including for `NaN` or `Infinity` in the body. A validated
run that raises or produces a non-finite or non-scalar state at some step
returns HTTP 422 with `detail = {"error": "model_simulation_failed", "model",
"backend", "step", "time_ms", "diagnostic"}` and no partial payload; failed
requests are never cached. The equation playground preserves the engine's
authored reason for an integration, reset or expression fault across
simulation and replay exports. A successful run carries an `effective_inputs`
receipt (`studio.model-run-inputs.v1`): backend (`python` or `rust`), effective
`dt` and its source, `step_ms` (the simulated time of one `step()` call, which
is `dt` except for a macro-stepping model), every effective parameter, the applied overrides, the
`step` drive parameter and kind, the protocol, the requested duration, the step
count with a `steps_truncated` flag, the plot stride, and the recorded and
excluded state variables with the exclusion reason (non-scalar, absent, or not
exported by the Rust batch backend). Non-finite values are never rewritten to
zero.

The Python catalogue simulator accepts a positive integer `max_steps` cap.
An invalid cap is reported under `max_steps` before the simulator allocates
the drive trace. When the cap shortens the run, `steps_truncated` records that
the returned traces cover only the admitted prefix.

### Analysis

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/fi-curve` | Firing rate vs current sweep |
| POST | `/api/bifurcation` | Parameter sweep attractor map |
| POST | `/api/sensitivity` | Parameter sensitivity analysis |
| POST | `/api/heatmap` | Two-parameter firing rate heatmap |
| POST | `/api/characterize` | Full model characterisation |
| POST | `/api/freq-response` | Frequency response curve |
| POST | `/api/precision` | Float64 vs bit-true fixed-point compare (`q_format`, `overflow`, `rounding`, protocol) |
| POST | `/api/nullclines` | Nullclines of a 2D section with validity masks (`current`, `held`) |

Analysis responses for `/api/compare`, `/api/fi-curve`, `/api/bifurcation`,
`/api/sensitivity`, `/api/heatmap`, `/api/freq-response`, `/api/precision`,
`/api/nullclines`, and `/api/characterize` include `analysis_metadata` with the
`studio.analysis-result.v1` schema. The manifest records the analysis type,
evidence classification, source (`ode`, `model`, `mixed`, or `unknown`),
input and result SHA-256 digests, the returned result keys, and the metric
contract kind and domain verdict of the payload (`contract`, `domain`; null
for a payload without a contract) without exposing host-local paths. The corresponding plot views surface the evidence
class, source, input digest, and result digest next to the rendered analysis.
`/api/multi-simulate` attaches per-result `run_metadata` with the
`studio.simulation-run.v2` schema so each overlaid trace carries the same
reproducibility provenance as `/api/simulate`.

The frequency-response endpoint drives the model about an operating point:
`I(t) = bias * (1 + depth * sin(2*pi*frequency_hz*t))` (`bias` is the Studio's
current, `depth` 0.5 by default and below 1, so the current never changes
sign). From the spike times `t_k` over the whole drive cycles it reports, per
frequency, the mean rate, the rate's first-harmonic amplitude
`2|Σ exp(−2πi f t_k)| / window`, the gain (that amplitude per unit of
modulating current, `depth * |bias|`), the phase by which the rate lags the
drive, and the vector strength. It used to drive a mean-zero sine
`amplitude * sin(...)` and report the mean rate alone; the default model left
its safety bounds under it. A request that still sends `amplitude` is refused
with that reason.

### Resources

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/templates` | List ODE templates |
| GET | `/api/templates/{name}` | Get template by name |
| GET | `/api/models` | List every catalogue model |
| GET | `/api/models/scan` | Classify all models by firing pattern under the synchronous analysis budget and return `studio.model-scan.v1` evidence metadata |
| GET | `/api/models/{name}` | Get model detail (params, state vars) |
| GET | `/api/presets` | List preset experiments |
| GET | `/api/presets/{id}` | Get preset detail |
| POST | `/api/codegen` | Export a script that reproduces the resolved experiment |
| POST | `/api/export/replay-pack` | Export a sealed pack another installation can run and compare |
| POST | `/api/export/replay-notebook` | Export a cited Jupyter notebook that carries and replays a sealed pack |
| POST | `/api/compile` | Compile ODE to Verilog with source-to-RTL traceability |
| POST | `/api/models/compile` | Compile a catalogue model with its timestep, integrator, Q-format and `function_lowering` (`v2` by default or `lut-v1`). The compiler maps catalogue parameters to schema values and returns HTTP 422 with the reason for a refusal before starting a job |
| POST | `/api/models/cosim` | Compare the Icarus RTL trace with the C reference using the same `function_lowering` and compile settings. As well as compile refusals, HTTP 422 covers an integrator without a bit-exact path or a current outside the Q-format's range |
| POST | `/api/ir/build` | Lower a versioned authored equation model and numeric profile through the native compiler |
| POST | `/api/ir/verify` | Inspect native graph structure without claiming semantic replay |
| POST | `/api/ir/replay` | Reconstruct bound equation source and require the same native graph |
| POST | `/api/ir/emit-sv` | Emit native SystemVerilog with replay of bound source |
| POST | `/api/candidates/validate` | Locate every problem with a candidate model package ([Candidate Models](../studio/candidate-models.md)) |
| POST | `/api/candidates/diff` | Diff a candidate against its parent, mathematically and semantically |
| POST | `/api/candidates/simulate` | Admit a bounded candidate process job (HTTP 202); follow its status route |
| POST | `/api/candidates/review-packet` | Start a review job (HTTP 202). The completed [packet](../studio/candidate-models.md#the-review-packet) reports a pass only if at least one test ran and all passed |
| GET | `/api/candidates/jobs` | Current actor's newest candidate jobs, without result arrays |
| GET | `/api/candidates/jobs/{job_id}` | Actual candidate job state and retained result |
| POST | `/api/candidates/jobs/{job_id}/cancel` | Request supervisor cancellation |
| GET | `/api/candidates/jobs/{job_id}/artifacts/{artifact_path}` | Download a declared actor-owned artefact |
| POST | `/api/fits` | Fit a model's parameters to a split cohort, with hold-out error and identifiability ([Parameter Fitting](../studio/parameter-fitting.md)) |
| POST | `/api/fits/replay` | Run an exported fit again and report whether it reproduced |
| GET | `/api/projects/{name}/comments` | Review comments, each checked against its revision ([Workspaces](../studio/workspaces.md)) |
| POST | `/api/project/{name}/revisions/{revision}/comments` | Comment on one immutable revision, or reply |
| GET | `/api/cache/stats` | Cache hit/miss statistics |
| GET | `/api/health` | Health check |

### Network Canvas

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/graph/models` | List neuron models available for graph populations |
| POST | `/api/graph/population` | Create a population node |
| POST | `/api/graph/projection` | Create a projection edge |
| POST | `/api/graph/validate` | Validate graph JSON and return structured errors |
| POST | `/api/graph/simulate` | Run a graph through the public `Network` runtime |
| POST | `/api/graph/jobs/validate` | Resolve asynchronous identity and work without allocating a job |
| POST | `/api/graph/jobs` | Submit or recover a captured graph under its original retry key |
| GET | `/api/graph/jobs` | List the requesting actor's newest graph summaries with `result: null`. Read an individual job for its receipt |
| GET | `/api/graph/jobs/{job_id}` | Observe one actor-owned graph record and complete-result receipt |
| POST | `/api/graph/jobs/{job_id}/cancel` | Request cancellation through the process supervisor |
| GET | `/api/graph/jobs/{job_id}/result` | Download the complete verified original result bytes |
| POST | `/api/graph/notebook` | Export a tutorial notebook that rebuilds the graph with the public API and checks its spikes |
| POST | `/api/graph/export-nir` | Write the validated graph as a NIR (HDF5) file, returned as base64 with notes |
| POST | `/api/graph/import-nir` | Read a NIR file or a legacy graph envelope into Studio graph JSON |

A graph runs what it declares. Every population names a catalogue model whose
constructor contract accepts the parameters and the graph timestep; every
projection carries a signed weight that agrees with its source population's
type, an explicit connection rule (`random` with a probability or
`all_to_all`), a delay that is a whole number of timesteps and a seed that is
given or derived from the graph seed; populations declare their external
input (`none`, `constant`, `poisson`). The server resolves the graph into
`studio.network-graph-spec.v1`, lowers it to public `Population`,
`Projection`, `SpikeMonitor` and stimulus objects and runs the reference
Python loop; the result (`studio.network-graph-result.v1`) reports the
executed specification, the loop's semantics (previous-step propagation,
delay buffering), a topology artefact with CSR digests, every spike event per
population and a metric contract. Validation reports every error of a graph
at once; nothing is clamped, rounded or replaced by a template default, and an
oversized run is refused rather than shortened. See
[Network Canvas](../studio/network-canvas.md).

**Run background job** uses a distinct asynchronous profile: at most 2000
neurons, 2000000 steps and 2000000 neuron-steps, with no shortened result.
The browser keeps the original request, validation identity and retry key from
before admission until the service confirms the job. **Recover original
submission** observes or retries that same calculation after a lost
acknowledgement; history, reload and saved workspace restoration never submit
another calculation automatically.
Graph inputs, layout, workspace identity and recovery metadata travel with
named sessions and server projects. A legacy named session without graph fields
preserves the existing canvas and undo history. Logout clears account-owned graph
recovery before another account can save. Results are verified from their original
bytes and adopted only after the current graph is revalidated; scientific
edits withdraw adoption while verified historical results remain exportable.
See [background graph jobs](../studio/network-canvas.md#background-graph-jobs)
for all six routes, limits, cancellation, restart and byte-custody details.

### Example: POST /api/simulate

```json
{
  "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
  "threshold": "v > -50",
  "reset": "v = -65",
  "params": {"E_L": -65.0, "tau_m": 20.0, "C": 10.0},
  "init": {"v": -65.0},
  "dt": 0.1,
  "duration": 100.0,
  "current": 10.0
}
```

Response includes `time`, `states`, `spikes`, `spike_count`, `dt`, `n_steps`,
`stats` (rate_hz, isi_mean_ms, isi_cv, isi_histogram), `current_trace`, and
`pattern` (auto-classified firing behaviour), plus the custody fields
(`state_layout`, `observation`, `initial_state`, `final_state`, `raw`,
`display`) described above. Simulation responses also include
`run_metadata` with the `studio.simulation-run.v2` schema, `simulation`
evidence classification, source (`ode` or `model`), input, result and raw
SHA-256 digests, effective `dt`, executed step count, returned display sample
count, spike count, recorded state variable names, layout source, custody
verdict and observation clock.

Analysis responses include `analysis_metadata` with path-free result
provenance. The frontend displays the analysis type, source, and shortened
input/result digests beside the active analysis plot so exported JSON can be
matched back to the API result contract.

## Development

```bash
# Terminal 1: backend
sc-neurocore studio --port 8001

# Terminal 2: frontend dev server (hot reload)
cd studio/frontend
npm install
npm run dev
```

The Vite dev server proxies `/api/*` to `http://127.0.0.1:8001`.

Production build:

```bash
cd studio/frontend
npm run build   # → studio/frontend/dist/; an x86_64 processor needs AVX2, see the installation manual
```

A checkout's `sc-neurocore studio` serves this build once it exists, and the
package build copies it into the wheel as `sc_neurocore/studio/frontend_dist/`;
an installation serves its own copy first.

The production build serves two entry surfaces from the same source tree:

- the standalone application at `/studios/sc-neurocore/`;
- the Module Federation 2.x remote at
  `/studios/sc-neurocore/remoteEntry.js`, with federation identity
  `sc_neurocore` and expose `./SnnStudioPanel`.

The remote and the SCPN Studio host share `react` and `react-dom` as singleton
dependencies. The producer pins `19.3.1`; check the consuming host's declared
version when qualifying a deployment. Keep the object-form share declaration in
`vite.config.ts`; array shorthand permits an independent React fallback and can
produce invalid hook calls when the host renders the panel. The corresponding
schema-A `ui_module` contract is:

```json
{
  "remote_entry": "https://www.anulum.org/studios/sc-neurocore/remoteEntry.js",
  "exposes": ["./SnnStudioPanel"],
  "federation": "module-federation-2"
}
```

`npm run build` fails unless the emitted remote exports the `get`/`init`
container contract, retains the own identity and expose, contains no
`demo_studio` reference, and resolves its entry imports inside `dist/`.

Build a local pull-deploy candidate after building the frontend:

```bash
# Repository root, Python 3.14 with the federation extra and Node.js installed.
python -m tools.build_studio_remote --output-dir dist/studio-remote-candidate
```

For an operator-configured local host, select the producer's relative entry:

```bash
python -m tools.build_studio_remote --local-host --output-dir dist/studio-local-candidate
```

This mode emits `/studios/sc-neurocore/remoteEntry.js` and a
`remote_entry_digest` over the frozen entry bytes, together with the typed
`capabilities: ["federation:config", "custom:sc-neurocore:api"]` declaration used
by the hosted catalogue and optional local runtime connection. The selected descriptor
contributes to the declared capability digest and is serialised directly into
the archive; the host does not rewrite it. The default command retains the
published absolute URL and omits capabilities. A federation SDK without UI
entry-digest and bridge capability support is
refused with a fixed diagnostic. This flag does not grant era admission,
bridge services, backend access or host adoption.

The destination must be new. The command snapshots the frontend, runs the same
Node federation verifier on those bytes, and emits
`sc-neurocore-studio-remote.tar.gz` plus `studio-deploy.json`. The archive puts
`remoteEntry.js`, its assets and the producer's split-envelope `manifest.json`
at the root. Its descriptor pins the archive SHA-256, every member's digest
and size, and the declared backend version/era/SDK contract. Archive ordering,
permissions, ownership and timestamps are normalised; equal input bytes produce
equal output bytes. Links, special files, reserved filenames and builds larger
than 256 MiB are refused. Existing release directories are preserved.

This command performs no publication or deployment. A release operator may
later attach both files to an authorised `studio-remote-v<semver>` release.
A source-version match alone does not qualify the backend: retain exact
installed-wheel, frontend, compiler and host acceptance receipts for a release.
The v2 manifest requires explicit v2 host admission. SCPN Studio's opaque
sandbox exposes a closed local scientific bridge, with no general HTTP,
browser-storage or socket proxy. A bundle or local harness
render does not establish installed-backend host acceptance or rollback.

When `SnnStudioPanel` is mounted inside an iframe, it starts with the hosted
catalogue. It does not import the standalone workspace, Monaco editor or
application store. Its initial `federation:config` parent-window bridge
request and displays the Hub's declared SC-NeuroCore identity, version, era
and evidence types. Metadata is not a runtime or hardware qualification.
Only the immediate parent's answer with the matching request id is accepted;
refusal, malformed data, missing or duplicate studio identities, and a
five-second timeout produce an unavailable state with a retry. Unmount
cancels the request and removes its listeners and timer.

**Connect local runtime** checks the installed backend through the host's
`custom:sc-neurocore:api` service. The operator must serve its own
`/platform/local-neurocore-backend.json` with
`schema_version: "scpn.local-neurocore-backend.v1"` and a canonical loopback
`backend_origin`, for example `http://127.0.0.1:8001`. The Hub must also be on
loopback. Configure `SC_NEUROCORE_STUDIO_CORS_ORIGINS` on the backend with the
actual Hub origin; the opaque child's `Origin: null` remains refused. The
bridge carries no cookie, token or principal. Backend policy enforcement can
refuse it; connecting does not create an authenticated session. This adapter
is available only in the existing `development` deployment profile, not a
production-profile or public-host compute service.

The workspace presents the installed action list, a scientific request JSON
editor with editable examples, a real job receipt and explicit refresh/cancel
controls. Supported actions are simulation, firing-rate curves, numerical
extrema sweeps, response heatmaps, parameter sensitivity, native graph build,
structural verification, source replay and SystemVerilog emission. Native
actions are advertised only when the engine module imports successfully; that
is dependency availability, not acceptance of every model or hardware support.
The installed model catalogue and equation templates can also be inspected.
Source order, exact random keys and original numeric tokens are transported as
text rather than rewritten by JavaScript. No backend HTTP, WebSocket or
browser-storage call is made by the child.

`POST /api/studio/host-jobs` admits the closed operation/request envelope to
the normal asynchronous job service. Existing analysis and native compiler
workers run the actual calculation; the adapter seals `host/result.json` and,
for accepted native outputs, `host/graph.scir` and `host/output.sv`. Existing
compiler evidence remains attached. A completed job can contain a compiler
refusal: inspect the explicit outcome, structural verification and source
replay fields. The UI keeps these verdicts separate. Jobs can be cancelled
through `POST /api/studio/jobs/{job_id}/cancel`; administrator policy and
actor-owned laboratory custody are retained by both embedded and isolated
storage. Finishing a job before cancellation is an idempotent terminal result.

The host and client verify result/artefact sizes and SHA-256, with an 8 MiB
artefact ceiling. Downloads use the host's closed `download` action, selecting
only an admitted job and declared digest. The trusted parent chooses the
declared artefact's basename and dispatches the file; the child never supplies
a filename, path or file content to save. The sandbox remains `allow-scripts`.
Build an authored graph first, then use **Load example / last graph** for
verification, source replay or emission; each output belongs to its actual job.

Training, co-simulation, FPGA synthesis, projects, sessions, evidence bundles,
authentication and operator controls remain standalone workflows. A successful
metadata response alone enables none of the runtime actions. The top-level
standalone application continues to use its configured backend and editor.
Before removing a hosted bundle or reverting its installed backend, settle the
admitted jobs, retain the prior package and preserve projects, sessions,
configuration and job data. The host's unmount cancellation is best effort;
browser termination and lost receipts still rely on backend deadlines/recovery.
Actual SCPN Studio sandbox admission, the producer's declared bridge capability,
and host rollback require separate integration evidence. Neither a DOM test
nor a simple Module Federation harness establishes that acceptance.

Frontend contract tests:

```bash
cd studio/frontend
npm test -- src/capabilityShell.test.ts
npm run test:e2e:export
npm run test:federation
```

The frontend capability shell is fail-closed for registered panels. If the
backend capability registry omits a panel contract, that panel is disabled
instead of assuming the underlying API or external tool is available. Until the
registry has been read, every registered panel is closed and says that it has
not been read.

Every browser suite runs the workbench against a real service. The export suite
covers, among others, the administration view, evidence bundles and analysis
jobs. The federation suite builds the deployable output, serves the real
`remoteEntry.js`, and loads `./SnnStudioPanel` through a separate Module
Federation host with the production singleton-share contract. The service behind
the host starts late, so the panel first says that its libraries are missing and
then reads them. The test fails on missing chunks, incorrect public paths,
federation-name drift, expose drift, duplicate-React hook failures, or a panel
that cannot render through the host boundary.

The same federation suite also builds its transport fixture and loads the
production panel inside an `allow-scripts` iframe without `allow-same-origin`.
It checks the browser's opaque origin, metadata messages and refusal/retry,
explicitly unavailable workspace controls, no backend HTTP or WebSocket
requests, and no standalone/editor chunk loading. The fixture uses the
producer's generated manifest for metadata. These producer transport checks
remain separate from SCPN Studio host admission, capability declarations,
rollback and installed-backend acceptance.

The Admin panel loads path-free audit health at startup and can request the
admin-gated audit export endpoint. It asks for the newest 100 events and counts
those; when the log holds more, it says so beside the counts. Development-preview policy mode can still
use `X-Studio-Principal` plus the `studio.admin` role. A configured identity
store requires `SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES=true` and
`SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL=false`. Configure
`SC_NEUROCORE_STUDIO_IDENTITY_FILE` with
`sc-neurocore.studio.identity.v1` service accounts. Store only SHA-256 token
hashes in that file, authenticate API calls with `Authorization: Bearer
<token>`, and give admin export accounts the `studio.admin` role.
Persistent audit rows are written as canonical JSONL with `previous_event_hash`
and `event_hash` fields. The audit status and export endpoints verify the
retained hash chain and report `integrity_verified`, `integrity_error`, and the
latest retained event hash without exposing filesystem paths or secret material.
Requests that are answered at the same time are recorded one after another, so
each row names the row before it. Processes that share one log do the same
through a lock beside it, the folder `<log>.lock`. Studio must therefore be
allowed to write to the folder that holds the log; a writable log in a read-only
folder is refused. The folder of the lock is closed to other accounts, because
whoever can open the lock can stop every writer. Run such processes under one
account, let them name the log by the same path and not through a link, and keep
it on a file system whose locks work between processes. The storage service runs
under an account of its own and needs a log of its own. An event is refused, and
with it the request, when the last row of the log cannot be read, when others
hold the log for ten seconds, or when the lock cannot be written. The audit
status and the log of the server then name `AuditLastRowUnreadable`,
`AuditLogBusy` or `AuditLogLockUnavailable`. Requests that need no row, such as
the health check, are answered meanwhile.
To set a log aside that is damaged or that ends in a row that cannot be read,
stop Studio, move the log together with its rotated files (`<log>.1` and so on,
and `<log>.next` when a process ended while it began a new log) to another
folder, and start Studio again. It begins a new log with the first event; the
files that were moved stay as they are for the review.
Legacy or unverifiable retained rows are not silently trusted: status and export
payloads include `retained_event_count`, `quarantined_event_count`, and
`quarantine_reason` so operators can separate verified evidence from rows that
must be migrated, quarantined, or reviewed during incident reconstruction.
Administrators can export only the quarantined retained rows through
`GET /api/studio/audit/quarantine/export`; the payload is path-free, includes
per-row `quarantine_reason` values, and is intended for incident handoff or
offline archive migration.
Administrators can also persist that quarantine export as confined Studio job
artefacts through `POST /api/studio/audit/quarantine/archive`; the response
returns a path-free archive manifest, reason counts, job ID, and downloadable
artefact metadata under the existing `/api/studio/jobs/{job_id}/artifacts/...`
surface.
Before importing or restoring a saved archive, administrators can submit the
archive payload and optional companion manifest to
`POST /api/studio/audit/quarantine/archive/validate`; Studio recomputes the
reason counts and verifies the manifest linkage without reading arbitrary
server-side paths.
Administrators can review archive retention through
`GET /api/studio/audit/quarantine/archive/retention?retain_latest=10`; the
path-free response lists valid quarantine archive jobs newest first, marks the
newest archives as `retain`, and marks older archives as `prune_candidate`
without deleting job artefacts.
The Admin panel exposes the same archive lifecycle through the Audit archive
section: operators can create a quarantine archive, review the retention plan
with a bounded retain-latest value, paste path-free archive JSON plus an
optional companion manifest for validation, materialise a restore artefact job,
and execute the retention purge without copying host paths or raw audit files
into the browser. The purge names the archives that the reviewed plan showed as
`prune_candidate`, at most the thousand oldest of them, and removes no other
one, also when an archive was written after the review. The section then reads
the plan again and shows each named archive that was not purged, with the reason.
Administrators can materialise a validated quarantine archive into confined
restore artefacts through `POST /api/studio/audit/quarantine/archive/restore`.
The route validates the archive and optional manifest, then writes
`evidence/audit-quarantine/restore.jsonl` and
`evidence/audit-quarantine/restore-manifest.json` as Studio job artefacts. It
does not append restored rows to the active audit chain; operators can inspect,
download, and hand off the restore artefact before any destructive or
chain-mutating action.
After reviewing retention state, administrators can execute the retention purge
through `POST /api/studio/audit/quarantine/archive/purge` with
`{"retain_latest": 10, "reviewed_job_ids": ["sj_..."]}`. The route recomputes
the retention plan and removes only archive jobs marked as `prune_candidate`;
retained archives and non-archive jobs are left untouched. `reviewed_job_ids`
holds the job ids of the prune candidates that were reviewed, 1 to 1000 of them.
It is required: a removed archive cannot be brought back, so a request that does
not say what was reviewed is refused with HTTP 422 and removes nothing. An
archive that became a candidate since the review stays, listed in
`retained_entries` with its disposition `prune_candidate`. A script that keeps
the newest archives reads the plan from
`GET /api/studio/audit/quarantine/archive/retention` first and sends the ids of
its candidates.
`not_purged` names each archive that should have gone and did not, with a
`message` and a `reason`: `retained` if it is among the newest now, `missing` if
there is no such archive, `refused` if the job service would not remove it. One
such archive does not end the purge. Any other error, such as a disk that refuses
or a storage service that does not answer, stops it. `failed` names the archive
with the error, which can be gone in whole or in part and is listed neither as
purged nor as retained, and `not_tried` each reviewed archive that the purge did
not come to. The log has the error itself. What such an archive left on the disk
goes when the service starts again; while the cause remains, that start fails
with the same error. If something else exchanged the folder of the archive during
its removal, the record is gone, but no start removes the rest, because Studio
cannot tell whose files they are. `GET /api/studio/jobs/purges` lists such an
archive with the phase `ambiguous`.
When `SC_NEUROCORE_STUDIO_AUDIT_ROTATION_BYTES` is set, the retained-file count
must be a positive integer so rotation always keeps at least one archived JSONL
segment for incident review and retained-chain verification.

Create the first local service account before enabling the production profile:

```bash
sc-neurocore studio-bootstrap-admin \
  --identity-file /etc/sc-neurocore/studio-identities.json \
  --principal-id svc-studio-admin
```

The bootstrap command prints the bearer token once and stores only its
SHA-256 digest in the identity file. Capture that token in the deployment
secret manager, set `SC_NEUROCORE_STUDIO_IDENTITY_FILE` to the written path,
and do not copy the token into repository files or shell history.

Administrators can inspect and update persistent service-account metadata from
the Admin panel Identity section or through
`/api/studio/identity/service-accounts`. The list and detail endpoints return
principal IDs, role lists, active state, and optional UTC expiry only; they do
not expose bearer-token hashes or filesystem paths. The PATCH endpoint updates
roles, active state, and expiry atomically, preserves the stored token hash,
reloads the backend authenticator after success, and records a dedicated
`studio.identity.service_account.update` audit event in addition to the normal
route-policy audit decision. Lifecycle updates fail with `409` if the change
would leave the identity file without any active unexpired `studio.admin`
principal.

Interactive operators can use persistent browser users from the same identity
file. Add them offline through the maintained provisioning command:

```bash
printf '%s\n' "$STUDIO_OPERATOR_PASSWORD" | sc-neurocore studio-add-browser-user \
  --identity-file /etc/sc-neurocore/studio-identities.json \
  --username operator \
  --principal-id human-operator \
  --role studio.viewer \
  --password-stdin
```

The command writes username, principal ID, roles, active state, optional UTC
expiry, and a PBKDF2-HMAC-SHA256 password verifier while preserving existing
service accounts. The browser login form calls `POST /api/studio/auth/login`;
a successful login stores the returned bearer token in `sessionStorage`, sends
it as an `Authorization` header for subsequent API calls, and can revoke it
with `POST /api/studio/auth/logout`. Every mutating request requires an allowed
Origin, or no Origin and `Sec-Fetch-Site: same-origin` or `none`; JSON routes
require `Content-Type: application/json`. These checks also apply to development.
Native HTTP clients must send those caller headers explicitly. Studio does not
use auth cookies for this session mode. Set `SC_NEUROCORE_STUDIO_BROWSER_SESSION_TTL_SECONDS` to tune the
server-side session expiry. The default is 12 hours.

Each Studio process keeps at most 1,024 live browser sessions, with at most 16
for one principal. For example, to allow 200 sessions in a process and four
per account, set both variables before starting Studio.

```sh
export SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS=200
export SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL=4
```

Use positive integers. The per-account limit cannot exceed the process limit.
In this example the fifth sign-in ends the oldest of that account's four
sessions, even when the process is full. The other three stay signed in.
If no place is free and the account has fewer than four sessions, Studio
returns `503 browser_session_capacity` and records the refusal in the audit
log. Sign out on a device you no longer use, or wait the number of seconds
in `Retry-After` before trying again. That interval runs to the next expected
expiry. A place can become available sooner when someone signs out.

If Studio cannot record the sign-in, it withdraws the new session. At the
per-account limit the oldest session has already ended. Sign in again after
the audit log is writable.

Studio checks the requested host before processing a browser request.
Pages on configured origins can read the retry delay and the request
identifier on Studio's replies, including refusals.

Repeated invalid browser-login attempts are throttled before another password
check is performed. The default policy permits five invalid attempts within
five minutes and then returns `429 browser_login_throttled` with `Retry-After`
for a 15-minute cooldown. Tune this deployment policy with
`SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_FAILURES`,
`SC_NEUROCORE_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS`, and
`SC_NEUROCORE_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS`. A successful login clears
prior invalid-attempt state for that username and direct client. Unknown,
disabled, expired and wrong-password logins share `401 invalid_browser_login`
and the same throttle policy. The page says that the name or the password is
wrong or the account is not active, which tells nobody the names that have an
account, and after a lockout when to try again. Reservations bound concurrent
verification;
the registry has a default cap of 1024 username/client keys, with each
direct client address bounded to 64 live buckets by default
(`min(max_buckets, 64)`) so one flooding client cannot exhaust the global
table for other clients. Because proxy headers do not define client
identity, deployments behind a shared reverse proxy or NAT should raise
`SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS_PER_CLIENT` (up to
`SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS`) or enforce per-client
rate limiting at the reverse proxy. Live failures,
lockouts and in-flight attempts cannot be evicted by new keys. If every slot
holds protected state, new keys receive `429` until a slot expires or its
failure state is cleared; existing keys keep their failure and cooldown budgets. The
Admin panel Operator section reports the active lockout threshold, failure
window, and cooldown without exposing identity-file paths or secret material.

Administrators can inspect and update browser-user lifecycle metadata from the
Admin panel Identity section or through `/api/studio/identity/browser-users`.
The Admin panel also creates browser users through the same route. Create,
detail, and PATCH responses return only username, principal ID, roles, active
state, and optional UTC expiry. Creation stores only a PBKDF2-HMAC-SHA256
verifier for the submitted password, reloads backend authentication
immediately, rejects duplicate usernames with `409`, and records
`studio.identity.browser_user.create` without password material. Role,
active-state, and expiry updates preserve the stored password verifier, reload
backend authentication immediately, revoke existing sessions for that principal,
and record both the route-policy audit
decision and a dedicated `studio.identity.browser_user.update` audit event.
Browser-user lifecycle updates use the same last-admin guard as
service-account updates.

The Admin panel Audit section derives an identity-lifecycle count and latest
identity-lifecycle action from exported audit rows whose action starts with
`studio.identity.`. This gives operators a compact confirmation that account
creation, role changes, active-state changes, expiry changes, and password
rotation are present in the audit trail without exposing token hashes,
password verifiers, or local identity-file paths.

Use `POST /api/studio/identity/browser-users/{username}/password` or the Admin
panel per-user secret field to rotate a browser user's password verifier. The
route preserves public metadata, writes a fresh PBKDF2-HMAC-SHA256 verifier,
reloads backend authentication, clears the login throttle bucket for that
username, revokes active browser sessions for the user's principal, and records
`studio.identity.browser_user.password.rotate` without password material.

The same Admin surface displays local worker health from
`/api/studio/jobs/status`. Configure `SC_NEUROCORE_STUDIO_JOB_ROOT` to keep
per-job working directories on an operator-selected disk, and tune
`SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS` for cooperative worker timeouts. A
request that waits for a job goes on waiting for
`SC_NEUROCORE_STUDIO_JOB_END_SECONDS` beyond that limit, 27 seconds by default,
because the worker still has to be stopped and its end recorded; after that it
answers `503 studio_job_wait_exceeded` and the job goes on. Use
`SC_NEUROCORE_STUDIO_JOB_MAX_ARTIFACT_BYTES` to cap each declared artefact
written by a worker. Use `SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS` and
`SC_NEUROCORE_STUDIO_EDA_PROCESS_MEMORY_BYTES` to apply host-supported CPU and
memory ceilings to Yosys and nextpnr child processes. The tools of one job share
nine tenths of its timeout, so a design that needs longer calls for a larger
`SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS`. Studio refuses to start,
and `studio-preflight` fails, when a timeout, CPU limit, session lifetime, login
window or login cooldown is not a positive number of seconds of at most 100
years, or when the memory ceiling is not between 1 and 2^63 - 1 bytes. The
refusal names the setting. The status payload is
path-free and reports allowed job kinds plus active/completed/failed/timed-out
counts. It also includes one `resource_profiles` entry per allowed job kind,
recording the default timeout, per-artefact size ceiling, and supported
execution models (`thread` and `process`) without exposing the job-root path.

Synchronous analysis routes (`/api/simulate`, `/api/fi-curve`,
`/api/bifurcation`, `/api/sensitivity`, `/api/freq-response`, `/api/heatmap`,
`/api/nullclines`, `/api/precision`, `/api/characterize`, `/api/multi-simulate`,
`/api/compare`)
execute in the request worker, so a fail-closed synchronous analysis budget
bounds their cost. The budget projects each request's integration steps
(`simulation_count * ceil(duration / dt)`) or nullcline grid points and returns HTTP 422 before running
when the request exceeds `SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION`,
`SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS`, or
`SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS`. The 422 detail names the
violated `limit`, the `projected` cost, and the `allowed` ceiling without local
paths; a non-positive timestep is rejected the same way. Operator status echoes
the three ceilings in `resource_limits`.

Studio starts a local worker process for a training run. The parent process
handles stop requests, status checks and the live SSE stream. The Training
Monitor shows the latest epoch, configuration, job ID, status, action kind,
evidence classification and replay route. On reopening a failed run, the
monitor shows the reason the service recorded for that run.

**Registered files** lists the files the service can provide for the
selected run. For retained runs, `/api/training/jobs` and the status route
report these in `artifacts`. A stop request can leave that field `null`
until the run ends. An empty list means the service registered no files.
The monitor shows **unavailable** if it cannot read the list. The Admin
queue also shows the job and its manifest.

When the worker records the outcome, it writes `training/status.json` and
`training/evidence.json`. If the worker fails, the files can stay in its
working directory without becoming available for download. The evidence
file uses `studio.action-evidence.v1` to record the action kind, replay
route, job ID, terminal status, evidence classification, SHA-256 of the
status payload and status file metadata. It omits local paths and secrets.
When the service has the evidence file, `/api/training/status/{job_id}`
returns a `studio.training.evidence-summary.v1` summary with the verified
action kind, evidence classification, replay route, evidence file digest
and result file metadata.

Training checkpoint controls export `studio.training.checkpoint.v1` JSON from
`/api/training/checkpoint/{job_id}` and import it through
`/api/training/checkpoint/import`, validating both the config digest and the
full checkpoint digest before restoring the training configuration.

Compile, synthesis, PnR, and full-pipeline routes also submit through the
bounded worker manager. Their HTTP responses remain synchronous for existing UI
flows, and the Admin queue records path-free artefacts at
`compiler/result.json`, `cosim/report.json`, `cosim/traces.json`,
`synthesis/result.json`,
`synthesis/multi-target-result.json`, `synthesis/pnr-result.json`, and
`pipeline/result.json`. The Network Canvas also surfaces the pipeline
action-evidence contract beside the terminal result, including evidence
classification, action kind, status, target, step, replay route, and the
`pipeline/result.json` plus `pipeline/evidence.json` artefact names.

Compile responses include path-free `studio.compile-traceability.v1` metadata.
Both `/api/compile` and `/api/ir/emit-sv-direct` compile every supplied equation
and preserve `init` and `module_name`. The direct route defaults to
`sc_ode_neuron`; the worker route defaults to `sc_neuron`. These ODE export
routes use the equation compiler's fixed default timestep of 0.1. They reject
simulation-only fields such as `dt`, `duration`, and `current` with HTTP 422;
they do not silently apply a different simulation configuration. Both answer
HTTP 422 with the reason for an equation, name or threshold that the compiler
refuses, and the worker route admits no job for it. Selected-model
compilation has its own explicit timestep contract.

The native equation workflow has its own versioned
`studio.equation-ir-request.v1` model/profile contract, including timestep,
ordered declarations, units, exact random key and arithmetic options. It runs
Build, Verify, Replay and Emit in bounded workers and retains
`equation-ir/result.json` and `equation-ir/evidence.json`. **Equation compiler
settings** persist in projects and local sessions. The Inspector distinguishes
graph structure from source replay, reports actual port widths and cadence,
and exports its compiler request and job evidence. See
[Compiler Inspector](../studio/compiler-inspector.md) for the complete workflow.

The manifest records the source equation payload, emitted RTL module metadata,
source and RTL SHA-256 digests, and `evidence_classification: "compile"`
without exposing host-local paths. The Compiler Inspector displays shortened
source, RTL, and manifest digests beside direct equation-to-Verilog output.
The workbench, Compiler Inspector and RTL panel use the same compile evidence
export. Its command file records the request body, compiler route and expected
RTL or native graph digest. For a source-bound native graph, the bundle also
retains the originating job. **Open compile bundle** brings up the evidence
controls for the current source. Downloads show the file size and SHA-256
digest and use the authenticated job-artefact route.

Synthesis results include path-free `studio.synthesis-target-provenance.v1`
metadata for the selected target. Multi-target runs include the
`studio.synthesis-target-provenance-matrix.v1` matrix with a stable SHA-256
digest across every supported target. These records capture target capacity,
Yosys command, optional nextpnr command/device, tool availability, and tool
version strings when available. The frontend renders the all-target matrix as
device, synthesis-readiness, PnR-readiness, tool, evidence-class, and digest
rows so operators can inspect target support without opening raw JSON.
After a single-target or all-target synthesis run, the FPGA panel can export a
synthesis-scoped evidence bundle anchored on the captured worker job ID. The
bundle includes the worker record plus the validated `synthesis/evidence.json`
or `synthesis/multi-target-evidence.json` artefact, and the panel downloads
bundle artefacts through the authenticated job-artefact route.

Each worker-backed compile, model co-simulation, synthesis, PnR, and pipeline
action also writes a
normalised `studio.action-evidence.v1` manifest next to the result artefact:
`compiler/evidence.json`, `cosim/evidence.json`, `synthesis/evidence.json`,
`synthesis/multi-target-evidence.json`, `synthesis/pnr-evidence.json`, or
`pipeline/evidence.json`. The manifest records the action kind, replay route,
job ID, evidence classification, result payload SHA-256, and result artefact
metadata without exposing host-local paths or secrets. Evidence bundle export
validates selected job evidence artefacts (`evidence.json` and
`*-evidence.json`) against this contract and classifies them as
`action_evidence` entries in the bundle manifest.

Job artefacts are served through the admin-gated
`/api/studio/jobs/{job_id}/artifacts/{artifact_path}` endpoint. The endpoint
only serves manifest-declared artefacts, revalidates the recorded size and
SHA-256 digest before returning bytes, and uses generic error details when an
artefact is missing or fails integrity checks.

The Admin panel queue uses `/api/studio/jobs` and `/api/studio/jobs/{job_id}`
for path-free job records. Those endpoints are admin-gated and expose status,
owner, request ID, timestamps, result metadata, and artefact manifests without
revealing the configured job-root path.
The Admin Jobs section also displays the resource profiles published by
`/api/studio/jobs/status`, so operators can see per-kind timeout, artefact, and
execution-model limits before launching long-running work.

Administrators can create reproducible handoff bundles with
`POST /api/studio/evidence/bundle`. The route runs as a bounded
`studio-evidence` worker job and can include one saved project payload,
selected simulation responses carrying `studio.simulation-run.v1` or `.v2` run
metadata,
selected analysis responses carrying `studio.analysis-result.v1` analysis
metadata, selected default-flow run and attestation responses, selected job
records, verified copies of selected job artefacts, a bounded audit export,
and command replay metadata such as method, route, and request body digest.
A record that lacks its metadata, or that contradicts another record, is refused
with HTTP 422 and the reason before the job starts.
Bundle files are declared job artefacts under `evidence/`, with simulation
payloads stored under `evidence/simulations/`, analysis payloads stored under
`evidence/analyses/`, selected `studio.model-scan.v1` model-scan payloads
(classified as analysis evidence) stored under `evidence/model-scans/`,
selected `studio.training.weight-restore.v1` weight-restore payloads (classified
as training evidence) stored under `evidence/training-weight-restores/`,
selected `studio.training.weight-restore-attach.v1` weight-restore attach
payloads (classified as training evidence) stored under
`evidence/training-weight-restore-attaches/`,
default-flow payloads stored under
`evidence/default-flows/`, and a `studio.evidence-bundle.v1` manifest at
`evidence/manifest.json`. The Admin evidence form exposes Model Scan JSON,
Weight Restore JSON, and Weight Restore Attach JSON fields alongside the
simulation and analysis inputs. Selected job action-evidence artefacts are copied
under `evidence/jobs/{job_id}/artifacts/` and classified as `action_evidence`
only after `studio.action-evidence.v1` validation. The bundle manifest is
path-free and omits bearer tokens, token hashes, password material, and
host-local filesystem paths. The response and manifest also include a
path-free summary with artefact-path count, manifest-entry count, entry-type
counts, action-evidence classification counts, and selected source-job counts
by kind and owner.

The Admin panel exposes the same evidence-bundle workflow. Operators can enter
an optional saved project name, simulation-result JSON, analysis-result JSON,
default-flow run JSON, default-flow attestation JSON, comma-separated job IDs,
audit export settings, and replay metadata. Recent job rows display declared
artefact paths plus evidence-manifest counts and can seed the job ID field for
bundle export. After export, the panel refreshes the worker queue and shows the
bundle ID, evidence job ID, artefact count, and manifest entry count. The panel
also surfaces entry-type, evidence-class, and source-job summaries so operators
can verify bundle content without opening the raw manifest JSON. It also lists
manifest entries with entry type, evidence classification, source, and artefact
or replay detail before the downloadable file rows. Bundle artefact rows expose
path, size, and SHA-256 labels and download through the authenticated job
artefact route, preserving bearer-session access control for browser users.

Studio also exposes a process-backed job-manager path for new backend work
that can be expressed as an importable `module:function` task with a
JSON-serialisable payload and result. Process jobs use the same path-confined
artefact context and public manifest shape as thread-backed jobs, but they run
in a separate Python process so timeout or cancellation can terminate the
worker instead of leaving a long-running Python callable alive in the backend
process. `/api/training/start`, `/api/compile`, `/api/models/compile`,
`/api/models/cosim`, `/api/synth/run`,
`/api/synth/multi-target`, `/api/synth/pnr`, and `/api/pipeline/run` use this
process-backed path for training, ODE/model-to-RTL compilation, selected-model
real RTL parity, synthesis, PnR, target comparison, and graph-to-synthesis
execution while preserving their response contracts and evidence artefacts.
Remaining route closures stay on
the thread-backed path until each workflow is migrated to importable process
tasks with explicit payload contracts.

The Admin panel also uses the admin-gated `/api/studio/operator/status`
aggregate when available. That endpoint reports deployment profile,
route-policy enforcement, route inventory counts, protected-route audit
coverage, identity mode, audit health plus retained-chain integrity, worker
health, resource-limit posture, browser-login lockout limits, and capability
counts without exposing local paths or token material.

The first-screen readiness panel and the Admin Operator section render the same
operator-status posture. Browser readiness is an operator activation aid: it
shows disabled route-policy enforcement, header-principal fallback, memory-only
audit sinks, missing job roots, incomplete runtime ceilings, unhealthy jobs, and
unavailable capabilities early, while `sc-neurocore studio-preflight` remains
the release promotion gate.

For production deployments, set
`SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE=production`. That profile fails closed
unless route policies are enforced, header principals are disabled, and the
identity file, audit log, and job root are all configured.

Studio emits three deployment configuration templates:

```bash
sc-neurocore studio-deployment-profile --studio-profile local
sc-neurocore studio-deployment-profile --studio-profile lab --output studio-lab-profile.json
sc-neurocore studio-deployment-profile --studio-profile server --format env --output studio-server.env
```

The package schema is `studio.deployment-profile.v1`. The `local` package is
unprotected development on a single workstation. The supported `lab` operating
profile serves one operator on loopback through one API process, with an
identity store, enforced route policies, header principals disabled and a
rotating audit log. Its runtime setting is `production`, with explicit
loopback hosts and origins, 100 MiB audit segments and 14 retained segments.
Follow the [lab setup](../studio/admin-identity.md) before launching it.

Shared multi-process sessions, per-workspace multi-user job access, OIDC, and
LAN or VPN exposure with TLS termination are outside that lab profile. The
`server` template requires its own reviewed network operating contract.
Templates provide local-state placeholders and configuration defaults; supply
identity files and credentials outside the repository.

Generate the durable-state backup and restore plan from the same runtime
environment:

```bash
sc-neurocore studio-backup-plan --output studio-backup-plan.json
```

The plan schema is `studio.backup-plan.v1`. By default it is safe for deployment
logs: it lists the identity file, audit log, job root, and saved project
workspace by stable item IDs and source labels without resolved local paths or
secret material. Use `--include-local-paths` only for an internal host-local
handoff that must name the exact paths to capture and restore.

Saved project writes use the `studio.project-save.v1` response schema. The
backend persists the full project JSON for later restore, while the API returns
only the project name, saved timestamp, Studio payload version, project-state
SHA-256, full-project SHA-256, and `project_workspace` evidence classification.
The response is path-free so deployment logs and UI state do not expose
operator-local workspace roots.

The Projects panel keeps the latest save response in UI state and renders the
classification, project name, state digest, project digest, and schema version
as the operator-visible confirmation for the persisted workspace. The same
strip can export a project evidence bundle through the bounded evidence worker,
using the saved project name and project SHA-256 as replay metadata while
refreshing the worker queue after export. Project bundles capture the saved
workspace. A background simulation can finish during export while the bundle
remains current for that revision. When the bundle is available, the
Projects strip lists the path-confined artefacts with size and SHA-256 labels
and downloads each file through the authenticated Studio job-artefact endpoint.
The frontend keeps Admin, Projects, Compiler, and Synthesis evidence-bundle
state in separate slots so one workflow cannot display or download another
workflow's last exported bundle by accident.
The operator workbench uses those same scoped slots for its first-screen export
action: it routes to synthesis evidence after a synthesis job, compile evidence
after compile traceability, and project evidence after a saved project.

Before promoting a Studio deployment, run the release preflight from the same
environment that will launch the backend:

```bash
sc-neurocore studio-preflight --output studio-preflight.json
```

The command exits with status `0` when no check fails; non-blocking warnings do
not change the exit status. It checks runtime settings, route-policy
enforcement, disabled development header principals, required admin route
policies, a valid identity store with at least one active unexpired
`studio.admin` principal, browser-login lockout settings, audit-log readiness,
job-root readiness, and bounded EDA process and job-artefact resource limits.
The required route-policy inventory includes service
account list/detail/update routes and browser-user list/detail/create/update
and password-rotation routes, job list/detail/artefact routes, and the
evidence bundle export route. The `resource_limits` check reports the configured
EDA CPU and memory ceilings and the per-job artefact byte limit; it returns a
`warn` status, rather than failing, when the host cannot enforce the ceilings
(non-POSIX) or when they are left unbounded, so operators can still see the gap
in deployment logs. The JSON report uses schema
`studio.preflight.v1` and is safe for deployment logs: it reports booleans,
counts, stable check IDs, a top-level `warned` flag, and path-free remediation
steps without local filesystem paths, bearer tokens, token hashes, passwords, or
password verifiers.

## Additional Panels (Blocks 2–6)

The Studio includes five additional panels beyond the core research workbench:

- **Compiler Inspector** — build SC IR, verify, emit SystemVerilog. [Details](../studio/compiler-inspector.md)
- **Synthesis Dashboard** — worker-backed Yosys synthesis for 4 FPGA targets, multi-target comparison, target provenance, resource estimation. [Details](../studio/synthesis-dashboard.md)
- **Training Monitor** — live SNN training with 6 surrogate gradients, SSE metric streaming. [Details](../studio/training-monitor.md)
- **Network Canvas** — drag-and-drop populations and projections with React Flow, quick simulation, recoverable background graph jobs, and NIR export/import. [Details](../studio/network-canvas.md)
- **Integration** — worker-backed full pipeline (graph → compile → synthesise), project save/load. [Details](../studio/integration.md)

Full documentation: [Studio Hub](../studio/index.md)

### Constructor inputs and observed state

The model detail endpoint supplies `parameter_kinds`, a map of numeric
constructor inputs to `float` or `int`. Studio uses this contract for parameter
and writable initial-state controls; integer fields advance in whole steps.
Observed fields such as Poisson's `rng_state` remain visible as read-only state
and in simulation results. They are never added to constructor overrides.
If constructor metadata is unavailable, model fields stay read-only.

The `range` of a parameter bounds it alone. `refused_range_ends` names, for
every parameter with a range, the ends that the model itself refuses while all
other parameters keep their defaults: `"k": ["max"]` for `AiharaMapNeuron`,
whose decay must stay below its declared 1, or `"v_reset": ["max"]` for a model
whose reset must stay below the threshold. A sweep over the whole range has to
leave such an end out. The field is `null` for a model that does not run in the
Studio.

Opening a saved model project or local session reloads its catalogue detail
without replacing saved parameters, timestep or seed with defaults. Export
waits for that detail. A reply from an earlier restored model cannot replace
a later selection; a failed current read is reported before the model runs.

The timestep uses the run's `dt` field. Model detail identifies its bound
constructor field as `timestep_parameter`, including profile-declared aliases
such as Poisson's `dt_ms`. Conflicting alias and run timesteps are refused.
The Randomness seed control supplies the explicit seed; it does not also add a `params.seed` override. Selecting a
model or resetting its defaults clears the explicit seed; in replay mode
this uses the model's default. For older saved projects with a parameter seed,
the control shows the saved value; editing or clearing it removes the legacy parameter
binding. Simulation requests pass invalid seed values to the server for
refusal without rounding or clamping. Model-specific seed domains still apply.
When saving a project or a browser session, the editor asks you to correct an
invalid seed before it writes the work. Clearing the field uses the default.

Seeds are edited as decimal text so large integers are never rounded by a
numeric input. Simulation seeds span 0 through 9223372036854775807; workspace,
local-session and evidence JSON retain their original integer digits. See
[workspace simulation settings](../studio/workspaces.md#simulation-settings-in-a-revision)
for replay and browser compatibility details.
