<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — SNN Studio user manual -->

# Projects, recovery and evidence

## Choose what to save

| Item | Where it belongs | What it preserves | What you still need |
|---|---|---|---|
| **Project** | Studio server's configured project directory | Workspace settings and revision history | Raw run/evidence exports, dataset and job custody as needed |
| **Session** | This browser profile and origin | Named experiment snapshot | A server copy or export for independent backup |
| **Share link** | URL you copy | The subset of settings encoded by that link | Project/replay pack for a complete handoff |
| Model **Copy link** | URL you copy | Model identity only | All run settings and result |
| JSON / CSV | Your download destination | Returned result / raw trace samples when available | Model, environment and reproducibility contract |
| Replay pack | Your download destination | Sealed request, identity and expected run outcome | A compatible installed runtime to replay it |
| Evidence bundle | Your download destination and/or retained job artefacts | Declared artefacts, receipts and dependency information | Independent scientific and physical qualification for claims beyond its scope |

A project save is not a full backup of datasets, training tensors and every
historical job artefact. A browser session is not a server project.

## Save and reopen a workspace

1. In **Projects**, choose **Save**, enter a new name and wait for acknowledgement.
2. **Refresh** the list and open the saved project.
3. Check its source, parameters, initial state, numerical inputs and graph.
4. Run the restored experiment if you need a fresh result.
5. Save again to append a revision rather than rewriting the previous one.

A save is based on the revision you opened. If another editor saved first,
Studio refuses the stale save with a conflict instead of overwriting that
work. Choose **Keep refused edit** to save the submission that was refused.
To save the current contents of the editor instead, choose **Save project**, enter an
unused **Project name** and choose **Save**. Wait for confirmation before
opening either project to compare the changes. See the
[workspace recovery procedure](../workspaces.md#keeping-the-edit-that-was-refused).

Settings saved with a fresh trial still request a new random draw when run.
Preserve the original JSON and explicitly pin its effective seed with replay
before exporting a pack for that draw. Older workspace
schemas can lack fields that their version never saved; inspect restored
defaults rather than assuming the current editor's values were retained.

## Restore the compiler settings

Server projects and browser sessions save the catalogue integrator,
Q-format and **Functions** choice alongside the model inputs. Studio
restores the settings before RTL generation. For older work, it shows
which defaults filled in the missing settings.

If the project predates the function choice, Studio selects `v2` and tells
you. To reproduce a circuit built with tables, select `lut-v1` before
generating RTL. Compare the source digest with your original record.

A workspace saved in **ODE** keeps the settings of the model behind it.
Choose **Models** after opening it to see and run that model as saved.
An unavailable saved setting stays visible in **RTL Configuration**. Choose
a supported value before generating new RTL.

## Delete and restore

Deleting a project moves it and its revisions into recoverable trash.
Open **Deleted (restorable)** in the project panel and restore the desired
entry. A live project with the original name prevents restoration onto it;
choose a deliberate resolution that preserves both copies.

Trash is not independent backup. Operator purging removes the retained data.

Browser **Sessions** have a different delete path and do not gain workspace
trash or revision history.

## Browser storage failures

Wait for the status beside **Sessions** after a save or delete. If local storage
is unavailable or full, a new session stays on the page and is marked
**this page only**. You can open it, but reloading the page loses it. Studio
tries to store it again at the next change to the sessions, so deleting one you no
longer need can make the room. An older session of the same name stays stored
until the new one is. Save a server project and export important results before
reloading. Do not clear all browser storage as the first recovery step.

If a stored session cannot be read, Studio says so below the list and leaves its
text in the browser. **Download the text** saves it as a file.
**Remove from this browser** deletes it.

Sessions of version 4.3.0 and earlier move to the present form when you open
Studio. They have no time of saving. An earlier version does not show sessions
in the present form. After an update, load every Studio page again that was
open before it: a page of the earlier version still writes the former list.

An origin includes scheme, host and port. `localhost`, `127.0.0.1`, another
port, another browser profile and the native desktop profile can have different
session lists. Confirm the origin and configured project root first.

A browser computes checksums only for a page that came over HTTPS or from the
same computer. On a page that came over plain HTTP from another computer, jobs
of a network, imports of recordings, checked downloads and the evidence cart
end with a sentence that says so. The service takes work only from the pages
whose addresses its operator lists in `SC_NEUROCORE_STUDIO_CORS_ORIGINS`, so
the address of such a page has to be there too.

## Choose an export

| Export | Use it for | Interpretation |
|---|---|---|
| **JSON** | Archiving the returned simulation | Includes metadata, snapshots, raw-data availability and display projection |
| **CSV** | Numeric work in Python/R/MATLAB | Full-resolution trace samples where raw export is admitted; inspect clock and units |
| **SVG** | A figure or presentation | Visual representation, potentially reduced; keep numeric data separately |
| **Generate code** / **Python code** tab | Running the resolved experiment in Python | The script checks its digest before execution. Regenerate it after changing inputs |
| **Notebook** | Interactive replay or exploration in Jupyter | Open the downloaded notebook and run its recorded request and comparison cells |
| **Replay pack** | Verifying a particular run in another runtime | Compares the recorded expectation under explicit replay rules |
| Scoped project/compile/synthesis bundle | Reviewing the artefacts for that operation | Keep manifest, artefacts and receipts together |
| Evidence cart export | Collecting selected simulation and analysis outcomes | Only queued items and their retained payloads are included |

To collect a trace and a firing-rate curve together, start with a selected
model and no trace. Choose **Run simulation** on the Simulation card.
When the cart shows one simulation, use **Inspect trace** to review it,
then choose **Run f-I analysis** in the guided controls. Wait for the cart
to show one analysis as well, then export it. Check that the downloaded
JSON contains both entries and that its bundle digest starts with the
prefix shown in the cart.

A guided run goes into the cart whether or not its result was on the page
before. When the cart holds the same run already, it says so and keeps one copy.

Open the saved file to check it exists and is readable. A queued item or a
browser download acknowledgement does not independently prove disk persistence.
If a bundle artefact download fails its declared size/SHA-256 check, no verified
file is offered; keep the error and retry the same export context.
When several files of a bundle share a name, such as the records of its jobs,
each is saved under a name that begins with its job.

Changing an experiment withdraws dependent completion. Historical downloads
remain historical; downloading an older synthesis artefact does not qualify the
current design. Admin exports do not complete an experiment's evidence step.

## Compare a CSV trace

A Studio CSV contains the post-step time in milliseconds, the available scalar
states in their simulation units, and the injected current in the model's
units. State units and the sampling convention also appear in the corresponding
JSON result. Numeric fields round-trip as binary64 values through readers
configured for that precision. A state named `time` or `current` has a
`state:` prefix in the header to distinguish it from the clock or drive.

Read the note beside **JSON** and **CSV** before using a simulation trace.
For example, a run of `AstrocyteNeuron` can give a CSV with just `time` and
`current`. Neither column measures voltage. A run of `SRM0Neuron` can include
voltage even when its state record is incomplete. Check
`state_layout.incomplete_reasons` in JSON before relying on that state.

CSV has no vector columns. For a neural field, use `raw.vector_states` in
JSON to read the samples at each site. A long run can retain the current at
every step while recording a field only at the start and end. Look up each
name from `raw.vector_snapshots_only` in `initial_state` and `final_state`.
Try a shorter run to record the full series.

If the service also omits full-resolution scalar samples, choosing **CSV**
shows the reason without saving a file. JSON preserves it in `raw.reason`.
On **A/B compare**, **CSV** and **JSON** still save the run on the **Trace**
tab. The frequency response view offers its own data files.

Use **Import trace** to paste a voltage recording. Studio refuses a table
headed `time,current` because it contains no voltage. The original run stays
available to download. A named table must have one voltage column such as
`v`, `vm`, `voltage`, or `voltage_mv`. Use
`time_ms` or `time` for explicit timestamps, which must be strictly
increasing. The original timestamps are used even when their spacing is
irregular. A headerless two-column trace is interpreted as time in milliseconds
followed by voltage. A single voltage column, or a table with a sample index
in place of a clock, starts at zero and takes the time that one sample of the
open experiment lasts.

The overlay uses samples inside the visible time window. Its voltage axis
includes both the simulated and imported values. Zoom out to see more of the
comparison. Importing leaves the simulation and its CSV export unchanged.
When imports overlap, only the latest submission can update the plot or
report an error. A rejected file leaves the last successful overlay intact.

The importer refuses ambiguous voltage columns, invalid samples and repeated
or decreasing timestamps. Older Studio CSVs can be imported when their
timestamps are strictly increasing. If rounding collapsed times or values in
an older file, use the original JSON or re-export the original experiment to
recover the full precision.

## Replay a run

**Replay pack** submits the current controls to the backend and executes the
export experiment. It does not simply wrap the last displayed response. For
stochastic runs, preserve the original JSON; copy its effective seed into the
controls and select **replay** before exporting. If **fresh** remains selected,
the export can be a different draw. Check the pack's request and expectation
against the result you intend to hand over. Code/notebook generation also uses
the current export request rather than an arbitrary historical plot.

Use the activated environment and the actual downloaded filename:

```bash
python -m sc_neurocore.studio.replay_pack pack.json --json
```

| Exit | Meaning | Next action |
|---|---|---|
| `0` | Match, or match within the explicitly selected tolerance | Keep the report and its stated scope |
| `1` | Execution completed but the expected result differed | Compare the listed differences and environment |
| `2` | Refused before execution | Resolve the reported identity, runtime or input issue |

Exact comparison is the default. `--tolerance` and `--allow-runtime-drift` change
the admission/comparison contract; do not use them merely to turn a refusal
into success. Historical packs without state samples have narrower comparison
support. [Replay and export](../replay-and-export.md) defines compatibility.
A digest match does not fill missing state, establish authenticity or replace
an independent scientific validation.

## Review and hand off an experiment

1. Save a workspace revision and note its name/revision.
2. Export the replay pack, raw results and relevant evidence bundle.
3. Include source citation, question, changed inputs, seed, backend/version and
   known recording or metric limitations.
4. In **Review**, comment on the saved revision; reply within that revision.
5. Ask the reviewer to check/replay the exported experiment and record differences.

Comments bind to a revision and state digest. A `changed` or `missing` revision
status means the comment cannot qualify the current saved state. See
[Collaboration](../collaboration.md) for author/reviewer responsibilities and
[Evidence verification](../evidence-verification.md) for checking a received
pack. A SHA-256 receipt checks integrity against its manifest; it is not a
signature proving who produced the pack.

## Back up and restore

Inspect the durable-state plan before choosing what to copy:

```bash
sc-neurocore studio-backup-plan --include-local-paths
```

This displays local paths: keep the output private. The command describes a
backup plan; it does not create a backup archive.

Stop new work and coordinate active jobs with the operator before restoring.
Back up the complete configured workspace tree, including `.locks/`, revisions
and trash, and the separately listed durable job/artefact, audit and identity
state that the plan requires. Export browser sessions separately through
saved work/results; copying the server directory does not capture browser
local storage. Protect identity files and do not put them in shared evidence.

Restore into a deliberate directory, select it before launch and check project
names, revisions and retained-job status. Replay a known exported experiment to
check the restored runtime. A desktop application uninstall is designed to
retain user data, but uninstall or same-family rollback is not a substitute for
a verified backup across versions. Read [Workspaces](../workspaces.md) and
[Job ledger](../job-ledger.md#retention-and-backup) for exact recovery boundaries.

Next: [Hardware workflow](hardware.md).
