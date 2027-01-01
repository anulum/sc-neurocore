<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->

# Taking an experiment out of the Studio

The Studio exports an experiment in two forms. A **script** reproduces the run
somewhere else. A **replay pack** additionally carries what the run produced, so
another installation can check that it still produces it.

Both are built from the resolved experiment — the same
`studio.experiment-spec.v2` the Studio runs — so the time step, the drive
protocol, the initial state, the parameter overrides and the randomness travel
with the export instead of being reconstructed from a guess.

## Which run an export describes

The toolbar builds an export request from the current controls. Selecting the
Cazelles map starts with zero additive current, as in its published recurrence,
and Studio schedules each map step at 0.1 ms. Explicit current values remain
part of the experiment and are sealed in the replay pack. Older Cazelles packs
with an implicit current retain their original drive.

The replay-pack endpoint runs the submitted request again at export time.
In **fresh** mode, this can draw a new stochastic trial. Preserve the original
JSON result. To export
the same observed trial, copy its effective seed into the controls, select
**replay**, then export and compare the pack's expectation with the original.
The pack pins the trial it executes; that fact alone does not identify it with
an earlier fresh run. Code and notebook exports also describe their submitted
request. See the [user manual](manual/projects-and-evidence.md#replay-a-run).

## The script

Distribution builds include the model descriptor corpus. Model reference pages
are copied from `docs/api/models` into the wheel's Studio resources by the
Python build command; source distributions retain those same build inputs.
These resources let an installed Studio resolve experiments and serve model
documentation without a neighbouring source checkout. Their presence does not
certify scientific or hardware readiness, which still requires matching evidence.

`POST /api/codegen`, or the **Generate code** button, returns:

| Field | What it is |
|---|---|
| `script` | A standalone Python file that re-resolves the request and runs it |
| `oneliner` | The same experiment on one line, for a notebook |
| `replay_script` | A file that verifies a saved pack next to it |
| `experiment_sha256` | The digest of the pinned request, which the script checks before reporting a result |
| `request` | The pinned request the script carries |

Pinning writes the seed of the run into the request and turns a fresh trial into
a repeatable one. The digest records where a seed came from and which trial was
asked for, so a request that left either open has another digest than its pinned
form. Compare an exported script with the digest of this answer, not with the
one of the run on screen. In Python,
`sc_neurocore.studio.replay_pack.pinned_experiment` returns the pinned request
together with the experiment that it resolves to.

The **Python code** tab shows the script and digest for the selected
experiment. The copy button above the workbench copies the notebook
command for that same experiment. If clipboard access fails, select and
copy the full command from the read-only field. Changing the inputs hides
the old script, digest and notebook command together. Choose **Generate
code** again to resolve the new inputs. If two requests overlap, only the
latest can update the tab, even when the earlier one finishes last. A fresh
trial can produce a different digest with the same settings.

No script is written for equations that cannot run. Before the export, the
service computes the first step of the experiment and answers HTTP 422 with
the reason that a run would give: a text that cannot be read, or a name
without a value. A run that fails at a later step is exported, and its
script reports the same failure.

A script may be as long as the run of a job, 2 000 000 steps. Beyond the
100 000 steps of the simulation routes it states that limit as `max_steps`, and
its digest is the one of the job. A replay pack holds the computed run, so it
keeps the limit of the simulation routes.

The script is short on purpose:

```python
from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment

REQUEST = {
    "current": 10.0,
    "dt": 0.01,
    "duration": 50.0,
    "name": "HodgkinHuxleyNeuron",
    "protocol": "step",
    "trial": "replay",
}

EXPERIMENT_SHA256 = "…"

spec = resolve_experiment(REQUEST)
if spec.experiment_sha256 != EXPERIMENT_SHA256:
    raise SystemExit("This installation resolves a different experiment …")

result = run_experiment(spec)
```

If the installed package would resolve a different experiment — a changed
model, descriptor, schema profile or numerical default — the script stops
instead of printing numbers under the exported experiment's name.

The notebook one-liner runs the pinned request but omits the digest check. Use
the standalone script or replay pack when a changed installation must refuse
the experiment before execution.

Editing a value in `REQUEST` is allowed and is the point of having it there;
the digest check then tells you that you are no longer running the exported
experiment.

`resolve_experiment` and `build_replay_pack` refuse a field that the run would
not use, as the service does, and name it. A misspelt name or an option such as
`"method": "rk4"` therefore ends the script before anything is computed. The
accepted names are `MODEL_REQUEST_FIELDS` and `ODE_REQUEST_FIELDS` of
`sc_neurocore.studio.experiment_spec`.

## The replay pack

`POST /api/export/replay-pack`, or the **Replay pack** button, seals a
`studio.replay-pack.v4` document:

| Block | Contents |
|---|---|
| `request` | The re-resolvable request, with any drawn seed pinned and `trial` set to `replay` |
| `experiment` | The full public specification |
| `experiment_identity_sha256` | Digest of the scientific blocks only |
| `expectation` | Every spike event, full scalar/vector state samples bound to trace digests, initial/final state, drive digest and run statistics |
| `environment` | Package version, interpreter, NumPy, platform, machine |
| `runner` | How to replay it |

The button saves the answer of the service unchanged. The digest of a state trace
covers every bit of its samples, also the sign of a zero.

Versions 3 and 4 seal the complete step count on the decimal time grid.
The replay command still executes existing version 1 and 2 documents
on their original time grid, so their recorded traces remain comparable.

Versions 1 to 3 also sealed the step limit of the route that ran the experiment,
100,000 for a direct run and 2,000,000 for a job. The same experiment therefore
had two identities, and a pack was refused under the other limit. Version 4 leaves
the limit out. A pack of an earlier version replays under any limit that admits
its steps.

Run it anywhere the package is installed:

```bash
python -m sc_neurocore.studio.replay_pack pack.json
```

| Exit code | Meaning |
|---|---|
| 0 | The experiment reproduced (`match`, or `match-within-tolerance`) |
| 1 | It ran and did not reproduce; every difference is listed |
| 2 | It was refused; the stage and the reason are printed as JSON |

`--json` prints the whole outcome, `--tolerance` sets the largest absolute state
deviation still called a match (the default is exact), and
`--allow-runtime-drift` admits a different package, interpreter, NumPy or
platform, or a [revised model](#a-revised-model), and
reports it rather than refusing.

The stages `schema`, `request`, `identity`, `revision` and `runtime` refuse a pack before
anything runs. The stage `run` means that the installed package refused the experiment
itself, when it built it or at one of its steps. This happens to a pack of an earlier
release whose equations a later one no longer accepts, for example with a parameter
`v_reset_val`, the name under which the reset value of `v` is kept. The reason names what
to change.

Anything else that stops the command, for example a fault inside the native engine, still
ends with a Python traceback and the exit code 1. The code 1 therefore means a mismatch
only together with the printed verdict.

### Identity versus runtime

`experiment_identity_sha256` covers the model revision, the numerical profile,
the step count, the parameters, the initial state, the protocol, the randomness
contract and the backend. It deliberately excludes the runtime block: a
different interpreter is drift to *report*, not a different experiment. The step
limit of the route is no part of it either. A run with more steps than the limit
is refused before anything runs.

The digest describes the JSON value, not the Python object. A program that reads a
pack and writes it again can narrow `1000.0` to `1000`, as JavaScript does; that is
the same experiment and the digest says so. JavaScript also writes `-0.0` as `0`,
which is another sample: the reader refuses such a pack, because the samples no
longer fit the digest of their trace. The Studio saved packs this way up to version
4.3; export the experiment again if one with a negative zero is refused.

### A revised model

The model revision holds the digest of the whole descriptor file. A second digest,
`descriptor_contract_digest`, covers the name, state, parameters, integration,
dynamics and acceptance criteria. The rest of the file, such as tags, texts and
evidence, changes no computed value, and a release can correct it. A run looks at
one field of the rest: `metadata.stateless` decides whether a model without state
variables is reported as one that has none or as one whose state is undeclared.

If the file digest is the only difference between the sealed and the installed
experiment, the change counts as drift: refused by default, and with
`--allow-runtime-drift` run and reported as `model.descriptor_sha256`. The outcome
then names both file digests in `descriptor_revision`, keeps the sealed
`experiment_identity_sha256`, and adds the present one as
`installed_experiment_identity_sha256`.

The model revision also holds the digest of the Python file of the model. For 25
models that file changed after release 4.3.0 only in the function that looks for
Julia, which no run of the Studio uses. For seven others it changed only in what
happens when a run is refused. `sc_neurocore.studio.module_revisions` lists the
former digests of both. A pack with such a digest counts as drift too, reported as
`model.module_sha256` with both digests in `module_revision`, and the comparison of
all samples decides about the verdict. Any other change of the file, and another
contract or schema digest, is another model, and no option admits it. Replay such a
pack with the release that wrote it: `environment.package_version` names it.

### What a replay refuses

| Stage | Refused when |
|---|---|
| `schema` | Unsupported pack version, a missing block, a document whose sealed digest does not describe its own specification, an expectation that contradicts itself, an unreadable or oversized file |
| `request` | The pack carries a request field this contract does not execute |
| `identity` | The sealed request no longer resolves here, or resolves to a different experiment |
| `revision` | The model's own revision differs; for a [revision that computes the same](#a-revised-model) only if drift was not admitted |
| `runtime` | The sealed environment is not this one, and drift was not admitted |

Nothing runs until every refusal has been ruled out.

An expectation says some things twice, and both have to agree: the spike events with
their digest and their number, the first, last, smallest and largest value of a scalar
trace with its samples, and the three run statistics with the spike events. A pack
where they do not agree was damaged or edited after it was written, so it is refused
with every place named in `differences`, and never reported as a match. A number that
a double cannot hold is refused in the same way, and so is a missing statistic: one
that the events do not define stands there as `null`. Release 4.3.0
rounded the statistics; packs up to version 3 may differ by that rounding.

Simulation, graph execution and analysis refusals carry deliberately authored
reasons. Constructor and equation-parser faults use fixed sentences; numerical
step failures retain the model, backend, step index and simulated time without
copying interpreter or library messages. Original exceptions remain chained
locally for diagnosis. State-observation refusals still name the affected
variable and its violated rule. FastAPI request-schema validation is retained.
Its structured HTTP 422 field errors render non-finite numbers as text and
unpaired Unicode surrogates as literal backslash escapes, including in nested
inputs and object keys. Valid Unicode is preserved. Rejected requests therefore
remain HTTP 422 even when their input cannot be encoded directly as JSON. A
refusal that a route words itself and that quotes the request is rendered in
the same way, with its own status.
Replay admission and unreadable JSON packs follow the same rule: generated
exception text is never part of the public reason.

### What a replay compares

Spike events and the drive are compared exactly — a spike train is an
observable, not a rounding matter. State traces are compared by digest first
and, if the digests differ, by the largest pointwise deviation of all scalar and
vector samples against the finite, non-negative tolerance. The outcome reports
that number; unchanged endpoints or extrema cannot hide an interior difference. Initial and final
states are compared per variable. A verdict of `match` means the digests agree;
`match-within-tolerance` means they did not and the deviation was accepted.

New exports use v4. Studio converts native seconds to milliseconds and counts
complete steps using decimal inputs. For example, 0.3 ms at 0.1 ms per step
yields three samples. A step contributes one spike if any unit emits a discrete
event. Continuous rates, voltages and population activity do not count as
spikes. Replaying a v1 or v2 pack preserves its original clock, rounding and
event rules. A new run can therefore differ in sample count, spike times,
firing rate and experiment identity.

For `HuberBraunNeuron` and `StochasticIFNeuron`, supply a seed from 0 through
9223372036854775807 or select a fresh trial. The pack records the effective
seed. A historical run without a recorded seed cannot be reproduced reliably
and Studio refuses to claim a match.

Versions 2 to 4 carry full samples bound to each trace digest. Missing raw trajectories
or omitted vector histories refuse export, as do packs exceeding the reader's
32 MiB size limit. Existing v1 packs without samples can establish exact digest
agreement only: a differing digest is a mismatch, even with a positive tolerance.
The hashes establish internal consistency, not independent authorship.

CI measures the replay runner separately from the aggregate package coverage,
with a 100% statement-coverage gate. Its tests retain standalone-process replay
alongside in-process CLI checks; coverage does not establish scientific validity.

## Export verification boundaries

The live browser checks execute the Python shown in the code panel and compare
its complete replay expectation with the pack exported from the same controls.
They also save a downloaded pack, replay it in a separate interpreter and require
a changed expectation to report a mismatch. A separate interpreter may still
use an editable install; this check alone does not establish wheel isolation.

The distribution checks build both a wheel and a wheel from an sdist, verify the
packaged descriptors and model pages byte-for-byte, then run four model families
with isolated Python startup (`-I -S`) and the extracted wheel first on the import
path. Both generated script forms must match the originating run's full scalar
and vector samples, spike events, initial/final state and drive digest. These
checks reuse installed dependencies without processing editable hooks. They do
not establish fresh dependency resolution or portability to another platform.

## Notebook

**Notebook** (`POST /api/export/replay-notebook`, the same request body as the
replay pack) downloads a Jupyter notebook built from a freshly sealed pack. Its
first cell cites the catalogue model from the model's own descriptor — authors,
year, paper title when the descriptor has one, DOI — or says that custom
equations have no published source, gives the experiment digests, and states
that the notebook runs the software model only: no fixed-point, RTL, synthesis
or board step is part of it. The pack is carried inline, so the notebook needs
no file from the machine that made it. Running it replays the pack through
`sc_neurocore.studio.replay_pack.replay_pack` with runtime drift admitted and
reported — another researcher's installation is expected to differ — and
prints the verdict, the worst state deviation, the runtime differences and
every difference found.

## Migrating from the earlier export

The earlier `/api/codegen` returned a script that constructed the model with its
default constructor, called `neuron.step(current=…)` and read `neuron.v`. Those
assumptions hold for part of the catalogue only, and where they did not the
script either failed to run or ran a different experiment from the one on
screen. The request body has changed accordingly:

- `mode` is now required and selects the schema. A body that does not say which
  kind of experiment it describes is rejected rather than assumed to be a model.
- A model request carries the model fields, an equation request the equation
  fields. Sending a null of the other branch is rejected; send only your own.
- `protocol`, `frequency_hz`, `seed` and `trial` are accepted and honoured. They
  were previously absent, so every export was a constant drive at the model's
  default time step.
- The response gained `replay_script`, `experiment_sha256` and `request`.

Scripts exported by the earlier endpoint keep working where they worked before;
they are not replay packs and carry no expectation, so nothing verifies them.
Re-export anything you rely on.
