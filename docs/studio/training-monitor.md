# Training Monitor

The Training Monitor provides live SNN training from the Studio web IDE.
Configure network architecture, surrogate gradients, and training
hyperparameters, then watch loss curves, accuracy, and per-layer spike
rates update in real time via Server-Sent Events.

For manifest-bound local recordings through the training API, see
[Event dataset training](event-training.md).

## Quick Start

1. Open the **Training** view
2. Select dataset (Synthetic for fast demo, MNIST for real training)
3. Choose surrogate gradient function
4. Set epochs, batch size, learning rate, timesteps
5. Optionally enable learnable beta and threshold
6. Click **Train** — charts update live as epochs complete
7. Export a checkpoint JSON when a job ID exists, or import a previous
   checkpoint to restore its training configuration
8. Click **Stop** to abort early

## Features

### Live Metric Streaming

Training metrics stream from backend to frontend via SSE (Server-Sent
Events).

The browser reads this same-origin stream with authenticated `fetch`, using
the Studio bearer header. The token is never placed in the stream URL and
redirects are refused. Closing the monitor stream aborts the pending read.
On opening the Training Monitor, the browser loads retained training runs and
observes the newest one. Selecting another run fetches its current status and
replays its persisted metric stream. For a failed run, the monitor shows the
service's recorded reason as soon as the status arrives, even after the
service restarts. **Dismiss** closes that message. Replaying events and
refreshing the list leave it closed. Select a different run and return to the
failed one to read the reason again.

If the stream disconnects, **Refresh runs** rechecks the selected run and
reconnects its stream. A retained run's configuration is shown separately
from the editable project settings. Rows
admitted before the configuration snapshot say `config not recorded`; checkpoint
export is unavailable for those rows. Runs with a retained configuration can
export a portable checkpoint after API restart. Reattachment does not claim a
new guided-flow training result for the currently edited project: the retained
run's seed and clipping settings are not editable project fields.
An `unknown` or disconnected run remains an active, uncertain observation in
the panel. Refresh first: Stop is disabled until the API confirms a live run,
and the panel does not offer a new Train action under that selection. A direct
Stop request against a durable `unknown` record returns `unknown` without
claiming cancellation.

For a managed run, finishing the last epoch can precede saving the weights.
The stream reports completion only after the job manager confirms success.
If checkpoint publication fails, the stream retains the epoch metrics and
reports the job error. A cooperative stop reports `stopped` with the message
`Training stopped.` when the manager records cancellation without a reason.
Older training tasks may return successfully with an explicit
`training_status` of `stopped`. The jobs list, training status, stream and
a repeated Stop request all report `stopped` for these runs. The underlying
task record still shows that the task returned successfully.

A timeout also reports `stopped` and includes the timeout reason. Recovery
after an interruption reports `interrupted`. The same rules apply on replay.

Each epoch emits:

- **train_loss**, **val_loss** — spike count cross-entropy
- **train_accuracy**, **val_accuracy** — classification accuracy
- **layer_spike_rates** — mean firing rate per spiking layer
- **param_snapshot** — current beta and threshold values (if learnable)

### Configurable Architecture

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| Dataset | synthetic | synthetic, mnist | Input data source |
| Epochs | 10 | 1–100 | Training epochs |
| Batch Size | 64 | 8–512 | Mini-batch size |
| Learning Rate | 0.001 | 0.0001–0.1 | Adam optimiser LR |
| Timesteps | 25 | 5–100 | SNN temporal unrolling steps |
| Hidden | [128] | — | Hidden layer sizes |
| Surrogate | atan | 6 options | Surrogate gradient function |
| Learn Beta | off | on/off | Learnable membrane leak |
| Learn Threshold | off | on/off | Learnable spike threshold |

A number can be typed with an exponent, such as `1e-3`. **Train** stays disabled
while one of the fields holds no number.

### Surrogate Gradient Functions

Six surrogate gradient approximations for the non-differentiable
Heaviside spike function:

| Function | Reference | Formula (backward) |
|----------|-----------|-------------------|
| atan_surrogate | Fang et al. 2021 | alpha / (2(1 + (pi*alpha*x/2)^2)) |
| fast_sigmoid | Zenke & Vogels 2021 | slope / (1 + slope*|x|)^2 |
| superspike | Zenke & Ganguli 2018 | 1 / (1 + beta*|x|)^2 |
| sigmoid_surrogate | standard | sigmoid'(slope*x) |
| straight_through | Bengio et al. 2013 | identity |
| triangular | Esser et al. 2016 | max(0, 1 - |x|/width) / width |

The form asks the service for these functions and for the target profiles of a
conversion run when the Training view opens. If one of the lists cannot be
loaded, the page names it and gives the reason. A list loaded before stays;
without one the form offers the six functions above and no target. Choose
**Retry** in the notice to load the list again; the notice goes once it loads.

### Neuron Cell Types

The training backend uses sc-neurocore's 11 PyTorch-compatible spiking
neuron models:

- **LIFCell** — leaky integrate-and-fire (default)
- **IFCell** — integrate-and-fire (no leak)
- **ALIFCell** — adaptive LIF (Bellec et al. 2020)
- **ExpIFCell** — exponential IF (Fourcaud-Trocme et al. 2003)
- **AdExCell** — adaptive exponential IF (Brette & Gerstner 2005)
- **LapicqueCell** — retained SC hard-reset RC training cell (historical name)
- **AlphaCell** — alpha synaptic conductance
- **SecondOrderLIFCell** — LIF with second-order dynamics
- **RecurrentLIFCell** — LIF with within-layer recurrence
- **ConvSpikingNet** — convolutional SNN (2D spatiotemporal)
- **SpikingNet** — multi-layer feedforward SNN

### Visualisations

The monitor displays four live panels:

1. **Loss Curve** — train loss (blue) and val loss (red) per epoch; a run of one epoch shows a point for each
2. **Accuracy Curve** — train accuracy (green) and val accuracy (purple)
3. **Layer Spike Rates** — horizontal bar per spiking layer, showing
   mean firing rate as percentage
4. **Parameter Evolution** — current values of learnable beta and
   threshold parameters

### Job Lifecycle

Training starts through the Studio job manager. In the web backend,
`/api/training/start` uses an isolated process-backed worker task; direct
module callers can still use the legacy in-process thread path for local
compatibility. The lifecycle is:

```text
idle → starting → running → completed | stopped | failed | interrupted | unknown
```

Multiple training jobs can run concurrently. Each job has a unique ID
used for status queries and SSE stream subscription.
Stop is cooperative: the worker checks it before each training batch, between
training and validation, during validation, and before reporting completion.
An already running tensor operation finishes before the next check.
If a run reaches a terminal state before Stop arrives, the Stop response reports
that state in the Training Monitor vocabulary. In particular, a cancelled
platform job is `stopped`; the browser does not replace a completed outcome with
`stopping` when a delayed Stop response arrives.
After restart, `interrupted` means the ledger proved the supervisor is gone;
`unknown` means liveness could not be established. Neither is presented as
completed. Historical jobs admitted before the configuration snapshot was
introduced remain listed with `config: null`.
The SSE endpoint tails a retained training job's bounded event log through the
manager even when the serving API process has no local proxy. Active and
`unknown` records keep the stream open with heartbeats until their durable
status resolves. Terminal records yield their recorded events followed by one
terminal outcome when the event log has no terminal frame. The recorded events
are the whole log, however long it is, in the order in which the run wrote them.
The `isolated` storage preview keeps the logs of the `live_retain` jobs that
finished last; the stream of an earlier run has the terminal outcome alone.
The training status and stream routes refuse records of another Studio job kind.
An interrupted record emits an `interrupted` SSE event; the browser keeps that
status distinct from a training failure and closes the stream. A failed
computation still emits `error`.

### Service Responsibility Boundary

`sc_neurocore.studio.training` remains the historical public facade. Its
implementation is separated into bounded, one-way responsibilities:

- `_event_training_runtime` verifies event custody without importing Torch and
  initialises the selected recording decoder before worker training or weight
  deserialisation. Runtime initialisation stays after worker grants and limits.
- `_training_job` owns PyTorch discovery, the training loop, checkpoint
  publication, and worker-side live-attach application.
- `_training_datasets` owns dataset construction and seeds the Python, NumPy,
  and Torch generators before data or model creation.
- `_training_control` owns the parent-process registry, status reconciliation,
  checkpoint import/export, and cancellation.
- `_training_stream` owns SSE framing, bounded event tailing, and durable job
  observation after the API process loses its local training proxy.
- `_training_attach` owns warm-start and live-attach orchestration across
  verified job artefacts and confined worker channels.
- `_training_events` owns portable JSON values, event persistence, and
  platform-status event translation.
- `platform.training_process` remains the importable process-task entry point.

The facade depends on these modules; implementation modules do not import the
facade. Architecture tests enforce that dependency direction, stable public
exports and signatures, pickle identity, file-size ceilings, and all 12
composed HTTP routes.

The Training Monitor execution backend is Python with PyTorch. No callable
Rust, Julia, Go, or Mojo counterpart is wired to this service contract, so the
responsibility split makes no cross-language parity or throughput claim. A
seeded real-Torch regression pins the established metrics, architecture,
parameter count, and learned tensor-state digest while the algorithm remains
unchanged.

### Registered files

**Registered files** lists the relative names the service recorded for the
selected run. A job ID alone tells you nothing about which files exist.
A successful run can leave weights and metrics. A failed worker can write
diagnostics in its own directory even when the service has no files to
offer for download.

The status and list routes return the same `artifacts` field for a run the
caller can see. Each entry gives its `relative_path`, `size_bytes` and
`sha256`. Studio reads these values from the job record. To check the
contents, download the file and compare its length and digest.

| Record | What the monitor shows |
| --- | --- |
| Finished run with files | The recorded names in order |
| Finished run with an empty array | **none registered** |
| Running or cancelling with `artifacts: null` | **pending** |
| Unknown state, missing or unreadable inventory, or failed refresh | **unavailable** |

The status and list routes report `stopped` during cancellation. When the
inventory is still null, the monitor shows `stopping` and follows the run
until the supervisor records its outcome. A failed refresh hides the last
file names. **Refresh runs** checks them again. Importing a checkpoint
does not establish that its source files exist on this service.

Completed jobs expose a Training Monitor evidence summary for
`training/evidence.json`, result artefacts, replay route, and terminal status
without host-local paths. The summary validates `training` evidence
classification and terminal statuses through the shared Studio
evidence-classification contract; malformed or non-terminal evidence artefacts
return a bounded unavailable summary instead of untrusted metadata.

### Portable Checkpoints

Training checkpoints use the `studio.training.checkpoint.v1` schema. They are
portable JSON manifests for Studio configuration, terminal status, metrics, and
evidence metadata. They do not expose local filesystem paths and do not include
raw model-weight tensors. Export and import validate embedded
`studio.training.evidence-summary.v1` metadata as verified `training` evidence
with terminal status, replay route, payload digest, and path-free artefact
manifests. Import also validates both the config digest and full checkpoint
digest before returning the restored training config to the UI. The browser
import control first validates the JSON schema, lowercase SHA-256 digest
fields, training config shape, and optional weight-artefact paths before
submitting the checkpoint to the backend.

Keep the downloaded JSON unchanged. Even a formatter that rewrites a decimal
such as `0.0` as `0` can invalidate its digest. Studio downloads the server
document directly and submits the original text after validation.

The imported `source_status` describes the training run at export time.
For example, a task that finished by recording a stopped trainer exports
`stopped`. Importing its file into another Studio does not create a job.

Import restores settings for a later run. A versioned checkpoint replaces the
whole form. For example, importing a spiking run clears a conversion target
left over from a different run. Older unversioned settings update only the
fields they contain. Import clears the previously observed
run's metrics, verdict, conversion and weight evidence. To export a retained
run again, select it in **Retained run**. A failed import leaves the current
settings intact. If the service rejects the checkpoint as invalid, a banner
suggests using the original JSON export. Choose **Dismiss** to close the
banner or import the original file to restore its settings.

If you choose another file before an import finishes, only
the latest selection can update the monitor.

Completed process-backed training jobs also publish binary model weights as
job artefacts:

- `training/model_state.pt` stores a PyTorch `state_dict` payload with the
  training config, model info, final metrics, and learned parameters.
- `training/model_state.json` stores path-free metadata using
  `studio.training.weight-checkpoint.v1`, including artefact size, SHA-256,
  framework, format, architecture, parameter count, config digest, and final
  metrics.

The portable checkpoint JSON may include that weight metadata under
`weight_checkpoint`, but the raw tensor payload remains behind the authenticated
job artefact download route so API consumers do not accidentally move large
binary weights through ordinary status or checkpoint responses. Checkpoint
import validates the weight metadata schema, framework, format, artefact paths,
artefact sizes, SHA-256 digests, and config digest before returning it as
source metadata. When weight metadata is present, import also returns a
`studio.training.weight-restore-plan.v1` object with the owning job ID, source
status, artefact route template, loader policy, and exact artefact hashes that
clients must verify before materialising the PyTorch state dictionary.
Studio requires nonnegative integers for parameter and loaded-key counts and
positive integers for artefact byte sizes. Boolean values are invalid.
Before writing either checkpoint file, Studio checks the architecture label
and the size of each file against the job's per-file limit. If either file
exceeds the limit, Studio leaves previously written results untouched.
The two checkpoint paths must be unused. Studio lists the files for download
only after both writes succeed. If a write fails, Studio attempts to remove
only files created by that attempt. A process crash or a failure during
cleanup can still leave files on disk.
Before loading tensors, it compares the source architecture and parameter
count in the plan with the saved metadata. The target model has its own count.

When importing restore or attach evidence, Studio checks that the outer record
and the loaded model summary name the same source job. The summary must
identify the architecture and the supported PyTorch state dictionary format.
To retrieve the original files, use the retained source job ID.

The Training panel surfaces that restore-plan metadata after checkpoint import so
operators can inspect the source job, loader policy, route template, and
artefact hashes before any later weight materialisation step. The panel can
also fetch the declared weight artefact through the authenticated job-artefact
route and verify its byte length plus SHA-256 digest against the restore plan.
A verification belongs to the plan on screen: if you import another checkpoint or
select a run before the artefact has arrived, its result is dropped.
After verification, operators can export a
`studio.training.weight-restore-verification.v1` manifest that records the
source job, route template, loader policy, metadata artefact hash, weight
artefact hash, byte count, and verification timestamp without embedding raw
model weights. Administrators that need an authenticated, audited
materialisation can call `POST /api/studio/training/weight-restore` with the
source training job ID. The endpoint rebuilds the canonical restore plan from
the source job's stored checkpoint metadata, fetches the integrity-checked
weight and metadata artefacts, and runs the untrusted PyTorch deserialisation
inside a bounded worker job (never in the request thread). The worker rechecks
artefact sizes and SHA-256 digests, loads the weights through a trusted
state-dictionary loader that restricts deserialisation to tensors and primitive
containers (`torch.load(..., weights_only=True)`), and writes a path-free
`studio.training.weight-restore.v1` evidence artefact that records only the
verified digests, parameter count, and loaded-key total. The in-memory tensor
state dictionary never leaves the worker, so no raw weights reach the API
response. The Training panel surfaces that materialisation evidence after the
operator triggers the restore.

To give restored weights to a run that goes on, select the finished run in
**Retained run** and press **Materialize weights**. Then select the running run,
or start a new one, and press **Live attach**. The evidence of the restore stays
on screen while you change runs and names its source; importing a checkpoint
clears it. The service refuses the request until the process of the target run
works, and it refuses weights of another architecture; the panel shows its reason.
The run itself takes the weights when its next epoch begins. The panel then says
before which epoch it took them, or why it refused them; after a refusal the run
goes on with its own weights. A run that ends before its next epoch takes none, and
the panel says that as well.

## What a training request may ask for

Every request is resolved against the training contract
(`studio.training-config.v1`) before a dataset is loaded or a model is built. A
choice the Studio cannot execute is refused with HTTP 422 naming the field and
the supported set — it is never substituted.

| Field | Accepted |
|---|---|
| `dataset` | `synthetic`, `mnist` |
| `surrogate` | `fast_sigmoid`, `superspike`, `atan_surrogate`, `sigmoid_surrogate`, `straight_through`, `triangular` |
| `hidden` | A list of hidden-layer widths, each a positive integer. `[]` builds the direct input-to-output layer |
| `epochs`, `batch_size`, `timesteps` | Positive integers |
| `lr` | A positive number up to `3.4e37`. The first step of the optimiser is ten times as large, and a 32-bit weight holds no larger one |
| `max_grad_norm` | A finite number at or above zero; `0` clips every gradient, running the loop without learning |
| `learn_beta`, `learn_threshold` | `true` or `false` |
| `seed` | An integer in `[0, 2**32)`, applied to the Python, NumPy and Torch generators |

The synthetic data has 409 training and 103 validation samples. A last batch that
is not full is left out, unless it is the only one: a `batch_size` above a split's
length serves that whole split at once, so every run trains and validates on real
samples.

A field nobody reads is refused too: a request carrying `hiddens` is a request
whose architecture nobody honoured, so it is rejected rather than ignored.

### A run that diverges fails

A learning rate that is too large can drive the network out of the range of its
numbers. Spikes are counted, so the loss of a network whose weights are all NaN
stays finite: it counts no spikes. The run therefore looks at the weights and the
firing thresholds after every step of the optimiser. When a weight is no longer
finite, or a threshold is no longer finite and above zero, the run ends as
`failed`, its `error` names which of the two happened and advises a lower learning
rate, and it leaves no weights. This holds for spiking and for conversion runs.

### Every hidden width is honoured

`hidden: [128, 64]` builds a 128-unit layer followed by a 64-unit one. It used
to build 128 twice — the request's first width repeated for as many layers as
the list was long — and the exported checkpoint recorded the request beside the
architecture that actually ran, both sealed under one digest. The two blocks
now come from the same resolved configuration and cannot disagree.

### A run is replayable from its recorded seed

`seed` is applied to the Python, NumPy and Torch generators before the loaders
and the model exist, and it is recorded in the checkpoint. Two runs with the
same seed and configuration produce identical metrics; a different seed
produces a different run. The seed lives in the request rather than in ambient
process state, so a checkpoint's seed is what actually produced it.

Those generators belong to the whole process, so a process trains one job at a
time: a run that drew from them while another trained could not be replayed.
The process-backed route gives every job its own process and never waits; a
second legacy in-process run waits until the first has finished.

### Warm start and exact resume are different runs

`POST /api/studio/training/weight-restore/attach` takes a `mode`:

| Mode | What it starts |
|---|---|
| `warm_start` (default) | A **new** run beginning from the restored weights, with a fresh optimiser and generator at epoch zero |
| `exact_resume` | A **continuation** of the source run from its recorded position: the optimiser state, the Python, NumPy and Torch generator states as they stood at the epoch boundary, and the epochs already completed |

The difference is measurable, and it is why the two are named separately: a
warm start discards Adam's moment estimates and restarts the shuffle order, so
it does not reach where the interrupted run was heading. An exact resume does.
Training two epochs, and training one then resuming for the second, produce
**identical** metrics.

A resume is refused when the saved position belongs to a different
architecture, a different configuration or other data. Asking for more epochs is
not a difference, since that is the ordinary reason to resume. The total of epochs
counts those the run has already done, so it has to be larger than theirs: after
a run of two epochs a resume needs at least three. The page names the smallest
total beside the button, and the service refuses a smaller one with HTTP 422
before a job starts. A warm start counts its own epochs from zero and may ask for
any number.

A position is also refused when a part of it is missing or damaged: a generator
state, a setting or a moment of the optimiser, a number of steps that is not that
of the finished epochs. Everything is checked before the optimiser or a generator
is changed. The job then says which of three things is wrong: the data, the
settings or the position itself.

The position names the kind of device that trained the run, such as `cpu` or
`cuda`. The same operations round differently on another kind, so a resume there
is refused as one with other settings. That a resumed run ends with the same
numbers is tested on the CPU.

A checkpoint written by a build that recorded no position, or recorded it in the
form `studio.training-resume.v1`, supports a warm start only. That earlier form
identified the data by their first and last sample.

The saved position travels inside the weight checkpoint under `resume_state`,
as tensors and plain integers, so the artefact still loads under
`weights_only=True`. A checkpoint arrives from a user; unpickling one is not
an option, and the generator states are stored as integers and a hex string
for exactly that reason.

`dataset_fingerprint` records what the run was trained and judged on: a digest
over every sample of the training and of the validation data, their number and
the batch size. For data held as tensors, such as MNIST, it covers the stored
images, the labels and the description of the transforms. One changed label
anywhere is therefore another data set, and an exact resume is refused. A data
set of your own is read sample by sample: tensors, arrays, numbers, text, and
lists or tables of these. With any other kind of sample the digest is
`sha256:unavailable`, and such a run supports a warm start only.

A training draws from a NumPy generator of its own kind, MT19937, whichever
global generator the surrounding process has set, and hands that one back as it
was.

### A run can be judged against a criterion declared before it starts

A request may carry a `preregistration`: the metric the finished run is judged
on, its bound and, optionally, the hypothesis it tests.

```json
{"preregistration": {"metric": "val_accuracy", "threshold": 0.9,
                     "rationale": "the event classifier beats 90 % on the held-out speakers"}}
```

| Metric | Passes when |
|---|---|
| `val_accuracy` | the validation accuracy is **at least** the threshold, a bound in `[0, 1]` |
| `val_loss` | the validation loss is **at most** the threshold, a non-negative bound |

The criterion is resolved with the rest of the configuration and stored with
the job when it is submitted, with a `schema_version` and a `sha256` of its
canonical form, so it exists before any training does. A stored criterion
submitted again must carry a matching digest. An unknown metric or field, a
bound outside the metric's range, or a rationale over 500 characters is refused
with the field `preregistration` before a job exists.

When the run completes, its status, job result and sealed `training/status.json`
carry a `preregistration_verdict`: the metric, direction, threshold, the
**unrounded** validation value observed, whether it passed and the digest of the
criterion it was judged against. Rounding therefore never decides a verdict, and
a non-finite observation never passes. A run that misses its criterion still
completes; the verdict says it missed. The Training Monitor declares the
criterion in the configuration form, keeps it in the saved workspace, and
states the verdict of the selected finished run.

The criterion only binds the judgement to a declaration made in advance. It
does not make the validation split independent of the training data; that is
the event contract's split custody.

### A conversion run is judged on the network it converts to

`"model_kind": "qcfs_conversion"` trains a dense ANN whose hidden activations
are QCFS quantisers with `timesteps` as their step budget, converts it to a
dense integrate-and-fire network with that same budget, and classifies the
validation split with both networks under constant-current input. The Model
selector in the configuration form chooses it.

| Final metric | Meaning |
|---|---|
| `val_accuracy` | the **converted** network's validation accuracy |
| `source_val_accuracy` | the trained ANN's validation accuracy |
| `conversion_accuracy_drop` | the difference; positive is a loss |
| `val_loss`, `train_loss`, `train_accuracy` | the ANN's, since the converted network has no loss |

The comparison is sealed as `training/conversion_report.json`
([fields](../api/conversion.md#measured-conversion-loss)), including the replay
runtime that executed and digests of the source weights, the converted network
and the validation samples. The criterion metric `conversion_accuracy_drop`
(passes **at most** its bound, in `[0, 1]`) exists only on this route, and
`val_accuracy` there judges the converted network.

The route encodes static samples as rates, so it accepts `synthetic` (the same
draws taken through the logistic function) and `mnist` (pixels in `[0, 1]`,
unnormalised), and refuses event datasets, any `surrogate`, `learn_beta` or
`learn_threshold` key, and a `timesteps` above `2**32 - 1`. Epoch events report
the ANN during training and its QCFS thresholds; there are no spike rates. A
conversion run starts from fresh weights: warm start, exact resume and live
attach are refused, and its checkpoint holds no resume state.

A conversion run may name a `target_profile` from
`GET /api/training/target-profiles` (the Target selector in the form). The
converted network is then
[calibrated for that format](../api/conversion.md#target-fixed-point-calibration)
on the same validation samples, the calibration is sealed as
`training/target_report.json`, and `target_accuracy` reports the accuracy with
coefficients rounded for the target. This measures the numeric format; it is
not execution on the target. A spiking run naming a target is refused.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/training/surrogates` | List available surrogate functions |
| GET | `/api/training/cell-types` | List available neuron cell types |
| GET | `/api/training/target-profiles` | List hardware profiles a conversion run can be calibrated for |
| POST | `/api/training/start` | Start a training job |
| POST | `/api/training/stop` | Stop a running job |
| GET | `/api/training/status/{job_id}` | Read the run status and registered files |
| GET | `/api/training/checkpoint/{job_id}` | Export portable checkpoint JSON |
| POST | `/api/training/checkpoint/import` | Validate checkpoint and restore config |
| GET | `/api/training/stream/{job_id}` | SSE metric stream |
| GET | `/api/training/jobs` | List retained training jobs and their registered files in creation order. Rows before version 7 have `config: null` |
| POST | `/api/studio/training/weight-restore` | Materialise and verify weights (admin) |
| POST | `/api/studio/training/weight-restore/attach` | Warm-start a job from verified weights (admin) |
| POST | `/api/studio/training/weight-restore/attach/live` | Live-attach verified weights into a running job (admin) |

### POST /api/training/start

```json
{
  "dataset": "synthetic",
  "epochs": 10,
  "batch_size": 64,
  "lr": 0.001,
  "hidden": [128],
  "timesteps": 25,
  "surrogate": "atan_surrogate",
  "learn_beta": false,
  "learn_threshold": false
}
```

An optional `preregistration` object declares the acceptance criterion; see
[the criterion](#a-run-can-be-judged-against-a-criterion-declared-before-it-starts).
`"model_kind": "qcfs_conversion"` selects the
[conversion route](#a-conversion-run-is-judged-on-the-network-it-converts-to),
which takes no `surrogate`, `learn_beta` or `learn_threshold`.

Returns:

```json
{"job_id": "sj_1711504200000", "status": "running"}
```

`GET /api/training/status/{job_id}` reports `preregistration_verdict` for a
completed run that declared a criterion, and `null` otherwise.

Invalid configurations are refused before a job is allocated. The `422` detail
identifies the field and preserves deliberately written validation reasons.
Generated conversion and parser diagnostics become a fixed malformed-declaration
reason. Numeric values too large to represent as finite learning-rate or
gradient-clipping settings are configuration refusals as well.

### GET /api/training/checkpoint/{job_id}

Returns a `studio.training.checkpoint.v1` payload:

```json
{
  "schema_version": "studio.training.checkpoint.v1",
  "job_id": "sj_1711504200000",
  "status": "completed",
  "config": {"dataset": "synthetic", "epochs": 10},
  "config_sha256": "...",
  "evidence_summary": {
    "schema_version": "studio.training.evidence-summary.v1",
    "evidence_classification": "training",
    "status": "completed",
    "replay_route": "POST /api/training/start"
  },
  "weight_checkpoint": {
    "schema_version": "studio.training.weight-checkpoint.v1",
    "weights_artifact": {
      "relative_path": "training/model_state.pt",
      "size_bytes": 12345,
      "sha256": "..."
    }
  },
  "checkpoint_sha256": "..."
}
```

### POST /api/training/checkpoint/import

Accepts the checkpoint JSON and returns the validated config:

```json
{
  "imported_schema_version": "studio.training.checkpoint.v1",
  "source_job_id": "sj_1711504200000",
  "source_status": "completed",
  "config": {"dataset": "synthetic", "epochs": 10},
  "config_sha256": "...",
  "source_weight_checkpoint": {
    "schema_version": "studio.training.weight-checkpoint.v1",
    "weights_artifact": {
      "relative_path": "training/model_state.pt",
      "size_bytes": 12345,
      "sha256": "..."
    }
  },
  "weight_restore_plan": {
    "schema_version": "studio.training.weight-restore-plan.v1",
    "source_job_id": "sj_1711504200000",
    "source_status": "completed",
    "artifact_route_template": "/api/studio/jobs/{job_id}/artifacts/{artifact_path}",
    "loader_policy": "download_from_authenticated_artifact_route_and_verify_sha256",
    "restore_ready": true,
    "weights_artifact": {
      "relative_path": "training/model_state.pt",
      "size_bytes": 12345,
      "sha256": "..."
    }
  }
}
```

### POST /api/studio/training/weight-restore

Admin-only. Materialises and verifies a completed training job's weights inside
a bounded worker job and returns path-free restore evidence. Request body:

```json
{
  "source_job_id": "sj_1711504200000",
  "expected_config_sha256": "..."
}
```

`expected_config_sha256` is optional; when present it must match the source
checkpoint's configuration digest or the request is rejected with `422`.
Returns a `studio.training.weight-restore.v1` evidence object plus the worker
job ID and artefacts:

```json
{
  "schema_version": "studio.training.weight-restore.v1",
  "evidence_classification": "training",
  "status": "completed",
  "source_job_id": "sj_1711504200000",
  "source_status": "completed",
  "materialization": {
    "schema_version": "studio.training.weight-materialization.v1",
    "architecture": "64->128->10",
    "parameter_count": 9610,
    "loaded_key_count": 6,
    "config_sha256": "...",
    "weights_sha256": "...",
    "metadata_sha256": "..."
  },
  "job_id": "sj_restore_...",
  "artifacts": [
    {"relative_path": "training/weight-restore.json", "size_bytes": 256, "sha256": "..."}
  ]
}
```

Error responses: `404` when the source job is unknown, `409` when the job
published no weight checkpoint, and `422` when the restore plan or config digest
is invalid. These lifecycle routes preserve deliberately written training
refusals; unmarked input faults return `422` with `Invalid input`. Unreadable
stored ledger data returns `500` with `Internal error`, retaining the data for
operator repair. HTTP field validation retains its normal FastAPI error shape.

A restore job that fails is answered with `500`, the fixed code, the public
reason of the job and its id. Every Studio route that waits for a job answers
like this:

```json
{
  "detail": {
    "error": "studio_job_failed",
    "message": "Training weight payload could not be deserialized.",
    "job_id": "sj_restore_..."
  }
}
```

A job that the host was too busy to start answers `503` with the code
`studio_host_too_busy` in the same form; the same request may succeed later.

The reason names stored weights that cannot be loaded, a worker that ended
without a result, or a cancelled job; any other fault reads `Studio job
failed.` The diagnostic text stays with the operator. An attach whose stored
weights cannot be loaded reports the same reason as the `error` of its job.

The evidence object can be supplied to
`POST /api/studio/evidence/bundle` under `weight_restore_results` to preserve it
in an evidence bundle.

### POST /api/studio/training/weight-restore/attach

Admin-only. Warm-starts a new bounded training job seeded with the verified
weights of a completed source job. Request body:

```json
{
  "source_job_id": "sj_1711504200000",
  "config": {"dataset": "synthetic", "hidden": [128], "epochs": 5},
  "expected_config_sha256": "..."
}
```

The endpoint builds the canonical restore plan from the source checkpoint,
delivers the integrity-checked weight and metadata artefacts to the worker as
confined seed inputs, and starts a process job that materialises and verifies
the weights before loading them into the target model at the epoch-zero
checkpoint boundary (`load_state_dict(..., strict=True)`). A compatible attach
trains forward and writes a path-free `studio.training.weight-restore-attach.v1`
evidence artefact recording the verified digests, the resolved target
architecture, and the architecture fingerprint that gated compatibility. An
incompatible architecture fails the job before training begins, so partial
weights are never applied. The response is returned immediately:

```json
{
  "job_id": "sj_attach_...",
  "status": "running",
  "source_job_id": "sj_1711504200000",
  "architecture_fingerprint": "..."
}
```

The architecture fingerprint folds only the configuration fields that determine
the model state-dictionary shape (dataset, hidden widths, and the learnable
beta/threshold flags), so warm-start compatibility is independent of the
learning rate, epoch count, batch size, or timestep count. Error responses:
`404` when the source job is unknown, `409` when it published no weight
checkpoint, and `422` when the restore plan or config digest is invalid. The
same authored-refusal and generic input/server-error policy as weight restore
applies, including to event-manifest and preregistration admission. The
attach evidence can be supplied to `POST /api/studio/evidence/bundle` under
`weight_restore_attach_results`.

### POST /api/studio/training/weight-restore/attach/live

Admin-only. Delivers the verified weights of a completed source job to a
**running process-backed** target training job, which applies them at its next
epoch boundary.
Request body:

```json
{
  "target_job_id": "sj_running_...",
  "source_job_id": "sj_1711504200000",
  "expected_config_sha256": "..."
}
```

The endpoint validates that the target is a running process worker and, when
both job records hold a configuration, that their architecture fingerprints
match (a mismatch is rejected with `409`). The records decide, so this also
holds after a restart and for a run that another Studio process on the same job
root started. A thread-backed target or a worker that stops during command
delivery also fails closed with `409`; the API never acknowledges a control
command that cannot be consumed. It builds the canonical restore plan from the
source checkpoint and delivers the integrity-checked weight and metadata
artefacts to the running worker through the confined control channel — a
reserved control directory in the job sandbox that the worker polls at each
epoch boundary. The worker verifies and loads the weights with a strict
`load_state_dict` and writes a path-free
`studio.training.weight-restore-attach.v1` (`mode: live`) evidence artefact. An
incompatible or malformed attach is rejected with an `attach_rejected` metric
event and never interrupts the running job. The response is returned
immediately on delivery:

```json
{
  "target_job_id": "sj_running_...",
  "source_job_id": "sj_1711504200000",
  "status": "attach_requested",
  "architecture_fingerprint": "..."
}
```

Error responses: `404` when the target or source job is unknown or is no
training job, `409` when the target is not running, the source published no
weight checkpoint, or the architectures are incompatible, and `422` when the
restore plan or config digest is invalid. The same authored-refusal and generic
input/server-error policy applies. Because the attach is applied asynchronously
at the next epoch boundary, the outcome is surfaced through the training metric
stream (`attach` or `attach_rejected` events) and the resulting evidence
artefact rather than the immediate response.

### GET /api/training/{job_id}/stream

Server-Sent Events stream. Each message is a JSON object:

```text
data: {"event": "config", "data": {"job_id": "...", "device": "cuda", ...}}
data: {"event": "batch", "data": {"epoch": 0, "batch": 10, "loss": 2.31, "accuracy": 0.12}}
data: {"event": "epoch", "data": {"epoch": 0, "train_loss": 2.28, "val_loss": 2.30, "train_accuracy": 0.15, "val_accuracy": 0.13, "layer_spike_rates": {"lifs.0": 0.08}, "param_snapshot": {}}}
data: {"event": "completed", "data": {"train_loss": 1.85, "val_accuracy": 0.42}}
```

Event types: `config`, `batch`, `epoch`, `attach`, `attach_rejected`,
`completed`, `stopped`, `interrupted`, `error`, `heartbeat`.

An `attach` with `"mode": "live"` names the `epoch` that begins with the given
weights. An `attach_rejected` names the `epoch` that begins without them and the
`reason`: `incompatible` or `invalid_command`. A run that starts from the weights
of another says `attach` before its `config`, with the number of loaded tensors
alone.

## Requirements

Training requires PyTorch:

```bash
pip install sc-neurocore[research]
```

Without PyTorch a run is still accepted and then fails at once. Its status and
its `error` event name the reason and the command above. A weight restore and a
run that starts from stored weights fail in the same way.

For MNIST, torchvision is also needed. Without it an MNIST run fails with
that reason before training; no other data is substituted under the MNIST
name.
