# Visual SNN Design Studio

> **Status:** Development preview with selected workflows available for
> evaluation. Production hardening continues, and API and UI may change
> before the reviewed stable API freeze.

The Visual SNN Design Studio is a web interface for selected stages of the
spiking neural network workflow: model design, network building, surrogate
gradient training, SystemVerilog compilation, and FPGA synthesis evidence.
Physical deployment requires separate board validation.

## Server requirements

The Studio server and its job workers require POSIX resource limits and
process groups. On native Windows you can import the application factory
with the Studio dependencies installed. Starting the server is unsupported
and fails before creating a job ledger. To use the web interface from
Windows, run the server on a supported Linux host.

## Getting started

Follow the [SNN Studio user manual](manual/index.md) for a sequential guide:
installation, a first experiment, analysis, networks/training, saving and
recovery, reproducibility, hardware and troubleshooting. Start with the
[first experiment](manual/first-experiment.md) if the interface is already open.

The [hardware chapter](manual/hardware.md) distinguishes emitted source,
co-simulation, synthesis and physical-device evidence, including the current
custom-equation IR limitation. This overview retains the detailed platform and
UI contracts for reference.

## Benchmark contributions

`POST /api/benchmarks/run` measures the DCLS kernel locally and returns a
`scpn.benchmark.submission.v1` document. Inspect that document before choosing
to submit it with `POST /api/benchmarks/contribute`; running a benchmark alone
does not contribute anything. `GET /api/benchmarks/schema` lists the permitted
environment fields and forbidden identifying keys. `GET /api/benchmarks/databank`
returns the leaderboard of stored contributions.

In the Synaptic delays view, expand **Contribute to the databank** after the
measurement. The preview shows the full submission and optional handle as they
will be sent. Editing the handle updates the preview before you choose
**Contribute**. While Studio sends the request, it locks the handle and both
buttons. When the service refuses the contribution, the view gives the reason and
nothing was saved. When no confirmation comes, the preview stays open as well:
check the databank before retrying to avoid sending a duplicate.

The view also gives the reason when a benchmark fails, or when the kernel, its
description, the recorded benchmark or the databank could not be loaded. **Read
them again** asks for the databank once more, a moved slider for the kernel; open
the view again for the other parts. The centre and the half-width of the kernel
stay within the delay taps; more taps give back what you had chosen.

Schema and privacy refusals return HTTP 400 with an authored sentence in
`detail`. Several violations are joined in validation order with a semicolon and a space.
The explanation names the permitted fields or rule, without copying submitted
key names, values or filesystem paths. A refused contribution creates no
databank file and appends nothing to an existing one. Fix the reported fields
and submit again only when you still intend to contribute.

Python callers receive `BenchmarkSubmissionRefused`, a `ValueError` subclass,
for these deliberate refusals. The validator's ordered messages and persisted
v1 document shape remain compatible. Other input exceptions use the shared
HTTP 422 `Invalid input` response; unexpected internal failures use HTTP 500
`Internal error`. Request-body validation retains its separate HTTP 422 field
details. Environment collection, timing, backend selection and parity rules
are unchanged.

## Refused requests

When the service refuses a request because a value has the wrong form, the
Studio names every such field and the rule it breaks, for example
`dt: Input should be greater than 0`. Several faults are separated by
semicolons. A place inside a field is written with dots, as in `params.tau`.

A value of the right form that the service cannot use is named in the same way,
for example `params.nonsense: unknown parameter`. A direct run, an analysis job
and a live characterisation give the same sentence. If the reason names the
field itself, it stands alone. A model that the service does not have is named:
`NoSuchNeuron: unknown model`.

An equation, threshold or reset that the reader refuses is answered with the
reason and the text to repair, for example
`Invalid equation syntax: 'v >'`. Every route that runs equations gives it, the
precision comparison included.

## Share links

**Share link** copies a link carrying the selected model, the current, the duration
and the protocol. Opening it applies them: the Studio waits for the catalogue,
then selects the model the link names. The shared current stands also where the
model has a default current of its own. The workbench displays the clipboard
outcome alongside any simulation messages, and the reason when no link could be
made or copied. Equations may hold any letter, such as `τ`.

A link can outlive the name it carries — the corpus renames identities and holds
an alias of another model — so a link naming a model this catalogue does not
hold **says which name failed** rather than opening the default Studio silently.

Until this was wired the link was produced and never read: `Share` put a URL on
the clipboard and nothing applied it, so a colleague opening one saw the default
Studio with no sign the link had carried anything.

## First-Time Onboarding

On first visit, an 8-step guided tour introduces the key features:
model browser, ODE mode, analysis views, FPGA pipeline, network canvas,
training monitor, and keyboard shortcuts. The tour is dismissable and
won't appear again (stored in localStorage).

The readiness panel refreshes after Studio restores a signed-in session.
**Logout** first asks what is to become of the work on the page, so that it does
not stay for the next person. **Save and sign out** saves it to the project you
name; the project it was opened from is filled in. When the service refuses the
save, the dialog gives the reason and you stay signed in. **Close without
saving** gives the work up, and **Stay signed in** changes nothing. A project
keeps the model or the equations, the network, the candidates and the settings
of runs, training and synthesis, but not the results: export those you need
first.

The work leaves the screen at once, also while the service still has to answer.
Then the browser loads the Studio afresh. Nothing of the work is left on the
page or in the tab, and a share link is taken out of the address.
When the service does not confirm the sign-out, the fresh page gives the reason.
A file or a script that was not ready yet when you asked to sign out is not
saved any more, so wait for an export before you leave.
Sessions saved in this browser stay there until you delete them. A session that
ends by itself, for instance because it has expired, leaves the work on the
page; sign in again to save it.

## Guided Flow

Studio enables **Run next guided step** once the current workspace operation
finishes and the next step is ready. This includes simulations that start
automatically after a project opens.
While an analysis started from the toolbar still runs, the analyse step waits
for it, so that the same curve is not computed twice. It does not wait for an
analysis whose state is unknown, because such an analysis may never end.
When RTL compilation is refused, the compile step shows the compiler's reason
and offers a retry. Changing the catalogue integrator, Q-format or
[function implementation](numeric-contract.md#choose-the-circuit-for-each-function)
clears the previous RTL and co-simulation result. Generate RTL again before
running the next comparison.

Changing the synthesis target clears the previous target’s result and retry
message. The bit-exact co-simulation stays valid for unchanged RTL. If a
previous run is still finishing, wait for it to settle before starting the
new target. Returning to the original device still requires a fresh run.
Selecting the same device again without switching keeps the current result.
Pending resource estimates also expire when you switch devices or invalidate
the intermediate representation used for the estimate.

On the Simulation card, **Run simulation** starts a run and queues its
result. **Inspect progress** moves focus to the running status. **Inspect
trace** returns to the completed trace without submitting another run.
To run again, use the simulation controls or the Space shortcut.

Simulation entries in the evidence cart retain the complete returned response:
run metadata, resolved experiment, raw scalar/vector traces, display projection,
and initial/final snapshots when supplied. Raw-data omission markers and reasons
are preserved too; the cart never reconstructs missing full traces from a display
projection. Export verification covers this retained payload.
Exports snapshot all queued payloads before hashing. The completion indicator
compares ordered item identities, metadata and contents with that snapshot,
not merely the number of items. A same-count replacement requires a new export.
Cart run actions capture their source before submission, so a subsequent UI
selection cannot relabel completed evidence. Busy duplicate starts are ignored;
React StrictMode replay does not duplicate entries. A finished run is compared
with the entries of the cart, not with the result that stood on the page before
it: a run the cart holds already is refused in words, every other one is taken.
A simulation is the same when its result digest is; an analysis when the digests
of its input and of its result are.
Simulation cart identity requires the server's 64-character lowercase hexadecimal
`run_metadata.result_sha256`. Missing or malformed metadata is not enqueued and
does not prevent a subsequent valid run. This syntax check does not independently
authenticate the response or recompute its scientific result digest.
Export failures, including browser download errors, appear in the cart's error
message. They retain the queued evidence for retry and do not record a new
successful export. A successful retry clears the error; handing bytes to the
browser is not confirmation that the user saved them to disk.

Heatmap rows correspond to Sweep Y and columns to Sweep X in all transports.
Each cell measures the firing rate under the selected drive. A rate of 0 Hz
means the simulation completed with no spikes. A refused or failed cell
prevents the entire map from completing. HTTP and WebSocket show a bounded
sample of failed coordinates. A failed background job reports that the
parameter choices or ranges need checking.

Clicking a heatmap cell changes both parameters together and invalidates prior
compiled output before simulating. Only a heatmap produced for the current
experiment is selectable; historical sweeps stay visible but cannot silently
modify another experiment. Invalid coordinates/values and clicks during an
active run do not change parameters. A new sweep withdraws the old selection
qualification until it succeeds.

The left panel shows a guided default flow over the lifecycle steps — design,
simulate, analyse, train (optional), compile, co-simulation parity (catalogue
models), synthesise, export evidence — so the Studio reads as a sequence rather
than a loose set of panels. Each step derives its status from evidence for the
current inputs:

- `done` only when the step's result exists for those inputs;
- `skipped` when the reader skipped the optional training step, which lets the
  flow continue but is not training evidence;
- `not applicable` for co-simulation of a hand-written ODE, which is left out
  of the step count;
- `unsupported`, with the capability registry's message, when this deployment
  cannot perform the step, or with the remark that the registry has not been
  read yet;
- `failed`, with the attempt's message, when the latest attempt for the current
  experiment failed — including a failed or interrupted training run, a
  co-simulation of the current RTL that is not bit-exact, and a synthesis that
  reported failure;
- `next` for the step to act on, which may be a failed step offered as a retry;
- `ready` for a later actionable step, and `blocked` with a concrete reason
  when a prerequisite is missing.

A failure recorded under an earlier experiment is not shown once the inputs
change, and a new attempt at the same step withdraws it. The panel reports a
`completed/total` count with skipped steps named separately. The workbench
headline says `Retry:` for a failed step and names an unsupported step rather
than calling the workflow complete. The panel never invents marketing or
tutorial copy — it reflects only the live store and capability state.

Simulation completion requires a successful response for the current experiment.
Starting another simulation withdraws that completion immediately, while keeping
the previous trace visible for comparison. A failed rerun does not restore the
completion indicator; a subsequent successful run does. This applies to both
catalogue models and custom ODEs. Visible historical results are not proof that
the latest requested run succeeded.

Late simulation errors are discarded when their experiment has changed, just
like late traces. Invalid simulation input is reported in the Studio error
state rather than escaping from a fire-and-forget action; busy duplicate
requests leave the active run untouched.

Asynchronous f-I, bifurcation, heatmap and sensitivity jobs likewise withdraw
analysis completion while running or after failure, cancellation, timeout or
request validation failure. Earlier plots remain available. A result arriving
after the experiment changes is discarded rather than applied to the new
configuration; completion requires a validated successful result for that
configuration.

Panel-submitted analysis jobs retain the experiment and analysis type captured
at submission. Switching tabs does not reinterpret their result, and changing
the experiment prevents an old completion from updating the live workspace.
Only a validated current completion supplies workflow and heatmap-selection
context. Malformed or failed jobs can be retried without reloading the Studio.

Panel jobs track their own busy state. Their completion does not release the
busy flag of a simulation or compiler request still running in the workspace.
It also cannot clear that request's error message. Panel failures and malformed
results remain visible in the panel's own job status independently.

A new catalogue-model co-simulation, or a change to its current input, withdraws the
prior model synthesis qualification and synthesis job handles immediately.
Compiled RTL and historical evidence bundles remain available; a new successful
parity report alone does not restore the old synthesis qualification. ODE
synthesis is unaffected by changes to this catalogue-parity input.

Resetting a catalogue model to its defaults also invalidates generated RTL and
downstream compiler evidence before starting the default simulation. A failed
simulation cannot make the previous parameter set's compiled output current.

Nullclines are solved over the area that the phase plane shows, when the latest
simulation belongs to the current experiment. Otherwise the existing fixed
domains are used (first variable −80…40, second −2…2, in their native units);
inspect whether these domains fit your model. The view fills every cell of the
solver's 60 × 60 grid through which a nullcline passes; the curve itself lies
somewhere within the cell. Current traces with missing, empty or non-finite
samples are rejected.
Historical plots remain visible but do not define a different experiment's grid.
The portrait, its spoken description and its table follow the solver's horizontal
and vertical variable order. After a different experiment replaces the trace,
choose **Nullclines** again to compute its contours. An undefined part of the
grid has no valid samples there. A valid field may also have no zero crossings.

Use **Save session** to keep a snapshot in this browser. Opening a saved
session runs its experiment again and clears the current server revision
and save receipt. A pending server save can still finish and appear in the
project list. Open that server project to continue its revision history.

All tabs of one browser share the saved sessions, and a change in one tab shows in
the others. Saving under a name that the list already holds replaces that session.
When two tabs save the same name at the same moment, Studio keeps both sessions and
shows the time of each. Deleting a session removes the one you see and no newer one.

Deleting a server project moves it to the recoverable list. After reloading
Studio, choose **Deleted**, then **restore** beside the project. Open the
restored revision to resume work. Both lists refresh together after a deletion
or restoration. Earlier refreshes cannot overwrite the updated lists.

If the project list or the list of deleted projects cannot be loaded, Studio
names it and gives the reason. The list on screen stays and may be out of date;
choose **Retry** in the notice to load it again. A project you have just saved
or branched is saved even then.

The project evidence button exports the revision on your save receipt, even
if another editor has saved a newer revision. Opening a project clears the
previous save receipt. A delayed save still appears in the project list
without replacing the workspace you opened.

For a specific snapshot, send `project_name` and a positive integer
`project_revision` to `POST /api/studio/evidence/bundle`. Omitting the
revision selects the latest save. An unknown revision returns HTTP 404.
For a replay of `/api/project/save`, the supplied `request_sha256` must
match the saved project digest or the server returns HTTP 409. No bundle
is created on a mismatch.

A record that cannot go into a bundle is refused with HTTP 422 before a job
starts. The answer says which record it is and why:

```json
{
  "detail": {
    "error": "evidence_record_refused",
    "reason": "Studio simulation payload requires run metadata.",
    "field": "simulation_results",
    "index": 1
  }
}
```

`field` is the field of the request and `index` the position in its list,
counted from 0. `index` is `null` for a field that holds no list. Records that
contradict each other, such as a restored checkpoint attached to a model of
another shape, are refused together: `field` and `index` are `null`, and the
reason names the records. A job that `job_ids` names more than once is refused in
the same way.

An earlier bundle can go into a new one. Its files keep their paths below
`evidence/jobs/{bundle job}/artifacts/`, so the action evidence of the first job
still stands below the identifier of that job.

Project, compile and synthesis export indicators require a bundle captured for
the current surface context, with matching bundle and job identifiers. Changing
that context withdraws completion without deleting the historical download.
Download errors belong to the latest request on their originating panel and
cannot overwrite a replacement bundle's diagnostics. An explicitly requested
historical download can still finish after a new bundle arrives, subject to the
same byte verification; it does not mark that new bundle complete.

Administrative exports do not qualify the experiment's export step. This local
context binding is not independent authentication of the server manifest.

Evidence artefact downloads require a unique declared path, valid byte size and
SHA-256 in the bundle metadata. The client checks the fetched bytes before
starting the browser save; missing metadata, truncation or digest mismatch is
reported on that export's slot and no file is saved. This checks byte integrity
against the received bundle metadata, not independent scientific authenticity.

Evidence exports use independent admin, project, compile and synthesis slots.
A rerun withdraws the previous bundle from that slot; duplicate pending exports
are refused, while different slots may run concurrently. A scoped response for
changed project/compiler/job context is discarded, including changes during
operator refresh. Admin exports are independent of the selected experiment.

Synchronous synthesis, multi-target, terminal and place-and-route API responses
include `studio_job_receipt` (`studio.job-receipt.v1`). It names the exact
completed job and its artefact paths, byte sizes and SHA-256 digests. This is
response metadata: it does not alter the stored result or its evidence digests.
The Studio validates this receipt and uses its exact job ID for synthesis
evidence export, independent of global job ordering or pagination. A missing,
malformed or wrong-artefact receipt leaves the result visible but cannot enable
an export under an inferred job ID. A completed process receipt can accompany a
failed synthesis report; it identifies evidence, not hardware success.

Single- and multi-target synthesis withdraw earlier results and export handles
on rerun. The request stays busy through operator refresh; responses for a
changed generated source, target or model parity prerequisite are discarded.
A failed or refused rerun cannot inherit an earlier successful synthesis.
These are UI lifecycle guarantees, not a substitute for synthesis evidence.

Changing compiler inputs invalidates both generated RTL producers (Verilog and
SystemVerilog), generated IR and its diagnostics. Starting a new generation
also withdraws the previous source, preventing old SV from overriding fresh
Verilog in synthesis. IR build remains busy through SV emission and publishes
the completed pair together; failed or obsolete emission does not restore an
earlier source. IR validation errors remain visible without emitting SV.

Verilog compilation and selected-model co-simulation reject duplicate starts
while busy and discard responses for changed request inputs. A new compile
withdraws its previous RTL/traceability and dependent evidence; a co-simulation
rerun withdraws its previous parity report. The identity uses the resolved
compiler request: changing stimulus current affects co-simulation, but not RTL
compilation. This does not by itself qualify a model for silicon.

Precision completion also includes the selected Q-format. Changing that format
withdraws precision completion and discards in-flight outcomes for the old
format, while preserving the previous plot. Format-independent analyses and
simulation results are unaffected by this setting.

Characterisation applies the same rule to WebSocket progress and completion.
If the socket cannot submit the experiment, Studio tries HTTP once. If the
connection drops after submission, the run may already have executed. Studio
reports the interruption. Select **Characterize** to start another run.
A completed result remains available if the connection later closes.
Both transports validate the result shape before accepting success.
Obsolete progress, results and failures are discarded when the experiment changes.
Starting a rerun withdraws completion without deleting the earlier plot.

Direct precision, comparison, nullcline and frequency-response requests follow
the same current-experiment rule. Starting another direct analysis while a
simulation or analysis is busy does not replace that run. Unsupported inputs
are reported as errors; old plots are retained without claiming the new request
succeeded. Errors arriving from a superseded experiment are discarded too.

## Operator Workbench

The first left-panel section is the operator workbench. It aggregates the live
workspace, selected design source, simulation run state, evidence health,
hardware path readiness, and evidence export state into six compact cards. The
cards reuse existing Studio state and `/api/studio/operator/status`; they do not
introduce a separate readiness authority. Actions route operators to the real
project, simulation, admin, compiler, synthesis, and evidence-bundle surfaces.

The workbench keeps the first screen operational:

- **Workspace** reports whether the current project is saved, plus the loaded
  server-project and local-session counts.
- **Design source** reports model or ODE mode and the loaded catalogue count.
- **Simulation** reports active progress or the latest path-free
  `studio.simulation-run.v2` state.
- **Evidence health** reports audit and capability posture from operator
  status without local paths or secrets.
- **Hardware path** reports compile and synthesis readiness from the guided
  flow and existing traceability/provenance state.
- **Export** targets the deepest available scoped evidence bundle: synthesis
  when a synthesis job exists, compile when compile traceability exists, and
  project evidence after the project is saved. When that scoped bundle already
  exists, the action opens the owning surface for artefact download instead of
  creating a duplicate bundle.

The next left-panel section is the Studio readiness panel. It derives from the
same `/api/studio/operator/status` payload and turns deployment profile, route
policy enforcement, identity mode, audit persistence, job-root configuration,
runtime ceilings, and capability health into explicit `ready`, `warning`, or
`blocked` rows. The panel is intentionally a UI projection rather than a second
preflight authority: promotion still uses `sc-neurocore studio-preflight`, while
the browser shows the same gaps early enough for a local operator to act on
them. The Admin Operator section renders the same readiness rows beside the raw
operator metrics.

Press `?` or `/` to open the keyboard shortcut guide while using the
workbench. Focus moves to **Close keyboard shortcuts**. Use that button or
press `Escape` to return to the control that had focus. An open dialogue
keeps its keyboard controls, so workbench shortcuts such as Space and the
number keys pause until the dialogue closes.
With focus on the workbench title, press a number from `1` to `5` to
show an available view in place of **Recordings**. For example, `1`
returns to Trace even when its tab was already selected.
Space starts one simulation per press. The workbench leaves Shift+Space,
Control, Alt and Command combinations, and text composition available to the
browser or focused control.

## Model Browser

Browse built-in neuron models by category, search by name, and run the model
scan workflow to classify firing patterns across the catalogue. The scan uses
the configured constant-current and duration pair as evidence input, caches
results by that pair only, and returns a path-free `studio.model-scan.v1`
metadata object. Because this preview scan still runs synchronously, the route
projects one simulation per catalogue model against the configured Studio
analysis budget before any scan work starts. After scanning, the browser shows
the evidence class, terminal status, model count, and shortened input/result
digests beside the pattern filters.

## Launch

```bash
pip install sc-neurocore[studio]
sc-neurocore studio                # http://127.0.0.1:8001
sc-neurocore studio --port 9000    # custom port
```

For development (hot reload):

```bash
# Terminal 1: backend
py -3.12 -c "from sc_neurocore.studio.app import create_app; import uvicorn; uvicorn.run(create_app(), host='127.0.0.1', port=8001)"

# Terminal 2: frontend (Vite dev server with HMR)
cd studio/frontend && npm run dev  # http://localhost:5173
```

## Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│                    Visual SNN Design Studio                       │
├──────────┬──────────┬──────────┬──────────┬──────────────────────┤
│ Equation │ Network  │ Training │ Compiler │ Synthesis            │
│ Editor   │ Canvas   │ Monitor  │ Inspector│ Dashboard            │
├──────────┴──────────┴──────────┴──────────┴──────────────────────┤
│              React + TypeScript + Zustand + React Flow            │
├──────────────────────────────────────────────────────────────────┤
│                    FastAPI Backend (Python)                       │
├──────────┬──────────┬──────────┬──────────┬──────────────────────┤
│ Models   │ PyTorch  │ equation │ Yosys    │ Project              │
│ neurons  │ training │ compiler │ nextpnr  │ save/load            │
├──────────┴──────────┴──────────┴──────────┴──────────────────────┤
│              SC-NeuroCore Python + Rust Engine                    │
└──────────────────────────────────────────────────────────────────┘
```

## Platform Contracts

The backend exposes typed platform contracts before UI panels call into
runtime features:

- `CapabilityRegistry` lists Studio capabilities, user-visible status,
  requirement health, evidence class, UI placement, and documentation path.
- `/api/studio/capabilities` and `/api/studio/capabilities/{capability_id}`
  return non-secret capability health payloads for the frontend shell.
- The frontend shell loads the capability registry during startup, surfaces
  aggregate capability health in the header, lists each capability with status,
  evidence, missing requirements, and documentation links, and disables
  registered panels and matching toolbar/keyboard activation paths when backend
  or external-tool requirements are unavailable.
- The default registry covers the stateful Studio panel families: simulation
  workbench, analysis suite, compiler inspector, synthesis dashboard, training
  monitor, network canvas, project workspace, and export tools. Missing
  registry entries fail closed in the frontend shell.
- `PolicyGateway` is the fail-closed route authorisation contract used for
  protected Studio API surfaces. Public routes may run without a principal;
  authenticated and admin routes require an explicit policy and emit audit
  decisions.
- Policy implementation ownership is split by responsibility: immutable public
  contracts, tamper-evident audit persistence and integrity, authorisation,
  and the platform/discovery/compute/workspace route catalogues are independent
  modules. `sc_neurocore.studio.platform.policy` remains the stable historical
  import and pickle facade for callers.
- Runtime route-policy enforcement is opt-in for the development preview via
  `SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES=true`. When enabled, protected
  HTTP routes and `/ws/progress` require an authenticated principal.
  Development builds may still use `X-Studio-Principal` plus comma-separated
  `X-Studio-Roles`; production deployments should set
  `SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL=false`.
- Durable service-account identity is configured with
  `SC_NEUROCORE_STUDIO_IDENTITY_FILE`. The file uses
  `sc-neurocore.studio.identity.v1`, stores SHA-256 bearer-token hashes rather
  than raw tokens, grants explicit roles, and can include UTC expiry timestamps.
  Requests authenticate with `Authorization: Bearer <token>`; invalid,
  disabled, or expired tokens fail closed and emit distinct audit reasons.
- The same identity file can include persistent `browser_users` with
  PBKDF2-HMAC-SHA256 password verifiers, explicit roles, active state, and
  optional UTC expiry timestamps. Browser users authenticate through
  `POST /api/studio/auth/login`, which returns an expiring bearer token for
  `Authorization: Bearer <token>` requests. Studio does not set browser auth
  cookies in this mode, so cookie CSRF tokens are not part of the current
  contract; deployments should protect the browser against script injection
  and transport the bearer token only over HTTPS or loopback-local channels.
- Browser bearer sessions are server-side and expire after
  `SC_NEUROCORE_STUDIO_BROWSER_SESSION_TTL_SECONDS`, defaulting to 12 hours.
  `/api/studio/auth/session` returns the current principal without token
  material, and `POST /api/studio/auth/logout` revokes the presented session.
- Each process admits up to 1,024 live browser sessions
  (`SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS`) and up to 16 per principal
  (`SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL`). Both counts
  must be positive integers. The second cannot exceed the first. At the
  personal limit a new sign-in ends that principal's oldest session. If the
  process is full and no such replacement applies, the login returns
  `503 browser_session_capacity` with a `Retry-After` delay in seconds.
  Studio records the refusal in the audit log. Existing sessions of other
  accounts keep their places. If the audit write fails during replacement,
  both the oldest session and its replacement end.
- Browser login attempts are guarded by an in-memory, per-username lockout
  policy. Defaults allow five invalid password attempts within five minutes
  and then return `429 browser_login_throttled` with a `Retry-After` header for
  a 15-minute cooldown. Tune the policy with
  `SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_FAILURES`,
  `SC_NEUROCORE_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS`, and
  `SC_NEUROCORE_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS`. Throttle denials emit
  `studio.auth.login` audit rows without password material. The Admin panel
  Operator section reports the active lockout threshold, failure window,
  cooldown, active throttle-bucket count, locked-bucket count, and maximum
  retry interval from `/api/studio/operator/status` without exposing usernames
  or password material.
- First-deployment service-account identity files are created offline with
  `sc-neurocore studio-bootstrap-admin --identity-file <path>`. The command
  writes only the SHA-256 token hash to disk, returns the bearer token once to
  the operator, refuses to overwrite existing files unless `--allow-overwrite`
  is supplied, and applies owner-only file permissions where the host platform
  supports POSIX modes.
- Persistent browser users are added offline with
  `sc-neurocore studio-add-browser-user --identity-file <path> --username <name>
  --principal-id <principal> --role <role> --password-stdin`. The command reads
  the password from standard input, writes only the PBKDF2-HMAC-SHA256 verifier
  to the same identity file, preserves existing service accounts, and returns a
  password-free JSON summary.
- `/api/studio/identity/service-accounts` returns an admin-only, token-free
  service-account inventory for the configured persistent identity file.
  `/api/studio/identity/service-accounts/{principal_id}` returns one account,
  and `PATCH /api/studio/identity/service-accounts/{principal_id}` updates
  roles, active state, and optional UTC expiry while preserving the stored
  bearer-token hash. A request without `expires_at_utc` leaves the stored expiry
  as it is; `null` removes it. The backend reloads the identity authenticator after a
  successful update, so role changes apply without a Studio restart. Updates
  fail with `409` if they would remove the final active unexpired
  `studio.admin` principal.
- `/api/studio/projects/owners` and `POST /api/studio/projects/{name}/owner` let an
  administrator see who owns each stored project and
  [give one to an account](workspaces.md#who-owns-a-project), for example after an
  upgrade from a version that recorded no owners.
- The Admin panel includes an Identity section backed by the same endpoints.
  It displays principal IDs, active state, expiry, and role lists without
  exposing token hashes or local identity-file paths. Role changes emit both
  the route-policy audit decision and a dedicated
  `studio.identity.service_account.update` audit event.
- The Admin panel Audit section summarises exported `studio.auth.*` browser
  authentication rows and `studio.identity.*` lifecycle rows separately. It
  shows total, allowed, denied, and latest action labels for each class so
  login/session/logout activity and account/password-rotation activity can be
  checked without exposing secret material.
- The Admin panel reads `unknown` for every audit, job, and capability figure
  the service has not been asked for, so an unasked service is not taken for a
  healthy one. **Status** tells the audit log's health, **Export** its counts
  and latest actions, and the job section's **Status** the queue's figures.
  Each answer replaces what the panel and the Readiness section showed of that
  part before, also when it came with the operator status.
- The Admin panel Jobs section shows how many jobs run, wait, completed, failed,
  timed out, were interrupted or have an unknown outcome, how many submissions a
  full queue refused, and how many purges are unfinished. Below the figures it
  names each job whose worker was left running, and what the service decided at
  its start about each job it found unfinished, with the reason. Its health reads
  `attention` while a failed, timed-out, interrupted or unknown job is recorded, a
  worker was left running, or a purge is unfinished. The Readiness section asks
  for the most pressing of these; a failed job, which has ended and says why, is
  left to the job list. [Recovery on startup](job-ledger.md#recovery-on-startup)
  explains `interrupted` and `unknown`.
- The Admin panel Audit archive section archives quarantined audit rows and
  purges old archives. A purge cannot be undone, so it takes only what a
  reviewed plan names. **Review** asks how many of the newest archives to keep
  and lists the five newest together with every archive a purge would take.
  **Purge** is closed while the field holds another number than the plan, and a
  new archive withdraws the plan until the next review.
- `/api/studio/identity/browser-users` returns an admin-only, password-free
  browser-user inventory for the same identity file. The payload includes
  usernames, principal IDs, roles, active state, and expiry only.
  `POST /api/studio/identity/browser-users` creates a new browser user,
  stores only a PBKDF2-HMAC-SHA256 verifier for the supplied password,
  reloads authentication immediately, and emits
  `studio.identity.browser_user.create` without password material. Duplicate
  usernames fail closed with `409`.
  `/api/studio/identity/browser-users/{username}` returns one password-free
  browser-user record, and `PATCH /api/studio/identity/browser-users/{username}`
  updates roles, active state, and optional UTC expiry while preserving the
  stored password verifier. The expiry follows the same rule: left out, it
  stays; `null` removes it. The backend reloads the identity authenticator
  after a successful update, so disabling a browser user or changing roles
  applies without a Studio restart. The same last-admin guard prevents
  browser-user changes that would remove the final active admin path. The Admin
  panel exposes create, lifecycle, and secret-rotation controls without
  returning password verifier material.
  `PATCH` replaces the expiry with the value it is sent, and `null` means that
  the account never ends. The panel offers no expiry of its own: it sends back
  the one that the account has.
- Identity mutations retain deliberate validation messages with `422` and
  use `Studio identity request could not be validated.` for unexpected
  validation faults. Unicode usernames and passwords are supported. Expiry
  timestamps require a timezone and a representable UTC date within years
  1–9999; validation refusals leave identity records unchanged. See
  [Admin identity & audit access](admin-identity.md).
- Admins rotate a browser user's password with
  `POST /api/studio/identity/browser-users/{username}/password`. The request
  writes a fresh PBKDF2-HMAC-SHA256 verifier, preserves password-free user
  metadata, reloads authentication immediately, clears that user's login
  throttle bucket, revokes active browser sessions for the user's principal,
  and emits `studio.identity.browser_user.password.rotate` without password
  material. The Admin panel exposes this as a per-user secret-rotation control.
- Policy decisions can be persisted to an append-only JSONL audit log by
  setting `SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH` to a file path in a folder that
  Studio may write to: the lock that keeps two processes apart lies beside the
  log. Each `studio.audit.v1` line records the UTC timestamp, policy action,
  route template, principal identifier when present, request correlation ID
  when available, allow/deny decision, decision reason, previous event hash,
  and a SHA-256 event hash over the canonical row content.
- If a protected route cannot append its required audit event, Studio returns
  `503 audit_append_failed` instead of executing the operation without audit
  evidence. `/api/studio/audit/status` reports a path-free audit sink status
  for operator dashboards.
- `/api/studio/audit/export` returns a bounded, path-free JSON export of recent
  persisted audit events. The route is classified as admin-only by the Studio
  policy registry and records its own audit decision when policy enforcement is
  enabled.
- `/api/studio/jobs/status` reports path-free local worker health for operator
  dashboards. Deployments can set `SC_NEUROCORE_STUDIO_JOB_ROOT` for persistent
  per-job working directories and `SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS` for
  the default cooperative timeout. `SC_NEUROCORE_STUDIO_JOB_END_SECONDS` (27 by
  default) is what a waiting request allows for stopping the worker and
  recording the end of the job. Set
  `SC_NEUROCORE_STUDIO_JOB_MAX_ARTIFACT_BYTES` to cap each worker artefact.
  External EDA child processes also receive host-supported CPU and memory
  ceilings from `SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS` and
  `SC_NEUROCORE_STUDIO_EDA_PROCESS_MEMORY_BYTES`, and nine tenths of the job's
  timeout as the time they share. The local worker manager
  tracks allowed job kinds, active/completed/failed/timed-out counts,
  aggregate thread/process execution-model counts, and one resource profile per
  allowed job kind. Each profile records default timeout, per-artefact size
  ceiling, and supported execution models without exposing host filesystem
  paths. Job list and detail payloads also label each job as `thread` or
  `process`, allowing operators to verify isolation coverage without reading
  local worker directories.
- Catalogue models with configurable buffers are checked before construction.
  Each Studio run admits up to 2,000,000 retained buffer elements per model.
  For a network, the same limit applies across its populations, weighted by
  their neuron counts. The count includes internal buffers and dense kernels.
  This is a constructor limit and is separate from the integration and trace
  budgets. Reduce the buffer dimensions or the population count if a graph
  is refused.
- Synchronous analysis endpoints (simulation, f-I curve, bifurcation,
  sensitivity, frequency response, heatmap, nullclines, precision,
  characterisation, multi-simulate, compare) run inside the request worker. A fail-closed
  synchronous analysis budget projects each request's integration cost
  (``simulation_count * ceil(duration / dt)`` for simulation-backed routes,
  or nullcline grid points for `/api/nullclines`) and rejects an over-budget
  request with HTTP 422 before any work runs, keeping the worker responsive.
  The budget has three ceilings, configurable through
  `SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION`,
  `SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS`, and
  `SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS`. The 422 detail is
  path-free and reports the violated `limit`, the `projected` cost, and the
  `allowed` ceiling so callers can shorten the duration, coarsen the timestep,
  or reduce the sweep, grid, or parameter count. A non-positive timestep is
  rejected with the same contract instead of failing deeper in the engine. The
  operator status `resource_limits` payload echoes the three ceilings.
- `/api/training/start` now uses the process-backed local worker manager for
  bounded training execution, while `/api/training/stop`,
  `/api/training/status/{job_id}`, and `/api/training/stream/{job_id}` keep the
  parent-process control and observation surface for the Training Monitor.
  Process workers append live `config`, `epoch`, and terminal rows to
  `training/events.jsonl`; the parent SSE stream tails that path-confined
  event log before the worker registers it. When a training worker records
  its outcome, it writes `training/status.json` and `training/evidence.json`.
  A failed worker can leave these files in its sandbox without registering
  them for download. Check `artifacts` in `/api/training/jobs` or
  `/api/training/status/{job_id}` for the registered files. The list stays
  null until the supervisor records the outcome. An empty list means the
  job ended without any registered files. The evidence manifest uses
  `studio.action-evidence.v1` and records terminal status, action kind, replay
  route, job ID, evidence classification, status payload SHA-256, and status
  artefact metadata without local paths or secret material. Once the verified
  evidence artefact is declared by the worker record,
  `/api/training/status/{job_id}` includes a path-free
  `studio.training.evidence-summary.v1` operator summary with the action kind,
  classification, replay route, evidence artefact digest, and result artefact
  metadata.
- `/api/training/checkpoint/{job_id}` exports a portable
  `studio.training.checkpoint.v1` JSON checkpoint for the selected Training
  Monitor job. Export and import validate embedded
  `studio.training.evidence-summary.v1` metadata as verified `training`
  evidence before digesting or accepting a checkpoint.
  `/api/training/checkpoint/import` validates checkpoint and config digests
  before returning the restored training config. The Training Monitor UI
  exposes matching import/export controls. Completed worker-backed
  training jobs also publish `training/model_state.pt` plus
  `training/model_state.json` metadata using
  `studio.training.weight-checkpoint.v1`; checkpoint JSON may reference that
  metadata, while raw tensors remain behind authenticated job artefact
  downloads.
- `/api/compile`, `/api/synth/run`, `/api/synth/multi-target`,
  `/api/synth/pnr`, and `/api/pipeline/run` execute through the same bounded
  local worker manager while preserving their synchronous response payloads.
  The Admin queue records `studio-compiler`, `studio-synthesis`, `studio-pnr`,
  and `studio-pipeline` owners with path-free result artefacts under
  `compiler/`, `synthesis/`, and `pipeline/`.
- `/api/compile` responses include `studio.compile-traceability.v1` metadata
  with the source equation payload, RTL module metadata, source and RTL
  SHA-256 digests, `evidence_classification: "compile"`, and completed
  terminal status without host-local paths. Compile traceability validates that
  class and status through the shared Studio evidence-classification contract
  before returning public metadata.
- The frequency response reports phase relative to the signed current's
  maximum. It requires a whole drive cycle and strictly more than two samples
  per period on the effective simulation clock. Each point identifies an
  incomplete cycle, an undersampled drive, silence, unresolved phase, or a
  measured phase. Gain uses the absolute modulation amplitude. A phase
  measurement carries its half-step angular resolution, and the estimator
  leaves phase empty below 0.01 vector strength. The frequency-response tab
  exports these values and the phase reference as JSON or CSV. Stochastic
  sweeps restart each measured frequency with the same resolved seed.
  The JSON export records it under `randomness.seed`. Set that seed and
  select **replay** to repeat the sweep. Files exported before 2026-12-03
  carry no phase reference; their phase lags were measured from the
  positive sine peak.
- `/api/compare`, `/api/fi-curve`, `/api/bifurcation`, `/api/sensitivity`,
  `/api/heatmap`, `/api/freq-response`, `/api/precision`, `/api/nullclines`,
  and `/api/characterize` responses include `studio.analysis-result.v1`
  metadata with the analysis type, evidence classification, terminal status,
  source, input and result SHA-256 digests, and output keys without host-local
  paths. `/api/multi-simulate` attaches `studio.simulation-run.v2` metadata to
  each overlaid result, matching `/api/simulate`.
  Studio plot panels surface those class/source/status/digest labels beside
  analysis views, and the trace view surfaces the same labels from
  `studio.simulation-run.v2` metadata. v2 adds the custody fields `raw_sha256`
  and `state_custody_complete`; `studio.simulation-run.v1` is still accepted
  wherever a saved workspace or an older export carries it, and its absence of
  those fields is what marks a run whose custody was never established.
  Simulation, analysis, synthesis provenance, and Training Monitor evidence
  serialisers validate their evidence class and terminal status through the
  shared Studio evidence-classification contract before returning public
  metadata, so malformed workflow metadata fails closed before export.
- `/api/models/scan` returns a `studio.model-scan.v1` envelope. The payload
  contains classified model behaviours plus scan metadata with the configured
  current, duration, model count, pattern counts, `analysis` evidence
  classification, completed terminal status, and input/result SHA-256 digests.
  The route is bounded by the same synchronous analysis budget as sweeps, using
  each model's capped sample count, integrator substeps and state width.
  A refusal directs the caller to `POST /api/models/scan/jobs`. The Model
  Browser renders those labels after a scan completes, so the operator can
  distinguish a cached scan from an unclassified model list. For asynchronous
  scans the browser checks the model list against the summary before showing
  classifications. If the scan reads **invalid**, see the
  [catalogue scan checks](job-ledger.md#catalogue-scan-checks).
- Those worker-backed compile, synthesis, PnR, and pipeline routes also write
  `studio.action-evidence.v1` manifests beside the result artefacts. These
  manifests record action kind, replay route, job ID, evidence classification,
  result payload SHA-256, and result artefact metadata without local paths or
  secret material. The writer validates controlled action classes, terminal
  statuses, and replay routes, and rejects non-portable result JSON before
  hashing. Evidence bundle export validates selected job evidence artefacts
  (`evidence.json` and `*-evidence.json`) against this contract and marks them
  as `action_evidence` entries in the bundle manifest.
- Studio evidence classifications are a shared backend contract, not free-form
  labels. Current accepted classes are `analysis`, `compile`, `default_flow`,
  `local_regression`, `project_workspace`, `release_benchmark`, `simulation`,
  `synthesis`, and `training`. Terminal evidence statuses are `completed`,
  `failed`, `cancelled`, and `timed_out`. Bundle writers, action-evidence
  writers, and manifest validators reject unknown classes or non-terminal
  statuses before persisting evidence. Evidence bundle summaries include the
  known classification and terminal-status vocabularies for Admin/UI consumers,
  so client code can render available classes without hard-coded duplicate
  lists.
- Studio job sandbox ownership is split by responsibility across immutable
  contracts, confined path resolution, task context I/O, thread supervision,
  process protocol and control, record/artefact access, and the public manager.
  `sc_neurocore.studio.platform.jobs` remains the stable historical import and
  pickle facade, while implementation modules form an acyclic runtime graph.
- Training Monitor ownership is split behind the stable
  `sc_neurocore.studio.training` facade into PyTorch execution, parent-process
  control, weight-attach orchestration, and portable event codecs. The service
  remains Python/PyTorch-only; no Rust, Julia, Go, or Mojo training-service
  backend is wired or claimed.
- `GET /api/analysis/jobs/{job_id}` and `GET /api/models/scan/jobs/{job_id}`
  return a job to the signed-in person who submitted it, and the same address
  with `/cancel` (`POST`) ends it. A job of another person, a job of another kind and an
  unknown job all answer 404. The receipt of a submission names the address in
  `status_route`.
- `/api/studio/jobs` and `/api/studio/jobs/{job_id}` return admin-only,
  path-free job records for the Admin panel queue view. Records include job
  status, owner, request ID, timestamps, result metadata, and artefact
  manifests, but never host filesystem paths. The Admin queue view surfaces the
  declared artefact paths, counts evidence manifest artefacts (`evidence.json`
  and `*-evidence.json`), and lets an operator add a job ID directly to the
  evidence bundle export form.
- `/api/studio/jobs/{job_id}/artifacts/{artifact_path}` downloads declared job
  artefacts for administrators. The server resolves artefacts through the job
  manifest only, revalidates size and SHA-256 before serving, and returns
  generic errors if the artefact is missing or fails integrity checks.
- `/api/training/checkpoint/import` returns a path-free
  `studio.training.weight-restore-plan.v1` object when an imported checkpoint
  carries validated Training Monitor weight metadata. The plan points clients to
  the authenticated job artefact route and preserves the expected artefact
  hashes instead of moving raw model weights through checkpoint JSON.
- `/api/studio/training/weight-restore` is an admin-only endpoint that rebuilds
  the canonical restore plan from a completed training job's stored checkpoint
  metadata, fetches the integrity-checked weight and metadata artefacts, and runs
  the untrusted PyTorch deserialisation inside a bounded `studio-training-restore`
  worker job. The worker loads the weights through a `weights_only=True`
  state-dictionary loader and writes a path-free
  `studio.training.weight-restore.v1` evidence artefact holding only the verified
  digests, parameter count, and loaded-key total; the tensors never reach the API
  response.
- `/api/studio/training/weight-restore/attach` is an admin-only endpoint that
  warm-starts a new bounded training job seeded with the verified weights of a
  completed source job. The integrity-checked weight artefacts are delivered to
  the worker as confined seed inputs through the reserved seed-input channel, and
  a strict `load_state_dict` at the epoch-zero checkpoint boundary fails closed on
  an architecture mismatch before training begins. The worker writes a path-free
  `studio.training.weight-restore-attach.v1` evidence artefact recording the
  verified digests, resolved target architecture, and the architecture
  fingerprint that gated compatibility.
- `/api/studio/training/weight-restore/attach/live` is an admin-only endpoint
  that delivers the verified weights of a completed source job to a running
  process-backed target training job through the confined control channel — a
  reserved control directory in the job sandbox that the worker polls at each
  epoch boundary. Thread-backed targets and workers that stop during delivery
  fail closed with the existing conflict contract. The worker verifies and
  loads the weights with a strict `load_state_dict` at the next boundary and
  writes a `studio.training.weight-restore-attach.v1` (`mode: live`) evidence
  artefact. An incompatible or malformed attach is rejected without
  interrupting the running job, so a bad live attach can never crash an
  in-flight training run.
- `/api/studio/evidence/bundle` creates an admin-only evidence export as a
  bounded `studio-evidence` worker job. The request can name one saved project,
  selected `studio.simulation-run.v2` (or older v1) simulation responses, selected
  `studio.analysis-result.v1` analysis responses, selected `studio.model-scan.v1`
  model-scan responses classified as analysis evidence, selected default-flow run
  and attestation responses classified as `default_flow` evidence, selected
  job IDs, bounded audit export length, and
  command replay metadata. A `project_name` selects the latest revision.
  The resulting
  `studio.evidence-bundle.v1` manifest, validated `project_workspace` project
  payload, simulation result payloads, analysis result payloads,
  model-scan result payloads, default-flow run/attestation payloads,
  job records, copied verified job artefacts, audit excerpt, and replay
  metadata are all written as job artefacts under `evidence/`. Simulation
  payloads are stored under `evidence/simulations/`; analysis payloads are
  stored under `evidence/analyses/`; model-scan payloads are stored under
  `evidence/model-scans/`; weight-restore payloads classified as training
  evidence are stored under `evidence/training-weight-restores/`; weight-restore
  attach payloads are stored under `evidence/training-weight-restore-attaches/`;
  default-flow
  payloads are stored under
  `evidence/default-flows/`. Selected job action-evidence artefacts are copied
  under `evidence/jobs/{job_id}/artifacts/` and classified as `action_evidence`
  only after `studio.action-evidence.v1` validation. The response and manifest
  are path-free and omit bearer tokens, token hashes, password material, and
  local filesystem paths. Both surfaces include a summary with artefact-path
  count, manifest-entry count, entry-type counts, evidence classification
  counts for validated project-workspace, simulation, analysis, and
  action-evidence entries, and selected source-job counts by kind and owner.
- The Admin panel surfaces that evidence route as an operator workflow with
  project, simulation JSON, analysis JSON, default-flow run JSON,
  default-flow attestation JSON, job ID, audit, and replay metadata fields.
  A JSON field takes one record or a list of them. When one cannot be read, the
  panel names it and sends nothing, so no bundle lacks a record without notice.
  A bundle holds a replay record only when a replay field was filled in, and
  the record holds just the fields that were.
  Operators can seed the job ID field from recent job rows, using the displayed
  artefact and evidence-manifest counts before exporting. After export it
  refreshes the job queue and displays the bundle ID, evidence job ID, artefact
  count, manifest entry count, entry-type summary, evidence-class summary, and
  selected source-job summary. The panel also lists manifest entries with
  entry type, evidence classification, source, and artefact or replay detail
  before the downloadable file rows. Bundle artefact rows show path, size, and
  SHA-256 labels and download through the authenticated job artefact endpoint,
  so bearer-session operators do not need unauthenticated direct links.
- New backend workflows can use `StudioJobManager.submit_process_task(...)` for
  process-backed execution. The task is an importable `module:function` that
  receives a `StudioJobContext` plus a JSON payload and returns a JSON result.
  It shares the same artefact manifest contract as thread-backed jobs, while
  timeout and cancellation terminate the worker process. `/api/training/start`,
  `/api/compile`, `/api/synth/run`, `/api/synth/multi-target`,
  `/api/synth/pnr`, and `/api/pipeline/run` use this path for training,
  ODE-to-RTL compilation, synthesis, PnR, target comparison, and
  graph-to-synthesis execution while preserving their response contracts,
  writing the same `studio.action-evidence.v1` artefacts, and reporting
  `execution_model: "process"` in job rows. Existing Studio route closures
  remain compatible with the thread-backed path during migration.
- `/api/studio/operator/status` is an admin-classified aggregate for the
  Studio control plane. It combines deployment profile, route-policy
  enforcement, route inventory counts, protected-route audit coverage,
  identity mode, audit health, job-worker health, job resource profiles,
  browser-login lockout aggregates, and capability counts into one path-free
  payload for the Admin panel. It also reports path-free worker and EDA process
  resource ceilings so operators can verify runtime bounds without reading
  environment files.
- The browser readiness panel derives its promotion rows from the same
  operator-status payload. It highlights disabled route-policy enforcement,
  header-principal fallback, memory-only audit sinks, missing job roots,
  incomplete runtime ceilings, unhealthy jobs, and unavailable capabilities as
  visible operator actions, but it does not replace the fail-closed
  `studio-preflight` gate used for deployment promotion.
- Deployments can set `SC_NEUROCORE_STUDIO_AUDIT_ROTATION_BYTES` to rotate the
  active JSONL audit file before the next append once it reaches the configured
  byte limit. `SC_NEUROCORE_STUDIO_AUDIT_RETAINED_FILES` controls how many
  rotated files are retained; the default is `5`.
- Audit status performs path-free storage preflight checks and reports stable
  operator error codes such as `AuditPathIsDirectory`,
  `AuditParentIsNotDirectory` and `AuditLastRowUnreadable` instead of exposing
  local filesystem paths. The administration shows a sentence for each of them,
  and names an error of the operating system by its class.
- `RoutePolicyRegistry` records the expected policy for each platform API route
  and lets startup or test code detect unclassified Studio endpoints before
  they become accidental public surfaces. The default registry classifies the
  current `/api/*` and `/ws/*` Studio surface, including stateful simulation,
  training, project, synthesis, and WebSocket progress routes. The progress
  WebSocket uses `Authorization: Bearer <token>` for non-browser clients and
  the `studio-auth, studio-bearer.<token>` WebSocket subprotocol pair for the
  browser frontend when route-policy enforcement is enabled.
- `StudioRuntimeSettings` owns deployment-sensitive backend settings. CORS
  defaults are loopback-only for the packaged backend and Vite development
  server; production deployments must set `SC_NEUROCORE_STUDIO_CORS_ORIGINS`
  to a comma-separated allow-list instead of using wildcard origins.
- `SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE=production` is a fail-closed profile:
  route-policy enforcement must be enabled, development header principals must
  be disabled, identity, audit log, and job-root paths must be configured, and
  EDA process CPU and memory ceilings must be set before the backend can start.
  Both the `lab` and `server` deployment-profile packages provide bounded EDA
  ceilings; `local` development keeps the bounded defaults.
- `sc-neurocore studio-deployment-profile --studio-profile local|lab|server`
  emits a `studio.deployment-profile.v1` package for the supported operating
  contexts. `local` is loopback-only development use. `lab` and `server` are
  production-profile packages with route-policy enforcement, disabled header
  principals, durable identity/audit/job-root placeholders, explicit host and
  origin allow-lists, preflight command, launch command, saved project
  workspace, and backup items. The command can emit JSON or shell `export`
  lines and does not include secrets, token hashes, password material, or
  host-local paths.
- `sc-neurocore studio-backup-plan` emits a `studio.backup-plan.v1` backup and
  restore manifest for identity, audit, job, and saved-project state. Default
  output is path-free and suitable for deployment logs; use
  `--include-local-paths` only for internal host-local handoffs.
- `sc-neurocore studio-preflight` runs the Studio release-readiness gate from
  the current environment and emits a `studio.preflight.v1` JSON report. The
  report exits non-zero on any failed check and verifies runtime settings,
  route-policy enforcement, disabled header-principal fallback, required admin
  route policies, at least one active unexpired `studio.admin` identity,
  audit-log readiness, job-root readiness, and bounded EDA process and job
  artefact resource limits. The `resource_limits` check surfaces the configured
  EDA CPU and memory ceilings and the per-job artefact byte limit; it reports a
  non-blocking `warn` status when the ceilings cannot be enforced on the host
  (non-POSIX) rather than failing the gate. The required admin route set
  covers identity list/detail/update, browser-user create/update, and password
  rotation routes, job record and artefact access, and evidence bundle export
  in addition to operator/audit/synthesis checks. Its payload contains stable
  check IDs, booleans, counts, and path-free remediation steps; it does not
  expose local paths, bearer tokens, token hashes, passwords, or password
  verifiers.
- Studio rejects requests whose `Host` header is outside the configured
  allow-list. Packaged defaults accept only loopback hosts; deployments set
  `SC_NEUROCORE_STUDIO_ALLOWED_HOSTS` to a comma-separated host allow-list and
  wildcard hosts are rejected.
- Studio rejects HTTP requests with a declared body larger than the configured
  limit before route handlers run. The default is 1 MiB; deployments can set
  `SC_NEUROCORE_STUDIO_MAX_REQUEST_BODY_BYTES` to a positive integer.
- Studio WebSocket handshakes enforce an explicit `Origin` allow-list before
  accepting progress streams. By default this allow-list follows the HTTP CORS
  origins; deployments can set
  `SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS` to a comma-separated list.
- The backend adds default HTTP hardening headers to API responses:
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and
  `X-Frame-Options: DENY`.
- Every HTTP response carries an `X-Request-ID` correlation header. Valid
  inbound request IDs are preserved; malformed values are replaced with a
  server-generated UUID.

The policy gateway is intentionally a platform contract first. Existing public
health and capability routes stay backward compatible while protected route
integration is added panel by panel.

## Development Gate

Studio changes are shipped as complete slices. Each backend slice updates
strict typing, public-symbol docstrings, module-specific tests, focused coverage
for new modules, and documentation in the same change. Generic coverage-fill
tests are not accepted.

**The docstring requirement holds in every language, and each language is held
to it by the strictest standard tool for that language, not by anything written
here.**

| Language | Tool | Scope |
|---|---|---|
| Python | ruff `D` rules, numpy convention | the audited file list in `docs/docstring_policy.toml`, which grows package by package until `D` can be promoted to the global select |
| TypeScript | `eslint` with `typescript-eslint` at strict-type-checked and `eslint-plugin-jsdoc` | the audited file list in `studio/frontend/eslint.config.js`, run with `npm run lint` |

Both lists are incremental by design and for the same reason: a file joins when
its whole surface has been documented and made safe to enforce, and the test
then stops it regressing. Neither list pretends the legacy tree is clean —
`eslint.config.js` records what is still outside its scope, and the next
strictness step with what it would cost, so the remaining work is readable
rather than implied. **A new file is expected to join the list**, which is how
new code is documented by default instead of adding to the backlog.

## Panels

### Equation Editor & Model Browser

Browse <!-- count:studio_catalogue_models -->185<!-- /count --> catalogue models by category (integrate-and-fire, biophysical,
stochastic, hardware emulators, AI-optimised). Select a model and
adjust parameters with sliders — the trace view updates live.

Switch to ODE mode to write custom equations with syntax highlighting:

```text
dv/dt = -(v - E_L) / tau_m + I / C
```

The Monaco editor provides SC-NeuroCore-specific syntax highlighting:

- **Blue bold:** ODE derivatives (`dv/dt`, `dw/dt`)
- **Teal:** parameters (`E_L`, `tau_m`, `g_Na`, `V_threshold`)
- **Light blue:** state variables (`v`, `w`, `m`, `h`, `n`)
- **Yellow:** functions (`exp`, `sqrt`, `tanh`)
- **Purple:** directives (`threshold`, `reset`)
- **Green:** comments (`# ...`)

### Views

The view switcher under the header groups every view by what it is for. Only
the selected view is in the Tab order; the arrow keys, Home and End move
between views, and a view that cannot run in this deployment is shown
disabled with the reason as its tooltip. The action that computes a view
(for example **Characterize** or **Measure frequency response**) sits in the
action row above it and opens its view when it finishes.
A view that has no result yet says so, names what produces it and, where one
action does, offers it as a button; it does not show the voltage trace in its
place.

| Group | View | Description |
|-------|------|-------------|
| Neuron | Trace | Membrane voltage + spike raster + current protocol |
| Neuron | Phase plane | Phase portrait with nullclines (shown when the run has two or more state variables) |
| Neuron | ISI | Inter-spike interval histogram (shown when the run produced one) |
| Neuron | f-I curve | Firing rate vs. injected current curve |
| Neuron | Bifurcation | Parameter sweep → attractor diagram (choose **Sweep X**) |
| Neuron | 2-D sweep | Two-parameter sweep → firing rate heatmap (choose **Sweep X** and **Sweep Y**) |
| Neuron | Sensitivity | One-at-a-time parameter sensitivity |
| Neuron | STA | Spike-triggered average |
| Neuron | Frequency response | Gain and phase lag under `bias · (1 + depth · sin 2πft)` (Bode plot) |
| Neuron | Characterization | One-click dashboard: pattern + f-I + sensitivities (catalogue models) |
| Neuron | Multi-model | Overlay up to 4 models for comparison |
| Neuron | A/B compare | Side-by-side model comparison |
| Network | E-I network | Balanced excitatory-inhibitory network raster + rates |
| Network | Synaptic delays | DCLS-max learnable-delay tent kernel and backend parity |
| Network | Network canvas | Network graph editor |
| Code and hardware | Python code | Python script generator + clipboard one-liner |
| Code and hardware | Fixed-point precision | Compare float64 with the selected fixed-point kernel (equations) |
| Code and hardware | IR | SC Intermediate Representation viewer (equations) |
| Code and hardware | RTL | Equation → Verilog compiler output |
| Code and hardware | FPGA synthesis | Synthesis resource bars |
| Research | Candidate model | Import, edit and validate a candidate model |
| Research | Fitting | Parameter fitting with held-out validation |
| Research | Training | Live training monitor |
| Research | Review | Comments bound to a saved project revision |
| Operator | Admin | Operator status, identity and audit |

#### E-I network model

Open **Network → E-I network** and choose **Run E-I network**. You can run
the network before simulating an individual neuron. The plot shows spikes
above the population rate curves. **Data table** lists the number of neurons
and the mean rate in hertz for each population.

The **E-I network** view runs a Brunel (2000) style network of leaky
integrate-and-fire neurons (τm = 20 ms, rest and reset −65 mV, threshold
−50 mV, 2 ms refractory period) with random connections of probability
`p conn`. Synapses are delta synapses: a presynaptic spike moves the
postsynaptic membrane by its weight in millivolts one step later. The weights
are named post-pre: **w I→E** is the inhibitory-to-excitatory weight
(`w_ei` in the API) and **w E→I** the excitatory-to-inhibitory one (`w_ie`).
Every neuron also receives 800 independent excitatory Poisson inputs of
0.1 mV, each at **ext rate**; that drive alone reaches threshold at about
9.4 Hz per input. With the defaults (12 Hz, weights 0.1/0.4 mV, g = 4) the
network fires at about 31 Hz and its recurrent excitation and inhibition
cancel on average. The Rust engine and the NumPy fallback run the same model
on complete decimal timesteps, up to 50,000 per run.

### Data Export

| Format | Contents | Use Case |
|--------|----------|----------|
| SVG | Time trace or characterisation curve with measurement metadata | Paper figures, LaTeX, Inkscape |
| CSV | Sample times, recorded scalar states and input current when full-resolution samples are available | External analysis (MATLAB, R, pandas) |
| JSON | Simulation response, including state coverage, available raw traces and display samples | Reproducibility, archival |

Check the note beside **CSV** and **JSON** before you save a trace. A model
can produce a table with only time and current. **Import trace** needs a
voltage column. In **A/B compare**, both downloads still refer to the run on
the **Trace** tab. When the state record is incomplete, JSON lists the
reasons in `state_layout.incomplete_reasons`.
Use JSON to keep any recorded vector traces. Studio also tells you when
a vector has only its initial and final snapshots. If the service omits
full-resolution scalar samples, choosing **CSV** shows why and saves no file.

The SVG export produces a dark-themed 800x400 plot with grid lines,
axis labels, colour-coded state variables, spike markers, and a legend.
Each polyline keeps up to 2,000 display samples, preserving both endpoints
and local extrema within each reduction interval. The vertical axis uses
the shared declared unit or “State value” for mixed or unknown units.
The figure from `POST /api/export/svg` shows every spike of the run and states their
number, see [SVG Vector Export](svg-export.md#spikes-and-axis-labels).
See [SVG export](svg-export.md) for the limits of the display projection.

In the Characterise view, SVG downloads the f-I plot for the selected drive
protocol. A measured 0 Hz indicates silence over the specified duration. Refused
or failed simulations appear as gaps with individual markers and have no
reported rate. The data table gives the reason for each missing measurement and
for each unavailable parameter perturbation. A sampled onset interval gives
the observed silent and firing bounds at the resolution of the sweep. The SVG
embeds those bounds, sample statuses, reasons, units, and the baseline drive
protocol in its metadata.

### Network Canvas

Drag-and-drop populations (excitatory = blue, inhibitory = red) and
connect them with projections by dragging between node handles.
Configure weights, delays, and connection probability per projection.

Export and import networks as [NIR](https://neuroir.org/) files (HDF5).
Which models map to NIR primitives, what the file does not carry, and what an
import refuses are listed in [Network Canvas](network-canvas.md#nir-exportimport).

### Training Monitor

Start SNN training from the browser. Configure:

- Dataset (synthetic 64D or MNIST 784D)
- 6 surrogate gradient functions (atan, fast sigmoid, superspike, sigmoid, STE, triangular)
- Learnable beta (membrane leak) and threshold
- Batch size, learning rate, timesteps, epochs

Watch loss curves, accuracy, per-layer spike rates, and parameter
evolution update in real time via Server-Sent Events. The Training Monitor
tails process-worker rows from the path-confined `training/events.jsonl`
artefact for live `config`, `epoch`, and terminal updates, then surfaces the
path-free action-evidence contract for the current training run: evidence
classification, action kind, job ID, terminal status, replay route, terminal
artefact names, configuration summary, and latest epoch.
Terminal status responses also include a verified
`studio.training.evidence-summary.v1` summary when `training/evidence.json`
is available from the worker artefact manifest.
The panel can export and import `studio.training.checkpoint.v1` JSON
checkpoints to restore training configuration and source status metadata
without exposing local paths or raw model-weight tensors. Completed process
jobs publish the actual learned weights as authenticated job artefacts, with
path-free size, SHA-256, architecture, and parameter-count metadata attached to
status and checkpoint payloads.

### Compiler Inspector

**Build IR** lowers the authored equations, initial state, constructor settings
and numeric profile through the native compiler. **Check graph structure**
inspects the graph; **Replay source** reconstructs its bound source and requires
the same graph. **Emit SV** enforces replay for bound source before native RTL
emission. Unsupported combinations produce explicit refusals. Compiler settings
survive projects and local sessions; input changes withdraw previous results.
See [Compiler Inspector](compiler-inspector.md) for settings, cadence, port
widths and request/evidence exports. Emitted RTL still needs tool qualification.
The separate direct Python equation-to-Verilog output includes a source-to-RTL traceability strip with
source, RTL, and manifest digests plus controlled terminal status for evidence
review. The workbench, Compiler Inspector and RTL panel export the same replay
request and expected output digest. Source-bound native graph exports also
retain the originating compiler job. Adaptive-precision formal-bundle manifests
also carry the controlled Studio compile evidence class and terminal generation
status while keeping external proof and hardware claims fail-closed.

### Synthesis Dashboard

Run Yosys synthesis on generated Verilog for 4 FPGA targets:

| Target | Judged against | LUTs | FFs | BRAMs | DSPs |
|--------|--------|------|-----|-------|------|
| ice40 | iCE40 UP5K | 5,280 | 5,280 | 30 | 8 |
| ECP5 | ECP5 LFE5U-25F | 24,288 | 24,288 | 56 | 28 |
| Gowin | Gowin GW2A-18 | 20,736 | 15,552 | 46 | 48 |
| Xilinx | Artix-7 XC7A35T | 20,800 | 41,600 | 100 (RAMB18) | 90 |

Each result says whether the named device holds the design by count, or
that it cannot judge when the netlist holds cells of unknown cost; see
[Synthesis Dashboard](synthesis-dashboard.md) for sources and counting.

Multi-target comparison table shows resource usage across all targets.
Quick heuristic estimation available without Yosys installed.
Synthesis responses include path-free target provenance with tool readiness,
tool versions where available, capacity metadata, and a multi-target matrix
digest for comparison runs. The FPGA panel renders the provenance matrix after
all-target synthesis, including target device, synthesis readiness, PnR
readiness, tool command state, evidence classification, and terminal status for
each supported target and the aggregate matrix.

### Full Pipeline

One-click pipeline from the Network Canvas:

```text
Network Graph → Validate → Simulate → Lower → Co-simulate → Synthesise
```

A run that cannot go on ends at one of these steps and names the reason: a graph
with faults, a network whose simulation leaves the range of finite numbers, a model
without a hardware lowering, RTL that differs from its model, or a design that the
device cannot hold.

The Network Canvas displays the worker-backed pipeline evidence contract beside
the terminal result: evidence classification, action kind, terminal status,
target, step, replay route, and the `pipeline/result.json` plus
`pipeline/evidence.json` artefact names.

### Project Save/Load

Save complete workspace state (equations, parameters, network graph,
synthesis target, training config) as JSON files. Restore any saved
project from the sidebar. The save API returns `studio.project-save.v1`
metadata with state and project SHA-256 digests plus the
`project_workspace` evidence classification and completed terminal status; it
does not expose resolved local filesystem paths.

After a save completes, the Projects panel renders the path-free evidence
summary returned by the API: classification, status, project name, state
digest, project digest, and schema version. That keeps the operator-visible
save confirmation tied to the persisted payload without leaking host-local
paths. Evidence bundle export revalidates the saved project shape and stores it
as a classified `project_workspace` entry before adding it to bundle summaries.

If the current revision pointer carries invalid schema metadata, Studio refuses
to open the current state. An administrator can still open earlier readable
revisions. Studio preserves the original files during recovery.

If a storage error prevents Studio from confirming a save, reopen the project
before retrying. A revision can already be visible when the directory sync
fails, and the revision history keeps earlier saved states.

## Detailed Guides

- [Synthesis Dashboard](synthesis-dashboard.md) — FPGA targets, multi-target comparison, API
- [Training Monitor](training-monitor.md) — surrogates, cell types, SSE streaming, API
- [Network Canvas](network-canvas.md) — populations, projections, NIR format, API
- [Compiler Inspector](compiler-inspector.md) — IR build/verify/emit, co-simulation, API
- [Integration & Projects](integration.md) — pipeline, save/load, API

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | React 19 + TypeScript (strict) |
| Graph editor | @xyflow/react (React Flow) |
| State | Zustand |
| Responsive | 4 breakpoints (1024, 768, 480px) |
| Build | Vite |
| Frontend tests | Vitest contract tests + TypeScript build |
| Backend | FastAPI |
| Simulation | SC-NeuroCore Python + Rust engine |
| Training | PyTorch (optional `[research]` extra) |
| Synthesis | Yosys + nextpnr (external, optional) |

## API Reference

The table groups commonly used routes by function. The
[Studio OpenAPI reference](../api/studio_openapi.md) lists the HTTP methods,
request bodies and response schemas.

| Route or prefix | Studio area | Operations |
|-----------------|-------------|------------|
| `/api/simulate`, `/api/models`, `/api/models/*` | Simulation and model catalogue | Simulate an ODE, browse registered models and run model simulations with path-free run metadata |
| `/api/templates`, `/api/templates/{name}` | Equation templates | Browse templates and load their equations and simulation settings |
| `/api/presets`, `/api/presets/*` | Experiment presets | Resolve and execute preset actions, then plan, run, attest or verify a default flow |
| `/api/fi-curve`, `/api/bifurcation`, `/api/heatmap` | Analysis | Compute firing-rate curves, numerical extrema sweeps and heatmaps with path-free result metadata |
| `/api/ir/*` | Compiler Inspector | IR build, verify, emit SV, co-sim, direct-SV traceability |
| `/api/compile`, `/api/synth/*` | Compiler/Synthesis | Worker-backed compile traceability, Yosys synthesis, target provenance, multi-target, estimate |
| `/api/training/*` | Training Monitor | Start/stop, SSE stream, surrogates |
| `/api/studio/training/weight-restore` | Admin | Bounded worker materialization and verification of training weights into path-free restore evidence |
| `/api/studio/training/weight-restore/attach` | Admin | Warm-start a bounded training job seeded with verified weights at the epoch-zero checkpoint boundary |
| `/api/studio/training/weight-restore/attach/live` | Admin | Live-attach verified weights into a running training job at its next epoch boundary via the confined control channel |
| `/api/graph/*` | Network Canvas | Populations, projections, validate, simulate, NIR |
| `/api/project/*`, `/api/pipeline/*` | Integration | Save/load, worker-backed full pipeline |
| `/api/studio/audit/*` | Admin | Audit status and admin-gated export |
| `/api/studio/evidence/bundle` | Admin | Job-backed project/job/audit simulation, analysis, and default-flow evidence bundle |
| `/api/studio/auth/*` | Platform | Browser-user login, current bearer session, logout |
| `/api/studio/identity/*` | Admin | Token-free service-account inventory and role updates |
| `/api/studio/operator/status` | Admin | Aggregate operator control-plane health, including browser-login lockout limits |

## Requirements

```bash
pip install sc-neurocore[studio]   # FastAPI, uvicorn, React frontend
pip install sc-neurocore[research] # PyTorch training (optional)
# Optional Rust engine: prefer a matching release wheel.
python -m pip install sc_neurocore_engine
# Fallback when no wheel exists: build the local bridge with a local Rust toolchain.
cd bridge && python -m maturin develop --release
# Yosys + nextpnr for FPGA synthesis (optional)
```

### Rust Engine

The optional `sc_neurocore_engine` bridge provides SIMD-accelerated
simulation. Release automation builds pre-built wheels with `maturin` for
CPython 3.14 and 3.15 on Linux x86_64/aarch64, macOS, and Windows. Use a matching
release wheel when one is provided for your platform, or build it from the
source checkout with `python -m maturin develop --release`.
When installed, the Studio automatically uses it for E-I network simulation and
batch model runs. Without it, NumPy fallbacks are used — everything works, just
slower for large networks.

---

<p align="center">
  <a href="https://www.anulum.li">
    <img src="../assets/anulum_logo_company.jpg" height="70" alt="ANULUM">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.anulum.li">
    <img src="../assets/fortis_studio_logo.jpg" height="70" alt="Fortis Studio">
  </a>
  <br>
  <em>Developed by <a href="https://www.anulum.li">ANULUM</a> / Fortis Studio</em>
</p>
