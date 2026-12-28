# Network Canvas

The Network Canvas is a visual editor for small spiking networks: add
populations, connect them with projections, set their models, parameters,
inputs, weights and delays, then run the graph. Built on React Flow (Xyflow),
the canvas supports node dragging, edge creation via drag-connect and layout
updates.

A graph runs exactly what it declares. The server resolves the canvas JSON
into a versioned specification (`studio.network-graph-spec.v1`), lowers it to
the public `sc_neurocore.network` objects (`Population`, `Projection`,
`SpikeMonitor`, `StepCurrent`, `PoissonInput`) and runs the reference Python
loop. Nothing is mapped to a template, clamped, rounded or defaulted from a
different model: a graph the runtime cannot preserve is rejected with the
field and the reason.

## Quick Start

1. Open the **Network canvas** view
2. Click **+ Exc** to add an excitatory population (constant input `I = 1.2`)
3. Click **+ Inh** to add an inhibitory population (no external input)
4. Drag from one node's handle to another to create a projection
5. Click **Simulate** to run the graph
6. Read the per-population spike counts and rates in the results bar

Changing a population, projection, duration, timestep or seed clears the
quick simulation summary. If the network changes while a run is in progress,
the editor discards the outdated reply. Run **Simulate** again to see the new
counts. Moving a node keeps the summary because only its position changes.

## Editing the graph

Adding, connecting and moving are what the toolbar and the canvas suggest.
Deleting is worth stating exactly, because it changes the graph and not only
the picture:

- **Deleting a population also deletes every projection into or out of it.** A
  network cannot hold an edge whose endpoint is gone, so the edges leave with
  the node rather than being left behind as references nothing can resolve.
- **Deleting a projection leaves both populations in place.**
- **One deletion is one edit, however much it takes.** `Backspace` or `Delete`
  on the canvas deletes every chosen population with its projections, or the
  chosen projection alone. One Undo returns all of them together, and one Redo
  deletes them again.
- **What is chosen can be seen.** Click a projection's line or label, or reach
  it with Tab and press Enter: its line turns blue and thicker, and its editor
  opens. Escape lets go of it. A frame drawn with Shift held down chooses
  populations; the projections between them go with them.
- **Each projection has its own line and label.** Projections between the same
  two populations, in either direction, are drawn one below the other; one of a
  population to itself runs above that population. A label stands in the middle
  of its line; where another label or a population already is, it stands further
  along the line, or beside it.
- **Moving a node changes the layout only.** A position travels with the graph
  so a saved workspace reopens as you left it, but the run resolves the same
  specification wherever the node sits: dragging never changes what is
  simulated.

**Undo** steps back through graph edits: `Ctrl+Z` (`Cmd+Z`), or the Undo
button; `Ctrl+Shift+Z` steps forward again. Adding, deleting and changing a
population or a projection are edits. So is **Import NIR**: Undo brings back
the network the file replaced, with the duration, timestep and seed it had.
**Moving a node is not** an edit: a drag writes a position on every frame, and
recording those would bury the edits worth undoing under layout noise.

The server creates each new population and projection, so an edit can still be
on its way when you go on. It belongs to the network you asked for it in: after
you open another session or project, import a file or sign out, it is dropped
and the network on screen stays as it is. A projection whose source or target
left the network meanwhile is not added, and the editor says so.
Of two files you import one after the other, the last one stays. A file never
replaces edits you made while it was read: it is not imported then, and the
editor asks you to import it again.

A file you asked for with **Export NIR** or **Notebook** is still saved for you
when you have opened another network by then, and the line below the canvas
says that it is about the network you left. After you sign out, nothing is
saved.

### Keyboard shortcuts

| Key | Where | What it does |
|-----|-------|--------------|
| `Ctrl+Z` / `Cmd+Z` | active canvas, outside a text editor or modal dialogue | undo the last graph edit |
| `Ctrl+Shift+Z` / `Cmd+Shift+Z` | active canvas, outside a text editor or modal dialogue | redo the last undone edit |
| `Enter`, `Space` | a population or a projection of the canvas that has the focus | choose it; `Escape` lets go of it |
| `Backspace`, `Delete` | canvas in view, with populations or a projection chosen, outside a text editor or modal dialogue | delete the populations with their projections, or the projection alone, as one edit |
| `Tab`, `Enter` | toolbar, table view, editors | reach and activate every control; the table view is the keyboard path for connecting, editing and deleting |

A focused text editor keeps its own keyboard history. An open modal
dialogue keeps these keys until it closes.

The history holds the last 50 edits and lives for the session; it is not saved
with the workspace, so a reopened workspace starts with an empty history and
the graph exactly as you saved it. Editing after an undo drops the redo branch,
because a redo into a graph that no longer follows from the current one would
reinstate work you have already moved past.

## Duplicating part of a graph

Focus a population and press Enter to select it. Hold Ctrl (Cmd on macOS)
when selecting additional populations. Press **Duplicate** to copy the group. The copies carry every
field the runtime executes — model, count, type, drive and parameter overrides
— offset so they are visible as copies, and labelled distinguishably (`Exc 0
copy`, then `Exc 0 copy 2`).

**A projection is copied only when both of its ends are inside the
selection.** One that crosses the boundary is left behind, and the canvas says
how many were. There is no answer that is right for everyone: pointing the copy
at the original preserves a fan-in someone may have been reproducing, pointing
it at the copy preserves the motif's shape, and either is silently wrong for
the other reader. A wrong graph that ran is worse than one that refused.

Identifiers come from the server, through the same routes that mint them for
anything else; a duplicate never invents one. The whole operation is a single
undo step, not one per object created, and the copies are left selected so a
second duplicate copies the copy. Undo and redo clear the selection.
If the graph or selection changes while the server creates the copies, Studio
abandons the copy and keeps the newer edit. Select the group again to retry.

The projection creation route carries neither `seed` nor `autapses`, so a
duplicate applies those two from the original after the copy exists — without
that, a copy would silently run with a different connectivity draw.

## Editing a population

Click a population to open its property editor: label, model, neuron count,
neuron type, external input, and the model's own constructor parameters.

The parameters are the half that cannot be guessed. Which constructor fields a
population may override, each field's kind and its declared default are decided
by the run contract, and `GET /api/graph/models/{name}` states them:

```json
{
  "drive": {"kind": "float", "parameter": "current", "positional_only": false},
  "model": "SCLapicqueLIFNeuron",
  "parameters": [{"default": 1.1, "kind": "float", "name": "capacitance"}],
  "schema_version": "studio.population-model-contract.v1",
  "unsupported": [{"name": "dt", "reason": "the timestep is set through the dt field, not a parameter override"}]
}
```

Nothing the contract offers is refused on use: `dt` is overridable on the class
and refused as an override by the run contract, so it is reported under
`unsupported` — with that contract's own wording — rather than offered as an
input that is rejected every time. The fields that are not inputs are shown in
the editor with the reason each is not, because a user who cannot find one
should read why rather than conclude the editor is incomplete.

Until the contract arrives the editor offers **no** parameters and says so;
changing the model clears the previous model's overrides, which mean nothing to
the new one and which the graph would refuse, and asks for the new model's
contract. The editor keeps to the population selected last: an answer for an
earlier one changes nothing. A model this canvas cannot execute answers `404`
and is not offered in the model list at all. If that list cannot be loaded, the
page says so and gives the reason; choose **Retry** in the notice to load it.

A Python host can restrict its population picker to the models it supports.
Pass the host's model names to `available_models` before creating a population.

```python
from sc_neurocore.studio.network_graph import available_models, create_population

supported = ["ThresholdLinearRateNeuron", "SCLapicqueLIFNeuron"]
choices = available_models(candidates=supported)
population = create_population(model=choices[0])
```

Here the rate model cannot supply binary spikes, so the picker offers only
`SCLapicqueLIFNeuron`. Names match exactly. If none qualify, discovery raises
`ModelDiscoveryError`. Show the incompatibility and leave population creation
disabled until the host supplies a compatible model. This selection is local
to the call. It leaves the browser catalogue unchanged.

The external input follows the specification's shapes: a drive of kind `none`
carries no fields, `constant` carries a current, `poisson` carries a rate, an
event weight and an optional seed. Changing the kind replaces the drive with
one carrying only that kind's fields, because a drive carrying a foreign field
is refused. Its numbers start at 0 then, also when you return to the
kind you had before, and the editor shows that 0.

## Editing a projection

Click a projection to open its property editor. Every field the runtime
executes is there — weight, rule, probability, delay, seed and autapses — and
each input states the contract it has to satisfy: the sign the source
population's type requires, that a delay is a whole number of graph timesteps
and is never rounded, that a probability lies in (0, 1], that an empty seed
means "derive one from the graph seed and the edge index". The statement is
tied to its input, so a screen reader reads it with the field rather than
leaving it to be found elsewhere on the page.

The editor **parses**; the server **decides**. A blank box or text where a
number belongs is refused in the browser, because it is not a value at all. A
weight whose sign contradicts its source, a delay that is not a whole step, a
probability out of range: those go to the server, which owns the contract and
answers with the field each failure came from. A second copy of the contract in
the browser would be a copy free to drift from the one that runs.

Each edit that parses is applied to the graph and validated, so the refusal
appears against the input that caused it, and disappears when it is fixed.
A refusal that no single input causes, such as parameters the model cannot
accept together, stands at the top of the editor.
While a refusal is shown, every change of the network or of the run's duration,
time step and seed has the graph validated again, because it may be what fixes
it: an edit, an undo, a deletion, an import, a setting or a chosen model. Moving
a population changes nothing the refusal is about. Only the answer to the last
request counts. An empty canvas shows no refusal, and a
reopened session or project starts without those of the network before it.
Switching the rule to `all_to_all` drops the probability rather than sending
one the specification refuses; back at `random` the field is empty and asks for
one. Deleting a projection — or the population it
touches — closes the editor rather than leaving it writing into nothing.

## The browser contract

Component tests assert the markup a component renders. They cannot assert what
a browser *computes* from it: the accessible name of a control after labels,
`aria-label` and text content have been reconciled, whether a control is
reachable by keyboard, whether a hidden region leaves the tab order. Those are
the properties an assistive technology consumes, and only a browser produces
them.

```bash
cd studio/frontend && npm run test:e2e:graph
```

That builds the bundle and runs `e2e/network-canvas-live.spec.ts` against the
**built** bundle served by `vite preview`, proxied to a **real** Studio backend
— no mocked routes. It checks that the canvas builds a graph the live server
resolves and runs, that every visible control has a computed accessible name,
that the table is found by its caption and carries one row header per
population and a delete control naming what it removes, that the canvas is
hidden — and so leaves the tab order — while the table stands in for it, that
each editor input is bound to its label and to the statement of its contract,
that a refused value carries the server's own message to the input that caused
it, and that every editor input can take focus.

It also checks that a reader who has asked their system for less motion gets
none. Three progress indicators animate their width from an inline `style`
attribute, which a stylesheet reaches only through `!important`, so the
`prefers-reduced-motion` rule in `index.css` is written against `*`. The check
measures what the browser computes from the shipped stylesheet against an
inline declaration under both media states — 0.3 s without the preference, and
effectively nothing with it. Durations become `0.01ms` rather than `none` so
that `transitionend` handlers still fire and nothing waits for an event that
was cancelled.

**Focus visibility is checked in `src/focusVisibility.test.ts`, not here.** The
two controls that had no focus ring — the range sliders and the model browser's
search field — are not on this view, so a Tab walk from the canvas never reaches
them: it visits twenty-five buttons, which keep the browser's own ring, and
passes whether the rule exists or not. Two attempts at an end-to-end case did
exactly that and were withdrawn rather than kept as coverage they did not
provide. The stylesheet contract is asserted instead, and the browser behaviour
was measured directly: with no rule, a text input and a range slider compute
`outlineStyle: none` and `boxShadow: none` after a real Tab; with it, both carry
a ring.

### Colour contrast

Contrast is the one property here that has to be **computed** rather than
queried. A background read from the element itself is `rgba(0,0,0,0)` almost
everywhere, so the colour a reader actually sees is composited from the
ancestor chain, and an element whose background cannot be resolved — a
gradient, an image, a chain that never reaches an opaque colour — is
**reported, never scored**. Assuming white there would manufacture a pass for
dark text on an unknown ground. The thresholds are WCAG 2.2 AA: 4.5:1, or 3:1
for large text (18.66px bold, 24px otherwise).

When this audit was first run it found **ten failing colour pairs**, the worst
at **1.45:1** where 4.5:1 is required. Seven of them were a single decision:
`--text-muted` against seven different grounds. All ten are now fixed, so
`contrast-baseline.json` is empty; it stays in the tree because it works in
both directions — a pair it does not record fails the run, and a recorded pair
that no longer fails also fails the run — so a new failure has somewhere to be
refused and an old one cannot be quietly re-accepted.

The baseline is keyed on the **colours** rather than on the element or its
text. That distinction is not cosmetic: one palette decision fails on dozens of
unrelated elements, and the text on screen depends on which other tests ran
first, so a text-keyed list reported seventeen entries alone and nine hundred
and sixteen in a full suite. Keyed on colour it was ten either way.

### What the browser audit cannot see, and what covers it

A DOM audit can only read text nodes. Two surfaces carry ordinary product text
and are invisible to it: text painted into a `<canvas>`, which is pixels by the
time the DOM reports anything, and text written into an exported SVG, which
never reaches a page at all. Both were failing — every axis and tick label in
every Studio plot sat at about **2.3:1** — and neither would ever have appeared
in the browser run.

`src/plots/plotLayout.test.ts` draws every view of the plots on a real canvas
and measures the colour of each text that is on it.
`src/paletteContrast.test.ts` covers the rest by reading the sources that
declare the colours: the stylesheet's own custom properties, the badge colour
maps, the plot constants, the fills of the SVG export, and the colour
`SimulationPlot` assigns to `fillStyle` before it asks for a model. It
composites each translucent ground over the base the component actually places
it on. Both use `contrastAudit.ts`'s arithmetic rather than a second copy of
it. A pair that cannot be resolved throws instead of passing, and a scan that
stops matching the source fails instead of reporting the file clean.

### How the grey ramp is chosen

`--text-muted` is the lowest luminance of its own blue-grey that still reaches
4.5:1 against **every** ground it is rendered on — the plain `--bg-*` surfaces,
`--accent-dim`, and the composited tints of the Network Canvas. The binding one
is the accent tint behind the **+ Exc** button, where it clears by 4.55:1.
`--text-secondary` then sits at the luminance midpoint between it and
`--text-primary`, so the ramp keeps three distinguishable steps in the order it
always had. Both values are consequences of the threshold, not preferences, and
changing either fails the test unless the new one also passes.

The same rule fixed the rest: the inhibitory `+ Inh` button's tint dropped from
0.2 to 0.12 alpha, because `#ff5252` is far darker than `#4fc3f7` and equal
alphas do not give equal contrast; `PLOT_AXIS` rose to `#727d8b`, which clears
the 4.5:1 text bar and therefore the 3:1 bar its axis rules need; and the two
badge greys rose to the least they could and still pass in both of the roles a
badge colour has — chip text while the filter is off, chip ground while it is
on.

### Non-text contrast, and where it stops

SC 1.4.11 asks for 3:1 from two things: the visual information that identifies
a **user interface component**, and the parts of a **graphic required to
understand the content**. Not from everything that has an edge.

A control's outline is the first of those — it is what says the thing is a
control — and `--border` at 1.42:1 was not enough for it. `--control-border`
(`#728091`) is the lowest luminance of the same blue-grey that clears 3:1 on
every surface a control sits on; `--bg-hover` binds it at 3.03:1. Every button,
input, select and textarea that used to draw itself with `--border` now uses
it, in the stylesheet and in the components.

`--border` stays where it was, at 1.42:1, and that is a decision rather than an
omission: panel edges, row separators and card outlines carry no information a
reader needs, so the criterion does not reach them. Grid lines behind the plot
data are the same case — redundant guides drawn beneath labelled axes, where
raising them would compete with the traces. Both figures are recorded in the
test so a later reader can see they were measured and excluded.

The split is worth guarding in two directions. The token check alone would stay
green if a control were drawn with `--border`, because both tokens pass their
own thresholds, so `controlsUsingDividerBorder` reads the component sources and
attributes each inline `border` declaration to the nearest opening tag; a
control found using the divider token fails the suite. A one-sided
`borderTop`/`borderBottom` is a divider by construction and is not considered.

## Reading the graph without the canvas

A node-and-edge diagram carries its meaning in positions and arrows, and
neither survives a screen reader: the canvas names each population and each
projection by its labels, such as `Projection Exc 0 → Inh 1`, one after the
other, and gives no overview of what is connected to what. The **Table view**
toggle states the topology instead of drawing it.

The table holds one row per population. The population is the row header, so a
screen reader announces which population a cell belongs to, and the row also
carries one sentence describing it in full — its model, count, type and input,
what reaches it and what it reaches, and what validation refused about it — for
a reader who does not want to walk the cells. A **Problems** column carries the
refusals themselves, per population and per connection, and reads `none` when
there are none. The caption states the size of the topology before you enter the
table. Each row's delete control says what it removes *and how many
projections leave with it*, because a column of controls all called "Delete" is
unusable without sight.

The table is a second presentation of the same graph the canvas draws and the
server runs, derived from the same fields: it is never a summary that could
drift from the graph. Each row also carries **Edit**, which opens the
population's editor beside the table and moves the focus into it, and each
projection carries **Edit** and **Delete** at its source row (not again at its
target, so a reader meets each control once). Every control names what it acts
on — a projection by both ends and what it carries, so two projections between
the same pair stay distinguishable. Editing and deleting through the table are
the same edits as on the canvas, undo included. While the table is shown the canvas is hidden, so it
does not sit in the tab order behind it; the canvas keeps its viewport, and the
toggle returns you to it.

Below the table, **Source** and **Target** choose two populations by name and
**Connect** creates the projection between them. On the canvas a projection is
made by dragging between node handles, which no keyboard reaches; without this
a network could be added to, edited, deleted from and undone without a mouse,
but never connected — so it could not be built at all. Both controls choose by
name rather than by position, and the button calls the same store action the
drag calls, including its Dale's-principle sign derivation and its failure
reporting, so the two paths cannot diverge. It says what it needs while only
one population exists, and stays disabled until both ends are chosen.

## Populations

Each population is a group of identical neurons of one catalogue model:

| Property | Default | Description |
|----------|---------|-------------|
| label | auto | Display name (e.g., "Exc 0") |
| model | `SCLapicqueLIFNeuron` | Catalogue class name; `GET /api/graph/models` lists the admissible ones |
| count | 80 (exc) / 20 (inh) | Positive integer |
| neuron_type | excitatory | `excitatory` or `inhibitory`; fixes the sign of outgoing weights |
| params | `{}` | Constructor overrides validated against the model's own contract |
| drive | `{"kind": "none"}` | External input: `none`, `constant` (`current`), or `poisson` (`rate_hz`, `weight`, optional `seed`) |
| position | auto | Canvas x, y coordinates |

Each population uses the same graph timestep in milliseconds. Where the
model exposes a timestep input, Studio sets it from the graph. A fixed step
must match the graph clock. The picker requires a known timebase.

A population receives floating-point currents and reports one binary spike
flag per neuron per step. Continuous rates, signed events, multiple flags
and vector membrane voltages need different recording or routing rules.
The picker also excludes integer drives, models with a constructor `seed`
field and models whose random draws escape the graph seed.

When saving a Studio graph, an explicitly blank label stays blank. A
population without a label uses its identifier when the graph reopens.

When a saved graph contains an incompatible model, validation identifies
the population and explains the restriction before simulation or export.
Use the single-model simulator to inspect the native output where supported.

Simulation, notebook generation and graph export each use the specification
produced by their own validation pass. Populations using the same model share
a descriptor snapshot for that pass and keep their own parameter overrides.
A subsequent request reads the population descriptors again.

Excitatory populations are shown with rounded blue borders, inhibitory ones
with square red borders; the node shows model × count and the drive.

## Projections

Projections are directed connections between populations:

| Property | Default | Description |
|----------|---------|-------------|
| weight | +40 (exc source) / −40 (inh source) | Signed synaptic weight; the sign must agree with the source population's type |
| delay | 0 ms | Whole number of graph timesteps; a fractional delay is rejected, never rounded |
| rule | `random` | `random` (Erdős–Rényi with `probability`) or `all_to_all` (no probability) |
| probability | 0.2 | Connection probability of the `random` rule, in (0, 1] |
| seed | derived | Connectivity seed; derived from the graph seed and the edge index when absent |
| autapses | false | Self-projections drop the diagonal unless declared |

Two projections between the same pair are two independent projections whose
currents add. Populations without incoming projections or a drive stay
silent.

## Simulation

`POST /api/graph/simulate` takes the populations, projections, `duration`
(ms), `dt` (ms, default 0.1) and `seed` (default 42). The response is
`studio.network-graph-result.v1`:

- `spec`: the resolved specification with effective parameters, derived seeds,
  delays in steps and the `graph_sha256` digest;
- `execution`: the loop that ran (public `Network._run_python`), its step
  order, the one-step projection latency, the delay and synapse semantics, the
  `Network.run` timestep in seconds and the rejected Rust runner with its
  reason (default construction, no stimuli);
- `populations`: per population every spike event `(step, neuron)`, the mean
  rate and a binned rate;
- `topology`: per projection the synapse count, delay mode, autapses removed,
  the CSR digest and, within the element budget, the CSR arrays;
- `contract`: the metric contract of the reported activity;
- `n_total`, `n_spikes`, `spike_times` (ms), `spike_neurons` (global index,
  population offsets in `spec`), `graph_summary`.

Execution semantics of the public loop: a spike at step `t` reaches its
targets at step `t + 1 + delay_steps`; each source spike injects the weight
as drive into the target for one step, so the membrane increment per spike is
model-defined (about weight × dt / tau for the default LIF). Delays are in
milliseconds and must be whole steps.

**Limits:** at most 2000 neurons, 100000 steps and 1000000 neuron-steps per
synchronous run. A larger run is refused, not shortened.

A validation failure answers `200` with `success: false` and every message;
a run that fails numerically answers `422` with `graph_execution_failed`.

### Where a failure happened

`POST /api/graph/validate` answers with `valid`, the flat `errors` list of
messages it has always returned, and `issues` — the same failures, each with
the request field it came from:

```json
{
  "errors": ["Projection e1 delay 0.05 ms is not a whole number of 0.1 ms steps; …"],
  "issues": [
    {
      "field": "projections[0].delay",
      "message": "Projection e1 delay 0.05 ms is not a whole number of 0.1 ms steps; …"
    }
  ],
  "valid": false
}
```

The index is the position in the array that was **sent**, so a caller can place
each message against the object it holds. Fields are
`populations[i].<attribute>`, `projections[i].<attribute>` — including nested
ones such as `populations[0].params.tau` — or a bare `dt`, `duration`, `seed`
for a failure about the run as a whole.

The canvas resolves each field to the population or projection it names and
prefixes the message with it — `Exc 0 → Inh 0: …` — leaving the server's
sentence verbatim, and the table view puts it in that object's row. A message
whose field names an index the graph no longer holds, or a shape this build
does not recognise, is still shown, named by its own field: a refusal that
cannot be placed still has to be read.

## Background graph jobs

**Run background job** prepares the current graph on the server and submits a
supervised calculation. It uses the same public Python network runtime as
**Simulate**, with a separate asynchronous work profile: at most 2000 neurons,
2000000 steps and 2000000 neuron-steps. Both step limits apply; the server
refuses excess work rather than shortening it. The specification records
`execution_mode: "async_job"` and its effective limits, so its `graph_sha256`
is distinct from the synchronous profile's digest even for identical inputs.

Preparation (`POST /api/graph/jobs/validate`) resolves the actual server
contract without creating a job, reservation, seed file or result artifact.
Its `studio.graph.job.validation.v1` response contains the graph, request,
submission and portable input-seal digests, plus `n_steps`, `n_neurons` and
`projected_neuron_steps`. It does not echo the request or supply model defaults.
The portable input seal checks the browser's captured input; the authority's
submission identity binds the canonical request digest and effective graph digest.
Preparation and submission share validation, authentication and effective
request-byte budgets. Submission recomputes this interpretation; preparation
is neither authorisation nor a reservation.

Before submission the browser stores the captured input, preparation identity
and retry key for the current workspace and account. A lost response can follow
a real admission: **Recover original submission** therefore retries that exact
input and key. It does not create a fresh key or silently run the edited graph.
Starting another calculation or selecting a different stored job requires
recovering or forgetting an unconfirmed submission first. A browser storage
failure stops submission before admission.
Once the service has confirmed the job, the browser keeps only its number and
no longer the network. A request that an older version kept beside the number
is removed when the page next reads that job.

**Graph job history** lists stored calculations without submitting them. If a
new job starts while the list is loading, it stays at the top when the older
list arrives. A recovered submission appears once, with its latest observed
status.
**Refresh jobs** reloads actual status and recovery metadata after a connection
failure. **Cancel selected job** asks the supervisor to stop its process; the
interface displays the authority's observed state, including `cancelling`,
rather than promising immediate cancellation. **Forget local selection** clears
this browser's pointer and retained retry intent; it leaves server jobs and
history intact.

### Try the HTTP example

From a source checkout with a local Studio listening on port 8001:

```bash
curl --fail-with-body \
  -H 'Content-Type: application/json' -H 'Sec-Fetch-Site: none' \
  --data-binary @examples/studio_graph_job.json \
  http://127.0.0.1:8001/api/graph/jobs/validate
```

The example declares two driven LIF neurons, 200 steps and 400 neuron-steps.
Take `submission_sha256` from that response. Submit the unchanged file to
`/api/graph/jobs` with both `X-Studio-Graph-Submission-SHA256: <that digest>`
and `Idempotency-Key: graph-example-1`, retaining this file and key for any
retry. Follow the returned `status_route`; after `completed`, download its
`/result` response and check its size and SHA-256 against the record's receipt.
An authenticated deployment also requires the current actor's bearer session;
the caller headers above do not authenticate or grant access.

### Saving and reopening

Named browser sessions and server projects save the graph, its layout, stable
workspace identity and recovery metadata. They do not save a trusted scientific
result. Opening a saved snapshot uses that snapshot's selection, even if a newer
browser cache exists. The panel states this precedence; a different cached retry
is kept until an explicit run, recovery, history selection or forget action.
Startup can recover the tab's cached selection. Neither operation submits work.
Opening a legacy named session without graph fields preserves the current
canvas, selections and undo history. An explicitly saved empty graph still
opens as empty. A different account cannot adopt the previous account's
selection, and switching account or workspace immediately clears the displayed
observations while its own history loads. Logout also clears recovery metadata;
loading another account's recovery cannot put it into subsequent project or
named-session saves.

A project evidence export captures the saved workspace, including graph recovery
metadata. Changing this metadata while exporting invalidates that export for the
current workspace. The interface reports the change and asks you to export again;
it does not silently attach an outdated bundle.

After a completed job is selected, the browser verifies the original artifact's
byte count and SHA-256, parses its complete result contract and revalidates the
current graph on the server before adopting the result. Moving populations keeps
the same scientific input. Changing a model, parameter, drive, topology or run
setting withdraws the adopted result. A valid stored result for a different graph
can still be exported, with a message explaining why it was not adopted.

After a backend restart, observe the persisted job instead of submitting it
again. Stored complete results remain bound to their original records; a process
that was running is not promised to resume. Its actual recovered status decides
which actions remain available.

### HTTP submission and result custody

Submit the same graph body used by synchronous simulation to
`POST /api/graph/jobs`. Use an `Idempotency-Key` of 1–128 visible ASCII characters
and retain it with the original body. Send the preparation response's
`submission_sha256` as `X-Studio-Graph-Submission-SHA256`; a changed server
interpretation returns `409 graph_job_preparation_changed` before admission.
The Studio browser always supplies both headers. Reusing a key for different
work returns `409 graph_job_idempotency_conflict`.

An unconfirmed admission returns `503 graph_job_admission_unconfirmed`, including
a malformed reply or an unreadable record after the authority already admitted
work. Keep the same input and retry key. A permission refusal returns
`403 graph_job_admission_refused`; a full queue returns HTTP 503 with
`detail.error: "job_queue_full"` and its running, queued and limit counts.
Observation failures return `503 graph_job_observation_unavailable`.
A lost cancellation reply returns `503 graph_job_cancellation_unconfirmed`;
refresh its actual status before deciding what happened. Explicit cancellation
refusals return `403 graph_job_cancellation_refused`. Missing or inaccessible
records and artifacts remain 404. A result transport failure returns
`503 graph_job_result_unconfirmed`; unavailable or invalid complete results
remain 409 and never carry scientific download bytes.

Successful admission returns `studio.graph.job.v1`, `execution_mode: "async_job"`,
the digests and projected work, `job_id`, `job`, and `status_route`. Observe that
route for the durable record. History returns `studio.graph.jobs.v1`, at most
100 summaries, newest first, with `result: null`; fetch an individual status
before downloading its result. Status, cancellation and downloads are scoped to
the requesting actor; another actor's job is returned as not found.

A completed record holds a compact `studio.graph.job.result.v1` receipt with the
graph digest, artifact path, SHA-256, byte count and result counts. The complete
`studio.network-graph-result.v1` remains in `graph/result.json`, including every
declared population event and topology field. Each download verifies the stored
artifact and binds it to the receipt. Its response includes
`X-Studio-Artifact-SHA256` and `X-Studio-Artifact-Size`.
**Export verified result** downloads those exact bytes as `network-result.json`;
it does not reserialise the parsed object.

The complete result has a 16 MiB worker ceiling, and an operator's lower service
artifact budget can refuse it earlier. A result that exceeds either applicable
budget fails rather than returning truncated scientific data. A failed,
cancelled or incomplete job has no exportable complete result. Requesting its
result returns `409 graph_job_result_unavailable`.

## NIR Export/Import

**Export NIR** writes the canvas network as a real
[NIR](https://neuroir.org/) graph: an HDF5 file, `network.nir`, written by the
reference `nir` package included in the `studio` extra. A population becomes an NIR neuron
primitive only where its model's dynamics are that primitive's:

| Studio model | NIR primitive | Parameters |
|---|---|---|
| `SCLapicqueLIFNeuron` (profile `sc_lif`) | `nir.LIF` | `tau`, `r = resistance`, `v_leak = v_rest`, `v_threshold`, `v_reset` |
| `PerfectIntegratorNeuron` | `nir.IF` | `r = 1 / c_m`, `v_threshold`, `v_reset` |

A network with any other model is refused, naming the population, rather than
written as a primitive it is not. A projection becomes `nir.Linear` holding
the connectivity the runtime realises from its rule, probability, seed and
autapse decision (`weight` is `[target, source]`), followed by `nir.Delay`.
The runtime delivers a spike `delay + 1` steps after it was emitted, so the
`nir.Delay` carries that one-step latency too. Times are in milliseconds, the
graph's unit; NIR records no unit.

The nodes between the populations are called `output_<population>`,
`input_<population>`, `<projection>_weight` and `<projection>_delay`. When a
population or another node already has such a name, the node gets the next free
number behind it, for example `output_pilot_0`, and a note names both.

Some of the network has no NIR form, and the export says so in its notes
rather than dropping it silently:

- a population's drive (constant current or Poisson input): the file gives the
  population an `nir.Input` node and records the drive in metadata;
- the threshold comparison: `SCLapicqueLIFNeuron` and the `sc_inclusive`
  perfect integrator fire at `v >= v_threshold`, NIR's LIF and IF at
  `v > v_threshold`;
- a non-resting initial membrane, since NIR primitives have no initial state.

Each node also carries the Studio fields it came from, as JSON under the
`sc_neurocore.studio` metadata key, with the graph's timestep, duration and
seed on the graph. The timestep and the reset rule stand once more under
`sc_neurocore.execution`, the
[settings of the NIR bridge](../guides/nir_integration.md#graph-and-execution-round-trips),
so a run or a compilation of the file keeps the network's timestep. The exported network is checked by execution: run through
the NIR bridge (`sc_neurocore.nir_bridge.from_nir`) with the recorded drive,
its spike raster equals the Studio's own run.

**Import NIR** reads a file back:

- **A file this Studio wrote** is rebuilt from its metadata, in the graph's
  original order (seeds a graph does not state are derived from that order),
  and then re-exported and compared tensor by tensor. A file whose tensors were
  edited after export is refused, not silently overridden by the metadata. So is
  a file whose execution settings state another timestep or reset than the network.
- **A file another tool wrote** is read where the graph can hold it:
  populations of uniform `nir.LIF` or `nir.IF` neurons joined by all-to-all
  `nir.Linear` weights of one value, with an optional `nir.Delay` of at least
  the runtime's one-step latency. A population whose outgoing weights are
  negative is read as inhibitory; one with both signs is refused. Any other
  primitive, a per-neuron parameter or a non-uniform weight matrix is refused
  by name. So is an `nir.Linear` or `nir.Delay` that does not join two
  populations, such as a weight between `nir.Input` and the first population:
  the graph has no input or output transform, and reading the file without it
  would import a different network. The same holds for a second source of such a
  node, for example an `nir.Input` that joins a projection at its weight or delay:
  the file is refused, and the message names every source. Two populations may
  share a weight or a delay; each becomes a projection. An `nir.Input` that
  feeds a population itself is read, and a note says that the population needs a
  drive, because a file holds no input values. The graph takes the timestep that the file
  states under `sc_neurocore.execution`, and the default of 0.1 ms when it states
  none; a note says which. The runtime's one-step latency is counted in that
  timestep. A file that states reset by subtraction is refused, because a Studio
  population resets to a fixed potential. No file states a duration: the graph
  gets 200 ms, or 2,000 steps when its timestep is below 0.1 ms. The notes
  also state the threshold difference and any latency the file's instantaneous
  edge lacks.
- **A `.json` file** contains a Studio graph envelope. The current format
  `sc-neurocore.studio.network-graph` uses version `"3"`. It preserves the
  timestep, duration, graph seed, drives, projection identifiers and layout
  in addition to the labels and connectivity introduced in version `"2"`.
  Version `"1"` lacked labels and connectivity rules. Its populations take
  their identifiers as labels and its projections connect all to all.
  Check these defaults before rerunning an older project.

An uploaded NIR file may have 10 MiB, for the import and for a compilation, and
its values may take 128 MiB of memory. The limit of a request applies first: it
is 1 MiB unless `SC_NEUROCORE_STUDIO_MAX_REQUEST_BODY_BYTES` states another, and
the import sends the file as base64, which leaves room for about 786,000 bytes.
The file has to hold every value itself, stored
plainly or with gzip, shuffle or Fletcher-32
([which files are read](../api/nir_bridge.md#which-files-are-read)).

A worker process reads the file, as for a compilation, so that a file which ends
its reader, needs too much memory or takes too long is refused and the Studio goes
on. Every import is therefore a job of the kind `analysis` in the
[job ledger](job-ledger.md), with the time and memory limits of a job, and its
folder keeps the uploaded file until the job is purged. The process has to start
first: an import can therefore take several seconds, also for a small file, and
longer on a busy computer. When all places for running and waiting jobs are taken,
the import answers `503` and can be sent again.
A legacy `.json` envelope is read without a job.

NIR stores a weight for every pair of neurons that a projection could join. An
export, and the network that the metadata of a file describes, may therefore have
projections of 8,000,000 such pairs together: two full projections among the
2,000 neurons of the largest network. A graph above that is refused with the
number of its weights.

The Python importer `envelope_to_graph` raises `GraphEnvelopeFormatTypeError`
when a non-null format is supplied with the wrong JSON type. Catch its parent
`GraphEnvelopeRefusal` to handle all envelope refusals together. The HTTP
endpoint keeps its existing response for a type error.

A refusal answers `422` with `{"detail": {"reason": "<why>"}}`.

Graph, envelope and NIR refusals return only deliberately authored reasons.
Unreadable base64, HDF5 and JSON metadata receive fixed sentences; parser,
missing-key and numeric-conversion diagnostics stay out of the response.
An envelope with a missing field or the wrong JSON type receives
`a required graph field is missing or has the wrong JSON type`. A population
whose constructor rejects the combined parameters receives
`the model cannot accept these parameters`. Schema rules and unsupported
NIR mappings still state their authored reason. The outer request-body
validation retains FastAPI's structured `422` response.

Every supported Studio installation includes the NIR runtime. An incomplete
installation reports `studio.nir` as unavailable in the capability registry
and disables NIR controls while keeping the Canvas available. Graph export,
HDF5 import and `POST /api/nir/compile` answer HTTP 422 with
`detail.code = "nir_dependency_unavailable"` and the same installation guidance,
`pip install "sc-neurocore[studio]"`. Import and compilation refuse before
creating a job. The legacy graph JSON envelope remains readable through the import route.

`POST /api/nir/compile` reads the uploaded file in a job of its own. A graph
that cannot become a circuit answers `422` with
`{"detail": {"reason": "<why>"}}`, and the reason names the node, the parameter
or the setting. A file that NIR cannot read as a graph receives a fixed
sentence. A reason longer than 2000 characters is cut, because the names in a
file have no limit. The job itself is recorded as completed, with the refusal
as its result; `Studio job failed.` is left for a fault of the service.

### Files other frameworks wrote

`tests/fixtures/nir_interop/` holds the NIR graphs published with the NIR
paper (Pedersen et al. 2024, *Nature Communications* 15:8122), taken unchanged
from the NIR repository at commit `da0551d` under its BSD-3-Clause licence.
`corpus.json` records each file's source path, SHA-256, the framework that
wrote it, the node types the NIR reference package reads, and what the Studio
does with it; `tests/test_studio_nir_interop_corpus.py` holds every entry,
through the importer and through `/api/graph/import-nir`.

| File | Written by | Holds | Studio import |
|------|------------|-------|---------------|
| `lif_norse.nir` | Norse | one LIF neuron behind an `Affine` input | refused: `Affine` has no Studio population or projection |
| `lif_rockpool.nir` | Rockpool | the same neuron, re-exported | refused: NIR 1.0.7 cannot read it (a type mismatch in the file) |
| `two_lif_neurons.nir` | SpiNNaker2 example | two LIFs joined by `Linear`, one self-driven | refused: its leak potential lies above its threshold, which the Studio LIF cannot hold |
| `cnn_sinabs.nir` | Sinabs | an N-MNIST convolutional network of `IF` layers | refused: `Conv2d` has no Studio counterpart |
| `braille_noDelay_bias_zero.nir` | snnTorch | a recurrent `CubaLIF` network with bias | refused: `Affine` has no Studio counterpart |
| `braille_noDelay_noBias_subtract.nir` | snnTorch | a recurrent `CubaLIF` network, reset by subtraction | refused: `CubaLIF` has no Studio population |

Every file is refused today, and each refusal names the node or parameter
responsible. The Studio graph holds uniform `nir.LIF` or `nir.IF` populations
joined by all-to-all weights of one value; the published networks use dense
trained weights, affine inputs, current-based neurons and convolutions. A
change in what the importer reads fails this corpus until `corpus.json` is
updated to the new answer.

## Tutorial notebook

**Notebook** in the toolbar downloads `network-tutorial.ipynb`, a notebook that
builds the network on the canvas by hand with the public `sc_neurocore.network`
API. Each population is one visible `Population` call with the constructor
keywords the Studio validated, its `SpikeMonitor` and its drive (`StepCurrent`
or `PoissonInput` with its seed); each projection is one connectivity call
(`random_connectivity` with its seed, or `all_to_all`), the diagonal dropped
on a self-projection that does not declare autapses, and one `Projection`
with the delay in whole steps. The objects join the network in the Studio's
order and the reference Python loop runs it.

The Studio runs the graph once when the notebook is made and seals the run
into it: the graph digest, the spike count, a SHA-256 over every spike event
(step and network-wide neuron index), and the CSR digest of every projection.
The last cell recomputes them from its own run and prints `spikes match` and
`connectivity match` per projection, so the tutorial shows whether it
reproduced the network rather than asserting it. The first cell cites every
catalogue model the network uses from its descriptor, and says what the
notebook does not do: no fixed-point, RTL, synthesis or board step is part of
it, and the Rust network runner is not used because it cannot preserve the
graph.

`POST /api/graph/notebook` takes the same body as `/api/graph/simulate`. A
graph that does not validate answers 422 with every message; a graph that
fails while running answers 422 with the failure.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/graph/models` | List catalogue models admissible for populations |
| GET | `/api/graph/models/{name}` | What a population of one model may override, and why the other fields are not inputs |
| POST | `/api/graph/population` | Create a population node |
| POST | `/api/graph/projection` | Create a projection edge |
| POST | `/api/graph/validate` | Validate a graph; every error at once, each with the field it came from |
| POST | `/api/graph/simulate` | Run the graph through the public Network runtime |
| POST | `/api/graph/jobs/validate` | Prepare asynchronous identity and work without allocating a job |
| POST | `/api/graph/jobs` | Submit or recover captured graph work with a durable retry key |
| GET | `/api/graph/jobs` | List the requesting actor's recent graph summaries (`limit` 1–100, default 50) |
| GET | `/api/graph/jobs/{job_id}` | Observe one actor-owned durable graph record and compact result receipt |
| POST | `/api/graph/jobs/{job_id}/cancel` | Request cancellation through the process supervisor |
| GET | `/api/graph/jobs/{job_id}/result` | Download the complete integrity-verified original graph result |
| POST | `/api/graph/notebook` | A tutorial notebook that rebuilds the graph with the public API and checks its run against the Studio's |
| POST | `/api/graph/export-nir` | Write the graph as a NIR (HDF5) file, returned as base64 with notes on what it does not carry |
| POST | `/api/graph/import-nir` | Read a NIR file (`content_base64`) or a legacy graph envelope back into a graph |

### POST /api/graph/population

```json
{"label": "Exc 0", "model": "SCLapicqueLIFNeuron", "count": 80, "neuron_type": "excitatory",
 "x": 100, "y": 100, "params": {"tau": 10.0}, "drive": {"kind": "constant", "current": 1.2}}
```

### POST /api/graph/simulate

```json
{
  "populations": [...],
  "projections": [...],
  "duration": 200.0,
  "dt": 0.1,
  "seed": 42
}
```

## Supported operations

| Operation | Status |
|-----------|--------|
| Catalogue model per population, constructor overrides, graph `dt` | executed through the model contract |
| Signed weights, `random` / `all_to_all` rules, per-edge seeds, whole-step delays, autapse control | executed |
| Constant and Poisson drives per population | executed as public stimuli |
| Multiple projections between one pair | executed, currents add |
| Rust network runner | rejected (default parameters, no stimuli) |
| Per-synapse delay arrays, plasticity, state traces | not exposed on the canvas |
| Duplicate a selection, with the projections inside it | copies every executed field; a projection crossing the selection is reported, not guessed |
| Property editor for a projection's executed fields | weight, rule, probability, delay, seed, autapses; parsed in the browser, admitted by the server |
| Property editor for a population's model, count, type, drive and params | driven by `GET /api/graph/models/{name}`; parsed in the browser, admitted by the server |
| Keyboard and screen-reader table equivalent of the canvas | rendered from the same graph; add, connect, edit, delete and undo without a pointer, surviving save and reopen |
| Layout independence | positions are saved with the graph and excluded from the run's specification and `graph_sha256` |
| Compiled (hardware) execution of a graph | separate, narrower lowering/co-simulation/synthesis pipeline; unsupported graphs are refused, not mapped to a template |
