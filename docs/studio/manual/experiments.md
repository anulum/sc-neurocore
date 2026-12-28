<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — SNN Studio user manual -->

# Experiments and analysis

## Choose your source

**Models** runs a catalogue class with its declared constructor inputs and
observable state. Read its citation, numerical profile, readiness and capability
messages. A declared readiness tier describes the descriptor; a verified tier
requires matching evidence. An installed build can show evidence sealed at
build time. [Model readiness](../model-readiness.md) explains the difference.

Search and filter the catalogue by model identity, category, behaviour and
readiness as offered by the build. Behaviour labels describe a measured protocol,
not every possible firing regime. Check aliases and metadata warnings in
[Catalogue health](../catalogue-health.md).

**ODE** runs equations you enter. Begin with a built-in template and change one
term at a time. A template or an entry under **Experiments** sets the whole
experiment: its equations or its model, and every setting of the run, also those
it does not name. So it runs and is saved the same whatever was open before. A
template runs under a constant current. The list names a template while the page
holds it unchanged. If you have typed equations and not saved them, Studio asks
before either replaces them: keep them, save them to a project first, or open the
entry without saving. **Models** opens the first model of the catalogue when none
was chosen.

The editor accepts one derivative per line, plus threshold and reset directives,
for example:

```text
dv/dt = -v / tau + I
# threshold: v > 1
# reset: v = 0
```

Supply `tau` in the parameter controls and `v` in the initial-state controls.
Keep `tau` positive and choose a suitable timestep. The note below the editor
names a line that is not an equation, and a variable, threshold or reset with
two lines; nothing is run or saved until this is corrected. The note also shows
a threshold or a reset that still applies without standing in the text. The
editor's colouring is not equation validation; simulation admission checks
names, syntax and allowed operations. Omitted equation variables start at zero.
An additional initial value declares a held state variable: it keeps its value
between steps unless an authored reset changes it. The result records both
equation and held states.
Without a reset, add `# detection: crossing` to count one spike for each time the
threshold is reached; otherwise every step above it counts.
[ODE editor](../ode-editor.md) describes the syntax.

Changing to ODE mode does not make every catalogue analysis available.
Simulation, precision, compilation and hardware each have their own supported
operations. The [hardware chapter](hardware.md) describes the compiler boundary.

## Set the numerical experiment

Supply catalogue constructor overrides as a parameter object keyed by field name.
The export keeps those names and values in a JSON object for replay.

Record the selected source and revision, parameters, initial state, method,
timestep `dt`, duration, drive protocol and randomness. The server resolves
these into the effective experiment returned with the result. Use that resolved
record when a UI default and a model default might differ.

- `dt` is the integration step. A smaller step increases work and can change
  numerical behaviour; compare convergence rather than assuming it is exact.
  For an adjustable model, type a value in **Exact time step** using the
  unit shown next to the slider. Press **Enter** or **Apply** to run it.
  **Escape** discards the draft and **Reset** restores the catalogue step.
  The readout gives elapsed milliseconds per sample. An invalid draft
  leaves the last applied value unchanged. Use **Restore** if a saved
  step conflicts with a fixed clock. The model detail API describes the
  native unit in `clock.unit` and the control in `clock.mode` (adjustable,
  fixed or display). A macro step can contain several fixed sub-steps.
  Models with a fixed clock use their declared step. Where a run starts with
  another step than the model's descriptor declares, the panel of the model
  shows both, the second one as **declared dt**. The declared value of a
  parameter is shown in the same way where a run starts with another value.
  For a discrete model without a constructor timestep or a fixed clock,
  Studio schedules one iteration per 0.1 ms. This interval sets the
  displayed time axis. The model still advances by one discrete update per
  call. Compilation and co-simulation use the schema clock for that
  selection. Studio sends edited timesteps to the compiler for validation.
  Jansen–Rit, Wong–Wang, AstrocyteModel and AstrocyteNeuron take `dt` in
  seconds. A native step of 0.0001 s advances the Studio clock by 0.1 ms.
  The result reports the sample interval in milliseconds. Check
  `effective_inputs.dt` for the native value and `effective_inputs.step_ms`
  for elapsed time per sample. Run these four models as standalone
  experiments. The network canvas runs in milliseconds: while one of these
  models is open, it takes the time that the step lasts, 0.1 ms for 0.0001 s.
  It refuses populations that would interpret that value as seconds.
  For Wong–Wang set `sigma` to zero. Studio cannot replay the model’s
  unrecorded noise and refuses a nonzero value.
- Duration determines the observed interval. A short run can miss adaptation,
  bursting, slow transients or rare stochastic events.
  Studio divides the spike count by the time covered by complete steps.
  One spike in 1,000 seconds gives 0.001 Hz and counts as activity in a
  current sweep. Simulation and classification report the same rate.
  The network canvas divides the population rate by its neuron count.
  For example, 720 spikes from 80 neurons over 900 seconds give 0.01 Hz
  per neuron. Studio rounds the displayed rate to four significant digits.
  When you replay an older experiment, the measured rate and mean time
  between spikes may have more digits than the saved summary.
  The **Bursting Patterns** experiment runs Hindmarsh–Rose for 4,000 ms with
  constant drive so the trace includes burst–pause cycles after the initial
  adaptation. Compare the phase plane and the reported spike intervals.
- Studio checks for spike-frequency adaptation after at least five intervals.
  It compares the same number of intervals at each end, one third of the
  total rounded down. The final mean must exceed the initial mean by more
  than 30%. A burst takes precedence over adaptation.
  Studio uses three significant digits when a single decimal place would
  hide the change, show a positive interval as zero or make a long label.
  Burst intervals below the rounding precision retain their measured value
  in milliseconds.
- Initial state affects the trajectory. Resetting the UI to defaults is not a
  replay of an arbitrary previously exported state.
- Units are model-defined where the contract does not declare physical units.
  Inspect them before combining traces from different models.

Large synchronous requests are refused or directed to a job workflow rather
than silently shortened. Read the returned limit and reduce the requested
work deliberately. An element budget can also prevent complete raw export
without making a bounded display plot disappear.

When calling Studio from Python, pass a positive integer for `max_steps`.
The low-level simulators stop at that limit. Experiment and replay requests
must fit in full. An invalid limit is a configuration error. Only a valid
limit that is too small for the requested duration calls for a larger job.

## Choose a drive

| Protocol | How the current is applied | Useful first question |
|---|---|---|
| Constant | Fixed amplitude throughout | Does this neuron spike under steady drive? |
| Step | Active from 20% to 80% of the run | How does onset and recovery behave? |
| Ramp | Increases from zero to the selected amplitude | Where does firing begin under this ramp? |
| Pulse train | Up to five pulses, clipped at the last step. Remaining steps after the fifth pulse are idle. | Does each pulse elicit a response? |
| Sine | Sinusoidal modulation at the chosen frequency in Hz | How does the response vary with drive frequency? |

A rheobase inferred from one protocol and duration is not a protocol-independent
constant. Frequency-response analysis also has a bias/modulation contract;
inspect its settings and metric validity.

## Control randomness

For stochastic models or noisy equations, distinguish **replay** from **fresh**
trials. A replay uses the effective seed. A fresh trial draws a new seed and
reports it in the result. Export the original JSON before another run.
The exported Python script prints the firing rate with up to four significant
digits. For calculations, use the unrounded value in `result["stats"]["rate_hz"]`.

The **Replay pack** action executes an export request from the current controls;
with **fresh** still selected it draws another trial, and so does the generated
script. To preserve a displayed trial, choose **Keep this trial** under
**Randomness** first: it selects **replay** with the seed that the run on view
drew. The button is there as long as the settings are still those of that run.
Saving a project set to fresh does not repeat the previous draw.

Each side of **Compare** resolves its own simulation inputs. A replay uses
the seed specified for that side. A fresh trial records its drawn seed in the
side's experiment result so the trace can be repeated as an ordinary simulation.
When the workbench compares a second model, both runs use the selected drive
and its sine frequency. Each model can sample that drive on its own time grid.

A sine with zero modulation amplitude returns the constant bias. Studio can
sample very high finite frequencies when the resulting phases fit in
float64. A phase or drive sample beyond that range is reported as an
input error before simulation. When a catalogue model declares an integer
drive, Studio checks the original integer current for exact float64
representation before sampling the waveform or admitting a simulation job.

A seed on a deterministic model is refused. Model-specific generators can have
smaller seed ranges than the UI's exact-integer representation. Graph seeds
have a separate limit; do not reuse a large single-neuron seed blindly.
Compare several seeds when making a statistical claim. One repeated trajectory
demonstrates replay of that run, not a distributional result.

An **f-I curve** starts every current level from the same initial state and
uses that level as a constant drive. For a stochastic sweep each point also
starts from the same resolved seed. A fresh sweep draws one seed for the
whole curve. To repeat it, use the exact `randomness.seed` from the direct
analysis result or the completed background job's `result`, select **replay**,
and keep the sweep range and numerical settings.

A stochastic **2-D sweep** also shares one resolved seed across its cells.
Selecting a cell in a fresh map switches the simulation to **replay** with
the map's recorded seed and the two measured parameter values. To repeat the
whole map through the API, submit its `randomness.seed` and the same grid
with `trial: "replay"`. If a catalogue axis is the seed itself, each cell
runs with that axis coordinate as its seed. A fresh trial or a second seed
would conflict with the axis.

For a catalogue model that supports a seed axis, choose **seed** as Sweep X
for a bifurcation diagram or as either axis for a 2-D sweep. Studio builds
a grid of consecutive integers around the current seed, shifting the grid
inward at the model or plot limit. It sends the axis without a separate
fixed seed. Selecting a measured cell sets **replay** to its seed coordinate.
A blank cell has no measurement to repeat. In custom equations a coefficient
named `seed` remains an ordinary parameter independent of the trial.

When submitting a seed axis through the API, use whole numbers within the
model’s seed range and the exact integer range of the plot. For five points,
9 to 1 gives 9, 7, 5, 3, 1. A range of 1 to 6 would require a step of 1.25,
so Studio rejects the request before it queues a job or streams a cell.

**Frequency response** restarts each measured frequency from the same
resolved trial. A fresh stochastic sweep draws one seed and includes it
as `randomness.seed` in the JSON result. Enter that seed and select
**replay** to repeat the sweep with the same clock, bias, depth and
frequency range. An imported or saved project set to fresh will draw
again when measured.

A **sensitivity** run uses the selected drive and restarts the reference and
both sides of every perturbation with the same resolved seed. This lets you
compare the effect of a parameter change with the other inputs held fixed.
The model's seed is held fixed even when supplied as a legacy constructor
parameter. An authored equation coefficient called `seed` is a separate
quantity and can be perturbed. To replay a fresh result, enter its
`randomness.seed`, select **replay**, and keep the original inputs. For
background analyses, the seed is in the completed job's `result.randomness`.
The hosted analysis also retains it in `host/result.json`.

In a **bifurcation** sweep, each parameter value starts the same stochastic
trial under the chosen drive. To repeat a fresh sweep, use the recorded
`randomness.seed` from the result and select **replay** with the same inputs.
For background jobs the seed is in `result.randomness`. The hosted analysis
also retains it in `host/result.json`. If the catalogue model's seed is the
swept parameter, each point instead uses its integer coordinate as the seed.
Those coordinates must be safe integers for the plot. For both bifurcation
and 2-D catalogue sweeps over `seed`, select **Replay** and clear the explicit
trial seed so the coordinate is the only seed the run uses. API requests must
omit both the top-level `seed` and the constructor override `params.seed`
when a catalogue seed is an axis. An authored equation coefficient called
`seed` remains independent of the random generator.

Send analysis parameter overrides as finite JSON numbers. Numeric strings
and booleans are refused. Keep RNG seeds as integer tokens to preserve large
exact values. A deterministic model or equation rejects an explicit seed
before a background job is created. A fresh trial gets its seed when the
worker runs. Inspect the completed result for the seed that reproduces it.

## Choose an analysis

| View | Use it to ask | Check before interpreting |
|---|---|---|
| **Trace** | What happened over time? | Current run status, units and raw-data availability |
| **Phase plane** | How do two state variables evolve together? | At least two variables; nullcline domain and current experiment |
| **ISI** | How are inter-spike intervals distributed? | Enough spikes and the observation interval |
| **f-I curve** | How does firing rate vary with current? | Sweep range, duration, transient and rate definition |
| **Bifurcation** | How does the observed attractor change with a parameter? | Parameter, sweep range, finite observation; this is not a mathematical proof |
| **2-D sweep** | How does rate vary over two parameters? | Both axes, units, grid resolution and current result identity |
| **Sensitivity** | Which parameters affect the chosen metric locally? | Perturbation, baseline and metric validity |
| **STA** | How does the first recorded state evolve around spikes? | The named state, time window and full-resolution samples from the current run |
| **Frequency response** | How does firing respond to modulated drive? | Bias, frequencies, amplitude, gain/phase contract |
| **Characterization** | What does a bundled set of measurements report? | Catalogue-model support and each component's validity |
| **Multi-model** | How do selected models compare under the submitted inputs? | Per-model units, timestep, inputs and failures |
| **A/B compare** | What differs between two configurations? | Which inputs actually differ and which result is current |
| **Fixed-point precision** | How does the selected fixed-point kernel differ from float? | Supported equations, selected format, rounding, overflow and compiler tools |

For **A/B compare**, choose a different catalogue model as **Model B**.
If you switch the primary model to that choice, select a new second model
before running the comparison. Both models receive the selected current,
duration and drive protocol, including the frequency of a sine drive.

The **f-I curve** uses the model’s own current units. A marker shows a single
measured current. The data table keeps the order of the sweep. The first firing
sample identifies a measurement, so use nearby samples to investigate onset.
An empty sweep has no measured points. Only a measured zero rate indicates
silence at that current. The plot and table withhold results when currents and
rates do not match or a measurement is invalid.

For a **2-D sweep**, choose different parameters for **Sweep X** and **Sweep Y**.
Moving the Y parameter to X clears Y. Choose a new Y before running the sweep.
Changing X to any other parameter preserves Y.

A measured zero means the model emitted no spikes. If the displayed grid is
incomplete, unmeasured cells stay blank and the table shows **none**. Only
measured cells contribute to the range and silent count. Selecting a blank
cell leaves the experiment unchanged. Run the sweep again to refresh it.

Characterization starts the baseline, each current sample, and both sides of
every parameter perturbation with one recorded trial. For a stochastic model,
choose **Fresh** to draw the seed once. Copy **Replay seed** from the result's
data table, enter it in the **Randomness** panel with **Replay** selected, and
run **Characterize** again. The exported SVG also records the seed. A seed
supplied as a model parameter is used for replay and stays outside the
parameter perturbation list. Studio budgets one baseline, 20 current samples
and two simulations for each of the first 15 remaining parameters. One varied
parameter therefore costs 23 runs whether the seed is stored with the model
or supplied separately.
If the requested current would make the sweep range too large to represent,
Studio refuses it before simulating the baseline.

Studio also refuses an observation interval that is too short to express
its measured firing rate as a finite number. Increase the duration or
timestep before repeating the run.

Use **Run async analysis** for offered job-backed sweeps. Watch the job's status;
changing tabs does not change what it submitted. Changing the experiment makes
an old completion historical. A failed, cancelled or disconnected operation
has not completed merely because an old plot remains visible.

**Compute STA** averages the first recorded state around spikes. The window
reaches 10 ms to each side of a spike, in whole steps and at least one. In a run
shorter than 40 ms it reaches a quarter of the run instead. For N steps on each
side, the samples run from −N through N−1 relative to the spike, including the
last sample of the recording when it fits. Only spikes whose whole window lies
inside the run are averaged, and at least two of them are needed. The plot names
the window, the number of averaged spikes and that of all spikes. The Python
function `spike_triggered_average` follows the same rule;
`tests/fixtures/studio_sta_cases.json` lists runs that test both.

For equations, the precision button shows the word format for the next
comparison. If the previous model offered no format, the comparison uses
Q8.8. After a format change, the existing plot and data table retain the
format that produced them, and both say that the settings are others now.
Run the comparison again for the new format.

The first state error above ½ LSB is the first raw step where the absolute
difference exceeds half the fixed-point resolution. Step 0 counts. An error
exactly at that limit stays within tolerance. The spike comparison checks
event steps independently. Equal counts can hide a shift in time, and a
state error can occur without moving any spike. For older results, “not
reported” or “not compared” means the measurement is unavailable.

A heatmap cell can apply its two values together only while that heatmap
belongs to the current experiment. A historical heatmap remains a reference,
not an authority to alter a different experiment.

## Read validity, state and error reports

An analysis can return an undefined or invalid metric with a reason. Preserve
that reason. Do not turn an undefined rate, singular fit or insufficient spike
count into zero in a paper or comparison.

Open **Data table** in the sensitivity view to see why an elasticity is
undefined. A silent baseline can still have two measured rates. A zero
parameter has no relative perturbation, so both rate cells are empty of
measurements. Neither case implies zero sensitivity.

Simulation metadata distinguishes initial state at time zero from post-step
samples. Raw sample `i` is after step `i`, at `(i + 1) * dt`; the corresponding
drive acts over `[i * dt, (i + 1) * dt)`. Display decimation does not change the
raw spike indices or the underlying samples.
For models that emit one flag per unit, Studio records a spike step when any
unit fires. Continuous outputs such as population rates remain state values
and do not create spike events.

A voltage plot can look complete even when some model state went unrecorded.
The toolbar flags an incomplete state record beside **JSON** and **CSV**.
In JSON, check `state_layout.complete`, `state_layout.incomplete_reasons` and
`state_layout.undeclared_mutable`. Check `raw.included` for full-resolution scalar
data. Even when it is true, a vector listed in `raw.vector_snapshots_only`
has just its initial and final values. Keep these limitations with any
result you share. The [technical guide](../../guides/studio.md#complete-state-and-raw-result-custody)
defines the full response contract.

Next: [Networks and training](networks-and-training.md), or
[save and export your experiment](projects-and-evidence.md).
