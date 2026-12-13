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
term at a time. The editor accepts one derivative per line, plus threshold and
reset directives, for example:

```text
dv/dt = -v / tau + I
# threshold: v > 1
# reset: v = 0
```

Supply `tau` in the parameter controls and `v` in the initial-state controls.
Keep `tau` positive and choose a suitable timestep. The editor's colouring is
not equation validation; simulation admission checks names, syntax and allowed
operations. Omitted equation variables start at zero. An additional initial
value declares a held state variable: it keeps its value between steps unless
an authored reset changes it. The result records both equation and held states.
[ODE editor](../ode-editor.md) describes the syntax.

Changing to ODE mode does not make every catalogue analysis available.
Simulation, precision, compilation and hardware each have their own supported
operations. The [hardware chapter](hardware.md) describes the compiler boundary.

## Set the numerical experiment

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
  Models with a fixed clock use their declared step. For a discrete model
  without a constructor timestep or a fixed clock, Studio schedules one
  iteration per 0.1 ms. This interval sets the displayed time axis. The
  model still advances by one discrete update per call. Compilation and
  co-simulation use the schema clock for that selection. Studio sends
  edited timesteps to the compiler for validation.
  Jansen–Rit, Wong–Wang, AstrocyteModel and AstrocyteNeuron take `dt` in
  seconds. A native step of 0.0001 s advances the Studio clock by 0.1 ms.
  The result reports the sample interval in milliseconds. Check
  `effective_inputs.dt` for the native value and `effective_inputs.step_ms`
  for elapsed time per sample. Run these four models as standalone
  experiments. The network canvas passes its shared step in milliseconds
  and refuses populations that would interpret that value as seconds.
  For Wong–Wang set `sigma` to zero. Studio cannot replay the model’s
  unrecorded noise and refuses a nonzero value.
- Duration determines the observed interval. A short run can miss adaptation,
  bursting, slow transients or rare stochastic events.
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
| Pulse train | Five bounded pulses over the run | Does each pulse elicit a response? |
| Sine | Sinusoidal modulation at the chosen frequency in Hz | How does the response vary with drive frequency? |

A rheobase inferred from one protocol and duration is not a protocol-independent
constant. Frequency-response analysis also has a bias/modulation contract;
inspect its settings and metric validity.

## Control randomness

For stochastic models or noisy equations, distinguish **replay** from **fresh**
trials. A replay uses the effective seed. A fresh trial draws a new seed and
reports it in the result. Export the original JSON before another run.
The **Replay pack** action executes an export request from the current controls;
with **fresh** still selected it can draw another trial. To preserve a displayed
trial, take its effective seed from the JSON result, set that exact seed and
**replay**, then export the pack and compare its recorded expectation with the
original. Saving a project set to fresh does not repeat the previous draw.

A seed on a deterministic model is refused. Model-specific generators can have
smaller seed ranges than the UI's exact-integer representation. Graph seeds
have a separate limit; do not reuse a large single-neuron seed blindly.
Compare several seeds when making a statistical claim. One repeated trajectory
demonstrates replay of that run, not a distributional result.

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
| **STA** | What waveform accompanies spikes? | Enough events, window and full-resolution samples |
| **Frequency response** | How does firing respond to modulated drive? | Bias, frequencies, amplitude, gain/phase contract |
| **Characterization** | What does a bundled set of measurements report? | Catalogue-model support and each component's validity |
| **Multi-model** | How do selected models compare under the submitted inputs? | Per-model units, timestep, inputs and failures |
| **A/B compare** | What differs between two configurations? | Which inputs actually differ and which result is current |
| **Fixed-point precision** | How does the selected fixed-point kernel differ from float? | Supported equations, selected format, rounding, overflow and compiler tools |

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

Use **Run async analysis** for offered job-backed sweeps. Watch the job's status;
changing tabs does not change what it submitted. Changing the experiment makes
an old completion historical. A failed, cancelled or disconnected operation
has not completed merely because an old plot remains visible.

**Compute STA** averages the first recorded state around spikes. It requires
at least three spikes in the run and includes only complete windows. For
a half-window of N steps, the samples run from −N through N−1 relative to
the spike, including the last sample of the recording when it fits. N is
the number of whole steps in 10 ms, capped at 200. A step above 10 ms
leaves no window.

For equations, the precision button shows the word format for the next
comparison. If the previous model offered no format, the comparison uses
Q8.8. After a format change, the existing plot and data table retain the
format that produced them. Run the comparison again for the new format.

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

Inspect `state_layout.complete`, `incomplete_reasons`, `undeclared_mutable` and
raw-data omission fields in the JSON export. A complete-looking voltage plot
can coexist with unrecorded state. Keep these limitations with any result you
share. The [technical guide](../../guides/studio.md#complete-state-and-raw-result-custody)
defines the full response contract.

Next: [Networks and training](networks-and-training.md), or
[save and export your experiment](projects-and-evidence.md).
