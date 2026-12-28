// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation request builders
import type { ModelParameters } from "./modelInputs";
import type { SimulationSeedInput } from "./simulationSeed";
import { type EventDetection, readableEquations, statedDetection } from "./studioEquationText";

/**
 * Turning what the panel holds into the body of a request.
 *
 * Two things are deliberate throughout. **The experiment fields are always
 * sent** -- the protocol, the sine frequency, and whether the trial replays or
 * draws fresh -- so a request states the experiment it is rather than relying
 * on a server default that may differ between deployments. A seed is the
 * exception: it is sent only when the reader set one, because sending `null`
 * and sending nothing mean different things to the server, and only the second
 * means "choose for me".
 *
 * **The sweep ranges are derived from the value the reader is already using**,
 * from a fifth of it to three times it. That is a starting window around a
 * working point, not a claim about where the interesting behaviour is, and
 * every bound is visible and editable once the sweep has run.
 */

/** Whether a run is driven by a catalogue model or by an ODE. */
export type StudioSimulationSourceMode = "model" | "ode";
/**
 * A request body, as an open record. The routes differ enough in shape that
 * typing each one here would duplicate the server's own contract; what this
 * module guarantees is which fields are set, not that the whole body is valid.
 */
export type StudioSimulationRequest = Record<string, unknown>;
/**
 * Whether a run replays deterministically or draws a fresh stochastic trial.
 * `replay` is cacheable; `fresh` deliberately is not.
 */
export type StudioSimulationTrial = "replay" | "fresh";

/** Everything a run is built from, as the panel holds it. */
export interface StudioSimulationConfigInput {
  sourceMode: StudioSimulationSourceMode;
  selectedModelName: string;
  modelParams: ModelParameters;
  equations: string[];
  threshold: string;
  reset: string;
  /** Which steps count as a spike; stated in a request only where it is not `level`. */
  detection: EventDetection;
  odeParams: Record<string, number>;
  odeInit: Record<string, number>;
  dt: number;
  duration: number;
  current: number;
  protocol: string;
  /** Sine-protocol frequency; always sent so the effective config is explicit. */
  frequencyHz: number;
  /** Explicit seed of a stochastic run; ``null`` leaves the model or playground default. */
  seed: SimulationSeedInput | null;
  /** ``replay`` (cacheable, deterministic) or ``fresh`` (independent stochastic trial). */
  trial: StudioSimulationTrial;
}

/**
 * The randomness and protocol fields every request carries.
 *
 * @param input - The configuration the panel holds.
 * @returns The fields. The seed is present only when the reader set one:
 *   omitting it asks the server to choose, and sending `null` does not.
 */
export function studioExperimentFields(input: StudioSimulationConfigInput): StudioSimulationRequest {
  const fields: StudioSimulationRequest = {
    frequency_hz: input.frequencyHz,
    trial: input.trial,
  };
  if (input.seed !== null) {
    fields.seed = input.seed;
  }
  return fields;
}

/**
 * What a codegen or export request is built from. Identical to a run's input:
 * generated code must describe the run it was generated from.
 */
export interface StudioCodegenRequestInput extends StudioSimulationConfigInput {
  sourceMode: StudioSimulationSourceMode;
}

/** One plotted axis and its point count. */
export interface StudioSweepAxis {
  min: number;
  max: number;
  steps: number;
}

export const BIFURCATION_SWEEP_POINTS = 40;
export const HEATMAP_SWEEP_POINTS = 15;

/** A one-parameter sweep: which parameter, and its current value. */
export interface StudioBifurcationSweepInput {
  sweepParam: string;
  parameterValue: number;
  axis?: StudioSweepAxis;
}

/** A two-parameter sweep: both parameters, and their current values. */
export interface StudioHeatmapSweepInput {
  sweepParamX: string;
  parameterValueX: number;
  sweepParamY: string;
  parameterValueY: number;
  xAxis?: StudioSweepAxis;
  yAxis?: StudioSweepAxis;
}

/**
 * Build the body of a simulation request.
 *
 * A model run and an ODE run send different fields, not one shape with
 * nulls in it: the routes are fail-closed, and a null of the other branch
 * is a field the server rejects rather than ignores.
 *
 * @param input - The configuration the panel holds.
 * @returns The request body for whichever branch is in force.
 * @throws {Error} When the equations in force cannot be read.
 */
export function studioSimulationConfig(input: StudioSimulationConfigInput): StudioSimulationRequest {
  if (input.sourceMode === "model" && input.selectedModelName) {
    return {
      model_name: input.selectedModelName,
      params: input.modelParams,
      dt: input.dt,
      duration: input.duration,
      current: input.current,
      protocol: input.protocol,
      ...studioExperimentFields(input),
    };
  }
  return {
    equations: readableEquations(input),
    threshold: input.threshold || null,
    reset: input.reset || null,
    ...statedDetection(input.detection),
    params: input.odeParams,
    init: input.odeInit,
    dt: input.dt,
    duration: input.duration,
    current: input.current,
    protocol: input.protocol,
    ...studioExperimentFields(input),
  };
}

/**
 * Build the request that runs another catalogue model under the drive of the page.
 *
 * Every field comes from the request of a single run, so that a field added
 * there is not missing here. The parameters and the time step belong to one
 * model and are left to the one that runs.
 *
 * @param input - The configuration the panel holds.
 * @param name - The model to run.
 * @param takesSeed - Whether the model draws at random. One that does not
 *   refuses a seed.
 * @returns The request body.
 */
export function studioOtherModelConfig(
  input: StudioSimulationConfigInput, name: string, takesSeed: boolean,
): StudioSimulationRequest {
  const single = studioSimulationConfig({
    ...input, sourceMode: "model", selectedModelName: name, modelParams: {}, seed: takesSeed ? input.seed : null,
  });
  return { ...single, dt: null };
}

/**
 * Extend a run into an f-I curve sweep.
 *
 * The current range runs from zero to twice the configured current, or to
 * 50 when that is zero -- a curve of a single point is not a curve.
 *
 * @param config - The run's request body.
 * @param current - The current the run is configured at.
 * @returns The sweep's request body.
 */
export function studioFICurveRequest(
  config: StudioSimulationRequest,
  current: number,
): StudioSimulationRequest {
  return {
    ...config,
    i_min: 0,
    i_max: Math.abs(current) * 2 || 50,
    i_steps: 25,
  };
}

/**
 * Leave the seed coordinate as the model's only constructor seed in this sweep.
 *
 * @param config - The run configuration produced by studioSimulationConfig.
 * @param axes - The selected parameters.
 * @returns The request configuration, using the axis as the replay seed.
 */
function parameterSweepConfig(
  config: StudioSimulationRequest, ...axes: string[]
): StudioSimulationRequest {
  if (!config.model_name || !axes.includes("seed")) return config;
  const params = { ...(config.params as ModelParameters) };
  delete params.seed;
  const experiment = { ...config };
  delete experiment.seed;
  return { ...experiment, params, trial: "replay" };
}

/**
 * Extend a run into a one-parameter bifurcation sweep.
 *
 * @param config - The run's request body.
 * @param sweep - The parameter and its current value.
 * @returns The sweep's request body, spanning a fifth to three times that
 *   value.
 */
export function studioBifurcationRequest(
  config: StudioSimulationRequest,
  sweep: StudioBifurcationSweepInput,
): StudioSimulationRequest {
  const axis = sweep.axis ?? { min: sweep.parameterValue * 0.2,
    max: sweep.parameterValue * 3, steps: BIFURCATION_SWEEP_POINTS };
  return {
    ...parameterSweepConfig(config, sweep.sweepParam),
    sweep_param: sweep.sweepParam,
    sweep_min: axis.min,
    sweep_max: axis.max,
    sweep_steps: axis.steps,
  };
}

/**
 * Extend a run into a two-parameter heatmap.
 *
 * @param config - The run's request body.
 * @param sweep - Both parameters and their current values.
 * @returns The sweep's request body. Fifteen steps per axis, because the
 *   cost is their product and 225 runs is already a wait.
 */
export function studioHeatmapRequest(
  config: StudioSimulationRequest,
  sweep: StudioHeatmapSweepInput,
): StudioSimulationRequest {
  const x = sweep.xAxis ?? { min: sweep.parameterValueX * 0.2,
    max: sweep.parameterValueX * 3, steps: HEATMAP_SWEEP_POINTS };
  const y = sweep.yAxis ?? { min: sweep.parameterValueY * 0.2,
    max: sweep.parameterValueY * 3, steps: HEATMAP_SWEEP_POINTS };
  return {
    ...parameterSweepConfig(config, sweep.sweepParamX, sweep.sweepParamY),
    param_x: sweep.sweepParamX,
    x_min: x.min,
    x_max: x.max,
    x_steps: x.steps,
    param_y: sweep.sweepParamY,
    y_min: y.min,
    y_max: y.max,
    y_steps: y.steps,
  };
}

/** The fixed-point word format a precision comparison uses by default. */
export const DEFAULT_PRECISION_Q_FORMAT = "Q8.8";

/**
 * Resolve the format for equations after a model with no compiler format.
 *
 * @param selected - Current word format, empty when the catalogue offered none.
 * @returns The format used for the request, its evidence key and its controls.
 */
export function precisionFormat(selected: string): string {
  return selected === "" ? DEFAULT_PRECISION_Q_FORMAT : selected;
}

/**
 * Build the request that compares float64 against bit-true fixed point.
 *
 * The protocol, the sine frequency and the word format are all stated, so the
 * runs the server compares are the experiment the reader configured rather
 * than a constant-current default -- a precision comparison against a
 * different stimulus answers a question nobody asked.
 *
 * @param input - The configuration the panel holds.
 * @param qFormat - The fixed-point word format to compare against.
 * @returns The request body.
 * @throws {Error} When the equations cannot be read.
 */
export function studioPrecisionRequest(
  input: StudioSimulationConfigInput,
  qFormat: string = DEFAULT_PRECISION_Q_FORMAT,
): StudioSimulationRequest {
  return {
    equations: readableEquations(input),
    threshold: input.threshold,
    reset: input.reset,
    ...statedDetection(input.detection),
    params: input.odeParams,
    init: input.odeInit,
    dt: input.dt,
    duration: input.duration,
    current: input.current,
    protocol: input.protocol,
    frequency_hz: input.frequencyHz,
    q_format: precisionFormat(qFormat),
  };
}

/** What a nullcline computation needs: the system, its ranges, its grid. */
export interface StudioNullclineRequestInput {
  equations: string[];
  odeParams: Record<string, number>;
  odeInit: Record<string, number>;
  protocol: string;
  current: number;
  ranges: Record<string, [number, number]>;
  gridSize: number;
}

/**
 * Build the request that computes nullclines.
 *
 * The first two variables span the plane; every further one is held at its
 * initial value, because a nullcline plot is two-dimensional and the rest have
 * to be somewhere. The drift field is evaluated at the configured current only
 * for a constant protocol -- for a time-varying one there is no single current
 * to evaluate at, and zero is the honest choice.
 *
 * @param input - The system, its ranges and the grid to evaluate on.
 * @returns The request body.
 */
export function studioNullclineRequest(input: StudioNullclineRequestInput): StudioSimulationRequest {
  const vars = Object.keys(input.odeInit);
  const held: Record<string, number> = {};
  for (const name of vars.slice(2)) {
    const value = input.odeInit[name];
    // `vars` is this object's own key list, so the lookup cannot miss; the
    // guard is here because the index type cannot say that, and skipping is
    // the only sane answer if the object is ever mutated between the two.
    if (value !== undefined) held[name] = value;
  }
  return {
    equations: input.equations,
    params: input.odeParams,
    var_names: vars.slice(0, 2),
    ranges: input.ranges,
    grid_size: input.gridSize,
    current: input.protocol === "constant" ? input.current : 0,
    held,
  };
}

/**
 * Build the body of an export request.
 *
 * An export describes the same experiment as the run it comes from, so it
 * reuses `studioSimulationConfig` rather than restating the fields. Only the
 * branch's own fields are sent: the export routes are fail-closed, and a null
 * belonging to the other branch is a rejected field, not an empty one.
 *
 * @param input - The configuration the panel holds.
 * @returns The request body, with the mode it was built for.
 */
export function studioExperimentExportRequest(
  input: StudioCodegenRequestInput,
): StudioSimulationRequest {
  return { mode: input.sourceMode, ...studioSimulationConfig(input) };
}

/** Modulation depth of the frequency-response drive, as the server's default. */
export const FREQUENCY_RESPONSE_DEPTH = 0.5;

/** Highest drive frequency the Studio sweeps, in Hz. */
export const FREQUENCY_RESPONSE_MAX_HZ = 200;

/**
 * Extend a run into a frequency-response sweep.
 *
 * The drive is `current · (1 + depth · sin 2πft)`: the run's current is the
 * operating point and phase is relative to the signed drive's maximum.
 * Stay strictly below half the sample rate and aim for two whole cycles
 * at the lower end of the sweep.
 *
 * @param config - The run's request body.
 * @param current - The current the run is configured at.
 * @param effectiveStepMs - Observed step from a run of this experiment when available.
 * @returns The sweep's request body.
 * @throws {Error} For an invalid current or simulation step.
 */
export function studioFrequencyResponseRequest(
  config: StudioSimulationRequest,
  current: number,
  effectiveStepMs?: number,
): StudioSimulationRequest {
  if (!Number.isFinite(current) || current === 0) {
    throw new Error("The frequency response modulates the run's current: set a non-zero current first.");
  }
  const duration = typeof config.duration === "number" && config.duration > 0 ? config.duration : 200;
  const stepMs = effectiveStepMs ?? (typeof config.dt === "number" ? config.dt : 0.1);
  if (!Number.isFinite(stepMs) || stepMs <= 0) {
    throw new Error("The frequency response requires a positive simulation step.");
  }
  const halfSampleRate = 500 / stepMs;
  const maxFrequency = FREQUENCY_RESPONSE_MAX_HZ < halfSampleRate
    ? FREQUENCY_RESPONSE_MAX_HZ : halfSampleRate * (1 - Number.EPSILON);
  return {
    ...config,
    bias: current,
    depth: FREQUENCY_RESPONSE_DEPTH,
    freq_min: Math.min(Math.max(1, 2000 / duration), maxFrequency / 2),
    freq_max: maxFrequency,
    n_freqs: 20,
  };
}
