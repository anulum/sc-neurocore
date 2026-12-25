// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Pure UI/store analysis selection resolver
import type { ModelParameters } from "./modelInputs";

/**
 * Turning what the panel has selected into a typed analysis selection.
 *
 * The work is resolving a sweep *by name*: the reader picks a parameter from
 * whichever set is active -- the model's or the ODE's -- and this checks that
 * the name exists there and holds a real number. A name that is not in the
 * active set is refused rather than defaulted, because a sweep over a
 * parameter the run does not have would produce a flat, meaningless result
 * instead of an error.
 *
 * No defaults are invented and nothing is sent. The payload is built later, by
 * `analysisJobRequest.ts`.
 */

import type { AnalysisJobKind, ModelDetail } from "./api/client";
import type { AnalysisJobSelection } from "./analysisJobRequest";
import type { SimulationSeedInput } from "./simulationSeed";
import {
  BIFURCATION_SWEEP_POINTS,
  HEATMAP_SWEEP_POINTS,
  type StudioSimulationSourceMode,
  type StudioSweepAxis,
} from "./studioSimulationConfig";

/** The selected catalogue model's plottable domain and current exact seed. */
export interface StudioSeedSweepContext {
  domain: NonNullable<ModelDetail["seed_sweep"]>;
  seed: SimulationSeedInput | null;
}

/** What a model says of the values that one of its parameters takes. */
export interface StudioSweepLimit {
  /** The least and the greatest, or `null` where the model declares none. */
  range: readonly [number, number] | null;
  /** Whether it counts whole things. */
  whole: boolean;
}

/**
 * The resolved selection with the label to show, or the identifier of what
 * stopped it resolving.
 */
export type StudioAnalysisJobSelectionResult =
  | { ok: true; selection: AnalysisJobSelection; label: string }
  | { ok: false; error: string };

/** What the panel has: the analysis, the active parameters, the sweep names. */
export interface StudioAnalysisJobSelectionInput {
  analysis: AnalysisJobKind;
  sourceMode: StudioSimulationSourceMode;
  modelParams: ModelParameters;
  odeParams: Record<string, number>;
  sweepParam: string;
  sweepParamY: string;
  /** The limits of the model's parameters by name; equations have none. */
  sweepLimits?: Readonly<Record<string, StudioSweepLimit>>;
  seedSweep?: StudioSeedSweepContext | null;
}

/** What each analysis is called where the reader can see it. */
const LABELS: Readonly<Record<AnalysisJobKind, string>> = {
  fi_curve: "f-I curve",
  sensitivity: "sensitivity",
  bifurcation: "bifurcation",
  heatmap: "heatmap",
};

/**
 * Whether a value is a number that is actually a number.
 *
 * @param value - The value.
 * @returns Whether it is finite.
 */
function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** A named coordinate, with an axis of its own for a catalogue seed and for a parameter with limits. */
type ResolvedSweep =
  | { ok: true; name: string; value: number; axis?: StudioSweepAxis }
  | { ok: false; error: string };

/**
 * Centre an integral grid on the seed and shift it inward at a domain edge.
 *
 * @param context - Current seed and the exact numeric bounds served by Studio.
 * @param points - The usual axis point count.
 * @param minimum - The route's minimum point count.
 * @returns An axis containing the original seed, or an actionable refusal.
 */
function resolveSeedSweep(
  context: StudioSeedSweepContext | null | undefined, points: number, minimum: number,
): ResolvedSweep {
  const domain = context?.domain;
  if (!domain || !Number.isSafeInteger(domain.min) || !Number.isSafeInteger(domain.max)) {
    return { ok: false, error: "analysis_selection_seed_sweep_unavailable" };
  }
  const steps = Math.min(points, domain.max - domain.min + 1);
  if (steps < minimum) {
    return { ok: false, error: "analysis_selection_seed_sweep_unavailable" };
  }
  const seed = context.seed;
  if (
    (typeof seed !== "bigint" && (typeof seed !== "number" || !Number.isSafeInteger(seed)))
    || seed < domain.min || seed > domain.max
  ) {
    return { ok: false, error: "analysis_selection_seed_sweep_value_invalid" };
  }
  const centre = Number(seed);
  const offset = steps - 1;
  const min = Math.max(domain.min, Math.min(centre - Math.floor(steps / 2), domain.max - offset));
  return { ok: true, name: "seed", value: centre, axis: { min, max: min + offset, steps } };
}

/**
 * Choose the parameter set the reader is sweeping over.
 *
 * @param sourceMode - Whether the run is driven by a model or by an ODE.
 * @param modelParams - The model's parameters.
 * @param odeParams - The ODE's parameters.
 * @returns The set that is in force.
 */
function activeParams(
  sourceMode: StudioSimulationSourceMode,
  modelParams: ModelParameters,
  odeParams: Record<string, number>,
): ModelParameters {
  return sourceMode === "model" ? modelParams : odeParams;
}

/**
 * Lay the usual span of a sweep, a fifth to three times the value, within what the parameter takes.
 *
 * Whole numbers lie evenly apart, so that no point between them has to be rounded. Around a small one the span holds
 * too few of them, and reaches further where the model allows it. A value that is itself outside the declared range
 * shows that the range does not hold for it.
 *
 * @param value - The value the sweep is laid around.
 * @param limit - What the model says of the parameter.
 * @param points - The usual number of points.
 * @param minimum - The least number of points of the route.
 * @returns The axis; with fewer points than the least number where the parameter does not take as many values.
 */
function limitedAxis(value: number, { range, whole }: StudioSweepLimit, points: number, minimum: number): StudioSweepAxis {
  const [least, greatest] = range !== null && value >= range[0] && value <= range[1] ? range : [-Infinity, Infinity];
  const within = (bound: number) => Math.min(Math.max(bound, least), greatest);
  const min = within(value * 0.2), max = within(value * 3);
  if (!whole) return { min, max, steps: min === max ? 1 : points };
  let low = Math.ceil(Math.min(min, max)), high = Math.floor(Math.max(min, max));
  high = Math.min(Math.max(high, low + minimum - 1), Math.floor(greatest));
  low = Math.max(Math.min(low, high - minimum + 1), Math.ceil(least));
  const apart = Math.max(1, Math.ceil((high - low) / (points - 1)));
  const steps = Math.floor((high - low) / apart) + 1;
  return { min: low, max: low + apart * (steps - 1), steps };
}

/**
 * Resolve one sweep parameter by name.
 *
 * Presence is checked with `hasOwnProperty` rather than by reading the
 * value, so a parameter that legitimately holds `0` is found and one
 * inherited from the prototype chain is not.
 *
 * @param params - The active parameter set.
 * @param rawName - The name as the reader typed it.
 * @param errors - The identifiers to refuse with: blank, missing, not a
 *   finite number, or a parameter that takes too few values.
 * @param limits - What the model says of its parameters.
 * @param points - The usual number of points.
 * @param minimum - The least number of points of the route.
 * @returns The trimmed name and its value, or the refusal.
 */
function resolveNamedParam(
  params: ModelParameters,
  rawName: string,
  errors: { blank: string; missing: string; nonFinite: string; zero: string; narrow: string },
  limits: StudioAnalysisJobSelectionInput["sweepLimits"], points: number, minimum: number,
): ResolvedSweep {
  const name = rawName.trim();
  if (name.length === 0) return { ok: false, error: errors.blank };
  if (!Object.prototype.hasOwnProperty.call(params, name)) {
    return { ok: false, error: errors.missing };
  }
  const value = params[name];
  if (!isFiniteNumber(value)) return { ok: false, error: errors.nonFinite };
  // The sweep spans a fifth to three times the value, so at 0 every point would be the same run.
  if (value === 0) return { ok: false, error: errors.zero };
  const limit = limits !== undefined && Object.hasOwn(limits, name) ? limits[name] : undefined;
  if (limit === undefined) return { ok: true, name, value };
  const axis = limitedAxis(value, limit, points, minimum);
  return axis.steps < minimum ? { ok: false, error: errors.narrow } : { ok: true, name, value, axis };
}

/**
 * Resolve the panel's selection.
 *
 * @param input - The analysis chosen, which parameter set is active, and the
 *   sweep names as they were typed.
 * @returns The selection with its label, or the identifier of what was wrong.
 */
export function buildStudioAnalysisJobSelection(
  input: StudioAnalysisJobSelectionInput,
): StudioAnalysisJobSelectionResult {
  const label = LABELS[input.analysis];
  const params = activeParams(input.sourceMode, input.modelParams, input.odeParams);
  const limits = input.sourceMode === "model" ? input.sweepLimits : undefined;
  const catalogueSeed = (name: string) => input.sourceMode === "model" && name.trim() === "seed";

  switch (input.analysis) {
    case "fi_curve":
      return { ok: true, selection: { analysis: "fi_curve" }, label };
    case "sensitivity":
      return { ok: true, selection: { analysis: "sensitivity" }, label };
    case "bifurcation": {
      const resolved = catalogueSeed(input.sweepParam)
        ? resolveSeedSweep(input.seedSweep, BIFURCATION_SWEEP_POINTS, 5)
        : resolveNamedParam(params, input.sweepParam, {
          blank: "analysis_selection_sweep_param_blank",
          missing: "analysis_selection_sweep_param_missing",
          nonFinite: "analysis_selection_sweep_value_invalid",
          zero: "analysis_selection_sweep_value_zero",
          narrow: "analysis_selection_sweep_values_few",
        }, limits, BIFURCATION_SWEEP_POINTS, 5);
      if (!resolved.ok) return resolved;
      return {
        ok: true,
        label,
        selection: {
          analysis: "bifurcation",
          sweep: { sweepParam: resolved.name, parameterValue: resolved.value, axis: resolved.axis },
        },
      };
    }
    case "heatmap": {
      const x = catalogueSeed(input.sweepParam)
        ? resolveSeedSweep(input.seedSweep, HEATMAP_SWEEP_POINTS, 3)
        : resolveNamedParam(params, input.sweepParam, {
          blank: "analysis_selection_heatmap_param_x_blank",
          missing: "analysis_selection_heatmap_param_x_missing",
          nonFinite: "analysis_selection_heatmap_value_x_invalid",
          zero: "analysis_selection_heatmap_value_x_zero",
          narrow: "analysis_selection_heatmap_values_x_few",
        }, limits, HEATMAP_SWEEP_POINTS, 3);
      if (!x.ok) return x;
      const y = catalogueSeed(input.sweepParamY)
        ? resolveSeedSweep(input.seedSweep, HEATMAP_SWEEP_POINTS, 3)
        : resolveNamedParam(params, input.sweepParamY, {
          blank: "analysis_selection_heatmap_param_y_blank",
          missing: "analysis_selection_heatmap_param_y_missing",
          nonFinite: "analysis_selection_heatmap_value_y_invalid",
          zero: "analysis_selection_heatmap_value_y_zero",
          narrow: "analysis_selection_heatmap_values_y_few",
        }, limits, HEATMAP_SWEEP_POINTS, 3);
      if (!y.ok) return y;
      if (x.name === y.name) {
        return { ok: false, error: "analysis_selection_heatmap_axes_identical" };
      }
      return {
        ok: true,
        label,
        selection: {
          analysis: "heatmap",
          sweep: {
            sweepParamX: x.name,
            parameterValueX: x.value,
            sweepParamY: y.name,
            parameterValueY: y.value,
            xAxis: x.axis,
            yAxis: y.axis,
          },
        },
      };
    }
    default: {
      const _exhaustive: never = input.analysis;
      return {
        ok: false,
        error: `analysis_selection_kind_unsupported:${String(_exhaustive)}`,
      };
    }
  }
}
