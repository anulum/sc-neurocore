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

/** A named coordinate, with a bounded axis for a catalogue seed. */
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
 * Resolve one sweep parameter by name.
 *
 * Presence is checked with `hasOwnProperty` rather than by reading the
 * value, so a parameter that legitimately holds `0` is found and one
 * inherited from the prototype chain is not.
 *
 * @param params - The active parameter set.
 * @param rawName - The name as the reader typed it.
 * @param errors - The identifiers to refuse with: blank, missing, or not a
 *   finite number.
 * @returns The trimmed name and its value, or the refusal.
 */
function resolveNamedParam(
  params: ModelParameters,
  rawName: string,
  errors: { blank: string; missing: string; nonFinite: string; zero: string },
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
  return { ok: true, name, value };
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
        });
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
        });
      if (!x.ok) return x;
      const y = catalogueSeed(input.sweepParamY)
        ? resolveSeedSweep(input.seedSweep, HEATMAP_SWEEP_POINTS, 3)
        : resolveNamedParam(params, input.sweepParamY, {
          blank: "analysis_selection_heatmap_param_y_blank",
          missing: "analysis_selection_heatmap_param_y_missing",
          nonFinite: "analysis_selection_heatmap_value_y_invalid",
          zero: "analysis_selection_heatmap_value_y_zero",
        });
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
