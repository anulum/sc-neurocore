// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Heatmap parameter selection ownership

import type { HeatmapResponse } from "./api/client";
import { compilerConfigurationInvalidatedState } from "./compilerStoreState";
import { heatmapRate } from "./heatmapMeasurements";
import { studioBusyRefusalState } from "./studioAnalysisState";
import { studioAnalysisKey } from "./studioExperimentKey";
import { seedState } from "./studioInputState";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import type { StudioState } from "./stores/studioTypes";
import { failureText } from "./failureText";

/**
 * Replay a cell from the current heatmap and invalidate compiled derivatives.
 *
 * @param heatmap - Exact result rendered by the clicked canvas.
 * @param xi - Horizontal cell index.
 * @param yi - Vertical cell index.
 * @param get - Read current experiment and request state.
 * @param set - Apply the parameter pair and invalidation atomically.
 */
export async function selectStudioHeatmapPoint(
  heatmap: HeatmapResponse, xi: number, yi: number,
  get: () => StudioState, set: (patch: Partial<StudioState>) => void,
): Promise<void> {
  const state = get();
  if (state.isSimulating) {
    set(studioBusyRefusalState());
    return;
  }
  try {
    if (state.heatmapResult === heatmap && state.heatmapExperimentKey === null) {
      throw new Error("A later run of this heatmap was refused, failed or has not finished. Run the sweep again before selecting a point.");
    }
    if (state.heatmapResult !== heatmap
      || state.heatmapExperimentKey !== studioAnalysisKey(studioSimulationConfigInput(state), "heatmap", state)) {
      throw new Error("This heatmap was computed with other settings than those on the page now. Run the sweep again before selecting a point.");
    }
    const params = state.sourceMode === "model" ? state.modelParams : state.odeParams;
    const x = heatmap.x_values[xi], y = heatmap.y_values[yi];
    const seedAxis = state.sourceMode === "model" && heatmap.randomness?.seed === null
      ? [heatmap.param_x, heatmap.param_y].find((name) => name === "seed") : undefined;
    const hasParameter = (name: string) => name === seedAxis || Object.hasOwn(params, name);
    if (!Number.isInteger(xi) || !Number.isInteger(yi) || x === undefined || y === undefined
      || !Number.isFinite(x) || !Number.isFinite(y) || heatmap.param_x === heatmap.param_y
      || !hasParameter(heatmap.param_x) || !hasParameter(heatmap.param_y)) {
      throw new Error("Heatmap point requires finite values for two existing parameters.");
    }
    if (heatmapRate(heatmap, xi, yi) === null) {
      throw new Error("This cell has no measured firing rate. Run the sweep again.");
    }
    if (heatmap.randomness === undefined && (state.trial === "fresh" || state.seed !== null)) {
      throw new Error("This heatmap has no recorded seed. Run the sweep again before selecting a point.");
    }
    const selected = state.sourceMode === "model"
      ? { modelParams: { ...state.modelParams, [heatmap.param_x]: x, [heatmap.param_y]: y } }
      : { odeParams: { ...state.odeParams, [heatmap.param_x]: x, [heatmap.param_y]: y } };
    const seed = seedAxis === undefined ? heatmap.randomness?.seed : heatmap.param_x === "seed" ? x : y;
    if (seedAxis !== undefined && !Number.isSafeInteger(seed)) {
      throw new Error("This heatmap point has no exact seed coordinate.");
    }
    const replay = seed === undefined || seed === null
      ? {} : { ...seedState(seed, selected.modelParams), trial: "replay" as const };
    set({ ...compilerConfigurationInvalidatedState(), activeTab: "trace", ...selected, ...replay });
    await get().runSimulation();
  } catch (error: unknown) {
    set({ error: failureText(error) });
  }
}
