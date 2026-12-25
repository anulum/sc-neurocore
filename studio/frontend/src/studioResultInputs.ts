// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what each result on the page was computed with

/**
 * A result stays on the page after the reader has changed the settings that it
 * was computed with. Its plot, its description and its table go on saying what
 * it says, so they also have to say that the page has moved on. One rule does
 * that for every result: whoever puts a result on the page records its inputs,
 * and a view compares them with what the page holds now.
 */

import { canonicalSealText } from "./evidenceSeal";
import { studioComparisonKey, type StudioComparisonSource } from "./studioComparison";
import { studioAnalysisKey, studioExperimentKey, studioKeyOrNull, studioPrecisionKey, type StudioSweepAxes } from "./studioExperimentKey";
import { milliseconds } from "./studioRunSteps";
import { studioOtherModelConfig } from "./studioSimulationConfig";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import type { SimulationExportKind } from "./simulationExports";
import type { StudioState } from "./stores/studioTypes";

/** Said wherever a result is shown whose inputs are not those of the page any more. */
export const OUTDATED_RESULT = "Computed with other settings than those on the page now. Run it again to bring it up to date.";

/** Said instead of saving such a result as a file. */
export const OUTDATED_EXPORT = "This result was computed with other settings than those on the page now. Set them back, or run it again, to save it.";

/**
 * Identify the experiment on the page.
 *
 * @param state - The store as it stands.
 * @returns Its identity.
 */
const experiment = (state: StudioResultInputsSource): string => studioExperimentKey(studioSimulationConfigInput(state));

/** A result that depends on settings of the page, by its field in the store. */
export type StudioResultName = "bifResult" | "charResult" | "compareResult" | "fiResult" | "freqResult" | "heatmapResult"
  | "multiResults" | "networkResult" | "nullclineResult" | "precResult" | "result" | "sensResult" | "staResult";

/** What the page holds of the inputs of its results. */
export interface StudioResultInputsSource
  extends StudioComparisonSource, StudioSweepAxes, Pick<StudioState, "modelDetail" | "modelQFormat" | "networkParams"> {}

/** What the results on the page were computed with; `null` for inputs that have no identity. */
export type StudioResultInputs = Partial<Record<StudioResultName, string | null>>;

/** What each result depends on, as the page holds it now. */
const INPUTS_NOW: Record<StudioResultName, (state: StudioResultInputsSource) => string> = {
  bifResult: (state) => studioAnalysisKey(studioSimulationConfigInput(state), "bifurcation", state),
  charResult: experiment,
  compareResult: studioComparisonKey,
  fiResult: experiment,
  freqResult: experiment,
  heatmapResult: (state) => studioAnalysisKey(studioSimulationConfigInput(state), "heatmap", state),
  // Several models run with their own parameters and share only these.
  multiResults: (state) => canonicalSealText(studioOtherModelConfig(studioSimulationConfigInput(state), "any", true)),
  networkResult: (state) => canonicalSealText(studioNetworkRequest(state)),
  nullclineResult: experiment,
  precResult: (state) => studioPrecisionKey(studioSimulationConfigInput(state), state.modelQFormat),
  result: experiment,
  sensResult: experiment,
  staResult: experiment,
};

/** The result that a view shows; every view that is not listed shows the run itself. */
const SHOWN_IN: Partial<Record<StudioState["activeTab"], StudioResultName>> = {
  bifurcation: "bifResult",
  characterize: "charResult",
  compare: "compareResult",
  "fi-curve": "fiResult",
  freq: "freqResult",
  heatmap: "heatmapResult",
  multi: "multiResults",
  network: "networkResult",
  precision: "precResult",
  sensitivity: "sensResult",
  sta: "staResult",
};

/**
 * Build the request for a network run from the page.
 *
 * Catalogue steps can be in seconds. The network API always takes milliseconds.
 *
 * @param state - The store as it stands.
 * @returns The request body.
 */
export function studioNetworkRequest(
  { dt, duration, modelDetail, networkParams, sourceMode }: StudioResultInputsSource,
): StudioState["networkParams"] & { dt: number; duration: number } {
  return { ...networkParams, duration, dt: sourceMode === "model" && modelDetail?.clock?.unit === "s" ? milliseconds(dt) : dt };
}

/**
 * Identify what a result would be computed with now.
 *
 * @param name - The result.
 * @param state - The store as it stands.
 * @returns The identity, or `null` when the settings have none.
 */
export function studioResultInputsNow(name: StudioResultName, state: StudioResultInputsSource): string | null {
  return studioKeyOrNull(() => INPUTS_NOW[name](state));
}

/**
 * Put results on the page together with what they were computed with.
 *
 * @param patch - What is written to the store, with one result or more.
 * @param inputs - The identity of the inputs, taken when the results were asked for.
 * @param state - The store as it stands, whose other results keep their inputs.
 * @returns The patch with the inputs of its results.
 */
export function withResultInputs(
  patch: Partial<StudioState>, inputs: string | null, { resultInputs }: StudioState,
): Partial<StudioState> {
  const written = Object.keys(INPUTS_NOW).filter((name) => name in patch);
  return { ...patch, resultInputs: { ...resultInputs, ...Object.fromEntries(written.map((name) => [name, inputs])) } };
}

/**
 * Tell whether a result on the page was computed with other settings.
 *
 * @param name - The result.
 * @param state - The store as it stands.
 * @returns Whether it was. A result whose inputs nobody recorded is not said to be outdated.
 */
function resultIsOutdated(name: StudioResultName, state: StudioState): boolean {
  const recorded = state.resultInputs[name];
  if (state[name] === null || recorded === undefined) return false;
  return recorded === null || recorded !== studioResultInputsNow(name, state);
}

/**
 * Tell whether the view on the page shows a result that was computed with other settings.
 *
 * @param state - The store as it stands.
 * @returns Whether it does.
 */
export function studioViewIsOutdated(state: StudioState): boolean {
  return resultIsOutdated(SHOWN_IN[state.activeTab] ?? "result", state);
}

/**
 * Say of a file that it does not hold what the view shows.
 *
 * @param kind - The format of the file.
 * @param activeTab - The view.
 * @returns The end of a sentence about the file, empty where it holds what the view shows.
 */
export function studioExportRemark(kind: SimulationExportKind, activeTab: StudioState["activeTab"]): string {
  const ofTheView = activeTab === "freq" || (activeTab === "characterize" && kind === "svg");
  return ofTheView || SHOWN_IN[activeTab] === undefined ? "" : ", not the result of this view";
}

/**
 * Tell whether a file saved now would hold a result that was computed with other settings.
 *
 * The frequency response and the picture of a characterisation are files of their own view; every
 * other view saves the run.
 *
 * @param kind - The format of the file.
 * @param state - The store as it stands.
 * @returns Whether it would.
 */
export function studioExportIsOutdated(kind: SimulationExportKind, state: StudioState): boolean {
  if (state.activeTab === "freq") return resultIsOutdated("freqResult", state);
  return resultIsOutdated(state.activeTab === "characterize" && kind === "svg" ? "charResult" : "result", state);
}
