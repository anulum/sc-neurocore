// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Trace exports and spike-triggered averages from the current run

import type { StudioState } from "./studioTypes";
import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { characterisationSvg } from "../characterisationSvg";
import type { SimulationExportKind } from "../simulationExports";
import { simulationExportPlan } from "../simulationExports";
import { fullTraceUnavailableReason } from "../simulationRaw";
import { frequencyResponseArtefact } from "../frequencyResponsePresentation";
import { studioAnalysisErrorState, studioSTAResultState } from "../studioAnalysisState";
import { OUTDATED_EXPORT, studioExportIsOutdated } from "../studioResultInputs";

/**
 * Export the frequency response, characterisation image, or current simulation trace.
 *
 * @param kind - Requested file format.
 * @param get - Read the current public store state.
 * @param set - Apply a result or user-visible explanation.
 */
export function exportStudioTrace(
  kind: SimulationExportKind,
  get: () => StudioState,
  set: (patch: Partial<StudioState>) => void,
): void {
  if (studioExportIsOutdated(kind, get())) {
    set(studioAnalysisErrorState(OUTDATED_EXPORT));
    return;
  }
  const { activeTab, charResult, freqResult, isSimulating, result } = get();
  if (activeTab === "freq") {
    if (freqResult === null) {
      set(studioAnalysisErrorState("Measure a frequency response before exporting it."));
    } else if (kind === "svg") {
      set(studioAnalysisErrorState("Download the frequency response as JSON or CSV."));
    } else {
      const artefact = frequencyResponseArtefact(kind, freqResult);
      downloadBrowserArtefact(artefact.blob, artefact.filename);
    }
    return;
  }
  if (kind === "svg" && activeTab === "characterize") {
    if (charResult === null || isSimulating) {
      set(studioAnalysisErrorState("No completed characterisation is available to export."));
      return;
    }
    const image = new Blob([characterisationSvg(charResult, get())], { type: "image/svg+xml;charset=utf-8" });
    downloadBrowserArtefact(image, "characterisation.svg");
    return;
  }
  const plan = simulationExportPlan(kind, result);
  if (plan.available) {
    plan.writeArtefact();
  } else {
    if (plan.reason !== undefined) set(studioAnalysisErrorState(plan.reason));
    plan.runFallback();
  }
}

/**
 * Average full-resolution state samples on the run's original spike clock.
 *
 * @param get - Read the current public store state.
 * @param set - Apply the average or a user-visible explanation.
 */
export function computeStudioSTA(
  get: () => StudioState,
  set: (patch: Partial<StudioState>) => void,
): void {
  const { result } = get();
  if (result === null) return;
  const reason = fullTraceUnavailableReason(result);
  if (reason !== null) {
    set(studioAnalysisErrorState(`Spike-triggered average requires full-resolution traces. ${reason}`));
    return;
  }
  const state = studioSTAResultState(result);
  if (state !== null) {
    set(state);
  } else if (result.spikes.length >= 3) {
    set(studioAnalysisErrorState("No complete spike window. Check the time step and record a longer trace."));
  }
}
