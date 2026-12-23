// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio experiment export actions

import { fetchCodegen, fetchReplayNotebook, fetchReplayPack } from "../api/client";
import { studioExperimentKey } from "../studioExperimentKey";
import { studioExperimentExportRequest } from "../studioSimulationConfig";
import {
  studioAnalysisErrorState,
  studioAnalysisFailureState,
  studioCodegenResultState,
  studioCodegenStartState,
} from "../studioAnalysisState";
import { replayPackExport } from "../simulationExports";
import { exportStudioTrace } from "./studioTraceActions";
import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { askedNow, forWhoAsked } from "../personAtPage";
import { simulationConfigInput } from "./studioHeavyAnalysis";
import type { StudioState, StudioStoreActions } from "./studioTypes";
import { studioStageExperimentKey } from "./studioStageFailure";

/**
 * The experiment export actions: generating the Python script that reproduces the experiment, with
 * its one-line form, its replay script and its digest; downloading the replay pack and the replay
 * notebook; and exporting the trace as JSON, CSV or SVG.
 */
export type StudioExportActions = Pick<StudioStoreActions,
  "runCodegen" | "exportReplayPack" | "exportReplayNotebook" | "exportData" | "exportCSV" | "exportSVG">;

/**
 * What the page is set to run, once it is complete.
 *
 * @param s - The store as it stands.
 * @returns The experiment.
 * @throws {Error} While the details of the chosen model are still on their way.
 */
function chosenExperiment(s: StudioState): ReturnType<typeof simulationConfigInput> {
  if (s.sourceMode === "model" && s.modelDetail?.name !== s.selectedModelName) {
    throw new Error("Selected model is still loading");
  }
  return simulationConfigInput(s);
}

/**
 * Bind these actions to the Studio store.
 *
 * The experiment export actions: generating the Python script that reproduces the experiment, with
 * its one-line form, its replay script and its digest; downloading the replay pack and the replay
 * notebook; and exporting the trace as JSON, CSV or SVG. For a catalogue model, the exports that go
 * to the server wait until the selected model's details have arrived, so an export never describes
 * a model the Studio is still loading. What the server makes is for the person who asked: from the
 * moment they ask to sign out, no file is saved and nothing is written on the page.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @param versions - The per-store counters, of which `opened` counts the projects and sessions put on
 *   the page.
 * @returns The actions.
 */
export function createStudioExportActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
  versions: { opened: number },
): StudioExportActions {
  // A fresh trial may generate a different script even with identical inputs.
  let latestGeneration = 0;

  /**
   * Have the server make a file of the experiment, and save it for the person who asked.
   *
   * @param ask - Requests the file.
   * @param save - Saves what came, with the page as it was when it was asked for.
   */
  const saveExperimentFile = async <Made>(
    ask: (request: ReturnType<typeof studioExperimentExportRequest>) => Promise<Made>, save: (made: Made, s: StudioState) => void,
  ): Promise<void> => {
    const s = get();
    await forWhoAsked(
      () => ask(studioExperimentExportRequest(chosenExperiment(s))), (made) => { save(made, s); },
      (e) => { set(studioAnalysisErrorState(studioAnalysisFailureState(e).error)); },
    );
  };

  return {
  runCodegen: async () => {
    const generation = ++latestGeneration;
    const s = get(), { opened } = versions, theirs = askedNow();
    set({ ...studioCodegenStartState(), codeExperimentKey: null, ...studioCodegenResultState("", "", "", "") });
    let codeExperimentKey: string | null = null;
    let patch: Partial<StudioState>;
    try {
      const input = chosenExperiment(s);
      codeExperimentKey = studioExperimentKey(input);
      const res = await fetchCodegen(studioExperimentExportRequest(input));
      patch = { codeExperimentKey, ...studioCodegenResultState(
        res.script, res.oneliner, res.replay_script, res.experiment_sha256,
      ) };
    } catch (e) {
      // Worded as every other refused run is, so an error without a message still names itself.
      patch = studioAnalysisErrorState(studioAnalysisFailureState(e).error);
    }
    // Another person or another session may be at the same inputs by now, and has asked for no script.
    if (generation !== latestGeneration || !theirs() || versions.opened !== opened) return;
    if (codeExperimentKey !== null && codeExperimentKey !== studioStageExperimentKey(get())) return;
    set(patch);
  },

  exportReplayPack: () => saveExperimentFile(fetchReplayPack, (pack) => {
    const artefact = replayPackExport(pack);
    downloadBrowserArtefact(artefact.blob, artefact.filename);
  }),

  exportReplayNotebook: () => saveExperimentFile(fetchReplayNotebook, (notebook, s) => {
    const stem = s.sourceMode === "model" ? s.selectedModelName : "equations";
    downloadBrowserArtefact(
      new Blob([JSON.stringify(notebook, null, 1)], { type: "application/x-ipynb+json" }),
      `${stem}-replay.ipynb`,
    );
  }),

  exportData: () => { exportStudioTrace("json", get, set); },
  exportCSV: () => { exportStudioTrace("csv", get, set); },
  exportSVG: () => { exportStudioTrace("svg", get, set); },
  };
}
