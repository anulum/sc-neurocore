// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the analysis that the toolbar has running

/**
 * An analysis can be started in the toolbar, which follows the job in a session
 * of its own, or by an action of the store: an example, or the guided flow. The
 * toolbar writes down here what it has running, at the press and not when the
 * page is drawn again, so that nothing starts the same analysis a second time.
 */

import type { AnalysisJobKind } from "./api/client";
import { studioAnalysisErrorState, type StudioAnalysisErrorStatePatch } from "./studioAnalysisState";
import { studioAnalysisKey, studioKeyOrNull, type StudioSweepAxes } from "./studioExperimentKey";
import { studioSimulationConfigInput, type StudioSimulationConfigSource } from "./studioSimulationConfigInput";

/** An analysis that was started in the toolbar and still runs. */
export interface PanelAnalysis {
  /** What it was started with, as `studioAnalysisKey` identifies it. */
  experiment: string;
  kind: AnalysisJobKind;
}

/**
 * Whether the toolbar has an analysis running of what is on the page now.
 *
 * The result of one of other settings, such as those of the model before, does
 * not come to the page, so nothing on it waits for that one.
 *
 * @param state - The store as it stands.
 * @returns Whether its result belongs to the page.
 */
export function panelAnalysisOnView(state: StudioSimulationConfigSource & StudioSweepAxes & { panelAnalysis: PanelAnalysis | null }): boolean {
  const running = state.panelAnalysis;
  if (running === null) return false;
  return studioKeyOrNull(() => studioAnalysisKey(studioSimulationConfigInput(state), running.kind, state)) === running.experiment;
}

/** What an analysis is told that runs already. */
export const SAME_ANALYSIS_REFUSAL = "This analysis is already running; its result comes to this page when it has finished.";

/**
 * Refuse an analysis that the toolbar has running with the same settings.
 *
 * One of other settings is another analysis, and may run beside it.
 *
 * @param running - What the toolbar has running, or null.
 * @param asked - The analysis that is to start.
 * @returns The patch with the reason, or null when nothing keeps it from starting.
 */
export function sameAnalysisRefusalState(running: PanelAnalysis | null, asked: PanelAnalysis): StudioAnalysisErrorStatePatch | null {
  return running?.kind === asked.kind && running.experiment === asked.experiment
    ? studioAnalysisErrorState(SAME_ANALYSIS_REFUSAL) : null;
}
