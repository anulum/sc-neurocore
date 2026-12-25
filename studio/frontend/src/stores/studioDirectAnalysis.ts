// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Direct analysis lifecycle and experiment ownership

import { studioAnalysisFailureState, studioAnalysisStartState, studioRunRefusalState } from "../studioAnalysisState";
import { studioExperimentKey } from "../studioExperimentKey";
import { withResultInputs } from "../studioResultInputs";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import type { StudioState } from "./studioTypes";

/**
 * Run an analysis, retaining plots but accepting only current outcomes.
 *
 * A request made while another run holds the Studio is refused, and said so,
 * leaving that run and its evidence unchanged. Accepted requests withdraw completion
 * until success. Obsolete responses cannot replace current results or errors.
 * This owns request lifecycle, not analysis algorithms or request construction.
 *
 * @param get - Read the current store, including changes during the await.
 * @param set - Apply patches without replacing unrelated state.
 * @param request - Build and execute the analysis from its captured state.
 * @param tab - The view of the analysis, opened when it starts.
 * @param identity - Request-specific identity, including any extra inputs.
 */
export async function runStoreDirectAnalysis(
  get: () => StudioState,
  set: (patch: Partial<StudioState>) => void,
  request: (state: StudioState) => Promise<Partial<StudioState>>,
  tab: NonNullable<Parameters<typeof studioAnalysisStartState>[0]>,
  identity: (state: StudioState) => string = (snapshot) => studioExperimentKey(studioSimulationConfigInput(snapshot)),
): Promise<void> {
  const state = get();
  const refusal = studioRunRefusalState(state);
  if (refusal !== null) {
    set(refusal);
    return;
  }
  set({ ...studioAnalysisStartState(tab), ...runBegunState(tab, state), analysisExperimentKey: null });
  let requestedKey: string | null = null;
  try {
    requestedKey = identity(state);
    const patch = await request(state);
    if (identity(get()) !== requestedKey) {
      set(runWithdrawnState(tab, get()));
      return;
    }
    set({ ...withResultInputs(patch, requestedKey, get()), error: null, isSimulating: false, analysisExperimentKey: requestedKey });
  } catch (error: unknown) {
    let failure = error;
    try {
      if (requestedKey !== null
        && identity(get()) !== requestedKey) {
        set(runWithdrawnState(tab, get()));
        return;
      }
    } catch (currentInputError: unknown) {
      failure = currentInputError;
    }
    set({ ...studioAnalysisFailureState(failure), analysisExperimentKey: null });
  }
}
