// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Simulation outcome ownership

import { simulateModel, simulateODE } from "../api/client";
import { studioExperimentKey } from "../studioExperimentKey";
import { withResultInputs } from "../studioResultInputs";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { studioSimulationConfig } from "../studioSimulationConfig";
import { studioAnalysisStartState, studioAnalysisIdleState, studioModelRefusalState,
  studioAnalysisFailureState, studioSimulationResultState, unopenedModel } from "../studioAnalysisState";
import type { StudioState } from "./studioTypes";

/**
 * Accept simulation outcomes only for the experiment that submitted them.
 *
 * Retain historical traces while withdrawing completion on a rerun. Invalid
 * input is reported through store state, including for fire-and-forget callers.
 * A simulation asked for while another run holds the Studio does not change
 * that run or its evidence: it waits for the Studio to be free and then runs
 * once, with the settings as they are then. One asked for while the chosen
 * model is still loading waits for its details in the same way. Every request
 * made meanwhile shares that run, so the last edit is what gets simulated.
 *
 * @param get - Read live experiment inputs across the transport await.
 * @param set - Apply owned result, error and busy-state patches.
 * @returns Settles when this simulation, or the waiting one it joined, has run.
 */
export async function runStoreSimulation(
  get: () => StudioState, set: (patch: Partial<StudioState>) => void,
): Promise<void> {
  const state = get();
  const opening = unopenedModel(state);
  if (opening === "failed") {
    set(studioModelRefusalState(state.selectedModelName, opening));
    return;
  }
  const waiting = waitingSimulations.get(get);
  if (waiting !== undefined) return waiting;
  if (state.isSimulating || opening === "loading") return simulationWhenFree(get, set);
  set({ ...studioAnalysisStartState(), resultExperimentKey: null });
  let key: string | null = null;
  try {
    const input = studioSimulationConfigInput(state);
    key = studioExperimentKey(input);
    const config = studioSimulationConfig(input);
    const result = state.sourceMode === "model" && state.selectedModelName
      ? await simulateModel(config) : await simulateODE(config);
    if (studioExperimentKey(studioSimulationConfigInput(get())) !== key) {
      set(studioAnalysisIdleState()); return;
    }
    // The run takes the average around its spikes away, so its inputs are recorded for the next average too:
    // that one is computed from this trace, whatever the settings are by then.
    set({ ...withResultInputs(studioSimulationResultState(result), key, get()), resultExperimentKey: key });
  } catch (error: unknown) {
    let failure = error;
    try {
      if (key !== null && studioExperimentKey(studioSimulationConfigInput(get())) !== key) {
        set(studioAnalysisIdleState()); return;
      }
    } catch (inputError: unknown) { failure = inputError; }
    set(studioAnalysisFailureState(failure));
  }
}

/** The simulation each store has waiting for the Studio to be free, shared by every request made meanwhile. */
const waitingSimulations = new WeakMap<() => StudioState, Promise<void>>();

/** How often a waiting simulation looks whether the run holding the Studio is over. */
const FREE_CHECK_MS = 25;

/**
 * Run the simulation once the run holding the Studio is over, and the chosen model is there.
 *
 * Any run may hold the Studio, and each ends in its own way, so the wait looks
 * at the busy flag rather than at one runner's end.
 *
 * @param get - Reads the store.
 * @param set - Writes to the store.
 * @returns Settles when the waiting simulation has run.
 */
function simulationWhenFree(get: () => StudioState, set: (patch: Partial<StudioState>) => void): Promise<void> {
  set({ simulationQueued: true });
  const run = (async () => {
    while (get().isSimulating || unopenedModel(get()) === "loading") await new Promise((resolve) => { setTimeout(resolve, FREE_CHECK_MS); });
    waitingSimulations.delete(get);
    set({ simulationQueued: false });
    // The choice of a model that could not be loaded has just said why, and there is nothing to run.
    if (unopenedModel(get()) === "failed") return;
    await runStoreSimulation(get, set);
  })();
  waitingSimulations.set(get, run);
  return run;
}
