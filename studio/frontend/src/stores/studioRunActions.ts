// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation and analysis run actions

import { runStoreSimulation } from "./studioSimulation";
import { equationProblem, requireStudioEquations } from "../studioEquationText";
import { studioNullclineRanges } from "../studioNullclineRanges";
import {
  fetchPrecision,
  fetchCompare,
  fetchNullclines,
  fetchFreqResponse,
  fetchMultiSimulate,
  importTrace,
  simulateNetwork,
} from "../api/client";
import { studioTraceImportRequest } from "../studioTraceImport";
import {
  studioFrequencyResponseRequest,
  studioNullclineRequest,
  studioPrecisionRequest,
  studioSimulationConfig,
} from "../studioSimulationConfig";
import {
  studioAnalysisErrorState,
  studioAnalysisFailureState,
  studioAnalysisStartState,
  studioRunRefusalState,
  studioCompareResultState,
  studioFrequencyResultState,
  studioImportedTraceState,
  studioMultiResultsState,
  studioNetworkResultState,
  studioNullclineResultState,
  studioPrecisionResultState,
} from "../studioAnalysisState";
import { computeStudioSTA } from "./studioTraceActions";
import { runStoreCharacterize } from "./studioCharacterize";
import { networkParamState } from "../studioInputState";
import { stepMilliseconds } from "../studioRunSteps";
import { runStoreDirectAnalysis } from "./studioDirectAnalysis";
import { runStoreHeavyAnalysis, simulationConfigInput } from "./studioHeavyAnalysis";
import { scheduleStudioAutoSimulation, type StudioAutoSimulationTimer } from "../studioAutoSimulation";
import { studioComparisonKey } from "../studioComparison";
import { studioExperimentKey, studioPrecisionKey, studioResultIsCurrent } from "../studioExperimentKey";
import { studioNetworkRequest, studioResultInputsNow, withResultInputs } from "../studioResultInputs";
import { studioOtherModelRequest } from "../studioOtherModelRequest";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import { studioStageSet } from "./studioStageFailure";
import type { StudioState, StudioStoreActions } from "./studioTypes";
import { askedNow } from "../personAtPage";

/**
 * Give the time between two samples of the experiment that is open, as it is set.
 *
 * @param state - The store as it stands.
 * @returns The time in milliseconds.
 */
function setStep({ dt, modelDetail, sourceMode }: StudioState): number {
  return stepMilliseconds(dt, sourceMode === "model" ? modelDetail : null);
}

/**
 * The pending auto-simulation, if one is scheduled.
 *
 * Module-level rather than in the store because it is a timer handle, not
 * state: nothing renders from it, and putting it in the store would make every
 * keystroke that reschedules a run also re-render every subscriber.
 */
let debounceTimer: StudioAutoSimulationTimer | null = null;

/**
 * The run actions: simulating the current model, and simulating it again shortly after each edit,
 * and the analyses built on simulation: the f-I curve, bifurcation, sensitivity, fixed-point
 * precision, the parameter heatmap, characterisation, several models side by side, the network run
 * and its parameters, an imported CSV trace, a comparison with a second configuration, nullclines,
 * the frequency response and the spike-triggered average.
 */
export type StudioRunActions = Pick<StudioStoreActions,
  "autoSimulate" | "runSimulation" | "runFICurve" | "runBifurcation" | "runSensitivity" | "runPrecision" | "runHeatmap" | "runCharacterize" | "runMultiSimulate" | "setNetworkParam" | "runNetwork" | "importCSV" | "runCompare" | "runNullclines" | "runFreqResponse" | "computeSTA">;

/**
 * Bind these actions to the Studio store.
 *
 * The run actions: simulating the current model, and simulating it again shortly after each edit,
 * and the analyses built on simulation: the f-I curve, bifurcation, sensitivity, fixed-point
 * precision, the parameter heatmap, characterisation, several models side by side, the network run
 * and its parameters, an imported CSV trace, a comparison with a second configuration, nullclines,
 * the frequency response and the spike-triggered average. Each run goes through the stage it
 * belongs to, so a refusal or an outdated reply is handled there.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @returns The actions.
 */
export function createStudioRunActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
): StudioRunActions {
  // A later paste supersedes even a response already in transit.
  let importGeneration = 0;
  let importError: string | null = null;
  /**
   * Give the page what a run brought, unless the settings are others by now.
   *
   * @param view - The view that the run was for.
   * @param inputs - What it was asked for with.
   * @param patch - Its result or its refusal.
   */
  const deliver = (view: "multi" | "network", inputs: string | null, patch: Partial<StudioState>): void => {
    const now = studioResultInputsNow(view === "multi" ? "multiResults" : "networkResult", get());
    set(now === inputs ? patch : runWithdrawnState(view, get()));
  };
  return {
  autoSimulate: () => {
    debounceTimer = scheduleStudioAutoSimulation(debounceTimer, () => {
      // An equation that is being written is no run a person asked for. The editor says what is missing.
      if (get().sourceMode === "ode" && equationProblem(get()) !== null) return;
      void get().runSimulation();
    });
  },

  runSimulation: () => runStoreSimulation(get, studioStageSet("simulate", get, set)),

  runFICurve: () => runStoreHeavyAnalysis("fi_curve", get, studioStageSet("analyse", get, set)),

  runBifurcation: () => runStoreHeavyAnalysis("bifurcation", get, studioStageSet("analyse", get, set)),

  runSensitivity: () => runStoreHeavyAnalysis("sensitivity", get, studioStageSet("analyse", get, set)),

  runPrecision: () => runStoreDirectAnalysis(get, studioStageSet("analyse", get, set), async (s) => {
    if (s.sourceMode !== "ode") {
      throw new Error("Precision compare only for custom ODE mode");
    }
    const precResult = await fetchPrecision(
      studioPrecisionRequest(simulationConfigInput(s), s.modelQFormat),
    );
    return studioPrecisionResultState(precResult);
  }, "precision", (s) => studioPrecisionKey(simulationConfigInput(s), s.modelQFormat)),

  runHeatmap: () => runStoreHeavyAnalysis("heatmap", get, studioStageSet("analyse", get, set)),

  runCharacterize: () => {
    runStoreCharacterize(get, studioStageSet("analyse", get, set));
  },

  runMultiSimulate: async (modelNames) => {
    const s = get();
    const refusal = studioRunRefusalState(s);
    if (refusal !== null) {
      set(refusal);
      return;
    }
    const inputs = studioResultInputsNow("multiResults", s);
    set({ ...studioAnalysisStartState("multi"), ...runBegunState("multi", s) });
    try {
      const page = simulationConfigInput(s);
      const configs = await Promise.all(modelNames.slice(0, 4).map((name) => studioOtherModelRequest(page, name)));
      const multiResults = await fetchMultiSimulate(configs);
      deliver("multi", inputs, withResultInputs(studioMultiResultsState(multiResults), inputs, get()));
    } catch (e) { deliver("multi", inputs, studioAnalysisFailureState(e)); }
  },

  setNetworkParam: (key, value) => {
    set((s) => networkParamState(s.networkParams, key, value));
  },

  runNetwork: async () => {
    const s = get();
    const refusal = studioRunRefusalState(s);
    if (refusal !== null) {
      set(refusal);
      return;
    }
    const inputs = studioResultInputsNow("networkResult", s);
    set({ ...studioAnalysisStartState("network"), ...runBegunState("network", s) });
    try {
      const networkResult = await simulateNetwork({ ...studioNetworkRequest(s) });
      deliver("network", inputs, withResultInputs(studioNetworkResultState(networkResult), inputs, get()));
    } catch (e) { deliver("network", inputs, studioAnalysisFailureState(e)); }
  },

  importCSV: async (csv) => {
    const generation = ++importGeneration;
    const theirs = askedNow();
    try {
      const importedTrace = await importTrace(studioTraceImportRequest(csv, setStep(get())));
      if (generation !== importGeneration || !theirs()) return;
      const error = get().error;
      set({ ...studioImportedTraceState(importedTrace), error: error === importError ? null : error });
      importError = null;
    } catch (e) {
      if (generation !== importGeneration || !theirs()) return;
      // Worded as every other refused run is, so an error without a message still names itself.
      importError = studioAnalysisFailureState(e).error;
      set(studioAnalysisErrorState(importError));
    }
  },

  runCompare: (other) => runStoreDirectAnalysis(get, studioStageSet("analyse", get, set), async (s) => {
    const page = simulationConfigInput(s);
    const configB = typeof other === "string" ? await studioOtherModelRequest(page, other) : other;
    const compareResult = await fetchCompare(studioSimulationConfig(page), configB);
    return studioCompareResultState(compareResult);
  }, "compare", studioComparisonKey),

  runNullclines: () => runStoreDirectAnalysis(get, studioStageSet("analyse", get, set), async (s) => {
    requireStudioEquations(s);
    if (s.sourceMode !== "ode" || s.equations.length < 2) {
      throw new Error("Nullclines need 2+ variable ODE in custom mode");
    }
    const vars = Object.keys(s.odeInit);
    const [var0, var1] = vars;
    if (var0 === undefined || var1 === undefined) throw new Error("Nullclines need initial values for two variables");
    const ranges = studioNullclineRanges(s, var0, var1);
    const nullclineResult = await fetchNullclines(
      studioNullclineRequest({
        equations: s.equations,
        odeParams: s.odeParams,
        odeInit: s.odeInit,
        protocol: s.protocol,
        current: s.current,
        ranges,
        gridSize: 60,
      }),
    );
    return {
      ...studioNullclineResultState(nullclineResult),
      nullclineExperimentKey: studioExperimentKey(simulationConfigInput(s)),
    };
  }, "phase"),

  runFreqResponse: () => runStoreDirectAnalysis(get, studioStageSet("analyse", get, set), async (s) => {
    const input = simulationConfigInput(s);
    const cfg = studioSimulationConfig(input);
    const observedStep = studioResultIsCurrent(s.resultExperimentKey, studioExperimentKey(input))
      ? s.result?.observation?.dt : undefined;
    const freqResult = await fetchFreqResponse(studioFrequencyResponseRequest(cfg, s.current, observedStep ?? setStep(s)));
    return studioFrequencyResultState(freqResult);
  }, "freq"),

  computeSTA: () => { computeStudioSTA(get, set); },
  };
}
