// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio Zustand store
// Async heavy-analysis orchestration for the Studio store.

import type { AnalysisJobKind } from "../api/client";
import type { ModelParameters } from "../modelInputs";
import { sameAnalysisRefusalState } from "../panelAnalysis";
import { modelDefaultParameters } from "../modelSelectionStoreState";
import { buildStudioAnalysisJobSelection } from "../studioAnalysisJobSelection";
import { runStudioAnalysisJob } from "../studioAnalysisJobRunner";
import { studioAnalysisFailureState, studioRunRefusalState } from "../studioAnalysisState";
import { requireStudioEquations } from "../studioEquationText";
import type { SimulationSeed } from "../simulationSeed";
import { studioAnalysisKey } from "../studioExperimentKey";
import { withResultInputs } from "../studioResultInputs";
import type { StudioSimulationConfigInput } from "../studioSimulationConfig";
import { studioAnalysisResultViewTab } from "../studioAnalysisResultSink";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import type { StudioState } from "./studioTypes";
import type { StudioSeedSweepContext, StudioSweepLimit } from "../studioAnalysisJobSelection";
import { studioStageExperimentKey } from "./studioStageFailure";

/**
 * Whether the settings on the page are still those of the run on view.
 *
 * @param state - The page's settings and its result.
 * @returns Whether the page describes that run.
 */
function describesRunOnView(state: StudioState): boolean {
  return state.resultExperimentKey !== null && state.resultExperimentKey === studioStageExperimentKey(state);
}

/**
 * The seed that the run on view drew for itself.
 *
 * A request that asks for a fresh trial draws again, so nothing the page asks for later repeats this run without it.
 *
 * @param state - The page's settings and its result.
 * @returns The seed, or `null` when the run on view drew none.
 */
export function drawnSeedOnView(state: StudioState): SimulationSeed | null {
  const randomness = state.result?.experiment?.randomness;
  return randomness?.seed_source === "drawn" && describesRunOnView(state) ? randomness.seed : null;
}

/**
 * Use the active model's seed range and the current experiment's exact seed.
 *
 * @param state - Selected model, inputs and the previously measured result.
 * @returns The available seed axis context.
 */
export function studioSeedSweepContext(state: StudioState): StudioSeedSweepContext | null {
  if (state.sourceMode !== "model" || state.modelDetail?.name !== state.selectedModelName) return null;
  const domain = state.modelDetail.seed_sweep;
  if (!domain) return null;
  const seed = state.seed ?? state.modelParams.seed;
  if (seed !== undefined) return { domain, seed };
  const recorded = describesRunOnView(state) ? state.result?.experiment?.randomness.seed : null;
  return { domain, seed: recorded ?? domain.default };
}

/**
 * Take the simulation configuration out of the store.
 *
 * Named fields rather than a spread, so a field added to the store does not
 * silently become part of every analysis request.
 *
 * @param s - The store's current state.
 * @returns The configuration a run is built from.
 */
export function simulationConfigInput(s: StudioState): StudioSimulationConfigInput {
  return {
    sourceMode: s.sourceMode,
    selectedModelName: s.selectedModelName,
    modelParams: s.modelParams,
    equations: s.equations,
    threshold: s.threshold,
    reset: s.reset,
    detection: s.detection,
    odeParams: s.odeParams,
    odeInit: s.odeInit,
    dt: s.dt,
    duration: s.duration,
    current: s.current,
    protocol: s.protocol,
    frequencyHz: s.frequencyHz,
    seed: s.seed,
    trial: s.trial,
  };
}

/**
 * Give the value of everything that can be swept.
 *
 * An experiment can leave a parameter to its model, as one that was saved before the model had it.
 *
 * @param state - The store as it stands.
 * @returns The values by name, the model's own where the experiment sets none.
 */
export function studioSweepValues(
  { modelDetail, modelParams, odeParams, sourceMode }: Pick<StudioState, "modelDetail" | "modelParams" | "odeParams" | "sourceMode">,
): ModelParameters {
  if (sourceMode === "ode") return odeParams;
  return modelDetail === null ? modelParams : { ...modelDefaultParameters(modelDetail), ...modelParams };
}

/**
 * Give what the open model says of the values that its parameters take.
 *
 * @param state - The store as it stands.
 * @returns The limits by name; none for equations, or while the model's details are not there.
 */
export function studioSweepLimits(
  { modelDetail, sourceMode }: Pick<StudioState, "modelDetail" | "sourceMode">,
): Record<string, StudioSweepLimit> {
  if (sourceMode === "ode" || modelDetail === null) return {};
  const ranges = new Map(modelDetail.params.map(({ name, range }) => [name, range]));
  return Object.fromEntries(Object.entries(modelDetail.parameter_kinds ?? {})
    .map(([name, kind]) => [name, { range: ranges.get(name) ?? null, whole: kind === "int" }]));
}

/**
 * Derive the identity of an analysis or report invalid input without submitting.
 *
 * @param kind - The analysis.
 * @param state - The current experiment configuration.
 * @param set - Reports invalid configuration and withdraws completion evidence.
 * @returns The key, or null when the configuration cannot be identified.
 */
function analysisKeyOrFailure(
  kind: AnalysisJobKind,
  state: StudioState,
  set: (partial: Partial<StudioState>) => void,
): string | null {
  try {
    return studioAnalysisKey(simulationConfigInput(state), kind, state);
  } catch (error: unknown) {
    set({ ...studioAnalysisFailureState(error), analysisExperimentKey: null });
    return null;
  }
}

/**
 * Run one heavy analysis as a job, and write its result into the store.
 *
 * These are the analyses that take long enough to need a job rather than a
 * request. An analysis asked for while a run is already in flight is refused,
 * and said so, since two sets of results would race for the same fields. So is
 * one that the toolbar has running with the same settings. A sweep with a
 * parameter missing is refused by the selection, which names the axis to
 * choose. Equations that cannot be read are refused before that.
 *
 * Settings the experiment key cannot hold, such as an equation with an unpaired
 * surrogate or an infinite drive, are reported in the store, whether they were
 * there before the run or were written while it was in flight. The runner
 * writes every other failure, a refused request included, so none is written
 * again here: a second would replace its specific message with this one's.
 *
 * @param kind - Which analysis to run.
 * @param get - Reads the store.
 * @param set - Writes to the store.
 */
export async function runStoreHeavyAnalysis(
  kind: AnalysisJobKind,
  get: () => StudioState,
  set: (partial: Partial<StudioState>) => void,
): Promise<void> {
  const s = get();
  const refusal = studioRunRefusalState(s);
  if (refusal !== null) {
    // Say so rather than lose the request without a word.
    set(refusal);
    return;
  }
  if (kind === "heatmap") set({ heatmapExperimentKey: null });
  try {
    requireStudioEquations(s);
  } catch (error: unknown) {
    set({ ...studioAnalysisFailureState(error), analysisExperimentKey: null });
    return;
  }
  const selection = buildStudioAnalysisJobSelection({
    analysis: kind,
    sourceMode: s.sourceMode,
    modelParams: studioSweepValues(s),
    odeParams: s.odeParams,
    sweepParam: s.sweepParam,
    sweepParamY: s.sweepParamY,
    sweepLimits: studioSweepLimits(s),
    seedSweep: studioSeedSweepContext(s),
  });
  if (!selection.ok) {
    set({ ...studioAnalysisFailureState(selection.error), analysisExperimentKey: null });
    return;
  }
  // Only a successful result patch may attest this experiment. Start/failure
  // patches must not relabel a historical result as a newly completed analysis.
  const requestedKey = analysisKeyOrFailure(kind, s, set);
  if (requestedKey === null) return;
  const repeated = sameAnalysisRefusalState(s.panelAnalysis, { experiment: requestedKey, kind });
  if (repeated !== null) {
    set(repeated);
    return;
  }
  const view = studioAnalysisResultViewTab(kind);
  set(runBegunState(view, s));
  let title = "";
  await runStudioAnalysisJob(
    { simulation: simulationConfigInput(s), selection: selection.selection },
    {
      // A service that does not answer, or cannot tell the state, is why a run seems to take so long.
      onState: ({ phase }) => {
        const busyWith = phase === "unknown" ? `${title} (state not known, asking again)` : title;
        if (get().busyWith !== busyWith) set({ busyWith });
      },
      applyPatch: (patch) => {
        if ("busyWith" in patch) title = patch.busyWith;
        const key = analysisKeyOrFailure(kind, get(), set);
        if (key !== requestedKey) {
          // Settings without an identity have been reported already.
          if (!patch.isSimulating) set(key === null ? { isSimulating: false } : runWithdrawnState(view, get()));
          return;
        }
        // The result sink clears error and ends the run only after validation;
        // start patches are busy, and failure patches carry a non-null error.
        const completed = !patch.isSimulating && "error" in patch && patch.error === null;
        set({ ...(completed ? withResultInputs(patch, requestedKey, get()) : patch), analysisExperimentKey: completed ? requestedKey : null,
          ...(kind === "heatmap" ? { heatmapExperimentKey: completed ? requestedKey : null } : {}) });
      },
    },
  );
}
