// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Which workflow stage last failed, and for which experiment

/**
 * Remembering that a stage failed, so the guided workflow can say so.
 *
 * The store's `error` is one message for whatever ran last; it cannot tell the
 * workflow that compilation failed while simulation succeeded. A stage failure
 * names the stage and the experiment it failed under. The workflow shows it
 * only while that experiment is still the current one, so a failure never
 * outlives the inputs it was about, and a new attempt at the same stage
 * withdraws it. Superseded runs end without an error and are never recorded:
 * the owners already refuse outcomes for inputs the reader has since changed.
 */

import type { GuidedFlowStepKey } from "../guidedFlowState";
import { canonicalSealText } from "../evidenceSeal";
import { studioExperimentKey, studioKeyOrNull } from "../studioExperimentKey";
import {
  studioSimulationConfigInput,
  type StudioSimulationConfigSource,
} from "../studioSimulationConfigInput";
import type { StudioState } from "./studioTypes";

/** The latest failed attempt at one workflow stage. */
export interface StudioStageFailure {
  stage: GuidedFlowStepKey;
  message: string;
  /** The stage's input identity, or null when its inputs had no identity. */
  experimentKey: string | null;
}

/** What the stage-failure helpers read from the store. */
export interface StudioStageFailureSource extends StudioSimulationConfigSource {
  modelFunctionLowering: string;
  modelIntegrator: string;
  modelQFormat: string;
  stageFailure: StudioStageFailure | null;
}

/**
 * Identify the experiment the store currently describes.
 *
 * @param state - The store's current state.
 * @returns Its key, or `null` when the inputs cannot be identified; a
 *   failure recorded under `null` then matches no experiment and is not shown.
 */
export function studioStageExperimentKey(state: StudioSimulationConfigSource): string | null {
  return studioKeyOrNull(() => studioExperimentKey(studioSimulationConfigInput(state)));
}

/**
 * Bind failures from the entire RTL workflow to the model compiler settings.
 *
 * A saved workspace may hold a compiler setting that cannot be identified. The
 * attempt then has no key, as with an experiment that has none, so recording
 * its failure still ends the run.
 *
 * @param stage - The operation that produced the outcome.
 * @param state - The current source and compiler settings.
 * @param experimentKey - The experiment identity, if one could be resolved.
 * @returns The inputs the recorded outcome belongs to, or `null` when they
 *   cannot be identified.
 */
function stageInputKey(
  stage: GuidedFlowStepKey, state: StudioStageFailureSource, experimentKey: string | null,
): string | null {
  const usesRtl = stage === "compile" || stage === "cosim" || stage === "synthesise";
  if (experimentKey === null || !usesRtl || state.sourceMode !== "model") return experimentKey;
  return studioKeyOrNull(() => canonicalSealText({
    experimentKey, functionLowering: state.modelFunctionLowering,
    integrator: state.modelIntegrator, qFormat: state.modelQFormat,
  }));
}

/**
 * Read a failed stage only while it still describes its original inputs.
 *
 * @param state - The live workspace and its last recorded failure.
 * @param experimentKey - The current experiment key when already available.
 * @returns The current failure, if any.
 */
export function currentStudioStageFailure(
  state: StudioStageFailureSource, experimentKey = studioStageExperimentKey(state),
): StudioStageFailure | null {
  const failure = state.stageFailure;
  if (failure === null) return null;
  const inputKey = stageInputKey(failure.stage, state, experimentKey);
  return inputKey !== null && failure.experimentKey === inputKey ? failure : null;
}

/**
 * Whether a recorded failure is about inputs the reader has since changed.
 *
 * Inputs that cannot be identified have no key. A failure recorded for them
 * is still about them while they have none, so the reader is told why.
 *
 * @param failure - The recorded failure.
 * @param state - The live workspace.
 * @returns Whether its message no longer describes the workspace.
 */
export function studioStageFailureIsStale(failure: StudioStageFailure, state: StudioStageFailureSource): boolean {
  return failure.experimentKey !== stageInputKey(failure.stage, state, studioStageExperimentKey(state));
}

/**
 * Say why the attempt at a stage that has just ended failed.
 *
 * It also answers for inputs that cannot be identified. The guided workflow
 * asks it after a run, so such a refusal is not taken for a success.
 *
 * @param stage - The stage that ran.
 * @param state - The store as the attempt left it.
 * @returns The failure's message, or `null` when the stage did not fail for
 *   these inputs.
 */
export function studioStageAttemptFailure(stage: GuidedFlowStepKey, state: StudioStageFailureSource): string | null {
  const failure = state.stageFailure;
  return failure?.stage === stage && !studioStageFailureIsStale(failure, state) ? failure.message : null;
}

/**
 * Record how an attempt at a stage ended.
 *
 * @param stage - The stage that ran.
 * @param failure - Its failure message, or `null` when it succeeded.
 * @param state - The store as the attempt ended.
 * @returns The patch: the new failure, or the old one withdrawn when it was
 *   this stage's and the stage has now succeeded.
 */
export function studioStageOutcomeState(
  stage: GuidedFlowStepKey,
  failure: string | null,
  state: StudioStageFailureSource,
): Pick<StudioState, "stageFailure"> {
  if (failure !== null) {
    return {
      stageFailure: {
        stage, message: failure, experimentKey: stageInputKey(stage, state, studioStageExperimentKey(state)),
      },
    };
  }
  return { stageFailure: state.stageFailure?.stage === stage ? null : state.stageFailure };
}

/**
 * Wrap a stage owner's patch sink so its outcomes are remembered.
 *
 * A patch that starts a run withdraws this stage's earlier failure. A patch
 * that ends a run with an error records it against the current experiment:
 * owners emit such a patch only after confirming the inputs have not changed.
 * Every other patch passes through untouched.
 *
 * @param stage - The stage the owner runs.
 * @param get - Read the store as each patch arrives.
 * @param set - The owner's original patch sink.
 * @returns The wrapped sink.
 */
export function studioStageSet(
  stage: GuidedFlowStepKey,
  get: () => StudioState,
  set: (patch: Partial<StudioState>) => void,
): (patch: Partial<StudioState>) => void {
  return (patch) => {
    if (patch.isSimulating === true) {
      set({ ...patch, ...studioStageOutcomeState(stage, null, get()) });
      return;
    }
    if (patch.isSimulating === false && typeof patch.error === "string") {
      set({ ...patch, ...studioStageOutcomeState(stage, patch.error, get()) });
      return;
    }
    set(patch);
  };
}
