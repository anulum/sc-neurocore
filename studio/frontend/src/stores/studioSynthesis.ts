// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Synthesis lifecycle and source ownership

import { canonicalSealText } from "../evidenceSeal";
import { synthesisFailureState, synthesisRunStartState } from "../synthesisStoreState";
import { studioBusyRefusalState } from "../studioAnalysisState";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import type { StudioReadAgain } from "./studioReadAgain";
import type { StudioState } from "./studioTypes";

/**
 * Identify generated source, target and model-terminal prerequisites.
 *
 * @param state - Current synthesis inputs.
 * @returns Local identity; not a backend job ID or receipt digest.
 */
function synthesisKey(state: StudioState): string {
  return canonicalSealText({ source: state.sourceMode,
    verilog: state.svSource || state.verilogSrc, target: state.synthTarget,
    selection: state.synthTargetRevision,
    compile: state.sourceMode === "model" ? state.compileTraceability : null,
    parity: state.sourceMode === "model" ? state.cosimResult : null });
}

/**
 * Run synthesis and its operator refresh as one owned asynchronous request.
 *
 * Previous results and export handles no longer attest a rerun. Both success
 * and failure must still match current inputs; duplicate starts change nothing.
 * The request callback retains existing single/multi-target validation and API.
 * When the lists beside a finished run could not be read again, the page says so
 * after the run has ended, because that is no failure of the synthesis.
 *
 * @param get - Read current state across awaits.
 * @param set - Apply state patches without replacing unrelated work.
 * @param request - Execute the captured synthesis and refresh operation.
 */
export async function runStoreSynthesis(
  get: () => StudioState, set: (patch: Partial<StudioState>) => void,
  request: (state: StudioState) => Promise<StudioReadAgain>,
): Promise<void> {
  const state = get();
  if (state.isSimulating) {
    set(studioBusyRefusalState());
    return;
  }
  set({ ...synthesisRunStartState(), ...runBegunState("synth", state), synthResult: null,
    latestMultiTargetSynthesisJobId: null });
  let key: string | null = null;
  try {
    key = synthesisKey(state);
    if (!state.svSource && !state.verilogSrc) throw new Error("Generate Verilog first");
    const { patch, note } = await request(state);
    if (synthesisKey(get()) !== key) { set(runWithdrawnState("synth", get())); return; }
    set(patch);
    if (note !== null) set({ error: note });
  } catch (error: unknown) {
    let failure = error;
    try {
      if (key !== null && synthesisKey(get()) !== key) {
        set(runWithdrawnState("synth", get())); return;
      }
    } catch (currentInputError: unknown) { failure = currentInputError; }
    set(synthesisFailureState(failure));
  }
}
