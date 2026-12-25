// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Account-bound graph recovery state

import type { StateCreator } from "zustand";
import { at } from "./arrayAt";
import { networkStep } from "./studioOpenNetwork";
import type { StudioState } from "./stores/studioTypes";

const simulationFields = [
  "graphWorkspaceId", "graphContextToken", "graphProjections", "duration", "seed",
] as const;

/**
 * Detect changes to immutable simulation inputs without hashing the graph on every drag.
 *
 * @param before - Snapshot at submission or before applying an edit.
 * @param patch - Next store values, possibly a partial update.
 * @returns Whether an existing calculation no longer describes this network.
 */
export function graphInputsChanged(before: StudioState, patch: Partial<StudioState>): boolean {
  if (simulationFields.some((field) => field in patch && patch[field] !== before[field])) return true;
  // Another model can count its step in another unit, so that the same number is another time.
  if (networkStep({ ...before, ...patch }) !== networkStep(before)) return true;
  const populations = patch.graphPopulations;
  if (!populations || populations === before.graphPopulations) return false;
  return populations.length !== before.graphPopulations.length || populations.some((node, index) => {
    const old = at(before.graphPopulations, index);
    if (node === old) return false;
    const keys = Object.keys({ ...old, ...node }) as (keyof typeof node)[];
    return keys.some((key) => key !== "position" && node[key] !== old[key]);
  });
}

/**
 * Clear account-owned graph state before subscribers or saves can observe another account.
 *
 * Every change of the store passes here, so what was said about the network ends here as well: a
 * result is dropped once its inputs change, and a refusal on view is checked again.
 *
 * @param initialize - Actual Studio store initializer and actions.
 * @returns Initializer guarding actions and the public setState boundary.
 */
export function withGraphAccountState(initialize: StateCreator<StudioState>): StateCreator<StudioState> {
  return (set, get, api) => {
    const setForAccount: typeof set = (partial, replace) => {
      const before = get();
      const next = typeof partial === "function" ? partial(before) : partial;
      const session = next.authSession === undefined ? before.authSession : next.authSession;
      const ownerChanged = before.authSession?.principal_id !== session?.principal_id;
      const recovery = next.graphJobRecovery === undefined ? before.graphJobRecovery : next.graphJobRecovery;
      const foreignRecovery = recovery !== null && recovery.owner !== (session?.principal_id ?? "local");
      let patch = next;
      if (ownerChanged || foreignRecovery) {
        patch = { ...next, graphJobRecovery: null, graphSimResult: null };
      } else if (before.graphSimResult && graphInputsChanged(before, next)) {
        patch = { ...next, graphSimResult: null };
      }
      if ((before.pipelineRunning || before.pipelineResult) && (
        ownerChanged || ("synthTarget" in next && next.synthTarget !== before.synthTarget)
        || graphInputsChanged(before, next)
      )) {
        patch = { ...patch, pipelineResult: null, pipelineInputRevision: before.pipelineInputRevision + 1 };
      }
      if (replace === true) set({ ...before, ...patch }, true);
      else set(patch);
      // A refusal on view is about the network as it was, and this change may have taken its cause away.
      if (before.graphErrors.length > 0 && !("graphErrors" in next) && graphInputsChanged(before, next)) {
        void get().validateGraphAction();
      }
    };
    api.setState = setForAccount;
    return initialize(setForAccount, get, api);
  };
}
