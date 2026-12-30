// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio saved session and share link actions

import { readStudioModelLink, readStudioStartupHashState } from "../studioStartupRuntime";
import { studioModelLinkDecision, studioShareLinkDecision } from "../shareLinkApplication";
import { failureText } from "../failureText";
import { requireStudioEquations } from "../studioEquationText";
import { studioSavedSessionRestoreState, studioSavedSessionState } from "../studioSavedSessions";
import {
  deleteStudioSession, refreshStudioSessions, removeUnreadStudioSessions, saveStudioSession,
  type StudioSessionWriteResult,
} from "../studioSessionEntries";
import { requireRestorableExperiment, studioProjectFailureState } from "../studioProjectState";
import { settledEquationsState, studioEquationWork } from "../studioEquationWork";
import { studioWorkspaceVersions } from "../studioWorkspaceOrder";
import {
  copyStudioShareUrlInRuntime,
  scheduleStudioShareStatusClear,
  studioShareStatusClearedState,
  studioShareStatusState,
} from "../studioShareRuntime";
import { restoreModelCompilerChoices, type SavedModelCompilerChoices } from "../modelCompilerPersistence";
import { compilerConfigurationInvalidatedState } from "../compilerStoreState";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/** The saved session and share link actions: saving, restoring and deleting sessions kept in the browser, and reading and copying share links. */
export type StudioSessionAndShareActions = Pick<StudioStoreActions,
  "saveSession" | "loadSession" | "deleteSession" | "refreshSessions" | "removeUnreadSessions" | "applyShareLink" | "shareURL">;

/**
 * Bind these actions to the Studio store.
 *
 * The saved session and share link actions: saving, restoring and deleting sessions kept in the
 * browser, and reading and copying share links. Restoring a session shows the restored experiment
 * through runRestoredExperiment. A share link opens the model it names, or applies a shared run's
 * settings and opens its model, and says so when the catalogue does not hold the model.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @param runRestoredExperiment - Shows a restored experiment: loads the restored model's details
 *   without replacing the restored inputs, then runs the simulation.
 * @param versions - Per-store counters shared by server projects and local sessions.
 * @returns The actions.
 */
export function createStudioSessionAndShareActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
  runRestoredExperiment: (saved: SavedModelCompilerChoices) => void,
  versions = studioWorkspaceVersions(),
): StudioSessionAndShareActions {
  let copySequence = 0;
  return {
  saveSession: (name) => {
    let state: Record<string, unknown>;
    try {
      requireStudioEquations(get());
      requireRestorableExperiment(get());
      state = studioSavedSessionState(get());
    } catch (failure) {
      const sessionWriteResult: StudioSessionWriteResult = {
        status: "failed", captureFailed: true, message: `The current workspace could not be captured: ${failureText(failure)}`,
      };
      set({ sessionWriteResult });
      return sessionWriteResult;
    }
    const change = saveStudioSession(get(), name, state);
    set({ ...change, ...(change.sessionWriteResult.status === "ok" && { settledEquations: studioEquationWork(get()) }) });
    return change.sessionWriteResult;
  },

  loadSession: (id) => {
    const session = get().savedSessions.find((ss) => ss.id === id);
    if (!session) return;
    try {
      const restored = studioSavedSessionRestoreState(session.state);
      // Decode before retiring the current workspace. An unreadable session
      // must leave the current project and its pending requests intact.
      versions.load += 1;
      versions.opened += 1;
      set({
        ...restored,
        ...settledEquationsState(restored),
        projectRevision: null,
        projectSaveResult: null,
        ...restoreModelCompilerChoices(restored, null, restored.sourceMode),
        modelDetail: null,
        ...compilerConfigurationInvalidatedState(),
      });
      runRestoredExperiment(restored);
    } catch (error) {
      set(studioProjectFailureState(error, "Failed to restore the saved session"));
    }
  },

  deleteSession: (id) => { set(deleteStudioSession(get(), id)); },

  refreshSessions: () => { set(refreshStudioSessions(get())); },

  removeUnreadSessions: () => { set(removeUnreadStudioSessions(get())); },

  applyShareLink: async () => {
    const knownModels = get().models.map((model) => model.name);
    // A model link opens one model and leaves the run settings alone.
    const modelLink = studioModelLinkDecision(readStudioModelLink(), knownModels);
    if (modelLink.kind === "unknown-model") {
      set({ linkNotice: modelLink.message });
      return;
    }
    if (modelLink.kind === "select") {
      await get().selectModel(modelLink.modelName);
      return;
    }
    const decision = studioShareLinkDecision(readStudioStartupHashState(), knownModels);
    if (decision.kind === "none") return;
    if (decision.kind === "unknown-model") {
      set({ linkNotice: decision.message });
      return;
    }
    set({
      current: decision.current,
      duration: decision.duration,
      protocol: decision.protocol,
    });
    // The shared current is part of the run, so it stands over the model's own default.
    await get().selectModel(decision.modelName, true);
  },

  shareURL: () => {
    const s = get();
    const sequence = ++copySequence;
    set(studioShareStatusClearedState());
    void copyStudioShareUrlInRuntime({
      sourceMode: s.sourceMode,
      selectedModelName: s.selectedModelName,
      equations: s.equations,
      threshold: s.threshold,
      reset: s.reset,
      detection: s.detection,
      modelParams: s.modelParams,
      odeParams: s.odeParams,
      odeInit: s.odeInit,
      dt: s.dt,
      duration: s.duration,
      current: s.current,
      protocol: s.protocol,
    }).then((result) => {
      if (sequence !== copySequence) return;
      set(studioShareStatusState(result));
      scheduleStudioShareStatusClear(() => {
        if (sequence === copySequence) set(studioShareStatusClearedState());
      });
    });
  },
  };
}
