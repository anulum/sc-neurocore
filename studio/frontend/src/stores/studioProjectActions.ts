// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio server project actions

import {
  branchRefusedEdit as apiBranchRefusedEdit,
  saveProject as apiSaveProject,
  StudioRequestError,
  loadProject as apiLoadProject,
  listDeletedProjects as apiListDeletedProjects,
  restoreProject as apiRestoreProject,
  listProjects as apiListProjects,
  deleteProject as apiDeleteProject,
} from "../api/client";
import {
  studioProjectSaveState,
  studioProjectDeletedListedState,
  studioProjectExpectedRevision,
  studioProjectFailureState,
  studioProjectListLoadedState,
  studioProjectRestoreState,
  studioProjectRevisionFromLoadResponse,
  studioProjectSaveFailureState,
  studioProjectSavedState,
  studioProjectStateFromLoadResponse,
} from "../studioProjectState";
import { requireStudioEquations } from "../studioEquationText";
import { settledEquationsState, studioEquationWork } from "../studioEquationWork";
import { studioWorkEdited, studioWorkspaceVersions } from "../studioWorkspaceOrder";
import { askedNow } from "../personAtPage";
import { restoreModelCompilerChoices, type SavedModelCompilerChoices } from "../modelCompilerPersistence";
import { compilerConfigurationInvalidatedState } from "../compilerStoreState";
import { listLoad } from "./studioListLoad";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/** The server project actions: saving, branching a refused edit, loading, listing, deleting and restoring projects. */
export type StudioProjectActions = Pick<StudioStoreActions,
  "saveProjectToServer" | "keepRefusedEdit" | "loadProjectFromServer" | "listServerProjects" | "deleteServerProject" | "listDeletedServerProjects" | "restoreDeletedServerProject">;

/**
 * Clear feedback for the completed project only if it still belongs to the
 * operation being resolved. A later refusal can have the same name and text.
 *
 * @param name - Project whose request finished.
 * @param before - Feedback captured when the request started.
 * @param current - Feedback present when the request finished.
 * @returns The feedback to retain.
 */
function remainingFeedback<T extends { name: string }>(name: string, before: T | null, current: T | null): T | null {
  return before?.name === name && before === current ? null : current;
}

/**
 * Bind these actions to the Studio store.
 *
 * The server project actions: saving, branching a refused edit, loading, listing, deleting and
 * restoring projects. Work whose equations cannot be read is not saved, and the save says why.
 * A save states the revision it was based on, and a save the server refuses as
 * stale keeps the edit so that it can be branched. What a person asked for stands at the service even
 * when they sign out before the answer, but the answer changes nothing on the page any more, and a list or
 * a project does not arrive. Loading a project restores its state and shows the restored experiment through
 * runRestoredExperiment. When the work it would replace was edited, or something else was chosen, while the project
 * was on its way, the work stays and the page says that the project was not opened. A delete or a restore refreshes
 * both the list and the trash.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @param runRestoredExperiment - Shows a restored experiment: loads the restored model's details
 *   without replacing the restored inputs, then runs the simulation.
 * @param versions - Per-store counters shared by server projects and local sessions.
 * @returns The actions.
 */
export function createStudioProjectActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
  runRestoredExperiment: (saved: SavedModelCompilerChoices) => void,
  versions = studioWorkspaceVersions(),
): StudioProjectActions {
  // Either list can be refreshed independently. A restore or delete supersedes
  // pending reads of both, regardless of the order their responses arrive in.
  const refreshBoth = async (): Promise<void> => {
    await Promise.all([get().listServerProjects(), get().listDeletedServerProjects()]);
  };
  return {
  saveProjectToServer: async (name) => {
    const { projectRevision, projectSaveNotice, refusedEdit } = get();
    const workspace = versions.opened;
    const awaited = askedNow();
    const expected = studioProjectExpectedRevision(projectRevision, name);
    let submitted: ReturnType<typeof studioProjectSaveState> | undefined;
    try {
      requireStudioEquations(get());
      submitted = structuredClone(studioProjectSaveState(get()));
      const settledEquations = studioEquationWork(submitted);
      const projectSaveResult = await apiSaveProject(name, submitted, expected);
      if (!awaited()) return null;
      set(current => ({
        ...(workspace === versions.opened && { ...studioProjectSavedState(projectSaveResult), settledEquations }),
        projectSaveNotice: remainingFeedback(name, projectSaveNotice, current.projectSaveNotice),
        refusedEdit: remainingFeedback(name, refusedEdit, current.refusedEdit),
      }));
      await get().listServerProjects();
      return null;
    } catch (e) {
      const { error, ...conflict } = studioProjectSaveFailureState(e, name, expected);
      if (!awaited()) return error;
      if (e instanceof StudioRequestError && (e.status === 409 || e.status === 503)) {
        const rejected = conflict.refusedEdit && submitted
          ? { ...conflict.refusedEdit, state: submitted }
          : null;
        set(current => ({
          ...(rejected && { projectBranchMessage: null }),
          projectSaveNotice: { name, message: error },
          refusedEdit: conflict.refusedEdit === null
            ? remainingFeedback(name, refusedEdit, current.refusedEdit)
            : rejected ?? current.refusedEdit,
        }));
      } else {
        set(current => ({
          error,
          projectSaveNotice: remainingFeedback(name, projectSaveNotice, current.projectSaveNotice),
        }));
      }
      return error;
    }
  },

  keepRefusedEdit: async (branchName) => {
    const { refusedEdit: pending, projectSaveNotice, keepingRefusedEdit } = get();
    if (!pending || keepingRefusedEdit) return;
    const awaited = askedNow();
    set({ keepingRefusedEdit: true, projectBranchMessage: null });
    try {
      const branch = await apiBranchRefusedEdit(pending.name, pending.state, pending.baseRevision, branchName);
      if (!awaited()) return;
      set(current => ({
        ...(current.refusedEdit === pending && { projectBranchMessage: `Kept as "${branch.branched}".` }),
        refusedEdit: remainingFeedback(pending.name, pending, current.refusedEdit),
        projectSaveNotice: remainingFeedback(pending.name, projectSaveNotice, current.projectSaveNotice),
      }));
      await get().listServerProjects();
    } catch (e) {
      if (awaited() && get().refusedEdit === pending) {
        const message = e instanceof StudioRequestError && e.status === 409
          ? "That branch name is already in use. Enter an unused name and try again."
          : studioProjectFailureState(e, "Keeping the refused edit failed").error;
        set({ projectBranchMessage: message });
      }
    } finally {
      set({ keepingRefusedEdit: false });
    }
  },

  loadProjectFromServer: async (name, revision = null) => {
    const version = ++versions.load;
    const { chosen } = versions;
    versions.asked = get();
    const stillThere = askedNow();
    const awaited = (): boolean => version === versions.load && stillThere();
    set({ projectOpenNotice: null });
    try {
      const data = await apiLoadProject(name, revision);
      if (!awaited()) return;
      if (chosen !== versions.chosen || studioWorkEdited(versions.asked, get())) {
        set({ projectOpenNotice: `The project "${name}" was not opened: the work on the page was changed while the project was loading. Open it again to replace the work.` });
        return;
      }
      const projectState = studioProjectStateFromLoadResponse(data, get().trainingConfig);
      versions.opened += 1;
      set({
        ...studioProjectRestoreState(projectState),
        ...settledEquationsState(projectState),
        projectSaveResult: null,
        ...restoreModelCompilerChoices(projectState, null, projectState.sourceMode),
        modelDetail: null,
        ...compilerConfigurationInvalidatedState(),
        projectRevision: studioProjectRevisionFromLoadResponse(data, name),
      });
      runRestoredExperiment(projectState);
    } catch (e) {
      if (awaited()) set(studioProjectFailureState(e, "Project load failed"));
    }
  },

  // The list also follows a save or a branch, which stands whatever becomes of the list.
  listServerProjects: listLoad(set, "serverProjectsError",
    async () => studioProjectListLoadedState(await apiListProjects()), askedNow),

  deleteServerProject: async (name) => {
    const awaited = askedNow();
    try {
      await apiDeleteProject(name);
      if (awaited()) await refreshBoth();
    } catch (e) {
      if (awaited()) set(studioProjectFailureState(e, "Project delete failed"));
    }
  },

  listDeletedServerProjects: listLoad(set, "deletedProjectsError",
    async () => studioProjectDeletedListedState((await apiListDeletedProjects()).deleted), askedNow),

  restoreDeletedServerProject: async (token) => {
    const awaited = askedNow();
    try {
      await apiRestoreProject(token);
      if (awaited()) await refreshBoth();
    } catch (e) {
      if (awaited()) set(studioProjectFailureState(e, "Project restore failed"));
    }
  },
  };
}
