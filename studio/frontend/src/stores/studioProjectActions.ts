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
  requireRestorableExperiment,
  studioProjectSaveState,
  studioProjectDeletedListedState,
  studioProjectSavedFrom,
  hasNothingToBranchFrom,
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
import { studioSaveTurn, studioWorkEdited, studioWorkspaceVersions } from "../studioWorkspaceOrder";
import { askedNow } from "../personAtPage";
import { stringifyStudioJson } from "../studioJson";
import { restoreModelCompilerChoices, type SavedModelCompilerChoices } from "../modelCompilerPersistence";
import { compilerConfigurationInvalidatedState } from "../compilerStoreState";
import { listLoad } from "./studioListLoad";
import type { StudioRefusedEdit, StudioState, StudioStoreActions } from "./studioTypes";

/** The server project actions: saving, branching a refused edit, loading, listing, deleting and restoring projects. */
export type StudioProjectActions = Pick<StudioStoreActions,
  "saveProjectToServer" | "keepRefusedEdit" | "discardRefusedEdit" | "loadProjectFromServer" | "listServerProjects" | "deleteServerProject" | "listDeletedServerProjects" | "restoreDeletedServerProject">;

/** Advice about saving the draft or recovering a submitted edit on this page. */
type ProjectFeedback = StudioState["projectSaveNotice"];

/**
 * Clear only the feedback the completed action resolves.
 *
 * A correction belongs to the current draft, even on Save As. Keeping an
 * earlier edit cannot resolve it. A server refusal belongs to its project.
 * Compare the notices themselves because two attempts can fail identically.
 *
 * @param name - The project that was saved or branched.
 * @param before - Feedback when the request started.
 * @param current - Feedback on the page when the request finished.
 * @param action - Whether the user saved the draft or kept an earlier edit.
 * @returns The feedback that still applies.
 */
function remainingFeedback(
  name: string, before: ProjectFeedback, current: ProjectFeedback, action: "save" | "branch" = "save",
): ProjectFeedback {
  const resolved = before?.captureFailed ? action === "save" : before?.name === name;
  return resolved && before === current ? null : current;
}

/**
 * Add a refused edit to those the page offers to keep.
 *
 * A later submission of the same work under the same name takes the place of the one before it, whose changes it
 * has. The edits of work that was left behind stay beside it.
 *
 * @param edits - The edits offered so far.
 * @param refused - The one just refused.
 * @returns The edits to offer, in the order they were submitted.
 */
function withRefusedEdit(edits: StudioRefusedEdit[], refused: StudioRefusedEdit): StudioRefusedEdit[] {
  return [...edits.filter(edit => edit.name !== refused.name || edit.work !== refused.work), refused]
    .sort((one, other) => one.submission - other.submission);
}

/**
 * Tell which refused edits a successful save leaves without a place of their own.
 *
 * A refused edit is held nowhere else, so it stays on offer, unless what was saved under its name is the very same.
 *
 * @param edits - The edits offered.
 * @param name - The project saved.
 * @param state - What was saved.
 * @returns The edits that are still to be offered.
 */
function unsavedEdits(edits: StudioRefusedEdit[], name: string, state: object): StudioRefusedEdit[] {
  const saved = stringifyStudioJson(state);
  return edits.filter(edit => edit.name !== name || stringifyStudioJson(edit.state) !== saved);
}

/**
 * Bind these actions to the Studio store.
 *
 * The server project actions: saving, branching a refused edit, loading, listing, deleting and
 * restoring projects. A save explains which equations or simulation settings need fixing
 * before the work can be kept and reopened.
 * A save states the revision and the project it was based on, and a save the server refuses as stale
 * keeps the edit so that it can be branched. What a person asked for stands at the service even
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
  // Another session has changed the projects since the lists on the page were read, so they no longer say what is there.
  const listsAreOld = (error: unknown): boolean =>
    error instanceof StudioRequestError && (error.status === 404 || error.status === 409);
  // The deletion or restore that was refused last, and why.
  let refusal: { of: string; message: string } | null = null;
  const changeProjects = async (of: string, change: () => Promise<unknown>, fallback: string): Promise<void> => {
    const awaited = askedNow();
    try {
      await change();
      if (!awaited()) return;
      // It has been done after all, so the page stops saying why it could not be. Any other message stays.
      if (refusal?.of === of && refusal.message === get().error) set({ error: null });
      await refreshBoth();
    } catch (e) {
      if (!awaited()) return;
      const { error } = studioProjectFailureState(e, fallback);
      refusal = { of, message: error };
      set({ error });
      if (listsAreOld(e)) await refreshBoth();
    }
  };
  return {
  saveProjectToServer: async (name) => {
    const draft = get();
    const { projectRevision, projectSaveNotice } = draft;
    // A simulation of this draft may already be in flight. Its result must
    // neither clear the save advice nor be hidden by it.
    try {
      requireRestorableExperiment(draft);
    } catch (failure) {
      const { error } = studioProjectFailureState(failure, "Check the simulation settings.");
      set({ projectSaveNotice: { name, message: error, captureFailed: true } });
      return error;
    }
    const turn = studioSaveTurn(versions, name);
    const awaited = askedNow();
    const from = studioProjectSavedFrom(projectRevision, name);
    const expected = from?.revision ?? null, projectId = from?.projectId ?? null;
    let submitted: ReturnType<typeof studioProjectSaveState> | undefined;
    try {
      requireStudioEquations(draft);
      const state = submitted = structuredClone(studioProjectSaveState(draft));
      const settledEquations = studioEquationWork(state);
      const projectSaveResult = await apiSaveProject(name, state, expected, projectId);
      if (!awaited()) return null;
      const binds = turn.accepted();
      set(current => ({
        ...(binds && { ...studioProjectSavedState(projectSaveResult), settledEquations }),
        projectSaveNotice: remainingFeedback(name, projectSaveNotice, current.projectSaveNotice),
        refusedEdits: unsavedEdits(current.refusedEdits, name, state),
      }));
      await get().listServerProjects();
      return null;
    } catch (e) {
      const { error, ...conflict } = studioProjectSaveFailureState(e, name, expected);
      // A draft refused here has not superseded an earlier submission.
      // Its reply can still be the only way to recover the submitted work.
      if (!awaited() || (submitted !== undefined && !turn.refused())) return error;
      if (e instanceof StudioRequestError && (e.status === 409 || e.status === 503)) {
        const rejected = conflict.refusedEdit && submitted
          ? { ...conflict.refusedEdit, submission: turn.number, work: turn.work, projectId, state: submitted }
          : null;
        set(current => ({
          ...(rejected && { projectBranchMessage: null }),
          projectSaveNotice: current.projectSaveNotice?.captureFailed && current.projectSaveNotice !== projectSaveNotice
            ? current.projectSaveNotice : { name, message: error },
          refusedEdits: rejected === null ? current.refusedEdits : withRefusedEdit(current.refusedEdits, rejected),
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

  keepRefusedEdit: async (submission, branchName) => {
    const { refusedEdits, projectSaveNotice, keepingRefusedEdit } = get();
    const pending = refusedEdits.find(edit => edit.submission === submission);
    if (!pending || keepingRefusedEdit) return;
    const awaited = askedNow();
    set({ keepingRefusedEdit: true, projectBranchMessage: null });
    try {
      const branch = await apiBranchRefusedEdit(pending.name, pending.state, pending.baseRevision, branchName, pending.projectId)
        .catch(async (refusal: unknown) => {
          // Without its project the edit is still kept, under a name of its own.
          if (branchName === undefined || !hasNothingToBranchFrom(refusal)) throw refusal;
          return { branched: (await apiSaveProject(branchName, pending.state)).name };
        });
      if (!awaited()) return;
      set(current => ({
        projectBranchMessage: current.refusedEdits.includes(pending) ? `Kept as "${branch.branched}".`
          : `The edit submitted before this one was kept as "${branch.branched}".`,
        refusedEdits: current.refusedEdits.filter(edit => edit !== pending),
        projectSaveNotice: remainingFeedback(pending.name, projectSaveNotice, current.projectSaveNotice, "branch"),
      }));
      await get().listServerProjects();
    } catch (e) {
      if (awaited() && get().refusedEdits.includes(pending)) {
        const message = hasNothingToBranchFrom(e)
          ? "The project this edit was made in is not there any more. Enter an unused name to keep the edit as a project of its own."
          : e instanceof StudioRequestError && e.status === 409
          ? "That branch name is already in use. Enter an unused name and try again."
          : studioProjectFailureState(e, "Keeping the refused edit failed").error;
        set({ projectBranchMessage: message });
      }
    } finally {
      set({ keepingRefusedEdit: false });
    }
  },

  discardRefusedEdit: (submission) => {
    if (get().keepingRefusedEdit) return;
    set(({ refusedEdits }) => ({ refusedEdits: refusedEdits.filter(edit => edit.submission !== submission) }));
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
        projectOpened: versions.opened,
      });
      runRestoredExperiment(projectState);
    } catch (e) {
      if (awaited()) set(studioProjectFailureState(e, "Project load failed"));
    }
  },

  // The list also follows a save or a branch, which stands whatever becomes of the list.
  listServerProjects: listLoad(set, "serverProjectsError",
    async () => studioProjectListLoadedState(await apiListProjects()), askedNow),

  deleteServerProject: (name, projectId) =>
    changeProjects(`delete ${name}`, () => apiDeleteProject(name, projectId), "Project delete failed"),

  listDeletedServerProjects: listLoad(set, "deletedProjectsError",
    async () => studioProjectDeletedListedState((await apiListDeletedProjects()).deleted), askedNow),

  restoreDeletedServerProject: (token) =>
    changeProjects(`restore ${token}`, () => apiRestoreProject(token), "Project restore failed"),
  };
}
