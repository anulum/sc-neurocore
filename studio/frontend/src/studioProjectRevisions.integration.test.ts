// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Project revisions, concurrent edits and review in the running Studio
// @vitest-environment happy-dom

import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import {
  deleteProject, listDeletedProjects, listProjects, loadProject, restoreProject, saveProject,
  StudioRequestError, type ProjectSaveResponse,
} from "./api/client";
import { addReviewComment, listReviewComments } from "./api/projectApi";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { seedFromInput } from "./simulationSeed";
import { useStudioStore } from "./stores/studio";
import {
  hasNothingToBranchFrom, isChangedRevision, isReplacedProject,
  studioProjectDeletedListedState, studioProjectFailureState, studioProjectListLoadedState,
  studioProjectRevisionFromLoadResponse, studioProjectSavedFrom, studioProjectSavedState,
  studioProjectSaveFailureState, studioProjectSaveState, studioProjectSignedOutState,
} from "./studioProjectState";

const dom = window as unknown as Window;
const headers = dom.happyDOM.settings.fetch.requestHeaders;
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "Sec-Fetch-Site": "same-origin" },
  }];
});

afterAll(async () => {
  dom.happyDOM.settings.fetch.requestHeaders = headers;
  await server?.stop();
});

const get = useStudioStore.getState;
const initial = get();
const history: ProjectSaveResponse[] = [];
let emptyTrash: Awaited<ReturnType<typeof listDeletedProjects>>;

// Only the editor advances this workspace. The other writers below each
// get their own name, so no case depends on a previous one being run.
beforeAll(async () => {
  emptyTrash = await listDeletedProjects();
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"] });
  for (let revision = 1; revision <= 7; revision++) {
    get().setCandidateDraft(`{"name": "draft ${revision}"}`);
    expect(await get().saveProjectToServer("demo")).toBeNull();
    const saved = get().projectSaveResult;
    if (!saved) throw new Error("The editor received no save receipt.");
    expect(saved.revision).toBe(revision);
    history.push(saved);
  }
});

afterAll(() => { useStudioStore.setState(initial, true); });

/**
 * Read one of the editor's receipts, numbered from one.
 *
 * @param revision - Revision saved by the editor.
 * @returns The service's receipt for it.
 */
function receipt(revision: number): ProjectSaveResponse {
  const saved = history[revision - 1];
  if (!saved) throw new Error("The editor did not save that revision.");
  return saved;
}

/**
 * Capture an actual refusal through the Studio client.
 *
 * @param request - The request already under way.
 * @param status - Status the service should give.
 * @returns The exception the application handles.
 */
async function refusal(request: Promise<unknown>, status: number): Promise<StudioRequestError> {
  try {
    await request;
  } catch (error) {
    if (!(error instanceof StudioRequestError)) throw error;
    expect(error.status).toBe(status);
    return error;
  }
  throw new Error("The service unexpectedly accepted the request.");
}

/**
 * Let another editor save twice after revision three.
 *
 * @param name - Name reserved for this case.
 * @returns The conflict when saving the third revision again.
 */
async function conflictAtFive(name: string): Promise<StudioRequestError> {
  const work = studioProjectSaveState(get());
  const first = await saveProject(name, work);
  for (let base = 1; base < 5; base++) {
    await saveProject(name, { ...work, duration: 100 + base }, base, first.project_id);
  }
  const latest = await loadProject(name);
  const error = await refusal(saveProject(name, { ...work, duration: 900 }, 3, first.project_id), 409);
  expect(error.detail).toMatchObject({ error: "workspace_conflict", expected_revision: 3, actual_revision: 5 });
  expect(await loadProject(name)).toStrictEqual(latest);
  return error;
}

describe("the workspace and revision an editor saves from", () => {
  it("binds the revision and digest to the actual save, not the current head", async () => {
    const saved = receipt(3);
    const loaded = await loadProject("demo", 3);
    expect(saved).toMatchObject({
      evidence_classification: "project_workspace", schema_version: "studio.project-save.v1",
      parent_revision: 2, revision: 3, version: "0.3.0",
    });
    expect(saved.project_id).toMatch(/^[a-f0-9]{64}$/);
    expect(saved.state_sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(saved.state_sha256).not.toBe(receipt(7).state_sha256);
    expect(studioProjectSavedState(saved)).toStrictEqual({
      projectRevision: { name: "demo", revision: 3, projectId: loaded.project_id, stateSha256: loaded.state_sha256 },
      projectSaveResult: saved,
    });
  });

  it("lists the service's current head and the number of revisions", async () => {
    const summaries = await listProjects();
    expect(summaries).toContainEqual({
      name: "demo", revision: 7, revision_count: 7, version: receipt(7).version,
      project_id: receipt(7).project_id, saved_at: receipt(7).saved_at,
    });
    expect(studioProjectListLoadedState(summaries)).toStrictEqual({ serverProjects: summaries });
  });

  it("keeps a loaded revision under its own name", async () => {
    const opened = studioProjectRevisionFromLoadResponse(await loadProject("demo", 4), "demo");
    expect(opened).toEqual({
      name: "demo", revision: 4, projectId: receipt(4).project_id, stateSha256: receipt(4).state_sha256,
    });
    expect(studioProjectSavedFrom(opened, "demo")).toBe(opened);
  });

  it("drops the old revision on save as, so a different name starts at revision one", async () => {
    const opened = studioProjectRevisionFromLoadResponse(await loadProject("demo", 4), "demo");
    expect(opened?.revision).toBe(4);
    expect(studioProjectSavedFrom(opened, "copy")).toBeNull();
    const copy = await saveProject("copy", studioProjectSaveState(get()));
    expect(copy.revision).toBe(1);
    expect(copy.project_id).not.toBe(opened?.projectId);
  });

  it("starts without a revision before opening a workspace", () => {
    expect(initial.projectRevision).toBeNull();
    expect(studioProjectSavedFrom(initial.projectRevision, "demo")).toBeNull();
  });

  it("only accepts a project identity and state digest when the loaded document names them", async () => {
    const document = await loadProject("demo", 7);
    const opened = { name: "demo", revision: 7, projectId: receipt(7).project_id, stateSha256: receipt(7).state_sha256 };
    const read = (answer: unknown) => studioProjectRevisionFromLoadResponse(answer, "demo");
    expect(read(document)).toEqual(opened);
    for (const missing of [undefined, null, 7]) {
      expect(read({ ...document, project_id: missing })).toEqual({ ...opened, projectId: null });
      expect(read({ ...document, state_sha256: missing })).toEqual({ ...opened, stateSha256: null });
    }
  });

  it("rejects a revision missing from a legacy response, a bad number and a non-document", async () => {
    const { state } = await loadProject("demo");
    for (const bad of [{ state }, { revision: 0 }, { revision: 1.5 }, "not a document"]) {
      expect(studioProjectRevisionFromLoadResponse(bad, "demo")).toBeNull();
    }
  });
});

describe("a refused save", () => {
  it("states the conflict and suggests a free name when there is no known base", async () => {
    const conflict = await conflictAtFive("conflicting");
    expect(studioProjectSaveFailureState(conflict)).toEqual({
      error:
        "the workspace moved to revision 5 while you were editing revision 3; "
        + "reload and reapply your change. Choose an unused project name to save this draft.",
      refusedEdit: null,
    });
    expect(isReplacedProject(conflict)).toBe(false);
    expect(hasNothingToBranchFrom(conflict)).toBe(false);
  });

  it("carries the exact point of divergence when the base is known", async () => {
    const conflict = await conflictAtFive("column");
    expect(studioProjectSaveFailureState(conflict, "column", 3).refusedEdit).toEqual({
      name: "column", baseRevision: 3,
    });
  });

  it("offers no branch from a project that no longer holds the name", async () => {
    const name = "replaced";
    const work = studioProjectSaveState(get());
    const first = await saveProject(name, work);
    await deleteProject(name, first.project_id);
    const replacement = await saveProject(name, { ...work, duration: 19 });
    expect(replacement.project_id).not.toBe(first.project_id);
    const replaced = await refusal(saveProject(name, work, 1, first.project_id), 409);
    expect(replaced.detail).toMatchObject({ error: "workspace_replaced" });
    expect(replaced.message).toContain("this name no longer holds the project that was opened");
    expect(isReplacedProject(replaced)).toBe(true);
    expect(hasNothingToBranchFrom(replaced)).toBe(true);
    expect(isChangedRevision(replaced)).toBe(false);
    expect(studioProjectSaveFailureState(replaced, name, 1)).toEqual({ error: replaced.message });
    expect(await loadProject(name)).toMatchObject({ revision: 1, state: { duration: 19 } });
    for (const other of [new Error(replaced.message), "workspace_replaced"]) {
      expect([isReplacedProject(other), hasNothingToBranchFrom(other)]).toEqual([false, false]);
    }
    const missing = await refusal(loadProject(name, 3), 404);
    expect([isReplacedProject(missing), hasNothingToBranchFrom(missing)]).toEqual([false, true]);
  });

  it("does not classify a conflict by its status alone", async () => {
    const conflict = await refusal(saveProject("demo", studioProjectSaveState(get())), 409);
    expect(conflict.detail).toMatchObject({ error: "workspace_conflict", expected_revision: null });
    expect(isChangedRevision(conflict)).toBe(false);
    expect(isReplacedProject(conflict)).toBe(false);
    expect(hasNothingToBranchFrom(conflict)).toBe(false);
    // The service always gives a detail for a conflict. The public error
    // constructor also accepts null. Keep this separate consumer case for
    // an unreadable detail alongside the actual refusal above.
    const unclassified = new StudioRequestError(conflict.message, conflict.status, null);
    expect(isChangedRevision(unclassified)).toBe(false);
    expect(isReplacedProject(unclassified)).toBe(false);
    expect(hasNothingToBranchFrom(unclassified)).toBe(false);
  });

  it("offers nothing to keep when the failure was not a conflict", async () => {
    const missing = await refusal(loadProject("never-saved"), 404);
    expect(studioProjectSaveFailureState(missing, "never-saved", 3).refusedEdit).toBeUndefined();
    expect(studioProjectFailureState(missing, "fallback")).toEqual({ error: missing.message });
  });

  it("advises retry when another writer holds the workspace, and the identical retry succeeds", async () => {
    if (!server) throw new Error("The project service is absent.");
    const name = "busy";
    const original = await saveProject(name, studioProjectSaveState(get()));
    const writer = new DatabaseSync(join(server.root, "projects", ".locks", name + ".lock.sqlite3"));
    const work = { ...studioProjectSaveState(get()), duration: 33 };
    const save = () => saveProject(name, work, original.revision, original.project_id);
    try {
      writer.exec("BEGIN IMMEDIATE");
      const busy = await refusal(save(), 503);
      expect(busy.detail).toMatchObject({ error: "workspace_busy", name, timeout_seconds: 10 });
      expect(studioProjectSaveFailureState(busy)).toEqual({
        error:
          "another writer held workspace 'busy' for longer than 10.0 seconds; "
          + "nothing was written, so the same save can be retried.",
      });
      expect(studioProjectSaveFailureState(busy, name, 1).refusedEdit).toBeUndefined();
    } finally {
      writer.close();
    }
    expect(await loadProject(name)).toMatchObject({ revision: 1, state_sha256: original.state_sha256 });
    expect(await save()).toMatchObject({ parent_revision: 1, revision: 2, project_id: original.project_id });
    expect((await loadProject(name)).state).toStrictEqual(work);
  });

  it("uses the given fallback only when the failure carries no usable sentence", () => {
    expect(studioProjectFailureState(new Error("storage offline"), "fallback")).toEqual({ error: "storage offline" });
    expect(studioProjectFailureState("bad", "fallback")).toEqual({ error: "fallback" });
    expect(studioProjectFailureState(new Error(""), "fallback")).toEqual({ error: "fallback" });
    expect(studioProjectSaveFailureState(new Error("network down"))).toEqual({ error: "network down" });
    expect(studioProjectSaveFailureState("nonsense")).toEqual({ error: "Project save failed" });
  });
});

it("refuses a comment on another revision's contents and accepts one on the right state", async () => {
  const name = "review";
  const first = await saveProject(name, studioProjectSaveState(get()));
  const second = await saveProject(name, { ...studioProjectSaveState(get()), duration: 38 }, 1, first.project_id);
  expect(first.state_sha256).not.toBe(second.state_sha256);
  const comment = (digest: string) => addReviewComment(name, 1, "Why this duration?", null, first.project_id, digest);
  const changed = await refusal(comment(second.state_sha256), 409);
  expect(changed.detail).toMatchObject({ error: "workspace_review_state_changed" });
  expect(isChangedRevision(changed)).toBe(true);
  expect(isReplacedProject(changed)).toBe(false);
  for (const other of [new Error(changed.message), "workspace_review_state_changed"]) {
    expect(isChangedRevision(other)).toBe(false);
  }
  expect((await listReviewComments(name, 1)).comments).toHaveLength(0);
  const accepted = await comment(first.state_sha256);
  expect(accepted).toMatchObject({ revision: 1, state_sha256: first.state_sha256 });
  expect((await listReviewComments(name, 1)).comments.map(row => row.comment_id)).toEqual([accepted.comment_id]);
});

describe("a draft changed while an earlier save is on its way", () => {
  let opened: ReturnType<typeof get>;
  beforeEach(() => { opened = get(); });
  afterEach(() => { useStudioStore.setState(opened, true); });

  it.each([
    { fault: "fractional seed", edit: { seed: seedFromInput("0.5") }, reason: "whole simulation seed" },
    { fault: "broken equation", edit: { equations: ["dv/dt"] }, reason: "not an equation" },
  ])("keeps the submitted revision for recovery when the next draft has a $fault", async ({ edit, reason }) => {
    const name = crypto.randomUUID();
    useStudioStore.setState({ duration: 20, seed: null });
    expect(await get().saveProjectToServer(name)).toBeNull();
    const first = await loadProject(name);
    const saved = get().projectSaveResult;
    if (!saved) throw new Error("Expected the first saved revision.");
    const remote = await saveProject(name, { ...studioProjectSaveState(get()), duration: 25 }, 1, saved.project_id);

    // Submit a valid change, then edit again before the conflict can reach
    // the page. Only the first of those two attempts reaches the service.
    useStudioStore.setState({ duration: 31 });
    const sent = studioProjectSaveState(get());
    const pending = get().saveProjectToServer(name);
    useStudioStore.setState({ ...edit, duration: 49 });
    const current = studioProjectSaveState(get());
    expect(await get().saveProjectToServer(name)).toContain(reason);
    expect(await pending).toContain("Use Keep refused edit");
    const [offered] = get().refusedEdits;
    expect(get().refusedEdits).toHaveLength(1);
    if (!offered) throw new Error("The submitted edit was lost.");
    expect(offered).toMatchObject({ name, baseRevision: 1, projectId: first.project_id });
    expect(offered.state).toStrictEqual(sent);
    expect("seed" in edit ? get().projectSaveNotice?.message : get().error).toContain(reason);
    const branch = "kept-" + name;
    await get().keepRefusedEdit(offered.submission, branch);
    expect((await loadProject(branch)).state).toStrictEqual(sent);
    expect(get().refusedEdits).toHaveLength(0);
    expect("seed" in edit ? get().projectSaveNotice?.message : get().error).toContain(reason);
    expect(studioProjectSaveState(get())).toStrictEqual(current);
    expect(await loadProject(name)).toMatchObject({ revision: 2, state_sha256: remote.state_sha256 });
    expect(await loadProject(name, 1)).toStrictEqual(first);
  });

  it("replaces advice about invalid input with the result of saving the corrected draft under a new name", async () => {
    const name = crypto.randomUUID();
    useStudioStore.setState({ seed: seedFromInput("0.5") });
    expect(await get().saveProjectToServer(name)).toContain("whole simulation seed");
    expect(get().projectSaveNotice?.name).toBe(name);
    useStudioStore.setState({ seed: seedFromInput("12") });
    const fresh = "valid-" + name;
    expect(await get().saveProjectToServer(fresh)).toBeNull();
    expect(get().projectSaveNotice).toBeNull();
    expect(await loadProject(fresh)).toMatchObject({ revision: 1, state: { seed: 12 } });
    await expect(loadProject(name)).rejects.toMatchObject({ status: 404 });
  });

  it("shows a revision conflict in place of the advice once the seed is valid", async () => {
    const name = crypto.randomUUID();
    useStudioStore.setState({ seed: 7 });
    expect(await get().saveProjectToServer(name)).toBeNull();
    const saved = get().projectSaveResult;
    if (!saved) throw new Error("Expected the first saved revision.");
    const remote = await saveProject(name, { ...studioProjectSaveState(get()), seed: 8 }, 1, saved.project_id);
    useStudioStore.setState({ seed: seedFromInput("0.5") });
    expect(await get().saveProjectToServer(name)).toContain("whole simulation seed");
    useStudioStore.setState({ seed: seedFromInput("12") });
    const conflict = await get().saveProjectToServer(name);
    expect(conflict).toContain("Use Keep refused edit");
    expect(get().projectSaveNotice).toEqual({ name, message: conflict });
    expect(get().refusedEdits).toMatchObject([{ name, baseRevision: 1, state: { seed: 12 } }]);
    expect(await loadProject(name)).toMatchObject({ revision: 2, state_sha256: remote.state_sha256, state: { seed: 8 } });
  });

  it("binds a successful save without clearing advice about a later invalid draft", async () => {
    const name = crypto.randomUUID();
    useStudioStore.setState({ seed: 9 });
    const saving = get().saveProjectToServer(name);
    useStudioStore.setState({ seed: seedFromInput("0.5") });
    const warning = await get().saveProjectToServer(name);
    expect(warning).toContain("whole simulation seed");
    expect(await saving).toBeNull();
    expect(get().projectRevision).toMatchObject({ name, revision: 1 });
    expect(get().seed).toBe(0.5);
    expect(get().projectSaveNotice?.message).toBe(warning);
    expect(await loadProject(name)).toMatchObject({ revision: 1, state: { seed: 9 } });

    useStudioStore.setState({ seed: seedFromInput("11") });
    expect(await get().saveProjectToServer(name)).toBeNull();
    expect(get().projectSaveNotice).toBeNull();
    expect(await loadProject(name)).toMatchObject({ revision: 2, state: { seed: 11 } });
  });
});

describe("the recoverable trash", () => {
  it("keeps the token the service accepts when restoring the project", async () => {
    const saved = await saveProject("trashed", studioProjectSaveState(get()));
    await deleteProject(saved.name, saved.project_id);
    const { deleted } = await listDeletedProjects();
    const patch = studioProjectDeletedListedState(deleted);
    expect(patch).toStrictEqual({ deletedProjects: deleted });
    const entry = patch.deletedProjects.find(row => row.name === saved.name);
    if (!entry) throw new Error("The deleted project was not listed.");
    expect(await restoreProject(entry.token)).toMatchObject({ restored: saved.name, project_id: saved.project_id });
  });

  it("returns an empty list when the new service has no deleted projects", () => {
    expect(emptyTrash.deleted).toEqual([]);
    expect(studioProjectDeletedListedState(emptyTrash.deleted)).toEqual({ deletedProjects: [] });
  });
});

it("clears private names, notices and review drafts at sign-out but keeps the work", async () => {
  const saved = await saveProject("old demo", studioProjectSaveState(get()));
  await deleteProject(saved.name, saved.project_id);
  const current = await listProjects();
  const { deleted } = await listDeletedProjects();
  expect(current.some(row => row.name === "demo")).toBe(true);
  expect(deleted.some(row => row.name === saved.name)).toBe(true);
  const work = studioProjectSaveState(get());
  const signedIn = {
    ...work, ...studioProjectListLoadedState(current), ...studioProjectDeletedListedState(deleted),
    serverProjectsError: "The projects could not be listed.",
    deletedProjectsError: "The deleted projects could not be listed.",
    projectOpenNotice: 'The project "demo" was not opened.',
    reviewDrafts: { "alice demo 3": { body: "Not sent yet" } },
  };
  expect({ ...signedIn, ...studioProjectSignedOutState() }).toStrictEqual({
    ...work, serverProjects: [], deletedProjects: [], serverProjectsError: null,
    deletedProjectsError: null, projectOpenNotice: null, reviewDrafts: {},
  });
});
