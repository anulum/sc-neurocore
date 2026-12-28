// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saving, branching and opening projects of the live service that another editor changes too
// @vitest-environment happy-dom

import { rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { deleteProject, loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const SAVE = "POST /api/project/save";
/** The first of the refused edits the page offers to keep. */
const offered = () => get().refusedEdits[0];
/** Keep that one, under a name of its own or one the service gives. */
const keep = (branchName?: string) => get().keepRefusedEdit(offered()?.submission ?? 0, branchName);
let server: CandidateTestServer | undefined;
/** Every request, as method and address, with what it carried. */
const requests: { line: string; body: string | null }[] = [];
/** Answers to keep from the page: the next one of each request named here. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  const lineOf = (request: { method: string; url: string }) => {
    const { pathname, search } = new URL(request.url);
    return `${request.method} ${pathname}${search}`;
  };
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push({ line: lineOf(request), body: request.method === "POST" ? await request.clone().text() : null });
    },
    afterAsyncResponse: async ({ request }) => {
      const held = holds.get(lineOf(request));
      if (held === undefined) return;
      holds.delete(lineOf(request));
      held.arrived();
      await held.gate;
    },
  };
});

/** Wait until no run is under way or about to start. */
async function settled(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 20 }).toBe(false);
}

beforeEach(() => {
  requests.length = 0;
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
});
afterEach(async () => { await settled(); useStudioStore.setState(initial, true); });
afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Keep the next answer to a request from the page.
 *
 * @param line - The request's method and address.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(line: string): { answered: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const answered = new Promise<void>((resolve) => { holds.set(line, { arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Write to a project as another process does, for longer than the service waits.
 *
 * @param name - The project.
 * @returns Lets the project go.
 */
function occupy(name: string): () => void {
  const other = new DatabaseSync(join(server?.root ?? "", "projects", ".locks", `${name}.lock.sqlite3`));
  other.exec("BEGIN IMMEDIATE");
  return () => { other.close(); };
}

/**
 * The refusal the service gives one of the client's own calls.
 *
 * @param call - The call.
 * @returns Its error message.
 */
async function refusalOf(call: () => Promise<unknown>): Promise<string> {
  try {
    await call();
  } catch (error: unknown) {
    if (error instanceof Error) return error.message;
  }
  throw new Error("The service accepted the call.");
}

/**
 * Do something while the service cannot reach its projects: a plain file stands where their folder was.
 *
 * @param act - What to do meanwhile.
 */
async function withoutStorage(act: () => Promise<void>): Promise<void> {
  const folder = join(server?.root ?? "", "projects");
  await rename(folder, `${folder}-away`);
  await writeFile(folder, "");
  try {
    await act();
  } finally {
    await rm(folder);
    await rename(`${folder}-away`, folder);
  }
}

const asked = (line: string) => requests.filter((request) => request.line === line);
const sent = (line: string) => asked(line).map((request) => parseStudioJson(request.body ?? "null") as Record<string, unknown>);

/**
 * Open a project of this page, which another editor has moved on since.
 *
 * @param name - The project.
 */
async function staleProject(name: string): Promise<void> {
  await get().saveProjectToServer(name);
  await saveProject(name, { duration: 5 }, 1);
  expect(get().projectRevision).toMatchObject({ name, revision: 1 });
}

describe("saving against a revision", () => {
  it("states the project that is open and its revision, and neither for another name", async () => {
    await get().saveProjectToServer("stated");
    await get().saveProjectToServer("stated");
    await get().saveProjectToServer("stated-other");
    const ids = await Promise.all(["stated", "stated-other"].map(async (name) => (await loadProject(name)).project_id));
    expect(ids).toEqual([expect.stringMatching(/^[0-9a-f]{64}$/), expect.stringMatching(/^[0-9a-f]{64}$/)]);
    expect(sent(SAVE)).toMatchObject([
      { name: "stated", expected_revision: null, project_id: null },
      { name: "stated", expected_revision: 1, project_id: ids[0] },
      { name: "stated-other", expected_revision: null, project_id: null },
    ]);
    const { state_sha256: digest } = await loadProject("stated-other");
    expect(get().projectRevision).toEqual({ name: "stated-other", revision: 1, projectId: ids[1], stateSha256: digest });
    // Opened again, it is the same state.
    await get().loadProjectFromServer("stated-other");
    expect(get().projectRevision).toEqual({ name: "stated-other", revision: 1, projectId: ids[1], stateSha256: digest });
  });

  it("keeps a stale save's edit so that it can be branched, and branches it", async () => {
    await staleProject("stale");
    const refusal = await refusalOf(() => saveProject("stale", {}, 1));
    useStudioStore.setState({ duration: 33 });
    await get().saveProjectToServer("stale");
    expect(get().projectSaveNotice).toEqual({
      name: "stale",
      message: `${refusal} Use Keep refused edit to save the submitted version. To save later edits, use Save project with a new name.`,
    });
    expect(offered()).toMatchObject({ name: "stale", baseRevision: 1 });

    await keep();
    const branch = "stale (from revision 1)";
    expect(get()).toMatchObject({ projectBranchMessage: `Kept as "${branch}".`, refusedEdits: [], projectSaveNotice: null });
    expect(get().serverProjects.map((project) => project.name)).toContain(branch);
    expect(await loadProject(branch)).toMatchObject({ state: { duration: 33, equations: ["dv/dt = -v"] } });
  });

  it("branches what was submitted, through later edits, another project and a name already in use", async () => {
    await staleProject("submitted");
    await saveProject("opened-meanwhile", { sourceMode: "ode", equations: ["dv/dt = -v"], duration: 25 });
    await saveProject("submitted (from revision 1)", {});
    const equations = ["dv/dt = 0.75 - v"];
    useStudioStore.setState({ equations });
    requests.length = 0;
    const answer = holdAnswer(SAVE);
    const saving = get().saveProjectToServer("submitted");
    await answer.answered;
    equations[0] = "dv/dt = 0.99 - v";
    answer.release();
    await saving;
    const submitted = sent(SAVE)[0]?.state;
    expect(submitted).toMatchObject({ equations: ["dv/dt = 0.75 - v"] });
    await get().loadProjectFromServer("opened-meanwhile");

    const branching = "POST /api/project/submitted/branch-refused-edit";
    await Promise.all([keep(), keep()]);
    expect(asked(branching)).toHaveLength(1);
    expect(offered()?.state).toEqual(submitted);
    expect(get().projectBranchMessage).toContain("unused name");
    await keep("submitted-alternate");
    const { project_id } = await loadProject("submitted");
    expect(project_id).toMatch(/^[0-9a-f]{64}$/);
    expect(sent(branching)).toEqual([
      { state: submitted, base_revision: 1, project_id },
      { state: submitted, base_revision: 1, project_id, branch_name: "submitted-alternate" },
    ]);
    expect(offered()).toBeUndefined();
    expect(get().projectRevision).toMatchObject({ name: "opened-meanwhile", revision: 1 });
  });

  it("leaves another project's conflict and an unrelated error alone when a busy project is saved after all", async () => {
    await get().saveProjectToServer("busy");
    const letGo = occupy("busy");
    await get().saveProjectToServer("busy");
    expect(get().projectSaveNotice).toMatchObject({ name: "busy" });
    expect(get().projectSaveNotice?.message).toContain("can be retried");
    expect(offered()).toBeUndefined();
    letGo();

    await staleProject("conflicting");
    await get().saveProjectToServer("conflicting");
    const conflict = get().projectSaveNotice;
    expect(conflict?.name).toBe("conflicting");
    useStudioStore.setState({ error: "An unrelated simulation failed.", projectRevision: { name: "busy", revision: 1, projectId: null, stateSha256: null } });
    await get().saveProjectToServer("busy");
    expect(get().projectRevision).toMatchObject({ name: "busy", revision: 2 });
    expect(get().error).toBe("An unrelated simulation failed.");
    expect(get().projectSaveNotice).toBe(conflict);
    expect(offered()).toMatchObject({ name: "conflicting", baseRevision: 1 });
  });

  it("keeps a refused edit when the name chosen instead is taken as well", async () => {
    await staleProject("first-name");
    await saveProject("second-name", {});
    await get().saveProjectToServer("first-name");
    const pending = offered();
    expect(pending).toMatchObject({ name: "first-name", baseRevision: 1 });
    await get().saveProjectToServer("second-name");
    expect(get().projectSaveNotice?.name).toBe("second-name");
    expect(get().projectSaveNotice?.message).toContain("Choose an unused project name");
    expect(offered()).toBe(pending);
  });

  it("says why a refused edit was not kept while another process holds the new name, and keeps it when asked again", async () => {
    await staleProject("kept-late");
    await get().saveProjectToServer("kept-late");
    const pending = offered();
    await saveProject("kept-late-mine", {});
    await deleteProject("kept-late-mine");
    const letGo = occupy("kept-late-mine");
    await keep("kept-late-mine");
    const { projectBranchMessage, refusedEdits } = get();
    letGo();
    expect(refusedEdits).toEqual([pending]);
    expect(projectBranchMessage).toMatch(/^another writer held workspace 'kept-late-mine' /);
    await keep("kept-late-mine");
    expect(get()).toMatchObject({ projectBranchMessage: 'Kept as "kept-late-mine".', refusedEdits: [] });
  });

  it("replaces the advice to retry when the retry meets a storage that fails", async () => {
    await get().saveProjectToServer("before-the-failure");
    const letGo = occupy("unwritable");
    await get().saveProjectToServer("unwritable");
    expect(get().projectSaveNotice?.name).toBe("unwritable");
    letGo();
    // A plain file stands where the project's folder has to go.
    await writeFile(join(server?.root ?? "", "projects", "unwritable"), "");
    await get().saveProjectToServer("unwritable");
    expect(get().projectSaveNotice).toBeNull();
    expect(get().error).toBe(await refusalOf(() => saveProject("unwritable", {})));
  });

  it.each([409, 503])("clears its own %i notice when the project is saved after all, and leaves the edit it has not saved", async (status) => {
    const name = `cleared-${String(status)}`;
    await staleProject(name);
    const letGo = status === 503 ? occupy(name) : () => undefined;
    await get().saveProjectToServer(name);
    letGo();
    await get().loadProjectFromServer(name);
    await settled();
    expect(get().projectSaveNotice?.name).toBe(name);
    expect(offered() === undefined).toBe(status === 503);
    const { refusedEdits } = get();
    useStudioStore.setState({ error: "A job failed.", duration: 77 });
    await get().saveProjectToServer(name);
    expect(get()).toMatchObject({ projectSaveNotice: null, error: "A job failed.", projectRevision: { name, revision: 3 } });
    expect(get().refusedEdits).toEqual(refusedEdits);
  });

  it.each([409, 503])("keeps a later %i refusal when an older save succeeds", async (status) => {
    const name = `later-${String(status)}`;
    await staleProject(name);
    const refuse = async () => {
      const letGo = status === 503 ? occupy(name) : () => undefined;
      await get().saveProjectToServer(name);
      letGo();
      return get().projectSaveNotice;
    };
    const earlier = await refuse();
    await get().loadProjectFromServer(name);
    const answer = holdAnswer(SAVE);
    const older = get().saveProjectToServer(name);
    await answer.answered;
    useStudioStore.setState({ duration: 78 });
    const latest = await refuse();
    const { refusedEdits } = get();
    expect(latest?.name).toBe(name);
    expect(latest).not.toBe(earlier);
    answer.release();
    await older;
    expect(get().projectRevision).toMatchObject({ name, revision: 3 });
    expect(get().projectSaveNotice).toBe(latest);
    // What it saved is neither the edit refused before it nor the one refused after it.
    expect(refusedEdits).toHaveLength(status === 409 ? 2 : 0);
    expect(get().refusedEdits).toEqual(refusedEdits);
  });

  it("lists a save that completes after another project was opened, and leaves that project open", async () => {
    await saveProject("opened-during-a-save", { sourceMode: "ode", equations: ["dv/dt = -v"], duration: 25 });
    const answer = holdAnswer(SAVE);
    const saving = get().saveProjectToServer("left-behind");
    await answer.answered;
    await get().loadProjectFromServer("opened-during-a-save");
    answer.release();
    await saving;
    expect(get()).toMatchObject({
      projectRevision: { name: "opened-during-a-save", revision: 1 }, projectSaveResult: null, duration: 25, error: null,
    });
    expect(get().serverProjects.map((project) => project.name)).toContain("left-behind");
  });

  it("keeps the project saved last open when an earlier save is answered after it", async () => {
    const answer = holdAnswer(SAVE);
    const earlier = get().saveProjectToServer("saved-first");
    await answer.answered;
    get().setDuration(35);
    await get().saveProjectToServer("saved-last");
    const { projectRevision, projectSaveResult } = get();
    expect(projectRevision).toMatchObject({ name: "saved-last", revision: 1 });
    answer.release();
    await earlier;
    expect(get()).toMatchObject({ duration: 35, error: null, projectSaveNotice: null });
    expect(get().projectRevision).toBe(projectRevision);
    expect(get().projectSaveResult).toBe(projectSaveResult);
    // The earlier save stands all the same, and the next one goes where the page is.
    expect(get().serverProjects.map((project) => project.name)).toEqual(expect.arrayContaining(["saved-first", "saved-last"]));
    expect(await loadProject("saved-first")).toMatchObject({ state: { duration: 20 } });
    await get().saveProjectToServer("saved-last");
    expect(get().projectRevision).toMatchObject({ name: "saved-last", revision: 2 });
  });

  it("advises another name for a project that was deleted meanwhile, offers no branch from it, and that name takes the work", async () => {
    await get().saveProjectToServer("deleted-meanwhile");
    await deleteProject("deleted-meanwhile");
    useStudioStore.setState({ duration: 33 });
    const refusal = await get().saveProjectToServer("deleted-meanwhile");
    expect(refusal).toMatch(/no longer holds the project .* save the work under another name/);
    expect(get()).toMatchObject({
      projectSaveNotice: { name: "deleted-meanwhile", message: refusal }, refusedEdits: [], duration: 33, error: null,
    });

    expect(await get().saveProjectToServer("deleted-meanwhile-mine")).toBeNull();
    expect(await loadProject("deleted-meanwhile-mine")).toMatchObject({ revision: 1, state: { duration: 33 } });
  });

  it("branches nothing when no edit was refused", async () => {
    await keep();
    expect(requests).toEqual([]);
  });

  it.each([
    ["was deleted", "removed", false], ["was deleted, and another one has its name", "replaced", true],
  ])("keeps a refused edit whose project %s until it is saved under a name of its own", async (_, name, replaced) => {
    await staleProject(name);
    useStudioStore.setState({ duration: 33 });
    await get().saveProjectToServer(name);
    const pending = offered();
    await deleteProject(name);
    if (replaced) await saveProject(name, { duration: 5 });
    const taken = `${name}-taken`, copy = `${name}-copy`;
    await saveProject(taken, { duration: 1 });
    useStudioStore.setState({ duration: 44 });

    await keep();
    expect(get().projectBranchMessage).toBe("The project this edit was made in is not there any more. "
      + "Enter an unused name to keep the edit as a project of its own.");
    await keep(taken);
    expect(get().projectBranchMessage).toContain("unused name");
    expect(get()).toMatchObject({ refusedEdits: [pending], keepingRefusedEdit: false });
    expect(await loadProject(taken)).toMatchObject({ revision: 1, state: { duration: 1 } });

    await keep(copy);
    expect(get()).toMatchObject({ projectBranchMessage: `Kept as "${copy}".`, refusedEdits: [], keepingRefusedEdit: false });
    expect(await loadProject(copy)).toMatchObject({ revision: 1, state: { duration: 33 } });
    if (replaced) expect(await loadProject(name)).toMatchObject({ revision: 1, state: { duration: 5 } });
  });
});

describe("a name that another project has taken", () => {
  /**
   * Delete a project and save another one under its name, as another tab of the browser does.
   *
   * @param name - The name.
   * @returns The new project, as the service keeps it.
   */
  async function replace(name: string): Promise<unknown> {
    await deleteProject(name);
    await saveProject(name, { sourceMode: "ode", equations: ["dv/dt = 1"], duration: 5 });
    return loadProject(name);
  }

  it("is not written into by the project that had it, whose work stays on the page", async () => {
    await get().saveProjectToServer("taken-over");
    const mine = get().projectRevision;
    const other = await replace("taken-over");
    useStudioStore.setState({ duration: 33 });
    const refusal = await get().saveProjectToServer("taken-over");
    expect(refusal).toMatch(/no longer holds the project .* save the work under another name/);
    expect(get()).toMatchObject({
      projectSaveNotice: { name: "taken-over", message: refusal }, refusedEdits: [], projectRevision: mine, duration: 33, error: null,
    });
    expect(await loadProject("taken-over")).toEqual(other);

    // What the service advises works, and so does opening what has the name now.
    expect(await get().saveProjectToServer("taken-over-mine")).toBeNull();
    expect(await loadProject("taken-over-mine")).toMatchObject({ state: { duration: 33 } });
    await get().loadProjectFromServer("taken-over");
    expect(get().projectRevision?.projectId).not.toBe(mine?.projectId);
    expect(await get().saveProjectToServer("taken-over")).toBeNull();
    expect(get().projectRevision).toMatchObject({ name: "taken-over", revision: 2 });
  });

  it("keeps an edit that was refused earlier when a later save finds the name taken", async () => {
    await staleProject("taken-later");
    await get().saveProjectToServer("taken-later");
    const pending = offered();
    expect(pending).toMatchObject({ name: "taken-later", baseRevision: 1 });
    await replace("taken-later");
    await get().saveProjectToServer("taken-later");
    expect(offered()).toBe(pending);
  });

  it("is not deleted from a list that showed the project before it, and the list shows the new one", async () => {
    await get().saveProjectToServer("taken-listed");
    const listed = () => get().serverProjects.find((project) => project.name === "taken-listed");
    const before = listed();
    if (before === undefined) throw new Error("The list does not show the saved project.");
    const other = await replace("taken-listed");
    await get().deleteServerProject(before.name, before.project_id);
    expect(get().error).toMatch(/no longer holds the project/);
    expect(await loadProject("taken-listed")).toEqual(other);
    const after = listed();
    expect(after?.project_id).toMatch(/^[0-9a-f]{64}$/);
    expect(after?.project_id).not.toBe(before.project_id);
    expect(get().deletedProjects.filter((project) => project.name === "taken-listed")).toHaveLength(1);

    // The project that has the name now can be deleted, and the refusal goes with it.
    await get().deleteServerProject("taken-listed", after?.project_id ?? null);
    expect(get().error).toBeNull();
    expect(listed()).toBeUndefined();
    // Gone by now, and the page's list still names it.
    useStudioStore.setState({ serverProjects: after === undefined ? [] : [after] });
    await get().deleteServerProject("taken-listed", after?.project_id ?? null);
    expect(get().error).toMatch(/not found/i);
    expect(listed()).toBeUndefined();
  });
});

describe("deleting a project", () => {
  it("says why when another process holds it, and leaves the list as it was read", async () => {
    await get().saveProjectToServer("held");
    const listed = get().serverProjects, lists = asked("GET /api/project/list").length;
    const project = listed.find(({ name }) => name === "held");
    expect(project).toBeDefined();
    const letGo = occupy("held");
    await get().deleteServerProject("held", project?.project_id ?? null);
    letGo();
    expect(get().error).toMatch(/^another writer held workspace 'held' /);
    expect(get().serverProjects).toBe(listed);
    expect(asked("GET /api/project/list")).toHaveLength(lists);

    // Deleted after all, it takes no message with it that another action has left meanwhile.
    useStudioStore.setState({ error: "A job failed." });
    await get().deleteServerProject("held", project?.project_id ?? null);
    expect(get().serverProjects.map(({ name }) => name)).not.toContain("held");
    expect(get().error).toBe("A job failed.");
  });
});

describe("opening a project", () => {
  it("restores the revision asked for, records it and runs its experiment", async () => {
    await get().saveProjectToServer("restored");
    useStudioStore.setState({ duration: 30 });
    await get().saveProjectToServer("restored");
    useStudioStore.setState(initial, true);
    await get().loadProjectFromServer("restored", 1);
    await settled();
    expect(get()).toMatchObject({ sourceMode: "ode", duration: 20, projectRevision: { name: "restored", revision: 1 }, error: null });
    expect(get().result).not.toBeNull();
    expect(sent("POST /api/simulate")).toMatchObject([{ duration: 20 }]);
    await get().loadProjectFromServer("restored");
    expect(get()).toMatchObject({ duration: 30, projectRevision: { name: "restored", revision: 2 } });
    expect(asked("GET /api/project/load/restored?revision=1")).toHaveLength(1);
    expect(asked("GET /api/project/load/restored")).toHaveLength(1);
  });

  it("reports a project the service does not hold, and runs nothing", async () => {
    const refusal = await refusalOf(() => loadProject("never-saved"));
    await get().loadProjectFromServer("never-saved");
    await settled();
    expect(get()).toMatchObject({ error: refusal, duration: 20, projectRevision: null });
    expect(asked("POST /api/simulate")).toEqual([]);
  });

  it("keeps the project opened last when an older request fails after it", async () => {
    await get().saveProjectToServer("present");
    requests.length = 0;
    const answer = holdAnswer("GET /api/project/load/absent");
    const older = get().loadProjectFromServer("absent");
    await answer.answered;
    await get().loadProjectFromServer("present");
    answer.release();
    await older;
    await settled();
    expect(get()).toMatchObject({ projectRevision: { name: "present", revision: 1 }, duration: 20, error: null });
    expect(asked("POST /api/simulate")).toHaveLength(1);
  });
});

describe("listing the projects", () => {
  const LIST = "GET /api/project/list";

  it("says that a saved project is saved, and that the list after it could not be read", async () => {
    await get().saveProjectToServer("listed");
    const shown = get().serverProjects;
    const answer = holdAnswer(SAVE);
    const saving = get().saveProjectToServer("unlisted");
    await answer.answered;
    await withoutStorage(async () => { answer.release(); await saving; });
    expect(get().serverProjectsError).toMatch(/\S/);
    expect(get().error).toBeNull();
    expect(get()).toMatchObject({ projectRevision: { name: "unlisted", revision: 1 }, projectSaveNotice: null });
    expect(get().serverProjects).toBe(shown);

    await get().listServerProjects();
    expect(get().serverProjectsError).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).toContain("unlisted");
  });

  it("keeps a newer list free of an older request's failure", async () => {
    await get().saveProjectToServer("listed-again");
    const answer = holdAnswer(LIST);
    let older = Promise.resolve();
    await withoutStorage(async () => { older = get().listServerProjects(); await answer.answered; });
    await get().listServerProjects();
    const newer = get().serverProjects;
    expect(newer.map((project) => project.name)).toContain("listed-again");
    answer.release();
    await older;
    expect(get().serverProjectsError).toBeNull();
    expect(get().serverProjects).toBe(newer);
  });
});

it.each(["success", "conflict"] as const)("keeps the refused edit of another work when an older branch ends in %s", async (outcome) => {
  const name = `branched-${outcome}`;
  await staleProject(name);
  await saveProject(name, { duration: 6 }, 2);
  await get().saveProjectToServer(name);
  expect(offered()).toMatchObject({ baseRevision: 1 });
  if (outcome === "conflict") await saveProject(`${name}-copy`, {});
  const answer = holdAnswer(`POST /api/project/${name}/branch-refused-edit`);
  const older = keep(`${name}-copy`);
  await answer.answered;
  await get().loadProjectFromServer(name, 2);
  await get().saveProjectToServer(name);
  const [first, second] = get().refusedEdits;
  expect([first, second]).toMatchObject([{ name, baseRevision: 1 }, { name, baseRevision: 2 }]);
  answer.release();
  await older;
  expect(get().refusedEdits).toEqual(outcome === "success" ? [second] : [first, second]);
  expect(get().projectBranchMessage).toContain(outcome === "success" ? `Kept as "${name}-copy".` : "unused name");
  expect(get().keepingRefusedEdit).toBe(false);
});
