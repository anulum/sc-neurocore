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
}, 90_000);

/** Wait until no run is under way or about to start. */
async function settled(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 20 }).toBe(false);
}

beforeEach(() => {
  requests.length = 0;
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
});
afterEach(async () => { await settled(); useStudioStore.setState(initial, true); }, 60_000);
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
  expect(get().projectRevision).toEqual({ name, revision: 1 });
}

describe("saving against a revision", () => {
  it("states the revision the open project is at, and none for another name", async () => {
    await get().saveProjectToServer("stated");
    await get().saveProjectToServer("stated");
    await get().saveProjectToServer("stated-other");
    expect(sent(SAVE)).toMatchObject([
      { name: "stated", expected_revision: null }, { name: "stated", expected_revision: 1 }, { name: "stated-other", expected_revision: null },
    ]);
    expect(get().projectRevision).toEqual({ name: "stated-other", revision: 1 });
  }, 60_000);

  it("keeps a stale save's edit so that it can be branched, and branches it", async () => {
    await staleProject("stale");
    const refusal = await refusalOf(() => saveProject("stale", {}, 1));
    useStudioStore.setState({ duration: 33 });
    await get().saveProjectToServer("stale");
    expect(get().projectSaveNotice).toEqual({
      name: "stale",
      message: `${refusal} Use Keep refused edit to save the submitted version. To save later edits, use Save project with a new name.`,
    });
    expect(get().refusedEdit).toMatchObject({ name: "stale", baseRevision: 1 });

    await get().keepRefusedEdit();
    const branch = "stale (from revision 1)";
    expect(get()).toMatchObject({ projectBranchMessage: `Kept as "${branch}".`, refusedEdit: null, projectSaveNotice: null });
    expect(get().serverProjects.map((project) => project.name)).toContain(branch);
    expect(await loadProject(branch)).toMatchObject({ state: { duration: 33, equations: ["dv/dt = -v"] } });
  }, 60_000);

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
    const keep = get().keepRefusedEdit;
    await Promise.all([keep(), keep()]);
    expect(asked(branching)).toHaveLength(1);
    expect(get().refusedEdit?.state).toEqual(submitted);
    expect(get().projectBranchMessage).toContain("unused name");
    await keep("submitted-alternate");
    expect(sent(branching)).toEqual([
      { state: submitted, base_revision: 1 }, { state: submitted, base_revision: 1, branch_name: "submitted-alternate" },
    ]);
    expect(get().refusedEdit).toBeNull();
    expect(get().projectRevision).toEqual({ name: "opened-meanwhile", revision: 1 });
  }, 60_000);

  it("leaves another project's conflict and an unrelated error alone when a busy project is saved after all", async () => {
    await get().saveProjectToServer("busy");
    const letGo = occupy("busy");
    await get().saveProjectToServer("busy");
    expect(get().projectSaveNotice).toMatchObject({ name: "busy" });
    expect(get().projectSaveNotice?.message).toContain("can be retried");
    expect(get().refusedEdit).toBeNull();
    letGo();

    await staleProject("conflicting");
    await get().saveProjectToServer("conflicting");
    const conflict = get().projectSaveNotice;
    expect(conflict?.name).toBe("conflicting");
    useStudioStore.setState({ error: "An unrelated simulation failed.", projectRevision: { name: "busy", revision: 1 } });
    await get().saveProjectToServer("busy");
    expect(get().projectRevision).toEqual({ name: "busy", revision: 2 });
    expect(get().error).toBe("An unrelated simulation failed.");
    expect(get().projectSaveNotice).toBe(conflict);
    expect(get().refusedEdit).toMatchObject({ name: "conflicting", baseRevision: 1 });
  }, 90_000);

  it("keeps a refused edit when the name chosen instead is taken as well", async () => {
    await staleProject("first-name");
    await saveProject("second-name", {});
    await get().saveProjectToServer("first-name");
    const pending = get().refusedEdit;
    expect(pending).toMatchObject({ name: "first-name", baseRevision: 1 });
    await get().saveProjectToServer("second-name");
    expect(get().projectSaveNotice?.name).toBe("second-name");
    expect(get().projectSaveNotice?.message).toContain("Choose an unused project name");
    expect(get().refusedEdit).toBe(pending);
  }, 60_000);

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
  }, 90_000);

  it.each([409, 503])("clears its own %i refusal when the project is saved after all", async (status) => {
    const name = `cleared-${String(status)}`;
    await staleProject(name);
    const letGo = status === 503 ? occupy(name) : () => undefined;
    await get().saveProjectToServer(name);
    letGo();
    await get().loadProjectFromServer(name);
    await settled();
    expect(get().projectSaveNotice?.name).toBe(name);
    expect(get().refusedEdit === null).toBe(status === 503);
    useStudioStore.setState({ error: "A job failed." });
    await get().saveProjectToServer(name);
    expect(get()).toMatchObject({
      projectSaveNotice: null, refusedEdit: null, error: "A job failed.", projectRevision: { name, revision: 3 },
    });
  }, 90_000);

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
    const latest = await refuse();
    const { refusedEdit } = get();
    expect(latest?.name).toBe(name);
    expect(latest).not.toBe(earlier);
    answer.release();
    await older;
    expect(get().projectRevision).toEqual({ name, revision: 3 });
    expect(get().projectSaveNotice).toBe(latest);
    expect(get().refusedEdit).toBe(refusedEdit);
  }, 90_000);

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
  }, 60_000);

  it("branches nothing when no edit was refused", async () => {
    await get().keepRefusedEdit();
    expect(requests).toEqual([]);
  });

  it("says why the service cannot keep a refused edit, and keeps it here", async () => {
    await staleProject("removed");
    await get().saveProjectToServer("removed");
    const pending = get().refusedEdit;
    await deleteProject("removed");
    await get().keepRefusedEdit();
    expect(get().projectBranchMessage).toBe("Project 'removed' revision 1 not found");
    expect(get().refusedEdit).toBe(pending);
    expect(get().keepingRefusedEdit).toBe(false);
  }, 60_000);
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
  }, 60_000);

  it("reports a project the service does not hold, and runs nothing", async () => {
    const refusal = await refusalOf(() => loadProject("never-saved"));
    await get().loadProjectFromServer("never-saved");
    await settled();
    expect(get()).toMatchObject({ error: refusal, duration: 20, projectRevision: null });
    expect(asked("POST /api/simulate")).toEqual([]);
  }, 60_000);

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
  }, 60_000);
});

describe("listing the projects", () => {
  const LIST = "GET /api/project/list";
  const failed = /^The project list could not be loaded \(.*\S.*\)\. The list shown may be out of date\.$/;

  it("says that a saved project is saved, and that the list after it could not be read", async () => {
    await get().saveProjectToServer("listed");
    const shown = get().serverProjects;
    const answer = holdAnswer(SAVE);
    const saving = get().saveProjectToServer("unlisted");
    await answer.answered;
    await withoutStorage(async () => { answer.release(); await saving; });
    expect(get().error).toMatch(failed);
    expect(get()).toMatchObject({ projectRevision: { name: "unlisted", revision: 1 }, projectSaveNotice: null });
    expect(get().serverProjects).toBe(shown);

    useStudioStore.setState({ error: null });
    await get().listServerProjects();
    expect(get().error).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).toContain("unlisted");
  }, 60_000);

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
    expect(get().error).toBeNull();
    expect(get().serverProjects).toBe(newer);
  }, 60_000);
});

it.each(["success", "conflict"] as const)("keeps the newer refused edit when an older branch ends in %s", async (outcome) => {
  const name = `branched-${outcome}`;
  await staleProject(name);
  await saveProject(name, { duration: 6 }, 2);
  await get().saveProjectToServer(name);
  expect(get().refusedEdit).toMatchObject({ baseRevision: 1 });
  if (outcome === "conflict") await saveProject(`${name}-copy`, {});
  const answer = holdAnswer(`POST /api/project/${name}/branch-refused-edit`);
  const older = get().keepRefusedEdit(`${name}-copy`);
  await answer.answered;
  await get().loadProjectFromServer(name, 2);
  await get().saveProjectToServer(name);
  const newer = get().refusedEdit;
  expect(newer).toMatchObject({ name, baseRevision: 2 });
  answer.release();
  await older;
  expect(get().refusedEdit).toBe(newer);
  expect(get()).toMatchObject({ projectBranchMessage: null, keepingRefusedEdit: false });
}, 60_000);
