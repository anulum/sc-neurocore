// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What a project's save, branch, delete or restore brings after the person has signed out, on the live service

// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { listDeletedProjects, listProjects, loadProject, saveProject, setStudioAuthToken } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The first of the refused edits the page offers to keep. */
const offered = () => get().refusedEdits[0];
/** Keep that one, under a name of its own or one the service gives. */
const keep = (branchName?: string) => get().keepRefusedEdit(offered()?.submission ?? 0, branchName);
const password = randomUUID();
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
/** Every request as it leaves: its method and its path. */
const requests: string[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;

beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 90_000);

beforeEach(async () => {
  await get().loginBrowserUser("alice", password);
  expect(get().authSession).not.toBeNull();
}, 30_000);

afterEach(() => {
  held = null;
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await stopServer?.();
});

/**
 * Sign out while the service's answer to an action is on its way, and let it arrive after that.
 *
 * @param path - The path the action asks for.
 * @param action - The action.
 * @returns What was asked for once the person had signed out.
 */
async function answeredAfterSignOut(path: string, action: () => Promise<void>): Promise<string[]> {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  const late = action();
  await expect.poll(() => held, { timeout: 30_000, interval: 20 }).toBeNull();
  await get().logoutBrowserUser();
  const left = get();
  requests.length = 0;
  release();
  await late;
  // Whether an edit is being kept is about the request itself, which is over now.
  expect(get()).toEqual({ ...left, keepingRefusedEdit: false });
  return [...requests];
}

/** Open a project of this page, which another editor has moved on since, and have the next save of it refused. */
async function refuseAnEdit(name: string): Promise<void> {
  await get().saveProjectToServer(name);
  await saveProject(name, { duration: 5 }, 1);
  await get().saveProjectToServer(name);
  expect(offered()).toMatchObject({ name, baseRevision: 1 });
}

/** The names of the projects the service holds, once the same person has signed in again. */
async function heldProjects(): Promise<string[]> {
  await get().loginBrowserUser("alice", password);
  return (await listProjects()).map((project) => project.name);
}

it("a save that was made stands at the service, and leaves nothing on the page", async () => {
  let told: string | null | undefined;
  expect(await answeredAfterSignOut("/api/project/save", async () => { told = await get().saveProjectToServer("late"); })).toEqual([]);
  expect(told).toBeNull();
  expect(get()).toMatchObject({ projectRevision: null, projectSaveResult: null });
  expect(await heldProjects()).toContain("late");
}, 60_000);

it("a project that was asked for is not opened, and its refusal not told", async () => {
  await saveProject("asked", { duration: 5 }, null);
  for (const name of ["asked", "never-there"]) {
    expect(await answeredAfterSignOut(`/api/project/load/${name}`, () => get().loadProjectFromServer(name))).toEqual([]);
    expect(get()).toMatchObject({ duration: initial.duration, error: null, projectRevision: null });
    await get().loginBrowserUser("alice", password);
  }
}, 60_000);

it("a refused save leaves neither its conflict nor its reason", async () => {
  await get().saveProjectToServer("moved");
  await saveProject("moved", { duration: 5 }, 1);
  let told: string | null | undefined;
  expect(await answeredAfterSignOut("/api/project/save", async () => { told = await get().saveProjectToServer("moved"); })).toEqual([]);
  // Whoever asked for the save is told how it ended; only the page is not changed by it.
  expect(told).toContain("Use Keep refused edit");
  expect(get()).toMatchObject({ error: null, projectSaveNotice: null, refusedEdits: [] });
}, 60_000);

it("a branch that was made stands at the service, and the page says nothing of it", async () => {
  await refuseAnEdit("shared");
  expect(await answeredAfterSignOut("/api/project/shared/branch-refused-edit", () => keep("shared-kept"))).toEqual([]);
  expect(get().projectBranchMessage).toBeNull();
  expect(await heldProjects()).toContain("shared-kept");
}, 60_000);

it("a refused branch leaves no reason, and the next person can keep an edit", async () => {
  await refuseAnEdit("taken");
  await saveProject("taken-kept", {}, null);
  expect(await answeredAfterSignOut("/api/project/taken/branch-refused-edit", () => keep("taken-kept"))).toEqual([]);
  expect(get().projectBranchMessage).toBeNull();
  await get().loginBrowserUser("alice", password);
  await keep("taken-kept-too");
  expect(get().projectBranchMessage).toBe('Kept as "taken-kept-too".');
}, 60_000);

it("a delete and a restore stand at the service, and ask for no list", async () => {
  await saveProject("dropped", {}, null);
  expect(await answeredAfterSignOut("/api/project/dropped", () => get().deleteServerProject("dropped", null))).toEqual([]);
  expect(await heldProjects()).not.toContain("dropped");
  const [trashed] = (await listDeletedProjects()).deleted.filter((project) => project.name === "dropped");
  if (trashed === undefined) throw new Error("The service has no trashed project.");
  expect(await answeredAfterSignOut("/api/project/restore", () => get().restoreDeletedServerProject(trashed.token))).toEqual([]);
  await get().loginBrowserUser("alice", password);
  expect((await loadProject("dropped", null)).name).toBe("dropped");
}, 60_000);

it.each([
  ["delete", "/api/project/never-there", () => get().deleteServerProject("never-there", null)],
  ["restore", "/api/project/restore", () => get().restoreDeletedServerProject("never-there")],
])("a refused %s leaves no reason", async (_what, path, action) => {
  await action();
  expect(get().error).toMatch(/\S/);
  useStudioStore.setState({ error: null });
  expect(await answeredAfterSignOut(path, action)).toEqual([]);
  expect(get().error).toBeNull();
}, 60_000);
