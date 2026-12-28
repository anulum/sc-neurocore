// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio project client authentication tests

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterEach, describe, expect, it } from "vitest";

import {
  deleteProject, listDeletedProjects, listProjects, loadProject, loginStudioBrowserUser,
  restoreProject, saveProject, setStudioAuthToken,
} from "./api/client";
import type { ProjectSaveResponse } from "./api/types";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";

const page = window as unknown as Window;
const settings = page.happyDOM.settings.fetch;
const original = { address: window.location.href, headers: settings.requestHeaders, interceptor: settings.interceptor };
let server: CandidateTestServer | undefined;

afterEach(async () => {
  setStudioAuthToken(null);
  settings.interceptor = original.interceptor;
  settings.requestHeaders = original.headers;
  page.happyDOM.setURL(original.address);
  await server?.stop();
  server = undefined;
});

/**
 * Open the page on the server it calls. Supply the page's own origin on writes
 * because happy-dom leaves it out of same-origin requests.
 *
 * @param password - Optional password of the new Studio's administrator.
 * @returns The address of this test's Studio.
 */
async function openStudio(password?: string): Promise<string> {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  page.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { origin: window.location.origin },
  }];
  return server.origin;
}

/**
 * Observe outgoing requests without retaining a bearer value in the test report.
 *
 * @param session - The token issued by the running Studio, when signed in.
 * @returns The addresses and authorisation of the DELETE requests, in order.
 */
function observeDeletes(session?: string) {
  const calls: { url: string; header: string }[] = [];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "DELETE") {
        const value = request.headers.get("authorization");
        const header = value === null ? "absent"
          : session && value === `Bearer ${session}` ? "session" : "unexpected";
        calls.push({ url: request.url, header });
      }
      return Promise.resolve();
    },
  };
  return calls;
}

/**
 * Delete the saved project and follow its receipt through trash and restoration.
 *
 * @param saved - Identity and state digest returned by the original save.
 * @param duration - Simulation setting that must survive the round trip.
 */
async function deleteAndRestore(saved: ProjectSaveResponse, duration: number): Promise<void> {
  const { project_id: projectId, state_sha256: digest } = saved;
  expect(projectId).toMatch(/^[0-9a-f]{64}$/);
  expect(digest).toMatch(/^[0-9a-f]{64}$/);
  expect(saved.revision).toBe(1);
  const receipt = await deleteProject("demo");
  expect(await listProjects()).toEqual([]);
  const { deleted } = await listDeletedProjects();
  expect(deleted.length).toBe(1);
  const [entry] = deleted;
  if (!entry) throw new Error("Studio returned no recoverable project");
  expect(entry.name).toBe("demo");
  if (!("token" in receipt)) throw new Error("Missing restore token on deletion");
  const { token, ...details } = receipt;
  expect(details).toEqual({ deleted: "demo", recoverable: true });
  expect(entry.token.trim().length).toBeGreaterThan(0);
  expect(token === entry.token).toBe(true);
  expect(await restoreProject(entry.token)).toEqual({ restored: "demo", project_id: projectId, revision: 1 });
  expect(await loadProject("demo")).toMatchObject({
    project_id: projectId, revision: 1, state_sha256: digest, state: { duration },
  });
  expect((await listDeletedProjects()).deleted.length).toBe(0);
}

describe("project client authentication", () => {
  it("deletes with the active bearer and preserves the revision when signed out", async () => {
    const password = crypto.randomUUID();
    const origin = await openStudio(password);
    const { access_token: token } = await loginStudioBrowserUser("alice", password);
    setStudioAuthToken(token);
    const saved = await saveProject("demo", { duration: 10 });
    const calls = observeDeletes(token);

    setStudioAuthToken(null);
    await expect(deleteProject("demo")).rejects.toMatchObject({ status: 401 });
    setStudioAuthToken(token);
    expect(await loadProject("demo")).toMatchObject({
      project_id: saved.project_id, revision: 1, state_sha256: saved.state_sha256, state: { duration: 10 },
    });
    expect((await listDeletedProjects()).deleted.length).toBe(0);

    await deleteAndRestore(saved, 10);
    const url = `${origin}/api/project/demo`;
    expect(calls).toEqual([{ url, header: "absent" }, { url, header: "session" }]);
  });

  it("omits the bearer when deleting a local project without a session", async () => {
    const origin = await openStudio();
    const saved = await saveProject("demo", { duration: 11 });
    const calls = observeDeletes();

    await deleteAndRestore(saved, 11);
    expect(calls).toEqual([{ url: `${origin}/api/project/demo`, header: "absent" }]);
  });
});
