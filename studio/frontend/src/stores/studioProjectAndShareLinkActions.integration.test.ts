// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio server projects and share links against the live service and the page's own address
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { deleteProject, restoreProject } from "../api/client";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { buildModelLinkUrl, buildStudioShareUrl } from "../studioUrlState";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let origin = "";

/** Every request the page starts, as method and path; recorded as it leaves. */
const requests: string[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  origin = server.origin;
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; dom.happyDOM.setURL(origin); });
afterEach(async () => {
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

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

describe("server projects", () => {
  it("saves under the name, keeps the revision the service gives and lists the projects again", async () => {
    await get().saveProjectToServer("alpha");
    expect(get().projectSaveResult).toMatchObject({ name: "alpha", revision: 1 });
    expect(get().projectRevision).toMatchObject({ name: "alpha", revision: 1 });
    expect(get().serverProjects.map((project) => project.name)).toContain("alpha");
    expect(requests).toContain("GET /api/project/list");
  }, 60_000);

  it("moves a deleted project to the trash and lists both again, since a delete can be undone", async () => {
    await get().saveProjectToServer("beta");
    requests.length = 0;
    await get().deleteServerProject("beta");
    expect(get().error).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).not.toContain("beta");
    expect(get().deletedProjects.map((project) => project.name)).toContain("beta");
  }, 60_000);

  it("restores a deleted project by its token and lists both again", async () => {
    await get().saveProjectToServer("gamma");
    await get().deleteServerProject("gamma");
    const deleted = get().deletedProjects.find((project) => project.name === "gamma");
    if (deleted === undefined) throw new Error("The trash does not list the deleted project.");
    await get().restoreDeletedServerProject(deleted.token);
    expect(get().error).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).toContain("gamma");
    expect(get().deletedProjects.map((project) => project.token)).not.toContain(deleted.token);
  }, 60_000);

  it("reports the service's refusal to delete a project it does not hold", async () => {
    const refusal = await refusalOf(() => deleteProject("never-saved"));
    await get().deleteServerProject("never-saved");
    expect(get().error).toBe(refusal);
  }, 60_000);

  it("reports the service's refusal to restore a token it does not know", async () => {
    const refusal = await refusalOf(() => restoreProject("unknown-token"));
    await get().restoreDeletedServerProject("unknown-token");
    expect(get().error).toBe(refusal);
  }, 60_000);

  it("reports a trash, a save and a list that cannot reach a service that is gone, and keeps the list it had", async () => {
    await get().saveProjectToServer("delta");
    const listed = get().serverProjects;
    const gone = await startCandidateTestServer();
    await gone.stop();
    dom.happyDOM.setURL(gone.origin);
    // The page's own request to each route gives the refusal the store must report for it.
    const refusal = (path: string, method = "GET") => refusalOf(() => fetch(path, { method }));
    await get().listDeletedServerProjects();
    expect(get().error).toBe(await refusal("/api/project/deleted"));
    await get().saveProjectToServer("epsilon");
    expect(get().error).toBe(await refusal("/api/project/save", "POST"));
    await get().listServerProjects();
    const reason = await refusal("/api/project/list");
    expect(get().error).toBe(`The project list could not be loaded (${reason}). The list shown may be out of date.`);
    expect(get().serverProjects).toBe(listed);
  }, 120_000);
});

describe("share links", () => {
  // Loading the catalogue chooses its first model and waits for that model's first run, and for any run
  // still holding the Studio: the live service's time, not the default hook limit.
  beforeEach(async () => { await get().loadModels(); }, 60_000);

  /**
   * Open the page at a link, as a reader following it does.
   *
   * @param link - The address.
   */
  const follow = (link: string) => { dom.happyDOM.setURL(link); };

  it("says so when a model link names a model the catalogue does not hold", async () => {
    follow(buildModelLinkUrl("Gone", window.location));
    await get().applyShareLink();
    expect(get().linkNotice).toContain("\"Gone\"");
    expect(requests.filter((request) => request.startsWith("GET /api/models/Gone"))).toStrictEqual([]);
  }, 60_000);

  it("opens the model a model link names and leaves the run settings alone", async () => {
    get().setCurrent(4);
    follow(buildModelLinkUrl("AdExNeuron", window.location));
    await get().applyShareLink();
    await expect.poll(() => get().modelDetail?.name ?? null, { timeout: 30_000, interval: 50 }).toBe("AdExNeuron");
    expect(get().current).toBe(4);
  }, 60_000);

  it("does nothing when the address carries no link", async () => {
    follow(`${origin}/`);
    const before = get().selectedModelName;
    requests.length = 0;
    await get().applyShareLink();
    expect(get().linkNotice).toBeNull();
    expect(get().selectedModelName).toBe(before);
    expect(requests).toStrictEqual([]);
  }, 60_000);

  it("says so when a shared run names a model the catalogue does not hold", async () => {
    follow(buildStudioShareUrl({ ...get(), sourceMode: "model", selectedModelName: "Gone", current: 2, duration: 50 }, window.location));
    await get().applyShareLink();
    expect(get().linkNotice).toContain("\"Gone\"");
    expect(get().current).not.toBe(2);
  }, 60_000);

  it("applies a shared run's settings and opens its model", async () => {
    follow(buildStudioShareUrl({
      ...get(), sourceMode: "model", selectedModelName: "AdExNeuron", current: 2, duration: 50, protocol: "constant",
    }, window.location));
    await get().applyShareLink();
    await expect.poll(() => get().modelDetail?.name ?? null, { timeout: 30_000, interval: 50 }).toBe("AdExNeuron");
    expect(get()).toMatchObject({ current: 2, duration: 50, protocol: "constant" });
  }, 60_000);

  // MATNeuron has a default current of its own, 0.7. A link's current stands over it, zero as well.
  it.each([2, 0])("keeps a shared current of %d over the model's own default, and runs with it", async (current) => {
    follow(buildStudioShareUrl({
      ...get(), sourceMode: "model", selectedModelName: "MATNeuron", current, duration: 50, protocol: "constant",
    }, window.location));
    await get().applyShareLink();
    expect(get().modelDetail).toMatchObject({ name: "MATNeuron", default_current: 0.7 });
    expect(get()).toMatchObject({ current, duration: 50, protocol: "constant", error: null });
    expect(get().result?.current_trace[0]).toBe(current);
  }, 60_000);
});
