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

import { deleteProject, restoreProject, saveProject } from "../api/client";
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
});

beforeEach(() => { requests.length = 0; dom.happyDOM.setURL(origin); });
afterEach(async () => {
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
});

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
  });

  it("moves a deleted project to the trash and lists both again, since a delete can be undone", async () => {
    await get().saveProjectToServer("beta");
    requests.length = 0;
    await get().deleteServerProject("beta", null);
    expect(get().error).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).not.toContain("beta");
    expect(get().deletedProjects.map((project) => project.name)).toContain("beta");
  });

  it("restores a deleted project by its token and lists both again", async () => {
    await get().saveProjectToServer("gamma");
    await get().deleteServerProject("gamma", null);
    const deleted = get().deletedProjects.find((project) => project.name === "gamma");
    if (deleted === undefined) throw new Error("The trash does not list the deleted project.");
    await get().restoreDeletedServerProject(deleted.token);
    expect(get().error).toBeNull();
    expect(get().serverProjects.map((project) => project.name)).toContain("gamma");
    expect(get().deletedProjects.map((project) => project.token)).not.toContain(deleted.token);
  });

  it("reports the service's refusal to delete a project it does not hold", async () => {
    const refusal = await refusalOf(() => deleteProject("never-saved"));
    await get().deleteServerProject("never-saved", null);
    expect(get().error).toBe(refusal);
  });

  it("reports the service's refusal to restore a token it does not know", async () => {
    const refusal = await refusalOf(() => restoreProject("unknown-token"));
    await get().restoreDeletedServerProject("unknown-token");
    expect(get().error).toBe(refusal);
  });

  it("says that the name of a deleted project is in use, and lists the project of another session that has it", async () => {
    await get().saveProjectToServer("zeta");
    const own = get().projectSaveResult?.project_id;
    await get().deleteServerProject("zeta", null);
    const deleted = get().deletedProjects.find((project) => project.name === "zeta");
    if (deleted === undefined) throw new Error("The trash does not list the deleted project.");
    const taken = await saveProject("zeta", { duration: 12 });
    expect(get().serverProjects.map((project) => project.name)).not.toContain("zeta");

    await get().restoreDeletedServerProject(deleted.token);
    expect(get().error).toBe("the name of the deleted project is in use. Nothing was changed: the deleted project stays in the trash, "
      + "and what has the name stays as it is. To restore the deleted project, first delete the project that has its name now; "
      + "that one can be restored later, too.");
    expect(get().serverProjects.find((project) => project.name === "zeta")).toMatchObject({ project_id: taken.project_id });
    expect(get().deletedProjects.map((project) => project.token)).toContain(deleted.token);

    // What the sentence says to do does it; the sentence stays until then.
    const advice = get().error;
    await get().deleteServerProject("zeta", taken.project_id);
    expect(get().error).toBe(advice);
    await get().restoreDeletedServerProject(deleted.token);
    expect(get().error).toBeNull();
    expect(get().serverProjects.find((project) => project.name === "zeta")).toMatchObject({ project_id: own });
  });

  it("takes a deleted project out of the list when another session has restored it", async () => {
    await get().saveProjectToServer("eta");
    await get().deleteServerProject("eta", null);
    const deleted = get().deletedProjects.find((project) => project.name === "eta");
    if (deleted === undefined) throw new Error("The trash does not list the deleted project.");
    await restoreProject(deleted.token);

    const refusal = await refusalOf(() => restoreProject(deleted.token));
    await get().restoreDeletedServerProject(deleted.token);
    expect(get().error).toBe(refusal);
    expect(get().deletedProjects.map((project) => project.token)).not.toContain(deleted.token);
    expect(get().serverProjects.map((project) => project.name)).toContain("eta");
  });

  it("reports a trash, a save and a list that cannot reach a service that is gone, and keeps the list it had", async () => {
    await get().saveProjectToServer("delta");
    const listed = get().serverProjects;
    const gone = await startCandidateTestServer();
    await gone.stop();
    dom.happyDOM.setURL(gone.origin);
    // The page's own request to each route gives the refusal the store must report for it.
    const refusal = (path: string, method = "GET") => refusalOf(() => fetch(path, { method }));
    await get().listDeletedServerProjects();
    expect(get()).toMatchObject({ deletedProjectsError: await refusal("/api/project/deleted"), error: null });
    await get().saveProjectToServer("epsilon");
    expect(get().error).toBe(await refusal("/api/project/save", "POST"));
    await get().listServerProjects();
    expect(get().serverProjectsError).toBe(await refusal("/api/project/list"));
    expect(get().serverProjects).toBe(listed);
  });
});

describe("share links", () => {
  // Loading the catalogue chooses its first model and waits for that model's first run, and for any run
  // still holding the Studio: the live service's time, not the default hook limit.
  beforeEach(async () => { await get().loadModels(); });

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
  });

  it("opens the model a model link names and leaves the run settings alone", async () => {
    get().setCurrent(4);
    follow(buildModelLinkUrl("AdExNeuron", window.location));
    await get().applyShareLink();
    await expect.poll(() => get().modelDetail?.name ?? null, { interval: 50 }).toBe("AdExNeuron");
    expect(get().current).toBe(4);
  });

  it("does nothing when the address carries no link", async () => {
    follow(`${origin}/`);
    const before = get().selectedModelName;
    requests.length = 0;
    await get().applyShareLink();
    expect(get().linkNotice).toBeNull();
    expect(get().selectedModelName).toBe(before);
    expect(requests).toStrictEqual([]);
  });

  it("says so when a shared run names a model the catalogue does not hold", async () => {
    follow(buildStudioShareUrl({ ...get(), sourceMode: "model", selectedModelName: "Gone", current: 2, duration: 50 }, window.location));
    await get().applyShareLink();
    expect(get().linkNotice).toContain("\"Gone\"");
    expect(get().current).not.toBe(2);
  });

  it("applies a shared run's settings and opens its model", async () => {
    follow(buildStudioShareUrl({
      ...get(), sourceMode: "model", selectedModelName: "AdExNeuron", current: 2, duration: 50, protocol: "constant",
    }, window.location));
    await get().applyShareLink();
    await expect.poll(() => get().modelDetail?.name ?? null, { interval: 50 }).toBe("AdExNeuron");
    expect(get()).toMatchObject({ current: 2, duration: 50, protocol: "constant" });
  });

  // MATNeuron has a default current of its own, 0.7. A link's current stands over it, zero as well.
  it.each([2, 0])("keeps a shared current of %d over the model's own default, and runs with it", async (current) => {
    follow(buildStudioShareUrl({
      ...get(), sourceMode: "model", selectedModelName: "MATNeuron", current, duration: 50, protocol: "constant",
    }, window.location));
    await get().applyShareLink();
    expect(get().modelDetail).toMatchObject({ name: "MATNeuron", default_current: 0.7 });
    expect(get()).toMatchObject({ current, duration: 50, protocol: "constant", error: null });
    expect(get().result?.current_trace[0]).toBe(current);
  });
});
