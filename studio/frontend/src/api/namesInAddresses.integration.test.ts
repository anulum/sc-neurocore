// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — names with reserved characters in the addresses of the service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import {
  fetchStudioJobArtifact, fetchStudioJobRecord, loginStudioBrowserUser, rotateStudioIdentityBrowserUserPassword,
  updateStudioIdentityBrowserUser, updateStudioIdentityServiceAccount,
} from "./adminApi";
import { cancelCandidateJob, candidateFromCatalogue, candidateJobArtifact, getCandidateJob } from "./candidatesApi";
import { cancelLaboratoryJob, laboratoryJob } from "./fitsApi";
import { graphModelContract } from "./graphApi";
import { setStudioAuthToken, StudioRequestError } from "./http";
import { fetchModelCapabilities, fetchModelDetail, fetchModelDoc, fetchPreset } from "./modelsApi";
import {
  addReviewComment, branchRefusedEdit, deleteProject, listDeletedProjects, listProjectRevisions, listProjects,
  listReviewComments, loadProject, restoreProject, saveProject,
} from "./projectApi";
import { listProjectDatasets } from "./projectDatasetsApi";
import { downloadTrainingCheckpoint, exportTrainingCheckpoint, fetchTrainingStatus } from "./trainingApi";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
let server: CandidateTestServer | null = null;
/** The method and the full address of every request that left the page. */
const requests: string[] = [];

beforeAll(async () => {
  const password = crypto.randomUUID();
  const { origin } = server = await startCandidateTestServer(password, ["studio.admin"]);
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${request.url.slice(origin.length)}`);
      return Promise.resolve();
    },
  };
  setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
});

beforeEach(() => { requests.length = 0; });

afterAll(async () => {
  setStudioAuthToken(null);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

describe("a project whose name would mean something else in an address", () => {
  // Unencoded, each call below would reach the project "cell" instead, and some of them its first revision.
  const other = "cell", name = "cell?revision=1#100% of it&more";
  const { signal } = new AbortController();

  it("is the one that is read, branched, commented on, deleted and brought back", async () => {
    await saveProject(other, { duration: 1 });
    await saveProject(name, { duration: 10 });
    await saveProject(name, { duration: 20 }, 1);

    expect(await loadProject(name)).toMatchObject({ name, revision: 2, state: { duration: 20 } });
    expect(await loadProject(name, 1)).toMatchObject({ name, revision: 1, state: { duration: 10 } });
    expect((await listProjectRevisions(name)).revisions.map(({ revision }) => revision)).toEqual([1, 2]);

    const branch = `${name} kept`;
    await branchRefusedEdit(name, { duration: 30 }, 1, branch);
    expect(await loadProject(branch)).toMatchObject({ name: branch, state: { duration: 30 } });
    expect((await listProjects()).map((project) => project.name).sort()).toEqual([other, name, branch].sort());

    const comment = await addReviewComment(name, 1, "Why ten?", null);
    expect((await listReviewComments(name, 1)).comments).toEqual([{ ...comment, revision_status: "matches" }]);
    expect((await listReviewComments(other, 1)).comments).toEqual([]);
    expect(await listProjectDatasets(name, null, signal)).toEqual([]);

    const identity = (await listProjects()).find((project) => project.name === name)?.project_id;
    expect(identity).toEqual(expect.any(String));
    expect(await deleteProject(name)).toMatchObject({ deleted: name });
    expect((await listProjects()).map((project) => project.name).sort()).toEqual([other, branch].sort());
    await expect(loadProject(name)).rejects.toThrow(StudioRequestError);
    expect(await loadProject(other)).toMatchObject({ name: other, state: { duration: 1 } });
    const [deleted] = (await listDeletedProjects()).deleted;
    expect(deleted?.name).toBe(name);
    expect(await restoreProject(deleted?.token ?? "")).toEqual({ restored: name, revision: 2, project_id: identity });
    expect(await loadProject(name)).toMatchObject({ name, revision: 2, state: { duration: 20 } });
  });
});

describe("a project that is called like a part of an address", () => {
  it("shows its own history, comments and datasets", async () => {
    // At `/api/project/load/comments` the service opens the project "comments", and so on.
    for (const name of ["load", "revisions", "comments", "datasets"]) await saveProject(name, { note: name });
    const comment = await addReviewComment("load", 1, "Whose comment?", null);

    expect(await listProjectRevisions("load")).toMatchObject({ name: "load", revisions: [{ revision: 1 }] });
    expect((await listReviewComments("load", 1)).comments).toEqual([{ ...comment, revision_status: "matches" }]);
    expect(await listProjectDatasets("load", null, new AbortController().signal)).toEqual([]);
    expect(await loadProject("comments")).toMatchObject({ name: "comments", state: { note: "comments" } });
  });
});

describe("a name the service does not know", () => {
  const account = { active: false, expires_at_utc: null, roles: ["studio.viewer"] };

  it.each<[string, (unknown: string) => Promise<unknown>, string, number?]>([
    ["model", (unknown) => fetchModelDetail(unknown), "GET /api/models/*"],
    ["model's capabilities", (unknown) => fetchModelCapabilities(unknown), "GET /api/models/*/capabilities", 422],
    ["model's documentation", (unknown) => fetchModelDoc(unknown), "GET /api/models/*/doc"],
    ["model of a population", (unknown) => graphModelContract(unknown), "GET /api/graph/models/*"],
    ["model to edit", (unknown) => candidateFromCatalogue(unknown), "GET /api/candidates/from-catalogue/*"],
    ["preset", (unknown) => fetchPreset(unknown), "GET /api/presets/*"],
    ["training", (unknown) => fetchTrainingStatus(unknown), "GET /api/training/status/*"],
    ["training's checkpoint", (unknown) => exportTrainingCheckpoint(unknown), "GET /api/training/checkpoint/*"],
    ["training's checkpoint as a file", (unknown) => downloadTrainingCheckpoint(unknown), "GET /api/training/checkpoint/*"],
    ["laboratory job", (unknown) => laboratoryJob(unknown), "GET /api/fits/jobs/*"],
    ["laboratory job to cancel", (unknown) => cancelLaboratoryJob(unknown), "POST /api/fits/jobs/*/cancel"],
    ["candidate job", (unknown) => getCandidateJob(unknown), "GET /api/candidates/jobs/*"],
    ["candidate job to cancel", (unknown) => cancelCandidateJob(unknown), "POST /api/candidates/jobs/*/cancel"],
    ["candidate job's file", (unknown) => candidateJobArtifact(unknown, "out/a b?.v"), "GET /api/candidates/jobs/*/artifacts/out/a%20b%3F.v"],
    ["job", (unknown) => fetchStudioJobRecord(unknown), "GET /api/studio/jobs/*"],
    ["job's file", (unknown) => fetchStudioJobArtifact(unknown, "out/a b?.v"), "GET /api/studio/jobs/*/artifacts/out/a%20b%3F.v"],
    ["machine's account", (unknown) => updateStudioIdentityServiceAccount(unknown, account), "PATCH /api/studio/identity/service-accounts/*"],
    ["person's account", (unknown) => updateStudioIdentityBrowserUser(unknown, account), "PATCH /api/studio/identity/browser-users/*"],
    ["person's password", (unknown) => rotateStudioIdentityBrowserUserPassword(unknown, { password: crypto.randomUUID() }), "POST /api/studio/identity/browser-users/*/password"],
    ["project", (unknown) => loadProject(unknown), "GET /api/project/load/*"],
    ["project's history", (unknown) => listProjectRevisions(unknown), "GET /api/projects/*/revisions"],
  ])("stays one part of the address and is refused: a %s", async (_what, ask, address, refusal = 404) => {
    await expect(ask("a?b=1#c%25")).rejects.toMatchObject({ status: refusal });
    // The service has no address with a further part here, and refuses what it does not have.
    await expect(ask("../a")).rejects.toMatchObject({ status: 403 });
    expect(requests).toEqual(["a%3Fb%3D1%23c%2525", "..%2Fa"].map((part) => address.replaceAll("*", part)));
  });
});
