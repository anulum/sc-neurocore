// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Restored experiments on the live Studio service: what is asked for, what runs, and which restore wins

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method, path and query, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
/** Answers held back by method, path and query until released; a held answer is never changed. */
const held = new Map<string, Promise<void>>();

/**
 * The line a request is recorded and held under.
 *
 * @param request - The request.
 * @returns Its method, path and query.
 */
function lineOf(request: { method: string; url: string }): string {
  const { pathname, search } = new URL(request.url);
  return `${request.method} ${pathname}${search}`;
}

/**
 * Hold the answer to a request until it is released.
 *
 * @param line - The request's line.
 * @returns Lets the answer through.
 */
function holdAnswer(line: string): () => void {
  let release: () => void = () => undefined;
  held.set(line, new Promise((resolve) => { release = resolve; }));
  return release;
}

/**
 * The page's requests whose line begins with a text.
 *
 * @param start - The beginning of the line.
 * @returns The requests so far.
 */
const asked = (start: string) => requests.filter((request) => request.line.startsWith(start));

/** Wait until no simulation runs or waits. */
async function settled(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push({ line: lineOf(request), body: request.method === "POST" ? await request.clone().text() : null });
    },
    afterAsyncResponse: async ({ request }) => { await held.get(lineOf(request)); },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; localStorage.clear(); });
afterEach(async () => {
  held.clear();
  await settled();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Save the equations of a decaying state, run for a time of its own, as a session.
 *
 * @param name - The session.
 */
function saveEquations(name: string): void {
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 80 });
  expect(get().saveSession(name).status).toBe("ok");
}

/**
 * Save a model with a run time of its own as a session.
 *
 * @param name - The session.
 * @param model - The model, which the service need not know.
 */
function saveModel(name: string, model: string): void {
  useStudioStore.setState({ sourceMode: "model", selectedModelName: model, duration: 60 });
  expect(get().saveSession(name).status).toBe("ok");
}

describe("showing a restored experiment", () => {
  it("runs restored equations at once and asks for no model", async () => {
    saveEquations("equations");
    await get().selectModel("AdExNeuron");
    requests.length = 0;
    get().loadSession("equations");
    await settled();
    expect(get()).toMatchObject({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 80, error: null });
    expect(asked("GET /api/models")).toEqual([]);
    expect(asked("POST /api/simulate").map((run) => parseStudioJson(run.body ?? "null"))).toMatchObject([{ equations: ["dv/dt = -v"], duration: 80 }]);
  }, 120_000);

  it("restores a workspace without a chosen model, asks for no details and runs nothing", async () => {
    saveModel("dataset workspace", "");
    await get().selectModel("AdExNeuron");
    expect(get().modelDetail?.name).toBe("AdExNeuron");
    requests.length = 0;
    get().loadSession("dataset workspace");
    await settled();
    expect(get()).toMatchObject({ selectedModelName: "", modelDetail: null, error: null });
    expect(requests).toEqual([]);
  }, 120_000);

  it("runs a restored model only once its details are here, for the restored time", async () => {
    saveModel("integrator", "PerfectIntegratorNeuron");
    await get().selectModel("AdExNeuron");
    requests.length = 0;
    const release = holdAnswer("GET /api/models/PerfectIntegratorNeuron");
    get().loadSession("integrator");
    await expect.poll(() => asked("GET /api/models/PerfectIntegratorNeuron").length, { timeout: 30_000, interval: 20 }).toBe(1);
    expect(get()).toMatchObject({ selectedModelName: "PerfectIntegratorNeuron", modelDetail: null, duration: 60 });
    expect(asked("POST")).toEqual([]);
    release();
    await expect.poll(() => asked("POST").length, { timeout: 30_000, interval: 50 }).toBe(1);
    await settled();
    expect(get().modelDetail?.name).toBe("PerfectIntegratorNeuron");
    expect(asked("POST").map((run) => run.line)).toEqual(["POST /api/models/simulate"]);
    expect(parseStudioJson(asked("POST")[0]?.body ?? "null")).toMatchObject({ model_name: "PerfectIntegratorNeuron", duration: 60 });
  }, 120_000);

  it.each([
    ["details", "PerfectIntegratorNeuron"],
    ["refusal", "NoSuchNeuron"],
  ])("drops a model's %s once a later restore has started", async (_, model) => {
    saveModel("model", model);
    saveEquations("equations");
    requests.length = 0;
    const release = holdAnswer(`GET /api/models/${model}`);
    get().loadSession("model");
    await expect.poll(() => asked(`GET /api/models/${model}`).length, { timeout: 30_000, interval: 20 }).toBe(1);
    get().loadSession("equations");
    release();
    await dom.happyDOM.waitUntilComplete();
    await settled();
    expect(get()).toMatchObject({ sourceMode: "ode", equations: ["dv/dt = -v"], modelDetail: null, error: null });
    expect(asked("POST").map((run) => run.line)).toEqual(["POST /api/simulate"]);
  }, 120_000);

  it("keeps the project revision asked for last when an older one arrives after it", async () => {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
    await get().saveProjectToServer("alpha");
    useStudioStore.setState({ duration: 30 });
    await get().saveProjectToServer("alpha");
    expect(get().projectRevision).toEqual({ name: "alpha", revision: 2 });
    requests.length = 0;
    const release = holdAnswer("GET /api/project/load/alpha?revision=1");
    const older = get().loadProjectFromServer("alpha", 1);
    await get().loadProjectFromServer("alpha", 2);
    release();
    await older;
    await settled();
    expect(asked("GET /api/project/load/alpha").map((request) => request.line))
      .toEqual(["GET /api/project/load/alpha?revision=1", "GET /api/project/load/alpha?revision=2"]);
    expect(get()).toMatchObject({ projectRevision: { name: "alpha", revision: 2 }, duration: 30, error: null });
    expect(asked("POST /api/simulate").map((run) => parseStudioJson(run.body ?? "null"))).toMatchObject([{ duration: 30 }]);
  }, 120_000);
});
