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
/** The id of the session that the page shows under a name. */
const sessionId = (name: string) => get().savedSessions.find((session) => session.name === name)?.id ?? "not on view";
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
    get().loadSession(sessionId("equations"));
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
    get().loadSession(sessionId("dataset workspace"));
    await settled();
    expect(get()).toMatchObject({ selectedModelName: "", modelDetail: null, error: null });
    expect(requests).toEqual([]);
  }, 120_000);

  it("runs a restored model only once its details are here, for the restored time", async () => {
    saveModel("integrator", "PerfectIntegratorNeuron");
    await get().selectModel("AdExNeuron");
    requests.length = 0;
    const release = holdAnswer("GET /api/models/PerfectIntegratorNeuron");
    get().loadSession(sessionId("integrator"));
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
    get().loadSession(sessionId("model"));
    await expect.poll(() => asked(`GET /api/models/${model}`).length, { timeout: 30_000, interval: 20 }).toBe(1);
    get().loadSession(sessionId("equations"));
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
    expect(get().projectRevision).toMatchObject({ name: "alpha", revision: 2 });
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

/** Models with settings of their own, none of them the model's default. */
const CHANGED = [
  { model: "AdExNeuron", param: "a", value: 3.5, dt: 0.05, seed: null, modelIntegrator: "rk4", modelQFormat: "Q16.16" },
  { model: "Izhikevich2007Neuron", param: "k", value: 0.9, dt: 0.2, seed: null, modelIntegrator: "euler", modelQFormat: "Q16.16" },
  { model: "PoissonNeuron", param: "rate_hz", value: 40, dt: 0.5, seed: 77, modelIntegrator: "euler", modelQFormat: "Q16.16" },
] as const;

/**
 * Change a model's settings and turn to equations, as a person does before they save.
 *
 * @param changed - The model and its settings.
 * @returns What the page holds of the model then.
 */
async function modelBehindEquations(changed: (typeof CHANGED)[number]) {
  const { model, param, value, dt, seed, modelIntegrator, modelQFormat } = changed;
  await get().selectModel(model);
  expect(get().modelParams[param]).not.toBe(value);
  get().setModelParam(param, value);
  get().setModelIntegrator(modelIntegrator);
  get().setModelQFormat(modelQFormat);
  get().setDt(dt);
  get().setSeed(seed);
  get().setCurrent(9);
  const { modelParams } = get();
  expect(modelParams).toMatchObject({ [param]: value });
  get().setSourceMode("ode");
  // The service takes a seed only for equations that draw noise.
  get().setEquations(["dv/dt = -v + 0.1 * xi"]);
  await settled();
  return { selectedModelName: model, modelParams, dt, seed, current: 9, modelIntegrator, modelQFormat };
}

/** Leave the page with another model's defaults and no requests of its own. */
async function anotherModel(): Promise<void> {
  await get().selectModel("PerfectIntegratorNeuron");
  await settled();
  requests.length = 0;
}

describe("turning to the model of an experiment saved with its equations", () => {
  it.each(CHANGED)("shows and runs $model of a project as it was saved, and saves it so again", async (changed) => {
    const project = `behind ${changed.model}`;
    const stored = await modelBehindEquations(changed);
    await get().saveProjectToServer(project);
    await anotherModel();
    await get().loadProjectFromServer(project);
    await settled();
    expect(get()).toMatchObject({ ...stored, sourceMode: "ode", modelDetail: null, error: null });
    expect(asked("GET /api/models")).toEqual([]);

    get().setSourceMode("model");
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe(changed.model);
    await settled();
    expect(get()).toMatchObject({ ...stored, sourceMode: "model", modelCompilerNotice: null, error: null });
    expect(get().modelParams).toEqual(stored.modelParams);
    const runs = asked("POST /api/models/simulate");
    expect(runs).toHaveLength(1);
    expect(parseStudioJson(runs[0]?.body ?? "null")).toMatchObject({
      model_name: changed.model, params: { [changed.param]: changed.value }, dt: changed.dt, current: 9,
    });

    get().setSourceMode("ode");
    get().setSourceMode("model");
    await get().saveProjectToServer(project);
    const saves = asked("POST /api/project/save");
    expect(parseStudioJson(saves[0]?.body ?? "null")).toMatchObject({ state: { ...stored, sourceMode: "model" } });
  }, 120_000);

  it("shows the model of a saved session as it was saved", async () => {
    const stored = await modelBehindEquations(CHANGED[0]);
    expect(get().saveSession("behind").status).toBe("ok");
    await anotherModel();
    get().loadSession(sessionId("behind"));
    get().setSourceMode("model");
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe(stored.selectedModelName);
    await settled();
    expect(get()).toMatchObject({ ...stored, sourceMode: "model", error: null });
  }, 120_000);

  it("fills only the compiler settings that were not stored, and says which", async () => {
    const stored = await modelBehindEquations(CHANGED[0]);
    useStudioStore.setState({ modelIntegrator: "" });
    expect(get().saveSession("older").status).toBe("ok");
    await anotherModel();
    get().loadSession(sessionId("older"));
    get().setSourceMode("model");
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe(stored.selectedModelName);
    await settled();
    expect(get()).toMatchObject({
      ...stored, modelIntegrator: "euler",
      modelCompilerNotice: "This saved workspace used the current catalogue defaults for integrator euler.",
    });
  }, 120_000);

  it.each(["ode", "model"] as const)("keeps the settings saved in the source %s when the page turns away and back before the details are here", async (source) => {
    const stored = await modelBehindEquations(CHANGED[0]);
    if (source === "model") get().setSourceMode("model");
    expect(get().saveSession("turned").status).toBe("ok");
    await anotherModel();
    const release = holdAnswer("GET /api/models/AdExNeuron");
    get().loadSession(sessionId("turned"));
    get().setSourceMode("model");
    await expect.poll(() => asked("GET /api/models/AdExNeuron").length, { timeout: 30_000, interval: 20 }).toBeGreaterThan(0);
    get().setSourceMode("ode");
    release();
    await dom.happyDOM.waitUntilComplete();
    expect(get()).toMatchObject({ ...stored, sourceMode: "ode", modelDetail: null });
    get().setSourceMode("model");
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe("AdExNeuron");
    await settled();
    expect(get()).toMatchObject({ ...stored, sourceMode: "model", error: null });
  }, 120_000);

  it("takes the details once and runs once when the models are chosen again before the details are here", async () => {
    const stored = await modelBehindEquations(CHANGED[0]);
    expect(get().saveSession("pressed twice").status).toBe("ok");
    await anotherModel();
    get().loadSession(sessionId("pressed twice"));
    await settled();
    requests.length = 0;
    const release = holdAnswer("GET /api/models/AdExNeuron");
    get().setSourceMode("model");
    get().setSourceMode("model");
    await expect.poll(() => asked("GET /api/models/AdExNeuron").length, { timeout: 30_000, interval: 20 }).toBe(2);
    // A second arrival would put the stored settings over what the reader has changed since the first.
    const taken = new Set<unknown>();
    const stop = useStudioStore.subscribe(({ modelDetail }) => { if (modelDetail !== null) taken.add(modelDetail); });
    release();
    await dom.happyDOM.waitUntilComplete();
    await settled();
    stop();
    expect(taken.size).toBe(1);
    expect(asked("POST /api/models/simulate")).toHaveLength(1);
    expect(get()).toMatchObject({ ...stored, sourceMode: "model", error: null });
  }, 120_000);

  it("keeps the settings of a model the service does not know, says so, and asks again", async () => {
    useStudioStore.setState({
      sourceMode: "ode", equations: ["dv/dt = -v"], selectedModelName: "NoSuchNeuron", modelParams: { gain: 2 }, dt: 0.03,
    });
    expect(get().saveSession("unknown").status).toBe("ok");
    await anotherModel();
    get().loadSession(sessionId("unknown"));
    await settled();
    for (const count of [1, 2]) {
      get().setSourceMode("model");
      await expect.poll(() => get().error, { timeout: 30_000, interval: 20 }).toBe("Model 'NoSuchNeuron' not found");
      expect(get()).toMatchObject({ selectedModelName: "NoSuchNeuron", modelParams: { gain: 2 }, dt: 0.03, modelDetail: null });
      expect(asked("GET /api/models/NoSuchNeuron")).toHaveLength(count);
      get().setSourceMode("ode");
      await settled();
      expect(get().error).toBeNull();
    }
    expect(asked("POST /api/models/simulate")).toEqual([]);
  }, 120_000);

  it.each([
    ["details", "AdExNeuron"],
    ["refusal", "NoSuchNeuron"],
  ])("drops the stored model's %s once another model was chosen, which brings its own defaults", async (_, model) => {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], selectedModelName: model, modelParams: { a: 3.5 }, dt: 0.03 });
    expect(get().saveSession("left").status).toBe("ok");
    await get().selectModel("PerfectIntegratorNeuron");
    const { modelParams, dt } = get();
    await settled();
    requests.length = 0;
    const release = holdAnswer(`GET /api/models/${model}`);
    get().loadSession(sessionId("left"));
    get().setSourceMode("model");
    await expect.poll(() => asked(`GET /api/models/${model}`).length, { timeout: 30_000, interval: 20 }).toBe(1);
    await get().selectModel("PerfectIntegratorNeuron");
    release();
    await dom.happyDOM.waitUntilComplete();
    await settled();
    expect(get()).toMatchObject({ selectedModelName: "PerfectIntegratorNeuron", modelParams, dt, error: null });
    expect(get().modelDetail?.name).toBe("PerfectIntegratorNeuron");
  }, 120_000);

  it("opens a model chosen here with its defaults when the page turned to equations before its details came", async () => {
    await modelBehindEquations(CHANGED[0]);
    expect(get().saveSession("former").status).toBe("ok");
    get().loadSession(sessionId("former"));
    await settled();
    requests.length = 0;
    const release = holdAnswer("GET /api/models/AdExNeuron");
    const chosen = get().selectModel("AdExNeuron");
    await expect.poll(() => asked("GET /api/models/AdExNeuron").length, { timeout: 30_000, interval: 20 }).toBe(1);
    get().setSourceMode("ode");
    release();
    await chosen;
    held.clear();
    get().setSourceMode("model");
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe("AdExNeuron");
    await settled();
    expect(get().modelParams.a).not.toBe(3.5);
    expect(get().modelParams.a).toBe(get().modelDetail?.params.find((field) => field.name === "a")?.default);
  }, 120_000);
});
