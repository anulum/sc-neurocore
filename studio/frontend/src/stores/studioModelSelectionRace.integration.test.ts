// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio model selection against the live service: restored experiments and replies that arrive late
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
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

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
/** Replies the test holds back by path until it releases them; a held reply is never changed. */
const holds = new Map<string, {
  arrived: () => void; reached: Promise<void>; gate: Promise<void>; release: () => void;
  passed: () => void; delivered: Promise<void>;
}>();

/**
 * Hold the next reply to a path until the test releases it.
 *
 * @param path - The request path.
 * @returns How to wait for the reply to arrive and how to let it through.
 */
function hold(path: string) {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  let passed!: () => void;
  const delivered = new Promise<void>((resolve) => { passed = resolve; });
  const held = { arrived, reached, gate, release, passed, delivered };
  holds.set(path, held);
  return held;
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const line = `${request.method} ${new URL(request.url).pathname}`;
      requests.push({ line, body: request.method === "POST" ? await request.clone().text() : null });
    },
    afterAsyncResponse: async ({ request }) => {
      const held = holds.get(new URL(request.url).pathname);
      if (held !== undefined) { held.arrived(); await held.gate; held.passed(); }
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; localStorage.clear(); });
afterEach(async () => {
  for (const held of holds.values()) held.release();
  holds.clear();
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

/** The model runs the page has started so far. */
const modelRuns = () => requests.filter((request) => request.line === "POST /api/models/simulate");
/**
 * The model a run request names.
 *
 * @param body - The request's JSON text.
 * @returns Its model name, if it names one.
 */
function modelOf(body: string | null): string | null {
  const request = parseStudioJson(body ?? "null");
  return typeof request === "object" && request !== null && "model_name" in request && typeof request.model_name === "string"
    ? request.model_name : null;
}

/** The equation runs the page has started so far. */
const equationRuns = () => requests.filter((request) => request.line === "POST /api/simulate");

/**
 * Choose a catalogue model and wait for its details and the run they start.
 *
 * @param name - The model.
 */
async function chooseModel(name: string): Promise<void> {
  await get().selectModel(name);
  await expect.poll(() => get().result?.model_name ?? null, { timeout: 30_000, interval: 50 }).toBe(name);
  await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
}

/**
 * Compose a seeded stochastic experiment as a reader does, and wait for the run its last edit starts.
 *
 * @param seed - The trial's seed.
 */
async function composeStochasticExperiment(seed: bigint): Promise<void> {
  await get().selectModel("SCStochasticRateAdaptationNeuron");
  await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
  get().setModelParam("tau_a", 37);
  get().setDt(0.5);
  get().setDuration(20);
  get().setSeed(seed);
  await expect.poll(() => {
    const run = get().result;
    return run?.model_name === "SCStochasticRateAdaptationNeuron" && run.experiment?.steps.duration_requested_ms === 20
      && String(run.experiment.randomness.seed) === String(seed);
  }, { timeout: 30_000, interval: 50 }).toBe(true);
  await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
}

/**
 * Save a session of a model the service cannot describe, as a reader can after choosing it.
 *
 * @param name - The session's name.
 */
async function saveSessionOfMissingModel(name: string): Promise<void> {
  await composeStochasticExperiment(42n);
  await get().selectModel("NoSuchNeuron");
  expect(get().selectedModelName).toBe("NoSuchNeuron");
  expect(get().saveSession(name).status).toBe("ok");
}

describe("a restored experiment", () => {
  it.each(["session", "project"] as const)("from a %s brings back its model, constructor, clock and exact seed, then runs it once", async (source) => {
    await composeStochasticExperiment(9223372036854775807n);
    if (source === "session") expect(get().saveSession("saved").status).toBe("ok");
    else {
      await get().saveProjectToServer("restored-experiment");
      expect(get().projectSaveResult?.name).toBe("restored-experiment");
    }
    await chooseModel("AdExNeuron");
    requests.length = 0;
    if (source === "session") get().loadSession(sessionId("saved"));
    else await get().loadProjectFromServer("restored-experiment");
    await expect.poll(() => modelRuns().length, { timeout: 30_000, interval: 50 }).toBe(1);
    await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get().modelDetail?.name).toBe("SCStochasticRateAdaptationNeuron");
    expect(get().modelParams).toMatchObject({ tau_a: 37 });
    expect(get().dt).toBe(0.5);
    expect(get().seed).toBe(9223372036854775807n);
    expect(parseStudioJson(modelRuns()[0]?.body ?? "")).toMatchObject({
      model_name: "SCStochasticRateAdaptationNeuron", dt: 0.5, duration: 20, seed: 9223372036854775807n,
    });
  }, 180_000);

  it.each([
    ["arrives", "SCStochasticRateAdaptationNeuron"],
    ["fails", "NoSuchNeuron"],
  ] as const)("is set aside when its model's details %s after another model was chosen", async (_, restored) => {
    if (restored === "NoSuchNeuron") await saveSessionOfMissingModel("saved");
    else {
      await composeStochasticExperiment(9223372036854775807n);
      expect(get().saveSession("saved").status).toBe("ok");
    }
    await chooseModel("AdExNeuron");
    requests.length = 0;
    const late = hold(`/api/models/${restored}`);
    get().loadSession(sessionId("saved"));
    await late.reached;
    await chooseModel("HodgkinHuxleyNeuron");
    late.release();
    // Let the late reply reach the page and whatever it would do there happen before the checks.
    await late.delivered;
    await dom.happyDOM.waitUntilComplete();
    await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get().modelDetail?.name).toBe("HodgkinHuxleyNeuron");
    expect(Object.keys(get().modelParams)).toContain("g_na");
    expect(get().seed).toBeNull();
    expect(get().error).toBeNull();
    expect(modelRuns().map((run) => modelOf(run.body))).toStrictEqual(["HodgkinHuxleyNeuron"]);
  }, 180_000);

  it("reports a model whose details cannot be read, keeps its seed, and runs nothing", async () => {
    await saveSessionOfMissingModel("saved");
    await chooseModel("AdExNeuron");
    requests.length = 0;
    get().loadSession(sessionId("saved"));
    await expect.poll(() => get().error, { timeout: 30_000, interval: 50 }).toContain("NoSuchNeuron");
    expect(get().modelDetail).toBeNull();
    expect(String(get().seed)).toBe("42");
    expect(modelRuns()).toStrictEqual([]);
  }, 60_000);
});

describe("a model reply that arrives late", () => {
  it("keeps the model chosen last, and nothing is exported while the first is still loading", async () => {
    const first = hold("/api/models/ATypeKNeuron");
    const choosingFirst = get().selectModel("ATypeKNeuron");
    await first.reached;
    await get().exportReplayPack();
    expect(get().error).toBe("Selected model is still loading");
    expect(requests.filter((request) => request.line === "POST /api/export/replay-pack")).toStrictEqual([]);
    await chooseModel("HodgkinHuxleyNeuron");
    first.release();
    await choosingFirst;
    expect(get().selectedModelName).toBe("HodgkinHuxleyNeuron");
    expect(get().modelDetail?.name).toBe("HodgkinHuxleyNeuron");
    expect(Object.keys(get().modelParams)).toContain("g_na");
    expect(Object.keys(get().modelParams)).not.toContain("g_a");
    expect(modelRuns().map((run) => modelOf(run.body))).toStrictEqual(["HodgkinHuxleyNeuron"]);
  }, 120_000);

  it("does not replace an equation experiment the reader switched to meanwhile", async () => {
    const pending = hold("/api/models/ATypeKNeuron");
    const choosing = get().selectModel("ATypeKNeuron");
    await pending.reached;
    get().setSourceMode("ode");
    pending.release();
    await choosing;
    // Switching to the equations runs them, once the edit delay has passed.
    await expect.poll(() => equationRuns().length, { timeout: 30_000, interval: 50 }).toBe(1);
    await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get().sourceMode).toBe("ode");
    expect(get().modelDetail).toBeNull();
    expect(get().modelParams).toStrictEqual({});
    expect(modelRuns()).toStrictEqual([]);
  }, 120_000);

  it("keeps an equation template the reader chose meanwhile", async () => {
    await get().loadTemplates();
    const template = get().templates.find((item) => item.name === "lif");
    if (template === undefined) throw new Error("The service offers no lif template.");
    const pending = hold("/api/models/ATypeKNeuron");
    const choosing = get().selectModel("ATypeKNeuron");
    await pending.reached;
    get().selectTemplate("lif");
    pending.release();
    await choosing;
    await expect.poll(() => equationRuns().length, { timeout: 30_000, interval: 50 }).toBe(1);
    await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get().sourceMode).toBe("ode");
    expect(get().equations).toStrictEqual(template.equations);
    expect(get().odeParams).toStrictEqual(template.params);
    expect(get().modelDetail).toBeNull();
    expect(modelRuns()).toStrictEqual([]);
  }, 120_000);
});

describe("choosing the source", () => {
  it("that is already chosen does not give up a project that is still loading", async () => {
    get().setSourceMode("ode");
    get().setEquations(["dv/dt = -v / 7"]);
    await get().saveProjectToServer("still-loading");
    get().setEquations(["dv/dt = -v"]);
    const reply = hold("/api/project/load/still-loading");
    const opening = get().loadProjectFromServer("still-loading");
    await reply.reached;
    get().setSourceMode("ode");
    reply.release();
    await opening;
    expect(get().projectRevision?.name).toBe("still-loading");
    expect(get().equations).toEqual(["dv/dt = -v / 7"]);
  }, 90_000);

  it("of the catalogue opens its first model with that model's own settings when none is chosen", async () => {
    await get().loadTemplates();
    await get().loadModels();
    const { selectedModelName, dt, modelParams } = get();
    expect(selectedModelName).toBe(get().models[0]?.name);
    get().selectTemplate("lif");
    await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get()).toMatchObject({ sourceMode: "ode", selectedModelName: "", modelDetail: null, modelParams: {} });
    requests.length = 0;
    get().setSourceMode("model");
    await expect.poll(() => modelRuns().length, { timeout: 30_000, interval: 50 }).toBe(1);
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get()).toMatchObject({ sourceMode: "model", selectedModelName, dt, modelParams, error: null });
    expect(equationRuns()).toStrictEqual([]);
  }, 90_000);

  it("of the catalogue asks for no model, and runs nothing, while none is chosen and the list is not here", async () => {
    useStudioStore.setState({ sourceMode: "ode", selectedModelName: "", modelDetail: null });
    get().setSourceMode("model");
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 50 }).toBe(false);
    expect(get()).toMatchObject({ sourceMode: "model", modelDetail: null });
    expect(requests.filter((request) => request.line.startsWith("GET /api/models/"))).toEqual([]);
    expect([...equationRuns(), ...modelRuns()]).toEqual([]);
    // The list opens its first model once it is here.
    await get().loadModels();
    expect(get().modelDetail?.name).toBe(get().models[0]?.name);
  }, 60_000);
});
