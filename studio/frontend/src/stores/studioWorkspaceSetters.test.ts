// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What each Studio workspace setter writes, which built results it voids, and whether it re-simulates
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";
import type { StudioState } from "./studioTypes";

// Which fields each change voids is the pure patches' contract (compilerStoreState.test.ts: the configuration and the
// co-simulation patches; studioInputState.test.ts: the seed binding, whose restore route also runs here). Here the
// real setters run against the live service, with results it really built, and every run they start is a request it
// really receives.

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** A catalogue model the live service both simulates and compiles to RTL. */
const MODEL = "SCLapicqueLIFNeuron";
const SIMULATIONS = new Set(["/api/simulate", "/api/models/simulate"]);
let server: CandidateTestServer | undefined;

/** Each simulation and model detail request the page sends, as "METHOD /path", recorded as it leaves. */
const sent: string[] = [];
/** The seed and parameters each catalogue model run asks for, read from its body as it leaves. */
const modelRuns: { seed: unknown; params: unknown }[] = [];
/** Holds the live answer to one model's details until the test lets it through; the answer is never changed. */
let detailGate: { path: string; arrived: () => void; gate: Promise<void> } | null = null;
/** Lets every held answer through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const path = new URL(request.url).pathname;
      const detail = request.method === "GET" && /^\/api\/models\/[^/]+$/.test(path);
      if ((request.method === "POST" && SIMULATIONS.has(path)) || detail) sent.push(`${request.method} ${path}`);
      if (request.method === "POST" && path === "/api/models/simulate") {
        const body = parseStudioJson(await request.clone().text());
        if (typeof body !== "object" || body === null) throw new Error("Unexpected model run body.");
        modelRuns.push({ seed: "seed" in body ? body.seed : undefined, params: "params" in body ? body.params : undefined });
      }
    },
    afterAsyncResponse: async ({ request }) => {
      const held = detailGate;
      if (held?.path !== new URL(request.url).pathname) return;
      detailGate = null;
      held.arrived();
      await held.gate;
    },
  };
}, 120_000);

beforeEach(() => {
  sent.length = 0;
});

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  detailGate = null;
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** Let a run that a change scheduled start, then wait until the Studio is idle again. */
async function settle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
}

/**
 * Hold the live answer to one model's details.
 *
 * @param name - The catalogue model.
 * @returns When the answer has arrived, and its release.
 */
function holdDetail(name: string) {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  detailGate = { path: `/api/models/${name}`, arrived, gate };
  return { reached, release };
}

/**
 * Open the ODE editor and have the live compiler build its IR and emit its SystemVerilog.
 *
 * @returns The IR and SV the service built.
 */
async function builtOde(): Promise<{ irText: string; svSource: string }> {
  get().setSourceMode("ode");
  await settle();
  await get().runEmitSV();
  const { irText, svSource, error } = get();
  expect({ ir: irText.length > 0, sv: svSource.length > 0, error }).toStrictEqual({ ir: true, sv: true, error: null });
  sent.length = 0;
  return { irText, svSource };
}

/**
 * Open the catalogue model, as it was loaded, and have the live service compile it to RTL.
 *
 * @returns The run inputs the model's details set when it was opened.
 */
async function builtModel(): Promise<Pick<StudioState, "current" | "dt" | "duration" | "seed" | "modelParams">> {
  await get().selectModel(MODEL);
  await settle();
  const { current, dt, duration, seed, modelParams } = get();
  await get().runCompile();
  expect({ rtl: get().verilogSrc.length > 0, error: get().error }).toStrictEqual({ rtl: true, error: null });
  sent.length = 0;
  return { current, dt, duration, seed, modelParams };
}

type Setter = (state: StudioState) => void;

/** Every field a setter should write holds exactly that value, nested records included. */
function expectWritten(state: StudioState, written: Partial<StudioState>): void {
  for (const [key, value] of Object.entries(written)) {
    expect(state[key as keyof StudioState], key).toEqual(value);
  }
}

describe("a change to the model's definition voids what was built from it and re-simulates", () => {
  it.each<[string, Setter, Partial<StudioState>]>([
    ["the equations", (s) => { s.setEquations(["dv/dt = -(v - E_L) / tau_m"]); }, { equations: ["dv/dt = -(v - E_L) / tau_m"] }],
    ["the threshold", (s) => { s.setThreshold("v > -40"); }, { threshold: "v > -40" }],
    ["the reset", (s) => { s.setReset("v = -70"); }, { reset: "v = -70" }],
    ["an ODE parameter", (s) => { s.setOdeParam("tau_m", 12); }, { odeParams: { ...initial.odeParams, tau_m: 12 } }],
    ["an initial value", (s) => { s.setOdeInit("v", -60); }, { odeInit: { ...initial.odeInit, v: -60 } }],
    ["the time step", (s) => { s.setDt(0.05); }, { dt: 0.05 }],
  ])("%s", async (_, change, written) => {
    await builtOde();
    change(get());
    expectWritten(get(), written);
    expect(get()).toMatchObject({ irText: "", svSource: "", irResult: null });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);

  it("a catalogue model's parameter", async () => {
    const opened = await builtModel();
    get().setModelParam("tau", 12);
    expectWritten(get(), { modelParams: { ...opened.modelParams, tau: 12 } });
    expect(get()).toMatchObject({ verilogSrc: "", compileTraceability: null });
    await settle();
    expect(sent).toStrictEqual(["POST /api/models/simulate"]);
  }, 120_000);
});

describe("switching the source", () => {
  it("opens the remembered catalogue model when its details are not loaded, instead of re-simulating", async () => {
    const held = holdDetail(MODEL);
    const choosing = get().selectModel(MODEL);
    await held.reached;
    // Leaving for the ODE editor supersedes the selection, so its details are never taken in.
    get().setSourceMode("ode");
    held.release();
    await choosing;
    expect(get()).toMatchObject({ sourceMode: "ode", modelDetail: null, selectedModelName: MODEL });
    await settle();
    await get().runEmitSV();
    expect(get().irText).not.toBe("");
    sent.length = 0;
    get().setSourceMode("model");
    expect(get()).toMatchObject({ sourceMode: "model", irText: "", svSource: "" });
    await expect.poll(() => get().modelDetail?.name, { timeout: 60_000, interval: 50 }).toBe(MODEL);
    await settle();
    // One run, the one the opened model starts once its details are in; the switch itself starts none.
    expect(sent).toStrictEqual([`GET /api/models/${MODEL}`, "POST /api/models/simulate"]);
  }, 120_000);

  it("re-simulates when the source changes and the model is at hand, and not when it stays", async () => {
    await builtModel();
    get().setSourceMode("ode");
    expect(get()).toMatchObject({ sourceMode: "ode", verilogSrc: "" });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
    get().setSourceMode("ode");
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);
});

describe("resetting to the defaults", () => {
  it("restores a catalogue model's defaults, voids what was built and simulates", async () => {
    await get().selectModel(MODEL);
    await settle();
    const { current, dt, duration, seed, modelParams } = get();
    get().setCurrent(3); get().setDuration(900); get().setSeed(7); get().setDt(0.5); get().setModelParam("tau", 9);
    await settle();
    await get().runCompile();
    expect(get().verilogSrc).not.toBe("");
    sent.length = 0;
    get().resetDefaults();
    expectWritten(get(), { current, dt, duration, seed, modelParams });
    expect(get()).toMatchObject({ verilogSrc: "", compileTraceability: null });
    await settle();
    expect(sent).toStrictEqual(["POST /api/models/simulate"]);
  }, 120_000);

  it("only simulates again for an ODE, keeping its inputs and what was built", async () => {
    const built = await builtOde();
    get().setCurrent(3); get().setDuration(900);
    await settle();
    sent.length = 0;
    get().resetDefaults();
    expectWritten(get(), { current: 3, duration: 900, ...built });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);

  it("only simulates again for the catalogue source before any model's details have arrived, keeping its inputs", async () => {
    expect(get()).toMatchObject({ sourceMode: "model", modelDetail: null });
    get().setCurrent(3); get().setDuration(900);
    await settle();
    sent.length = 0;
    get().resetDefaults();
    expectWritten(get(), { current: 3, duration: 900 });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);
});

describe("choosing an equation template", () => {
  it("loads the template's model into the ODE editor, voids what was built and simulates it", async () => {
    await builtModel();
    await get().loadTemplates();
    const template = get().templates[0];
    if (template === undefined) throw new Error("The live service lists no equation templates.");
    get().selectTemplate(template.name);
    expectWritten(get(), {
      sourceMode: "ode", equations: template.equations, threshold: template.threshold, reset: template.reset,
      odeParams: template.params, odeInit: template.init, dt: template.dt, current: template.current,
      duration: template.duration,
    });
    expect(get()).toMatchObject({ verilogSrc: "", compileTraceability: null });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);

  it("changes nothing and simulates nothing for a name the library does not hold", async () => {
    await get().loadTemplates();
    expect(get().templates).not.toHaveLength(0);
    // The selection returns before any write, so the whole state is still the same object.
    const before = get();
    get().selectTemplate("Missing");
    expect(get()).toBe(before);
    await settle();
    expect(sent).toStrictEqual([]);
  }, 120_000);
});

describe("a change to how the model is compiled voids what was built, without re-simulating", () => {
  it.each<[string, Setter, Partial<StudioState>]>([
    ["the integrator", (s) => { s.setModelIntegrator("rk4"); }, { modelIntegrator: "rk4" }],
    ["the fixed-point format", (s) => { s.setModelQFormat("Q8.8"); }, { modelQFormat: "Q8.8" }],
  ])("%s", async (_, change, written) => {
    await builtModel();
    change(get());
    expectWritten(get(), written);
    expect(get()).toMatchObject({ verilogSrc: "", compileTraceability: null });
    await settle();
    expect(sent).toStrictEqual([]);
  }, 120_000);
});

describe("a change to the run's stimulus re-simulates and keeps what was built", () => {
  it.each<[string, Setter, Partial<StudioState>]>([
    ["the duration", (s) => { s.setDuration(400); }, { duration: 400 }],
    ["the protocol", (s) => { s.setProtocol("pulse"); }, { protocol: "pulse" }],
    ["the frequency", (s) => { s.setFrequencyHz(20); }, { frequencyHz: 20 }],
    ["the trial", (s) => { s.setTrial("fresh"); }, { trial: "fresh" }],
    ["the current", (s) => { s.setCurrent(4); }, { current: 4 }],
    ["the seed", (s) => { s.setSeed(42); }, { seed: 42 }],
  ])("%s", async (_, change, written) => {
    const built = await builtOde();
    change(get());
    expectWritten(get(), { ...written, ...built });
    await settle();
    expect(sent).toStrictEqual(["POST /api/simulate"]);
  }, 120_000);

  it.each<[string, Setter, Partial<StudioState>]>([
    ["the current", (s) => { s.setCurrent(4); }, { current: 4 }],
    ["the seed", (s) => { s.setSeed(42); }, { seed: 42 }],
  ])("%s of a catalogue model, keeping its compiled RTL and its parameters", async (_, change, written) => {
    const opened = await builtModel();
    const rtl = get().verilogSrc;
    change(get());
    expectWritten(get(), { ...written, verilogSrc: rtl, modelParams: opened.modelParams });
    await settle();
    expect(sent).toStrictEqual(["POST /api/models/simulate"]);
  }, 120_000);
});

describe("a seed restored among a model's parameters", () => {
  it("moves into the run seed when the seed is set, and the model runs again", async () => {
    // A project saved while the seed was still one of a model's parameters, as an older Studio wrote it; the
    // project reader keeps such a seed (readModelParameters), and only setting the seed moves it out.
    const state = { sourceMode: "model", selectedModelName: "PoissonNeuron", modelParams: { rate_hz: 100, seed: 3 },
      dt: 0.1, duration: 100, current: 10, protocol: "constant" };
    const saved = await fetch(`${server?.origin ?? ""}/api/project/save`, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: "legacy-seed-parameter", state, expected_revision: null }),
    });
    expect(saved.status).toBe(200);
    await get().loadProjectFromServer("legacy-seed-parameter");
    expect(get().modelParams).toStrictEqual({ rate_hz: 100, seed: 3 });
    // Opening a project schedules its own run once the model's details arrive, which may leave before or after the
    // seed is set; every run reads the store as it stands, so each one after the edit must carry the moved seed.
    modelRuns.length = 0;
    get().setSeed(42);
    expect(get().seed).toBe(42);
    expect(get().modelParams).toStrictEqual({ rate_hz: 100 });
    await settle();
    await settle();
    expect(modelRuns.length).toBeGreaterThanOrEqual(1);
    expect(modelRuns).toStrictEqual(modelRuns.map(() => ({ seed: 42, params: { rate_hz: 100 } })));
  }, 120_000);
});

describe("a change to what is on screen neither voids nor re-simulates", () => {
  it.each<[string, Setter, Partial<StudioState>]>([
    ["the tab", (s) => { s.setActiveTab("train"); }, { activeTab: "train" }],
    ["the model filter", (s) => { s.setModelFilter("izh"); }, { modelFilter: "izh" }],
    ["the second model of a comparison", (s) => { s.setCompareModel("AdExNeuron"); }, { compareModel: "AdExNeuron" }],
    ["the swept parameter", (s) => { s.setSweepParam("tau_m"); }, { sweepParam: "tau_m" }],
    ["the second swept parameter", (s) => { s.setSweepParamY("E_L"); }, { sweepParamY: "E_L" }],
    ["a candidate draft", (s) => { s.setCandidateDraft("dv/dt = -v"); }, { candidates: [{ text: "dv/dt = -v" }] }],
    ["an emptied candidate draft", (s) => { s.setCandidateDraft(""); }, { candidates: [] }],
  ])("%s", async (_, change, written) => {
    const built = await builtOde();
    change(get());
    expectWritten(get(), { ...written, ...built });
    await settle();
    expect(sent).toStrictEqual([]);
  }, 120_000);
});
