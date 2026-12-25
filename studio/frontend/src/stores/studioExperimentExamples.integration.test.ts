// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Every example of the service, as the page opens and runs it
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { formerResultsClearedState, modelDefaultParameters } from "../modelSelectionStoreState";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { parseStudioJson } from "../studioJson";
import { studioProjectSaveState } from "../studioProjectState";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The body of each run the page asks for, with its path, as it leaves. */
const asked: { path: string; body: Record<string, unknown> }[] = [];
/** Holds the service's next answer from a path until it is let go; nothing in it is read or changed. */
let held: { path: string; until: Promise<void>; arrived: () => void } | null = null;

/** The runs of the experiment itself, as against analyses of it. */
const RUNS = ["/api/simulate", "/api/models/simulate"];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method !== "POST") return;
      asked.push({ path: new URL(request.url).pathname, body: record(parseStudioJson(await request.clone().text())) });
    },
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until, arrived } = held;
      held = null;
      arrived();
      await until;
    },
  };
}, 90_000);

beforeEach(async () => {
  await get().loadPresets();
  asked.length = 0;
});

/**
 * Wait until nothing runs any more, and nothing is about to: an edit starts its run after a short delay. A rate curve
 * is computed by a process of its own, which a busy machine takes its time to start.
 *
 * @param state - Reads the page's store.
 */
async function idle(state = get): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => state().isSimulating || state().simulationQueued, { timeout: 240_000, interval: 25 }).toBe(false);
}

afterEach(async () => {
  held = null;
  await idle();
  useStudioStore.setState(initial, true);
}, 300_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Read a JSON object.
 *
 * @param value - What was parsed.
 * @returns Its fields.
 */
function record(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error("This is no object.");
  return Object.fromEntries(Object.entries(value));
}

/**
 * Hold the service's next answer from a path.
 *
 * @param path - The path.
 * @returns The answer's arrival, and the means to let it go.
 */
function holdAnswer(path: string): { arrived: Promise<void>; letGo: () => void } {
  let letGo: () => void = () => undefined, arrive: () => void = () => undefined;
  const until = new Promise<void>((settle) => { letGo = settle; });
  const arrived = new Promise<void>((settle) => { arrive = settle; });
  held = { path, until, arrived: arrive };
  return { arrived, letGo };
}

/** The bodies of the runs that were asked for. */
const runs = () => asked.filter(({ path }) => RUNS.includes(path)).map(({ body }) => body);
/**
 * The bodies of the runs of the example that is open. An edit made while it was loading may, on a busy machine, still have
 * brought a run of what was on the page before.
 */
const ownRuns = () => runs().filter((run) => get().sourceMode === "model"
  ? run.model_name === get().selectedModelName : JSON.stringify(run.equations) === JSON.stringify(get().equations));
/** What the page would be running now. */
const settingsShown = () => { const { current, duration, protocol, seed } = get(); return { current, duration, protocol, seed }; };
/** What the run on the page says it was given; this is what an export of it carries. */
const settingsOfTheRun = () => {
  const { experiment } = get().result ?? {};
  return experiment && { current: experiment.protocol.current, duration: experiment.steps.duration_requested_ms, protocol: experiment.protocol.kind };
};

/**
 * Load the page as a reader does: a store of its own, with the libraries, and the catalogue's first model open.
 *
 * @returns Reads the page's store.
 */
async function loadedPage(): Promise<typeof get> {
  vi.resetModules();
  const { useStudioStore: page } = await import("./studio");
  await Promise.all([page.getState().loadPresets(), page.getState().loadTemplates(), page.getState().loadModels()]);
  await idle(page.getState);
  return page.getState;
}

/**
 * Give the experiment that a page would store.
 *
 * @param page - Reads the page's store.
 * @returns The whole stored state, but for the identity of the network's workspace, which every page has of its own.
 */
const storedBy = (page: typeof get) => ({ ...studioProjectSaveState(page()), graphWorkspaceId: null });

describe("the library", () => {
  it("gives the same stored experiment on a page just loaded and after any other work, for every entry", async () => {
    // Work that differs from a fresh page in every setting of both sources, stored once for equations and once for a model.
    const author = await loadedPage();
    await author().selectModel("AdExNeuron");
    const offered = author().modelDetail?.compile_configuration;
    author().setModelIntegrator(offered?.integrators.find((one) => one !== offered.default_integrator) ?? "");
    author().setModelQFormat(offered?.q_formats.find((one) => one !== "Q8.8") ?? "");
    author().setModelParam("tau_w", 77);
    author().setCurrent(3);
    author().setDuration(17);
    author().setProtocol("sine");
    author().setFrequencyHz(37);
    author().setTrial("fresh");
    expect(await author().saveProjectToServer("a model")).toBeNull();
    author().setSourceMode("ode");
    author().setEquations(["dv/dt = -v / k + I + xi"]);
    author().setThreshold("v > 3");
    author().setReset("v = 1");
    author().setOdeParam("k", 7);
    author().setOdeInit("v", 0.5);
    author().setDt(0.02);
    author().setSeed(4711);
    const { equationIrConfig } = author();
    author().setEquationIrConfig({ ...equationIrConfig, model: { ...equationIrConfig.model, method: "rk4", constant_names: "k" } });
    expect(await author().saveProjectToServer("equations")).toBeNull();
    await idle(author);

    const { presets, templates } = author();
    expect(presets).toHaveLength(10);
    expect(templates.length).toBeGreaterThan(1);
    const used = await loadedPage();
    const entries = [
      ...presets.map(({ id }) => ({ id, open: (page: typeof get) => page().loadPreset(id) })),
      ...templates.map(({ name: id }) => ({ id, open: async (page: typeof get) => { page().selectTemplate(id); } })),
    ];
    for (const { id, open } of entries) {
      const fresh = await loadedPage();
      await open(fresh);
      await idle(fresh);
      const stored = storedBy(fresh);
      for (const before of ["equations", "a model"]) {
        await used().loadProjectFromServer(before);
        await idle(used);
        expect({ before, protocol: used().protocol }).toEqual({ before, protocol: "sine" });
        await open(used);
        await idle(used);
        expect({ id, before, stored: storedBy(used) }).toEqual({ id, before, stored });
      }
    }
  }, 1_800_000);
});

describe("the examples", () => {
  it("each run once with their own settings, whatever was on the page before, and show only what is theirs", async () => {
    const examples = get().presets.map(({ id }) => id);
    expect(examples).toHaveLength(10);
    let ran = 0;
    // One after the other on one page, there and back, so that each follows two different ones.
    for (const id of [...examples, ...[...examples].reverse()]) {
      const example = record(parseStudioJson(await (await fetch(`/api/presets/${id}`)).text()));
      get().setSeed(4711);
      await idle();
      asked.length = 0;
      await get().loadPreset(id);
      await idle();

      const wanted = { current: example.current, duration: example.duration, protocol: example.protocol };
      const { error, result, fiResult, precResult, modelDetail, activeTab } = get();
      if (result === null) {
        // The service refuses this one, its model or its run. The page says why, and shows nothing of the example before it.
        const again = await (runs()[0] === undefined ? fetch(`/api/models/${String(example.model_name)}`)
          : fetch("/api/models/simulate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(runs()[0]) }));
        expect({ id, ok: again.ok }).toEqual({ id, ok: false });
        expect(error).toBeTruthy();
        expect([fiResult, precResult]).toEqual([null, null]);
        continue;
      }
      ran += 1;
      expect({ id, ...settingsShown() }).toEqual({ id, ...wanted, seed: null });
      expect({ id, runs: runs() }).toMatchObject({ id, runs: [wanted] });
      expect(runs()[0]).not.toHaveProperty("seed");
      expect({ id, error, ...settingsOfTheRun() }).toEqual({ id, error: null, ...wanted });
      // An example may set parameters of its model; every other one keeps the model's own value.
      const own = example.mode === "model" && modelDetail ? modelDefaultParameters(modelDetail) : {};
      expect({ id, params: runs()[0]?.params }).toEqual({ id, params: { ...own, ...record(example.params ?? {}) } });
      expect({ id, fi: fiResult !== null, precision: precResult !== null })
        .toEqual({ id, fi: example.suggested_view === "fi-curve", precision: example.suggested_view === "precision" });
      expect(activeTab).toBe(example.suggested_view);
      const compared = asked.filter(({ path }) => path === "/api/precision").map(({ body }) => body);
      expect(compared).toMatchObject(example.suggested_view === "precision" ? [{ ...wanted, q_format: "Q8.8" }] : []);
    }
    expect(ran).toBeGreaterThanOrEqual(16);
  }, 900_000);

  it("keep the run settings that the reader edits while their model is loading, in their first run too", async () => {
    const { arrived, letGo } = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const opening = get().loadPreset("refractory");
    await arrived;
    get().setCurrent(9);
    get().setDuration(150);
    letGo();
    await opening;
    const wanted = { current: 9, duration: 150, protocol: "pulse" };
    expect(settingsShown()).toEqual({ ...wanted, seed: null });
    expect(ownRuns()[0]).toMatchObject({ ...wanted, model_name: "HodgkinHuxleyNeuron" });
    expect(settingsOfTheRun()).toEqual(wanted);

    const second = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const again = get().loadPreset("refractory");
    await second.arrived;
    get().setProtocol("ramp");
    second.letGo();
    await again;
    expect(settingsShown()).toEqual({ current: 20, duration: 100, protocol: "ramp", seed: null });

    const equations = holdAnswer("/api/presets/threshold");
    const third = get().loadPreset("threshold");
    await equations.arrived;
    asked.length = 0;
    get().setSeed(7);
    equations.letGo();
    await third;
    expect(settingsShown()).toEqual({ current: 15, duration: 200, protocol: "ramp", seed: 7 });
    expect(ownRuns()[0]).toMatchObject({ current: 15, duration: 200, protocol: "ramp", seed: 7 });
  }, 120_000);

  it("keep the frequency and the trial that the reader sets while they are loading, and else bring those of a fresh page", async () => {
    for (const id of ["threshold", "refractory"]) {
      const { arrived, letGo } = holdAnswer(`/api/presets/${id}`);
      const opening = get().loadPreset(id);
      await arrived;
      get().setFrequencyHz(33);
      get().setTrial("fresh");
      letGo();
      await opening;
      expect({ id, frequencyHz: get().frequencyHz, trial: get().trial }).toEqual({ id, frequencyHz: 33, trial: "fresh" });
      await get().loadPreset(id);
      expect({ id, frequencyHz: get().frequencyHz, trial: get().trial }).toEqual({ id, frequencyHz: 10, trial: "replay" });
    }
  }, 120_000);

  it("keep the run settings that the reader edits during their first run", async () => {
    const { arrived, letGo } = holdAnswer("/api/models/simulate");
    const opening = get().loadPreset("refractory");
    await arrived;
    get().setCurrent(9);
    get().setDuration(150);
    letGo();
    await opening;
    await idle();
    expect(settingsShown()).toEqual({ current: 9, duration: 150, protocol: "pulse", seed: null });
    expect(settingsOfTheRun()).toEqual({ current: 9, duration: 150, protocol: "pulse" });
    expect(runs().map(({ current, duration }) => [current, duration])).toEqual([[20, 100], [9, 150]]);
  }, 120_000);

  it("bring their own step, unless it is that of the equations that the reader has just set", async () => {
    await get().selectModel("AdExNeuron");
    const fromModel = holdAnswer("/api/presets/fitzhugh_oscillator");
    const first = get().loadPreset("fitzhugh_oscillator");
    await fromModel.arrived;
    get().setDt(0.02);
    fromModel.letGo();
    await first;
    expect(get()).toMatchObject({ sourceMode: "ode", dt: 0.1 });

    const fromEquations = holdAnswer("/api/presets/threshold");
    const second = get().loadPreset("threshold");
    await fromEquations.arrived;
    get().setDt(0.05);
    fromEquations.letGo();
    await second;
    expect(get()).toMatchObject({ sourceMode: "ode", dt: 0.05, duration: 200 });

    const toModel = holdAnswer("/api/presets/bursting");
    const third = get().loadPreset("bursting");
    await toModel.arrived;
    get().setDt(0.03);
    toModel.letGo();
    await third;
    expect(get().dt).toBe(get().modelDetail?.dt);
    expect(get().dt).not.toBe(0.03);
  }, 180_000);

  it.each<[string, () => void, () => unknown, unknown]>([
    ["the equations", () => { get().setEquations(["dv/dt = -v / 7 + I"]); }, () => get().equations, ["dv/dt = -v / 7 + I"]],
    ["the threshold", () => { get().setThreshold("v > 3"); }, () => get().threshold, "v > 3"],
    ["the reset", () => { get().setReset("v = 1"); }, () => get().reset, "v = 1"],
    ["a parameter of the equations", () => { get().setOdeParam("tau_m", 33); }, () => get().odeParams.tau_m, 33],
    ["an initial value", () => { get().setOdeInit("v", -61); }, () => get().odeInit.v, -61],
    ["a setting of the equation compiler", () => { const { equationIrConfig: { model, ...rest } } = get(); get().setEquationIrConfig({ ...rest, model: { ...model, method: "rk4" } }); },
      () => get().equationIrConfig.model.method, "rk4"],
  ])("do not replace %s if the reader has edited them meanwhile, and say so", async (_, edit, shown, expected) => {
    await get().loadPreset("threshold");
    const { arrived, letGo } = holdAnswer("/api/presets/chaos");
    const opening = get().loadPreset("chaos");
    await arrived;
    edit();
    letGo();
    await opening;
    expect(shown()).toEqual(expected);
    expect(get()).toMatchObject({ sourceMode: "ode", selectedModelName: "", current: 15 });
    expect(get().experimentOpenNotice).toBe('The experiment "Chaotic Spiking" was not opened: the equations or parameters on the page were changed '
      + "while it was loading. Choose it again to replace them.");
    await idle();
    // Chosen again, it asks first: the edit stands nowhere else.
    await get().loadPreset("chaos");
    expect(shown()).toEqual(expected);
    expect(get().exampleWaiting).toEqual({ kind: "example", id: "chaos", title: "Chaotic Spiking" });
    await get().loadPreset("chaos", true);
    expect(get()).toMatchObject({ sourceMode: "model", selectedModelName: "ChialvoMapNeuron", experimentOpenNotice: null, exampleWaiting: null });
  }, 120_000);

  it.each<[string, () => void, () => unknown, unknown]>([
    ["a parameter of the model", () => { get().setModelParam("tau_w", 77); }, () => get().modelParams.tau_w, 77],
    ["the integrator", () => { get().setModelIntegrator("rk4"); }, () => get().modelIntegrator, "rk4"],
    ["the number format", () => { get().setModelQFormat("Q12.20"); }, () => get().modelQFormat, "Q12.20"],
  ])("do not replace %s if the reader has edited it meanwhile, and say so", async (_, edit, shown, expected) => {
    await get().selectModel("AdExNeuron");
    useStudioStore.setState({ presets: [] });
    const { arrived, letGo } = holdAnswer("/api/presets/chaos");
    const opening = get().loadPreset("chaos");
    await arrived;
    edit();
    letGo();
    await opening;
    expect(shown()).toEqual(expected);
    expect(get().selectedModelName).toBe("AdExNeuron");
    // Without the list of examples, the page has only the name that it asked for.
    expect(get().experimentOpenNotice).toContain('The experiment "chaos" was not opened');
  }, 120_000);

  it("are not analysed when the service refuses to run them, and the refusal stays", async () => {
    const { arrived, letGo } = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const opening = get().loadPreset("type1_vs_type2");
    await arrived;
    get().setDuration(-5);
    letGo();
    await opening;
    expect(runs()).toHaveLength(1);
    expect(get().result).toBeNull();
    expect(get().error).toBeTruthy();
    await idle();
    expect(asked.filter(({ path }) => path.startsWith("/api/analysis"))).toEqual([]);
  }, 120_000);
});

describe("another experiment", () => {
  it("leaves nothing on the page that was computed for the one before it", async () => {
    await get().loadTemplates();
    await get().loadPreset("fitzhugh_oscillator");
    // With a threshold the cell has spikes, and so a spike-triggered average.
    useStudioStore.setState({ sweepParam: "a", sweepParamY: "b", duration: 200, threshold: "v > 1" });
    await get().runSimulation();
    get().computeSTA();
    await get().runNullclines();
    await get().runPrecision();
    await get().runCompare({ ...runs().at(-1), current: 0.6 });
    await get().runFreqResponse();
    await get().runFICurve();
    await get().runBifurcation();
    await get().runSensitivity();
    await get().runHeatmap();
    expect(get().error).toBeNull();
    const cleared = formerResultsClearedState();
    const names = (Object.keys(cleared) as (keyof typeof cleared)[]).filter((name) => cleared[name] === null);
    // The equations cannot be characterised; that is for a model alone.
    expect(names.filter((name) => get()[name] === null)).toEqual(["charResult"]);
    // The saved project is another experiment, so none of its results can equal one on the page.
    const { current } = get();
    useStudioStore.setState({ current: current + 0.1 });
    await get().saveProjectToServer("saved");
    useStudioStore.setState({ current });
    // A run of the frequency response had been dropped, and its view says so.
    const before = { ...get(), withdrawnRuns: ["freq" as const] };

    const template = get().templates[0]?.name ?? "";
    const choices: (() => Promise<void>)[] = [
      () => get().selectModel("AdExNeuron"),
      async () => { get().selectTemplate(template); },
      () => get().loadPreset("adaptation"),
      async () => { get().setSourceMode("model"); },
      () => get().loadProjectFromServer("saved"),
    ];
    for (const choose of choices) {
      useStudioStore.setState(before, true);
      const shown: unknown[] = [];
      const stop = useStudioStore.subscribe((state) => { shown.push(names.every((name) => state[name] === null) && state.withdrawnRuns.length === 0); });
      await choose();
      stop();
      expect(shown).toContain(true);
      await idle();
      expect(names.filter((name) => get()[name] !== null && get()[name] === before[name])).toEqual([]);
    }

    await get().selectModel("LapicqueNeuron");
    get().runCharacterize();
    await expect.poll(() => get().charResult, { timeout: 90_000 }).not.toBeNull();
    await get().selectModel("AdExNeuron");
    expect(get().charResult).toBeNull();
  }, 400_000);

  it("is not begun by choosing the source that is already open", async () => {
    await get().loadPreset("threshold");
    const { result } = get();
    expect(result).not.toBeNull();
    get().setSourceMode("ode");
    expect(get().result).toBe(result);
  }, 60_000);
});
