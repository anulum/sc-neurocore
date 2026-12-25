// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Library loads and choices the live Studio service cannot answer

// @vitest-environment happy-dom

import { createServer as createHttpServer, get as httpGet, type Server } from "node:http";
import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import App from "../App";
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
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** The full address of every GET as it leaves; a change of address also makes the page ask a preflight question first. */
const requests: string[] = [];
/** The path of every POST as it leaves. */
const posts: string[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;

/**
 * An address where nothing listens: a port the system just gave out and took back.
 *
 * @returns The origin.
 */
async function closedOrigin(): Promise<string> {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  return `http://127.0.0.1:${String(address.port)}`;
}

beforeAll(async () => {
  gone = await closedOrigin();
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "GET") requests.push(request.url);
      if (request.method === "POST") posts.push(new URL(request.url).pathname);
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

beforeEach(() => { requests.length = 0; posts.length = 0; localStorage.clear(); dom.happyDOM.setURL(origin); });
afterEach(async () => {
  held = null;
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * What the service itself answers a path with.
 *
 * @param path - The path.
 * @returns The parsed body.
 */
const answer = async (path: string) => parseStudioJson(await (await fetch(`${origin}${path}`)).text());

/**
 * The client's own message for a path nothing answers.
 *
 * @param path - The path.
 * @returns The message.
 */
async function refusal(path: string): Promise<string> {
  try { await fetch(`${gone}${path}`); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error(`Something answered ${path}.`);
}

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  return release;
}

const libraries = [
  { action: "loadTemplates", field: "templates", key: "name", error: "templatesError", path: "/api/templates" },
  { action: "loadModels", field: "models", key: "name", error: "modelsError", path: "/api/models" },
  { action: "loadPresets", field: "presets", key: "id", error: "presetsError", path: "/api/presets" },
] as const;

describe.each(libraries)("$action", ({ action, field, key, error, path }) => {
  const others = libraries.filter((library) => library.error !== error).map((library) => library.error);

  it("keeps the loaded entries while the service is gone, says why, and clears its own error on a retry", async () => {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], odeParams: { tau: 12 } });
    const entries = await answer(path);
    await get()[action]();
    expect(get()[field]).toEqual(entries);
    expect(get()[field].length).toBeGreaterThan(0);

    dom.happyDOM.setURL(gone);
    await expect(get()[action]()).resolves.toBeUndefined();
    expect(get()[field]).toEqual(entries);
    expect(get()[error]).toBe(await refusal(path));
    expect(others.map((other) => get()[other])).toEqual([null, null]);
    expect(get()).toMatchObject({ sourceMode: "ode", equations: ["dv/dt = -v"], odeParams: { tau: 12 } });

    dom.happyDOM.setURL(origin);
    // The new list replaces the old one, also an entry the service no longer has.
    useStudioStore.setState({ [field]: [{ ...get()[field][0], [key]: "no longer served" }] });
    await get()[action]();
    expect(get()[field]).toEqual(entries);
    expect(get()[error]).toBeNull();
  }, 60_000);

  it("ignores the failure of an older request once a newer one was made", async () => {
    useStudioStore.setState({ sourceMode: "ode" });
    const shown: unknown[] = [];
    const stop = useStudioStore.subscribe((state) => { shown.push(state[error]); });
    dom.happyDOM.setURL(gone);
    const older = get()[action]();
    dom.happyDOM.setURL(origin);
    await get()[action]();
    await older;
    stop();
    expect(requests).toEqual([`${gone}${path}`, `${origin}${path}`]);
    expect(get()[field].length).toBeGreaterThan(0);
    expect(shown.filter((text) => text !== null)).toEqual([]);
  }, 60_000);

  it("ignores an older list that arrives after a newer request failed", async () => {
    useStudioStore.setState({ sourceMode: "ode" });
    const release = holdAnswer(path);
    const older = get()[action]();
    await expect.poll(() => held, { timeout: 30_000, interval: 5 }).toBeNull();
    dom.happyDOM.setURL(gone);
    await get()[action]();
    const reported = await refusal(path);
    expect(get()[error]).toBe(reported);
    // An answer reaches the page only at the address it was asked from.
    dom.happyDOM.setURL(origin);
    release();
    await older;
    expect(get()[error]).toBe(reported);
    expect(get()[field]).toEqual([]);
  }, 60_000);

  it("ignores an older list that arrives after a newer one", async () => {
    useStudioStore.setState({ sourceMode: "ode" });
    const release = holdAnswer(path);
    const older = get()[action]();
    await expect.poll(() => held, { timeout: 30_000, interval: 5 }).toBeNull();
    await get()[action]();
    const entries = get()[field];
    expect(entries.length).toBeGreaterThan(0);
    release();
    await older;
    expect(requests).toEqual([`${origin}${path}`, `${origin}${path}`]);
    expect(get()[field]).toBe(entries);
    expect(get()[error]).toBeNull();
  }, 60_000);
});

describe("the model the catalogue opens with", () => {
  const missing = "/api/models/NoSuchNeuron";

  /** A catalogue load that failed before, with a chosen model the service does not know. */
  const failedBefore = () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: "NoSuchNeuron", modelDetail: null, modelsError: "An earlier failure" });
  };

  it("reports details the service refuses beside the library, and asks for the same model again on a retry", async () => {
    failedBefore();
    await expect(get().loadModels()).resolves.toBeUndefined();
    expect(get().models.length).toBeGreaterThan(0);
    expect(get()).toMatchObject({ selectedModelName: "NoSuchNeuron", modelDetail: null, modelsError: "Model 'NoSuchNeuron' not found", error: null });
    await get().loadModels();
    expect(requests.filter((url) => url === `${origin}${missing}`)).toHaveLength(2);
    expect(get().modelsError).toBe("Model 'NoSuchNeuron' not found");
  }, 60_000);

  it("still reports the refusal after the list was refreshed meanwhile, and asks once", async () => {
    failedBefore();
    const release = holdAnswer(missing);
    const opening = get().loadModels();
    await expect.poll(() => requests.includes(`${origin}${missing}`), { timeout: 30_000, interval: 20 }).toBe(true);
    await get().loadModels();
    release();
    await opening;
    expect(get()).toMatchObject({ sourceMode: "model", modelsError: "Model 'NoSuchNeuron' not found" });
    expect(requests.filter((url) => url === `${origin}${missing}`)).toHaveLength(1);
  }, 60_000);

  it("is not asked for again with the list when the reader chose it and was told why it cannot be loaded", async () => {
    await get().selectModel("NoSuchNeuron");
    expect(get()).toMatchObject({ sourceMode: "model", selectedModelName: "NoSuchNeuron", modelDetail: null, modelsError: null });
    requests.length = 0;
    await get().loadModels();
    expect(get().models.length).toBeGreaterThan(0);
    expect(requests).toEqual([`${origin}/api/models`]);
    expect(get()).toMatchObject({ selectedModelName: "NoSuchNeuron", modelsError: null });
  }, 60_000);

  it("reports nothing once the reader has moved to the equations", async () => {
    failedBefore();
    const release = holdAnswer(missing);
    const opening = get().loadModels();
    await expect.poll(() => requests.includes(`${origin}${missing}`), { timeout: 30_000, interval: 20 }).toBe(true);
    get().setSourceMode("ode");
    release();
    await opening;
    expect(get()).toMatchObject({ sourceMode: "ode", modelsError: null, error: null });
  }, 60_000);
});

describe("a choice the service cannot answer", () => {
  it("names the model and gives the service's reason", async () => {
    await expect(get().selectModel("NoSuchNeuron")).resolves.toBeUndefined();
    expect(get().error).toBe("The model NoSuchNeuron could not be loaded (Model 'NoSuchNeuron' not found).");
    expect(get().modelsError).toBeNull();
  }, 60_000);

  it("says nothing about a model the reader has already replaced", async () => {
    const shown: unknown[] = [];
    const stop = useStudioStore.subscribe((state) => { shown.push(state.error); });
    const release = holdAnswer("/api/models/NoSuchNeuron");
    const older = get().selectModel("NoSuchNeuron");
    await get().selectModel("PerfectIntegratorNeuron");
    release();
    await older;
    stop();
    expect(get().modelDetail?.name).toBe("PerfectIntegratorNeuron");
    expect(shown.filter((text) => text !== null)).toEqual([]);
  }, 60_000);

  it("names the experiment and gives the reason, for one the service does not have and for a service that is gone", async () => {
    await expect(get().loadPreset("no-such-experiment")).resolves.toBeUndefined();
    const refused = await fetch(`${origin}/api/presets/no-such-experiment`);
    expect(refused.status).toBe(404);
    const body = parseStudioJson(await refused.text());
    if (typeof body !== "object" || body === null || !("detail" in body)) throw new Error("The refusal has no detail.");
    expect(get().error).toBe(`The experiment no-such-experiment could not be loaded (${String(body.detail)}).`);

    dom.happyDOM.setURL(gone);
    await get().loadPreset("fpga_precision");
    expect(get().error).toBe(`The experiment fpga_precision could not be loaded (${await refusal("/api/presets/fpga_precision")}).`);
  }, 60_000);
});

describe("a service that answers a model's details with nothing", () => {
  const nothing = "The service sent no details for this model";
  let relay: Server | undefined;
  let relayed = "";

  // The live service refuses an unknown model and never answers one with null, so a relay before it does: the list of
  // models is the service's own, and every other answer is an empty one.
  beforeAll(async () => {
    const listening = createHttpServer((incoming, outgoing) => {
      if (incoming.url === "/api/models") {
        httpGet(`${origin}/api/models`, (list) => { outgoing.writeHead(list.statusCode ?? 502, list.headers); list.pipe(outgoing); });
      } else {
        outgoing.writeHead(200, { "Content-Type": "application/json" });
        outgoing.end("null");
      }
    });
    relay = listening;
    await new Promise<void>((resolve) => { listening.listen(0, "127.0.0.1", resolve); });
    const address = listening.address();
    if (address === null || typeof address === "string") throw new Error("The relay has no port.");
    relayed = `http://127.0.0.1:${String(address.port)}`;
  });
  afterAll(async () => {
    relay?.closeAllConnections();
    await new Promise((resolve) => { if (relay === undefined) resolve(undefined); else relay.close(resolve); });
  });

  it("says so for a chosen model, and runs nothing", async () => {
    dom.happyDOM.setURL(relayed);
    await get().selectModel("AdExNeuron");
    expect(get()).toMatchObject({
      selectedModelName: "AdExNeuron", modelDetail: null, isSimulating: false,
      error: `The model AdExNeuron could not be loaded (${nothing}).`,
    });
    expect(posts).toEqual([]);
  }, 60_000);

  it("says so beside the library for the model the catalogue opens with", async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: "" });
    dom.happyDOM.setURL(relayed);
    await get().loadModels();
    expect(get().models.length).toBeGreaterThan(0);
    expect(get()).toMatchObject({ selectedModelName: get().models[0]?.name, modelDetail: null, modelsError: nothing, error: null });
    expect(posts).toEqual([]);
  }, 60_000);

  it("says so for the model of a restored session, and keeps the session's settings", async () => {
    await get().selectModel("PerfectIntegratorNeuron");
    get().setModelParam("v_threshold", 1.5);
    expect(get().saveSession("answered with nothing").status).toBe("ok");
    await get().selectModel("AdExNeuron");
    dom.happyDOM.setURL(relayed);
    get().loadSession(sessionId("answered with nothing"));
    await expect.poll(() => get().error, { timeout: 30_000, interval: 50 }).toBe(nothing);
    expect(get()).toMatchObject({ selectedModelName: "PerfectIntegratorNeuron", isSimulating: false });
    expect(get().modelParams).toMatchObject({ v_threshold: 1.5 });
  }, 90_000);
});

describe("two choices, the later one answered first", () => {
  /**
   * Wait until the page has asked for a path.
   *
   * @param path - The path.
   */
  const asked = async (path: string) => {
    await expect.poll(() => requests.includes(`${origin}${path}`), { timeout: 30_000, interval: 20 }).toBe(true);
  };

  it("leaves a model its own run settings when an earlier experiment was still loading its model", async () => {
    const release = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const older = get().loadPreset("type1_vs_type2");
    await asked("/api/models/HodgkinHuxleyNeuron");
    await get().selectModel("PerfectIntegratorNeuron");
    const { current, duration, protocol } = get();
    expect(duration).not.toBe(300);
    release();
    await older;
    expect(get().modelDetail?.name).toBe("PerfectIntegratorNeuron");
    expect(get()).toMatchObject({ current, duration, protocol, error: null });
    expect(posts).not.toContain("/api/analysis/jobs");
  }, 90_000);

  it("keeps the experiment chosen last", async () => {
    const release = holdAnswer("/api/presets/type1_vs_type2");
    const older = get().loadPreset("type1_vs_type2");
    await get().loadPreset("fitzhugh_oscillator");
    const { equations, activeTab } = get();
    release();
    await older;
    expect(get()).toMatchObject({ sourceMode: "ode", equations, activeTab, selectedModelName: "" });
    expect(activeTab).toBe("phase");
    expect(requests).not.toContain(`${origin}/api/models/HodgkinHuxleyNeuron`);
  }, 90_000);

  it("keeps an equation experiment chosen while a model was still loading", async () => {
    const release = holdAnswer("/api/models/ATypeKNeuron");
    const older = get().selectModel("ATypeKNeuron");
    await asked("/api/models/ATypeKNeuron");
    await get().loadPreset("fitzhugh_oscillator");
    const { equations } = get();
    release();
    await older;
    expect(get()).toMatchObject({ sourceMode: "ode", equations, modelDetail: null });
  }, 90_000);

  it("keeps an experiment chosen before the catalogue opened with a model of its own", async () => {
    const release = holdAnswer("/api/presets/fitzhugh_oscillator");
    const chosen = get().loadPreset("fitzhugh_oscillator");
    await get().loadModels();
    expect(get()).toMatchObject({ sourceMode: "model", selectedModelName: get().models[0]?.name });
    release();
    await chosen;
    expect(get()).toMatchObject({ sourceMode: "ode", activeTab: "phase" });
  }, 90_000);

  it("keeps an experiment's settings when the model library is retried while its model is loading", async () => {
    const preset = await answer("/api/presets/type1_vs_type2");
    requests.length = 0;
    useStudioStore.setState({ modelsError: "An earlier failure" });
    const release = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const chosen = get().loadPreset("type1_vs_type2");
    await asked("/api/models/HodgkinHuxleyNeuron");
    await get().loadModels();
    release();
    await chosen;
    expect(get()).toMatchObject({ modelsError: null, error: null, selectedModelName: "HodgkinHuxleyNeuron" });
    expect(preset).toMatchObject({ current: get().current, duration: get().duration, protocol: get().protocol });
    expect(get().duration).toBe(300);
    expect(requests.filter((url) => url === `${origin}/api/models/HodgkinHuxleyNeuron`)).toHaveLength(1);
  }, 90_000);

  it("keeps a restored session's settings when the model library is retried while its model is loading", async () => {
    await get().selectModel("PerfectIntegratorNeuron");
    get().setModelParam("v_threshold", 1.5);
    expect(get().saveSession("own threshold").status).toBe("ok");
    await get().selectModel("AdExNeuron");
    requests.length = 0;
    useStudioStore.setState({ modelsError: "An earlier failure" });
    const release = holdAnswer("/api/models/PerfectIntegratorNeuron");
    get().loadSession(sessionId("own threshold"));
    await asked("/api/models/PerfectIntegratorNeuron");
    await get().loadModels();
    release();
    await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 50 }).toBe("PerfectIntegratorNeuron");
    expect(get().modelParams).toMatchObject({ v_threshold: 1.5 });
    expect(requests.filter((url) => url === `${origin}/api/models/PerfectIntegratorNeuron`)).toHaveLength(1);
  }, 90_000);

  it("keeps a restored session's settings when its model could not be loaded and the model library is retried", async () => {
    await get().selectModel("PerfectIntegratorNeuron");
    get().setModelParam("v_threshold", 1.5);
    get().setDt(0.2);
    expect(get().saveSession("own step").status).toBe("ok");
    await get().selectModel("AdExNeuron");
    dom.happyDOM.setURL(gone);
    get().loadSession(sessionId("own step"));
    await expect.poll(() => get().error, { timeout: 30_000, interval: 20 }).not.toBeNull();
    await get().loadModels();
    expect(get().modelsError).not.toBeNull();
    expect(get()).toMatchObject({ selectedModelName: "PerfectIntegratorNeuron", modelDetail: null, dt: 0.2 });

    dom.happyDOM.setURL(origin);
    requests.length = 0;
    await get().loadModels();
    expect(get().modelDetail?.name).toBe("PerfectIntegratorNeuron");
    expect(get()).toMatchObject({ dt: 0.2, modelsError: null, error: null });
    expect(get().modelParams).toMatchObject({ v_threshold: 1.5 });
    expect(requests.filter((url) => url === `${origin}/api/models/PerfectIntegratorNeuron`)).toHaveLength(1);
  }, 90_000);

  it("opens the first model of the catalogue with its defaults in a restored session that names none", async () => {
    await get().selectModel("AdExNeuron");
    useStudioStore.setState({ selectedModelName: "", modelIntegrator: "historical" });
    expect(get().saveSession("no model").status).toBe("ok");
    get().loadSession(sessionId("no model"));
    expect(get()).toMatchObject({ sourceMode: "model", selectedModelName: "", modelDetail: null });
    await get().loadModels();
    const first = get().models[0]?.name;
    expect(first).toBeTruthy();
    expect(get().modelDetail?.name).toBe(first);
    expect(get()).toMatchObject({ selectedModelName: first, modelsError: null, error: null });
    expect(get().modelIntegrator).not.toBe("historical");
  }, 90_000);

  it("keeps a current set while the model was still loading over the model's own default", async () => {
    await get().selectModel("MATNeuron");
    expect(get().current).toBe(0.7);
    const release = holdAnswer("/api/models/MATNeuron");
    const chosen = get().selectModel("MATNeuron");
    await asked("/api/models/MATNeuron");
    get().setCurrent(1.5);
    release();
    await chosen;
    expect(get().modelDetail?.name).toBe("MATNeuron");
    expect(get().current).toBe(1.5);
  }, 90_000);

  it.each([
    { choice: "a model", choose: () => get().selectModel("AdExNeuron"), selected: "AdExNeuron", source: "model" },
    { choice: "an experiment", choose: () => get().loadPreset("type1_vs_type2"), selected: "HodgkinHuxleyNeuron", source: "model" },
    { choice: "the equation source", choose: async () => { get().setSourceMode("ode"); }, selected: "PerfectIntegratorNeuron", source: "ode" },
  ])("keeps $choice chosen while a project was still loading", async ({ choose, selected, source }) => {
    await get().selectModel("LapicqueNeuron");
    await get().saveProjectToServer("slow project");
    await get().selectModel("PerfectIntegratorNeuron");
    const release = holdAnswer("/api/project/load/slow%20project");
    const loading = get().loadProjectFromServer("slow project");
    await asked("/api/project/load/slow%20project");
    await choose();
    release();
    await loading;
    expect(get()).toMatchObject({ selectedModelName: selected, sourceMode: source, error: null });
  }, 90_000);

  it("completes an experiment when the project asked for after it cannot be loaded", async () => {
    const preset = await answer("/api/presets/type1_vs_type2");
    const release = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const chosen = get().loadPreset("type1_vs_type2");
    await asked("/api/models/HodgkinHuxleyNeuron");
    await get().loadProjectFromServer("no such project");
    expect(get().error).toContain("no such project");
    release();
    await chosen;
    expect(get().modelDetail?.name).toBe("HodgkinHuxleyNeuron");
    expect(preset).toMatchObject({ current: get().current, duration: get().duration, protocol: get().protocol });
    expect(get().duration).toBe(300);
  }, 90_000);

  it("says nothing about an experiment the reader has already replaced", async () => {
    const shown: unknown[] = [];
    const stop = useStudioStore.subscribe((state) => { shown.push(state.error); });
    const release = holdAnswer("/api/presets/no-such-experiment");
    const older = get().loadPreset("no-such-experiment");
    await get().selectModel("PerfectIntegratorNeuron");
    release();
    await older;
    stop();
    expect(shown.filter((text) => text !== null)).toEqual([]);
  }, 90_000);
});

it("shows a failed template library on the page and takes the list when the reader retries", async () => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const banner = () => Array.from(host.querySelectorAll('[role="alert"]')).find((alert) => alert.textContent.startsWith("Template library"));
  try {
    dom.happyDOM.setURL(gone);
    await get().loadTemplates();
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(banner()?.textContent).toContain(`Template library could not be loaded (${await refusal("/api/templates")})`);
    expect(get().templates).toEqual([]);

    dom.happyDOM.setURL(origin);
    const retry = host.querySelector('[aria-label="Retry template library"]');
    if (!(retry instanceof HTMLButtonElement)) throw new Error("The page offers no retry.");
    await act(async () => {
      retry.click();
      await expect.poll(() => get().templatesError, { timeout: 30_000, interval: 50 }).toBeNull();
    });
    expect(banner()).toBeUndefined();
    expect(get().templates).toEqual(await answer("/api/templates"));
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    host.remove();
    Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
    localStorage.removeItem("sc-studio-onboarding-dismissed");
  }
}, 90_000);
