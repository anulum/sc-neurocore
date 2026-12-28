// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a chosen model is run only with its own details

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  url: window.location.href, headers: settings.requestHeaders, interceptor: settings.interceptor,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** An address where a service has stopped, so that a request to it fails. */
let gone = "";
let root: Root | undefined;

/** Every request the page starts, with the body of each POST; recorded as it leaves. */
const requests: { path: string; body: unknown }[] = [];
/** The answers that a case holds back, by the model whose details they are; a held answer is never changed. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void>; release: () => void }>();

/**
 * Hold back the details of a model.
 *
 * @param name - The model.
 * @returns How to wait until they have arrived, and how to let them through.
 */
function holdDetails(name: string): { reached: Promise<void>; release: () => void } {
  let arrived!: () => void;
  let release!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  const gate = new Promise<void>((resolve) => { release = resolve; });
  holds.set(`/api/models/${name}`, { arrived, gate, release });
  return { reached, release };
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  const stopped = await startCandidateTestServer();
  gone = stopped.origin;
  await stopped.stop();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push({ path: new URL(request.url).pathname, body: request.method === "POST" ? parseStudioJson(await request.clone().text()) : null });
    },
    afterAsyncResponse: async ({ request }) => {
      const held = holds.get(new URL(request.url).pathname);
      if (held !== undefined) { held.arrived(); await held.gate; }
    },
  };
});

/** Wait until nothing runs any more, nothing waits for its turn, and nothing is about to start. */
async function idle(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 25 }).toBe(false);
  });
}

beforeEach(async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  await get().selectModel("AdExNeuron");
  await idle();
  expect(get()).toMatchObject({ error: null, result: { model_name: "AdExNeuron" } });
  requests.length = 0;
});

afterEach(async () => {
  // An assertion can fail while a response is on hold. Release it even then.
  for (const held of holds.values()) held.release();
  holds.clear();
  try {
    await idle();
  } finally {
    await act(async () => {
      root?.unmount();
      await dom.happyDOM.waitUntilComplete();
    });
    root = undefined;
    document.body.replaceChildren();
    useStudioStore.setState(initial, true);
  }
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** The runs of a model that the page has asked for, with their model and step. */
const modelRuns = () => requests.filter(({ path }) => path === "/api/models/simulate").map(({ body }) => body);
const LOADING = "The model HodgkinHuxleyNeuron is still loading; start this run again when its parameters are shown.";
const FAILED = "The model HodgkinHuxleyNeuron could not be loaded; choose it again before you start a run.";

/**
 * Start every analysis of the chosen model, and expect each to be refused where it stands.
 *
 * @param reason - What each of them has to say.
 */
async function expectRefusals(reason: string): Promise<void> {
  const { activeTab } = get();
  requests.length = 0;
  for (const [name, start] of Object.entries({
    characterisation: () => { get().runCharacterize(); return Promise.resolve(); },
    "f-I curve": () => get().runFICurve(),
    "frequency response": () => get().runFreqResponse(),
    comparison: () => get().runCompare("AdExNeuron"),
    overlay: () => get().runMultiSimulate(["AdExNeuron"]),
    network: () => get().runNetwork(),
  })) {
    useStudioStore.setState({ error: null });
    await start();
    const { activeTab: tab, error, isSimulating } = get();
    expect({ name, tab, error, isSimulating }).toEqual({ name, tab: activeTab, error: reason, isSimulating: false });
  }
  expect(requests).toEqual([]);
}

it("refuses every analysis of a model whose details have not come, says why, and asks the service nothing", async () => {
  const { reached, release } = holdDetails("HodgkinHuxleyNeuron");
  const opened = get().selectModel("HodgkinHuxleyNeuron");
  await reached;
  await expectRefusals(LOADING);
  release();
  await opened;
  expect(get()).toMatchObject({ error: null, modelOpening: null, result: { model_name: "HodgkinHuxleyNeuron" } });
  await get().runFreqResponse();
  expect(get()).toMatchObject({ activeTab: "freq", error: null });
  expect(get().freqResult).not.toBeNull();
});

it("lets a simulation wait for the details, and makes one run of all that asked, with the model's own step", async () => {
  const { reached, release } = holdDetails("HodgkinHuxleyNeuron");
  const former = get().dt;
  const opened = get().selectModel("HodgkinHuxleyNeuron");
  await reached;
  const asked = [get().runSimulation(), get().runSimulation()];
  expect(get()).toMatchObject({ isSimulating: false, simulationQueued: true });
  release();
  await Promise.all([opened, ...asked]);
  const { dt, error, modelDetail, result } = get();
  expect([error, result?.model_name, dt]).toEqual([null, "HodgkinHuxleyNeuron", modelDetail?.dt]);
  expect(dt).not.toBe(former);
  expect(modelRuns()).toEqual([expect.objectContaining({ model_name: "HodgkinHuxleyNeuron", dt })]);
});

it("runs nothing for a model that could not be loaded until it is chosen again, and leaves the reason on the page", async () => {
  dom.happyDOM.setURL(gone);
  const opened = get().selectModel("HodgkinHuxleyNeuron");
  await Promise.all([opened, get().runSimulation()]);
  expect(get().error).toMatch(/^The model HodgkinHuxleyNeuron could not be loaded \(/);
  expect(get()).toMatchObject({ isSimulating: false, modelOpening: "failed", simulationQueued: false });

  // The service answers again, but the page still has no step and no parameters of this model.
  dom.happyDOM.setURL(server?.origin ?? "");
  await expectRefusals(FAILED);
  useStudioStore.setState({ error: null });
  await get().runSimulation();
  expect(get()).toMatchObject({ error: FAILED, isSimulating: false, simulationQueued: false });
  expect(requests).toEqual([]);

  await get().selectModel("HodgkinHuxleyNeuron");
  expect(get()).toMatchObject({ modelOpening: null, result: { model_name: "HodgkinHuxleyNeuron" } });
  await get().runFreqResponse();
  expect(get()).toMatchObject({ activeTab: "freq", error: null });
});

it("runs a saved session although its model's details could not be loaded, since the session holds the settings", async () => {
  get().setDt(0.05);
  await idle();
  expect(get().saveSession("own step").status).toBe("ok");
  await get().selectModel("HodgkinHuxleyNeuron");
  requests.length = 0;
  dom.happyDOM.setURL(gone);
  get().loadSession(get().savedSessions.find(({ name }) => name === "own step")?.id ?? "");
  expect(get()).toMatchObject({ dt: 0.05, modelOpening: "loading", selectedModelName: "AdExNeuron" });
  await expect.poll(() => get().modelOpening).toBeNull();
  expect(get().error).not.toBeNull();
  dom.happyDOM.setURL(server?.origin ?? "");
  await get().runSimulation();
  expect(get()).toMatchObject({ error: null, result: { model_name: "AdExNeuron" } });
  expect(modelRuns()).toEqual([expect.objectContaining({ model_name: "AdExNeuron", dt: 0.05 })]);
});

it("does not hold the equations that are chosen meanwhile", async () => {
  const { reached, release } = holdDetails("HodgkinHuxleyNeuron");
  const opened = get().selectModel("HodgkinHuxleyNeuron");
  await reached;
  get().setSourceMode("ode");
  await get().runSimulation();
  expect(get()).toMatchObject({ error: null, modelOpening: "loading", sourceMode: "ode" });
  expect(get().result).not.toBeNull();
  release();
  await opened;
  expect(get()).toMatchObject({ modelOpening: null, sourceMode: "ode" });
});

it("waits for the model that was chosen last, whichever details come first", async () => {
  const first = holdDetails("HodgkinHuxleyNeuron"), last = holdDetails("LapicqueNeuron");
  const opened = [get().selectModel("HodgkinHuxleyNeuron"), get().selectModel("LapicqueNeuron")];
  await Promise.all([first.reached, last.reached]);
  first.release();
  await opened[0];
  expect(get()).toMatchObject({ modelOpening: "loading", modelDetail: null, selectedModelName: "LapicqueNeuron" });
  last.release();
  await opened[1];
  expect(get()).toMatchObject({ error: null, modelOpening: null, result: { model_name: "LapicqueNeuron" } });

  // The answer that there is no such model comes after the next choice has loaded, and says nothing about it.
  const later = holdDetails("NoSuchNeuron");
  const passed = get().selectModel("NoSuchNeuron");
  await later.reached;
  await get().selectModel("AdExNeuron");
  expect(get()).toMatchObject({ error: null, modelOpening: null, result: { model_name: "AdExNeuron" } });
  later.release();
  await passed;
  expect(get()).toMatchObject({ error: null, modelOpening: null, selectedModelName: "AdExNeuron" });
});

it("closes the buttons of the runs on the page while the status bar names the model that is loading", async () => {
  const host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  await act(async () => { root?.render(<App />); await Promise.resolve(); });
  await act(async () => { await expect.poll(() => get().capabilities.length).toBeGreaterThan(0); });
  await idle();
  const closed = () => Object.fromEntries(["Run", "Characterize", "Measure frequency response", "Run E-I network", "Run async analysis"].map((label) => {
    const button = [...host.querySelectorAll<HTMLButtonElement>(".header-actions button")].find(({ textContent }) => textContent === label);
    return [label, button?.disabled];
  }));
  const every = (disabled: boolean) => ({
    Run: disabled, Characterize: disabled, "Measure frequency response": disabled, "Run E-I network": disabled, "Run async analysis": disabled,
  });
  const status = () => host.querySelector("#studio-run-status")?.textContent;
  expect(closed()).toEqual(every(false));
  const { reached, release } = holdDetails("HodgkinHuxleyNeuron");
  let opened: Promise<void> | undefined;
  act(() => { opened = get().selectModel("HodgkinHuxleyNeuron"); });
  await act(async () => { await reached; });
  expect(closed()).toEqual(every(true));
  expect(status()).toBe("Loading HodgkinHuxleyNeuron…");
  release();
  await act(async () => { await opened; });
  await idle();
  expect(closed()).toEqual(every(false));
  expect(status()).toMatch(/^HodgkinHuxleyNeuron, \d/);

  dom.happyDOM.setURL(gone);
  await act(async () => { await get().selectModel("LapicqueNeuron"); });
  expect(closed()).toEqual(every(true));
  expect(status()).toBe("LapicqueNeuron could not be loaded");
  // The network canvas has a model of its own for each population.
  act(() => { get().setActiveTab("canvas"); });
  expect(status()).toBe("");
});
