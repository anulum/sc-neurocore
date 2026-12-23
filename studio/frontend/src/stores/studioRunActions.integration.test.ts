// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio network and multi-model runs against the live service: one run at a time, parameters, an unreachable service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createStore } from "zustand/vanilla";
import { afterAll, beforeAll, beforeEach, expect, it } from "vitest";

import { simulateModel } from "../api/simulationApi";
import type { SimulateResponse } from "../api/types";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { studioInitialData } from "./studioInitialState";
import { createStudioEquationIrActions } from "./studioEquationIrActions";
import { createStudioStoreActions } from "./studioStoreActions";
import type { StudioState } from "./studioTypes";

const dom = window as unknown as Window;
const fetchSettings = dom.happyDOM.settings.fetch;
const originalInterceptor = fetchSettings.interceptor;
let server: CandidateTestServer | undefined;
/** Every request the page sent, as method and path, recorded after the real reply arrived. */
const requests: string[] = [];
/** The body of every request the page sent, read as it left. */
const bodies: unknown[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  fetchSettings.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
  // Observe only: the request and the reply pass unchanged.
  fetchSettings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "POST") bodies.push(JSON.parse(await request.clone().text()));
    },
    afterAsyncResponse: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
  };
}, 90_000);

afterAll(async () => {
  fetchSettings.interceptor = originalInterceptor;
  await server?.stop();
});

beforeEach(() => { requests.length = 0; bodies.length = 0; });

/** A store with every real action over the initial data. */
function runStore() {
  return createStore<StudioState>((set, get) => ({
    ...studioInitialData, ...createStudioStoreActions(set, get), ...createStudioEquationIrActions(set, get),
  }));
}

/** The words a run asked for while another holds the Studio is refused with; it stays after that run ends. */
const BUSY = "Another run is still in progress; start this one again when it has finished.";

it("starts no other run while a network run is in flight, says so, and shows that run's result", async () => {
  const store = runStore();
  const running = store.getState().runNetwork();
  expect(store.getState()).toMatchObject({ isSimulating: true, activeTab: "network" });
  await store.getState().runMultiSimulate(["AdExNeuron", "Izhikevich2007Neuron"]);
  await store.getState().runNetwork();
  await running;
  expect(requests).toStrictEqual(["POST /api/network/ei"]);
  const state = store.getState();
  expect(state).toMatchObject({ isSimulating: false, error: BUSY, activeTab: "network", multiResults: null });
  expect(state.networkResult).toMatchObject({ duration: studioInitialData.duration, dt: studioInitialData.dt });
}, 60_000);

it("starts no network run while a multi-model run is in flight, says so, and shows the models' results", async () => {
  const store = runStore();
  const running = store.getState().runMultiSimulate(["AdExNeuron", "Izhikevich2007Neuron"]);
  expect(store.getState()).toMatchObject({ isSimulating: true, activeTab: "multi" });
  await store.getState().runNetwork();
  await running;
  expect(requests).toStrictEqual(["POST /api/multi-simulate"]);
  const state = store.getState();
  expect(state).toMatchObject({ isSimulating: false, error: BUSY, activeTab: "multi", networkResult: null });
  expect(state.multiResults?.map((run) => run.model_name)).toStrictEqual(["AdExNeuron", "Izhikevich2007Neuron"]);
}, 60_000);

it("runs at most four of the named models, each with the run's own duration and stimulus", async () => {
  const store = runStore();
  store.setState({ duration: 60, current: 6, protocol: "step" });
  const names = ["AdExNeuron", "Izhikevich2007Neuron", "PerfectIntegratorNeuron", "QuadraticIFNeuron"];
  await store.getState().runMultiSimulate([...names, "FitzHughNagumoNeuron"]);
  const { error, multiResults } = store.getState();
  expect(error).toBeNull();
  expect(bodies).toStrictEqual([
    names.map((name) => ({ model_name: name, params: {}, dt: null, duration: 60, current: 6, protocol: "step", frequency_hz: 10, trial: "replay" })),
  ]);
  expect(multiResults?.map((run) => run.model_name)).toStrictEqual(names);
}, 60_000);

it.each([[80, [0, 0]], [25, [5, 3]]])("drives several models at %d Hz as each of them alone", async (frequencyHz, spikes) => {
  const names = ["Izhikevich2007Neuron", "AdExNeuron"];
  const drive = { duration: 200, current: 500, protocol: "sine" };
  const store = runStore();
  store.setState({ ...drive, frequencyHz });
  await store.getState().runMultiSimulate(names);
  const { error, multiResults } = store.getState();
  expect(error).toBeNull();
  expect(multiResults?.map((run) => run.spikes.length)).toEqual(spikes);
  const alone = await Promise.all(names.map((name) => simulateModel({ name, ...drive, frequency_hz: frequencyHz })));
  const samples = (run: SimulateResponse) => ({ time: run.time, states: run.states, spikes: run.spikes });
  expect(multiResults?.map(samples)).toEqual(alone.map(samples));
}, 60_000);

/** One model that draws at random beside one that does not, which refuses a seed. */
const MIXED = ["PoissonNeuron", "AdExNeuron"], STEADY = { duration: 100, current: 125, protocol: "constant" };

it.each([73, 74])("gives the seed %d of the page to the model that draws at random, and only to it", async (seed) => {
  const store = runStore();
  store.setState({ ...STEADY, seed });
  await store.getState().runMultiSimulate(MIXED);
  const { error, multiResults } = store.getState();
  expect(error).toBeNull();
  expect(multiResults?.map((run) => run.experiment?.randomness)).toMatchObject([{ seed, seed_source: "request" }, { kind: "none", seed: null }]);
  const alone = [await simulateModel({ name: MIXED[0], ...STEADY, seed }), await simulateModel({ name: MIXED[1], ...STEADY })];
  expect(multiResults?.map((run) => run.spikes)).toEqual(alone.map((run) => run.spikes));
  expect(multiResults?.[0]?.spikes.length).toBeGreaterThan(0);

  // The A/B comparison asks for its second model in the same way, here for the one on the page itself.
  store.setState({ sourceMode: "model", selectedModelName: "PoissonNeuron", modelParams: {}, dt: alone[0]?.dt });
  await store.getState().runCompare("PoissonNeuron");
  const same = store.getState();
  expect(same.error).toBeNull();
  expect(same.compareResult?.b.spikes).toEqual(same.compareResult?.a.spikes);
  expect(same.compareResult?.b.spikes).toEqual(alone[0]?.spikes);
}, 60_000);

it("draws a seed of its own for a fresh trial, which gives the same run again", async () => {
  const store = runStore();
  store.setState({ ...STEADY, trial: "fresh" });
  await store.getState().runMultiSimulate(MIXED);
  const { error, multiResults } = store.getState();
  expect(error).toBeNull();
  const randomness = multiResults?.map((run) => run.experiment?.randomness);
  expect(randomness).toMatchObject([
    { trial: "fresh", effective_trial: "fresh", seed_source: "drawn" }, { trial: "fresh", effective_trial: "replay", seed: null },
  ]);
  const again = await simulateModel({ name: MIXED[0], ...STEADY, seed: randomness?.[0]?.seed });
  expect(again.spikes).toEqual(multiResults?.[0]?.spikes);
}, 60_000);

it("says why a seed is refused that the model that draws cannot take", async () => {
  const store = runStore();
  store.setState({ ...STEADY, seed: 65_536 });
  await store.getState().runMultiSimulate(MIXED);
  const { error, multiResults } = store.getState();
  expect(multiResults).toBeNull();
  expect(error).toContain("PoissonNeuron");
  expect(error).toContain("65536");
}, 60_000);

it("runs the network for the chosen duration and step", async () => {
  const store = runStore();
  store.setState({ duration: 40, dt: 0.2 });
  await store.getState().runNetwork();
  const { error, networkResult } = store.getState();
  expect(error).toBeNull();
  expect(networkResult).toMatchObject({ duration: 40, dt: 0.2 });
}, 60_000);

it("sends one changed network parameter with the others as they were", async () => {
  const store = runStore();
  store.getState().setNetworkParam("n_exc", 120);
  expect(store.getState().networkParams).toStrictEqual({ ...studioInitialData.networkParams, n_exc: 120 });
  await store.getState().runNetwork();
  const { error, networkResult } = store.getState();
  expect(error).toBeNull();
  const inhibitory = studioInitialData.networkParams.n_inh;
  expect(networkResult).toMatchObject({ n_exc: 120, n_inh: inhibitory, n_total: 120 + inhibitory });
}, 60_000);

// Last, because it stops the service this file shares.
it("reports a network run and a multi-model run that cannot reach the service, and ends each run", async () => {
  const running = server;
  if (running === undefined) throw new Error("The candidate service did not start.");
  await running.stop();
  server = undefined;
  // The page's own fetch to the stopped origin gives the refusal the store must report.
  const refusal = async (path: string) => {
    try {
      await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    } catch (error: unknown) {
      if (error instanceof Error) return error.message;
    }
    throw new Error(`A stopped service answered ${path}.`);
  };
  const store = runStore();
  await store.getState().runNetwork();
  expect(store.getState()).toMatchObject({
    isSimulating: false, networkResult: null, error: await refusal("/api/network/ei"),
  });
  await store.getState().runMultiSimulate(["AdExNeuron"]);
  expect(store.getState()).toMatchObject({
    isSimulating: false, multiResults: null, activeTab: "multi", error: await refusal("/api/multi-simulate"),
  });
}, 60_000);
