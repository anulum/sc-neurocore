// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A chosen model's first run and the analysis asked for next, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
/** A model run whose reply the test holds back, by the model it names; the reply is never changed. */
let hold: { model: string; arrived: () => void; gate: Promise<void>; release: () => void; passed: () => void } | null = null;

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
      const held = hold;
      if (held === null || new URL(request.url).pathname !== "/api/models/simulate") return;
      if (modelOf(await request.clone().text()) !== held.model) return;
      held.arrived();
      await held.gate;
      held.passed();
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; });
afterEach(async () => {
  hold?.release();
  hold = null;
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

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

/**
 * Hold the first run of a model until the test releases it.
 *
 * @param model - The model whose run is held.
 * @returns How to wait for it to arrive, let it through and wait until it has passed.
 */
function holdRun(model: string) {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  let passed!: () => void;
  const delivered = new Promise<void>((resolve) => { passed = resolve; });
  hold = { model, arrived, gate, release, passed };
  return { reached, release, delivered };
}

const jobs = () => requests.filter((request) => request.line === "POST /api/analysis/jobs");

it("says characterisation needs a catalogue model when none is chosen, and starts nothing", () => {
  expect(get().selectedModelName).toBe("");
  get().runCharacterize();
  expect(get()).toMatchObject({ error: "Characterisation runs a model from the catalogue; choose one first.", isSimulating: false });
  expect(requests).toStrictEqual([]);
});

it("resolves a chosen model only after its first run, so the f-I curve asked for next runs", async () => {
  await get().selectModel("HodgkinHuxleyNeuron");
  expect(get().isSimulating).toBe(false);
  expect(get().result?.model_name).toBe("HodgkinHuxleyNeuron");
  await get().runFICurve();
  expect(get().error).toBeNull();
  expect(jobs().map((request) => parseStudioJson(request.body ?? "null"))).toMatchObject([
    { analysis: "fi_curve", payload: { model_name: "HodgkinHuxleyNeuron" } },
  ]);
  await expect.poll(() => get().fiResult !== null, { timeout: 60_000, interval: 50 }).toBe(true);
}, 120_000);

it("says so, and starts nothing, when an analysis is asked for while a run is in flight", async () => {
  await get().selectModel("HodgkinHuxleyNeuron");
  const run = holdRun("HodgkinHuxleyNeuron");
  const running = get().runSimulation();
  await run.reached;
  expect(get().isSimulating).toBe(true);
  await get().runFICurve();
  expect(get().error).toBe("Another run is still in progress; start this one again when it has finished.");
  expect(jobs()).toStrictEqual([]);
  run.release();
  await running;
}, 120_000);

it("runs a model chosen during the first model's run once that run is over, and shows nothing of the first", async () => {
  const first = holdRun("AdExNeuron");
  const choosingFirst = get().selectModel("AdExNeuron");
  await first.reached;
  const choosingSecond = get().selectModel("HodgkinHuxleyNeuron");
  // The second model's first run waits for the Studio rather than being dropped.
  await expect.poll(() => get().simulationQueued, { timeout: 30_000, interval: 20 }).toBe(true);
  expect(get().modelDetail?.name).toBe("HodgkinHuxleyNeuron");
  first.release();
  await first.delivered;
  await choosingFirst;
  await choosingSecond;
  expect(get()).toMatchObject({ selectedModelName: "HodgkinHuxleyNeuron", simulationQueued: false, isSimulating: false, error: null });
  expect(get().modelDetail?.name).toBe("HodgkinHuxleyNeuron");
  expect(get().result?.model_name).toBe("HodgkinHuxleyNeuron");
  expect(requests.filter((request) => request.line === "POST /api/models/simulate").map((request) => modelOf(request.body)))
    .toEqual(["AdExNeuron", "HodgkinHuxleyNeuron"]);
}, 120_000);
