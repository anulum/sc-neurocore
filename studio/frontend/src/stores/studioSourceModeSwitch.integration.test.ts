// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Switching the design source runs the new source, against the live service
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
const MODEL = "AdExNeuron";
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const line = `${request.method} ${new URL(request.url).pathname}`;
      requests.push({ line, body: request.method === "POST" ? await request.clone().text() : null });
    },
  };
}, 90_000);

beforeEach(async () => {
  await get().selectModel(MODEL);
  expect(get()).toMatchObject({ sourceMode: "model", isSimulating: false, error: null });
  expect(get().result?.model_name).toBe(MODEL);
  requests.length = 0;
}, 60_000);

afterEach(async () => {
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

const equationRuns = () => requests.filter((request) => request.line === "POST /api/simulate");
const modelRuns = () => requests.filter((request) => request.line === "POST /api/models/simulate")
  .map((request) => parseStudioJson(request.body ?? "null"));

/**
 * Wait until the run an edit asked for has been sent and answered.
 *
 * @param sent - How many runs of the expected kind have left the page.
 * @param count - How many there should be.
 */
async function settled(sent: () => number, count: number): Promise<void> {
  await expect.poll(sent, { timeout: 30_000, interval: 50 }).toBe(count);
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
}

describe("switching the design source", () => {
  it("runs the equations when switching to them, so the model's run is not shown beside them", async () => {
    get().setSourceMode("ode");
    expect(get().sourceMode).toBe("ode");
    await settled(() => equationRuns().length, 1);
    expect(modelRuns()).toStrictEqual([]);
    expect(get().error).toBeNull();
    expect(get().result?.model_name).toBeUndefined();
  }, 60_000);

  it("runs the model again when switching back", async () => {
    get().setSourceMode("ode");
    await settled(() => equationRuns().length, 1);
    get().setSourceMode("model");
    expect(get().sourceMode).toBe("model");
    await settled(() => modelRuns().length, 1);
    expect(modelRuns()).toMatchObject([{ model_name: MODEL }]);
    expect(get().result?.model_name).toBe(MODEL);
  }, 60_000);

  it("runs nothing when the source does not change", async () => {
    get().setSourceMode("model");
    // A run the switch scheduled would start within the edit delay; this timer is set after it, so it fires later.
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
    expect(get().isSimulating).toBe(false);
    expect(requests).toStrictEqual([]);
  }, 60_000);
});
