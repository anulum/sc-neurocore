// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — seeds that a double cannot hold, from the page to the run and back

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { openStudioSessions } from "./studioSessionEntries";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The largest seed there is, and one of which a double would make its neighbour. */
const LARGEST = 9_223_372_036_854_775_807n, ODD = 9_007_199_254_740_993n;
let server: CandidateTestServer | undefined;
/** The runs the page has asked for. */
const runs: string[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // The request is only noted; it leaves as it is.
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "POST") runs.push(new URL(request.url).pathname);
      return Promise.resolve();
    },
  };
}, 120_000);

/** Wait until nothing runs any more, and nothing is about to: an edit starts its run after a short delay. */
async function idle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
}

beforeEach(async () => {
  await get().selectModel("HuberBraunNeuron");
  // Short, and with noise in the equations of the editor too.
  useStudioStore.setState({ duration: 2, equations: ["dv/dt = -v + I + 0.1 * xi"], threshold: "", reset: "" });
  runs.length = 0;
}, 90_000);

afterEach(async () => {
  await idle();
  localStorage.clear();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Open a session by its name.
 *
 * @param name - The name, which one session has.
 */
function openSession(name: string): void {
  const found = get().savedSessions.filter((session) => session.name === name);
  expect(found).toHaveLength(1);
  get().loadSession(found[0]?.id ?? "");
}

/** The seed that the run on the page was made with, as the service names it. */
const used = () => get().result?.experiment?.randomness.seed;

it.each([["model", "/api/models/simulate"], ["ode", "/api/simulate"]] as const)(
  "runs with exactly the seed that was entered, in %s mode",
  async (sourceMode, route) => {
    const modelParams = { ...get().modelParams, seed: ODD };
    useStudioStore.setState({ sourceMode, modelParams });
    get().setSeed(LARGEST);
    expect(get().seed).toBe(LARGEST);
    // A seed among the parameters of the model gives way to it; what is not in use stays as it is.
    const others = Object.fromEntries(Object.entries(modelParams).filter(([name]) => name !== "seed"));
    expect(get().modelParams).toEqual(sourceMode === "model" ? others : modelParams);
    expect(modelParams.seed).toBe(ODD);
    await idle();
    expect([runs, get().error, used()]).toEqual([[route], null, LARGEST]);
  }, 90_000);

it("keeps the seed of a session in the browser, and runs with it again", async () => {
  useStudioStore.setState({ sourceMode: "ode", seed: LARGEST, modelParams: { seed: ODD } });
  expect(get().saveSession("exact")).toMatchObject({ status: "ok" });
  // Another visit of the page: nothing but the browser's storage has the session.
  useStudioStore.setState({ seed: 1, modelParams: {}, ...openStudioSessions() });
  openSession("exact");
  expect([get().seed, get().modelParams.seed]).toEqual([LARGEST, ODD]);
  await idle();
  expect([runs, get().error, used()]).toEqual([["/api/simulate"], null, LARGEST]);
}, 90_000);

it("neither opens nor runs a session whose seed is none", async () => {
  useStudioStore.setState({ sourceMode: "ode", seed: LARGEST });
  expect(get().saveSession("altered")).toMatchObject({ status: "ok" });
  const key = get().savedSessions[0]?.id ?? "", stored = localStorage.getItem(key) ?? "";
  expect(stored).toContain(`"seed":${String(LARGEST)}`);
  localStorage.setItem(key, stored.replace(`"seed":${String(LARGEST)}`, '"seed":1.5'));
  useStudioStore.setState({ seed: 42, sourceMode: "model", ...openStudioSessions() });
  openSession("altered");
  expect(get()).toMatchObject({ seed: 42, sourceMode: "model" });
  expect(get().error).toContain("Saved simulation seed must be a non-negative integer below 2^63");
  await idle();
  expect(runs).toEqual([]);
}, 90_000);
