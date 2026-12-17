// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The evidence cart and a heatmap point asked for while a run holds the Studio, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act, useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { selectStudioHeatmapPoint } from "../studioHeatmapSelection";
import { useEvidenceCartSession, type EvidenceCartSession } from "../useEvidenceCartSession";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const MODEL = "HodgkinHuxleyNeuron";
const SWEPT_MODEL = "SCLapicqueLIFNeuron";
const BUSY = "Another run is still in progress; start this one again when it has finished.";
let server: CandidateTestServer | undefined;
let root: Root | undefined;

/** Every request the page starts, as method and path; recorded as it leaves. */
const requests: string[] = [];
/** A model run whose reply the test holds back; the reply is never changed. */
let hold: { arrived: () => void; gate: Promise<void> } | null = null;
/** Lets the held reply through; called again after each test, so a failed assertion cannot leave a run held. */
let releaseHeld: (() => void) | null = null;

beforeAll(async () => {
  // React reads this flag to honour act(); setting it is the documented set-up for a harness
  // without a testing library, restored in afterAll (RIGOR ruling, REVIEW_2026-12-16T052118Z).
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      const held = hold;
      if (held === null || new URL(request.url).pathname !== "/api/models/simulate") return;
      hold = null;
      held.arrived();
      await held.gate;
    },
  };
}, 90_000);

beforeEach(async () => {
  await get().selectModel(MODEL);
  expect(get()).toMatchObject({ isSimulating: false, simulationQueued: false, error: null });
  requests.length = 0;
}, 60_000);

afterEach(async () => {
  releaseHeld?.();
  releaseHeld = null;
  hold = null;
  await act(async () => { root?.unmount(); await Promise.resolve(); });
  root = undefined;
  document.body.replaceChildren();
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  vi.unstubAllGlobals();
  await server?.stop();
});

/**
 * Hold the next model run's reply until the test lets it through.
 *
 * @returns How to wait for the reply to arrive, and how to let it through.
 */
function holdNextRun() {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  hold = { arrived, gate };
  releaseHeld = release;
  return { reached, release };
}

/**
 * Mount the evidence cart's hook and show its error, as the workbench does.
 *
 * @returns The mounted hook's actions and the element that shows its error.
 */
async function mountCart(): Promise<{ session: () => EvidenceCartSession; shown: () => string }> {
  let session: EvidenceCartSession | undefined;
  /** Publish the hook's actions and show its error where a reader sees it. */
  function Host() {
    const value = useEvidenceCartSession();
    useEffect(() => { session = value; });
    return <div role="alert">{value.error}</div>;
  }
  const host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => { root?.render(<Host />); });
  return {
    session: () => {
      if (session === undefined) throw new Error("The cart hook is not mounted.");
      return session;
    },
    shown: () => host.textContent,
  };
}

it.each(["runSimulationIntoCart", "runAnalysisIntoCart"] as const)(
  "refuses %s while a run holds the Studio, says so, and sends nothing", async (action) => {
    const cart = await mountCart();
    const run = holdNextRun();
    const running = get().runSimulation();
    await run.reached;
    const active = get();
    await act(async () => { await cart.session()[action](); });
    expect(cart.shown()).toBe(BUSY);
    expect(get()).toBe(active);
    expect(requests).toStrictEqual(["POST /api/models/simulate"]);
    run.release();
    await running;
  }, 60_000);

it("refuses a heatmap point chosen while a run holds the Studio, says so, and keeps the parameters", async () => {
  // A leaky integrator measures every point of a 2-D sweep quickly; the conductance model leaves points unmeasured.
  await get().selectModel(SWEPT_MODEL);
  const [x, y] = Object.entries(get().modelParams)
    .filter(([, value]) => typeof value === "number" && Number.isFinite(value) && value !== 0).map(([name]) => name);
  if (x === undefined || y === undefined) throw new Error(`${SWEPT_MODEL} has fewer than two non-zero parameters to sweep.`);
  get().setSweepParam(x);
  get().setSweepParamY(y);
  await get().runHeatmap();
  await expect.poll(() => get().isSimulating, { timeout: 120_000, interval: 100 }).toBe(false);
  expect(get().error).toBeNull();
  const heatmap = get().heatmapResult;
  if (heatmap === null) throw new Error("The service returned no heatmap.");
  requests.length = 0;
  const run = holdNextRun();
  const running = get().runSimulation();
  await run.reached;
  const active = get();
  await selectStudioHeatmapPoint(heatmap, 0, 0, useStudioStore.getState, useStudioStore.setState);
  expect(get()).toStrictEqual({ ...active, error: BUSY });
  expect(requests).toStrictEqual(["POST /api/models/simulate"]);
  run.release();
  await running;
}, 180_000);
