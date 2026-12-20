// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A late response cannot land on the current experiment
// @vitest-environment happy-dom

/**
 * A run started before the reader changed the model can still be in flight
 * when they change it. These cases hold the store to dropping that response
 * rather than presenting another experiment's trace as this one's. Every
 * answer is the candidate service's own, held unchanged until the case lets
 * it through; a failure is a real refused connection to a stopped service.
 */

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioExperimentKey } from "../studioExperimentKey";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initialState = useStudioStore.getState();
const get = useStudioStore.getState;
/** The service route each source's simulation posts to. */
const ROUTE = { model: "/api/models/simulate", ode: "/api/simulate" } as const;
const FIRST = "PerfectIntegratorNeuron";
const SECOND = "AdaptiveThresholdIFNeuron";
let server: CandidateTestServer | undefined;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";
/** Every request the page starts, recorded as it leaves. */
const departures: { method: string; path: string }[] = [];
/** Requests to hold before they leave, and answers to hold before the store reads them; both are released unchanged. */
let departureGate: ((method: string, path: string) => boolean) | null = null;
let answerGate: ((method: string, path: string) => boolean) | null = null;
let held = 0;
const releases: (() => void)[] = [];

/** Read simulation completion through the same projection used by App. */
function simulationComplete(): boolean {
  return studioGuidedFlowInputs(get(), {
    evidenceExportSatisfied: false,
    trainingSkipped: false,
  }).simulationComplete;
}

/**
 * Arm a hold on the source's simulation request at departure, or on its answer, before the run starts.
 *
 * @returns The count of held exchanges before this one, for waiting until it is held.
 */
function arm(at: "departure" | "answer", path: string): number {
  const gate = (method: string, route: string): boolean => method === "POST" && route === path;
  if (at === "departure") departureGate = gate; else answerGate = gate;
  return held;
}

/** Wait, in real time, for a condition the live exchange settles. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + 60_000;
  while (!condition()) {
    expect(Date.now()).toBeLessThan(deadline);
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

/** Let any automatic simulation a change schedules start and finish, so no request outlives the case. */
async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS));
  await until(() => !get().isSimulating && !get().simulationQueued);
}

/** Release every held request and answer. */
function release(): void {
  departureGate = null; answerGate = null;
  for (const open of releases.splice(0)) open();
}

/** Choose the source through the store's own actions; its first run has landed when this returns. */
async function choose(sourceMode: "model" | "ode"): Promise<void> {
  if (sourceMode === "model") await get().selectModel(FIRST);
  else get().setSourceMode("ode");
  await settle();
  expect(get().error).toBeNull();
  expect(get().result).not.toBeNull();
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  const stopped = await startCandidateTestServer();
  stoppedOrigin = stopped.origin;
  await stopped.stop();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const path = new URL(request.url).pathname;
      departures.push({ method: request.method, path });
      if (!departureGate?.(request.method, path)) return;
      held += 1;
      await new Promise<void>((open) => { releases.push(open); });
    },
    afterAsyncResponse: async ({ request }) => {
      if (!answerGate?.(request.method, new URL(request.url).pathname)) return;
      held += 1;
      await new Promise<void>((open) => { releases.push(open); });
    },
  };
}, 120_000);

beforeEach(() => {
  departures.length = 0; held = 0; departureGate = null; answerGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
});

afterEach(async () => {
  release();
  dom.happyDOM.setURL(server?.origin ?? "");
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initialState, true);
}, 120_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

describe("a simulation response that arrives late", () => {
  it("reports invalid changed inputs and releases a completed request", async () => {
    await choose("model");
    const before = get().result;
    const armed = arm("answer", ROUTE.model);
    const run = get().runSimulation();
    await until(() => held > armed);
    useStudioStore.setState({ dt: Number.NaN });
    release(); await run;
    expect(get().error).toContain("NaN");
    expect(get().isSimulating).toBe(false);
    expect(get().resultExperimentKey).toBeNull();
    expect(get().result).toBe(before);
  }, 120_000);

  it("reports the current input's own error when a refused run ends after the input became invalid", async () => {
    await choose("model");
    dom.happyDOM.setURL(stoppedOrigin);
    const armed = arm("departure", ROUTE.model);
    const run = get().runSimulation();
    await until(() => held > armed);
    useStudioStore.setState({ dt: Number.NaN });
    release(); await run;
    expect(get().error).toContain("NaN");
    expect(get().isSimulating).toBe(false);
    expect(get().resultExperimentKey).toBeNull();
  }, 120_000);

  it.each(["model", "ode"] as const)("discards an obsolete %s failure", async (sourceMode) => {
    await choose(sourceMode);
    dom.happyDOM.setURL(stoppedOrigin);
    const armed = arm("departure", ROUTE[sourceMode]);
    const run = get().runSimulation();
    await until(() => held > armed);
    get().setDuration(200);
    release(); await run;
    expect(get().error).toBeNull();
    expect(get().isSimulating).toBe(false);
    expect(get().resultExperimentKey).toBeNull();
  }, 120_000);

  it("reports invalid input without rejecting the fire-and-forget action", async () => {
    useStudioStore.setState({ dt: Number.NaN });
    await expect(get().runSimulation()).resolves.toBeUndefined();
    expect(get().error).not.toBeNull();
    expect(get().isSimulating).toBe(false);
    expect(get().resultExperimentKey).toBeNull();
    expect(departures.filter((item) => item.method === "POST")).toEqual([]);
  }, 60_000);

  it("does not land on an experiment the reader has since changed", async () => {
    await choose("model");
    const before = get().result;
    const armed = arm("answer", ROUTE.model);
    const run = get().runSimulation();
    await until(() => held > armed);
    useStudioStore.setState({ selectedModelName: SECOND });
    release();
    await run;

    const after = get();
    expect(after.result).toBe(before);
    expect(after.resultExperimentKey).toBeNull();
    // The run it belonged to really has ended; leaving the panel spinning
    // would be a second lie on top of the first.
    expect(after.isSimulating).toBe(false);
  }, 120_000);

  it("lands, and records its experiment, when nothing changed under it", async () => {
    await choose("model");
    const before = get().result;
    const expected = studioExperimentKey(studioSimulationConfigInput(get()));
    const armed = arm("answer", ROUTE.model);
    const run = get().runSimulation();
    await until(() => held > armed);
    release();
    await run;

    const after = get();
    expect(after.result).not.toBeNull();
    expect(after.result).not.toBe(before);
    expect(after.resultExperimentKey).toBe(expected);
    expect(after.isSimulating).toBe(false);
  }, 120_000);
});

describe("a simulation rerun replaces completion evidence", () => {
  it.each(["model", "ode"] as const)("%s retains traces without completing a pending or failed rerun", async (sourceMode) => {
    await choose(sourceMode);
    expect(simulationComplete()).toBe(true);
    const previousTrace = get().result;

    dom.happyDOM.setURL(stoppedOrigin);
    const armed = arm("departure", ROUTE[sourceMode]);
    const rerun = get().runSimulation();
    expect(get().isSimulating).toBe(true);
    expect(get().result).toBe(previousTrace);
    await until(() => held > armed);
    const pendingComplete = simulationComplete();
    release();
    await rerun;
    expect(get().isSimulating).toBe(false);
    expect(get().error).not.toBeNull();
    expect(get().result).toBe(previousTrace);
    expect(pendingComplete).toBe(false);
    expect(simulationComplete()).toBe(false);

    dom.happyDOM.setURL(server?.origin ?? "");
    await get().runSimulation();
    expect(simulationComplete()).toBe(true);
    expect(get().error).toBeNull();
  }, 120_000);
});
