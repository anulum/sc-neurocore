// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Direct analysis request ownership, on analyses the live service computes

// @vitest-environment happy-dom

import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioExperimentKey } from "../studioExperimentKey";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { studioSimulationConfig } from "../studioSimulationConfig";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** Every analysis or run as it leaves: its path and the body it sends. */
const posts: { path: string; body: Record<string, unknown> }[] = [];

const cases = [
  ["runPrecision", "precResult", "/api/precision"], ["runCompare", "compareResult", "/api/compare"],
  ["runNullclines", "nullclineResult", "/api/nullclines"], ["runFreqResponse", "freqResult", "/api/freq-response"],
] as const;
type Action = typeof cases[number][0];

beforeAll(async () => {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method !== "POST") return;
      posts.push({ path: new URL(request.url).pathname, body: JSON.parse(await request.clone().text()) as Record<string, unknown> });
    },
  };
}, 90_000);

beforeEach(() => {
  dom.happyDOM.setURL(origin);
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = -v + w + I", "dw/dt = -w"], odeInit: { v: 0, w: 1 }, odeParams: {},
    current: 5, duration: 50, dt: 0.5,
  });
  posts.length = 0;
});

afterEach(async () => {
  // A changed setting starts a run a moment later; let it start and end inside its own case.
  dom.happyDOM.setURL(origin);
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Invoke the public action, with a complete second configuration where it needs one.
 *
 * @param action - Direct analysis to run.
 * @returns Its completion promise.
 */
function run(action: Action): Promise<void> {
  const state = get();
  return action === "runCompare"
    ? state.runCompare({ ...studioSimulationConfig(studioSimulationConfigInput(state)), current: 8 })
    : state[action]();
}

/**
 * Read the production guided-flow projection.
 *
 * @returns Whether the analysis step counts as done.
 */
const complete = () => studioGuidedFlowInputs(get(), { trainingSkipped: false, evidenceExportSatisfied: false }).analysisComplete;

/**
 * The words the page's own request to a path nothing answers is refused with.
 *
 * @param path - The path.
 * @returns The message.
 */
async function refusal(path: string): Promise<string> {
  try { await fetch(`${gone}${path}`, { method: "GET" }); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error(`Something answered ${path}.`);
}

describe.each(cases)("%s", (action, field, path) => {
  it("withdraws its completion through a failed rerun, keeps the plot and restores the completion on recovery", async () => {
    await run(action);
    expect(get().error).toBeNull();
    expect(posts.map((post) => post.path)).toStrictEqual([path]);
    expect(complete()).toBe(true);
    const first = get()[field];
    expect(first).not.toBeNull();

    dom.happyDOM.setURL(gone);
    const failing = run(action);
    expect(complete()).toBe(false);
    await failing;
    expect(complete()).toBe(false);
    expect(get()[field]).toBe(first);
    expect(get().error).toBe(await refusal(path));

    dom.happyDOM.setURL(origin);
    await run(action);
    expect(complete()).toBe(true);
    expect(get()[field]).not.toBe(first);
    expect(get()).toMatchObject({ error: null, isSimulating: false });
  }, 90_000);

  it.each([["success", () => origin], ["failure", () => gone]] as const)("drops a %s that arrives after the source changed", async (_, address) => {
    dom.happyDOM.setURL(address());
    const pending = run(action);
    // The run a changed setting starts belongs to the reader, not to this analysis, so the setting changes without one.
    useStudioStore.setState({ sourceMode: "model" });
    await pending;
    expect(get()[field]).toBeNull();
    expect(get()).toMatchObject({ error: null, isSimulating: false });
    expect(complete()).toBe(false);
  }, 60_000);

  it("refuses a step that is no number without asking the service", async () => {
    useStudioStore.setState({ dt: Number.NaN });
    await run(action);
    expect(posts).toStrictEqual([]);
    expect(get().error).toContain("NaN");
    expect(get()).toMatchObject({ analysisExperimentKey: null, isSimulating: false });
  });
});

describe("the ranges of a phase plane", () => {
  /** Run the equations and check that the run on screen belongs to them. */
  async function simulated() {
    await get().runSimulation();
    const { result, resultExperimentKey } = get();
    expect(resultExperimentKey).toBe(studioExperimentKey(studioSimulationConfigInput(get())));
    if (result === null) throw new Error(`No run: ${String(get().error)}`);
    posts.length = 0;
    return result;
  }

  it("come from the current run, with room around it", async () => {
    const { states } = await simulated();
    await get().runNullclines();
    expect(get().error).toBeNull();
    const [v, w] = [states.v ?? [], states.w ?? []];
    expect(posts[0]?.body).toMatchObject({ ranges: {
      v: [Math.min(...v) - 10, Math.max(...v) + 10], w: [Math.min(...w) - 0.5, Math.max(...w) + 0.5],
    } });
  }, 60_000);

  it("are the fixed ones once the run no longer belongs to the settings", async () => {
    await simulated();
    useStudioStore.setState({ duration: 60 });
    await get().runNullclines();
    expect(posts[0]?.body).toMatchObject({ ranges: { v: [-80, 40], w: [-2, 2] } });
  }, 60_000);

  // The service sends no run like these four, so the run on screen is given them directly. The room of ten around a
  // value is lost in the rounding of 1e300, which leaves a range without a width.
  it.each([
    ["no samples", []], ["non-finite samples", [Number.NaN]], ["cannot define a finite domain", [1e300]],
  ] as const)("say \"%s\" of a run they cannot be read from, without asking the service", async (words, samples) => {
    const result = await simulated();
    useStudioStore.setState({ result: { ...result, states: { ...result.states, v: [...samples] } } });
    await get().runNullclines();
    expect(posts).toStrictEqual([]);
    expect(get().error).toContain(words);
    expect(get().isSimulating).toBe(false);
  }, 60_000);

  it("are read from more samples than a call takes as arguments", async () => {
    const result = await simulated();
    const v = Array.from({ length: 200_000 }, (_, index) => index);
    useStudioStore.setState({ result: { ...result, states: { ...result.states, v } } });
    await get().runNullclines();
    expect(posts[0]?.body).toMatchObject({ ranges: { v: [-10, 200_009] } });
  }, 60_000);

  it("need initial values for two variables, which is said without asking the service", async () => {
    useStudioStore.setState({ odeInit: { v: 0 } });
    await get().runNullclines();
    expect(posts).toStrictEqual([]);
    expect(get().error).toContain("initial values for two variables");
    expect(get().isSimulating).toBe(false);
  });
});

it.each(["runPrecision", "runNullclines"] as const)("%s says that it needs equations, without asking the service", async (action) => {
  useStudioStore.setState({ sourceMode: "model" });
  await run(action);
  expect(posts).toStrictEqual([]);
  expect(get().error).toMatch(/custom (?:ODE )?mode/);
  expect(complete()).toBe(false);
});

it.each([["answered", () => origin], ["failed", () => gone]] as const)(
  "names the invalid input the page holds by the time a comparison has %s", async (_, address) => {
    dom.happyDOM.setURL(address());
    const pending = get().runPrecision();
    useStudioStore.setState({ dt: Number.NaN });
    await pending;
    expect(get().error).toContain("NaN");
    expect(get()).toMatchObject({ isSimulating: false, analysisExperimentKey: null });
  }, 60_000);

describe("the number format", () => {
  it("is sent with the comparison and recorded with its result", async () => {
    get().setModelQFormat("Q16.16");
    await get().runPrecision();
    expect(get().error).toBeNull();
    expect(posts.find((post) => post.path === "/api/precision")?.body).toMatchObject({ q_format: "Q16.16" });
    expect(JSON.parse(get().analysisExperimentKey ?? "null")).toMatchObject({ qFormat: "Q16.16" });
    expect(complete()).toBe(true);
  }, 60_000);

  it("withdraws the completion of a comparison made in another one, and keeps its plot", async () => {
    await get().runPrecision();
    const plotted = get().precResult;
    expect(plotted).not.toBeNull();
    expect(complete()).toBe(true);
    const format = get().modelQFormat;
    get().setModelQFormat("Q16.16");
    expect(complete()).toBe(false);
    expect(get().precResult).toBe(plotted);
    get().setModelQFormat(format);
    expect(complete()).toBe(true);
  }, 60_000);

  it.each([["success", () => origin], ["failure", () => gone]] as const)(
    "drops a comparison's %s once another one was chosen", async (_, address) => {
      dom.happyDOM.setURL(address());
      const pending = get().runPrecision();
      get().setModelQFormat("Q16.16");
      await pending;
      expect(get()).toMatchObject({ precResult: null, error: null, isSimulating: false });
      expect(complete()).toBe(false);
    }, 60_000);

  it("does not concern a frequency response", async () => {
    const pending = get().runFreqResponse();
    get().setModelQFormat("Q16.16");
    await pending;
    expect(get().error).toBeNull();
    expect(complete()).toBe(true);
  }, 60_000);

  it("is not excused by an older frequency plot", async () => {
    await get().runFreqResponse();
    await get().runPrecision();
    get().setModelQFormat("Q16.16");
    expect(get().freqResult).not.toBeNull();
    expect(complete()).toBe(false);
    await get().runPrecision();
    expect(get().error).toBeNull();
    expect(complete()).toBe(true);
  }, 60_000);
});

// This model counts its step in seconds, so a run at a step of 0.01 has 10 ms between its samples, whether one has told or not.
it.each([
  ["the step a run of the same settings reported", "kept", 50],
  ["the step that is set, when that run did not report one", "unreported", 50],
  ["the step that is set, when there is no run", "none", 50],
] as const)("bounds a frequency sweep by %s", async (_, run_, limit) => {
  const modelDetail = await fetchModelDetail("JansenRitUnit");
  useStudioStore.setState({ sourceMode: "model", selectedModelName: "JansenRitUnit", modelDetail, modelParams: {}, duration: 2000, dt: 0.01 });
  await get().runSimulation();
  const { result, error } = get();
  if (result === null) throw new Error(`No run: ${String(error)}`);
  expect(result.observation?.dt).toBe(10);
  const { observation, ...unreported } = result;
  expect(observation).toBeDefined();
  if (run_ !== "kept") useStudioStore.setState({ result: run_ === "none" ? null : unreported });
  await get().runFreqResponse();
  const sweep = posts.find((post) => post.path === "/api/freq-response")?.body.freq_max;
  if (typeof sweep !== "number") throw new Error(`No sweep was asked for: ${String(get().error)}`);
  expect(sweep).toBeLessThanOrEqual(limit);
  expect(sweep).toBeGreaterThan(limit * 0.99);
}, 60_000);
