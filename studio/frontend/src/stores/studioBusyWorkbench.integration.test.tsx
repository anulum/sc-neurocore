// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Simulations asked for while a run holds the Studio, and sweeps with a parameter missing, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { analysisRequestMessage } from "../analysisRequestMessages";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import StatusBar from "../components/StatusBar";
import { studioExperimentKey } from "../studioExperimentKey";
import { parseStudioJson } from "../studioJson";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const MODEL = "HodgkinHuxleyNeuron";
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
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
    beforeAsyncRequest: async ({ request }) => {
      const line = `${request.method} ${new URL(request.url).pathname}`;
      requests.push({ line, body: request.method === "POST" ? await request.clone().text() : null });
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
 * The bodies of the model runs the page has asked for so far.
 *
 * @returns The parsed bodies, in order.
 */
const runs = () => requests.filter((request) => request.line === "POST /api/models/simulate")
  .map((request) => parseStudioJson(request.body ?? "null"));
const jobs = () => requests.filter((request) => request.line === "POST /api/analysis/jobs");

describe("a simulation asked for while a run holds the Studio", () => {
  it("runs an edit made during a run once that run is over, with the edit, and the status bar says so meanwhile", async () => {
    const host = document.createElement("div");
    document.body.append(host);
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<StatusBar />); });
      const run = holdNextRun();
      const running = get().runSimulation();
      await run.reached;
      const before = get().duration;
      get().setDuration(before + 37);
      // The edit's own simulation finds the Studio busy and waits instead of being dropped.
      await expect.poll(() => get().simulationQueued, { timeout: 10_000, interval: 20 }).toBe(true);
      await act(async () => { await Promise.resolve(); });
      expect(host.textContent).toContain("Simulation running…");
      expect(host.textContent).toContain("then a simulation of the latest settings");
      run.release();
      await running;
      await expect.poll(() => runs().length, { timeout: 60_000, interval: 50 }).toBe(2);
      await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
      expect(runs()).toMatchObject([{ model_name: MODEL, duration: before }, { model_name: MODEL, duration: before + 37 }]);
      expect(get().result?.model_name).toBe(MODEL);
      expect(get().resultExperimentKey).toBe(studioExperimentKey(studioSimulationConfigInput(get())));
      await act(async () => { await Promise.resolve(); });
      expect(host.textContent).not.toContain("then a simulation");
    } finally {
      await act(async () => { root.unmount(); });
      host.remove();
    }
  }, 120_000);

  it("lets every simulation asked for during a run share one run", async () => {
    const run = holdNextRun();
    const running = get().runSimulation();
    await run.reached;
    const active = get();
    const asked = [get().runSimulation(), get().runSimulation(), get().runSimulation()];
    // The run in flight is left as it is: only the queue is marked.
    expect(get()).toStrictEqual({ ...active, simulationQueued: true });
    expect(runs()).toHaveLength(1);
    run.release();
    await running;
    await Promise.all(asked);
    expect(runs()).toHaveLength(2);
    expect(get()).toMatchObject({ isSimulating: false, simulationQueued: false, error: null });
    expect(get().result?.model_name).toBe(MODEL);
  }, 120_000);
});

/**
 * The refusal the store holds, with the words the Studio shows for it.
 *
 * @returns The code and its sentence.
 */
function refusal() {
  const code = get().error ?? "";
  return { code, text: analysisRequestMessage(code) };
}

describe("a run asked for while another holds the Studio", () => {
  const BUSY = "Another run is still in progress; start this one again when it has finished.";
  const actions: [string, () => unknown][] = [
    ["the f-I curve", () => get().runFICurve()],
    ["the sensitivity analysis", () => get().runSensitivity()],
    ["the precision comparison", () => get().runPrecision()],
    ["a comparison with a second configuration", () => get().runCompare({ duration: 100 })],
    ["the nullclines", () => get().runNullclines()],
    ["the frequency response", () => get().runFreqResponse()],
    ["characterisation", () => { get().runCharacterize(); }],
    ["several models side by side", () => get().runMultiSimulate([MODEL])],
    ["the network", () => get().runNetwork()],
    ["a compilation to Verilog", () => get().runCompile()],
    ["a co-simulation", () => get().runCosim()],
    ["building the IR", () => get().runBuildIR()],
    ["emitting SystemVerilog", () => get().runEmitSV()],
    ["verifying the IR", () => get().runVerifyIR()],
    ["replaying the IR", () => get().runReplayIR()],
    ["a synthesis", () => get().runSynthesis()],
    ["a synthesis for several targets", () => get().runMultiTargetSynthesis()],
    ["a network canvas run", () => get().simulateGraphAction()],
    ["the network pipeline", () => get().runPipelineAction()],
  ];

  it.each(actions)("refuses %s, says so, and leaves the run in flight as it is", async (_name, ask) => {
    const run = holdNextRun();
    const running = get().runSimulation();
    await run.reached;
    const active = get();
    const sent = requests.length;
    await ask();
    expect(get()).toStrictEqual({ ...active, error: BUSY });
    expect(requests).toHaveLength(sent);
    run.release();
    await running;
    expect(get().isSimulating).toBe(false);
  }, 60_000);
});

describe("a network pipeline asked for with no populations", () => {
  it("says the network needs a population first, and starts nothing", async () => {
    expect(get().graphPopulations).toStrictEqual([]);
    const sent = requests.length;
    await get().runPipelineAction();
    expect(get()).toMatchObject({ error: "The network has no populations yet; add one before running the pipeline.", isSimulating: false });
    expect(requests).toHaveLength(sent);
  }, 60_000);
});

describe("a sweep asked for with a parameter missing", () => {
  it("refuses a bifurcation with no parameter in Sweep X, and says which to choose", async () => {
    expect(get().sweepParam).toBe("");
    await get().runBifurcation();
    expect(refusal()).toStrictEqual({ code: "analysis_selection_sweep_param_blank", text: "Choose a parameter in Sweep X to run a bifurcation sweep." });
    expect(jobs()).toStrictEqual([]);
  }, 60_000);

  it("refuses a 2-D sweep for each axis left unchosen, in that axis's words", async () => {
    await get().runHeatmap();
    expect(refusal()).toStrictEqual({ code: "analysis_selection_heatmap_param_x_blank", text: "Choose parameters in Sweep X and Sweep Y to run a 2-D sweep." });
    const swept = Object.entries(get().modelParams).find(([, value]) => typeof value === "number" && Number.isFinite(value) && value !== 0);
    if (swept === undefined) throw new Error(`${MODEL} has no non-zero parameter to sweep.`);
    get().setSweepParam(swept[0]);
    await get().runHeatmap();
    expect(refusal()).toStrictEqual({ code: "analysis_selection_heatmap_param_y_blank", text: "Choose a second parameter in Sweep Y to run a 2-D sweep." });
    expect(jobs()).toStrictEqual([]);
  }, 60_000);
});
