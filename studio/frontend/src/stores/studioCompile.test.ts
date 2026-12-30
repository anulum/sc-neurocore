// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Compile transport ownership through public actions
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";
import { fetchModelDetail, type ModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { STUDIO_BUSY_REFUSAL } from "../studioAnalysisState";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { useStudioStore } from "./studio";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const actions = ["runCompile", "runCosim"] as const;
/** The service routes each model action posts to. */
const ROUTE = { runCompile: "/api/models/compile", runCosim: "/api/models/cosim" } as const;
/** The model and settings the live catalogue compiles, co-simulates bit-exactly and routes on iCE40. */
const MODEL = "PerfectIntegratorNeuron";
const ODE_EQUATIONS = ["dv/dt = -v"];
type Synthesis = Pick<ReturnType<typeof get>, "synthResult" | "latestSynthesisJobId">;
let server: CandidateTestServer | undefined;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";
let detail: ModelDetail;
/** The service's own model synthesis, with its place-and-route terminal, captured as the store held it. */
let modelSynthesis: Synthesis;
/** The service's own ODE synthesis, captured as the store held it. */
let odeSynthesis: Synthesis;
/** Every request the page starts, recorded as it leaves. */
const departures: { method: string; path: string }[] = [];
/** Requests to hold before they leave, and answers to hold before the page reads them; both are released unchanged. */
let departureGate: ((method: string, path: string) => boolean) | null = null;
let answerGate: ((method: string, path: string) => boolean) | null = null;
let held = 0;
const releases: (() => void)[] = [];

/** Select the catalogue model with the settings its live co-simulation and routing need. */
function selectModel(): void {
  useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
    modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt,
    current: 0.5, synthTarget: "ice40" });
}

/** Wait, in real time, for a condition the live exchange settles. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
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

/**
 * Arm a hold on the matching request at departure, or on its answer, before the action starts.
 *
 * @returns The count of held exchanges before this one, for waiting until it is held.
 */
function arm(at: "departure" | "answer", path: string): number {
  const gate = (method: string, route: string): boolean => method === "POST" && route === path;
  if (at === "departure") departureGate = gate; else answerGate = gate;
  return held;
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
  detail = await fetchModelDetail(MODEL);
  // One real synthesis of each kind; Yosys and nextpnr must be installed, and a missing tool fails here.
  selectModel();
  await get().runCompile();
  await get().runCosim();
  await get().runSynthesis();
  expect(get().error).toBeNull();
  expect(get().synthResult?.success).toBe(true);
  expect(get().synthResult?.silicon_terminal?.success).toBe(true);
  expect(get().latestSynthesisJobId).toMatch(/^sj_[0-9a-f]{16}$/);
  modelSynthesis = { synthResult: get().synthResult, latestSynthesisJobId: get().latestSynthesisJobId };
  useStudioStore.setState(initial, true);
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS });
  await get().runCompile();
  await get().runSynthesis();
  expect(get().error).toBeNull();
  expect(get().synthResult?.success).toBe(true);
  expect(get().latestSynthesisJobId).toMatch(/^sj_[0-9a-f]{16}$/);
  odeSynthesis = { synthResult: get().synthResult, latestSynthesisJobId: get().latestSynthesisJobId };
  useStudioStore.setState(initial, true);
});

beforeEach(() => {
  departures.length = 0; held = 0; departureGate = null; answerGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
  selectModel();
});

afterEach(async () => {
  release();
  dom.happyDOM.setURL(server?.origin ?? "");
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

it.each(actions)("%s discards the earlier circuit when its function setting changes in flight", async (action) => {
  get().setModelFunctionLowering("v2");
  const armed = arm("answer", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  get().setModelFunctionLowering("lut-v1");
  release();
  await pending;
  expect(get()).toMatchObject({
    error: null, isSimulating: false, withdrawnRuns: ["verilog"],
    compileTraceability: null, cosimResult: null, compiledNumericContract: null, verilogSrc: "",
  });
  await get()[action]();
  expect(get().error).toBeNull();
  if (action === "runCompile") {
    expect(get().compiledNumericContract?.function_lowering).toBe("lut-v1");
  } else {
    expect(get().cosimResult).toMatchObject({ bit_exact: true, configuration: { function_lowering: "lut-v1" } });
  }
});

it.each(actions)("%s drops an obsolete success", async (action) => {
  const armed = arm("answer", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  get().setModelQFormat("Q16.16");
  release(); await pending;
  expect(get().compileTraceability).toBeNull();
  expect(get().cosimResult).toBeNull();
  expect(get()).toMatchObject({ isSimulating: false, withdrawnRuns: ["verilog"] });
});

it.each(actions)("%s drops an obsolete failure", async (action) => {
  dom.happyDOM.setURL(stoppedOrigin);
  const armed = arm("departure", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  get().setModelQFormat("Q16.16");
  release(); await pending;
  expect(get()).toMatchObject({ error: null, isSimulating: false, withdrawnRuns: ["verilog"] });
});

it.each(actions)("%s withdraws previous success while rerunning and after failure", async (action) => {
  await get()[action]();
  const field = action === "runCompile" ? "compileTraceability" : "cosimResult";
  expect(get()[field]).not.toBeNull();
  useStudioStore.setState({ withdrawnRuns: ["synth", "verilog"] });
  dom.happyDOM.setURL(stoppedOrigin);
  const pending = get()[action]();
  const during = get()[field];
  await pending;
  expect(during).toBeNull();
  expect(get()[field]).toBeNull();
  expect(get().error).not.toBeNull();
  expect(get().withdrawnRuns).toEqual(["synth"]);
});

it.each([false, true])("ODE compile rejects obsolete outcomes, failure=%s", async (fail) => {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS });
  if (fail) dom.happyDOM.setURL(stoppedOrigin);
  const armed = arm(fail ? "departure" : "answer", "/api/compile");
  const pending = get().runCompile();
  await until(() => held > armed);
  useStudioStore.setState({ equations: ["dv/dt = v"] });
  release(); await pending;
  expect(get().compileTraceability).toBeNull();
  expect(get().error).toBeNull();
});

it("accepts ODE compilation despite unrelated duration changes", async () => {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS });
  const armed = arm("answer", "/api/compile");
  const pending = get().runCompile();
  await until(() => held > armed);
  useStudioStore.setState({ duration: 500 });
  release(); await pending;
  expect(get().compileTraceability).not.toBeNull();
  expect(get().verilogSrc).toMatch(/\bmodule\b/);
});

it.each(actions)("%s respects its actual current dependency", async (action) => {
  const armed = arm("answer", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  useStudioStore.setState({ current: 99 });
  release(); await pending;
  if (action === "runCompile") expect(get().compileTraceability).not.toBeNull();
  else expect(get().cosimResult).toBeNull();
});

it.each(actions)("%s reports invalid changed configuration and releases busy state", async (action) => {
  const armed = arm("answer", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  useStudioStore.setState({ modelQFormat: "invalid" });
  release(); await pending;
  expect(get().error).toContain("not offered");
  expect(get().isSimulating).toBe(false);
});

it.each(actions)("%s refuses a second run while the first holds the Studio", async (action) => {
  const armed = arm("answer", ROUTE[action]);
  const pending = get()[action]();
  await until(() => held > armed);
  await get()[action]();
  expect(get().error).toBe(STUDIO_BUSY_REFUSAL);
  expect(get().isSimulating).toBe(true);
  expect(departures.filter((item) => item.method === "POST" && item.path === ROUTE[action])).toHaveLength(1);
  release(); await pending;
  expect(get().isSimulating).toBe(false);
});

it("emits no SystemVerilog for a graph built from equations that have since changed", async () => {
  useStudioStore.setState({ sourceMode: "ode" });
  const changed = get().equations.join("\n") === "dv/dt = -v" ? ["dv/dt = -2 * v"] : ["dv/dt = -v"];
  const armed = arm("answer", "/api/ir/build");
  const pending = get().runEmitSV();
  await until(() => held > armed);
  useStudioStore.setState({ equations: changed });
  const before = departures.length;
  release(); await pending;
  expect(departures.slice(before).filter((item) => item.path === "/api/ir/emit-sv")).toEqual([]);
  expect(get().isSimulating).toBe(false);
});

it("reports the current-input refusal when a graph check fails after the equations changed", async () => {
  useStudioStore.setState({ sourceMode: "ode" });
  await get().runBuildIR();
  expect(get().error).toBeNull();
  expect(get().irText).not.toBe("");
  const changed = get().equations.join("\n") === "dv/dt = -v" ? ["dv/dt = -2 * v"] : ["dv/dt = -v"];
  dom.happyDOM.setURL(stoppedOrigin);
  const armed = arm("departure", "/api/ir/verify");
  const pending = get().runVerifyIR();
  await until(() => held > armed);
  useStudioStore.setState({ equations: changed });
  release(); await pending;
  expect(get().error).toBe("Build IR for the current equation inputs before inspecting it.");
  expect(get().isSimulating).toBe(false);
});

it("compiles typed equations with the initial state of each", async () => {
  const equations = ["dv/dt = -v + w + I", "dw/dt = -w"];
  useStudioStore.setState({ sourceMode: "ode", equations, odeInit: { v: 2, w: 3 } });
  await get().runCompile();
  expect(get().error).toBeNull();
  expect(departures.filter((item) => item.method === "POST")).toEqual([{ method: "POST", path: "/api/compile" }]);
  // The service names the source it compiled.
  expect(get().compileTraceability?.source_payload).toMatchObject({ equations, init: { v: 2, w: 3 } });
  expect(get().verilogSrc).toContain("module sc_");
});

it("refuses unsupported parity without an HTTP call", async () => {
  useStudioStore.setState({ sourceMode: "ode" });
  await get().runCosim();
  expect(departures.filter((item) => item.method === "POST")).toEqual([]);
  expect(get().error).toContain("requires catalogue model");
});

it.each(["rerun", "success", "current"] as const)("withdraws model synthesis qualification on parity %s", async (change) => {
  await get().runCompile();
  const oldTrace = get().compileTraceability;
  const verilog = get().verilogSrc;
  expect(oldTrace).not.toBeNull();
  useStudioStore.setState(modelSynthesis);
  if (change === "rerun") dom.happyDOM.setURL(stoppedOrigin);
  const pending = change !== "current" ? get().runCosim() : Promise.resolve();
  if (change === "current") get().setCurrent(99);
  const during = get();
  await pending;
  expect(studioGuidedFlowInputs(during, { trainingSkipped: false, evidenceExportSatisfied: false }).synthesisComplete).toBe(false);
  expect(get().latestSynthesisJobId).toBeNull();
  expect(get().synthResult).toBeNull();
  expect(get().compileTraceability).toBe(oldTrace);
  expect(get().verilogSrc).toBe(verilog);
  if (change === "success") expect(get().cosimResult?.bit_exact).toBe(true);
});

it("preserves ODE synthesis when only simulation current changes", () => {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS, ...odeSynthesis });
  get().setCurrent(99);
  expect(get().synthResult).toBe(odeSynthesis.synthResult);
  expect(get().latestSynthesisJobId).toBe(odeSynthesis.latestSynthesisJobId);
});

it("withdraws compiled output immediately when resetting model defaults", async () => {
  useStudioStore.setState({ modelParams: { v_threshold: 2 }, dt: 0.5 });
  await get().runCompile();
  expect(get().compileTraceability).not.toBeNull();
  dom.happyDOM.setURL(stoppedOrigin);
  const before = departures.length;
  get().resetDefaults();
  const immediately = get();
  await settle();
  const defaults = new Map([...detail.params, ...detail.state_vars].map((field) => [field.name, field.default]));
  expect(immediately.modelParams.v_threshold).toBe(defaults.get("v_threshold"));
  expect(Object.entries(immediately.modelParams).every(([name, value]) => defaults.get(name) === value)).toBe(true);
  expect(immediately.dt).toBe(detail.dt);
  expect(immediately.compileTraceability).toBeNull();
  expect(immediately.verilogSrc).toBe("");
  expect(get().error).toBeTruthy();
  expect(get().compileTraceability).toBeNull();
  expect(departures.slice(before).filter((item) => item.method === "POST")).toHaveLength(1);
});
