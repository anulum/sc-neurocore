// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — When the Studio refuses to route or synthesise, and how it estimates and checks tools, with the live Studio service
// @vitest-environment happy-dom

import { request as httpRequest } from "node:http";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { fetchModelDetail, fetchSynthEstimate } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { useStudioStore } from "./studio";

/*
 * Every compile, co-simulation, synthesis, IR, estimate and tool report here is the candidate
 * service's own. A failure is a real refused connection to a stopped service. What the page sends
 * is read from its departing requests; what the service answers is asked of it directly, never
 * read from the page's answers in flight. Yosys and nextpnr must be installed.
 */
const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const ODE_EQUATIONS = ["dv/dt = -v"];
const MODEL = "PerfectIntegratorNeuron";
let server: CandidateTestServer | undefined;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";
/** The model compiled and co-simulated bit-exactly through the live service, as the store held it. */
let routable: Partial<ReturnType<typeof get>> = {};
/** Every request the page starts, recorded as it leaves, with the body it carries. */
const departures: { method: string; path: string; body: string | null }[] = [];

/** Whether a JSON value is an object with named fields. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Wait, in real time, for a condition the live exchange settles. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + 240_000;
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

/** The synthesis requests the page sent. */
function synthesisDepartures(): string[] {
  return departures.filter((item) => item.path.startsWith("/api/synth/") && item.method === "POST").map((item) => item.path);
}

/** Ask the service directly, outside the page, and read its JSON answer. */
async function callService(method: "GET" | "POST", path: string, payload?: unknown): Promise<Record<string, unknown>> {
  const body = payload === undefined ? "" : JSON.stringify(payload);
  const text = await new Promise<string>((resolve, reject) => {
    const outgoing = httpRequest(`${server?.origin ?? ""}${path}`, {
      method, headers: { "content-type": "application/json", "content-length": Buffer.byteLength(body), "sec-fetch-site": "same-origin" },
    }, (incoming) => {
      let data = ""; incoming.setEncoding("utf8");
      incoming.on("data", (chunk: string) => { data += chunk; });
      incoming.on("end", () => { resolve(data); });
    });
    outgoing.once("error", reject);
    outgoing.end(body);
  });
  const answer: unknown = JSON.parse(text);
  if (!isRecord(answer)) throw new Error(`${method} ${path} gave no JSON object: ${text.slice(0, 200)}`);
  return answer;
}

/** Compile the ODE through the live service, so synthesis has the service's own RTL. */
async function compileOde(): Promise<void> {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS, synthTarget: "ice40" });
  await get().runCompile();
  expect(get().error).toBeNull();
  expect(get().verilogSrc).toMatch(/\bmodule\b/);
}

/** Build the ODE's IR through the live service and count its operations as the estimate does. */
async function buildOdeIr(): Promise<number> {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS });
  await get().runBuildIR();
  expect(get().error).toBeNull();
  const operations = get().irText.split("\n").filter((line) => line.trim().startsWith("%")).length;
  expect(operations).toBeGreaterThan(0);
  return operations;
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
      departures.push({ method: request.method, path: new URL(request.url).pathname,
        body: request.method === "POST" ? await request.clone().text() : null });
    },
  };
  // One real compile and bit-exact co-simulation of a catalogue model, kept as the store held it.
  const detail = await fetchModelDetail(MODEL);
  useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
    modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt,
    current: 0.5, synthTarget: "ice40" });
  await get().runCompile();
  await get().runCosim();
  expect(get().error).toBeNull();
  expect(get().cosimResult?.bit_exact).toBe(true);
  const { sourceMode, selectedModelName, modelDetail, modelParams, modelIntegrator, modelQFormat, dt, current,
    verilogSrc, compileTraceability, compiledRtlReplay, cosimResult } = get();
  routable = { sourceMode, selectedModelName, modelDetail, modelParams, modelIntegrator, modelQFormat, dt, current,
    verilogSrc, compileTraceability, compiledRtlReplay, cosimResult };
  useStudioStore.setState(initial, true);
}, 600_000);

beforeEach(() => {
  departures.length = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
});

afterEach(async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 240_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

describe("choosing a synthesis target", () => {
  // Building IR and compiling each start by voiding the other's results, so an estimate and a
  // synthesis are never held together; each is voided by a new target on its own.
  it("voids the earlier target's estimate", async () => {
    await buildOdeIr();
    await get().runSynthEstimate();
    expect(get().error).toBeNull();
    expect(get().synthEstimate).not.toBeNull();
    get().setSynthTarget("ecp5");
    expect(get()).toMatchObject({ synthTarget: "ecp5", synthEstimate: null });
  }, 240_000);

  it("voids the earlier target's synthesis and its job handle", async () => {
    await compileOde();
    await get().runSynthesis();
    expect(get().error).toBeNull();
    expect(get().synthResult).not.toBeNull();
    expect(get().latestSynthesisJobId).toMatch(/^sj_[0-9a-f]{16}$/);
    get().setSynthTarget("ecp5");
    expect(get()).toMatchObject({ synthTarget: "ecp5", synthResult: null, latestSynthesisJobId: null });
  }, 360_000);

  it("voids the earlier target's multi-target synthesis and its job handle", async () => {
    await compileOde();
    await get().runMultiTargetSynthesis();
    expect(get().error).toBeNull();
    expect(get().multiTargetResult).not.toBeNull();
    expect(get().latestMultiTargetSynthesisJobId).toMatch(/^sj_[0-9a-f]{16}$/);
    get().setSynthTarget("ecp5");
    expect(get()).toMatchObject({ synthTarget: "ecp5", multiTargetResult: null, latestMultiTargetSynthesisJobId: null });
  }, 360_000);
});

describe("routing a selected catalogue model", () => {
  it.each([
    ["compiled", { compileTraceability: null }],
    ["co-simulated", { cosimResult: null }],
  ])("is refused when the model was never %s, and nothing is sent", async (_, missing) => {
    useStudioStore.setState({ ...routable, ...missing });
    await get().runSynthesis();
    expect(get().error).toBe("Compile and bit-exact co-simulate the selected model before routing.");
    expect(get().isSimulating).toBe(false);
    expect(synthesisDepartures()).toEqual([]);
  }, 60_000);

  it("is refused for a target without a place-and-route terminal, and nothing is sent", async () => {
    useStudioStore.setState(routable);
    get().setSynthTarget("gowin");
    expect(get().cosimResult).toBe(routable.cosimResult);
    await get().runSynthesis();
    expect(get().error).toBe("Target gowin has no selected-RTL place-and-route terminal.");
    expect(get().isSimulating).toBe(false);
    expect(synthesisDepartures()).toEqual([]);
  }, 60_000);

  it("is refused for several targets at once, which only ODE equations may use", async () => {
    useStudioStore.setState(routable);
    await get().runMultiTargetSynthesis();
    expect(get().error).toBe("Selected models use the digest-bound single-target synthesis/PnR terminal.");
    expect(get().isSimulating).toBe(false);
    expect(synthesisDepartures()).toEqual([]);
  }, 60_000);
});

describe("estimating resources", () => {
  it.each([
    ["no IR was built", ""],
    ["the IR holds no operation", "module lif\n  // no operations"],
  ])("asks for a built IR when %s, and sends nothing", async (_, irText) => {
    useStudioStore.setState({ irText });
    await get().runSynthEstimate();
    expect(get().error).toBe("Build IR first to estimate resources");
    expect(departures.filter((item) => item.path === "/api/synth/estimate")).toEqual([]);
  }, 60_000);

  it("sends the IR's operation count for the chosen target and shows the service's estimate", async () => {
    const operations = await buildOdeIr();
    get().setSynthTarget("ecp5");
    await get().runSynthEstimate();
    expect(get().error).toBeNull();
    const sent = departures.filter((item) => item.path === "/api/synth/estimate").map((item) => JSON.parse(item.body ?? "null") as unknown);
    expect(sent).toEqual([{ ir_op_count: operations, target: "ecp5" }]);
    expect(get().synthEstimate).toEqual(await callService("POST", "/api/synth/estimate", { ir_op_count: operations, target: "ecp5" }));
  }, 240_000);

  it("reports the client's own message for an estimate the stopped service cannot give", async () => {
    const operations = await buildOdeIr();
    dom.happyDOM.setURL(stoppedOrigin);
    const refused = await fetchSynthEstimate(operations, get().synthTarget).then(() => null, (error: unknown) => error);
    expect(refused).toBeInstanceOf(Error);
    await get().runSynthEstimate();
    expect(get().error).toBe(refused instanceof Error ? refused.message : null);
    expect(get().synthEstimate).toBeNull();
  }, 240_000);
});

describe("checking the synthesis tools", () => {
  it("records which tools the service has, and keeps them, with the reason, when a later check cannot reach it", async () => {
    await get().checkSynthTools();
    const tools = get().toolsAvailable;
    expect(tools).toEqual(await callService("GET", "/api/synth/tools-status"));
    dom.happyDOM.setURL(stoppedOrigin);
    await get().checkSynthTools();
    expect(get().toolsAvailable).toBe(tools);
    expect(get().toolsAvailableError).toMatch(/\S/);
    expect(get().error).toBeNull();
  }, 120_000);
});
