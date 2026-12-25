// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Synthesis request currency through public store actions
// @vitest-environment happy-dom

import { request as httpRequest } from "node:http";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";
import { fetchModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_BUSY_REFUSAL } from "../studioAnalysisState";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { useStudioStore } from "./studio";

/*
 * Every synthesis, job receipt and job list here is the candidate service's own. Answers are
 * held unchanged until the case lets them through; a failure is a real refused connection to a
 * stopped service. Which job a run created is read from the service's own job list, asked
 * directly: the page's answers are never read in flight, because a copy of an answer's body
 * taken there can empty the page's own. Yosys and nextpnr must be installed.
 */
const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const actions = ["runSynthesis", "runMultiTargetSynthesis"] as const;
type Action = typeof actions[number];
const ROUTE = { runSynthesis: "/api/synth/run", runMultiTargetSynthesis: "/api/synth/multi-target" } as const;
const FIELD = { runSynthesis: "synthResult", runMultiTargetSynthesis: "multiTargetResult" } as const;
const JOB_FIELD = { runSynthesis: "latestSynthesisJobId", runMultiTargetSynthesis: "latestMultiTargetSynthesisJobId" } as const;
const REFRESH = new Set(["/api/studio/operator/status", "/api/studio/jobs"]);
const ODE_EQUATIONS = ["dv/dt = -v"];
let server: CandidateTestServer | undefined;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";
/** The service's own export handles from one real run of each kind, as the store held them. */
let handles: { latestSynthesisJobId: string | null; latestMultiTargetSynthesisJobId: string | null } = {
  latestSynthesisJobId: null, latestMultiTargetSynthesisJobId: null,
};
/** Every request the page starts, recorded as it leaves. */
const departures: { method: string; path: string }[] = [];
let departureGate: ((method: string, path: string) => boolean) | null = null;
let answerGate: ((method: string, path: string) => boolean) | null = null;
let held = 0;
const releases: (() => void)[] = [];

/** Whether a JSON value is an object with named fields. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Parse a body as JSON, or give `null` when it is not JSON. */
function parseJson(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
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

/** Release every held request and answer. */
function release(): void {
  departureGate = null; answerGate = null;
  for (const open of releases.splice(0)) open();
}

/** Arm a hold before the action starts; returns the count of exchanges held so far. */
function arm(at: "departure" | "answer", match: (method: string, path: string) => boolean): number {
  if (at === "departure") departureGate = match; else answerGate = match;
  return held;
}

/** The job id in an answer's own receipt. */
function receiptJob(body: Record<string, unknown>): string {
  const receipt = body.studio_job_receipt;
  if (!isRecord(receipt) || typeof receipt.job_id !== "string") throw new Error("The answer has no receipt");
  return receipt.job_id;
}

/** Compile the ODE through the live service, so synthesis has the service's own RTL. */
async function compileOde(): Promise<void> {
  useStudioStore.setState({ sourceMode: "ode", equations: ODE_EQUATIONS, synthTarget: "ice40" });
  await get().runCompile();
  expect(get().error).toBeNull();
  expect(get().verilogSrc).toMatch(/\bmodule\b/);
}

/** Call the service directly, outside the page, and read its JSON answer. */
async function callService(origin: string, method: "GET" | "POST", path: string, payload?: unknown): Promise<Record<string, unknown>> {
  const body = payload === undefined ? "" : JSON.stringify(payload);
  const text = await new Promise<string>((resolve, reject) => {
    const outgoing = httpRequest(`${origin}${path}`, {
      method, headers: { "content-type": "application/json", "content-length": Buffer.byteLength(body), "sec-fetch-site": "same-origin" },
    }, (incoming) => {
      let data = ""; incoming.setEncoding("utf8");
      incoming.on("data", (chunk: string) => { data += chunk; });
      incoming.on("end", () => { resolve(data); });
    });
    outgoing.once("error", reject);
    outgoing.end(body);
  });
  const answer = parseJson(text);
  if (!isRecord(answer)) throw new Error(`${method} ${path} gave no JSON object: ${text.slice(0, 200)}`);
  return answer;
}

/** Submit one synthesis straight to the service, as another user would: a real foreign job. */
async function foreignSynthesis(origin: string, verilog: string): Promise<string> {
  return receiptJob(await callService(origin, "POST", "/api/synth/run", { verilog, target: "ice40" }));
}

/** One job as the service's own job list reports it. */
interface ServiceJob { job_id: string; owner: string; created_at_utc: string }

/** The service's own job list, asked directly (it lists the oldest 100, so a case reads it on a fresh service). */
async function serviceJobs(origin: string): Promise<ServiceJob[]> {
  const jobs = (await callService(origin, "GET", "/api/studio/jobs")).jobs;
  if (!Array.isArray(jobs)) throw new Error("The job list has no jobs");
  return jobs.filter(isRecord).map((job) => ({
    job_id: String(job.job_id), owner: String(job.owner), created_at_utc: String(job.created_at_utc),
  }));
}

/** The jobs the service lists now that it did not list before. */
async function jobsSince(origin: string, before: ServiceJob[]): Promise<ServiceJob[]> {
  const known = new Set(before.map((job) => job.job_id));
  return (await serviceJobs(origin)).filter((job) => !known.has(job.job_id));
}

/** Run a case against a service of its own, so its job list holds only the case's jobs. */
async function onFreshService(body: (origin: string) => Promise<void>): Promise<void> {
  const fresh = await startCandidateTestServer();
  try {
    dom.happyDOM.setURL(fresh.origin);
    await body(fresh.origin);
    await settle();
  } finally {
    dom.happyDOM.setURL(server?.origin ?? "");
    await fresh.stop();
  }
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
      const path = new URL(request.url).pathname;
      if (!answerGate?.(request.method, path)) return;
      held += 1;
      await new Promise<void>((open) => { releases.push(open); });
    },
  };
  // One real run of each kind supplies the export handles the refused-request case withdraws.
  await compileOde();
  // Each run withdraws both handles when it starts, so each is kept as its own run left it.
  await get().runSynthesis();
  expect(get().error).toBeNull();
  const single = get().latestSynthesisJobId;
  await get().runMultiTargetSynthesis();
  expect(get().error).toBeNull();
  expect(single).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(get().latestMultiTargetSynthesisJobId).toMatch(/^sj_[0-9a-f]{16}$/);
  handles = { latestSynthesisJobId: single, latestMultiTargetSynthesisJobId: get().latestMultiTargetSynthesisJobId };
  useStudioStore.setState(initial, true);
}, 600_000);

beforeEach(() => {
  departures.length = 0; held = 0; departureGate = null; answerGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
});

afterEach(async () => {
  release();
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

it.each(actions)("%s withdraws old success during rerun and failure", async (action) => {
  await compileOde();
  await get()[action]();
  expect(get()[FIELD[action]]).not.toBeNull();
  useStudioStore.setState({ withdrawnRuns: ["synth", "verilog"] });
  dom.happyDOM.setURL(stoppedOrigin);
  const run = get()[action]();
  const during = get()[FIELD[action]];
  await run;
  expect(during).toBeNull();
  expect(get()[FIELD[action]]).toBeNull();
  expect(get().error).not.toBeNull();
  expect(get().withdrawnRuns).toEqual(["verilog"]);
}, 360_000);

it.each(actions)("%s rejects old success after source invalidation", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  get().setSourceMode("model");
  release(); await run;
  expect(get().synthResult).toBeNull();
  expect(get().multiTargetResult).toBeNull();
  expect(get().isSimulating).toBe(false);
}, 360_000);

it.each(actions)("%s rejects old failure after target change", async (action) => {
  await compileOde();
  dom.happyDOM.setURL(stoppedOrigin);
  const armed = arm("departure", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  get().setSynthTarget("ecp5");
  release(); await run;
  expect(get()).toMatchObject({ error: null, isSimulating: false, withdrawnRuns: ["synth"] });
}, 360_000);

it.each(actions)("%s drops its answer when the target is chosen away and back during the run", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  // The name ends where it began, but the reader chose it afresh, so the run no longer answers it.
  get().setSynthTarget("ecp5");
  get().setSynthTarget("ice40");
  expect(get().synthTarget).toBe("ice40");
  release(); await run;
  expect(get().synthResult).toBeNull();
  expect(get().multiTargetResult).toBeNull();
  expect(get().latestSynthesisJobId).toBeNull();
  expect(get().latestMultiTargetSynthesisJobId).toBeNull();
  expect(get()).toMatchObject({ isSimulating: false, withdrawnRuns: ["synth"] });
}, 360_000);

it.each(actions)("%s drops a refused run's failure when the target is chosen away and back during it", async (action) => {
  await compileOde();
  dom.happyDOM.setURL(stoppedOrigin);
  const armed = arm("departure", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  get().setSynthTarget("ecp5");
  get().setSynthTarget("ice40");
  release(); await run;
  expect(get().error).toBeNull();
  expect(get().isSimulating).toBe(false);
}, 360_000);

it.each(actions)("%s ends with the seal refusal when its target becomes unsealable during the run", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  // A lone surrogate has no UTF-8 form, so the run's current inputs can no longer be sealed.
  get().setSynthTarget(String.fromCharCode(0xd800));
  release();
  await expect(run).resolves.toBeUndefined();
  expect(get().error).toBe("A sealable string must not contain an unpaired surrogate.");
  expect(get().synthResult).toBeNull();
  expect(get().multiTargetResult).toBeNull();
  expect(get().isSimulating).toBe(false);
}, 360_000);

it.each(actions)("%s remains owned during operator refresh", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "GET" && REFRESH.has(path));
  const run = get()[action]();
  await until(() => held >= armed + 2);
  expect(get().isSimulating).toBe(true);
  get().setSynthTarget("ecp5");
  release(); await run;
  expect(get().synthResult).toBeNull();
  expect(get().multiTargetResult).toBeNull();
  expect(get().latestSynthesisJobId).toBeNull();
  expect(get().latestMultiTargetSynthesisJobId).toBeNull();
  expect(get().isSimulating).toBe(false);
}, 360_000);

it.each(actions)("%s preserves currency across an unrelated simulation duration change", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  get().setDuration(300);
  release(); await run;
  expect(get()[FIELD[action]]).not.toBeNull();
  expect(get()[JOB_FIELD[action]]).toMatch(/^sj_[0-9a-f]{16}$/);
}, 360_000);

it.each(actions)("%s refuses a second run while the first holds the Studio", async (action) => {
  await compileOde();
  const armed = arm("answer", (method, path) => method === "POST" && path === ROUTE[action]);
  const run = get()[action]();
  await until(() => held > armed);
  // The refusal is decided before the second call awaits anything, so it is read at once.
  const second = get()[action]();
  expect(get().error).toBe(STUDIO_BUSY_REFUSAL);
  expect(get().isSimulating).toBe(true);
  await second;
  expect(departures.filter((item) => item.method === "POST" && item.path === ROUTE[action])).toHaveLength(1);
  release(); await run;
  expect(get().isSimulating).toBe(false);
}, 360_000);

it("withdraws both export handles before a refused request", async () => {
  // A fresh ODE workspace has no compiled RTL yet; the handles are the service's own from earlier runs.
  useStudioStore.setState({ sourceMode: "ode", ...handles });
  expect(get().verilogSrc).toBe("");
  await get().runSynthesis();
  expect(departures.filter((item) => item.method === "POST")).toEqual([]);
  expect(get().latestSynthesisJobId).toBeNull();
  expect(get().latestMultiTargetSynthesisJobId).toBeNull();
  expect(get().error).toBe("Generate Verilog first");
}, 60_000);

it.each(actions)("%s exports its receipt job despite a newer foreign job", async (action: Action) => {
  await onFreshService(async (origin) => {
    await compileOde();
    const before = await serviceJobs(origin);
    // The refresh is held before it leaves, so the job list the page then reads includes the foreign job.
    const armed = arm("departure", (method, path) => method === "GET" && REFRESH.has(path));
    const run = get()[action]();
    await until(() => held >= armed + 2);
    const foreign = await foreignSynthesis(origin, get().verilogSrc);
    release(); await run;
    const created = await jobsSince(origin, before);
    expect(created.map((job) => job.owner)).toEqual(["studio-synthesis", "studio-synthesis"]);
    const own = created.find((job) => job.job_id !== foreign);
    const theirs = created.find((job) => job.job_id === foreign);
    expect(Date.parse(theirs?.created_at_utc ?? "")).toBeGreaterThan(Date.parse(own?.created_at_utc ?? ""));
    expect(get()[JOB_FIELD[action]]).toBe(own?.job_id);
    expect(get()[JOB_FIELD[action]]).not.toBe(foreign);
  });
}, 480_000);

it("exports the job the terminal synthesis created despite a newer foreign job", async () => {
  await onFreshService(async (origin) => {
    const detail = await fetchModelDetail("PerfectIntegratorNeuron");
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt,
      current: 0.5, synthTarget: "ice40" });
    await get().runCompile();
    await get().runCosim();
    const before = await serviceJobs(origin);
    const armed = arm("departure", (method, path) => method === "GET" && REFRESH.has(path));
    const run = get().runSynthesis();
    await until(() => held >= armed + 2);
    const foreign = await foreignSynthesis(origin, get().verilogSrc);
    release(); await run;
    expect(get().error).toBeNull();
    expect(departures.filter((item) => item.method === "POST").map((item) => item.path)).toContain("/api/synth/terminal");
    const created = await jobsSince(origin, before);
    expect(created.map((job) => job.owner)).toEqual(["studio-synthesis-terminal", "studio-synthesis"]);
    expect(created[1]?.job_id).toBe(foreign);
    expect(get().latestSynthesisJobId).toBe(created[0]?.job_id);
  });
}, 480_000);
