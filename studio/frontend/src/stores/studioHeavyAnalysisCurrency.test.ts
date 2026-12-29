// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis job completion belongs to a successful current run, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { selectStudioHeatmapPoint } from "../studioHeatmapSelection";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The live service can compute the first step of this equation, so it admits an analysis, whose job then fails. */
const FAILING = { equation: "dv/dt = log(v)", v: 0.5 };
/** The store's refusal code for a Sweep X parameter the current source does not have; the page words it for the reader. */
const STALE_SWEEP = "analysis_selection_sweep_param_missing";
let server: CandidateTestServer | undefined;
/** The same service with a one-second deadline for its own jobs; an analysis takes several seconds. */
let hurried: CandidateTestServer | undefined;

/** Each analysis job the page submits, recorded as it leaves. */
const submitted: string[] = [];
/** The job the page last asked about. */
let lastJob = "";
/** Holds the live answer to the next job submission until the test lets it through; the answer is never changed. */
let admissionGate: { arrived: () => void; gate: Promise<void> } | null = null;
/** Lets every held answer through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  hurried = await startCandidateTestServer(undefined, undefined, "host", undefined, 1);
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      const path = new URL(request.url).pathname;
      if (request.method === "POST" && path === "/api/analysis/jobs") submitted.push(path);
      const job = /^\/api\/analysis\/jobs\/([^/]+)$/.exec(path);
      if (request.method === "GET" && job !== null) lastJob = job[1] ?? "";
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      const held = admissionGate;
      if (held === null || new URL(request.url).pathname !== "/api/analysis/jobs") return;
      admissionGate = null;
      held.arrived();
      await held.gate;
    },
  };
});

beforeEach(async () => {
  submitted.length = 0;
  lastJob = "";
  dom.happyDOM.setURL(server?.origin ?? "");
  get().setSourceMode("ode");
  await settle();
});

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  admissionGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
  // Also after a case whose work does not settle: the next one begins with a store of its own.
  try {
    await settle();
    await dom.happyDOM.waitUntilComplete();
  } finally {
    useStudioStore.setState(initial, true);
  }
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await hurried?.stop();
  await server?.stop();
});

/** Read the same completion projection as the running application. */
function complete(): boolean {
  return studioGuidedFlowInputs(get(), { evidenceExportSatisfied: false, trainingSkipped: false }).analysisComplete;
}

/** Let a run that a change scheduled start, then wait until the Studio is idle again. */
async function settle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 50 }).toBe(false);
}

/**
 * Hold the live answer to the next job submission.
 *
 * @returns When the answer has arrived, and its release.
 */
function holdAdmission() {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  admissionGate = { arrived, gate };
  return { reached, release };
}

/**
 * Read the job record the service itself keeps.
 *
 * @param service - The service that ran the job.
 * @returns The record's status.
 */
async function jobStatus(service: CandidateTestServer | undefined): Promise<unknown> {
  const response = await fetch(`${service?.origin ?? ""}/api/studio/jobs/${lastJob}`);
  const record: unknown = await response.json();
  return typeof record === "object" && record !== null && "status" in record ? record.status : undefined;
}

/** Write the failing equation through the editor, as a user would. */
async function writeFailingEquation(): Promise<void> {
  get().setEquations([FAILING.equation]);
  get().setOdeInit("v", FAILING.v);
  await settle();
}

/** Put the editor's own equation and initial value back. */
async function restoreEquation(): Promise<void> {
  get().setEquations([...initial.equations]);
  get().setOdeInit("v", initial.odeInit.v ?? 0);
  await settle();
}

/**
 * Find a live template whose parameters lack the current Sweep X choice; choosing it makes that choice stale.
 *
 * @returns The template's name.
 */
async function templateWithoutSweepParameter(): Promise<string> {
  await get().loadTemplates();
  const template = get().templates.find((candidate) => !Object.hasOwn(candidate.params, get().sweepParam));
  if (template === undefined) throw new Error("Every live template has the swept parameter.");
  return template.name;
}

it.each(["failed", "cancelled", "timed_out"] as const)("does not relabel old results on a %s rerun", async (status) => {
  await get().runFICurve();
  expect(complete()).toBe(true);
  const oldResult = get().fiResult;
  if (status === "failed") await writeFailingEquation();
  if (status === "timed_out") dom.happyDOM.setURL(hurried?.origin ?? "");
  lastJob = "";
  const rerun = get().runFICurve();
  const pendingComplete = complete();
  if (status === "cancelled") {
    // An operator cancels the running job through the service's own route.
    await expect.poll(() => lastJob, { interval: 20 }).not.toBe("");
    const cancel = await fetch(`${server?.origin ?? ""}/api/studio/jobs/${lastJob}/cancel`, {
      method: "POST", headers: { "content-type": "application/json" }, body: "{}",
    });
    expect(cancel.status).toBe(200);
  }
  await rerun;
  expect(await jobStatus(status === "timed_out" ? hurried : server)).toBe(status);
  expect(get().isSimulating).toBe(false);
  expect(get().fiResult).toBe(oldResult);
  expect(pendingComplete).toBe(false);
  expect(complete()).toBe(false);
  if (status === "failed") await restoreEquation();
  dom.happyDOM.setURL(server?.origin ?? "");
  await get().runFICurve();
  expect(complete()).toBe(true);
});

it("withdraws completion on a stale sweep choice without submitting", async () => {
  get().setSweepParam("tau_m");
  get().selectTemplate(await templateWithoutSweepParameter());
  await settle();
  await get().runFICurve();
  expect(complete()).toBe(true);
  const oldResult = get().fiResult;
  submitted.length = 0;
  await get().runBifurcation();
  expect(submitted).toStrictEqual([]);
  expect(get().error).toBe(STALE_SWEEP);
  expect(get().analysisExperimentKey).toBeNull();
  expect(get().fiResult).toBe(oldResult);
  expect(complete()).toBe(false);
});

/** Settings the experiment key refuses, written through the store's own actions, and the refusal the reader sees. */
const UNSEALABLE = [
  ["an equation holding an unpaired surrogate", () => { get().setEquations([`dv/dt = -v ${String.fromCharCode(0xd800)}`]); },
    "A sealable string must not contain an unpaired surrogate."],
  ["an infinite drive current", () => { get().setCurrent(Number.POSITIVE_INFINITY); }, "Infinity is not a sealable JSON number."],
] as const;

it.each(UNSEALABLE)("reports %s and submits nothing", async (_, write, refusal) => {
  await get().runFICurve();
  expect(complete()).toBe(true);
  const oldResult = get().fiResult;
  write();
  await settle();
  submitted.length = 0;
  await expect(get().runFICurve()).resolves.toBeUndefined();
  expect(submitted).toStrictEqual([]);
  expect(get().error).toBe(refusal);
  expect(get().isSimulating).toBe(false);
  // The earlier curve stays on screen but no longer counts as this experiment's completed analysis.
  expect(get().analysisExperimentKey).toBeNull();
  expect(get().fiResult).toBe(oldResult);
});

it.each(UNSEALABLE)("ends a running analysis with the refusal of %s", async (_, write, refusal) => {
  const admitted = holdAdmission();
  const run = get().runFICurve();
  await admitted.reached;
  write();
  admitted.release();
  await expect(run).resolves.toBeUndefined();
  expect(get().error).toBe(refusal);
  expect(get().isSimulating).toBe(false);
  expect(get().analysisExperimentKey).toBeNull();
  expect(get().fiResult).toBeNull();
});

it.each(["completed", "failed"] as const)("does not land a late %s analysis on a different source", async (status) => {
  if (status === "failed") await writeFailingEquation();
  const admitted = holdAdmission();
  const run = get().runFICurve();
  await admitted.reached;
  get().setSourceMode("model");
  admitted.release();
  await run;
  expect(get().fiResult).toBeNull();
  expect(get().analysisExperimentKey).toBeNull();
  expect(get().isSimulating).toBe(false);
  expect(complete()).toBe(false);
  expect(get().error).toBeNull();
});

it("attests the heatmap itself and withdraws it on a failed rerun", async () => {
  get().setSweepParam("tau_m");
  get().setSweepParamY("C");
  await get().runHeatmap();
  expect(get().heatmapResult).not.toBeNull();
  expect(get().heatmapExperimentKey).toBe(get().analysisExperimentKey);
  expect(get().heatmapExperimentKey).not.toBeNull();
  const old = get().heatmapResult;
  await writeFailingEquation();
  lastJob = "";
  const rerun = get().runHeatmap();
  expect(get().heatmapExperimentKey).toBeNull();
  await rerun;
  expect(await jobStatus(server)).toBe("failed");
  expect(get().heatmapExperimentKey).toBeNull();
  expect(get().heatmapResult).toBe(old);
});

it("withdraws the heatmap when the next one is refused by its axes, and gives that reason at its cells", async () => {
  get().setSweepParam("tau_m");
  get().setSweepParamY("C");
  await get().runHeatmap();
  const { error, heatmapResult: map, odeParams } = get();
  if (map === null) throw new Error(`The live service returned no heatmap: ${error ?? "no reason"}`);
  get().setSweepParamY("");
  await get().runHeatmap();
  expect(get().error).toBe("analysis_selection_heatmap_param_y_blank");
  expect(submitted).toHaveLength(1);
  expect(get().heatmapResult).toBe(map);

  // With the axes set back the settings are those of the map again, so they are not the reason.
  get().setSweepParamY("C");
  await settle();
  await selectStudioHeatmapPoint(map, 0, 0, get, useStudioStore.setState);
  expect(get().error).toBe("A later run of this heatmap was refused, failed or has not finished. Run the sweep again before selecting a point.");
  expect(get().odeParams).toEqual(odeParams);
});
