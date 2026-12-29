// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — one analysis job from its request to the patch, on the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { initialAnalysisJobState, type AnalysisJobPhase, type AnalysisJobViewState } from "./analysisJob";
import { buildAnalysisJobRequest } from "./analysisJobRequest";
import { createAnalysisJobSession, type AnalysisJobSession } from "./analysisJobSession";
import { fetchStudioJobRecord, submitAnalysisJob } from "./api/client";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { failureText } from "./failureText";
import { jobWithoutResultText } from "./jobWithoutResult";
import { useStudioStore } from "./stores/studio";
import {
  isAnalysisJobTerminalPhase, runStudioAnalysisJob,
  type StudioAnalysisJobRunnerInput, type StudioAnalysisJobRunnerOptions,
} from "./studioAnalysisJobRunner";
import { studioAnalysisFailureState, studioAnalysisStartState } from "./studioAnalysisState";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
/** The f-I curve of the experiment the editor starts with. */
const curve: StudioAnalysisJobRunnerInput = {
  simulation: { ...useStudioStore.getState(), sourceMode: "ode" }, selection: { analysis: "fi_curve" },
};
/** The curve of an equation that has no value once the state is negative. */
const logarithm = (v: number): StudioAnalysisJobRunnerInput => ({
  ...curve, simulation: { ...curve.simulation, equations: ["dv/dt = log(v)"], odeInit: { v } },
});
/** The service admits this one, because its first step can be computed, and its job then fails. */
const failing = logarithm(0.5);
const START = studioAnalysisStartState("fi-curve");
let server: CandidateTestServer | undefined;
/** The same service with a limit of one second for a job; the curve takes longer. */
let hurried: CandidateTestServer | undefined;
/** Every request that leaves the page. */
const requests: string[] = [];
/** When each question about a job left it, and when its answer arrived. */
const asked: number[] = [];
const answered: number[] = [];
/** What a run reported, in order: its states, and its patches for the store. */
let states: AnalysisJobViewState[];
let patches: unknown[];

beforeAll(async () => {
  [server, hurried] = await Promise.all([
    startCandidateTestServer(),
    startCandidateTestServer(undefined, undefined, "host", undefined, 1), // expires: its job must run out of time
  ]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      if (request.method === "GET") asked.push(performance.now());
      return Promise.resolve();
    },
    afterAsyncResponse: ({ request }) => {
      if (request.method === "GET") answered.push(performance.now());
      return Promise.resolve();
    },
  };
});

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  requests.length = asked.length = answered.length = 0;
  states = [];
  patches = [];
});

afterEach(() => dom.happyDOM.waitUntilComplete());

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await Promise.all([server?.stop(), hurried?.stop()]);
});

/**
 * Run an analysis and record what it reports. It asks often, so that a case does not wait for the next question.
 *
 * @param input - The experiment and the analysis.
 * @param options - What the case adds.
 * @returns What the run came to.
 */
function run(input: StudioAnalysisJobRunnerInput, options: StudioAnalysisJobRunnerOptions = {}) {
  return runStudioAnalysisJob(input, {
    pollIntervalMs: 20, applyPatch: (patch) => { patches.push(patch); }, ...options,
    onState: (state) => { states.push(state); options.onState?.(state); },
  });
}

/** The phases a run went through, each named once in a row. */
const phases = () => states.map(({ phase }) => phase).filter((phase, index, all) => phase !== all[index - 1]);

/**
 * Check that a run that has ended reports nothing more and asks nothing more.
 */
async function expectSilence(): Promise<void> {
  const reported = [states.length, patches.length, requests.length];
  await new Promise((resolve) => { setTimeout(resolve, 200); });
  await dom.happyDOM.waitUntilComplete();
  expect([states.length, patches.length, requests.length]).toEqual(reported);
}

describe("runStudioAnalysisJob", () => {
  it("refuses an experiment that cannot be sent, and asks the service nothing", async () => {
    const error = "analysis_request_dt_invalid", failurePatch = studioAnalysisFailureState(error);
    expect(await run({ ...curve, simulation: { ...curve.simulation, dt: Number.NaN } })).toEqual({
      ok: false, error, stage: "request", kind: "fi_curve", state: null, startPatch: null, failurePatch,
    });
    // The refusal is the only patch: a run that never began does not show itself as begun.
    expect(patches).toEqual([failurePatch]);
    expect([states, requests]).toEqual([[], []]);
  });

  it("follows a job to its curve, and then neither reports nor asks any more", async () => {
    const running = run(curve);
    await expect.poll(() => requests[0]).toBe("POST /api/analysis/jobs");
    const outcome = await running;
    if (!outcome.ok) throw new Error(outcome.error);
    expect(outcome).toMatchObject({ kind: "fi_curve", startPatch: START, state: { phase: "completed", error: null } });
    expect(phases()[0]).toBe("idle");
    expect(phases()[1]).toBe("submitting");
    expect(phases()).toContain("running");
    expect(phases().at(-1)).toBe("completed");
    expect(states.at(-1)).toBe(outcome.state);
    // It asked as often as it was told to: by itself it waits half a second after an answer. The time the service takes
    // is not counted, and the bound cannot grow with a busy host, because from half a second on it would prove nothing.
    expect(Math.min(...asked.slice(1).map((time, i) => time - (answered[i] ?? 0)))).toBeLessThan(400);

    // What is shown is what the service keeps of the job.
    const record = await fetchStudioJobRecord(outcome.state.jobId ?? "");
    expect(record).toMatchObject({ status: "completed", kind: "analysis" });
    expect(record.result).toMatchObject({ ...outcome.state.result });
    expect(outcome.patch).toEqual({ activeTab: "fi-curve", error: null, isSimulating: false, fiResult: outcome.state.result });
    expect(patches).toEqual([START, outcome.patch]);
    expect(requests.filter((request) => request.startsWith("POST"))).toEqual(["POST /api/analysis/jobs"]);
    await expectSilence();
  });

  it.each([
    ["failed", failing, () => server], ["timed_out", curve, () => hurried],
  ] as const)("ends with the verdict of the service on a job that %s", async (verdict, input, service) => {
    dom.happyDOM.setURL(service()?.origin ?? "");
    const outcome = await run(input);
    if (outcome.ok) throw new Error("The job was expected not to complete.");
    const { jobId } = outcome.state ?? initialAnalysisJobState();
    const record = await fetchStudioJobRecord(jobId ?? "");
    expect(record.status).toBe(verdict);
    const error = verdict === "failed" ? record.error : jobWithoutResultText("The analysis", verdict);
    expect(error).toBeTruthy();
    const failurePatch = studioAnalysisFailureState(error ?? "");
    expect(outcome).toEqual({
      ok: false, error, stage: "session", kind: "fi_curve", state: states.at(-1), startPatch: START, failurePatch,
    });
    expect(outcome.state).toMatchObject({ phase: verdict, result: null });
    expect(patches).toEqual([START, failurePatch]);
    await expectSilence();
  });

  it("says why the service starts no job for a run that fails in its first step", async () => {
    const outcome = await run(logarithm(-1));
    const error = "'v' became non-finite (nan) after a euler step", failurePatch = studioAnalysisFailureState(error);
    expect(outcome).toEqual({
      ok: false, error, stage: "session", kind: "fi_curve", state: states.at(-1), startPatch: START, failurePatch,
    });
    expect(outcome.state).toMatchObject({ phase: "failed", jobId: null, result: null });
    expect(patches).toEqual([START, failurePatch]);
    expect(requests).toEqual(["POST /api/analysis/jobs"]);
  });

  it("ends when an operator cancels the job", async () => {
    const cancelled: Promise<Response>[] = [];
    const outcome = await run(curve, {
      onState: ({ jobId, phase }) => {
        if (phase !== "running" || cancelled.length > 0) return;
        cancelled.push(fetch(`/api/studio/jobs/${jobId ?? ""}/cancel`, {
          method: "POST", headers: { "content-type": "application/json" }, body: "{}",
        }));
      },
    });
    expect((await Promise.all(cancelled)).map(({ status }) => status)).toEqual([200]);
    const error = jobWithoutResultText("The analysis", "cancelled");
    expect(outcome).toMatchObject({ ok: false, error, stage: "session", state: { phase: "cancelled" } });
    expect(patches).toEqual([START, studioAnalysisFailureState(error)]);
  });

  it("says why when nobody answers, and does not try again", async () => {
    // Port 9 is the discard service; nothing listens to it on this host.
    dom.happyDOM.setURL("http://127.0.0.1:9");
    const built = buildAnalysisJobRequest(curve.simulation, curve.selection);
    if (!built.ok) throw new Error(built.error);
    const reason = await submitAnalysisJob(built.value).then(() => "", failureText);
    expect(reason).not.toBe("");
    requests.length = 0;
    const outcome = await run(curve);
    expect(outcome).toMatchObject({ ok: false, error: reason, stage: "session", state: { phase: "failed", jobId: null } });
    expect(phases()).toEqual(["idle", "submitting", "failed"]);
    expect(patches).toEqual([START, studioAnalysisFailureState(reason)]);
    expect(requests).toEqual(["POST /api/analysis/jobs"]);
    await expectSilence();
  });

  it("ends at once for a caller whose own way to submit refuses before it asks anybody", async () => {
    // Not a stand-in for the service, which cannot answer within the same turn of the page: this is a
    // caller's own `api`, the documented option, that refuses by itself.
    const outcome = await run(curve, {
      api: { submit: () => { throw new Error("Signed out."); }, fetchJob: fetchStudioJobRecord },
    });
    expect(outcome).toMatchObject({ ok: false, error: "Signed out.", stage: "session", state: { phase: "failed" } });
    expect(patches).toEqual([START, studioAnalysisFailureState("Signed out.")]);
    expect(requests).toEqual([]);
  });

  it("reports its own job and no other, also to an observer that starts the next one at its end", async () => {
    const refused = logarithm(-1), built = buildAnalysisJobRequest(refused.simulation, refused.selection);
    if (!built.ok) throw new Error(built.error);
    let session: AnalysisJobSession | undefined;
    const outcome = await run(refused, {
      createSession: (options) => (session = createAnalysisJobSession(options)),
      onState: ({ phase }) => { if (phase === "failed") void session?.startJob(built.value); },
    });
    expect(session?.getState().phase).toBe("submitting");
    expect(phases()).toEqual(["idle", "submitting", "failed"]);
    expect(states.at(-1)).toBe(outcome.state);
    await expectSilence();
  });

  // Both answers below are the service's own; what a caller that is shown them writes into them is then judged again.
  it("shows no result that an observer has turned into another analysis", async () => {
    const outcome = await run(curve, {
      onState: ({ result }) => { if (result !== null) Object.assign(result.analysis_metadata, { analysis_type: "heatmap" }); },
    });
    const error = "analysis_result_sink_kind_mismatch:fi_curve:heatmap", failurePatch = studioAnalysisFailureState(error);
    expect(outcome).toEqual({
      ok: false, error, stage: "session", kind: "fi_curve", state: states.at(-1), startPatch: START, failurePatch,
    });
    expect(outcome.state?.phase).toBe("completed");
    expect(patches).toEqual([START, failurePatch]);
  });

  it("names the phase of a failure whose reason an observer has removed", async () => {
    const outcome = await run(failing, { onState: (state) => { if (state.phase === "failed") Object.assign(state, { error: null }); } });
    expect(outcome).toMatchObject({ ok: false, error: "analysis_runner_terminal_failed" });
    expect(patches).toEqual([START, studioAnalysisFailureState("analysis_runner_terminal_failed")]);
  });

  it("needs nobody to report to", async () => {
    const outcome = await runStudioAnalysisJob(curve);
    expect(outcome).toMatchObject({ ok: true, kind: "fi_curve", patch: { activeTab: "fi-curve" } });
    expect(await runStudioAnalysisJob({ ...curve, simulation: { ...curve.simulation, dt: Number.NaN } })).toMatchObject({ ok: false, stage: "request" });
    expect(await runStudioAnalysisJob(failing)).toMatchObject({ ok: false, stage: "session" });
  });
});

it.each<[AnalysisJobPhase, boolean]>([
  ["idle", false], ["submitting", false], ["pending", false], ["running", false],
  // The service cannot tell yet what became of the job, so it is asked again.
  ["unknown", false],
  ["completed", true], ["failed", true], ["cancelled", true], ["timed_out", true],
  ["interrupted", true], ["malformed", true],
])("a job that is %s: stopped %s", (phase, stopped) => {
  expect(isAnalysisJobTerminalPhase(phase)).toBe(stopped);
});
