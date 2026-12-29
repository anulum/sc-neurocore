// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — following an analysis and a catalogue scan on a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:net";
import { hostname } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { at } from "./arrayAt";
import { canSubmitAnalysisJob, createAnalysisJobSession, type AnalysisJobViewState } from "./analysisJob";
import {
  fetchStudioJobAtStatusRoute, fetchStudioJobs, submitAnalysisJob, submitModelScanJob, type AnalysisJobRequestBody,
} from "./api/client";
import { jobReaches, loseServer, startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { jobWithoutResultText } from "./jobWithoutResult";
import { canSubmitModelScanJob, createModelScanJobSession, type ModelScanJobViewState } from "./modelScanJob";
import { hostTime } from "./hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
/** The usual service, and one that gives its jobs a second each. */
let server: CandidateTestServer | undefined, hurried: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
/** Every request that left the page. */
const requests: string[] = [];
/** Every request whose answer is here, whether or not the page has been given it. */
const answers: string[] = [];
/** What to wait for before a request leaves, or before its answer reaches the page; nothing is changed. */
const held: { request?: Promise<void> | undefined; answer?: Promise<void> | undefined } = {};
/** Closes the sessions of a case. */
const open: (() => void)[] = [];
const POLL = 50;
const CURVE: AnalysisJobRequestBody = {
  analysis: "fi_curve", payload: { model_name: "AdExNeuron", dt: 0.1, duration: 20, i_min: 0, i_max: 50, i_steps: 3 },
};
/** A curve that keeps the service busy for as long as a case needs it. */
const LONG: AnalysisJobRequestBody = {
  analysis: "fi_curve", payload: { ...CURVE.payload, duration: 5_000, i_steps: 50 },
};

beforeAll(async () => {
  [server, hurried] = await Promise.all([
    startCandidateTestServer(), startCandidateTestServer(undefined, undefined, "host", undefined, 1),
  ]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // The requests are noted and the answers waited for; both pass as they are.
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      await held.request;
      return undefined;
    },
    afterAsyncResponse: async ({ request }) => {
      answers.push(`${request.method} ${new URL(request.url).pathname}`);
      await held.answer;
      return undefined;
    },
  };
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
});

/** Turn the page to a service. */
const turnTo = (to: CandidateTestServer | undefined) => { dom.happyDOM.setURL(to?.origin ?? ""); };

beforeEach(() => {
  turnTo(server);
  requests.length = answers.length = 0;
  held.request = held.answer = undefined;
});

afterEach(async () => {
  for (const close of open.splice(0)) close();
  await dom.happyDOM.waitUntilComplete();
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await Promise.all([server?.stop(), hurried?.stop()]);
});

/** A followed job, whichever of the two it is. */
interface Followed {
  /** Every state it was in, the newest last. */
  states: (AnalysisJobViewState | ModelScanJobViewState)[];
  start: (request?: AnalysisJobRequestBody) => Promise<void>;
  close: () => void;
  /** Whether another job may be started. */
  free: () => boolean;
  /** Whether the state holds anything of a result. */
  holdsResult: () => boolean;
}

/**
 * Open a session for a kind of job.
 *
 * @param kind - The kind.
 * @param told - What the case does with each state.
 * @returns The session as a case uses it.
 */
function follow(kind: "analysis" | "scan", told: (state: AnalysisJobViewState | ModelScanJobViewState) => void = () => undefined): Followed {
  const states: Followed["states"] = [];
  const onChange = (state: AnalysisJobViewState | ModelScanJobViewState) => { states.push(state); told(state); };
  if (kind === "analysis") {
    const session = createAnalysisJobSession({
      api: { submit: submitAnalysisJob, fetchJob: fetchStudioJobAtStatusRoute }, pollIntervalMs: POLL, onChange,
    });
    open.push(session.dispose);
    return {
      states, close: session.dispose, start: (request = CURVE) => session.startJob(request),
      free: () => canSubmitAnalysisJob(session.getState()), holdsResult: () => session.getState().result !== null,
    };
  }
  const session = createModelScanJobSession({
    api: { submit: submitModelScanJob, fetchJob: fetchStudioJobAtStatusRoute }, pollIntervalMs: POLL, onChange,
  });
  open.push(session.dispose);
  return {
    states, close: session.dispose, start: () => session.startScan(),
    free: () => canSubmitModelScanJob(session.getState()),
    holdsResult: () => session.getState().scanMetadata !== null || Object.keys(session.getState().behaviors).length > 0,
  };
}

/** Wait until the newest state has a phase. */
const reaches = (job: Followed, phase: string, reference = 120_000) =>
  expect.poll(() => job.states.at(-1)?.phase, { timeout: hostTime(reference), interval: 10 }).toBe(phase);

/** The job of the newest state. */
const id = (job: Followed) => job.states.at(-1)?.jobId ?? "";

/** End a job on the service, past the session. */
async function cancel(job: string): Promise<void> {
  expect((await fetch(`/api/studio/jobs/${job}/cancel`, { method: "POST" })).ok).toBe(true);
}

/** Wait for five times the time between two questions, and see that none was asked. */
async function asksNothing(): Promise<void> {
  const asked = requests.length;
  await new Promise((resolve) => { setTimeout(resolve, 5 * POLL); });
  expect(requests).toHaveLength(asked);
}

describe.each(["analysis", "scan"] as const)("the session of one %s", (kind) => {
  const [submission, subject] = kind === "analysis"
    ? ["POST /api/analysis/jobs", "The analysis"] : ["POST /api/models/scan/jobs", "The scan"];

  it("follows its job to the result, takes no second one meanwhile, and gives the result up for the next", async () => {
    const job = follow(kind);
    const started = job.start();
    expect(job.states.map(({ phase }) => phase)).toEqual(["submitting"]);
    await job.start();
    await started;
    await job.start();
    await reaches(job, "completed", 600_000);
    expect(requests.filter((line) => line === submission)).toHaveLength(1);
    const phases = job.states.map(({ phase }) => phase);
    // Each phase once, in the order in which a job goes through them; a quick one can pass over the first.
    expect(phases.filter((phase, n) => phase !== phases[n - 1])).toEqual(
      ["submitting", "pending", "running", "completed"].filter((phase) => phases.includes(phase as typeof phases[number])));
    expect(phases).toContain("running");
    expect([job.holdsResult(), job.free(), job.states.at(-1)?.error]).toEqual([true, true, null]);
    await asksNothing();

    const first = id(job);
    const next = job.start(LONG);
    expect([job.states.at(-1)?.phase, id(job), job.holdsResult()]).toEqual(["submitting", "", false]);
    await next;
    expect(id(job)).not.toBe(first);
    await cancel(id(job));
    await reaches(job, "cancelled");
    expect([job.holdsResult(), job.free()]).toEqual([false, true]);
    expect(job.states.at(-1)?.error).toBe(jobWithoutResultText(subject, "cancelled"));
    await asksNothing();
  });

  it("says that nobody took the job, and tries again when asked to", async () => {
    dom.happyDOM.setURL(gone);
    const job = follow(kind);
    await job.start(LONG);
    expect(job.states.map(({ phase }) => phase)).toEqual(["submitting", "failed"]);
    expect([id(job), job.free()]).toEqual(["", true]);
    expect(job.states.at(-1)?.error).toBeTruthy();
    await asksNothing();
    turnTo(server);
    await job.start(LONG);
    expect(id(job)).toMatch(/^sj_/);
    expect(job.states.at(-1)?.error).toBeNull();
    await cancel(id(job));
    await reaches(job, "cancelled");
  });

  it("says that the service gave the job no more time", async () => {
    turnTo(hurried);
    const job = follow(kind);
    await job.start(LONG);
    await reaches(job, "timed_out");
    expect([job.holdsResult(), job.free()]).toEqual([false, true]);
    expect(job.states.at(-1)?.error).toBe(jobWithoutResultText(subject, "timed_out"));
    await asksNothing();
  });

  it("submits, asks and tells nothing once it is closed, whenever that is", async () => {
    // Before its first job, when nothing else would keep it from starting one.
    const unused = follow(kind);
    unused.close();
    await unused.start(LONG);
    expect([requests, unused.states, unused.free()]).toEqual([[], [], true]);
    // By the listener, before anything has left the page.
    const early: Followed = follow(kind, () => { early.close(); });
    await early.start(LONG);
    expect([requests, early.states.length]).toEqual([[], 1]);
    // By the listener, at the receipt.
    const received: Followed = follow(kind, ({ jobId }) => { if (jobId !== null) received.close(); });
    await received.start(LONG);
    expect(requests).toEqual([submission]);
    await cancel(id(received));
    // Between two questions about a job at work.
    const late = follow(kind);
    await late.start(LONG);
    await reaches(late, "running");
    late.close();
    await dom.happyDOM.waitUntilComplete();
    const told = late.states.length;
    await asksNothing();
    expect(late.states).toHaveLength(told);
    await late.start(LONG);
    expect(requests.filter((line) => line === submission)).toHaveLength(2);
    await cancel(id(late));
  });

  it.each([
    ["the receipt", false, false], ["that nobody took the job", false, true],
    ["the state of the job", true, false], ["that the question was lost", true, true],
  ] as const)("does not tell %s when it comes after the closing", async (_name, submitted, lost) => {
    let release!: () => void;
    const until = new Promise<void>((resolve) => { release = resolve; });
    open.push(release);
    /** From now on nothing gets through; what is lost is sent to where nobody listens. */
    const holdAll = () => {
      held[lost ? "request" : "answer"] = until;
      if (lost) dom.happyDOM.setURL(gone);
    };
    const job = follow(kind, ({ jobId }) => { if (submitted && jobId !== null && held.request === held.answer) holdAll(); });
    if (!submitted) holdAll();
    const started = job.start(LONG);
    const line = submitted ? /^GET / : /^POST /;
    await expect.poll(() => requests.filter((request) => line.test(request)).length).toBe(1);
    // What the closing overtakes is here and waits: the question that will be lost, or the answer.
    const waiting = () => (lost ? requests : answers).filter((entry) => line.test(entry)).length;
    await expect.poll(waiting).toBe(1);
    job.close();
    const told = job.states.map(({ phase }) => phase);
    expect(told).toHaveLength(submitted ? 2 : 1);
    release();
    await started;
    // It has come through to the page, which would have told it by now.
    await dom.happyDOM.waitUntilComplete();
    await asksNothing();
    expect(job.states.map(({ phase }) => phase)).toEqual(told);
    held.request = held.answer = undefined;
    turnTo(server);
    // Whatever the service took on is ended, so that it does not keep the next case waiting.
    for (const { job_id, status } of (await fetchStudioJobs()).jobs) if (["pending", "running"].includes(status)) await cancel(job_id);
  });
});

it("goes on asking while the service cannot read the record of a job, and takes the result once it can", async () => {
  if (server === undefined) throw new Error("The service is missing.");
  let release: () => void = () => undefined;
  const until = new Promise<void>((resolve) => { release = resolve; });
  open.push(release);
  // The page does not get to ask before both jobs have ended, so that nothing but the page still reads their records.
  const hold = ({ jobId }: { jobId: string | null }) => { if (jobId !== null) held.request ??= until; };
  const jobs = [follow("analysis", hold), follow("scan", hold)];
  const started = jobs.map((job) => job.start(CURVE));
  const ledger = new DatabaseSync(join(server.root, "jobs", "job_ledger.sqlite3"), { timeout: hostTime(120_000) });
  /** Change the stored list of files of both jobs. */
  const change = (to: string) => {
    expect(Number(ledger.prepare(`UPDATE jobs SET artifacts = ${to} WHERE job_id IN (?, ?)`).run(...jobs.map(id)).changes)).toBe(2);
  };
  try {
    await expect.poll(() => jobs.map((job) => ledger.prepare("SELECT status FROM jobs WHERE job_id = ?").get(id(job))?.status), { timeout: hostTime(600_000) })
      .toEqual(["completed", "completed"]);
    change("'unreadable ' || artifacts");
    try {
      release();
      for (const job of jobs) await reaches(job, "unknown");
      expect(jobs.map((job) => [job.free(), job.holdsResult()])).toEqual([[false, false], [false, false]]);
      for (const { states } of jobs) expect(states.at(-1)?.error).toMatch(/^The service did not answer \(.+\)/);
    } finally { change("substr(artifacts, length('unreadable ') + 1)"); }
  } finally { ledger.close(); }
  for (const job of jobs) await reaches(job, "completed");
  await Promise.all(started);
  expect(jobs.map((job) => [job.holdsResult(), job.states.at(-1)?.error])).toEqual([[true, null], [true, null]]);
  expect(requests.filter((line) => line.startsWith("POST "))).toHaveLength(2);
});

it("follows the address of a receipt however it is written, and asks nothing for an empty one", async () => {
  const { job: { job_id } } = await submitAnalysisJob(CURVE);
  requests.length = 0;
  const forms = [
    `/api/studio/jobs/${job_id}`, `api/studio/jobs/${job_id}`,
    `/studio/jobs/${job_id}`, `studio/jobs/${job_id}`, ` /api/studio/jobs/${job_id}\n`,
  ];
  for (const form of forms) expect(await fetchStudioJobAtStatusRoute(form)).toMatchObject({ job_id });
  expect(requests).toEqual(forms.map(() => `GET /api/studio/jobs/${job_id}`));
  for (const address of ["  ", "/", "api", "api/", "/api", "/api/"]) {
    await expect(fetchStudioJobAtStatusRoute(address)).rejects.toThrow(/^The job receipt has no status address\.$/);
    expect(requests).toHaveLength(forms.length);
  }
  await jobReaches(() => fetchStudioJobAtStatusRoute(at(forms, 0)), "completed");
});

it("goes on asking about a job whose machine cannot be reached, until it is known to have ended", async () => {
  const lost = await startCandidateTestServer();
  let next: CandidateTestServer | null = null;
  try {
    turnTo(lost);
    const [away, here] = [follow("analysis"), follow("scan")];
    await Promise.all([away.start(LONG), here.start()]);
    for (const job of [away, here]) await jobReaches(() => fetchStudioJobAtStatusRoute(`/api/studio/jobs/${id(job)}`), "running");
    await loseServer(lost, id(away));
    next = await startCandidateTestServer(undefined, undefined, "host", undefined, undefined, lost.root);
    turnTo(next);
    // The service knows that one of its workers is gone, and cannot look for the other.
    await reaches(here, "interrupted");
    expect([here.free(), here.holdsResult()]).toEqual([true, false]);
    await expect.poll(() => away.states.at(-1)?.error).not.toMatch(/did not answer/);
    expect([away.states.at(-1)?.phase, away.free()]).toEqual(["unknown", false]);
    const asked = requests.length;
    await expect.poll(() => requests.length).toBeGreaterThan(asked + 2);
    expect(new Set(requests.slice(asked))).toEqual(new Set([`GET /api/analysis/jobs/${id(away)}`]));

    // The other machine turns out to be this one, and the worker is gone too.
    process.kill(next.pid, "SIGKILL");
    const ledger = new DatabaseSync(join(lost.root, "jobs", "job_ledger.sqlite3"), { timeout: hostTime(120_000) });
    try {
      const { changes } = ledger.prepare("UPDATE jobs SET lease_owner = replace(lease_owner, 'another-machine', ?) WHERE job_id = ?")
        .run(hostname(), id(away));
      expect(Number(changes)).toBe(1);
    } finally { ledger.close(); }
    next = await startCandidateTestServer(undefined, undefined, "host", undefined, undefined, lost.root);
    turnTo(next);
    await reaches(away, "interrupted");
    expect([away.free(), away.holdsResult()]).toEqual([true, false]);
    await asksNothing();
  } finally {
    await (next ?? lost).stop();
  }
});
