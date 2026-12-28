// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a job whose state cannot be asked for at the moment, on the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createServer } from "node:net";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import type { AnalysisJobViewState } from "./analysisJob";
import { StudioRequestError } from "./api/http";
import { fetchStudioJobAtStatusRoute, submitModelScanJob } from "./api/client";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { lostPollText, nextPollWait, pollWasLost, refusedPollText } from "./jobPolling";
import { createModelScanJobSession, type ModelScanJobSession, type ModelScanJobViewState } from "./modelScanJob";
import { useStudioStore } from "./stores/studio";
import { parseStudioJson } from "./studioJson";
import { runStudioAnalysisJob, type StudioAnalysisJobRunnerInput } from "./studioAnalysisJobRunner";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const opening = useStudioStore.getState();
/** The f-I curve of the experiment the editor starts with. */
const curve: StudioAnalysisJobRunnerInput = {
  simulation: { ...opening, sourceMode: "ode" }, selection: { analysis: "fi_curve" },
};
/** The service that has the jobs, and one that has never heard of them. */
let server: CandidateTestServer | undefined;
let stranger: CandidateTestServer | undefined;
/** An address of this machine at which nobody listens. */
let gone = "";
/** Every request that leaves the page, and when. */
const requests: { line: string; at: number }[] = [];
/** When the answer to each question about a job reached the page. */
const answers: number[] = [];
const scans: ModelScanJobSession[] = [];

beforeAll(async () => {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  server = await startCandidateTestServer();
  stranger = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // The request and its answer are only noted; both pass as they are.
    beforeAsyncRequest: ({ request }) => {
      requests.push({ line: `${request.method} ${new URL(request.url).pathname}`, at: performance.now() });
      return Promise.resolve();
    },
    afterAsyncResponse: ({ request }) => {
      if (request.method === "GET") answers.push(performance.now());
      return Promise.resolve();
    },
  };
});

/**
 * Turn the page to a service.
 *
 * @param origin - Its address.
 */
function turnTo(origin: string | undefined): void {
  dom.happyDOM.setURL(origin ?? "");
}

beforeEach(() => {
  turnTo(server?.origin);
  requests.length = answers.length = 0;
});

afterEach(async () => {
  for (const scan of scans.splice(0)) scan.dispose();
  turnTo(server?.origin);
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(opening, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await Promise.all([server?.stop(), stranger?.stop()]);
});

/**
 * The least time that a wait can take. A timer counts from the start of the turn of the event loop it was set in, so on
 * a busy host it ends a little before its time.
 *
 * @param wait - The time that was asked for.
 * @returns Four fifths of it.
 */
const atLeast = (wait: number) => wait * 0.8;

/** The questions about a job, without the request that submitted it. */
const questions = () => requests.filter(({ line }) => line.startsWith("GET "));

/** The times between them. */
const waits = () => questions().slice(1).map(({ at }, n) => at - (questions()[n]?.at ?? 0));

/** How long the page waited after each answer until it asked again; the time the service took is not in it. */
const pauses = () => answers.flatMap((answered) => {
  const next = questions().find(({ at }) => at > answered);
  return next === undefined ? [] : [next.at - answered];
});

/**
 * Read an answer as the page does, and keep what it fails with.
 *
 * @param text - The answer.
 * @returns The error.
 */
function readingError(text: string): unknown {
  try { parseStudioJson(text); } catch (error: unknown) { return error; }
  throw new Error("The answer could be read.");
}

describe("the questions about a job", () => {
  it.each([
    ["no connection", new TypeError("Failed to fetch"), true],
    ["a connection that was cut", new DOMException("Premature close.", "NetworkError"), true],
    ["a gateway without its service", new StudioRequestError("Bad Gateway", 502, undefined), true],
    ["a service that is going down", new StudioRequestError("Service Unavailable", 503, undefined), true],
    ["a gateway that waited too long", new StudioRequestError("Gateway Timeout", 504, undefined), true],
    ["a request that took too long", new StudioRequestError("Request Timeout", 408, undefined), true],
    ["too many requests", new StudioRequestError("Too Many Requests", 429, undefined), true],
    ["a session that has ended", new StudioRequestError("Unauthorized", 401, undefined), false],
    ["a job of somebody else", new StudioRequestError("Forbidden", 403, undefined), false],
    ["a job nobody knows", new StudioRequestError("Unknown Studio job", 404, undefined), false],
    ["a refusal with the highest number", new StudioRequestError("Refused", 499, undefined), false],
    ["a fault of the service", new StudioRequestError("Internal Server Error", 500, undefined), true],
    ["an answer that is not whole", readingError('{"phase": '), false],
    ["an answer with a seed that cannot be kept exactly", readingError('{"seed": 1e300}'), false],
  ])("tells whether one was lost: %s", (_name, error, lost) => {
    expect(pollWasLost(error)).toBe(lost);
  });

  it("are asked less and less often while no answer comes, but never given up", () => {
    expect([0, 1, 2, 3, 4, 5, 50, 5000].map((lost) => nextPollWait(500, lost)))
      .toEqual([500, 1000, 2000, 4000, 8000, 10_000, 10_000, 10_000]);
    // An interval that is longer than the limit is not shortened by a loss.
    expect(nextPollWait(60_000, 3)).toBe(60_000);
  });
});

describe("an analysis whose service cannot be reached for a while", () => {
  /**
   * Run the curve, and lose the service as soon as the job is there.
   *
   * @param then - What happens with every state while the service is away.
   * @param input - The curve.
   * @returns The run, and the states it reports.
   */
  function runAndLose(then: (lost: number) => void, input = curve) {
    const states: AnalysisJobViewState[] = [];
    let lost = 0;
    const running = runStudioAnalysisJob(input, {
      pollIntervalMs: 50,
      onState: (state) => {
        states.push(state);
        if (state.phase === "unknown") then(++lost);
        else if (lost === 0 && state.jobId !== null) turnTo(gone);
      },
    });
    return { running, states };
  }

  it("gets its result once the service answers again", async () => {
    const { running, states } = runAndLose((lost) => { if (lost === 3) turnTo(server?.origin); });
    await expect.poll(() => states.filter(({ phase }) => phase === "unknown").length).toBe(3);
    const outcome = await running;
    if (!outcome.ok) throw new Error(outcome.error);
    expect(outcome.state).toMatchObject({ phase: "completed", error: null });
    const away = states.filter(({ phase }) => phase === "unknown");
    expect(away).toHaveLength(3);
    for (const { error, jobId, result } of away) {
      expect(error).toMatch(/^The service did not answer \(.+\)\. The job goes on there, and its state is asked for again\.$/);
      expect([jobId, result]).toEqual([outcome.state.jobId, null]);
    }
    // It is the same job: nothing was submitted a second time.
    expect(requests.filter(({ line }) => line.startsWith("POST "))).toHaveLength(1);
    expect(new Set(questions().map(({ line }) => line)).size).toBe(1);

    // The first three questions were lost, and after each the page waited twice as long as before.
    for (const [n, wait] of [100, 200, 400].entries()) expect(waits()[n]).toBeGreaterThanOrEqual(atLeast(wait));
  });

  it("ends when the service that answers does not know the job", async () => {
    const { running, states } = runAndLose((lost) => { if (lost === 2) turnTo(stranger?.origin); });
    await expect.poll(() => states.at(-1)?.phase).toBe("unread");
    expect(states.filter(({ phase }) => phase === "unknown")).toHaveLength(2);
    const outcome = await running;
    expect(outcome).toMatchObject({ ok: false, stage: "session", state: { phase: "unread", result: null } });
    // The first service still computes it, so nothing says that it failed.
    const { error, jobId } = states.at(-1) ?? {};
    expect(jobId).toMatch(/^sj_/);
    expect(error).toMatch(/^The state of the job could not be read \(.+\)\. The analysis may still be running at the service, as job sj_/);
    expect(error).toContain(`as job ${String(jobId)}.`);
    expect(outcome.ok ? null : outcome.error).toBe(error);
    const asked = requests.length;
    await new Promise((resolve) => { setTimeout(resolve, 300); });
    expect(requests).toHaveLength(asked);
  });

  it("is asked about as often as before once the service answers again", async () => {
    // This curve takes the service fifty times as long, so that it is asked for more than once after the loss.
    const { running } = runAndLose((lost) => { if (lost === 4) turnTo(server?.origin); },
      { ...curve, simulation: { ...curve.simulation, duration: 5_000 } });
    await expect.poll(() => Math.min(...pauses())).toBeLessThan(atLeast(800));
    expect(waits()[3]).toBeGreaterThanOrEqual(atLeast(800));
    // Nobody needs the curve itself.
    const cancelled = await fetch(`${questions()[0]?.line.replace("GET ", "") ?? ""}/cancel`, { method: "POST" });
    expect(cancelled.ok).toBe(true);
    expect(await running).toMatchObject({ ok: false, state: { phase: "cancelled" } });
  });

  it("says in the status bar why it takes so long, and shows its curve in the end", async () => {
    const said: string[] = [], errors = new Set<string | null>();
    const stop = useStudioStore.subscribe(({ busyWith, isSimulating, error }) => {
      if (!isSimulating || said.at(-1) === busyWith) return;
      said.push(busyWith);
      errors.add(error);
    });
    try {
      useStudioStore.setState({ sourceMode: "ode" });
      const running = useStudioStore.getState().runFICurve();
      await expect.poll(() => requests.some(({ line }) => line.startsWith("GET /api/"))).toBe(true);
      turnTo(gone);
      await expect.poll(() => said.at(-1)).toBe("f-I curve (state not known, asking again)");
      turnTo(server?.origin);
      await running;
    } finally { stop(); }
    expect(said).toEqual(["f-I curve", "f-I curve (state not known, asking again)", "f-I curve"]);
    expect([...errors]).toEqual([null]);
    const { error, fiResult, isSimulating } = useStudioStore.getState();
    expect([error, isSimulating]).toEqual([null, false]);
    expect(fiResult?.currents.length).toBeGreaterThan(1);
  });
});

describe("a catalogue scan whose service cannot be reached for a while", () => {
  /**
   * Start a scan of the catalogue on the live service.
   *
   * @param onChange - What the case does with its states.
   * @returns The session, which ends with the case.
   */
  function scan(onChange: (state: ModelScanJobViewState) => void): ModelScanJobSession {
    const session = createModelScanJobSession({
      api: { fetchJob: fetchStudioJobAtStatusRoute, submit: submitModelScanJob }, pollIntervalMs: 50, onChange,
    });
    scans.push(session);
    return session;
  }

  it("goes on once the service answers again", async () => {
    const phases: string[] = [], errors: (string | null)[] = [];
    let lost = 0;
    const session = scan((state) => {
      phases.push(state.phase);
      errors.push(state.error);
      if (state.phase === "unknown") { if (++lost === 3) turnTo(server?.origin); }
      else if (lost === 0 && state.jobId !== null) turnTo(gone);
    });
    await session.startScan();
    await expect.poll(() => phases.slice(phases.lastIndexOf("unknown") + 1).length).toBeGreaterThan(0);
    expect(lost).toBe(3);
    const after = phases.lastIndexOf("unknown") + 1;
    expect(["pending", "running", "completed"]).toContain(phases[after]);
    expect(errors[after]).toBeNull();
    expect(errors[after - 1]).toMatch(/^The service did not answer \(/);
    expect(requests.filter(({ line }) => line.startsWith("POST "))).toHaveLength(1);
    // It is asked about less and less often while it is away, and as often as before once it is back.
    for (const [n, wait] of [100, 200, 400].entries()) expect(waits()[n]).toBeGreaterThanOrEqual(atLeast(wait));
    await expect.poll(() => Math.min(...pauses())).toBeLessThan(atLeast(400));
  });

  it("ends when the service that answers does not know the job", async () => {
    const phases: string[] = [];
    const session = scan(({ phase, jobId }) => {
      phases.push(phase);
      if (jobId !== null && phase !== "unread") turnTo(phase === "unknown" ? stranger?.origin : gone);
    });
    await session.startScan();
    await expect.poll(() => phases.at(-1)).toBe("unread");
    expect(phases).toContain("unknown");
    const { error, jobId } = session.getState();
    expect(error).toMatch(/^The state of the job could not be read \(.+\)\. The scan may still be running at the service, as job sj_/);
    expect(error).toContain(`as job ${String(jobId)}.`);
  });
});

describe("what the reader is told", () => {
  it("names the reason and that the job goes on", () => {
    expect(lostPollText("no route")).toBe("The service did not answer (no route). The job goes on there, and its state is asked for again.");
    expect(refusedPollText("The scan", "sj_1", "no access"))
      .toBe("The state of the job could not be read (no access). The scan may still be running at the service, as job sj_1.");
  });
});
