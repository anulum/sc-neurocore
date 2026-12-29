// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — An analysis job's lifetime in the mounted workbench with the live Studio service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { get as httpGet } from "node:http";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, beforeAll, expect, it } from "vitest";
import App from "../src/App";
import { createAnalysisJobSession } from "../src/analysisJob";
import { fetchStudioJobAtStatusRoute, submitAnalysisJob, type AnalysisJobRequestBody } from "../src/api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../src/candidateTestServer";
import { hostTime } from "../src/hostTime";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
beforeAll(() => { Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true); });
afterAll(() => {
  if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
});

const dom = window as unknown as Window;
const get = useStudioStore.getState;
const pollPath = /^\/api\/analysis\/jobs\/[^/]+$/;

/** One response the test holds back from the page until it lets it through. */
interface HeldResponse {
  /** Settles when the matching response has arrived and is being held. */
  reached: Promise<void>;
  /** Deliver the held response to the page, unchanged. */
  release: () => void;
}

/** The mounted workbench, the live service and every request the page made. */
interface Workbench {
  server: CandidateTestServer;
  root: Root;
  host: HTMLElement;
  /** `METHOD path status`, in the order the responses arrived. */
  requests: string[];
  /** `METHOD path` of every request as it leaves, answered or not. */
  asked: string[];
  /** Hold back the `nth` response (counted from 1) whose method and path match. */
  hold: (method: string, path: RegExp, nth: number) => HeldResponse;
  settle: () => Promise<void>;
  submit: () => HTMLButtonElement;
  /** Stop the live service once; later calls do nothing. */
  stopService: () => Promise<void>;
  unmount: () => void;
  close: () => Promise<void>;
}

/**
 * A promise together with the function that settles it.
 *
 * @returns The promise and its settling function.
 */
function signal(): { promise: Promise<void>; settle: () => void } {
  let settle: () => void = () => undefined;
  const promise = new Promise<void>((resolve) => { settle = resolve; });
  return { promise, settle };
}

/**
 * Start the service, open the f-I view of the mounted workbench and record its requests.
 *
 * @returns The workbench.
 */
async function openWorkbench(): Promise<Workbench> {
  const server = await startCandidateTestServer();
  const settings = dom.happyDOM.settings.fetch;
  const original = { interceptor: settings.interceptor, headers: settings.requestHeaders };
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const requests: string[] = [];
  const asked: string[] = [];
  const holds: { method: string; path: RegExp; nth: number; seen: number; arrive: () => void; release: () => void; gate: Promise<void> }[] = [];
  let mounted = true;
  let serviceRunning = true;
  const stopService = async () => {
    if (!serviceRunning) return;
    serviceRunning = false;
    await act(async () => { await server.stop(); });
  };
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // The request is only noted; it leaves as it is.
    beforeAsyncRequest: ({ request }) => {
      asked.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request, response }) => {
      const path = new URL(request.url).pathname;
      requests.push(`${request.method} ${path} ${String(response.status)}`);
      for (const held of holds) {
        if (held.method === request.method && held.path.test(path)) {
          held.seen += 1;
          if (held.seen === held.nth) {
            held.arrive();
            await held.gate;
          }
        }
      }
    },
  };
  const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
  const bench: Workbench = {
    server, root, host, requests, asked, settle, stopService,
    hold: (method, path, nth) => {
      const reached = signal();
      const gate = signal();
      holds.push({ method, path, nth, seen: 0, arrive: reached.settle, release: gate.settle, gate: gate.promise });
      return { reached: reached.promise, release: gate.settle };
    },
    submit: () => {
      const button = host.querySelector<HTMLButtonElement>('[data-testid="analysis-job-control-submit"]');
      if (!button) throw new Error("The analysis control is missing.");
      return button;
    },
    unmount: () => {
      // A held response is still in flight here, so do not wait for the page
      // to finish its requests; the session must stand down on its own.
      if (!mounted) return;
      mounted = false;
      act(() => { root.unmount(); });
    },
    close: async () => {
      // Let every held response through, so a failed case cannot leave a
      // request pending in the shared page for the cases after it.
      try {
        await act(async () => {
          for (const held of holds) held.release();
          if (mounted) root.unmount();
          mounted = false;
          await dom.happyDOM.waitUntilComplete();
        });
      } finally {
        settings.interceptor = original.interceptor;
        settings.requestHeaders = original.headers;
        localStorage.removeItem("sc-studio-onboarding-dismissed");
        host.remove();
        useStudioStore.setState(initial, true);
        await stopService();
      }
    },
  };
  try {
    await openCurveView(bench);
    return bench;
  } catch (error) {
    await bench.close();
    throw error;
  }
}

/**
 * Select a model and open its frequency curve using the mounted controls.
 *
 * @param bench - The running service and its workbench.
 */
async function openCurveView({ root, host, settle }: Workbench): Promise<void> {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  act(() => { root.render(<App />); });
  await settle();
  // Choose the model from the catalogue, as a reader does.
  const browse = Array.from(host.querySelectorAll("button")).find(button => button.textContent.trim() === "Browse models");
  if (!browse) throw new Error("The catalogue control is missing.");
  act(() => { browse.click(); });
  await settle();
  const row = Array.from(host.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
    .find(item => (item.getAttribute("title") ?? "").startsWith("AdExNeuron:"));
  if (!row) throw new Error("The AdExNeuron row is missing.");
  act(() => { row.click(); });
  await settle();
  await waitForUpdate(() => get().result?.model_name === "AdExNeuron", 120_000);
  expect(get().result?.model_name).toBe("AdExNeuron");
  const heading = host.querySelector<HTMLElement>("#studio-title");
  if (heading === null) throw new Error("The workbench heading is missing.");
  act(() => { heading.dispatchEvent(new KeyboardEvent("keydown", { key: "3", bubbles: true, cancelable: true })); });
  expect(host.querySelector('[role="tab"][aria-selected="true"]')?.id).toBe("studio-view-tab-fi-curve");
}

/**
 * Flush the workbench after each real timer tick until a condition can be
 * checked. A job that lost the service can keep polling indefinitely.
 *
 * @param ready - The page or request condition the caller will assert.
 * @param reference - Milliseconds on a host with a free processor.
 */
async function waitForUpdate(ready: () => boolean, reference: number): Promise<void> {
  const deadline = Date.now() + hostTime(reference);
  while (!ready() && Date.now() < deadline) {
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 100)); });
  }
}

/**
 * Let the mounted toolbar receive the final job response and show it.
 *
 * @param bench - The running service and the page that submitted the job.
 */
async function expectCompletedPhase(bench: Workbench): Promise<void> {
  const phase = () => bench.host.querySelector('[data-testid="analysis-job-control-phase"]')?.getAttribute("data-phase");
  await waitForUpdate(() => phase() === "completed", 120_000);
  expect(phase()).toBe("completed");
}

/** The status reads the page made. */
function polls(requests: readonly string[]): string[] {
  return requests.filter((row) => row.startsWith("GET ") && pollPath.test(row.split(" ")[1] ?? ""));
}

/**
 * Wait until the page has asked twice more about a job whose service is gone, and hold it to what it says.
 *
 * @param bench - The workbench, whose service has stopped.
 */
async function expectStillWatched(bench: Workbench): Promise<void> {
  const strip = (part: string) => bench.host.querySelector(`[data-testid="analysis-job-control-${part}"]`);
  // The page keeps a timer for its next question, so it never comes to rest here.
  await waitForUpdate(() => strip("phase")?.getAttribute("data-phase") === "unknown", 15_000);
  expect(strip("phase")?.getAttribute("data-phase")).toBe("unknown");
  const before = polls(bench.asked).length;
  await waitForUpdate(() => polls(bench.asked).length >= before + 2, 30_000);
  expect(polls(bench.asked).length).toBeGreaterThanOrEqual(before + 2);
  expect(strip("phase")?.getAttribute("data-phase")).toBe("unknown");
  expect(strip("error")?.textContent)
    .toMatch(/^The service did not answer \(.+\)\. The job goes on there, and its state is asked for again\.$/);
  // The job is still being watched, so another cannot be started, and nothing passes for its result.
  expect(bench.submit().disabled).toBe(true);
  expect(get().fiResult).toBeNull();
}

/**
 * List the service's jobs straight from the service, outside the page and its log.
 *
 * @param origin - The service origin.
 * @returns Each job's identifier and status, as the service reports them.
 */
async function serviceJobs(origin: string): Promise<{ job_id: string; status: string }[]> {
  return new Promise((resolve, reject) => {
    httpGet(new URL("/api/studio/jobs", origin), { headers: { "sec-fetch-site": "none" } }, (response) => {
      let text = "";
      response.setEncoding("utf8");
      response.on("data", (chunk: string) => { text += chunk; });
      response.on("end", () => {
        const body: unknown = JSON.parse(text);
        if (typeof body !== "object" || body === null || !("jobs" in body) || !Array.isArray(body.jobs)) {
          reject(new Error(`No job list: ${text}`));
          return;
        }
        resolve(body.jobs as { job_id: string; status: string }[]);
      });
    }).on("error", reject);
  });
}

/**
 * Let the page's timers and requests run for a while with nothing held back.
 *
 * @param ms - How long, in milliseconds; longer than the 500 ms poll interval.
 */
async function idle(ms: number): Promise<void> {
  await act(async () => {
    // What was held back arrives first, so that a timer the page sets on it runs out within the pause.
    await dom.happyDOM.waitUntilComplete();
    await new Promise((resolve) => setTimeout(resolve, ms));
    await dom.happyDOM.waitUntilComplete();
  });
}

it("leaves a job alone once the workbench closes while its submission is answered", async () => {
  const bench = await openWorkbench();
  try {
    const submission = bench.hold("POST", /^\/api\/analysis\/jobs$/, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await submission.reached; });
    bench.unmount();
    submission.release();
    await idle(1_500);
    expect(bench.requests.filter((row) => row.startsWith("POST /api/analysis/jobs "))).toEqual(["POST /api/analysis/jobs 200"]);
    // The receipt arrived after the session closed, so nothing follows it.
    expect(polls(bench.requests)).toEqual([]);
    expect(get().fiResult).toBeNull();
    expect(get().error).toBeNull();
  } finally {
    await bench.close();
  }
});

it("stops reading a job's status once the workbench closes during the first read", async () => {
  const bench = await openWorkbench();
  try {
    const firstRead = bench.hold("GET", pollPath, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await firstRead.reached; });
    bench.unmount();
    firstRead.release();
    await idle(1_500);
    expect(polls(bench.requests)).toHaveLength(1);
    expect(get().fiResult).toBeNull();
  } finally {
    await bench.close();
  }
});

it("stops reading a job's status once the workbench closes during a later read", async () => {
  const bench = await openWorkbench();
  try {
    const secondRead = bench.hold("GET", pollPath, 2);
    act(() => { bench.submit().click(); });
    await act(async () => { await secondRead.reached; });
    bench.unmount();
    secondRead.release();
    await idle(1_500);
    expect(polls(bench.requests)).toHaveLength(2);
    expect(get().fiResult).toBeNull();
  } finally {
    await bench.close();
  }
});

it("keeps asking about a job whose service goes away between two reads, and says so", async () => {
  const bench = await openWorkbench();
  try {
    // Hold the first read, which still finds the job unfinished, while the
    // service stops; the next scheduled read then has nothing to reach.
    const firstRead = bench.hold("GET", pollPath, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await firstRead.reached; });
    await bench.stopService();
    firstRead.release();
    await expectStillWatched(bench);
    expect(polls(bench.requests)).toHaveLength(1);
    // Nobody can say whether this job still runs or will ever end, so the guided flow does not wait for it.
    const next = bench.host.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
    expect([next?.disabled, next?.textContent]).toEqual([false, "Run next step: Run f-I analysis"]);
  } finally {
    await bench.close();
  }
});

it("submits once when the run control is pressed twice before the page redraws", async () => {
  const bench = await openWorkbench();
  try {
    const button = bench.submit();
    act(() => {
      button.click();
      button.click();
    });
    await waitForUpdate(() => get().fiResult?.analysis_metadata.status === "completed", 60_000);
    expect(get().fiResult?.analysis_metadata.status).toBe("completed");
    expect(bench.asked.filter(row => row.startsWith("POST /api/analysis/jobs"))).toEqual(["POST /api/analysis/jobs"]);
    expect(bench.requests.filter(row => row.startsWith("POST /api/analysis/jobs "))).toEqual(["POST /api/analysis/jobs 200"]);
    const jobs = await serviceJobs(bench.server.origin);
    expect(jobs.map(job => job.status)).toEqual(["completed"]);
    const reads = polls(bench.asked);
    expect(new Set(reads)).toEqual(new Set(jobs.map(job => `GET /api/analysis/jobs/${job.job_id}`)));
    expect(polls(bench.requests)).toEqual(reads.map(request => `${request} 200`));
  } finally {
    await bench.close();
  }
});

it("starts no second analysis from the guided flow while one from the toolbar runs", async () => {
  const bench = await openWorkbench();
  try {
    const step = () => bench.host.querySelector('[data-step="analyse"]')?.getAttribute("data-status");
    const next = () => {
      const button = bench.host.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
      if (button === null) throw new Error("The guided flow is missing.");
      return button;
    };
    expect(step()).toBe("current");
    const firstRead = bench.hold("GET", pollPath, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await firstRead.reached; });
    act(() => { next().click(); });
    const offered = [next().disabled, next().textContent];
    await act(async () => { firstRead.release(); });
    await waitForUpdate(() => step() === "completed", 120_000);
    expect(step()).toBe("completed");
    await idle(1_500);
    expect((await serviceJobs(bench.server.origin)).map((job) => job.status)).toEqual(["completed"]);
    expect(offered).toEqual([true, "Run next step: Wait for the analysis"]);
    expect([next().disabled, next().textContent]).toEqual([false, "Run next step: Skip training"]);
  } finally {
    await bench.close();
  }
});

it("keeps the guided flow waiting for the analysis of what is on the page, and not for one of other settings", async () => {
  const bench = await openWorkbench();
  try {
    const next = () => {
      const button = bench.host.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
      return [button?.disabled, button?.textContent];
    };
    // An answer is held back, so the page does not come to rest here.
    const reaches = async (offer: ReturnType<typeof next>) => {
      await waitForUpdate(() => next().every((part, index) => part === offer[index]), 120_000);
      expect(next()).toEqual(offer);
    };
    const waits = [true, "Run next step: Wait for the analysis"];
    const firstRead = bench.hold("GET", pollPath, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await firstRead.reached; });
    expect(next()).toEqual(waits);
    const { duration } = get();
    act(() => { get().setDuration(duration + 20); });
    await reaches([false, "Run next step: Run f-I analysis"]);
    act(() => { get().setDuration(duration); });
    await reaches(waits);
    await act(async () => { firstRead.release(); });
    await reaches([false, "Run next step: Skip training"]);
    expect((await serviceJobs(bench.server.origin)).map((job) => job.status)).toEqual(["completed"]);
    expect(get().fiResult).not.toBeNull();
  } finally {
    await bench.close();
  }
});

it("starts no second curve when an example is opened again while the toolbar computes it", async () => {
  const bench = await openWorkbench();
  try {
    const open = async () => {
      await act(async () => { await get().loadPreset("type1_vs_type2"); });
      await bench.settle();
      await waitForUpdate(() => !get().isSimulating, 120_000);
      expect(get().isSimulating).toBe(false);
    };
    await open();
    expect((await serviceJobs(bench.server.origin)).map((job) => job.status)).toEqual(["completed"]);
    const firstRead = bench.hold("GET", pollPath, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await firstRead.reached; });
    await act(async () => { await get().loadPreset("type1_vs_type2"); });
    const said = get().error;
    await act(async () => { firstRead.release(); });
    await expectCompletedPhase(bench);
    await idle(1_500);
    expect((await serviceJobs(bench.server.origin)).map((job) => job.status)).toEqual(["completed", "completed"]);
    expect(said).toBe("This analysis is already running; its result comes to this page when it has finished.");
    expect([get().error, get().fiResult === null, get().analysisExperimentKey === null]).toEqual([null, false, false]);
  } finally {
    await bench.close();
  }
});

it("reports a submission that the stopped service never answers and reads no status", async () => {
  const bench = await openWorkbench();
  try {
    await bench.stopService();
    act(() => { bench.submit().click(); });
    const error = () => bench.host.querySelector('[data-testid="analysis-job-control-error"]');
    await waitForUpdate(() => error()?.hasAttribute("data-error-code") === true, 15_000);
    expect(error()?.getAttribute("data-error-code") ?? null).not.toBeNull();
    await idle(1_500);
    expect(bench.requests.filter((row) => row.startsWith("POST /api/analysis/jobs "))).toEqual([]);
    expect(polls(bench.requests)).toEqual([]);
    expect(bench.submit().disabled).toBe(false);
    expect(get().fiResult).toBeNull();
  } finally {
    await bench.close();
  }
});

it("keeps asking about a job whose service goes away before the first read, and says so", async () => {
  const bench = await openWorkbench();
  try {
    // The receipt arrives, then the service goes away before the first read.
    const submission = bench.hold("POST", /^\/api\/analysis\/jobs$/, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await submission.reached; });
    await bench.stopService();
    submission.release();
    await expectStillWatched(bench);
    expect(polls(bench.requests)).toEqual([]);
  } finally {
    await bench.close();
  }
});

it.each([["others", false], ["others and then the same again", true]] as const)("brings a sweep to the page only while its parameters are chosen: %s", async (_, same) => {
  const bench = await openWorkbench();
  try {
    act(() => { get().setActiveTab("heatmap"); });
    const [x = "", y = "", other = ""] = Object.entries(get().modelParams).filter(([, value]) => value !== 0).map(([name]) => name);
    const choose = (axis: number, name: string) => {
      const select = bench.host.querySelectorAll<HTMLSelectElement>('[aria-label="Sweep parameters"] select')[axis];
      if (select === undefined) throw new Error("The page offers no such parameter.");
      act(() => { select.value = name; select.dispatchEvent(new Event("change", { bubbles: true })); });
    };
    choose(0, x);
    choose(1, y);
    const submission = bench.hold("POST", /^\/api\/analysis\/jobs$/, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await submission.reached; });
    choose(1, other);
    if (same) choose(1, y);
    await act(async () => {
      submission.release();
      await expect.poll(async () => (await serviceJobs(bench.server.origin)).map(job => job.status),
        { interval: 200 }).toEqual(["completed"]);
    });
    // The page learns of the end with its next question.
    await expectCompletedPhase(bench);
    await idle(1_500);
    await bench.settle();
    expect([get().heatmapResult !== null, get().analysisExperimentKey !== null, get().heatmapExperimentKey !== null]).toEqual([same, same, same]);
    if (same) expect(get().heatmapResult).toMatchObject({ param_x: x, param_y: y });
  } finally {
    await bench.close();
  }
});

it("shows a job that finished before its first status read and reads it only once", async () => {
  const bench = await openWorkbench();
  try {
    const submission = bench.hold("POST", /^\/api\/analysis\/jobs$/, 1);
    act(() => { bench.submit().click(); });
    await act(async () => { await submission.reached; });
    // Ask the service itself, not the page, until the one job has finished.
    await expect.poll(async () => (await serviceJobs(bench.server.origin)).map(job => job.status),
      { interval: 100 }).toEqual(["completed"]);
    const [job] = await serviceJobs(bench.server.origin);
    if (!job) throw new Error("The service lists no job.");
    submission.release();
    await waitForUpdate(() => get().fiResult?.analysis_metadata.status === "completed", 15_000);
    expect(get().fiResult?.analysis_metadata.status).toBe("completed");
    await idle(1_500);
    expect(polls(bench.requests)).toEqual([`GET /api/analysis/jobs/${job.job_id} 200`]);
  } finally {
    await bench.close();
  }
});

const liveApi = { submit: submitAnalysisJob, fetchJob: fetchStudioJobAtStatusRoute };
const curve: AnalysisJobRequestBody = {
  analysis: "fi_curve",
  payload: { model_name: "AdExNeuron", dt: 0.1, duration: 20, i_min: 0, i_max: 50, i_steps: 3 },
};

it("does not enqueue work when the submitting notification closes the session", async () => {
  const bench = await openWorkbench();
  try {
    const session = createAnalysisJobSession({ api: liveApi, onChange: () => { session.dispose(); } });
    await session.startJob(curve);
    expect(await serviceJobs(bench.server.origin)).toEqual([]);
    expect(bench.requests.some(row => row.startsWith("POST /api/analysis/jobs "))).toBe(false);
  } finally {
    await bench.close();
  }
});

it("does not start a status read when the receipt notification closes the session", async () => {
  const bench = await openWorkbench();
  try {
    const session = createAnalysisJobSession({
      api: liveApi,
      onChange: state => { if (state.jobId !== null) session.dispose(); },
    });
    await session.startJob(curve);
    const jobs = await serviceJobs(bench.server.origin);
    expect(jobs).toHaveLength(1);
    expect(session.getState().jobId).toBe(jobs[0]?.job_id);
    expect(polls(bench.requests)).toEqual([]);
  } finally {
    await bench.close();
  }
});

it("publishes nothing from a first status read answered after the session is disposed", async () => {
  const bench = await openWorkbench();
  const published: string[] = [];
  const session = createAnalysisJobSession({ api: liveApi, onChange: (state) => { published.push(state.phase); } });
  try {
    const firstRead = bench.hold("GET", pollPath, 1);
    const run = session.startJob(curve);
    await firstRead.reached;
    const prior = session.getState();
    const count = published.length;
    session.dispose();
    firstRead.release();
    await run;
    await idle(1_500);
    expect(session.getState()).toBe(prior);
    expect(published).toHaveLength(count);
    expect(polls(bench.requests)).toHaveLength(1);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("posts nothing and reads no status once the session is disposed", async () => {
  const bench = await openWorkbench();
  const session = createAnalysisJobSession({ api: liveApi });
  try {
    const before = session.getState();
    session.dispose();
    await session.startJob(curve);
    await idle(1_500);
    expect(session.getState()).toBe(before);
    expect(bench.requests.filter(line => line.startsWith("POST /api/analysis/jobs"))).toEqual([]);
    expect(polls(bench.requests)).toEqual([]);
    expect(await serviceJobs(bench.server.origin)).toEqual([]);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("submits no second job while the first is still being read", async () => {
  const bench = await openWorkbench();
  const session = createAnalysisJobSession({ api: liveApi });
  try {
    const firstRead = bench.hold("GET", pollPath, 1);
    const run = session.startJob(curve);
    await firstRead.reached;
    const busy = session.getState();
    expect(busy.jobId).not.toBeNull();
    await session.startJob(curve);
    expect(session.getState()).toBe(busy);
    firstRead.release();
    await run;
    session.dispose();
    await idle(1_500);
    expect(bench.requests.filter(line => line.startsWith("POST /api/analysis/jobs"))).toEqual(["POST /api/analysis/jobs 200"]);
    expect((await serviceJobs(bench.server.origin)).map(job => job.job_id)).toEqual([busy.jobId]);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("ignores a real payload refusal delivered after disposal", async () => {
  const bench = await openWorkbench();
  const session = createAnalysisJobSession({ api: liveApi });
  try {
    const refused = bench.hold("POST", /^\/api\/analysis\/jobs$/, 1);
    const run = session.startJob({ analysis: "fi_curve", payload: { ...curve.payload, i_steps: -1 } });
    await refused.reached;
    expect(bench.requests).toContain("POST /api/analysis/jobs 422");
    const prior = session.getState();
    session.dispose();
    refused.release();
    await run;
    expect(session.getState()).toBe(prior);
    expect(await serviceJobs(bench.server.origin)).toEqual([]);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("cancels further reads when the first running update closes the session", async () => {
  const bench = await openWorkbench();
  const received: string[] = [];
  const session = createAnalysisJobSession({
    api: liveApi,
    onChange: state => {
      received.push(state.phase);
      if (received.length === 3) session.dispose();
    },
  });
  try {
    await session.startJob(curve);
    expect(received[2]).toMatch(/^(pending|running)$/);
    await idle(1_500);
    expect(polls(bench.requests)).toHaveLength(1);
    expect(received).toHaveLength(3);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("leaves no read scheduled when the first running update closes the session", async () => {
  const bench = await openWorkbench();
  const received: string[] = [];
  const session = createAnalysisJobSession({
    api: liveApi,
    // Long enough that a read scheduled after the disposal is still waiting when it is counted.
    pollIntervalMs: 600_000,
    onChange: state => {
      received.push(state.phase);
      if (received.length === 3) session.dispose();
    },
  });
  const timers = () => process.getActiveResourcesInfo().filter(kind => kind === "Timeout").length;
  try {
    await session.startJob(curve);
    expect(received[2]).toMatch(/^(pending|running)$/);
    // Disposing again clears any timer the session still holds, so the count drops only if one was left.
    const before = timers();
    session.dispose();
    expect(timers()).toBe(before);
  } finally {
    session.dispose();
    await bench.close();
  }
});

it("ignores a failed status read after the workbench closes", async () => {
  const bench = await openWorkbench();
  const entered = signal();
  const release = signal();
  const settings = dom.happyDOM.settings.fetch;
  settings.interceptor = {
    ...settings.interceptor,
    beforeAsyncRequest: async ({ request }) => {
      if (pollPath.test(new URL(request.url).pathname)) {
        entered.settle();
        await release.promise;
      }
    },
  };
  try {
    act(() => { bench.submit().click(); });
    await act(async () => { await entered.promise; });
    bench.unmount();
    await bench.stopService();
    release.settle();
    await idle(1_500);
    expect(bench.requests).toContain("POST /api/analysis/jobs 200");
    expect(polls(bench.requests)).toEqual([]);
    expect(get().fiResult).toBeNull();
    expect(get().error).toBeNull();
  } finally {
    release.settle();
    await bench.close();
  }
});

it("keeps an abort reason private when a caller cancels before sending an analysis", async () => {
  const bench = await openWorkbench();
  const controller = new AbortController();
  const session = createAnalysisJobSession({
    api: {
      ...liveApi,
      submit: async request => {
        controller.signal.throwIfAborted();
        return submitAnalysisJob(request);
      },
    },
  });
  try {
    controller.abort("private operator note");
    await session.startJob(curve);
    expect(session.getState()).toMatchObject({ phase: "failed", error: "The analysis could not be started." });
    expect(await serviceJobs(bench.server.origin)).toEqual([]);
    expect(polls(bench.requests)).toEqual([]);
  } finally {
    session.dispose();
    await bench.close();
  }
});
