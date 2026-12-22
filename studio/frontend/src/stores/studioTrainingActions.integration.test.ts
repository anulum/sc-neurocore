// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The training actions on the live Studio service

// @vitest-environment happy-dom

import { connect, createServer, type Socket } from "node:net";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { trainingRequestBody } from "../trainingRequest";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** Every request of the page as it leaves, by method and path. */
const requests: string[] = [];
/** The requests whose answer is kept from the page: told once it has arrived, let through once released. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every kept answer through; also after a case that failed before it did, so that no later case waits. */
const releases: (() => void)[] = [];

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
  const line = (request: { method: string; url: string }) => `${request.method} ${new URL(request.url).pathname}`;
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => { requests.push(line(request)); },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      const hold = holds.get(line(request));
      if (hold === undefined) return;
      holds.delete(line(request));
      hold.arrived();
      await hold.gate;
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; dom.happyDOM.setURL(origin); });
afterEach(() => {
  holds.clear();
  for (const release of releases.splice(0)) release();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * What the service itself answers a path with.
 *
 * @param path - The path.
 * @returns The parsed body.
 */
const answer = async (path: string) => parseStudioJson(await (await fetch(`${origin}${path}`)).text());

/**
 * The client's own message for a path nothing answers.
 *
 * @param path - The path.
 * @returns The message.
 */
async function refusal(path: string): Promise<string> {
  try { await fetch(`${gone}${path}`); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error(`Something answered ${path}.`);
}

describe.each([
  { action: "loadSurrogates", field: "trainingSurrogates", error: "trainingSurrogatesError", path: "/api/training/surrogates", list: "surrogate functions", known: "atan_surrogate" },
  { action: "loadTargetProfiles", field: "trainingTargetProfiles", error: "trainingTargetProfilesError", path: "/api/training/target-profiles", list: "target profiles", known: "loihi2" },
] as const)("the $list of the training form", ({ action, field, error, path, known }) => {
  it("are those of the service, and stay when a later load fails, which the reader is told", async () => {
    const offered = await answer(path);
    expect(offered).toContainEqual(expect.objectContaining({ name: known }));
    await get()[action]();
    expect(get()[field]).toEqual(offered);
    expect(get()[error]).toBeNull();

    dom.happyDOM.setURL(gone);
    await get()[action]();
    expect(get()[error]).toBe(await refusal(path));
    expect(get().error).toBeNull();
    expect(get()[field]).toEqual(offered);
  });
});

/**
 * Keep the next answer to a request from the page.
 *
 * @param line - The request's method and path.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(line: string): { answered: Promise<void>; release: () => void } {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const answered = new Promise<void>((resolve) => { holds.set(line, { arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Stand a wire between the page and the service that can be cut, as a lost network does.
 *
 * @returns Its address, how many connections are open on it, how to cut them, and how to take it away.
 */
async function wire(): Promise<{ origin: string; open: () => number; cut: () => void; close: () => Promise<void> }> {
  const ends = new Set<Socket>();
  const relay = createServer((page) => {
    const service = connect(Number(new URL(origin).port), "127.0.0.1");
    ends.add(page);
    page.on("close", () => { ends.delete(page); service.destroy(); });
    service.on("close", () => { page.destroy(); });
    for (const end of [page, service]) end.on("error", () => { end.destroy(); });
    page.pipe(service).pipe(page);
  });
  await new Promise<void>((resolve) => { relay.listen(0, "127.0.0.1", resolve); });
  const address = relay.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  const cut = () => { for (const end of ends) end.destroy(); };
  return { origin: `http://127.0.0.1:${String(address.port)}`, open: () => ends.size, cut,
    close: async () => { cut(); await new Promise((resolve) => { relay.close(resolve); }); } };
}

/**
 * Wait until the service gives a run a status; the time limit is that of the hook that waits.
 *
 * @param job - The run.
 * @param status - The status.
 */
async function reaches(job: string, status: string): Promise<void> {
  while ((await fetchTrainingStatus(job)).status !== status) await new Promise((resolve) => { setTimeout(resolve, 250); });
}

const JOBS = "GET /api/training/jobs", START = "POST /api/training/start", STOP = "POST /api/training/stop";
/** A run the service no longer has, as after it lost its records; its refusals are answers and can be kept back. */
const FORGOTTEN = "sj_0000000000000000";
const statusOf = (job: string) => `GET /api/training/status/${job}`;
const asked = (line: string) => requests.filter((request) => request === line).length;
const listed = () => get().trainingJobs.map((job) => job.job_id);

describe("the runs of the service", () => {
  /** A finished run, and one that goes on for as long as these cases take. */
  let finished = "", running = "";

  beforeAll(async () => {
    dom.happyDOM.setURL(origin);
    finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
    await reaches(finished, "completed");
    running = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
  }, 150_000);

  afterAll(async () => {
    dom.happyDOM.setURL(origin);
    await stopTraining(running);
    await reaches(running, "stopped");
  }, 90_000);

  /**
   * List the runs, follow one of them, and wait until its events have arrived. Those of the finished
   * run end with a last reading of the list, which a case must not take for its own.
   *
   * @param job - The run.
   */
  async function follow(job: string): Promise<void> {
    useStudioStore.setState({ trainingStatus: "completed" });
    await get().loadTrainingJobs();
    const before = asked(JOBS);
    await get().selectTrainingJob(job);
    expect(get()).toMatchObject({ trainingJobId: job, trainingJobsError: null });
    await expect.poll(() => get().trainingEpochs.length, { timeout: 60_000, interval: 20 }).toBeGreaterThan(0);
    if (job === finished) await expect.poll(() => asked(JOBS) > before && !get().trainingJobsLoading, { timeout: 30_000, interval: 20 }).toBe(true);
  }

  describe("listed", () => {
    it("are shown, and the newest is followed when the reader follows none", async () => {
      await get().loadTrainingJobs();
      expect(listed()).toEqual([finished, running]);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingJobsLoading: false, trainingJobsError: null });
      await expect.poll(() => get().trainingEpochs.length, { timeout: 60_000, interval: 50 }).toBeGreaterThan(0);
    }, 90_000);

    it("leave the run the reader follows alone", async () => {
      await follow(finished);
      requests.length = 0;
      await get().loadTrainingJobs();
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "completed" });
      expect(requests.filter((request) => request.startsWith("GET /api/training/status/"))).toEqual([]);
    }, 60_000);

    it("bring back a run whose events were cut off", async () => {
      const line = await wire();
      try {
        dom.happyDOM.setURL(line.origin);
        await follow(running);
        line.cut();
        await expect.poll(() => get().trainingStatus, { timeout: 30_000, interval: 20 }).toBe("disconnected");
        await get().loadTrainingJobs();
        expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingJobsError: null });
        await expect.poll(() => get().trainingEpochs.length, { timeout: 60_000, interval: 50 }).toBeGreaterThan(0);
      } finally { dom.happyDOM.setURL(origin); await get().selectTrainingJob(finished); await line.close(); }
    }, 120_000);

    it("stay as the newest request brought them, whatever becomes of an older one", async () => {
      await follow(finished);
      const answer = holdAnswer(JOBS);
      const older = get().loadTrainingJobs();
      await answer.answered;
      await get().loadTrainingJobs();
      const newer = get().trainingJobs;
      answer.release();
      await older;
      expect(get().trainingJobs).toBe(newer);

      const errors: unknown[] = [];
      const stop = useStudioStore.subscribe((state) => { errors.push(state.trainingJobsError); });
      dom.happyDOM.setURL(gone);
      const refused = get().loadTrainingJobs();
      dom.happyDOM.setURL(origin);
      await get().loadTrainingJobs();
      await refused;
      stop();
      expect(errors.filter((error) => error !== null)).toEqual([]);
      expect(get().trainingJobsLoading).toBe(false);
    }, 60_000);

    it("stay when the service is gone, and the reader is told why", async () => {
      await follow(finished);
      const before = get().trainingJobs;
      dom.happyDOM.setURL(gone);
      await get().loadTrainingJobs();
      expect(get().trainingJobsError).toContain(await refusal("/api/training/jobs"));
      expect(get()).toMatchObject({ trainingJobsLoading: false, trainingJobId: finished });
      expect(get().trainingJobs).toBe(before);
    }, 60_000);
  });

  describe("chosen", () => {
    it("must be among those listed", async () => {
      await get().selectTrainingJob(running);
      expect(get()).toMatchObject({ trainingJobsError: "Training job is not in the retained list", trainingJobId: null });
      expect(requests).toEqual([]);
    });

    it("are followed by the last choice, whatever becomes of an older one", async () => {
      await follow(finished);
      const answer = holdAnswer(statusOf(running));
      const older = get().selectTrainingJob(running);
      await answer.answered;
      await get().selectTrainingJob(finished);
      answer.release();
      await older;
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "completed" });

      const [listing] = get().trainingJobs;
      if (listing === undefined) throw new Error("No run is listed.");
      useStudioStore.setState({ trainingJobs: [...get().trainingJobs, { ...listing, job_id: FORGOTTEN }] });
      const refusal = holdAnswer(statusOf(FORGOTTEN));
      const refused = get().selectTrainingJob(FORGOTTEN);
      await refusal.answered;
      await get().selectTrainingJob(running);
      refusal.release();
      await refused;
      expect(get()).toMatchObject({ trainingJobId: running, trainingJobsError: null });
    }, 60_000);

    it("leave the followed run in place when the service is gone, and the reader is told why", async () => {
      await follow(finished);
      dom.happyDOM.setURL(gone);
      await get().selectTrainingJob(running);
      expect(get().trainingJobsError).toContain(await refusal(`/api/training/status/${running}`));
      expect(get().trainingJobId).toBe(finished);
    }, 60_000);
  });

  describe("started", () => {
    beforeEach(() => { get().setTrainingConfig("epochs", 1); });

    it("take the settings of the form, are followed to their end and are listed", async () => {
      expect(get().trainingConfig).toEqual({ ...initial.trainingConfig, epochs: 1 });
      await get().startTraining();
      const started = get().trainingJobId ?? "";
      expect([finished, running]).not.toContain(started);
      expect(get()).toMatchObject({ trainingStatus: "running", trainingObservedConfig: { epochs: 1 }, error: null });
      await expect.poll(() => get().trainingStatus, { timeout: 120_000, interval: 50 }).toBe("completed");
      expect(get().trainingEpochs).toHaveLength(1);
      await expect.poll(() => get().trainingJobs.find((job) => job.job_id === started)?.status, { timeout: 30_000, interval: 50 }).toBe("completed");
    }, 180_000);

    it("are not doubled while one is running", async () => {
      await follow(running);
      requests.length = 0;
      await get().startTraining();
      expect(asked(START)).toBe(0);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running" });
    }, 60_000);

    it("take the place of a run chosen before", async () => {
      await follow(finished);
      const answer = holdAnswer(statusOf(running));
      const choice = get().selectTrainingJob(running);
      await answer.answered;
      await get().startTraining();
      const started = get().trainingJobId;
      answer.release();
      await choice;
      expect(get().trainingJobId).toBe(started);
      expect([finished, running]).not.toContain(started);
      await get().stopTraining();
    }, 60_000);

    it("are only listed once the reader has chosen another run meanwhile", async () => {
      await follow(finished);
      const before = listed();
      const answer = holdAnswer(START);
      const start = get().startTraining();
      await answer.answered;
      // The events of a run that goes on ask for no list, so the new run is seen through the start alone.
      await get().selectTrainingJob(running);
      answer.release();
      await start;
      await expect.poll(listed, { timeout: 30_000, interval: 50 }).toHaveLength(before.length + 1);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });
      await stopTraining(listed().at(-1) ?? "");
    }, 60_000);

    it("say why the service refuses them, unless another run was chosen meanwhile", async () => {
      await follow(finished);
      get().setTrainingConfig("dataset", "unknown");
      const answer = holdAnswer(START);
      const start = get().startTraining();
      await answer.answered;
      await get().selectTrainingJob(finished);
      answer.release();
      await start;
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "completed", error: null });

      await get().startTraining();
      expect(get()).toMatchObject({ trainingStatus: "failed", error: "'unknown' is not supported.", trainingJobId: null });
    }, 60_000);
  });

  describe("stopped", () => {
    it("must be followed first", async () => {
      await get().stopTraining();
      expect(requests).toEqual([]);
    });

    it("end where they are, and a finished one stays finished", async () => {
      get().setTrainingConfig("epochs", 1_000_000);
      await get().startTraining();
      const started = get().trainingJobId;
      await expect.poll(() => get().trainingEpochs.length, { timeout: 90_000, interval: 50 }).toBeGreaterThan(0);
      // The events tell of the end while the answer to the stop, "stopping", is still on its way.
      const answer = holdAnswer(STOP);
      const stop = get().stopTraining();
      await answer.answered;
      expect(get().trainingStatus).toBe("running");
      await expect.poll(() => get().trainingStatus, { timeout: 60_000, interval: 50 }).toBe("stopped");
      answer.release();
      await stop;
      expect(get()).toMatchObject({ trainingJobId: started, trainingStatus: "stopped", error: null });
      await expect.poll(() => get().trainingJobs.find((job) => job.job_id === started)?.status, { timeout: 30_000, interval: 50 }).toBe("stopped");

      await get().selectTrainingJob(finished);
      await get().stopTraining();
      expect(asked(STOP)).toBe(2);
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "completed", error: null });
    }, 180_000);

    it("change nothing once another run is followed, whatever the service said", async () => {
      await get().startTraining();
      const started = get().trainingJobId;
      await get().loadTrainingJobs();
      const answer = holdAnswer(STOP);
      const stop = get().stopTraining();
      await answer.answered;
      await get().selectTrainingJob(running);
      answer.release();
      await stop;
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });
      expect(started).not.toBe(running);

      useStudioStore.setState({ trainingJobId: FORGOTTEN });
      const refusal = holdAnswer(STOP);
      const refused = get().stopTraining();
      await refusal.answered;
      await get().selectTrainingJob(running);
      refusal.release();
      await refused;
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });
    }, 60_000);

    it("say it at once when the service has begun to stop them", async () => {
      get().setTrainingConfig("epochs", 1_000_000);
      await get().startTraining();
      await get().stopTraining();
      expect(["stopping", "stopped"]).toContain(get().trainingStatus);
      await expect.poll(() => get().trainingStatus, { timeout: 60_000, interval: 50 }).toBe("stopped");
    }, 90_000);

    it("go on when the service is gone, and the reader is told why", async () => {
      await follow(running);
      dom.happyDOM.setURL(gone);
      await get().stopTraining();
      expect(get().error).toBe(await refusal("/api/training/stop"));
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running" });
    }, 60_000);
  });

  it("are let go when the reader signs out, with every answer still on its way", async () => {
    const line = await wire();
    try {
      dom.happyDOM.setURL(line.origin);
      await follow(running);
      const answer = holdAnswer(JOBS);
      const listing = get().loadTrainingJobs();
      await answer.answered;
      await get().logoutBrowserUser();
      answer.release();
      await listing;
      expect(get()).toMatchObject({ trainingJobId: null, trainingStatus: "idle", trainingJobs: [], trainingEpochs: [], trainingJobsLoading: false });
      // The event stream was the only request without an end.
      await expect.poll(line.open, { timeout: 30_000, interval: 50 }).toBe(0);
    } finally { dom.happyDOM.setURL(origin); await line.close(); }
  }, 120_000);
});
