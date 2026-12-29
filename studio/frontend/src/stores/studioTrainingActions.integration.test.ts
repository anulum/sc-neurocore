// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The training actions on the live Studio service

// @vitest-environment happy-dom

import { appendFile, glob, readFile } from "node:fs/promises";
import { createServer } from "node:net";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { downloadTrainingCheckpoint, fetchTrainingJobs, fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
import { candidateWorkers, jobReaches, observeCandidateRequests, retainTrainingList, startCandidateTestServer, wire, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { studioTrainingKey } from "../studioExperimentKey";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import { useStudioStore } from "./studio";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
const { requests, interceptor, holdAnswer, releaseAnswers } = observeCandidateRequests();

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
  settings.interceptor = interceptor;
});

beforeEach(() => { requests.length = 0; dom.happyDOM.setURL(origin); });
afterEach(async () => {
  releaseAnswers();
  dom.happyDOM.setURL(origin);
  await get().logoutBrowserUser();
  await dom.happyDOM.waitUntilComplete();
  expect(get().trainingJobId).toBeNull();
  await dom.happyDOM.abort();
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
 * @param base - Origin of the service answering this page.
 * @returns The parsed body.
 */
const answer = async (path: string, base = origin) => parseStudioJson(await (await fetch(`${base}${path}`)).text());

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

/**
 * Let more time pass than the page leaves between two readings, which is a quarter of a second. It begins and ends with
 * an answer of the service, so on a busy machine, where the page waits longer for its own answers, it is longer too.
 *
 * @param pause - The milliseconds between the two answers.
 */
async function passReading(pause = 1_000): Promise<void> {
  await answer("/api/training/surrogates", window.location.origin);
  await new Promise((resolve) => { setTimeout(resolve, pause); });
  await answer("/api/training/surrogates", window.location.origin);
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

const JOBS = "GET /api/training/jobs", START = "POST /api/training/start", STOP = "POST /api/training/stop";
const ATTACH = "POST /api/studio/training/weight-restore/attach", IMPORT = "POST /api/training/checkpoint/import";
/** A run the service no longer has, as after it lost its records; its refusals are answers and can be kept back. */
const FORGOTTEN = "sj_0000000000000000";
const statusOf = (job: string) => `GET /api/training/status/${job}`;
const eventsOf = (job: string) => `GET /api/training/stream/${job}`;
const asked = (line: string) => requests.filter((request) => request === line).length;
const listed = () => get().trainingJobs.map((job) => job.job_id);

describe("the runs of the service", () => {
  /** A finished run with a verdict, and a run that goes on for as long as these cases take. */
  let finished = "", running = "";

  beforeAll(async () => {
    dom.happyDOM.setURL(origin);
    finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1,
      preregistration: { metric: "val_accuracy", threshold: 0, rationale: "Any accuracy will do." } }))).job_id;
    await jobReaches(() => fetchTrainingStatus(finished), "completed");
    running = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
    // Its process first loads the training library, which no case below has to wait for.
    await new Promise<void>((resolve, reject) => {
      const events = connectStudioTrainingEventSource(running, {
        onEpoch: () => { events.close(); resolve(); },
        onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
        onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
      });
    });
  });

  afterAll(async () => {
    dom.happyDOM.setURL(origin);
    // Not only this run goes on: a case that signs out leaves the one it has started. The service must not end amid them.
    const goingOn = async () => (await fetchTrainingJobs()).filter((job) => job.status === "running");
    for (const job of await goingOn()) await stopTraining(job.job_id);
    while ((await goingOn()).length > 0) await new Promise((resolve) => { setTimeout(resolve, 250); });
  });

  /**
   * Follow the run that goes on over a wire until its events are the only connection left on it: those of
   * the answers before are closed by the service, which a busy machine tells the wire later than the page.
   *
   * @param line - The wire.
   */
  async function followOver(line: Awaited<ReturnType<typeof wire>>): Promise<void> {
    dom.happyDOM.setURL(line.origin);
    await follow(running);
    dom.happyDOM.setURL(origin);
    await expect.poll(line.open, { interval: 20 }).toBe(1);
  }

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
    await expect.poll(() => get().trainingEpochs.length, { interval: 20 }).toBeGreaterThan(0);
    if (job === finished) await expect.poll(() => asked(JOBS) > before && !get().trainingJobsLoading, { interval: 20 }).toBe(true);
  }

  describe("listed", () => {
    it("are shown, and the newest is followed when the reader follows none", async () => {
      useStudioStore.setState({ trainingJobsError: "An earlier failure." });
      const loading = get().loadTrainingJobs();
      expect(get()).toMatchObject({ trainingJobsLoading: true, trainingJobsError: null });
      await loading;
      expect(listed()).toEqual([finished, running]);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingJobsLoading: false, trainingJobsError: null });
      await expect.poll(() => get().trainingEpochs.length, { interval: 50 }).toBeGreaterThan(0);
    });

    it("leave the run the reader follows alone", async () => {
      await follow(finished);
      requests.length = 0;
      // Whatever the page knows of it: its end, nothing yet, or that its events are lost while the service has it no longer.
      for (const known of [{ trainingStatus: "completed" }, { trainingStatus: "idle" }, { trainingJobId: FORGOTTEN, trainingStatus: "disconnected" }]) {
        useStudioStore.setState(known);
        await get().loadTrainingJobs();
        expect(get()).toMatchObject({ trainingJobId: finished, trainingJobsError: null, ...known });
      }
      expect(requests).toEqual([JOBS, JOBS, JOBS]);
    });

    it("bring back a run whose events were cut off", async () => {
      const line = await wire(origin);
      try {
        dom.happyDOM.setURL(line.origin);
        await follow(running);
        line.cut();
        await expect.poll(() => get().trainingStatus, { interval: 20 }).toBe("disconnected");
        await get().loadTrainingJobs();
        expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingJobsError: null });
        await expect.poll(() => get().trainingEpochs.length, { interval: 50 }).toBeGreaterThan(0);
      } finally { dom.happyDOM.setURL(origin); await get().selectTrainingJob(finished); await line.close(); }
    });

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
    });

    it("stay when the service is gone, and the reader is told why", async () => {
      await follow(finished);
      const before = get().trainingJobs;
      dom.happyDOM.setURL(gone);
      await get().loadTrainingJobs();
      expect(get().trainingJobsError).toBe(await refusal("/api/training/jobs"));
      expect(get()).toMatchObject({ trainingJobsLoading: false, trainingJobId: finished });
      expect(get().trainingJobs).toBe(before);
    });
  });

  describe("chosen", () => {
    it("must be among those listed", async () => {
      await get().selectTrainingJob(running);
      expect(get()).toMatchObject({ trainingJobsError: "Training job is not in the retained list", trainingJobId: null });
      expect(requests).toEqual([]);

      await follow(finished);
      await get().selectTrainingJob(FORGOTTEN);
      expect(get()).toMatchObject({ trainingJobsError: "Training job is not in the retained list", trainingJobId: finished });
      await get().selectTrainingJob(finished);
      expect(get()).toMatchObject({ trainingJobsError: null, trainingJobId: finished });
    });

    it("let go of the events of the one followed before", async () => {
      const line = await wire(origin);
      try {
        await followOver(line);
        await get().selectTrainingJob(finished);
        await expect.poll(line.open, { interval: 20 }).toBe(0);
      } finally { dom.happyDOM.setURL(origin); await line.close(); }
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
    });

    it("leave the followed run in place when the service is gone, and the reader is told why", async () => {
      await follow(finished);
      dom.happyDOM.setURL(gone);
      await get().selectTrainingJob(running);
      expect(get().trainingJobsError).toBe(await refusal(`/api/training/status/${running}`));
      expect(get().trainingJobId).toBe(finished);
    });
  });

  describe("started", () => {
    beforeEach(() => { get().setTrainingConfig("epochs", 1); });

    /** The two ways to start a run. */
    const starts: [string, () => Promise<void>][] = [
      ["new", () => get().startTraining()],
      ["from the weights of the one followed", () => get().attachTrainingWeights()],
    ];

    it("take the settings of the form, are followed to their end and are listed", async () => {
      expect(get().trainingConfig).toEqual({ ...initial.trainingConfig, epochs: 1 });
      await get().startTraining();
      const started = get().trainingJobId ?? "";
      expect([finished, running]).not.toContain(started);
      expect(get()).toMatchObject({ trainingStatus: "running", trainingObservedConfig: { epochs: 1 }, error: null });
      // By this key the page knows later whether its settings are still those of the run.
      expect(get().trainingExperimentKey).toBe(studioTrainingKey(get().trainingConfig));
      await expect.poll(() => get().trainingStatus, { interval: 50 }).toBe("completed");
      expect(get().trainingEpochs).toHaveLength(1);
      await expect.poll(() => get().trainingJobs.find((job) => job.job_id === started)?.status, { interval: 50 }).toBe("completed");
      // It was listed as soon as it had started, before its end was read.
      expect(requests.indexOf(JOBS)).toBeGreaterThan(requests.indexOf(START));
      expect(requests.indexOf(JOBS)).toBeLessThan(requests.indexOf(statusOf(started)));
    });

    it("are not doubled while one is running", async () => {
      await follow(running);
      requests.length = 0;
      await get().startTraining();
      expect(asked(START)).toBe(0);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running" });
    });

    it.each(starts)("take the place of a run chosen before (%s)", async (_, start) => {
      await follow(finished);
      const answer = holdAnswer(statusOf(running));
      const choice = get().selectTrainingJob(running);
      await answer.answered;
      expect(get().trainingPreregistrationVerdict).not.toBeNull();
      await start();
      const started = get().trainingJobId;
      // What the page showed of the run before goes with it.
      expect(get()).toMatchObject({ trainingEpochs: [], trainingPreregistrationVerdict: null });
      answer.release();
      await choice;
      expect(get().trainingJobId).toBe(started);
      expect([finished, running]).not.toContain(started);
      await get().stopTraining();
    });

    it.each(starts)("let go of the events of the run followed before (%s)", async (_, start) => {
      const line = await wire(origin);
      try {
        await followOver(line);
        // The answer to a stop can tell the page of the end before the events do; until they do, they stay open.
        useStudioStore.setState({ trainingStatus: "stopped" });
        await start();
        await expect.poll(line.open, { interval: 20 }).toBe(0);
      } finally { dom.happyDOM.setURL(origin); await line.close(); }
    });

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
      await expect.poll(listed, { interval: 50 }).toHaveLength(before.length + 1);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });
      await stopTraining(listed().at(-1) ?? "");
    });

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
      const refused = { trainingStatus: "failed", error: "dataset: 'unknown' is not supported.", trainingJobId: null };
      expect(get()).toMatchObject(refused);
      // A new list brings no other run in the place of the refusal.
      await get().loadTrainingJobs();
      expect(get()).toMatchObject(refused);
    });
  });

  describe("stopped", () => {
    it("must be followed first", async () => {
      await get().stopTraining();
      expect(requests).toEqual([]);
    });

    it("end where they are, and a finished one stays finished", async () => {
      await follow(finished);
      const { trainingPreregistrationVerdict: shown } = get();
      get().setTrainingConfig("epochs", 1_000_000);
      get().setTrainingConfig("preregistration", { metric: "val_accuracy", threshold: 0, rationale: "Any accuracy will do." });
      requests.length = 0;
      await get().startTraining();
      const started = get().trainingJobId;
      expect([shown === null, get().trainingPreregistrationVerdict]).toEqual([false, null]);
      useStudioStore.setState({ trainingPreregistrationVerdict: shown });
      await expect.poll(() => get().trainingEpochs.length, { interval: 50 }).toBeGreaterThan(0);
      // The events tell of the end while the answer to the stop, "stopping", is still on its way.
      const answer = holdAnswer(STOP);
      const stop = get().stopTraining();
      await answer.answered;
      expect(get().trainingStatus).toBe("running");
      await expect.poll(() => get().trainingStatus, { interval: 50 }).toBe("stopped");
      answer.release();
      await stop;
      expect(get()).toMatchObject({ trainingJobId: started, trainingStatus: "stopped", error: null });
      await expect.poll(() => get().trainingJobs.find((job) => job.job_id === started)?.status, { interval: 50 }).toBe("stopped");
      // A run that did not reach its end has no verdict, registered or not, and says nothing of the one shown.
      expect(get().trainingPreregistrationVerdict).toBe(shown);

      await get().selectTrainingJob(finished);
      await get().stopTraining();
      expect(asked(STOP)).toBe(2);
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "completed", error: null });
    });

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
    });

    it("say nothing late about the stop of a run that was chosen again, or that is no longer on screen", async () => {
      await follow(running);
      useStudioStore.setState({ trainingJobId: FORGOTTEN });
      const refusal = holdAnswer(STOP);
      const refused = get().stopTraining();
      await refusal.answered;
      // Another run is chosen meanwhile, and then the one to be stopped is on screen again.
      await get().selectTrainingJob(running);
      useStudioStore.setState({ trainingJobId: FORGOTTEN });
      refusal.release();
      await refused;
      expect(get()).toMatchObject({ trainingStatus: "running", error: null });

      useStudioStore.setState({ trainingJobId: FORGOTTEN });
      const lost = holdAnswer(STOP);
      const other = get().stopTraining();
      await lost.answered;
      useStudioStore.setState({ trainingJobId: running });
      lost.release();
      await other;
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });

      // The service says of a finished run that it has ended, which the page writes for the run on screen alone.
      const asStillRunning = { trainingJobId: finished, trainingStatus: "running" };
      useStudioStore.setState(asStillRunning);
      const outcome = holdAnswer(STOP);
      const stopped = get().stopTraining();
      await outcome.answered;
      useStudioStore.setState({ trainingJobId: running });
      outcome.release();
      await stopped;
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", error: null });

      useStudioStore.setState(asStillRunning);
      const again = holdAnswer(STOP);
      const stoppedAgain = get().stopTraining();
      await again.answered;
      await get().selectTrainingJob(running);
      useStudioStore.setState(asStillRunning);
      again.release();
      await stoppedAgain;
      expect(get()).toMatchObject({ ...asStillRunning, error: null });
    });

    it("say it at once when the service has begun to stop them", async () => {
      get().setTrainingConfig("epochs", 1_000_000);
      await get().startTraining();
      await get().stopTraining();
      expect(["stopping", "stopped"]).toContain(get().trainingStatus);
      await expect.poll(() => get().trainingStatus, { interval: 50 }).toBe("stopped");
    });

    it("go on when the service is gone, and the reader is told why", async () => {
      await follow(running);
      dom.happyDOM.setURL(gone);
      await get().stopTraining();
      expect(get().error).toBe(await refusal("/api/training/stop"));
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running" });
    });
  });

  /**
   * Follow a run whose events are kept from the page, beside an observer that asks for the same events
   * after the page: once the observer has been told how they end, so has the page.
   *
   * @param job - The run.
   * @returns How to let the events through; it tells how they ended.
   */
  async function followKept(job: string): Promise<() => Promise<string>> {
    const page = holdAnswer(eventsOf(job));
    await get().selectTrainingJob(job);
    await page.answered;
    const observer = holdAnswer(eventsOf(job));
    const ended = new Promise<string>((resolve) => {
      connectStudioTrainingEventSource(job, { onEpoch: () => undefined, onDisconnected: () => { resolve("lost"); },
        onError: () => { resolve("failed"); }, onTerminal: resolve });
    });
    await observer.answered;
    return async () => {
      page.release();
      observer.release();
      const end = await ended;
      await dom.happyDOM.waitUntilComplete();
      return end;
    };
  }

  describe("followed by their events", () => {
    const CRITERION = { metric: "conversion_accuracy_drop", threshold: 1, rationale: "Any drop will do." } as const;
    const listedAs = (job: string | null) => get().trainingJobs.find((entry) => entry.job_id === job)?.status;

    it("end with the verdict and the conversion the service has sealed", async () => {
      get().setTrainingConfig("epochs", 1);
      get().setTrainingConfig("model_kind", "qcfs_conversion");
      get().setTrainingConfig("preregistration", CRITERION);
      await get().startTraining();
      const started = get().trainingJobId ?? "";
      expect(get()).toMatchObject({ trainingPreregistrationVerdict: null, trainingConversionResult: null });
      await expect.poll(() => listedAs(started), { timeout: hostTime(240_000), interval: 50 }).toBe("completed");
      expect(get()).toMatchObject({ trainingStatus: "completed", trainingJobsError: null,
        trainingPreregistrationVerdict: { metric: CRITERION.metric, threshold: CRITERION.threshold, passed: true } });
      expect(get().trainingConversionResult).not.toBeNull();
      const { trainingPreregistrationVerdict: verdict, trainingConversionResult: conversion } = get();
      await get().selectTrainingJob(started);
      expect(get()).toMatchObject({ trainingPreregistrationVerdict: verdict, trainingConversionResult: conversion });
    });

    it("show the epochs of the followed run alone", async () => {
      await follow(running);
      const epochs = get().trainingEpochs;
      expect(epochs.map((metrics) => metrics.epoch)).toEqual(epochs.map((_, index) => index + (epochs[0]?.epoch ?? 0)));
      useStudioStore.setState({ trainingJobId: finished });
      const shown = get().trainingEpochs.length;
      const arrivals: number[] = [];
      const other = connectStudioTrainingEventSource(running, {
        onEpoch: () => { arrivals.push(performance.now()); }, onDisconnected: () => undefined, onError: () => undefined, onTerminal: () => undefined,
      });
      try {
        // The service looks for new epochs once a second, so by then the store's own stream has had some as well.
        await expect.poll(() => (arrivals.at(-1) ?? 0) - (arrivals[0] ?? 0), { interval: 20 }).toBeGreaterThan(2_100);
      } finally { other.close(); }
      expect(get().trainingEpochs).toHaveLength(shown);
    });

    it("stay ended when their events are cut off after the end", async () => {
      const line = await wire(origin);
      try {
        dom.happyDOM.setURL(line.origin);
        await get().loadTrainingJobs();
        // The page can learn of the end from an answer before the events tell it; these never do, so the loss comes first.
        const deliver = await followKept(running);
        useStudioStore.setState({ trainingStatus: "stopped" });
        line.cut();
        expect(await deliver()).toBe("lost");
        expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "stopped", error: null });
      } finally { dom.happyDOM.setURL(origin); await line.close(); }
    });

    it("do not overrule the end the page already has from the service", async () => {
      await get().loadTrainingJobs();
      const deliver = await followKept(finished);
      // A worker can write that it completed and still be recorded as interrupted, when the service ends before it is sealed.
      useStudioStore.setState({ trainingStatus: "interrupted" });
      expect(await deliver()).toBe("completed");
      expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "interrupted", error: null });
    });

    it("say why one failed, and list it as failed", async () => {
      const before = await candidateWorkers(server);
      get().setTrainingConfig("epochs", 1_000_000);
      await get().startTraining();
      const started = get().trainingJobId;
      if (started === null) throw new Error("The worker had no job.");
      const own = async () => (await candidateWorkers(server)).filter((id) => !before.includes(id));
      await expect.poll(own, { interval: 50 }).toHaveLength(1);
      for (const id of await own()) process.kill(id, "SIGKILL");
      await expect.poll(() => get().trainingStatus, { interval: 50 }).toBe("failed");
      const said = get().trainingRunNotice;
      expect(said).toMatch(/\S/);
      await expect.poll(() => listedAs(started), { interval: 50 }).toBe("failed");
      // Whoever waits for such a run to complete is told at once how it ended and why.
      const waiting = jobReaches(() => fetchTrainingStatus(started), "completed").then(() => "completed", String);
      const { error } = await fetchTrainingStatus(started);
      let timer: ReturnType<typeof setTimeout> | undefined;
      const late = new Promise<string>((resolve) => {
        timer = setTimeout(resolve, hostTime(120_000), "still waiting");
      });
      const result = await Promise.race([waiting, late]).finally(() => { clearTimeout(timer); });
      expect(result).toBe(`Error: The job is failed, not completed; the service says: ${String(error)}`);
      expect(error).toMatch(/\S/);
      expect(said).toBe(error);

      // The stored reason is visible before replay. Only the list changes when the stream ends.
      const retained = { trainingStatus: "failed", trainingRunNotice: error, error: null };
      await get().selectTrainingJob(started);
      const lists = asked(JOBS);
      expect(get()).toMatchObject(retained);
      await expect.poll(() => [asked(JOBS), get().trainingJobsLoading], { interval: 20 })
        .toEqual([lists + 1, false]);
      expect(get()).toMatchObject(retained);

      // Another choice fails to load while the original event is in flight. A late
      // event must not start a list refresh that would erase the new read error.
      const deliver = await followKept(started);
      expect(get()).toMatchObject(retained);
      dom.happyDOM.setURL(gone);
      await get().selectTrainingJob(running);
      expect(get().trainingJobsError).toBe(await refusal(`/api/training/status/${running}`));
      dom.happyDOM.setURL(origin);
      const afterRefusal = get();
      requests.length = 0;
      expect(await deliver()).toBe("failed");
      expect(requests).toEqual([]);
      expect(get()).toBe(afterRefusal);

      await get().selectTrainingJob(running);
      await expect.poll(() => get().trainingEpochs.length).toBeGreaterThan(0);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingRunNotice: null, error: null });

      // A former user's failure must not appear after the reader has signed out.
      const answer = holdAnswer(statusOf(started));
      const pending = get().selectTrainingJob(started);
      await answer.answered;
      await get().logoutBrowserUser();
      const signedOut = get();
      expect(signedOut).toMatchObject({ trainingJobId: null, trainingStatus: "idle", trainingRunNotice: null });
      requests.length = 0;
      answer.release();
      await pending;
      await dom.happyDOM.waitUntilComplete();
      expect(requests).toEqual([]);
      expect(get()).toBe(signedOut);
    });

    it("say nothing of their end, or of its loss, once another run is followed", async () => {
      await get().loadTrainingJobs();
      const deliver = await followKept(finished);
      useStudioStore.setState({ trainingJobId: running, trainingStatus: "running" });
      requests.length = 0;
      expect(await deliver()).toBe("completed");
      expect(requests).toEqual([]);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingEpochs: [] });

      const line = await wire(origin);
      try {
        dom.happyDOM.setURL(line.origin);
        const deliver = await followKept(running);
        useStudioStore.setState({ trainingJobId: finished, trainingStatus: "stopping" });
        line.cut();
        expect(await deliver()).toBe("lost");
        expect(get()).toMatchObject({ trainingJobId: finished, trainingStatus: "stopping" });
      } finally { dom.happyDOM.setURL(origin); await line.close(); }
    });

    it("say why the verdict of a run that ended could not be read", async () => {
      get().setTrainingConfig("epochs", 1);
      const leave = useStudioStore.subscribe((state) => { if (state.trainingStatus === "completed") dom.happyDOM.setURL(gone); });
      await get().startTraining();
      const started = get().trainingJobId ?? "";
      try { await expect.poll(() => get().trainingJobsError, { timeout: hostTime(180_000), interval: 50 }).not.toBeNull(); } finally { leave(); }
      expect(get().trainingJobsError).toBe(await refusal(`/api/training/status/${started}`));
      expect(get()).toMatchObject({ trainingJobId: started, trainingStatus: "completed" });
    });

    it("say nothing of a verdict, read or not, once another run is followed", async () => {
      await get().loadTrainingJobs();
      const events = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await events.answered;
      const answer = holdAnswer(statusOf(finished));
      events.release();
      await answer.answered;
      await get().selectTrainingJob(running);
      requests.length = 0;
      answer.release();
      await expect.poll(() => get().trainingEpochs.length, { interval: 20 }).toBeGreaterThan(0);
      expect(get()).toMatchObject({ trainingJobId: running, trainingJobsError: null, trainingPreregistrationVerdict: null });
      expect(requests).toEqual([]);

      const again = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await again.answered;
      requests.length = 0;
      dom.happyDOM.setURL(gone);
      again.release();
      while (asked(statusOf(finished)) === 0) await new Promise((resolve) => { setImmediate(resolve); });
      useStudioStore.setState({ trainingJobId: running });
      await dom.happyDOM.waitUntilComplete();
      expect(get().trainingJobsError).toBeNull();
    });

    it("are listed again until the list on screen has their end", async () => {
      await get().loadTrainingJobs();
      const deliver = await followKept(finished);
      // The list on screen is from before the end, and the reader's own refresh takes the place of the first reading, but fails.
      useStudioStore.setState({ trainingJobs: get().trainingJobs.map((job) => job.job_id === finished ? { ...job, status: "running" } : job) });
      const first = holdAnswer(JOBS);
      requests.length = 0;
      const end = deliver();
      await first.answered;
      dom.happyDOM.setURL(gone);
      await get().loadTrainingJobs();
      dom.happyDOM.setURL(origin);
      expect(listedAs(finished)).toBe("running");
      first.release();
      expect(await end).toBe("completed");
      await expect.poll(() => listedAs(finished), { interval: 20 }).toBe("completed");
      expect(asked(JOBS)).toBe(3);
      expect(get().trainingJobsError).toBeNull();
    });

    it("are not listed again once another run is followed", async () => {
      await get().loadTrainingJobs();
      const events = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await events.answered;
      const list = holdAnswer(JOBS);
      events.release();
      await list.answered;
      // A later refresh that fails leaves the list on screen without the end, for which it would be read again.
      dom.happyDOM.setURL(gone);
      await get().loadTrainingJobs();
      dom.happyDOM.setURL(origin);
      useStudioStore.setState({ trainingJobs: get().trainingJobs.map((job) => job.job_id === finished ? { ...job, status: "running" } : job) });
      await get().selectTrainingJob(running);
      requests.length = 0;
      list.release();
      await passReading();
      expect(asked(JOBS)).toBe(0);
      expect(listedAs(finished)).toBe("running");
    });

    it("ask for the list once when it can no longer be read after the end", async () => {
      await get().loadTrainingJobs();
      const events = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await events.answered;
      // The run is not in the list on screen, and the service goes away once its status has been read.
      useStudioStore.setState({ trainingJobs: [] });
      const leave = useStudioStore.subscribe(() => { if (asked(statusOf(finished)) > 0) dom.happyDOM.setURL(gone); });
      requests.length = 0;
      events.release();
      try { await expect.poll(() => get().trainingJobsError, { interval: 20 }).not.toBeNull(); } finally { leave(); }
      // A list that is still awaited is asked for every quarter of a second.
      await new Promise((resolve) => { setTimeout(resolve, 1_000); });
      expect(asked(JOBS)).toBe(1);
      expect(get().trainingJobsError).toBe(await refusal("/api/training/jobs"));
    });

    it("show their end also when the list cannot be read for a while, and are not asked for without end", async () => {
      await get().loadTrainingJobs();
      const events = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await events.answered;
      // The list on screen is from before the end, and the service goes away once its status has been read.
      useStudioStore.setState({ trainingJobs: get().trainingJobs.map((job) => job.job_id === finished ? { ...job, status: "running" } : job) });
      const leave = useStudioStore.subscribe(() => { if (asked(statusOf(finished)) > 0) dom.happyDOM.setURL(gone); });
      requests.length = 0;
      events.release();
      try { await expect.poll(() => asked(JOBS), { interval: 50 }).toBe(40); } finally { leave(); }
      // The next reading would come after two seconds.
      await new Promise((resolve) => { setTimeout(resolve, 3_000); });
      expect(asked(JOBS)).toBe(40);
      expect(get().trainingJobsError).toBe(await refusal("/api/training/jobs"));
      expect(listedAs(finished)).toBe("running");
    });

    it("keep reading epochs after a premature completion and stop only with the record", async () => {
      get().setTrainingConfig("epochs", 1_000_000);
      await get().startTraining();
      const started = get().trainingJobId ?? "";
      await expect.poll(() => get().trainingEpochs.length, { timeout: hostTime(240_000), interval: 50 }).toBeGreaterThan(0);
      const root = server?.root ?? "";
      const paths: string[] = [];
      for await (const path of glob(`jobs/**/${started}/**/training/events.jsonl`, { cwd: root })) paths.push(path);
      expect(paths).toHaveLength(1);
      const log = join(root, paths[0] ?? "");
      const premature = JSON.stringify({ event: "completed", data: {}, timestamp: 0 });
      await appendFile(log, `${premature}\n`);
      // Wait for the page to pass the misplaced line, even if older epochs were in flight.
      const prefix = (await readFile(log, "utf8")).split(premature);
      expect(prefix).toHaveLength(2);
      const earlier = (prefix[0] ?? "").split("\n").filter((line) => /"event"\s*:\s*"epoch"/.test(line)).length;
      expect(earlier).toBeGreaterThan(0);
      await expect.poll(() => get().trainingEpochs.at(-1)?.epoch, { interval: 50 }).toBeGreaterThan(earlier);
      expect(get().trainingStatus).toBe("running");
      await stopTraining(started);
      await expect.poll(() => listedAs(started), { interval: 50 }).toBe("stopped");
      expect(get()).toMatchObject({ trainingStatus: "stopped", trainingJobsError: null });
    });

    it("are listed as they are while the reader is behind, and with their end once it catches up", async () => {
      const reader = await startCandidateTestServer();
      try {
        await follow(running);
        const criterion = { metric: "val_accuracy", threshold: 0, rationale: "Any accuracy will do." } as const;
        const started = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 3, preregistration: criterion }))).job_id;
        expect(retainTrainingList(server?.root ?? "", reader, started, running)).toBe(2);
        await jobReaches(() => fetchTrainingStatus(started), "completed");
        await get().loadTrainingJobs();

        // The status and list come from the older ledger. The stream comes from the writer.
        const followWriter = async () => {
          dom.happyDOM.setURL(reader.origin);
          const status = holdAnswer(statusOf(started)), stream = holdAnswer(eventsOf(started));
          const choice = get().selectTrainingJob(started);
          await status.answered;
          dom.happyDOM.setURL(origin);
          status.release();
          await choice;
          await stream.answered;
          expect(get().trainingStatus).toBe("running");
          dom.happyDOM.setURL(reader.origin);
          stream.release();
        };
        requests.length = 0;
        await followWriter();
        await expect.poll(() => get().trainingStatus, { interval: 50 }).toBe("completed");
        await expect.poll(() => asked(JOBS), { interval: 50 }).toBe(1);
        expect(asked(statusOf(started))).toBeGreaterThanOrEqual(41);
        await expect.poll(() => get().trainingJobsLoading, { interval: 20 }).toBe(false);
        expect(listedAs(started)).toBe("running");
        expect(get()).toMatchObject({ trainingPreregistrationVerdict: null, trainingJobsError: null });

        const late = asked(statusOf(started)), since = Date.now();
        await passReading(5_000);
        expect(asked(statusOf(started)) - late).toBeLessThanOrEqual(1 + (Date.now() - since) / 2_000);
        const read = asked(statusOf(started));
        await followWriter();
        await expect.poll(() => asked(statusOf(started)), { interval: 20 }).toBeGreaterThan(read + 2);
        expect(get().trainingStatus).toBe("completed");
        dom.happyDOM.setURL(origin);
        await get().selectTrainingJob(running);
        requests.length = 0;
        await passReading(3_000);
        expect([asked(statusOf(started)), asked(JOBS)]).toEqual([0, 0]);

        await followWriter();
        await expect.poll(() => asked(JOBS), { interval: 50 }).toBe(1);
        await expect.poll(() => get().trainingJobsLoading, { interval: 20 }).toBe(false);
        expect(listedAs(started)).toBe("running");
        dom.happyDOM.setURL(origin);
        await expect.poll(() => listedAs(started), { interval: 50 }).toBe("completed");
        expect(get().trainingPreregistrationVerdict).toMatchObject({ metric: criterion.metric, passed: true });
        expect(get().trainingJobsError).toBeNull();
      } finally {
        dom.happyDOM.setURL(origin);
        await reader.stop();
      }
    });
  });

  it("are let go when a checkpoint takes their place, even one of the same run", async () => {
    const checkpoint = await (await downloadTrainingCheckpoint(running)).text();
    const line = await wire(origin);
    try {
      await followOver(line);
      await get().importTrainingCheckpointText(checkpoint);
      expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "checkpoint:running", trainingEpochs: [], error: null });
      await expect.poll(line.open, { interval: 20 }).toBe(0);
      expect(get()).toMatchObject({ trainingStatus: "checkpoint:running", trainingEpochs: [], error: null });
    } finally { dom.happyDOM.setURL(origin); await line.close(); }
  });

  it("say nothing late of their verdict to a checkpoint of the same run", async () => {
    const checkpoint = await (await downloadTrainingCheckpoint(finished)).text();
    await get().loadTrainingJobs();
    const events = holdAnswer(eventsOf(finished));
    await get().selectTrainingJob(finished);
    await events.answered;
    const verdict = holdAnswer(statusOf(finished));
    events.release();
    await verdict.answered;
    await get().importTrainingCheckpointText(checkpoint);
    const imported = get();
    expect(imported).toMatchObject({ trainingJobId: finished, trainingStatus: "checkpoint:completed", trainingPreregistrationVerdict: null });
    requests.length = 0;
    verdict.release();
    await dom.happyDOM.waitUntilComplete();
    expect(get()).toBe(imported);
    expect(requests).toEqual([]);
  });

  describe("are let go when the reader signs out", () => {
    const SIGNED_OUT = { trainingJobId: null, trainingStatus: "idle", trainingJobs: [], trainingEpochs: [], trainingJobsLoading: false,
      trainingJobsError: null, trainingRunNotice: null, trainingWeightAttach: null, trainingWeightRestorePlan: null, error: null };
    let checkpoint = "";

    beforeAll(async () => { checkpoint = await (await downloadTrainingCheckpoint(finished)).text(); });

    it("with their events", async () => {
      const line = await wire(origin);
      try {
        await followOver(line);
        await get().logoutBrowserUser();
        await expect.poll(line.open, { interval: 50 }).toBe(0);
        expect(get()).toMatchObject(SIGNED_OUT);
      } finally { dom.happyDOM.setURL(origin); await line.close(); }
    });

    /** What the reader can have asked for: the request, the run on screen when it is needed, and the action. */
    const asks: [string, () => string, () => string, () => Promise<void>][] = [
      ["the list", () => JOBS, () => finished, () => get().loadTrainingJobs()],
      ["another run", () => statusOf(running), () => finished, () => get().selectTrainingJob(running)],
      ["a run the service has lost", () => statusOf(FORGOTTEN), () => finished, () => get().selectTrainingJob(FORGOTTEN)],
      ["a new run", () => START, () => finished, () => get().startTraining()],
      ["a new run the service refuses", () => START, () => finished, () => { get().setTrainingConfig("dataset", "unknown"); return get().startTraining(); }],
      ["a run from the weights of the one on screen", () => ATTACH, () => finished, () => get().attachTrainingWeights()],
      ["a run from weights the service has lost", () => ATTACH, () => FORGOTTEN, () => get().attachTrainingWeights()],
      ["the end of a run", () => STOP, () => finished, () => get().stopTraining()],
      ["the end of a run the service has lost", () => STOP, () => FORGOTTEN, () => get().stopTraining()],
      ["the settings of a checkpoint", () => IMPORT, () => finished, () => get().importTrainingCheckpointText(checkpoint)],
      ["the settings of a checkpoint that was changed", () => IMPORT, () => finished, () => get().importTrainingCheckpointText(checkpoint.replace(/("checkpoint_sha256":\s*")[0-9a-f]{8}/, "$100000000"))],
    ];
    it.each(asks)("and the late answer to what they asked last, %s, changes nothing", async (_, line, shown, ask) => {
      await get().loadTrainingJobs();
      const [listing] = get().trainingJobs;
      if (listing === undefined) throw new Error("No run is listed.");
      // The run on screen has ended for the page, whose events ask for nothing any more.
      useStudioStore.setState({ trainingJobs: [...get().trainingJobs, { ...listing, job_id: FORGOTTEN }], trainingJobId: shown(), trainingStatus: "completed" });
      get().setTrainingConfig("epochs", 1);
      const answer = holdAnswer(line());
      const late = ask();
      await answer.answered;
      await get().logoutBrowserUser();
      expect(get()).toMatchObject(SIGNED_OUT);
      const left = get();
      requests.length = 0;
      answer.release();
      await late;
      await dom.happyDOM.waitUntilComplete();
      // Not a single field was written, and nothing was asked of the service for a reader who has gone.
      expect(get()).toBe(left);
      expect(requests).toEqual([]);
    });

    it("and neither the verdict of the run on screen nor a checkpoint still being read changes anything", async () => {
      await get().loadTrainingJobs();
      const events = holdAnswer(eventsOf(finished));
      await get().selectTrainingJob(finished);
      await events.answered;
      const verdict = holdAnswer(statusOf(finished));
      events.release();
      await verdict.answered;
      let read: (text: string) => void = () => undefined;
      const slow = get().importTrainingCheckpointText(new Promise((resolve) => { read = resolve; }));
      await get().logoutBrowserUser();
      const left = get();
      requests.length = 0;
      read(checkpoint);
      verdict.release();
      await slow;
      await dom.happyDOM.waitUntilComplete();
      expect(get()).toBe(left);
      expect(requests).toEqual([]);
    });
  });
});
