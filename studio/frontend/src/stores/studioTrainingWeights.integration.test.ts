// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Checkpoints and weights of training runs on the live Studio service

// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { attachTrainingWeights, attachTrainingWeightsLive, downloadTrainingCheckpoint, fetchTrainingStatus, restoreTrainingWeights, startTraining, stopTraining } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { studioTrainingKey } from "../studioExperimentKey";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import { useStudioStore } from "./studio";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The address of the live service. */
let origin = "";
/** A finished run, one that goes on for as long as these cases take, and the finished run's checkpoint. */
let finished = "", running = "", checkpoint = "";
/** Every request of the page as it leaves, by method and path. */
const requests: string[] = [];
/** The requests whose answer is kept from the page: told once it has arrived, let through once released. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every kept answer through; also after a case that failed before it did, so that no later case waits. */
const releases: (() => void)[] = [];
/** The files the page saved, each read while its address was live. */
const saved: { name: string; text: Promise<string> }[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The saved file has no content.");
  saved.push({ name: anchor.download, text: payload.text() });
};

/** A run the service no longer has, as after it lost its records. */
const FORGOTTEN = "sj_0000000000000000";
const ATTACH = "POST /api/studio/training/weight-restore/attach", JOBS = "GET /api/training/jobs";
const asked = (line: string) => requests.filter((request) => request === line).length;

beforeAll(async () => {
  server = await startCandidateTestServer();
  origin = server.origin;
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
  finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(finished), "completed");
  checkpoint = await (await downloadTrainingCheckpoint(finished)).text();
  running = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
  await new Promise<void>((resolve, reject) => {
    const events = connectStudioTrainingEventSource(running, {
      onEpoch: () => { events.close(); resolve(); },
      onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
      onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
    });
  });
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
});

beforeEach(() => { requests.length = 0; saved.length = 0; dom.happyDOM.setURL(origin); });
afterEach(async () => {
  holds.clear();
  for (const release of releases.splice(0)) release();
  // Signing out closes the active stream. Let pending reads finish before clearing the next page.
  await get().logoutBrowserUser();
  await dom.happyDOM.waitUntilComplete();
  expect(get().trainingJobId).toBeNull();
  await dom.happyDOM.abort();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.interceptor = original.interceptor;
  document.removeEventListener("click", watch, true);
  dom.happyDOM.setURL(origin);
  if (running !== "") await stopTraining(running);
  settings.requestHeaders = original.headers;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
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
 * What the client itself says of a request that fails.
 *
 * @param request - The request.
 * @returns Its message.
 */
async function refusal(request: Promise<unknown>): Promise<string> {
  try { await request; } catch (error: unknown) { if (error instanceof Error && error.message !== "") return error.message; }
  throw new Error("The request was not refused.");
}

describe("the checkpoint of a run", () => {
  it("is saved as the service wrote it, once a run is followed", async () => {
    await get().exportTrainingCheckpoint();
    expect([requests, saved]).toEqual([[], []]);

    useStudioStore.setState({ trainingJobId: finished });
    await get().exportTrainingCheckpoint();
    expect(saved.map((file) => file.name)).toEqual([`training_checkpoint_${finished}.json`]);
    const text = await (saved[0]?.text ?? "");
    expect(parseStudioJson(text)).toMatchObject({ job_id: finished, status: "completed" });
    // The service dates every document and seals the date with it; all else is the same to the character.
    const undated = (document: string) => document.replace(/"(generated_at_utc|checkpoint_sha256)":\s*"[^"]+"/g, '"$1":""');
    expect(undated(text)).toBe(undated(checkpoint));
    expect(get().error).toBeNull();
  });

  it("is not saved when the service has none, and the reader is told why", async () => {
    useStudioStore.setState({ trainingJobId: FORGOTTEN });
    await get().exportTrainingCheckpoint();
    expect(get().error).toBe(await refusal(downloadTrainingCheckpoint(FORGOTTEN)));
    expect(saved).toEqual([]);
  });

  it("brings its settings and the plan of its weights back into the form", async () => {
    get().setTrainingConfig("epochs", 7);
    get().setTrainingConfig("model_kind", "qcfs_conversion");
    get().setTrainingConfig("target_profile", "ice40_up5k");
    expect(trainingRequestBody(get().trainingConfig).model_kind).toBe("qcfs_conversion");
    await get().importTrainingCheckpointText(checkpoint);
    expect(trainingRequestBody(get().trainingConfig)).toStrictEqual(
      trainingRequestBody({ ...initial.trainingConfig, epochs: 1, seed: 0, max_grad_norm: 1 }),
    );
    expect(get()).toMatchObject({ error: null, activeTab: "train", trainingJobId: finished, trainingStatus: "checkpoint:completed",
      trainingConfig: { epochs: 1 }, trainingWeightRestorePlan: { source_job_id: finished } });
  });

  it("changes nothing when it cannot be read, or the service refuses it", async () => {
    useStudioStore.setState({ trainingJobId: running, trainingStatus: "running" });
    const settingsBefore = get().trainingConfig;
    await get().importTrainingCheckpointText("not a checkpoint");
    expect(get().error).toMatch(/^Training checkpoint JSON is invalid: /);
    expect(requests).toEqual([]);

    const changed = JSON.stringify({ ...parseStudioJson(checkpoint) as object, checkpoint_sha256: "0".repeat(64) });
    await get().importTrainingCheckpointText(changed);
    expect(requests).toEqual(["POST /api/training/checkpoint/import"]);
    expect(get().error).toMatch(/\S/);
    expect(get().error).not.toMatch(/^Training checkpoint JSON is invalid: /);
    expect(get()).toMatchObject({ trainingJobId: running, trainingStatus: "running", trainingConfig: settingsBefore, trainingWeightRestorePlan: null });

    // A file the browser cannot read need not come with a reason.
    await get().importTrainingCheckpointText(Promise.reject(new Error("")));
    expect(get()).toMatchObject({ error: "Training checkpoint import failed", trainingJobId: running, trainingStatus: "running" });
  });

  it("gives way to the one chosen after it, read or not", async () => {
    let read: (text: string) => void = () => undefined;
    const slow = get().importTrainingCheckpointText(new Promise((resolve) => { read = resolve; }));
    await get().importTrainingCheckpointText("not a checkpoint");
    const said = get().error;
    read(checkpoint);
    await slow;
    expect([requests, get().error, get().trainingWeightRestorePlan]).toEqual([[], said, null]);

    const answer = holdAnswer("POST /api/training/checkpoint/import");
    const late = get().importTrainingCheckpointText(checkpoint);
    await answer.answered;
    await get().importTrainingCheckpointText("not a checkpoint");
    answer.release();
    await late;
    expect(get()).toMatchObject({ error: said, trainingWeightRestorePlan: null, trainingJobId: null });

    let refuse: (reason: Error) => void = () => undefined;
    const unread = get().importTrainingCheckpointText(new Promise((_, reject) => { refuse = reject; }));
    await get().importTrainingCheckpointText(checkpoint);
    refuse(new Error("The file could not be read."));
    await unread;
    expect(get()).toMatchObject({ error: null, trainingJobId: finished });
  });
});

describe("the weights of a run", () => {
  it("are verified against their plan, and the verification is saved", async () => {
    await get().verifyTrainingWeightRestoreArtifact();
    expect([requests, get().error]).toEqual([[], "No training weight restore plan is available."]);
    get().exportTrainingWeightRestoreVerification();
    expect([saved, get().error]).toEqual([[], "No verified training weight artefact is available for export."]);

    await get().importTrainingCheckpointText(checkpoint);
    await get().verifyTrainingWeightRestoreArtifact();
    const { trainingWeightRestorePlan: plan, trainingWeightRestoreVerification: verification } = get();
    expect(plan).not.toBeNull();
    expect(verification).toMatchObject({ status: "verified", source_job_id: finished,
      actual_sha256: plan?.weights_artifact.sha256, size_bytes: plan?.weights_artifact.size_bytes });
    useStudioStore.setState({ error: "An earlier failure." });
    get().exportTrainingWeightRestoreVerification();
    expect(get().error).toBeNull();
    expect(saved).toHaveLength(1);
    expect(saved[0]?.name).toContain(finished);
    expect(parseStudioJson(await (saved[0]?.text ?? ""))).toMatchObject({ source_job_id: finished, verification });

    // A page without a body has no place for a download link.
    const { body } = document;
    body.remove();
    try { get().exportTrainingWeightRestoreVerification(); } finally { document.documentElement.append(body); }
    expect(get().error).toMatch(/\S/);
    expect(saved).toHaveLength(1);
  });

  it("are not verified when they differ from their plan, or the service has none", async () => {
    await get().importTrainingCheckpointText(checkpoint);
    const plan = get().trainingWeightRestorePlan;
    if (plan === null) throw new Error("The checkpoint has no weights.");
    await get().verifyTrainingWeightRestoreArtifact();
    useStudioStore.setState({ trainingWeightRestorePlan: { ...plan, weights_artifact: { ...plan.weights_artifact, sha256: "0".repeat(64) } } });
    await get().verifyTrainingWeightRestoreArtifact();
    expect(get()).toMatchObject({ error: "Training weight artefact SHA-256 mismatch.", trainingWeightRestoreVerification: null });

    useStudioStore.setState({ trainingWeightRestorePlan: { ...plan, source_job_id: FORGOTTEN }, error: null });
    await get().verifyTrainingWeightRestoreArtifact();
    expect(get().error).toMatch(/\S/);
    expect(get().trainingWeightRestoreVerification).toBeNull();
  });

  it("are verified for the plan on screen alone, whatever becomes of an earlier one", async () => {
    await get().loadTrainingJobs();
    await get().importTrainingCheckpointText(checkpoint);
    const plan = get().trainingWeightRestorePlan;
    if (plan === null) throw new Error("The checkpoint has no weights.");
    const artefact = (run: string) => `GET /api/studio/jobs/${run}/artifacts/${plan.weights_artifact.relative_path}`;
    const answer = holdAnswer(artefact(finished));
    const late = get().verifyTrainingWeightRestoreArtifact();
    await answer.answered;
    await get().selectTrainingJob(running);
    answer.release();
    await late;
    expect(get()).toMatchObject({ trainingWeightRestorePlan: null, trainingWeightRestoreVerification: null, error: null });

    useStudioStore.setState({ trainingWeightRestorePlan: { ...plan, source_job_id: FORGOTTEN } });
    const refused = holdAnswer(artefact(FORGOTTEN));
    const lost = get().verifyTrainingWeightRestoreArtifact();
    await refused.answered;
    await get().selectTrainingJob(running);
    refused.release();
    await lost;
    expect(get()).toMatchObject({ trainingWeightRestoreVerification: null, error: null });
  });

  it("are not saved as verified when the verification belongs to another plan, and the reader is told why", async () => {
    await get().importTrainingCheckpointText(checkpoint);
    await get().verifyTrainingWeightRestoreArtifact();
    const plan = get().trainingWeightRestorePlan;
    if (plan === null) throw new Error("The checkpoint has no weights.");
    useStudioStore.setState({ trainingWeightRestorePlan: { ...plan, source_job_id: running } });
    get().exportTrainingWeightRestoreVerification();
    expect(get().error).toBe("Training weight restore verification source job mismatch.");
    expect(saved).toEqual([]);
  });

  it("are restored by the service, which needs a run that has some", async () => {
    await get().materializeTrainingWeights();
    expect([requests, get().error]).toEqual([[], "No completed training job is available."]);

    useStudioStore.setState({ trainingJobId: finished });
    await get().materializeTrainingWeights();
    const restored = get().trainingWeightMaterialization;
    expect(restored).toMatchObject({ source_job_id: finished, status: "completed", materialization: { weights_sha256: expect.any(String) as string } });
    expect(get().error).toBeNull();

    useStudioStore.setState({ trainingJobId: FORGOTTEN });
    await get().materializeTrainingWeights();
    expect(get().error).toBe(await refusal(restoreTrainingWeights(FORGOTTEN)));
    expect(get().trainingWeightMaterialization).toEqual(restored);
  });

  it("are given to a run that goes on, once they have been restored", async () => {
    const needed = "A running target job and a verified source are required.";
    await get().liveAttachTrainingWeights();
    expect([requests, get().error]).toEqual([[], needed]);
    useStudioStore.setState({ trainingJobId: running, error: null });
    await get().liveAttachTrainingWeights();
    expect([requests, get().error]).toEqual([[], needed]);

    useStudioStore.setState({ trainingJobId: finished });
    await get().materializeTrainingWeights();
    await get().loadTrainingJobs();
    await get().selectTrainingJob(running);
    await get().liveAttachTrainingWeights();
    const attached = get().trainingWeightLiveAttach;
    expect(attached).toMatchObject({ target_job_id: running, source_job_id: finished });
    expect(get().error).toBeNull();

    useStudioStore.setState({ trainingJobId: finished });
    await get().liveAttachTrainingWeights();
    expect(get().error).toBe(await refusal(attachTrainingWeightsLive(finished, finished)));
    expect(get().trainingWeightLiveAttach).toEqual(attached);
  });
});

describe("a run from the weights of another", () => {
  it("needs a run that has ended", async () => {
    await get().attachTrainingWeights();
    expect(get().error).toBe("No completed training job is available.");
    for (const status of ["starting", "running", "stopping", "unknown", "disconnected"]) {
      useStudioStore.setState({ trainingJobId: finished, trainingStatus: status, error: null });
      await get().attachTrainingWeights();
      expect(get()).toMatchObject({ trainingStatus: status, error: null });
    }
    expect(requests).toEqual([]);
  });

  it.each(["warm_start", "exact_resume"] as const)("is started, followed to its end and listed (%s)", async (mode) => {
    get().setTrainingConfig("epochs", mode === "exact_resume" ? 2 : 1);
    useStudioStore.setState({ trainingJobId: finished, trainingStatus: "completed" });
    const form = get().trainingConfig;
    await (mode === "warm_start" ? get().attachTrainingWeights() : get().attachTrainingWeights(mode));
    const started = get().trainingJobId ?? "";
    expect(started).not.toBe(finished);
    expect(get()).toMatchObject({ error: null, trainingStatus: "running", trainingObservedConfig: form,
      trainingWeightAttach: { source_job_id: finished, job_id: started, mode }, trainingExperimentKey: studioTrainingKey(form) });
    await expect.poll(() => get().trainingStatus, { timeout: hostTime(150_000), interval: 50 }).toBe("completed");
    expect(get().trainingEpochs.length).toBeGreaterThan(0);
    await expect.poll(() => get().trainingJobs.find((job) => job.job_id === started)?.status, { interval: 50 }).toBe("completed");
    // It was listed as soon as it had started, before its end was read.
    expect(requests.indexOf(JOBS)).toBeGreaterThan(requests.indexOf(ATTACH));
    expect(requests.indexOf(JOBS)).toBeLessThan(requests.indexOf(`GET /api/training/status/${started}`));
  });

  it("is not started when the service refuses, and the run followed before stays", async () => {
    useStudioStore.setState({ trainingJobId: FORGOTTEN, trainingStatus: "completed" });
    await get().attachTrainingWeights();
    expect(get()).toMatchObject({ trainingJobId: FORGOTTEN, trainingStatus: "completed",
      error: await refusal(attachTrainingWeights(FORGOTTEN, trainingRequestBody(get().trainingConfig))) });
  });

  it("is only listed, and its refusal not told, once another run is followed", async () => {
    await get().loadTrainingJobs();
    get().setTrainingConfig("epochs", 1);
    useStudioStore.setState({ trainingJobId: finished, trainingStatus: "completed" });
    const answer = holdAnswer(ATTACH);
    const late = get().attachTrainingWeights();
    expect(get().trainingStatus).toBe("starting");
    await answer.answered;
    await get().selectTrainingJob(running);
    requests.length = 0;
    answer.release();
    await late;
    expect(asked(JOBS)).toBe(1);
    expect(get()).toMatchObject({ trainingJobId: running, trainingWeightAttach: null, error: null });
    await expect.poll(() => get().trainingJobs.length, { interval: 20 }).toBeGreaterThan(2);

    useStudioStore.setState({ trainingJobId: FORGOTTEN, trainingStatus: "completed" });
    const refused = holdAnswer(ATTACH);
    const lost = get().attachTrainingWeights();
    await refused.answered;
    await get().selectTrainingJob(running);
    requests.length = 0;
    refused.release();
    await lost;
    expect(requests).toEqual([]);
    expect(get()).toMatchObject({ trainingJobId: running, error: null });
  });
});
