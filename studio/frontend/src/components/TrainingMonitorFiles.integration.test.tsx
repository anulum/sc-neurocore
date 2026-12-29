// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The selected run's files in the live training monitor

// @vitest-environment happy-dom

import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { join, resolve } from "node:path";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
import {
  candidateWorkers, jobReaches, observeCandidateRequests, startCandidateTestServer, wire, type CandidateTestServer,
} from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const get = useStudioStore.getState;
const initial = get();
const password = randomUUID();
const { holdAnswer, releaseAnswers, interceptor, requests } = observeCandidateRequests();
let server: CandidateTestServer;
let host: HTMLElement;
let root: Root;

beforeEach(async () => {
  server = await startCandidateTestServer(password);
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = interceptor;
  requests.length = 0;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await get().loginBrowserUser("alice", password);
  expect(get().authSession?.principal_id).toBe("alice");
});

afterEach(async () => {
  releaseAnswers();
  root.unmount();
  dom.happyDOM.setURL(server.origin);
  try {
    await get().logoutBrowserUser();
    await dom.happyDOM.waitUntilComplete();
  } finally {
    await dom.happyDOM.abort();
    settings.interceptor = original.interceptor;
    settings.requestHeaders = original.headers;
    host.remove();
    useStudioStore.setState(initial, true);
    await server.stop();
  }
});

/** Read the value beside the label, excluding the checkpoint and restore controls. */
function visibleFiles(): string | null | undefined {
  return [...host.querySelectorAll("span")].find((item) => item.textContent === "Registered files")
    ?.nextElementSibling?.textContent;
}

it("keeps a stop open for the actual result and the files a second supervisor still holds", async () => {
  const repo = resolve(import.meta.dirname, "../../../..");
  const trainer = spawn(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", [
    "-u", "-m", "tests.studio_training_handoff", join(server.root, "jobs"), "alice",
  ], { cwd: repo, env: { ...process.env, PYTHONPATH: `${repo}/src:${repo}/bridge:${repo}`, PYTHONDONTWRITEBYTECODE: "1" } });
  let output = "", diagnostics = "";
  trainer.stdout.on("data", (chunk: Buffer) => { output += chunk.toString(); });
  trainer.stderr.on("data", (chunk: Buffer) => { diagnostics += chunk.toString(); });
  const closed = once(trainer, "close");
  try {
    await expect.poll(() => {
      if (trainer.exitCode !== null) throw new Error(diagnostics);
      return output.trim();
    }).toMatch(/^sj_[0-9a-f]{16}$/);
    const job = output.trim();
    expect(await stopTraining(job)).toEqual({ job_id: job, status: "stopping" });
    expect(await fetchTrainingStatus(job)).toMatchObject({ status: "stopped", artifacts: null });
    root.render(<TrainingMonitor />);
    await expect.poll(() => get().trainingJobId).toBe(job);
    expect(get()).toMatchObject({ trainingStatus: "stopping", trainingJobs: [{ job_id: job, status: "stopping" }] });
    await expect.poll(visibleFiles).toBe("pending");
    trainer.stdin.end();
    await closed;
    expect(trainer.exitCode, diagnostics).toBe(0);
    const sealed = await fetchTrainingStatus(job);
    const paths = sealed.artifacts?.map((file) => file.relative_path);
    expect(paths).toContain("training/status.json");
    expect(paths).toContain("training/evidence.json");
    await expect.poll(() => get().trainingJobs).toMatchObject([
      { job_id: job, status: sealed.status, artifacts: sealed.artifacts },
    ]);
    expect(get().trainingStatus).toBe(sealed.status);
    await expect.poll(visibleFiles).toBe(paths?.join(" / "));
  } finally {
    if (!trainer.stdin.writableEnded) trainer.stdin.end();
    await closed;
  }
});

it("hides the files on a failed refresh and discards a reply delivered to the next account", async () => {
  const job = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(job), "completed");
  const { artifacts } = await fetchTrainingStatus(job);
  if (!artifacts?.length) throw new Error("The completed run has no registered files.");
  const paths = artifacts.map((file) => file.relative_path);
  expect(paths).toContain("training/model_state.pt");
  const files = paths.join(" / ");
  root.render(<TrainingMonitor />);
  await expect.poll(visibleFiles).toBe(files);
  const charts = () => [...host.querySelectorAll('svg[role="img"]')].map((chart) => chart.getAttribute("aria-label"));
  await expect.poll(charts).toEqual([
    expect.stringMatching(/^loss by epoch:/), expect.stringMatching(/^accuracy by epoch:/),
  ]);
  expect(get().trainingEpochs.map((row) => row.epoch)).toEqual([0]);
  await dom.happyDOM.waitUntilComplete();

  const relay = await wire(server.origin);
  await relay.close();
  dom.happyDOM.setURL(relay.origin);
  await get().loadTrainingJobs();
  expect(get().trainingJobsError).toMatch(/\S/);
  expect(get().trainingJobId).toBe(job);
  await expect.poll(visibleFiles).toBe("unavailable");

  dom.happyDOM.setURL(server.origin);
  const next = holdAnswer("GET /api/training/jobs");
  const reading = get().loadTrainingJobs();
  await next.answered;
  expect(visibleFiles()).not.toContain("training/");
  next.release();
  await reading;
  await expect.poll(visibleFiles).toBe(files);

  const picker = host.querySelector<HTMLSelectElement>("#training-retained-job");
  if (!picker) throw new Error("The training monitor has no run picker.");
  expect(picker.value).toBe(job);
  expect(picker.options[0]?.textContent).toBe("Choose a run");
  const before = [...requests];
  picker.value = "";
  picker.dispatchEvent(new Event("change", { bubbles: true }));
  await dom.happyDOM.waitUntilComplete();
  expect(requests).toEqual(before);
  expect(get().trainingJobId).toBe(job);
  expect(picker.value).toBe(job);
  expect(visibleFiles()).toBe(files);

  const old = holdAnswer("GET /api/training/jobs");
  const leaving = get().loadTrainingJobs();
  await old.answered;
  await get().logoutBrowserUser();
  await get().loginBrowserUser("bob", password);
  expect(get().authSession?.principal_id).toBe("bob");
  await get().loadTrainingJobs();
  old.release();
  await leaving;
  await dom.happyDOM.waitUntilComplete();
  expect(get()).toMatchObject({ trainingJobId: null, trainingJobs: [], trainingJobsError: null });
  expect(visibleFiles()).toBe("pending");
  expect(picker.value).toBe("");
  expect(picker.options[0]?.textContent).toBe("No retained runs");
  expect(get().trainingEpochs).toEqual([]);
  expect(charts()).toEqual([]);
  expect(host.textContent).toContain("Configure training parameters above, then click Train");
  expect(host.textContent).not.toContain(job);
  for (const path of paths) expect(host.textContent).not.toContain(path);
  expect(host.textContent).toContain("POST /api/training/start");
});

it("keeps the new list failure visible when an earlier selection finally answers", async () => {
  const job = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(job), "completed");
  root.render(<TrainingMonitor />);
  await expect.poll(visibleFiles).toContain("training/model_state.pt");
  await dom.happyDOM.waitUntilComplete();

  const earlier = holdAnswer(`GET /api/training/status/${job}`);
  const choosing = get().selectTrainingJob(job);
  await earlier.answered;
  const relay = await wire(server.origin);
  await relay.close();
  dom.happyDOM.setURL(relay.origin);
  const refresh = [...host.querySelectorAll("button")].find((button) => button.textContent === "Refresh runs");
  if (!refresh) throw new Error("The training monitor has no refresh control.");
  const alert = () => refresh.parentElement?.querySelector('[role="alert"]')?.textContent;
  refresh.click();
  await expect.poll(alert).toMatch(/\S/);
  const refusal = get().trainingJobsError;
  expect(alert()).toBe(refusal);
  await expect.poll(visibleFiles).toBe("unavailable");

  earlier.release();
  await choosing;
  await dom.happyDOM.waitUntilComplete();
  expect(get().trainingJobId).toBe(job);
  expect(get().trainingJobsError).toBe(refusal);
  expect(alert()).toBe(refusal);
  expect(visibleFiles()).toBe("unavailable");

  dom.happyDOM.setURL(server.origin);
  refresh.click();
  await expect.poll(visibleFiles).toContain("training/model_state.pt");
  expect(alert()).toBeUndefined();
  expect(get().trainingJobsError).toBeNull();
});

it("shows a worker failure as failed even after the monitor reopens the run", async () => {
  const before = new Set(await candidateWorkers(server));
  const job = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
  const workers = async () => (await candidateWorkers(server)).filter((id) => !before.has(id));
  await expect.poll(workers).toHaveLength(1);
  const [worker] = await workers();
  if (worker === undefined || worker <= 1) throw new Error("The training worker has already exited.");
  process.kill(worker, "SIGKILL");
  await jobReaches(() => fetchTrainingStatus(job), "failed");
  const failed = await fetchTrainingStatus(job);
  expect(failed.error).toMatch(/\S/);
  expect(failed.artifacts).toEqual([]);

  root.render(<TrainingMonitor />);
  const status = () => [...host.querySelectorAll<HTMLElement>('[role="status"]')]
    .find((item) => item.textContent.startsWith("Training "));
  await expect.poll(() => status()?.textContent).toBe("Training failed");
  expect(status()?.style.color).toBe("#ff5252");
  expect(get()).toMatchObject({ trainingJobId: job, trainingRunNotice: failed.error });
  await expect.poll(visibleFiles).toBe("none registered");
  expect(host.textContent).not.toContain("training/model_state.pt");
});
