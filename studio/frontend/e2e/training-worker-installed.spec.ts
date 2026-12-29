// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Resume installed CPU training and verify the full saved state

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { writeFile } from "node:fs/promises";

import { expect, test, type Page } from "@playwright/test";
import type { TrainingCheckpointPayload, TrainingJobStatus, TrainingWeightAttachResult } from "../src/api/types";
import { hostTime } from "../src/hostTime";

/**
 * Compare a completed worker's retained status, event and portable checkpoint.
 *
 * @param page - Browser connected to the installed service.
 * @param id - Identifier returned by the submission or attachment.
 * @returns The checkpoint, including the settings read from the service.
 */
async function completed(page: Page, id: string): Promise<TrainingCheckpointPayload> {
  expect(id).toMatch(/^sj_[a-f0-9]{16}$/u);
  const status = async (): Promise<TrainingJobStatus> => {
    const response = await page.request.get(`/api/training/status/${id}`);
    expect(response.status()).toBe(200);
    return await response.json() as TrainingJobStatus;
  };
  await expect.poll(status).toMatchObject({ job_id: id, status: "completed", error: null });
  const metrics = (await status()).final_metrics;
  expect(metrics?.train_loss).toBeGreaterThan(0);
  expect(metrics?.val_loss).toBeGreaterThan(0);
  const stream = await page.request.get(`/api/training/stream/${id}`);
  expect(stream.status()).toBe(200);
  expect(stream.headers()["content-type"]).toContain("text/event-stream");
  const events = (await stream.text()).split("\n").filter(line => line.startsWith("data: "))
    .map(line => JSON.parse(line.slice(6)) as { event: string; data: unknown });
  expect(events.filter(item => item.event === "completed")).toHaveLength(1);
  expect(events.at(-1)).toMatchObject({ event: "completed", data: metrics });
  const reply = await page.request.get(`/api/training/checkpoint/${id}`);
  expect(reply.status()).toBe(200);
  const pack = await reply.json() as TrainingCheckpointPayload;
  expect(pack).toMatchObject({ job_id: id, status: "completed", final_metrics: metrics });
  return pack;
}

/**
 * Save the worker's registered state only after checking the download digest.
 *
 * @param page - Browser using the installed Studio service.
 * @param id - Job whose training state is registered.
 * @param path - Private output path of this browser test.
 */
async function saveState(page: Page, id: string, path: string): Promise<void> {
  const file = await page.request.get(`/api/studio/jobs/${id}/artifacts/training/model_state.pt`);
  expect(file.status()).toBe(200);
  const bytes = await file.body();
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(file.headers()["x-studio-artifact-sha256"]);
  await writeFile(path, bytes);
}

test("the installed CPU worker resumes from a checkpoint to the same state as an uninterrupted fit",
  { tag: "@installed-training:exact-resume" }, async ({ page }, testInfo) => {
    const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
    if (!python) throw new Error("The installed CPU interpreter is required.");
    await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await page.goto("./");
    await page.getByRole("tab", { name: "Training" }).click();
    const epochs = page.getByLabel("Epochs", { exact: true });
    await epochs.fill("1");
    await page.getByLabel("Timesteps", { exact: true }).fill("4");
    await page.getByLabel("Batch Size", { exact: true }).fill("32");
    await page.getByLabel("Seed", { exact: true }).fill("7");
    const started = page.waitForResponse(r => new URL(r.url()).pathname === "/api/training/start");
    await page.getByRole("button", { name: "Train", exact: true }).last().click();
    const response = await started;
    expect(response.status()).toBe(200);
    const first = await response.json() as { job_id: string };
    const original = await completed(page, first.job_id);
    expect(original.config).toMatchObject({ dataset: "synthetic", seed: 7, epochs: 1 });
    await epochs.fill("2");
    const attached = page.waitForResponse(r =>
      new URL(r.url()).pathname === "/api/studio/training/weight-restore/attach");
    await page.getByRole("button", { name: "Resume from checkpoint", exact: true }).click();
    const resume = await attached;
    expect(resume.status()).toBe(200);
    const next = await resume.json() as TrainingWeightAttachResult;
    expect(next).toMatchObject({ source_job_id: first.job_id, mode: "exact_resume" });
    const resumed = await completed(page, next.job_id);
    await expect(page.getByText("exact resume", { exact: true })).toBeVisible();
    const settings = { ...original.config, epochs: 2 };
    expect(resumed.config).toEqual(settings);
    const control = await page.request.post("/api/training/start", {
      headers: { "Sec-Fetch-Site": "none" }, data: settings,
    });
    expect(control.status()).toBe(200);
    const full = await control.json() as { job_id: string };
    expect(new Set([first.job_id, next.job_id, full.job_id]).size).toBe(3);
    const uninterrupted = await completed(page, full.job_id);
    expect(uninterrupted.config).toEqual(settings);
    expect(resumed.final_metrics).toEqual(uninterrupted.final_metrics);
    const left = testInfo.outputPath("resumed.pt");
    const right = testInfo.outputPath("uninterrupted.pt");
    await saveState(page, next.job_id, left);
    await saveState(page, full.job_id, right);
    const comparison = execFileSync(python, ["-I", "e2e/event_training_state.py", left, right], {
      encoding: "utf8", timeout: hostTime(120_000),
    });
    expect(comparison).toContain("Complete saved training states match");
  });
