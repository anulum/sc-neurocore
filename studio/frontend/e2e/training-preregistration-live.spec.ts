// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Preregistered training criterion against the live Studio

import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

import { expect, test, type Page } from "@playwright/test";

import type { TrainingJobStatus } from "../src/api/client";

test.describe.configure({ mode: "serial" });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

/**
 * Declare a criterion in the form, train on the live server and wait for the job to finish.
 *
 * @param page - The browser page.
 * @param metric - The criterion's metric option value.
 * @param threshold - The criterion's bound as typed.
 * @returns The job the server started.
 */
async function trainWithCriterion(page: Page, metric: "val_accuracy" | "val_loss", threshold: string): Promise<string> {
  await page.goto("./");
  await page.getByRole("tab", { name: "Training" }).click();
  await page.getByLabel("Epochs", { exact: true }).fill("1");
  await page.getByLabel("Batch Size", { exact: true }).fill("32");
  await page.getByLabel("Timesteps", { exact: true }).fill("4");
  await page.getByLabel("Judge this run against a criterion stored before it starts").check();
  await page.getByLabel("Criterion metric", { exact: true }).selectOption(metric);
  await page.getByLabel("Criterion threshold", { exact: true }).fill(threshold);
  await page.getByLabel("Criterion rationale", { exact: true }).fill(`declared before the run: ${metric} ${threshold}`);
  const train = page.getByRole("button", { name: "Train", exact: true }).last();
  await expect(train).toBeEnabled();
  const started = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/training/start");
  await train.click();
  const body = (await started).postDataJSON() as { preregistration?: unknown };
  expect(body.preregistration).toEqual({
    metric, threshold: Number(threshold), rationale: `declared before the run: ${metric} ${threshold}`,
  });
  const response = await (await started).response();
  const start = await response?.json() as { job_id: string };
  await expect.poll(async () => {
    const status = await page.request.get(`/api/training/status/${start.job_id}`);
    return (await status.json() as { status: string }).status;
  }).toBe("completed");
  return start.job_id;
}

/**
 * Match the visible files against the service record and the bytes it serves.
 *
 * @param page - The training monitor showing the completed run.
 * @param jobId - The run returned by the original start request.
 */
async function expectRegisteredFiles(page: Page, jobId: string): Promise<void> {
  const status = await page.request.get(`/api/training/status/${jobId}`);
  expect(status.ok()).toBe(true);
  const job = await status.json() as TrainingJobStatus;
  expect(job).toMatchObject({ job_id: jobId, status: "completed" });
  const files = job.artifacts;
  if (!files) throw new Error("The completed run has no file inventory.");
  const names = files.map((file) => file.relative_path);
  expect([...names].sort()).toEqual([
    "training/events.jsonl", "training/evidence.json", "training/model_state.json",
    "training/model_state.pt", "training/status.json",
  ]);
  const summary = page.getByText("Registered files", { exact: true }).locator("..");
  await expect(summary.getByText(names.join(" / "), { exact: true })).toBeVisible();
  for (const file of files) {
    const download = await page.request.get(`/api/studio/jobs/${jobId}/artifacts/${file.relative_path}`);
    expect(download.ok(), file.relative_path).toBe(true);
    const bytes = await download.body();
    expect(bytes.byteLength, file.relative_path).toBeGreaterThan(0);
    expect(file.size_bytes, file.relative_path).toBe(bytes.byteLength);
    expect(file.sha256, file.relative_path).toBe(createHash("sha256").update(bytes).digest("hex"));
  }
}

/**
 * Submit a file through the monitor and wait for the service's decision.
 *
 * @param page - The open Training Monitor.
 * @param path - Local checkpoint selected in the file chooser.
 * @returns The import response status.
 */
async function importCheckpoint(page: Page, path: string): Promise<number> {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Import checkpoint", exact: true }).click();
  const response = page.waitForResponse(r => new URL(r.url()).pathname === "/api/training/checkpoint/import");
  await (await chooser).setFiles(path);
  return (await response).status();
}

test("a met criterion is reported as met after the live run",
  { tag: "@installed-training:met-criterion" }, async ({ page }) => {
  const jobId = await trainWithCriterion(page, "val_accuracy", "0");
  const verdict = page.getByRole("status", { name: "Preregistered verdict" });
  await expect(verdict).toContainText("Criterion met: validation accuracy ≥ 0, observed");
  await expect(verdict).toContainText("Criterion stored before the run as");
  // The run list is read once the job record is sealed; read on the terminal
  // event it listed the finished run as still running until Refresh.
  await expect(page.getByLabel("Retained run", { exact: true }).locator(`option[value="${jobId}"]`))
    .toHaveText(new RegExp(`^${jobId} · completed`));
  await expectRegisteredFiles(page, jobId);
});

test("numbers typed with an exponent reach the run as they were typed",
  { tag: "@installed-training:exponent-input" }, async ({ page }) => {
  await page.goto("./");
  await page.getByRole("tab", { name: "Training" }).click();
  await page.getByLabel("Judge this run against a criterion stored before it starts").check();
  await page.getByLabel("Criterion metric", { exact: true }).selectOption("val_loss");
  for (const [name, text] of [
    ["Epochs", "1"], ["Batch Size", "3.2e1"], ["Timesteps", "4"], ["Learning Rate", "1e-3"], ["Criterion threshold", "2.5e1"],
  ] as const) {
    const field = page.getByLabel(name, { exact: true });
    await field.click();
    await page.keyboard.press("ControlOrMeta+A");
    // Key by key, as a reader types it.
    await page.keyboard.type(text);
    await expect(field, name).toHaveValue(text);
  }
  const started = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/training/start");
  await page.getByRole("button", { name: "Train", exact: true }).last().click();
  const body = (await started).postDataJSON() as Record<string, unknown>;
  expect(body).toMatchObject({ epochs: 1, batch_size: 32, timesteps: 4, lr: 0.001, preregistration: { metric: "val_loss", threshold: 25 } });
  const start = await (await (await started).response())?.json() as { job_id: string };
  await expect.poll(async () => {
    const status = await page.request.get(`/api/training/status/${start.job_id}`);
    return (await status.json() as { status: string }).status;
  }).toBe("completed");
});

test("a missed criterion is reported as missed and survives selecting the retained run",
  { tag: "@installed-training:missed-criterion-reopen" }, async ({ page }) => {
  const jobId = await trainWithCriterion(page, "val_loss", "0");
  const verdict = page.getByRole("status", { name: "Preregistered verdict" });
  await expect(verdict).toContainText("Criterion missed: validation loss ≤ 0, observed");
  await page.reload();
  await page.getByRole("tab", { name: "Training" }).click();
  await page.getByRole("button", { name: "Refresh runs", exact: true }).click();
  await page.getByLabel("Retained run", { exact: true }).selectOption(jobId);
  await expect(page.getByRole("status", { name: "Preregistered verdict" }))
    .toContainText("Criterion missed: validation loss ≤ 0, observed");
  await expectRegisteredFiles(page, jobId);
});

test("a refused checkpoint leaves the edited criterion intact until the original is imported",
  { tag: "@installed-training:checkpoint-import" }, async ({ page }, testInfo) => {
  const job = await trainWithCriterion(page, "val_loss", "1");
  const verdict = page.getByRole("status", { name: "Preregistered verdict" });
  await expect(verdict).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export checkpoint", exact: true }).click();
  const original = await (await download).path();
  const text = readFileSync(original, "utf-8");
  const changed = testInfo.outputPath("edited.json");
  const edited = text.replace(/"epochs"\s*:\s*1\b/, '"epochs":2');
  expect(edited).not.toBe(text);
  writeFileSync(changed, edited);

  const threshold = page.getByLabel("Criterion threshold", { exact: true });
  const rationale = page.getByLabel("Criterion rationale", { exact: true });
  await threshold.fill("2");
  await rationale.fill("next experiment");
  expect(await importCheckpoint(page, changed)).toBe(422);
  const error = page.getByRole("alert").filter({ hasText: "Studio could not validate this checkpoint." });
  await expect(error).toBeVisible();
  await expect(error).toContainText("Your settings are unchanged. Try the original JSON file exported by Studio.");
  await expect(error.getByRole("button", { name: "Dismiss" })).toBeVisible();
  await expect(threshold).toHaveValue("2");
  await expect(rationale).toHaveValue("next experiment");
  await expect(page.getByLabel("Retained run", { exact: true })).toHaveValue(job);
  await expect(verdict).toBeVisible();

  expect(await importCheckpoint(page, original)).toBe(200);
  await expect(page.getByText("checkpoint:completed", { exact: true }).first()).toBeVisible();
  const importedFiles = page.getByText("Registered files", { exact: true }).locator("..");
  await expect(importedFiles.getByText("unavailable", { exact: true })).toBeVisible();
  await expect(importedFiles).not.toContainText("training/");
  await expect(error).toHaveCount(0);
  await expect(verdict).toHaveCount(0);
  await expect(threshold).toHaveValue("1");
  await expect(rationale).toHaveValue("declared before the run: val_loss 1");
});
