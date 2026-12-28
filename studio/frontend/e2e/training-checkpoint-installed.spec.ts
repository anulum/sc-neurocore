// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed Training Monitor checkpoint transport

import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test, type Page } from "@playwright/test";
import { hostTime } from "../src/hostTime";

/**
 * Retain a run interrupted before its first epoch using the installed ledger.
 * This profile can recover training settings without a training engine.
 *
 * @returns The recorded run identifier.
 */
async function retainInterruptedRun(): Promise<string> {
  const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
  const root = process.env.SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT;
  if (!python || !root) throw new Error("The installed interpreter and test root are required.");
  const id = `sj_${randomBytes(8).toString("hex")}`;
  const record = [
    "import sys",
    "from pathlib import Path",
    "from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger",
    "from sc_neurocore.studio.training_contract import resolve_training_config",
    "config = resolve_training_config(dict(epochs=3, seed=17, max_grad_norm=0.0,",
    "    preregistration=dict(metric='val_loss', threshold=1.0, rationale='Held-out loss')))",
    "ledger = StudioJobLedger(root=Path(sys.argv[1]))",
    "try:",
    "    run = ledger.create(job_id=sys.argv[2], kind='training', actor='studio-training',",
    "        workspace='default', request_id=None, idempotency_key=None, experiment_sha256=None,",
    "        admission=None, execution_model='process', training_config=config.to_public_dict()).record",
    "    ledger.transition(run.job_id, 'interrupted', reason='supervisor exited')",
    "finally:",
    "    ledger.close()",
  ].join("\n");
  await promisify(execFile)(python, ["-I", "-c", record, join(root, "jobs"), id], { timeout: hostTime(120_000) });
  return id;
}

/**
 * Choose a local document and wait for the corresponding import decision.
 *
 * @param page - The open monitor.
 * @param path - File selected through the native file chooser.
 * @returns The service response to the uploaded file.
 */
async function importFile(page: Page, path: string) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Import checkpoint", exact: true }).click();
  const imported = page.waitForResponse(r => new URL(r.url()).pathname === "/api/training/checkpoint/import");
  await (await chooser).setFiles(path);
  return imported;
}

test("the installed monitor preserves the downloaded checkpoint bytes through import",
  { tag: "@installed-journey:training-checkpoint-transfer" }, async ({ page }, testInfo) => {
    const id = await retainInterruptedRun();
    await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await page.goto("./");
    await page.getByRole("tab", { name: "Training" }).click();
    const retained = page.getByLabel("Retained run", { exact: true });
    await retained.selectOption(id);
    await expect(retained).toHaveValue(id);
    const [response, download] = await Promise.all([
      page.waitForResponse(r => new URL(r.url()).pathname === `/api/training/checkpoint/${id}`),
      page.waitForEvent("download"),
      page.getByRole("button", { name: "Export checkpoint", exact: true }).click(),
    ]);
    expect(response.status()).toBe(200);
    const path = await download.path();
    const bytes = await readFile(path);
    expect(bytes.equals(await response.body())).toBe(true);
    expect(bytes.toString("utf8")).toMatch(/"max_grad_norm"\s*:\s*0\.0\b/u);

    const epochs = page.getByLabel("Epochs", { exact: true });
    await epochs.fill("8");
    await expect(epochs).toHaveValue("8");
    const edited = testInfo.outputPath("edited.json");
    await writeFile(edited, bytes.toString("utf8").replace(/"max_grad_norm"\s*:\s*0\.0\b/u, '"max_grad_norm":0'));
    expect((await importFile(page, edited)).status()).toBe(422);
    const alert = page.getByRole("alert").filter({ hasText: "Try the original JSON file exported by Studio." });
    await expect(alert).toBeVisible();
    await expect(epochs).toHaveValue("8");
    await expect(retained).toHaveValue(id);

    const receipt = await importFile(page, path);
    await expect(alert).toHaveCount(0);
    expect(receipt.status()).toBe(200);
    expect(receipt.request().postDataBuffer()?.equals(bytes)).toBe(true);
    expect(await receipt.json()).toMatchObject({ source_job_id: id, source_status: "interrupted" });
    await expect(page.getByText("checkpoint:interrupted", { exact: true }).first()).toBeVisible();
    await expect(epochs).toHaveValue("3");
    await expect(page.getByLabel("Criterion threshold", { exact: true })).toHaveValue("1");
    await expect(page.getByLabel("Criterion rationale", { exact: true })).toHaveValue("Held-out loss");
    await expect(retained).toHaveValue("");
  });
