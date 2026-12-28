// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Guided operator export from the built Studio and real service

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { expect, test, type Page, type Response } from "@playwright/test";
import type { AnalysisJobReceipt, CompileResponse, FICurveResponse, StudioJobRecord, SynthResult } from "../src/api/types";
import { verifyEvidenceCartExportRoundTrip, type EvidenceCartExportBundle } from "../src/evidenceCart";
import { parseStudioJson } from "../src/studioJson";
import { hostTime } from "../src/hostTime";

/**
 * Wait for a production write triggered by one operator action.
 *
 * @param page - The built Studio workbench.
 * @param path - Exact route the action owns.
 * @param action - The operator action.
 * @returns The successful service reply.
 */
async function submit(page: Page, path: string, action: () => Promise<void>): Promise<Response> {
  const [response] = await Promise.all([
    page.waitForResponse((reply) => reply.request().method() === "POST"
      && new URL(reply.url()).pathname === path, { timeout: hostTime(120_000) }),
    action(),
  ]);
  expect(response.ok(), await response.text()).toBe(true);
  return response;
}

test("guided operator run executes one ODE workflow through evidence export", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  const writes: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST") writes.push(new URL(request.url()).pathname);
  });

  const next = page.getByRole("button", { name: "Run next guided step", exact: true });
  await submit(page, "/api/simulate", () => page.getByRole("button", { name: "ODE", exact: true }).click());
  await expect(next).toContainText("Run f-I analysis");
  const accepted = await submit(page, "/api/analysis/jobs", () => next.click());
  const receipt = parseStudioJson(await accepted.text()) as AnalysisJobReceipt;
  expect(receipt).toMatchObject({ analysis: "fi_curve", execution_mode: "async_job" });
  await expect(next).toContainText("Skip training");

  const settled = await page.request.get(receipt.status_route);
  expect(settled.ok(), await settled.text()).toBe(true);
  const job = parseStudioJson(await settled.text()) as StudioJobRecord;
  expect(job).toMatchObject({ job_id: receipt.job_id, status: "completed" });
  const measurement = job.result as unknown as FICurveResponse;
  expect(measurement.currents.length).toBeGreaterThan(1);
  expect(measurement.rates.length).toBe(measurement.currents.length);

  await next.click();
  await expect(next).toContainText("Compile RTL");
  const parsed = await submit(page, "/api/compile", () => next.click());
  const compiled = parseStudioJson(await parsed.text()) as CompileResponse;
  expect(compiled.verilog).toContain("module sc_neuron");
  expect(createHash("sha256").update(compiled.verilog).digest("hex"))
    .toBe(compiled.compile_traceability.output.rtl_sha256);
  await expect(next).toContainText("Run synthesis");

  const completed = await submit(page, "/api/synth/run", () => next.click());
  const synthesis = parseStudioJson(await completed.text()) as SynthResult;
  expect(synthesis.success).toBe(true);
  expect(synthesis.resources.ffs).toBeGreaterThan(0);
  expect(completed.request().postDataJSON() as unknown).toMatchObject({
    verilog: compiled.verilog, target: synthesis.target,
  });
  await expect(next).toContainText("Export evidence");
  await expect(page.getByText("Evidence ready", { exact: true })).toBeVisible();

  const [download] = await Promise.all([page.waitForEvent("download"), next.click()]);
  expect(await download.failure()).toBeNull();
  const bundle = parseStudioJson(await readFile(await download.path(), "utf8")) as EvidenceCartExportBundle;
  expect(await verifyEvidenceCartExportRoundTrip(bundle)).toEqual({ ok: true });
  expect(bundle.kind_counts).toMatchObject({ analysis: 1 });
  const entry = bundle.entries.find(({ kind }) => kind === "analysis");
  expect(entry?.payload).toMatchObject({
    source_mode: "ode",
    analysis_kind: "fi_curve",
    result: {
      currents: measurement.currents, rates: measurement.rates,
      analysis_metadata: { result_sha256: measurement.analysis_metadata.result_sha256 },
    },
  });
  if (entry === undefined) throw new Error("The downloaded bundle has no analysis entry");
  const altered: EvidenceCartExportBundle = {
    ...bundle,
    entries: bundle.entries.map((record) => record.id === entry.id ? { ...record, payload: null } : record),
  };
  expect(await verifyEvidenceCartExportRoundTrip(altered)).toMatchObject({ ok: false });

  await expect(page.getByText(/Last export verified by its round trip:/))
    .toContainText(bundle.bundle_sha256.slice(0, 12));
  await expect(next).toContainText("Workflow complete");
  await expect(next).toBeDisabled();
  const flowWrites = new Set(["/api/simulate", "/api/analysis/jobs", "/api/compile", "/api/synth/run", "/api/studio/evidence/bundle"]);
  expect(writes.filter((path) => flowWrites.has(path)))
    .toEqual(["/api/simulate", "/api/analysis/jobs", "/api/compile", "/api/synth/run"]);
});
