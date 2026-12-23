// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live parameter fitting, against a real backend

/**
 * A candidate's model is fitted to recordings imported as files, one held out;
 * the result states what the data constrain and replays to the same digest.
 * Then the ratio-only pair is fitted and reported as unconstrained.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

const fixture = (name: string) => fileURLToPath(new URL(`./fixtures/${name}`, import.meta.url));

test.describe.configure({ mode: "serial" });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

/** Import the candidate, open the fit panel and load the cohort, one held out. */
async function prepare(page: Page): Promise<void> {
  await page.goto("./");
  await page.getByRole("tab", { name: "Candidate model" }).click();
  await page.getByLabel("Import candidate package file").setInputFiles(fixture("LeakyIntegratorToFit.candidate.json"));
  await page.getByRole("tab", { name: "Fitting" }).click();
  await page.getByLabel("Candidate draft").check();
  await page.getByLabel("Recordings (CSV: current,observed per step)").setInputFiles([
    fixture("step-plus-5.csv"),
    fixture("step-minus-4.csv"),
    fixture("step-plus-8.csv"),
  ]);
  await page.getByLabel("Set of step-plus-8.csv").selectOption("holdout");
}

/**
 * Describe one parameter row of the form.
 *
 * @param page - The page.
 * @param index - The row, from 1.
 * @param domain - Name, bounds and scale.
 */
async function parameter(page: Page, index: number, domain: [string, string, string, boolean]): Promise<void> {
  const [name, low, high, log] = domain;
  await page.getByLabel(`Parameter ${index} name`).fill(name);
  await page.getByLabel(`Parameter ${index} low bound`).fill(low);
  await page.getByLabel(`Parameter ${index} high bound`).fill(high);
  await page.getByLabel(`Parameter ${index} on a log scale`).setChecked(log);
}

test("a candidate's model is fitted, validated on held-out data and replayed", async ({ page }) => {
  await prepare(page);
  await parameter(page, 1, ["v_rest", "-80", "-50", false]);
  await page.getByRole("button", { name: "Add parameter", exact: true }).click();
  await parameter(page, 2, ["tau_m", "1", "50", true]);
  await page.getByLabel("Fixed parameters (name=value, one per line)").fill("current_gain=1\nC=1");
  await page.getByLabel("Generations", { exact: true }).fill("15");
  await page.getByLabel("Population", { exact: true }).fill("8");
  await page.getByRole("button", { name: "Run fit", exact: true }).click();

  const fitted = page.getByRole("table", { name: "Fitted parameters" });
  await expect(fitted).toBeVisible({ timeout: 120_000 });
  const vRest = Number(await fitted.getByRole("row").filter({ hasText: "v_rest" }).locator("td").first().innerText());
  const tau = Number(await fitted.getByRole("row").filter({ hasText: "tau_m" }).locator("td").first().innerText());
  expect(Math.abs(vRest + 65)).toBeLessThan(0.5);
  expect(Math.abs(tau - 10)).toBeLessThan(0.5);
  await expect(fitted).not.toContainText("not stated");
  await expect(page.getByRole("list", { name: "Hold-out error" })).toContainText(/step-plus-8\.csv: RMSE 0\.\d+/);

  // Recompute the held-out voltage independently from the exported fit.
  await page.getByLabel("Observed variable", { exact: true }).fill("changed");
  await page.getByLabel("Set of step-plus-8.csv").selectOption("train");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export result", exact: true }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("fit-result.json");
  const saved = JSON.parse(readFileSync(await file.path(), "utf8")) as {
    fitted: { v_rest: number; tau_m: number };
    problem: { observable: string; holdout: { name: string }[] };
    holdout: { rmse: number }[];
  };
  expect(saved.problem.observable).toBe("v");
  expect(saved.problem.holdout.map((row) => row.name)).toEqual(["step-plus-8.csv"]);
  const samples = readFileSync(fixture("step-plus-8.csv"), "utf8").trim().split("\n").slice(1);
  let voltage = -65;
  let squared = 0;
  for (const sample of samples) {
    const [current, observed] = sample.split(",");
    voltage += Number(current) - (voltage - saved.fitted.v_rest) / saved.fitted.tau_m;
    if (voltage > -50) voltage = saved.fitted.v_rest;
    squared += (voltage - Number(observed)) ** 2;
  }
  const rmse = Math.sqrt(squared / samples.length);
  expect(saved.holdout[0]?.rmse).toBeCloseTo(rmse, 9);
  await expect(page.getByRole("list", { name: "Hold-out error" })).toContainText(rmse.toPrecision(4));
  await page.getByRole("button", { name: "Replay", exact: true }).click();
  await expect(page.locator("#fit-outcome")).toContainText("Replay reproduced the result", { timeout: 120_000 });
});

test("input gain and capacitance, seen only as a ratio, are reported unconstrained", async ({ page }) => {
  await prepare(page);
  await parameter(page, 1, ["current_gain", "0.1", "10", true]);
  await page.getByRole("button", { name: "Add parameter", exact: true }).click();
  await parameter(page, 2, ["C", "0.1", "10", true]);
  await page.getByLabel("Fixed parameters (name=value, one per line)").fill("v_rest=-65\ntau_m=10");
  await page.getByLabel("Generations", { exact: true }).fill("10");
  await page.getByLabel("Population", { exact: true }).fill("6");
  await page.getByRole("button", { name: "Run fit", exact: true }).click();

  const outcome = page.locator("#fit-outcome");
  await expect(outcome).toContainText("The data do not constrain the combination", { timeout: 120_000 });
  await expect(page.getByRole("table", { name: "Fitted parameters" })).toContainText("not stated");
});

test("a full shared-noise cohort runs, exports, replays and recovers after reload", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("tab", { name: "Fitting" }).click();
  await page.getByLabel("Import experiment cohort JSON").setInputFiles(fixture("SharedSampleCohort.json"));
  await page.getByRole("button", { name: "Run cohort", exact: true }).click();
  const table = page.getByRole("table", { name: "Complete sweep trials" });
  await expect(table).toBeVisible();
  await expect(table.getByRole("row")).toHaveCount(5);
  await expect(table).toContainText("trace_rmse / mV");
  await expect(table).toContainText("event_disagreement / fraction");
  await expect(page.getByRole("list", { name: "Training-only model selection" })).toContainText("voltage: training metric 0");
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export full cohort result", exact: true }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("cohort-result.json");
  await page.getByRole("button", { name: "Replay full cohort", exact: true }).click();
  await expect(page.getByRole("status", { name: "Cohort result status" })).toContainText("Cohort replay reproduced the full result.");
  await page.reload();
  await page.getByRole("tab", { name: "Fitting" }).click();
  await expect(table).toBeVisible();
  await expect(table.getByRole("row")).toHaveCount(5);
  await page.getByLabel("Import measurement receipts JSON").setInputFiles({ name: "empty-receipts.json", mimeType: "application/json", buffer: Buffer.from("[]") });
  await expect(page.getByLabel("Measured tradeoffs")).toContainText("No frontier: at least two comparable measured trials are required");
});

test("fit constraints and acquisition split refusals reach the real backend", async ({ page }) => {
  await prepare(page);
  await parameter(page, 1, ["current_gain", "0.1", "2", true]);
  await page.getByLabel("Fixed parameters (name=value, one per line)").fill("v_rest=-65\ntau_m=10\nC=1");
  await page.getByLabel("Parameter constraints (JSON: name, coefficients, low, high)").fill('[{"name":"input gain below C","coefficients":{"current_gain":1,"C":-1},"low":-1,"high":-0.3}]');
  await page.getByLabel("Generations", { exact: true }).fill("10");
  await page.getByLabel("Population", { exact: true }).fill("8");
  await page.getByLabel("Acquisition group of step-plus-5.csv").fill("same-subject");
  await page.getByLabel("Acquisition group of step-plus-8.csv").fill("same-subject");
  await page.getByRole("button", { name: "Run fit", exact: true }).click();
  await expect(page.locator("#fit-outcome")).toContainText("acquisition groups cannot cross training and hold-out splits");
  await page.getByLabel("Acquisition group of step-plus-8.csv").fill("independent-subject");
  await page.getByRole("button", { name: "Run fit", exact: true }).click();
  const fitted = page.getByRole("table", { name: "Fitted parameters" });
  await expect(fitted).toBeVisible();
  expect(Number(await fitted.locator("tbody td").first().innerText())).toBeLessThanOrEqual(0.7);
  await expect(fitted).toContainText("not stated");
  await expect(page.locator("#fit-outcome")).toContainText("constrained uncertainty estimator");
});

test("a large fit can be cancelled through its real process supervisor", async ({ page }) => {
  await prepare(page);
  await parameter(page, 1, ["v_rest", "-80", "-50", false]);
  await page.getByRole("button", { name: "Add parameter", exact: true }).click();
  await parameter(page, 2, ["tau_m", "1", "50", true]);
  await page.getByLabel("Generations", { exact: true }).fill("500");
  await page.getByLabel("Population", { exact: true }).fill("100");
  await page.getByRole("button", { name: "Run fit", exact: true }).click();
  await expect(page.locator("#fit-outcome")).toContainText("Background fit:");
  await page.getByRole("button", { name: "Cancel fit", exact: true }).click();
  await expect(page.locator("#fit-outcome")).toContainText("Background fit: cancelled");
  await expect(page.getByRole("button", { name: "Run fit", exact: true })).toBeEnabled();
});
