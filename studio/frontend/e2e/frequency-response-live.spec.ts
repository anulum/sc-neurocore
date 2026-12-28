// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Signed frequency response in the installed workbench

import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";
import type { FreqResponse } from "../src/api/types";
import { enterReplaySeed } from "./replaySeed";
import { parseStudioJson } from "../src/studioJson";
import { hostTime } from "../src/hostTime";

/**
 * Open an authored project via Studio's public store and wait for the real run.
 *
 * @param page - Installed Studio browser session.
 * @param bias - Signed operating point.
 * @param dt - Authored simulation step in milliseconds.
 * @param samePage - Whether the page stays as it is, with whatever the project before left on it.
 */
async function openSquareDriveProject(page: Page, bias: number, dt: number, samePage = false): Promise<void> {
  const name = `frequency-${String(bias)}-${String(dt)}-${String(Date.now())}`;
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: {
      name,
      state: {
        sourceMode: "ode", equations: ["dv/dt = I * I"], threshold: "v > 70.123",
        reset: "v = 0", odeInit: { v: 0 }, odeParams: {}, current: bias, dt, duration: 200,
        protocol: "constant", frequencyHz: 10, trial: "replay",
      },
    },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  if (!samePage) await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const simulated = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/simulate") return false;
    const submitted = response.request().postDataJSON() as { current?: number; dt?: number } | null;
    return submitted?.current === bias && submitted.dt === dt;
  });
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const run = await simulated;
  expect(run.ok(), await run.text()).toBe(true);
}

/**
 * Open a saved catalogue-model project and wait until its own run has finished.
 *
 * Opening loads the model's details and then runs the restored experiment, behind
 * any run already holding the Studio; a measurement asked for before that run
 * ends would find the Studio busy.
 *
 * @param page - Installed Studio browser session.
 * @param name - Saved project name.
 * @param model - Catalogue model the project runs.
 * @param current - Injected current the project runs with.
 */
async function openModelProject(page: Page, name: string, model: string, current: number): Promise<void> {
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const restored = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/models/simulate" || response.request().method() !== "POST") return false;
    const submitted = parseStudioJson(response.request().postData() ?? "null") as { model_name?: string; current?: number } | null;
    return submitted?.model_name === model && submitted.current === current;
  });
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const run = await restored;
  expect(run.ok(), await run.text()).toBe(true);
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
}

/**
 * Independently integrate the sampled square-current model and derive its signed phase.
 *
 * @param bias - Signed drive operating point.
 * @returns Gain and signed lag at the first frequency, 10 Hz, on the 1 ms grid.
 */
function referenceAtTenHertz(bias: number): { gain: number; lag: number } {
  let voltage = 0;
  let real = 0;
  let imag = 0;
  for (let step = 0; step < 200; step += 1) {
    const drive = bias * (1 + 0.5 * Math.sin(2 * Math.PI * step / 100));
    voltage += drive * drive;
    if (voltage > 70.123) {
      const phase = 2 * Math.PI * (step + 1) / 100;
      real += Math.cos(phase);
      imag -= Math.sin(phase);
      voltage = 0;
    }
  }
  const peak = Math.sign(bias) * 90;
  const lag = ((-Math.atan2(imag, real) * 180 / Math.PI - peak + 180) % 360 + 360) % 360 - 180;
  return { gain: 2 * Math.hypot(real, imag) / (0.2 * Math.abs(0.5 * bias)), lag };
}

/**
 * Measure through the workbench and return the actual HTTP payload and resolved range.
 *
 * @param page - Installed Studio browser session.
 * @returns Public result and submitted high frequency.
 */
async function measure(page: Page): Promise<{ result: FreqResponse; requestedMax: number }> {
  const asked = (r: { url: () => string }) => new URL(r.url()).pathname === "/api/freq-response";
  const sent = page.waitForRequest(asked, { timeout: hostTime(120_000) });
  const completed = page.waitForResponse(asked);
  // An empty view offers the measurement a second time, so the toolbar's own button is named.
  await page.getByRole("group", { name: "Analyse", exact: true })
    .getByRole("button", { name: "Measure frequency response", exact: true }).click();
  // A click that sends nothing fails here and names what the Studio shows, instead of waiting out the test.
  await sent.catch(async () => {
    const shown = (await page.getByRole("alert").allTextContents()).map((text) => text.trim()).filter(Boolean).join(" | ");
    throw new Error(`The measurement never left the page; the Studio shows: ${shown || "nothing"}`);
  });
  const response = await completed;
  expect(response.ok(), await response.text()).toBe(true);
  const result = parseStudioJson(await response.text()) as FreqResponse;
  const { freq_max: requestedMax } = response.request().postDataJSON() as { freq_max: number };
  await expect(page.getByRole("button", { name: "Data table", exact: true })).toBeVisible();
  return { result, requestedMax };
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
});

test("frequency response preserves signed phase through the installed workbench and exports", { tag: "@installed-journey:frequency-signed-phase" }, async ({ page }) => {
  for (const bias of [4, -4]) {
    await openSquareDriveProject(page, bias, 1);
    const { result } = await measure(page);
    const reference = referenceAtTenHertz(bias);
    expect(result.frequencies_hz[0]).toBe(10);
    expect(result.gain[0]).toBeCloseTo(reference.gain, 10);
    expect(result.phase_lag_deg[0]).toBeCloseTo(reference.lag, 10);
    expect(result.phase_reference).toBe("signed-drive-maximum");
  }

  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table").last();
  await expect(table).toContainText("signed drive maximum");
  await expect(table).toContainText("Phase half-step (°)");
  await expect(page.getByRole("region", { name: "How this was computed" })).toContainText("the gain measures only the first harmonic");
  const exportGroup = page.getByRole("group", { name: "Import and export" });
  await expect(exportGroup.getByRole("button", { name: "SVG", exact: true })).toBeDisabled();
  for (const format of ["JSON", "CSV"]) {
    const downloaded = page.waitForEvent("download");
    await exportGroup.getByRole("button", { name: format, exact: true }).click();
    const file = await downloaded;
    expect(file.suggestedFilename()).toBe(`frequency-response.${format.toLowerCase()}`);
    const text = await readFile(await file.path(), "utf8");
    expect(text).toContain("signed-drive-maximum");
    expect(text).toContain("phase_quantization_deg");
    expect(text).toContain("samples_per_period");
  }
});

test("frequency response belongs to the project that is open, also without a reload", async ({ page }) => {
  await page.goto("./");
  const files = page.getByRole("group", { name: "Import and export", exact: true });
  /** Save the response in both formats and read the drive that each file names. */
  const savedBias = async (): Promise<string[]> => {
    const named: string[] = [];
    for (const format of ["JSON", "CSV"]) {
      const downloaded = page.waitForEvent("download");
      await files.getByRole("button", { name: format, exact: true }).click();
      named.push(await readFile(await (await downloaded).path(), "utf8"));
    }
    const [json = "", csv = ""] = named, [header = "", ...rows] = csv.trim().split("\n");
    const column = header.split(",").indexOf("bias");
    expect(column).toBeGreaterThanOrEqual(0);
    return [String((parseStudioJson(json) as FreqResponse).bias), ...new Set(rows.map((row) => String(Number(row.split(",")[column]))))];
  };
  for (const [index, bias] of [4, -4, 4].entries()) {
    await openSquareDriveProject(page, bias, 1, true);
    if (index > 0) {
      // Nothing of the project before is on view or can be saved.
      await expect(page.getByRole("tab", { name: "Frequency response", exact: true })).toHaveAttribute("aria-selected", "true");
      await expect(page.getByRole("button", { name: "Data table", exact: true })).toHaveCount(0);
      for (const format of ["JSON", "CSV"]) await expect(files.getByRole("button", { name: format, exact: true })).toBeDisabled();
    }
    await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
    const { result } = await measure(page);
    expect(result.phase_lag_deg[0]).toBeCloseTo(referenceAtTenHertz(bias).lag, 10);
    expect(await savedBias()).toEqual([String(bias), String(bias)]);
  }
});

test("frequency response uses the installed run clock to keep the requested sweep below Nyquist", { tag: "@installed-journey:frequency-clock" }, async ({ page }) => {
  await openSquareDriveProject(page, -4, 5);
  const { result, requestedMax } = await measure(page);
  expect(requestedMax).toBeLessThan(100);
  expect(Math.max(...result.frequencies_hz)).toBe(requestedMax);
  expect(result.point_status).not.toContain("insufficient_sampling");
  expect((result.samples_per_period ?? []).every((samples) => samples !== null && samples > 2)).toBe(true);
});

test("frequency response exports a fresh trial and replays it from the recorded seed", async ({ page }) => {
  const name = `frequency-trial-${Date.now()}`;
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: {
      name,
      state: {
        sourceMode: "model", selectedModelName: "SCStochasticRateAdaptationNeuron",
        modelParams: { delta_a: 0 }, current: 60, duration: 200, dt: 1, trial: "fresh",
      },
    },
  });
  await expect(saved).toBeOK();
  await openModelProject(page, name, "SCStochasticRateAdaptationNeuron", 60);
  const trial = page.getByRole("combobox", { name: "trial mode", exact: true });
  await expect(trial).toHaveValue("fresh");

  const { result: fresh } = await measure(page);
  expect(fresh.randomness).toMatchObject({ effective_trial: "fresh", seed_source: "drawn" });
  const seed = fresh.randomness?.seed;
  if (seed == null) throw new Error("A fresh response did not report a replayable seed");
  expect(fresh.point_status).toContain("measured");
  const download = page.waitForEvent("download");
  await page.getByRole("group", { name: "Import and export" })
    .getByRole("button", { name: "JSON", exact: true }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("frequency-response.json");
  const exported = parseStudioJson(await readFile(await file.path(), "utf8"));
  expect(exported).toMatchObject({ randomness: fresh.randomness, analysis_metadata: fresh.analysis_metadata });

  await trial.selectOption("replay");
  await enterReplaySeed(page, seed, "/api/models/simulate");
  const { result: replay } = await measure(page);
  expect(replay.randomness).toMatchObject({ seed, effective_trial: "replay", seed_source: "request" });
  expect(replay.frequencies_hz).toEqual(fresh.frequencies_hz);
  expect(replay.rates).toEqual(fresh.rates);
  expect(replay.gain).toEqual(fresh.gain);
  expect(replay.phase_lag_deg).toEqual(fresh.phase_lag_deg);
});
