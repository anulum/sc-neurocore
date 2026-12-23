// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — examples of the service in a browser: their first run, their downloads and their sliders

import { readFile } from "node:fs/promises";

import { expect, test, type Page, type Request } from "@playwright/test";

import { parseStudioJson } from "../src/studioJson";

/** The run settings of an example, as the service states them. */
interface Example {
  current: number;
  duration: number;
  protocol: string;
  title: string;
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
});

/**
 * Read an example from the service.
 *
 * @param page - The page.
 * @param id - The example.
 * @returns Its title and run settings.
 */
async function example(page: Page, id: string): Promise<Example> {
  const answer = await page.request.get(`/api/presets/${id}`, { headers: { "Sec-Fetch-Site": "none" } });
  expect(answer.ok()).toBe(true);
  return await answer.json() as Example;
}

/**
 * Tell whether a request asks for one run of the experiment, as against an analysis of it.
 *
 * @param request - The request.
 * @returns Whether it does.
 */
function isRun(request: Request): boolean {
  return request.method() === "POST" && ["/api/simulate", "/api/models/simulate"].includes(new URL(request.url()).pathname);
}

/**
 * Choose an example and wait until its first run is answered.
 *
 * @param page - The page.
 * @param title - The example's title.
 */
async function choose(page: Page, title: string): Promise<void> {
  const answered = page.waitForResponse((response) => isRun(response.request()));
  await page.getByRole("button", { name: `Load experiment ${title}`, exact: true }).click();
  expect((await answered).ok()).toBe(true);
}

/**
 * Download the trace on the page in one form.
 *
 * @param page - The page.
 * @param name - The form.
 * @returns The text of the file.
 */
async function downloadText(page: Page, name: "JSON" | "CSV" | "SVG"): Promise<string> {
  const button = page.getByRole("button", { name, exact: true });
  await expect(button).toBeEnabled();
  const download = page.waitForEvent("download");
  await button.click();
  return await readFile(await (await download).path(), "utf8");
}

test("an example's trace is its own in every form of download, also for one that suggests an analysis", async ({ page }) => {
  const former = new Set<string>();
  // The second and the fourth suggest an analysis, so their readers come to the trace later.
  for (const id of ["threshold", "fpga_precision", "adaptation", "type1_vs_type2", "threshold"]) {
    const { title, current, duration, protocol } = await example(page, id);
    await choose(page, title);
    await page.getByRole("tab", { name: "Trace", exact: true }).click();
    expect(parseStudioJson(await downloadText(page, "JSON"))).toMatchObject({
      experiment: { protocol: { kind: protocol, current }, steps: { duration_requested_ms: duration } },
    });
    const files = [await downloadText(page, "CSV"), await downloadText(page, "SVG")];
    if (id !== "threshold" || former.size === 0) for (const file of files) expect(former.has(file)).toBe(false);
    for (const file of files) former.add(file);
  }
});

/**
 * Check that a slider stands where its number says, then move it by one key and check the run that follows.
 *
 * @param page - The page.
 * @param label - The slider's label.
 * @param field - What the run's request calls it.
 * @param value - The value it was given.
 */
async function holdsAndMoves(page: Page, label: string, field: string, value: number): Promise<void> {
  const slider = page.getByTestId(`slider-${label}`), text = slider.locator("..").locator(".slider-value");
  await expect(slider).toHaveValue(String(value));
  expect([Number.parseFloat(await text.innerText()), Number.parseFloat(await slider.getAttribute("aria-valuetext") ?? "")]).toEqual([value, value]);
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  const step = Number(await slider.getAttribute("step"));
  const asked = page.waitForRequest((request) => isRun(request) && (request.postDataJSON() as Record<string, unknown>)[field] !== value);
  await slider.press("ArrowLeft");
  const moved = Number(await slider.inputValue());
  expect(moved).toBeCloseTo(value - step, 9);
  expect((await asked).postDataJSON()).toMatchObject({ [field]: moved });
  expect(Number.parseFloat(await text.innerText())).toBe(moved);
}

test("the values of the examples stand on their sliders, and one key moves each by one step", async ({ page }) => {
  for (const id of ["adaptation", "bursting", "chaos"]) {
    const { title, current, duration } = await example(page, id);
    await choose(page, title);
    await holdsAndMoves(page, "I", "current", current);
    await holdsAndMoves(page, "T (ms)", "duration", duration);
  }
});

test("the values of a project that the usual bounds do not hold stand on their sliders", async ({ page }) => {
  const name = `outside-${Date.now()}`;
  const state = {
    sourceMode: "ode", equations: ["dv/dt = -(v - E_L) / tau_m + I / C"], threshold: "v > -50", reset: "v = -65",
    odeParams: { E_L: -65, tau_m: 20, C: 10 }, odeInit: { v: -65 },
    dt: 0.05, duration: 4, current: -250.5, protocol: "sine", frequencyHz: 0.5, seed: null, trial: "replay",
  };
  const saved = await page.request.post("/api/project/save", { headers: { "Sec-Fetch-Site": "none" }, data: { name, state } });
  expect(saved.ok()).toBe(true);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const answered = page.waitForResponse((response) => isRun(response.request()));
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  expect((await answered).ok()).toBe(true);
  await holdsAndMoves(page, "I", "current", -250.5);
  // At its lower bound the thumb cannot go further down, so these two only have to stand where their numbers say.
  await expect(page.getByTestId("slider-T (ms)")).toHaveValue("4");
  await expect(page.getByTestId("slider-f (Hz)")).toHaveValue("0.5");
  await page.getByTestId("slider-T (ms)").press("ArrowRight");
  await expect(page.getByTestId("slider-T (ms)")).toHaveValue("5");
});
