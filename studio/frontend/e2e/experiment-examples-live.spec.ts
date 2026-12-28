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
import { scanAccessibility } from "./accessibilityScan";

/** The run settings of an example, as the service states them. */
interface Example {
  current: number;
  duration: number;
  protocol: string;
  title: string;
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
 * Open the page and wait until it has run the model that it opens with; else a case could take that run for its own next one.
 *
 * @param page - The page.
 * @param load - What loads it.
 */
async function opened(page: Page, load: () => Promise<unknown>): Promise<void> {
  const answered = page.waitForResponse((response) => isRun(response.request()));
  await load();
  expect((await answered).ok()).toBe(true);
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await opened(page, () => page.goto("./"));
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

/** Equations of a reader's own under a sine current, which differ from a fresh page in every setting they have. */
const OWN_WORK = {
  sourceMode: "ode", equations: ["dv/dt = -v / k + I"], threshold: "v > 3", reset: "v = 1", odeParams: { k: 7 }, odeInit: { v: 0.5 },
  dt: 0.02, duration: 20, current: 1, protocol: "sine", frequencyHz: 37, seed: null, trial: "replay",
};

/**
 * Store a project without the page, and let the page list it.
 *
 * @param page - The page.
 * @param name - The project's name.
 * @param state - Its experiment.
 */
async function storeProject(page: Page, name: string, state: Record<string, unknown>): Promise<void> {
  const saved = await page.request.post("/api/project/save", { headers: { "Sec-Fetch-Site": "none" }, data: { name, state } });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await expect(page.getByRole("button", { name: `Open project ${name} r1`, exact: true })).toBeVisible();
}

/**
 * Do something that starts a run of the experiment, and wait until it is answered.
 *
 * @param page - The page.
 * @param start - What starts it.
 * @returns What the service was asked, and how many spikes it found.
 */
async function ran(page: Page, start: () => Promise<unknown>): Promise<{ asked: Record<string, unknown>; spikes: unknown }> {
  const answered = page.waitForResponse((response) => isRun(response.request()));
  await start();
  const response = await answered;
  expect(response.ok(), await response.text()).toBe(true);
  const { spike_count: spikes } = await response.json() as { spike_count?: number };
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  return { asked: response.request().postDataJSON() as Record<string, unknown>, spikes };
}

/**
 * Save the work on the page with the page's own control.
 *
 * @param page - The page.
 * @param name - The project's name.
 * @returns The experiment as it was sent to the service.
 */
async function save(page: Page, name: string): Promise<Record<string, unknown>> {
  const saved = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save");
  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
  await dialog.getByLabel("Project name").fill(name);
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  const response = await saved;
  expect(response.status()).toBe(200);
  return (response.request().postDataJSON() as { state: Record<string, unknown> }).state;
}

test("an example of a model is stored as on a fresh page after any work, and passes none of that work on", async ({ page }) => {
  const name = `example-${Date.now()}`;
  const { title } = await example(page, "adaptation");
  const equations = page.getByRole("button", { name: "ODE", exact: true });
  /** The equations of a run, without the settings that the example brings. */
  const behind = async (): Promise<unknown> => {
    const { asked } = await ran(page, () => equations.click());
    return [asked.equations, asked.threshold, asked.reset, asked.params, asked.init];
  };
  const freshEquations = await behind();
  await opened(page, () => page.reload());
  await ran(page, () => page.getByRole("button", { name: `Load experiment ${title}`, exact: true }).click());
  const fresh = await save(page, `${name}-fresh`);

  await storeProject(page, `${name}-own`, OWN_WORK);
  await ran(page, () => page.getByRole("button", { name: `Open project ${name}-own r1`, exact: true }).click());
  await ran(page, () => page.getByRole("button", { name: `Load experiment ${title}`, exact: true }).click());
  // An example leaves the network on the canvas alone, and with it the identifier that every network has of its own.
  expect(await save(page, `${name}-after`)).toEqual({ ...fresh, graphWorkspaceId: expect.any(String) });

  // Whoever opens the stored example and turns to the equations finds those of a fresh page.
  await opened(page, () => page.reload());
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await ran(page, () => page.getByRole("button", { name: `Open project ${name}-after r1`, exact: true }).click());
  expect(await behind()).toEqual(freshEquations);
});

test("a template runs as it is described after any work, can be chosen again, and leaves the catalogue at its first model", async ({ page }) => {
  const name = `template-${Date.now()}`;
  await storeProject(page, `${name}-wave`, OWN_WORK);
  await storeProject(page, `${name}-step`, { ...OWN_WORK, protocol: "step" });
  await storeProject(page, `${name}-noise`, { ...OWN_WORK, equations: ["dv/dt = -v + xi"], odeParams: {}, seed: 424242, trial: "fresh" });
  const first = await ran(page, () => page.getByRole("button", { name: "Run", exact: true }).click());
  expect(first.asked).toHaveProperty("model_name");
  await ran(page, () => page.getByRole("button", { name: "ODE", exact: true }).click());
  const templates = page.getByRole("combobox", { name: "ODE templates", exact: true });
  await expect(templates).toHaveValue("");
  const chosen = await ran(page, () => templates.selectOption("lif"));
  expect(chosen).toMatchObject({ asked: { protocol: "constant" }, spikes: 3 });
  for (const other of ["wave", "step", "noise"]) {
    await expect(templates).toHaveValue("lif");
    await ran(page, () => page.getByRole("button", { name: `Open project ${name}-${other} r1`, exact: true }).click());
    await expect(templates).toHaveValue("");
    // The same template by keyboard: its description begins with this letter.
    await templates.focus();
    expect(await ran(page, () => page.keyboard.press("L")), other).toEqual(chosen);
  }
  expect((await ran(page, () => page.getByRole("button", { name: "Models", exact: true }).click())).asked)
    .toMatchObject({ model_name: first.asked.model_name, params: first.asked.params });
});

test("equations that were typed and not saved are asked about before a template or an example replaces them", async ({ page }) => {
  const name = `typed-${Date.now()}`;
  const text = page.locator(".monaco-wrapper .view-lines");
  const templates = page.getByRole("combobox", { name: "ODE templates", exact: true });
  const question = page.getByRole("dialog", { name: "Replace your equations?", exact: true });
  const type = async (): Promise<void> => {
    await page.getByRole("textbox", { name: "Equations", exact: true }).press("Control+a");
    await ran(page, () => page.keyboard.insertText("dv/dt = -v / 7 + I"));
  };
  /** Choose the template as a reader does, with the focus on the list. */
  const choose = async (): Promise<void> => {
    await templates.focus();
    await templates.selectOption("lif");
  };
  await ran(page, () => page.getByRole("button", { name: "ODE", exact: true }).click());
  await type();

  await choose();
  await expect(question).toContainText("brings its own experiment");
  await expect(question.getByLabel("Project name")).toBeFocused();
  expect((await scanAccessibility(page, "replace-equations")).findings).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(question).toHaveCount(0);
  await expect(templates).toBeFocused();
  await expect(templates).toHaveValue("");
  await expect(text).toContainText("-v / 7");

  await choose();
  await ran(page, () => question.getByRole("button", { name: "Open without saving", exact: true }).click());
  await expect(question).toHaveCount(0);
  await expect(templates).toBeFocused();
  await expect(templates).toHaveValue("lif");
  await expect(text).not.toContainText("-v / 7");

  await type();
  const { title } = await example(page, "adaptation");
  const entry = page.getByRole("button", { name: `Load experiment ${title}`, exact: true });
  await entry.click();
  await question.getByLabel("Project name").fill(name);
  const { asked } = await ran(page, () => question.getByRole("button", { name: "Save and open", exact: true }).click());
  expect(asked).toHaveProperty("model_name");
  await expect(question).toHaveCount(0);
  await expect(entry).toBeFocused();
  await ran(page, () => page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click());
  await expect(text).toContainText("-v / 7");
});
