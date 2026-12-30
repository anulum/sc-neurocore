// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live workbench accessibility: names, the plot in words, zoom

/**
 * What the simulation workbench offers a reader who does not see the canvas
 * or uses a keyboard, checked in a real browser against a real backend.
 */

import { randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { expect, test, type Locator, type Page, type Request } from "@playwright/test";
import type { CharacterizeResponse } from "../src/api/types";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { contrastRatio, parseRgba } from "../src/contrastAudit";
import { enterReplaySeed } from "./replaySeed";
import { parseStudioJson } from "../src/studioJson";

test.describe.configure({ mode: "serial" });

/** Open an already-dismissed tour and wait for its first simulation to arrive. */
async function openWorkbench(page: Page): Promise<void> {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const simulated = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/models/simulate" && response.ok(),
  );
  await page.goto("./");
  await simulated;
}

/**
 * Show the numbers of the view as a table, whichever view the page shows at this moment.
 *
 * The button is one for all views and keeps its state. While an analysis is under way its table is not there yet, so a
 * table that is not visible does not say that the button is off.
 */
async function showDataTable(page: Page): Promise<void> {
  const button = page.getByRole("button", { name: "Data table", exact: true });
  if ((await button.getAttribute("aria-pressed")) !== "true") await button.click();
  await expect(button).toHaveAttribute("aria-pressed", "true");
}

/**
 * Name the texts of the cards, the readiness checks and the administration that are not shown whole.
 *
 * Labels ended in an ellipsis with no other way to read them, words broke in the middle, and the status of a card ran out
 * of it.
 *
 * @param page - The page with the administration open.
 * @returns How many texts there are, and those that are cut, broken inside a word or outside their box.
 */
async function textsNotWhole(page: Page): Promise<{ count: number; notWhole: object[] }> {
  const boxes = page.locator(".operator-workbench-card, .studio-readiness-row, .admin-metrics > div, .admin-audit-row");
  const texts = await boxes.evaluateAll((found) => found.flatMap((box) => {
    const room = box.getBoundingClientRect();
    return [...box.querySelectorAll<HTMLElement>("span, strong, small, em, div")]
      .filter((element) => element.children.length === 0 && element.textContent.trim() !== "")
      .map((element) => {
        const drawn = document.createRange();
        drawn.selectNodeContents(element);
        const text = drawn.getBoundingClientRect();
        /** Whether a word is drawn in more than one place; a digest or a dotted name may break. */
        const broken = [...element.childNodes].some((node) => [...(node.textContent ?? "").matchAll(/(?<!\S)[A-Za-z_]+(?!\S)/g)].some((word) => {
          const part = document.createRange();
          part.setStart(node, word.index);
          part.setEnd(node, word.index + word[0].length);
          return part.getClientRects().length > 1;
        }));
        return {
          text: element.textContent,
          broken,
          whole: element.scrollWidth <= element.clientWidth && element.scrollHeight <= element.clientHeight,
          inside: text.left >= room.left && text.right <= room.right && text.top >= room.top && text.bottom <= room.bottom,
        };
      });
  }));
  return { count: texts.length, notWhole: texts.filter(({ broken, whole, inside }) => broken || !whole || !inside) };
}

/**
 * Reach a toolbar action through the browser's actual tab order.
 *
 * @param page - The running workbench.
 * @param target - The accessible control the researcher is looking for.
 */
async function tabToControl(page: Page, target: Locator): Promise<void> {
  for (let count = 0; count < 100; count += 1) {
    if (await target.evaluate((element) => element === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  await expect(target).toBeFocused();
}

test("the first-run tour keeps keys inside until Escape, then a keyboard export matches the real run", async ({ page }) => {
  const simulated = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/models/simulate" && response.ok(),
  );
  await page.goto("./");
  const response = await simulated;
  const expected: unknown = parseStudioJson(await response.text());
  const tour = page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio", exact: true });
  await expect(tour).toBeVisible();
  const skip = tour.getByRole("button", { name: "Skip tour", exact: true });
  await expect(skip).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(tour.getByRole("button", { name: "Next", exact: true })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(skip).toBeFocused();
  await page.keyboard.press("3");
  await expect(page.getByRole("tab", { name: "Trace", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(tour).toBeVisible();
  await page.setViewportSize({ width: 640, height: 400 });
  const bounds = await tour.boundingBox();
  if (bounds === null) throw new Error("The visible tour has no browser geometry");
  expect(bounds.x).toBeGreaterThanOrEqual(0);
  expect(bounds.x + bounds.width).toBeLessThanOrEqual(640);
  await page.keyboard.press("Escape");
  await expect(tour).not.toBeVisible();
  // The tour opened by itself, so the keyboard goes on from the Studio's title, not from the body.
  await expect(page.getByRole("heading", { level: 1, name: "SC-NeuroCore Studio" })).toBeFocused();
  const exportButton = page.getByRole("button", { name: "JSON", exact: true });
  await tabToControl(page, exportButton);
  const downloaded = page.waitForEvent("download");
  await page.keyboard.press("Enter");
  const file = await downloaded;
  expect(await file.failure()).toBeNull();
  const path = await file.path();
  const actual: unknown = parseStudioJson(readFileSync(path, "utf8"));
  if (expected === null || typeof expected !== "object" || Array.isArray(expected)) throw new Error("Simulation returned no result object");
  expect(actual).toMatchObject(expected as Record<string, unknown>);
  await page.reload();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await expect(page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio", exact: true })).toHaveCount(0);
});

test("keyboard help owns focus and simulation shortcuts until the top dialogue closes", { tag: "@installed-journey:keyboard-help-focus" }, async ({ page }) => {
  await openWorkbench(page);
  const simulationRequests: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && path === "/api/models/simulate") simulationRequests.push(path);
  });
  const heading = page.locator("#studio-title");
  const help = page.getByRole("dialog", { name: "Keyboard shortcuts", exact: true });
  const close = help.getByRole("button", { name: "Close keyboard shortcuts", exact: true });
  await heading.focus();
  await page.keyboard.press("?");
  await expect(close).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(close).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(close).toBeFocused();

  // Exercise the global handler even when focus has been lost from a live modal.
  await close.evaluate((button) => { (button as HTMLElement).blur(); });
  await expect(page.locator("body")).toBeFocused();
  await page.keyboard.press("Space");
  const trace = page.getByRole("tab", { name: "Trace", exact: true, includeHidden: true });
  for (const shortcut of ["1", "2", "3", "4", "5"]) {
    await page.keyboard.press(shortcut);
    await expect(trace).toHaveAttribute("aria-selected", "true");
  }
  expect(simulationRequests).toEqual([]);
  await expect(help).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(close).toBeFocused();

  // Request the real import dialogue programmatically while native inertness
  // prevents physical access to the background launcher.
  await page.getByRole("button", { name: "Import trace", exact: true, includeHidden: true })
    .evaluate((button) => { (button as HTMLButtonElement).click(); });
  const importPrompt = page.getByRole("dialog", { name: "Import trace", exact: true });
  await expect(importPrompt.getByRole("textbox")).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(importPrompt).not.toBeVisible();
  await expect(close).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(help).not.toBeVisible();
  await expect(heading).toBeFocused();

  await page.keyboard.press("/");
  await expect(close).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(help).not.toBeVisible();
  await expect(heading).toBeFocused();
  expect(simulationRequests).toEqual([]);
  const manualRun = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok(),
  );
  await page.keyboard.press("Space");
  await manualRun;
  expect(simulationRequests).toHaveLength(1);
  await page.keyboard.press("3");
  await expect(page.getByRole("tab", { name: "f-I curve", exact: true })).toHaveAttribute("aria-selected", "true");
});

test("holding the simulation shortcut runs once until Space is released", async ({ page }) => {
  await openWorkbench(page);
  const isSimulation = (request: Request) =>
    request.method() === "POST" && new URL(request.url()).pathname === "/api/models/simulate";
  let submitted = 0;
  page.on("request", (request) => { if (isSimulation(request)) submitted += 1; });
  await page.getByRole("heading", { level: 1, name: "SC-NeuroCore Studio" }).focus();

  const run = page.getByRole("group", { name: "Simulate", exact: true }).getByRole("button", { name: "Run", exact: true });
  const first = page.waitForResponse((response) => isSimulation(response.request()) && response.ok());
  await page.keyboard.down("Space");
  await first;
  await expect(run).toBeEnabled();
  expect(submitted).toBe(1);

  await page.keyboard.down("Space");
  await page.keyboard.up("Space");
  await expect(run).toBeEnabled();

  const next = page.waitForResponse((response) => isSimulation(response.request()) && response.ok());
  await page.keyboard.press("Space");
  await next;
  await expect(run).toBeEnabled();
  expect(submitted).toBe(2);
});

test("workbench keys preserve browser shortcuts and text composition", async ({ page }) => {
  await openWorkbench(page);
  const simulationPath = "/api/models/simulate";
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === simulationPath) {
      submissions += 1;
    }
  });
  const heading = page.getByRole("heading", { level: 1, name: "SC-NeuroCore Studio" });
  const run = page.getByRole("group", { name: "Simulate", exact: true })
    .getByRole("button", { name: "Run", exact: true });
  await heading.focus();

  await page.keyboard.press("Control+Space");
  await expect(run).toBeEnabled();
  await page.keyboard.press("Shift+Space");
  await expect(run).toBeEnabled();
  await heading.dispatchEvent("keydown", {
    key: " ", code: "Space", bubbles: true, cancelable: true, isComposing: true,
  });
  await expect(run).toBeEnabled();
  expect(submissions).toBe(0);

  const trace = page.getByRole("tab", { name: "Trace", exact: true });
  await page.keyboard.press("Control+Digit3");
  await expect(trace).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("3");
  await expect(page.getByRole("tab", { name: "f-I curve", exact: true })).toHaveAttribute("aria-selected", "true");

  const help = page.getByRole("dialog", { name: "Keyboard shortcuts", exact: true });
  await page.keyboard.press("Control+Slash");
  await expect(help).toHaveCount(0);
  await page.keyboard.press("?");
  await expect(help.getByRole("button", { name: "Close keyboard shortcuts" })).toBeFocused();
  await page.keyboard.press("Control+Slash");
  await expect(help).toBeVisible();
  await page.keyboard.press("?");
  await expect(help).toHaveCount(0);
  await expect(heading).toBeFocused();

  const completed = page.waitForResponse((reply) => new URL(reply.url()).pathname === simulationPath && reply.ok());
  await page.keyboard.press("Space");
  await completed;
  await expect(run).toBeEnabled();
  expect(submissions).toBe(1);
});

for (const [surface, journey] of [
  ["Import trace", "keyboard-import-dialogue"],
  ["Hardware catalogue", "keyboard-catalogue-dialogue"],
  ["Welcome to SC-NeuroCore Studio", "keyboard-welcome-dialogue"],
] as const) {
  test(`keyboard help yields to the open ${surface} dialogue`, { tag: `@installed-journey:${journey}` }, async ({ page }) => {
    if (surface === "Welcome to SC-NeuroCore Studio") {
      await page.goto("./");
    } else {
      await openWorkbench(page);
      await page.getByRole("button", { name: surface, exact: true }).click();
    }
    const modal = page.getByRole("dialog", { name: surface, exact: true });
    await expect(modal).toBeVisible();
    if (surface === "Import trace") await modal.getByRole("textbox").fill("0\n1");
    const seenButtons = surface === "Import trace" ? ["Cancel", "Import"]
      : surface === "Hardware catalogue" ? ["Close hardware catalogue"] : ["Skip tour", "Next"];
    for (const name of seenButtons) {
      await modal.getByRole("button", { name, exact: true }).focus();
      await page.keyboard.press("?");
      await page.keyboard.press("/");
      await expect(page.locator('dialog[open][aria-labelledby="keyboard-help-title"]')).toHaveCount(0);
      await expect(modal).toBeVisible();
    }
    await page.keyboard.press("Escape");
    await expect(modal).not.toBeVisible();
  });
}

test("every slider is named and says its value", async ({ page }) => {
  await openWorkbench(page);
  const sliders = page.getByRole("slider");
  const count = await sliders.count();
  expect(count).toBeGreaterThan(2);
  for (let index = 0; index < count; index += 1) {
    const slider = sliders.nth(index);
    expect(await slider.getAttribute("aria-label")).toMatch(/\S/);
    expect(await slider.getAttribute("aria-valuetext")).toMatch(/\S/);
  }
  await expect(page.getByRole("slider", { name: "T (ms)", exact: true })).toBeVisible();
});

test("the plot names itself with the run it draws, and offers it as a table", async ({ page }) => {
  await openWorkbench(page);
  const plot = page.getByRole("img", { name: /^Trace of / });
  await expect(plot).toBeVisible();
  await expect(plot).toHaveAttribute("aria-label", /\d+ steps of [\d.]+ ms\): \d+ spikes?\./);

  const toggle = page.getByRole("button", { name: "Data table", exact: true });
  await toggle.focus();
  await page.keyboard.press("Enter");
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  const table = page.getByRole("table", { name: /^Trace data: / });
  await expect(table).toBeVisible();
  await expect(table.getByRole("rowheader").first()).toBeVisible();
  expect(await table.getByRole("columnheader").allInnerTexts()).toEqual([
    "Variable",
    "Samples shown",
    "Minimum",
    "Maximum",
    "Final",
  ]);
});

test("an analysis view names itself with its own numbers and tables them, not the trace", async ({ page }) => {
  await openWorkbench(page);
  await page.getByRole("tab", { name: "f-I curve", exact: true }).click();
  await page.getByTestId("analysis-job-control-submit").click();
  // Every non-trace view used to be named "... Its values are in the CSV and
  // JSON exports", which hold only the trace.
  const plot = page.getByRole("img", { name: /^f-I curve over I from / });
  await expect(plot).toBeVisible();
  await expect(plot).toHaveAttribute("aria-label", /\d+ points: .*Currents are in the model's own units\.$/);

  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table", { name: "f-I curve: firing rate at each constant current" });
  await expect(table).toBeVisible();
  expect(await table.getByRole("columnheader").allInnerTexts()).toEqual(["Current", "Rate (Hz)"]);
  expect(await table.getByRole("rowheader").count()).toBeGreaterThan(1);
});

test("a reopened seeded project displays the f-I rates measured by its background run", async ({ page, request }) => {
  const name = `seeded-curve-${Date.now()}`;
  const seed = 73;
  const current = 125;
  const duration = 100;
  const model = "PoissonNeuron";
  const headers = { "Sec-Fetch-Site": "none" };
  const saved = await request.post("/api/project/save", {
    headers, data: { name, state: {
      sourceMode: "model", selectedModelName: model, modelParams: {},
      dt: 1, duration, current, protocol: "constant", seed, trial: "replay",
    } },
  });
  await expect(saved).toBeOK();

  await openWorkbench(page);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue(String(seed));
  await page.getByRole("tab", { name: "f-I curve", exact: true }).click();
  const submitted = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/analysis/jobs" && response.request().method() === "POST",
  );
  await page.getByTestId("analysis-job-control-submit").click();
  const submission = await submitted;
  expect(submission.ok()).toBe(true);
  expect(submission.request().postDataJSON()).toMatchObject({
    analysis: "fi_curve", payload: { model_name: model, seed, trial: "replay", i_max: 2 * current },
  });
  const { status_route: statusRoute } = await submission.json() as { status_route: string };

  await expect(page.getByRole("img", { name: /^f-I curve over I from / })).toBeVisible();
  const job = await request.get(statusRoute, { headers });
  await expect(job).toBeOK();
  const record = await job.json() as {
    status: string;
    execution_model: string;
    result: { currents: number[]; rates: number[]; randomness: { seed: number; seed_source: string } };
  };
  expect(record).toMatchObject({
    status: "completed", execution_model: "process",
    result: { randomness: { seed, seed_source: "request" } },
  });
  const point = record.result.currents.indexOf(current);
  expect(point).toBeGreaterThan(0);

  const reference = await request.post("/api/models/simulate", { headers, data: {
    name: model, dt: 1, duration, current, protocol: "constant", seed, trial: "replay",
  } });
  await expect(reference).toBeOK();
  const { spikes } = await reference.json() as { spikes: number[] };
  expect(spikes.length).toBeGreaterThan(0);
  const rate = 1000 * spikes.length / duration;
  expect(record.result.rates[point]).toBe(rate);

  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const row = page.getByRole("table", { name: "f-I curve: firing rate at each constant current" })
    .getByRole("row").filter({ has: page.getByRole("rowheader", { name: String(current), exact: true }) });
  await expect(row.getByRole("cell")).toHaveText(String(rate));
});

test("a saved sensitivity experiment replays the measured reference and perturbations", async ({ page, request }) => {
  const name = `sensitivity-replay-${Date.now()}`;
  const model = "SCStochasticRateAdaptationNeuron";
  const headers = { "Sec-Fetch-Site": "none" };
  const saved = await request.post("/api/project/save", {
    headers, data: { name, state: {
      sourceMode: "model", selectedModelName: model, modelParams: { f_max: 240, delta_a: 0 },
      dt: 1, duration: 400, current: 75, protocol: "sine", frequencyHz: 17, trial: "fresh",
    } },
  });
  await expect(saved).toBeOK();
  await openWorkbench(page);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await page.getByRole("tab", { name: "Sensitivity", exact: true }).click();

  const runSensitivity = async (trial: "fresh" | "replay", seed?: number | bigint) => {
    const pending = page.waitForResponse((response) =>
      new URL(response.url()).pathname === "/api/analysis/jobs" && response.request().method() === "POST",
    );
    await page.getByTestId("analysis-job-control-submit").click();
    const submission = await pending;
    expect(submission.ok()).toBe(true);
    expect(parseStudioJson(submission.request().postData() ?? "")).toMatchObject({
      analysis: "sensitivity",
      payload: { model_name: model, protocol: "sine", frequency_hz: 17, trial,
        ...(seed === undefined ? {} : { seed }) },
    });
    const { status_route: statusRoute } = await submission.json() as { status_route: string };
    const readJob = async () => {
      const response = await request.get(statusRoute, { headers });
      await expect(response).toBeOK();
      return parseStudioJson(await response.text()) as {
        status: string;
        execution_model: string;
        result: {
          base_rate: number;
          sensitivities: { param: string; rate_minus?: number; rate_plus?: number; sensitivity: number | null }[];
          randomness: { seed: number | bigint; seed_source: string; effective_trial: string };
        };
      };
    };
    await expect.poll(async () => (await readJob()).status).toBe("completed");
    const job = await readJob();
    expect(job.execution_model).toBe("process");
    await expect(page.getByRole("img", { name: /^Rate elasticity of/ })).toBeVisible();
    return job.result;
  };

  const fresh = await runSensitivity("fresh");
  expect(fresh.randomness).toMatchObject({ effective_trial: "fresh", seed_source: "drawn" });
  expect(fresh.base_rate).toBeGreaterThan(0);
  const { seed } = fresh.randomness;
  await page.getByRole("combobox", { name: "trial mode", exact: true }).selectOption("replay");
  await enterReplaySeed(page, seed, "/api/models/simulate");

  const replay = await runSensitivity("replay", seed);
  expect(replay.randomness).toMatchObject({ seed, effective_trial: "replay", seed_source: "request" });
  expect(replay.base_rate).toBe(fresh.base_rate);
  expect(replay.sensitivities).toEqual(fresh.sensitivities);
  const entry = replay.sensitivities.find((row) => row.param === "f_max");
  if (entry?.rate_minus === undefined || entry.rate_plus === undefined || entry.sensitivity === null) {
    throw new Error("The spiking reference did not produce measured perturbations");
  }
  const table = page.getByRole("table", { name: /^Rate elasticity per parameter/ });
  await showDataTable(page);
  const row = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "f_max", exact: true }) });
  await expect(row.getByRole("cell").nth(1)).toHaveText(String(Number(entry.rate_minus.toPrecision(4))));
  await expect(row.getByRole("cell").nth(2)).toHaveText(String(Number(entry.rate_plus.toPrecision(4))));
});

test("characterisation records one replay seed in its workbench table and SVG", async ({ page, request }) => {
  const name = `characterisation-replay-${Date.now()}`;
  const model = "SCStochasticRateAdaptationNeuron";
  const saved = await request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" }, data: { name, state: {
      sourceMode: "model", selectedModelName: model,
      modelParams: { f_max: 260, i_half: -20, delta_a: 0 },
      dt: 1, duration: 120, current: 35, protocol: "sine", frequencyHz: 17, trial: "fresh",
    } },
  });
  await expect(saved).toBeOK();
  await openWorkbench(page);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const waitForTrial = (trial: "fresh" | "replay", seed?: number | bigint) =>
    page.waitForResponse((response) => {
      if (new URL(response.url()).pathname !== "/api/models/simulate" || !response.ok()) return false;
      const config = parseStudioJson(response.request().postData() ?? "") as {
        name?: string; model_name?: string; trial: string; seed?: number | bigint;
      };
      return (config.name ?? config.model_name) === model && config.trial === trial &&
        (seed === undefined || config.seed === seed);
    });
  const opened = waitForTrial("fresh");
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await opened;

  const characterize = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
  const table = page.getByRole("table", { name: "Characterisation", exact: true });
  const svg = page.getByRole("group", { name: "Import and export" }).getByRole("button", { name: "SVG", exact: true });
  const downloadMeasurements = async () => {
    await characterize.click();
    await showDataTable(page);
    const seedRow = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "Replay seed", exact: true }) });
    await expect(seedRow).toBeVisible();
    const pending = page.waitForEvent("download");
    await svg.click();
    const download = await pending;
    expect(download.suggestedFilename()).toBe("characterisation.svg");
    const markup = readFileSync(await download.path(), "utf8");
    const metadata = await page.evaluate((text) => {
      const document = new DOMParser().parseFromString(text, "image/svg+xml");
      return document.querySelector("metadata")?.textContent ?? "";
    }, markup);
    const result = parseStudioJson(metadata) as Pick<CharacterizeResponse, "randomness" | "base_run" | "sensitivity"> & {
      samples: { current: number; rate: number | null; status: string }[];
    };
    if (result.randomness?.seed == null) throw new Error("The SVG omitted its replay seed");
    await expect(seedRow.getByRole("cell")).toHaveText(String(result.randomness.seed));
    return result;
  };

  const fresh = await downloadMeasurements();
  expect(fresh.randomness).toMatchObject({ seed_source: "drawn", effective_trial: "fresh" });
  expect(fresh.samples).toHaveLength(20);
  expect(fresh.samples.some((sample) => (sample.rate ?? 0) > 0)).toBe(true);
  const seed = fresh.randomness?.seed;
  if (seed == null) throw new Error("Fresh characterisation omitted its replay seed");
  await page.getByRole("combobox", { name: "trial mode", exact: true }).selectOption("replay");
  const replayed = waitForTrial("replay", seed);
  await page.getByRole("textbox", { name: "seed", exact: true }).fill(String(seed));
  await replayed;

  const replay = await downloadMeasurements();
  expect(replay.randomness).toMatchObject({ seed_source: "request", effective_trial: "replay", seed });
  expect(replay.samples).toEqual(fresh.samples);
  expect(replay.base_run).toEqual(fresh.base_run);
  expect(replay.sensitivity).toEqual(fresh.sensitivity);
});

for (const sample of [
  { model: "QuantumInspiredLIFNeuron", parameter: "theta", value: 0.6, seed: 194, ceiling: Number.MAX_SAFE_INTEGER, legacy: false },
  { model: "QuantumInspiredLIFNeuron", parameter: "theta", value: 0.6, seed: 195, ceiling: Number.MAX_SAFE_INTEGER, legacy: true },
  { model: "PoissonNeuron", parameter: "rate_hz", value: 100, seed: 65535, ceiling: 65535, legacy: true },
  { model: "QuantumInspiredLIFNeuron", parameter: "theta", value: 0.6, seed: Number.MAX_SAFE_INTEGER, ceiling: Number.MAX_SAFE_INTEGER, legacy: false },
] as const) {
  test(`the Workbench plots integral ${sample.model} seeds around ${sample.seed}`, async ({ page, request }) => {
    const name = `seed-axis-${Date.now()}`;
    const headers = { "Sec-Fetch-Site": "none" };
    const seedOnY = sample.model === "PoissonNeuron";
    const modelParams = { [sample.parameter]: sample.value, ...(sample.legacy ? { seed: sample.seed } : {}) };
    const saved = await request.post("/api/project/save", {
      headers, data: { name, state: {
        sourceMode: "model", selectedModelName: sample.model, modelParams,
        seed: sample.legacy ? null : sample.seed,
        dt: 1, duration: 64, current: 1.25, protocol: "sine", frequencyHz: 17, trial: "replay",
      } },
    });
    await expect(saved).toBeOK();
    await openWorkbench(page);
    await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
    await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();

    const x = page.getByRole("combobox", { name: "Sweep X", exact: true });
    const y = page.getByRole("combobox", { name: "Sweep Y", exact: true });
    for (const axis of [
      { tab: "Bifurcation", operation: "bifurcation", coordinates: "param_values", count: 40, label: /^Extrema of .* swept over seed/, seedOnY: false },
      { tab: "2-D sweep", operation: "heatmap", coordinates: seedOnY ? "y_values" : "x_values",
        count: 15, label: seedOnY ? /Firing rate over rate_hz × seed/ : /Firing rate over seed × theta/, seedOnY },
    ] as const) {
      await x.selectOption(axis.seedOnY ? sample.parameter : "seed");
      await y.selectOption(axis.seedOnY ? "seed" : sample.parameter);
      await page.getByRole("tab", { name: axis.tab, exact: true }).click();
      const pending = page.waitForResponse((response) =>
        new URL(response.url()).pathname === "/api/analysis/jobs" && response.request().method() === "POST",
      );
      await page.getByTestId("analysis-job-control-submit").click();
      const submitted = await pending;
      expect(submitted.ok(), await submitted.text()).toBe(true);
      const body = parseStudioJson(submitted.request().postData() ?? "") as {
        analysis: string; payload: { seed?: number; params: Record<string, number>; trial: string };
      };
      expect(body).toMatchObject({ analysis: axis.operation, payload: {
        params: { [sample.parameter]: sample.value }, trial: "replay",
      } });
      expect(body.payload.seed).toBeUndefined();
      expect(body.payload.params).toEqual({ [sample.parameter]: sample.value });
      const { status_route: statusRoute } = await submitted.json() as { status_route: string };
      const readJob = async () => {
        const response = await request.get(statusRoute, { headers });
        await expect(response).toBeOK();
        return await response.json() as { status: string; result: {
          param_values?: number[]; x_values?: number[]; y_values?: number[];
          rates?: number[][];
          randomness: { seed: null; seed_source: string };
        } };
      };
      await expect.poll(async () => (await readJob()).status).toBe("completed");
      const { result } = await readJob();
      expect(result.randomness).toMatchObject({ seed: null, seed_source: "sweep-axis" });
      const start = sample.seed === sample.ceiling ? sample.ceiling - (axis.count - 1)
        : sample.seed - Math.floor(axis.count / 2);
      expect(result[axis.coordinates]).toEqual(Array.from({ length: axis.count }, (_, index) => start + index));
      const plot = page.getByRole("img", { name: axis.label });
      await expect(plot).toBeVisible();
      await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue(String(sample.seed));
      if (axis.operation === "heatmap") {
        const bounds = await plot.boundingBox();
        if (!bounds || !result.x_values || !result.y_values) throw new Error("The heatmap has no plotted cells.");
        const replayed = page.waitForResponse((response) => {
          if (new URL(response.url()).pathname !== "/api/models/simulate" || !response.ok()) return false;
          const config = parseStudioJson(response.request().postData() ?? "") as { seed?: number; trial?: string };
          return config.seed === start && config.trial === "replay";
        });
        await plot.click({ position: {
          x: 52 + (bounds.width - 64) / (2 * result.x_values.length),
          y: 22 + (bounds.height - 54) * (1 - 0.5 / result.y_values.length),
        } });
        const run = parseStudioJson(await (await replayed).text()) as {
          experiment: { randomness: { seed: number } }; stats: { rate_hz: number };
        };
        expect(run.experiment.randomness.seed).toBe(start);
        expect(run.stats.rate_hz).toBe(result.rates?.[0]?.[0]);
        await expect(page.getByRole("textbox", { name: "seed", exact: true })).toHaveValue(String(start));
      }
    }
  });
}

test("a saved bifurcation sweep replays the measured extrema from its fresh trial", async ({ page, request }) => {
  const name = `bifurcation-replay-${Date.now()}`;
  const headers = { "Sec-Fetch-Site": "none" };
  const saved = await request.post("/api/project/save", {
    headers, data: { name, state: {
      sourceMode: "ode", equations: ["dv/dt = -v + I + scale * xi"], odeParams: { scale: 1 },
      dt: 0.2, duration: 12.8, current: 0.8, protocol: "sine", frequencyHz: 17, trial: "fresh",
    } },
  });
  await expect(saved).toBeOK();
  await openWorkbench(page);
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await page.getByRole("tab", { name: "Bifurcation", exact: true }).click();
  await page.getByRole("combobox", { name: "Sweep X", exact: true }).selectOption("scale");

  const runSweep = async (trial: "fresh" | "replay", seed?: number | bigint) => {
    const pending = page.waitForResponse((response) =>
      new URL(response.url()).pathname === "/api/analysis/jobs" && response.request().method() === "POST",
    );
    await page.getByTestId("analysis-job-control-submit").click();
    const submitted = await pending;
    expect(submitted.ok()).toBe(true);
    expect(parseStudioJson(submitted.request().postData() ?? "")).toMatchObject({
      analysis: "bifurcation",
      payload: { sweep_param: "scale", protocol: "sine", frequency_hz: 17, trial,
        ...(seed === undefined ? {} : { seed }) },
    });
    const { status_route: statusRoute } = await submitted.json() as { status_route: string };
    const readJob = async () => {
      const response = await request.get(statusRoute, { headers });
      await expect(response).toBeOK();
      return parseStudioJson(await response.text()) as {
        status: string;
        execution_model: string;
        result: {
          param_values: number[];
          attractors: number[][];
          attractor_kinds: string[];
          randomness: { seed: number | bigint; seed_source: string; effective_trial: string };
        };
      };
    };
    await expect.poll(async () => (await readJob()).status).toBe("completed");
    const completed = await readJob();
    expect(completed.execution_model).toBe("process");
    await expect(page.getByRole("img", { name: /^Extrema of .* swept over scale/ })).toBeVisible();
    return completed.result;
  };

  const fresh = await runSweep("fresh");
  expect(fresh.randomness).toMatchObject({ effective_trial: "fresh", seed_source: "drawn" });
  const { seed } = fresh.randomness;
  await page.getByRole("combobox", { name: "trial mode", exact: true }).selectOption("replay");
  await enterReplaySeed(page, seed, "/api/simulate");

  const replay = await runSweep("replay", seed);
  expect(replay.randomness).toMatchObject({ seed, effective_trial: "replay", seed_source: "request" });
  expect(replay.param_values).toEqual(fresh.param_values);
  expect(replay.attractors).toEqual(fresh.attractors);
  expect(replay.attractor_kinds).toEqual(fresh.attractor_kinds);
  const first = replay.attractors[0];
  if (first === undefined || first.length === 0) throw new Error("The sweep did not measure its first point");
  const table = page.getByRole("table", { name: /^Extrema of .* at each value of scale/ });
  await showDataTable(page);
  const row = table.getByRole("row").nth(1);
  await expect(row.getByRole("cell").nth(2)).toHaveText(String(Number(Math.min(...first).toPrecision(4))));
  await expect(row.getByRole("cell").nth(3)).toHaveText(String(Number(Math.max(...first).toPrecision(4))));
});

test("at twice the zoom the page does not scroll sideways", async ({ page }) => {
  // 200 % zoom on a 1280-pixel window leaves 640 CSS pixels.
  await page.setViewportSize({ width: 640, height: 400 });
  await openWorkbench(page);
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(0);
});

for (const width of [1280, 640]) {
  test(`no view lets the page be scrolled past its end in a window of ${width} pixels`, async ({ page }) => {
    await page.setViewportSize({ width, height: 720 });
    await openWorkbench(page);
    /** How far the page goes on below the frame that holds all of it. */
    const beyond = () => page.evaluate(() => {
      const frame = document.querySelector(".studio");
      if (frame === null) throw new Error("The page has no frame.");
      const { scrollHeight, scrollTop } = document.documentElement;
      return scrollHeight - Math.ceil(frame.getBoundingClientRect().bottom + scrollTop);
    });
    const found: Record<string, number> = {};
    let opened = 0;
    for (const tab of await page.getByRole("tab").all()) {
      if (await tab.isDisabled()) continue;
      await tab.click();
      await expect(tab).toHaveAttribute("aria-selected", "true");
      opened += 1;
      const pixels = await beyond();
      if (pixels > 0) found[await tab.innerText()] = pixels;
    }
    expect(opened).toBeGreaterThan(15);
    expect(found).toEqual({});
  });

  test(`every model in the library shows its whole name and its badges in a window of ${width} pixels`, async ({ page }) => {
    await page.setViewportSize({ width, height: 720 });
    await openWorkbench(page);
    await expect(page.locator("button.model-row-select").first()).toBeVisible();
    // Long names used to run on under the badges beside them, and then the badges left some names no room at all.
    const rows = await page.locator("button.model-row-select").evaluateAll((buttons) => buttons.map((button) => {
      const name = button.querySelector('[id$="-name"]'), badges = button.parentElement?.nextElementSibling;
      const list = button.closest('[role="list"]');
      if (!name || !badges || !list) throw new Error("A row has no name, no badges or no list.");
      const [a, b, room] = [name, badges, list].map((element) => element.getBoundingClientRect()) as [DOMRect, DOMRect, DOMRect];
      return {
        model: name.textContent,
        whole: name.clientWidth > 0 && name.scrollWidth <= name.clientWidth,
        apart: a.right <= b.left || a.bottom <= b.top,
        inside: b.width > 0 && b.left >= room.left && b.right <= room.right && badges.scrollWidth <= badges.clientWidth,
      };
    }));
    expect(rows.length).toBeGreaterThan(100);
    expect(rows.filter(({ whole, apart, inside }) => !whole || !apart || !inside)).toEqual([]);
  });
}

for (const width of [1280, 1024, 640]) {
  test(`the cards, the readiness checks and the administration show their whole texts in a window of ${width} pixels`, async ({ page }) => {
    await page.setViewportSize({ width, height: 720 });
    await openWorkbench(page);
    await page.getByRole("tab", { name: "Admin", exact: true }).click();
    await expect(page.locator(".admin-metrics > div").filter({ hasText: "Route inventory" })).toBeVisible();
    const { count, notWhole } = await textsNotWhole(page);
    expect(count).toBeGreaterThan(100);
    expect(notWhole).toEqual([]);
  });
}

test("the readiness checks in the administration keep the distance of the texts around them from the frame", async ({ page }) => {
  await openWorkbench(page);
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  await expect(page.locator(".admin-metrics > div").filter({ hasText: "Route inventory" })).toBeVisible();
  /** How far a block of the administration's first section stands from the section's sides. */
  const distances = (selector: string) => page.locator(".admin-section").first().locator(selector).first().evaluate((block) => {
    const frame = block.closest(".admin-section")?.getBoundingClientRect(), { left, right } = block.getBoundingClientRect();
    return frame === undefined ? null : [Math.round(left - frame.left), Math.round(frame.right - right)];
  });
  const list = await distances(".admin-audit-row");
  expect(list?.every((side) => side >= 12)).toBe(true);
  expect(await distances(".studio-readiness")).toEqual(list);
});

test("every button of every view has the look of the page, not the browser's own", async ({ page }) => {
  await openWorkbench(page);
  /** The names of the buttons on view that still have the background or the raised border the browser gives a button. */
  const plain = () => page.evaluate(() => {
    const sample = document.body.appendChild(document.createElement("button"));
    sample.style.all = "revert";
    const { backgroundColor, borderStyle } = getComputedStyle(sample);
    sample.remove();
    return [...document.querySelectorAll("button")].filter((button) => {
      const style = getComputedStyle(button);
      return style.backgroundColor === backgroundColor || style.borderStyle === borderStyle;
    }).map((button) => button.textContent.trim() || button.getAttribute("aria-label"));
  });
  const tabs = page.getByRole("tab");
  const found: Record<string, (string | null)[]> = {};
  let opened = 0;
  for (const tab of await tabs.all()) {
    if (await tab.isDisabled()) continue;
    await tab.click();
    await expect(tab).toHaveAttribute("aria-selected", "true");
    opened += 1;
    const names = await plain();
    if (names.length > 0) found[await tab.innerText()] = names;
  }
  expect(opened).toBeGreaterThan(15);
  await page.getByRole("button", { name: "Recordings", exact: true }).click();
  await expect(page.locator("#recordings-heading")).toBeVisible();
  const recordings = await plain();
  await page.getByRole("button", { name: "Hardware catalogue", exact: true }).click();
  await expect(page.getByRole("button", { name: "Close hardware catalogue" })).toBeVisible();
  expect([found, recordings, await plain()]).toEqual([{}, [], []]);
});

test("the signs on the buttons that zoom the network canvas stand out from their ground", async ({ page }) => {
  await openWorkbench(page);
  await page.getByRole("tab", { name: "Network canvas", exact: true }).click();
  await page.getByRole("button", { name: "+ Exc", exact: true }).click();
  const buttons = page.locator(".react-flow__controls-button");
  await expect(buttons).toHaveCount(4);
  const colours = await buttons.evaluateAll((found) => found.map((button) => {
    const { backgroundColor, color } = getComputedStyle(button);
    return [backgroundColor, color] as const;
  }));
  for (const [ground, sign] of colours) {
    const [behind, drawn] = [parseRgba(ground), parseRgba(sign)];
    if (behind === null || drawn === null) throw new Error(`The colours ${ground} and ${sign} cannot be read.`);
    // What WCAG 2.2, 1.4.11, asks of a sign that is no text.
    expect(contrastRatio(behind, drawn), `${sign} on ${ground}`).toBeGreaterThanOrEqual(3);
  }
});

test("the dots beside the synthesis tools stay round however long the versions are", async ({ page }) => {
  // So narrow that one tool with its version fills more than a line.
  await page.setViewportSize({ width: 400, height: 900 });
  await openWorkbench(page);
  await page.getByRole("tab", { name: "FPGA synthesis", exact: true }).click();
  const tools = page.getByText(/^(yosys|nextpnr_ice40|nextpnr_ecp5|firtool) (un)?available/);
  await expect(tools).toHaveCount(4);
  const sizes = await tools.evaluateAll((found) => found.map((tool) => {
    const { width, height } = tool.firstElementChild?.getBoundingClientRect() ?? { width: 0, height: 0 };
    return [Math.round(width), Math.round(height)];
  }));
  expect(sizes).toEqual([[6, 6], [6, 6], [6, 6], [6, 6]]);
});

test("the administration shows the whole names of recorded actions, evidence and job states", async ({ page }) => {
  // Only a service with accounts records what was asked of it.
  const password = randomBytes(32).toString("base64url"), server = await startCandidateTestServer(password, ["studio.admin"]);
  try {
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await page.goto(`${server.origin}/studios/sc-neurocore/`);
    await page.getByLabel("Studio username", { exact: true }).fill("alice");
    await page.getByLabel("Studio password", { exact: true }).fill(password);
    await page.getByRole("button", { name: "Login browser session" }).click();
    await expect(page.getByRole("button", { name: "Logout browser session" })).toBeVisible();
    await page.getByLabel("Save project", { exact: true }).click();
    const saving = page.getByRole("dialog", { name: "Save project" }), project = "Responses of the second layer to a slow ramp";
    await saving.getByLabel("Project name").fill(project);
    await saving.getByRole("button", { name: "Save", exact: true }).click();
    await expect(page.locator(".operator-workbench-value").getByText(project, { exact: true })).toBeVisible();
    await page.getByRole("tab", { name: "Admin", exact: true }).click();
    await page.getByLabel("New browser username").fill("ada");
    await page.getByLabel("New browser principal").fill("ada");
    await page.getByLabel("New browser secret").fill(randomBytes(32).toString("base64url"));
    await page.getByRole("button", { name: "Create browser user" }).click();
    await expect(page.getByLabel("ada browser roles")).toBeVisible();
    await page.getByRole("button", { name: "Export audit events" }).click();
    // The page reads the users and the service accounts at once, so either question can be the last one recorded.
    await expect(page.locator(".admin-metrics > div").filter({ hasText: "Latest identity" }))
      .toContainText(/studio\.identity\.(browser_users|service_accounts)\.list/);
    await page.getByRole("button", { name: "Create evidence bundle" }).click();
    await expect(page.locator(".admin-manifest-row span")).toHaveText(["audit_export", "evidence_chain"]);
    expect((await textsNotWhole(page)).notWhole).toEqual([]);

    // The longest words that these rows can hold, written into them: no test can make a worker outlive its job at will.
    const longest = { ".admin-job-row": "interrupted", ".admin-manifest-row": "simulation_result", ".admin-audit-row": "worker left running" };
    for (const [row, words] of Object.entries(longest)) {
      await page.locator(`${row} span`).first().evaluate((span, text) => { span.textContent = text; }, words);
    }
    expect((await textsNotWhole(page)).notWhole).toEqual([]);
  } finally {
    await server.stop();
  }
});

test("native model steps agree across keyboard, simulation, export and project reopen", {
  tag: "@installed-journey:native-model-step",
}, async ({ page, browser }) => {
  await openWorkbench(page);
  /** Observe a real model run before triggering the user action. */
  function nextRun(target: Page, name: string) {
    return target.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/models/simulate"
      && (reply.request().postDataJSON() as { model_name: string }).model_name === name);
  }
  /** Compare native inputs, recorded milliseconds and the unabridged trace. */
  async function checkRun(pending: ReturnType<typeof nextRun>, native: number, ms: number, count: number) {
    const reply = await pending;
    expect(reply.ok(), await reply.text()).toBe(true);
    expect(reply.request().postDataJSON()).toMatchObject({ dt: native, duration: 100 });
    const result = await reply.json() as { raw: { drive: number[] } };
    expect(result).toMatchObject({ dt: ms, n_steps: count, effective_inputs: { dt: native, step_ms: ms } });
    expect(result.raw.drive).toHaveLength(count);
    return result;
  }
  const exact = page.getByRole("textbox", { name: "Exact time step (s)" });
  const slider = page.getByRole("slider", { name: "dt (s)", exact: true });
  const jansen = "JansenRitUnit";
  for (const [name, native, ms, count] of [
    ["AstrocyteModel", 0.01, 10, 10],
    ["IntegerQIFNeuron", 1, 1, 100],
    ["WongWangUnit", 0.0001, 0.1, 1000],
    [jansen, 0.0001, 0.1, 1000],
  ] as const) {
    await page.getByPlaceholder("Search models...").fill(name);
    const initial = nextRun(page, name);
    await page.getByTestId(`model-contract-${name}`).locator("..").click();
    const reply = await initial;
    if (name === "WongWangUnit" && (reply.request().postDataJSON() as { params: { sigma?: number } }).params.sigma !== 0) {
      const quiet = nextRun(page, name);
      await page.getByTestId("slider-sigma").fill("0");
      expect((await quiet).request().postDataJSON()).toMatchObject({ params: { sigma: 0 } });
      await checkRun(quiet, native, ms, count);
    } else {
      await checkRun(initial, native, ms, count);
    }
    if (name === "IntegerQIFNeuron") {
      await expect(page.getByTestId("fixed-clock")).toContainText("Fixed step · 1 ms per sample");
      await expect(page.getByTestId("slider-dt")).toHaveCount(0);
    } else {
      await expect(exact).toHaveValue(String(native));
      await expect(slider).toHaveValue(String(native));
      await expect(slider).toHaveAttribute("aria-valuetext", `${native} s`);
      await expect(page.getByText(`${native} s · ${ms} ms per sample`, { exact: true })).toBeVisible();
      if (name !== jansen) await exact.fill("1e-");
    }
  }
  const applied = nextRun(page, jansen);
  await exact.fill("5e-5");
  await exact.press("Enter");
  const accepted = await checkRun(applied, 0.00005, 0.05, 2000);
  await expect(slider).toHaveValue("0.00005");
  const unexpected: Request[] = [];
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/models/simulate") unexpected.push(request);
  });
  await exact.fill("0");
  await exact.press("Enter");
  await expect(exact).toHaveAttribute("aria-invalid", "true");
  await expect(page.getByRole("button", { name: "Apply time step", exact: true })).toBeDisabled();
  await exact.press("Escape");
  await expect(exact).toHaveValue("0.00005");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "JSON", exact: true }).click();
  expect(parseStudioJson(readFileSync(await (await download).path(), "utf8"))).toMatchObject(accepted);
  expect(unexpected).toHaveLength(0);

  const project = `native-clock-${Date.now()}`;
  await page.locator('button[aria-label="Save project"]').click();
  await page.getByRole("textbox", { name: "Project name" }).fill(project);
  const saved = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/api/project/save");
  await page.getByRole("dialog").getByRole("button", { name: "Save", exact: true }).click();
  expect((await saved).ok()).toBe(true);
  const reopened = await browser.newPage();
  try {
    await openWorkbench(reopened);
    await reopened.getByRole("button", { name: "Refresh projects" }).click();
    const repeat = nextRun(reopened, jansen);
    await reopened.getByRole("button", { name: `Open project ${project} r1` }).click();
    const replay = await checkRun(repeat, 0.00005, 0.05, 2000);
    expect(replay.raw).toEqual(accepted.raw);
    await expect(reopened.getByRole("textbox", { name: "Exact time step (s)" })).toHaveValue("0.00005");
    const reset = nextRun(reopened, jansen);
    await reopened.getByRole("button", { name: "Reset time step", exact: true }).click();
    await checkRun(reset, 0.0001, 0.1, 1000);
  } finally {
    await reopened.close();
  }
});

test("a view shortcut replaces Recordings even when the requested tab is already selected", async ({ page }) => {
  await openWorkbench(page);
  const recordings = page.getByRole("button", { name: "Recordings", exact: true });
  const title = page.locator("#studio-title");
  const trace = page.getByRole("tab", { name: "Trace", exact: true });
  await trace.click();
  await recordings.click();
  await expect(page.getByRole("heading", { name: "Recordings", exact: true })).toBeVisible();
  await title.focus();
  await page.keyboard.press("Control+1");
  await expect(recordings).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("1");
  await expect(recordings).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByRole("tabpanel", { name: "Trace", exact: true })
    .getByRole("img", { name: /^Trace of / })).toBeVisible();

  await recordings.click();
  await title.focus();
  await page.keyboard.press("3");
  await expect(page.getByRole("tab", { name: "f-I curve", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tabpanel", { name: "f-I curve", exact: true })).toBeVisible();
  await expect(recordings).toHaveAttribute("aria-pressed", "false");
});
