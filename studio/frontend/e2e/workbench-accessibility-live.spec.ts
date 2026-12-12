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

import { readFileSync } from "node:fs";
import { expect, test, type Locator, type Page, type Request } from "@playwright/test";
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
  await expect(plot).toBeVisible({ timeout: 120_000 });
  await expect(plot).toHaveAttribute("aria-label", /\d+ points: .*Currents are in the model's own units\.$/);

  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table", { name: "f-I curve: firing rate at each constant current" });
  await expect(table).toBeVisible();
  expect(await table.getByRole("columnheader").allInnerTexts()).toEqual(["Current", "Rate (Hz)"]);
  expect(await table.getByRole("rowheader").count()).toBeGreaterThan(1);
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

test("no model name in the library runs under the badges beside it", async ({ page }) => {
  await openWorkbench(page);
  await expect(page.locator("button.model-row-select").first()).toBeVisible();
  // Long names (ClosedFormContinuous, CompositionalBinding) used to run on
  // under the tier badges; each name now ends in an ellipsis before them.
  const overlapping = await page.evaluate(() => {
    const found: string[] = [];
    for (const button of document.querySelectorAll<HTMLElement>("button.model-row-select")) {
      const name = button.firstElementChild;
      const badges = button.parentElement?.nextElementSibling;
      if (!name || !badges) continue;
      const a = name.getBoundingClientRect();
      const b = badges.getBoundingClientRect();
      if (a.width > 0 && b.width > 0 && a.right > b.left + 0.5) found.push(name.textContent);
    }
    return found;
  });
  expect(overlapping).toEqual([]);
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
