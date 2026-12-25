// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a verdict in a browser after the settings it was reached with have changed

import { readFile } from "node:fs/promises";

import { expect, test, type Page } from "@playwright/test";

const OUTDATED = "Computed with other settings than those on the page now.";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
});

/**
 * Wait for the service's next answer from a path.
 *
 * @param page - The page.
 * @param path - The path.
 */
async function answered(page: Page, path: string): Promise<void> {
  expect((await page.waitForResponse((response) => new URL(response.url()).pathname === path)).ok()).toBe(true);
}

test("a precision verdict says that the current it was reached with has changed", { tag: "@installed-journey:outdated-precision" }, async ({ page }, testInfo) => {
  const compared = answered(page, "/api/precision");
  await page.getByRole("button", { name: "Load experiment Float vs Q8.8 Precision", exact: true }).click();
  await compared;
  const plot = page.locator("canvas[role=img]");
  await expect(plot).toHaveAccessibleName(/333/);
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const caption = page.locator("caption");
  await expect(caption).toBeVisible();
  await expect(page.getByText(OUTDATED)).toHaveCount(0);

  const simulated = answered(page, "/api/simulate");
  await page.getByTestId("slider-I").fill("15");
  await simulated;
  await testInfo.attach("after-the-edit", { body: await page.screenshot(), contentType: "image/png" });
  await expect(plot).toHaveAccessibleName(new RegExp(`333.*${OUTDATED}`));
  await expect(caption).toContainText(OUTDATED);
  await expect(page.getByTestId("outdated-result")).toContainText(OUTDATED);
  await page.screenshot({ path: testInfo.outputPath("outdated.png") });

  const again = answered(page, "/api/precision");
  await page.getByRole("button", { name: "Check Q8.8 precision", exact: true }).click();
  await again;
  await expect(plot).not.toHaveAccessibleName(/333|other settings/);
  await expect(page.getByText(OUTDATED)).toHaveCount(0);
});

test("a trace whose settings were refused says that it is not theirs", { tag: "@installed-journey:outdated-refused-settings" }, async ({ page }) => {
  const simulated = answered(page, "/api/simulate");
  await page.getByRole("button", { name: "Load experiment Threshold Behavior", exact: true }).click();
  await simulated;
  const plot = page.locator("canvas[role=img]");
  await expect(plot).not.toHaveAccessibleName(new RegExp(OUTDATED));
  const files = page.getByRole("group", { name: "Import and export", exact: true });
  for (const kind of ["JSON", "CSV", "SVG"]) await expect(files.getByRole("button", { name: kind, exact: true })).toBeEnabled();
  // Longer than the service computes in one run, so the trace of the shorter run stays.
  const refused = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate");
  await page.getByTestId("slider-dt").fill("0.001");
  await page.getByTestId("slider-T (ms)").fill("2000");
  expect((await refused).ok()).toBe(false);
  await expect(plot).toHaveAccessibleName(new RegExp(OUTDATED));
  await expect(page.getByTestId("outdated-result")).toContainText(OUTDATED);
  for (const kind of ["JSON", "CSV", "SVG"]) await expect(files.getByRole("button", { name: kind, exact: true })).toBeDisabled();
});

test("a comparison is outdated while another model B is chosen, or none", { tag: "@installed-journey:outdated-comparison" }, async ({ page }) => {
  const picker = page.getByRole("combobox", { name: "Model B", exact: true });
  await picker.selectOption("Izhikevich2007Neuron");
  const compared = answered(page, "/api/compare");
  await page.getByRole("button", { name: "Run A/B", exact: true }).click();
  await compared;
  const plot = page.getByRole("img", { name: /^A\/B comparison.*Izhikevich2007Neuron/ });
  const notice = page.getByTestId("outdated-result");
  await expect(plot).toBeVisible();
  await expect(notice).toHaveCount(0);
  for (const other of ["ThetaNeuron", ""]) {
    await picker.selectOption(other);
    await expect(plot).toHaveAccessibleName(new RegExp(OUTDATED));
    await expect(notice).toContainText(OUTDATED);
    await picker.selectOption("Izhikevich2007Neuron");
    await expect(plot).not.toHaveAccessibleName(new RegExp(OUTDATED));
    await expect(notice).toHaveCount(0);
  }
});

test("a sweep says that the run length has changed, and is gone once another project is open", { tag: "@installed-journey:outdated-sweep" }, async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "").origin, stamp = String(Date.now());
  for (const duration of [80, 33]) {
    const saved = await page.request.post(`${origin}/api/project/save`, {
      headers: { "Sec-Fetch-Site": "none", Origin: origin },
      data: { name: `sweep-${String(duration)}-${stamp}`, state: {
        sourceMode: "model", selectedModelName: "Izhikevich2007Neuron", modelParams: { a: 0.025, b: -4 }, current: 500, dt: 0.1, duration,
      } },
    });
    expect(saved.ok()).toBe(true);
  }
  const open = async (duration: number) => {
    const simulated = answered(page, "/api/models/simulate");
    await page.getByRole("button", { name: `Open project sweep-${String(duration)}-${stamp} r1`, exact: true }).click();
    await simulated;
  };
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await open(80);
  await page.getByRole("tab", { name: "2-D sweep", exact: true }).click();
  const axes = page.getByRole("group", { name: "Sweep parameters", exact: true }).getByRole("combobox");
  await axes.nth(0).selectOption("a");
  await axes.nth(1).selectOption("b");
  await page.getByRole("button", { name: "Run async analysis", exact: true }).click();
  const sweep = page.getByRole("img", { name: /Firing rate over a × b/ });
  await expect(sweep).toBeVisible({ timeout: 120_000 });
  await expect(sweep).not.toHaveAccessibleName(new RegExp(OUTDATED));
  // Without its second parameter it is another sweep.
  await axes.nth(1).selectOption("");
  await expect(sweep).toHaveAccessibleName(new RegExp(OUTDATED));
  await axes.nth(1).selectOption("b");
  await expect(sweep).not.toHaveAccessibleName(new RegExp(OUTDATED));

  // The reader is told before they press a cell of it, also one who does not see the plot.
  await page.getByTestId("slider-T (ms)").fill("100");
  await expect(sweep).toHaveAccessibleName(new RegExp(OUTDATED));
  await expect(page.getByTestId("outdated-result")).toContainText(OUTDATED);
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table", { name: new RegExp(`Firing rate.*${OUTDATED}`) });
  await expect(table).toBeVisible();
  await page.getByTestId("slider-T (ms)").fill("80");
  await expect(sweep).not.toHaveAccessibleName(new RegExp(OUTDATED));
  await expect(table).toHaveCount(0);
  await page.getByRole("button", { name: "Data table", exact: true }).click();

  await open(33);
  await expect(sweep).toHaveCount(0);
  await expect(page.getByText(OUTDATED)).toHaveCount(0);
  await expect(page.getByRole("tab", { name: "2-D sweep", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByText("No 2-D sweep yet", { exact: true })).toBeVisible();
});

test("a characterisation is saved only for the drive, the model and the project it was made for", { tag: "@installed-journey:outdated-characterisation" }, async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "").origin, stamp = String(Date.now());
  const projects = [
    { selectedModelName: "LapicqueNeuron", modelParams: {}, current: 3, dt: 0.1, duration: 60, protocol: "constant" },
    { selectedModelName: "Izhikevich2007Neuron", modelParams: {}, current: 500, dt: 0.1, duration: 80, protocol: "sine", frequencyHz: 37.5 },
  ];
  for (const state of projects) {
    const saved = await page.request.post(`${origin}/api/project/save`, {
      headers: { "Sec-Fetch-Site": "none", Origin: origin },
      data: { name: `${state.selectedModelName}-${stamp}`, state: { sourceMode: "model", ...state } },
    });
    expect(saved.ok()).toBe(true);
  }
  const svg = page.getByRole("group", { name: "Import and export", exact: true }).getByRole("button", { name: "SVG", exact: true });
  const characterize = page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true });
  const plot = page.getByRole("img", { name: /of 20 currents measured/ });
  /** Characterise what is open and read the words of its picture. */
  const picture = async (): Promise<string> => {
    await characterize.click();
    await expect(plot).toBeVisible({ timeout: 120_000 });
    await expect(svg).toBeEnabled();
    const downloaded = page.waitForEvent("download");
    await svg.click();
    return readFile(await (await downloaded).path(), "utf8");
  };
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  // There and back again: what the first one left is gone each time.
  for (const [index, { selectedModelName, current }] of [...projects, ...projects.slice(0, 1)].entries()) {
    const simulated = answered(page, "/api/models/simulate");
    await page.getByRole("button", { name: `Open project ${selectedModelName}-${stamp} r1`, exact: true }).click();
    await simulated;
    await expect(characterize).toBeEnabled();
    if (index > 0) {
      await expect(plot).toHaveCount(0);
      await expect(svg).toBeDisabled();
    }
    const words = await picture();
    expect(words).toContain(`>Model characterisation: ${selectedModelName}</text>`);
    expect(words).toContain(index === 1 ? "Drive: sine at 37.5 Hz, base current 500 " : "Drive: constant, base current 3 ");
    expect(words).not.toContain(index === 1 ? "LapicqueNeuron" : "Izhikevich2007Neuron");
    if (index > 0) continue;

    await page.getByTestId("slider-I").fill(String(current + 1));
    await expect(plot).toHaveAccessibleName(new RegExp(OUTDATED));
    await expect(svg).toBeDisabled();
    await page.getByTestId("slider-I").fill(String(current));
    await expect(plot).not.toHaveAccessibleName(new RegExp(OUTDATED));
    await expect(svg).toBeEnabled();
  }
});

test("the note of an outdated result hides nothing of its plot", { tag: "@installed-journey:outdated-plot" }, async ({ page }, testInfo) => {
  await expect(page.locator("#studio-run-status")).toContainText(/\d+ spikes/, { timeout: 120_000 });
  await page.getByRole("banner").getByRole("button", { name: "Characterize", exact: true }).click();
  const plot = page.getByRole("img", { name: /of 20 currents measured/ }), note = page.getByTestId("outdated-result");
  await expect(plot).toBeVisible({ timeout: 240_000 });
  await page.getByTestId("slider-T (ms)").fill("120");
  await expect(note).toContainText(OUTDATED);
  const said = await note.boundingBox(), drawn = await plot.boundingBox();
  if (said === null || drawn === null) throw new Error("The plot or its note is not on the page.");
  expect(said.y + said.height).toBeLessThanOrEqual(drawn.y);
  expect(await note.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
  // The plot takes the room that is left, and stays within the window.
  expect(drawn.height).toBeGreaterThan(200);
  expect(drawn.y + drawn.height).toBeLessThanOrEqual(page.viewportSize()?.height ?? 0);
  await page.screenshot({ path: testInfo.outputPath("outdated-characterisation.png") });
});
