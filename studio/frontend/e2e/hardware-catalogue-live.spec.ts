// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live hardware catalogue discovery and workbench selection

import { spawn } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:net";
import { join } from "node:path";

import { expect, test } from "@playwright/test";
import type { HardwareCatalogueResponse } from "../src/hardwareCatalogueTypes";
import { answers, ended, ownService } from "./ownService";

/**
 * Ask the system for a port that nothing uses.
 *
 * @returns The port.
 */
async function freePort(): Promise<number> {
  const probe = createServer().listen(0, "127.0.0.1");
  await once(probe, "listening");
  const address = probe.address();
  probe.close();
  await once(probe, "close");
  if (address === null || typeof address === "string") throw new Error("The system gave no port.");
  return address.port;
}

/**
 * Run a service and the server of the page for one case alone, so that the case can end the service and start it again.
 *
 * The servers that the configuration starts belong to every case of the run.
 *
 * @returns The page's address, the end and the start of the service, and the end of everything.
 */
async function ownStudio(): Promise<{
  page: string; stopService: () => Promise<void>; startService: () => Promise<void>; end: () => Promise<void>;
}> {
  const api = `http://127.0.0.1:${String(await freePort())}`, ui = `http://127.0.0.1:${String(await freePort())}`;
  const service = await ownService(api, ui);
  const pages = spawn(process.execPath, [join(import.meta.dirname, "../node_modules/vite/bin/vite.js"),
    ...(process.env.SC_NEUROCORE_STUDIO_LIVE_BUILT === "1" ? ["preview"] : []),
    // The configuration serves the same folder, and Vite refuses a second server there unless it is told that this is meant.
    "--host", "127.0.0.1", "--port", new URL(ui).port, "--strictPort", "--bypass-lock"], {
    cwd: join(import.meta.dirname, ".."), stdio: ["ignore", "ignore", "inherit"], env: { ...process.env, SC_NEUROCORE_STUDIO_API_ORIGIN: api },
  });
  const end = async () => { await ended(pages); await service.end(); };
  const page = `${ui}/studios/sc-neurocore/`;
  try { await service.start(); await answers(page, pages); } catch (failure) { await end(); throw failure; }
  return { page, end, stopService: service.stop, startService: service.start };
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

test("actual registration discovery preserves all targets and selects without executing tools", async ({ page, browser }) => {
  const operations: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST") operations.push(new URL(request.url()).pathname);
  });
  const entryResponse = await page.goto("./");
  if (entryResponse === null) throw new Error("Studio entry returned no HTTP response");
  await test.info().attach("served-ui-index.html", { body: await entryResponse.body(), contentType: "text/html" });
  await test.info().attach("browser-version", { body: browser.version(), contentType: "text/plain" });
  await page.getByRole("button", { name: "Models", exact: true }).click();
  const response = page.waitForResponse((item) =>
    new URL(item.url()).pathname === "/api/hardware/catalogue" && item.ok(),
  );
  await page.getByRole("tab", { name: "FPGA synthesis", exact: true }).click();
  const catalogue = (await (await response).json()) as HardwareCatalogueResponse;
  await test.info().attach("hardware-catalogue.json", {
    body: JSON.stringify(catalogue, null, 2), contentType: "application/json",
  });
  const section = page.getByRole("region", { name: "Hardware catalogue", exact: true });
  await section.getByText("Hardware catalogue", { exact: true }).click();
  await expect(section.getByRole("article")).toHaveCount(catalogue.entries.length);
  for (const entry of catalogue.entries) {
    await expect(section.getByRole("article", { name: entry.name, exact: true })).toBeVisible();
    expect(entry.evidence_level).toBe("registration");
    expect(entry.physical_evidence).toEqual([]);
  }
  expect(catalogue.entries.map((entry) => entry.target_id)).toEqual(expect.arrayContaining([
    "brainscales2", "brainscales3", "dynap_se", "loihi2", "spinnaker2", "board:pynq_z2",
    "fpga:ice40", "fpga:ecp5", "fpga:gowin", "fpga:xilinx",
  ]));
  const target = page.getByRole("combobox", { name: "FPGA target", exact: true });
  const profiles = catalogue.entries.flatMap((entry) =>
    entry.synthesis_profile === null ? [] : [entry.synthesis_profile.target],
  );
  await expect(target.locator("option")).toHaveCount(profiles.length);
  expect(await target.locator("option").evaluateAll((options) =>
    options.map((option) => (option as HTMLOptionElement).value),
  )).toEqual(profiles);
  await expect(section.getByRole("button", { name: "Use GOWIN target", exact: true })).toBeDisabled();
  await section.getByRole("button", { name: "Use ECP5 target", exact: true }).click();
  await expect(target).toHaveValue("ecp5");

  await section.getByRole("textbox", { name: "Search hardware" }).fill(" DyNaP ");
  await expect(section.getByRole("article")).toHaveCount(1);
  await expect(section.getByRole("article", { name: "DYNAP-SE" })).toContainText("capability_manifest");
  await expect(target).toHaveValue("ecp5");
  await section.getByRole("textbox", { name: "Search hardware" }).fill("");
  await section.getByRole("combobox", { name: "Hardware category" }).selectOption("board");
  await expect(section.getByRole("article")).toHaveCount(1);
  await expect(section.getByRole("article", { name: "PYNQ-Z2" })).toContainText("EMULATION mode");
  await page.screenshot({ path: test.info().outputPath("hardware-catalogue.png") });

  await page.getByRole("button", { name: "ODE", exact: true }).click();
  await page.getByRole("tab", { name: "FPGA synthesis", exact: true }).click();
  const odeCatalogue = page.getByRole("region", { name: "Hardware catalogue", exact: true });
  if (await odeCatalogue.locator("details").getAttribute("open") === null) {
    await odeCatalogue.getByText("Hardware catalogue", { exact: true }).click();
  }
  await odeCatalogue.getByRole("combobox", { name: "Hardware category" }).selectOption("fpga");
  await odeCatalogue.getByRole("button", { name: "Use GOWIN target", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "FPGA target", exact: true })).toHaveValue("gowin");
  expect(operations.filter((path) =>
    path.startsWith("/api/synth/") || path.startsWith("/api/deploy")
    || path.includes("/jobs"),
  )).toEqual([]);
});

test("a service that is away is said in words, and the catalogue is there once the service is back", async ({ browser }) => {
  const studio = await ownStudio();
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await page.goto(studio.page);
    await expect(page.getByText(/^\d+\/[1-9]\d* models$/)).toBeVisible();
    // The page has read what the service can do; without it the view could not be opened.
    const view = page.getByRole("tab", { name: "FPGA synthesis", exact: true });
    await expect(view).toBeEnabled();
    await studio.stopService();
    const refused = page.waitForResponse((answer) => new URL(answer.url()).pathname === "/api/hardware/catalogue");
    await view.click();
    expect((await refused).status()).toBe(502);
    const section = page.getByRole("region", { name: "Hardware catalogue", exact: true });
    await section.getByText("Hardware catalogue", { exact: true }).click();
    await expect(section.getByRole("alert")).toContainText("The service behind this page does not answer. Check that it runs, then try again.");
    await expect(section.getByRole("article")).toHaveCount(0);

    await studio.startService();
    const response = page.waitForResponse((answer) => new URL(answer.url()).pathname === "/api/hardware/catalogue" && answer.ok());
    await section.getByRole("button", { name: "Retry hardware catalogue" }).click();
    const catalogue = (await (await response).json()) as HardwareCatalogueResponse;
    expect(catalogue.entries.length).toBeGreaterThan(0);
    await expect(section.getByRole("article")).toHaveCount(catalogue.entries.length);
    await expect(section.getByRole("alert")).toHaveCount(0);
  } finally { await context.close(); await studio.end(); }
});

test("a page that cannot read what the service offers says so and starts nothing, until a retry reads it", async ({ browser }) => {
  const studio = await ownStudio();
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await studio.stopService();
    await page.goto(studio.page);
    const banner = page.getByRole("alert").filter({ hasText: "could not read its capability registry" });
    await expect(banner).toBeVisible();
    const closed = page.locator(".capability-blocked-panel");
    await expect(closed).toContainText("The Studio has not read yet what the service offers, so this view stays closed.");

    const runs: string[] = [];
    page.on("request", (request) => { if (request.method() === "POST") runs.push(new URL(request.url()).pathname); });
    await page.keyboard.press("Space");
    // A run would send its request within the key press, so it would come before this one.
    await page.evaluate(async () => { await fetch("/api/health"); });
    expect(runs).toEqual([]);

    await studio.startService();
    await banner.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(banner).toHaveCount(0);
    await expect(closed).toHaveCount(0);
    await expect(page.getByText(/^\d+\/[1-9]\d* models$/)).toBeVisible();
  } finally { await context.close(); await studio.end(); }
});

test("toolbar discovery works independently of optional synthesis tools", async ({ page, browser }) => {
  const operations: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST") operations.push(new URL(request.url()).pathname);
  });
  const initialSimulation = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok(),
  );
  const entry = await page.goto("./");
  if (entry === null) throw new Error("Studio entry returned no HTTP response");
  await test.info().attach("served-ui-index.html", { body: await entry.body(), contentType: "text/html" });
  await test.info().attach("browser-version", { body: browser.version(), contentType: "text/plain" });
  const capabilities = await page.request.get("/api/studio/capabilities");
  expect(capabilities.ok()).toBe(true);
  await test.info().attach("actual-capabilities.json", {
    body: await capabilities.body(), contentType: "application/json",
  });
  await initialSimulation;
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeVisible();
  operations.length = 0;
  const trigger = page.getByRole("button", { name: "Hardware catalogue", exact: true });
  await expect(trigger).toBeEnabled();
  const response = page.waitForResponse((item) =>
    new URL(item.url()).pathname === "/api/hardware/catalogue" && item.ok(),
  );
  await trigger.focus();
  await page.keyboard.press("Space");
  const catalogue = (await (await response).json()) as HardwareCatalogueResponse;
  await test.info().attach("hardware-catalogue.json", {
    body: JSON.stringify(catalogue, null, 2), contentType: "application/json",
  });
  const modal = page.getByRole("dialog", { name: "Hardware catalogue", exact: true });
  await expect(modal).toBeVisible();
  await expect(modal.getByRole("article")).toHaveCount(catalogue.entries.length);
  await modal.getByRole("textbox", { name: "Search hardware" }).fill("ecp5");
  await modal.getByRole("button", { name: "Use ECP5 target", exact: true }).click();
  await expect(modal.getByRole("button", { name: "Use ECP5 target", exact: true })).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("?");
  await expect(page.getByRole("dialog", { name: "Keyboard shortcuts", exact: true })).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(modal).toHaveCount(0);
  await expect(trigger).toBeFocused();
  await trigger.click();
  await expect(modal.getByRole("button", { name: "Use ECP5 target", exact: true })).toHaveAttribute("aria-pressed", "true");
  await modal.getByRole("button", { name: "Close hardware catalogue", exact: true }).click();
  await expect(modal).toHaveCount(0);
  await expect(trigger).toBeFocused();
  expect(operations).toEqual([]);
  const odeSimulation = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate" && response.ok(),
  );
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  await odeSimulation;
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeVisible();
  operations.length = 0;
  await trigger.click();
  await modal.getByRole("textbox", { name: "Search hardware" }).fill("gowin");
  await modal.getByRole("button", { name: "Use GOWIN target", exact: true }).click();
  await expect(modal.getByRole("button", { name: "Use GOWIN target", exact: true })).toHaveAttribute("aria-pressed", "true");
  await page.screenshot({ path: test.info().outputPath("hardware-catalogue-dialog.png") });
  await page.keyboard.press("Escape");
  expect(operations).toEqual([]);
});
