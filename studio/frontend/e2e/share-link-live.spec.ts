// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Workbench share links in a fresh browser session

import { expect, test, type Page } from "@playwright/test";
import { hostTime } from "../src/hostTime";

const model = "PerfectIntegratorNeuron";
const input = { current: "17", duration: "120", protocol: "step" };

/**
 * Wait for the named model and dismiss the initial tour in a new browser session.
 *
 * @param page - Workbench page.
 * @param url - Workbench address, including any link fragment.
 * @param expectedModel - Model detail expected from the live catalogue.
 */
async function openWorkbench(page: Page, url: string, expectedModel: string): Promise<void> {
  const detail = page.waitForResponse((response) =>
    new URL(response.url()).pathname === `/api/models/${expectedModel}` && response.ok());
  await page.goto(url);
  await detail;
  const tour = page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio", exact: true });
  await expect(tour).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(tour).not.toBeVisible();
}

test("a copied experiment link restores the documented inputs for a live simulation", async ({ page, browser }) => {
  await openWorkbench(page, `./#model=${model}`, model);
  await page.getByTestId("slider-I").fill(input.current);
  await page.getByTestId("slider-T (ms)").fill(input.duration);
  await page.getByTestId("protocol-select").selectOption(input.protocol);
  const origin = new URL(page.url()).origin;
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"], { origin });
  await page.getByRole("button", { name: "Share link", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "URL copied to clipboard" })).toBeVisible();
  const copied = new URL(await page.evaluate(() => navigator.clipboard.readText()));
  expect(copied.origin).toBe(origin);
  expect(copied.pathname).toBe(new URL(page.url()).pathname);
  expect(copied.hash).not.toBe("");

  const receiver = await browser.newContext();
  try {
    const receivingPage = await receiver.newPage();
    await openWorkbench(receivingPage, copied.href, model);
    await expect(receivingPage.getByTestId("slider-I")).toHaveValue(input.current);
    await expect(receivingPage.getByTestId("slider-T (ms)")).toHaveValue(input.duration);
    await expect(receivingPage.getByTestId("protocol-select")).toHaveValue(input.protocol);
    const runButton = receivingPage.getByRole("button", { name: "Run", exact: true });
    await expect(runButton).toBeEnabled();
    const run = receivingPage.waitForResponse((response) =>
      new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
    await runButton.click();
    const response = await run;
    expect(response.request().postDataJSON()).toMatchObject({
      model_name: model, current: Number(input.current), duration: Number(input.duration),
      protocol: input.protocol,
    });
    const result: unknown = await response.json();
    expect(result).toMatchObject({ model_name: model });
    await expect(receivingPage.getByRole("img", { name: /^Trace of / })).toBeVisible();
  } finally {
    await receiver.close();
  }
});

test("an experiment whose equations hold any letter is shared too", async ({ page, browser }) => {
  const equation = "dv/dt = -v + I  # ψ = 0 😀";
  await openWorkbench(page, `./#model=${model}`, model);
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  await page.getByRole("textbox", { name: "Equations", exact: true }).press("Control+a");
  const simulated = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate"
    && (response.request().postDataJSON() as { equations?: string[] }).equations?.includes(equation) === true);
  await page.keyboard.insertText(equation);
  expect((await simulated).status()).toBe(200);
  const { origin } = new URL(page.url());
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"], { origin });
  await page.getByRole("button", { name: "Share link", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "URL copied to clipboard" })).toBeVisible();
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  const sent = JSON.parse(atob(new URL(copied).hash.slice(1))) as { eq: string[]; c: number };
  expect(sent.eq).toEqual([equation]);

  const receiver = await browser.newContext();
  try {
    const receivingPage = await receiver.newPage();
    await openWorkbench(receivingPage, copied, model);
    await expect(receivingPage.getByTestId("slider-I")).toHaveValue(String(sent.c));
  } finally {
    await receiver.close();
  }
});

test("a link naming a retired model explains its refusal and leaves the default workbench usable", async ({ page }) => {
  const retired = "RetiredNotebookNeuron";
  const fragment = btoa(JSON.stringify({ m: "model", mn: retired, c: 17, d: 120, pr: "step" }));
  const startupRun = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
  await page.goto(`./#${fragment}`);
  const notice = page.getByTestId("link-notice");
  await expect(notice).toContainText(`This link opens "${retired}", which this catalogue does not hold.`);
  const tour = page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio", exact: true });
  await expect(tour).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(tour).not.toBeVisible();
  await expect(page.getByTestId("slider-I")).toHaveValue("10");
  await expect(page.getByTestId("slider-T (ms)")).toHaveValue("100");
  await expect(page.getByTestId("protocol-select")).toHaveValue("constant");
  await notice.getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(notice).not.toBeVisible();
  const response = await startupRun;
  expect(response.request().postDataJSON()).toMatchObject({
    current: 10, duration: 100, protocol: "constant",
  });
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
});

test("copy confirmation and a real simulation refusal keep their own lifetimes", async ({ page }) => {
  const modelName = "PoissonNeuron";
  await page.clock.install();
  await openWorkbench(page, `./#model=${modelName}`, modelName);
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  // The page's clock runs on until the pause reaches it, and it cannot be paused at a time that has passed.
  await page.clock.pauseAt(new Date(await page.evaluate((ahead) => Date.now() + ahead, hostTime(5_000))));

  const origin = new URL(page.url()).origin;
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"], { origin });
  const share = page.getByRole("button", { name: "Share link", exact: true });
  const confirmation = page.getByRole("alert").filter({ hasText: "URL copied to clipboard" });
  await share.click();
  await expect(confirmation).toBeVisible();
  await page.clock.runFor(1_250);
  await share.click();
  await expect(confirmation).toBeVisible();

  const invalidSeed = 65_536;
  const refused = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.status() === 422);
  await page.getByRole("textbox", { name: "seed", exact: true }).fill(String(invalidSeed));
  await page.clock.runFor(300);
  const response = await refused;
  const reason = `${modelName} accepts a seed in [0, 65535]; received ${invalidSeed}`;
  expect(await response.json()).toMatchObject({ detail: { field: "seed", reason } });
  const rejection = page.getByRole("alert").filter({ hasText: reason });
  await expect(rejection).toBeVisible();
  await expect(confirmation).toBeVisible();

  // Cross the first copy's deadline. The second confirmation and the refusal still belong here.
  await page.clock.runFor(451);
  await expect(confirmation).toBeVisible();
  await expect(rejection).toBeVisible();

  await page.clock.runFor(1_300);
  await expect(confirmation).not.toBeVisible();
  await expect(rejection).toBeVisible();
});
