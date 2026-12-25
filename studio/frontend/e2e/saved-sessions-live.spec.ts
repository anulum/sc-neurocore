// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved sessions in two tabs of one browser, against the running Studio

import { readFileSync } from "node:fs";

import { expect, test, type Page } from "@playwright/test";

const MODEL = "PerfectIntegratorNeuron";

/**
 * Open the workbench and close its first tour.
 *
 * @param page - The tab.
 */
async function openWorkbench(page: Page): Promise<void> {
  const detail = page.waitForResponse((response) => new URL(response.url()).pathname === `/api/models/${MODEL}` && response.ok());
  await page.goto(`./#model=${MODEL}`);
  await detail;
  const tour = page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio", exact: true });
  await expect(tour).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(tour).not.toBeVisible();
}

/**
 * Set the current and fill in the name of a session, up to the last button.
 *
 * @param page - The tab.
 * @param name - The name.
 * @param current - The input current, by which the sessions are told apart.
 */
async function prepare(page: Page, name: string, current: string): Promise<void> {
  await page.getByTestId("slider-I").fill(current);
  await page.getByRole("button", { name: "Save session", exact: true }).click();
  await page.getByRole("dialog", { name: "Save session" }).getByLabel("Session name").fill(name);
}

/** Press the last button of the prompt. */
const confirm = (page: Page) => page.getByRole("dialog", { name: "Save session" }).getByRole("button", { name: "Save", exact: true }).click();
/** The controls that open a session, in the order of the list. */
const sessions = (page: Page) => page.getByRole("button", { name: /^Open session / });

test("two tabs keep each other's sessions, also when both save one name at the same moment", async ({ page, context }) => {
  await openWorkbench(page);
  const other = await context.newPage();
  // The tour has been closed for this browser, so the second tab starts without it.
  await other.goto(`./#model=${MODEL}`);
  await expect(other.getByTestId("slider-I")).toBeVisible();

  await prepare(page, "start", "11");
  await confirm(page);
  await expect(sessions(page)).toHaveText(["start"]);
  await expect(sessions(other)).toHaveText(["start"]);

  await Promise.all([prepare(page, "trial", "12"), prepare(other, "trial", "13")]);
  await Promise.all([confirm(page), confirm(other)]);
  for (const tab of [page, other]) {
    await expect(sessions(tab)).toHaveText([/^trial, .+/, /^trial, .+/, "start"]);
    await expect(tab.getByTestId("session-storage-status")).toHaveText("Session changes saved in this browser.");
  }

  // Each opens with its own current; the two were saved so close that their order is left open.
  const currents: string[] = [];
  for (const at of [0, 1]) {
    await page.getByTestId("slider-I").fill("1");
    await sessions(page).nth(at).click();
    await expect(page.getByTestId("slider-I")).not.toHaveValue("1");
    currents.push(await page.getByTestId("slider-I").inputValue());
  }
  expect([...currents].sort()).toEqual(["12", "13"]);

  await page.getByRole("button", { name: /^Delete session trial, / }).first().click();
  for (const tab of [page, other]) await expect(sessions(tab)).toHaveText(["trial", "start"]);
  await other.reload();
  await expect(sessions(other)).toHaveText(["trial", "start"]);
  await sessions(other).first().click();
  await expect(other.getByTestId("slider-I")).toHaveValue(currents[1] ?? "");
});

test("the list of an earlier release opens in full, and what cannot be read stays until it is removed", async ({ page }, testInfo) => {
  await openWorkbench(page);
  await prepare(page, "taken over", "14");
  await confirm(page);
  await expect(sessions(page)).toHaveText(["taken over"]);
  // Write the workspace just saved as version 4.3.0 kept it: one list, and no time.
  await page.evaluate(() => {
    const [key, text] = Object.entries(localStorage as Record<string, string>).find(([name]) => name.startsWith("sc-studio-session:")) ?? [];
    if (key === undefined || text === undefined) throw new Error("The saved session is missing.");
    const { name, state } = JSON.parse(text) as { name: string; state: unknown };
    localStorage.removeItem(key);
    localStorage.setItem("sc-studio-sessions", JSON.stringify([{ name, state }, { name: "no workspace" }]));
  });
  await page.reload();
  await expect(sessions(page)).toHaveText(["taken over"]);
  const unread = page.getByRole("group", { name: "Unreadable sessions" });
  await expect(unread).toContainText("One stored session cannot be read.");
  expect(await page.evaluate(() => localStorage.getItem("sc-studio-sessions"))).toBe('[{"name":"no workspace"}]');

  await prepare(page, "later", "15");
  await confirm(page);
  await expect(sessions(page)).toHaveText(["later", "taken over"]);
  await page.reload();
  await expect(unread).toBeVisible();
  const download = page.waitForEvent("download");
  await unread.getByRole("button", { name: "Download the text", exact: true }).click();
  const path = testInfo.outputPath("unread-sessions.txt");
  await (await download).saveAs(path);
  expect(readFileSync(path, "utf8")).toBe('{"name":"no workspace"}');
  await unread.getByRole("button", { name: "Remove from this browser", exact: true }).click();
  await expect(unread).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.getItem("sc-studio-sessions"))).toBeNull();
  await sessions(page).nth(1).click();
  await expect(page.getByTestId("slider-I")).toHaveValue("14");
});
