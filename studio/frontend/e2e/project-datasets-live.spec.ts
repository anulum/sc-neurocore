// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the recordings of a project that another tab replaces and brings back

import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { expect, test, type Page } from "@playwright/test";

import { browserRunFolder } from "./browserRunFolder";
import { storeDataset } from "./storedDataset";

/** Where the service that this run started keeps its projects. */
const PROJECTS = join(browserRunFolder(), "projects");

test.beforeEach(async ({ context }) => {
  await context.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
});

/**
 * Save the open work of a tab under a name.
 *
 * @param tab - The tab.
 * @param name - The name.
 */
async function save(tab: Page, name: string): Promise<void> {
  const answer = tab.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save");
  await tab.getByLabel("Save project", { exact: true }).click();
  const dialog = tab.getByRole("dialog", { name: "Save project" });
  await dialog.getByLabel("Project name").fill(name);
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  expect((await answer).status()).toBe(200);
}

/**
 * Open a project from the list as it is now.
 *
 * @param tab - The tab.
 * @param name - The project.
 */
async function open(tab: Page, name: string): Promise<void> {
  await tab.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await tab.getByRole("button", { name: new RegExp(`^Open project ${name} `) }).click();
}

test("a project's recordings leave the page with the project and come back with it", async ({ page, context }) => {
  const name = `recordings-${String(Date.now())}`;
  await page.goto("./");
  await save(page, name);
  await storeDataset(PROJECTS, { project: name, revision: 1, recording: "eligible recording", eligibility: "eligible" });
  await storeDataset(PROJECTS, { project: name, revision: 1, recording: "refused recording", eligibility: "refused" });
  await page.getByRole("button", { name: "Recordings", exact: true }).click();
  const datasets = page.getByRole("region", { name: "Project datasets" });
  const rows = datasets.getByRole("listitem");
  await expect(rows).toHaveCount(2);
  const eligible = rows.filter({ hasText: "Current eligibility: eligible" });
  await expect(eligible).toHaveCount(1);
  await expect(rows.filter({ hasText: "Current eligibility: refused" })).toHaveCount(1);

  // Another tab deletes the project and saves its own work under the name.
  const peer = await context.newPage();
  await peer.goto("./");
  await peer.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await peer.getByRole("button", { name: `Delete project ${name}`, exact: true }).click();
  const restore = peer.getByRole("button", { name: `Restore ${name}, deleted ` });
  await expect(restore).toHaveCount(1);
  await save(peer, name);

  await open(page, name);
  await expect(datasets).toContainText("No signed datasets attached.");
  await expect(rows).toHaveCount(0);

  // It brings the first project back, once the name is free again.
  await peer.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await peer.getByRole("button", { name: `Delete project ${name}`, exact: true }).click();
  await expect(restore).toHaveCount(2);
  await restore.last().click();
  await expect(peer.getByRole("button", { name: `Open project ${name} r1`, exact: true })).toBeVisible();

  await open(page, name);
  await expect(rows).toHaveCount(2);
  const download = page.waitForEvent("download");
  await eligible.getByRole("button", { name: "Download Spike Log", exact: true }).click();
  expect(await readFile(await (await download).path(), "utf-8")).toBe("eligible recording");
});
