// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recover the submitted project after a concurrent edit

import { expect, test, type Page, type Response } from "@playwright/test";

/** The project fields used by this browser scenario. */
interface ProjectState {
  equations: string[];
  [field: string]: unknown;
}

/**
 * Match the simulation of the edited or restored equation.
 *
 * @param response - Response observed by Playwright.
 * @param equation - Equation submitted to the simulator.
 * @returns Whether this is the expected simulation request.
 */
function simulates(response: Response, equation: string): boolean {
  if (!response.url().endsWith("/api/simulate")) return false;
  const request = response.request().postDataJSON() as { equations?: string[] };
  return request.equations?.includes(equation) === true;
}

/**
 * Read the workspace from the browser's actual save request.
 *
 * @param response - Response to the project save.
 * @returns The complete submitted workspace.
 */
function submitted(response: Response): ProjectState {
  const request = response.request().postDataJSON() as { state: ProjectState };
  return request.state;
}

/**
 * Change the equation and wait for the installed simulator to accept it.
 *
 * @param page - Workbench with the ODE editor open.
 * @param equation - New equation for the selected project.
 */
async function edit(page: Page, equation: string): Promise<void> {
  await page.getByRole("textbox", { name: "Equations", exact: true }).press("Control+a");
  const simulation = page.waitForResponse(r => simulates(r, equation));
  await page.keyboard.insertText(equation);
  expect((await simulation).status()).toBe(200);
}

/**
 * Submit the displayed workspace through the Save project dialog.
 *
 * @param page - Workbench to save.
 * @param name - Project name to submit.
 * @returns The save response received by the browser.
 */
async function save(page: Page, name: string) {
  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
  await dialog.getByLabel("Project name").fill(name);
  const response = page.waitForResponse(r => r.url().endsWith("/api/project/save"));
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  return response;
}

/**
 * Reopen a saved workspace through the project list and check the restored run.
 *
 * @param page - Workbench to restore into.
 * @param name - Saved project name.
 * @param revision - Expected current revision.
 * @param equation - Distinct equation carried by this revision.
 * @returns The entire workspace state from the installed server.
 */
async function openProject(page: Page, name: string, revision: number, equation: string) {
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const loaded = page.waitForResponse(r => new URL(r.url()).pathname === "/api/project/load/" + encodeURIComponent(name));
  const simulation = page.waitForResponse(r => simulates(r, equation));
  await page.getByRole("button", { name: `Open project ${name} r${revision}`, exact: true }).click();
  const project = await (await loaded).json() as { revision: number; state: ProjectState };
  expect(project.revision).toBe(revision);
  expect((await simulation).status()).toBe(200);
  return project.state;
}

/**
 * Hold delivery of the real backend response until the test releases it.
 *
 * @param page - Browser submitting the request.
 * @param pattern - Route to intercept once.
 * @returns The backend status promise and a release callback.
 */
async function holdResponse(page: Page, pattern: string) {
  let release!: () => void;
  const released = new Promise<void>(resolve => { release = resolve; });
  let arrived!: (status: number) => void;
  const status = new Promise<number>(resolve => { arrived = resolve; });
  await page.route(pattern, async route => {
    const response = await route.fetch();
    arrived(response.status());
    await released;
    await route.fulfill({ response });
  }, { times: 1 });
  return { status, release };
}

test("keep the submitted edit after switching projects and resolving a branch name collision",
  { tag: "@installed-journey:refused-edit-recovery" }, async ({ page, browser, baseURL }, info) => {
    test.setTimeout(180_000);
    if (!baseURL) throw new Error("Installed Studio URL missing");
    const shared = `Shared experiment ${Date.now()}`;
    const occupied = shared + " (from revision 1)";
    const alternate = shared + " recovered";
    const first = "dv/dt = 0.25 + I";
    const winner = "dv/dt = 0.50 + I";
    const loser = "dv/dt = 0.75 + I";
    const other = "dv/dt = 0.10 + I";
    const peer = await browser.newPage();
    try {
      for (const editor of [page, peer]) {
        await editor.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
        await editor.goto(baseURL);
      }
      await page.getByRole("button", { name: "ODE", exact: true }).click();
      await edit(page, first);
      expect((await save(page, shared)).status()).toBe(200);
      await openProject(peer, shared, 1, first);
      await edit(peer, winner);
      const won = await save(peer, shared);
      expect(won.status()).toBe(200);
      await edit(peer, other);
      const existing = await save(peer, occupied);
      expect(existing.status()).toBe(200);

      await edit(page, loser);
      const stale = await holdResponse(page, "**/api/project/save");
      const saving = save(page, shared);
      try {
        expect(await stale.status).toBe(409);
        await edit(page, "dv/dt = 0.99 + I");
      } finally { stale.release(); }
      const rejected = await saving;
      expect(rejected.status()).toBe(409);
      const state = submitted(rejected);
      expect(state.equations).toEqual([loser]);
      await openProject(page, occupied, 1, other);

      await expect(page.getByRole("alert").filter({ hasText: "Use Keep refused edit" }))
        .toContainText("To save later edits, use Save project with a new name.");
      const form = page.getByRole("form", { name: "Keep refused edit" });
      const keep = form.getByRole("button", { name: "Keep refused edit" });
      const attempts: unknown[] = [];
      page.on("request", request => {
        if (request.url().endsWith("/branch-refused-edit")) attempts.push(request.postDataJSON());
      });
      const collision = await holdResponse(page, "**/branch-refused-edit");
      try {
        await keep.click();
        expect(await collision.status).toBe(409);
        await expect(keep).toBeDisabled();
      } finally { collision.release(); }
      await expect(page.getByText("That branch name is already in use.", { exact: false })).toBeVisible();
      await form.getByLabel("Branch name (optional)").fill(alternate);
      const saved = page.waitForResponse(r => r.url().endsWith("/branch-refused-edit"));
      await keep.click();
      expect((await saved).status()).toBe(200);
      await expect(form).toHaveCount(0);
      const { project_id } = await won.json() as { project_id: string };
      expect(project_id).toMatch(/^[0-9a-f]{64}$/);
      expect(attempts).toEqual([
        { state, base_revision: 1, project_id }, { state, base_revision: 1, project_id, branch_name: alternate },
      ]);
      const projects = [
        { name: alternate, revision: 1, equation: loser, state },
        { name: shared, revision: 2, equation: winner, state: submitted(won) },
        { name: occupied, revision: 1, equation: other, state: submitted(existing) },
      ];
      for (const project of projects) {
        expect(await openProject(peer, project.name, project.revision, project.equation)).toEqual(project.state);
      }
      await info.attach("recovered-projects", { contentType: "application/json", body: JSON.stringify(projects) });
    } finally { await peer.close(); }
  });
