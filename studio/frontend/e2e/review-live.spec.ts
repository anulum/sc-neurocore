// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — live review comments on a saved revision, against a real backend

/**
 * Comments are made on the saved revision that is open, replies thread under
 * what they answer, and both come back when the project is opened again.
 */

import { readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

import { expect, test, type Page } from "@playwright/test";

/** Where the service, which has the environment of this process, keeps its projects. */
const PROJECTS = process.env.SC_NEUROCORE_STUDIO_PROJECT_ROOT ?? join(homedir(), ".sc-neurocore", "studio", "projects");

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
});

test("a saved revision is reviewed, replied to, and the thread survives reopening", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  await expect(page.getByRole("region", { name: "Review" })).toContainText("Save or open a project");

  const name = `review-${Date.now()}`;
  const saved = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/project/save" && response.ok(),
  );
  await page.getByLabel("Save project", { exact: true }).click();
  const saveDialog = page.getByRole("dialog", { name: "Save project" });
  await saveDialog.getByLabel("Project name").fill(name);
  await saveDialog.getByRole("button", { name: "Save", exact: true }).click();
  await saved;

  const review = page.getByRole("region", { name: "Review" });
  await expect(review.getByRole("heading")).toHaveText(`Review of ${name}, revision 1`);
  await page.getByLabel("Comment on this revision", { exact: true }).fill("Why this timestep?");
  await page.getByRole("button", { name: "Add comment", exact: true }).click();
  const comments = review.getByRole("list", { name: "Comments" });
  await expect(comments).toContainText("Why this timestep?");
  await expect(comments).toContainText("local");

  await page.getByRole("button", { name: /^Reply to local: Why this timestep\?/ }).click();
  await page.getByLabel("Reply to local", { exact: true }).fill("It resolves the spike upstroke.");
  await page.getByRole("button", { name: "Add reply", exact: true }).click();
  // The reply is nested under the comment it answers.
  await expect(comments.locator("li ul li")).toContainText("It resolves the spike upstroke.");

  await page.reload();
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: new RegExp(`^Open project ${name}`) }).click();
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  await expect(page.getByRole("list", { name: "Comments" })).toContainText("It resolves the spike upstroke.");

  await page.getByRole("button", { name: /^Reply to local: Why this timestep/ }).click();
  await page.getByLabel("Reply to local", { exact: true }).fill("Unsent notes on revision one");
  await page.getByLabel("Save project", { exact: true }).click();
  await saveDialog.getByLabel("Project name").fill(name);
  await saveDialog.getByRole("button", { name: "Save", exact: true }).click();
  await expect(review.getByRole("heading")).toHaveText(`Review of ${name}, revision 2`);
  await expect(review).toContainText("No comments on this revision yet.");
  await expect(review.getByRole("textbox")).toHaveValue("");
  await expect(review.getByRole("button", { name: "Add comment" })).toBeDisabled();
  await expect(comments).toHaveCount(0);
});

test("a comment that was refused is still there after a look at another view, and is corrected", async ({ page }) => {
  await page.goto("./");
  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project" });
  await dialog.getByLabel("Project name").fill(`kept-${Date.now()}`);
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  const review = page.getByRole("region", { name: "Review" });
  const field = page.getByLabel("Comment on this revision", { exact: true });
  await expect(review).toContainText("No comments on this revision yet.");
  const long = "Too long. ".repeat(401);
  await field.fill(long);
  await review.getByRole("button", { name: "Add comment", exact: true }).click();
  const refusal = "The comment was not saved: a comment holds 1 to 4000 characters";
  await expect(review.getByRole("alert")).toHaveText(refusal);

  await page.getByRole("tab", { name: "Trace", exact: true }).click();
  await expect(review).toHaveCount(0);
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  await expect(field).toHaveValue(long);
  await expect(review.getByRole("alert")).toHaveText(refusal);
  await field.fill("Short enough.");
  await review.getByRole("button", { name: "Add comment", exact: true }).click();
  await expect(review.getByRole("list", { name: "Comments" })).toContainText("Short enough.");
  await expect(review.getByRole("alert")).toHaveCount(0);
  await expect(field).toHaveValue("");
});

test("a comment on a revision whose file was changed since is refused, stays, and is about what is opened again", async ({ page }) => {
  const name = `repaired-${Date.now()}`;
  await page.goto("./");
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  const review = page.getByRole("region", { name: "Review" });
  // The first revision gives the project its identity, so the second one is changed.
  for (const revision of ["1", "2"]) {
    await page.getByLabel("Save project", { exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Save project" });
    await dialog.getByLabel("Project name").fill(name);
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    await expect(review.getByRole("heading")).toHaveText(`Review of ${name}, revision ${revision}`);
  }
  const file = join(PROJECTS, name, "revisions", "2.json");
  const stored = JSON.parse(await readFile(file, "utf-8")) as { state: Record<string, unknown> };
  await writeFile(file, JSON.stringify({ ...stored, state: { ...stored.state, note: "repaired by hand" } }));

  const field = page.getByLabel("Comment on this revision", { exact: true });
  await field.fill("I agree with what I read.");
  await review.getByRole("button", { name: "Add comment", exact: true }).click();
  await expect(review.getByRole("alert")).toContainText("revision 2 no longer holds the state that this comment is about");
  await expect(field).toHaveValue("I agree with what I read.");
  await expect(review.getByRole("list", { name: "Comments" })).toHaveCount(0);

  await review.getByRole("button", { name: "Open revision 2 again", exact: true }).click();
  await expect(review.getByRole("alert")).toHaveCount(0);
  await expect(field).toHaveValue("I agree with what I read.");
  await review.getByRole("button", { name: "Add comment", exact: true }).click();
  await expect(review.getByRole("list", { name: "Comments" })).toContainText("I agree with what I read.");
  await expect(field).toHaveValue("");
});

test("a tab whose project was deleted does not write into the one that took its name", async ({ page, context }) => {
  const name = `replaced-${Date.now()}`;
  /**
   * Save the open work of a tab under the name.
   *
   * @param tab - The tab.
   */
  const save = async (tab: Page) => {
    await tab.getByLabel("Save project", { exact: true }).click();
    const dialog = tab.getByRole("dialog", { name: "Save project" });
    await dialog.getByLabel("Project name").fill(name);
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
  };
  const review = page.getByRole("region", { name: "Review" });
  await page.goto("./");
  await page.getByRole("tab", { name: "Review", exact: true }).click();
  await save(page);
  await expect(review.getByRole("heading")).toHaveText(`Review of ${name}, revision 1`);
  await page.getByLabel("Comment on this revision", { exact: true }).fill("Meant for the first project");

  // Another tab deletes the project and saves its own work under the name.
  const peer = await context.newPage();
  await peer.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await peer.goto("./");
  await peer.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await peer.getByRole("button", { name: `Delete project ${name}`, exact: true }).click();
  await expect(peer.getByRole("button", { name: `Restore ${name}, deleted ` })).toBeVisible();
  await save(peer);
  await peer.getByRole("tab", { name: "Review", exact: true }).click();
  await expect(peer.getByRole("region", { name: "Review" }).getByRole("heading")).toHaveText(`Review of ${name}, revision 1`);

  // The first tab is told so, and keeps its comment and its work.
  const replaced = /no longer holds the project .* save the work under another name/;
  await page.getByRole("button", { name: "Add comment", exact: true }).click();
  await expect(review.getByRole("alert")).toHaveText(replaced);
  await expect(page.getByLabel("Comment on this revision", { exact: true })).toHaveValue("Meant for the first project");
  await save(page);
  await expect(page.locator(".error-banner").filter({ hasText: replaced })).toBeVisible();
  await expect(page.getByRole("form", { name: "Keep refused edit" })).toHaveCount(0);
  await expect(review.getByRole("heading")).toHaveText(`Review of ${name}, revision 1`);

  // The second project has neither the comment nor a second revision.
  await peer.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await expect(peer.getByRole("button", { name: `Open project ${name} r1`, exact: true })).toBeVisible();
  await peer.reload();
  await peer.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await peer.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  await peer.getByRole("tab", { name: "Review", exact: true }).click();
  await expect(peer.getByRole("region", { name: "Review" })).toContainText("No comments on this revision yet.");
});
