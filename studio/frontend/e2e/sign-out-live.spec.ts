// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Signing out in a real browser: what stays, what is saved and what is cleared

import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { startCandidateTestServer, type CandidateTestServer } from "../src/candidateTestServer";
import { scanAccessibility } from "./accessibilityScan";

// The test uses disposable credentials and keeps authentication response bodies out of traces.
test.use({ trace: "off" });

const password = randomBytes(32).toString("base64url");
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;

test.beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  stopServer = server.stop;
});
test.afterAll(async () => { await stopServer?.(); });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto(`${server.origin}/studios/sc-neurocore/`);
  await signIn(page);
});

/**
 * Sign in with a disposable account and wait for the session.
 *
 * @param page - The built workbench.
 * @param person - The account.
 */
async function signIn(page: Page, person = "alice"): Promise<void> {
  await page.getByLabel("Studio username", { exact: true }).fill(person);
  await page.getByLabel("Studio password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Login browser session" }).click();
  await expect(page.getByRole("button", { name: "Logout browser session" })).toBeVisible();
}

/**
 * Say whether a text is shown whole, not cut at the end of its line or below its box.
 *
 * @param text - The element that holds the text.
 * @returns Whether all of it can be read.
 */
const shownWhole = (text: Locator) => text.evaluate((element) =>
  element.scrollWidth <= element.clientWidth && element.scrollHeight <= element.clientHeight);

/**
 * The slider that sets how long a run lasts: a setting every project keeps.
 *
 * @param page - The built workbench.
 * @returns The control.
 */
const runLength = (page: Page) => page.getByRole("slider", { name: "T (ms)", exact: true });

/**
 * Work on the page: choose another run length, and leave a mark that only this loaded page has.
 *
 * @param page - The built workbench.
 * @returns The run length before and after.
 */
async function work(page: Page): Promise<{ before: string; after: string }> {
  await expect(runLength(page)).toBeEnabled();
  const before = await runLength(page).inputValue();
  await runLength(page).focus();
  await page.keyboard.press("ArrowRight");
  const after = await runLength(page).inputValue();
  expect(after).not.toBe(before);
  await page.evaluate(() => { document.documentElement.dataset.workedOn = "true"; });
  return { before, after };
}

/**
 * Wait for the page of the next person: loaded afresh, signed out, with nothing of the work.
 *
 * @param page - The built workbench.
 * @param before - The run length a fresh page starts with.
 */
async function expectFreshPage(page: Page, before: string): Promise<void> {
  await expect(page.locator("html[data-worked-on]")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
  await expect(runLength(page)).toHaveValue(before);
  expect(await page.evaluate(() => Object.keys(sessionStorage))).toEqual([]);
  expect(new URL(page.url()).hash).toBe("");
}

/**
 * End the person's session from somewhere else, so that the service refuses to end it again.
 *
 * @param page - The built workbench.
 */
async function endSessionElsewhere(page: Page): Promise<void> {
  const status = await page.evaluate(async () => (await fetch("/api/studio/auth/logout", {
    method: "POST", headers: { authorization: `Bearer ${sessionStorage.getItem("sc-neurocore-studio-auth-token") ?? ""}` },
  })).status);
  expect(status).toBe(200);
}

/**
 * Let another application's data take all the room of the tab's storage, down to the last character.
 *
 * @param page - The built workbench.
 */
async function fillStorage(page: Page): Promise<void> {
  await page.evaluate(() => {
    for (let size = 1 << 22; size >= 1; size >>= 1) {
      try { for (let part = 0; ; part += 1) sessionStorage.setItem(`filled-${String(size)}-${String(part)}`, "x".repeat(size)); }
      catch { /* No room for a part of this size any more: go on with a smaller one. */ }
    }
  });
}

/**
 * Fill in a small fit of the candidate the tests of the fitting panel use, up to its start.
 *
 * @param page - The built workbench.
 */
async function prepareFit(page: Page): Promise<void> {
  const fixtures = join(import.meta.dirname, "fixtures");
  await page.getByRole("tab", { name: "Candidate model", exact: true }).click();
  await page.locator("#candidate-draft").fill(await readFile(join(fixtures, "LeakyIntegratorToFit.candidate.json"), "utf-8"));
  await page.getByRole("tab", { name: "Fitting", exact: true }).click();
  const panel = page.getByRole("region", { name: "Parameter fitting" });
  await panel.locator('input[name="fit-source"]').last().check();
  await panel.getByLabel("Parameter 1 name").fill("v_rest");
  await panel.getByLabel("Parameter 1 low bound").fill("-80");
  await panel.getByLabel("Parameter 1 high bound").fill("-50");
  await panel.getByLabel("Fixed parameters").fill("current_gain=1\nC=1\ntau_m=10");
  await panel.getByLabel("Generations").fill("2");
  await panel.locator("#fit-recordings").setInputFiles(["step-plus-5.csv", "step-plus-8.csv"].map((name) => join(fixtures, name)));
  await panel.getByLabel("Acquisition group of step-plus-8.csv").fill("validation");
  await panel.getByLabel("Set of step-plus-8.csv").selectOption("holdout");
}

/**
 * Something one part of a case waits for and another part gives.
 *
 * @returns The promise, and the function that keeps it.
 */
function signal<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve: (value: T) => void = () => undefined;
  const promise = new Promise<T>((keep) => { resolve = keep; });
  return { promise, resolve };
}

/**
 * Count the points that an imported trace has on the plot. Nothing else there has its colour.
 *
 * @param page - The built workbench.
 * @returns The number of points, over all canvases of the page.
 */
async function importedPoints(page: Page): Promise<number> {
  return page.evaluate(() => {
    let points = 0;
    for (const canvas of document.querySelectorAll("canvas")) {
      const pixels = canvas.width * canvas.height === 0 ? undefined
        : canvas.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height).data;
      for (let i = 0; pixels !== undefined && i < pixels.length; i += 4) {
        if (pixels[i] === 255 && pixels[i + 1] === 152 && pixels[i + 2] === 0) points += 1;
      }
    }
    return points;
  });
}

/**
 * Import a voltage trace with the control of the toolbar.
 *
 * @param page - The built workbench.
 * @param samples - The trace.
 */
async function importTrace(page: Page, samples: readonly number[]): Promise<void> {
  await page.getByRole("button", { name: "Import trace", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Import trace" });
  await dialog.getByRole("textbox").fill(samples.join("\n"));
  await dialog.getByRole("button", { name: "Import", exact: true }).click();
  await expect(dialog).toBeHidden();
}

test("an imported trace goes with its person, also one whose answer comes while they leave", async ({ page }) => {
  // The run that the page starts by itself is refused when it leaves before the sign-in, as it does on a warm service.
  await page.getByRole("group", { name: "Simulate" }).getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  expect(await importedPoints(page)).toBe(0);
  await importTrace(page, Array.from({ length: 1000 }, (_, i) => 40 * Math.sin(i / 50) - 20));
  await expect.poll(() => importedPoints(page)).toBeGreaterThan(100);

  // Only the delivery waits, of the answers to a second import and to the sign-out; nothing in them is changed.
  const imported = signal<undefined>(), answer = signal<undefined>(), asked = signal<undefined>(), confirm = signal<undefined>();
  await page.route("**/api/import-trace", async (route) => {
    const response = await route.fetch();
    expect(response.status()).toBe(200);
    imported.resolve(undefined);
    await answer.promise;
    await route.fulfill({ response });
  });
  await page.route("**/api/studio/auth/logout", async (route) => {
    const response = await route.fetch();
    asked.resolve(undefined);
    await confirm.promise;
    await route.fulfill({ response });
  });
  await importTrace(page, Array.from({ length: 1000 }, (_, i) => 40 * Math.cos(i / 50) - 20));
  await imported.promise;
  await page.getByRole("button", { name: "Logout browser session" }).click();
  await page.getByRole("dialog", { name: "Sign out" }).getByRole("button", { name: "Close without saving" }).click();
  await asked.promise;
  const nothing = async () => {
    await expect(page.locator("#root")).toHaveText("Signing out…");
    expect(await page.locator("#root *").count()).toBe(1);
  };
  await nothing();
  answer.resolve(undefined);
  await page.setViewportSize({ width: 1100, height: 700 });
  await nothing();
  confirm.resolve(undefined);

  // Nobody is signed in, so the fresh page can run nothing, and it has nothing of the work to draw in another size.
  await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
  expect(await importedPoints(page)).toBe(0);
  await page.setViewportSize({ width: 1300, height: 800 });
  expect(await importedPoints(page)).toBe(0);

  // The next person sees their own run, also when it is drawn again.
  await signIn(page, "bob");
  await page.getByRole("group", { name: "Simulate" }).getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  expect(await importedPoints(page)).toBe(0);
  await page.getByRole("tab", { name: "f-I curve", exact: true }).click();
  await page.getByRole("tab", { name: "Trace", exact: true }).click();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.setViewportSize({ width: 1200, height: 760 });
  expect(await importedPoints(page)).toBe(0);
  const [download] = await Promise.all([
    page.waitForEvent("download"), page.getByRole("button", { name: "CSV", exact: true }).click(),
  ]);
  const rows = (await readFile(await download.path(), "utf-8")).split("\n");
  // The file is that of the run on view, and has no column of an imported trace.
  expect(rows[0]).toMatch(/^time,/);
  expect(rows[0]).not.toMatch(/import/i);
  expect(await page.evaluate(() => Object.keys(sessionStorage))).toEqual(["sc-neurocore-studio-auth-token"]);
});

test("staying keeps the work, and closing it leaves a fresh page to the next person", async ({ page }) => {
  const { before, after } = await work(page);
  await page.evaluate(() => { sessionStorage.setItem("sc-studio-fit-job", "job-of-the-person-who-leaves"); });
  const dialog = page.getByRole("dialog", { name: "Sign out" });
  const logout = page.getByRole("button", { name: "Logout browser session" });

  await logout.click();
  await expect(dialog.getByLabel("Project name")).toBeFocused();
  await expect(dialog.getByRole("button", { name: "Save and sign out" })).toBeDisabled();
  expect((await scanAccessibility(page, "dialog:Sign out")).findings).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(logout).toBeFocused();
  await logout.click();
  await dialog.getByRole("button", { name: "Stay signed in" }).click();
  await expect(dialog).toBeHidden();
  await expect(logout).toBeFocused();
  await expect(runLength(page)).toHaveValue(after);

  // A share link stands in the address, so the fresh page is another address than this one.
  await page.evaluate(() => { history.replaceState(null, "", "#s=an-experiment"); });
  const entries = await page.evaluate(() => history.length);
  await logout.click();
  await dialog.getByRole("button", { name: "Close without saving" }).click();
  await expectFreshPage(page, before);
  // The fresh page took the place of the one with the work, so there is no way back to it.
  expect(await page.evaluate(() => history.length)).toBe(entries);
});

test("a saved project waits for the person who signs in again", async ({ page }) => {
  const { before, after } = await work(page);
  await page.getByRole("button", { name: "Logout browser session" }).click();
  const dialog = page.getByRole("dialog", { name: "Sign out" });
  await dialog.getByLabel("Project name").fill("left-behind");
  await dialog.getByRole("button", { name: "Save and sign out" }).click();
  await expectFreshPage(page, before);

  await signIn(page);
  await page.getByRole("button", { name: "Refresh projects" }).click();
  await page.getByRole("button", { name: "Open project left-behind r1", exact: true }).click();
  await expect(runLength(page)).toHaveValue(after);
});

/**
 * Say whether a text stands in the page's colour for warnings.
 *
 * @param text - The element that holds the text.
 * @returns Whether its colour is that of a warning.
 */
const warns = (text: Locator) => text.evaluate((element) => {
  const sample = document.body.appendChild(document.createElement("span"));
  sample.style.color = "var(--warning)";
  const warning = getComputedStyle(sample).color;
  sample.remove();
  return getComputedStyle(element).color === warning;
});

test("the header shows the whole name of an account", async ({ browser, page }) => {
  const name = "operator.second-shift.measurements";
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  await page.getByLabel("New browser username").fill("second-shift");
  await page.getByLabel("New browser principal").fill(name);
  await page.getByLabel("New browser secret").fill(password);
  await page.getByRole("button", { name: "Create browser user" }).click();
  await expect(page.getByLabel("second-shift browser roles")).toBeVisible();

  const other = await browser.newPage();
  try {
    await other.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
    await other.goto(`${server.origin}/studios/sc-neurocore/`);
    await signIn(other, "second-shift");
    const shown = other.getByText(name, { exact: true }).first();
    await expect(shown).toBeVisible();
    expect(await shownWhole(shown)).toBe(true);
    expect(await warns(shown)).toBe(false);
  } finally {
    await other.close();
  }
});

test("a refused sign-in says all of its reason, as a warning", async ({ page }) => {
  await page.evaluate(() => { sessionStorage.clear(); });
  await page.reload();
  await page.getByLabel("Studio username", { exact: true }).fill("alice");
  await page.getByLabel("Studio password", { exact: true }).fill("not the password");
  await page.getByRole("button", { name: "Login browser session" }).click();
  const reason = page.getByRole("alert").getByText("The user name or the password is wrong, or the account is not active.", { exact: true });
  await expect(reason).toBeVisible();
  expect(await shownWhole(reason)).toBe(true);
  expect(await warns(reason)).toBe(true);
});

test("a tab whose storage has no room for the reason is left all the same", async ({ page }) => {
  const { before } = await work(page);
  await endSessionElsewhere(page);
  await fillStorage(page);
  await page.getByRole("button", { name: "Logout browser session" }).click();
  await page.getByRole("dialog", { name: "Sign out" }).getByRole("button", { name: "Close without saving" }).click();
  await expect(page.locator("html[data-worked-on]")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
  await expect(runLength(page)).toHaveValue(before);
  // The reason found no room, which shows that the storage was full; that there was no confirmation is still said.
  await expect(page.getByText("This page has signed out, but the service did not confirm it.", { exact: true })).toBeVisible();
});

test("the number of a job that comes after the sign-out is gone, also from a tab without room for the reason", async ({ page }) => {
  const { before } = await work(page);
  await prepareFit(page);
  // Only the delivery waits, of the service's answer to the fit and of the fresh page; nothing in them is changed.
  const accepted = signal<string>(), answer = signal<undefined>(), leaving = signal<undefined>(), arrival = signal<undefined>();
  await page.route("**/api/fits/jobs", async (route) => {
    const response = await route.fetch();
    expect(response.status()).toBe(202);
    accepted.resolve((await response.json() as { job_id: string }).job_id);
    await answer.promise;
    await route.fulfill({ response });
  });
  await page.getByRole("button", { name: "Run fit" }).click();
  const job = await accepted.promise;
  await endSessionElsewhere(page);
  await fillStorage(page);

  await page.route("**/studios/sc-neurocore/", async (route) => {
    leaving.resolve(undefined);
    await arrival.promise;
    await route.continue();
  });
  // A page on its way out answers no question of the test: the browser tells what is stored.
  const browser = await page.context().newCDPSession(page);
  const stored = new Promise<string>((resolve) => {
    browser.on("DOMStorage.domStorageItemAdded", ({ key, newValue }) => { if (key === "sc-studio-fit-job") resolve(newValue); });
  });
  await browser.send("DOMStorage.enable");
  await page.getByRole("button", { name: "Logout browser session" }).click();
  const closing = page.getByRole("dialog", { name: "Sign out" }).getByRole("button", { name: "Close without saving" }).click();
  await leaving.promise;
  answer.resolve(undefined);
  expect(await stored).toBe(job);
  arrival.resolve(undefined);
  await closing;

  await expect(page.locator("html[data-worked-on]")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
  await expect(runLength(page)).toHaveValue(before);
  expect(await page.evaluate(() => sessionStorage.getItem("sc-studio-fit-job"))).toBeNull();
  await expect(page.getByText("This page has signed out, but the service did not confirm it.", { exact: true })).toBeVisible();
});

test("a sign-out the service does not confirm still leaves a fresh page, which says so once", async ({ page }) => {
  const { before } = await work(page);
  await endSessionElsewhere(page);
  await page.getByRole("button", { name: "Logout browser session" }).click();
  await page.getByRole("dialog", { name: "Sign out" }).getByRole("button", { name: "Close without saving" }).click();
  await expectFreshPage(page, before);
  const notice = page.getByText("This page has signed out, but the service did not confirm it:");
  await expect(notice).toBeVisible();
  expect(await shownWhole(notice)).toBe(true);
  await page.reload();
  await expect(page.getByRole("button", { name: "Login browser session" })).toBeVisible();
  await expect(notice).toHaveCount(0);
});
