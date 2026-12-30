// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved sessions in two tabs of one browser, against the running Studio

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

import { expect, test, type Page } from "@playwright/test";
import type { AnalysisJobReceipt, FICurveResponse, StudioJobRecord } from "../src/api/types";
import type { EvidenceCartExportBundle } from "../src/evidenceCart";
import { hostTime } from "../src/hostTime";
import { parseStudioJson } from "../src/studioJson";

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

/**
 * Confirm a project name in the ordinary save dialog.
 *
 * @param page - The tab.
 * @param name - The workspace to create or update.
 */
async function saveProject(page: Page, name: string): Promise<void> {
  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
  await dialog.getByLabel("Project name").fill(name);
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
}

test("an invalid seed leaves both saves readable until the user corrects it", async ({ page }) => {
  const name = "seed-" + crypto.randomUUID();
  const seed = page.getByRole("textbox", { name: "seed", exact: true });
  const current = page.getByTestId("slider-I");
  const status = page.getByTestId("session-storage-status");
  const reason = "Enter a whole simulation seed from 0 to 9223372036854775807, or leave it empty.";
  const requests: string[] = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/project/save") requests.push(request.method());
  });
  await openWorkbench(page);
  await prepare(page, name, "11");
  await confirm(page);
  await expect(sessions(page)).toHaveText([name]);
  await saveProject(page, name);
  await expect(page.getByRole("button", { name: `Open project ${name} r1`, exact: true })).toBeVisible();

  const simulation = page.waitForResponse(response => new URL(response.url()).pathname === "/api/models/simulate"
    && response.request().postData()?.includes('"seed":0.5') === true);
  await seed.fill("0.5");
  expect((await simulation).status()).toBe(422);
  await saveProject(page, name);
  const projectError = page.getByRole("alert").filter({ hasText: /^Enter a whole simulation seed/ });
  await expect(projectError).toBeVisible();
  await expect(projectError).toContainText(reason);
  await prepare(page, name, "14");
  await confirm(page);
  await expect(status).toHaveAttribute("role", "alert");
  await expect(status).toHaveText(`The current workspace could not be captured: ${reason}`);
  await expect(seed).toHaveValue("0.5");
  await expect(current).toHaveValue("14");
  expect(requests).toEqual(["POST"]);

  await seed.clear();
  await saveProject(page, name);
  await expect(page.getByRole("button", { name: `Open project ${name} r2`, exact: true })).toBeVisible();
  expect(requests).toEqual(["POST", "POST"]);
  await expect(projectError).toHaveCount(0);
  await page.reload();
  await expect(sessions(page)).toHaveText([name]);
  await sessions(page).first().click();
  await expect(current).toHaveValue("11");
  await expect(seed).toHaveValue("");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r2`, exact: true }).click();
  await expect(current).toHaveValue("14");
  await expect(seed).toHaveValue("");
  await prepare(page, name, "14");
  await confirm(page);
  await expect(status).toHaveText("Session changes saved in this browser.");
});

test("two tabs keep each other's sessions, also when both save one name at the same moment", async ({ page }) => {
  await openWorkbench(page);
  // The tour has been closed for this browser, so the second tab starts without it.
  const opened = page.waitForEvent("popup");
  await page.evaluate((address) => { window.open(address); }, `./#model=${MODEL}`);
  const other = await opened;
  await expect(other.getByTestId("slider-I")).toBeVisible();

  await prepare(page, "start", "11");
  await confirm(page);
  await expect(sessions(page)).toHaveText(["start"]);
  await expect(sessions(other)).toHaveText(["start"]);

  await prepare(page, "trial", "12");
  await prepare(other, "trial", "13");
  // Both in one step of the browser, which tells a tab of the other's save only in a later one. A tab that has
  // been told replaces the session it shows under that name.
  await other.evaluate(() => {
    for (const tab of [window.opener as Window, window]) {
      const save = tab.document.querySelector<HTMLButtonElement>("dialog[open] button[type=submit]");
      if (save === null) throw new Error("A tab does not ask for the name of a session.");
      save.click();
    }
  });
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

/**
 * Save a setting, reopen it in a fresh page and trace its current sweep through
 * the guided analysis job to the cart.
 *
 * @param page - The tab on the origin under test.
 * @param name - Name shown in the saved sessions list.
 * @returns The measurement from the job that this tab submitted.
 */
async function analyseSavedSession(page: Page, name: string): Promise<FICurveResponse> {
  await prepare(page, name, "16");
  await confirm(page);
  await expect(page.getByTestId("session-storage-status")).toHaveText("Session changes saved in this browser.");
  await page.reload();
  await sessions(page).first().click();
  await expect(sessions(page)).toHaveText([name]);
  await expect(page.getByTestId("slider-I")).toHaveValue("16");

  const next = page.getByRole("button", { name: "Run next guided step", exact: true });
  await expect(next).toContainText("Run f-I analysis");
  const [accepted] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === "POST"
      && new URL(response.url()).pathname === "/api/analysis/jobs"),
    next.click(),
  ]);
  expect(accepted.ok()).toBe(true);
  expect(accepted.request().postDataJSON() as unknown).toMatchObject({
    analysis: "fi_curve", payload: { model_name: MODEL, i_min: 0, i_max: 32, i_steps: 25 },
  });
  const receipt = parseStudioJson(await accepted.text()) as AnalysisJobReceipt;
  expect(receipt).toMatchObject({ analysis: "fi_curve", execution_mode: "async_job" });
  await expect(page.getByTestId("evidence-cart-strip")).toContainText("1 artefact (analysis:1)");
  expect(receipt.status_route).toBe(`/api/analysis/jobs/${receipt.job_id}`);
  // Keep the request in Chromium, where both page addresses resolve to this service.
  const reply = await page.evaluate(async (route) => {
    const response = await fetch(route, { cache: "no-store" });
    return { status: response.status, body: await response.text() };
  }, receipt.status_route);
  expect(reply.status).toBe(200);
  const job = parseStudioJson(reply.body) as StudioJobRecord;
  expect(job).toMatchObject({ job_id: receipt.job_id, status: "completed" });
  const result = job.result as unknown as FICurveResponse;
  expect(result.currents).toHaveLength(25);
  expect(result.currents[0]).toBe(0);
  expect(result.currents.at(-1)).toBe(32);
  expect(result.rates).toHaveLength(result.currents.length);
  expect(result.rates[0]).toBe(0);
  expect(result.rates.at(-1)).toBeGreaterThan(0);
  return result;
}

/**
 * Check the actual download with Studio's Python seal. The bundle covers the
 * entry metadata, including its payload digest. The entry covers the data.
 *
 * @param path - Completed download in the browser's temporary directory.
 * @param result - The job result read independently from the server.
 * @returns The digest of the downloaded bundle.
 */
function checkAnalysisDownload(path: string, result: FICurveResponse): string {
  const bundle = parseStudioJson(readFileSync(path, "utf8")) as EvidenceCartExportBundle;
  expect(bundle.schema_version).toBe("studio.evidence-cart.v1");
  expect(bundle.entry_count).toBe(1);
  expect(bundle.kind_counts).toEqual({ analysis: 1 });
  expect(bundle.entries).toHaveLength(1);
  const [entry] = bundle.entries;
  if (!entry) throw new Error("The analysis is missing from the export.");
  expect(entry).toMatchObject({ kind: "analysis", classification: "analysis", source_name: MODEL });
  expect(entry.payload).toEqual({
    analysis_kind: "fi_curve", source_mode: "model", source_name: MODEL, result,
  });

  const hashes = execFileSync("python", ["-c", `
import json, sys
from pathlib import Path
from sc_neurocore.studio.evidence_seal import seal_sha256

bundle = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bundle.pop("bundle_sha256")
entry, = bundle["entries"]
print(seal_sha256(entry.pop("payload")))
print(seal_sha256(bundle))
`, path], { encoding: "utf8", timeout: hostTime(120_000) });
  expect(hashes.trim().split(/\r?\n/)).toEqual([entry.payload_sha256, bundle.bundle_sha256]);
  return bundle.bundle_sha256;
}

test("a local session exports the reopened model's measured curve and both checksums", async ({ page }) => {
  await openWorkbench(page);
  expect(await page.evaluate(() => [location.hostname, isSecureContext, "randomUUID" in crypto, "subtle" in crypto]))
    .toEqual(["127.0.0.1", true, true, true]);
  const result = await analyseSavedSession(page, "local curve");
  const cart = page.getByTestId("evidence-cart-strip");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    cart.getByRole("button", { name: "Export cart", exact: true }).click(),
  ]);
  expect(await download.failure()).toBeNull();
  const digest = checkAnalysisDownload(await download.path(), result);
  expect(download.suggestedFilename()).toBe(`studio-evidence-cart-${digest.slice(0, 12)}.json`);
  const status = cart.getByText(/Last export verified by its round trip:/);
  await expect(status).toBeVisible();
  await expect(status).toContainText(digest.slice(0, 12));
  await expect(status).toHaveAttribute("title", digest);
});

test("a page that came over plain http from another machine opens, keeps its sessions and says why it seals no evidence", async ({ playwright, baseURL }) => {
  if (baseURL === undefined) throw new Error("The configuration names no address of the page.");
  // An address kept for documentation, brought to this service: a browser takes 127.0.0.1 for secure.
  const browser = await playwright.chromium.launch({ args: ["--host-resolver-rules=MAP 192.0.2.1 127.0.0.1"] });
  try {
    const page = await browser.newPage({ baseURL: baseURL.replace("127.0.0.1", "192.0.2.1") });
    await openWorkbench(page);
    expect(await page.evaluate(() => [location.hostname, isSecureContext, "randomUUID" in crypto, "subtle" in crypto]))
      .toEqual(["192.0.2.1", false, false, false]);
    await analyseSavedSession(page, "from afar");
    const downloads: string[] = [];
    page.on("download", (file) => { downloads.push(file.suggestedFilename()); });
    const cart = page.getByTestId("evidence-cart-strip");
    await cart.getByRole("button", { name: "Export cart", exact: true }).click();
    const guidance = "This needs a checksum, which the browser computes only for a page that came over https or from this machine. Open the Studio that way.";
    await expect(cart.getByText(guidance)).toBeVisible();
    await expect(cart.getByText(/Last export verified by its round trip:/)).toHaveCount(0);
    await expect(cart).toContainText("1 artefact (analysis:1)");
    await page.close();
    expect(downloads).toEqual([]);
  } finally { await browser.close(); }
});
