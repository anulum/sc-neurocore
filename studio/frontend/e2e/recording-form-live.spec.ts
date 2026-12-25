// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the numbers of the recording form, from the key to the file opened again

import { readFile } from "node:fs/promises";

import { expect, test, type Locator, type Page, type Request } from "@playwright/test";

/** The path every job of a recording is posted to. */
const JOBS = "/api/recordings/jobs";

/** The two ways an entry gets into a field: key by key, or all at once as a paste does. */
const HANDS: Record<string, (field: Locator, text: string) => Promise<void>> = {
  typed: async (field, text) => { await field.press("Control+a"); await field.pressSequentially(text); },
  pasted: async (field, text) => { await field.press("Control+a"); await field.page().keyboard.insertText(text); },
};

/**
 * Compress the chosen recording and wait for its receipt.
 *
 * @param page - The Studio with the recording chosen.
 * @returns What the page asked of the service.
 */
async function compress(page: Page): Promise<unknown> {
  const sent = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith(JOBS));
  await page.getByRole("button", { name: "Compress", exact: true }).click();
  const asked: unknown = (await sent).postDataJSON();
  await expect(page.getByRole("status").filter({ hasText: "Recording verified." })).toBeVisible();
  return asked;
}

test("a recording is sent with the numbers on view, or not at all", async ({ page }) => {
  const posted: Request[] = [];
  page.on("request", (request) => { if (request.method() === "POST" && request.url().includes("/api/recordings/")) posted.push(request); });
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByRole("button", { name: "Recordings", exact: true }).click();
  const file = page.getByLabel("Recording file", { exact: true });
  await expect(file).toBeEnabled();
  await file.setInputFiles({ name: "events.csv", mimeType: "text/csv", buffer: Buffer.from("sample,channel\n0,1\n520,2\n") });
  await page.getByRole("textbox", { name: "Samples", exact: true }).fill("5.21e2");
  await page.getByRole("textbox", { name: "Channels", exact: true }).fill("5");
  await page.getByRole("combobox", { name: /^Family/ }).selectOption("aer");
  await page.getByRole("combobox", { name: /^Backend/ }).selectOption("python");
  const rate = page.getByRole("textbox", { name: "Sample rate (Hz)", exact: true });
  const frame = page.getByRole("textbox", { name: "Samples per frame", exact: true });
  const receipt = page.getByRole("region", { name: "Recording result" });
  const button = page.getByRole("button", { name: "Compress", exact: true });

  for (const enter of Object.values(HANDS)) {
    for (const field of [rate, frame]) {
      for (const entry of ["0", "-1", "2.5", "8e"]) {
        await enter(field, entry);
        await expect(field).toHaveValue(entry);
        await expect(field).toHaveAccessibleDescription(/: enter a whole number above zero, or leave the field empty\.$/);
        await expect(button).toBeDisabled();
      }
      await field.fill("");
      await expect(page.getByRole("alert")).toHaveCount(0);
      await expect(button).toBeEnabled();
    }
  }
  expect(posted).toEqual([]);

  for (const enter of Object.values(HANDS)) {
    await enter(rate, "8e3");
    await enter(frame, "2.56e2");
    expect(await compress(page)).toMatchObject({ rows: 521, channels: 5, sample_rate_hz: 8000, frame_rows: 256 });
    await expect(receipt.getByRole("definition").filter({ hasText: /^8000 Hz$/ })).toBeVisible();
    await expect(receipt).toContainText(/Verified frames\s*3/);
  }

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download verified recording", exact: true }).click();
  const packet = await readFile(await (await download).path());

  await rate.fill("");
  await frame.fill("");
  const free = await compress(page);
  expect(free).not.toHaveProperty("sample_rate_hz");
  expect(free).not.toHaveProperty("frame_rows");

  // The rate is in the saved file, not only on the page that wrote it.
  await file.setInputFiles({ name: "again.sc-codec", mimeType: "application/octet-stream", buffer: packet });
  await page.getByRole("button", { name: "Verify", exact: true }).click();
  await expect(receipt.getByRole("definition").filter({ hasText: /^8000 Hz$/ })).toBeVisible();
  await expect(receipt).toContainText(/Verified frames\s*3/);
});
