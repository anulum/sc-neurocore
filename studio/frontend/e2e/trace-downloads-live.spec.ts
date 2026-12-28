// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Choosing a trace file from the Studio toolbar

/** Follow the same two file buttons across runs with different recorded state. */

import { readFile } from "node:fs/promises";

import { expect, test, type Page } from "@playwright/test";

import type { SimulateResponse } from "../src/api/types";
import { parseStudioJson } from "../src/studioJson";

/**
 * Select a catalogue entry and keep the service's response for the file checks.
 *
 * @param page - Open Studio workbench.
 * @param name - Model to run.
 * @returns Data returned for the selected model.
 */
async function selectModel(page: Page, name: string): Promise<SimulateResponse> {
  await page.getByPlaceholder("Search models...").fill(name);
  const model = page.locator("button.model-row-select").filter({ has: page.getByText(name, { exact: true }) });
  const simulated = page.waitForResponse(response => {
    if (new URL(response.url()).pathname !== "/api/models/simulate") return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.model_name === name;
  });
  await model.click();
  const reply = await simulated;
  expect(reply.ok()).toBe(true);
  const result = parseStudioJson(await reply.text()) as SimulateResponse;
  expect(result.model_name).toBe(name);
  expect(result.raw?.included).toBe(true);
  expect(result.n_steps).toBeGreaterThan(0);
  await expect(model).toHaveAttribute("aria-current", "true");
  return result;
}

/**
 * Save using the keyboard and read back what arrived on disk.
 *
 * @param page - Open Studio workbench.
 * @param model - Catalogue name behind the data buttons.
 * @param kind - File format chosen by the user.
 * @returns Text from the saved file.
 */
async function save(page: Page, model: string, kind: "CSV" | "JSON"): Promise<string> {
  const toolbar = page.getByRole("group", { name: "Import and export" });
  const button = toolbar.getByRole("button", { name: kind, exact: true });
  await expect(button).toBeEnabled();
  await button.focus();
  await expect(button).toBeFocused();
  const saving = page.waitForEvent("download");
  await page.keyboard.press("Enter");
  const file = await saving;
  expect(file.suggestedFilename()).toBe(`simulation_${model}.${kind.toLowerCase()}`);
  expect(await file.failure()).toBeNull();
  return readFile(await file.path(), "utf8");
}

test("the download guidance follows a change from unrecorded to vector and scalar state", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => { errors.push(error.message); });
  const first = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/models/simulate" && reply.ok());
  await page.goto("./");
  await page.getByRole("button", { name: "Skip tour", exact: true }).click();
  await first;
  const toolbar = page.getByRole("group", { name: "Import and export" });
  const note = toolbar.getByRole("status");
  const csv = toolbar.getByRole("button", { name: "CSV", exact: true });
  const json = toolbar.getByRole("button", { name: "JSON", exact: true });

  const adapter = await selectModel(page, "AstrocyteNeuron");
  expect(adapter.state_layout).toMatchObject({ complete: false, recorded: [] });
  await expect(note).toBeVisible();
  await expect(note).toContainText("CSV contains only time and input current");
  await expect(csv).toHaveAccessibleDescription(/incomplete.*only time and input current/);
  await expect(json).toHaveAccessibleDescription(/incomplete.*See JSON/);
  const adapterTable = await save(page, "AstrocyteNeuron", "CSV");
  const [header, ...rows] = adapterTable.split("\n");
  expect(header).toBe("time,current");
  expect(rows).toHaveLength(adapter.n_steps);
  expect(rows).toEqual(adapter.raw?.drive?.map((current, i) => [adapter.dt * (i + 1), current].join(",")));
  expect(parseStudioJson(await save(page, "AstrocyteNeuron", "JSON"))).toEqual(adapter);

  // The second column is input current, even though this is a two-column trace.
  let submissions = 0;
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/import-trace") submissions += 1;
  });
  await toolbar.getByRole("button", { name: "Import trace", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Import trace" });
  await dialog.getByRole("textbox").fill(adapterTable);
  await dialog.getByRole("button", { name: "Import", exact: true }).click();
  const rejected = page.getByRole("alert").filter({ hasText: "exactly one voltage column" });
  await expect(rejected).toBeVisible();
  expect(submissions).toBe(0);
  expect(await save(page, "AstrocyteNeuron", "CSV")).toBe(adapterTable);

  // A comparison has its own result. Both file buttons still describe the run in Trace.
  const compare = page.getByRole("tab", { name: "A/B compare", exact: true });
  await compare.click();
  await expect(compare).toHaveAttribute("aria-selected", "true");
  await expect(csv).toHaveAttribute("title", /current trace as CSV, not the result of this view/);
  await expect(json).toHaveAttribute("title", /current run as JSON, not the result of this view/);
  await expect(csv).toHaveAccessibleDescription(/Trace tab.*only time and input current/);
  await expect(json).toHaveAccessibleDescription(/Trace tab.*incomplete/);
  await expect(note).toContainText("Trace tab");
  const otherTab = await save(page, "AstrocyteNeuron", "CSV");
  expect(otherTab).toBe(adapterTable);
  await page.getByRole("tab", { name: "Trace", exact: true }).click();
  await expect(note).not.toContainText("Trace tab");
  await expect(csv).toHaveAccessibleDescription(/incomplete.*only time and input current/);

  await page.setViewportSize({ width: 390, height: 844 });
  const field = await selectModel(page, "AmariNeuralField");
  expect(field.raw?.vector_states?.u).toHaveLength(field.n_steps);
  await expect(rejected).toHaveCount(0);
  expect(submissions).toBe(0);
  await expect(csv).toHaveAccessibleDescription(/JSON.*vector.*CSV.*scalar/);
  await expect(json).toHaveAccessibleDescription(/JSON.*vector/);
  await expect(note).not.toContainText("incomplete");
  await note.scrollIntoViewIfNeeded();
  await expect(note).toBeInViewport({ ratio: 1 });
  expect(await note.evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true);
  expect(parseStudioJson(await save(page, "AmariNeuralField", "JSON"))).toEqual(field);

  // The drive still fits at 40,000 steps, but the vector's 64 sites need 2,560,000 samples.
  const longRun = page.waitForResponse(response => {
    if (new URL(response.url()).pathname !== "/api/models/simulate") return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.model_name === "AmariNeuralField" && input.duration === 2000 && input.dt === 0.05;
  });
  await page.getByTestId("slider-dt").fill("0.05");
  await page.getByTestId("slider-T (ms)").fill("2000");
  const response = await longRun;
  expect(response.ok()).toBe(true);
  const limited = parseStudioJson(await response.text()) as SimulateResponse;
  expect(limited.n_steps).toBe(40_000);
  expect(limited.raw?.included).toBe(true);
  expect(limited.raw?.vector_snapshots_only).toEqual(["u"]);
  expect(limited.raw?.vector_states).toEqual({});
  expect(limited.initial_state?.u).toHaveLength(64);
  expect(limited.final_state?.u).toHaveLength(64);
  await expect(csv).toHaveAccessibleDescription(/only time and input current.*initial and final snapshots/);
  await expect(json).toHaveAccessibleDescription(/initial and final snapshots/);
  await note.scrollIntoViewIfNeeded();
  await expect(note).toBeInViewport({ ratio: 1 });
  expect(await note.evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true);
  expect(parseStudioJson(await save(page, "AmariNeuralField", "JSON"))).toEqual(limited);

  const scalar = await selectModel(page, "AstrocyteModel");
  expect(scalar.state_layout?.complete).toBe(true);
  await expect(note).toBeEmpty();
  await expect(csv).not.toHaveAttribute("aria-describedby");
  await expect(json).not.toHaveAttribute("aria-describedby");
  const [columns, ...data] = (await save(page, "AstrocyteModel", "CSV")).split("\n");
  expect(columns).toBe("time,ca,h,ip3,current");
  expect(data).toHaveLength(scalar.n_steps);
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(errors).toEqual([]);
});
