// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed project restoration and reproducible catalogue RTL

import { createHash } from "node:crypto";
import { expect, test, type Page } from "@playwright/test";
import type { CompileResponse, ModelCompileRequest } from "../src/api/types";
import { hostTime } from "../src/hostTime";

const experiment = {
  sourceMode: "model", selectedModelName: "AdExNeuron", modelParams: {},
  current: 10, dt: 0.1, duration: 100, protocol: "constant", frequencyHz: 10, trial: "replay",
};

/**
 * Open an installed Studio page with its welcome path dismissed.
 *
 * @param page - The browser page.
 * @param origin - The actual Studio service origin.
 */
async function openStudio(page: Page, origin: string): Promise<void> {
  page.setDefaultTimeout(hostTime(120_000));
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto(origin + "/studios/sc-neurocore/");
}

/**
 * Seed a historical or unsupported project through the real persistence route.
 *
 * @param page - The installed page's HTTP client.
 * @param origin - The actual Studio origin.
 * @param name - The unique project name.
 * @param options - Fields present in the earlier authoring environment.
 */
async function saveFixture(
  page: Page, origin: string, name: string, options: Record<string, unknown> = {},
): Promise<void> {
  const saved = await page.request.post(origin + "/api/project/save", {
    headers: { "Sec-Fetch-Site": "none", Origin: origin },
    data: { name, state: { ...experiment, ...options } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
}

/**
 * Open a saved revision using the installed project controls.
 *
 * @param page - The workbench.
 * @param name - The exact name written by the test.
 * @param revision - The visible project revision.
 */
async function openProject(page: Page, name: string, revision = 1): Promise<void> {
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  await page.getByRole("button", { name: `Open project ${name} r${revision}`, exact: true }).click();
}

/**
 * Generate hardware through the workbench and verify the response's byte digest.
 *
 * @param page - The actual workbench.
 * @returns The submitted configuration and exact RTL text.
 */
async function generate(page: Page): Promise<{ request: ModelCompileRequest; rtl: string; sha256: string }> {
  const [compiled] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/models/compile"
      && response.request().method() === "POST", { timeout: hostTime(120_000) }),
    page.getByRole("button", { name: "Generate RTL", exact: true }).click(),
  ]);
  expect(compiled.ok(), await compiled.text()).toBe(true);
  const body = await compiled.json() as CompileResponse;
  const sha256 = createHash("sha256").update(body.verilog, "utf8").digest("hex");
  expect(sha256).toBe(body.compile_traceability.output.rtl_sha256);
  return { request: compiled.request().postDataJSON() as ModelCompileRequest, rtl: body.verilog, sha256 };
}

/**
 * Save the editor's actual settings through the project dialog.
 *
 * @param page - The installed workbench.
 * @param project - The project to save or update.
 * @returns The committed project revision.
 */
async function saveProject(page: Page, project: string): Promise<number> {
  await page.locator('button[aria-label="Save project"]').click();
  await page.getByRole("textbox", { name: "Project name" }).fill(project);
  const [save] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save"),
    page.getByRole("dialog").getByRole("button", { name: "Save", exact: true }).click(),
  ]);
  expect(save.ok(), await save.text()).toBe(true);
  return (await save.json() as { revision: number }).revision;
}

test("catalogue compiler settings survive project and session reopen", { tag: "@installed-journey:compiler-settings-reopen" }, async ({ page, browser, baseURL }, testInfo) => {
  const origin = new URL(baseURL ?? "").origin;
  const project = `compiler-custody-${Date.now()}`;
  const legacy = project + "-legacy";
  await saveFixture(page, origin, legacy);
  await openStudio(page, origin);
  await openProject(page, legacy);
  const integrator = page.getByRole("combobox", { name: "Integrator", exact: true });
  const qFormat = page.getByRole("combobox", { name: "Q-format", exact: true });
  await expect(integrator).toHaveValue("euler");
  await expect(qFormat).toHaveValue("Q16.16");
  const note = page.getByTestId("model-compile-configuration").getByRole("status");
  await expect(note).toHaveText(/catalogue defaults for integrator euler and Q-format Q16.16/);
  const euler = await generate(page);
  expect(euler.request).toMatchObject({ model_name: "AdExNeuron", integrator: "euler", q_format: "Q16.16" });

  await integrator.selectOption("rk4");
  const authored = await generate(page);
  expect(authored.request).toMatchObject({ model_name: "AdExNeuron", integrator: "rk4", q_format: "Q16.16" });
  expect(authored.sha256).not.toBe(euler.sha256);
  expect(await saveProject(page, project)).toBe(1);
  const stored = await page.request.get(origin + "/api/project/load/" + encodeURIComponent(project) + "?revision=1");
  expect(stored.ok()).toBe(true);
  expect(await stored.json()).toMatchObject({
    revision: 1, state: { modelIntegrator: "rk4", modelQFormat: "Q16.16" },
  });

  await page.getByRole("button", { name: "Save session", exact: true }).click();
  await page.getByRole("textbox", { name: "Session name" }).fill(project);
  await page.getByRole("dialog").getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByRole("button", { name: `Open session ${project}`, exact: true })).toBeVisible();

  await integrator.selectOption("euler");
  await openProject(page, project);
  await expect(integrator).toHaveValue("rk4");
  await expect(note).toHaveCount(0);
  expect(await generate(page)).toEqual(authored);

  await page.reload();
  await openProject(page, legacy);
  await expect(integrator).toHaveValue("euler");
  await page.getByRole("button", { name: `Open session ${project}`, exact: true }).click();
  await expect(integrator).toHaveValue("rk4");
  expect(await generate(page)).toEqual(authored);

  const cold = await browser.newPage();
  try {
    await openStudio(cold, origin);
    await openProject(cold, project);
    await expect(cold.getByRole("combobox", { name: "Integrator", exact: true })).toHaveValue("rk4");
    await expect(cold.getByRole("combobox", { name: "Q-format", exact: true })).toHaveValue("Q16.16");
    expect(await generate(cold)).toEqual(authored);
  } finally {
    await cold.close();
  }
  await openProject(page, project);
  await expect(integrator).toHaveValue("rk4");
  await integrator.selectOption("euler");
  expect(await saveProject(page, project)).toBe(2);
  for (const [revision, expected] of [[1, "rk4"], [2, "euler"]] as const) {
    const historical = await page.request.get(
      `${origin}/api/project/load/${encodeURIComponent(project)}?revision=${revision}`,
    );
    expect(historical.ok()).toBe(true);
    expect(await historical.json()).toMatchObject({
      revision, state: { modelIntegrator: expected, modelQFormat: "Q16.16" },
    });
  }
  await integrator.selectOption("rk4");
  expect(await saveProject(page, project)).toBe(3);
  await testInfo.attach("compiler-project-proof", {
    body: JSON.stringify({
      project, revision: 3, request: authored.request, sha256: authored.sha256,
      bytes: Buffer.byteLength(authored.rtl), contrastingEulerSha256: euler.sha256,
    }),
    contentType: "application/json",
  });
});

test("catalogue compiler settings retain an unsupported saved choice", { tag: "@installed-journey:compiler-unsupported-choice" }, async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "").origin;
  const name = `compiler-unavailable-${Date.now()}`;
  await saveFixture(page, origin, name, { modelIntegrator: "historic", modelQFormat: "Q8.8" });
  await openStudio(page, origin);
  await openProject(page, name);
  const integrator = page.getByRole("combobox", { name: "Integrator", exact: true });
  const qFormat = page.getByRole("combobox", { name: "Q-format", exact: true });
  await expect(integrator).toHaveValue("historic");
  await expect(integrator.locator("option:checked")).toHaveText("historic (unavailable)");
  await expect(qFormat).toHaveValue("Q8.8");
  await expect(qFormat.locator("option:checked")).toHaveText("Q8.8 (unavailable)");
  let sent = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/models/compile") sent += 1;
  });
  const generateRtl = page.getByRole("button", { name: "Generate RTL", exact: true });
  await generateRtl.click();
  await expect(page.getByRole("alert").filter({ hasText: "Integrator historic is not declared" })).toBeVisible();
  await integrator.selectOption("rk4");
  await generateRtl.click();
  await expect(page.getByRole("alert").filter({ hasText: "Q-format Q8.8 is not offered" })).toBeVisible();
  expect(sent).toBe(0);
  await qFormat.selectOption("Q16.16");
  expect((await generate(page)).request).toMatchObject({ integrator: "rk4", q_format: "Q16.16" });
});
