// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Installed project restoration and reproducible catalogue RTL

import { createHash } from "node:crypto";
import { expect, test, type Page, type Request } from "@playwright/test";
import type { CompileResponse, HardwareNumericContract, ModelCompileRequest, ModelCosimReport } from "../src/api/types";
import { hostTime } from "../src/hostTime";
import { readCompileReplay } from "./compileReplay";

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
 * @returns The submitted configuration, RTL bytes, digest and the measured numeric contract.
 */
async function generate(page: Page): Promise<{
  request: ModelCompileRequest;
  rtl: string;
  sha256: string;
  contract: HardwareNumericContract | undefined;
}> {
  const [compiled] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/models/compile"
      && response.request().method() === "POST", { timeout: hostTime(120_000) }),
    page.getByRole("button", { name: "Generate RTL", exact: true }).click(),
  ]);
  expect(compiled.ok(), await compiled.text()).toBe(true);
  const body = await compiled.json() as CompileResponse;
  const sha256 = createHash("sha256").update(body.verilog, "utf8").digest("hex");
  expect(sha256).toBe(body.compile_traceability.output.rtl_sha256);
  const request = compiled.request().postDataJSON() as ModelCompileRequest;
  expect(body.compile_traceability.source_payload).toMatchObject({ function_lowering: request.function_lowering });
  expect(body.compile_configuration?.function_lowering).toBe(request.function_lowering);
  return {
    request,
    rtl: body.verilog, sha256, contract: body.compile_configuration?.numeric_contract,
  };
}

/**
 * Drive the installed C and RTL tools from the page and check which circuit ran.
 *
 * @param page - The installed workbench.
 * @param request - The settings submitted by Generate RTL.
 * @param sha256 - The digest computed from the displayed circuit's source bytes.
 * @returns The trace digest for the requested current.
 */
async function compareCircuit(page: Page, request: ModelCompileRequest, sha256: string): Promise<string> {
  const [reply] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === "/api/models/cosim"
      && response.request().method() === "POST"),
    page.getByRole("button", { name: "Run selected model RTL co-simulation", exact: true }).click(),
  ]);
  expect(reply.ok(), await reply.text()).toBe(true);
  expect(reply.request().postDataJSON()).toEqual({ ...request, current: experiment.current, n_steps: 128 });
  const result = await reply.json() as ModelCosimReport;
  expect(result).toMatchObject({
    configuration: {
      function_lowering: request.function_lowering,
      numeric_contract: { function_lowering: request.function_lowering },
    },
    rtl: { source_sha256: sha256 }, sample_count: 128, bit_exact: true, first_mismatch: null,
    stress: { bit_exact: true, first_mismatch: null },
  });
  expect(result.rtl.trace_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(result.rtl.trace_sha256).toBe(result.reference.trace_sha256);
  expect(result.stress?.sample_count).toBeGreaterThan(0);
  expect(result.stress?.rtl_trace_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(result.stress?.rtl_trace_sha256).toBe(result.stress?.reference_trace_sha256);
  await expect(page.getByTestId("cosim-verdict")).toHaveText("RTL = bit-true C kernel");
  const panel = page.getByRole("group", { name: "Selected model RTL co-simulation", exact: true });
  await expect(panel).toContainText("compiled RTL match");
  await expect(panel).toContainText(`trace ${result.rtl.trace_sha256.slice(0, 12)}`);
  return result.rtl.trace_sha256;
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
  const functions = page.getByRole("combobox", { name: "Functions", exact: true });
  const integrator = page.getByRole("combobox", { name: "Integrator", exact: true });
  const qFormat = page.getByRole("combobox", { name: "Q-format", exact: true });
  await expect(integrator).toHaveValue("euler");
  await expect(qFormat).toHaveValue("Q16.16");
  const note = page.getByTestId("model-compile-configuration").getByRole("status");
  await expect(note).toHaveText(/catalogue defaults for integrator euler and Q-format Q16.16/);
  await expect(note).toContainText("No function choice was saved. Studio selected v2.");
  await expect(functions).toHaveValue("v2");
  const euler = await generate(page);
  expect(euler.request).toMatchObject({ model_name: "AdExNeuron", function_lowering: "v2", integrator: "euler", q_format: "Q16.16" });

  await integrator.selectOption("rk4");
  await functions.selectOption("lut-v1");
  const authored = await generate(page);
  expect(authored.request).toMatchObject({ model_name: "AdExNeuron", function_lowering: "lut-v1", integrator: "rk4", q_format: "Q16.16" });
  expect(authored.sha256).not.toBe(euler.sha256);
  expect(await saveProject(page, project)).toBe(1);
  const stored = await page.request.get(origin + "/api/project/load/" + encodeURIComponent(project) + "?revision=1");
  expect(stored.ok()).toBe(true);
  expect(await stored.json()).toMatchObject({
    revision: 1, state: { modelFunctionLowering: "lut-v1", modelIntegrator: "rk4", modelQFormat: "Q16.16" },
  });

  await page.getByRole("button", { name: "Save session", exact: true }).click();
  await page.getByRole("textbox", { name: "Session name" }).fill(project);
  await page.getByRole("dialog").getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByRole("button", { name: `Open session ${project}`, exact: true })).toBeVisible();

  await integrator.selectOption("euler");
  await functions.selectOption("v2");
  await openProject(page, project);
  await expect(integrator).toHaveValue("rk4");
  await expect(functions).toHaveValue("lut-v1");
  await expect(note).toHaveCount(0);
  expect(await generate(page)).toEqual(authored);

  await page.reload();
  await openProject(page, legacy);
  await expect(integrator).toHaveValue("euler");
  await expect(functions).toHaveValue("v2");
  await page.getByRole("button", { name: `Open session ${project}`, exact: true }).click();
  await expect(integrator).toHaveValue("rk4");
  await expect(functions).toHaveValue("lut-v1");
  expect(await generate(page)).toEqual(authored);

  const cold = await browser.newPage();
  try {
    await openStudio(cold, origin);
    await openProject(cold, project);
    await expect(cold.getByRole("combobox", { name: "Integrator", exact: true })).toHaveValue("rk4");
    await expect(cold.getByRole("combobox", { name: "Q-format", exact: true })).toHaveValue("Q16.16");
    await expect(cold.getByRole("combobox", { name: "Functions", exact: true })).toHaveValue("lut-v1");
    expect(await generate(cold)).toEqual(authored);
  } finally {
    await cold.close();
  }
  await openProject(page, project);
  await expect(integrator).toHaveValue("rk4");
  await expect(functions).toHaveValue("lut-v1");
  await integrator.selectOption("euler");
  await functions.selectOption("v2");
  expect(await saveProject(page, project)).toBe(2);
  for (const [revision, expected, lowering] of [[1, "rk4", "lut-v1"], [2, "euler", "v2"]] as const) {
    const historical = await page.request.get(
      `${origin}/api/project/load/${encodeURIComponent(project)}?revision=${revision}`,
    );
    expect(historical.ok()).toBe(true);
    expect(await historical.json()).toMatchObject({
      revision, state: { modelFunctionLowering: lowering, modelIntegrator: expected, modelQFormat: "Q16.16" },
    });
  }
  await integrator.selectOption("rk4");
  await functions.selectOption("lut-v1");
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
  await saveFixture(page, origin, name, { modelFunctionLowering: "future", modelIntegrator: "historic", modelQFormat: "Q8.8" });
  await openStudio(page, origin);
  await openProject(page, name);
  const functions = page.getByRole("combobox", { name: "Functions", exact: true });
  const integrator = page.getByRole("combobox", { name: "Integrator", exact: true });
  const qFormat = page.getByRole("combobox", { name: "Q-format", exact: true });
  await expect(functions).toHaveValue("future");
  await expect(functions.locator("option:checked")).toHaveText("future (unavailable)");
  await expect(functions.locator("option:checked")).toBeDisabled();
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
  await expect(page.getByRole("alert").filter({ hasText: "Function lowering future is unavailable" })).toBeVisible();
  await functions.selectOption("lut-v1");
  await generateRtl.click();
  await expect(page.getByRole("alert").filter({ hasText: "Integrator historic is not declared" })).toBeVisible();
  await integrator.selectOption("rk4");
  await generateRtl.click();
  await expect(page.getByRole("alert").filter({ hasText: "Q-format Q8.8 is not offered" })).toBeVisible();
  expect(sent).toBe(0);
  await qFormat.selectOption("Q16.16");
  expect((await generate(page)).request).toMatchObject({ function_lowering: "lut-v1", integrator: "rk4", q_format: "Q16.16" });
});

test("a compiled resonator shows the error of each function and retires it on an edit", {
  tag: "@installed-journey:compiler-function-accuracy",
}, async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "").origin;
  const project = `function-accuracy-${String(Date.now())}`;
  await saveFixture(page, origin, project, {
    selectedModelName: "ResonateAndFireNeuron", modelQFormat: "Q8.8", dt: 0.01, duration: 2,
  });
  await openStudio(page, origin);
  await openProject(page, project);
  const frequency = page.getByTestId("slider-omega");
  const format = page.getByRole("combobox", { name: "Q-format", exact: true });
  const report = page.getByRole("group", { name: "Function accuracy", exact: true });
  await expect(frequency).toHaveValue("10");
  const functions = page.getByRole("combobox", { name: "Functions", exact: true });
  await expect(functions).toHaveValue("v2");
  const circuits = new Set<string>();
  const traces = new Set<string>();
  for (const [qFormat, omega, code, scale, lowering] of [
    ["Q8.8", 10, 30, 256, "v2"], ["Q8.8", 5, 15, 256, "v2"],
    ["Q8.8", 5, 15, 256, "lut-v1"], ["Q8.8", 10, 30, 256, "lut-v1"],
    ["Q16.16", 10, 6550, 65536, "v2"], ["Q16.16", 10, 6550, 65536, "lut-v1"],
  ] as const) {
    if (await functions.inputValue() !== lowering) {
      await functions.selectOption(lowering);
      await expect(report).toHaveCount(0);
      await expect(page.getByTestId("cosim-verdict")).toHaveCount(0);
    }
    await expect(functions).toHaveValue(lowering);
    if (await format.inputValue() !== qFormat) {
      await format.selectOption(qFormat);
      await expect(report).toHaveCount(0);
    }
    if (await frequency.inputValue() !== String(omega)) {
      await frequency.fill(String(omega));
      await expect(report).toHaveCount(0);
    }
    await expect(format).toHaveValue(qFormat);
    await expect(frequency).toHaveValue(String(omega));
    const { request, rtl, sha256, contract } = await generate(page);
    expect(request).toMatchObject({ model_name: "ResonateAndFireNeuron", params: { omega }, function_lowering: lowering, q_format: qFormat });
    circuits.add(sha256);
    expect(contract).toMatchObject({ q_format: qFormat, function_lowering: lowering });
    const calls = contract?.function_calls ?? [];
    expect(calls).toHaveLength(6);
    const sine = calls.filter((call) => call.function === "sin");
    expect(sine.map((call) => call.location)).toEqual(["equation x", "equation y"]);
    // The unit rounds to the nearest code. The first positive sine table bin holds zero.
    const exact = Math.sin(code / scale) * scale;
    const implemented = lowering === "v2" ? Math.round(exact) : 0;
    for (const call of sine) {
      expect(call.accuracy?.max_error_at_inputs).toEqual([code / scale]);
      expect(call.accuracy?.max_error).toBeCloseTo(Math.abs(implemented - exact) / scale, 12);
      expect(call.accuracy?.max_error_lsb).toBeCloseTo(Math.abs(implemented - exact), 8);
    }

    const summary = report.locator("summary");
    await expect(summary).toContainText(`${qFormat} · ${lowering}`);
    if (lowering === "v2") await expect(summary).not.toContainText("Error above 1 LSB");
    else await expect(summary).toContainText("Error above 1 LSB");
    const simulations: string[] = [];
    const onRequest = (item: Request) => {
      const path = new URL(item.url()).pathname;
      if (item.method() === "POST" && path === "/api/models/simulate") simulations.push(path);
    };
    page.on("request", onRequest);
    if (circuits.size === 1) {
      await page.setViewportSize({ width: 1024, height: 650 });
      await summary.focus();
      await page.keyboard.press("Space");
      await expect(report).toHaveAttribute("open", "");
      await expect(summary).toBeFocused();
      await page.keyboard.press("Enter");
      await expect(report).not.toHaveAttribute("open", "");
    }
    await summary.click();
    const advice = report.getByText("--function-lowering v2", { exact: true });
    if (lowering === "v2") await expect(advice).toHaveCount(0);
    else await expect(advice).toBeVisible();
    const rows = report.getByRole("listitem");
    await expect(rows).toHaveCount(6);
    for (const [i, call] of calls.entries()) {
      const row = rows.nth(i);
      await expect(row).toContainText(call.expression);
      await expect(row).toContainText(`${call.location}, line ${String(call.line)}, byte offset ${String(call.column)}`);
      await expect(row).toContainText(`${String(call.accuracy?.max_error_lsb)} LSB`);
      await expect(row).toContainText(`${String(call.accuracy?.max_error)} in model units`);
    }
    const exportButton = page.getByRole("button", { name: "Export compile evidence bundle", exact: true });
    await expect(exportButton).toBeEnabled();
    const editor = page.getByRole("tabpanel", { name: "RTL", exact: true }).locator(".monaco-editor");
    if (circuits.size === 1) {
      await expect(editor).toBeInViewport();
      // Leave room for several lines of source while the measurements are open.
      await expect.poll(async () => (await editor.boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(96);
      await page.setViewportSize({ width: 390, height: 844 });
      await summary.scrollIntoViewIfNeeded();
      await expect(summary).toBeInViewport({ ratio: 1 });
      await editor.scrollIntoViewIfNeeded();
      await expect(editor).toBeInViewport({ ratio: 0.95 });
      await expect(rows).toHaveCount(6);
      await page.setViewportSize({ width: 1024, height: 650 });
    }
    const { command } = await readCompileReplay(page, exportButton);
    expect(command).toMatchObject({ method: "POST", route: "/api/models/compile", expected_rtl_sha256: sha256 });
    expect(command.body).toEqual(request);
    const replay = await page.request.post(command.route, {
      headers: { "Sec-Fetch-Site": "none", Origin: origin }, data: command.body,
    });
    expect(replay.ok(), await replay.text()).toBe(true);
    const result = await replay.json() as CompileResponse;
    expect(result.verilog).toBe(rtl);
    expect(result.compile_configuration?.numeric_contract).toEqual(contract);
    const cosim = page.getByRole("button", { name: "Run selected model RTL co-simulation", exact: true });
    await expect(cosim).toBeEnabled();
    await cosim.scrollIntoViewIfNeeded();
    await expect(cosim).toBeInViewport({ ratio: 1 });
    await editor.scrollIntoViewIfNeeded();
    await expect(editor).toBeInViewport();
    await expect.poll(async () => (await editor.boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(96);
    await summary.scrollIntoViewIfNeeded();
    await expect(summary).toBeInViewport({ ratio: 1 });
    if (qFormat === "Q16.16") traces.add(await compareCircuit(page, request, sha256));
    expect(simulations).toEqual([]);
    page.off("request", onRequest);
  }
  expect(circuits.size).toBe(6);
  expect(traces.size).toBe(2);
});
