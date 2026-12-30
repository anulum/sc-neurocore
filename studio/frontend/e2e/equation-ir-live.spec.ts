// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser equation authoring through real native compiler workers

import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { expect, test, type Page, type Response } from "@playwright/test";
import type { IRBuildResponse, EquationIRResult } from "../src/api/equationIrTypes";
import type { StudioEvidenceBundleResponse } from "../src/api/types";
import { defaultEquationIrConfiguration, type EquationIrSourceInput } from "../src/equationIrConfig";

/** Recognise one real native compiler response without replacing its payload. */
function operation(path: string): (response: Response) => boolean {
  return (response) => new URL(response.url()).pathname === `/api/ir/${path}`;
}

/**
 * Reopen authored source through the public project store and visible UI.
 *
 * @param page - Real browser connected to the production Studio application.
 * @param name - Test-owned project namespace.
 * @param source - Explicit authored source overrides preserved in the saved project.
 */
async function openEquationProject(page: Page, name: string, source: Partial<EquationIrSourceInput> = {}): Promise<void> {
  await page.addInitScript(() => {
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: { sourceMode: "ode", equations: ["dv/dt = I"],
      threshold: "", reset: "", odeParams: {}, odeInit: { v: 7 },
      dt: 0.5, duration: 2, current: 1, protocol: "constant", frequencyHz: 10,
      seed: null, trial: "replay", ...source } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate");
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const simulation = await simulated;
  expect(simulation.ok(), await simulation.text()).toBe(true);
  await page.getByRole("tab", { name: "IR", exact: true }).click();
  await page.getByText("Equation compiler settings", { exact: true }).click();
}

/**
 * Build through the real Inspector action and retain the actual HTTP receipt.
 *
 * @param page - Browser showing the equation Inspector.
 * @returns Source-bound native graph produced by its isolated worker.
 */
async function build(page: Page): Promise<IRBuildResponse> {
  const response = page.waitForResponse(operation("build"));
  await page.locator('[aria-label="Native equation compiler actions"]')
    .getByRole("button", { name: "Build IR", exact: true }).click();
  const result = await response;
  expect(result.ok(), await result.text()).toBe(true);
  const body = await result.json() as IRBuildResponse;
  expect(body).toMatchObject({ operation: "build", valid: true, errors: [],
    source_present: true, source_replay: "not_requested" });
  expect(body.studio_job_receipt.job_id).toMatch(/^sj_/);
  expect(body.n_ops).toBeGreaterThan(8);
  expect(body.ir_text).not.toContain("lif_step");
  await expect(page.getByText("Graph structure valid", { exact: true })).toBeVisible();
  return body;
}

test("authored native compiler inputs survive graph replay, RTL export and project/session custody", { tag: "@installed-journey:compiler-project-replay" }, async ({ page }, info) => {
  const name = `native-equation-${Date.now()}`;
  await openEquationProject(page, name);
  await page.getByLabel("Total scalar bits", { exact: true }).fill("32");
  await page.getByLabel("Fractional bits", { exact: true }).fill("16");
  await page.getByLabel("Integrator", { exact: true }).selectOption("rk4");
  await page.getByLabel("Compiler random key", { exact: true }).fill("18446744073709551615");
  await page.getByLabel("Compiler random stream", { exact: true }).fill("4294967295");
  const first = await build(page);
  expect(first.output_widths).toContainEqual({ name: "v_out", width: 32 });
  expect(first).toMatchObject({ n_inputs: 1, n_outputs: 2, clocks_per_timestep: 1, pipeline_registers: 0 });
  const facts = page.locator('[aria-label="Native graph validation"]');
  await expect(facts.getByText(`${String(first.n_ops)} operations · 1 input · 2 outputs`, { exact: true })).toBeVisible();
  await expect(facts.getByText("1 clock per timestep", { exact: true })).toBeVisible();
  await expect(facts.getByText("0 product registers", { exact: true })).toBeVisible();
  await expect(facts.getByText("Output widths: v_out: 32 bits, spike_out: 1 bit", { exact: true })).toBeVisible();
  await expect(page.getByText("Source replay not run", { exact: true })).toBeVisible();
  for (const [label, route] of [["Check graph structure", "verify"], ["Replay source", "replay"], ["Emit SV", "emit-sv"]] as const) {
    const completed = page.waitForResponse(operation(route));
    await page.getByRole("button", { name: label, exact: true }).click();
    const response = await completed;
    expect(response.ok(), await response.text()).toBe(true);
    const result = await response.json() as EquationIRResult;
    expect(result.source_sha256).toBe(first.source_sha256);
    expect(result.source_replay).toBe(route === "verify" ? "not_requested" : "passed");
  }
  await expect(page.getByLabel("Generated SystemVerilog", { exact: true }))
    .toContainText("module sc_equation_neuron");
  // The toolbar is a second public entry point for the authored native path.
  // Its real worker receipt must bind the same source and graph as the Inspector.
  const toolbarResponse = page.waitForResponse(operation("emit-sv"));
  await page.getByRole("button", { name: "Emit SystemVerilog", exact: true }).click();
  const emittedResponse = await toolbarResponse;
  expect(emittedResponse.ok(), await emittedResponse.text()).toBe(true);
  expect(emittedResponse.request().postDataJSON()).toEqual({ ir_text: first.ir_text });
  const emitted = await emittedResponse.json() as EquationIRResult;
  expect(emitted).toMatchObject({ operation: "emit-sv", valid: true, errors: [],
    source_present: true, source_replay: "passed", ir_text: first.ir_text,
    source_sha256: first.source_sha256, source_graph_sha256: first.source_graph_sha256 });
  expect(emitted.studio_job_receipt.job_id).toMatch(/^sj_/);
  expect(emitted.studio_job_receipt.job_id).not.toBe(first.studio_job_receipt.job_id);
  expect(emitted.systemverilog).toContain("module sc_equation_neuron");
  await expect(page.getByText(`job ${emitted.studio_job_receipt.job_id}`, { exact: true })).toBeVisible();
  const rtlDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download SystemVerilog", exact: true }).click();
  const rtlPath = info.outputPath("authored-native-systemverilog.sv");
  await (await rtlDownload).saveAs(rtlPath);
  expect(readFileSync(rtlPath, "utf-8")).toBe(emitted.systemverilog);

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download compiler request", exact: true }).click();
  const requestPath = info.outputPath("authored-compiler-request.json");
  await (await download).saveAs(requestPath);
  const downloaded: unknown = JSON.parse(readFileSync(requestPath, "utf-8"));
  expect(downloaded).toMatchObject({ schema_version: "studio.equation-ir-request.v1",
    model: { initial_state: [{ name: "v", value: 7, unit: null }], method: "rk4",
      rng_seed: "18446744073709551615", random_stream: 4294967295 },
    profile: { data_width: 32, fraction: 16 } });

  const exported = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/studio/evidence/bundle");
  await page.getByRole("button", { name: "Export compile evidence bundle", exact: true }).click();
  const exportResponse = await exported;
  expect(exportResponse.ok(), await exportResponse.text()).toBe(true);
  const bundle = await exportResponse.json() as StudioEvidenceBundleResponse;
  expect(exportResponse.request().postDataJSON()).toMatchObject({
    command_replay: { method: "POST", route: "/api/ir/replay", body: { ir_text: first.ir_text } },
    job_ids: [emitted.studio_job_receipt.job_id],
  });
  expect(bundle.summary.source_job_count).toBe(1);
  await expect(page.getByText(`bundle ${bundle.bundle_id}`, { exact: true })).toBeVisible();
  const manifestDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download compile evidence artefact evidence/manifest.json", exact: true }).click();
  const manifestPath = info.outputPath("native-compile-evidence-manifest.json");
  await (await manifestDownload).saveAs(manifestPath);
  const manifestBytes = readFileSync(manifestPath);
  const manifest: unknown = JSON.parse(manifestBytes.toString("utf-8"));
  const { manifest_artifact: artifact, ...sealedManifest } = bundle.manifest;
  expect(manifest).toEqual(sealedManifest);
  expect(artifact).toMatchObject({ bundle_path: "evidence/manifest.json", type: "manifest",
    sha256: createHash("sha256").update(manifestBytes).digest("hex"), size_bytes: manifestBytes.length });

  await page.getByLabel("Save project", { exact: true }).click();
  const projectDialog = page.getByRole("dialog", { name: "Save project" });
  await projectDialog.getByLabel("Project name").fill(name);
  const saved = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save");
  await projectDialog.getByRole("button", { name: "Save", exact: true }).click();
  const savedResponse = await saved;
  expect(savedResponse.ok(), await savedResponse.text()).toBe(true);
  const state: unknown = savedResponse.request().postDataJSON();
  expect(state).toMatchObject({ state: { equationIrConfig: { model: { rng_seed: "18446744073709551615" } } } });
  await page.getByLabel("Save session", { exact: true }).click();
  const sessionDialog = page.getByRole("dialog", { name: "Save session" });
  await sessionDialog.getByLabel("Session name").fill(name);
  await sessionDialog.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByLabel("Compiler random key", { exact: true }).fill("123");
  await expect(page.getByText("Source replay passed", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: `Open session ${name}`, exact: true }).click();
  await expect(page.getByLabel("Compiler random key", { exact: true })).toHaveValue("18446744073709551615");
  await expect(page.getByLabel("Integrator", { exact: true })).toHaveValue("rk4");
  await expect(page.getByLabel("Total scalar bits", { exact: true })).toHaveValue("32");
  const reopened = await build(page);
  expect(reopened.source_sha256).toBe(first.source_sha256);
  expect(reopened.source_graph_sha256).toBe(first.source_graph_sha256);
});

test("authored native compiler inputs survive graph replay with partial initial and held state", { tag: "@installed-journey:compiler-partial-state" }, async ({ page }, info) => {
  const configuration = defaultEquationIrConfiguration();
  configuration.model.method = "map";
  configuration.model.rng_seed = "18446744073709551615";
  configuration.model.random_stream = "4294967295";
  configuration.profile.function_lowering = "v2";
  const name = `native-held-equation-${Date.now()}`;
  await openEquationProject(page, name, {
    equations: ["dv/dt = I**1.5+clip(I,.25,1)**clip(w,-1,1)"],
    odeInit: { w: 0.5 }, dt: 1, equationIrConfig: configuration,
  });
  await expect(page.getByRole("slider", { name: "w₀", exact: true })).toHaveValue("0.5");
  const first = await build(page);
  expect(first.output_widths).toEqual([
    { name: "v_out", width: 16 }, { name: "w_out", width: 16 },
    { name: "spike_out", width: 1 },
  ]);
  for (const [label, route] of [["Replay source", "replay"], ["Emit SV", "emit-sv"]] as const) {
    const completed = page.waitForResponse(operation(route));
    await page.getByRole("button", { name: label, exact: true }).click();
    const response = await completed;
    expect(response.ok(), await response.text()).toBe(true);
    const result = await response.json() as EquationIRResult;
    expect(result.ir_text).toBe(first.ir_text);
    expect(result.source_replay).toBe("passed");
    if (route === "emit-sv") expect(result.systemverilog).toContain("w_out");
  }
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download compiler request", exact: true }).click();
  const requestPath = info.outputPath("held-state-compiler-request.json");
  await (await download).saveAs(requestPath);
  const request: unknown = JSON.parse(readFileSync(requestPath, "utf-8"));
  expect(request).toMatchObject({ model: {
    equations: [{ name: "v", expression: "I**1.5+clip(I,.25,1)**clip(w,-1,1)" }],
    initial_state: [{ name: "w", value: 0.5, unit: null }], method: "map",
    rng_seed: "18446744073709551615", random_stream: 4294967295,
  }, profile: { function_lowering: "v2" } });
  await page.reload();
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const simulated = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate");
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  expect((await simulated).ok()).toBe(true);
  await page.getByRole("tab", { name: "IR", exact: true }).click();
  await page.getByText("Equation compiler settings", { exact: true }).click();
  const reopened = await build(page);
  expect(reopened.source_sha256).toBe(first.source_sha256);
  expect(reopened.source_graph_sha256).toBe(first.source_graph_sha256);
});

test("native compiler rejects stale responses and displays actual unsupported-profile refusals", { tag: "@installed-journey:compiler-refusal" }, async ({ page }) => {
  await openEquationProject(page, `native-owner-${Date.now()}`);
  let release = (): void => undefined;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let resolveBuilt = (_result: IRBuildResponse): void => undefined;
  let rejectBuilt = (_error: unknown): void => undefined;
  const produced = new Promise<IRBuildResponse>((resolve, reject) => { resolveBuilt = resolve; rejectBuilt = reject; });
  await page.route("**/api/ir/build", async (route) => {
    try {
      const response = await route.fetch();
      expect(response.ok(), await response.text()).toBe(true);
      resolveBuilt(await response.json() as IRBuildResponse);
      await released;
      await route.fulfill({ response });
    } catch (error: unknown) { rejectBuilt(error); throw error; }
  }, { times: 1 });
  const received = page.waitForResponse(operation("build"));
  await page.locator('[aria-label="Native equation compiler actions"]')
    .getByRole("button", { name: "Build IR", exact: true }).click();
  try {
    const obsolete = await produced;
    expect(obsolete.source_present).toBe(true);
    await page.getByLabel("Compiler random key", { exact: true }).fill("123");
    release();
    await received;
    await expect(page.getByText("Graph structure valid", { exact: true })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Replay source", exact: true })).toBeDisabled();
  } finally { release(); }
  await build(page);
  await page.getByLabel("Total scalar bits", { exact: true }).fill("72");
  const rejected = page.waitForResponse(operation("build"));
  await page.locator('[aria-label="Native equation compiler actions"]')
    .getByRole("button", { name: "Build IR", exact: true }).click();
  const refusal = await rejected;
  expect(refusal.status()).toBe(422);
  expect(await refusal.json()).toMatchObject({ detail: { stage: "lowering", code: "unsupported_request" } });
  await expect(page.getByRole("alert").filter({ hasText: "The compiler does not support this request." })).toBeVisible();
  await expect(page.getByText("Graph structure valid", { exact: true })).toHaveCount(0);
});

/** What the browser asked the service to do with equations: the route, and the lines it sent. */
interface EquationsSent { route: string; equations: string[] }

/**
 * Note every request that carries equations, from now on.
 *
 * @param page - Browser showing the Studio.
 * @returns The requests, in the order they leave.
 */
function equationsSent(page: Page): EquationsSent[] {
  const sent: EquationsSent[] = [];
  page.on("request", (request) => {
    if (request.method() !== "POST") return;
    const body = request.postDataJSON() as { equations?: string[]; state?: { equations: string[] } } | null;
    const equations = body?.equations ?? body?.state?.equations;
    if (equations !== undefined) sent.push({ route: new URL(request.url()).pathname, equations });
  });
  return sent;
}

/**
 * Put a text in place of the whole one in the equation editor, as a person does.
 *
 * @param page - Browser showing the equation editor.
 * @param text - The new text; an empty one takes the old text away.
 */
async function writeEquations(page: Page, text: string): Promise<void> {
  await page.getByRole("textbox", { name: "Equations", exact: true }).press("Control+a");
  if (text === "") await page.keyboard.press("Backspace");
  else await page.keyboard.insertText(text);
}

test("equations are run, saved and exported as they stand in the editor, or not at all", async ({ page }) => {
  const project = `equations-on-view-${Date.now()}`;
  await openEquationProject(page, `${project}-before`, { equations: ["dv/dt = 0.25 + I"], threshold: "v > 100", reset: "v = 0" });
  const note = page.locator(".equation-note");
  const editor = page.locator(".monaco-wrapper .view-lines");
  const refusal = page.locator(".error-banner").filter({ hasText: "The equations cannot be used yet: " });
  const save = async (): Promise<void> => {
    await page.getByLabel("Save project", { exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
    await dialog.getByLabel("Project name").fill(project);
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
  };
  const started = ["Run", "Generate RTL", "Generate code", "Replay pack"] as const;
  const press = (name: string) => page.getByRole("button", { name, exact: true }).click();
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  const sent = equationsSent(page);

  // A rule that does not stand in the text still applies.
  const threshold = "The one before still applies: v > 100.", reset = "The one before still applies: v = 0.";
  for (const [text, reason, quoted, refused, applies] of [
    ["", "There is no equation.", null, "there is none", [threshold, reset]],
    ["# draft only", "There is no equation.", null, "there is none", [threshold, reset]],
    ["dv/dt = 0.75 + I\ndw/dT = -w", "Line 2 is not an equation.", "dw/dT = -w", '"dw/dT = -w" is not an equation.', [threshold, reset]],
    ["dv/dt = 1\ndv/dt = 2\n# threshold: v > 100", "There is more than one line for dv/dt.", null, "there is more than one for dv/dt.", [reset]],
    ["dv/dt = 1\n# threshold: v > 100\n# threshold: v > 4", "There is more than one line for the threshold.", null,
      '"# threshold: v > 4" is a second line for the threshold.', [reset]],
  ] as const) {
    await writeEquations(page, text);
    await expect(note.getByRole("status")).toContainText(reason);
    for (const rule of applies) await expect(note.getByRole("status")).toContainText(rule);
    await expect(note.locator("code")).toHaveText(quoted === null ? [] : [quoted]);
    // The panel that offers the analyses says so as well, before anything is started.
    await expect(page.getByTestId("analysis-job-control-request-error"))
      .toHaveText("The equations cannot be used yet; the note below the editor says why.");
    for (const name of started) {
      await press(name);
      await expect(refusal).toContainText(refused);
    }
    await save();
    await expect(refusal).toContainText(refused);
    await expect(page.getByRole("dialog")).toHaveCount(0);
  }
  expect(sent).toEqual([]);
  const missing = await page.request.get(`/api/project/load/${project}`);
  expect(missing.status()).toBe(404);

  const lines = ["dv/dt = 0.75 + I", "dw/dt = -w"];
  const ran = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate");
  await writeEquations(page, [...lines, "# threshold: (none)", "# reset: (none)"].join("\n"));
  await expect(note).toHaveText("");
  expect((await ran).status()).toBe(200);
  await expect(refusal).toHaveCount(0);
  for (const [name, route] of [
    ["Generate RTL", "/api/compile"], ["Generate code", "/api/codegen"], ["Replay pack", "/api/export/replay-pack"],
  ] as const) {
    const answered = page.waitForResponse((response) => new URL(response.url()).pathname === route);
    await press(name);
    expect((await answered).status(), route).toBe(200);
    await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  }
  const kept = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save");
  await save();
  expect((await kept).status()).toBe(200);
  expect(new Set(sent.map(({ route }) => route))).toEqual(
    new Set(["/api/simulate", "/api/compile", "/api/codegen", "/api/export/replay-pack", "/api/project/save"]));
  for (const { route, equations } of sent) expect(equations, route).toEqual(lines);
  const stored = await (await page.request.get(`/api/project/load/${project}`)).json() as { state: EquationIrSourceInput };
  expect(stored.state).toMatchObject({ equations: lines, threshold: "", reset: "" });
  await expect(editor).toContainText("dw/dt");
});

test("a text written for one project does not stay on view in another with the same equations", async ({ page }) => {
  const source = { equations: ["dv/dt = 0.25 + I"], threshold: "v > 100", reset: "v = 0" };
  const name = `same-equations-${Date.now()}`;
  const other = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name: `${name}-beta`, state: { sourceMode: "ode", ...source, odeParams: {}, odeInit: { v: 7 }, dt: 0.5,
      duration: 2, current: 1, protocol: "constant", frequencyHz: 10, seed: null, trial: "replay" } },
  });
  expect(other.ok(), await other.text()).toBe(true);
  await openEquationProject(page, `${name}-alpha`, source);
  const editor = page.locator(".monaco-wrapper .view-lines");
  for (const draft of ["# for alpha alone", "# for alpha alone\ndv/dt = 0.25 + I"]) {
    await writeEquations(page, draft);
    await expect(editor).toContainText("alpha");
    const loaded = page.waitForResponse((response) => new URL(response.url()).pathname.startsWith("/api/project/load/"));
    await page.getByRole("button", { name: `Open project ${name}-beta r1`, exact: true }).click();
    expect((await loaded).status()).toBe(200);
    await expect(editor).not.toContainText("alpha");
    await expect(editor).toContainText("threshold");
    await expect(page.locator(".equation-note")).toHaveText("");
  }
});

test("a stored text with a line break is neither split nor joined, and is held up until it is edited", async ({ page }) => {
  const state = { sourceMode: "ode", odeParams: {}, odeInit: { v: 0, w: 1 }, dt: 0.5, duration: 4, current: 1, protocol: "constant",
    frequencyHz: 10, seed: null, trial: "replay" };
  const settings = { params: {}, init: { v: 0, w: 1 }, dt: 0.5, duration: 4, current: 1, protocol: "constant", frequency_hz: 10, trial: "replay" };
  const both = ["dv/dt = w + 0 * I", "dw/dt = 2"], rules = { threshold: "v >= 2", reset: "v = 0" };
  const written = {
    two: { equations: [both.join("\n")], ...rules },
    breaks: { equations: ["dv/dt =\r\n2 + 0 * I"], threshold: "(v >=\n2)", reset: "v = (0 +\r\n0)" },
  };
  const name = `written-by-a-script-${Date.now()}`;
  for (const [kind, own] of Object.entries(written)) {
    const saved = await page.request.post("/api/project/save", {
      headers: { "Sec-Fetch-Site": "none" }, data: { name: `${name}-${kind}`, state: { ...state, ...own } },
    });
    expect(saved.ok(), await saved.text()).toBe(true);
  }
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const run = page.getByRole("button", { name: "Run", exact: true });
  const note = page.locator(".equation-note"), banner = page.locator(".error-banner");
  /** Open one of them, and see that nothing of it is sent. */
  const heldUp = async (kind: keyof typeof written, said: string): Promise<void> => {
    await expect(run).toBeEnabled();
    const sent = equationsSent(page);
    await page.getByRole("button", { name: `Open project ${name}-${kind} r1`, exact: true }).click();
    await expect(note.getByRole("status")).toContainText(said);
    await run.click();
    await expect(banner).toContainText("The equations cannot be used yet:");
    await expect(banner).toContainText("is stored as one text with a line break.");
    await expect(page.getByTestId("analysis-job-control-request-error")).toBeVisible();
    expect(sent).toEqual([]);
  };
  /** Edit the text, and give the whole request of the run that follows. */
  const ranAfter = async (edit: () => Promise<unknown>): Promise<unknown> => {
    const answered = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate");
    await edit();
    const response = await answered;
    expect(response.status(), await response.text()).toBe(200);
    await expect(note).toHaveText("");
    return response.request().postDataJSON() as unknown;
  };

  await heldUp("two", '"dv/dt = w + 0 * I dw/dt = 2" is stored as one text with a line break, and earlier versions may have used only its first line.');
  expect(await ranAfter(async () => {
    await page.getByRole("textbox", { name: "Equations", exact: true }).focus();
    await page.keyboard.press("Control+End");
    await page.keyboard.press("Space");
  })).toEqual({ ...settings, equations: both, ...rules });

  await heldUp("breaks", "4 lines are not equations, the first is line 1. Nothing is run or saved");
  await expect(note.locator("code")).toHaveText("dv/dt =");
  expect(await ranAfter(() => writeEquations(page, "dv/dt = 2 + 0 * I\n# threshold: (v >= 2)\n# reset: v = (0 + 0)")))
    .toEqual({ ...settings, equations: ["dv/dt = 2 + 0 * I"], threshold: "(v >= 2)", reset: "v = (0 + 0)" });
  for (const [kind, own] of Object.entries(written)) {
    expect(await (await page.request.get(`/api/project/load/${name}-${kind}`)).json()).toMatchObject({ revision: 1, state: own });
  }
});

test("undo in the equation editor brings no text into work that was opened after it", async ({ page }) => {
  const name = `undo-${Date.now()}`;
  // The editor takes typed text back word by word, so a draft without blanks is one step.
  const rules = { threshold: "v > 100", reset: "v = 0" }, draft = "dv/dt=3+0*I";
  const keep = async (project: string, equations: string[], expected: number | null): Promise<void> => {
    const saved = await page.request.post("/api/project/save", {
      headers: { "Sec-Fetch-Site": "none" },
      data: { name: project, expected_revision: expected, state: { sourceMode: "ode", equations, ...rules,
        odeParams: {}, odeInit: { v: 5 }, dt: 0.5, duration: 2, current: 1, protocol: "constant", frequencyHz: 10, seed: null, trial: "replay" } },
    });
    expect(saved.ok(), await saved.text()).toBe(true);
  };
  // The same text as in the project that is open first. Its start is another one (5, not 7), so the runs can be told apart.
  await keep(`${name}-beta`, ["dv/dt = 1 + 0 * I"], null);
  await openEquationProject(page, `${name}-alpha`, { equations: ["dv/dt = 1 + 0 * I"], ...rules });
  const run = page.getByRole("button", { name: "Run", exact: true });
  /** Do something that starts a run, and give all that the service was asked to run. */
  const ran = async (start: () => Promise<unknown>): Promise<{ equations: string[] }> => {
    const answered = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/simulate");
    await start();
    const response = await answered;
    expect(response.status()).toBe(200);
    await expect(run).toBeEnabled();
    return response.request().postDataJSON() as { equations: string[] };
  };
  /** Press keys in the editor. */
  const press = async (...keys: string[]): Promise<void> => {
    await page.getByRole("textbox", { name: "Equations", exact: true }).focus();
    for (const key of keys) await page.keyboard.press(key);
  };
  const openProject = (label: string) => page.getByRole("button", { name: `Open project ${label}`, exact: true }).click();

  let copies = 0;
  for (const open of [
    () => openProject(`${name}-beta r1`),
    async () => {
      // Somebody else has saved a second revision of the project that is open here.
      await keep(`${name}-beta`, ["dv/dt = 0.5 + 0 * I"], 1);
      await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
      await openProject(`${name}-beta r2`);
    },
    () => page.getByRole("combobox", { name: "ODE templates", exact: true }).selectOption("lif"),
  ]) {
    // Within one work the draft can be taken back and repeated.
    const before = await ran(() => run.click());
    expect((await ran(() => writeEquations(page, draft))).equations).toEqual([draft]);
    expect(await ran(() => press("Control+z"))).toEqual(before);
    expect(await ran(() => press("Control+y"))).toEqual({ ...before, equations: [draft] });
    expect(await ran(() => press("Control+z"))).toEqual(before);

    const opened = await ran(open);
    expect(opened).not.toEqual(before);
    for (const keys of [["Control+y", "Control+y"], ["Control+z", "Control+z"], ["Control+y"]]) {
      await press(...keys);
      expect(await ran(() => run.click()), keys.join(" ")).toEqual(opened);
    }

    // What is saved now is what was opened, under a name of its own.
    copies += 1;
    const copy = `${name}-copy-${String(copies)}`;
    await page.getByLabel("Save project", { exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
    await dialog.getByLabel("Project name").fill(copy);
    const kept = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/project/save");
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    expect((await kept).status()).toBe(200);
    expect(await ran(() => openProject(`${copy} r1`))).toEqual(opened);
  }
});
