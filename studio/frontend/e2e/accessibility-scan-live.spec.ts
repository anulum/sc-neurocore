// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live accessibility checks for the Studio workbench views and dialogues

import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { compareAccessibilityFindings, parseAccessibilityBaseline } from "./accessibilityBaseline";
import { scanAccessibility, type AccessibilityScan } from "./accessibilityScan";
import type { CompileResponse, ModelCompileRequest, ModelCosimReport, SimulateResponse } from "../src/api/types";
import { VIEW_PANEL_ID, viewTabGroups, viewTabId } from "../src/viewTabs";
import { hostTime } from "../src/hostTime";

const baseline = parseAccessibilityBaseline(JSON.parse(readFileSync(new URL("../accessibility-baseline.json", import.meta.url), "utf8")));
const dialogs = ["Welcome to SC-NeuroCore Studio", "Keyboard shortcuts", "Hardware catalogue", "Import trace"] as const;

const sourceModes = ["model", "ode"] as const;
type SourceMode = typeof sourceModes[number];

test.beforeAll(() => {
  const surfaces = new Set([
    ...sourceModes.flatMap((sourceMode) =>
      viewTabGroups({ sourceMode, hasPhase: true, hasIsi: true }).flatMap((group) =>
        group.views.map(({ view }) => `${sourceMode}:${view}`))),
    ...dialogs.map((name) => `dialog:${name}`),
  ]);
  expect(baseline.filter(([surface]) => !surfaces.has(surface))).toEqual([]);
});

/**
 * Reopen a saved experiment and await its real simulation.
 *
 * @param page - The live workbench session.
 * @param sourceMode - A catalogue model or authored equations.
 * @param name - The fixed project fixture in the isolated workspace.
 */
async function openExperiment(page: Page, sourceMode: SourceMode, name: string): Promise<void> {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  const projects = await page.request.get("/api/project/list", { headers: { "Sec-Fetch-Site": "none" } });
  expect(projects.ok(), await projects.text()).toBe(true);
  expect(await projects.json(), "Use a fresh project workspace for accessibility scans").toEqual([]);
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: { sourceMode, selectedModelName: "AdExNeuron", modelParams: {},
      equations: ["dv/dt = I", "dw/dt = -w"], threshold: "v > 8", reset: "v = 0",
      odeInit: { v: 0, w: 1 }, odeParams: {}, dt: 0.25, duration: 250,
      current: sourceMode === "model" ? 350 : 3, protocol: "constant", seed: null, trial: "replay" } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const endpoint = sourceMode === "model" ? "/api/models/simulate" : "/api/simulate";
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === endpoint && response.request().method() === "POST");
  const project = page.getByRole("button", { name: `Open project ${name} r1`, exact: true });
  await expect(project).toHaveText(`${name} r1`);
  await project.press("Enter");
  const result = await simulated;
  expect(result.ok(), await result.text()).toBe(true);
  const data = await result.json() as SimulateResponse;
  expect(Object.keys(data.states).length).toBeGreaterThanOrEqual(2);
  expect(data.stats.isi_histogram).not.toBeNull();
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
}

/**
 * Attach observed selectors before checking both directions of the baseline.
 *
 * @param scans - Receipts for the completed scans.
 * @param surfaces - Every surface the test is expected to scan.
 * @param info - The Playwright result that receives the structured receipt.
 */
async function checkFindings(scans: AccessibilityScan[], surfaces: readonly string[], info: TestInfo): Promise<void> {
  const scanned = scans.map(({ surface }) => surface);
  const findings = scans.flatMap((scan) => scan.findings);
  await info.attach("accessibility", { body: JSON.stringify({ surfaces: scanned, findings }), contentType: "application/json" });
  expect(scanned).toEqual(surfaces);
  const expected = baseline.filter(([surface]) => surfaces.includes(surface));
  const changes = compareAccessibilityFindings(findings, expected);
  expect(changes.added.length + changes.resolved.length,
    `Accessibility baseline changed: ${changes.added.length} added, ${changes.resolved.length} resolved. `
      + `Examples: ${JSON.stringify({ added: changes.added.slice(0, 3), resolved: changes.resolved.slice(0, 3) })}`)
    .toBe(0);
}

for (const sourceMode of sourceModes) {
  test(`the ${sourceMode} workbench scans every declared view after a real simulation`, async ({ page }, info) => {
    const name = `accessibility-${sourceMode}`;
    await openExperiment(page, sourceMode, name);
    try {
      const views = viewTabGroups({ sourceMode, hasPhase: true, hasIsi: true }).flatMap((group) => group.views);
      const tabs = page.getByRole("tablist", { name: "Workbench views" }).getByRole("tab");
      await expect(tabs).toHaveCount(views.length);
      const scans: AccessibilityScan[] = [];
      for (const [index, view] of views.entries()) {
        const tab = tabs.nth(index);
        await expect(tab).toHaveAccessibleName(view.label);
        await expect(tab).toHaveAttribute("id", viewTabId(view.view));
        await tab.click();
        await expect(tab).toHaveAttribute("aria-selected", "true");
        await expect(page.locator(`#${VIEW_PANEL_ID}`)).toHaveAccessibleName(view.label);
        if (view.view === "train") await expect(page.getByRole("button", { name: "Refresh runs", exact: true })).toBeEnabled();
        const surface = `${sourceMode}:${view.view}`;
        scans.push(await scanAccessibility(page, surface));
      }
      await checkFindings(scans, views.map((view) => `${sourceMode}:${view.view}`), info);
    } finally {
      const deleted = await page.request.delete(`/api/project/${name}`, { headers: { "Sec-Fetch-Site": "none" } });
      expect(deleted.ok(), await deleted.text()).toBe(true);
    }
  });
}

test("accessibility scans measure settled contrast on the live analysis submit control", async ({ page }, info) => {
  const name = "accessibility-analysis-motion";
  await openExperiment(page, "ode", name);
  try {
    await page.getByRole("tab", { name: "Sensitivity", exact: true }).click();
    const submit = page.getByTestId("analysis-job-control-submit");
    await expect(submit).toBeEnabled();
    // The first one must still run when the next call asks for it, which takes longer to arrive on a busy host.
    const animations = await submit.evaluateHandle((button, { settling, longer }) => {
      const finite = button.animate([{ opacity: 0.45 }, { opacity: 0.45 }], settling);
      const outline = [{ outlineOffset: "0px" }, { outlineOffset: "1px" }];
      const interrupted = button.animate(outline, longer);
      const continuous = button.animate(outline, { duration: 200, iterations: Infinity });
      const paused = button.animate(outline, longer);
      paused.pause();
      const stationary = button.animate(outline, longer);
      stationary.playbackRate = 0;
      void finite.finished.then(
        () => { interrupted.cancel(); },
        () => { interrupted.cancel(); },
      );
      return { finite, interrupted, continuous, paused, stationary };
    }, { settling: hostTime(4_000), longer: hostTime(120_000) });
    try {
      expect(await animations.evaluate(({ finite }) => finite.playState)).toBe("running");
      const scan = await scanAccessibility(page, "ode:sensitivity");
      const states = await animations.evaluate((active) => Object.fromEntries(
        Object.entries(active).map(([name, animation]) => [name, animation.playState]),
      ));
      await info.attach("analysis-motion", { body: JSON.stringify(states), contentType: "application/json" });
      await checkFindings([scan], ["ode:sensitivity"], info);
      expect(states).toEqual({
        finite: "finished", interrupted: "idle", continuous: "running",
        paused: "paused", stationary: "running",
      });
    } finally {
      await animations.evaluate((active) => {
        for (const animation of Object.values(active)) animation.cancel();
      });
      await animations.dispose();
    }
  } finally {
    const deleted = await page.request.delete(`/api/project/${name}`, { headers: { "Sec-Fetch-Site": "none" } });
    expect(deleted.ok(), await deleted.text()).toBe(true);
  }
});

test("the onboarding, keyboard help, hardware catalogue and text prompt are scanned", async ({ page }, info) => {
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
  await page.goto("./");
  await simulated;
  const scans: AccessibilityScan[] = [];
  for (const name of dialogs) {
    if (name === "Keyboard shortcuts") await page.keyboard.press("?");
    if (name === "Hardware catalogue" || name === "Import trace") {
      await page.getByRole("button", { name, exact: true }).click();
    }
    const dialog = page.getByRole("dialog", { name, exact: true });
    await expect(dialog).toBeVisible();
    const surface = `dialog:${name}`;
    scans.push(await scanAccessibility(page, surface));
    await page.keyboard.press("Escape");
    await expect(dialog).not.toBeVisible();
  }
  await checkFindings(scans, dialogs.map((name) => `dialog:${name}`), info);
});

/**
 * Collect browser errors and warnings throughout a keyboard journey.
 *
 * @param page - Workbench page, before the initial navigation.
 * @returns The issues seen up to the point of the final assertion.
 */
function browserIssues(page: Page): string[] {
  const issues: string[] = [];
  page.on("pageerror", error => issues.push(error.message));
  page.on("console", message => {
    if (message.type() === "error" || message.type() === "warning") issues.push(message.text());
  });
  return issues;
}

/**
 * Read a control as Chromium exposes it to assistive software.
 *
 * @param page - Live Studio page containing the control.
 * @param info - Receives the browser's actual name, description and state.
 * @param role - Accessibility tree role.
 * @param name - Name a listener should hear without unrelated text.
 * @returns The unique exposed node for this control.
 */
async function exposedControl(page: Page, info: TestInfo, role: string, name: string) {
  const browser = await page.context().newCDPSession(page);
  try {
    const { nodes } = await browser.send("Accessibility.getFullAXTree");
    const matches = nodes.filter((node) =>
      !node.ignored && node.role?.value === role && node.name?.value === name);
    await info.attach(name, {
      body: JSON.stringify(matches.map(({ role, name, description, properties }) => ({
        role, name, description, properties,
      }))),
      contentType: "application/json",
    });
    expect(matches).toHaveLength(1);
    return matches[0];
  } finally {
    await browser.detach();
  }
}

test("a named catalogue row keeps its contract and activates from either line", async ({ page }, info) => {
  const issues = browserIssues(page);
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  const search = page.getByPlaceholder("Search models...");
  await search.fill("ChayNeuron");
  const button = page.getByRole("button", { name: "Chay", exact: true });
  const contract = page.getByTestId("model-contract-ChayNeuron");
  await expect(button).toHaveAccessibleDescription(await contract.innerText());
  await expect(button.getByTestId("model-contract-ChayNeuron")).toHaveCount(0);

  const pointerSelection = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/ChayNeuron" && response.ok());
  await contract.click();
  await pointerSelection;
  await expect(button).toHaveAttribute("aria-current", "true");

  await search.fill("AdExNeuron");
  const adex = page.getByRole("button", { name: "AdEx", exact: true });
  const detail = await page.getByTestId("model-contract-AdExNeuron").innerText();
  expect(detail).toMatch(/^validation .+ · integrator .+ · terminal /);
  const row = await exposedControl(page, info, "button", "AdEx");
  expect(row?.description?.value).toBe(detail);
  const trace = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate"
      && response.request().postData()?.includes("AdExNeuron") === true);
  const keyboardSelection = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/AdExNeuron" && response.ok());
  await adex.press("Enter");
  await keyboardSelection;
  await expect(adex).toHaveAttribute("aria-current", "true");
  const simulation = await trace;
  expect(simulation.ok(), await simulation.text()).toBe(true);
  await expect(page.getByRole("img", { name: /^Trace of v, w over / })).toBeVisible();
  expect(issues).toEqual([]);
});

/**
 * Wait for the selected model or equations to be ready, then compile from the keyboard.
 *
 * @param page - Live workbench with a completed simulation.
 * @param path - Compiler route for the active source.
 * @returns The response to this key press.
 */
async function compileFromKeyboard(page: Page, path: "/api/compile" | "/api/models/compile") {
  const generate = page.getByRole("button", { name: "Generate RTL", exact: true });
  await expect(generate).toBeEnabled();
  const [response] = await Promise.all([
    page.waitForResponse((reply) =>
      new URL(reply.url()).pathname === path && reply.request().method() === "POST"),
    generate.press("Enter"),
  ]);
  expect(response.ok(), await response.text()).toBe(true);
  return response;
}

test("equation RTL has a named read-only editor and no model co-simulation group", async ({ page }, info) => {
  const issues = browserIssues(page);
  await page.goto("./");
  await expect(page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.getByRole("button", { name: "ODE", exact: true }).press("Enter");
  const equation = "dv/dt = (-v + 1) / 10";
  await page.getByRole("textbox", { name: "Equations", exact: true }).press("Control+a");
  const run = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate" && response.request().postData()?.includes(equation) === true);
  await page.keyboard.insertText(equation);
  const simulation = await run;
  expect(simulation.ok(), await simulation.text()).toBe(true);
  await expect(page.getByRole("img", { name: /^Trace of v over / })).toBeVisible();
  await page.getByRole("tab", { name: "RTL", exact: true }).press("Enter");
  await expect(page.getByText(/Generate RTL.*Emit SystemVerilog.*from the equations/)).toBeVisible();
  const response = await compileFromKeyboard(page, "/api/compile");
  expect(response.request().postDataJSON()).toMatchObject({ equations: [equation] });
  const result = await response.json() as CompileResponse;
  expect(result.verilog).toContain("endmodule");
  const panel = page.getByRole("tabpanel", { name: "RTL", exact: true });
  await expect(panel.locator(".monaco-editor")).toBeInViewport();
  const output = panel.getByRole("textbox", { name: "Generated RTL", exact: true });
  await output.focus();
  await expect(output).toBeFocused();
  const editor = await exposedControl(page, info, "textbox", "Generated RTL");
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"], { origin: new URL(page.url()).origin });
  await page.evaluate(() => navigator.clipboard.writeText("Before copying the generated circuit"));
  await page.keyboard.press("Control+Home");
  await page.keyboard.press("x");
  await page.keyboard.press("Control+a");
  await page.keyboard.press("Control+c");
  // A clipboard transfer may use CRLF even when the generated source uses LF.
  await expect.poll(async () => {
    const copied = await page.evaluate(() => navigator.clipboard.readText());
    return copied.replaceAll("\r\n", "\n");
  }).toBe(result.verilog);
  for (const state of ["focused", "readonly"]) {
    expect(editor?.properties).toContainEqual(expect.objectContaining({
      name: state, value: expect.objectContaining({ value: true }),
    }));
  }
  await expect(page.getByRole("group", { name: "Selected model RTL co-simulation" })).toHaveCount(0);
  expect(issues).toEqual([]);
});

test("the named RTL group runs the selected model against its reference", async ({ page }, info) => {
  const issues = browserIssues(page);
  await page.goto("./");
  await expect(page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.getByPlaceholder("Search models...").fill("PerfectIntegratorNeuron");
  const row = page.getByRole("button", { name: "PerfectIntegrator", exact: true });
  const [simulation] = await Promise.all([
    page.waitForResponse((response) =>
      new URL(response.url()).pathname === "/api/models/simulate"
        && response.request().postData()?.includes("PerfectIntegratorNeuron") === true),
    row.press("Enter"),
  ]);
  expect(simulation.ok(), await simulation.text()).toBe(true);
  expect(simulation.request().postDataJSON()).toMatchObject({ model_name: "PerfectIntegratorNeuron" });
  await expect(row).toHaveAttribute("aria-current", "true");
  await expect(page.getByRole("img", { name: /^Trace of v over / })).toBeVisible();
  const compiled = await compileFromKeyboard(page, "/api/models/compile");
  const request = compiled.request().postDataJSON() as ModelCompileRequest;
  expect(request.model_name).toBe("PerfectIntegratorNeuron");
  const circuit = await compiled.json() as CompileResponse;
  const digest = createHash("sha256").update(circuit.verilog, "utf8").digest("hex");
  expect(circuit.compile_traceability.output.rtl_sha256).toBe(digest);
  await expect(page.getByRole("tab", { name: "RTL", exact: true, selected: true })).toBeVisible();
  const group = page.getByRole("group", { name: "Selected model RTL co-simulation", exact: true });
  const action = group.getByRole("button", { name: "Run selected model RTL co-simulation", exact: true });
  await expect(action).toBeEnabled();
  await exposedControl(page, info, "group", "Selected model RTL co-simulation");
  const [reply] = await Promise.all([
    page.waitForResponse((response) =>
      new URL(response.url()).pathname === "/api/models/cosim" && response.request().method() === "POST"),
    action.press("Enter"),
  ]);
  expect(reply.ok(), await reply.text()).toBe(true);
  const report = await reply.json() as ModelCosimReport;
  expect(reply.request().postDataJSON()).toMatchObject({ ...request, n_steps: 128 });
  expect(report.rtl.source_sha256).toBe(digest);
  expect(report.rtl.trace_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(report.first_mismatch).toBeNull();
  expect(report.sample_count).toBe(128);
  expect(report.bit_exact).toBe(true);
  expect(report.rtl.trace_sha256).toBe(report.reference.trace_sha256);
  await expect(group.getByTestId("cosim-verdict")).toHaveText("RTL = bit-true C kernel");
  await expect(group).toContainText("compiled RTL match");
  expect(issues).toEqual([]);
});

test("the named ODE template selector runs the selected template", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await page.getByRole("button", { name: "ODE", exact: true }).click();
  const templates = page.getByRole("combobox", { name: "ODE templates", exact: true });
  await expect(templates.getByRole("option", { name: "Izhikevich (regular spiking)", exact: true })).toHaveCount(1);
  await templates.focus();
  await expect(templates).toBeFocused();

  const run = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate"
      && response.request().method() === "POST"
      && response.request().postData()?.includes("140 - u + I") === true);
  await templates.selectOption("izhikevich");
  await expect(templates).toHaveValue("izhikevich");
  const response = await run;
  expect(response.ok(), await response.text()).toBe(true);
  expect(response.request().postDataJSON()).toMatchObject({
    equations: ["dv/dt = 0.04 * v**2 + 5 * v + 140 - u + I", "du/dt = a * (b * v - u)"],
    dt: 0.1,
    duration: 200,
    current: 10,
  });
  const result = await response.json() as SimulateResponse;
  expect(result.n_steps).toBe(2000);
  expect(result.spike_count).toBeGreaterThan(0);
});

test("ODE templates fit a 320 pixel page before and after a keyboard selection", async ({ page }, info) => {
  await page.setViewportSize({ width: 320, height: 540 });
  await page.goto("./");
  await expect(page.getByRole("dialog", { name: "Welcome to SC-NeuroCore Studio" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.getByRole("button", { name: "ODE", exact: true }).press("Enter");
  const templates = page.getByRole("combobox", { name: "ODE templates", exact: true });
  await expect(templates.getByRole("option", { name: /^Leaky Integrate-and-Fire/ })).toHaveCount(1);
  await page.keyboard.press("Tab");
  await expect(templates).toBeFocused();

  const measure = () => templates.evaluate((control) => {
    const { left, right } = control.getBoundingClientRect();
    return { left, right, pageWidth: document.documentElement.scrollWidth, bodyWidth: document.body.scrollWidth };
  });
  const before = await measure();
  const simulation = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate" && response.request().method() === "POST"
      && response.request().postData()?.includes("E_L") === true);
  await page.keyboard.press("Home");
  await expect(templates).toHaveValue("lif");
  const response = await simulation;
  expect(response.ok(), await response.text()).toBe(true);
  expect(response.request().postDataJSON()).toMatchObject({
    equations: ["dv/dt = -(v - E_L) / tau_m + I / C"],
    dt: 0.1,
    duration: 100,
    current: 10,
  });
  const result = await response.json() as SimulateResponse;
  expect(result.n_steps).toBe(1000);
  expect(result.spike_count).toBeGreaterThan(0);
  await expect(page.getByRole("img", { name: /^Trace of v over 100 ms / })).toBeVisible();
  const after = await measure();
  await info.attach("template-layout", { body: JSON.stringify({ before, after }), contentType: "application/json" });
  for (const geometry of [before, after]) {
    expect(geometry.pageWidth).toBe(320);
    expect(geometry.bodyWidth).toBe(320);
    expect(geometry.left).toBeGreaterThanOrEqual(0);
    expect(geometry.right).toBeLessThanOrEqual(320);
  }
  await expect(templates).toBeInViewport({ ratio: 1 });
  await minimumPointerBox(templates);
});

/**
 * Find the rectangle that a pointer can use after scrolling it into view.
 *
 * @param target - The element that receives or forwards pointer activation.
 * @returns Its tested viewport rectangle.
 */
async function minimumPointerBox(target: Locator) {
  await target.scrollIntoViewIfNeeded();
  const box = await target.boundingBox();
  if (box === null) throw new Error("Pointer target has no browser geometry");
  expect(box.width).toBeGreaterThanOrEqual(24);
  expect(box.height).toBeGreaterThanOrEqual(24);
  return box;
}

test("tour dots have room for a pointer at a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 540 });
  await page.goto("./");

  const tour = page.getByRole("dialog");
  await expect(tour).toHaveAccessibleName("Welcome to SC-NeuroCore Studio");
  const dots = tour.getByRole("button", { name: /^Go to step / });
  await expect(dots).toHaveCount(8);
  for (const dot of await dots.all()) {
    const box = await minimumPointerBox(dot);
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(320);
  }
  await dots.nth(1).click({ position: { x: 3, y: 20 } });
  await expect(tour).toHaveAccessibleName("Model Browser");
  await expect(dots.nth(1)).toHaveAttribute("aria-current", "step");
  await expect(dots.first()).not.toHaveAttribute("aria-current", "step");

  const spaced = await scanAccessibility(page, "narrow-tour");
  expect(spaced.findings.map(([, rule]) => rule)).not.toContain("target-size");
  await page.addStyleTag({ content: ".tour-step { inline-size: 8px; block-size: 8px; }" });
  const crowded = await scanAccessibility(page, "narrow-tour");
  expect(crowded.findings.map(([, rule]) => rule)).toContain("target-size");
});

test("the source links in the model list have room for a pointer", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  // The scan of the workbench sees only the rows on view, so the size is asked of every link here.
  const links = page.getByRole("listitem").getByRole("link", { name: / source\)$/ });
  const sizes = await links.evaluateAll((elements) => elements.map((element) => {
    const { width, height } = element.getBoundingClientRect();
    return { link: element.getAttribute("aria-label"), width, height };
  }));
  expect(sizes.length).toBeGreaterThan(100);
  expect(sizes.filter(({ width, height }) => width < 24 || height < 24)).toEqual([]);
});

test("the filters above the model list have room for a pointer", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  // The scan of the workbench does not scroll the side panel, so the filters are brought on view and asked here.
  const groups = page.getByRole("group", { name: /^Filter by / });
  await expect(groups).toHaveCount(3);
  for (const group of await groups.all()) {
    const filters = await group.getByRole("button").all();
    expect(filters.length).toBeGreaterThan(1);
    for (const filter of filters) await minimumPointerBox(filter);
  }
  /** The filters that the scan calls too small for a pointer. */
  const tooSmall = async () => {
    const found = (await scanAccessibility(page, "model:trace")).findings.filter(([, rule]) => rule === "target-size");
    const targets = found.map(([, , target]) => (JSON.parse(target) as string[]).join(" "));
    return page.evaluate((selectors) => selectors.filter((selector) =>
      document.querySelector(selector)?.closest('[role="group"][aria-label^="Filter by "]')), targets);
  };
  expect(await tooSmall()).toEqual([]);
  const former = await page.addStyleTag({ content: '[aria-label^="Filter by "] button { min-height: 0 !important; }' });
  expect(await tooSmall()).not.toEqual([]);
  await former.evaluate((style) => { (style as HTMLStyleElement).remove(); });
  const proven = page.getByRole("button", { name: "S5 proven", exact: true });
  const { height } = await minimumPointerBox(proven);
  await proven.click({ position: { x: 2, y: height - 2 } });
  await expect(proven).toHaveAttribute("aria-pressed", "true");
});

test("workbench preset, model and delay controls respond through their pointer targets", async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto("./");
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  // The first model of both lists is the open one: the comparison begins with it, the overlay with none.
  for (const { name, checked } of [
    { name: "Models to overlay", checked: false }, { name: "Models to compare side by side", checked: true },
  ]) {
    const group = page.getByRole("group", { name, exact: true });
    const checkbox = group.getByRole("checkbox").first();
    const row = group.locator("label").first();
    await expect(checkbox).toBeChecked({ checked });
    await minimumPointerBox(row);
    await row.click({ position: { x: 6, y: 21 } });
    await expect(checkbox).toBeChecked({ checked: !checked });
    await row.click({ position: { x: 6, y: 21 } });
    await expect(checkbox).toBeChecked({ checked });
  }

  await page.getByRole("tab", { name: /delays/i }).click();
  await expect(page.getByText(/^output = /)).toBeVisible();
  const centre = page.getByRole("slider", { name: /^centre \(delay\)/ });
  const box = await minimumPointerBox(centre);
  await minimumPointerBox(page.getByRole("slider", { name: /^sigma \(half-width\)/ }));
  await minimumPointerBox(page.getByRole("slider", { name: /^delay taps/ }));
  const changed = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/dcls/evaluate"
      && response.request().method() === "POST");
  await centre.click({ position: { x: box.width * 0.65, y: 20 } });
  const evaluation = await changed;
  expect(evaluation.ok(), await evaluation.text()).toBe(true);
  const kernel: unknown = evaluation.request().postDataJSON();
  expect(kernel).toMatchObject({ centre_q88: expect.any(Number) });
  expect(kernel).not.toMatchObject({ centre_q88: 768 });

  const preset = page.getByRole("button", { name: "Load experiment Threshold Behaviour", exact: true });
  await minimumPointerBox(preset);
  const loaded = page.waitForResponse((response) =>
    new URL(response.url()).pathname.startsWith("/api/presets/") && response.ok());
  await preset.click({ position: { x: 10, y: 21 } });
  const selection: unknown = await (await loaded).json();
  expect(selection).toMatchObject({ title: "Threshold Behaviour" });
});

test("the scanner catches an unnamed control", async ({ page }) => {
  await page.setContent('<!doctype html><html lang="en"><head><title>Scanner control</title></head><body><button id="unnamed" type="button"></button></body></html>');
  expect((await scanAccessibility(page, "control")).findings).toContainEqual(["control", "button-name", '["#unnamed"]']);
});
