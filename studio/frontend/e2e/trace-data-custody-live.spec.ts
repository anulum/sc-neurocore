// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Long trace custody through the real browser workbench

/** Real catalogue data through display reduction, interaction and downloads. */

import { readFileSync } from "node:fs";
import { expect, test, type Locator, type Page } from "@playwright/test";
import type { CompareResponse, SimulateResponse } from "../src/api/types";
import { parseStudioJson } from "../src/studioJson";
import { checkTraceViewport } from "./traceViewport";

/**
 * Download an export through its actual toolbar action.
 *
 * @param page - The researcher's browser.
 * @param name - The export action.
 * @returns The downloaded UTF-8 content.
 */
async function downloadText(page: Page, name: "JSON" | "CSV" | "SVG"): Promise<string> {
  const downloading = page.waitForEvent("download");
  await page.getByRole("button", { name, exact: true }).click();
  const file = await downloading;
  expect(await file.failure()).toBeNull();
  return readFileSync(await file.path(), "utf8");
}

test("a long trace retains raw sample custody through reduction, pointer interaction and exports", { tag: "@installed-journey:trace-reduction" }, async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  await page.goto("./");
  await page.getByPlaceholder("Search models...").fill("AdExNeuron");
  const detail = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/AdExNeuron" && response.ok());
  await page.getByTestId("model-contract-AdExNeuron").locator("..").click();
  await detail;
  await expect(page.getByTestId("slider-tau_w")).toBeVisible();
  await page.getByTestId("slider-dt").fill("0.1");
  await page.getByTestId("protocol-select").selectOption("sine");
  await page.getByTestId("slider-f (Hz)").fill("37");
  const simulated = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/models/simulate" || !response.ok()) return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.model_name === "AdExNeuron" && input.duration === 2000 && input.dt === 0.1
      && input.protocol === "sine" && input.frequency_hz === 37;
  });
  await page.getByTestId("slider-T (ms)").fill("2000");
  const result = parseStudioJson(await (await simulated).text()) as SimulateResponse;
  const raw = result.raw;
  const display = result.display;
  if (!raw?.included || raw.states === undefined || raw.drive === undefined || display === undefined) {
    throw new Error("The supported long run did not retain its raw traces and display index");
  }
  const states = raw.states;
  const drive = raw.drive;
  const names = Object.keys(states);
  expect(result.n_steps).toBe(20_000);
  expect(raw.n_steps).toBe(result.n_steps);
  expect(display.method).toBe("bucket-extrema");
  expect(display.point_count).toBeLessThan(result.n_steps);
  expect(display.point_count).toBeLessThanOrEqual(display.max_points);
  expect(display.sample_index).toHaveLength(display.point_count);
  expect(display.sample_index[0]).toBe(0);
  expect(display.sample_index.at(-1)).toBe(result.n_steps - 1);
  expect(result.time).toEqual(display.sample_index.map((step) => (step + 1) * result.dt));
  expect(drive).toHaveLength(result.n_steps);
  expect(result.current_trace).toEqual(display.sample_index.map((step) => drive[step]));
  for (const name of names) {
    const values = states[name];
    if (values === undefined) throw new Error(`Missing raw state ${name}`);
    expect(values).toHaveLength(result.n_steps);
    expect(result.states[name]).toEqual(display.sample_index.map((step) => values[step]));
  }

  const plot = page.getByRole("img", { name: /^Trace of / });
  await expect(plot).toHaveAccessibleName(/20000 steps/);
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  const table = page.getByRole("table", { name: /^Trace data: / });
  for (const name of names) {
    const values = states[name];
    if (values === undefined) throw new Error(`Missing raw state ${name}`);
    const minimum = values.reduce((a, b) => Math.min(a, b));
    const maximum = values.reduce((a, b) => Math.max(a, b));
    const final = values.at(-1);
    if (final === undefined) throw new Error(`Empty raw state ${name}`);
    const row = table.getByRole("rowheader", { name, exact: true }).locator("..");
    expect(await row.getByRole("cell").allTextContents()).toEqual([
      String(display.point_count), ...[minimum, maximum, final].map((value) => Number(value.toPrecision(4)).toString()),
    ]);
  }
  await page.getByRole("button", { name: "Data table", exact: true }).click();

  const bounds = await plot.boundingBox();
  if (bounds === null) throw new Error("The long trace has no browser geometry");
  const width = bounds.width - 52 - 12;
  const x = bounds.x + 52 + width * 0.23;
  const y = bounds.y + 30;
  const tooltip = page.getByText(/^t=.* step=\d+ /);
  /** Read an actual cursor and bind its displayed time and values to the raw step. */
  const readCursor = async (): Promise<string> => {
    await expect(tooltip).toBeVisible();
    const text = await tooltip.innerText();
    const match = / step=(\d+) /.exec(text);
    if (match === null) throw new Error(`The trace cursor has no raw step: ${text}`);
    const step = Number(match[1]);
    const position = display.sample_index.indexOf(step);
    expect(position).toBeGreaterThanOrEqual(0);
    // A value of one or more has two decimals; a smaller one keeps three significant digits.
    expect(text).toBe(`t=${((step + 1) * result.dt).toFixed(1)} step=${step} ${names.map((name) => {
      const value = states[name]?.[step];
      if (value === undefined) throw new Error(`Missing ${name} at raw step ${step}`);
      return `${name}=${value === 0 || Math.abs(value) >= 1 ? value.toFixed(2) : String(Number(value.toPrecision(3)))}`;
    }).join(" ")}`);
    return text;
  };
  await page.mouse.move(x, y);
  const originalCursor = await readCursor();
  await page.mouse.move(Math.round(bounds.x + 52 + width * 0.75), y);
  const anchor = await readCursor();
  await page.mouse.wheel(0, -100);
  await expect(tooltip).toBeHidden();
  await page.mouse.move(Math.round(bounds.x + 52 + width * 0.75), y + 1);
  expect(await readCursor()).toBe(anchor);
  await page.mouse.move(x, y);
  await expect(tooltip).not.toHaveText(originalCursor);
  const zoomedCursor = await readCursor();
  await page.mouse.move(bounds.x + 52 + width * 0.6, y);
  await page.mouse.down();
  await page.mouse.move(bounds.x + 52 + width * 0.6 + 60, y);
  await page.mouse.up();
  await page.mouse.move(x, y);
  await expect(tooltip).not.toHaveText(zoomedCursor);
  await readCursor();
  await page.mouse.dblclick(x, y);
  await page.mouse.move(x + 1, y);
  await page.mouse.move(x, y);
  await expect(tooltip).toHaveText(originalCursor);

  expect(parseStudioJson(await downloadText(page, "JSON"))).toEqual(result);
  const [header, ...rows] = (await downloadText(page, "CSV")).split("\n");
  expect(header).toBe(["time", ...names, "current"].join(","));
  expect(rows).toHaveLength(result.n_steps);
  const numeric = rows.map((row) => row.split(",").map(Number));
  expect(numeric.every((row) => row.length === names.length + 2 && row.every(Number.isFinite))).toBe(true);
  expect(numeric.map((row) => row[0])).toEqual(Array.from({ length: result.n_steps }, (_, step) => (step + 1) * result.dt));
  for (const [column, name] of names.entries()) {
    expect(numeric.map((row) => row[column + 1])).toEqual(states[name]);
  }
  expect(numeric.map((row) => row.at(-1))).toEqual(drive);
});

test("omitted raw samples refuse CSV and STA, retain display documents, and recover after a shorter run", { tag: "@installed-journey:trace-omission-recovery" }, async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const name = `raw-custody-${Date.now()}`;
  const equations = Array.from({ length: 20 }, (_, index) => index === 0
    ? "dv0/dt = I - 2*v0 + v1"
    : index === 19 ? "dv19/dt = v18 - v19"
      : `dv${index}/dt = v${index - 1} - 2*v${index} + v${index + 1}`);
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: {
      sourceMode: "ode", equations, threshold: "v0 > 1", reset: "v0 = 0",
      odeParams: {}, odeInit: Object.fromEntries(equations.map((_, index) => [`v${index}`, 0])),
      dt: 0.01, duration: 1000, current: 10, protocol: "constant", frequencyHz: 10,
      seed: null, trial: "replay",
    } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const simulated = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/simulate" || !response.ok()) return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.duration === 1000 && input.dt === 0.01;
  });
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const result = parseStudioJson(await (await simulated).text()) as SimulateResponse;
  expect(result.n_steps).toBe(100_000);
  expect(Object.keys(result.states)).toHaveLength(20);
  expect(result.raw?.included).toBe(false);
  expect(result.time.length).toBeLessThan(result.n_steps);
  expect(result.spikes.length).toBeGreaterThan(3);
  const plot = page.getByRole("img", { name: /^Trace of / });
  await expect(plot).toHaveAccessibleName(/100000 steps/);

  const downloads: string[] = [];
  page.on("download", (file) => { downloads.push(file.suggestedFilename()); });
  const csv = page.getByRole("button", { name: "CSV", exact: true });
  const note = page.getByRole("status").filter({ hasText: "CSV needs full-resolution samples" });
  await expect(note).toBeVisible();
  await expect(csv).toHaveAccessibleDescription(/CSV needs full-resolution samples/);
  await expect(csv).toBeEnabled();
  await csv.click();
  await expect(page.getByRole("alert").filter({ hasText: "CSV export requires full-resolution traces." })).toBeVisible();
  const reason = result.raw?.reason;
  if (reason === undefined) throw new Error("The public raw omission must explain how to reduce the run");
  await expect(page.getByRole("alert").filter({ hasText: reason })).toBeVisible();
  await page.getByRole("button", { name: "Compute STA", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Spike-triggered average requires full-resolution traces." })).toBeVisible();
  await expect(page.getByRole("tab", { name: "Trace", exact: true })).toHaveAttribute("aria-selected", "true");
  expect(parseStudioJson(await downloadText(page, "JSON"))).toEqual(result);
  const svg = await downloadText(page, "SVG");
  const { markers, traces, labels } = await page.evaluate(document => {
    const plot = new DOMParser().parseFromString(document, "image/svg+xml");
    return {
      markers: Array.from(plot.querySelectorAll('line[stroke="#ff5252"]'), line => line.getAttribute("x1")),
      traces: Array.from(plot.querySelectorAll("polyline"), line => ({
        count: line.points.length, first: line.points[0]?.x, last: line.points[line.points.length - 1]?.x,
      })),
      labels: Array.from(plot.querySelectorAll('text[font-size="10"]'), label => ({
        name: label.textContent, x: Number(label.getAttribute("x")), y: Number(label.getAttribute("y")),
      })),
    };
  }, svg);
  expect(traces).toHaveLength(20);
  for (const trace of traces) {
    expect(trace.count).toBeLessThanOrEqual(2000);
    expect(trace.first).toBe(60);
    expect(trace.last).toBe(780);
  }
  expect(labels.map(label => label.name)).toEqual(Object.keys(result.states));
  expect(labels.every(label => label.x < 780 && label.y >= -42 && label.y < 20)).toBe(true);
  expect(svg).toContain(">State value</text>");
  const expectedTimes = result.spikes.map(step => (step + 1) * result.dt);
  expect(result.raw?.spike_times_ms).toEqual(expectedTimes);
  const places = expectedTimes.map(time => 60 + 720 * (time - result.dt) / ((result.n_steps - 1) * result.dt));
  // The spikes of one column of the picture share the mark of the first.
  const marked = places.filter((x, index) => index === 0 || Math.floor(x) !== Math.floor(places[index - 1] ?? 0));
  expect(marked.length).toBeLessThan(places.length);
  expect(svg).toContain(`>${String(places.length)} spikes, ${String(marked.length)} marks</text>`);
  expect(markers).toEqual(marked.map(x => x.toFixed(1)));
  expect(downloads).toHaveLength(2);
  expect(downloads.some((filename) => filename.endsWith(".csv"))).toBe(false);

  const shortened = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== "/api/simulate" || !response.ok()) return false;
    const input = response.request().postDataJSON() as Record<string, unknown>;
    return input.duration === 100 && input.dt === 0.01;
  });
  await page.getByTestId("slider-T (ms)").fill("100");
  const complete = parseStudioJson(await (await shortened).text()) as SimulateResponse;
  expect(complete.n_steps).toBe(10_000);
  expect(complete.raw?.included).toBe(true);
  await expect(plot).toHaveAccessibleName(/10000 steps/);
  await expect(note).toHaveCount(0);
  await expect(csv).not.toHaveAccessibleDescription(/full-resolution samples/);
  await expect(page.getByRole("alert").filter({ hasText: "requires full-resolution traces." })).toHaveCount(0);
  const [header, ...rows] = (await downloadText(page, "CSV")).split("\n");
  expect(header).toBe(["time", ...Object.keys(complete.raw?.states ?? {}), "current"].join(","));
  expect(rows).toHaveLength(complete.n_steps);
  await page.getByRole("button", { name: "Compute STA", exact: true }).click();
  await expect(page.getByRole("tab", { name: "STA", exact: true })).toHaveAttribute("aria-selected", "true");
});

test("downloaded CSV preserves every voltage and timestamp in the trace overlay", { tag: "@installed-journey:csv-overlay" }, async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  const name = `fine-trace-${String(Date.now())}`;
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: {
      sourceMode: "ode", equations: ["du/dt = 1", "dv/dt = I"], threshold: "", reset: "",
      odeParams: {}, odeInit: { u: 0, v: -9e-13 }, dt: 0.00001, duration: 0.0002,
      current: 1.2e-8, protocol: "constant", frequencyHz: 10, seed: null, trial: "replay",
    } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  // Restore the saved inputs before deriving the independent CSV expectations.
  const openProject = page.getByRole("button", { name: `Open project ${name} r1`, exact: true });
  const restoreProject = page.getByRole("button", { name: `Restore ${name}, deleted ` });
  await expect(openProject).toBeVisible();
  await page.getByRole("button", { name: `Delete project ${name}`, exact: true }).press("Enter");
  await expect(openProject).toHaveCount(0);
  await expect(restoreProject).toBeVisible();
  await page.reload();
  await page.getByRole("button", { name: "Show deleted projects", exact: true }).press("Enter");
  await restoreProject.press("Enter");
  await expect(restoreProject).toHaveCount(0);
  await expect(openProject).toBeVisible();
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate" && response.ok());
  await openProject.press("Enter");
  const result = await (await simulated).json() as SimulateResponse;
  const voltage = result.raw?.states?.v;
  const second = result.raw?.states?.u;
  const drive = result.raw?.drive;
  if (voltage === undefined || second === undefined || drive === undefined) {
    throw new Error("The equation run has no full-resolution trace");
  }
  const time = voltage.map((_, step) => (step + 1) * result.dt);
  expect(result.n_steps).toBe(20);
  expect(voltage.some((value) => value < 0)).toBe(true);
  expect(voltage.some((value) => value > 0)).toBe(true);
  const csv = await downloadText(page, "CSV");
  const [header, ...rows] = csv.split("\n");
  const names = Object.keys(result.raw?.states ?? {});
  expect(header).toBe(["time", ...names, "current"].join(","));
  const numeric = rows.map((row) => row.split(",").map(Number));
  expect(numeric.map((row) => row[0])).toEqual(time);
  expect(numeric.map((row) => row[names.indexOf("v") + 1])).toEqual(voltage);
  expect(numeric.map((row) => row[names.indexOf("u") + 1])).toEqual(second);
  expect(numeric.map((row) => row.at(-1))).toEqual(drive);

  const submission = async (text: string): Promise<void> => {
    await page.getByRole("button", { name: "Import trace", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Import trace" });
    await dialog.getByRole("textbox").fill(text);
    await dialog.getByRole("button", { name: "Import", exact: true }).click();
  };

  const importReadback = async (text: string, expectedV: number[], expectedT: number[]): Promise<unknown> => {
    const response = page.waitForResponse((candidate) => new URL(candidate.url()).pathname === "/api/import-trace");
    await submission(text);
    const reply = await response;
    expect(reply.ok(), await reply.text()).toBe(true);
    const imported: unknown = await reply.json();
    expect(imported).toMatchObject({ time: expectedT, voltage: expectedV });
    return imported;
  };
  await importReadback(csv, voltage, time);
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();

  const irregular = voltage.map((_, index) => -1 + index * index / 10);
  const external = ["voltage_mv,time_ms", ...voltage.map((value, index) =>
    `${String(value)},${String(irregular[index])}`,
  )].join("\n");
  await importReadback(external, voltage, irregular);
  await importReadback(voltage.join("\n"), voltage, voltage.map((_, index) => index * result.dt));

  // Nine resting samples followed by one spike have a population deviation of 18.
  const measured = [-60, -60, -60, -60, -60, -60, -60, -60, -60, 0];
  const comparison = await importReadback(measured.join("\n"), measured, measured.map((_, i) => i * result.dt));
  expect(comparison).toMatchObject({
    spikes: [8], spike_count: 1,
    stats: { mean: -54, std: 18, min: -60, max: 0, threshold_estimate: -18 },
  });

  let sent = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/import-trace") sent += 1;
  });
  await submission("time,v,voltage,current\n0,1,2,3");
  await expect(page.getByRole("alert").filter({ hasText: "exactly one voltage column" })).toBeVisible();
  expect(sent).toBe(0);
  await importReadback(external, voltage, irregular);
  await expect(page.getByRole("alert").filter({ hasText: "exactly one voltage column" })).toHaveCount(0);
  expect(await downloadText(page, "CSV")).toBe(csv);

  const field = page.waitForResponse(response => new URL(response.url()).pathname === "/api/nullclines");
  await page.getByRole("button", { name: "Nullclines", exact: true }).click();
  const reply = await field;
  expect(reply.ok(), await reply.text()).toBe(true);
  expect(await reply.json()).toMatchObject({
    var_names: ["u", "v"], nullcline_0: { points: [] }, nullcline_1: { points: [] },
  });
  await expect(page.getByRole("img", { name: /^Phase portrait of v against u:.*u-nullcline 0 points, v-nullcline 0 points/ })).toBeVisible();
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  await expect(page.getByRole("table", { name: /Phase portrait/ }).locator("tbody tr > :first-child")).toHaveText(["u", "v"]);

  // Local snapshots keep the experiment, but have no server revision or receipt.
  await page.getByLabel("Save session", { exact: true }).click();
  const local = page.getByRole("dialog", { name: "Save session" });
  await local.getByLabel("Session name").fill(name);
  await local.getByRole("button", { name: "Save", exact: true }).click();
  await page.reload();
  const openLocal = page.getByRole("button", { name: `Open session ${name}`, exact: true });
  await expect(openLocal).toBeVisible();
  await page.getByLabel("Save project", { exact: true }).click();
  const server = page.getByRole("dialog", { name: "Save project" });
  await server.getByLabel("Project name").fill(name + "-other");
  await server.getByRole("button", { name: "Save", exact: true }).click();
  const receipt = page.getByLabel(`Export ${name}-other project evidence bundle`, { exact: true });
  await expect(receipt).toBeVisible();
  const rerun = page.waitForResponse(response =>
    new URL(response.url()).pathname === "/api/simulate" && response.ok());
  await openLocal.press("Enter");
  await expect(receipt).toHaveCount(0);
  expect(await (await rerun).json()).toMatchObject({ raw: { states: { u: second, v: voltage } } });
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  expect(await downloadText(page, "CSV")).toBe(csv);
  await page.getByLabel(`Delete session ${name}`, { exact: true }).press("Enter");
  await expect(openLocal).toHaveCount(0);
  await page.reload();
  await expect(page.getByLabel("Save session", { exact: true })).toBeVisible();
  await expect(openLocal).toHaveCount(0);
});

test("A/B comparison replays the saved seed and applies the configured sine to both sides", { tag: "@installed-journey:trace-seed-and-drive" }, async ({ page }) => {
  await page.addInitScript(() => { localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  const name = `seeded-comparison-${String(Date.now())}`;
  const saved = await page.request.post("/api/project/save", {
    headers: { "Sec-Fetch-Site": "none" },
    data: { name, state: {
      sourceMode: "ode", equations: ["dv/dt = -v + I + xi"], threshold: "", reset: "",
      odeParams: {}, odeInit: { v: 0.5 }, dt: 0.1, duration: 80, current: 20, protocol: "sine",
      frequencyHz: 37, seed: 71, trial: "replay",
    } },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await page.goto("./");
  await page.getByRole("button", { name: "Refresh projects", exact: true }).click();
  const original = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/simulate" && response.ok() &&
    (response.request().postDataJSON() as { seed?: number }).seed === 71);
  await page.getByRole("button", { name: `Open project ${name} r1`, exact: true }).click();
  const run = parseStudioJson(await (await original).text()) as SimulateResponse;
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  await page.getByRole("combobox", { name: "Model B", exact: true }).selectOption("AdExNeuron");
  const comparison = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/compare");
  await page.getByRole("button", { name: "Run A/B", exact: true }).click();
  const reply = await comparison;
  expect(reply.ok(), await reply.text()).toBe(true);
  const compared = parseStudioJson(await reply.text()) as CompareResponse;
  expect(compared.a.experiment?.randomness.seed).toBe(71);
  expect(compared.a.experiment?.experiment_sha256).toBe(run.experiment?.experiment_sha256);
  expect(compared.a.raw).toEqual(run.raw);
  const expectedDrive = (dt: number): number => 20 * Math.sin(2 * Math.PI * 37 * dt / 1000);
  for (const side of [compared.a, compared.b]) {
    expect(side.experiment?.protocol).toMatchObject({ kind: "sine", frequency_hz: 37 });
    expect(side.raw?.drive?.[1]).toBeCloseTo(expectedDrive(side.dt), 11);
  }
  await expect(page.getByRole("img", { name: /^A\/B comparison\./ })).toBeVisible();
  await page.getByRole("button", { name: "Data table", exact: true }).click();
  await expect(page.getByRole("table", { name: "A/B comparison", exact: true })).toContainText("AdExNeuron");
});

test("nothing stands over the plot but the reading at the pointer, which stays on it", { tag: "@installed-journey:trace-pointer" }, async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
  await page.goto("./");
  await simulated;
  const plot = page.getByRole("img", { name: /^Trace of / });
  await expect(plot).toBeVisible();
  /** The room an element takes on the page. */
  const room = async (element: Locator) => {
    const box = await element.boundingBox();
    if (box === null) throw new Error("The element has no browser geometry");
    return { left: box.x, right: box.x + box.width, top: box.y, bottom: box.y + box.height };
  };

  for (const width of [1280, 1000]) {
    await page.setViewportSize({ width, height: 720 });
    const canvas = await room(plot);
    // The canvas is as large as its panel, and what says which run it is stands above it.
    for (const beside of [page.getByText("class simulation", { exact: true }), page.getByRole("button", { name: "Data table", exact: true })]) {
      await expect(beside).toBeVisible();
      expect((await room(beside)).bottom).toBeLessThanOrEqual(canvas.top);
    }
    for (const [across, down] of [[0.02, 0.03], [0.98, 0.03], [0.98, 0.97], [0.02, 0.97], [0.5, 0.5]] as const) {
      await page.mouse.move(canvas.left + 52 + (canvas.right - canvas.left - 64) * across, canvas.top + (canvas.bottom - canvas.top) * down);
      const reading = await room(page.getByText(/^t=.* step=\d+ /));
      expect([reading.left >= canvas.left, reading.right <= canvas.right, reading.top >= canvas.top, reading.bottom <= canvas.bottom])
        .toEqual([true, true, true, true]);
    }
  }
});

test("the plot fills its panel when a notice above the workspace comes and goes", { tag: "@installed-journey:trace-panel-resize" }, async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
  await page.goto("./#model=PoissonNeuron");
  await simulated;
  await expect(page.getByRole("img", { name: /^Trace of / })).toBeVisible();
  const plot = page.getByRole("tabpanel").locator("canvas");
  /** The heights of the drawing and of its panel, in whole pixels of the page. */
  const heights = () => plot.evaluate((canvas) => {
    const panel = canvas.parentElement;
    if (panel === null) throw new Error("The plot has no panel");
    return [Math.floor(canvas.getBoundingClientRect().height), Math.floor(panel.getBoundingClientRect().height)] as const;
  });
  const [, alone] = await heights();
  expect(await heights()).toEqual([alone, alone]);

  // The service refuses a seed the model does not take, and its reason stands above the workspace.
  await page.getByRole("textbox", { name: "seed", exact: true }).fill("65536");
  const refusal = page.getByRole("alert").filter({ hasText: "accepts a seed in [0, 65535]" });
  await expect(refusal).toBeVisible();
  // The trace is not that of the seed on the page any more, and what the page says about it takes its place first.
  await expect(page.getByTestId("outdated-result")).toContainText("Computed with other settings");
  const [, under] = await heights();
  expect(under).toBeLessThan(alone);
  await expect.poll(heights).toEqual([under, under]);

  await refusal.getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(refusal).not.toBeVisible();
  const [, after] = await heights();
  expect(after).toBeGreaterThan(under);
  await expect.poll(heights).toEqual([after, after]);
});

test("a zoomed trace and its spikes end at the edges of their panels", { tag: "@installed-journey:trace-zoom" }, async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.addInitScript(() => {
    window.localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  });
  const simulated = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/models/simulate" && response.ok());
  await page.goto("./");
  const result = parseStudioJson(await (await simulated).text()) as SimulateResponse;
  const plot = page.getByRole("img", { name: /^Trace of / });
  await expect(plot).toHaveAccessibleName(new RegExp(`${String(result.n_steps)} steps`));

  /** Count the pixels in the colours of the trace, its spikes and its drive: in the panels, and past them. */
  const coloured = () => plot.evaluate((canvas: HTMLCanvasElement) => {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("The trace has no drawing context");
    const ratio = canvas.width / canvas.clientWidth;
    const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const count = { inside: { trace: 0, spikes: 0, drive: 0 }, past: { trace: 0, spikes: 0, drive: 0 } };
    data.forEach((red, i) => {
      if (i % 4 !== 0) return;
      const x = ((i / 4) % canvas.width) / ratio;
      const green = data[i + 1] ?? 0, blue = data[i + 2] ?? 0;
      // A panel starts 52 pixels from the left and ends 12 from the right; two more are for its border.
      const where = x > 50 && x < canvas.clientWidth - 10 ? count.inside : count.past;
      if (blue - red > 80) where.trace++;
      if (red - blue > 15) {
        if (green - blue > 5) where.drive++;
        else where.spikes++;
      }
    });
    return count;
  });
  const none = { trace: 0, spikes: 0, drive: 0 };
  /** Whether the panels show all three. */
  const shown = ({ inside }: Awaited<ReturnType<typeof coloured>>) =>
    inside.trace > 500 && inside.spikes > 100 && inside.drive > 100;
  const whole = await coloured();
  expect(whole.past).toEqual(none);
  expect(shown(whole)).toBe(true);

  const bounds = await plot.boundingBox();
  if (bounds === null) throw new Error("The trace has no browser geometry");
  const spike = result.spikes[Math.floor(result.spikes.length / 2)];
  const [first, last] = [result.time[0], result.time.at(-1)];
  if (spike === undefined || first === undefined || last === undefined) throw new Error("The run has no spike to look for");
  const x = bounds.x + 52 + (bounds.width - 64) * (((spike + 1) * result.dt - first) / (last - first));
  const y = bounds.y + 60;
  await page.mouse.move(x, y);
  for (let turn = 0; turn < 4; turn++) await page.mouse.wheel(0, -100);
  await expect.poll(async () => (await coloured()).inside).not.toEqual(whole.inside);
  const zoomed = await coloured();
  expect(shown(zoomed)).toBe(true);
  expect(zoomed.past).toEqual(none);

  // The zoom keeps the time under the pointer. Drawn on past the panel, this spike would now stand
  // over the numbers of the vertical axis.
  await page.mouse.down();
  await page.mouse.move(bounds.x + 26, y);
  await page.mouse.up();
  await expect.poll(async () => (await coloured()).inside).not.toEqual(zoomed.inside);
  const panned = await coloured();
  expect(shown(panned)).toBe(true);
  expect(panned.past).toEqual(none);
  await checkTraceViewport(page);
  expect(errors).toEqual([]);
});
