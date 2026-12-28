// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the Studio promises beside a download and what the file holds
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "./App";
import { DataDownloads } from "./appChrome";
import type { SimulateResponse } from "./api/types";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";
import { useStudioStore } from "./stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { OUTDATED_EXPORT } from "./studioResultInputs";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = {
  url: window.location.href, headers: settings.requestHeaders,
  main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const get = useStudioStore.getState;
const initial = get();
const saved: { name: string; text: Promise<string> }[] = [];
let server: CandidateTestServer | undefined;
let host: HTMLDivElement;
let controls: HTMLElement;
let root: Root;

/**
 * Read the actual download before the page revokes its object URL.
 *
 * @param event - A click dispatched in the document.
 */
function readDownload(event: Event): void {
  const link = event.target;
  if (!(link instanceof HTMLAnchorElement) || !link.download) return;
  const file = resolveObjectURL(link.href);
  if (!file) throw new Error("The download link has no file.");
  saved.push({ name: link.download, text: file.text() });
}

/** Wait for a submitted edit and all the simulations it started. */
async function settled(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: hostTime(180_000) }).toBe(false);
  });
}

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // Keep the page open when this DOM follows a download link.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", readDownload, true);
}, hostTime(90_000));

beforeEach(() => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  saved.length = 0;
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});

/** Open the page and locate its file controls after the first live simulation. */
async function openStudio(): Promise<void> {
  act(() => { root.render(<App />); });
  await act(async () => {
    await expect.poll(() => get().result !== null && get().capabilities.length > 0, { timeout: hostTime(120_000) }).toBe(true);
  });
  await settled();
  expect(get().error).toBeNull();
  const group = host.querySelector<HTMLElement>('[aria-label="Import and export"]');
  if (!group) throw new Error("The Studio has no import and export controls.");
  controls = group;
}

afterEach(async () => {
  await settled();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  localStorage.removeItem("sc-studio-onboarding-dismissed");
  useStudioStore.setState(initial, true);
}, hostTime(210_000));

afterAll(async () => {
  document.removeEventListener("click", readDownload, true);
  settings.requestHeaders = original.headers;
  navigation.disableMainFrameNavigation = original.main;
  navigation.disableFallbackToSetURL = original.fallback;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
}, hostTime(60_000));

/**
 * Choose a model the page actually offers and wait for its simulation.
 *
 * @param name - The model's catalogue name.
 * @returns The completed run.
 */
async function openModel(name: string): Promise<SimulateResponse> {
  expect(get().models.map(model => model.name)).toContain(name);
  await act(async () => { await get().selectModel(name); });
  expect(get().error).toBeNull();
  const run = get().result;
  if (run?.model_name !== name) throw new Error("The requested run did not open.");
  expect(run.raw?.included).toBe(true);
  return run;
}

/**
 * Find a file control in the main toolbar.
 *
 * @param label - Its visible name.
 * @returns The button.
 */
function button(label: string): HTMLButtonElement {
  const buttons = controls.querySelectorAll("button");
  const found = Array.from(buttons).find(b => b.textContent === label);
  if (!found) throw new Error("Missing download button " + label);
  return found;
}

/**
 * Read the visible guidance that the two controls share.
 *
 * @returns The message beside the buttons, empty when there is no caveat.
 */
function guidance(): string {
  const note = controls.querySelector('[role="status"]');
  const text = note?.textContent.trim() ?? "";
  for (const label of ["CSV", "JSON"]) {
    const id = button(label).getAttribute("aria-describedby");
    if (text === "") expect(id).toBeNull();
    else {
      expect(id).toBeTruthy();
      expect(document.getElementById(id ?? "")).toBe(note);
      expect(note?.closest("[hidden], [aria-hidden=true]")).toBeNull();
    }
  }
  return text;
}

/**
 * Compare both downloads with the original raw samples, including the clock.
 *
 * @param run - The live simulation on the page.
 * @param columns - Scalar traces expected from this particular model.
 */
async function verifyFiles(run: SimulateResponse, columns: string[]): Promise<void> {
  const { raw, model_name: model } = run;
  if (!model || !raw?.states || !raw.drive) throw new Error("The run has no raw samples.");
  const { states, drive } = raw;
  expect(Object.keys(states)).toEqual(columns);
  expect(drive).toHaveLength(run.n_steps);
  const at = saved.length;
  act(() => { button("CSV").click(); button("JSON").click(); });
  const files = saved.slice(at);
  expect(files.map(file => file.name)).toEqual([`simulation_${model}.csv`, `simulation_${model}.json`]);
  const [csv, json] = await Promise.all(files.map(file => file.text));
  if (!csv || !json) throw new Error("A download is empty.");
  const [header, ...rows] = csv.trimEnd().split("\n");
  expect(header?.split(",")).toEqual(["time", ...columns, "current"]);
  expect(rows).toHaveLength(run.n_steps);
  const numbers = rows.map(row => row.split(",").map(cell => cell.trim() === "" ? Number.NaN : Number(cell)));
  expect(numbers).toEqual(drive.map((current, i) => [(i + 1) * run.dt, ...columns.map(key => states[key]?.[i]), current]));
  expect(JSON.parse(json)).toMatchObject({
    model_name: model, state_layout: run.state_layout, raw,
    initial_state: run.initial_state, final_state: run.final_state,
  });
}

it("explains a two-column download and clears that explanation on the next complete run", async () => {
  await openStudio();
  const adapter = await openModel("AstrocyteNeuron");
  expect(adapter.state_layout).toMatchObject({ complete: false, source: "undeclared", recorded: [] });
  expect(guidance()).toContain("CSV contains only time and input current");
  expect(guidance()).toContain("incomplete");
  expect(guidance()).toContain("JSON");
  expect(guidance()).not.toContain("_astro");
  await verifyFiles(adapter, []);

  const model = await openModel("AstrocyteModel");
  expect(model.state_layout?.complete).toBe(true);
  expect(guidance()).toBe("");
  await verifyFiles(model, ["ca", "h", "ip3"]);
  act(() => { get().setActiveTab("compare"); });
  expect(guidance()).toBe("");
  expect(button("CSV").title).toContain("not the result of this view");
  expect(button("JSON").title).toContain("not the result of this view");
}, hostTime(180_000));

it("keeps a recorded voltage available and ties the warning to the run that would download", async () => {
  await openStudio();
  const run = await openModel("SRM0Neuron");
  expect(run.state_layout).toMatchObject({ complete: false, recorded: ["v"] });
  const text = guidance();
  expect(text).toContain("incomplete");
  expect(text).toContain("recorded scalar");
  expect(text).toContain("JSON");
  expect(text).not.toContain("only time");
  await verifyFiles(run, ["v"]);
  act(() => { get().setActiveTab("freq"); });
  expect(button("CSV").title).toContain("frequency response");
  expect(guidance()).toBe("");
  act(() => { get().setActiveTab("compare"); });
  expect(button("CSV").title).toContain("current trace");
  expect(guidance()).toBe(`These controls refer to the run on the Trace tab. ${text}`);
  act(() => { get().setActiveTab("trace"); });
  expect(guidance()).toBe(text);

  act(() => { get().setCurrent(get().current + 1); });
  expect(button("CSV").title).toBe(OUTDATED_EXPORT);
  expect(guidance()).toBe("");
  act(() => { button("JSON").click(); button("CSV").click(); });
  expect(saved).toHaveLength(2);
  await settled();
  const next = get().result;
  if (!next || next === run) throw new Error("The edit did not produce another trace.");
  expect(next.raw?.drive).not.toEqual(run.raw?.drive);
  expect(guidance()).toBe(text);
  await verifyFiles(next, ["v"]);
}, hostTime(210_000));

it("points to the vector in JSON without calling a fully recorded field incomplete", async () => {
  await openStudio();
  const field = await openModel("AmariNeuralField");
  expect(field.state_layout?.complete).toBe(true);
  expect(field.raw?.vector_states?.u).toHaveLength(field.n_steps);
  expect(field.raw?.vector_states?.u?.[0]).toHaveLength(64);
  expect(guidance()).toContain("vector");
  expect(guidance()).toContain("JSON");
  expect(guidance()).not.toContain("incomplete");
  await verifyFiles(field, []);
}, hostTime(180_000));

it("identifies a field kept only at the start and end even though the current is complete", async () => {
  await openStudio();
  await openModel("AmariNeuralField");
  // Forty thousand steps at 64 sites exceed the per-vector budget. The drive still fits.
  act(() => {
    get().setDt(0.05);
    get().setDuration(2000);
  });
  await settled();
  expect(get().error).toBeNull();
  const run = get().result;
  if (!run?.raw?.included) throw new Error("The service did not record the drive.");
  expect(run.n_steps).toBe(40_000);
  expect(run.n_steps * 64).toBeGreaterThan(run.raw.element_budget);
  expect(run.raw.vector_snapshots_only).toEqual(["u"]);
  expect(run.raw.vector_states).toEqual({});
  expect(run.initial_state?.u).toHaveLength(64);
  expect(run.final_state?.u).toHaveLength(64);
  expect(run.final_state?.u).not.toEqual(run.initial_state?.u);
  expect(run.state_layout?.complete).toBe(false);
  expect(guidance()).toContain("only time and input current");
  expect(guidance()).toContain("initial and final snapshots");
  expect(guidance()).not.toContain("Download JSON to keep the vector traces");
  await verifyFiles(run, []);
}, hostTime(240_000));

it("explains why CSV is unavailable before a click when only the display samples arrived", async () => {
  // Twenty variables over 100,000 steps exceed the raw sample budget of the running service.
  const extra = Array.from({ length: 19 }, (_, index) => `x${String(index)}`);
  act(() => {
    get().setSourceMode("ode");
    get().setEquations([...initial.equations, ...extra.map(name => `d${name}/dt = -${name} / tau_m`)]);
    for (const name of extra) get().setOdeInit(name, 1);
    get().setDuration(10_000);
    get().setDt(0.1);
  });
  await settled();
  const run = get().result;
  expect(get().error).toBeNull();
  expect(run?.raw?.included).toBe(false);
  expect(run?.time.length).toBeGreaterThan(0);
  // Exercise the data buttons with the actual service response and store downloads.
  // The equation editor needs a browser to run its scripts.
  controls = host;
  act(() => {
    root.render(<DataDownloads run={run} disabled={run === null} showTraceSource={false}
      saveJson={get().exportData} saveCsv={get().exportCSV}
      jsonTitle="Download the current run as JSON" csvTitle="Download the current trace as CSV" />);
  });
  expect(guidance()).toContain("full-resolution");
  const reason = run?.raw?.reason;
  if (!reason) throw new Error("The run did not explain why full-resolution data was omitted.");
  expect(button("CSV").disabled).toBe(false);
  expect(button("CSV").title).toBe(reason);
  act(() => { button("CSV").click(); });
  expect(get().error).toBe(`CSV export requires full-resolution traces. ${reason}`);
  expect(saved).toHaveLength(0);
  expect(button("JSON").disabled).toBe(false);
  act(() => { button("JSON").click(); });
  expect(saved).toHaveLength(1);
  const file = saved[0];
  if (!file) throw new Error("No JSON download arrived.");
  expect(file.name).toMatch(/\.json$/);
  expect(JSON.parse(await file.text)).toMatchObject({ raw: { included: false, reason } });
}, hostTime(360_000));
