// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Trace actions through the actual public Studio store, against the live service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { describeSta } from "../viewDescriptions";
import { useStudioStore } from "./studio";

// The spike-triggered average's own arithmetic is the pure test of studioSTAResultState (studioAnalysisState.test.ts,
// ruling Q5); here real traces go through the store.

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** A catalogue model whose live run spikes often. */
const MODEL = "SCLapicqueLIFNeuron";
let server: CandidateTestServer | undefined;

/** One file the page saved through a download link, with its bytes read while the link was live. */
interface SavedFile { name: string; type: string; text: Promise<string> }
const saved: SavedFile[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  saved.push({ name: anchor.download, type: payload?.type ?? "", text: payload === undefined ? Promise.resolve("") : payload.text() });
};

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
}, 120_000);

beforeEach(() => {
  saved.length = 0;
});

afterEach(async () => {
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  settings.requestHeaders = original.headers;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
});

/** Let a run that a change scheduled start, then wait until the Studio is idle again. */
async function settle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 120_000, interval: 50 }).toBe(false);
}

/** Open the ODE editor and let its live run finish. */
async function odeRun(): Promise<void> {
  get().setSourceMode("ode");
  await settle();
  if (get().result === null) throw new Error(`The live ODE run gave no result: ${String(get().error)}`);
}

it("refuses CSV and STA for a run whose raw trace the service left out, without a download", async () => {
  // Twenty state variables over 100 000 steps pass the service's raw-trace budget, so it sends only the summary.
  get().setSourceMode("ode");
  const extra = Array.from({ length: 19 }, (_, index) => `x${String(index)}`);
  get().setEquations([...initial.equations, ...extra.map((name) => `d${name}/dt = -${name} / tau_m`)]);
  for (const name of extra) get().setOdeInit(name, 1);
  get().setDuration(10_000);
  get().setDt(0.1);
  await settle();
  expect(get().result?.raw?.included).toBe(false);
  get().exportCSV();
  expect(get().error).toContain("CSV export requires full-resolution traces.");
  get().computeSTA();
  expect(get().error).toContain("Spike-triggered average requires full-resolution traces.");
  expect(get().activeTab).toBe("trace");
  expect(get().staResult).toBeNull();
  expect(saved).toStrictEqual([]);
}, 180_000);

it("saves a complete trace as CSV, JSON and SVG, and averages it around its spikes", async () => {
  await odeRun();
  const result = get().result;
  if (result === null) throw new Error("No live result.");
  get().exportCSV();
  get().exportData();
  get().exportSVG();
  expect(saved).toHaveLength(3);
  const [csv, json, svg] = await Promise.all(saved.map((file) => file.text));
  expect(csv?.trim().split("\n")).toHaveLength(result.n_steps + 1);
  expect(json).toContain(`"n_steps": ${String(result.n_steps)}`);
  expect(svg).toContain("<svg");
  await get().selectModel(MODEL);
  await settle();
  expect(get().result?.spike_count).toBeGreaterThanOrEqual(3);
  get().computeSTA();
  const sta = get().staResult;
  if (sta === null) throw new Error(`No average: ${String(get().error)}`);
  expect(sta.n_spikes).toBeGreaterThanOrEqual(3);
  expect(sta.average).toHaveLength(sta.time_ms.length);
  expect(sta.time_ms).toContain(0);
  expect(get().activeTab).toBe("sta");
  expect(get().error).toBeNull();
}, 180_000);

it("does nothing for an empty result, nor averages a run with too few spikes", async () => {
  get().exportData();
  get().exportCSV();
  get().exportSVG();
  get().computeSTA();
  expect(saved).toStrictEqual([]);
  get().setSourceMode("ode");
  get().setCurrent(0);
  await settle();
  expect(get().result?.spike_count).toBe(0);
  get().computeSTA();
  expect(get().staResult).toBeNull();
  expect(get().activeTab).toBe("trace");
  expect(get().error).toBe(
    "A spike-triggered average needs 2 spikes whose window of ±10 ms lies inside the run. Spikes of this run with such a window: 0 of 0.");
}, 180_000);

it("keeps the average of a run near the largest number finite, on the service's own trace", async () => {
  get().setSourceMode("ode");
  get().setEquations(["dv/dt = 0.0*v"]);
  get().setThreshold("v > 0");
  get().setReset("v = 1e308");
  get().setOdeInit("v", 1e308);
  get().setDt(1);
  get().setDuration(60);
  await settle();
  const result = get().result;
  expect(get().error).toBeNull();
  expect(result?.spike_count).toBeGreaterThanOrEqual(3);
  get().computeSTA();
  const average = get().staResult;
  if (average === null) throw new Error("Expected an average");
  expect(average.average.every((value) => value === 1e308)).toBe(true);
  expect(describeSta(average).sentence).toContain("from 1e+308 to 1e+308");
}, 180_000);

it("averages a run that is shorter than the usual window over a quarter of it on each side, and says so", async () => {
  // At dt 0.1 the usual window takes 100 steps on either side; a strong current fires often in 150 steps.
  get().setSourceMode("ode");
  get().setCurrent(100);
  get().setDuration(15);
  await settle();
  const result = get().result;
  expect(result?.n_steps).toBeLessThan(200);
  expect(result?.spike_count).toBeGreaterThanOrEqual(3);
  get().computeSTA();
  const average = get().staResult;
  if (average === null || result === null) throw new Error("Expected an average");
  const steps = Math.floor(result.n_steps / 4), { spikes } = result;
  expect(average.time_ms).toHaveLength(2 * steps);
  expect(average.half_window_ms).toBeCloseTo(steps * result.dt, 9);
  const whole = spikes.filter((spike) => spike >= steps && spike + steps <= result.n_steps).length;
  expect(whole).toBeGreaterThanOrEqual(2);
  expect([average.n_spikes, average.left_out]).toEqual([whole, spikes.length - whole]);
  expect(describeSta(average).sentence).toContain(`around ${String(whole)} of ${String(spikes.length)} spikes, window ±3.7 ms instead of ±10 ms, from -3.7 to 3.6 ms`);
}, 180_000);

it("exports frequency data with its phase reference, and refuses an SVG of it", async () => {
  await odeRun();
  get().setActiveTab("freq");
  get().exportData();
  expect(get().error).toContain("Measure a frequency response");
  await get().runFreqResponse();
  const frequency = get().freqResult;
  if (frequency === null) throw new Error(`No live frequency response: ${String(get().error)}`);
  get().setActiveTab("freq");
  get().exportData();
  get().exportCSV();
  get().exportSVG();
  expect(saved).toHaveLength(2);
  expect(get().error).toContain("frequency response as JSON or CSV");
  const [json, csv] = await Promise.all(saved.map((file) => file.text));
  expect(json).toContain('"phase_reference": "signed-drive-maximum"');
  const rows = (csv ?? "").trim().split("\n").slice(1).map((row) => row.split(","));
  expect(rows.map((row) => Number(row[0]))).toStrictEqual(frequency.frequencies_hz);
  expect(rows.map((row) => row[3])).toStrictEqual(frequency.point_status);
  expect(new Set(rows.map((row) => row[10]))).toStrictEqual(new Set(["signed-drive-maximum"]));
}, 180_000);

it("exports the completed characterisation and does not substitute the trace for it", async () => {
  await get().selectModel(MODEL);
  await settle();
  get().setActiveTab("characterize");
  get().exportSVG();
  expect(get().error).toContain("No completed characterisation");
  expect(saved).toStrictEqual([]);
  // The action starts the run and returns; the result arrives with the Studio idle again.
  get().runCharacterize();
  await settle();
  expect(get().charResult).not.toBeNull();
  // While a second one runs, an export finds none that is complete: neither at its start nor at the first progress the
  // service reports. The page is asked within that very change, so the result cannot have arrived.
  const refusals: (string | null)[] = [];
  const ask = () => { get().exportSVG(); refusals.push(get().error); };
  const stop = useStudioStore.subscribe((state) => {
    if (!state.isSimulating || state.progressPct === 0) return;
    stop();
    ask();
  });
  get().runCharacterize();
  expect(get().isSimulating).toBe(true);
  ask();
  await settle();
  stop();
  expect(refusals).toEqual([expect.stringContaining("No completed characterisation"), expect.stringContaining("No completed characterisation")]);
  expect(saved).toStrictEqual([]);
  expect(get().charResult).not.toBeNull();
  get().setActiveTab("characterize");
  get().exportSVG();
  expect(saved).toHaveLength(1);
  expect(saved[0]?.type).toBe("image/svg+xml;charset=utf-8");
  expect(await saved[0]?.text).toContain('data-sample-status="measured"');
}, 180_000);
