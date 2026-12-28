// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — sweeping a parameter that a project leaves to its model

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  url: window.location.href, headers: settings.requestHeaders,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

/** Let the page draw what has come. */
const settle = () => act(() => new Promise<void>((resolve) => { setTimeout(resolve, 50); }));

/** Wait until nothing runs any more, and nothing is about to. */
async function idle(): Promise<void> {
  await act(async () => {
    await new Promise<void>((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 25 }).toBe(false);
  });
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A project that sets two of the nine parameters of its model, as one that was saved when it had no others.
  const saved = await fetch("/api/project/save", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: "two of nine", state: {
      sourceMode: "model", selectedModelName: "Izhikevich2007Neuron", modelParams: { a: 0.025, b: -4 }, current: 500, dt: 0.1, duration: 80,
    } }),
  });
  expect(saved.status).toBe(200);
});

beforeEach(async () => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<App />); });
  await act(async () => { await get().loadProjectFromServer("two of nine"); });
  // The sliders and the sweep need what the service says of the model, which comes after the project.
  await act(async () => {
    await expect.poll(() => get().modelDetail?.name, { interval: 25 }).toBe("Izhikevich2007Neuron");
  });
  await idle();
  expect(get()).toMatchObject({ error: null, selectedModelName: "Izhikevich2007Neuron", modelParams: { a: 0.025, b: -4 } });
});

afterEach(async () => {
  await idle();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** The two lists of what can be swept. */
const axes = () => [...host.querySelectorAll<HTMLSelectElement>('[aria-label="Sweep parameters"] select')];
const choices = (axis: number) => [...axes()[axis]?.options ?? []].map(({ value }) => value).filter((value) => value !== "");

/** Choose a parameter as a reader does. */
function choose(axis: number, name: string): void {
  const list = axes()[axis];
  if (list === undefined) throw new Error("The page has no such list.");
  act(() => { list.value = name; list.dispatchEvent(new Event("change", { bubbles: true })); });
}

it("offers every parameter of the model that has a slider", () => {
  const sliders = [...host.querySelectorAll("[data-testid^=slider-]")].map((slider) => (slider.getAttribute("data-testid") ?? "").slice(7));
  const own = ["C", "k", "vr", "vt", "vpeak", "a", "b", "c", "d"];
  expect(sliders).toEqual(expect.arrayContaining(own));
  expect(choices(0)).toEqual(expect.arrayContaining(own));
  choose(0, "a");
  expect(choices(1)).toEqual(choices(0).filter((name) => name !== "a"));
});

it("sweeps such a parameter around the value that its model has, by both ways of starting it", async () => {
  choose(0, "a");
  choose(1, "c");
  await act(async () => { await get().runHeatmap(); });
  await settle();
  const { heatmapResult } = get();
  expect([get().error, heatmapResult?.param_x, heatmapResult?.param_y]).toEqual([null, "a", "c"]);
  // From a fifth to three times the value, within the model's range: 0.025 of the project, -50 of the model.
  const ends = (values: readonly number[] = []) => [values[0], values.at(-1)].map((value) => Number((value ?? Number.NaN).toPrecision(6))).sort((a, b) => a - b);
  expect([ends(heatmapResult?.x_values), ends(heatmapResult?.y_values)]).toEqual([[0.005, 0.075], [-90, -40]]);

  // Leave the first map on the page. The panel must deliver a second result of its own.
  expect(heatmapResult).toMatchObject({
    analysis_metadata: { analysis_type: "heatmap", status: "completed" },
    total_points: 15 * 15, failed_points: 0,
  });
  const rates = heatmapResult?.rates.flat() ?? [];
  expect(rates).toHaveLength(15 * 15);
  expect([Math.min(...rates), Math.max(...rates)]).toEqual([heatmapResult?.rate_min, heatmapResult?.rate_max]);
  const start = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === "Run async analysis");
  expect(start?.disabled).toBe(false);
  act(() => { start?.click(); });
  expect(get().heatmapExperimentKey).toBeNull();
  // The page applies a completed job in an effect. Finish each act before
  // reading the store so that the effect can run between progress replies.
  const deadline = Date.now() + hostTime(120_000);
  while ((get().heatmapResult === null || get().heatmapResult === heatmapResult) && Date.now() < deadline) {
    await settle();
  }
  expect(get().heatmapResult).not.toBeNull();
  expect(get().heatmapResult).not.toBe(heatmapResult);
  expect(get().heatmapExperimentKey).toBeTruthy();
  expect(get().heatmapExperimentKey).toBe(get().analysisExperimentKey);
  expect(host.querySelector('[data-testid="analysis-job-control-phase"]')?.getAttribute("data-phase")).toBe("completed");
  expect(host.querySelector('[data-testid="analysis-job-meta-type"]')?.textContent).toBe("heatmap");
  // Both runs give the same result; only its receipt also says when each was made.
  expect({ ...get().heatmapResult, evidence_receipt: null }).toEqual({ ...heatmapResult, evidence_receipt: null });
  expect(get().modelParams).toEqual({ a: 0.025, b: -4 });
});
