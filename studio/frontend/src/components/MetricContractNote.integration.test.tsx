// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the Data table says of how each analysis of the live Studio service was computed

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchCharacterize, fetchFreqResponse, fetchNullclines, fetchPrecision, simulateModel, simulateODE } from "../api/client";
import { post } from "../api/http";
import type { BifurcationResponse, FICurveResponse, HeatmapResponse, SensitivityResponse } from "../api/types";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import type { StudioState } from "../stores/studioTypes";
import SimulationPlot from "./SimulationPlot";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const lif = {
  equations: ["dv/dt = -(v - E_L) / tau_m + I / C"], threshold: "v > -50", reset: "v = -65",
  params: { E_L: -65, tau_m: 10, C: 1 }, init: { v: -65 }, dt: 0.1, duration: 30, current: 30,
};
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await server?.stop();
}, 60_000);

/** Open the table of a view, and read what stands below it. */
function said(): Element | null {
  act(() => { root.render(<SimulationPlot />); });
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === "Data table");
  act(() => { button?.click(); });
  expect(host.querySelector("table")).not.toBeNull();
  return host.querySelector('section[aria-label="How this was computed"]');
}

const cases: [StudioState["activeTab"], string, () => Promise<Partial<StudioState>>][] = [
  ["fi-curve", "a rate of 0 is a measured absence of spikes within the duration, not a statement about the rheobase",
    async () => ({ fiResult: await post<FICurveResponse>("/fi-curve", { ...lif, i_min: 0, i_max: 40, i_steps: 3 }) })],
  ["bifurcation", "not a bifurcation continuation: no branch following, no stability, no detection of bifurcation points",
    async () => ({ bifResult: await post<BifurcationResponse>("/bifurcation", { ...lif, sweep_param: "tau_m", sweep_min: 5, sweep_max: 15, sweep_steps: 5 }) })],
  ["heatmap", "rate resolution is one spike per simulated duration",
    async () => ({ heatmapResult: await post<HeatmapResponse>("/heatmap", {
      ...lif, param_x: "tau_m", x_min: 5, x_max: 15, x_steps: 3, param_y: "C", y_min: 1, y_max: 2, y_steps: 3,
    }) })],
  ["sensitivity", "a finite-difference estimate at one perturbation size; a rate that is piecewise constant in the parameter yields 0 or a jump, not a derivative",
    async () => ({ sensResult: await post<SensitivityResponse>("/sensitivity", lif) })],
  ["precision", "first_divergence_step is the first step whose error exceeds half a word resolution",
    async () => ({ precResult: await fetchPrecision(lif) })],
  ["freq", "the gain measures only the first harmonic",
    async () => ({ freqResult: await fetchFreqResponse({ model_name: "AdExNeuron", freq_min: 10, freq_max: 100, n_freqs: 3, bias: 12, depth: 0.4 }) })],
  ["characterize", "Refused or failed samples have no measured rate.",
    async () => ({ charResult: await fetchCharacterize({ name: "AdExNeuron", dt: 0.5, duration: 20, current: 10 }) })],
  ["phase", "a cell with any invalid corner carries no contour",
    async () => {
      const equations = ["dv/dt = -(v - E_L) / tau_m + I - w", "dw/dt = (0.2 * (v - E_L) - w) / tau_w"], params = { E_L: -65, tau_m: 10, tau_w: 50 };
      const result = await simulateODE({ ...lif, equations, params, init: { v: -65, w: 0 } });
      const nullclineResult = await fetchNullclines({
        equations, params, var_names: ["v", "w"], ranges: { v: [-80, 0], w: [-5, 15] }, grid_size: 20, current: 1,
      });
      return { result, nullclineResult, resultExperimentKey: "one", nullclineExperimentKey: "one" };
    }],
];

it.each(cases)("says all of it in the view %s", async (activeTab, limit, measure) => {
  const results = await measure();
  useStudioStore.setState({ ...results, activeTab });
  const section = said();
  const answer = Object.values(results).find((result) => typeof result === "object" && result !== null && "contract" in result);
  const { definition, applicability, limitations } = (answer as { contract: { definition: string; applicability: string[]; limitations: string[] } }).contract;
  expect(section?.querySelector("p")?.textContent).toBe(definition);
  expect([...section?.querySelectorAll("div") ?? []].map((part) => [
    part.querySelector("h4")?.textContent, [...part.querySelectorAll("li")].map(({ textContent }) => textContent),
  ])).toEqual([["What it rests on", applicability], ["What it does not say", limitations]]);
  expect(limitations).toContain(limit);
  expect([definition.length, applicability.length].every((size) => size > 0)).toBe(true);

  // Beside the trace nothing of it is said, and neither of a result without the statement.
  act(() => { root.unmount(); });
  root = createRoot(host);
  useStudioStore.setState(Object.fromEntries(Object.entries(results).map(([name, value]) =>
    [name, typeof value === "object" && value !== null && "contract" in value ? { ...value, contract: undefined } : value])));
  expect(said()).toBeNull();
}, 120_000);

it("says nothing below the table of a run", async () => {
  const result = await simulateModel({ name: "AdExNeuron", duration: 20, current: 10 });
  const charResult = await fetchCharacterize({ name: "AdExNeuron", dt: 0.5, duration: 20, current: 10 });
  useStudioStore.setState({ result, charResult, activeTab: "trace" });
  expect(said()).toBeNull();
}, 120_000);
