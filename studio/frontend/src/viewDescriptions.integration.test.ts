// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Accessible analysis descriptions from the running Studio service
// @vitest-environment node

import { afterAll, beforeAll, expect, it } from "vitest";
import type { CharacterizeResponse, CompareResponse, FICurveResponse, FreqResponse, NullclineResponse, PrecisionResponse, SimulateResponse } from "./api/types";
import { readFreqResponse } from "./analysisResponseReader";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { describeView, type ViewResults } from "./viewDescriptions";

const views: ViewResults = {
  result: null,
  fiResult: null,
  bifResult: null,
  heatmapResult: null,
  sensResult: null,
  staResult: null,
  freqResult: null,
  charResult: null,
  compareResult: null,
  networkResult: null,
  nullclineResult: null,
  precResult: null,
  multiResults: null,
};

const lif = {
  equations: ["dv/dt = -(v - E_L) / tau_m + I / C"],
  threshold: "v > -50",
  reset: "v = -65",
  params: { E_L: -65, tau_m: 10, C: 1 },
  init: { v: -65 },
  dt: 0.1,
  duration: 30,
  current: 30,
};

let studio: CandidateTestServer | undefined;
beforeAll(async () => { studio = await startCandidateTestServer(); }, 35_000);
afterAll(async () => { await studio?.stop(); }, 10_000);

/** Submit an analysis to the ready service and return its public response. */
async function measure<T>(path: string, body: object): Promise<T> {
  if (studio === undefined) throw new Error("Studio did not start.");
  const response = await fetch(`${studio.origin}/api/${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", "sec-fetch-site": "none" },
    body: JSON.stringify(body),
  });
  const data: unknown = await response.json();
  expect(response.status, JSON.stringify(data)).toBe(200);
  return data as T;
}

it("describes the frequencies and phase reference from the actual drive sweep", async () => {
  const result = await measure<FreqResponse>("freq-response", {
    model_name: "AdExNeuron", freq_min: 10, freq_max: 100, n_freqs: 3, bias: 12, depth: 0.4,
  });
  const description = describeView("freq", { ...views, freqResult: readFreqResponse(result) }, false);
  const measured = result.gain.findIndex(value => value !== null);
  expect(measured).toBeGreaterThanOrEqual(0);
  expect(description?.sentence).toContain("Mean rate");
  const originalRate = result.rates[measured];
  expect(originalRate).toBeGreaterThanOrEqual(0);
  for (const invalid of [null, -1, Number.NaN]) {
    const rates = result.rates.slice();
    rates[measured] = invalid;
    expect(() => readFreqResponse({ ...result, rates })).toThrow(/gain without a valid mean rate/);
  }
  for (const invalid of [-1, Number.POSITIVE_INFINITY]) {
    const gain = result.gain.slice();
    gain[measured] = invalid;
    expect(() => readFreqResponse({ ...result, gain })).toThrow(/invalid gain/);
  }
  expect(result.rates[measured]).toBe(originalRate);
  expect(description?.sentence).toContain("I = 12 · (1 + 0.4 · sin 2πft) from 10 to 100 Hz in 3 points");
  expect(description?.table.rows.map(row => Number(row[0]))).toEqual([10, expect.closeTo(Math.sqrt(1000), 1), 100]);
  expect(description?.table.caption).toContain("Phase reference");
});

it("names the current and the plane of nullclines that the run did not keep to", async () => {
  const ranges = { v: [-2.5, 2.5], w: [-1, 2] };
  const planar = {
    equations: ["dv/dt = v - v**3/3 - w + I", "dw/dt = 0.08*(v + 0.7 - 0.8*w)"], params: {}, init: { v: -1.2, w: -0.6 },
    threshold: "v > 1", reset: "", dt: 0.1, duration: 100, current: 0.5,
  };
  const spatial = { ...planar, equations: ["dv/dt = v - v**3/3 - w - z + I", ...planar.equations.slice(1), "dz/dt = 0.01*(v - z)"], init: { ...planar.init, z: 0.1 } };
  const spoken = async (system: typeof planar, protocol: string, current: number, held: Record<string, number>) => {
    const result = await measure<SimulateResponse>("simulate", { ...system, protocol });
    const nullclineResult = await measure<NullclineResponse>("nullclines", {
      equations: system.equations, params: system.params, var_names: ["v", "w"], ranges, grid_size: 40, current, held,
    });
    return describeView("phase", { ...views, result, nullclineResult }, false)?.sentence;
  };
  expect(await spoken(planar, "constant", 0.5, {})).toMatch(/w-nullcline \d+ points\.$/u);
  expect(await spoken(planar, "step", 0, {})).toMatch(/w-nullcline \d+ points; nullclines for a current of 0, the drive ran from 0 to 0\.5\.$/u);
  expect(await spoken(spatial, "constant", 0.5, { z: 0.1 })).toMatch(/w-nullcline \d+ points; nullclines in the plane z = 0\.1\.$/u);
}, 30_000);

it("describes the recorded spikes and firing pattern for a characterised model", async () => {
  const result = await measure<CharacterizeResponse>("characterize", {
    name: "AdExNeuron", dt: 0.5, duration: 20, current: 10,
  });
  const description = describeView("characterize", { ...views, charResult: result }, false);
  expect(description?.table.caption).toBe("Characterisation");
  expect(description?.table.rows).toContainEqual(["Spikes in the base run", String(result.spike_count)]);
  expect(description?.sentence).toContain(result.pattern.description);
});

it("describes driven and silent comparison runs separately", async () => {
  const result = await measure<CompareResponse>("compare", { config_a: lif, config_b: { ...lif, current: 0 } });
  expect(result.a.spike_count).toBeGreaterThan(0);
  expect(result.b.spike_count).toBe(0);
  const description = describeView("compare", { ...views, compareResult: result }, false);
  expect(description?.sentence).toMatch(/^A\/B comparison\. A:/u);
  expect(description?.table.rows.map(row => [row[0], row[2]])).toEqual([
    ["A", String(result.a.spike_count)], ["B", "0"],
  ]);
});

it("describes both float and fixed-point spike totals for an authored system", async () => {
  const result = await measure<PrecisionResponse>("precision", lif);
  const description = describeView("precision", { ...views, precResult: result }, false);
  expect(description?.table.caption).toMatch(/^Error of v, .* against float64$/u);
  expect(description?.table.rows[5]).toEqual(["Spikes, float64", String(result.float_result.spike_count)]);
  expect(description?.table.rows[6]?.[1]).toBe(String(result.fixed_result.spike_count));
});

it("lists every model and its recorded step in a real multi-model overlay", async () => {
  const runs = await measure<SimulateResponse[]>("multi-simulate", [
    { name: "AdExNeuron", duration: 20, current: 10 },
    { name: "ChayNeuron", duration: 20, current: 10 },
  ]);
  const description = describeView("multi", { ...views, multiResults: runs }, false);
  expect(description?.table.caption).toBe("Overlaid runs");
  expect(description?.table.rows.map(row => [row[0], Number(row[6])])).toEqual([
    ["AdExNeuron", runs[0]?.dt], ["ChayNeuron", runs[1]?.dt],
  ]);
});

it("never describes the trace or another analysis in place of a view's missing result", async () => {
  const run = await measure<SimulateResponse>("simulate", lif);
  const fiResult = await measure<FICurveResponse>("fi-curve", {
    equations: lif.equations, threshold: lif.threshold, reset: lif.reset, params: lif.params, init: lif.init,
    dt: lif.dt, duration: lif.duration, i_min: 0, i_max: 40, i_steps: 3,
  });
  // A finished run and a finished f-I sweep are in the Studio; the other views have no result of their own.
  const ran = { ...views, result: run, fiResult };
  expect(describeView("heatmap", ran, false)).toBeNull();
  expect(describeView("sensitivity", ran, false)).toBeNull();
  expect(describeView("freq", ran, false)).toBeNull();
  expect(describeView("characterize", ran, false)).toBeNull();
  expect(describeView("compare", ran, false)).toBeNull();
  expect(describeView("precision", ran, false)).toBeNull();
  expect(describeView("isi", { ...views, fiResult }, false)).toBeNull();
  expect(describeView("phase", { ...views, fiResult }, false)).toBeNull();
  const fi = describeView("fi-curve", ran, false);
  expect(fi?.table.rows.map(row => Number(row[0]))).toEqual(fiResult.currents);
  expect(describeView("trace", ran, false)?.table.caption).toContain(`${String(run.n_steps)} steps`);
});
