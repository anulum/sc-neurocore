// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Accessible analysis descriptions from the running Studio service
// @vitest-environment node

import { afterAll, beforeAll, expect, it } from "vitest";
import type {
  BifurcationResponse, CharacterizeResponse, CompareResponse, FICurveResponse, FreqResponse, HeatmapResponse, ModelDetail,
  NetworkResult, NullclineResponse, PrecisionResponse, SensitivityResponse, SimulateResponse,
} from "./api/types";
import { readFreqResponse } from "./analysisResponseReader";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { formatReading } from "./plotAccessibility";
import { studioSTAResultState } from "./studioAnalysisState";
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

/**
 * The same neuron for 200 ms in steps of 0.5 ms, whose answers can be reckoned by hand.
 *
 * Each step takes the membrane a twentieth of the way to `E_L + tau_m · I / C`. At I = 2 this is -45, so the threshold is
 * passed in step 28 and each interval is 14 ms: 14 spikes, 70 Hz. At I = 3 it is step 14, at I = 1 the membrane ends at -55.
 */
const reckoned = { ...lif, dt: 0.5, duration: 200, current: 2 };

let studio: CandidateTestServer | undefined;
beforeAll(async () => { studio = await startCandidateTestServer(); });
afterAll(async () => { await studio?.stop(); });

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
});

it("turns the portrait with the axes of its nullclines and says where an equation has no value", async () => {
  // The logarithm has no value on the left half of the plane.
  const system = {
    equations: ["dv/dt = log(v) - 2*v - w + I", "dw/dt = 0.1*(v - w)"], params: {}, init: { v: 1, w: 0.5 },
    threshold: "v > 100", reset: "", dt: 0.1, duration: 20, current: 4,
  };
  const result = await measure<SimulateResponse>("simulate", system);
  const nullclineResult = await measure<NullclineResponse>("nullclines", {
    equations: system.equations, params: {}, var_names: ["w", "v"], ranges: { v: [-2, 2], w: [-1, 6] }, grid_size: 40, current: 4,
  });
  const portrait = describeView("phase", { ...views, result, nullclineResult }, false);
  expect(portrait?.sentence).toMatch(/^Phase portrait of v against w: w from /u);
  expect(portrait?.sentence).toMatch(/; w-nullcline \d+ points, v-nullcline \d+ points; partial domain: w 0%, v 50% of samples invalid, no contour there\.$/u);
  expect(portrait?.table.rows.map(([name]) => name)).toEqual(["w", "v"]);
});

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
  const named = await measure<CompareResponse>("compare", { config_a: { name: "McCullochPittsNeuron", duration: 5 }, config_b: { ...reckoned } });
  expect(result.a.spike_count).toBeGreaterThan(0);
  expect(result.b.spike_count).toBe(0);
  const description = describeView("compare", { ...views, compareResult: result }, false);
  expect(description?.sentence).toMatch(/^A\/B comparison\. A:/u);
  expect(description?.table.rows.map(row => [row[0], row[2]])).toEqual([
    ["A", String(result.a.spike_count)], ["B", "0"],
  ]);
  // The threshold unit of McCulloch and Pitts keeps no state between its steps.
  const both = describeView("compare", { ...views, compareResult: named }, false);
  expect(both?.sentence).toMatch(/^A\/B comparison\. A: McCullochPittsNeuron, \d+ spikes \(\S+ Hz\), no recorded state; B: .+, 14 spikes \(70 Hz\), v from -65 to -50\.01\.$/u);
  expect(both?.table.rows[0]?.slice(4)).toEqual(["", "none", "none"]);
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
    { name: "McCullochPittsNeuron", duration: 20, current: 10 },
  ]);
  const description = describeView("multi", { ...views, multiResults: runs }, false);
  expect(description?.table.caption).toBe("Overlaid runs");
  expect(runs[0]?.dt).not.toBe(runs[1]?.dt);
  expect(description?.sentence).toContain(`Time steps: AdExNeuron ${String(runs[0]?.dt)} ms, ChayNeuron ${String(runs[1]?.dt)} ms`);
  expect(description?.table.rows.map(row => [row[0], Number(row[6])])).toEqual([
    ["AdExNeuron", runs[0]?.dt], ["ChayNeuron", runs[1]?.dt], ["McCullochPittsNeuron", runs[2]?.dt],
  ]);
  expect(description?.table.rows[2]?.slice(1, 4)).toEqual(["", "none", "none"]);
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
  for (const view of ["bifurcation", "network", "sta", "multi"]) expect(describeView(view, ran, false), view).toBeNull();
  expect(describeView("multi", { ...ran, multiResults: [] }, false)).toBeNull();
  expect(describeView("isi", { ...views, fiResult }, false)).toBeNull();
  expect(describeView("phase", { ...views, fiResult }, false)).toBeNull();
  for (const drawn of [true, false]) expect(describeView("trace", { ...views, fiResult }, drawn)).toBeNull();
  expect(describeView("fi-curve", { ...views, result: run }, false)).toBeNull();
  expect(describeView("fi-curve", ran, true)?.sentence).toMatch(/^Trace of v/u);
  const fi = describeView("fi-curve", ran, false);
  expect(fi?.table.rows.map(row => Number(row[0]))).toEqual(fiResult.currents);
  expect(describeView("trace", ran, false)?.table.caption).toContain(`${String(run.n_steps)} steps`);
});

it("names the first measured firing and the highest rate of a sweep, and leaves its order as it was taken", async () => {
  const sweep = async (i_min: number, i_max: number, i_steps: number) => {
    const fiResult = await measure<FICurveResponse>("fi-curve", { ...reckoned, current: undefined, i_min, i_max, i_steps });
    return describeView("fi-curve", { ...views, fiResult }, false);
  };
  const rising = await sweep(0, 3, 4);
  expect(rising?.sentence).toBe(
    "f-I curve over I from 0 to 3 in 4 points: last silent sample before firing at I = 1; first firing measured at I = 2 (70 Hz); " +
      "highest rate 140 Hz at I = 3. Currents are in the model's own units.",
  );
  expect(rising?.table.rows).toEqual([["0", "0"], ["1", "0"], ["2", "70"], ["3", "140"]]);
  const falling = await sweep(3, 0, 4);
  expect(falling?.sentence).toContain("in 4 points: first firing measured at I = 3 (140 Hz); highest rate 140 Hz at I = 3.");
  expect(falling?.table.rows).toEqual([["3", "140"], ["2", "70"], ["1", "0"], ["0", "0"]]);
  expect((await sweep(0, 1, 2))?.sentence).toContain("from 0 to 1 in 2 points: no spikes at the sampled currents.");
});

it("counts the kinds the service gave the points of a parameter sweep, and claims no continuation", async () => {
  const sweep = async (duration: number, sweep_min = 0.5, sweep_max = 1.5) => {
    const bifResult = await measure<BifurcationResponse>("bifurcation", {
      ...reckoned, current: 1, duration, sweep_param: "C", sweep_min, sweep_max, sweep_steps: 5,
    });
    return describeView("bifurcation", { ...views, bifResult }, false);
  };
  const settled = await sweep(200);
  expect(settled?.sentence).toBe(
    "Extrema of v swept over C from 0.5 to 1.5 in 5 points under a constant drive: 4 points settle to a fixed point; " +
      "1 point shows oscillation extrema. This is a sampled sweep, not a numerical continuation.",
  );
  expect([settled?.table.rows[0], settled?.table.rows[2]])
    .toEqual([["0.5", "extrema", "2", "-65", "-50.01"], ["1", "fixed point", "1", "-55", "-55"]]);
  // The membrane passes the threshold while C is below two thirds.
  expect((await sweep(200, 0.3, 0.7))?.sentence).toContain("1 point settles to a fixed point; 4 points show oscillation extrema.");
  const short = await sweep(2);
  expect(short?.sentence).toContain("under a constant drive: 5 points had too few samples to tell.");
  expect(short?.table.rows[0]).toEqual(["0.5", "too few samples", "0", "none", "none"]);
});

it("names the highest rate of a map of two parameters and counts its silent points", async () => {
  const heatmapResult = await measure<HeatmapResponse>("heatmap", {
    ...reckoned, param_x: "tau_m", x_min: 5, x_max: 15, x_steps: 3, param_y: "C", y_min: 1, y_max: 2, y_steps: 3,
  });
  const map = describeView("heatmap", { ...views, heatmapResult }, false);
  expect(map?.sentence).toBe(
    "Firing rate over tau_m × C, 3 × 3 points: from 0 to 95 Hz, highest at tau_m = 15, C = 1; 6 points of 9 silent.",
  );
  expect(map?.table.columns).toEqual(["C \\ tau_m", "5", "10", "15"]);
  expect(map?.table.rows).toEqual([["1", "0", "70", "95"], ["1.5", "0", "0", "45"], ["2", "0", "0", "0"]]);
});

it("ranks the parameters by how much the rate follows them and says why one has no figure", async () => {
  const rank = async (system: object) => {
    const sensResult = await measure<SensitivityResponse>("sensitivity", { ...reckoned, ...system });
    return describeView("sensitivity", { ...views, sensResult }, false);
  };
  const ranking = await rank({ equations: ["dv/dt = -(v - E_L) / tau_m + I / C + z"], params: { ...lif.params, z: 0 } });
  expect(ranking?.sentence).toBe(
    "Rate elasticity of 4 parameters around a base rate of 70 Hz: largest E_L (8.214), C (2.5), tau_m (1.429); 1 undefined.",
  );
  expect(ranking?.table.rows).toContainEqual(["C", "2.5", "90", "55", ""]);
  expect(ranking?.table.rows).toContainEqual(["z", "none", "none", "none", "relative perturbation of a zero parameter is no perturbation"]);
  expect((await rank({}))?.sentence).toMatch(/, tau_m \(1\.429\)\.$/u);
  expect((await rank({ current: 0 }))?.sentence).toBe("Rate elasticity of 3 parameters around a base rate of 0 Hz: none is defined; 3 undefined.");
});

it("describes the intervals, the average around the spikes and the trace of one run, each in its own view", async () => {
  const result = await measure<SimulateResponse>("simulate", reckoned);
  const patch = studioSTAResultState(result);
  if (!("staResult" in patch)) throw new Error(patch.error);
  const ran = { ...views, result, staResult: patch.staResult };
  expect(describeView("isi", ran, false)?.sentence).toBe(
    "Interspike-interval histogram of 13 intervals: mean 14 ms, CV 0; most intervals (13) between 14 and 14.25 ms.",
  );
  expect(describeView("isi", ran, false)?.table.rows).toContainEqual(["14", "14.25", "13"]);
  // The last spike comes 4 ms before the end, less than the 10 ms the average takes after each.
  const average = describeView("sta", ran, false);
  expect(average?.sentence).toBe(
    "Average of v around 13 of 14 spikes, window ±10 ms, from -10 to 9.5 ms relative to the spike: from -65 to -50.01, highest at -0.5 ms.",
  );
  expect(average?.table.rows).toContainEqual(["0", "-65"]);
  // A run of 30 ms has room for 7.5 ms on each side; the sample before the spike before is as high as the one before this.
  const brief = studioSTAResultState(await measure<SimulateResponse>("simulate", { ...reckoned, current: 3, duration: 30 }));
  if (!("staResult" in brief)) throw new Error(brief.error);
  expect(describeView("sta", { ...ran, staResult: brief.staResult }, false)?.sentence).toBe(
    "Average of v around 2 of 4 spikes, window ±7.5 ms instead of ±10 ms, from -7.5 to 7 ms relative to the spike: from -65 to -50.4, highest at -7.5 ms.",
  );
  expect(describeView("isi", ran, true)?.sentence).toMatch(/^Trace of v/u);
  expect(describeView("sta", { ...ran, result: null }, false)).toBeNull();
  const silent = await measure<SimulateResponse>("simulate", { ...reckoned, current: 0 });
  expect(describeView("isi", { ...views, result: silent }, false)).toBeNull();
  expect(describeView("phase", { ...views, result: silent }, false)).toBeNull();
});

it("says of each drive frequency why it was not measured, and of a sweep when none was", async () => {
  const sweep = async (freq_min: number, freq_max: number, n_freqs: number) => {
    const freqResult = readFreqResponse(await measure<FreqResponse>("freq-response", {
      ...reckoned, current: undefined, freq_min, freq_max, n_freqs, bias: 2, depth: 0.5,
    }));
    return describeView("freq", { ...views, freqResult }, false);
  };
  // 200 ms hold a fifth of a cycle at 1 Hz, and half a millisecond is half a period at 1000 Hz.
  const mixed = await sweep(1, 1000, 4);
  expect(mixed?.sentence).toContain("Frequency response to I = 2 · (1 + 0.5 · sin 2πft) from 1 to 1000 Hz in 4 points, 2 measured. Gain highest ");
  expect(mixed?.sentence).toMatch(/Phase lag relative to the signed drive maximum is \S+° to \S+°\. Mean rate 70 to 70 Hz\.$/u);
  const rows = mixed?.table.rows ?? [];
  expect(rows.map((row) => [row[0], row[1], row.at(-1)])).toEqual([
    ["1", "0", "No whole cycle"], ["10", "2", "Measured"], ["100", "20", "Measured"], ["1000", "0", "Too few samples per period"],
  ]);
  expect(mixed?.table.columns).toHaveLength(10);
  expect(rows[0]?.slice(2, 7)).toEqual(["—", "—", "—", "—", "—"]);
  expect(rows[2]?.slice(7, 9)).toEqual(["20", "9"]);
  expect((await sweep(1000, 2000, 3))?.sentence).toContain("in 3 points, 0 measured. ");
  expect((await sweep(1000, 2000, 3))?.sentence).toContain("more than two samples per period");
  expect((await sweep(1, 3, 3))?.sentence).toContain("No drive frequency fits a whole cycle in this run.");
});

it("states the range of each state, the parameters that were not tried, and the seed of a random model", async () => {
  const detail = await fetch(`${studio?.origin ?? ""}/api/models/GLIFNeuron`).then((answer) => answer.json()) as ModelDetail;
  const params = Object.fromEntries(detail.params.map(({ name, default: value }) => [name, value]));
  const charResult = await measure<CharacterizeResponse>("characterize", { name: "GLIFNeuron", params, duration: 100, current: 10 });
  const untried = Object.keys(params).slice(15);
  expect([charResult.sensitivity_untried, untried.length > 0]).toEqual([untried, true]);
  const full = describeView("characterize", { ...views, charResult }, false);
  expect(full?.sentence).toContain(`; the rate change for ${String(untried.length)} parameters was not tried.`);
  const rows = full?.table.rows ?? [];
  expect(rows.filter(([, value]) => value === "not tried").map(([name]) => name)).toEqual(untried.map((name) => `Rate change for ${name}`));
  expect(rows.filter(([name]) => name?.startsWith("Rate change for "))).toHaveLength(Object.keys(params).length);
  for (const [name, { min, max }] of Object.entries(charResult.state_ranges)) {
    expect(rows.find(([quantity]) => quantity === `${name} range`)?.[1]).toMatch(new RegExp(`^${formatReading(min)} to ${formatReading(max)} \\(mean `, "u"));
  }
  const atZero = Object.keys(params).filter((name) => params[name] === 0 && !untried.includes(name));
  expect(atZero).not.toEqual([]);
  for (const name of atZero) {
    expect(rows).toContainEqual([`Rate change for ${name}`, "not perturbable · A relative perturbation has no scale at zero."]);
  }
  expect(rows.map(([name]) => name)).not.toContain("Replay seed");

  const random = await measure<CharacterizeResponse>("characterize", { name: "PoissonNeuron", params: { seed: 4711 }, duration: 100, current: 10 });
  expect(describeView("characterize", { ...views, charResult: random }, false)?.table.rows).toContainEqual(["Replay seed", "4711"]);
});

it("states the two populations of a network, and that the time step set the rate of a flooded one", async () => {
  const flood = async (ext_rate: number, dt: number) => {
    const networkResult = await measure<NetworkResult>("network/ei", { n_exc: 10, n_inh: 5, duration: 20, dt, ext_rate });
    return describeView("network", { ...views, networkResult }, false);
  };
  const still = await flood(0, 0.5);
  expect(still?.sentence).toBe(
    "E-I network of 10 excitatory and 5 inhibitory neurons over 20 ms at dt 0.5 ms: 0 spikes; mean rate 0 Hz excitatory, 0 Hz inhibitory.",
  );
  expect(still?.table.rows).toEqual([["excitatory", "10", "0"], ["inhibitory", "5", "0"]]);
  // A neuron rests for 2 ms after a spike, so in steps of 2 ms it can spike in each of the ten.
  expect((await flood(1000, 2))?.sentence).toBe(
    "E-I network of 10 excitatory and 5 inhibitory neurons over 20 ms at dt 2 ms: 150 spikes; mean rate 500 Hz excitatory, 500 Hz inhibitory. " +
      "excitatory spikes on 100 % of steps; inhibitory spikes on 100 % of steps: the time step sets these rates, " +
      "not the model. The network has run away; weaken excitation or strengthen inhibition.",
  );
});

it("states both axes of a phase portrait, where the orbit ends, and that no nullclines were computed", async () => {
  const result = await measure<SimulateResponse>("simulate", {
    equations: ["dv/dt = v - v**3/3 - w + I", "dw/dt = 0.08*(v + 0.7 - 0.8*w)"], params: {}, init: { v: -1.2, w: -0.6 },
    threshold: "v > 1", reset: "", dt: 0.1, duration: 100, current: 0,
  });
  // Without a drive the orbit comes to rest where both derivatives vanish: v = -1.1994, w = -0.6243.
  const portrait = describeView("phase", { ...views, result }, false);
  expect(portrait?.sentence).toMatch(/^Phase portrait of w against v: v from \S+ to \S+, w from \S+ to \S+, ending at \(-1\.199, -0\.6243\); nullclines not computed\.$/u);
  expect(portrait?.table.rows.map(([name, , , final]) => [name, final])).toEqual([["v", "-1.199"], ["w", "-0.6243"]]);
});

it("tells a state error of the first step from spikes at other steps", async () => {
  const precision = async (current: number) => {
    const precResult = await measure<PrecisionResponse>("precision", { ...reckoned, current });
    return { events: precResult.comparison?.bit_true.events, description: describeView("precision", { ...views, precResult }, false) };
  };
  // At I = 1.7 the first step is 0.85, which a resolution of 1/256 does not hold, and the spikes still agree.
  const agreed = await precision(1.7);
  expect(agreed.description?.sentence).toMatch(
    /^Float64 reference against the Q8\.8 candidate for v: largest error \S+, mean \S+, RMS \S+; state error first exceeds ½ LSB at step 0; spike trains are identical; 9 spikes in float, 9 spikes in Q8\.8\.$/u,
  );
  expect(agreed.description?.table.rows).toContainEqual(["First state error above ½ LSB (step)", "0"]);
  // Close to the smallest drive that fires, rounding moves every spike although their number is the same.
  const moved = await precision(1.51);
  expect([moved.events?.reference_count, moved.events?.candidate_count, moved.events?.identical]).toEqual([4, 4, false]);
  expect(moved.description?.sentence).toContain("; spike trains are different; 4 spikes in float, 4 spikes in Q8.8.");
  expect(moved.description?.table.rows).toContainEqual(["Spike trains", "different"]);
});

it("gives the reason of each sample and parameter that a characterisation could not measure", async () => {
  const spoken = async (name: string, duration: number) => {
    const detail = await fetch(`${studio?.origin ?? ""}/api/models/${name}`).then((answer) => answer.json()) as ModelDetail;
    const params = Object.fromEntries(detail.params.map((param) => [param.name, param.default]));
    const charResult = await measure<CharacterizeResponse>("characterize", { name, params, duration, current: 1 });
    return { charResult, description: describeView("characterize", { ...views, charResult }, false) };
  };
  // This model counts in whole numbers, and the drives of the sweep lie 50/19 apart: only 0 and 50 are whole.
  const whole = await spoken("IntegerQIFNeuron", 20);
  expect(whole.description?.sentence).toContain("sampled onset: Partial, (1, 50] ");
  const samples = whole.description?.table.rows.filter(([name]) => name?.startsWith("Current ")) ?? [];
  expect(samples).toHaveLength(whole.charResult.fi_curve.currents.length);
  expect(samples[0]?.[1]).toBe("0 Hz · measured");
  expect(samples[1]?.[1]).toMatch(/^refused · current: integer-drive model requires integral current samples; /u);
  expect(whole.description?.table.rows.map(([name]) => name)).not.toContain("Mean interval between spikes");
  // Above its working range the membrane of this one leaves the bounds the model sets it.
  const bounded = await spoken("MATNeuron", 5);
  expect(bounded.description?.table.rows.map(([, value]) => value)).toContain("failed · model step could not produce a finite result");
  // The unit needs at least one active input, and a tenth less than one is none.
  const unit = await spoken("McCullochPittsNeuron", 5);
  expect(unit.description?.table.rows).toContainEqual(["Mean interval between spikes", "0.1 ms (CV 0)"]);
  expect(unit.description?.table.rows.find(([name]) => name === "Rate change for theta")?.[1]).toMatch(/^refused/u);
});
