// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — every analysis view in words and as a table

import { describe, expect, it } from "vitest";

import type {
  BifurcationResponse,
  CharacterizeResponse,
  CompareResponse,
  FICurveResponse,
  FreqResponse,
  HeatmapResponse,
  NetworkResult,
  NullclineResponse,
  PrecisionResponse,
  SensitivityResponse,
  SimulateResponse,
} from "./api/types";
import {
  describeBifurcation,
  describeCharacterization,
  describeCompare,
  describeFICurve,
  describeFrequency,
  describeHeatmap,
  describeIsi,
  describeNetwork,
  describePhase,
  describePrecision,
  describeSensitivity,
  describeSta,
  describeView,
  VIEW_TABLE_ROW_LIMIT,
  type ViewResults,
} from "./viewDescriptions";
import { studioSTAResultState } from "./studioAnalysisState";

/**
 * A run with the fields the descriptions read.
 *
 * @param overrides - Fields to change.
 * @returns The run.
 */
function run(overrides: Partial<SimulateResponse> = {}): SimulateResponse {
  return {
    time: [1, 2, 3, 4],
    states: { v: [-70, -50, 20, -68], w: [0, 1, 2, 1.5] },
    current_trace: [],
    spikes: [2],
    spike_count: 1,
    stats: { rate_hz: 250, isi_mean_ms: 4, isi_cv: 0.25, isi_histogram: { counts: [1, 5, 2], edges: [2, 4, 6, 8] } },
    dt: 1,
    n_steps: 4,
    model_name: "AdExNeuron",
    ...overrides,
  } as SimulateResponse;
}

const none: ViewResults = {
  result: null, fiResult: null, bifResult: null, heatmapResult: null, sensResult: null, staResult: null,
  freqResult: null, charResult: null, compareResult: null, networkResult: null, nullclineResult: null,
  precResult: null, multiResults: null,
};

describe("describeFICurve", () => {
  it("names the first measured firing point and the peak, not an interpolated threshold", () => {
    const fi = { currents: [0, 5, 10, 15], rates: [0, 0, 40, 90] } as FICurveResponse;
    const d = describeFICurve(fi);
    expect(d.sentence).toBe(
      "f-I curve over I from 0 to 15 in 4 points: last silent sample before firing at I = 5; first firing measured at I = 10 (40 Hz); " +
        "highest rate 90 Hz at I = 15. Currents are in the model's own units.",
    );
    expect(d.table.rows).toEqual([["0", "0"], ["5", "0"], ["10", "40"], ["15", "90"]]);
  });

  it("says so when nothing fired", () => {
    expect(describeFICurve({ currents: [0, 1], rates: [0, 0] } as FICurveResponse).sentence)
      .toContain("no spikes at the sampled currents");
  });

  it("keeps acquisition order in a descending sweep without inferring a threshold", () => {
    const description = describeFICurve({ currents: [4, 3, 2], rates: [16, 22, 0] } as FICurveResponse);
    expect(description.sentence).toContain("first firing measured at I = 4 (16 Hz)");
    expect(description.sentence).toContain("highest rate 22 Hz at I = 3");
    expect(description.table.rows).toEqual([["4", "16"], ["3", "22"], ["2", "0"]]);
  });

  it("caps a long table and counts what it left out", () => {
    const n = VIEW_TABLE_ROW_LIMIT + 5;
    const fi = { currents: Array.from({ length: n }, (_, i) => i), rates: Array<number>(n).fill(1) } as FICurveResponse;
    const rows = describeFICurve(fi).table.rows;
    expect(rows).toHaveLength(VIEW_TABLE_ROW_LIMIT + 1);
    expect(rows.at(-1)?.[0]).toBe("5 more rows in the JSON export of this analysis");
  });
});

describe("describeBifurcation", () => {
  it("tallies the server's own classification and says it is not a continuation", () => {
    const bif = {
      param_name: "g_na", param_values: [10, 20, 30], attractors: [[-65], [-70, 20], []],
      attractor_kinds: ["fixed_point", "extrema", "insufficient_samples"], variable: "v", protocol: "constant",
    } as unknown as BifurcationResponse;
    const d = describeBifurcation(bif);
    expect(describeView("bifurcation", { ...none, bifResult: bif }, false)?.table.rows[2])
      .toEqual(["30", "too few samples", "0", "none", "none"]);
    expect(d.sentence).toBe(
      "Extrema of v swept over g_na from 10 to 30 in 3 points under a constant drive: 1 point settles to a fixed " +
        "point; 1 point shows oscillation extrema; 1 point had too few samples to tell. This is a sampled sweep, " +
        "not a numerical continuation.",
    );
    expect(d.table.rows[1]).toEqual(["20", "extrema", "2", "-70", "20"]);
  });

  it("does not guess a kind the server did not give", () => {
    const bif = { param_name: "a", param_values: [1], attractors: [[1]] } as unknown as BifurcationResponse;
    const d = describeBifurcation(bif);
    expect(d.table.rows[0]?.[1]).toBe("not classified");
    expect(d.sentence).toContain("no point was classified");
  });

  it("names no range for an empty sweep and no extrema for a value without its list", () => {
    const empty = { param_name: "a", param_values: [], attractors: [] } as unknown as BifurcationResponse;
    expect(describeBifurcation(empty).sentence).toContain("Extrema of the first state swept over a in 0 points: ");
    const short = { param_name: "a", param_values: [1, 2], attractors: [[1]] } as unknown as BifurcationResponse;
    expect(describeBifurcation(short).table.rows[1]).toEqual(["2", "not classified", "0", "none", "none"]);
  });
});

describe("describeHeatmap", () => {
  const partial: HeatmapResponse = {
    analysis_metadata: {
      analysis_type: "heatmap", evidence_classification: "analysis",
      input_sha256: "a".repeat(64), result_sha256: "b".repeat(64),
      output_keys: ["rates"], schema_version: "studio.analysis-result.v1",
      source: "model", status: "completed",
    },
    param_x: "a", x_values: [1, 2, 3], param_y: "b", y_values: [4, 5],
    rates: [[0, 1.25, -1, 90], [NaN]], rate_min: 0, rate_max: 90,
  };

  it("reports only measured coordinates, including genuine silence", () => {
    const view = describeView("heatmap", { ...none, heatmapResult: partial }, false);
    expect(view?.table.rows).toEqual([["4", "0", "1.25", "none"], ["5", "none", "none", "none"]]);
    expect(view?.sentence).toContain("from 0 to 1.25 Hz, highest at a = 2, b = 4");
    expect(view?.sentence).toContain("1 point of 2 silent");
    expect(view?.sentence).toContain("4 unavailable");
  });

  it("does not invent a peak, range or silent samples for an unmeasured grid", () => {
    const view = describeHeatmap({ ...partial, rates: [] });
    expect(view.sentence).toBe("Firing rate over a × b, 3 × 2 points: no measured rates.");
    expect(view.table.rows[0]).toEqual(["4", "none", "none", "none"]);
  });

  it("states the range, where the peak is and how many points were silent", () => {
    const map = {
      param_x: "g_na", x_values: [20, 40], param_y: "g_k", y_values: [5, 10],
      rates: [[0, 140], [30, 0]], rate_min: 0, rate_max: 140,
    } as unknown as HeatmapResponse;
    const d = describeHeatmap(map);
    expect(describeView("heatmap", { ...none, heatmapResult: map }, false)?.table.rows[0])
      .toEqual(["5", "0", "140"]);
    expect(d.sentence).toBe(
      "Firing rate over g_na × g_k, 2 × 2 points: from 0 to 140 Hz, highest at g_na = 40, g_k = 5; 2 points of 4 silent.",
    );
    expect(d.table.columns).toEqual(["g_k \\ g_na", "20", "40"]);
    expect(d.table.rows).toEqual([["5", "0", "140"], ["10", "30", "0"]]);
  });
});

describe("describeSensitivity", () => {
  it("ranks the defined elasticities by size and counts the undefined ones", () => {
    const sens = {
      base_rate: 50,
      sensitivities: [
        { param: "a", sensitivity: 0.2, rate_minus: 48, rate_plus: 52 },
        { param: "b", sensitivity: -1.5 },
        { param: "c", sensitivity: null, reason: "parameter is zero" },
      ],
    } as unknown as SensitivityResponse;
    const d = describeSensitivity(sens);
    expect(describeView("sensitivity", { ...none, sensResult: sens }, false)?.sentence)
      .toContain("largest b (-1.5), a (0.2); 1 undefined");
    expect(d.sentence).toBe("Rate elasticity of 3 parameters around a base rate of 50 Hz: largest b (-1.5), a (0.2); 1 undefined.");
    expect(d.table.rows[2]).toEqual(["c", "none", "none", "none", "parameter is zero"]);
  });
});

describe("describeSta", () => {
  it("says which state it averages and where it peaks", () => {
    const d = describeSta({ variable: "v", time_ms: [-2, -1, 0, 1], average: [-60, -55, 10, -65], n_spikes: 3, left_out: 2, half_window_ms: 2 });
    expect(d.sentence).toBe("Average of v around 3 of 5 spikes, window ±2 ms instead of ±10 ms, from -2 to 1 ms relative to the spike: from -65 to 10, highest at 0 ms.");
  });

  it.each([
    ["equal samples", [1.7e308, 1.7e308, 1.7e308], 1.7e308],
    ["samples of the largest number", [Number.MAX_VALUE, Number.MAX_VALUE, Number.MAX_VALUE], Number.MAX_VALUE],
    ["samples of opposite sign", [-1.7e308, -1.7e308, 1.7e308], -1.7e308 / 3],
  ])("averages %s to a finite value although they sum past the largest number", (_, [a = 0, b = 0, c = 0], mean) => {
    const patch = studioSTAResultState(run({
      time: [10, 20, 30, 40, 50, 60, 70, 80], states: { v: [-50, -50, a, -50, b, -50, c, -50] },
      spikes: [2, 4, 6], spike_count: 3, dt: 10, n_steps: 8,
    }));
    if (!("staResult" in patch)) throw new Error(patch.error);
    const [before, at] = patch.staResult.average;
    expect(before).toBe(-50);
    expect((at ?? Number.NaN) / mean).toBeCloseTo(1, 12);
    expect(describeSta(patch.staResult).sentence).not.toContain("no finite value");
  });

  it("names the range of the finite values only, and says when there is none", () => {
    const average = { variable: "v", time_ms: [-10, 0], n_spikes: 3, left_out: 0, half_window_ms: 10 };
    expect(describeSta({ ...average, average: [-50, Infinity] }).sentence)
      .toBe("Average of v around 3 spikes, window ±10 ms, from -10 to 0 ms relative to the spike: from -50 to -50, highest at -10 ms.");
    expect(describeSta({ ...average, average: [Infinity, Infinity] }).sentence)
      .toBe("Average of v around 3 spikes, window ±10 ms, from -10 to 0 ms relative to the spike: no finite value.");
  });

  it("marks a time without its average and an average without its times", () => {
    const short = describeSta({ variable: "v", time_ms: [-1, 0], average: [-60], n_spikes: 3, left_out: 0, half_window_ms: 10 });
    expect(short.table.rows).toEqual([["-1", "-60"], ["0", "none"]]);
    expect(describeSta({ variable: "v", time_ms: [], average: [-60], n_spikes: 3, left_out: 0, half_window_ms: 10 }).sentence)
      .toBe("Average of v around 3 spikes, window ±10 ms, from none to none ms relative to the spike: from -60 to -60, highest at none ms.");
  });
});

describe("describeFrequency", () => {
  const sweep = {
    frequencies_hz: [1, 10, 100],
    cycles: [0, 2, 20],
    rates: [null, 60, 55],
    modulation_hz: [null, 40, 10],
    gain: [null, 8, 2],
    phase_lag_deg: [null, 12, 75],
    phase_reference: "signed-drive-maximum",
    vector_strength: [null, 0.3, 0.1],
    bias: 10,
    depth: 0.5,
    amplitude: 5,
  } as unknown as FreqResponse;

  it("names the drive, the gain's extremes, the lag and the rate, over the measured points", () => {
    expect(describeFrequency(sweep).sentence).toBe(
      "Frequency response to I = 10 · (1 + 0.5 · sin 2πft) from 1 to 100 Hz in 3 points, 2 measured. " +
      "Gain highest 8 Hz per unit at 10 Hz, lowest 2 at 100 Hz. Phase lag relative to the signed drive maximum is 12° to 75°. " +
      "Mean rate 55 to 60 Hz.",
    );
  });

  it("marks a frequency with no whole cycle as not measured in its row", () => {
    const table = describeFrequency(sweep).table;
    expect(describeView("freq", { ...none, freqResult: sweep }, false)?.sentence).toContain("2 measured");
    expect(table.columns).toHaveLength(10);
    expect(table.rows[0]).toEqual(["1", "0", "—", "—", "—", "—", "—", "—", "—", "—"]);
    expect(table.rows[1]).toEqual(["10", "2", "60", "40", "8", "12", "0.3", "—", "—", "—"]);
  });

  it("names the signed phase reference and why a frequency is outside the sampled domain", () => {
    const report = describeFrequency({
      ...sweep,
      phase_reference: "signed-drive-maximum",
      point_status: ["insufficient_sampling", "phase_unresolved", "measured"],
      samples_per_period: [2, 5, 4],
      phase_quantization_deg: [null, null, 45],
    });
    expect(report.table.caption).toContain("signed drive maximum");
    expect(report.table.rows[0]?.at(-1)).toBe("Too few samples per period");
    expect(report.table.rows[1]?.at(-1)).toBe("Phase below modulation floor");
    expect(report.table.rows[2]?.slice(-3)).toEqual(["4", "45", "Measured"]);
  });

  it("explains an entirely undersampled sweep", () => {
    const report = describeFrequency({
      ...sweep, gain: [null, null, null], point_status: ["insufficient_sampling"],
    });
    expect(report.sentence).toContain("more than two samples per period");
  });

  it("says when no frequency could be measured", () => {
    const none = { ...sweep, gain: [null, null, null] } as FreqResponse;
    expect(describeFrequency(none).sentence).toContain("No drive frequency fits a whole cycle in this run.");
  });

  it("names the positive sine peak for a result stored before results named their phase reference", () => {
    const stored: FreqResponse = { ...sweep };
    delete stored.phase_reference;
    expect(describeFrequency(stored).sentence).toContain("Phase lag relative to the positive sine peak (legacy) is 12° to 75°.");
  });

  it("leaves out a range or a mean rate the result does not hold", () => {
    const empty = describeFrequency({ ...sweep, frequencies_hz: [] });
    expect(empty.sentence).toContain("sin 2πft) in 0 points, 0 measured.");
    const partial = describeFrequency({ ...sweep, rates: [null, null, null], gain: [null, 8], cycles: [0, 2] });
    expect(partial.sentence).toContain("in 3 points, 1 measured. Gain highest 8 Hz per unit at 10 Hz");
    expect(partial.sentence).not.toContain("Mean rate");
    expect(partial.table.rows[2]?.slice(0, 2)).toEqual(["100", "0"]);
  });
});

describe("describeCharacterization", () => {
  it("states measured silence, missing samples and the sampled onset interval", () => {
    const char = {
      pattern: { pattern: "tonic", description: "Regular tonic firing (CV=0.05)" },
      fi_curve: { currents: [0, 1, 2], rates: [0, null, 120],
        statuses: ["measured", "refused", "measured"], reasons: [null, "Drive refused", null] },
      threshold: { status: "partial", lower: 0, upper: 2, grid_step: 1 },
      threshold_current: null, max_rate: 120,
      state_ranges: { v: { min: -70, max: 30, mean: -55 } },
      top_sensitivities: [], sensitivity: [{ param: "g_na", status: "not_perturbable", rate_change: null, reason: "Zero value" }], spike_count: 9,
      stats: { rate_hz: 90, isi_mean_ms: 11, isi_cv: 0.05, isi_histogram: { counts: [8], edges: [10, 12] } },
    } as CharacterizeResponse;
    const d = describeCharacterization(char);
    expect(describeView("characterize", { ...none, charResult: char }, false)?.table.rows)
      .toContainEqual(["Current 1 model units", "refused · Drive refused"]);
    expect(d.sentence).toContain("sampled onset: Partial, (0, 2] model units");
    expect(d.table.rows).toContainEqual(["Current 0 model units", "0 Hz · measured"]);
    expect(d.table.rows).toContainEqual(["Current 1 model units", "refused · Drive refused"]);
    expect(d.table.rows).toContainEqual(["Rate change for g_na", "not perturbable · Zero value"]);
    expect(d.table.rows).toContainEqual(["v range", "-70 to 30 (mean -55)"]);
    expect(d.table.rows).toContainEqual(["Mean interval between spikes", "11 ms (CV 0.05)"]);
  });

  it("marks the onset in a legacy characterisation as unverified", () => {
    const char = {
      pattern: { pattern: "silent", description: "No spikes detected" }, fi_curve: { currents: [], rates: [] },
      threshold_current: null, max_rate: 0, state_ranges: {}, top_sensitivities: [], spike_count: 0,
      stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
    } as CharacterizeResponse;
    expect(describeCharacterization(char).sentence).toContain("Unverified in this legacy result");
    expect(describeCharacterization(char).table.rows.map(([name]) => name)).not.toContain("Mean interval between spikes");
    const failed: CharacterizeResponse = {
      ...char, max_rate: null, threshold: { status: "unknown", lower: null, upper: null, grid_step: 1 },
    };
    expect(describeCharacterization(failed).sentence).toContain("highest recorded rate unavailable");
  });

  it("names every parameter that was not tried, and says nothing of them when all were", () => {
    const char: CharacterizeResponse = {
      pattern: { pattern: "silent", description: "No spikes detected" }, fi_curve: { currents: [], rates: [] },
      threshold_current: null, max_rate: 0, state_ranges: {}, top_sensitivities: [], spike_count: 0,
      sensitivity: [{ param: "g_na", status: "measured", rate_change: 5 }],
      stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
    };
    const changes = (of: CharacterizeResponse) => describeCharacterization(of).table.rows.filter(([name]) => name?.startsWith("Rate change"));
    const partial = { ...char, sensitivity_untried: ["e_k", "phi"] };
    expect(changes(partial)).toEqual([
      ["Rate change for g_na", "5 Hz change"], ["Rate change for e_k", "not tried"], ["Rate change for phi", "not tried"],
    ]);
    expect(describeCharacterization(partial).sentence).toMatch(/0 spikes in the base run; the rate change for 2 parameters was not tried\.$/);
    expect(changes(char)).toHaveLength(1);
    expect(describeCharacterization({ ...char, sensitivity_untried: [] }).sentence).toMatch(/0 spikes in the base run\.$/);
  });

  it("lists the seed of a seeded characterisation and no seed row without one", () => {
    const char = {
      pattern: { pattern: "silent", description: "No spikes detected" }, fi_curve: { currents: [], rates: [] },
      threshold_current: null, max_rate: 0, state_ranges: {}, top_sensitivities: [], spike_count: 0,
      stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
    } as CharacterizeResponse;
    const seeded = { ...char, randomness: { seed: 123456789 } } as CharacterizeResponse;
    expect(describeCharacterization(seeded).table.rows).toContainEqual(["Replay seed", "123456789"]);
    expect(describeCharacterization(char).table.rows.map((row) => row[0])).not.toContain("Replay seed");
  });
});

describe("describeCompare", () => {
  it("states both runs' models, spikes, rates and ranges", () => {
    const cmp = { a: run(), b: run({ model_name: "WangBuzsakiNeuron", spike_count: 29, stats: { ...run().stats, rate_hz: 290 } }) } as CompareResponse;
    expect(describeView("compare", { ...none, compareResult: cmp }, false)?.table.rows[1])
      .toEqual(["B", "WangBuzsakiNeuron", "29", "290", "v", "-70", "20"]);
    expect(describeCompare(cmp).sentence).toBe(
      "A/B comparison. A: AdExNeuron, 1 spike (250 Hz), v from -70 to 20; " +
        "B: WangBuzsakiNeuron, 29 spikes (290 Hz), v from -70 to 20.",
    );
  });
});

describe("describeNetwork", () => {
  const net = (exc: number): NetworkResult => ({
    spike_times: [], spike_neurons: [], n_exc: 80, n_inh: 20, n_total: 100, n_spikes: 300,
    rate_time: [], exc_rates: [], inh_rates: [], duration: 100, dt: 0.5, mean_exc_rate: exc, mean_inh_rate: 30,
  });

  it("states the populations and their mean rates", () => {
    expect(describeNetwork(net(29)).sentence).toBe(
      "E-I network of 80 excitatory and 20 inhibitory neurons over 100 ms at dt 0.5 ms: 300 spikes; mean rate 29 Hz excitatory, 30 Hz inhibitory.",
    );
  });

  it("adds the saturation warning when a population is set by the time step", () => {
    expect(describeNetwork(net(1500)).sentence).toContain("the time step sets this rate, not the model");
  });
});

describe("describeIsi", () => {
  it("names the busiest bin and the interval statistics", () => {
    expect(describeIsi(run())?.sentence).toBe(
      "Interspike-interval histogram of 8 intervals: mean 4 ms, CV 0.25; most intervals (5) between 4 and 6 ms.",
    );
    expect(describeIsi(run({ stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null } }))).toBeNull();
  });

  it("names the busiest bin without a mean or a coefficient of variation the answer lacks", () => {
    const isi_histogram = { counts: [1, 5, 2], edges: [2, 4, 6, 8] };
    expect(describeIsi({ ...run(), stats: { rate_hz: 250, isi_mean_ms: null, isi_cv: 0.25, isi_histogram } })?.sentence)
      .toBe("Interspike-interval histogram of 8 intervals, CV 0.25; most intervals (5) between 4 and 6 ms.");
    expect(describeIsi({ ...run(), stats: { rate_hz: 250, isi_mean_ms: 4, isi_cv: null, isi_histogram } })?.sentence)
      .toBe("Interspike-interval histogram of 8 intervals: mean 4 ms; most intervals (5) between 4 and 6 ms.");
  });

  it("names no busiest bin without an interval and marks an edge the histogram lacks", () => {
    const stats = { rate_hz: 250, isi_mean_ms: 4, isi_cv: 0.25 };
    expect(describeIsi(run({ stats: { ...stats, isi_histogram: { counts: [0, 0], edges: [2, 4, 6] } } }))?.sentence)
      .toBe("Interspike-interval histogram of 0 intervals: mean 4 ms, CV 0.25.");
    const short = describeIsi(run({ stats: { ...stats, isi_histogram: { counts: [1, 5], edges: [2] } } }));
    expect(short?.sentence).toContain("most intervals (5) between none and none ms.");
    expect(short?.table.rows).toEqual([["2", "none", "1"], ["none", "none", "5"]]);
  });
});

describe("describePhase", () => {
  it("states both axes, where the orbit ended and the nullclines", () => {
    const nullclines = {
      var_names: ["v", "w"], nullcline_0: { variable: "v", points: [[0, 0], [1, 1]] },
      nullcline_1: { variable: "w", points: [[0, 0]] },
    } as unknown as NullclineResponse;
    expect(describePhase(run(), nullclines)?.sentence).toBe(
      "Phase portrait of w against v: v from -70 to 20, w from 0 to 2, ending at (-68, 1.5); v-nullcline 2 points, w-nullcline 1 point.",
    );
    const reversed = {
      ...nullclines, var_names: ["w", "v"],
      nullcline_0: nullclines.nullcline_1, nullcline_1: nullclines.nullcline_0,
      domain: { status: "partial" as const, invalid_fraction: { w: 0.25, v: 0 } },
    };
    const report = describePhase(run(), reversed);
    expect(report?.sentence).toContain("ending at (1.5, -68)");
    expect(report?.sentence).toContain("w-nullcline 1 point, v-nullcline 2 points; partial domain: w 25%, v 0% of samples invalid, no contour there.");
    expect(describePhase(run({ current_trace: [0, 4] }), { ...nullclines, current: 0, held: { z: 2 } })?.sentence).toContain(
      "w-nullcline 1 point; nullclines for a current of 0, the drive ran from 0 to 4; nullclines in the plane z = 2.",
    );
    expect(report?.table.rows.map(row => row[0])).toEqual(["w", "v"]);
    expect(describePhase(run({ states: { v: [1], w: [] } }), reversed)).toBeNull();
    expect(describePhase(run({ states: { w: [1], u: [2] } }), reversed)).toBeNull();
    expect(describePhase(run({ states: { w: [1, 2], v: [3] } }), reversed)).toBeNull();
    expect(describePhase(run(), null)?.sentence).toContain("nullclines not computed");
    expect(describePhase(run({ states: { v: [1] } }), null)).toBeNull();
  });
});

describe("describePrecision", () => {
  const prec: PrecisionResponse = {
    analysis_metadata: {
      analysis_type: "precision", evidence_classification: "analysis", input_sha256: "", output_keys: [],
      result_sha256: "", schema_version: "studio.analysis-result.v1", source: "ode", status: "completed",
    },
    float_result: run(), fixed_result: run(), quantized_params: {},
    arithmetic: { q_format: "Q8.8", overflow: "saturate", rounding: "nearest" },
    error: { variable: "v", max_error: 0.5, mean_error: 0.125, rms_error: 0.25, first_divergence_step: 0, trace: [0.5, 0, 0, 0] },
  };

  it("allows a state discrepancy on the very first step with identical spikes", () => {
    const events = { identical: true, reference_count: 1, candidate_count: 1, paired: 1,
      max_paired_step_offset: 0, first_divergence: null };
    const candidate = { candidate: "bit_true", variables: {}, events };
    const precResult = { ...prec, comparison: { bit_true: candidate, parameter_quantisation: {
      ...candidate, candidate: "parameter_quantisation",
    } } };
    const report = describeView("precision", { ...none, precResult }, false);
    expect(report?.table.rows).toContainEqual(["First state error above ½ LSB (step)", "0"]);
    expect(report?.sentence).toBe(
      "Float64 reference against the Q8.8 candidate for v: largest error 0.5, mean 0.125, RMS 0.25; " +
        "state error first exceeds ½ LSB at step 0; spike trains are identical; 1 spike in float, 1 spike in Q8.8.",
    );
  });

  it("reports a timing mismatch even with equal counts and state error at the tolerance", () => {
    const candidate = { candidate: "bit_true", variables: {}, events: {
      identical: false, reference_count: 1, candidate_count: 1, paired: 1, max_paired_step_offset: 1,
      first_divergence: { index: 0, reference_step: 2, candidate_step: 3 },
    } };
    const tolerance = 1 / 512;
    const report = describePrecision({
      ...prec, fixed_result: run({ spikes: [3] }),
      error: { variable: "v", max_error: tolerance, mean_error: tolerance, rms_error: tolerance,
        first_divergence_step: null, trace: [tolerance, tolerance, tolerance, tolerance] },
      comparison: { bit_true: candidate, parameter_quantisation: { ...candidate, candidate: "parameter_quantisation" } },
    });
    expect(report.sentence).toContain("state error never exceeds ½ LSB; spike trains are different");
    expect(report.table.rows).toContainEqual(["First state error above ½ LSB (step)", "none"]);
    expect(report.table.rows).toContainEqual(["Spike trains", "different"]);
  });

  it("keeps missing legacy measurements distinct from agreement", () => {
    const legacy = { ...prec };
    delete legacy.arithmetic;
    const report = describePrecision({ ...legacy, error: {
      variable: "v", max_error: 0.5, mean_error: 0.125, rms_error: 0.25, trace: [0.5, 0, 0, 0],
    } });
    expect(report.sentence).toContain("fixed-point candidate");
    expect(report.sentence).toContain("state divergence step not reported; spike timing not compared");
    expect(report.table.rows).toContainEqual(["First state error above ½ LSB (step)", "not reported"]);
    expect(report.table.rows).toContainEqual(["Spike trains", "not compared"]);
  });
});

describe("describeView", () => {
  it("reports the two populations even when the trace and overlay have never run", () => {
    const networkResult: NetworkResult = {
      spike_times: [1, 3], spike_neurons: [0, 2], n_exc: 2, n_inh: 1, n_total: 3, n_spikes: 2,
      rate_time: [0, 2], exc_rates: [250, 0], inh_rates: [0, 500], duration: 4, dt: 0.5,
      mean_exc_rate: 125, mean_inh_rate: 250,
    };
    const results = { ...none, networkResult };
    expect(describeView("network", results, false)?.table.rows)
      .toEqual([["excitatory", "2", "125"], ["inhibitory", "1", "250"]]);
    expect(describeView("multi", results, false)).toBeNull();
    expect(describeView("trace", results, true)).toBeNull();
  });

  it("keeps each overlay's first state, time step and rate together without a separate trace", () => {
    const second = run({ model_name: "LIF", states: { u: [-60, -45] }, dt: 2 });
    const results = { ...none, multiResults: [run(), second] };
    const overlay = describeView("multi", results, false);
    expect(overlay?.sentence).toContain("Time steps: AdExNeuron 1 ms, LIF 2 ms");
    expect(overlay?.table.rows).toEqual([
      ["AdExNeuron", "v", "-70", "20", "1", "250", "1"],
      ["LIF", "u", "-60", "-45", "1", "250", "2"],
    ]);
    expect(describeView("network", results, false)).toBeNull();
    expect(describeView("multi", { ...results, multiResults: [] }, false)).toBeNull();
  });

  it("keeps phase, intervals and spike-aligned samples specific to the chosen view", () => {
    const results = { ...none, result: run(), staResult: { variable: "v", time_ms: [-1, 0], average: [-50, 20], n_spikes: 2, left_out: 0, half_window_ms: 1 } };
    expect(describeView("phase", results, false)?.sentence).toContain("nullclines not computed");
    expect(describeView("isi", results, false)?.table.rows[1]).toEqual(["4", "6", "5"]);
    expect(describeView("sta", results, false)?.table.rows).toEqual([["-1", "-50"], ["0", "20"]]);
    expect(describeView("fi-curve", results, false)).toBeNull();
    expect(describeView("trace", results, false)?.sentence).toMatch(/^Trace of v, w/);
  });

  it("describes the view that is drawn, and the trace only when the trace is drawn", () => {
    const fiResult = { currents: [0, 1], rates: [0, 5] } as FICurveResponse;
    expect(describeView("fi-curve", { ...none, result: run(), fiResult }, false)?.table.caption)
      .toBe("f-I curve: firing rate at each constant current");
    expect(describeView("fi-curve", { ...none, result: run(), fiResult }, true)?.sentence).toMatch(/^Trace of v, w/);
  });

  it("has nothing to describe for a view without its result", () => {
    expect(describeView("bifurcation", none, false)).toBeNull();
    expect(describeView("sta", { ...none, staResult: { variable: "v", time_ms: [0], average: [1], n_spikes: 3, left_out: 0, half_window_ms: 1 } }, false)).toBeNull();
  });

});
