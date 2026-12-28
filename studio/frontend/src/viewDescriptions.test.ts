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
  FICurveResponse,
  FreqResponse,
  HeatmapResponse,
  NullclineResponse,
  PrecisionResponse,
  SimulateResponse,
} from "./api/types";
import {
  describeBifurcation,
  describeCharacterization,
  describeFICurve,
  describeFrequency,
  describeHeatmap,
  describeIsi,
  describePhase,
  describePrecision,
  describeSta,
  describeView,
  VIEW_TABLE_ROW_LIMIT,
  type ViewResults,
} from "./viewDescriptions";
import { studioSTAResultState } from "./studioAnalysisState";

/*
 * The answers the service gives are described in viewDescriptions.integration.test.ts, each from a real request. Built
 * here are only answers it does not give to a request of today: those kept by a project since before a field existed,
 * those longer than the service computes, those whose lists do not match, and numbers no model of the catalogue reaches.
 */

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
  it("says what is wrong with a sweep that the reader of the answers would refuse", () => {
    const fi = { currents: [0, 1], rates: [0] } as unknown as FICurveResponse;
    expect(describeFICurve(fi).sentence).toBe("f-I curve: Unmatched currents and rates.");
    expect(describeFICurve(fi).table.rows).toEqual([]);
  });

  // The service computes at most a hundred points of this sweep, half of what a table holds.
  it("caps a long table and counts what it left out", () => {
    const n = VIEW_TABLE_ROW_LIMIT + 5;
    const fi = { currents: Array.from({ length: n }, (_, i) => i), rates: Array<number>(n).fill(1) } as FICurveResponse;
    const rows = describeFICurve(fi).table.rows;
    expect(rows).toHaveLength(VIEW_TABLE_ROW_LIMIT + 1);
    expect(rows.at(-1)?.[0]).toBe("5 more rows in the JSON export of this analysis");
  });
});

describe("describeBifurcation", () => {
  // Results stored before the service named the kind of each point.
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
  // The service refuses a map with a point it could not compute; a stored or imported one can still have a gap.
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

});

describe("describeSta", () => {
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

});

describe("describeIsi", () => {
  // The service gives the histogram, the mean and the variation together or none of them.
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
  it("draws no portrait of states whose samples do not pair up", () => {
    const nullclines = {
      var_names: ["v", "w"], nullcline_0: { variable: "v", points: [[0, 0], [1, 1]] },
      nullcline_1: { variable: "w", points: [[0, 0]] },
    } as unknown as NullclineResponse;
    expect(describePhase(run({ states: { v: [1], w: [] } }), nullclines)).toBeNull();
    expect(describePhase(run({ states: { v: [1, 2], w: [3] } }), nullclines)).toBeNull();
    expect(describePhase(run({ states: { v: [1], u: [2] } }), nullclines)).toBeNull();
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

  // Results stored before the comparison named its arithmetic, its first divergence and the spikes of both runs.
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
