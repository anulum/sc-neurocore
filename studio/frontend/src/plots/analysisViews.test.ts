// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

/**
 * Cases for the single-series analysis views.
 *
 * None of these could be reached before without mounting the component and
 * driving the store. The cases that matter are the degenerate inputs — an
 * empty sweep, a histogram whose edges are one short, an elasticity that is
 * undefined — because those are what produced silent `NaN` geometry.
 */

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, FreqResponse, SimulateResponse } from "../api/client";
import { PLOT_AXIS } from "../simulationPlotCanvas";
import {
  drawBifurcationView,
  drawFICurveView,
  drawFrequencyResponseView,
  drawHeatmapView,
  drawIsiHistogramView,
  drawSensitivityView,
  drawSpikeTriggeredAverageView,
} from "./analysisViews";
import { drewNonFinite, mockPlotContext } from "./mockPlotContext";
import { plotFrame } from "./plotFrame";

const FRAME = plotFrame(400, 300);

/** Analysis metadata is required by the types and read by none of these views. */
const METADATA: AnalysisResultMetadata = {
  analysis_type: "test",
  evidence_classification: "analysis",
  input_sha256: "a".repeat(64),
  output_keys: [],
  result_sha256: "b".repeat(64),
  schema_version: "studio.analysis-result.v1",
  source: "model",
  status: "completed",
};

describe("drawFICurveView", () => {
  it("labels the axis and draws the curve", () => {
    const recording = mockPlotContext();

    drawFICurveView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      currents: [0, 1, 2],
      rates: [0, 10, 20],
    });

    expect(recording.texts.map((t) => t.text)).toContain("f (Hz)");
    expect(recording.texts.map((t) => t.text)).toContain("I (model units)");
    expect(recording.path.length).toBeGreaterThan(0);
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("marks a single measured point at its current and rate", () => {
    const recording = mockPlotContext();

    drawFICurveView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      currents: [1],
      rates: [5],
    });

    const marker = recording.rects.find((rect) => rect.fill === "#4fc3f7");
    if (!marker) throw new Error("Single measurement is invisible");
    expect(marker.x + marker.width / 2).toBeCloseTo(FRAME.left + FRAME.plotWidth / 2);
    const height = FRAME.height - FRAME.top - FRAME.bottom - 14;
    expect(marker.y + marker.height / 2).toBeCloseTo(FRAME.top + height * (1 - 5 / 5.5));
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("draws finite geometry for an empty sweep", () => {
    const recording = mockPlotContext();

    drawFICurveView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      currents: [],
      rates: [],
    });

    expect(recording.texts.map((t) => t.text)).toContain("No measured points");
    expect(recording.path).toHaveLength(0);
    expect(drewNonFinite(recording)).toBe(false);
  });
});

describe("drawIsiHistogramView", () => {
  /**
   * A run carrying the histogram given.
   *
   * @param histogram - The histogram to attach, or `null` for none.
   * @returns A run with only what this view reads.
   */
  function runWith(histogram: { counts: number[]; edges: number[] } | null): SimulateResponse {
    return { stats: { isi_histogram: histogram } } as SimulateResponse;
  }

  it("draws one bar per count", () => {
    const recording = mockPlotContext();

    drawIsiHistogramView(recording.ctx, FRAME, runWith({
      counts: [2, 5, 1],
      edges: [0, 10, 20, 30],
    }));

    expect(recording.rects.filter((r) => r.fill === "rgba(79, 195, 247, 0.6)")).toHaveLength(3);
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("draws nothing for a run with no histogram", () => {
    const recording = mockPlotContext();

    drawIsiHistogramView(recording.ctx, FRAME, runWith(null));

    expect(recording.rects).toEqual([]);
    expect(recording.texts).toEqual([]);
  });

  it("gives the last bar zero width when the edges are one short", () => {
    // A server sending one edge per count leaves the final bar without a
    // right-hand edge. It used to be drawn with a NaN width, which draws
    // nothing and reports nothing.
    const recording = mockPlotContext();

    drawIsiHistogramView(recording.ctx, FRAME, runWith({
      counts: [2, 5, 1],
      edges: [0, 10, 20],
    }));

    expect(drewNonFinite(recording)).toBe(false);
    const bars = recording.rects.filter((r) => r.fill === "rgba(79, 195, 247, 0.6)");
    expect(bars).toHaveLength(3);
    expect(bars[2]?.width).toBe(1);
  });
});

describe("drawBifurcationView", () => {
  it("marks every attractor value it was given", () => {
    const recording = mockPlotContext();

    drawBifurcationView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      attractors: [[-60, -50], [-55]],
      param_name: "I",
      param_values: [0, 1],
    });

    expect(recording.rects.filter((r) => r.width === 2 && r.height === 2)).toHaveLength(3);
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("survives a sweep point with no attractors recorded for it", () => {
    const recording = mockPlotContext();

    drawBifurcationView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      attractors: [[-60]],
      param_name: "I",
      param_values: [0, 1, 2],
    });

    expect(drewNonFinite(recording)).toBe(false);
  });
});

describe("drawHeatmapView", () => {
  it("fills one cell per grid position", () => {
    const recording = mockPlotContext();

    drawHeatmapView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      param_x: "a",
      param_y: "b",
      rate_max: 20,
      rate_min: 0,
      rates: [[0, 10], [15, 20]],
      x_values: [0, 1],
      y_values: [0, 1],
    });

    const cells = recording.rects.filter((r) => r.fill.startsWith("rgb("));
    expect(cells).toHaveLength(4);
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("distinguishes a missing row from measured silence and labels the measured range", () => {
    const recording = mockPlotContext();

    drawHeatmapView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      param_x: "a",
      param_y: "b",
      rate_max: 20,
      rate_min: 0,
      rates: [[0, 10]],
      x_values: [0, 1],
      y_values: [0, 1],
    });

    expect(drewNonFinite(recording)).toBe(false);
    expect(recording.rects.filter((r) => r.fill.startsWith("rgb(")).map(r => r.fill))
      .toEqual(["rgb(20,0,255)", "rgb(220,50,55)"]);
    expect(recording.texts.map(t => t.text)).toContain("b vs a  (0–10 Hz, 2 unavailable)");
  });

  it("labels empty maps and preserves sub-Hz constant measurements", () => {
    const map = {
      analysis_metadata: METADATA, param_x: "a", param_y: "b",
      x_values: [1, 2], y_values: [3, 4], rates: [[0.25, 0.25], [0.25, 0.25]],
      rate_min: 0.25, rate_max: 0.25,
    };
    const empty = mockPlotContext();
    drawHeatmapView(empty.ctx, FRAME, { ...map, x_values: [], rates: [] });
    expect(empty.texts.map(t => t.text)).toContain("No measured firing rates");
    expect(empty.rects).toHaveLength(0);
    const steady = mockPlotContext();
    drawHeatmapView(steady.ctx, FRAME, map);
    expect(steady.texts.map(t => t.text)).toContain("b vs a  (0.25–0.25 Hz)");
    expect(steady.rects.filter(r => r.fill === "rgb(20,0,255)")).toHaveLength(4);
  });
});

describe("drawSensitivityView", () => {
  it("draws a bar for a defined elasticity", () => {
    const recording = mockPlotContext();

    drawSensitivityView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      base_rate: 12,
      sensitivities: [{ param: "tau", sensitivity: 0.5 }],
    });

    expect(recording.rects.filter((r) => r.fill === "rgba(79,195,247,0.6)")).toHaveLength(1);
    expect(recording.texts.map((t) => t.text)).toContain("0.500");
  });

  it("writes the reason instead of a bar when the elasticity is undefined", () => {
    // A zero-length bar would read as an insensitive parameter, which is a
    // different statement from one whose elasticity does not exist.
    const recording = mockPlotContext();

    drawSensitivityView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      base_rate: 0,
      sensitivities: [{ param: "tau", reason: "zero base rate", sensitivity: null }],
    });

    expect(recording.rects.filter((r) => r.fill === "rgba(79,195,247,0.6)")).toEqual([]);
    expect(recording.texts.map((t) => t.text)).toContain("undefined: zero base rate");
  });

  it("says so when an undefined elasticity carries no reason", () => {
    const recording = mockPlotContext();

    drawSensitivityView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      base_rate: 0,
      sensitivities: [{ param: "tau", sensitivity: null }],
    });

    expect(recording.texts.map((t) => t.text)).toContain("undefined: no reason given");
  });

  it("draws nothing at all for an empty result", () => {
    const recording = mockPlotContext();

    drawSensitivityView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      base_rate: 1,
      sensitivities: [],
    });

    expect(recording.texts).toEqual([]);
  });

  it("draws at most fifteen parameters", () => {
    const recording = mockPlotContext();

    drawSensitivityView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      base_rate: 1,
      sensitivities: Array.from({ length: 40 }, (_, index) => ({
        param: `p${String(index)}`,
        sensitivity: 1,
      })),
    });

    expect(recording.rects.filter((r) => r.fill === "rgba(79,195,247,0.6)")).toHaveLength(15);
  });
});

describe("drawFrequencyResponseView", () => {
  const sweep: FreqResponse = {
    amplitude: 5,
    analysis_metadata: METADATA,
    bias: 10,
    cycles: [0, 2, 20],
    depth: 0.5,
    frequencies_hz: [1, 10, 100],
    gain: [null, 8, 2],
    modulation_hz: [null, 40, 10],
    phase_lag_deg: [null, 12, 75],
    phase_reference: "signed-drive-maximum",
    rates: [null, 60, 55],
    vector_strength: [null, 0.3, 0.1],
  };

  it("draws gain and phase lag on a log frequency axis, naming the drive", () => {
    const recording = mockPlotContext();

    drawFrequencyResponseView(recording.ctx, FRAME, sweep);

    const texts = recording.texts.map((t) => t.text);
    expect(texts).toContain("gain (Hz per unit) · bias 10, depth 0.5: I = bias · (1 + depth · sin 2πft)");
    expect(texts).toContain("phase lag (°) · signed drive maximum");
    expect(texts).toContain("freq (Hz, log)");
    // Decade labels, not log10 values.
    expect(texts).toEqual(expect.arrayContaining(["1", "10", "100"]));
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("names the positive sine peak for a result stored before results named their phase reference", () => {
    const recording = mockPlotContext();
    const stored: FreqResponse = { ...sweep };
    delete stored.phase_reference;

    drawFrequencyResponseView(recording.ctx, FRAME, stored);

    expect(recording.texts.map((entry) => entry.text)).toContain("phase lag (°) · positive sine peak (legacy)");
  });

  it("explains phase without drawing a stroke across an unavailable estimate", () => {
    const recording = mockPlotContext();
    drawFrequencyResponseView(recording.ctx, FRAME, {
      ...sweep, frequencies_hz: [20, 20, 20], phase_reference: "signed-drive-maximum",
      phase_lag_deg: [null, null, null],
    });
    expect(recording.texts.map((t) => t.text)).toContain("No phase estimate in this sweep.");
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("says what to change when no frequency was measured", () => {
    const recording = mockPlotContext();

    drawFrequencyResponseView(recording.ctx, FRAME, { ...sweep, gain: [null, null, null], phase_lag_deg: [null, null, null] });

    expect(recording.texts.map((t) => t.text)).toContain(
      "No drive frequency fits a whole cycle in this run. Lengthen the run.",
    );
  });
});

describe("drawSpikeTriggeredAverageView", () => {
  it("rules the spike itself and names the sample size", () => {
    const recording = mockPlotContext();

    drawSpikeTriggeredAverageView(recording.ctx, FRAME, {
      variable: "v",
      average: [-65, -60, -20, -60],
      n_spikes: 7,
      time_ms: [-10, -5, 0, 5],
    });

    expect(recording.texts.map((t) => t.text)).toContain("STA (n=7 spikes)");
    expect(recording.strokes).toContain("#ff5252");
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("draws nothing for an empty average", () => {
    const recording = mockPlotContext();

    drawSpikeTriggeredAverageView(recording.ctx, FRAME, {
      variable: "v",
      average: [],
      n_spikes: 0,
      time_ms: [],
    });

    expect(recording.texts).toEqual([]);
    expect(recording.path).toEqual([]);
  });
});

describe("every analysis view", () => {
  it("uses the axis colour for its own labels", () => {
    const recording = mockPlotContext();

    drawFICurveView(recording.ctx, FRAME, {
      analysis_metadata: METADATA,
      currents: [0, 1],
      rates: [0, 5],
    });

    expect(recording.texts.find((t) => t.text === "f (Hz)")?.fill).toBe(PLOT_AXIS);
  });
});
