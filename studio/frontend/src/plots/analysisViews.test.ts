// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the single-series analysis views on a real canvas

/**
 * Cases for the single-series analysis views, drawn on a real canvas.
 *
 * Each view is a function of its result, so a case calls it without mounting
 * the component. The cases that matter are the degenerate inputs — an empty
 * sweep, a histogram whose edges are one short, an elasticity that is
 * undefined — because a place that is no number leaves nothing on a canvas and
 * reports nothing.
 */

import { describe, expect, it } from "vitest";

import type {
  AnalysisResultMetadata,
  FreqResponse,
  HeatmapResponse,
  SensitivityResponse,
  SimulateResponse,
} from "../api/client";
import { PLOT_AXIS, PLOT_GRID } from "../simulationPlotCanvas";
import {
  drawBifurcationView,
  drawFICurveView,
  drawFrequencyResponseView,
  drawHeatmapView,
  drawIsiHistogramView,
  drawSensitivityView,
  drawSpikeTriggeredAverageView,
  heatmapArea,
} from "./analysisViews";
import { plotFrame, type PlotFrame } from "./plotFrame";
import { completedRun, extentOf, plotCanvas, type Drawing, type DrawnRect } from "./plotTestSupport";
import { PLOT_FONT } from "./plotText";

const FRAME = plotFrame(400, 300);
const BLUE = "#4fc3f7";
const VIOLET = "#ce93d8";
const RED = "#ff5252";
const NOTHING: Drawing = { texts: [], rects: [], lines: [], shapes: [] };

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

/**
 * Draw a view on a canvas of its own.
 *
 * @param view - The view.
 * @param result - What it draws.
 * @param frame - Where it may draw.
 * @returns What the canvas shows.
 */
function draw<Result>(view: (ctx: CanvasRenderingContext2D, frame: PlotFrame, result: Result) => void, result: Result, frame = FRAME): Drawing {
  const { ctx, drawn } = plotCanvas(frame.width, frame.height);
  view(ctx, frame, result);
  return drawn();
}

/** The texts of a drawing, in the order they were drawn. */
const labels = (drawing: Drawing): string[] => drawing.texts.map(({ text }) => text);

/** How wide a text is in the type of the plots. */
function widthOf(text: string): number {
  const { ctx } = plotCanvas(10, 10);
  ctx.font = PLOT_FONT;
  return ctx.measureText(text).width;
}

/** The texts that are no numbers, and whether they stand upwards. */
const namesOf = (drawing: Drawing): [string, boolean][] => drawing.texts.filter(({ text }) => !/^-?[0-9.]+$/.test(text))
  .map(({ text, upwards }) => [text, upwards]);

/** The points of every line in one colour, rounded to a thousandth of a pixel. */
const linesIn = (drawing: Drawing, colour: string): number[][][] => drawing.lines.filter((line) => line.colour === colour)
  .map(({ parts }) => parts.flat().map((point) => point.map((value) => Number(value.toFixed(3)))));

/** The filled rectangles in one colour. */
const filled = (drawing: Drawing, colour: string): DrawnRect[] => drawing.rects.filter((rect) => rect.colour === colour && !rect.outline);

/** Where a rectangle has its middle, rounded to a hundredth of a pixel. */
const middle = ({ x, y, width, height }: DrawnRect): number[] => [x + width / 2, y + height / 2].map((value) => Number(value.toFixed(2)));

describe("drawFICurveView", () => {
  it("draws the curve through its points and names both axes in the axis colour", () => {
    const drawing = draw(drawFICurveView, { analysis_metadata: METADATA, currents: [0, 1, 2], rates: [0, 10, 20] });

    // From 0 to a tenth above the peak, in a panel 260 high.
    expect(linesIn(drawing, BLUE)).toEqual([[[52, 268], [220, Number((268 - 2600 / 22).toFixed(3))], [388, Number((268 - 5200 / 22).toFixed(3))]]]);
    const names = drawing.texts.filter(({ text }) => !/^[0-9.]+$/.test(text));
    expect(names.map(({ text, colour, upwards }) => [text, colour, upwards])).toEqual([
      ["f (Hz)", PLOT_AXIS, true], ["I (model units)", PLOT_AXIS, false],
    ]);
  });

  it("marks a single measured point at its current and rate", () => {
    const drawing = draw(drawFICurveView, { analysis_metadata: METADATA, currents: [1], rates: [5] });

    expect(filled(drawing, BLUE).map(middle)).toEqual([[220, Number((8 + 260 * (1 - 5 / 5.5)).toFixed(2))]]);
    expect(linesIn(drawing, BLUE)).toEqual([]);
  });

  it("numbers the axis of a single point at the largest current there is", () => {
    const drawing = draw(drawFICurveView, { analysis_metadata: METADATA, currents: [Number.MAX_VALUE], rates: [5] });

    expect(labels(drawing)).toEqual(expect.arrayContaining(["1.73e+308", "1.79e+308"]));
  });

  it("says that an empty sweep has no points, and draws no axes for it", () => {
    const drawing = draw(drawFICurveView, { analysis_metadata: METADATA, currents: [], rates: [] });

    expect(labels(drawing)).toEqual(["No measured points"]);
    expect({ ...drawing, texts: [] }).toEqual(NOTHING);
  });
});

describe("drawIsiHistogramView", () => {
  /**
   * A run carrying the histogram given.
   *
   * @param histogram - The histogram to attach, or `null` for none.
   * @returns The run.
   */
  function runWith(histogram: { counts: number[]; edges: number[] } | null): SimulateResponse {
    return completedRun({ v: [-65] }, histogram === null ? {} : { stats: { rate_hz: 12, isi_mean_ms: 10, isi_cv: 0, isi_histogram: histogram } });
  }

  it("draws one bar per count, as wide as its bin and as high as its count", () => {
    const drawing = draw(drawIsiHistogramView, runWith({ counts: [2, 5, 1], edges: [0, 10, 20, 30] }));

    const bars = filled(drawing, BLUE);
    expect(bars.map(({ x, width }) => [x, width])).toEqual([[52, 111], [164, 111], [276, 111]]);
    [2, 5, 1].forEach((count, i) => {
      expect(bars[i]?.height).toBeCloseTo((count / 5.5) * 260, 3);
      expect((bars[i]?.y ?? 0) + (bars[i]?.height ?? 0)).toBeCloseTo(268, 3);
      expect(bars[i]?.opacity).toBeCloseTo(0.6, 5);
    });
    expect(namesOf(drawing)).toEqual([["count", true], ["ISI (ms)", false]]);
  });

  it("draws nothing for a run with no histogram", () => {
    expect(draw(drawIsiHistogramView, runWith(null))).toEqual(NOTHING);
  });

  it("draws its axes from 0 to 1 and no bar for a histogram without a bin", () => {
    const drawing = draw(drawIsiHistogramView, runWith({ counts: [], edges: [] }));

    expect(filled(drawing, BLUE)).toEqual([]);
    expect(namesOf(drawing)).toEqual([["count", true], ["ISI (ms)", false]]);
    expect(drawing).toEqual(draw(drawIsiHistogramView, runWith({ counts: [], edges: [0, 1] })));
  });

  it("gives the last bar one pixel when the edges are one short", () => {
    // A server sending one edge per count leaves the final bar without a
    // right-hand edge. It used to be drawn with a NaN width, which draws
    // nothing and reports nothing.
    const bars = filled(draw(drawIsiHistogramView, runWith({ counts: [2, 5, 1], edges: [0, 10, 20] })), BLUE);

    expect(bars.map(({ x, width }) => [x, width])).toEqual([[52, 167], [220, 167], [388, 1]]);
  });
});

describe("drawBifurcationView", () => {
  it("marks every attractor value it was given at its parameter", () => {
    const drawing = draw(drawBifurcationView, {
      analysis_metadata: METADATA, attractors: [[-60, -50], [-55]], param_name: "I", param_values: [0, 1],
    });

    // Two marks at the left edge, 5 % of the range from the bottom and the top, and one at the right in the middle.
    const inset = 260 * (0.5 / 11);
    expect(filled(drawing, BLUE).map(middle)).toEqual([[52, 268 - inset], [52, 8 + inset], [388, 138]].map((point) =>
      point.map((value) => Number(value.toFixed(2)))));
    for (const { width, height } of filled(drawing, BLUE)) {
      expect(width).toBeCloseTo(2, 3);
      expect(height).toBeCloseTo(2, 3);
    }
    expect(namesOf(drawing)).toEqual([["V attractor", true], ["I", false]]);
  });

  it.each([-60, 1e17, -1e308])("marks the attractor %d in the middle when there is no other", (value) => {
    const drawing = draw(drawBifurcationView, { analysis_metadata: METADATA, attractors: [[value], [value]], param_name: "I", param_values: [0, 1] });

    expect(filled(drawing, BLUE).map(middle)).toEqual([[52, 138], [388, 138]]);
  });

  it("marks attractors and parameters that are farther apart than the largest number", () => {
    const drawing = draw(drawBifurcationView, {
      analysis_metadata: METADATA, attractors: [[-1.7e308], [0], [1.7e308]], param_name: "I", param_values: [-1.6e308, 0, 1.6e308],
    });

    // The vertical axis reaches as far as numbers do, on both sides.
    const off = 130 * (1.7e308 / Number.MAX_VALUE);
    expect(filled(drawing, BLUE).map(middle)).toEqual([[52, 138 + off], [220, 138], [388, 138 - off]].map((point) =>
      point.map((value) => Number(value.toFixed(2)))));
  });

  it("marks the attractors of a sweep of one value at the left edge, and those of an empty sweep nowhere", () => {
    const sweep = (param_values: number[], attractors: number[][]) => draw(drawBifurcationView, { analysis_metadata: METADATA, attractors, param_name: "I", param_values });
    const single = sweep([3], [[-60]]), empty = sweep([], []);

    expect(filled(single, BLUE).map(middle)).toEqual([[52, 138]]);
    expect(filled(empty, BLUE)).toEqual([]);
    for (const drawing of [single, empty]) expect(namesOf(drawing)).toEqual([["V attractor", true], ["I", false]]);
    // Without a value of the parameter its axis goes from nought to one.
    const figures = empty.texts.filter(({ text, upwards }) => !upwards && text !== "I").map(({ text }) => Number(text));
    expect(figures.every(Number.isFinite)).toBe(true);
    expect(figures).toEqual(expect.arrayContaining([0.2, 0.8]));
  });

  it("draws the others when a sweep point has no attractors recorded for it", () => {
    const drawing = draw(drawBifurcationView, {
      analysis_metadata: METADATA, attractors: [[-60]], param_name: "I", param_values: [0, 1, 2],
    });

    expect(filled(drawing, BLUE).map(middle)).toEqual([[52, 138]]);
  });

  it("keeps axes that can be read when every run of the sweep was too short for an attractor", () => {
    const drawing = draw(drawBifurcationView, {
      analysis_metadata: METADATA, attractors: [[], []], param_name: "I", param_values: [0, 1],
    });

    expect(filled(drawing, BLUE)).toEqual([]);
    expect(namesOf(drawing)).toEqual([["V attractor", true], ["I", false]]);
    // Without a value to go by, the axis spans the usual range of a membrane.
    const ticks = drawing.texts.filter(({ text, upwards }) => !upwards && text !== "I").map(({ text }) => Number(text));
    expect(ticks.every(Number.isFinite)).toBe(true);
    expect(ticks).toEqual(expect.arrayContaining([-50, 0]));
  });
});

describe("drawHeatmapView", () => {
  const map: HeatmapResponse = {
    analysis_metadata: METADATA, param_x: "a", param_y: "b", x_values: [0, 1], y_values: [0, 1],
    rates: [[0, 10], [15, 20]], rate_min: 0, rate_max: 20,
  };
  /** The cells: the filled rectangles after the ground of the panel. */
  const cells = (drawing: Drawing) => drawing.rects.filter(({ outline }) => !outline).slice(1);

  it("fills one cell per grid position, the first row at the bottom, from blue to red", () => {
    const drawing = draw(drawHeatmapView, map);

    // Half of a map 336 wide and 246 high below the row for its range, and one pixel more so that no seam shows.
    expect(cells(drawing).map(({ colour, x, y, width, height }) => [colour, x, y, width, height])).toEqual([
      ["#1400ff", 52, 145, 169, 124], ["#78199b", 220, 145, 169, 124], ["#aa2569", 52, 22, 169, 124], ["#dc3237", 220, 22, 169, 124],
    ]);
    // A click on the map is read with the same rectangle.
    expect(heatmapArea(FRAME)).toEqual({ left: 52, top: 22, width: 336, height: 246 });
    // Both parameters are named along their axes, the vertical one upwards.
    expect(drawing.texts.filter(({ text }) => text === "a" || text === "b").map(({ text, upwards }) => [text, upwards])).toEqual([["b", true], ["a", false]]);
  });

  it("numbers both axes also where a parameter is swept downwards", () => {
    const drawing = draw(drawHeatmapView, { ...map, x_values: [-1, -7], y_values: [-2, -10] });

    // The first value stands at the left and at the bottom, and each number at its place between.
    const numbers = drawing.texts.filter(({ text }) => /^-\d+$/.test(text));
    const below = numbers.filter(({ at: [, y] }) => y > 268), beside = numbers.filter(({ at: [, y] }) => y <= 268);
    expect(below.map(({ text }) => text)).toEqual(["-1", "-2", "-3", "-4", "-5", "-6", "-7"]);
    expect(beside.map(({ text }) => text)).toEqual(["-4", "-6", "-8"]);
    // The last one is moved to the left, so that it ends on the canvas.
    below.slice(0, 6).forEach(({ at: [x], width }, i) => { expect(x + width / 2).toBeCloseTo(52 + 56 * i, 2); });
    beside.forEach(({ at: [, y] }, i) => { expect(y).toBeCloseTo(268 - 61.5 * (i + 1) + 3, 2); });
  });

  it("distinguishes a missing row from measured silence and labels the measured range", () => {
    const drawing = draw(drawHeatmapView, { ...map, rates: [[0, 10]] });

    expect(cells(drawing).map(({ colour, y }) => [colour, y])).toEqual([["#1400ff", 145], ["#dc3237", 145]]);
    expect(labels(drawing)).toContain("firing rate 0–10 Hz, 2 unavailable");
  });

  it("labels empty maps and preserves sub-Hz constant measurements", () => {
    const quiet = { ...map, x_values: [1, 2], y_values: [3, 4], rates: [[0.25, 0.25], [0.25, 0.25]], rate_min: 0.25, rate_max: 0.25 };

    const empty = draw(drawHeatmapView, { ...quiet, x_values: [], rates: [] });
    expect(labels(empty)).toEqual(["No measured firing rates"]);
    expect(empty.texts[0]?.width).toBeCloseTo(widthOf("No measured firing rates"), 2);
    expect({ ...empty, texts: [] }).toEqual(NOTHING);

    const steady = draw(drawHeatmapView, quiet);
    expect(labels(steady)).toContain("firing rate 0.25–0.25 Hz");
    expect(cells(steady).map(({ colour }) => colour)).toEqual(["#1400ff", "#1400ff", "#1400ff", "#1400ff"]);
  });
});

describe("drawSensitivityView", () => {
  /** A result with these elasticities. */
  const result = (sensitivities: SensitivityResponse["sensitivities"], base_rate = 12): SensitivityResponse =>
    ({ analysis_metadata: METADATA, base_rate, sensitivities });

  it("draws a bar for each defined elasticity, in proportion, and its value behind it", () => {
    const drawing = draw(drawSensitivityView, result([{ param: "tau", sensitivity: 0.5 }, { param: "g", sensitivity: 0.25 }], 100 / 3));

    // The bars begin behind the longer name, and the longest one leaves room for its value.
    const left = 4 + widthOf("tau") + 6;
    const longest = 388 - left - widthOf("0.500") - 5;
    const bars = filled(drawing, BLUE);
    [[left, 23, longest], [left, 45, longest / 2]].forEach(([x = NaN, y = NaN, width = NaN], i) => {
      expect(bars[i]).toMatchObject({ y, height: 20 });
      expect(bars[i]?.x).toBeCloseTo(x, 2);
      expect(bars[i]?.width).toBeCloseTo(width, 2);
    });
    expect(bars).toHaveLength(2);
    const values = drawing.texts.filter(({ text }) => /^0\.\d{3}$/.test(text));
    expect(values.map(({ text }) => text)).toEqual(["0.500", "0.250"]);
    values.forEach(({ at: [x, y] }, i) => {
      expect(x).toBeCloseTo((bars[i]?.x ?? NaN) + (bars[i]?.width ?? NaN) + 5, 2);
      expect(y).toBe((bars[i]?.y ?? NaN) + 13);
    });
    expect(drawing.texts[0]).toMatchObject({ text: "base rate: 33.33 Hz (elasticity |Δrate/Δp|·|p|/rate)", at: [4, 18] });
    // Each name ends at its bar.
    for (const [i, name] of ["tau", "g"].entries()) {
      const label = drawing.texts.find(({ text }) => text === name);
      expect((label?.at[0] ?? NaN) + (label?.width ?? NaN)).toBeCloseTo(left - 6, 2);
      expect(label?.at[1]).toBe((bars[i]?.y ?? NaN) + 13);
    }
  });

  it("gives long names two fifths of the panel at most", () => {
    const param = "recovery_time_constant_of_the_slow_adaptation_current";
    const drawing = draw(drawSensitivityView, result([{ param, sensitivity: 0.5 }]));

    expect(drawing.texts.find(({ text }) => text === param)?.width).toBeCloseTo(384 * 0.4, 0);
    expect(filled(drawing, BLUE)[0]?.x).toBeCloseTo(4 + 384 * 0.4 + 6, 2);
  });

  it("writes the reason instead of a bar when the elasticity is undefined", () => {
    // A zero-length bar would read as an insensitive parameter, which is a
    // different statement from one whose elasticity does not exist.
    const drawing = draw(drawSensitivityView, result([{ param: "tau", reason: "zero base rate", sensitivity: null }], 0));

    expect(drawing.rects).toEqual([]);
    expect(labels(drawing)).toContain("undefined: zero base rate");
  });

  it("says so when an undefined elasticity carries no reason", () => {
    expect(labels(draw(drawSensitivityView, result([{ param: "tau", sensitivity: null }], 0)))).toContain("undefined: no reason given");
  });

  it("draws nothing at all for an empty result", () => {
    expect(draw(drawSensitivityView, result([], 1))).toEqual(NOTHING);
  });

  it("draws at most fifteen parameters, as many as have a row, and says that there are more", () => {
    /** Draw this many parameters. */
    const drawn = (count: number, frame = FRAME) =>
      draw(drawSensitivityView, result(Array.from({ length: count }, (_, i) => ({ param: `p${String(i)}`, sensitivity: 1 })), 1), frame);

    const many = drawn(40);
    const bars = filled(many, BLUE);
    expect(bars).toHaveLength(15);
    // The last one ends a pixel above the room for the sentence.
    expect(Math.max(...bars.map(({ y, height }) => y + height))).toBeCloseTo(300 - 32 - 1, 2);
    expect(labels(many)).toContain("p14");
    expect(labels(many)).not.toContain("p15");
    expect(many.texts.find(({ text }) => text.startsWith("the first"))).toMatchObject({
      text: "the first 15 of 40 parameters; all are in the data table", at: [4, 300 - 32 + 18],
    });

    // Nine rows of 14 fit under the row for the base rate.
    const low = drawn(15, plotFrame(400, 190));
    expect(filled(low, BLUE)).toHaveLength(9);
    expect(labels(low)).toContain("the first 9 of 15 parameters; all are in the data table");
    expect(filled(drawn(1, plotFrame(400, 60)), BLUE)).toHaveLength(1);
    expect(labels(drawn(15)).some((label) => label.startsWith("the first"))).toBe(false);
  });
});

describe("drawFrequencyResponseView", () => {
  /** Wide enough for its sentences: what leaves the canvas is not drawn. */
  const wide = plotFrame(700, 300);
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

  it("draws the measured gain and phase lag on a log frequency axis, naming the drive", () => {
    const drawing = draw(drawFrequencyResponseView, sweep, wide);

    // 1 to 100 Hz on 636 pixels: 10 Hz lies in the middle. The first frequency has no estimate.
    expect(linesIn(drawing, BLUE)).toEqual([[[370, Number((22 + 136 * (1 - 8 / 8.8)).toFixed(3))], [688, Number((22 + 136 * (1 - 2 / 8.8)).toFixed(3))]]]);
    expect(linesIn(drawing, VIOLET)).toEqual([[[370, Number((178 + 90 * (168 / 360)).toFixed(3))], [688, Number((178 + 90 * (105 / 360)).toFixed(3))]]]);
    const texts = labels(drawing);
    // What each panel shows stands right above it.
    expect(drawing.texts.filter(({ text }) => text.includes(" · ")).map(({ text, at }) => [text, ...at])).toEqual([
      ["gain (Hz per unit) · bias 10, depth 0.5: I = bias · (1 + depth · sin 2πft)", 52, 22 - 4],
      ["phase lag (°) · signed drive maximum", 52, 178 - 4],
    ]);
    expect(texts).toContain("frequency (Hz, log)");
    // Decade labels, not log10 values.
    const below = drawing.texts.filter(({ at: [, y] }) => y === 280).map(({ text }) => text);
    expect(below).toEqual(["1", "2", "5", "10", "20", "50", "100"]);
    // Both panels have their gridlines at these frequencies and nowhere else.
    const upright = linesIn(drawing, PLOT_GRID).filter(([a, b]) => a?.[0] === b?.[0]).map(([a]) => a?.[0]);
    const places = [1, 2, 5, 10, 20, 50, 100].map((frequency) => Number((52 + 318 * Math.log10(frequency)).toFixed(3)));
    expect(upright).toEqual([...places, ...places]);
    // The upper one leaves its numbers to the lower one.
    expect(texts.filter((text) => text === "20")).toHaveLength(1);
  });

  it("has no gridline outside the measured frequencies", () => {
    const drawing = draw(drawFrequencyResponseView, { ...sweep, frequencies_hz: [2.1, 10, 30], gain: [1, 8, 2] }, wide);

    expect(drawing.texts.filter(({ at: [, y] }) => y === 280).map(({ text }) => text)).toEqual(["5", "10", "20"]);
  });

  it("names the positive sine peak for a result stored before results named their phase reference", () => {
    const stored: FreqResponse = { ...sweep };
    delete stored.phase_reference;

    expect(labels(draw(drawFrequencyResponseView, stored))).toContain("phase lag (°) · positive sine peak (legacy)");
    // On a narrow plot it takes two rows, right above the lower panel and clear of the upper one.
    const narrow = draw(drawFrequencyResponseView, stored, plotFrame(320, 300));
    const [upper, lower] = narrow.rects.filter(({ outline }) => outline);
    if (!upper || !lower) throw new Error("Expected two panels");
    const rows = narrow.texts.filter(({ at: [, y] }) => y > upper.y + upper.height && y < lower.y);
    expect(rows.map(({ text, at: [, y] }) => [text, y])).toEqual([["phase lag (°) · positive sine peak", lower.y - 18], ["(legacy)", lower.y - 4]]);
    expect(lower.y - upper.y - upper.height).toBe(6 + 2 * 14);
  });

  it("explains phase without drawing a stroke across an unavailable estimate", () => {
    const drawing = draw(drawFrequencyResponseView, { ...sweep, frequencies_hz: [20, 20, 20], phase_lag_deg: [null, null, null] });

    expect(labels(drawing)).toContain("No phase estimate in this sweep.");
    expect(linesIn(drawing, VIOLET)).toEqual([]);
    // One frequency has no width of its own; its gains stand in the middle.
    expect(linesIn(drawing, BLUE).flat().map(([x]) => x)).toEqual([220, 220]);
  });

  it("says what to change when no frequency was measured", () => {
    const drawing = draw(drawFrequencyResponseView, { ...sweep, gain: [null, null, null], phase_lag_deg: [null, null, null] }, wide);

    expect(labels(drawing)).toEqual([
      "bias 10, depth 0.5: I = bias · (1 + depth · sin 2πft)",
      "No drive frequency fits a whole cycle in this run. Lengthen the run.",
    ]);
    expect({ ...drawing, texts: [] }).toEqual(NOTHING);
  });
});

describe("drawSpikeTriggeredAverageView", () => {
  it("draws the average, rules the spike itself and names the sample size", () => {
    const drawing = draw(drawSpikeTriggeredAverageView, { variable: "v", average: [-65, -60, -20, -60], n_spikes: 7, left_out: 2, half_window_ms: 10, time_ms: [-10, -5, 0, 5] });

    expect(namesOf(drawing)).toEqual([["STA (7 of 9 spikes, window ±10 ms)", false], ["v", true], ["time from the spike (ms)", false]]);
    expect(drawing.texts[0]?.at).toEqual([52, 18]);
    expect(linesIn(drawing, BLUE).map((points) => points.map(([x]) => x))).toEqual([[52, 164, 276, 388]]);
    const rules = drawing.shapes.filter(({ colour }) => colour === RED);
    expect(rules).toHaveLength(1);
    const rule = extentOf(rules[0]?.parts ?? []);
    expect(rule.x + rule.width / 2).toBeCloseTo(276, 2);
    expect(rule.y).toBeCloseTo(22, 2);
    // Down to the lower edge at 268, where the last three pixels are a gap between two dashes.
    expect(rule.height).toBeCloseTo(243, 0);
  });

  it.each([-65, 1e17, 1e308])("draws an average that is %d all the time in the middle of its panel", (value) => {
    const drawing = draw(drawSpikeTriggeredAverageView, { variable: "v", average: [value, value], n_spikes: 2, left_out: 0, half_window_ms: 5, time_ms: [-5, 5] });

    expect(linesIn(drawing, BLUE)).toEqual([[[52, 22 + 123], [388, 22 + 123]]]);
  });

  it("draws nothing for an empty average", () => {
    expect(draw(drawSpikeTriggeredAverageView, { variable: "v", average: [], n_spikes: 0, left_out: 1, half_window_ms: 5, time_ms: [] })).toEqual(NOTHING);
  });
});

it("draws the grid of every view in the grid colour, under what it measures", () => {
  const drawing = draw(drawFICurveView, { analysis_metadata: METADATA, currents: [0, 1], rates: [0, 5] });

  expect(drawing.lines.map(({ colour }) => colour).indexOf(BLUE)).toBe(drawing.lines.length - 1);
  expect(drawing.lines.slice(0, -1).every(({ colour }) => colour === PLOT_GRID)).toBe(true);
});
