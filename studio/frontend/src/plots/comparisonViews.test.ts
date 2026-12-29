// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the views that draw several runs, on a real canvas

/** Cases for the views that draw more than one run, on a real canvas. */

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, PrecisionEventComparison, PrecisionResponse, SimulateResponse } from "../api/client";
import { startCandidateTestServer } from "../candidateTestServer";
import { PLOT_AXIS, PLOT_COLORS, PLOT_GRID } from "../simulationPlotCanvas";
import {
  drawCompareView,
  drawMultiModelView,
  drawPrecisionView,
} from "./comparisonViews";
import { plotFrame, type PlotFrame } from "./plotFrame";
import { completedRun, plotCanvas, type Area, type Drawing, type DrawnText } from "./plotTestSupport";

const FRAME = plotFrame(400, 300);
const RED = "#ff5252";

/** Analysis metadata is required by the types and read by none of these views. */
const METADATA: AnalysisResultMetadata = {
  analysis_type: "test", evidence_classification: "analysis", input_sha256: "a".repeat(64), output_keys: [],
  result_sha256: "b".repeat(64), schema_version: "studio.analysis-result.v1", source: "model", status: "completed",
};

/**
 * A run of one state.
 *
 * @param values - The samples of v.
 * @param model_name - The model it names.
 * @returns The run.
 */
const run = (values: number[], model_name = "LIF"): SimulateResponse => completedRun({ v: values }, { model_name });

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

/** The panels, from top to bottom. */
const panels = (drawing: Drawing): Area[] => drawing.rects.filter(({ outline }) => outline);

/** The points of every line that is no part of a grid, rounded to a hundredth of a pixel, with its colour. */
const traces = (drawing: Drawing): [string, number[][]][] => drawing.lines.filter(({ colour }) => colour !== PLOT_GRID)
  .map(({ colour, parts }) => [colour, parts.flat().map((point) => point.map((value) => Number(value.toFixed(2))))]);

/**
 * Give the height of samples in a panel, 5 % of their range inside each edge.
 *
 * @param values - The samples; the axis spans the least and the greatest of them.
 * @param panel - The panel.
 * @param pad - How much further the axis goes on each side, as a part of the range.
 * @returns Each sample's place, rounded to a hundredth of a pixel.
 */
function heights(values: number[], panel: Area, pad = 0.05): number[] {
  const low = Math.min(...values), range = Math.max(...values) - low;
  return values.map((value) => Number((panel.y + panel.height * (1 - (value - low + pad * range) / (range * (1 + 2 * pad)))).toFixed(2)));
}

describe("drawCompareView", () => {
  it("draws both runs, each on a scale of its own, and labels them with their model and rate", () => {
    const [a, b] = [[-65, -60, -20], [-70, -68, -30]];

    const first = run(a, "AdEx");
    const drawing = draw(drawCompareView, { analysis_metadata: METADATA,
      a: { ...first, stats: { ...first.stats, rate_hz: 100 / 3 } }, b: run(b, "Izhikevich") });

    const [upper, lower] = panels(drawing);
    if (!upper || !lower) throw new Error("Expected two panels");
    // Each has a row for its name above it, and the upper one has a row for its numbers below it.
    expect([upper.y, lower.y - upper.y - upper.height, lower.height - upper.height, 300 - lower.y - lower.height]).toEqual([22, 32, 0, 32]);
    expect(traces(drawing)).toEqual([
      [PLOT_COLORS[0], heights(a, upper).map((y, i) => [52 + 168 * i, y])],
      [PLOT_COLORS[1], heights(b, lower).map((y, i) => [52 + 168 * i, y])],
    ]);
    const named = drawing.texts.filter(({ text }) => /^[AB]: /.test(text));
    expect(named.map(({ text, colour, at: [, y] }) => [text, colour, y])).toEqual([
      ["A: AdEx (33.33 Hz)", PLOT_COLORS[0], upper.y - 4], ["B: Izhikevich (12 Hz)", PLOT_COLORS[1], lower.y - 4],
    ]);
  });

  it.each([[-65, 0], [1e17, -1e308]])("draws states that are %d and %d all the time in the middle of their panels", (a, b) => {
    const drawing = draw(drawCompareView, { analysis_metadata: METADATA, a: run([a, a]), b: run([b, b]) });

    const middles = panels(drawing).map(({ y, height }) => y + height / 2);
    expect(traces(drawing).map(([, points]) => points.map(([, y]) => y))).toEqual(middles.map((y) => [y, y]));
  });

  it("labels a run with no model name as custom", () => {
    const unnamed = run([-70, -68]);
    delete unnamed.model_name;

    expect(labels(draw(drawCompareView, { analysis_metadata: METADATA, a: run([-65, -60], ""), b: unnamed })))
      .toEqual(expect.arrayContaining(["A: custom (12 Hz)", "B: custom (12 Hz)"]));
  });

  it("draws two named, empty panels for runs with no states at all", () => {
    const empty = completedRun({}, { stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null } });

    const drawing = draw(drawCompareView, { analysis_metadata: METADATA, a: empty, b: empty });

    expect(panels(drawing)).toHaveLength(2);
    expect(traces(drawing)).toEqual([]);
    expect(labels(drawing).filter((label) => !/^[0-9.]+$/.test(label))).toEqual(["A: LIF (0 Hz)", "B: LIF (0 Hz)", "time (ms)"]);
  });
});

describe("drawMultiModelView", () => {
  /** The swatches of the legend. */
  const swatches = (drawing: Drawing) => drawing.rects.filter(({ width, height }) => width === 8 && height === 2);

  it("draws one trace and one legend entry per run, all on one scale", () => {
    const [a, b] = [[-65, -60, -20], [-70, -68, -30]];

    const drawing = draw(drawMultiModelView, [run(a, "AdEx"), run(b, "Izhikevich")]);

    const [panel] = panels(drawing);
    if (!panel) throw new Error("Expected a panel");
    const both = heights([...a, ...b], panel, 0.06);
    expect(traces(drawing)).toEqual([
      [PLOT_COLORS[0], both.slice(0, 3).map((y, i) => [52 + 168 * i, y])],
      [PLOT_COLORS[1], both.slice(3).map((y, i) => [52 + 168 * i, y])],
    ]);
    expect(swatches(drawing).map(({ colour }) => colour)).toEqual(PLOT_COLORS.slice(0, 2));
    expect(labels(drawing)).toContain("time (ms)");
  });

  it.each([-65, 1e17, 1e308])("draws runs that are %d all the time in the middle", (value) => {
    const drawing = draw(drawMultiModelView, [run([value, value], "AdEx"), run([value, value], "Izhikevich")]);

    const y = panels(drawing).map((panel) => panel.y + panel.height / 2);
    expect(traces(drawing).map(([, points]) => points.map((point) => point[1]))).toEqual([[...y, ...y], [...y, ...y]]);
  });

  it("takes the scale from the finite samples when a run has left the numbers", () => {
    const steady = [-70, -68, -30], both = [[-65, Number.POSITIVE_INFINITY, -20], [-65, -20, -20]];
    const [diverged, finite] = both.map((samples) => traces(draw(drawMultiModelView, [run(samples, "AdEx"), run(steady, "Izhikevich")])));

    // The other run stands where it stands beside a run without the lost sample.
    expect(diverged?.at(-1)).toEqual(finite?.at(-1));
    expect(finite?.at(-1)?.[1]).toHaveLength(3);
  });

  it("names a run with no model name by its position, and the state drawn", () => {
    expect(labels(draw(drawMultiModelView, [run([-65, -60], "")]))).toContain("Model 1 · v (12 Hz)");
  });

  it("names a run that recorded no state, and draws the others", () => {
    const drawing = draw(drawMultiModelView, [completedRun({}, { model_name: "Silent" }), run([-65, -65], "Still")]);

    expect(labels(drawing)).toEqual(expect.arrayContaining(["Silent · no state (12 Hz)", "Still · v (12 Hz)"]));
    const [panel] = panels(drawing);
    if (!panel) throw new Error("Expected a panel");
    // The state that never changes lies in the middle, the run without one leaves no line.
    const middle = Number((panel.y + panel.height / 2).toFixed(2));
    expect(traces(drawing)).toEqual([[PLOT_COLORS[1], [[52, middle], [388, middle]]]]);
  });

  it("wraps long legend entries onto rows of their own instead of overlapping them", () => {
    const { ctx, drawn } = plotCanvas(FRAME.width, FRAME.height);
    const long = ["SCExponentialTwoCompartmentLIFNeuron", "SCNonResettingAdaptiveLIFNeuron", "AdExNeuron"];

    drawMultiModelView(ctx, FRAME, long.map((name) => run([-65, -60], name)));

    const entries = drawn().texts.filter(({ text }) => text.includes(" · v "));
    expect(entries.map(({ text }) => text)).toEqual(long.map((name) => `${name} · v (12 Hz)`));
    ctx.font = "11px monospace";
    /** Where an entry ends, by the canvas's own measure. */
    const end = ({ text, at: [x] }: DrawnText) => x + ctx.measureText(text).width;
    for (const [i, a] of entries.entries()) {
      for (const b of entries.slice(i + 1)) expect(a.at[1] !== b.at[1] || end(a) <= b.at[0] || end(b) <= a.at[0]).toBe(true);
      expect(end(a)).toBeLessThanOrEqual(FRAME.left + FRAME.plotWidth);
    }
    expect(new Set(entries.map(({ at: [, y] }) => y)).size).toBeGreaterThan(1);
  });

  it("puts two short legend entries side by side", () => {
    const entries = draw(drawMultiModelView, [run([-65, -60], "A"), run([-65, -60], "B")]).texts.filter(({ text }) => text.includes(" · v "));

    expect(new Set(entries.map(({ at: [, y] }) => y)).size).toBe(1);
    expect(entries).toHaveLength(2);
  });

  it("says which drive the runs had, that its units are each model's, and that each has its own defaults", () => {
    const driven = (name: string) => completedRun({ v: [-65, -60] }, { model_name: name, experiment: {
      schema_version: "studio.experiment-spec.v2", source: "model", model: { name },
      numerical: { method: "euler", family: "explicit", dt: 0.1, dt_source: "request", substeps: 1, time_unit: "ms" },
      steps: { n_steps: 2, duration_requested_ms: 0.2, duration_effective_ms: 0.2 },
      parameters: {}, initial_state: { v: -65 }, initial_state_source: "model",
      protocol: { kind: "constant", current: 10, frequency_hz: null },
      randomness: { kind: "none", seed: null, seed_source: "none", trial: "replay", effective_trial: "replay", generator: null },
      backend: { selected: "python", rejected: [] }, runtime: {},
      experiment_sha256: "3".repeat(64), cache: { key: "", cacheable: false },
    } });

    const said = "Every model had the same drive (constant, I = 10), read in each model's own current units. " +
      "Every model runs with its own default parameters and time step, the page's model too, so its curve can differ from the trace.";
    const runs = [driven("AdExNeuron"), driven("EnergyLIFNeuron")];
    /** What stands between the legend and the plot, row by row. */
    const noted = ({ texts }: Drawing) => texts.filter(({ text, at: [x] }) => x === FRAME.left && said.includes(text));
    // Each of the two sentences begins a row of its own.
    const wide = noted(draw(drawMultiModelView, runs, plotFrame(1000, 300))).map(({ text }) => text);
    expect([wide.length, wide.join(" ")]).toEqual([2, said]);

    // In a narrow panel they take several rows.
    const narrow = draw(drawMultiModelView, runs);
    const rows = noted(narrow);
    expect(rows.map(({ text }) => text).join(" ")).toBe(said);
    expect(rows.length).toBeGreaterThan(4);
    const [panel] = panels(narrow);
    expect(panel?.y).toBe((rows.at(-1)?.at[1] ?? NaN) + 4);
    // The plot keeps a height of 40, so in a low panel the sentences are left out and not cut.
    const low = draw(drawMultiModelView, runs, plotFrame(400, 135));
    expect(labels(low).some((label) => said.includes(label) && label.includes(" "))).toBe(false);
    expect(panels(low)[0]?.height).toBeGreaterThanOrEqual(40);
  });

  it("starts the plot below the legend, not under it", () => {
    const drawing = draw(drawMultiModelView, [run([-65, -60], "AdEx")]);

    const legend = drawing.texts.find(({ text }) => text.startsWith("AdEx · v"));
    // A run that does not record its drive still says that it had its own defaults.
    const note = drawing.texts.filter(({ at: [x, y] }) => x === FRAME.left && y > (legend?.at[1] ?? NaN));
    const [panel] = panels(drawing);
    if (!legend || !panel) throw new Error("Expected a legend and a panel");
    const under = note.filter(({ at: [, y] }) => y < panel.y);
    expect(under.map(({ text }) => text).join(" ")).toMatch(/^Every model runs with its own default parameters .+ from the trace\.$/);
    expect(panel.y).toBe((under.at(-1)?.at[1] ?? NaN) + 4);
  });

  it("wraps the palette rather than running off the end of it", () => {
    const many = Array.from({ length: PLOT_COLORS.length + 2 }, () => run([-65, -60]));

    const drawing = draw(drawMultiModelView, many);

    const colours = [...PLOT_COLORS, PLOT_COLORS[0], PLOT_COLORS[1]];
    expect(swatches(drawing).map(({ colour }) => colour)).toEqual(colours);
    expect(traces(drawing).map(([colour]) => colour)).toEqual(colours);
  });

  it("draws nothing for no runs", () => {
    expect(draw(drawMultiModelView, [])).toEqual({ texts: [], rects: [], lines: [], shapes: [] });
  });
});

describe("drawPrecisionView", () => {
  // The lowest sample is one of the fixed-point run, the highest one of the reference.
  const [float, fixed, error] = [[-65, -60, -20], [-66, -60, -21], [0, 0.1, 0.2]];
  /** A comparison with a bit-true kernel. */
  const comparison: PrecisionResponse = {
    analysis_metadata: METADATA,
    arithmetic: { overflow: "wrap", q_format: "Q8.8", rounding: "truncate" },
    error: { display: error, max_error: 0.2, mean_error: 0.1, rms_error: 0.12, trace: error, variable: "v" },
    fixed_result: run(fixed),
    float_result: run(float),
    quantized_params: {},
  };

  it("shows sub-micro errors from a compiled run without flattening the trace", async () => {
    const server = await startCandidateTestServer();
    try {
      /**
       * Compile the integrator with the chosen drive.
       *
       * @param current - Input added per unit step.
       * @returns The comparison produced by the running service.
       */
      async function integrate(current: number): Promise<PrecisionResponse> {
        const response = await fetch(server.origin + "/api/precision", {
          method: "POST", headers: { "Content-Type": "application/json", Origin: server.origin },
          body: JSON.stringify({
            equations: ["dv/dt = I"], init: { v: 0 }, current,
            dt: 1, duration: 4, q_format: "Q8.24",
          }),
        });
        expect(response.status).toBe(200);
        return await response.json() as PrecisionResponse;
      }
      const exact = draw(drawPrecisionView, await integrate(0), plotFrame(1100, 500));
      const baseline = panels(exact)[1];
      if (!baseline) throw new Error("Expected a panel for the exact result");
      expect(traces(exact).find(([colour]) => colour === "#ffb74d")?.[1].map(point => point[1]))
        .toEqual(Array<number>(4).fill(baseline.y + baseline.height));
      expect(labels(exact).join(" ")).toContain("bit-true| (max=0.0000, rms=0.0000, state error never exceeds ½ LSB");
      // A drive half an LSB above one rounds to one in Q8.24.
      const result = await integrate(1 + 2 ** -25);
      const drawing = draw(drawPrecisionView, result, plotFrame(1100, 500));
      const text = labels(drawing).join(" ");
      expect(text).toContain("max=1.19e-7, rms=8.16e-8");
      expect(text).toContain("state error first exceeds ½ LSB at step 1");
      expect(text).toContain("quantised-parameter float64| (max=0.0000, rms=0.0000)");
      const lower = panels(drawing)[1];
      if (!lower) throw new Error("Expected an error panel");
      const line = traces(drawing).find(([colour]) => colour === "#ffb74d");
      expect(line?.[1].map(point => point[1])).toEqual([1, 2, 3, 4].map(step =>
        Number((lower.y + lower.height * (1 - step / 4.4)).toFixed(2))));
    } finally {
      await server.stop();
    }
  });

  it("draws both runs on one scale and their error below, and names both arithmetics", () => {
    const drawing = draw(drawPrecisionView, comparison);

    const [upper, lower] = panels(drawing);
    if (!upper || !lower) throw new Error("Expected two panels");
    // Below the lower one is room for its numbers and the name of the axis, above it for the numbers of the upper one
    // and what is said about the error.
    const said = drawing.texts.filter(({ colour }) => colour === "#ffb74d");
    expect(said.map(({ text }) => text).join(" ")).toMatch(/^\|float64 − bit-true\| \(max=0\.2000, rms=0\.1200, .+\)$/);
    expect(said.map(({ at: [, y] }) => y - upper.y - upper.height)).toEqual(said.map((_, i) => 28 + 14 * i));
    expect([lower.y - (said.at(-1)?.at[1] ?? NaN), lower.height - upper.height, 300 - lower.y - lower.height]).toEqual([4, 0, 32]);
    expect(labels(drawing).filter((text) => text === "time (ms)")).toHaveLength(1);
    const both = heights([...float, ...fixed], upper);
    const below = error.map((value) => Number((lower.y + lower.height * (1 - value / (0.2 * 1.1))).toFixed(2)));
    expect(traces(drawing)).toEqual([
      [PLOT_COLORS[0], both.slice(0, 3).map((y, i) => [52 + 168 * i, y])],
      [RED, both.slice(3).map((y, i) => [52 + 168 * i, y])],
      ["#ffb74d", below.map((y, i) => [52 + 168 * i, y])],
    ]);
    const named = drawing.texts.filter(({ text }) => text === "float64" || text.includes("Q8.8"));
    expect(named.map(({ text, colour }) => [text, colour])).toEqual([
      ["float64", PLOT_COLORS[0]], ["bit-true Q8.8 kernel (wrap, truncate)", RED],
    ]);
    expect(Math.max(...named.map(({ at: [, y] }) => y))).toBe(upper.y - 4);
  });

  it.each([-65, 1e17, 1e308])("draws two runs that are %d all the time in the middle", (value) => {
    const drawing = draw(drawPrecisionView, { ...comparison, fixed_result: run([value, value, value]), float_result: run([value, value, value]) });

    const [upper] = panels(drawing);
    if (!upper) throw new Error("Expected a panel");
    const y = Number((upper.y + upper.height / 2).toFixed(2));
    expect(traces(drawing).slice(0, 2).map(([, points]) => points.map((point) => point[1]))).toEqual([[y, y, y], [y, y, y]]);
  });

  describe("with both comparisons", () => {
    const drift = { max_abs_error: 0.4, mean_abs_error: 0.1, rms_error: 0.25, final_abs_error: 0, first_divergence_step: null, divergence_tolerance: 0.1, trace: [], display: [0, 0.4, 0.1] };
    const same = { identical: true, reference_count: 7, candidate_count: 7, paired: 7, max_paired_step_offset: 0, first_divergence: null };
    /** The comparison with these spikes of the bit-true run. */
    const compared = (events: typeof same | PrecisionEventComparison): PrecisionResponse => ({ ...comparison, comparison: {
      bit_true: { candidate: "bit-true", variables: { v: drift }, events },
      parameter_quantisation: { candidate: "parameters", variables: { v: drift }, events: same },
    } });
    const [AMBER, LILAC] = ["#ffb74d", "#b39ddb"];

    it("draws the error of the rounded parameters under the bit-true one, on one scale, and says both and the spikes", () => {
      const drawing = draw(drawPrecisionView, compared(same), plotFrame(900, 400));

      const lower = panels(drawing)[1];
      if (!lower) throw new Error("Expected two panels");
      /** Where errors lie under the larger of the two greatest. */
      const placed = (errors: number[]) => errors.map((value, i) => [52 + 418 * i, Number((lower.y + lower.height * (1 - value / 0.44)).toFixed(2))]);
      expect(traces(drawing).slice(2)).toEqual([[LILAC, placed([0, 0.4, 0.1])], [AMBER, placed(error)]]);
      expect(drawing.texts.filter(({ at: [x, y] }) => x === 52 && y > 30).map(({ text, colour }) => [text, colour])).toEqual([
        [expect.stringMatching(/^\|float64 − bit-true\|/), AMBER],
        ["|float64 − quantised-parameter float64| (max=0.4000, rms=0.2500)", LILAC],
        ["spikes identical (7)", PLOT_AXIS],
      ]);
    });

    it("says where the spikes part, also when no pair is named", () => {
      const parted = { ...same, identical: false, candidate_count: 9 };

      expect(labels(draw(drawPrecisionView, compared({ ...parted, first_divergence: { index: 3, reference_step: 5, candidate_step: 6 } }), plotFrame(900, 400))))
        .toContain("spikes differ: float64 7, bit-true 9, first at #3");
      expect(labels(draw(drawPrecisionView, compared(parted), plotFrame(900, 400)))).toContain("spikes differ: float64 7, bit-true 9, first at #?");
    });

    it("leaves out whole sentences where a panel would be lower than 40", () => {
      // 22 of legend, 18 for numbers and 32 for the axis leave 80 for the panels and 14 for each sentence.
      const said = (height: number) => {
        const drawing = draw(drawPrecisionView, compared(same), plotFrame(900, height));
        return [drawing.texts.filter(({ at: [x, y] }) => x === 52 && y > 30).length, Math.min(...panels(drawing).map((panel) => panel.height))];
      };

      expect([194, 193, 180, 166, 165].map(said)).toEqual([[3, 40], [2, 46.5], [2, 40], [1, 40], [0, 46.5]]);
    });
  });

  it("draws each run at its own sample times, and no error that has another number of samples", () => {
    const shifted = { ...comparison.fixed_result, time: [0.1, 0.15, 0.3] };

    const drawing = draw(drawPrecisionView, { ...comparison, fixed_result: shifted, error: { ...comparison.error, display: [0, 0.1] } });

    expect(traces(drawing).map(([colour, points]) => [colour, points.map(([x]) => x)])).toEqual([
      [PLOT_COLORS[0], [52, 220, 388]], [RED, [52, 136, 388]],
    ]);
  });

  it("draws the error of every step where the service sent no shorter series of it", () => {
    const { display, ...measured } = comparison.error;
    expect(display).toEqual(measured.trace);
    expect(draw(drawPrecisionView, { ...comparison, error: measured })).toEqual(draw(drawPrecisionView, comparison));
  });

  it("draws two empty panels for two runs that recorded nothing", () => {
    const nothing = { ...comparison.float_result, time: [], states: {} };
    const drawing = draw(drawPrecisionView, {
      ...comparison, float_result: nothing, fixed_result: nothing, error: { ...comparison.error, display: [], trace: [] },
    });
    expect(panels(drawing)).toHaveLength(2);
    expect(traces(drawing).flatMap(([, points]) => points)).toEqual([]);
    expect(labels(drawing).join(" ")).not.toMatch(/NaN|Infinity|undefined/);
  });

  it("falls back to a plain format name when there is no bit-true arithmetic", () => {
    const exact = { requested: 0.5, word: 2048, quantised: 0.5, abs_error: 0 };
    const encoded: PrecisionResponse = { ...comparison, encoding: {
      q_format: "Q4.12", data_width: 16, fraction: 12, resolution: 2 ** -12, params: {}, init: {}, dt: exact,
      drive: { protocol: "constant", frequency_hz: 0, n_steps: 3, max_abs_error: 0, min: 0, max: 0 },
    } };
    delete encoded.arithmetic;

    expect(labels(draw(drawPrecisionView, encoded))).toContain("Q4.12");
  });

  it("says fixed-point when neither block names a format", () => {
    const bare: PrecisionResponse = { ...comparison };
    delete bare.arithmetic;

    expect(labels(draw(drawPrecisionView, bare))).toContain("fixed-point");
  });
});
