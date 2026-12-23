// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for where the text of every plot lies

/**
 * Where the text of the plots lies, for panels from a narrow one to a wide one.
 *
 * Every text must stay on the canvas and clear of the others. The results are
 * the ones that press them together: long names, long runs, narrow ranges.
 */

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, SimulateResponse } from "../api/client";
import {
  drawBifurcationView,
  drawFICurveView,
  drawHeatmapView,
  drawIsiHistogramView,
  drawSpikeTriggeredAverageView,
} from "./analysisViews";
import { drawCompareView } from "./comparisonViews";
import { plotFrame, type PlotFrame } from "./plotFrame";
import { completedRun, plotCanvas, type DrawnText } from "./plotTestSupport";
import { drawPhasePortraitView } from "./stateViews";
import { drawTraceView, type TraceZoom } from "./traceView";

/** Analysis metadata is required by the types and read by none of these views. */
const analysis_metadata: AnalysisResultMetadata = {
  analysis_type: "test", evidence_classification: "analysis", input_sha256: "a".repeat(64), output_keys: [],
  result_sha256: "b".repeat(64), schema_version: "studio.analysis-result.v1", source: "model", status: "completed",
};

/** A view with a result, ready to be drawn. */
type Draw = (ctx: CanvasRenderingContext2D, frame: PlotFrame) => void;

/** The room a text takes on the canvas. */
interface Box { text: string; left: number; right: number; top: number; bottom: number }

/** The room around a drawn text, from the top of its capitals to just below its baseline. */
function boxOf({ text, at: [x, y], width, upwards }: DrawnText): Box {
  return upwards
    ? { text, left: x - 8, right: x + 2, top: y - width, bottom: y }
    : { text, left: x, right: x + width, top: y - 8, bottom: y + 2 };
}

/**
 * Look for texts that leave their panel or touch another one.
 *
 * @param draw - What draws them.
 * @param width - The width of the panel.
 * @param height - Its height.
 * @returns A sentence for each fault.
 */
function faults(draw: Draw, width: number, height: number): string[] {
  // Room on every side: a canvas keeps nothing of a text that lies wholly outside it.
  const [aside, above] = [600, 100];
  const { ctx, drawn } = plotCanvas(width + 2 * aside, height + 2 * above);
  ctx.translate(aside, above);
  draw(ctx, plotFrame(width, height));
  const boxes = drawn().texts.map((text) => boxOf({ ...text, at: [text.at[0] - aside, text.at[1] - above] }));
  expect(boxes.length).toBeGreaterThan(3);
  const found = boxes.filter(({ left, right, top, bottom }) => left < 0 || right > width || top < 0 || bottom > height)
    .map(({ text }) => `"${text}" leaves the canvas`);
  boxes.forEach((a, i) => {
    for (const b of boxes.slice(i + 1)) {
      if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) found.push(`"${a.text}" lies over "${b.text}"`);
    }
  });
  return found;
}

const SAMPLES = 400;
const time = Array.from({ length: SAMPLES }, (_, i) => (i + 1) / 10);
const wave = time.map((t) => -65 + 40 * Math.sin(t));
/** A run with two states on axes of their own, and spikes. */
const run = completedRun({ v: wave, u: wave.map((value) => value / 1000) }, {
  spikes: [50, 200, 390], current_trace: time.map(() => 10),
  stats: { rate_hz: 1200.5, isi_mean_ms: 10.25, isi_cv: 0.31, isi_histogram: { counts: [3, 9, 1], edges: [10, 20, 30, 40] } },
});

/** The trace of a run, whole or in a window of time. */
const trace = (result: SimulateResponse, zoom: TraceZoom = { xMin: NaN, xMax: NaN }): Draw => (ctx, frame) => {
  drawTraceView(ctx, frame, result, { zoom, crosshair: null, importedTrace: null });
};

const views: Record<string, Draw> = {
  "a trace": trace(run),
  "a trace of a run of 40 seconds": trace(completedRun({ v: wave }, { time: time.map((t) => t * 1000) })),
  "a trace of a run of 20 minutes": trace(completedRun({ v: wave }, { time: time.map((t) => t * 30_000) })),
  "a trace that hardly moves": trace(completedRun({ v: wave.map((value) => -65 + value / 1e5) })),
  "a trace in a window of time": trace(run, { xMin: 12.5, xMax: 20 }),
  "a trace in a window narrower than a millisecond": trace(run, { xMin: 12.504, xMax: 12.511 }),
  "an f-I curve": (ctx, frame) => { drawFICurveView(ctx, frame, { analysis_metadata, currents: [0, 5, 10], rates: [0, 40, 1200.5] }); },
  "an f-I curve of tiny currents": (ctx, frame) => {
    drawFICurveView(ctx, frame, { analysis_metadata, currents: [1e-7, 2e-7, 3e-7], rates: [0, 40, 120] });
  },
  "a histogram": (ctx, frame) => { drawIsiHistogramView(ctx, frame, run); },
  "a sweep of a parameter with a long name": (ctx, frame) => {
    drawBifurcationView(ctx, frame, {
      analysis_metadata, param_name: "recovery_time_constant_of_the_slow_adaptation_current_of_the_second_compartment",
      param_values: [0.01, 0.02, 0.03], attractors: [[-65.001], [-65.002], [-65.003]],
    });
  },
  "a heatmap": (ctx, frame) => {
    drawHeatmapView(ctx, frame, {
      analysis_metadata, param_x: "tau_recovery", param_y: "threshold_adaptation_increment_per_spike",
      // Most cells have no rate, which the sentence about the rates counts.
      x_values: Array.from({ length: 120 }, (_, i) => (i + 1) / 100), y_values: [12_000, 24_000],
      rates: [[0.0625], [3, 1234.5]], rate_min: 0.0625, rate_max: 1234.5,
    });
  },
  "a spike-triggered average": (ctx, frame) => {
    drawSpikeTriggeredAverageView(ctx, frame, { variable: "v", time_ms: [-50, -25, 0], average: [0, 1, 2], n_spikes: 12_345 });
  },
  "two runs, one above the other": (ctx, frame) => {
    drawCompareView(ctx, frame, { analysis_metadata, a: { ...run, model_name: "AdEx" }, b: { ...run, model_name: "Izhikevich" } });
  },
  "a phase portrait": (ctx, frame) => { drawPhasePortraitView(ctx, frame, run, null); },
};

describe("the text of a plot", () => {
  it.each(Object.entries(views))("stays on the canvas and clear of its neighbours: %s", (_, draw) => {
    expect([[320, 240], [400, 300], [640, 360], [960, 480]].flatMap(([width = 0, height = 0]) =>
      faults(draw, width, height).map((fault) => `${String(width)} × ${String(height)}: ${fault}`))).toEqual([]);
  });

  it("is found where it leaves the canvas or lies over another", () => {
    const crowded: Draw = (ctx) => {
      ctx.font = "11px monospace";
      [["left", -3, 20], ["right", 90, 20], ["high", 40, 5], ["low", 40, 99], ["one", 40, 50], ["two", 50, 55], ["clear", 40, 70]].forEach(([text, x, y]) => {
        ctx.fillText(String(text), Number(x), Number(y));
      });
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("up", -72, 48);
    };

    expect(faults(crowded, 100, 100)).toEqual([
      '"left" leaves the canvas', '"right" leaves the canvas', '"high" leaves the canvas', '"low" leaves the canvas',
      '"one" lies over "two"', '"clear" lies over "up"',
    ]);
  });
});
