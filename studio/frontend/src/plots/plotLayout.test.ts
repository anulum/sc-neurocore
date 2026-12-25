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
 * Each must also stand out from the ground of the plot, which no audit of the
 * page can see.
 */

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, CharacterizeResponse, FreqResponse, PrecisionResponse, SimulateResponse } from "../api/client";
import { auditPalette, plotTextRequirements } from "../paletteContrast";
import {
  drawBifurcationView,
  drawFICurveView,
  drawFrequencyResponseView,
  drawHeatmapView,
  drawIsiHistogramView,
  drawSensitivityView,
  drawSpikeTriggeredAverageView,
} from "./analysisViews";
import { drawCompareView, drawMultiModelView, drawPrecisionView } from "./comparisonViews";
import { plotFrame, type PlotFrame } from "./plotFrame";
import { completedRun, plotCanvas, type DrawnText } from "./plotTestSupport";
import { drawCharacterizeView, drawNetworkView, drawPhasePortraitView } from "./stateViews";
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
  expect(boxes.length).toBeGreaterThan(1);
  const found = boxes.filter(({ left, right, top, bottom }) => left < 0 || right > width || top < 0 || bottom > height)
    .map(({ text }) => `"${text}" leaves the canvas`);
  boxes.forEach((a, i) => {
    for (const b of boxes.slice(i + 1)) {
      if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) found.push(`"${a.text}" lies over "${b.text}"`);
    }
  });
  return found;
}

/**
 * Look for texts too dim for the ground of a plot.
 *
 * @param draw - What draws them.
 * @returns The colour and the contrast of each.
 */
function dim(draw: Draw): string[] {
  const { ctx, drawn } = plotCanvas(640, 360);
  draw(ctx, plotFrame(640, 360));
  const { texts } = drawn();
  // No text is let through to the ground, so its own colour is what is seen.
  expect([texts.length > 0, texts.filter(({ opacity }) => opacity !== 1)]).toEqual([true, []]);
  const colours = new Set(texts.map(({ colour }) => colour));
  return auditPalette(plotTextRequirements([...colours], "The plot"), new Map()).map(({ label, ratio }) => `${label}: ${ratio.toFixed(2)}`);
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

/** Names as long as those of the catalogue. */
const MODELS = ["SCExponentialTwoCompartmentLIFNeuron", "SCNonResettingAdaptiveLIFNeuron", "AdExNeuron", "Izhikevich2007Neuron", "", "HodgkinHuxleyNeuron"];

/** What a comparison says about one variable. */
const drift = { max_abs_error: 12.3456, mean_abs_error: 0.5, rms_error: 1.2345, final_abs_error: 0, first_divergence_step: 12, divergence_tolerance: 0.1, trace: [], display: time.map(() => 1) };
/** A comparison of two arithmetics in which everything is said that can be. */
const precision: PrecisionResponse = {
  analysis_metadata, arithmetic: { overflow: "saturate", q_format: "Q16.16", rounding: "round-half-to-even" },
  error: { variable: "v", max_error: 123.4567, mean_error: 1, rms_error: 12.3456, first_divergence_step: 12_345, trace: time.map(() => 1) },
  fixed_result: run, float_result: run, quantized_params: {},
  comparison: {
    bit_true: { candidate: "bit-true", variables: { v: drift }, events: {
      identical: false, reference_count: 1234, candidate_count: 1235, paired: 1200, max_paired_step_offset: 3,
      first_divergence: { index: 1001, reference_step: 1, candidate_step: 2 },
    } },
    parameter_quantisation: { candidate: "parameters", variables: { v: drift }, events: {
      identical: true, reference_count: 1234, candidate_count: 1234, paired: 1234, max_paired_step_offset: 0, first_divergence: null,
    } },
  },
};

/** A sweep of the drive frequency with a phase for each gain, or for none. */
const sweep = (phase: number | null): FreqResponse => ({
  amplitude: 5, analysis_metadata, bias: 10, cycles: [2, 20, 200], depth: 0.5, frequencies_hz: [1, 10, 100], gain: [1, 8, 2],
  modulation_hz: [1, 40, 10], phase_lag_deg: [phase, phase, phase], phase_reference: "signed-drive-maximum", rates: [1, 60, 55],
  vector_strength: [0.1, 0.3, 0.1],
});

/** A model with more states and parameters than a small panel has rows for. */
const character: CharacterizeResponse = {
  fi_curve: { currents: [0, 5, 10], rates: [0, null, 1234.5], statuses: ["measured", "refused", "measured"], reasons: [null, "Drive refused", null] },
  threshold: { status: "partial", lower: 0, upper: 10, grid_step: 5 }, threshold_current: null, max_rate: 1234.5, spike_count: 1234,
  pattern: { pattern: "irregular", description: "Highly irregular/chaotic (CV=1.234)" }, stats: run.stats, top_sensitivities: [],
  state_ranges: Object.fromEntries(["v_soma", "v_dendrite", "adaptation_current", "calcium_concentration", "h", "m", "n"].map((name) =>
    [name, { min: -123.4567, max: 1234.5678, mean: -12.3456 }])),
  sensitivity: ["g_na", "threshold_adaptation_increment", "tau_recovery", "c", "d", "e"].map((param) =>
    ({ param, status: "not_perturbable", rate_change: null, reason: "Zero value has no relative change" })),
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
  "a heatmap of two parameters below zero": (ctx, frame) => {
    drawHeatmapView(ctx, frame, {
      analysis_metadata, param_x: "a", param_y: "b", x_values: [-0.0004, -0.005], y_values: [-12_000, -120_000],
      rates: [[1, 2], [3, 4]], rate_min: 1, rate_max: 4,
    });
  },
  "a spike-triggered average": (ctx, frame) => {
    drawSpikeTriggeredAverageView(ctx, frame, { variable: "v", time_ms: [-50, -25, 0], average: [0, 1, 2], n_spikes: 12_345, left_out: 1, half_window_ms: 2.5 });
  },
  "two runs, one above the other": (ctx, frame) => {
    drawCompareView(ctx, frame, { analysis_metadata, a: { ...run, model_name: "AdEx" }, b: { ...run, model_name: "Izhikevich" } });
  },
  "a phase portrait": (ctx, frame) => { drawPhasePortraitView(ctx, frame, run, null); },
  "a phase portrait with a field that is not defined everywhere": (ctx, frame) => {
    drawPhasePortraitView(ctx, frame, run, {
      analysis_metadata, var_names: ["v", "u"], nullcline_0: { variable: "v", points: [] }, nullcline_1: { variable: "u", points: [] },
      domain: { status: "partial", invalid_fraction: { v: 0.25, u: 0.5 } },
    });
  },
  "a phase portrait of one plane under another drive": (ctx, frame) => {
    drawPhasePortraitView(ctx, frame, { ...run, current_trace: [0, 12.5] }, {
      analysis_metadata, var_names: ["v", "u"], nullcline_0: { variable: "v", points: [] }, nullcline_1: { variable: "u", points: [] },
      current: 0, held: { sodium_activation: 0.0529, sodium_inactivation: 0.5961, potassium_activation: 0.3177 },
    });
  },
  "a trace of many states under a recording": (ctx, frame) => {
    const states = Object.fromEntries(["v_soma", "v_dendrite", "adaptation", "calcium", "h", "m", "n"].map((name) => [name, wave]));
    drawTraceView(ctx, frame, completedRun(states), {
      zoom: { xMin: NaN, xMax: NaN }, crosshair: null, importedTrace: {
        time, voltage: wave, dt: 0.1, spikes: [], spike_count: 0, stats: { mean: 0, std: 0, min: -105, max: -25, threshold_estimate: 0 },
      },
    });
  },
  "elasticities of parameters with long names": (ctx, frame) => {
    drawSensitivityView(ctx, frame, { analysis_metadata, base_rate: 1234.5678, sensitivities: Array.from({ length: 20 }, (_, i) =>
      i === 3 ? { param: "c", sensitivity: null, reason: "the perturbed run left its numerical domain" }
        : { param: `recovery_time_constant_of_the_slow_adaptation_current_${String(i)}`, sensitivity: i * 100 }) });
  },
  "a frequency response": (ctx, frame) => { drawFrequencyResponseView(ctx, frame, sweep(45)); },
  "a frequency response without a phase": (ctx, frame) => { drawFrequencyResponseView(ctx, frame, sweep(null)); },
  "a frequency response without a measured frequency": (ctx, frame) => {
    drawFrequencyResponseView(ctx, frame, { ...sweep(null), gain: [null, null, null] });
  },
  "two arithmetics": (ctx, frame) => { drawPrecisionView(ctx, frame, precision); },
  "several runs": (ctx, frame) => { drawMultiModelView(ctx, frame, MODELS.map((model_name) => ({ ...run, model_name }))); },
  "a character": (ctx, frame) => { drawCharacterizeView(ctx, frame, character); },
  "a network": (ctx, frame) => {
    drawNetworkView(ctx, frame, {
      duration: 100, dt: 0.1, exc_rates: [10, 1234.5], inh_rates: [20, 22], mean_exc_rate: 1234.56, mean_inh_rate: 2345.67, n_exc: 80_000,
      n_inh: 20_000, n_spikes: 1_234_567, n_total: 100_000, rate_time: [0, 50], spike_neurons: [], spike_times: [],
    });
  },
};

describe("the text of a plot", () => {
  it.each(Object.entries(views))("stays on the canvas and clear of its neighbours: %s", (_, draw) => {
    expect([[320, 240], [400, 300], [640, 360], [960, 480]].flatMap(([width = 0, height = 0]) =>
      faults(draw, width, height).map((fault) => `${String(width)} × ${String(height)}: ${fault}`))).toEqual([]);
  });

  it.each(Object.entries(views))("stands out from the ground: %s", (_, draw) => {
    expect(dim(draw)).toEqual([]);
  });

  it("is found where it is too dim for the ground", () => {
    expect(dim((ctx) => { ctx.fillStyle = "#484f58"; ctx.fillText("dim", 40, 50); })).not.toEqual([]);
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
