// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

/** Cases for the state-space, characterisation and network views, on a real canvas. */

import { describe, expect, it } from "vitest";

import type { AnalysisResultMetadata, CharacterizeResponse, NetworkResult, NullclineResponse } from "../api/client";
import { PLOT_GRID } from "../simulationPlotCanvas";
import { plotFrame, type PlotFrame } from "./plotFrame";
import { completedRun, extentOf, plotCanvas, type Area, type Drawing, type DrawnRect } from "./plotTestSupport";
import {
  drawCharacterizeView,
  drawNetworkView,
  drawPhasePortraitView,
} from "./stateViews";

const FRAME = plotFrame(400, 300);
/** Wide enough for the sentences of a view: what leaves the canvas is not drawn. */
const WIDE = plotFrame(900, 300);
const [BLUE, RED, GREEN] = ["#4fc3f7", "#ff5252", "#81c784"];
const NOTHING: Drawing = { texts: [], rects: [], lines: [], shapes: [] };

/** Analysis metadata is required by the types and read by none of these views. */
const METADATA: AnalysisResultMetadata = {
  analysis_type: "nullclines", evidence_classification: "analysis", source: "ode", input_sha256: "a".repeat(64),
  result_sha256: "b".repeat(64), output_keys: [], schema_version: "studio.analysis-result.v1", status: "completed",
};

/**
 * Draw on a canvas of its own.
 *
 * @param view - What draws.
 * @param frame - Where it may draw.
 * @returns What the canvas shows.
 */
function draw(view: (ctx: CanvasRenderingContext2D, frame: PlotFrame) => void, frame = FRAME): Drawing {
  const { ctx, drawn } = plotCanvas(frame.width, frame.height);
  view(ctx, frame);
  return drawn();
}

/** Draw the portrait of a run with these states. */
const portrait = (states: Record<string, number[]>, field: NullclineResponse | null = null, frame = FRAME): Drawing =>
  draw((ctx, place) => { drawPhasePortraitView(ctx, place, completedRun(states), field); }, frame);

/** The texts of a drawing, in the order they were drawn. */
const labels = (drawing: Drawing): string[] => drawing.texts.map(({ text }) => text);

/** The filled rectangles of one size. */
const sized = (drawing: Drawing, width: number, height: number): DrawnRect[] =>
  drawing.rects.filter((rect) => !rect.outline && Math.abs(rect.width - width) < 0.001 && Math.abs(rect.height - height) < 0.001);

/** Where something has its middle, rounded to a hundredth of a pixel. */
const middle = ({ x, y, width, height }: Area): number[] => [x + width / 2, y + height / 2].map((value) => Number(value.toFixed(2)));

describe("drawPhasePortraitView", () => {
  const states = { v: [-65, -60, -20], w: [0, 1, 2] };
  /** Where a state of this orbit lies: 5 % of each range is left free at each edge. */
  const at = (v: number, w: number): number[] =>
    [52 + 336 * ((v + 67.25) / 49.5), 268 - 260 * ((w + 0.1) / 2.2)].map((value) => Number(value.toFixed(2)));

  it("draws the orbit from faint to full, its start as a dot, and names both variables", () => {
    const drawing = portrait(states);

    const orbit = drawing.lines.filter(({ colour }) => colour === BLUE);
    expect(orbit.map(({ parts }) => parts.flat().map((point) => point.map((value) => Number(value.toFixed(2)))))).toEqual([
      [at(-65, 0), at(-60, 1)], [at(-60, 1), at(-20, 2)],
    ]);
    [1, 2].forEach((i, segment) => { expect(orbit[segment]?.opacity).toBeCloseTo(0.15 + 0.85 * (i / 3), 2); });
    expect(drawing.shapes.map(({ colour, parts }) => [colour, ...middle(extentOf(parts))])).toEqual([[GREEN, ...at(-65, 0)]]);
    expect(labels(drawing).filter((label) => !/^-?[0-9.]+$/.test(label))).toEqual(["v", "w"]);
  });

  it("draws nothing for a system with one variable", () => {
    // The component falls through to the trace view in this case; the view
    // refuses rather than dividing by a zero-width axis.
    expect(portrait({ v: [-65, -60] })).toEqual(NOTHING);
  });

  it("marks each point of both nullclines in the colour of its name", () => {
    const drawing = portrait(states, {
      analysis_metadata: METADATA,
      grid: { size: 2, x: [-70, -20], y: [0, 2] },
      nullcline_0: { points: [[-65, 0], [-60, 1]], variable: "v" },
      nullcline_1: { points: [[-64, 0]], variable: "w" },
      validity_0: [[1, 0], [0, 0]],
      validity_1: [[1, 0], [0, 0]],
      var_names: ["v", "w"],
    });

    expect(sized(drawing, 2, 2).map((dot) => [dot.colour, ...middle(dot)])).toEqual([
      [RED, ...at(-65, 0)], [RED, ...at(-60, 1)], [GREEN, ...at(-64, 0)],
    ]);
    expect(drawing.texts.filter(({ text }) => text.endsWith("=0")).map(({ text, colour }) => [text, colour])).toEqual([
      ["dv/dt=0", RED], ["dw/dt=0", GREEN],
    ]);
  });
});

describe("drawCharacterizeView", () => {
  /** A silent model with nothing measured. */
  const silent: CharacterizeResponse = {
    fi_curve: { currents: [0], rates: [0] },
    max_rate: 0,
    pattern: { description: "no spikes", pattern: "silent" },
    spike_count: 0,
    state_ranges: {},
    stats: { rate_hz: 0, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
    threshold_current: null,
    top_sensitivities: [],
  };
  const characterised = (result: CharacterizeResponse) => draw((ctx, frame) => { drawCharacterizeView(ctx, frame, result); }, WIDE);
  /** The marks of the f-I curve: a square for a measured rate, strokes for the others. */
  const marks = (drawing: Drawing) => ({
    measured: sized(drawing, 4, 4).map(({ colour }) => colour), refused: sized(drawing, 2, 5).map(({ colour }) => colour),
    failed: sized(drawing, 2, 7).map(({ colour }) => colour), flat: sized(drawing, 6, 2).map(({ colour }) => colour),
  });

  it("names the f-I curve panel and every state range", () => {
    const drawing = characterised({
      ...silent,
      fi_curve: { currents: [0, 1, 2], rates: [0, null, 12],
        statuses: ["measured", "refused", "measured"], reasons: [null, "Drive refused", null] },
      threshold: { status: "partial", lower: 0, upper: 2, grid_step: 1 },
      max_rate: 12,
      pattern: { description: "regular firing", pattern: "tonic" },
      spike_count: 9,
      state_ranges: { v: { max: -20, mean: -55, min: -70 } },
      stats: { ...silent.stats, rate_hz: 12 },
      threshold_current: 0.5,
    });

    // The panel writes the pattern's sentence, not its slug: the reader is
    // being told what the model does, not which enum it matched.
    expect(labels(drawing)).toEqual(expect.arrayContaining([
      "f-I curve, rate (Hz) · 2 of 3 currents measured, 1 refused", "Sampled onset: Partial, (0, 2] model units",
      "Pattern: regular firing", "Max recorded rate: 12 Hz", "Spikes: 9", "v: [-70, -20] mean=-55", "I (model units)",
    ]));
    // Below the panel of the curve is room for its numbers and the name of its axis.
    expect(drawing.rects.filter(({ outline }) => outline).map(({ y, height }) => y + height)).toEqual([WIDE.height - 32]);
    expect(marks(drawing)).toEqual({ measured: [BLUE, BLUE], refused: ["#ffb74d"], failed: [], flat: [] });
    // The refused current between them parts the two measured rates: no line joins them.
    expect(drawing.lines.filter(({ colour }) => colour !== PLOT_GRID)).toEqual([]);
  });

  it("joins the measured rates of neighbouring currents", () => {
    const drawing = characterised({
      ...silent, max_rate: 12,
      fi_curve: { currents: [0, 1, 2], rates: [0, 6, 12], statuses: ["measured", "measured", "measured"], reasons: [null, null, null] },
    });

    const [line, ...others] = drawing.lines.filter(({ colour }) => colour === BLUE);
    expect(others).toEqual([]);
    const corners = line?.parts.flat().map(([x, y]) => [x, y].map((value) => Number(value.toFixed(2))));
    expect(corners).toEqual(sized(drawing, 4, 4).map(middle));
    expect(corners).toHaveLength(3);
  });

  it("keeps numerical failures and legacy marks away from the measured rate axis", () => {
    const failed = characterised({
      ...silent,
      fi_curve: { currents: [0, 1], rates: [null, null], statuses: ["failed", "failed"], reasons: ["Unstable", "Unstable"] },
      max_rate: null,
      stats: { rate_hz: 0, isi_mean_ms: 5, isi_cv: 0.1, isi_histogram: { counts: [2], edges: [4, 6] } },
      sensitivity: [{ param: "a", status: "failed", rate_change: null }],
    });
    const legacy = characterised(silent);

    expect(marks(failed)).toEqual({ measured: [], refused: [], failed: ["#ff7b72", "#ff7b72"], flat: ["#ff7b72", "#ff7b72"] });
    expect(marks(legacy)).toEqual({ measured: [], refused: [], failed: [], flat: ["#8b949e"] });
    expect(labels(failed)).toEqual(expect.arrayContaining(["a: failed", "Max recorded rate: unavailable", "ISI: 5 ms (CV=0.1)"]));
    expect(labels(legacy).some((label) => label.startsWith("ISI:"))).toBe(false);
  });
});

describe("drawNetworkView", () => {
  /** A network run of ten cells. */
  const network: NetworkResult = {
    duration: 100,
    dt: 0.1,
    exc_rates: [10, 12],
    inh_rates: [20, 22],
    mean_exc_rate: 11,
    mean_inh_rate: 21,
    n_exc: 8,
    n_inh: 2,
    n_spikes: 3,
    n_total: 10,
    rate_time: [0, 50],
    spike_neurons: [0, 7, 8],
    spike_times: [1, 20, 60],
  };
  const drawn = (result: NetworkResult) => draw((ctx, frame) => { drawNetworkView(ctx, frame, result); });

  it("draws each spike at its time and cell, excitatory and inhibitory in different colours", () => {
    // The raster is 336 wide and 156 high.
    expect(sized(drawn(network), 1.5, 1.5).map(({ colour, x, y }) => [colour, Number(x.toFixed(2)), Number(y.toFixed(2))])).toEqual([
      [BLUE, 55.36, 8], [BLUE, 119.2, 117.2], [RED, 253.6, 132.8],
    ]);
  });

  it("names both population counts, and draws the rate of each", () => {
    const drawing = drawn(network);

    expect(drawing.texts.slice(0, 3).map(({ text, colour }) => [text, colour])).toEqual([
      ["E (8)", BLUE], ["I (2)", RED], ["3 spikes", "#727d8b"],
    ]);
    expect(labels(drawing)).toEqual(expect.arrayContaining(["E: 11Hz  I: 21Hz", "time (ms)"]));
    // From 0 to a tenth above the highest rate, in a panel 94 high that starts at 174.
    const y = (rate: number) => Number((268 - (94 * rate) / 24.2).toFixed(2));
    expect(drawing.lines.filter(({ colour }) => colour !== PLOT_GRID)
      .map(({ colour, parts }) => [colour, parts.flat().map((point) => point.map((value) => Number(value.toFixed(2))))])).toEqual([
      [BLUE, [[52, y(10)], [388, y(12)]]], [RED, [[52, y(20)], [388, y(22)]]],
    ]);
  });

  it("skips the rate panel when there is only one rate sample", () => {
    const drawing = drawn({ ...network, rate_time: [0] });

    expect(labels(drawing)).toEqual(["E (8)", "I (2)", "3 spikes"]);
    expect(drawing.lines).toEqual([]);
    expect(drawing.rects.filter(({ outline }) => outline)).toHaveLength(1);
  });
});

describe("phase portrait data custody", () => {
  it("centres a stationary state and rejects unpaired samples", () => {
    expect(portrait({ v: [1], w: [] })).toEqual(NOTHING);

    const [dot, ...others] = portrait({ v: [1], w: [-4] }).shapes;
    expect(others).toEqual([]);
    const { x, y, width, height } = extentOf(dot?.parts ?? []);
    expect([x, y, width, height].map((value) => Number(value.toFixed(2)))).toEqual([216, 134, 8, 8]);
  });

  it("draws a long orbit without using the sample count as a call argument count", () => {
    // More samples than a call takes arguments, each a stroke of its own. That takes seconds on a busy
    // host, so the case has a time limit of its own and reads only what lies right of x = 360.
    const x = Array.from({ length: 150_000 }, (_, i) => i / 100);
    const { ctx, drawn } = plotCanvas(FRAME.width, FRAME.height);
    ctx.beginPath();
    ctx.rect(360, 0, 40, 300);
    ctx.clip();

    drawPhasePortraitView(ctx, FRAME, completedRun({ x, y: x.map(Math.sin) }), null);

    // The canvas keeps a few strokes left of the cut that their joints could reach.
    const orbit = drawn().lines.filter(({ colour, parts }) => colour === BLUE && (parts[0]?.[0]?.[0] ?? 0) >= 360);
    // The orbit fills the panel but for 5 % at each edge, so it ends at 372.7.
    const [end, length] = [52 + (336 * 1.05) / 1.1, 336 / 1.1];
    expect(orbit.at(-1)?.parts[0]?.at(-1)?.[0]).toBeCloseTo(end, 2);
    // One stroke from each sample to the next, give or take the one on the cut.
    expect(Math.abs(orbit.length - ((end - 360) / length) * (x.length - 1))).toBeLessThan(2);
    expect(extentOf(orbit.flatMap(({ parts }) => parts)).height).toBeCloseTo(260 / 1.1, 1);
  }, 30_000);

  it.each(["partial", "empty", "complete"] as const)("uses the requested axes for a %s field", (status) => {
    const drawing = portrait({ v: [-65, -60, -20], w: [0, 1, 2] }, {
      analysis_metadata: METADATA,
      var_names: ["w", "v"],
      nullcline_0: { variable: "w", points: status === "empty" ? [] : [[0, -60], [2.115, -60], [-0.115, -60], [0, -17], [0, -68]] },
      nullcline_1: { variable: "v", points: [] },
      domain: { status, invalid_fraction: { w: status === "partial" ? 0.25 : Number(status === "empty"), v: Number(status === "empty") } },
    }, WIDE);

    expect(labels(drawing)).toEqual(expect.arrayContaining(["dw/dt=0", "dv/dt=0"]));
    // Every other point lies a few pixels past an edge of the panel, still on the canvas.
    expect(sized(drawing, 2, 2).map((dot) => [dot.colour, ...middle(dot)])).toEqual(status === "empty" ? [] : [
      [RED, Number((52 + 836 / 22).toFixed(2)), Number((8 + 260 * (1 - 7.25 / 49.5)).toFixed(2))],
    ]);
    const warnings = labels(drawing).filter((label) => /invalid|undefined/.test(label));
    expect(warnings).toEqual({
      partial: ["partial domain: w 25%, v 0% of samples invalid, no contour there"],
      empty: ["field undefined on the whole grid (w 100%, v 100% invalid)"],
      complete: [],
    }[status]);
  });
});
