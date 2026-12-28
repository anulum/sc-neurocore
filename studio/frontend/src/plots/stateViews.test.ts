// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the state-space, characterisation and network views on a real canvas

/** Cases for the state-space, characterisation and network views, on a real canvas. */

import { createCanvas } from "@napi-rs/canvas";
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
  /** Where a state of this orbit lies in a panel of a height: 5 % of each range is left free at each edge. */
  const at = (v: number, w: number, height = 260): number[] =>
    [52 + 336 * ((v + 67.25) / 49.5), 268 - height * ((w + 0.1) / 2.2)].map((value) => Number(value.toFixed(2)));

  it("draws the orbit from faint to full, its start as a dot, and names both variables", () => {
    const drawing = portrait(states);

    const orbit = drawing.lines.filter(({ colour }) => colour === BLUE);
    expect(orbit.map(({ parts }) => parts.flat().map((point) => point.map((value) => Number(value.toFixed(2)))))).toEqual([
      [at(-65, 0), at(-60, 1)], [at(-60, 1), at(-20, 2)],
    ]);
    [1, 2].forEach((i, segment) => { expect(orbit[segment]?.opacity).toBeCloseTo(0.15 + 0.85 * (i / 3), 2); });
    expect(drawing.shapes.map(({ colour, parts }) => [colour, ...middle(extentOf(parts))])).toEqual([[GREEN, ...at(-65, 0)]]);
    expect(drawing.texts.filter(({ text }) => !/^-?[0-9.]+$/.test(text)).map(({ text, upwards }) => [text, upwards])).toEqual([["w", true], ["v", false]]);
  });

  it("draws nothing for a system with one variable", () => {
    // The component falls through to the trace view in this case; the view
    // refuses rather than dividing by a zero-width axis.
    expect(portrait({ v: [-65, -60] })).toEqual(NOTHING);
  });

  it("fills the whole cell through which a nullcline passes, in the colour of its name and as far as the panel shows it", () => {
    const drawing = portrait(states, {
      analysis_metadata: METADATA,
      grid: { size: 5, x: [-70, -60, -50, -40, -30], y: [-0.5, 0, 0.5, 1, 1.5] },
      // The first cell of each reaches over two edges; the last two of the first lie past one.
      nullcline_0: { points: [[-70, -0.5], [-60, 0.5], [-50, 2.5], [-90, 0.5]], variable: "v" },
      nullcline_1: { points: [[-20, 2], [-60, 1]], variable: "w" },
      validity_0: [],
      validity_1: [],
      var_names: ["v", "w"],
    });

    /** The corners of a filled part, as a place in the panel each. */
    const cell = (colour: string, from: number[], to: number[]) => [colour, ...at(from[0] ?? 0, from[1] ?? 0, 246), ...at(to[0] ?? 0, to[1] ?? 0, 246)];
    // The marks of the legend are eight pixels wide, as no cell is.
    const filled = drawing.rects.filter(({ colour, outline, width }) => !outline && Math.abs(width - 8) > 0.001 && (colour === RED || colour === GREEN));
    expect(filled.map(({ colour, x, y, width, height }) => [colour, ...[x, y + height, x + width, y].map((value) => Number(value.toFixed(2)))])).toEqual([
      cell(RED, [-67.25, -0.1], [-60, 0]), cell(RED, [-60, 0.5], [-50, 1]),
      cell(GREEN, [-20, 2], [-17.75, 2.1]), cell(GREEN, [-60, 1], [-50, 1.5]),
    ]);
    // Their names stand on a row above the panel, which is as much less high.
    expect(drawing.texts.filter(({ text }) => text.endsWith("=0")).map(({ text, colour, at: [, y] }) => [text, colour, y])).toEqual([
      ["dv/dt=0", RED, 18], ["dw/dt=0", GREEN, 18],
    ]);
    expect(drawing.rects.filter(({ outline }) => outline).map(({ y, height }) => [y, height])).toEqual([[22, 246]]);
  });

  it("draws the orbit over the cells, not under them", () => {
    const canvas = createCanvas(FRAME.width, FRAME.height), ctx = canvas.getContext("2d");
    drawPhasePortraitView(ctx as unknown as CanvasRenderingContext2D, FRAME, completedRun(states), {
      analysis_metadata: METADATA, var_names: ["v", "w"], grid: { size: 2, x: [-50, -40], y: [1, 1.5] },
      nullcline_0: { points: [[-50, 1]], variable: "v" }, nullcline_1: { points: [], variable: "w" },
    });
    /** How blue the bluest pixel round a place is. */
    const blue = ([x = 0, y = 0]: number[]) => Math.max(...ctx.getImageData(Math.round(x) - 1, Math.round(y) - 1, 3, 3).data.filter((_, i) => i % 4 === 2));

    // The orbit crosses the cell from its start at (-60, 1) to (-20, 2).
    expect(blue(at(-45, 1.375, 246))).toBeGreaterThan(150);
    expect(blue(at(-45, 1.1, 246))).toBe(0x52);
  });

  it("says when its nullclines hold for one current and one plane of a run that kept to neither", () => {
    /** An answer that does not say for which current it holds. */
    const unstated: NullclineResponse = {
      analysis_metadata: METADATA, var_names: ["v", "w"],
      nullcline_0: { points: [[-65, 0]], variable: "v" }, nullcline_1: { points: [], variable: "w" },
    };
    /** What is written in the colour of a warning, beside the drive the run had. */
    const remarks = (current_trace: number[], changes: Partial<NullclineResponse>): string[] =>
      draw((ctx, frame) => { drawPhasePortraitView(ctx, frame, completedRun(states, { current_trace }), { ...unstated, ...changes }); }, WIDE)
        .texts.filter(({ colour }) => colour === "#ffb74d").map(({ text }) => text);

    expect(remarks([0, 0.5, -0.25], {})).toEqual([]);
    expect(remarks([0, 0, 0], { current: 0 })).toEqual([]);
    expect(remarks([0, 0.5, -0.25], { current: 0 })).toEqual(["nullclines for a current of 0, the drive ran from -0.25 to 0.5"]);
    expect(remarks([0.5, 0.5, 0.5], { current: 0.5, held: {} })).toEqual([]);
    expect(remarks([0, 0, 0], { current: 0, held: { z: 1.23456, h: -2 } })).toEqual(["nullclines in the plane z = 1.235, h = -2"]);
    expect(remarks([0, 3, 0], { current: 0, held: { z: 0 }, domain: { status: "empty", invalid_fraction: { v: 1, w: 1 } } })).toEqual([
      "nullclines for a current of 0, the drive ran from 0 to 3", "nullclines in the plane z = 0",
      "field undefined on the whole grid (v 100%, w 100% invalid)",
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

  it("keeps the measured maximum and small intervals legible", () => {
    const drawing = characterised({
      ...silent, max_rate: 100 / 3, spike_count: 2,
      stats: { rate_hz: 100 / 3, isi_mean_ms: 1 / 30000, isi_cv: 0, isi_histogram: { counts: [1], edges: [0, 0.0001] } },
    });
    expect(labels(drawing)).toEqual(expect.arrayContaining([
      "Max recorded rate: 33.33 Hz", "ISI: 0.00003333 ms (CV=0)",
    ]));
  });

  it("names the parameters first that change the rate the most, and says that there are more", () => {
    // In the order of their declaration, the first of them without a measured change.
    const declared = Object.entries({ g_na: null, g_k: 10, g_l: 0, e_na: 5, e_k: 50, e_l: 20, c_m: 15, phi: 40 })
      .map(([param, change]) => ({ param, status: change === null ? "refused" as const : "measured" as const, rate_change: change }));
    const named = (count: number) => {
      const written = labels(characterised({ ...silent, sensitivity: declared.slice(0, count) }));
      return written.slice(written.indexOf("Parameter sensitivity") + 1, written.findIndex((label) => label.startsWith("f-I curve")));
    };
    expect(named(8)).toEqual([
      "e_k: 50 Hz change", "phi: 40 Hz change", "e_l: 20 Hz change", "c_m: 15 Hz change", "g_k: 10 Hz change",
      "the first 5 of 8 tried; all are in the data table",
    ]);
    // What could not be measured stands last, behind a measured change of nothing; without a rest there is no word of one.
    expect(named(5)).toEqual(["e_k: 50 Hz change", "g_k: 10 Hz change", "e_na: 5 Hz change", "g_l: 0 Hz change", "g_na: refused"]);
  });

  it("says how many parameters were not tried, and nothing of them when all were", () => {
    const rows = (untried?: string[]) => labels(characterised({ ...silent, ...(untried && { sensitivity_untried: untried }) }))
      .filter((label) => label.startsWith("not tried"));
    expect(rows(["e_k", "phi"])).toEqual(["not tried: 2 more parameters; the data table names them"]);
    expect(rows(["phi"])).toEqual(["not tried: 1 more parameter; the data table names them"]);
    expect(rows([])).toEqual([]);
    expect(rows()).toEqual([]);
  });

  describe("in a panel of any size", () => {
    /** More figures than a small panel has rows for. */
    const full: CharacterizeResponse = {
      ...silent, pattern: { description: "regular firing", pattern: "tonic" }, stats: { rate_hz: 12, isi_mean_ms: 5, isi_cv: 0, isi_histogram: { counts: [2], edges: [4, 6] } },
      state_ranges: { v: { max: -20, mean: -55, min: -70 }, w: { max: 2, mean: 1, min: 0 } },
      sensitivity: ["a", "b", "c", "d", "e", "f"].map((param) => ({ param, status: "failed", rate_change: null })),
    };
    /** Draw it in a panel, and find the panel of the curve and the rows of figures. */
    const place = (width: number, height: number) => {
      const drawing = draw((ctx, frame) => { drawCharacterizeView(ctx, frame, full); }, plotFrame(width, height));
      const [curve] = drawing.rects.filter(({ outline }) => outline);
      if (!curve) throw new Error("Expected the panel of the curve");
      return { curve, rows: drawing.texts.filter(({ at: [x] }) => x === 12) };
    };
    const REST = "The rest is in the data table.";

    it("puts the figures beside the curve where there is room for both, with their headings in bold", () => {
      const { curve, rows } = place(624, 320);

      expect([curve.x, curve.width]).toEqual([52 + 280, 280]);
      expect(rows.map(({ text }) => text)).toEqual([
        "Model Characterisation", "Pattern: regular firing", "Sampled onset: Unverified in this legacy", "result", "Max recorded rate: 0 Hz", "Spikes: 0",
        "ISI: 5 ms (CV=0)", "State Variable Ranges", "v: [-70, -20] mean=-55", "w: [0, 2] mean=1", "Parameter sensitivity",
        "a: failed", "b: failed", "c: failed", "d: failed", "e: failed", "the first 5 of 6 tried; all are in the", "data table",
      ]);
      expect(rows[0]?.at[1]).toBe(18);
      expect(rows.filter(({ bold }) => bold).map(({ text, colour }) => [text, colour])).toEqual([
        ["Model Characterisation", BLUE], ["State Variable Ranges", BLUE], ["Parameter sensitivity", BLUE],
      ]);
    });

    it("puts them above the curve in a narrower panel", () => {
      const { curve, rows } = place(623, 320);

      expect([curve.x, curve.width]).toEqual([52, 559]);
      // The figures end where the name of the curve begins: 4 below them, one row of 14 above the panel.
      expect(curve.y - (rows.at(-1)?.at[1] ?? NaN)).toBe(4 + 4 + 14);
      expect(curve.y + curve.height).toBe(320 - 32);
    });

    it("breaks the name of the curve where its panel is too narrow for it", () => {
      const currents = [0, 1, 2];
      const drawing = draw((ctx, frame) => {
        drawCharacterizeView(ctx, frame, { ...full, fi_curve: { currents, rates: [0, null, null], statuses: ["measured", "refused", "failed"], reasons: [null, null, null] } });
      }, plotFrame(320, 300));

      const [curve] = drawing.rects.filter(({ outline }) => outline);
      const name = drawing.texts.filter(({ at: [x, y] }) => x === 52 && y < (curve?.y ?? NaN));
      expect(name.map(({ text }) => text)).toEqual(["f-I curve, rate (Hz) · 1 of 3 currents", "measured, 1 refused, 1 failed"]);
      expect(name.at(-1)?.at[1]).toBe((curve?.y ?? NaN) - 4);
    });

    it("says that the rest is in the data table where the figures would take more than half the panel", () => {
      const { curve, rows } = place(400, 300);

      expect(rows.at(-1)?.text).toBe(REST);
      // 260 are free, so nine rows of 14 are left for the figures, the last one for this sentence.
      expect(rows.at(-1)?.at[1]).toBe(18 + 8 * 14);
      expect(curve.height).toBeGreaterThan(90);
      expect(place(900, 200).rows.at(-1)?.text).toBe(REST);
      expect(place(900, 600).rows.some(({ text }) => text === REST)).toBe(false);
    });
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

  it("marks the rates of currents that are farther apart than the largest number", () => {
    const measured = (currents: number[]) => sized(characterised({
      ...silent, max_rate: 12,
      fi_curve: { currents, rates: [0, 6, 12], statuses: ["measured", "measured", "measured"], reasons: [null, null, null] },
    }), 4, 4).map(middle);

    expect(measured([-1.6e308, 0, 1.6e308])).toEqual(measured([-1, 0, 1]));
  });

  it("draws the axes of a characterisation without currents", () => {
    const drawing = characterised({ ...silent, fi_curve: { currents: [], rates: [] } });

    expect(marks(drawing)).toEqual({ measured: [], refused: [], failed: [], flat: [] });
    expect(drawing.rects.filter(({ outline }) => outline)).toHaveLength(1);
    expect(labels(drawing)).toEqual(expect.arrayContaining(["0.0", "1.0", "I (model units)"]));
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
    // The raster is 336 wide and 139 high, below the rows for its names and its figures.
    expect(drawn(network).rects.filter(({ width, height }) => width === 336 && height === 139).map(({ y, outline }) => [y, outline])).toEqual([[36, false], [36, true]]);
    expect(sized(drawn(network), 1.5, 1.5).map(({ colour, x, y }) => [colour, Number(x.toFixed(2)), Number(y.toFixed(2))])).toEqual([
      [BLUE, 55.36, 36], [BLUE, 119.2, 133.3], [RED, 253.6, 147.2],
    ]);
  });

  it("names both population counts, and draws the rate of each", () => {
    const drawing = drawn(network);

    expect(drawing.texts.slice(0, 3).map(({ text, colour }) => [text, colour])).toEqual([
      ["E (8)", BLUE], ["I (2)", RED], ["3 spikes, mean rates E 11 Hz and I 21 Hz", "#727d8b"],
    ]);
    expect(drawing.texts.filter(({ text }) => /^(rate|time)/.test(text)).map(({ text, upwards }) => [text, upwards])).toEqual([["rate (Hz)", true], ["time (ms)", false]]);
    // From 0 to a tenth above the highest rate, in a panel 83 high that starts at 185.
    const y = (rate: number) => Number((268 - (83 * rate) / 24.2).toFixed(2));
    expect(drawing.lines.filter(({ colour }) => colour !== PLOT_GRID)
      .map(({ colour, parts }) => [colour, parts.flat().map((point) => point.map((value) => Number(value.toFixed(2))))])).toEqual([
      // Two bins of 50 ms, each rate over the whole of its bin.
      [BLUE, [[52, y(10)], [220, y(10)], [220, y(12)], [388, y(12)]]], [RED, [[52, y(20)], [220, y(20)], [220, y(22)], [388, y(22)]]],
    ]);
  });

  it("draws a rate under the spikes that made it, also where the last bin ends before the run", () => {
    const drawing = drawn({ ...network, exc_rates: [0, 0, 0, 125], inh_rates: [0, 0, 0, 0], rate_time: [0, 20, 40, 60], spike_neurons: [3, 3], spike_times: [61, 79], n_spikes: 2 });

    const spikes = sized(drawing, 1.5, 1.5).map(({ x }) => x);
    const raised = drawing.lines.filter(({ colour }) => colour === BLUE).flatMap(({ parts }) => parts.flat()).filter(([, y]) => y < 200).map(([x]) => x);
    expect(raised.map((x) => Number(x.toFixed(2)))).toEqual([253.6, 320.8]);
    for (const x of spikes) expect([x > (raised[0] ?? NaN), x < (raised[1] ?? NaN)]).toEqual([true, true]);
  });

  it("skips the rate panel when there is only one rate sample", () => {
    const drawing = drawn({ ...network, rate_time: [0] });

    expect(labels(drawing)).toEqual(["E (8)", "I (2)", "3 spikes, mean rates E 11 Hz and I 21 Hz"]);
    expect(drawing.lines).toEqual([]);
    expect(drawing.rects.filter(({ outline }) => outline)).toHaveLength(1);
  });
});

describe("phase portrait data custody", () => {
  it("centres a stationary state and rejects unpaired samples", () => {
    expect(portrait({ v: [1], w: [] })).toEqual(NOTHING);

    for (const state of [{ v: [1], w: [-4] }, { v: [1e17], w: [-1e308] }]) {
      const [dot, ...others] = portrait(state).shapes;
      expect(others).toEqual([]);
      const { x, y, width, height } = extentOf(dot?.parts ?? []);
      expect([x, y, width, height].map((value) => Number(value.toFixed(2)))).toEqual([216, 134, 8, 8]);
    }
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
  });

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
      [RED, Number((52 + 836 / 22).toFixed(2)), Number((268 - (status === "partial" ? 232 : 246) * (7.25 / 49.5)).toFixed(2))],
    ]);
    const warnings = labels(drawing).filter((label) => /invalid|undefined/.test(label));
    expect(warnings).toEqual({
      partial: ["partial domain: w 25%, v 0% of samples invalid, no contour there"],
      empty: ["field undefined on the whole grid (w 100%, v 100% invalid)"],
      complete: [],
    }[status]);
  });
});
