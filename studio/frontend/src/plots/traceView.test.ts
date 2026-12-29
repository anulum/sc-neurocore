// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the trace view on a real canvas

/**
 * Cases for the default trace view, drawn on a real canvas.
 *
 * Zoom and crosshair are arguments here, not refs, so the interaction states
 * that used to need a mouse are ordinary inputs.
 */

import { describe, expect, it } from "vitest";

import type { ImportedTrace, SimulateResponse } from "../api/client";
import { PLOT_AXIS, PLOT_COLORS, PLOT_GRID } from "../simulationPlotCanvas";
import { plotFrame } from "./plotFrame";
import { completedRun, extentOf, plotCanvas, type Area, type Drawing } from "./plotTestSupport";
import {
  CURRENT_PANEL_LABEL,
  drawTraceView,
  traceAxisGroups,
  traceAxisLabel,
  type TraceViewOptions,
} from "./traceView";

const FRAME = plotFrame(400, 300);

/** No zoom, no crosshair, no overlay. */
const PLAIN: TraceViewOptions = {
  crosshair: null,
  importedTrace: null,
  zoom: { xMax: NaN, xMin: NaN },
};

const [FIRST, SECOND, DRIVE] = PLOT_COLORS;
const SPIKE = "#ff5252";
const IMPORTED = "#ff9800";

/**
 * A run of four samples of one state.
 *
 * @param spikes - Raw step indices at which it spiked.
 * @returns The run.
 */
function run(spikes: number[] = []): SimulateResponse {
  return completedRun({ v: [-65, -60, -20, -64] }, { current_trace: [0, 1, 1, 0], spikes });
}

/**
 * A recording to lay over a run.
 *
 * @param time - Its times in milliseconds.
 * @param voltage - Its voltages.
 * @returns The recording, as the import gives it.
 */
function recorded(time: number[], voltage: number[]): ImportedTrace {
  return {
    time, voltage, dt: 0.1, spikes: [], spike_count: 0,
    stats: { mean: 0, std: 0, min: Math.min(...voltage), max: Math.max(...voltage), threshold_estimate: 0 },
  };
}

/**
 * Draw a run on a canvas of its own.
 *
 * @param result - The run.
 * @param options - What differs from the plain view.
 * @param frame - Where the view may draw.
 * @returns What the canvas shows.
 */
function draw(result: SimulateResponse, options: Partial<TraceViewOptions> = {}, frame = FRAME): Drawing {
  const { ctx, drawn } = plotCanvas(frame.width, frame.height);
  drawTraceView(ctx, frame, result, { ...PLAIN, ...options });
  return drawn();
}

/** The texts of a drawing, in the order they were drawn. */
const labels = (drawing: Drawing): string[] => drawing.texts.map(({ text }) => text);

/** The names along the vertical axes, from top to bottom. */
const axisNames = (drawing: Drawing): string[] => drawing.texts.filter(({ upwards }) => upwards).map(({ text }) => text);

/** The panels, from top to bottom. */
const panels = (drawing: Drawing): Area[] => drawing.rects.filter(({ outline }) => outline);

/**
 * The points of every line in one colour.
 *
 * @param drawing - What a canvas shows.
 * @param colour - The colour.
 * @param opacity - How much the line covers.
 * @returns One list of points for each line, rounded to a thousandth of a pixel.
 */
function linesIn(drawing: Drawing, colour: string, opacity = 1): number[][][] {
  return drawing.lines.filter((line) => line.colour === colour && line.opacity === opacity)
    .map(({ parts }) => parts.flat().map((point) => point.map((value) => Number(value.toFixed(3)))));
}

/**
 * Where the overlaid recording lies.
 *
 * @param drawing - What a canvas shows.
 * @returns The rectangle its dashes fill, or `null` without a recording.
 */
function overlayExtent(drawing: Drawing): Area | null {
  const dashes = drawing.shapes.filter(({ colour }) => colour === IMPORTED);
  return dashes.length === 0 ? null : extentOf(dashes.flatMap(({ parts }) => parts));
}

/**
 * Whether a mark stays inside a panel, but for half the width of its line.
 *
 * @param inner - The rectangle the mark fills.
 * @param outer - The panel.
 * @returns Whether it does.
 */
function within(inner: Area, outer: Area): boolean {
  return inner.x >= outer.x - 1 && inner.y >= outer.y - 1 &&
    inner.x + inner.width <= outer.x + outer.width + 1 && inner.y + inner.height <= outer.y + outer.height + 1;
}

describe("drawTraceView", () => {
  it("labels both axes and draws the trace through its samples", () => {
    const drawing = draw(run());

    // No unit is declared for v, so the axis names the state, not mV.
    expect(axisNames(drawing)).toEqual(["v", "drive"]);
    expect(labels(drawing).filter((label) => label === "v")).toHaveLength(2);
    expect(labels(drawing)).not.toContain("mV");
    expect(labels(drawing)).toContain("time (ms)");
    // The axis runs from -65 to -20 and 6 % of that further on each side.
    const y = (v: number) => Number((22 + 198 * (1 - (v + 67.7) / 50.4)).toFixed(3));
    expect(linesIn(drawing, FIRST)).toEqual([[[52, y(-65)], [164, y(-60)], [276, y(-20)], [388, y(-64)]]]);
    // The legend stands on a row of its own above the panels.
    expect(drawing.rects.filter(({ colour }) => colour === FIRST)).toMatchObject([{ x: 52, y: 13, width: 8, height: 2 }]);
    expect(drawing.texts.slice(0, 2).map(({ text, colour, at: [, y] }) => [text, colour, y])).toEqual([["v", FIRST, 18], [CURRENT_PANEL_LABEL, DRIVE, 18]]);
  });

  it("labels the axis with a unit the run declares", () => {
    const declared: SimulateResponse = {
      ...run(),
      state_layout: {
        schema_version: "studio.state-layout.v1", source: "descriptor", schema_profile: "test", recorded: ["v"], complete: true,
        incomplete_reasons: [], undeclared_mutable: [], custody_notes: [],
        variables: [{
          name: "v", unit: "mV", role: "biological", meaning: "membrane voltage", declared_init: -65, kind: "scalar", shape: null,
          observable: true, reason: "", trace: "per-step",
        }],
      },
    };

    expect(axisNames(draw(declared))).toEqual(["mV", "drive"]);
  });

  it("does not claim a unit for the drive that no model declares", () => {
    const drawing = draw(run());

    expect(labels(drawing)).toContain(CURRENT_PANEL_LABEL);
    expect(labels(drawing)).not.toContain("nA");
    // From 0 to 1 and a tenth more, in a panel 40 high that starts at 224.
    const top = Number((224 + 40 * (1 - 1 / 1.1)).toFixed(3));
    expect(linesIn(drawing, DRIVE)).toEqual([[[52, 264], [164, top], [276, top], [388, 264]]]);
  });

  it.each([-65, 1e17, 1e308])("draws a state that is %d all the time in the middle of its panel", (value) => {
    const [line] = linesIn(draw(completedRun({ v: [value, value] })), FIRST);

    expect(line?.map(([, y]) => y)).toEqual([121, 121]);
  });

  it("draws a drive that goes from one end of all numbers to the other", () => {
    const drawing = draw(completedRun({ v: [-65, -60, -20] }, { current_trace: [-Number.MAX_VALUE, 0, Number.MAX_VALUE] }));

    expect(linesIn(drawing, DRIVE)).toEqual([[[52, 264], [220, 244], [388, 224]]]);
  });

  it.each([5, 1e17, -1e300])("draws a drive of %d that never changes near the middle of its panel, not along its edge", (value) => {
    const [line] = linesIn(draw({ ...run(), current_trace: [value, value, value, value] }), DRIVE);

    // As much above as below, and a tenth more.
    expect(new Set(line?.map(([, y]) => y))).toEqual(new Set([Number((264 - 40 / 2.2).toFixed(3))]));
  });

  it("marks each spike in the trace and in a row of its own, and leaves the row out of a run without one", () => {
    const spiking = draw(run([1, 2]));
    const silent = draw(run([]));

    // Step 1 is sampled after 0.2 ms and step 2 after 0.3 ms, on an axis from 0.1 to 0.4 ms.
    expect(linesIn(spiking, SPIKE)).toEqual([[[164, 248], [164, 266]], [[276, 248], [276, 266]]]);
    expect(linesIn(spiking, SPIKE, 0.2)).toEqual([[[164, 22], [164, 198]], [[276, 22], [276, 198]]]);
    expect(panels(spiking).map(({ y, height }) => [y, height])).toEqual([[22, 176], [202, 40], [246, 22]]);
    expect(linesIn(silent, SPIKE)).toEqual([]);
    expect(linesIn(silent, SPIKE, 0.2)).toEqual([]);
    expect(panels(silent).map(({ y, height }) => [y, height])).toEqual([[22, 198], [224, 40]]);
  });

  it("says what it is zoomed to, and only when it is zoomed", () => {
    /** The name of the time axis: the last text, on the lowest row. */
    const name = (drawing: Drawing) => drawing.texts.at(-1);
    expect(name(draw(run(), { zoom: { xMax: 0.3, xMin: 0.1 } }))).toMatchObject({
      text: "time (ms), zoomed to 0.1–0.3 (double-click to reset)", colour: "#4fc3f7", at: [expect.any(Number), 294],
    });
    expect(name(draw(run(), { zoom: { xMax: 20, xMin: 12.5 } }))?.text).toContain("zoomed to 12.5–20 ");
    expect(name(draw(run()))).toMatchObject({ text: "time (ms)", colour: PLOT_AXIS, at: [expect.any(Number), 294] });
  });

  it("cuts everything outside a zoomed window at the panel it belongs to", () => {
    const zoomed = draw(run([0, 1, 2]), { zoom: { xMin: 0.2, xMax: 0.3 } });

    const [trace, drive, raster] = panels(zoomed);
    if (!trace || !drive || !raster) throw new Error("Expected three panels");
    // The first sample and the first spike lie one window to the left of the panel, over the axis.
    expect(linesIn(zoomed, FIRST)[0]?.[0]?.[0]).toBeCloseTo(52 - 336, 2);
    for (const opacity of [1, 0.2]) expect(linesIn(zoomed, SPIKE, opacity).map(([start]) => start?.[0])).toEqual([52, 388]);
    for (const [colour, opacity, panel, width] of [
      [FIRST, 1, trace, 1.2], [SPIKE, 0.2, trace, 1], [DRIVE, 1, drive, 1.5], [SPIKE, 1, raster, 1.5],
    ] as const) {
      const lines = zoomed.lines.filter((line) => line.colour === colour && line.opacity === opacity);
      expect(lines.length).toBeGreaterThan(0);
      for (const { clip } of lines) {
        expect(clip?.x).toBeCloseTo(panel.x - width / 2, 3);
        expect(clip?.y).toBeCloseTo(panel.y - width / 2, 3);
        expect(clip?.width).toBeCloseTo(panel.width + width, 3);
        expect(clip?.height).toBeCloseTo(panel.height + width, 3);
      }
    }
  });

  it("rules the crosshair where it is asked to and nowhere otherwise", () => {
    // Its dashes are the only shape of a run without a recording.
    const [rule, ...others] = draw(run(), { crosshair: 123 }).shapes;
    expect(others).toEqual([]);
    const { x, y, width, height } = extentOf(rule?.parts ?? []);
    expect(x + width / 2).toBeCloseTo(123, 2);
    expect(y).toBeCloseTo(22, 2);
    // Down to the lowest panel, whose edge is at 268.
    expect(y + height).toBeCloseTo(268, 2);
    expect(draw(run()).shapes).toEqual([]);
  });

  it("overlays an imported trace when there is one", () => {
    const drawing = draw(run(), { importedTrace: recorded([0.1, 0.2, 0.3, 0.4], [-66, -61, -25, -63]) });

    const overlay = overlayExtent(drawing);
    const [panel] = panels(drawing);
    if (!overlay || !panel) throw new Error("The recording is not drawn");
    expect(within(overlay, panel)).toBe(true);
    expect(overlay.width).toBeGreaterThan(330);
    expect(drawing.texts.filter(({ colour }) => colour === IMPORTED).map(({ text }) => text)).toEqual(["imported"]);
    expect(overlayExtent(draw(run()))).toBeNull();
  });

  it("draws a reimported voltage on its own axis when another state is first", () => {
    const voltage = [-65, -60, -20, -64];
    const result = completedRun({ u: [0, 0.1, 0.2, 0.3], v: voltage });

    const drawing = draw(result, { importedTrace: recorded(result.time, voltage) });

    // The same samples on the same axis: the dashes lie along the line of v.
    const overlay = overlayExtent(drawing);
    const [line] = drawing.lines.filter(({ colour }) => colour === SECOND);
    if (!overlay || !line) throw new Error("Expected the state and the recording");
    const own = extentOf(line.parts);
    for (const side of ["x", "y", "width", "height"] as const) expect(Math.abs(overlay[side] - own[side])).toBeLessThan(2);
    expect(axisNames(drawing)).toEqual(["u", "v", "drive"]);
  });

  it("draws its axes and no line for a run with no samples at all", () => {
    const drawing = draw(completedRun({}));

    expect(drawing.lines.filter(({ colour }) => colour !== PLOT_GRID)).toEqual([]);
    expect(drawing.lines.length).toBeGreaterThan(0);
    // Its state axis goes from -1 to 1, so it still has numbers.
    expect(labels(drawing)).toContain("-1.0");
    expect(labels(drawing).filter((label) => !/^-?[0-9.]+$/.test(label))).toEqual([CURRENT_PANEL_LABEL, "drive", "time (ms)"]);
  });

  it("numbers the state axis by the finite samples alone", () => {
    const numbers = (drawing: Drawing) => labels(drawing).filter((label) => /^-?[0-9.]+$/.test(label));

    expect(numbers(draw(completedRun({ v: [-65, NaN, -20, -Infinity] })))).toEqual(numbers(draw(completedRun({ v: [-65, -30, -20, -40] }))));
  });

  it("marks the only sample of a run of one step, and its spike, at the left edge", () => {
    const drawing = draw(completedRun({ v: [-65] }, { dt: 1, time: [1], spikes: [0] }));

    // The axis has no length: all it shows is its start, under the edge.
    expect(linesIn(drawing, SPIKE)).toEqual([[[52, 248], [52, 266]]]);
    expect(linesIn(drawing, SPIKE, 0.2)).toEqual([[[52, 22], [52, 198]]]);
    const [step, name] = drawing.texts.slice(-2);
    expect([step?.text, name?.text]).toEqual(["1", "time (ms)"]);
    expect((step?.at[0] ?? NaN) + (step?.width ?? NaN) / 2).toBeCloseTo(52, 2);
  });

  it("draws nothing when the frame is too short for the stacked panels", () => {
    // The legend, 30 for the states, 40 for the drive, two gaps of 4 and the rows of the time axis.
    expect(panels(draw(run(), {}, plotFrame(400, 132))).map(({ height }) => height)).toEqual([30, 40]);
    expect(draw(run(), {}, plotFrame(400, 131))).toEqual({ texts: [], rects: [], lines: [], shapes: [] });
  });
});

describe("traceAxisGroups", () => {
  it("gives gating variables their own axis beside a voltage", () => {
    // Hodgkin-Huxley: v swings over ~100 mV, the gates over at most 1.
    const groups = traceAxisGroups({
      v: [-75, 31, -65],
      m: [0.02, 0.99, 0.05],
      h: [0.07, 0.58, 0.6],
      n: [0.33, 0.77, 0.32],
    });
    expect(groups).toEqual({ primary: ["v"], secondary: ["m", "h", "n"] });
  });

  it("keeps states of a comparable swing on one axis", () => {
    expect(traceAxisGroups({ v: [-70, -50], v_d: [-72, -55] })).toEqual({ primary: ["v", "v_d"], secondary: [] });
  });

  it("takes the swing of a state from its finite samples", () => {
    // Without the lost sample v swings over 20 and w over 15; counted in, v would leave w an axis of its own.
    expect(traceAxisGroups({ v: [-70, Number.POSITIVE_INFINITY, -50], w: [0, Number.NaN, 15] }))
      .toEqual({ primary: ["v", "w"], secondary: [] });
  });

  it("splits off a state that never moves from one that does, and handles none", () => {
    expect(traceAxisGroups({ v: [-70, -50], w: [0, 0] })).toEqual({ primary: ["v"], secondary: ["w"] });
    expect(traceAxisGroups({})).toEqual({ primary: [], secondary: [] });
  });
});

describe("traceAxisLabel", () => {
  it("names the declared unit only when every state on the axis declares the same one", () => {
    expect(traceAxisLabel(["v", "v_d"], { v: "mV", v_d: "mV" })).toBe("mV");
    expect(traceAxisLabel(["h", "n"], { h: "", n: "" })).toBe("h, n");
    expect(traceAxisLabel(["v", "w"], { v: "mV", w: "pA" })).toBe("v, w");
  });
});

describe("drawTraceView with gating variables", () => {
  it("draws two state panels and never claims mV for undeclared states", () => {
    const drawing = draw(completedRun(
      { v: [-75, 31, -65, -70], m: [0.02, 0.99, 0.05, 0.03], h: [0.07, 0.58, 0.6, 0.6] },
      { current_trace: [0, 1, 1, 0] },
    ));

    expect(axisNames(drawing)).toEqual(["v", "m, h", "drive"]);
    expect(labels(drawing)).not.toContain("mV");
    const [voltage, gates] = panels(drawing);
    if (!voltage || !gates) throw new Error("Expected two state panels");
    const lines = drawing.lines.filter(({ colour, clip }) => PLOT_COLORS.slice(0, 3).some((own) => own === colour) && (clip?.y ?? 300) < 200);
    expect(lines.map(({ colour, parts }) => [colour, within(extentOf(parts), voltage), within(extentOf(parts), gates)])).toEqual([
      [FIRST, true, false], [SECOND, false, true], [DRIVE, false, true],
    ]);
  });
});

it("keeps visible imported voltages inside the state panel and outside the drive panel", () => {
  const importedTrace = recorded([-1, 0.1, 0.3, 0.4, 1], [9999, -120, 45, 0, -9999]);

  const drawing = draw(run(), { importedTrace });

  const overlay = overlayExtent(drawing);
  const [panel] = panels(drawing);
  if (!overlay || !panel) throw new Error("The recording is not drawn");
  expect(within(overlay, panel)).toBe(true);
  // The voltages before and after the run would press the visible ones flat.
  expect(overlay.height).toBeGreaterThan(0.8 * panel.height);
  for (const xMin of [-4, 2]) {
    const outside = draw(run(), { importedTrace, zoom: { xMin, xMax: xMin + 1 } });
    expect(overlayExtent(outside)).toBeNull();
    expect(labels(outside)).not.toContain("imported");
  }
});

it("draws a long negative drive inside its own panel without spreading the samples", () => {
  const time = Array.from({ length: 150000 }, (_, index) => index / 10);

  const drawing = draw(completedRun({ v: time }, { time, current_trace: time.map((_, i) => i % 2 ? -20 : -21) }));

  const drive = panels(drawing)[1];
  const [line] = linesIn(drawing, DRIVE);
  if (!drive || !line) throw new Error("Missing drive panel");
  const extent = extentOf([line.map(([x = NaN, y = NaN]) => [x, y] as const)]);
  expect(within(extent, drive)).toBe(true);
  expect(extent.height).toBeGreaterThan(30);
});

it("distinguishes sub-millisecond ticks and terminates at adjacent representable times", () => {
  const fine = draw(run(), { zoom: { xMin: 0.11, xMax: 0.12 } });
  const below = fine.texts.filter(({ at: [, y], colour }) => y === FRAME.height - 20 && colour === PLOT_AXIS).map(({ text }) => text);
  expect(below).toContain("0.112");
  expect(below).toContain("0.114");
  expect(labels(fine)).toContain("time (ms), zoomed to 0.11–0.12 (double-click to reset)");

  const adjacent = draw(run(), { zoom: { xMin: 1, xMax: 1 + Number.EPSILON } });
  expect(adjacent.texts.length).toBeLessThan(50);
  expect(labels(adjacent).some((label) => label.startsWith("time (ms)"))).toBe(true);
});
