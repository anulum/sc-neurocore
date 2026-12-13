// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

/**
 * Cases for the default trace view.
 *
 * Zoom and crosshair are arguments here, not refs, so the interaction states
 * that used to need a mouse are ordinary inputs.
 */

import { describe, expect, it } from "vitest";

import type { ImportedTrace, SimulateResponse } from "../api/client";
import { PLOT_COLORS } from "../simulationPlotCanvas";
import { drewNonFinite, mockPlotContext } from "./mockPlotContext";
import { plotFrame } from "./plotFrame";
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

/**
 * A run with one variable and the spikes given.
 *
 * @param spikes - Raw step indices at which it spiked.
 * @returns A run with only what the trace view reads.
 */
function run(spikes: number[] = []): SimulateResponse {
  return {
    current_trace: [0, 1, 1, 0],
    dt: 0.1,
    spikes,
    states: { v: [-65, -60, -20, -64] },
    time: [0.1, 0.2, 0.3, 0.4],
  } as unknown as SimulateResponse;
}

describe("drawTraceView", () => {
  it("labels both axes and draws the trace", () => {
    const recording = mockPlotContext();

    drawTraceView(recording.ctx, FRAME, run(), PLAIN);

    const labels = recording.texts.map((t) => t.text);
    // No unit is declared for v, so the axis names the state, not mV.
    expect(labels.filter((label) => label === "v")).toHaveLength(2);
    expect(labels).not.toContain("mV");
    expect(labels).toContain("ms");
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("labels the axis with a unit the run declares", () => {
    const recording = mockPlotContext();
    const declared = {
      ...run(),
      state_layout: { variables: [{ name: "v", unit: "mV" }] },
    } as unknown as SimulateResponse;

    drawTraceView(recording.ctx, FRAME, declared, PLAIN);

    expect(recording.texts.map((t) => t.text)).toContain("mV");
  });

  it("does not claim a unit for the drive that no model declares", () => {
    const recording = mockPlotContext();

    drawTraceView(recording.ctx, FRAME, run(), PLAIN);

    const labels = recording.texts.map((t) => t.text);
    expect(labels).toContain(CURRENT_PANEL_LABEL);
    expect(labels).toContain("drive");
    expect(labels).not.toContain("nA");
  });

  it("draws no raster band for a run that never spiked", () => {
    const withSpikes = mockPlotContext();
    const without = mockPlotContext();

    drawTraceView(withSpikes.ctx, FRAME, run([1, 2]), PLAIN);
    drawTraceView(without.ctx, FRAME, run([]), PLAIN);

    expect(withSpikes.strokes).toContain("#ff5252");
    expect(without.strokes).not.toContain("#ff5252");
  });

  it("says what it is zoomed to, and only when it is zoomed", () => {
    const zoomed = mockPlotContext();
    const whole = mockPlotContext();

    drawTraceView(zoomed.ctx, FRAME, run(), { ...PLAIN, zoom: { xMax: 0.3, xMin: 0.1 } });
    drawTraceView(whole.ctx, FRAME, run(), PLAIN);

    expect(zoomed.texts.map((t) => t.text)).toContain(
      "zoom: 0.1–0.3 ms (dbl-click to reset)",
    );
    expect(whole.texts.some((t) => t.text.startsWith("zoom:"))).toBe(false);
  });

  it("rules the crosshair where it is asked to and nowhere otherwise", () => {
    const withCross = mockPlotContext();
    const without = mockPlotContext();

    drawTraceView(withCross.ctx, FRAME, run(), { ...PLAIN, crosshair: 123 });
    drawTraceView(without.ctx, FRAME, run(), PLAIN);

    expect(withCross.path).toContain("M123,8");
    expect(without.path.some((p) => p.startsWith("M123,"))).toBe(false);
  });

  it("overlays an imported trace when there is one", () => {
    const recording = mockPlotContext();
    const imported = {
      dt: 0.1,
      spikes: [],
      time: [0.1, 0.2, 0.3, 0.4],
      voltage: [-66, -61, -25, -63],
    } as unknown as ImportedTrace;

    drawTraceView(recording.ctx, FRAME, run(), { ...PLAIN, importedTrace: imported });

    expect(recording.strokes).toContain("#ff9800");
    expect(drewNonFinite(recording)).toBe(false);
  });

  it("draws a reimported voltage on its own axis when another state is first", () => {
    const recording = mockPlotContext();
    const base = run();
    const voltage = [-65, -60, -20, -64];
    const result = { ...base, states: { u: [0, 0.1, 0.2, 0.3], v: voltage } };
    const imported: ImportedTrace = {
      voltage, time: base.time, dt: base.dt, spikes: [], spike_count: 0,
      stats: { mean: 0, std: 0, min: -65, max: -20, threshold_estimate: 0 },
    };
    const lines = new Map<string | CanvasGradient | CanvasPattern, string[]>();
    recording.ctx.stroke = () => {
      lines.set(recording.ctx.strokeStyle, recording.path.slice(-voltage.length));
    };

    drawTraceView(recording.ctx, FRAME, result, { ...PLAIN, importedTrace: imported });

    expect(lines.get("#ff9800")).toHaveLength(voltage.length);
    expect(lines.get("#ff9800")).toEqual(lines.get(PLOT_COLORS[1]));
  });

  it("draws finite geometry for a run with no samples at all", () => {
    const recording = mockPlotContext();
    const empty = {
      current_trace: [],
      dt: 0.1,
      spikes: [],
      states: {},
      time: [],
    } as unknown as SimulateResponse;

    drawTraceView(recording.ctx, FRAME, empty, PLAIN);

    expect(drewNonFinite(recording)).toBe(false);
  });

  it("draws nothing when the frame is too short for the stacked panels", () => {
    const recording = mockPlotContext();

    drawTraceView(recording.ctx, plotFrame(400, 101), run(), PLAIN);

    expect(recording.texts).toEqual([]);
    expect(recording.path).toEqual([]);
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
    const recording = mockPlotContext();
    const hh = {
      ...run(),
      states: { v: [-75, 31, -65, -70], m: [0.02, 0.99, 0.05, 0.03], h: [0.07, 0.58, 0.6, 0.6] },
    } as SimulateResponse;

    drawTraceView(recording.ctx, FRAME, hh, PLAIN);

    const labels = recording.texts.map((t) => t.text);
    expect(labels).toContain("v");
    expect(labels).toContain("m, h");
    expect(labels).not.toContain("mV");
    expect(drewNonFinite(recording)).toBe(false);
  });
});

it("keeps visible imported voltages inside the state panel and outside the drive panel", () => {
  const recording = mockPlotContext();
  const importedTrace: ImportedTrace = {
    time: [-1, 0.1, 0.3, 0.4, 1], voltage: [9999, -120, 45, 0, -9999],
    dt: 0.1, spikes: [], spike_count: 0,
    stats: { mean: -15, std: 6324, min: -9999, max: 9999, threshold_estimate: 12633 },
  };
  let start = 0;
  let overlay: string[] = [];
  recording.ctx.beginPath = () => { start = recording.path.length; };
  recording.ctx.stroke = () => {
    if (recording.ctx.strokeStyle === "#ff9800") overlay = recording.path.slice(start);
  };
  drawTraceView(recording.ctx, FRAME, run(), { ...PLAIN, importedTrace });
  const drive = recording.rects.find(rect => rect.y > FRAME.top && rect.height === 40);
  if (!drive) throw new Error("Missing drive panel");
  expect(overlay).toHaveLength(3);
  for (const xMin of [-4, 2]) {
    const outside = mockPlotContext();
    drawTraceView(outside.ctx, FRAME, run(), { ...PLAIN, importedTrace, zoom: { xMin, xMax: xMin + 1 } });
    expect(outside.strokes).not.toContain("#ff9800");
    expect(outside.texts.map(t => t.text)).not.toContain("imported");
  }
  const ys = overlay.map(point => Number(point.split(",")[1]));
  expect(Math.min(...ys)).toBeGreaterThan(FRAME.top);
  expect(Math.max(...ys)).toBeLessThan(drive.y);
  expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(0.8 * (drive.y - FRAME.top));
});

it("draws a long negative drive inside its own panel without spreading the samples", () => {
  const recording = mockPlotContext();
  const time = Array.from({ length: 150000 }, (_, index) => index / 10);
  const current_trace = time.map((_, i) => i % 2 ? -20 : -21);
  const ys: number[] = [];
  recording.ctx.lineTo = (_, y) => { if (recording.ctx.strokeStyle === "#ffb74d") ys.push(y); };
  drawTraceView(recording.ctx, FRAME, { ...run(), time, current_trace, states: { v: time } }, PLAIN);
  const drive = recording.rects.find(rect => rect.y > FRAME.top && rect.height === 40);
  if (!drive) throw new Error("Missing drive panel");
  expect(ys.length).toBeGreaterThan(1);
  expect(Math.min(...ys)).toBeGreaterThanOrEqual(drive.y);
  expect(Math.max(...ys)).toBeLessThanOrEqual(drive.y + drive.height);
  expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(30);
});

it("distinguishes sub-millisecond ticks and terminates at adjacent representable times", () => {
  const fine = mockPlotContext();
  drawTraceView(fine.ctx, FRAME, run(), { ...PLAIN, zoom: { xMin: 0.11, xMax: 0.12 } });
  const labels = fine.texts.filter(label => label.y === FRAME.height - 2).map(label => label.text);
  expect(labels).toContain("0.112");
  expect(labels).toContain("0.114");
  expect(labels).toContain("zoom: 0.11–0.12 ms (dbl-click to reset)");
  const adjacent = mockPlotContext();
  drawTraceView(adjacent.ctx, FRAME, run(), { ...PLAIN, zoom: { xMin: 1, xMax: 1 + Number.EPSILON } });
  expect(drewNonFinite(adjacent)).toBe(false);
  expect(adjacent.texts.length).toBeLessThan(50);
});
