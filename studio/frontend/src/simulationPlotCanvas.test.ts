// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the canvas drawing primitives of the plots

import { createCanvas } from "@napi-rs/canvas";
import { describe, expect, it } from "vitest";

import type { PrecisionResponse } from "./api/client";
import { startCandidateTestServer } from "./candidateTestServer";
import { drawPrecisionView } from "./plots/comparisonViews";
import { plotFrame } from "./plots/plotFrame";
import { PLOT_ROW } from "./plots/plotText";
import { plotCanvas, type Area, type Drawing } from "./plots/plotTestSupport";
import {
  displayIndices,
  drawAxes,
  drawLine,
  PLOT_AXIS,
  PLOT_BORDER,
  PLOT_GRID,
  PLOT_PANEL_BG,
} from "./simulationPlotCanvas";

/**
 * The only line of a drawing.
 *
 * @param drawing - What a canvas shows.
 * @returns Its points, and the part of the canvas it is cut to.
 */
function onlyLine(drawing: Drawing): { colour: string; points: number[][]; clip: Area | null } {
  const [line] = drawing.lines;
  if (line === undefined || drawing.lines.length > 1 || line.parts.length !== 1) throw new Error("Expected one line");
  return { colour: line.colour, points: (line.parts[0] ?? []).map((point) => point.map((value) => Number(value.toFixed(3)))), clip: line.clip };
}

describe("drawAxes", () => {
  it("finishes both axes when a tick cannot advance between adjacent samples", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    const next = 1 + Number.EPSILON;

    drawAxes(ctx, 10, 20, 200, 100, 1, next, 1, next, { x: "I (model units)" });

    const { texts, lines } = drawn();
    expect(texts.map(({ text }) => text)).toEqual(["I (model units)"]);
    expect(lines).toEqual([]);
  });

  it("paints the panel and its border, then a line and a number in the axis colour for each tick", () => {
    const { ctx, drawn } = plotCanvas(400, 200);

    drawAxes(ctx, 30, 20, 200, 100, 0, 10, 0, 5);

    const { texts, rects, lines } = drawn();
    const panel = { x: 30, y: 20, width: 200, height: 100, opacity: 1, clip: null };
    expect(rects).toEqual([
      { ...panel, colour: PLOT_PANEL_BG, outline: false },
      { ...panel, colour: PLOT_BORDER, outline: true },
    ]);
    // The numbers at 0 and 5 would touch the edges of the panel, so the vertical axis leaves them out.
    expect(texts.map(({ text }) => text)).toEqual(["1", "2", "3", "4", "0", "2", "4", "6", "8", "10"]);
    expect(texts.every(({ colour }) => colour === PLOT_AXIS)).toBe(true);
    expect(lines.map(({ parts }) => parts)).toEqual([
      ...[100, 80, 60, 40].map((y) => [[[30, y], [230, y]]]),
      ...[30, 70, 110, 150, 190, 230].map((x) => [[[x, 20], [x, 120]]]),
    ]);
    expect(lines.every(({ colour }) => colour === PLOT_GRID)).toBe(true);
    const ends = texts.slice(0, 4).map(({ text, at: [x] }) => x + ctx.measureText(text).width);
    for (const end of ends) expect(end).toBeCloseTo(26, 2);
    texts.slice(4).forEach(({ text, at: [x, y] }, i) => {
      expect(x + ctx.measureText(text).width / 2).toBeCloseTo(30 + 40 * i, 2);
      expect(y).toBe(132);
    });
  });

  it("names the horizontal axis in the middle, on a row of its own below the numbers", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawAxes(ctx, 52, 20, 200, 100, 0, 10, 0, 5, { x: "t (ms)" });

    const name = drawn().texts.at(-1);
    expect(name).toMatchObject({ text: "t (ms)", colour: PLOT_AXIS, upwards: false });
    expect((name?.at[0] ?? 0) + ctx.measureText("t (ms)").width / 2).toBeCloseTo(152, 2);
    expect(name?.at[1]).toBe(146);

    // A name longer than the axis is squeezed into its length.
    const long = "a parameter with a name longer than its axis";
    drawAxes(ctx, 52, 20, 200, 100, 0, 10, 0, 5, { x: long });
    const squeezed = drawn().texts.at(-1);
    expect(squeezed).toMatchObject({ text: long });
    expect(squeezed?.at[0]).toBeCloseTo(52, 2);
    expect(squeezed?.width).toBeCloseTo(200, 2);
  });

  it("names the vertical axis upwards beside its numbers, which then have less room", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    /** The numbers of an axis from 1000 to 1002, and its name when it has one. */
    const vertical = (text: { y?: string }) => {
      drawAxes(ctx, 52, 20, 200, 100, 0, 1, 1000.01, 1000.07, { ...text, numbered: false });
      return drawn().texts;
    };

    const plain = vertical({});
    expect(plain.map(({ text }) => text)).toEqual(["1000.02", "1000.04", "1000.06"]);
    for (const { at: [x], width } of plain) {
      expect(width).toBeCloseTo(ctx.measureText("1000.02").width, 2);
      expect(x + width).toBeCloseTo(48, 2);
    }

    const named = vertical({ y: "u" });
    const name = named.at(-1);
    expect(name).toMatchObject({ text: "u", upwards: true, colour: PLOT_AXIS });
    expect(name?.at[0]).toBeCloseTo(10, 2);
    expect((name?.at[1] ?? 0) - (name?.width ?? 0) / 2).toBeCloseTo(70, 2);
    // Squeezed between the name and the panel.
    for (const { at: [x], width } of named.slice(0, -1)) {
      expect(x).toBeCloseTo(14, 2);
      expect(width).toBeCloseTo(34, 2);
    }

    const [long] = vertical({ y: "the names of many states on one axis" }).slice(-1);
    expect(long?.width).toBeCloseTo(100, 2);
    expect(long?.at[1]).toBeCloseTo(120, 2);
  });

  it("numbers a low panel with fewer lines, and the horizontal axis only where it is asked to", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    /** The numbers of a panel this high, and how many gridlines it has; six of them are upright. */
    const numbers = (height: number) => {
      drawAxes(ctx, 52, 20, 200, height, 0, 10, 0, 6, { numbered: false });
      const { texts, lines } = drawn();
      return [texts.map(({ text }) => text), lines.length];
    };

    expect(numbers(100)).toEqual([["2", "4"], 8]);
    expect(numbers(40)).toEqual([["5"], 7]);
    expect(numbers(17)).toEqual([["5"], 7]);
  });
});

describe("drawLine", () => {
  it("marks a single paired sample at its coordinates without extending it across time", () => {
    const ctx = createCanvas(160, 120).getContext("2d");
    ctx.fillStyle = "#123456";
    drawLine(ctx as unknown as CanvasRenderingContext2D, 20, 10, 100, 80, [3], [1], 2, 6, 0, 4, "#4fc3f7");
    // A quarter of the time span, a quarter of the way up from the bottom.
    expect([...ctx.getImageData(45, 70, 1, 1).data]).toEqual([79, 195, 247, 255]);
    expect(ctx.getImageData(55, 70, 1, 1).data[3]).toBe(0);
    expect(ctx.fillStyle).toBe("#123456");
  });

  it("shows both compiled and reference samples for a one-step precision run", async () => {
    const server = await startCandidateTestServer();
    try {
      const response = await fetch(server.origin + "/api/precision", {
        method: "POST", headers: { "Content-Type": "application/json", Origin: server.origin },
        body: JSON.stringify({
          equations: ["dv/dt = I"], init: { v: 0 }, current: 1 + 2 ** -25,
          dt: 1, duration: 1, q_format: "Q8.24",
        }),
      });
      expect(response.status).toBe(200);
      const result = await response.json() as PrecisionResponse;
      expect(result.float_result.states.v).toEqual([1 + 2 ** -25]);
      expect(result.fixed_result.states.v).toEqual([1]);
      const frame = plotFrame(1100, 500);
      const ctx = createCanvas(frame.width, frame.height).getContext("2d");
      drawPrecisionView(ctx as unknown as CanvasRenderingContext2D, frame, result);
      // The one timestamp lies on the left edge. Higher voltage must be above lower voltage.
      const column = ctx.getImageData(frame.left, 0, 1, frame.height).data;
      const colours = Array.from({ length: frame.height }, (_, y) => column.slice(4 * y, 4 * y + 4).join(","));
      // Skip the single legend row and the labels between the panels.
      const top = frame.top + PLOT_ROW;
      const reference = colours.indexOf("79,195,247,255", top);
      const compiled = colours.indexOf("255,82,82,255", top);
      expect(reference).toBeGreaterThanOrEqual(top);
      expect(compiled).toBeGreaterThan(reference);
      expect(colours.indexOf("255,183,77,255", frame.height / 2)).toBeGreaterThan(compiled);
    } finally {
      await server.stop();
    }
  });

  it("keeps a flat trace on its baseline when all measured voltages agree", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawAxes(ctx, 10, 20, 200, 100, 0, 2, -65, -65);
    expect(drawn().texts.map(({ text }) => text)).toEqual(["0.0", "0.5", "1.0", "1.5", "2.0"]);

    drawLine(ctx, 10, 20, 200, 100, [0, 1, 2], [-65, -65, -65], 0, 2, -65, -65, "#4fc3f7");

    expect(onlyLine(drawn()).points).toEqual([[10, 120], [110, 120], [210, 120]]);
  });

  it("preserves both extrema and acquisition order when a single timestamp fills one pixel", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawLine(ctx, 10, 20, 1, 100, [3, 3, 3, 3, 3], [5, 10, 6, 0, 4], 3, 3, 0, 10, "#4fc3f7");
    expect(onlyLine(drawn()).points).toEqual([[10, 70], [10, 20], [10, 120], [10, 80]]);
  });

  it("strokes a line in its colour through the scaled samples, cut half its width outside the panel", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawLine(ctx, 20, 30, 100, 50, [0, 1], [0, 10], 0, 1, 0, 10, "#4fc3f7", 2);
    expect(onlyLine(drawn())).toEqual({ colour: "#4fc3f7", points: [[20, 80], [120, 30]], clip: { x: 19, y: 29, width: 102, height: 52 } });

    // Nothing that is drawn later is cut.
    ctx.fillRect(0, 0, 400, 200);
    expect(drawn().rects[0]?.clip).toBeNull();
  });

  it("draws the paired prefix when the two lists disagree in length", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawLine(ctx, 0, 0, 100, 50, [0, 0.5, 1], [0, 10], 0, 1, 0, 10, "#4fc3f7", 2);
    expect(onlyLine(drawn()).points).toEqual([[0, 50], [50, 0]]);
  });

  it("draws nothing at all when one list is empty", () => {
    const { ctx, drawn } = plotCanvas(400, 200);
    drawLine(ctx, 0, 0, 100, 50, [0, 1], [], 0, 1, 0, 10, "#4fc3f7", 2);
    expect(drawn().lines).toEqual([]);
  });

  it("cuts a long path without moving what it shows", () => {
    const { time, voltage } = longTrace(100_000);
    const { ctx, drawn } = plotCanvas(800, 200);
    drawLine(ctx, 0, 0, 800, 200, time, voltage, 0, time.at(-1) ?? 0, -80, 40, "#4fc3f7");

    const { points } = onlyLine(drawn());
    expect(points.length).toBeLessThanOrEqual(4 * 800 + 2);
    // The first sample is a spike at 30 mV on a -80..40 mV axis 200 px tall.
    const top = Number((200 - ((30 + 80) / 120) * 200).toFixed(3));
    expect(points[0]).toEqual([0, top]);
    expect(points.filter(([, y]) => y === top)).toHaveLength(voltage.filter((value) => value === 30).length);
  });
});

/**
 * A long membrane-like trace: a slow ramp with narrow spikes.
 *
 * @param samples - How many samples.
 * @returns Time and voltage, time strictly increasing.
 */
function longTrace(samples: number): { time: number[]; voltage: number[] } {
  const time = Array.from({ length: samples }, (_, i) => i * 0.1);
  const voltage = time.map((t, i) => (i % 997 === 0 ? 30 : -70 + 10 * Math.sin(t / 50)));
  return { time, voltage };
}

describe("displayIndices", () => {
  it("keeps every sample of a series the panel can hold", () => {
    expect(displayIndices([0, 1, 2], [5, 6, 7], 0, 2, 100)).toEqual([0, 1, 2]);
    expect(displayIndices([0, 1], [5], 0, 1, 0)).toEqual([0]);
  });

  it("keeps every sample when the horizontal values do not increase", () => {
    const x = Array.from({ length: 1000 }, (_, i) => Math.sin(i));
    const y = Array.from({ length: 1000 }, (_, i) => Math.cos(i));
    expect(displayIndices(x, y, -1, 1, 10)).toHaveLength(1000);
  });

  it("strokes at most four samples per column and keeps every visible extreme", () => {
    const { time, voltage } = longTrace(200_000);
    const kept = displayIndices(time, voltage, 0, time.at(-1) ?? 0, 800);

    expect(kept.length).toBeLessThanOrEqual(4 * 800 + 2);
    const keptValues = kept.map((i) => voltage[i] ?? Number.NaN);
    const highest = (values: number[]) => values.reduce((a, b) => Math.max(a, b), -Infinity);
    const lowest = (values: number[]) => values.reduce((a, b) => Math.min(a, b), Infinity);
    expect(highest(keptValues)).toBe(highest(voltage));
    expect(lowest(keptValues)).toBe(lowest(voltage));
    // Every spike sample survives: a spike is a column maximum.
    const spikes = voltage.flatMap((v, i) => (v === 30 ? [i] : []));
    expect(spikes.every((i) => kept.includes(i))).toBe(true);
    expect(kept[0]).toBe(0);
    expect(kept.at(-1)).toBe(voltage.length - 1);
    expect([...kept].sort((a, b) => a - b)).toEqual(kept);
  });

  it("strokes the visible window and one sample either side of it", () => {
    const { time, voltage } = longTrace(100_000);
    const kept = displayIndices(time, voltage, 1000, 2000, 200);

    expect(kept[0]).toBe(9999);
    expect(kept.at(-1)).toBe(20001);
    expect(kept.every((i) => i >= 9999 && i <= 20001)).toBe(true);
  });

  it("leaves non-finite samples out of the extremes", () => {
    const time = Array.from({ length: 5000 }, (_, i) => i);
    const voltage = time.map((i) => (i % 2 === 0 ? Number.NaN : i));
    const kept = displayIndices(time, voltage, 0, 4999, 10);

    expect(kept.filter((i) => Number.isNaN(voltage[i])).every((i) => i === 0)).toBe(true);
    expect(kept).toContain(4999);
  });
});

it("draws both signs and zero when the distance between finite bounds overflows", () => {
  const { ctx, drawn } = plotCanvas(400, 200);
  const end = Number.MAX_VALUE;
  const samples = [-end, -end / 2, 0, end / 2, end];
  drawLine(ctx, 10, 20, 200, 100, samples, samples, -end, end, -end, end, "#4fc3f7");
  expect(onlyLine(drawn()).points).toEqual([[10, 120], [60, 95], [110, 70], [160, 45], [210, 20]]);
});

it("retains the same per-column extrema when a signed trace changes units", () => {
  const values = [0, 1, 2, 3, 4, 0, 8, -2, 9, 3, 1, 2, 5, 7, -1, 0, 6];
  const x = values.map((_, index) => (index - 8) / 8);
  const expanded = x.map((value) => value * Number.MAX_VALUE);
  const kept = displayIndices(expanded, values, -Number.MAX_VALUE, Number.MAX_VALUE, 2);
  expect(kept).toEqual([0, 6, 7, 8, 14, 16]);
  expect(kept).toEqual(displayIndices(x, values, -1, 1, 2));
});

it("retains both extrema in each full signed column within the drawing budget", () => {
  const width = 64;
  const perColumn = 16;
  const x = Array.from({ length: width * perColumn }, (_, i) =>
    ((i + 0.5) / (width * perColumn) * 2 - 1) * Number.MAX_VALUE);
  const y = x.map((_, i) => i % perColumn === 3 ? -10 : i % perColumn === 13 ? 10 : 0);
  const kept = displayIndices(x, y, -Number.MAX_VALUE, Number.MAX_VALUE, width);
  const expected = Array.from({ length: width }, (_, column) =>
    [0, 3, 13, 15].map((offset) => column * perColumn + offset)).flat();
  expect(kept).toEqual(expected);
  expect(kept.length).toBeLessThanOrEqual(4 * width);
});
