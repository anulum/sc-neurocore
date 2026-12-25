// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for the frame and the canvas of a plot

// @vitest-environment happy-dom

/** Cases for the plot geometry and the canvas preparation, on the canvases of a page. */

import type { Window } from "happy-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { PLOT_BG } from "../simulationPlotCanvas";
import {
  PLOT_BOTTOM,
  PLOT_LEFT,
  PLOT_MIN_SIDE,
  PLOT_RIGHT,
  PLOT_TOP,
  plotFrame,
  preparePlotCanvas,
  roomAround,
} from "./plotFrame";
import { drawPageCanvases, type Drawing } from "./plotTestSupport";

const page = window as unknown as Window;
let canvas: HTMLCanvasElement;
let shown: () => Drawing;

beforeEach(() => {
  const read = drawPageCanvases(page);
  canvas = document.createElement("canvas");
  shown = () => read(canvas);
});

afterEach(() => { page.happyDOM.settings.canvasAdapter = null; });

describe("plotFrame", () => {
  it("insets the plot area from both sides", () => {
    const frame = plotFrame(400, 300);

    expect(frame.left).toBe(PLOT_LEFT);
    expect(frame.top).toBe(PLOT_TOP);
    expect(frame.bottom).toBe(PLOT_BOTTOM);
    expect(frame.plotWidth).toBe(400 - PLOT_LEFT - PLOT_RIGHT);
    expect(frame.width).toBe(400);
    expect(frame.height).toBe(300);
  });

  it("reports a negative plot width rather than clamping a canvas too narrow to draw in", () => {
    // Clamping here would hand the views a frame that looks usable; the
    // caller refuses the canvas instead, and this records which of the two
    // does the refusing.
    expect(plotFrame(10, 300).plotWidth).toBeLessThan(0);
  });
});

describe("roomAround", () => {
  it("leaves a part of the range free on both sides", () => {
    expect(roomAround(-60, 40, 0.05)).toEqual([-65, 45]);
  });

  it.each([[0, -1, 1], [5, 4, 6], [-65, -68.25, -61.75], [1e17, 9.5e16, 1.05e17]])("gives the constant %d a range of its own size", (value, least, most) => {
    expect(roomAround(value, value, 0.05)).toEqual([least, most]);
  });

  it.each([-1, 1])("stays finite at the greatest number there is, times %d", (sign) => {
    const ends = roomAround(sign * Number.MAX_VALUE, sign * Number.MAX_VALUE, 0.05);
    expect(ends.every(Number.isFinite)).toBe(true);
    expect(ends[1]).toBeGreaterThan(ends[0]);
  });
});

describe("preparePlotCanvas", () => {
  /** The ground of a plot, over all of a canvas. */
  const ground = (width: number, height: number) => ({ colour: PLOT_BG, opacity: 1, clip: null, x: 0, y: 0, width, height, outline: false });

  it("sizes the canvas in device pixels, and what is drawn in CSS pixels fills it", () => {
    const prepared = preparePlotCanvas(canvas, 400, 300, 2);

    expect(prepared?.frame).toEqual(plotFrame(400, 300));
    expect([canvas.width, canvas.height]).toEqual([800, 600]);
    expect([canvas.style.width, canvas.style.height]).toEqual(["400px", "300px"]);
    prepared?.ctx.fillRect(10, 20, 30, 40);
    expect(shown().rects).toEqual([ground(800, 600), { ...ground(60, 80), x: 20, y: 40 }]);
  });

  it("clears the canvas to the plot background, again at each drawing", () => {
    for (let turn = 0; turn < 2; turn++) {
      preparePlotCanvas(canvas, 400, 300, 2)?.ctx.fillRect(0, 0, 1, 1);

      expect(shown().rects.map(({ width, height }) => [width, height])).toEqual([[800, 600], [2, 2]]);
    }
  });

  it("treats a nonsensical device pixel ratio as one", () => {
    for (const ratio of [0, -1, NaN]) {
      preparePlotCanvas(canvas, 400, 300, ratio);

      expect([canvas.width, canvas.height]).toEqual([400, 300]);
      expect(shown().rects).toEqual([ground(400, 300)]);
    }
  });

  it("refuses a canvas too small to draw in, on either side, and leaves it as it was", () => {
    expect(preparePlotCanvas(canvas, PLOT_MIN_SIDE - 1, 300, 1)).toBeNull();
    expect(preparePlotCanvas(canvas, 400, PLOT_MIN_SIDE - 1, 1)).toBeNull();
    expect(canvas.outerHTML).toBe("<canvas></canvas>");
    expect(preparePlotCanvas(canvas, PLOT_MIN_SIDE, PLOT_MIN_SIDE, 1)).not.toBeNull();
  });

  it("refuses a canvas whose context the page will not give", () => {
    // Without a canvas of its own, happy-dom gives none.
    page.happyDOM.settings.canvasAdapter = null;

    expect(preparePlotCanvas(canvas, 400, 300, 1)).toBeNull();
  });
});
