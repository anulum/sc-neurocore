// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Canvas drawing primitives of the plots

/**
 * Pure canvas drawing primitives for Studio simulation/analysis plots.
 *
 * Kept free of React and store dependencies so tick scaling and line/axis
 * rendering can be unit-tested without mounting SimulationPlot.
 */

import { at } from "./arrayAt";
import { axisTicks, drawAxisNumbers, PLOT_FONT, type AxisTick } from "./plots/plotText";

/** The series colours, in the order traces are assigned them. */
export const PLOT_COLORS = ["#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ce93d8", "#90a4ae"] as const;
/** The ground behind a whole plot. */
export const PLOT_BG = "#0d1117";
/** The ground inside a plot panel, one step darker than the plot's. */
export const PLOT_PANEL_BG = "#0a0e14";
/**
 * The gridlines. Deliberately below the 3:1 contrast floor: a gridline is not
 * information a reader needs to identify, and one at 3:1 competes with the
 * trace drawn over it.
 */
export const PLOT_GRID = "#1a1f2a";
/**
 * Axis rule and tick-label colour for every Studio plot canvas.
 *
 * Canvas text is pixels, so no DOM audit can measure it. The value is the
 * lowest luminance of the original blue-grey that still reaches 4.5:1 against
 * both plot grounds (4.62:1 on PLOT_PANEL_BG, 4.53:1 on PLOT_BG); the same
 * colour draws the axis rules, which need only 3:1. Guarded by
 * paletteContrast.test.ts.
 */
export const PLOT_AXIS = "#727d8b";
/** The rule around a plot panel. */
export const PLOT_BORDER = "#21262d";
/** The room left of a panel for the numbers of its vertical axis and its name, in CSS pixels. */
export const VERTICAL_AXIS_WIDTH = 52;
/** How far right of its panel the last number of an axis may reach, in CSS pixels. */
const NUMBER_OVERHANG = 10;

/** What a panel says along its axes. */
export interface AxisText {
  /** The name of the horizontal axis and its unit, on a row of its own below the numbers. */
  x?: string;
  /** The name of the vertical axis, turned, on the left of its numbers. */
  y?: string;
  /**
   * Whether the horizontal gridlines are numbered. A panel stacked above
   * another shares the time axis numbered once at the bottom; its own numbers
   * fell into the gap and the last one stuck out beside the next panel.
   */
  numbered?: boolean;
  /** The gridlines of a horizontal axis that is not linear; without them it has round numbers. */
  ticks?: readonly AxisTick[];
}

/**
 * Write the numbers of a horizontal axis and, on the row below them, its name.
 *
 * @param ctx - The canvas to draw on.
 * @param x0 - The left end of the axis, in canvas pixels.
 * @param y - Its height on the canvas.
 * @param width - Its length.
 * @param marks - The numbers and where their gridlines are, from left to right.
 * @param name - What it measures; a name longer than the axis is squeezed into its length.
 * @param colour - The colour of the name.
 */
export function drawHorizontalAxisText(
  ctx: CanvasRenderingContext2D, x0: number, y: number, width: number,
  marks: readonly { text: string; x: number }[], name?: string, colour: string = PLOT_AXIS,
): void {
  ctx.fillStyle = PLOT_AXIS;
  drawAxisNumbers(ctx, marks, y + 12, x0 + width + NUMBER_OVERHANG);
  if (name === undefined) return;
  ctx.fillStyle = colour;
  ctx.fillText(name, x0 + width / 2, y + 26, width);
}

/**
 * Map samples to fractions of a visible axis, including ranges wider
 * than the largest finite number. Halve before subtracting only when
 * the span overflows, keeping the original scale for narrow windows.
 *
 * @param start - The value at the start of the axis.
 * @param stop - The value at the end of the axis.
 * @returns The fractional position of a sample along that axis.
 */
export function axisPosition(start: number, stop: number): (value: number) => number {
  const span = stop - start || 1;
  if (Number.isFinite(span)) return (value) => (value - start) / span;
  const origin = start / 2;
  const halfSpan = stop / 2 - origin;
  return (value) => (value / 2 - origin) / halfSpan;
}

/**
 * Paint a plot panel: its ground, its border, its grid and its tick labels.
 *
 * Tick labels are placed on a 1-2-5 ladder rather than at fixed intervals, so
 * an axis reads in round numbers whatever range it spans. A label that would
 * land within two pixels of the panel edge is skipped: a half-clipped number
 * is worse than an unlabelled gridline.
 *
 * @param ctx - The canvas to draw on.
 * @param x0 - The panel's left edge, in canvas pixels.
 * @param y0 - The panel's top edge, in canvas pixels.
 * @param pw - The panel's width.
 * @param ph - The panel's height.
 * @param xMin - The lowest value on the horizontal axis.
 * @param xMax - The highest value on the horizontal axis.
 * @param yMin - The lowest value on the vertical axis.
 * @param yMax - The highest value on the vertical axis.
 * @param text - What the axes say besides the numbers of the vertical one.
 */
export function drawAxes(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  pw: number,
  ph: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  text: AxisText = {},
): void {
  const xPosition = axisPosition(xMin, xMax);
  const yPosition = axisPosition(yMin, yMax);

  ctx.fillStyle = PLOT_PANEL_BG;
  ctx.fillRect(x0, y0, pw, ph);
  ctx.strokeStyle = PLOT_BORDER;
  ctx.lineWidth = 1;
  ctx.strokeRect(x0, y0, pw, ph);

  ctx.strokeStyle = PLOT_GRID;
  ctx.lineWidth = 0.5;
  ctx.font = PLOT_FONT;
  ctx.fillStyle = PLOT_AXIS;
  ctx.textAlign = "right";
  const room = VERTICAL_AXIS_WIDTH - 4 - (text.y === undefined ? 0 : 14);
  // A low panel has room for fewer numbers above one another.
  for (const tick of axisTicks(yMin, yMax, Math.min(4, Math.max(1, Math.floor(ph / 18))))) {
    const y = y0 + ph - yPosition(tick.value) * ph;
    if (y < y0 + 2 || y > y0 + ph - 2) continue;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x0 + pw, y);
    ctx.stroke();
    ctx.fillText(tick.text, x0 - 4, y + 3, room);
  }
  if (text.y !== undefined) {
    ctx.save();
    ctx.translate(x0 - VERTICAL_AXIS_WIDTH + 10, y0 + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(text.y, 0, 0, ph);
    ctx.restore();
  }

  const marks = (text.ticks ?? axisTicks(xMin, xMax, 6)).map((tick) => ({ text: tick.text, x: x0 + xPosition(tick.value) * pw }));
  for (const { x } of marks) {
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y0 + ph);
    ctx.stroke();
  }
  drawHorizontalAxisText(ctx, x0, y0 + ph, pw, text.numbered === false ? [] : marks, text.x);
}

/**
 * Choose which samples of a series to stroke across `columns` pixel columns.
 *
 * A series with more samples than a panel has pixels is drawn as, per column,
 * its first, lowest, highest and last finite sample, in sample order, plus the
 * nearest sample on each side of the visible window so the line enters and
 * leaves the panel where it should. Every extreme a reader could see survives
 * and the result data are untouched; only the path handed to the canvas is
 * shorter. A series whose horizontal values are not non-decreasing (a phase
 * portrait) or that is short enough is drawn in full.
 *
 * @param xData - The samples' horizontal values.
 * @param yData - The samples' vertical values, paired with `xData`.
 * @param xMin - The lowest visible horizontal value.
 * @param xMax - The highest visible horizontal value.
 * @param columns - The panel's width in pixel columns.
 * @returns The indices to stroke, ascending.
 */
export function displayIndices(
  xData: readonly number[],
  yData: readonly number[],
  xMin: number,
  xMax: number,
  columns: number,
): number[] {
  const paired = Math.min(xData.length, yData.length);
  const width = Math.max(1, Math.floor(columns));
  const all = (): number[] => Array.from({ length: paired }, (_, index) => index);
  if (paired <= 4 * width) return all();
  for (let i = 1; i < paired; i++) {
    if (!(at(xData, i) >= at(xData, i - 1))) return all();
  }
  let first = 0;
  while (first < paired - 1 && at(xData, first + 1) < xMin) first++;
  let last = paired - 1;
  while (last > first && at(xData, last - 1) > xMax) last--;
  const position = axisPosition(xMin, xMax);
  const kept = new Set<number>([first, last]);
  let column = -1;
  let low = -1;
  let high = -1;
  let end = -1;
  const flush = () => {
    for (const index of [low, high, end]) if (index >= 0) kept.add(index);
  };
  for (let i = first; i <= last; i++) {
    const y = at(yData, i);
    if (!Number.isFinite(y)) continue;
    const here = Math.min(width - 1, Math.max(0, Math.floor(position(at(xData, i)) * width)));
    if (here !== column) {
      flush();
      column = here;
      kept.add(i);
      low = high = end = i;
      continue;
    }
    if (y < at(yData, low)) low = i;
    if (y > at(yData, high)) high = i;
    end = i;
  }
  flush();
  return [...kept].sort((a, b) => a - b);
}

/**
 * Draw inside one panel, and cut off whatever would leave it.
 *
 * A zoomed trace has samples on both sides of its window. Uncut, its line and
 * its spike marks ran on over the numbers of the vertical axis. Half the width
 * of the line in force is kept past each edge, so that a line along an edge
 * keeps its full width: set `lineWidth` first.
 *
 * @param ctx - The canvas to draw on.
 * @param x0 - The panel's left edge, in canvas pixels.
 * @param y0 - The panel's top edge, in canvas pixels.
 * @param pw - The panel's width.
 * @param ph - The panel's height.
 * @param draw - What to draw.
 */
export function drawInPanel(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  pw: number,
  ph: number,
  draw: () => void,
): void {
  const margin = ctx.lineWidth / 2;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0 - margin, y0 - margin, pw + 2 * margin, ph + 2 * margin);
  ctx.clip();
  draw();
  ctx.restore();
}

/**
 * Stroke a polyline of ``(xData[i], yData[i])`` samples into a plot panel.
 *
 * The two lists are paired samples of one trace and callers pass them from the
 * same response, so a length mismatch means the response itself is malformed.
 * This draws the paired prefix rather than throwing: a render path that fails
 * takes the whole plot down for one bad trace, and the previous behaviour —
 * reading past the end and stroking `NaN` coordinates — was worse than either.
 * Surfacing a malformed response to the reader belongs to whoever validates
 * responses, not to a drawing primitive. A series with more samples than the
 * panel has pixels is stroked through {@link displayIndices}, and the line ends
 * at the edges of the panel. A single pair has no segment to stroke, so
 * mark it at the measured position without implying a duration.
 *
 * @param ctx - The canvas to draw on.
 * @param x0 - The panel's left edge, in canvas pixels.
 * @param y0 - The panel's top edge, in canvas pixels.
 * @param pw - The panel's width.
 * @param ph - The panel's height.
 * @param xData - The samples' horizontal values.
 * @param yData - The samples' vertical values, paired with `xData`.
 * @param xMin - The lowest value on the horizontal axis.
 * @param xMax - The highest value on the horizontal axis.
 * @param yMin - The lowest value on the vertical axis.
 * @param yMax - The highest value on the vertical axis.
 * @param color - The stroke colour.
 * @param lineWidth - The stroke width.
 */
export function drawLine(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  pw: number,
  ph: number,
  xData: number[],
  yData: number[],
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  color: string,
  lineWidth = 1.2,
): void {
  const xPosition = axisPosition(xMin, xMax);
  const yPosition = axisPosition(yMin, yMax);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  drawInPanel(ctx, x0, y0, pw, ph, () => {
    ctx.beginPath();
    displayIndices(xData, yData, xMin, xMax, pw).forEach((i, order, indices) => {
      const x = x0 + xPosition(at(xData, i)) * pw;
      const y = y0 + ph - yPosition(at(yData, i)) * ph;
      if (indices.length === 1) {
        ctx.fillStyle = color;
        ctx.fillRect(x - 2, y - 2, 4, 4);
      } else if (order === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}
