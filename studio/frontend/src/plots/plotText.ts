// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text on a plot

/**
 * The text on a plot: the numbers of its axes, its legends and its sentences.
 *
 * A canvas lays nothing out. Each text here is measured before it is written, so
 * that it stays on the canvas and clear of its neighbours, however narrow the
 * panel is, however long a name, and whichever font the machine has.
 */

import { at } from "../arrayAt";
import type { PlotFrame } from "./plotFrame";

/** The type all of it is set in. */
export const PLOT_FONT = "11px monospace";

/** From the baseline of one row of text to that of the next, in CSS pixels. */
export const PLOT_ROW = 14;

/** How far below its upper edge a row has its baseline, in CSS pixels. */
const BASELINE = 10;

/** Room for the swatch in front of a legend entry, in CSS pixels. */
const SWATCH = 11;

/** Room for a swatch and the gap after an entry, in CSS pixels. */
const LEGEND_ENTRY_PAD = 28;

/** The room between two numbers of an axis, in CSS pixels. */
const NUMBER_GAP = 4;

/** The most characters a number of an axis has before its powers of ten are written apart. */
const PLAIN_NUMBER = 6;

/** A text and how it is written. */
export interface PlotText {
  /** The words. */
  text: string;
  /** Their colour. */
  colour: string;
  /** Whether they head what follows, which makes them bold. */
  heading?: boolean;
}

/** Where one legend entry goes: its column offset and its row. */
export interface LegendSlot {
  /** Offset from the left end of the row, in CSS pixels. */
  x: number;
  /** The row, counted from 0. */
  row: number;
}

/** A gridline of an axis. */
export interface AxisTick {
  /** Where it stands on the axis. */
  value: number;
  /** Its number. */
  text: string;
}

/**
 * Choose a "nice" major tick step for a numeric range.
 *
 * @param range - Span of the axis (max − min).
 * @param ticks - Approximate number of major ticks desired.
 * @returns Positive step size on a 1–2–5×10ⁿ ladder, or 1 for non-positive range.
 */
export function niceStep(range: number, ticks: number): number {
  if (range <= 0 || !isFinite(range)) return 1;
  const rough = range / ticks;
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const n = rough / mag;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
}

/**
 * Count the decimal places that tell the ticks of a step apart.
 *
 * @param step - The step, a power of ten times 1, 2 or 5.
 * @returns The number of places, at most the hundred that can be written.
 */
export function stepDecimals(step: number): number {
  return Math.min(100, Math.max(0, -decade(step)));
}

/**
 * Give the power of ten a number stands in.
 *
 * @param value - The number, not zero.
 * @returns The exponent.
 */
function decade(value: number): number {
  return Math.floor(Math.log10(Math.abs(value)));
}

/**
 * Number an axis in round steps.
 *
 * Each number has the decimal places its step needs, so two gridlines never
 * bear the same number, however narrow the range. Numbers that would be long
 * are written with a power of ten when that is shorter, all of an axis alike.
 * An axis may run downwards, as the sweep of a parameter below zero does, and
 * it may be wider than the largest finite number, as that of a run that grows
 * with changing sign is.
 *
 * @param from - The value the axis begins with.
 * @param to - The value it ends with.
 * @param count - Approximate number of ticks desired.
 * @returns The ticks, from the beginning of the axis to its end; none where two samples are too close for a
 *   step between them, or where the axis has no end.
 */
export function axisTicks(from: number, to: number, count: number): AxisTick[] {
  if (to < from) return axisTicks(to, from, count).reverse();
  const values: number[] = [];
  // Half of any range between two finite numbers is finite, the whole of it need not be.
  const half = to / 2 - from / 2;
  if (!Number.isFinite(half)) return [];
  const span = to - from;
  // The next round step above 1e308 is no finite number.
  const step = Math.min(1e308, Number.isFinite(span) ? niceStep(span, count) : niceStep(half, count / 2));
  // Counted in steps, so that no rounding error adds up; a tick a rounding error outside the range is on its edge.
  // The end is counted in steps too: beside the largest number the next tick would be infinite, and so would the count.
  const last = to / step + 1e-9;
  for (let k = Math.ceil(from / step - 1e-9); k <= last; k += 1) {
    // Neighbouring samples may be closer than one step can advance at this magnitude: never stay on one line.
    if (k + 1 === k) break;
    values.push(k * step);
  }
  // A value is a whole number of steps, so it stands in no lower power of ten than the step.
  const plain = values.map((value) => value.toFixed(stepDecimals(step)));
  const powers = values.map((value) => value === 0 ? "0" : value.toExponential(decade(value) - decade(step)));
  const longest = (texts: readonly string[]): number => texts.reduce((most, text) => Math.max(most, text.length), 0);
  const texts = longest(plain) <= PLAIN_NUMBER || longest(plain) <= longest(powers) ? plain : powers;
  return values.map((value, i) => ({ value, text: at(texts, i) }));
}

/**
 * Write the numbers under a horizontal axis.
 *
 * Each is centred under its mark. The last ones move left as far as the canvas
 * asks for, and one that would touch the number before it is left out: its
 * gridline still stands.
 *
 * @param ctx - The canvas to write on; its colour is the one in force.
 * @param marks - The numbers and where their gridlines are, from left to right.
 * @param y - Their baseline.
 * @param right - Where the canvas ends for them.
 */
export function drawAxisNumbers(
  ctx: CanvasRenderingContext2D, marks: readonly { text: string; x: number }[], y: number, right: number,
): void {
  ctx.font = PLOT_FONT;
  ctx.textAlign = "center";
  let free = -Infinity;
  for (const { text, x } of marks) {
    const half = ctx.measureText(text).width / 2;
    const middle = Math.min(x, right - half);
    if (middle - half < free) continue;
    ctx.fillText(text, middle, y);
    free = middle + half + NUMBER_GAP;
  }
}

/**
 * Take the uppermost rows from a frame.
 *
 * @param frame - Where a view may draw.
 * @param height - The height they take, in CSS pixels.
 * @returns What is left below them.
 */
export function below(frame: PlotFrame, height: number): PlotFrame {
  return { ...frame, top: frame.top + height };
}

/**
 * Give the type a text is set in.
 *
 * @param text - The text.
 * @returns The canvas's name for it.
 */
function fontOf({ heading }: PlotText): string {
  return heading === true ? `bold ${PLOT_FONT}` : PLOT_FONT;
}

/**
 * Break texts into rows at their blanks.
 *
 * @param ctx - The canvas they are to be written on.
 * @param texts - The texts; each begins a row.
 * @param width - The room a row has. A word that is wider still gets a row of its own.
 * @param room - The height all rows have together. The first text that does not fit whole ends them: half a sentence
 *   could say something else than the whole.
 * @returns The rows, each written like its text.
 */
export function textRows(
  ctx: CanvasRenderingContext2D, texts: readonly PlotText[], width: number, room = Infinity,
): PlotText[] {
  const rows: PlotText[] = [];
  for (const text of texts) {
    ctx.font = fontOf(text);
    const broken: PlotText[] = [];
    let row = "";
    for (const word of text.text.split(" ")) {
      const longer = row === "" ? word : `${row} ${word}`;
      if (row !== "" && ctx.measureText(longer).width > width) {
        broken.push({ ...text, text: row });
        row = word;
      } else row = longer;
    }
    broken.push({ ...text, text: row });
    if ((rows.length + broken.length) * PLOT_ROW > room) break;
    rows.push(...broken);
  }
  return rows;
}

/**
 * Write rows of text from the top of a frame.
 *
 * @param ctx - The canvas to write on.
 * @param frame - Where a view may draw.
 * @param rows - The rows; one that is wider than the frame is squeezed into it.
 * @returns What is left of the frame below them.
 */
export function writeRows(ctx: CanvasRenderingContext2D, frame: PlotFrame, rows: readonly PlotText[]): PlotFrame {
  ctx.textAlign = "left";
  rows.forEach((row, i) => {
    ctx.font = fontOf(row);
    ctx.fillStyle = row.colour;
    ctx.fillText(row.text, frame.left, frame.top + BASELINE + i * PLOT_ROW, frame.plotWidth);
  });
  return below(frame, rows.length * PLOT_ROW);
}

/**
 * Lay legend entries out in rows that fit the plot's width.
 *
 * Entries were placed every 120 px whatever their length, so a long model
 * name ran into the next entry. Each entry now takes its own width and the
 * row wraps before it would leave the plot; an entry wider than the plot
 * gets a row of its own rather than being cut.
 *
 * @param widths - Each entry's text width, in CSS pixels.
 * @param available - The plot's width, in CSS pixels.
 * @returns One slot per entry, in order.
 */
export function legendSlots(widths: readonly number[], available: number): LegendSlot[] {
  const slots: LegendSlot[] = [];
  let x = 0;
  let row = 0;
  for (const width of widths) {
    const span = width + LEGEND_ENTRY_PAD;
    if (x > 0 && x + span > available) {
      row += 1;
      x = 0;
    }
    slots.push({ x, row });
    x += span;
  }
  return slots;
}

/**
 * Lay the entries of a legend out as wide as their names are.
 *
 * @param ctx - The canvas it is to be drawn on.
 * @param frame - Where a view may draw.
 * @param entries - The names.
 * @returns One slot per entry, in order.
 */
function slotsOf(ctx: CanvasRenderingContext2D, frame: PlotFrame, entries: readonly PlotText[]): LegendSlot[] {
  ctx.font = PLOT_FONT;
  return legendSlots(entries.map(({ text }) => ctx.measureText(text).width), frame.plotWidth);
}

/**
 * Say how much room a legend takes, before it is written.
 *
 * @param ctx - The canvas it is to be drawn on.
 * @param frame - Where a view may draw.
 * @param entries - The names.
 * @returns The height of its rows, in CSS pixels.
 */
export function legendHeight(ctx: CanvasRenderingContext2D, frame: PlotFrame, entries: readonly PlotText[]): number {
  const last = slotsOf(ctx, frame, entries).at(-1);
  return last === undefined ? 0 : (last.row + 1) * PLOT_ROW;
}

/**
 * Write a legend from the top of a frame: for each entry a swatch and its name, in as many rows as they need.
 *
 * @param ctx - The canvas to draw on.
 * @param frame - Where a view may draw.
 * @param entries - The names in the colours of what they name; one that is wider than the frame is squeezed into it.
 * @returns What is left of the frame below the legend.
 */
export function writeLegend(ctx: CanvasRenderingContext2D, frame: PlotFrame, entries: readonly PlotText[]): PlotFrame {
  const slots = slotsOf(ctx, frame, entries);
  ctx.textAlign = "left";
  entries.forEach(({ text, colour }, i) => {
    const slot = at(slots, i);
    const y = frame.top + BASELINE + slot.row * PLOT_ROW;
    ctx.fillStyle = colour;
    ctx.fillRect(frame.left + slot.x, y - 5, 8, 2);
    ctx.fillText(text, frame.left + SWATCH + slot.x, y, frame.plotWidth - SWATCH);
  });
  return below(frame, legendHeight(ctx, frame, entries));
}
