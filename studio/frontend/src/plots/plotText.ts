// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text on a plot

/**
 * The text on a plot: the numbers of its axes.
 *
 * A canvas lays nothing out. Each text here is measured before it is written, so
 * that it stays on the canvas and clear of its neighbours, however narrow the
 * panel is, however long a name, and whichever font the machine has.
 */

import { at } from "../arrayAt";

/** The type all of it is set in. */
export const PLOT_FONT = "11px monospace";

/** The room between two numbers of an axis, in CSS pixels. */
const NUMBER_GAP = 4;

/** The most characters a number of an axis has before its powers of ten are written apart. */
const PLAIN_NUMBER = 6;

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
 *
 * @param min - The lowest value on the axis.
 * @param max - The highest value on the axis.
 * @param count - Approximate number of ticks desired.
 * @returns The ticks, ascending; none where two samples are too close for a step between them,
 *   or where the axis has no end.
 */
export function axisTicks(min: number, max: number, count: number): AxisTick[] {
  const values: number[] = [];
  if (!Number.isFinite(max - min)) return [];
  const step = niceStep(max - min, count);
  // Counted in steps, so that no rounding error adds up; a tick a rounding error outside the range is on its edge.
  for (let k = Math.ceil(min / step - 1e-9); k * step <= max + step * 1e-9; k += 1) {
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
