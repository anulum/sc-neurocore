// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — how many steps a run takes, counted as the service counts them

import type { ModelDetail } from "./api/client";

/** The most steps that the service takes in one run; it refuses a longer one and does not shorten it. */
export const MOST_RUN_STEPS = 100_000;

/**
 * Move the decimal point of a number.
 *
 * @param value - The number.
 * @param places - How far to the right.
 * @returns The moved number.
 */
function pointMoved(value: number, places: number): number {
  const [mantissa, exponent] = value.toExponential().split("e");
  return Number(`${mantissa}e${Number(exponent) + places}`);
}

/**
 * Turn seconds into milliseconds by moving the decimal point, as the service does.
 *
 * Multiplying by 1000 can miss the decimal number: 0.0041 s would become 4.1000000000000005 ms.
 *
 * @param seconds - A time in seconds.
 * @returns The same time in milliseconds.
 */
export function milliseconds(seconds: number): number {
  return pointMoved(seconds, 3);
}

/**
 * Turn milliseconds into seconds in the same way.
 *
 * @param milliseconds - A time in milliseconds.
 * @returns The same time in seconds.
 */
export function seconds(milliseconds: number): number {
  return pointMoved(milliseconds, -3);
}

/**
 * Give the time that passes with one step of a run.
 *
 * @param dt - The step as it is set, in the model's own unit.
 * @param model - The model that runs, or `null` for typed equations, whose step is in milliseconds.
 * @returns The time in milliseconds: that of the macro step for a model which makes several small steps in one.
 */
export function stepMilliseconds(dt: number, model: Pick<ModelDetail, "clock" | "macro_step"> | null): number {
  if (model?.macro_step) return model.macro_step.step_ms;
  return model?.clock?.unit === "s" ? milliseconds(dt) : dt;
}

/**
 * Read a positive number as the whole number and the power of ten that it is written with.
 *
 * @param value - The number.
 * @returns Both: 23 and -1 for 2.3.
 */
function decimal(value: number): { digits: bigint; power: number } {
  const [digits = "", power] = value.toExponential().replace(".", "").split("e");
  return { digits: BigInt(digits), power: Number(power) - digits.length + 1 };
}

/**
 * Count the complete steps in a run, on the decimal numbers as they are written.
 *
 * Dividing the two numbers can lose the last step: 2.3 / 0.01 is a little less than 230.
 *
 * @param duration - How long the run lasts, in milliseconds.
 * @param step - How long one step lasts, in milliseconds.
 * @returns The number of steps, or `null` when the two do not describe a run.
 */
export function runSteps(duration: number, step: number): number | null {
  if (!(duration > 0 && step > 0 && Number.isFinite(duration) && Number.isFinite(step))) return null;
  const whole = decimal(duration), part = decimal(step);
  const scale = 10n ** BigInt(Math.abs(whole.power - part.power));
  return Number(whole.power >= part.power ? (whole.digits * scale) / part.digits : whole.digits / (part.digits * scale));
}

/**
 * Say how many steps a run takes, and when the service will not make it.
 *
 * @param duration - How long the run lasts, in milliseconds.
 * @param step - How long one step lasts, in milliseconds.
 * @returns The text.
 */
export function runStepsText(duration: number, step: number): string {
  const steps = runSteps(duration, step);
  if (steps === null) return "—";
  if (steps === 0) return "0 · the run is shorter than one step";
  const count = steps.toLocaleString();
  return steps > MOST_RUN_STEPS ? `${count} · a run may take ${MOST_RUN_STEPS.toLocaleString()}` : count;
}
