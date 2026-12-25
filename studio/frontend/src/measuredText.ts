// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — how the page writes a measured number

/**
 * How the page writes a measured number.
 *
 * A fixed count of decimals suits numbers of one size. A calcium concentration of 0.0001 became `0.00` with it, and an
 * error of 0.000006 became `0.0000`: the reader was told that there was none.
 */

/**
 * Write a measured number with a fixed count of decimals, or with three significant digits where these say more.
 *
 * @param value - The number.
 * @param decimals - The count of decimals.
 * @returns The text; only zero reads as zero.
 */
export function measuredText(value: number, decimals: number): string {
  if (value === 0 || Math.abs(value) >= 10 ** (2 - decimals)) return value.toFixed(decimals);
  return Number(value.toPrecision(3)).toString();
}

/**
 * Write a fraction as a percentage with one decimal, or with one significant digit below 0.1 %.
 *
 * @param fraction - The fraction.
 * @returns The percentage with its sign; only zero reads as zero.
 */
export function percentText(fraction: number): string {
  const percentage = fraction * 100;
  const small = percentage !== 0 && Math.abs(percentage) < 0.1;
  return `${small ? Number(percentage.toPrecision(1)).toString() : percentage.toFixed(1)}%`;
}

/**
 * Write the time of a sample with the decimals of the run's step, so that two samples never carry the same time.
 *
 * @param time - The time, in ms.
 * @param step - The step of the run, in ms.
 * @returns The time with at least one decimal.
 */
export function sampleTimeText(time: number, step: number): string {
  let decimals = 1;
  while (decimals < 9 && Math.abs(Number(step.toFixed(decimals)) - step) > step * 1e-6) decimals += 1;
  return time.toFixed(decimals);
}
