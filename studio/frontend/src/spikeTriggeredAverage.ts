// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio average of a trace around its spikes

/**
 * The average of a trace around the spikes of its run.
 *
 * The Python function `spike_triggered_average` follows the same rule. Both are
 * tested with the runs in `tests/fixtures/studio_sta_cases.json`.
 */

import { at } from "./arrayAt";
import { formatReading } from "./plotAccessibility";

/** How far the window reaches to each side of a spike, in milliseconds. */
export const STA_HALF_WINDOW_MS = 10;

/** The fewest spikes that are averaged: the trace around a single one is no average. */
export const STA_FEWEST_SPIKES = 2;

/** An average around spikes, and what it was taken over. */
export interface AverageAroundSpikes {
  /** Times relative to the spike, in milliseconds; none when there are too few spikes. */
  time_ms: number[];
  /** The averaged trace at those times. */
  average: number[];
  /** How many spikes have their whole window inside the run. Only these are averaged. */
  n_spikes: number;
  /** How many have not. */
  left_out: number;
  /** How far the window reaches to each side, in milliseconds. */
  half_window_ms: number;
}

/**
 * Average samples whose sum exceeds the largest number.
 *
 * Moving a running mean towards each sample stays finite where adding them up
 * does not. A step between two samples of opposite sign can still be too large
 * to hold, and is then taken in two parts.
 *
 * @param samples - The samples.
 * @returns Their mean.
 */
function runningMean(samples: readonly number[]): number {
  let mean = 0;
  samples.forEach((sample, index) => {
    const count = index + 1;
    const step = sample - mean;
    mean += Number.isFinite(step) ? step / count : sample / count - mean / count;
  });
  return mean;
}

/**
 * Average a trace around the spikes of its run.
 *
 * The window has as many whole steps as fit into 10 ms on each side, at least
 * one, and never more than a quarter of the run: the spikes in the middle half
 * of a short run can count then. A window of N steps holds the samples from N
 * steps before the spike up to N − 1 after it.
 *
 * @param samples - The trace, one sample for each step.
 * @param spikes - The steps at which the run fired.
 * @param dt - The length of a step, in milliseconds.
 * @returns The average, without samples when fewer than two spikes have their window inside the run.
 */
export function averageAroundSpikes(samples: readonly number[], spikes: readonly number[], dt: number): AverageAroundSpikes {
  // A quotient that rounding has put just below a whole number is that number.
  const wanted = Math.max(1, Math.floor(STA_HALF_WINDOW_MS / dt + 1e-9));
  const steps = Math.min(wanted, Math.floor(samples.length / 4));
  const starts = spikes
    .filter((spike) => steps > 0 && Number.isInteger(spike) && spike >= steps && spike + steps <= samples.length)
    .map((spike) => spike - steps);
  const offsets = starts.length < STA_FEWEST_SPIKES ? [] : Array.from({ length: 2 * steps }, (_, offset) => offset);
  return {
    time_ms: offsets.map((offset) => (offset - steps) * dt),
    average: offsets.map((offset) => {
      let sum = 0;
      for (const start of starts) sum += at(samples, start + offset);
      // Large samples can sum past the largest number although their mean does not.
      return Number.isFinite(sum) ? sum / starts.length : runningMean(starts.map((start) => at(samples, start + offset)));
    }),
    n_spikes: starts.length,
    left_out: spikes.length - starts.length,
    half_window_ms: steps * dt,
  };
}

/**
 * Name the spikes that an average was taken over.
 *
 * @param average - The average.
 * @returns Their number, and that of all spikes when some were left out.
 */
export function averagedSpikesText({ n_spikes, left_out }: Pick<AverageAroundSpikes, "n_spikes" | "left_out">): string {
  return left_out === 0 ? `${String(n_spikes)} spikes` : `${String(n_spikes)} of ${String(n_spikes + left_out)} spikes`;
}

/**
 * Name the window of an average.
 *
 * @param halfWindow - How far it reaches to each side, in milliseconds.
 * @returns Its width, and the usual one when it differs.
 */
export function windowText(halfWindow: number): string {
  const used = `±${formatReading(halfWindow)} ms`, usual = `±${String(STA_HALF_WINDOW_MS)} ms`;
  return used === usual ? used : `${used} instead of ${usual}`;
}

/**
 * Say why there is no average.
 *
 * @param none - The result without samples.
 * @returns The sentence for the reader.
 */
export function noAverageText({ n_spikes, left_out, half_window_ms }: AverageAroundSpikes): string {
  if (half_window_ms === 0) return "The run is too short for a spike-triggered average: it needs four steps at least.";
  return `A spike-triggered average needs ${String(STA_FEWEST_SPIKES)} spikes whose window of ${windowText(half_window_ms)} lies inside the run. ` +
    `Spikes of this run with such a window: ${String(n_spikes)} of ${String(n_spikes + left_out)}.`;
}
