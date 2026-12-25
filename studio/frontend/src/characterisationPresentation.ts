// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Shared presentation of measured characterisation samples

import type { CharacterizePointStatus, CharacterizeResponse, CharacterizeSensitivity } from "./api/types";
import type { CharacterizeRequestInput } from "./characterizeStoreState";

/** A chart point with explicit custody of its rate. */
export type CharacterizeSample = { current: number; reason: string | null } & (
  | { rate: number; status: "measured" }
  | { rate: number | null; status: Exclude<CharacterizePointStatus, "measured"> | "unverified" }
);

/**
 * Format a measurement without rounding a positive quantity to zero.
 *
 * @param value - The finite value to display.
 * @returns The displayed value.
 */
export function characterisationNumber(value: number): string {
  return Number(value.toPrecision(7)).toString();
}

/**
 * Read the drive unit the result declares.
 *
 * @param result - The characterisation.
 * @returns The unit, with a model-defined fallback.
 */
export function characterisationCurrentUnit(result: CharacterizeResponse): string {
  const unit = result.contract?.units.current;
  return typeof unit === "string" && unit !== "model-defined" ? unit : "model units";
}

/**
 * Describe the measured onset interval without implying an exact rheobase.
 *
 * @param result - The characterisation.
 * @returns The same onset text for plots, tables and exports.
 */
export function characterisationThreshold(result: CharacterizeResponse): string {
  const threshold = result.threshold;
  if (threshold === undefined) return "Unverified in this legacy result";
  if (threshold.status === "no_firing_observed") return "No firing observed in the sweep";
  if (threshold.upper === null) return "Unknown in the measured sweep";
  const unit = characterisationCurrentUnit(result);
  const upper = characterisationNumber(threshold.upper);
  const lower = threshold.lower === null ? null : characterisationNumber(threshold.lower);
  const bound = lower === null ? `at or below ${upper} ${unit}` : `(${lower}, ${upper}] ${unit}`;
  return threshold.status === "bracketed"
    ? `${bound}, grid step ${characterisationNumber(threshold.grid_step)}`
    : `Partial, ${bound}`;
}

/**
 * Say what drove the model, and for how long.
 *
 * @param result - The characterisation.
 * @param experiment - What it was asked for.
 * @returns The drive, the current that the other currents are taken around, and the length of a run.
 */
export function characterisationDrive(result: CharacterizeResponse, experiment: CharacterizeRequestInput): string {
  const { current, duration, protocol } = experiment, frequency = result.base_run?.protocol.frequency_hz;
  const at = typeof frequency === "number" ? ` at ${characterisationNumber(frequency)} Hz` : "";
  return `Drive: ${protocol}${at}, base current ${characterisationNumber(current)} ${characterisationCurrentUnit(result)}, runs of ${characterisationNumber(duration)} ms`;
}

/**
 * Project samples without treating legacy or uncomputed results as measured.
 *
 * @param result - The characterisation.
 * @returns Its samples in recorded order.
 */
export function characterisationSamples(result: CharacterizeResponse): CharacterizeSample[] {
  return result.fi_curve.currents.map((current, index) => {
    const rate = result.fi_curve.rates[index] ?? null;
    const status = result.fi_curve.statuses?.[index] ?? "unverified";
    const reason = result.fi_curve.reasons?.[index] ?? null;
    if (status === "measured" && rate !== null) return { current, rate, status, reason };
    return { current, rate, status: status === "measured" ? "unverified" : status, reason };
  });
}

/**
 * Keep gaps in the measured plot at every uncomputed observation.
 *
 * @param samples - The samples in order of current.
 * @returns Contiguous measured paths.
 */
export function characterisationSegments(samples: CharacterizeSample[]): [number, number][][] {
  const segments: [number, number][][] = [];
  let current: [number, number][] = [];
  for (const sample of samples) {
    if (sample.status === "measured") {
      current.push([sample.current, sample.rate]);
    } else if (current.length > 0) {
      segments.push(current);
      current = [];
    }
  }
  if (current.length > 0) segments.push(current);
  return segments;
}

/**
 * Count the measured subset of the requested sweep.
 *
 * @param samples - All requested samples.
 * @returns A description that distinguishes gaps from silence.
 */
export function characterisationDomain(samples: CharacterizeSample[]): string {
  const counts = { measured: 0, refused: 0, failed: 0, unverified: 0 };
  for (const sample of samples) counts[sample.status]++;
  const summary = [`${counts.measured} of ${samples.length} currents measured`];
  for (const status of ["refused", "failed", "unverified"] as const) {
    if (counts[status] > 0) summary.push(`${counts[status]} ${status}`);
  }
  return summary.join(", ");
}

/**
 * Put the parameters first that change the firing rate the most.
 *
 * The service lists them in the order in which the model declares them.
 *
 * @param rows - The parameter observations.
 * @returns The same observations, those without a measured change last.
 */
export function characterisationRanking(rows: readonly CharacterizeSensitivity[]): CharacterizeSensitivity[] {
  return [...rows].sort((a, b) => (b.rate_change ?? -1) - (a.rate_change ?? -1));
}

/**
 * Describe a parameter perturbation and why it may be unmeasured.
 *
 * @param row - The parameter observation.
 * @returns The measured rate change or the authored reason.
 */
export function characterisationSensitivity(row: CharacterizeSensitivity): string {
  if (row.rate_change !== null) return `${characterisationNumber(row.rate_change)} Hz change`;
  const lower = row.lower?.reason;
  const upper = row.upper?.reason;
  return [row.status.replaceAll("_", " "), row.reason, lower, upper].filter(Boolean).join(" · ");
}
