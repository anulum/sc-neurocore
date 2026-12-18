// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Validating readers for synchronous analysis answers, before they reach the store

import type { CompareResponse, FreqResponse, SimulateResponse } from "./api/types";
import { at } from "./arrayAt";

/**
 * An answer that breaks the service's own contract.
 *
 * Thrown from the request, so the store reports it as a failed run and keeps
 * the result it already holds.
 */
export class AnalysisResponseRefusal extends Error {
  /**
   * Name the broken contract.
   *
   * @param code - Stable identifier of the refusal.
   * @param message - What the reader found, in words.
   */
  constructor(readonly code: string, message: string) {
    super(message);
    this.name = "AnalysisResponseRefusal";
  }
}

/** The per-frequency lists of a frequency response, one value per frequency each. */
const FREQUENCY_POINT_LISTS = [
  "rates", "modulation_hz", "gain", "phase_lag_deg", "phase_quantization_deg",
  "samples_per_period", "point_status", "vector_strength", "cycles",
] as const satisfies readonly (keyof FreqResponse)[];

/**
 * Whether a value is a finite number of at least zero.
 *
 * @param value - The value to check.
 * @returns Whether it is one.
 */
function finiteAtLeastZero(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

/**
 * Check a run's interval statistics against the service's contract.
 *
 * Below two spikes the mean, the coefficient of variation and the histogram
 * are all null. Otherwise all three are present, the mean and the CV are finite
 * and at least zero (the mean is rounded, so it may be 0), and the histogram has
 * one more edge than it has counts.
 *
 * @param stats - The run's statistics.
 * @throws {AnalysisResponseRefusal} When the statistics break that contract.
 */
function readIntervalStatistics(stats: SimulateResponse["stats"]): void {
  const { isi_mean_ms: mean, isi_cv: cv, isi_histogram: histogram } = stats;
  if (mean === null && cv === null && histogram === null) return;
  const counts = histogram?.counts.length;
  const edgesFit = counts !== undefined && histogram?.edges.length === counts + 1;
  if (!finiteAtLeastZero(mean) || !finiteAtLeastZero(cv) || !edgesFit) {
    throw new AnalysisResponseRefusal(
      "simulation_interval_statistics_malformed",
      "The service sent interval statistics that do not fit together; the previous result is kept.",
    );
  }
}

/**
 * Read a simulation answer before the store takes it.
 *
 * @param response - The decoded answer.
 * @returns The same answer, once its contract holds.
 * @throws {AnalysisResponseRefusal} When it does not.
 */
export function readSimulateResponse(response: SimulateResponse): SimulateResponse {
  readIntervalStatistics(response.stats);
  return response;
}

/**
 * Read a comparison answer before the store takes it.
 *
 * Each side is a full run. A run may record no scalar state at all: models
 * whose state is a vector keep it in the final state and say why in the state
 * layout, so an empty state record is part of the contract.
 *
 * @param response - The decoded answer.
 * @returns The same answer, once both runs hold their contract.
 * @throws {AnalysisResponseRefusal} When either does not.
 */
export function readCompareResponse(response: CompareResponse): CompareResponse {
  readSimulateResponse(response.a);
  readSimulateResponse(response.b);
  return response;
}

/**
 * Read a frequency response before the store takes it.
 *
 * At least three finite, positive frequencies, in non-decreasing order (equal
 * bounds repeat one frequency), and exactly one value per frequency in every
 * per-frequency list.
 *
 * @param response - The decoded answer.
 * @returns The same answer, once its contract holds.
 * @throws {AnalysisResponseRefusal} When it does not.
 */
export function readFreqResponse(response: FreqResponse): FreqResponse {
  const frequencies = response.frequencies_hz;
  const ordered = frequencies.every((frequency, index) => Number.isFinite(frequency) && frequency > 0
    && (index === 0 || frequency >= at(frequencies, index - 1)));
  if (frequencies.length < 3 || !ordered) {
    throw new AnalysisResponseRefusal(
      "frequency_response_frequencies_malformed",
      "The service sent fewer than three ordered, finite frequencies; the previous result is kept.",
    );
  }
  for (const list of FREQUENCY_POINT_LISTS) {
    const values: unknown = response[list];
    if (!Array.isArray(values) || values.length !== frequencies.length) {
      throw new AnalysisResponseRefusal(
        `frequency_response_${list}_length`,
        `The service sent ${list} without one value per frequency; the previous result is kept.`,
      );
    }
  }
  return response;
}
