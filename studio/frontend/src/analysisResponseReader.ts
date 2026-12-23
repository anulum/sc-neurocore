// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Validating readers for synchronous analysis answers, before they reach the store

import type { CompareResponse, FreqResponse, IsiHistogram, SimulateResponse, SpikeStats } from "./api/types";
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

/** Interval statistics as the answer decodes them, before they are known to fit together. */
export interface DecodedSpikeStats {
  rate_hz: number;
  isi_mean_ms: number | null;
  isi_cv: number | null;
  isi_histogram: IsiHistogram | null;
}

/** A simulation answer as decoded, before its interval statistics are read. */
export type DecodedSimulateResponse = Omit<SimulateResponse, "stats"> & { stats: DecodedSpikeStats };

/** Interval statistics of which nothing is checked yet: a part of the histogram may be missing. */
export type UncheckedSpikeStats = Omit<DecodedSpikeStats, "isi_histogram"> & { isi_histogram: Partial<IsiHistogram> | null };

/** A comparison answer as decoded, before either run's statistics are read. */
export type DecodedCompareResponse = Omit<CompareResponse, "a" | "b"> & { a: DecodedSimulateResponse; b: DecodedSimulateResponse };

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
 * Whether decoded interval statistics hold the service's contract.
 *
 * Below two spikes, and only there, the mean, the coefficient of variation and
 * the histogram are all null. Otherwise all three are present, the mean and the
 * CV are finite and at least zero (the mean is rounded, so it may be 0), and the
 * histogram has one more edge than it has counts and bins every interval, one
 * fewer than there are spikes. Simulation and characterisation answers share
 * this contract.
 *
 * @param stats - The statistics as decoded, if the answer has any.
 * @param spikes - How many spikes the same run has.
 * @returns Whether they hold it.
 */
export function intervalStatisticsFit(
  stats: UncheckedSpikeStats | undefined, spikes: number,
): stats is UncheckedSpikeStats & SpikeStats {
  if (stats === undefined) return false;
  const { isi_mean_ms: mean, isi_cv: cv, isi_histogram: histogram } = stats;
  if (mean === null && cv === null && histogram === null) return spikes < 2;
  const { counts, edges } = histogram ?? {};
  return finiteAtLeastZero(mean) && finiteAtLeastZero(cv) && spikes >= 2
    && counts !== undefined && edges?.length === counts.length + 1
    && counts.every((count) => Number.isInteger(count) && count >= 0)
    && counts.reduce((sum, count) => sum + count, 0) === spikes - 1;
}

/**
 * Read a run's interval statistics.
 *
 * @param stats - The run's statistics as decoded.
 * @param spikes - How many spikes the run has.
 * @returns The same statistics, typed by which of the two forms they take.
 * @throws {AnalysisResponseRefusal} When the statistics break the contract.
 */
function readIntervalStatistics(stats: UncheckedSpikeStats | undefined, spikes: number): SpikeStats {
  if (intervalStatisticsFit(stats, spikes)) return stats;
  throw new AnalysisResponseRefusal(
    "simulation_interval_statistics_malformed",
    "The service sent interval statistics that do not fit together; the previous result is kept.",
  );
}

/**
 * Read a simulation answer before the store takes it.
 *
 * @param response - The decoded answer.
 * @returns The same answer, once its contract holds.
 * @throws {AnalysisResponseRefusal} When it does not.
 */
export function readSimulateResponse(
  response: Omit<DecodedSimulateResponse, "stats"> & { stats?: UncheckedSpikeStats },
): SimulateResponse {
  return { ...response, stats: readIntervalStatistics(response.stats, response.spike_count) };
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
export function readCompareResponse(response: DecodedCompareResponse): CompareResponse {
  return { ...response, a: readSimulateResponse(response.a), b: readSimulateResponse(response.b) };
}

/**
 * Read one gain and its associated mean rate over the same whole cycles.
 *
 * @param response - A frequency sweep with aligned point lists.
 * @param index - The drive frequency's index.
 * @returns Both measurements, or null for an unmeasured frequency.
 * @throws {AnalysisResponseRefusal} When a reported gain or its rate is invalid.
 */
export function readFrequencyMeasurement(
  response: FreqResponse, index: number,
): { gain: number; rate: number } | null {
  const gain = at(response.gain, index);
  if (gain === null) return null;
  if (!Number.isFinite(gain) || gain < 0) {
    throw new AnalysisResponseRefusal(
      "frequency_response_gain_invalid",
      "The service sent an invalid gain. The previous result is kept.",
    );
  }
  const rate = at(response.rates, index);
  if (rate === null || !Number.isFinite(rate) || rate < 0) {
    throw new AnalysisResponseRefusal(
      "frequency_response_rate_invalid",
      "The service sent a gain without a valid mean rate. The previous result is kept.",
    );
  }
  return { gain, rate };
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
  for (let index = 0; index < frequencies.length; index += 1) {
    readFrequencyMeasurement(response, index);
  }
  return response;
}
