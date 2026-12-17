// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Frequency-response reporting and data export

import type { FreqResponse, FrequencyResponsePointStatus } from "./api/types";
import type { SimulationExportArtefact } from "./simulationExports";
import { stringifyStudioJson } from "./studioJson";

const STATUS_LABELS: Readonly<Record<FrequencyResponsePointStatus, string>> = {
  insufficient_sampling: "Too few samples per period",
  incomplete_cycle: "No whole cycle",
  silent: "No spikes",
  phase_unresolved: "Phase below modulation floor",
  measured: "Measured",
};

/** The words for each phase reference the service declares. */
const PHASE_REFERENCE_LABELS: Record<FreqResponse["phase_reference"], string> = {
  "signed-drive-maximum": "signed drive maximum",
};

/**
 * Name the phase convention of this actual result.
 *
 * @param result - The measured sweep.
 * @returns The reference for the phase label.
 */
export function frequencyPhaseLabel(result: FreqResponse): string {
  return PHASE_REFERENCE_LABELS[result.phase_reference];
}

/**
 * Explain where a sweep without gains falls outside the measured domain.
 *
 * @param result - The sweep.
 * @returns An explanation matching its measured domain.
 */
export function unmeasuredFrequencyExplanation(result: FreqResponse): string {
  if (result.point_status?.includes("insufficient_sampling") === true) {
    return "A frequency needs a whole cycle and more than two samples per period. Use a shorter step or a longer run.";
  }
  return "No drive frequency fits a whole cycle in this run. Lengthen the run.";
}

/**
 * Get the user-facing disposition for an individual sweep point.
 *
 * @param status - The disposition, absent on older results.
 * @returns The corresponding description.
 */
export function frequencyPointLabel(status: FrequencyResponsePointStatus | undefined): string {
  return status === undefined ? "—" : STATUS_LABELS[status];
}

const CSV_COLUMNS = [
  "frequency_hz", "whole_cycles", "samples_per_period", "point_status", "rate_hz",
  "modulation_hz", "gain_hz_per_unit", "phase_lag_deg", "phase_quantization_deg",
  "vector_strength", "phase_reference", "minimum_phase_vector_strength", "bias", "depth",
] as const;

/**
 * Download the plotted frequency response with its clock and reference.
 *
 * @param kind - An actual data format.
 * @param result - The result shown in the frequency-response tab.
 * @returns The named JSON or CSV file.
 */
export function frequencyResponseArtefact(
  kind: "json" | "csv", result: FreqResponse,
): SimulationExportArtefact {
  if (kind === "json") {
    return {
      blob: new Blob([stringifyStudioJson(result, 2)], { type: "application/json" }),
      filename: "frequency-response.json",
    };
  }
  const rows = result.frequencies_hz.map((frequency, i) => [
    frequency, result.cycles[i], result.samples_per_period?.[i], result.point_status?.[i],
    result.rates[i], result.modulation_hz[i], result.gain[i], result.phase_lag_deg[i],
    result.phase_quantization_deg?.[i], result.vector_strength[i],
    result.phase_reference, result.minimum_phase_vector_strength,
    result.bias, result.depth,
  ].join(","));
  return {
    blob: new Blob([[CSV_COLUMNS.join(","), ...rows].join("\n") + "\n"], { type: "text/csv" }),
    filename: "frequency-response.csv",
  };
}
