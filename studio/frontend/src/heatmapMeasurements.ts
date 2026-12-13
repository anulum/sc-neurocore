// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Measured firing rates shared by heatmap views and selection

import type { HeatmapResponse } from "./api/types";

/**
 * Read a firing rate at a grid position, preserving measured zero.
 *
 * @param map - Sweep displayed by the plot.
 * @param i - Column index on the X axis.
 * @param j - Row index on the Y axis.
 * @returns The rate in Hz, or null for a missing or invalid measurement.
 */
export function heatmapRate(map: HeatmapResponse, i: number, j: number): number | null {
  const rate = map.rates[j]?.[i];
  return typeof rate === "number" && Number.isFinite(rate) && rate >= 0 ? rate : null;
}

/**
 * Summarize only cells on the supplied axes, keeping the first peak on ties.
 *
 * @param map - Sweep displayed by the plot.
 * @returns Measured extrema and counts, or null when no samples are available.
 */
export function heatmapMeasurements(map: HeatmapResponse) {
  let peak: { rate: number; x: number; y: number } | null = null;
  let minimum = Infinity;
  let measured = 0;
  let silent = 0;
  for (const [j, y] of map.y_values.entries()) {
    for (const [i, x] of map.x_values.entries()) {
      const rate = heatmapRate(map, i, j);
      if (rate === null) continue;
      measured++;
      if (rate === 0) silent++;
      minimum = Math.min(minimum, rate);
      if (!peak || rate > peak.rate) peak = { rate, x, y };
    }
  }
  if (!peak) return null;
  const missing = map.x_values.length * map.y_values.length - measured;
  return { minimum, peak, measured, silent, unavailable: missing ? `, ${String(missing)} unavailable` : "" };
}
