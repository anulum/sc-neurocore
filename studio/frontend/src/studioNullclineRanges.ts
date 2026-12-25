// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Nullcline domain provenance

import { PHASE_ROOM, roomAround } from "./plots/plotFrame";
import { studioExperimentKey } from "./studioExperimentKey";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import type { StudioState } from "./stores/studioTypes";

/**
 * Accept an axis only when it has a finite width, before the service is asked for anything over it.
 *
 * The room around a finite trace always gives one. The check stands for the day when that rule changes.
 *
 * @param variable - The state variable.
 * @param axis - The two ends of its axis.
 * @returns The same axis.
 * @throws {Error} When an end is not finite, or the lower one is not below the upper one.
 */
export function finiteDomain(variable: string, axis: [lower: number, upper: number]): [lower: number, upper: number] {
  const [lower, upper] = axis;
  if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower >= upper) {
    throw new Error(`Current simulation cannot define a finite domain for ${variable}`);
  }
  return axis;
}

/**
 * Resolve where the nullclines are solved, using only a current trace.
 *
 * It is the area that the phase portrait of this trace shows. Without a
 * current simulation use the established fixed domains. A current
 * but malformed trace is an error, not permission to hide it with a default.
 * Extrema are scanned without spreading unbounded traces onto the call stack.
 *
 * @param state - Captured experiment and its last simulation.
 * @param first - First state variable.
 * @param second - Second state variable.
 * @returns Domains in the variables' native units.
 * @throws {Error} When a current trace lacks finite, nonempty variable samples, or its axis a finite width.
 */
export function studioNullclineRanges(state: StudioState, first: string, second: string): Record<string, [number, number]> {
  if (state.result === null || state.resultExperimentKey === null
    || state.resultExperimentKey !== studioExperimentKey(studioSimulationConfigInput(state))) {
    return { [first]: [-80, 40], [second]: [-2, 2] };
  }
  const ranges: Record<string, [number, number]> = {};
  for (const variable of [first, second]) {
    const values = state.result.states[variable];
    if (!values?.length) throw new Error(`Current simulation has no samples for ${variable}`);
    let min = Infinity, max = -Infinity;
    for (const value of values) {
      if (!Number.isFinite(value)) throw new Error(`Current simulation has non-finite samples for ${variable}`);
      min = Math.min(min, value); max = Math.max(max, value);
    }
    ranges[variable] = finiteDomain(variable, roomAround(min, max, PHASE_ROOM));
  }
  return ranges;
}
