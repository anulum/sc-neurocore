// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio words for a firing pattern

import { countText } from "./countText";

/**
 * The name of a firing pattern as a reader sees it.
 *
 * The service calls a run with one or two spikes `single_spike`, because fewer
 * than three spikes show no pattern. The name would be wrong for two, so the
 * page gives the number instead.
 *
 * @param pattern - The service's identifier.
 * @param spikes - How many spikes the run has; left out where several runs share the pattern.
 * @returns The name.
 */
export function firingPatternText(pattern: string, spikes?: number): string {
  if (pattern !== "single_spike") return pattern;
  return spikes === undefined ? "one or two spikes" : spikeCountText(spikes);
}

/**
 * A number of spikes in words.
 *
 * @param spikes - The number.
 * @returns The number with the right form of the noun.
 */
export function spikeCountText(spikes: number): string {
  return countText(spikes, "spike");
}
