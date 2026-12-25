// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — how the analysis in a view was computed, and what it does not say

import type { MetricContract } from "./api/client";
import type { StudioState } from "./stores/studioTypes";

/** The results that the service returns with a statement of how they were computed, by the view that shows them. */
const STATED = {
  bifurcation: "bifResult",
  characterize: "charResult",
  "fi-curve": "fiResult",
  freq: "freqResult",
  heatmap: "heatmapResult",
  phase: "nullclineResult",
  precision: "precResult",
  sensitivity: "sensResult",
} as const satisfies Partial<Record<StudioState["activeTab"], keyof StudioState>>;

/** The results on the page of which one can carry such a statement. */
export type StatedResults = Pick<StudioState, (typeof STATED)[keyof typeof STATED]>;

/**
 * Find what the service states of the analysis in a view.
 *
 * @param view - The view.
 * @param results - The results that the page shows.
 * @returns The statement, or `null` for a view without an analysis or a result of an older service.
 */
export function viewContract(view: StudioState["activeTab"], results: StatedResults): MetricContract | null {
  return view in STATED ? results[STATED[view as keyof typeof STATED]]?.contract ?? null : null;
}
