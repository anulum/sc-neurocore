// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what an A/B comparison is made of

/**
 * An A/B comparison depends on both of its sides. Side A is the experiment on
 * the page, side B is the model chosen beside it. Choosing another B, or none,
 * makes a comparison outdated exactly as another A does.
 */

import { canonicalSealText } from "./evidenceSeal";
import { studioExperimentKey } from "./studioExperimentKey";
import { studioSimulationConfigInput, type StudioSimulationConfigSource } from "./studioSimulationConfigInput";

/** What the page holds of a comparison. */
export interface StudioComparisonSource extends StudioSimulationConfigSource {
  /** The model last chosen as B, empty for none. */
  compareModel: string;
  /** The models that can be chosen. */
  models: readonly { name: string }[];
}

/**
 * Name the model that the experiment on the page is compared with.
 *
 * A catalogue refresh can remove the chosen model, and the experiment can take
 * it over; neither leaves it chosen.
 *
 * @param source - The page.
 * @returns Its name, empty for none.
 */
export function studioComparedModel({ compareModel, models, selectedModelName }: StudioComparisonSource): string {
  return compareModel !== selectedModelName && models.some(({ name }) => name === compareModel) ? compareModel : "";
}

/**
 * Identify a comparison by both of its sides.
 *
 * @param source - The page.
 * @returns The identity.
 */
export function studioComparisonKey(source: StudioComparisonSource): string {
  return canonicalSealText({ experiment: studioExperimentKey(studioSimulationConfigInput(source)), other: studioComparedModel(source) });
}
