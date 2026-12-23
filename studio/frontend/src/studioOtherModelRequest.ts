// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the request that runs another catalogue model beside the one on the page

import { fetchModelDetail } from "./api/client";
import {
  studioOtherModelConfig,
  type StudioSimulationConfigInput,
  type StudioSimulationRequest,
} from "./studioSimulationConfig";

/**
 * Build the request of another catalogue model under the drive of the page.
 *
 * The seed of the page goes to a model that draws at random and to no other,
 * because the service refuses a seed that can have no effect. The details of
 * the model say which it is; they are asked for only when the page has a seed.
 *
 * @param input - The configuration the panel holds.
 * @param name - The model to run.
 * @returns The request body.
 */
export async function studioOtherModelRequest(
  input: StudioSimulationConfigInput, name: string,
): Promise<StudioSimulationRequest> {
  const takesSeed = input.seed !== null && Boolean((await fetchModelDetail(name)).seed_sweep);
  return studioOtherModelConfig(input, name, takesSeed);
}
