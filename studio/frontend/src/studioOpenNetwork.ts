// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the network on the canvas as it is run, with its step in milliseconds

import type { NetworkGraph } from "./api/types";
import { milliseconds, seconds } from "./studioRunSteps";
import { studioGraphRequest } from "./studioGraphRequests";
import type { StudioState } from "./stores/studioTypes";

/** What decides the unit of the step that is set: that of a catalogue model can be in seconds. */
type StepUnit = Pick<StudioState, "modelDetail" | "sourceMode">;

/**
 * Tell whether the step that is set counts seconds.
 *
 * @param open - The experiment that is open.
 * @returns Whether it does; every other step counts milliseconds.
 */
function inSeconds({ modelDetail, sourceMode }: StepUnit): boolean {
  return sourceMode === "model" && modelDetail?.clock?.unit === "s";
}

/**
 * Give the step that is set to a network, whose step is always in milliseconds.
 *
 * @param open - The experiment that is open, with its step.
 * @returns The same time in milliseconds.
 */
export function networkStep(open: StepUnit & Pick<StudioState, "dt">): number {
  return inSeconds(open) ? milliseconds(open.dt) : open.dt;
}

/**
 * Write the step of a network as the experiment that is open counts it.
 *
 * @param step - The step in milliseconds.
 * @param open - The experiment that is open.
 * @returns The step to set.
 */
export function stepOfNetwork(step: number, open: StepUnit): number {
  return inSeconds(open) ? seconds(step) : step;
}

/**
 * Build the request for the network on the canvas with the settings of its run.
 *
 * @param state - The store as it stands.
 * @returns The network to send.
 * @throws {Error} When the seed is outside the range of a network.
 */
export function openNetworkRequest(
  state: StepUnit & Pick<StudioState, "dt" | "duration" | "graphPopulations" | "graphProjections" | "seed">,
): NetworkGraph {
  return studioGraphRequest(state.graphPopulations, state.graphProjections, state.duration, networkStep(state), state.seed);
}
