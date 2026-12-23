// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — How far a training run has to go on

import type { StudioProjectTrainingConfig } from "./studioProjectState";

/** What decides whether the run on view can go on. */
export interface TrainingToContinue {
  trainingStatus: string;
  /** What the run on view was started with, or `null` when the page does not know it. */
  trainingObservedConfig: StudioProjectTrainingConfig | null;
  /** What the form asks for. */
  trainingConfig: StudioProjectTrainingConfig;
}

/**
 * Say which total of epochs continues the completed run on view, when the total on the form does not.
 *
 * The total counts the epochs the run has done already. A run that has not completed, or whose total the
 * page does not know, is left to the service.
 *
 * @param state - The run on view and the form.
 * @returns The sentence, or `null` when nothing stands in the way as far as the page knows.
 */
export function epochsToContinue({ trainingStatus, trainingObservedConfig: ran, trainingConfig: wanted }: TrainingToContinue): string | null {
  if (trainingStatus !== "completed" || ran === null || wanted.epochs > ran.epochs) return null;
  const done = ran.epochs === 1 ? "1 epoch" : `${String(ran.epochs)} epochs`;
  return `This run has done ${done}. To resume it, set Epochs to ${String(ran.epochs + 1)} or more.`;
}
