// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what became of weights given to a run that goes on

/**
 * Weights given to a training run that goes on are only delivered by the
 * request. The run takes them or refuses them when its next epoch begins, and
 * says so among its events; a refusal does not stop it.
 */

/** What a run did with the weights it was given. */
export interface TrainingLiveAttachOutcome {
  /** The epoch that began then. */
  epoch: number;
  /** The service's word for the reason of a refusal, or `null` when the weights were taken. */
  refusal: string | null;
}

/** Why a run refuses weights, by the service's word for it. */
const REFUSALS: ReadonlyMap<string, string> = new Map([
  ["incompatible", "they do not fit this run"],
  ["invalid_command", "the run could not read the request"],
]);

/**
 * Read what a run says of weights that it was given.
 *
 * @param event - The name of the event.
 * @param data - What the event carries.
 * @returns The outcome, or `null` for an event that says nothing of it, such as the weights that a new run starts with.
 */
export function readTrainingLiveAttachOutcome(event: unknown, data: Record<string, unknown>): TrainingLiveAttachOutcome | null {
  const { epoch, mode, reason } = data;
  if (typeof epoch !== "number") return null;
  if (event === "attach" && mode === "live") return { epoch, refusal: null };
  return event === "attach_rejected" ? { epoch, refusal: String(reason) } : null;
}

/**
 * Say what became of weights given to a run.
 *
 * @param outcome - What the run did with them, or `null` while it has not said so.
 * @param ended - Whether the run has ended.
 * @returns The words.
 */
export function trainingLiveAttachText(outcome: TrainingLiveAttachOutcome | null, ended: boolean): string {
  if (outcome === null) return ended ? "not taken: the run ended before its next epoch" : "requested for the run's next epoch";
  const { epoch, refusal } = outcome;
  if (refusal === null) return `taken before epoch ${String(epoch)}`;
  return `refused before epoch ${String(epoch)}: ${REFUSALS.get(refusal) ?? refusal}. The run goes on with its own weights.`;
}
