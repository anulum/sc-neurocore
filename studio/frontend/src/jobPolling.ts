// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — asking for a job's state while the service cannot be reached

/**
 * A job goes on at the service whether or not the page hears of it. A question
 * that got no answer says nothing about the job, so the page asks again, less
 * and less often, until the service answers. Only an answer ends the watching:
 * the state of the job, or a refusal to tell it.
 */

import { StudioRequestError } from "./api/http";

/** With these a gateway, or a service that is too busy, says that the question did not get through. */
const NOT_THROUGH: ReadonlySet<number> = new Set([408, 429, 502, 503, 504]);

/**
 * The longest time between two questions while the service does not answer. It
 * is a choice, not a limit of the service: a reader sees within ten seconds that
 * it is back, and one that is overloaded is asked six times a minute at most.
 */
export const LONGEST_POLL_WAIT_MS = 10_000;

/**
 * Tell whether a question about a job was lost, as against refused.
 *
 * A browser reports a connection that was refused or cut with one of two kinds
 * of error. An answer that arrived but cannot be read fails with another, and
 * it would read no better the next time.
 *
 * @param error - What the request failed with.
 * @returns Whether no answer about the job arrived.
 */
export function pollWasLost(error: unknown): boolean {
  if (error instanceof StudioRequestError) return NOT_THROUGH.has(error.status);
  return error instanceof TypeError || error instanceof DOMException;
}

/**
 * Choose how long to wait before the next question.
 *
 * @param interval - The usual time between two questions, in milliseconds.
 * @param lost - How many questions in a row were lost.
 * @returns The usual time, doubled for every lost question up to a limit.
 */
export function nextPollWait(interval: number, lost: number): number {
  return lost === 0 ? interval : Math.max(interval, Math.min(interval * 2 ** lost, LONGEST_POLL_WAIT_MS));
}

/**
 * Say that the state of a job is not known at the moment.
 *
 * @param reason - Why the question was lost.
 * @returns The sentence for the reader.
 */
export function lostPollText(reason: string): string {
  return `The service did not answer (${reason}). The job goes on there, and its state is asked for again.`;
}
