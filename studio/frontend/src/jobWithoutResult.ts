// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio words for a job without a result

/**
 * What the page says when a job has no result to show.
 *
 * The service names the state with an identifier. A reader is told in a
 * sentence what happened, and what to expect when it is not over.
 */

/** Every state in which a job has no result: four of them end it, and in the last one it may still be running. */
export type JobWithoutResult = "failed" | "cancelled" | "timed_out" | "interrupted" | "unknown";

/** What follows the name of the job. */
const ENDINGS: Record<JobWithoutResult, string> = {
  failed: "failed, and the service gave no reason.",
  cancelled: "was cancelled.",
  timed_out: "took longer than the service allows and was stopped.",
  interrupted: "was interrupted: the process that ran it is gone.",
  unknown: "may still be running: the service cannot tell its state at the moment.",
};

/**
 * Say why a job has no result.
 *
 * @param job - What the job is called, such as "The analysis".
 * @param state - Its state.
 * @returns The sentence.
 */
export function jobWithoutResultText(job: string, state: JobWithoutResult): string {
  return `${job} ${ENDINGS[state]}`;
}
