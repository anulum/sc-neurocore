// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the Studio page reads again once the service has finished a piece of work

import { fetchStudioJobs, fetchStudioOperatorStatus } from "../api/client";
import { failureText } from "../failureText";
import type { StudioState } from "./studioTypes";

/** What the page shows of the service itself: its status with the audit log's, and its jobs. */
export type StudioServiceView = Pick<StudioState, "auditStatus" | "jobRecords" | "jobStatus" | "operatorStatus">;

/** What was read again after a finished piece of work. */
export interface StudioReadAgain {
  /** The newer state, or nothing when it could not be read, so that the page keeps what it showed. */
  patch: Partial<StudioState>;
  /** Says that the work is done and why the page still shows the older state; `null` when it does not. */
  note: string | null;
}

/**
 * Read the status of the service and its jobs, which every finished job has changed.
 *
 * @returns Both as the page keeps them.
 */
export async function readServiceView(): Promise<StudioServiceView> {
  const [operatorStatus, jobList] = await Promise.all([fetchStudioOperatorStatus(), fetchStudioJobs()]);
  return { auditStatus: operatorStatus.audit, jobRecords: jobList.jobs, jobStatus: operatorStatus.jobs, operatorStatus };
}

/**
 * Read again what a finished piece of work has changed, without putting the work itself at risk.
 *
 * The service has already done the work and given its result. If it cannot be reached a moment later, only
 * the lists beside the result are out of date, so this never rejects: the caller shows the result and the note.
 *
 * @param done - What the service has done, as the beginning of a sentence.
 * @param read - Reads the state that the work has changed.
 * @returns The newer state, or a note that it could not be read.
 */
export async function readAgain(
  done: string, read: () => Promise<Partial<StudioState>> = readServiceView,
): Promise<StudioReadAgain> {
  try {
    return { patch: await read(), note: null };
  } catch (failure: unknown) {
    return { patch: {},
      note: `${done}, but the page could not read the new state of the service: ${failureText(failure)}` };
  }
}
