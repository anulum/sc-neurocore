// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — loading a list whose failure has a notice of its own

import { failureText } from "../failureText";
import type { StudioState } from "./studioTypes";

/** The state that holds why a list could not be loaded, one for each list. */
type ListError =
  "graphModelsError" | "trainingSurrogatesError" | "trainingTargetProfilesError" | "serverProjectsError" | "deletedProjectsError"
  | "toolsAvailableError";

/**
 * Bind the loading of one list to the store.
 *
 * Only the request made last counts: neither the list nor the failure of an earlier one replaces what
 * a later one brought. A failure leaves the entries as they are, and a list that arrives clears it.
 *
 * @param set - Writes a patch into the store.
 * @param error - The state that holds this list's failure.
 * @param read - Asks the service for the list and gives the state it becomes.
 * @param asked - For a list only a signed-in person may read: notes who asks, and tells whether the page is
 *   still theirs. A list asked for by somebody who has signed out since is dropped, and so is its failure.
 * @returns The action that loads the list. It never rejects.
 */
export function listLoad(
  set: (patch: Partial<StudioState>) => void,
  error: ListError,
  read: () => Promise<Partial<StudioState>>,
  asked: () => () => boolean = () => () => true,
): () => Promise<void> {
  let latest = 0;
  return async () => {
    const request = ++latest;
    const theirs = asked();
    let patch: Partial<StudioState>;
    try {
      patch = { ...(await read()), [error]: null };
    } catch (failure: unknown) {
      patch = { [error]: failureText(failure) };
    }
    if (request === latest && theirs()) set(patch);
  };
}
