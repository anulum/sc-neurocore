// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — saved-session actions on browser storage that cannot be opened
// @vitest-environment node

import { beforeEach, expect, it } from "vitest";
import { useStudioStore } from "./studio";
import { STUDIO_SAVED_SESSIONS_KEY, readStudioSessionsResult } from "../studioSavedSessions";

/*
 * The browser-storage-refused project passes its workers a storage file under a directory that
 * is never created (scripts/web-storage-setup.ts). Node's Storage exists, and every read and
 * write fails with its own non-quota error.
 */
const refusal = "unable to open database file";
const initial = useStudioStore.getState();
const previous = { name: "previous", state: { sourceMode: "ode", seed: 424242 } };

beforeEach(() => {
  expect(globalThis.localStorage).toBeInstanceOf(Storage);
  expect(() => localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY)).toThrow(refusal);
  useStudioStore.setState({
    ...initial, savedSessions: [previous], sessionWriteResult: null,
    error: "An unrelated simulation failed",
  }, true);
  return () => { useStudioStore.setState(initial, true); };
});

it.each(["saveSession", "deleteSession"] as const)(
  "%s exposes a non-quota storage failure and keeps page changes",
  (action) => {
    const result = useStudioStore.getState()[action](action === "saveSession" ? "current" : "previous");
    expect(result).toEqual({ status: "failed", message: `The browser could not update the session list: ${refusal}` });
    expect(useStudioStore.getState().sessionWriteResult).toBe(result);
    expect(useStudioStore.getState().savedSessions.map((session) => session.name))
      .toEqual(action === "saveSession" ? ["current", "previous"] : []);
    expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");
  },
);

it("reports storage it cannot read as unavailable rather than empty", () => {
  expect(readStudioSessionsResult()).toEqual({ sessions: [], status: "unavailable", discarded: 0 });
});
