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
import { openStudioSessions, STUDIO_SESSION_KEY_PREFIX, type StudioSavedSession } from "../studioSessionEntries";

/*
 * The browser-storage-refused project passes its workers a storage file under a directory that
 * is never created (scripts/web-storage-setup.ts). Node's Storage exists, and every read and
 * write fails with its own non-quota error.
 */
const refusal = "unable to open database file";
const initial = useStudioStore.getState();
const previous: StudioSavedSession = {
  id: `${STUDIO_SESSION_KEY_PREFIX}previous`, name: "previous", savedAt: null, pageOnly: false,
  state: { sourceMode: "ode", seed: 424242 },
};

beforeEach(() => {
  expect(globalThis.localStorage).toBeInstanceOf(Storage);
  expect(() => localStorage.getItem(previous.id)).toThrow(refusal);
  useStudioStore.setState({
    ...initial, savedSessions: [previous], sessionWriteResult: null,
    error: "An unrelated simulation failed",
  }, true);
  return () => { useStudioStore.setState(initial, true); };
});

const refused = { status: "failed", message: `The browser refused to change the saved sessions: ${refusal}` };

it("keeps a new session on the page, marked as such, and says why the browser did not take it", () => {
  const result = useStudioStore.getState().saveSession("current");
  expect(result).toEqual(refused);
  const { savedSessions, sessionWriteResult, error } = useStudioStore.getState();
  expect(sessionWriteResult).toBe(result);
  expect(savedSessions.map(({ name, pageOnly }) => [name, pageOnly])).toEqual([["current", true], ["previous", false]]);
  expect(error).toBe("An unrelated simulation failed");
});

it("keeps a stored session on view that the browser did not delete", () => {
  useStudioStore.getState().deleteSession(previous.id);
  expect(useStudioStore.getState()).toMatchObject({
    savedSessions: [previous], sessionWriteResult: refused, error: "An unrelated simulation failed",
  });
});

it("opens with an empty list", () => {
  expect(openStudioSessions()).toEqual({ savedSessions: [], unreadSessions: [] });
});
