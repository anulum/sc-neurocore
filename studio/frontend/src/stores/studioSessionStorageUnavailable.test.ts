// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — saved-session actions where the browser offers no storage
// @vitest-environment node

import { beforeEach, expect, it } from "vitest";
import { useStudioStore } from "./studio";
import { openStudioSessions, STUDIO_SESSION_KEY_PREFIX, type StudioSavedSession } from "../studioSessionEntries";

/*
 * The default project starts its workers without --localstorage-file, so Node offers no
 * localStorage at all, as a browser configured to refuse storage leaves none.
 */
const initial = useStudioStore.getState();
const previous: StudioSavedSession = {
  id: `${STUDIO_SESSION_KEY_PREFIX}previous`, name: "previous", savedAt: null, pageOnly: false,
  state: { sourceMode: "ode", seed: 424242 },
};

beforeEach(() => {
  expect(typeof localStorage).toBe("undefined");
  useStudioStore.setState({
    ...initial, savedSessions: [previous], sessionWriteResult: null,
    error: "An unrelated simulation failed",
  }, true);
  return () => { useStudioStore.setState(initial, true); };
});

const unavailable = { status: "unavailable", message: "Local storage is unavailable in this browser." };

it("keeps a new session on the page, marked as such, and says that the browser has no storage", () => {
  const result = useStudioStore.getState().saveSession("current");
  expect(result).toEqual(unavailable);
  const { savedSessions, sessionWriteResult, error } = useStudioStore.getState();
  expect(sessionWriteResult).toBe(result);
  expect(savedSessions.map(({ name, pageOnly }) => [name, pageOnly])).toEqual([["current", true], ["previous", false]]);
  expect(error).toBe("An unrelated simulation failed");
});

it("deletes a session that stands on the page alone, and keeps one that it cannot delete", () => {
  useStudioStore.getState().saveSession("current");
  const { savedSessions } = useStudioStore.getState();
  useStudioStore.getState().deleteSession(savedSessions[0]?.id ?? "none");
  expect(useStudioStore.getState()).toMatchObject({ savedSessions: [previous], sessionWriteResult: { status: "ok" } });
  useStudioStore.getState().deleteSession(previous.id);
  expect(useStudioStore.getState()).toMatchObject({ savedSessions: [previous], sessionWriteResult: unavailable });
});

it("opens with an empty list, also when the browser refuses to hand out its storage", () => {
  expect(openStudioSessions()).toEqual({ savedSessions: [], unreadSessions: [] });
  // A browser whose reader has turned storage off throws when it is asked for it. Node has a storage or has none, and never
  // throws so. studioSessionPersistence.test.ts uses the real storage and its own refusals.
  const offered = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true, get: () => { throw new DOMException("Access denied", "SecurityError"); },
  });
  try {
    expect(openStudioSessions()).toEqual({ savedSessions: [], unreadSessions: [] });
    expect(useStudioStore.getState().saveSession("current")).toEqual(unavailable);
  } finally {
    if (offered) Object.defineProperty(globalThis, "localStorage", offered);
    else Reflect.deleteProperty(globalThis, "localStorage");
  }
});
