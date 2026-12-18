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
import { readStudioSessionsResult } from "../studioSavedSessions";

/*
 * The default project starts its workers without --localstorage-file, so Node offers no
 * localStorage at all, as a browser configured to refuse storage leaves none.
 */
const initial = useStudioStore.getState();
const previous = { name: "previous", state: { sourceMode: "ode", seed: 424242 } };

beforeEach(() => {
  expect(typeof localStorage).toBe("undefined");
  useStudioStore.setState({
    ...initial, savedSessions: [previous], sessionWriteResult: null,
    error: "An unrelated simulation failed",
  }, true);
  return () => { useStudioStore.setState(initial, true); };
});

it.each(["saveSession", "deleteSession"] as const)(
  "%s exposes unavailable storage without discarding page changes",
  (action) => {
    const result = useStudioStore.getState()[action](action === "saveSession" ? "current" : "previous");
    expect(result).toEqual({ status: "unavailable", message: "Local storage is unavailable in this browser." });
    expect(useStudioStore.getState().sessionWriteResult).toBe(result);
    expect(useStudioStore.getState().savedSessions.map((session) => session.name))
      .toEqual(action === "saveSession" ? ["current", "previous"] : []);
    expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");
  },
);

it("reads no sessions and reports the storage unavailable rather than empty", () => {
  expect(readStudioSessionsResult()).toEqual({ sessions: [], status: "unavailable", discarded: 0 });
});
