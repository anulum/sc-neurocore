// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Public saved-session action persistence contracts
// @vitest-environment node

import { afterEach, beforeEach, expect, it } from "vitest";
import { useStudioStore } from "./studio";
import { STUDIO_SAVED_SESSIONS_KEY, readStoredStudioSessions, studioSavedSessionRestoreState } from "../studioSavedSessions";
import { stringifyStudioJson } from "../studioJson";

/*
 * Node's own Web Storage, opened from the private file that the browser-storage project, and the
 * compiler cohort's compiler-storage project, pass to their workers (scripts/web-storage-setup.ts). It holds a real quota, so every refusal here is
 * the storage's own QuotaExceededError, reached by filling it.
 */
const initial = useStudioStore.getState();
const previous = { name: "previous", state: { sourceMode: "ode", seed: 424242 } };
let filler: string[] = [];

/** Fill the storage until even a short entry no longer fits, checking each refusal is the quota's. */
function fillToQuota(): void {
  let size = 1 << 20;
  while (size >= 64) {
    const key = `filler-${String(filler.length)}`;
    try {
      localStorage.setItem(key, "x".repeat(size));
      filler.push(key);
    } catch (refusal) {
      expect(refusal).toBeInstanceOf(DOMException);
      expect((refusal as DOMException).name).toBe("QuotaExceededError");
      size = Math.floor(size / 2);
    }
  }
  expect(filler.length).toBeGreaterThan(0);
}

beforeEach(() => {
  expect(globalThis.localStorage).toBeInstanceOf(Storage);
  localStorage.clear(); filler = [];
  localStorage.setItem(STUDIO_SAVED_SESSIONS_KEY, stringifyStudioJson([previous]));
  useStudioStore.setState({
    ...initial, savedSessions: [previous], sessionWriteResult: null,
    sourceMode: "ode", seed: 9223372036854775807n,
    error: "An unrelated simulation failed",
  }, true);
});

afterEach(() => {
  localStorage.clear();
  useStudioStore.setState(initial, true);
});

it("returns and records a real successful write with exact seed custody and name replacement", () => {
  const result = useStudioStore.getState().saveSession("current");
  expect(result).toEqual({ status: "ok", message: "" });
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY)).toContain('"seed":9223372036854775807');
  expect(readStoredStudioSessions().map((session) => session.name)).toEqual(["current", "previous"]);
  const restored = studioSavedSessionRestoreState(readStoredStudioSessions()[0]?.state ?? {});
  expect(restored.seed).toBe(9223372036854775807n);
  expect(restored.graphWorkspaceId).toBe(initial.graphWorkspaceId);
  expect(restored.graphPopulations).toEqual(initial.graphPopulations);
  expect(restored.graphProjections).toEqual(initial.graphProjections);
  useStudioStore.setState({ current: 12, duration: 250 });
  useStudioStore.getState().saveSession("current");
  expect(useStudioStore.getState().savedSessions.map((session) => session.name)).toEqual(["current", "previous"]);
  expect(useStudioStore.getState().savedSessions[0]?.state.duration).toBe(250);
  expect(readStoredStudioSessions().map((session) => session.name)).toEqual(["current", "previous"]);
  expect(readStoredStudioSessions()[0]?.state).toMatchObject({ current: 12, duration: 250 });
  expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");
});

it.each([
  { graphWorkspaceId: "invalid-workspace" },
  { graphJobRecovery: { schema_version: "studio.graph.job-recovery.v1", owner: initial.authSession?.principal_id ?? "local", selectedJobId: "invalid-job", submission: null } },
] as const)("refuses malformed graph metadata before replacing a saved session: %j", (invalid) => {
  const stored = localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY);
  const sessions = useStudioStore.getState().savedSessions;
  useStudioStore.setState(invalid);
  const result = useStudioStore.getState().saveSession("previous");
  expect(result.status).toBe("failed");
  expect(result.message).toMatch(/^The current workspace could not be captured: (?!\w*(?:Error|Exception): )\S/);
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(useStudioStore.getState().savedSessions).toEqual(sessions);
  expect(localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY)).toBe(stored);
  expect(readStoredStudioSessions()).toEqual([previous]);
  expect(useStudioStore.getState().seed).toBe(9223372036854775807n);
  expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");

  useStudioStore.setState({ graphWorkspaceId: initial.graphWorkspaceId, graphJobRecovery: null });
  expect(useStudioStore.getState().saveSession("previous")).toEqual({ status: "ok", message: "" });
  expect(readStoredStudioSessions()).toHaveLength(1);
  expect(studioSavedSessionRestoreState(readStoredStudioSessions()[0]?.state ?? {}).seed).toBe(9223372036854775807n);
});

it("returns and records successful deletion while preserving another snapshot", () => {
  useStudioStore.getState().saveSession("current");
  const result = useStudioStore.getState().deleteSession("previous");
  expect(result).toEqual({ status: "ok", message: "" });
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(useStudioStore.getState().savedSessions.map((session) => session.name)).toEqual(["current"]);
  expect(readStoredStudioSessions().map((session) => session.name)).toEqual(["current"]);
  expect(readStoredStudioSessions()[0]?.state.seed).toBe(9223372036854775807n);
});

it("does nothing when asked to restore a session it does not hold", () => {
  const before = useStudioStore.getState();
  before.loadSession("missing");
  expect(useStudioStore.getState()).toBe(before);
});

it.each([
  { fault: "a seed below zero", state: { duration: 250, seed: -1 }, message: "Saved simulation seed must be a non-negative integer below 2^63" },
  { fault: "a refusal without words", state: { get seed(): never { throw new Error(""); } }, message: "Failed to restore the saved session" },
])("reports a saved session with $fault and leaves the workspace as it was", ({ state, message }) => {
  useStudioStore.setState({ savedSessions: [{ name: "damaged", state }] });
  const before = useStudioStore.getState();
  before.loadSession("damaged");
  // The one new state is the one with the message: nothing was restored and no run was started.
  expect(useStudioStore.getState()).toEqual({ ...before, error: message });
});

it("saveSession keeps page changes and the old stored bytes when the storage's quota refuses", () => {
  const stored = localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY);
  fillToQuota();
  const result = useStudioStore.getState().saveSession("current");
  expect(result.status).toBe("quota-exceeded");
  expect(result.message).toContain("local storage is full");
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(useStudioStore.getState().savedSessions.map((session) => session.name)).toEqual(["current", "previous"]);
  expect(localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY)).toBe(stored);
  expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");
});

it("deleteSession keeps page changes when retained ones make the list grow past the quota", () => {
  fillToQuota();
  // The failed save leaves "current" on the page only, so deleting "previous" writes a longer list.
  expect(useStudioStore.getState().saveSession("current").status).toBe("quota-exceeded");
  const stored = localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY);
  const result = useStudioStore.getState().deleteSession("previous");
  expect(result.status).toBe("quota-exceeded");
  expect(result.message).toContain("local storage is full");
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(useStudioStore.getState().savedSessions.map((session) => session.name)).toEqual(["current"]);
  expect(localStorage.getItem(STUDIO_SAVED_SESSIONS_KEY)).toBe(stored);
  expect(useStudioStore.getState().error).toBe("An unrelated simulation failed");
});

it("deleteSession writes a list that shrinks even when the quota is full", () => {
  fillToQuota();
  const result = useStudioStore.getState().deleteSession("previous");
  expect(result).toEqual({ status: "ok", message: "" });
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(readStoredStudioSessions()).toEqual([]);
});

it("retries all retained page changes after the quota is freed and clears the failure result", () => {
  fillToQuota();
  useStudioStore.getState().saveSession("first");
  expect(useStudioStore.getState().sessionWriteResult?.status).toBe("quota-exceeded");
  for (const key of filler) localStorage.removeItem(key);
  const result = useStudioStore.getState().saveSession("second");
  expect(result.status).toBe("ok");
  expect(useStudioStore.getState().sessionWriteResult).toBe(result);
  expect(readStoredStudioSessions().map((session) => session.name)).toEqual(["second", "first", "previous"]);
  expect(readStoredStudioSessions()[1]?.state.seed).toBe(9223372036854775807n);
});
