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
import { seedFromInput } from "../simulationSeed";
import { studioProjectFailureState } from "../studioProjectState";
import { studioSavedSessionRestoreState } from "../studioSavedSessions";
import { openStudioSessions, STUDIO_SESSION_KEY_PREFIX, type StudioSavedSession } from "../studioSessionEntries";
import { stringifyStudioJson } from "../studioJson";
import { studioEquationsUnsaved } from "../studioEquationWork";

/*
 * Node's own Web Storage, opened from the private file that the browser-storage project, and the
 * compiler cohort's compiler-storage project, pass to their workers (scripts/web-storage-setup.ts). It holds a real quota, so every refusal here is
 * the storage's own QuotaExceededError, reached by filling it.
 */
const initial = useStudioStore.getState();
const previous: StudioSavedSession = {
  id: `${STUDIO_SESSION_KEY_PREFIX}previous`, name: "previous", savedAt: null, pageOnly: false,
  state: { sourceMode: "ode", seed: 424242 },
};
const get = useStudioStore.getState;
/** The sessions that a page opened now would show. */
const stored = () => openStudioSessions().savedSessions;
/** The text of every entry of the storage that holds a session. */
const texts = () => Object.entries(localStorage as Record<string, string>)
  .filter(([key]) => key.startsWith(STUDIO_SESSION_KEY_PREFIX)).map(([, text]) => text).sort();
let filler: string[] = [];

it("refuses to write a session that a fractional simulation seed would prevent reopening", () => {
  const old = texts();
  useStudioStore.setState({ seed: seedFromInput("0.5"), duration: 419 });
  const result = get().saveSession("fractional");
  expect(stored().map(({ state }) => studioSavedSessionRestoreState(state).seed)).toEqual([424242]);
  expect({ result, names: stored().map(({ name }) => name) }).toEqual({
    result: { status: "failed", captureFailed: true, message: "The current workspace could not be captured: Enter a whole simulation seed from 0 to 9223372036854775807, or leave it empty." },
    names: ["previous"],
  });
  expect(get().sessionWriteResult).toEqual(result);
  expect(texts()).toEqual(old);
  expect(get().savedSessions).toEqual([previous]);
  expect(get().seed).toBe(0.5);
  expect(get().duration).toBe(419);
  expect(get().error).toBe("An unrelated simulation failed");
});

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
  localStorage.setItem(previous.id, stringifyStudioJson({ name: previous.name, savedAt: null, state: previous.state }));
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
  const result = get().saveSession("current");
  expect(result).toEqual({ status: "ok", message: "" });
  expect(get().sessionWriteResult).toBe(result);
  expect(texts().join()).toContain('"seed":9223372036854775807');
  expect(stored()).toEqual(get().savedSessions);
  expect(stored().map((session) => session.name)).toEqual(["current", "previous"]);
  const restored = studioSavedSessionRestoreState(stored()[0]?.state ?? {});
  expect(restored.seed).toBe(9223372036854775807n);
  expect(restored.graphWorkspaceId).toBe(initial.graphWorkspaceId);
  expect(restored.graphPopulations).toEqual(initial.graphPopulations);
  expect(restored.graphProjections).toEqual(initial.graphProjections);
  useStudioStore.setState({ current: 12, duration: 250 });
  get().saveSession("current");
  expect(stored()).toEqual(get().savedSessions);
  expect(stored().map((session) => session.name)).toEqual(["current", "previous"]);
  expect(stored()[0]?.state).toMatchObject({ current: 12, duration: 250 });
  expect(get().error).toBe("An unrelated simulation failed");
});

it.each([
  { graphWorkspaceId: "invalid-workspace" },
  { graphJobRecovery: { schema_version: "studio.graph.job-recovery.v1", owner: initial.authSession?.principal_id ?? "local", selectedJobId: "invalid-job", submission: null } },
] as const)("refuses malformed graph metadata before replacing a saved session: %j", (invalid) => {
  const before = texts();
  const sessions = get().savedSessions;
  useStudioStore.setState(invalid);
  const result = get().saveSession("previous");
  expect(result.status).toBe("failed");
  expect(result.message).toMatch(/^The current workspace could not be captured: (?!\w*(?:Error|Exception): )\S/);
  expect(get().sessionWriteResult).toBe(result);
  expect(get().savedSessions).toEqual(sessions);
  expect(texts()).toEqual(before);
  expect(stored()).toEqual([previous]);
  expect(get().seed).toBe(9223372036854775807n);
  expect(get().error).toBe("An unrelated simulation failed");

  useStudioStore.setState({ graphWorkspaceId: initial.graphWorkspaceId, graphJobRecovery: null });
  expect(get().saveSession("previous")).toEqual({ status: "ok", message: "" });
  expect(stored()).toHaveLength(1);
  expect(studioSavedSessionRestoreState(stored()[0]?.state ?? {}).seed).toBe(9223372036854775807n);
});

it("records a deletion and preserves another snapshot", () => {
  get().saveSession("current");
  get().deleteSession(previous.id);
  expect(get().sessionWriteResult).toEqual({ status: "ok", message: "" });
  expect(get().savedSessions.map((session) => session.name)).toEqual(["current"]);
  expect(stored()).toEqual(get().savedSessions);
  expect(stored()[0]?.state.seed).toBe(9223372036854775807n);
});

it("follows what another page has done with the storage", () => {
  localStorage.removeItem(previous.id);
  localStorage.setItem(`${STUDIO_SESSION_KEY_PREFIX}other`, '{"name":"other","savedAt":null,"state":{}}');
  localStorage.setItem(`${STUDIO_SESSION_KEY_PREFIX}cut`, '{"name":"cut"');
  get().refreshSessions();
  expect(get().savedSessions.map(({ name }) => name)).toEqual(["other"]);
  expect(get().unreadSessions).toEqual([{ id: `${STUDIO_SESSION_KEY_PREFIX}cut`, text: '{"name":"cut"' }]);
  get().removeUnreadSessions();
  expect(get()).toMatchObject({ unreadSessions: [], sessionWriteResult: { status: "ok" } });
  expect(texts()).toEqual(['{"name":"other","savedAt":null,"state":{}}']);
});

it("does nothing when asked to restore a session it does not hold", () => {
  const before = useStudioStore.getState();
  before.loadSession("missing");
  expect(useStudioStore.getState()).toBe(before);
});

it.each([
  { fault: "a seed below zero", state: { duration: 250, seed: -1 } },
  { fault: "a fractional seed", state: { duration: 419, seed: 0.5 } },
  { fault: "a seed outside the 63-bit range", state: { seed: 2n ** 63n } },
  { fault: "a seed in text", state: { seed: "7" } },
])("reports a stored session with $fault and leaves the workspace as it was", ({ state }) => {
  const id = STUDIO_SESSION_KEY_PREFIX + "damaged";
  localStorage.setItem(id, stringifyStudioJson({ name: "damaged", state }));
  get().refreshSessions();
  const before = get();
  expect(before.savedSessions.find(session => session.id === id)?.state).toStrictEqual(state);
  const contents = texts();
  before.loadSession(id);
  expect(get()).toEqual({ ...before, error: "Saved simulation seed must be a non-negative integer below 2^63" });
  expect(texts()).toEqual(contents);
});

// The saved-session readers above all give a reason. A getter throwing a
// blank exception cannot be stored in JSON. Exercise the public failure
// formatter with an empty error as its input.
it("keeps the restore fallback when a failure has no words", () => {
  const fallback = "Failed to restore the saved session";
  expect(studioProjectFailureState(new Error(), fallback)).toEqual({ error: fallback });
});

it("keeps the session on the page and the stored one as it was when the storage's quota refuses", () => {
  const before = texts();
  fillToQuota();
  const result = get().saveSession("previous");
  expect(result.status).toBe("quota-exceeded");
  expect(result.message).toContain("local storage is full");
  expect(get().sessionWriteResult).toBe(result);
  expect(get().savedSessions.map(({ name, pageOnly }) => [name, pageOnly])).toEqual([["previous", true], ["previous", false]]);
  expect(texts()).toEqual(before);
  expect(get().error).toBe("An unrelated simulation failed");
});

it("counts equations as saved only once the storage has taken their session", () => {
  useStudioStore.setState({ equations: ["dv/dt = -v / 7"], seed: null });
  expect(studioEquationsUnsaved(get())).toBe(true);
  fillToQuota();
  expect(get().saveSession("mine").status).toBe("quota-exceeded");
  expect(studioEquationsUnsaved(get())).toBe(true);
  for (const key of filler) localStorage.removeItem(key);
  expect(get().saveSession("mine").status).toBe("ok");
  expect(studioEquationsUnsaved(get())).toBe(false);
});

it("deletes a stored session for good while another one finds no room", () => {
  fillToQuota();
  // The entry of "previous" is too short to make the room that "current" needs.
  expect(get().saveSession("current").status).toBe("quota-exceeded");
  get().deleteSession(previous.id);
  expect(get().sessionWriteResult?.status).toBe("quota-exceeded");
  expect(get().savedSessions.map(({ name, pageOnly }) => [name, pageOnly])).toEqual([["current", true]]);
  expect(stored()).toEqual([]);
  expect(get().error).toBe("An unrelated simulation failed");
});

it("stores all sessions that waited after the quota is freed, and clears the failure", () => {
  fillToQuota();
  get().saveSession("first");
  expect(get().sessionWriteResult?.status).toBe("quota-exceeded");
  for (const key of filler) localStorage.removeItem(key);
  const result = get().saveSession("second");
  expect(result.status).toBe("ok");
  expect(get().sessionWriteResult).toBe(result);
  expect(stored()).toEqual(get().savedSessions);
  expect(stored().map((session) => session.name).sort()).toEqual(["first", "previous", "second"]);
  expect(stored().find(({ name }) => name === "first")?.state.seed).toBe(9223372036854775807n);
});
