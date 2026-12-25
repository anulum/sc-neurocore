// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved sessions as entries of their own, on Node's Web Storage
// @vitest-environment node

import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  deleteStudioSession, openStudioSessions, refreshStudioSessions, removeUnreadStudioSessions, saveStudioSession,
  STUDIO_FORMER_SESSIONS_KEY, STUDIO_SESSION_KEY_PREFIX, type StudioSessionList,
} from "./studioSessionEntries";

/*
 * The browser-storage project passes its workers a private storage file
 * (scripts/web-storage-setup.ts). Two tabs are two lists over that one storage, as in a
 * browser: each acts on what it has shown last, and none sees what the other has done
 * since. Nothing here takes the place of the storage; its quota refuses by itself.
 */
const names = (list: StudioSessionList) => list.savedSessions.map(({ name }) => name);
const keys = () => Object.keys(localStorage).filter((key) => key.startsWith(STUDIO_SESSION_KEY_PREFIX)).sort();
const former = (text: string) => { localStorage.setItem(STUDIO_FORMER_SESSIONS_KEY, text); };
const idOf = (list: StudioSessionList, name: string) =>
  list.savedSessions.find((session) => session.name === name)?.id ?? "none";

/** Fill the storage until not even a short text fits, and give back how to free it. */
function fill(): () => void {
  const fillers: string[] = [];
  for (let size = 1 << 20; size >= 1;) {
    const key = `filler-${String(fillers.length)}`;
    try {
      localStorage.setItem(key, "x".repeat(size));
      fillers.push(key);
    } catch (refusal) {
      expect(refusal).toMatchObject({ name: "QuotaExceededError" });
      size = Math.floor(size / 2);
    }
  }
  return () => { for (const key of fillers) localStorage.removeItem(key); };
}

beforeEach(() => { expect(globalThis.localStorage).toBeInstanceOf(Storage); localStorage.clear(); });
afterEach(() => { localStorage.clear(); });

describe("one tab", () => {
  it("keeps every save under a key of its own, the last one first, and says when it was made", () => {
    const before = Date.now(), first = saveStudioSession(openStudioSessions(), "first", { seed: 9223372036854775807n });
    const second = saveStudioSession(first, "second", { dt: 0.1 });
    expect(second.sessionWriteResult).toEqual({ status: "ok", message: "" });
    expect(keys()).toHaveLength(2);
    expect(openStudioSessions()).toEqual({ savedSessions: second.savedSessions, unreadSessions: [] });
    expect(new Set(names(second))).toEqual(new Set(["first", "second"]));
    for (const { savedAt, pageOnly } of second.savedSessions) {
      expect(pageOnly).toBe(false);
      expect(Date.parse(savedAt ?? "")).toBeGreaterThanOrEqual(before);
    }
    expect(second.savedSessions.find(({ name }) => name === "first")?.state).toEqual({ seed: 9223372036854775807n });
  });

  it("replaces the session of the same name that it shows", () => {
    const first = saveStudioSession(openStudioSessions(), "trial", { current: 1 });
    const second = saveStudioSession(first, "trial", { current: 2 });
    expect(second.savedSessions.map(({ state }) => state)).toEqual([{ current: 2 }]);
    expect(keys()).toEqual([second.savedSessions[0]?.id]);
  });

  it("deletes the session on view and no other", () => {
    const list = saveStudioSession(saveStudioSession(openStudioSessions(), "a", {}), "b", {});
    const left = deleteStudioSession(list, idOf(list, "a"));
    expect(left).toMatchObject({ sessionWriteResult: { status: "ok", message: "" } });
    expect(names(left)).toEqual(["b"]);
    expect(names(openStudioSessions())).toEqual(["b"]);
  });

  it("shows the last saved first, then what has no time", () => {
    const put = (key: string, savedAt: unknown) => {
      localStorage.setItem(STUDIO_SESSION_KEY_PREFIX + key, JSON.stringify({ name: key, savedAt, state: {} }));
    };
    put("in May", "2026-05-01T00:00:00.000Z");
    put("no time", 1);
    put("in June", "2026-06-01T00:00:00.000Z");
    put("damaged time", "yesterday");
    put("in April", "2026-04-01T00:00:00.000Z");
    const list = openStudioSessions();
    expect(names(list).slice(0, 3)).toEqual(["in June", "in May", "in April"]);
    expect(list.savedSessions.slice(3).map(({ savedAt }) => savedAt)).toEqual([null, null]);
  });
});

describe("two tabs", () => {
  it("loses neither of two saves that were made on the same list", () => {
    const shown = openStudioSessions();
    saveStudioSession(shown, "of one tab", {});
    const other = saveStudioSession(shown, "of the other", {});
    expect(names(other).sort()).toEqual(["of one tab", "of the other"]);
  });

  it("keeps both when each saves the same name, and one of them can be deleted by itself", () => {
    const shown = saveStudioSession(openStudioSessions(), "trial", { current: 1 });
    const one = saveStudioSession(shown, "trial", { current: 2 });
    const other = saveStudioSession(shown, "trial", { current: 3 });
    expect(new Set(other.savedSessions.map(({ state }) => state.current))).toEqual(new Set([2, 3]));
    const left = deleteStudioSession(other, idOf(one, "trial"));
    expect(left.savedSessions.map(({ state }) => state)).toEqual([{ current: 3 }]);
  });

  it("deletes the version on view and not the newer one of the other tab", () => {
    const shown = saveStudioSession(openStudioSessions(), "trial", { current: 1 });
    saveStudioSession(shown, "trial", { current: 2 });
    const left = deleteStudioSession(shown, idOf(shown, "trial"));
    expect(left.sessionWriteResult).toEqual({ status: "ok", message: "" });
    expect(left.savedSessions.map(({ state }) => state)).toEqual([{ current: 2 }]);
  });

  it("follows the other tab when the list is read again", () => {
    const shown = saveStudioSession(openStudioSessions(), "trial", {});
    const other = deleteStudioSession(saveStudioSession(shown, "new", {}), idOf(shown, "trial"));
    expect(refreshStudioSessions(shown).savedSessions).toEqual(other.savedSessions);
  });
});

describe("a storage without room", () => {
  it("keeps the session on the page, removes nothing for it, and stores it at the next save that fits", () => {
    const stored = saveStudioSession(openStudioSessions(), "trial", { current: 1 }), kept = keys(), free = fill();
    const refused = saveStudioSession(stored, "trial", { current: 2 });
    expect(refused.sessionWriteResult).toEqual({
      status: "quota-exceeded", message: "The browser did not take the session: local storage is full.",
    });
    expect(refused.savedSessions).toMatchObject([
      { pageOnly: true, state: { current: 2 } }, { pageOnly: false, state: { current: 1 } },
    ]);
    expect(keys()).toEqual(kept);
    expect(refreshStudioSessions(refused).savedSessions).toEqual(refused.savedSessions);
    free();
    const later = saveStudioSession(refused, "other", {});
    expect(later.sessionWriteResult.status).toBe("ok");
    expect(later.savedSessions.every(({ pageOnly }) => !pageOnly)).toBe(true);
    expect(new Set(later.savedSessions.map(({ state }) => state.current))).toEqual(new Set([undefined, 2, 1]));
  });

  it("stores what waits as soon as a deleted session has made the room for it", () => {
    const stored = saveStudioSession(openStudioSessions(), "large", { equations: ["x".repeat(5000)] });
    fill();
    const refused = saveStudioSession(stored, "small", {});
    expect(refused.sessionWriteResult.status).toBe("quota-exceeded");
    const left = deleteStudioSession(refused, idOf(stored, "large"));
    expect(left.sessionWriteResult.status).toBe("ok");
    expect(left.savedSessions).toMatchObject([{ name: "small", pageOnly: false }]);
    expect(openStudioSessions().savedSessions).toEqual(left.savedSessions);
  });

  it("says so as long as a session stands on the page alone, and forgets one that is deleted there", () => {
    const stored = saveStudioSession(openStudioSessions(), "stored", {});
    fill();
    const refused = saveStudioSession(stored, "waiting", { equations: ["x".repeat(5000)] });
    const without = deleteStudioSession(refused, idOf(stored, "stored"));
    expect(names(without)).toEqual(["waiting"]);
    expect(keys()).toEqual([]);
    expect(without.sessionWriteResult.status).toBe("quota-exceeded");
    const empty = deleteStudioSession(without, idOf(without, "waiting"));
    expect(empty).toEqual({ savedSessions: [], unreadSessions: [], sessionWriteResult: { status: "ok", message: "" } });
  });
});

describe("the list of earlier releases", () => {
  const old = [{ name: "b", state: { dt: 0.1 } }, { name: "a", state: { seed: 9223372036854775807n } }];
  const text = '[{"name":"b","state":{"dt":0.1}},{"name":"a","state":{"seed":9223372036854775807}}]';

  it("moves every session to a key of its own, in the former order and without an invented time", () => {
    former(text);
    const list = openStudioSessions();
    expect(list.savedSessions.map(({ name, state }) => ({ name, state }))).toEqual(old);
    expect(list.savedSessions.map(({ savedAt }) => savedAt)).toEqual([null, null]);
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBeNull();
    expect(names(saveStudioSession(list, "new", {}))).toEqual(["new", "b", "a"]);
  });

  it("takes a list that comes back only for what is new in it", () => {
    former(text);
    const moved = openStudioSessions();
    // A page of an earlier release that is still open saves a session, and so writes its whole list.
    former('[{"name":"new","state":{}},{"name":"b","state":{"dt":0.5}},{"name":"a","state":{"seed":9223372036854775807}}]');
    const shown = refreshStudioSessions(moved);
    expect(names(shown).sort()).toEqual(["a", "b", "b", "new"]);
    const reopened = openStudioSessions();
    expect(names(reopened).sort()).toEqual(["a", "b", "b", "new"]);
    expect(reopened.savedSessions.filter(({ name }) => name === "b").map(({ state }) => state.dt).sort()).toEqual([0.1, 0.5]);
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBeNull();
  });

  it("leaves what it cannot read in place, shows it, and removes it only when asked", () => {
    former('[{"name":"a","state":{}},{"name":"no workspace"},7]');
    localStorage.setItem(`${STUDIO_SESSION_KEY_PREFIX}cut`, '{"name":"cut","sta');
    const list = openStudioSessions();
    expect(names(list)).toEqual(["a"]);
    expect(list.unreadSessions.map(({ text: own }) => own).sort())
      .toEqual(["7", '{"name":"cut","sta', '{"name":"no workspace"}']);
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBe('[{"name":"no workspace"},7]');
    expect(names(saveStudioSession(list, "b", {}))).toContain("a");
    expect(refreshStudioSessions(list).unreadSessions).toHaveLength(3);
    const cleared = removeUnreadStudioSessions(list);
    expect(cleared.unreadSessions).toEqual([]);
    expect(cleared.sessionWriteResult).toEqual({ status: "ok", message: "" });
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBeNull();
    expect(new Set(names(cleared))).toEqual(new Set(["a", "b"]));
  });

  it.each(["{not json", '{"name":"demo","state":{}}'])("does not touch a text that is no list: %s", (damaged) => {
    former(damaged);
    const list = openStudioSessions();
    expect(list).toMatchObject({ savedSessions: [], unreadSessions: [{ text: damaged }] });
    saveStudioSession(list, "new", {});
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBe(damaged);
    // The other tab has repaired or replaced the text in the meantime: that one is not what this page has shown.
    former('[{"name":"later"}]');
    expect(removeUnreadStudioSessions(list).unreadSessions).toEqual([
      { id: `${STUDIO_FORMER_SESSIONS_KEY}:{"name":"later"}`, text: '{"name":"later"}' },
    ]);
    former(damaged);
    expect(removeUnreadStudioSessions(list).unreadSessions).toEqual([]);
  });

  it.each([
    ["taken it away", null, []],
    ["put another text without a list there", '{"name":"other"}', ['{"name":"other"}']],
  ])("removes nothing else when another tab has %s since", (_what, since, left) => {
    former("{not json");
    const list = openStudioSessions();
    expect(list.unreadSessions).toMatchObject([{ text: "{not json" }]);
    if (since === null) localStorage.removeItem(STUDIO_FORMER_SESSIONS_KEY); else former(since);
    const after = removeUnreadStudioSessions(list);
    expect(after.unreadSessions.map(({ text: own }) => own)).toEqual(left);
    expect(after.sessionWriteResult).toEqual({ status: "ok", message: "" });
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBe(since);
  });

  it("shows and deletes sessions for whose move there is no room", () => {
    former(text);
    fill();
    const list = openStudioSessions();
    expect(list.savedSessions.map(({ name, state }) => ({ name, state }))).toEqual(old);
    expect(localStorage.getItem(STUDIO_FORMER_SESSIONS_KEY)).toBe(text);
    const left = deleteStudioSession(list, idOf(list, "b"));
    expect(left.sessionWriteResult).toEqual({ status: "ok", message: "" });
    expect(names(left)).toEqual(["a"]);
  });
});
