// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved sessions in the browser's storage, one entry for each save

import { failureText } from "./failureText";
import { freshUuid } from "./freshUuid";
import { parseStudioJson, stringifyStudioJson } from "./studioJson";

/**
 * Where saved sessions stand in the browser's storage.
 *
 * Several tabs share this storage, and no tab can be sure that what it reads is
 * still what the others wrote. So no step here rests on a fresh read. Every save
 * is an entry under a key of its own, which no other save ever has. A tab removes
 * only entries that it has shown, and writes over none. A save that a tab has not
 * seen stays, in whatever order the steps of two tabs come.
 *
 * Releases before this one kept all sessions as one list under one key. The
 * entries of that list move to keys of their own when the page opens.
 */

/** What the key of every saved session begins with. */
export const STUDIO_SESSION_KEY_PREFIX = "sc-studio-session:";

/** Where earlier releases kept all sessions as one list. */
export const STUDIO_FORMER_SESSIONS_KEY = "sc-studio-sessions";

/** One saved session. */
export interface StudioSavedSession {
  /** Its key in the storage. Every save has a new one. An entry that is still in the former list has its text here. */
  id: string;
  /** The name that the reader gave it. */
  name: string;
  /** When it was saved, or `null` for one of a release that did not note it. */
  savedAt: string | null;
  /** Whether it stands on this page alone, because the browser did not take it so far. */
  pageOnly: boolean;
  /** The workspace. */
  state: Record<string, unknown>;
}

/** A stored entry that cannot be read as a session. */
export interface StudioUnreadSession {
  /** Where it stands, as for a session. */
  id: string;
  /** Its text. */
  text: string;
}

/** The sessions as the page shows them. */
export interface StudioSessionList {
  /** Those that stand on this page alone, then the stored ones, the last saved first. */
  savedSessions: StudioSavedSession[];
  /** What could not be read. It stays where it is until a person removes it. */
  unreadSessions: StudioUnreadSession[];
}

/** Whether the browser took a session. */
export type StudioSessionWriteStatus = "ok" | "unavailable" | "quota-exceeded" | "failed";

/** Whether the browser holds the list on view, and what to tell the reader when it does not. */
export interface StudioSessionWriteResult {
  status: StudioSessionWriteStatus;
  /** The editor could not capture the draft, so changing storage cannot save it. */
  captureFailed?: true;
  /** The reason; empty when the browser holds everything. */
  message: string;
}

/** The list after a change, with its outcome. */
export interface StudioSessionChange extends StudioSessionList {
  sessionWriteResult: StudioSessionWriteResult;
}

const KEPT: StudioSessionWriteResult = { status: "ok", message: "" };

/** What stands under the key of a session. */
type StoredEntry = Pick<StudioSavedSession, "name" | "savedAt" | "state"> & {
  /** The place in the former list; it orders the sessions that have no time. */
  place: number;
};

/**
 * The browser's storage, if this page has one.
 *
 * @returns The storage, or `null` where the browser refuses it or has none.
 */
function browserStorage(): Storage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

/**
 * Whether a value is a plain object.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read a stored value as a session.
 *
 * @param value - The value, as it was parsed.
 * @returns The session, or `null` when it has no name or no workspace.
 */
function readEntry(value: unknown): StoredEntry | null {
  if (!isRecord(value) || typeof value.name !== "string" || !isRecord(value.state)) return null;
  const { name, savedAt, place, state } = value;
  return {
    name, state,
    savedAt: typeof savedAt === "string" && !Number.isNaN(Date.parse(savedAt)) ? savedAt : null,
    place: typeof place === "number" ? place : 0,
  };
}

/**
 * Parse a stored text.
 *
 * @param text - The text.
 * @returns The value, or `undefined` when the text is damaged.
 */
function parse(text: string): unknown {
  try {
    return parseStudioJson(text);
  } catch {
    return undefined;
  }
}

/**
 * Order sessions for the list: the last saved first, then those without a time as the former list had them.
 *
 * @param a - One session.
 * @param b - Another.
 * @returns A negative number when the first one stands before the other.
 */
function byTime(a: StoredEntry, b: StoredEntry): number {
  if (a.savedAt === b.savedAt) return a.place - b.place;
  return (b.savedAt ?? "") < (a.savedAt ?? "") ? -1 : 1;
}

/**
 * The text by which two stored sessions are compared.
 *
 * @param entry - The session.
 * @returns The text, without its place in the former list.
 */
function entryText({ name, savedAt, state }: StoredEntry): string {
  return stringifyStudioJson({ name, savedAt, state });
}

/**
 * Read all entries that stand under keys of their own.
 *
 * @param storage - The storage.
 * @returns For each its key, its text and the session, or `null` for one that cannot be read.
 */
function ownEntries(storage: Storage): { id: string; text: string; entry: StoredEntry | null }[] {
  return Object.entries(storage as Record<string, string>)
    .filter(([key]) => key.startsWith(STUDIO_SESSION_KEY_PREFIX))
    .map(([id, text]) => ({ id, text, entry: readEntry(parse(text)) }));
}

/**
 * The texts of the sessions that have keys of their own.
 *
 * A page of an earlier release that is still open writes its whole list again. What
 * has moved before is recognised by these texts and does not come in twice.
 *
 * @param storage - The storage.
 * @returns The texts.
 */
function ownTexts(storage: Storage): Set<string> {
  return new Set(ownEntries(storage).flatMap(({ entry }) => entry === null ? [] : [entryText(entry)]));
}

/**
 * Move the sessions of the former list to keys of their own.
 *
 * Each entry is written before the list loses it. Its key is made from its name,
 * which is unique in that list; when another session stands there, it gets a new one.
 * What cannot be read and what finds no room stays in the list; a text that is no
 * list is not touched.
 *
 * @param storage - The storage.
 */
function moveFormerList(storage: Storage): void {
  const list = parse(storage.getItem(STUDIO_FORMER_SESSIONS_KEY) ?? "[]");
  if (!Array.isArray(list)) return;
  const left = list.filter((value, place) => {
    const entry = readEntry(value);
    if (entry === null) return true;
    // Read afresh for each entry: another tab that opens now moves the same list.
    if (ownTexts(storage).has(entryText(entry))) return false;
    const key = `${STUDIO_SESSION_KEY_PREFIX}former:${entry.name}`;
    try {
      storage.setItem(storage.getItem(key) === null ? key : STUDIO_SESSION_KEY_PREFIX + freshUuid(),
        stringifyStudioJson({ ...entry, place }));
      return false;
    } catch {
      return true;
    }
  });
  if (left.length === 0) storage.removeItem(STUDIO_FORMER_SESSIONS_KEY);
  else if (left.length < list.length) storage.setItem(STUDIO_FORMER_SESSIONS_KEY, stringifyStudioJson(left));
}

/**
 * Take a text out of the former list, or the list itself when it is that text.
 *
 * @param storage - The storage.
 * @param text - The text of the entry, or of the whole list when that cannot be read.
 */
function removeFormer(storage: Storage, text: string): void {
  const stored = storage.getItem(STUDIO_FORMER_SESSIONS_KEY) ?? "[]", list = stored === text ? [] : parse(stored);
  if (!Array.isArray(list)) return;
  const left = list.filter((value) => stringifyStudioJson(value) !== text);
  if (left.length === 0) storage.removeItem(STUDIO_FORMER_SESSIONS_KEY);
  else storage.setItem(STUDIO_FORMER_SESSIONS_KEY, stringifyStudioJson(left));
}

/**
 * Read what is left in the former list.
 *
 * @param storage - The storage.
 * @returns Its entries as those under keys of their own; a text that is no list counts as one that cannot be read.
 */
function formerEntries(storage: Storage): ReturnType<typeof ownEntries> {
  const stored = storage.getItem(STUDIO_FORMER_SESSIONS_KEY) ?? "[]", list = parse(stored), own = ownTexts(storage);
  const id = (text: string) => `${STUDIO_FORMER_SESSIONS_KEY}:${text}`;
  if (!Array.isArray(list)) return [{ id: id(stored), text: stored, entry: null }];
  return list.map((value: unknown, place) => {
    const text = stringifyStudioJson(value), entry = readEntry(value);
    return { id: id(text), text, entry: entry && { ...entry, place } };
  }).filter(({ entry }) => entry === null || !own.has(entryText(entry)));
}

/**
 * Read all that the storage holds of ours.
 *
 * @param storage - The storage.
 * @returns The stored sessions and what cannot be read.
 */
function readAll(storage: Storage): StudioSessionList {
  const all = [...ownEntries(storage), ...formerEntries(storage)];
  return {
    savedSessions: all.flatMap(({ id, entry }) => entry === null ? [] : [{ ...entry, id }]).sort(byTime)
      .map(({ id, name, savedAt, state }) => ({ id, name, savedAt, pageOnly: false, state })),
    unreadSessions: all.flatMap(({ id, text, entry }) => entry === null ? [{ id, text }] : []),
  };
}

/**
 * Do something with the storage, and say why when the browser refuses.
 *
 * @param step - What to do.
 * @returns The outcome.
 */
function attempt(step: (storage: Storage) => void): StudioSessionWriteResult {
  const storage = browserStorage();
  if (storage === null) return { status: "unavailable", message: "Local storage is unavailable in this browser." };
  try {
    step(storage);
    return KEPT;
  } catch (failure) {
    // Browsers name this refusal in two ways: QuotaExceededError and NS_ERROR_DOM_QUOTA_REACHED.
    return /quota/i.test(String(failure))
      ? { status: "quota-exceeded", message: "The browser did not take the session: local storage is full." }
      : { status: "failed", message: `The browser refused to change the saved sessions: ${failureText(failure)}` };
  }
}

/**
 * Bring the list up to what the storage holds now.
 *
 * @param before - The list on view. Its sessions that stand on this page alone stay, and all of it does when the
 *   storage cannot be read.
 * @returns The list.
 */
export function refreshStudioSessions(before: StudioSessionList): StudioSessionList {
  let stored: StudioSessionList = before;
  attempt((storage) => { stored = readAll(storage); });
  const onPage = before.savedSessions.filter(({ pageOnly }) => pageOnly);
  return {
    savedSessions: [...onPage, ...stored.savedSessions.filter(({ pageOnly }) => !pageOnly)],
    unreadSessions: stored.unreadSessions,
  };
}

/**
 * Move what an earlier release has stored, and read the list for a page that opens.
 *
 * @returns The list; empty where the browser offers no storage.
 */
export function openStudioSessions(): StudioSessionList {
  attempt(moveFormerList);
  return refreshStudioSessions({ savedSessions: [], unreadSessions: [] });
}

/**
 * Remove one stored entry, and nothing else.
 *
 * @param id - The entry, as it was shown.
 * @returns The outcome. An entry that another tab has removed already is no failure.
 */
function removeEntry(id: string): StudioSessionWriteResult {
  return attempt((storage) => {
    if (id.startsWith(STUDIO_SESSION_KEY_PREFIX)) storage.removeItem(id);
    else removeFormer(storage, id.slice(STUDIO_FORMER_SESSIONS_KEY.length + 1));
  });
}

/**
 * Write a session under its key.
 *
 * @param session - The session.
 * @returns The outcome.
 */
function put({ id, name, savedAt, state }: StudioSavedSession): StudioSessionWriteResult {
  return attempt((storage) => { storage.setItem(id, stringifyStudioJson({ name, savedAt, state })); });
}

/**
 * Finish a change: try once more to store what stands on this page alone, and read the list again.
 *
 * @param list - The list, as the change leaves it.
 * @param done - What has been removed for the change, by its outcomes.
 * @returns The list, and the first refusal, if there was one.
 */
function settle(list: StudioSessionList, done: StudioSessionWriteResult[]): StudioSessionChange {
  const outcomes = [...done];
  const savedSessions = list.savedSessions.filter((session) => {
    if (!session.pageOnly) return true;
    const outcome = put(session);
    outcomes.push(outcome);
    return outcome.status !== "ok";
  });
  return {
    ...refreshStudioSessions({ ...list, savedSessions }),
    sessionWriteResult: outcomes.find(({ status }) => status !== "ok") ?? KEPT,
  };
}

/**
 * Save a workspace under a name.
 *
 * The new entry is written first. Then the sessions of that name that this page
 * has shown are removed; one that another tab has saved since stays beside it.
 *
 * @param before - The list on view.
 * @param name - The name.
 * @param state - The workspace.
 * @returns The list and the outcome. A session that the browser did not take stands on this page alone, and no
 *   stored session is removed for it.
 */
export function saveStudioSession(
  before: StudioSessionList, name: string, state: Record<string, unknown>,
): StudioSessionChange {
  const next: StudioSavedSession = {
    id: STUDIO_SESSION_KEY_PREFIX + freshUuid(), name, savedAt: new Date().toISOString(), pageOnly: true, state,
  };
  const kept = before.savedSessions.filter((other) => !other.pageOnly || other.name !== name);
  if (put(next).status !== "ok") return settle({ ...before, savedSessions: [next, ...kept] }, []);
  const replaced = kept.filter((other) => other.name === name);
  return settle({ ...before, savedSessions: kept }, replaced.map(({ id }) => removeEntry(id)));
}

/**
 * Delete the session that the page shows under an id. A newer one of the same name has another id and stays.
 *
 * @param before - The list on view.
 * @param id - The session.
 * @returns The list and the outcome.
 */
export function deleteStudioSession(before: StudioSessionList, id: string): StudioSessionChange {
  const savedSessions = before.savedSessions.filter((session) => session.id !== id || !session.pageOnly);
  const stored = savedSessions.length === before.savedSessions.length;
  return settle({ ...before, savedSessions }, stored ? [removeEntry(id)] : []);
}

/**
 * Remove what could not be read, after a person has decided so.
 *
 * @param before - The list on view; only the entries that it names are removed.
 * @returns The list and the outcome.
 */
export function removeUnreadStudioSessions(before: StudioSessionList): StudioSessionChange {
  return settle(before, before.unreadSessions.map(({ id }) => removeEntry(id)));
}
