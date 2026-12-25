// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The list of saved sessions on the page, over the DOM's own storage
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { useStudioStore } from "../stores/studio";
import { openStudioSessions, STUDIO_SESSION_KEY_PREFIX } from "../studioSessionEntries";
import SessionsPanel from "./SessionsPanel";

const navigation = (window as unknown as Window).happyDOM.settings.navigation;
const followed = { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let host: HTMLElement;
let root: Root;
let asked = 0;

// A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
beforeAll(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
});
afterAll(() => {
  navigation.disableMainFrameNavigation = followed.main;
  navigation.disableFallbackToSetURL = followed.fallback;
});

/**
 * Put a session into the storage, as another page of this browser would.
 *
 * @param key - The end of its key.
 * @param text - What stands there.
 */
function keep(key: string, text: string): void {
  localStorage.setItem(STUDIO_SESSION_KEY_PREFIX + key, text);
}

/** A stored session of one name, saved at the given minute. */
const session = (name: string, minute: number) =>
  JSON.stringify({ name, savedAt: new Date(Date.UTC(2026, 11, 1, 12, minute)).toISOString(), state: {} });
/** The time in the reader's own form. */
const shown = (minute: number) => new Date(Date.UTC(2026, 11, 1, 12, minute)).toLocaleString();
/** The accessible names of all controls, in the order of the page. */
const controls = () => [...host.querySelectorAll("button")].map((each) => each.getAttribute("aria-label") ?? each.textContent);

/** Press the one control of this name. */
async function press(name: string): Promise<void> {
  const [button, more] = [...host.querySelectorAll("button")]
    .filter((each) => (each.getAttribute("aria-label") ?? each.textContent) === name);
  if (button === undefined || more !== undefined) throw new Error(`Not exactly one control is called ${name}: ${controls().join(" | ")}`);
  await act(async () => { button.click(); });
}

/** Show the panel with what the storage holds. */
async function open(): Promise<void> {
  useStudioStore.setState(openStudioSessions());
  await act(async () => { root.render(<SessionsPanel onSave={() => { asked += 1; }} />); });
}

beforeEach(() => {
  localStorage.clear();
  asked = 0;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
});

it("asks for a name to save under, and shows nothing more while there is no session", async () => {
  await open();
  expect(controls()).toEqual(["Save session"]);
  expect(host.textContent).toBe("SessionsSave");
  await press("Save session");
  expect(asked).toBe(1);
});

it("names a session by its name, and two of one name also by their times", async () => {
  keep("1", session("trial", 5));
  keep("2", session("trial", 7));
  keep("3", session("alone", 6));
  await open();
  expect(controls()).toEqual(["Save session",
    `Open session trial, ${shown(7)}`, `Delete session trial, ${shown(7)}`,
    "Open session alone", "Delete session alone",
    `Open session trial, ${shown(5)}`, `Delete session trial, ${shown(5)}`]);
  await press(`Delete session trial, ${shown(5)}`);
  expect(controls()).toEqual(["Save session",
    "Open session trial", "Delete session trial", "Open session alone", "Delete session alone"]);
  expect(Object.keys(localStorage).sort()).toEqual([`${STUDIO_SESSION_KEY_PREFIX}2`, `${STUDIO_SESSION_KEY_PREFIX}3`]);
  expect(host.querySelector('[role="status"]')?.textContent).toBe("Session changes saved in this browser.");
});

it("opens the session that the control names", async () => {
  keep("1", JSON.stringify({ name: "damaged", savedAt: null, state: { seed: -1 } }));
  await open();
  await press("Open session damaged");
  expect(get().error).toBe("Saved simulation seed must be a non-negative integer below 2^63");
});

it("marks a session that stands on this page alone, and says what becomes of it", async () => {
  await open();
  await act(async () => {
    useStudioStore.setState({
      savedSessions: [{ id: "waiting", name: "waiting", savedAt: null, pageOnly: true, state: {} }],
      sessionWriteResult: { status: "quota-exceeded", message: "No room." },
    });
  });
  expect(controls()).toEqual(["Save session", "Open session waiting, this page only", "Delete session waiting, this page only"]);
  expect(host.querySelector('[role="alert"]')?.textContent).toContain("No room. A session marked “this page only” is lost");
});

it("follows another page of this browser as long as the panel is shown", async () => {
  await open();
  keep("other", session("of the other page", 1));
  await act(async () => { window.dispatchEvent(new Event("storage")); });
  expect(controls()).toContain("Open session of the other page");
  await act(async () => { root.render(null); });
  localStorage.clear();
  window.dispatchEvent(new Event("storage"));
  expect(get().savedSessions).toHaveLength(1);
});

it("shows how many sessions cannot be read, hands out their text, and removes them only when asked", async () => {
  keep("a", '{"name":"cut","sta');
  await open();
  const notice = () => host.querySelector('[role="group"][aria-label="Unreadable sessions"]')?.textContent;
  expect(notice()).toContain("One stored session cannot be read.");
  keep("b", "7");
  await act(async () => { window.dispatchEvent(new Event("storage")); });
  expect(notice()).toContain("2 stored sessions cannot be read. Studio leaves the stored text as it is until you remove it.");
  const files: Promise<[string, string]>[] = [];
  const watch = (event: Event) => {
    if (!(event.target instanceof HTMLAnchorElement)) return;
    const { download, href } = event.target, payload = resolveObjectURL(href);
    if (payload !== undefined) files.push(payload.text().then((text) => [download, text]));
  };
  document.addEventListener("click", watch, true);
  try { await press("Download the text"); } finally { document.removeEventListener("click", watch, true); }
  expect((await Promise.all(files)).map(([name, text]) => [name, text.split("\n").sort()]))
    .toEqual([["unread-sessions.txt", ["7", '{"name":"cut","sta']]]);
  expect(Object.keys(localStorage)).toHaveLength(2);
  await press("Remove from this browser");
  expect(notice()).toBeUndefined();
  expect(Object.keys(localStorage)).toEqual([]);
});
