// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The notices of lists the live Studio service cannot send

// @vitest-environment happy-dom

import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ListLoadNotices from "./ListLoadNotices";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  url: window.location.href, headers: settings.requestHeaders, interceptor: settings.interceptor,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;
/** Lets the held answer through; also after a case that failed before it did, so that no later case waits for it. */
let release: () => void = () => undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
  dom.happyDOM.setURL(origin);
  await get().saveProjectToServer("kept");
  await get().saveProjectToServer("thrown away");
  await get().deleteServerProject("thrown away", null);
  useStudioStore.setState(initial, true);
});

beforeEach(() => {
  localStorage.clear();
  dom.happyDOM.setURL(origin);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  release();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/**
 * The client's own message for a path nothing answers.
 *
 * @param path - The path.
 * @returns The message.
 */
async function refusal(path: string): Promise<string> {
  try { await fetch(`${gone}${path}`); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error(`Something answered ${path}.`);
}

/**
 * Hold the service's next answer to a path until it is released.
 *
 * @param path - The path.
 */
function holdAnswer(path: string): void {
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
}

/**
 * Read the notices as the reader sees them.
 *
 * @returns The text of every notice on the page.
 */
const notices = () => Array.from(host.querySelectorAll('[role="alert"]'), (notice) => notice.textContent);

/**
 * Press a button of the page and wait for what it asks the service.
 *
 * @param name - The button's accessible name.
 */
async function press(name: string): Promise<void> {
  const button = host.querySelector(`[aria-label="${name}"]`);
  if (!(button instanceof HTMLButtonElement)) throw new Error(`The page offers no "${name}".`);
  await act(async () => { button.click(); await dom.happyDOM.waitUntilComplete(); });
}

const lists = [
  { label: "Population model list", action: "loadGraphModels", field: "graphModels", error: "graphModelsError", path: "/api/graph/models" },
  { label: "Surrogate function list", action: "loadSurrogates", field: "trainingSurrogates", error: "trainingSurrogatesError", path: "/api/training/surrogates" },
  { label: "Target profile list", action: "loadTargetProfiles", field: "trainingTargetProfiles", error: "trainingTargetProfilesError", path: "/api/training/target-profiles" },
  { label: "Project list", action: "listServerProjects", field: "serverProjects", error: "serverProjectsError", path: "/api/project/list" },
  { label: "Deleted project list", action: "listDeletedServerProjects", field: "deletedProjects", error: "deletedProjectsError", path: "/api/project/deleted" },
  { label: "Synthesis tool list", action: "checkSynthTools", field: "toolsAvailable", error: "toolsAvailableError", path: "/api/synth/tools-status" },
] as const;

/** How many entries a list has: the tools are listed by name, everything else in order. */
const count = (entries: object | null) => Object.keys(entries ?? {}).length;

describe.each(lists)("the notice of the $label", ({ label, action, field, error, path }) => {
  const name = label.toLowerCase();

  it("gives the reason, keeps the entries, and goes once a retry brings the list", async () => {
    act(() => { root.render(<ListLoadNotices />); });
    await act(() => get()[action]());
    const entries = get()[field];
    expect(count(entries)).toBeGreaterThan(0);
    expect(notices()).toEqual([]);

    dom.happyDOM.setURL(gone);
    act(() => { useStudioStore.setState({ error: "The failure of another action." }); });
    await act(() => get()[action]());
    const [notice, ...others] = notices();
    expect(notice).toContain(`${label} could not be loaded (${await refusal(path)}).`);
    expect(others).toEqual([]);
    expect(get()[field]).toBe(entries);

    await press(`Retry ${name}`);
    expect(notices()).toEqual([notice]);

    dom.happyDOM.setURL(origin);
    act(() => { useStudioStore.setState({ [field]: initial[field] }); });
    await press(`Retry ${name}`);
    expect(notices()).toEqual([]);
    expect(get()[field]).toEqual(entries);
    expect(get().error).toBe("The failure of another action.");
  });

  it("goes when the reader dismisses it", async () => {
    act(() => { root.render(<ListLoadNotices />); });
    dom.happyDOM.setURL(gone);
    await act(() => get()[action]());
    expect(notices()).toHaveLength(1);
    await press(`Dismiss the notice of the ${name}`);
    expect(notices()).toEqual([]);
  });

  it("says nothing of an older request once a newer one was made", async () => {
    const shown: unknown[] = [];
    const stop = useStudioStore.subscribe((state) => { shown.push(state[error]); });
    dom.happyDOM.setURL(gone);
    const older = get()[action]();
    dom.happyDOM.setURL(origin);
    await get()[action]();
    await older;
    stop();
    expect(count(get()[field])).toBeGreaterThan(0);
    expect(shown.filter((text) => text !== null)).toEqual([]);
    expect(get().error).toBeNull();
  });

  it("stays when an older list arrives after a newer request failed", async () => {
    holdAnswer(path);
    const older = get()[action]();
    await expect.poll(() => held, { interval: 5 }).toBeNull();
    dom.happyDOM.setURL(gone);
    await get()[action]();
    const reported = await refusal(path);
    expect(get()[error]).toBe(reported);
    // An answer reaches the page only at the address it was asked from.
    dom.happyDOM.setURL(origin);
    release();
    await older;
    expect(get()[error]).toBe(reported);
    expect(get()[field]).toEqual(initial[field]);
  });
});

it("names every list when all of them fail", async () => {
  act(() => { root.render(<ListLoadNotices />); });
  dom.happyDOM.setURL(gone);
  await act(async () => { await Promise.all(lists.map(({ action }) => get()[action]())); });
  expect(notices().map((notice) => notice.split(" could not be loaded")[0])).toEqual(lists.map(({ label }) => label));
});

it("stands on the Studio page, where refreshing the projects fails and works again", async () => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  await act(async () => { root.render(<App />); await dom.happyDOM.waitUntilComplete(); });
  dom.happyDOM.setURL(gone);
  await press("Refresh projects");
  expect(notices().filter((notice) => notice.startsWith("Project list could not be loaded"))).toHaveLength(1);
  dom.happyDOM.setURL(origin);
  await press("Retry project list");
  expect(notices().filter((notice) => notice.startsWith("Project list"))).toEqual([]);
  expect(host.querySelector('[aria-label="Open project kept r1"]')).not.toBeNull();
});
