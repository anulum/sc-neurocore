// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio live tests of the page a person has signed out of
// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";

import type { Window } from "happy-dom";
import { createRoot } from "react-dom/client";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import StandaloneStudioPanel from "./StandaloneStudioPanel";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { useStudioStore } from "./stores/studio";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const follows = { ...navigation };
const get = useStudioStore.getState;
const password = randomUUID();
const IMPORT = "/api/import-trace", LOGOUT = "/api/studio/auth/logout";
let server: CandidateTestServer;
const host = document.createElement("div");
const root = createRoot(host);
/** Every request as it leaves: its method and its path. */
const requests: string[] = [];
/** Holds the service's next answer to a path until released. */
const held = new Map<string, Promise<void>>();

beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  // This DOM would load the fresh page into the window the test itself runs in. It takes over the
  // address and stays; that a browser loads the page is shown by e2e/sign-out-live.spec.ts.
  navigation.disableMainFrameNavigation = true;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      const until = held.get(new URL(request.url).pathname);
      held.delete(new URL(request.url).pathname);
      await until;
    },
  };
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(`${server.origin}/studio/`);
  await get().loginBrowserUser("alice", password);
  document.body.append(host);
}, 120_000);

afterEach(async () => {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 120_000, interval: 50 }).toBe(false);
}, 150_000);

afterAll(async () => {
  root.unmount();
  host.remove();
  localStorage.clear();
  sessionStorage.clear();
  Object.assign(navigation, follows);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server.stop();
});

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held.set(path, new Promise((resolve) => { release = resolve; }));
  return release;
}

/**
 * Press a button once it is there and can be pressed.
 *
 * @param name - Its label or its text.
 */
async function press(name: string): Promise<void> {
  const button = () => Array.from(host.querySelectorAll("button"))
    .find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name && !item.disabled);
  await expect.poll(button, { timeout: 60_000, interval: 50 }).toBeDefined();
  button()?.click();
}

it("shows nothing of the work from the moment they leave, whatever the service still answers", async () => {
  root.render(<StandaloneStudioPanel />);
  await expect.poll(() => host.querySelector("header"), { timeout: 20_000 }).not.toBeNull();
  await expect.poll(() => get().result, { timeout: 120_000, interval: 50 }).not.toBeNull();
  await get().importCSV(Array.from({ length: 12 }, (_, i) => i - 60).join("\n"));
  expect(get().importedTrace).not.toBeNull();
  expect(host.querySelector("canvas")).not.toBeNull();

  const imported = holdAnswer(IMPORT);
  const late = get().importCSV(Array.from({ length: 12 }, (_, i) => i - 50).join("\n"));
  await expect.poll(() => held.has(IMPORT), { timeout: 60_000, interval: 20 }).toBe(false);
  const leave = holdAnswer(LOGOUT);
  await press("Logout browser session");
  await press("Close without saving");
  await expect.poll(() => host.textContent, { timeout: 10_000, interval: 5 }).toBe("Signing out…");
  expect(host.innerHTML).toBe('<p role="status">Signing out…</p>');

  // Neither an answer that comes late nor a key brings anything back or asks for anything.
  await expect.poll(() => held.has(LOGOUT), { timeout: 60_000, interval: 20 }).toBe(false);
  requests.length = 0;
  imported();
  await late;
  for (const key of ["1", "3", "5"]) window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
  await new Promise((resolve) => { setTimeout(resolve, 2 * STUDIO_AUTO_SIMULATE_DELAY_MS); });
  expect(host.textContent).toBe("Signing out…");
  expect(requests).toEqual([]);

  // The service has confirmed it, and still nothing is shown until the fresh page is there.
  leave();
  await expect.poll(() => get().authSession?.authenticated, { timeout: 60_000, interval: 20 }).toBe(false);
  await dom.happyDOM.waitUntilComplete();
  expect(host.textContent).toBe("Signing out…");
}, 300_000);
