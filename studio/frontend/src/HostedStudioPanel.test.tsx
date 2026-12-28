// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — hosted entry and parent-message lifecycle regressions

// @vitest-environment happy-dom
// A window of another page is a real same-document frame; happy-dom loads frames only on request.
// @vitest-environment-options {"settings":{"enableIframePageLoading":true}}

import { subscribe, unsubscribe } from "node:diagnostics_channel";

import type { Window as Page } from "happy-dom";
import { act, StrictMode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";
import HostedStudioPanel from "./HostedStudioPanel";
import SnnStudioPanel from "./SnnStudioPanel";
import { HostCatalogueRefusal, requestHostFederation } from "./hostBridge";
import { hostTime } from "./hostTime";

/*
 * The page is a top-level window at the host origin, so the parent the panel writes to is itself, and
 * its requests cross this DOM's real postMessage, which checks the target origin. The host is the SCPN
 * Studio Hub of another repository, neither in this checkout nor in its CI: its answers are message
 * events by the contract in docs/guides/studio.md. The built panel in a real sandboxed frame, answered
 * by the page around it, is in e2e/module-federation-opaque.spec.ts.
 */
interface Request { id: string; type: string; capability: string }
let root: Root | undefined, host: HTMLDivElement, frame: HTMLIFrameElement;
let requests: Request[], departures: string[], sockets: number;
const HOST_ORIGIN = "http://127.0.0.1:5173";
const page = window as unknown as Page;
const network = page.happyDOM.settings.fetch;
const original = { interceptor: network.interceptor, address: window.location.href };

/** Keep each request that reaches the window of the host. */
function receive({ data }: MessageEvent<Request | null>): void {
  if (data?.type === "scpn:bridge:request") requests.push(data);
}
/** Count every connection this process opens; a hosted panel opens none. */
function socketOpened(): void { sockets += 1; }
/** Let every message sent so far arrive, and the panel follow it. */
async function delivered(after = 0): Promise<void> {
  await act(async () => { await new Promise((resolve) => { window.setTimeout(resolve, after); }); });
}

beforeEach(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  page.happyDOM.setURL(HOST_ORIGIN);
  document.documentElement.dataset.hostOrigin = HOST_ORIGIN;
  requests = []; departures = []; sockets = 0;
  frame = document.createElement("iframe"); document.body.append(frame);
  await page.happyDOM.waitUntilComplete();
  network.interceptor = {
    beforeAsyncRequest: ({ request }) => { departures.push(request.url); return Promise.resolve(); },
    beforeSyncRequest: ({ request }) => { departures.push(request.url); },
  };
  subscribe("net.client.socket", socketOpened);
  window.addEventListener("message", receive);
  host = document.createElement("div"); document.body.append(host); root = createRoot(host);
});

afterEach(async () => {
  await act(async () => { root?.unmount(); }); root = undefined;
  window.removeEventListener("message", receive);
  unsubscribe("net.client.socket", socketOpened);
  network.interceptor = original.interceptor;
  delete document.documentElement.dataset.hostOrigin;
  document.body.replaceChildren();
  page.happyDOM.setURL(original.address);
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  expect(departures).toEqual([]); expect(sockets).toBe(0);
  expect([sessionStorage.length, localStorage.length]).toEqual([0, 0]);
});

/** Mount the hosted panel, including React's double effect cycle. */
async function mount(): Promise<void> {
  await act(async () => { root?.render(<StrictMode><HostedStudioPanel /></StrictMode>); });
  await delivered();
  expect(requests.map((request) => request.capability)).toEqual(["federation:config", "federation:config"]);
  expect(new Set(requests.map((request) => request.id)).size).toBe(2);
}

/** Answer the last request as the host would. */
async function answer(result: unknown, ok: unknown = true): Promise<void> {
  const request = requests.at(-1);
  if (!request) throw new Error("Request missing");
  await act(async () => {
    window.dispatchEvent(new MessageEvent("message", { source: window, origin: HOST_ORIGIN,
      data: { type: "scpn:bridge:response", id: request.id, ok, result, error: "private host detail" } }));
  });
}

/** Press the one button of the panel. */
async function press(): Promise<void> {
  await act(async () => { host.querySelector("button")?.click(); });
  await delivered();
}

const own = { studio: "sc-neurocore", version: "3.16.0", era: "v2", evidenceTypes: ["studio.model-scan.v1"] };

it("is what a page shows that stands in another one", async () => {
  // Set by hand: the test's own window cannot stand in a frame. The built panel in a real one is in
  // e2e/module-federation-opaque.spec.ts.
  Object.defineProperty(window, "parent", { configurable: true, value: frame.contentWindow });
  try {
    await act(async () => { root?.render(<SnnStudioPanel />); });
    expect(host.querySelector("section")?.getAttribute("aria-label")).toBe("Hosted SC-NeuroCore Studio");
  } finally { Object.defineProperty(window, "parent", { configurable: true, value: window }); }
});

it("shows metadata while every workbench view remains unavailable, with no storage or sockets", async () => {
  await mount(); expect(host.textContent).toContain("Reading host catalogue"); await answer([own]);
  expect(host.querySelector("dl")?.textContent).toContain("sc-neurocoreVersion3.16.0Contract erav2");
  expect(host.textContent).toContain("studio.model-scan.v1");
  expect(host.querySelectorAll("li")).toHaveLength(25);
  for (const item of host.querySelectorAll("li")) expect(item.textContent).toContain("standalone workbench view not mounted here");
  expect(host.querySelector("button")?.textContent).toContain("Connect local runtime");
  expect(host.querySelector("input, select, textarea, canvas")).toBeNull();
});

it("renders catalogue strings as text and distinguishes absent evidence", async () => {
  await mount(); await answer([{ ...own, version: "<script>private</script>", evidenceTypes: [] }]);
  expect(host.textContent).toContain("<script>private</script>");
  expect(host.querySelector("script")).toBeNull(); expect(host.textContent).toContain("None declared");
});

it.each([null, {}, "catalogue", [null], [[]], [false], [{}],
  [{ ...own, studio: "" }], [{ ...own, studio: 1 }],
  [{ ...own, version: "" }], [{ ...own, version: null }],
  [{ ...own, era: "" }], [{ ...own, era: [] }],
  [{ ...own, evidenceTypes: null }], [{ ...own, evidenceTypes: [3] }],
].map((result) => ({ result })))("refuses malformed catalogue $result", async ({ result }) => {
  await mount(); await answer(result);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue response is invalid.");
});

it.each([[], [{ ...own, studio: "other" }], [own, own]].map((result) => ({ result })))("requires a unique own entry in $result", async ({ result }) => {
  await mount(); await answer(result);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue does not uniquely identify SC-NeuroCore.");
});

it.each([false, null, "true"])("hides host refusal detail when ok=%j and retries", async (ok) => {
  await mount(); await answer(null, ok);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue request was refused.");
  expect(host.textContent).not.toContain("private host detail");
  await press();
  expect(host.textContent).toContain("Reading host catalogue"); expect(requests).toHaveLength(3);
  await answer([own]); expect(host.querySelector("dl")).not.toBeNull();
});

it("ignores wrong source, origin, id, type, malformed messages and cancelled StrictMode answers", async () => {
  await mount(); const active = requests.at(-1); const old = requests[0];
  if (!active || !old || frame.contentWindow === null) throw new Error("Requests missing");
  const valid = { type: "scpn:bridge:response", id: active.id, ok: true, result: [own] };
  await act(async () => {
    window.dispatchEvent(new MessageEvent("message", { source: frame.contentWindow, origin: HOST_ORIGIN, data: valid }));
    window.dispatchEvent(new MessageEvent("message", { source: window, origin: "https://evil.example", data: valid }));
    for (const data of [null, [], { ...valid, type: "other" }, { ...valid, id: "wrong" }, { ...valid, id: old.id }]) {
      window.dispatchEvent(new MessageEvent("message", { source: window, origin: HOST_ORIGIN, data }));
    }
  });
  expect(host.textContent).toContain("Reading host catalogue");
  await answer([own]); expect(host.querySelector("dl")).not.toBeNull();
});

it("times out, ignores late answers and permits a fresh retry", async () => {
  const from = performance.now();
  await mount();
  while (host.querySelector('[role="alert"]') === null && performance.now() - from < hostTime(120_000)) await delivered(20);
  // The time that the panel gives the host, waited for in full.
  expect(performance.now() - from).toBeGreaterThan(4_900);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue request timed out.");
  await answer([own]); expect(host.querySelector("dl")).toBeNull();
  await press();
  await answer([own]); expect(host.querySelector("dl")).not.toBeNull();
});

it("cancels on unmount and discards late answers", async () => {
  await mount(); await act(async () => { root?.unmount(); }); root = undefined;
  await answer([own]); expect(host.childElementCount).toBe(0);
});

it("an already cancelled bridge caller sends nothing", async () => {
  const controller = new AbortController(); controller.abort();
  const again = requestHostFederation(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(requests).toEqual([]);
  expect(await again).toEqual(new HostCatalogueRefusal("Host catalogue request cancelled."));
});

it("reports a send failure with a fixed message and cleans up", async () => {
  // Another page has taken the place of the host, so the browser refuses to deliver to it.
  document.documentElement.dataset.hostOrigin = "https://host-of-before.example";
  await act(async () => { root?.render(<HostedStudioPanel />); });
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue request could not be sent.");
});

it("hides unexpected browser identity failures without sending requests or leaving timers", async () => {
  // Taken away by hand: a browser gives this function to a secure page alone, and this DOM to every
  // page. The built panel in a page that is not secure is in e2e/module-federation-opaque.spec.ts.
  Object.defineProperty(crypto, "randomUUID", { configurable: true, value: undefined });
  try { await act(async () => { root?.render(<HostedStudioPanel />); }); }
  finally { Reflect.deleteProperty(crypto, "randomUUID"); }
  expect(crypto.randomUUID()).toMatch(/^[0-9a-f-]{36}$/);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Host catalogue is unavailable.");
  expect(host.textContent).not.toContain("randomUUID");
  await delivered();
  expect(requests).toEqual([]);
});

it("connects explicitly from catalogue metadata to the actual hosted scientific workspace", async () => {
  await mount(); await answer([own]);
  await press();
  expect(requests.at(-1)?.capability).toBe("custom:sc-neurocore:api");
  expect(host.textContent).toContain("local runtime connection requested");
  await answer({ protocol: "sc-neurocore.host-api.v1", operations: ["simulate"] });
  expect(host.querySelector('[aria-label="Local scientific workspace"]')).not.toBeNull();
  expect(host.querySelector("textarea")).not.toBeNull();
  expect(host.querySelector("canvas")).toBeNull();
  expect(host.textContent).toContain("1 available actions");
});

it("does not restore catalogue state if unmounted immediately after its real message response", async () => {
  await mount(); const request = requests.at(-1); if (request === undefined) throw new Error("Missing catalogue request");
  await act(async () => {
    window.dispatchEvent(new MessageEvent("message", { source: window, origin: HOST_ORIGIN,
      data: { type: "scpn:bridge:response", id: request.id, ok: true, result: [own] } }));
    root?.unmount(); root = undefined;
  });
  expect(host.childElementCount).toBe(0);
});
