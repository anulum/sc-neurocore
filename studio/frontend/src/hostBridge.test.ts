// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the request of a hosted panel for the catalogue of its host

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterEach, beforeEach, expect, it } from "vitest";

import { HostCatalogueRefusal, requestHostFederation, type HostedStudio } from "./hostBridge";

/*
 * The page is a top-level window, so the parent it writes to is itself, and the request crosses
 * this DOM's real postMessage, which checks the origin it is meant for. The host is the SCPN
 * Studio Hub of another repository, neither in this checkout nor in its CI. Its answers are
 * message events by the contract in docs/guides/studio.md; e2e/module-federation-opaque.spec.ts
 * has a page of another origin answer a sandboxed frame in Chromium.
 */
const HOST = "https://hub.anulum.li";
const page = window as unknown as Window;
const before = window.location.href;
const own: HostedStudio = { studio: "sc-neurocore", version: "4.2.0", era: "v2", evidenceTypes: ["studio.model-scan.v1"] };
const forged: HostedStudio = { ...own, version: "0.0.0" };
let received: { id: string; type: string; capability: string; payload: null }[];
let controller: AbortController;

/** Keep each request that reaches the window of the host. */
function receive({ data }: MessageEvent<typeof received[number]>): void {
  if (data.type === "scpn:bridge:request") received.push(data);
}
/** Let every message sent so far arrive. */
async function delivered(): Promise<void> { await new Promise((resolve) => { window.setTimeout(resolve, 0); }); }
/** Answer the request as a page at this origin would. */
function answer(origin: string, result: HostedStudio[]): void {
  window.dispatchEvent(new MessageEvent("message", {
    source: window, origin, data: { type: "scpn:bridge:response", id: received[0]?.id, ok: true, result },
  }));
}

beforeEach(() => {
  page.happyDOM.setURL(`${HOST}/studios`);
  received = [];
  controller = new AbortController();
  window.addEventListener("message", receive);
});
afterEach(() => {
  controller.abort();
  window.removeEventListener("message", receive);
  delete document.documentElement.dataset.hostOrigin;
  page.happyDOM.setURL(before);
});

it("reaches the host at the origin the page names, whose answer alone counts", async () => {
  document.documentElement.dataset.hostOrigin = HOST;
  const pending = requestHostFederation(controller.signal);
  await delivered();
  expect(received).toEqual([{ type: "scpn:bridge:request", id: expect.stringMatching(/^[0-9a-f-]{36}$/) as string, capability: "federation:config", payload: null }]);
  answer("https://evil.example", [forged]);
  answer("null", [forged]);
  answer(HOST, [own]);
  expect(await pending).toEqual([own]);
});

it("is given to nobody when another origin has taken the place of the host", async () => {
  document.documentElement.dataset.hostOrigin = "https://hub-of-before.example";
  const refusal = requestHostFederation(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(received).toEqual([]);
  expect(await refusal).toEqual(new HostCatalogueRefusal("Host catalogue request could not be sent."));
});

it("is not sent at all while the origin of the host is unknown", async () => {
  page.happyDOM.setURL("about:blank");
  document.documentElement.dataset.hostOrigin = "*";
  const refusal = requestHostFederation(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(received).toEqual([]);
  expect(await refusal).toEqual(new HostCatalogueRefusal("Host catalogue origin is unavailable."));
});
