// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a request to the host leaves nothing running once it is over

// @vitest-environment happy-dom

import { createHook } from "node:async_hooks";

import type { Window } from "happy-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { describeHost } from "./hostApi";
import { HOST_API_PROTOCOL } from "./hostApiTypes";
import { requestHostFederation } from "./hostBridge";

const HOST = "https://hub.anulum.li";
const page = window as unknown as Window;
const before = window.location.href;
let controller: AbortController;
let request: string | null;
/** The timers that a request started and that still run, as Node.js keeps account of them. */
const running = new Set<number>();
let starting = false;
const account = createHook({
  init: (id, type) => { if (starting && type === "Timeout") running.add(id); },
  destroy: (id) => { running.delete(id); },
});

/** Keep the number of the request that reaches the window of the host. */
function receive({ data }: MessageEvent<{ type: string; id: string }>): void {
  if (data.type === "scpn:bridge:request") request = data.id;
}
/**
 * Let every message sent so far arrive, and Node.js close its account of the timers that ended: it does
 * so in the turn after them, before the callbacks of `setImmediate`.
 */
async function delivered(): Promise<void> {
  await new Promise((resolve) => { window.setTimeout(resolve, 10); });
  await new Promise((resolve) => { setImmediate(resolve); });
  await new Promise((resolve) => { setImmediate(resolve); });
}

beforeEach(() => {
  page.happyDOM.setURL(`${HOST}/studios`);
  document.documentElement.dataset.hostOrigin = HOST;
  controller = new AbortController();
  request = null;
  running.clear();
  window.addEventListener("message", receive);
  account.enable();
});
afterEach(() => {
  account.disable();
  controller.abort();
  window.removeEventListener("message", receive);
  delete document.documentElement.dataset.hostOrigin;
  page.happyDOM.setURL(before);
});

describe.each([
  ["for the catalogue", requestHostFederation, []],
  ["for the local runtime", describeHost, { protocol: HOST_API_PROTOCOL, operations: [] }],
] as const)("a request %s", (_what, ask, result) => {
  /** Ask the host, and tell in the end whether it answered. */
  function start(): Promise<string> {
    starting = true;
    try { return ask(controller.signal).then(() => "answered", () => "refused"); }
    finally { starting = false; }
  }
  /** Answer the request as the host would. */
  function answer(ok: boolean): void {
    window.dispatchEvent(new MessageEvent("message", {
      source: window, origin: HOST, data: { type: "scpn:bridge:response", id: request, ok, result },
    }));
  }

  /** Send one more message, and tell how often the page looked at its type. */
  function looks(): number {
    let count = 0;
    window.dispatchEvent(new MessageEvent("message", {
      source: window, origin: HOST, data: { get type() { count += 1; return "of another matter"; } },
    }));
    return count;
  }
  /** What the listener of this test looks at itself. */
  const own = 1;

  it.each([
    ["is answered", "answered", () => { answer(true); }],
    ["is refused", "refused", () => { answer(false); }],
    ["is cancelled", "refused", () => { controller.abort(); }],
  ])("runs one timer and reads messages until it %s, and neither after that", async (_how, end, finish) => {
    const over = start();
    await delivered();
    expect(request).not.toBeNull();
    expect([running.size, looks()]).toEqual([1, own + 1]);
    finish();
    expect(await over).toBe(end);
    await delivered();
    expect([running.size, looks()]).toEqual([0, own]);
  });

  it("keeps neither when it could not be sent", async () => {
    document.documentElement.dataset.hostOrigin = "https://host-of-before.example";
    expect(await start()).toBe("refused");
    await delivered();
    expect([request, running.size, looks()]).toEqual([null, 0, own]);
  });
});
