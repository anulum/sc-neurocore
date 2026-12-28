// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the running service can do with a model on the way to silicon

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { spawnSync } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:net";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModelCapabilities } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { failureText } from "../failureText";
import ModelCapabilitiesStrip from "./ModelCapabilities";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
let server: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
/** What to wait for before a request leaves, or before its answer reaches the page; nothing is changed. */
const before = new Map<string, Promise<void>>(), after = new Map<string, Promise<void>>();
/** The models whose answers have arrived, held or not. */
const arrived: string[] = [];
/** Let through what is held; also after a case that failed before it did. */
const releases: (() => void)[] = [];
let host: HTMLElement;
let root: Root;

/** The models of the cases: one that goes the whole way, and one whose way ends after the first step. */
const WHOLE = "LapicqueNeuron", FIRST = "HodgkinHuxleyNeuron";
/** The targets this host can route: the service offers a target only where its tool is installed. */
const ROUTED = ["ice40", "ecp5"].filter((target) => spawnSync(`nextpnr-${target}`, ["--version"]).status === 0);
const WHOLE_ROWS = [
  "✓ compile — map · Q8.8, Q16.16",
  "✓ co-simulate — map Q8.8, map Q16.16",
  "✓ synthesise — ice40, ecp5, gowin, xilinx",
  `✓ place & route — ${ROUTED.join(", ")}`,
  expect.stringMatching(/^✗ formal — not available: the Studio has no route that runs a formal job; .+ \(catalogue job sc_\w+: .+ to depth [0-9]+\)$/),
];
const FIRST_ROWS = [
  "✓ compile — rk4 · Q16.16",
  "✗ co-simulate — not available: no bit-true C kernel mirrors this model's RTL for any offered integrator",
  "✗ synthesise — not available: synthesis runs only on RTL whose co-simulation was bit-exact",
  "✗ place & route — not available: place and route follows synthesis",
  expect.stringMatching(/^✗ formal — not available: the Studio has no route that runs a formal job; /),
];

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const model = (url: string) => new URL(url).pathname.split("/").at(-2) ?? "";
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => { await before.get(model(request.url)); return undefined; },
    afterAsyncResponse: async ({ request }) => {
      const asked = model(request.url);
      arrived.push(asked);
      await after.get(asked);
      return undefined;
    },
  };
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
});

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  before.clear();
  after.clear();
  for (const release of releases.splice(0)) release();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  arrived.length = 0;
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** Show the strip for a model. */
const show = (model: string) => { act(() => { root.render(<ModelCapabilitiesStrip modelName={model} />); }); };
/** Let every request that is under way come to its end. */
const answered = () => act(async () => { await dom.happyDOM.waitUntilComplete(); });
/** The rows as they read. */
const rows = () => [...host.querySelectorAll("li")].map(({ textContent }) => textContent);

/**
 * Hold back the requests of a model, or their answers.
 *
 * @param at - Where they are held.
 * @param model - The model.
 * @returns Lets them through.
 */
function hold(at: Map<string, Promise<void>>, model: string): () => void {
  let release!: () => void;
  at.set(model, new Promise((resolve) => { release = resolve; }));
  releases.push(release);
  return release;
}

describe("ModelCapabilitiesStrip", () => {
  it("shows nothing until the service has answered, then each step with what it runs or why it does not", async () => {
    show(WHOLE);
    expect(host.innerHTML).toBe("");
    await answered();
    expect(host.querySelector("ul")?.getAttribute("aria-label")).toBe("Silicon operations for this model");
    expect(rows()).toEqual(WHOLE_ROWS);
    // The sign before a row is for the eye alone: the words say the same.
    expect([...host.querySelectorAll("li")].map((row) => row.firstElementChild?.getAttribute("aria-hidden"))).toEqual(Array(5).fill("true"));
    // The rows of one model do not stand beside the next one.
    show(FIRST);
    expect(host.innerHTML).toBe("");
    await answered();
    expect(rows()).toEqual(FIRST_ROWS);
  });

  it("says why there are no rows when the service cannot be asked, and takes it back for the next model", async () => {
    dom.happyDOM.setURL(gone);
    const reason = await fetchModelCapabilities(WHOLE).then(() => "", failureText);
    expect(reason).not.toBe("");
    show(WHOLE);
    await answered();
    expect(host.querySelector('[role="alert"]')?.textContent)
      .toBe(`The silicon operations for this model could not be loaded. Reason: ${reason}`);
    const release = hold(after, FIRST);
    dom.happyDOM.setURL(server?.origin ?? "");
    show(FIRST);
    expect(host.innerHTML).toBe("");
    release();
    await answered();
    expect(rows()).toEqual(FIRST_ROWS);
  });

  it("leaves out the late answer for a model that is not chosen any more", async () => {
    const release = hold(after, WHOLE), next = hold(after, FIRST);
    show(WHOLE);
    show(FIRST);
    await expect.poll(() => arrived).toContain(WHOLE);
    release();
    // What is asked only now is answered later than what was let through.
    await act(async () => { await fetchModelCapabilities(WHOLE); });
    expect(host.innerHTML).toBe("");
    next();
    await answered();
    expect(rows()).toEqual(FIRST_ROWS);
  });

  it("keeps the rows when the question about an earlier model fails late", async () => {
    const release = hold(before, WHOLE);
    dom.happyDOM.setURL(gone);
    show(WHOLE);
    dom.happyDOM.setURL(server?.origin ?? "");
    show(FIRST);
    await expect.poll(async () => { await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); }); return rows().length; }).toBe(5);
    release();
    await answered();
    expect(rows()).toEqual(FIRST_ROWS);
    expect(host.querySelector('[role="alert"]')).toBeNull();
  });
});
