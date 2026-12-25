// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the progress socket against the live service
// @vitest-environment node

import { randomUUID } from "node:crypto";

import { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { setStudioAuthToken } from "./http";
import { connectProgress } from "./progressApi";
import type { ProgressMessage } from "./types";

/** The largest seed there is. A number of the page's own kind cannot hold it. */
const SEED = 9223372036854775807n;
const REQUEST = { model_name: "HuberBraunNeuron", params: {}, duration: 2, seed: SEED };
/**
 * Two sockets that a page may have. The DOM library's names the page it belongs to, as a browser's does
 * and the service asks for; Node's reports a failure as a browser does, with an error and then the end.
 */
const nodeSocket = globalThis.WebSocket;
let server: CandidateTestServer | undefined;
let token = "";
let page: Window | undefined;

/**
 * Open a page: its address and its socket.
 *
 * @param address - The address.
 * @param socket - The page's kind of socket, the DOM library's own unless given.
 */
function openPage(address: string, socket?: typeof globalThis.WebSocket): void {
  page = new Window({ url: address });
  Object.defineProperty(globalThis, "window", { configurable: true, value: page });
  Object.defineProperty(globalThis, "WebSocket", { configurable: true, writable: true, value: socket ?? page.WebSocket });
}

/**
 * Run an operation and keep what the page is told of it.
 *
 * @param op - The operation.
 * @param config - Its configuration.
 * @returns The socket, and the messages so far.
 */
function follow(op: string, config: Record<string, unknown>): { socket: WebSocket; told: ProgressMessage[] } {
  const told: ProgressMessage[] = [];
  return { socket: connectProgress(op, config, (message) => { told.push(message); }), told };
}

const last = (told: ProgressMessage[]) => () => told.at(-1)?.type;

beforeAll(async () => {
  const password = randomUUID();
  server = await startCandidateTestServer(password);
  const answer = await fetch(`${server.origin}/api/studio/auth/login`, {
    method: "POST", headers: { "Content-Type": "application/json", "sec-fetch-site": "same-origin" },
    body: JSON.stringify({ username: "alice", password }),
  });
  token = ((await answer.json()) as { access_token: string }).access_token;
}, 90_000);

afterEach(async () => {
  setStudioAuthToken(null);
  await page?.happyDOM.close();
  Reflect.deleteProperty(globalThis, "window");
  Object.defineProperty(globalThis, "WebSocket", { configurable: true, writable: true, value: nodeSocket });
});

afterAll(async () => { await server?.stop(); });

describe("the progress socket", () => {
  it("carries the person's token and an exact seed there and back, and passes over a frame that is no JSON", async () => {
    if (server === undefined) throw new Error("The service did not start.");
    openPage(server.origin);
    setStudioAuthToken(token);
    const { socket, told } = follow("characterize", REQUEST);
    expect(socket.url).toBe(`${server.origin.replace("http", "ws")}/ws/progress`);
    await expect.poll(() => told.length, { timeout: 60_000, interval: 10 }).toBeGreaterThan(0);
    // The service names the way that the token came, and never the token.
    expect(socket.protocol).toBe("studio-auth");
    // The service sends no such frame; one that a gateway has damaged is an event like any other.
    const before = told.length;
    if (page === undefined) throw new Error("There is no page.");
    const damaged = new page.MessageEvent("message", { data: "{" });
    (socket as unknown as InstanceType<Window["WebSocket"]>).dispatchEvent(damaged);
    expect(told).toHaveLength(before);
    await expect.poll(last(told), { timeout: 60_000, interval: 10 }).toBe("complete");
    expect(told.at(-1)).toMatchObject({ type: "complete", result: { randomness: { seed: SEED } } });
    expect(new Set(told.map(({ type }) => type))).toEqual(new Set(["progress", "complete"]));
  }, 90_000);

  it("reports the service's refusal of a person who is not signed in as an error message", async () => {
    if (server === undefined) throw new Error("The service did not start.");
    openPage(server.origin, nodeSocket);
    const { told } = follow("characterize", REQUEST);
    await expect.poll(() => told, { timeout: 30_000, interval: 10 }).toEqual([{ type: "error", msg: "WebSocket connection failed" }]);
  }, 60_000);

  it("is a secure one on a secure page, and reports that nobody answers there", async () => {
    if (server === undefined) throw new Error("The service did not start.");
    openPage(server.origin.replace("http", "https"), nodeSocket);
    const { socket, told } = follow("characterize", REQUEST);
    expect(socket.url).toBe(`${server.origin.replace("http", "wss")}/ws/progress`);
    await expect.poll(() => told, { timeout: 30_000, interval: 10 }).toEqual([{ type: "error", msg: "WebSocket connection failed" }]);
  }, 60_000);

  it("is not opened when a seed cannot be written exactly", () => {
    if (server === undefined) throw new Error("The service did not start.");
    openPage(server.origin);
    // An older browser cannot write such a number; every runtime of the tests can, and the first case here uses that.
    // Without a socket on the page, an attempt to open one would fail with another error.
    const writes = Object.getOwnPropertyDescriptor(JSON, "rawJSON");
    if (writes === undefined) throw new Error("This runtime cannot write exact numbers.");
    Reflect.deleteProperty(globalThis, "WebSocket");
    Reflect.deleteProperty(JSON, "rawJSON");
    try {
      expect(() => follow("characterize", REQUEST)).toThrow("cannot write large Studio seeds");
      expect(() => follow("characterize", { ...REQUEST, seed: 7 })).toThrow("WebSocket is not defined");
    } finally { Object.defineProperty(JSON, "rawJSON", writes); }
  });
});
