// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Characterisation over the live service's progress socket, and over HTTP when the socket fails

// @vitest-environment node

import { createServer, request as httpRequest, type IncomingHttpHeaders, type Server } from "node:http";
import { connect } from "node:net";
import type { Duplex } from "node:stream";

import { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { connectProgress, type ProgressMessage } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "./studio";
import { PROGRESS_OPEN_TIMEOUT_MS } from "./studioCharacterize";

const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** Opcodes for the start of a text message and a close frame. */
const TEXT_FRAME = 1;
const CLOSE_FRAME = 8;
/** The service's last frame: it ends the socket itself after a result, in good order (1000). */
const GOODBYE = Buffer.from([0x88, 2, 0x03, 0xe8]);
/** A service's frame that closes the socket in good order, since it is going away (1001). */
const GOING_AWAY = Buffer.from([0x88, 2, 0x03, 0xe9]);
/** Where Node's own fetch looks for the address that relative requests belong to. */
const PAGE_ADDRESS = Symbol.for("undici.globalOrigin.1");

let server: CandidateTestServer | undefined;
let relay: Server | undefined;
/** The page: the DOM library's own window, at the relay's address. */
let shown: Window | undefined;

/** What the relay between the page and the live service does with the next run. */
interface Conditions {
  /** Passed on; refused; held until released; once a run was submitted: closed in good order, cut, or answered with bytes that are no frame. */
  socket: "passed" | "refused" | "held" | "closed" | "cut" | "garbled";
  /** Whether the service's frames wait until released. */
  frames: "passed" | "held";
  /** Whether the service's own end of the socket waits until released. */
  goodbye: "passed" | "held";
  /** The HTTP answer: the service's own, the same held until released, an empty object, none, or none once released. */
  answer: "passed" | "held" | "empty" | "none" | "lost";
}
const usual: Conditions = { socket: "passed", frames: "passed", goodbye: "passed", answer: "passed" };
let conditions = { ...usual };
/** What the relay saw: sockets asked for, runs submitted over one, signs of life, sockets the page let go of or that ended, and runs asked for over HTTP. */
const nothingSeen = () => ({ sockets: 0, submitted: 0, alive: 0, letGo: 0, ended: 0, http: 0 });
/** Each case counts for itself: a socket of an earlier case may end only now. */
let seen = nothingSeen();
/** Lets go of whatever the relay holds. */
const held: (() => void)[] = [];
const release = () => { for (const go of held.splice(0)) go(); };

/**
 * Observe complete client messages, even when TCP splits a frame or delivers several at once.
 * The relay only reads the headers (RFC 6455 sections 5.2 and 5.4). No payload is unmasked.
 *
 * @param counted - Traffic for the run that opened this connection.
 * @returns A reader for successive bytes of this socket only.
 */
function observeClient(counted: ReturnType<typeof nothingSeen>): (bytes: Buffer) => void {
  let pending: Buffer = Buffer.alloc(0);
  let text = false;
  return (bytes) => {
    pending = pending.length === 0 ? bytes : Buffer.concat([pending, bytes]);
    while (pending.length >= 2) {
      const first = pending.readUInt8(0);
      const second = pending.readUInt8(1);
      const length = second & 0x7f;
      const extended = length === 126 ? 2 : length === 127 ? 8 : 0;
      // The page is the client, so its payload starts after a four-byte mask.
      const header = 2 + extended + 4;
      if (pending.length < header) return;
      let payload = length;
      if (length === 126) payload = pending.readUInt16BE(2);
      if (length === 127) payload = Number(pending.readBigUInt64BE(2));
      if (pending.length < header + payload) return;
      pending = pending.subarray(header + payload);

      const kind = first & 0x0f;
      if (kind === CLOSE_FRAME) counted.letGo += 1;
      // A control frame between fragments does not finish the message.
      if (kind >= CLOSE_FRAME) continue;
      if (kind !== 0) text = kind === TEXT_FRAME;
      if (text && (first & 0x80) !== 0) {
        counted.submitted += 1;
        text = false;
      }
    }
  };
}

/**
 * Pass a progress socket on to the live service, as the browser would have asked for it.
 *
 * @param head - The request line and headers.
 * @param client - The page's end.
 * @param port - The service's port.
 */
function passSocket(head: string, client: Duplex, port: number): void {
  const service = connect(port, "127.0.0.1");
  service.write(head);
  const counted = seen;
  const observe = observeClient(counted);
  client.on("data", (bytes: Buffer) => {
    const before = counted.submitted;
    observe(bytes);
    if (counted.submitted !== before) {
      if (conditions.socket === "closed") { client.end(GOING_AWAY); service.destroy(); return; }
      if (conditions.socket === "cut") { client.destroy(); service.destroy(); return; }
      if (conditions.socket === "garbled") { client.write(Buffer.alloc(8, 0xff)); service.destroy(); return; }
    }
    service.write(bytes);
  });
  const waiting: Buffer[] = [];
  let answered = false, holding = false, parting = false;
  service.on("data", (bytes: Buffer) => {
    if (bytes.includes('"heartbeat"')) counted.alive += 1;
    // The first bytes accept the socket; the frames of the run come after them.
    if (answered && conditions.frames === "held" && !holding) {
      holding = true;
      held.push(() => { holding = false; conditions.frames = "passed"; for (const each of waiting.splice(0)) client.write(each); });
    }
    answered = true;
    if (conditions.goodbye === "held" && bytes.subarray(-GOODBYE.length).equals(GOODBYE)) {
      parting = true;
      held.push(() => { client.write(GOODBYE); });
      client.write(bytes.subarray(0, -GOODBYE.length));
    } else if (holding) waiting.push(bytes); else client.write(bytes);
  });
  service.on("end", () => { if (holding || parting) held.push(() => { client.end(); }); else client.end(); });
  service.on("error", () => { client.destroy(); });
  client.on("end", () => { service.end(); });
}

beforeAll(async () => {
  const live = await startCandidateTestServer();
  server = live;
  const target = new URL(live.origin);
  const listening = createServer((incoming, outgoing) => {
    const run = incoming.url === "/api/characterize";
    if (run) seen.http += 1;
    if (run && conditions.answer === "empty") { outgoing.writeHead(200, { "Content-Type": "application/json" }); outgoing.end("{}"); return; }
    if (run && conditions.answer === "none") { outgoing.destroy(); return; }
    if (run && conditions.answer === "lost") { held.push(() => { outgoing.destroy(); }); return; }
    const forwarded = httpRequest({
      host: target.hostname, port: target.port, path: incoming.url, method: incoming.method,
      headers: { ...incoming.headers, host: target.host, origin: live.origin, "sec-fetch-site": "same-origin" },
    }, (answer) => {
      const pass = () => { outgoing.writeHead(answer.statusCode ?? 502, answer.headers); answer.pipe(outgoing); };
      if (run && conditions.answer === "held") held.push(pass); else pass();
    });
    forwarded.on("error", () => { outgoing.destroy(); });
    incoming.pipe(forwarded);
  });
  listening.on("upgrade", (incoming, client) => {
    const counted = seen;
    counted.sockets += 1;
    client.on("error", () => undefined);
    client.on("close", () => { counted.ended += 1; });
    client.on("end", () => { client.end(); });
    if (conditions.socket === "refused") { client.destroy(); return; }
    // Without the offer to compress, the service's frames can be read on their way.
    const headers: IncomingHttpHeaders = { ...incoming.headers, host: target.host, origin: live.origin };
    delete headers["sec-websocket-extensions"];
    const head = [`GET ${incoming.url ?? "/"} HTTP/1.1`, ...Object.entries(headers).map(([name, value]) => `${name}: ${String(value)}`), "", ""].join("\r\n");
    const pass = () => { if (!client.destroyed) passSocket(head, client, Number(target.port)); };
    if (conditions.socket === "held") held.push(pass); else pass();
  });
  relay = listening;
  await new Promise<void>((resolve) => { listening.listen(0, "127.0.0.1", resolve); });
  const address = listening.address();
  if (address === null || typeof address === "string") throw new Error("The relay has no port.");
  const page = `http://127.0.0.1:${String(address.port)}`;
  // The page's window is the DOM library's own; the socket, the requests and their answers are Node's.
  // Node's socket reports a failure as a browser does, with an error and then its end; the DOM library reports the end alone.
  shown = new Window({ url: page });
  vi.stubGlobal("window", shown);
  Object.defineProperty(globalThis, PAGE_ADDRESS, { configurable: true, value: new URL(page) });
});

beforeEach(() => {
  conditions = { ...usual };
  seen = nothingSeen();
  useStudioStore.setState({
    sourceMode: "model", selectedModelName: "IntegerQIFNeuron", modelParams: { a: 1 }, current: 100, dt: 1, duration: 32,
  });
});

afterEach(async () => {
  release();
  await ended();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  vi.unstubAllGlobals();
  Reflect.deleteProperty(globalThis, PAGE_ADDRESS);
  await shown?.happyDOM.close();
  relay?.closeAllConnections();
  await new Promise((resolve) => { if (relay === undefined) resolve(undefined); else relay.close(resolve); });
  await server?.stop();
});

/** Wait until the run on screen has ended. */
const ended = () => expect.poll(() => get().isSimulating, { interval: 10 }).toBe(false);

/**
 * Characterise the model and wait for the result.
 *
 * @returns The result on screen.
 */
async function characterised() {
  get().runCharacterize();
  await ended();
  const { charResult, error } = get();
  if (charResult === null) throw new Error(`No characterisation: ${String(error)}`);
  return charResult;
}

/**
 * Do something the moment the progress on screen fulfils a condition, before the next frame is read.
 *
 * @param when - The condition on the percentage shown.
 * @param act - What to do, once.
 * @returns Stops watching.
 */
function atProgress(when: (percent: number) => boolean, act: () => void): () => void {
  let acted = false;
  return useStudioStore.subscribe((state) => {
    if (acted || !state.isSimulating || !when(state.progressPct)) return;
    acted = true;
    act();
  });
}

const otherSource = () => { useStudioStore.setState({ sourceMode: "ode" }); };
const nothingShown = { charResult: null, error: null, isSimulating: false, progressMsg: "", progressPct: 0 };

describe("over the progress socket", () => {
  it("distinguishes two submissions on one socket from the single operation the service runs", async () => {
    const config = { model_name: "HuberBraunNeuron", params: {}, duration: 2, seed: 7 };
    const messages: ProgressMessage[] = [];
    const socket = connectProgress("characterize", config, (message) => { messages.push(message); });
    socket.addEventListener("open", () => {
      const second = { ...config, seed: 8, current: 1, dt: 0.1, protocol: "constant", trial: "replay" };
      socket.send(JSON.stringify({ op: "characterize", config: second }));
    }, { once: true });
    await expect.poll(() => socket.readyState).toBe(WebSocket.CLOSED);
    expect(messages.filter(({ type }) => type === "complete")).toMatchObject([
      { result: { randomness: { seed: 7 } } },
    ]);
    expect(messages.some(({ type }) => type === "error")).toBe(false);
    expect(seen).toMatchObject({ sockets: 1, submitted: 2, http: 0 });
  });

  it("publishes the result, withdraws it from the experiment on a rerun and keeps it when the service refuses that", async () => {
    const result = await characterised();
    expect(result.fi_curve.currents.length).toBeGreaterThan(1);
    expect(seen).toMatchObject({ sockets: 1, submitted: 1, http: 0 });
    expect(get()).toMatchObject({ error: null });
    expect(get().analysisExperimentKey).not.toBeNull();

    useStudioStore.setState({ duration: 1e9 });
    get().runCharacterize();
    expect(get()).toMatchObject({ isSimulating: true, analysisExperimentKey: null });
    await ended();
    expect(get().error).toMatch(/\S/);
    expect(get().charResult).toBe(result);
    expect(get().analysisExperimentKey).toBeNull();
    expect(seen).toMatchObject({ submitted: 2, http: 0 });
  });

  it("drops the progress of a run whose source was changed meanwhile", async () => {
    const stop = atProgress((percent) => percent > 0, otherSource);
    get().runCharacterize();
    await ended();
    stop();
    expect(get()).toMatchObject(nothingShown);
    expect(seen).toMatchObject({ submitted: 1, http: 0 });
  });

  it("drops the result of a run whose source was changed right before it arrived", async () => {
    let last = 0;
    const watch = useStudioStore.subscribe((state) => { if (state.isSimulating) last = Math.max(last, state.progressPct); });
    await characterised();
    watch();
    expect(last).toBeGreaterThan(0);
    useStudioStore.setState({ charResult: null });
    const stop = atProgress((percent) => percent === last, otherSource);
    get().runCharacterize();
    await ended();
    stop();
    expect(get()).toMatchObject(nothingShown);
    expect(seen).toMatchObject({ submitted: 2, http: 0 });
  });

  it("drops the service's refusal of a run whose source was changed meanwhile", async () => {
    useStudioStore.setState({ duration: 1e9 });
    get().runCharacterize();
    otherSource();
    await ended();
    expect(get()).toMatchObject(nothingShown);
  });

  it("names the value that the service refuses and the reason", async () => {
    const refusalOf = async (change: Partial<ReturnType<typeof get>>) => {
      useStudioStore.setState(change);
      get().runCharacterize();
      await ended();
      return get().error;
    };
    expect(await refusalOf({ modelParams: { a: 1, nonsense: 2 } })).toBe("params.nonsense: unknown parameter");
    expect(await refusalOf({ modelParams: { a: 1 }, duration: -1 })).toBe("duration: Input should be greater than 0");
    expect(seen).toMatchObject({ submitted: 2, http: 0 });
  });

  it("names an input that is no number, before a run and in the middle of one", async () => {
    useStudioStore.setState({ dt: Number.NaN });
    expect(() => { get().runCharacterize(); }).not.toThrow();
    expect(get().error).toContain("NaN");
    expect(get().isSimulating).toBe(false);
    expect(seen.sockets).toBe(0);

    useStudioStore.setState({ dt: 1 });
    const stop = atProgress((percent) => percent > 0, () => { useStudioStore.setState({ dt: Number.NaN }); });
    get().runCharacterize();
    await ended();
    stop();
    expect(get().error).toContain("NaN");
    expect(get()).toMatchObject({ charResult: null, analysisExperimentKey: null });
  });

  it("gives a reader who turns to the equations their run, and no characterisation", async () => {
    useStudioStore.setState({ equations: ["dv/dt = -v"], duration: 32 });
    const stop = atProgress((percent) => percent > 0, () => { get().setSourceMode("ode"); });
    get().runCharacterize();
    await expect.poll(() => get().result, { interval: 10 }).not.toBeNull();
    stop();
    expect(get()).toMatchObject({ sourceMode: "ode", charResult: null, analysisExperimentKey: null, error: null });
  });

  it("goes on through the service's signs of life in a long step", async () => {
    // Each run of this model takes seconds; the service speaks up after one without progress.
    useStudioStore.setState({ selectedModelName: "TraubMilesNeuron", modelParams: {}, current: 1, dt: 0.01, duration: 200 });
    get().runCharacterize();
    await expect.poll(() => seen.alive, { interval: 10 }).toBeGreaterThan(0);
    const { progressMsg } = get();
    await expect.poll(() => get().progressMsg, { interval: 10 }).not.toBe(progressMsg);
    expect(get()).toMatchObject({ isSimulating: true, error: null });
    otherSource();
  });

  it("stays with a socket that opened in time, however long the run takes", async () => {
    conditions.frames = "held";
    get().runCharacterize();
    await expect.poll(() => seen.submitted, { interval: 10 }).toBe(1);
    await new Promise((resolve) => { setTimeout(resolve, PROGRESS_OPEN_TIMEOUT_MS + 500); });
    expect(get().isSimulating).toBe(true);
    expect(seen.http).toBe(0);
    release();
    await ended();
    expect(get().charResult).not.toBeNull();
    expect(seen).toMatchObject({ sockets: 1, submitted: 1, http: 0 });
  });

  it("lets go of the socket itself once it has the result, or the source was changed", async () => {
    // The service ends the socket too; its end is held back, so that only the page's own can be seen.
    conditions.goodbye = "held";
    await characterised();
    await expect.poll(() => seen.letGo, { interval: 10 }).toBe(1);
    expect(held).not.toHaveLength(0);
    release();

    seen = nothingSeen();
    const stop = atProgress((percent) => percent > 0, otherSource);
    get().runCharacterize();
    await ended();
    stop();
    await expect.poll(() => seen.letGo, { interval: 10 }).toBe(1);
  });

  it("leaves a result alone when its socket ends afterwards", async () => {
    await characterised();
    const completed = get();
    await expect.poll(() => seen.ended, { interval: 10 }).toBe(1);
    // The page has heard of the end as well once a question asked after it is answered.
    await (await fetch("/api/health")).text();
    await new Promise((resolve) => { setTimeout(resolve, 50); });
    expect(get()).toBe(completed);
    expect(seen.http).toBe(0);
  });
});

describe("a socket lost after the run was submitted", () => {
  it.each(["closed", "cut", "garbled"] as const)("asks for a new start instead of running twice: %s", async (socket) => {
    conditions.socket = socket;
    get().runCharacterize();
    await ended();
    expect(get().error).toMatch(/connection lost.*Characterize/);
    expect(get()).toMatchObject({ analysisExperimentKey: null, charResult: null });
    expect(seen).toMatchObject({ sockets: 1, submitted: 1, http: 0 });

    conditions.socket = "passed";
    await characterised();
    expect(get().error).toBeNull();
    expect(seen).toMatchObject({ sockets: 2, submitted: 2, http: 0 });
  });
});

describe("over HTTP", () => {
  it("runs once when the socket is refused", async () => {
    conditions.socket = "refused";
    await characterised();
    expect(get().error).toBeNull();
    expect(get().analysisExperimentKey).not.toBeNull();
    expect(seen).toMatchObject({ sockets: 1, submitted: 0, http: 1 });
  });

  it("runs when the socket has not opened in time, and lets go of that socket", async () => {
    Object.assign(conditions, { socket: "held", answer: "held" });
    const started = performance.now();
    get().runCharacterize();
    await expect.poll(() => seen.http, { interval: 10 }).toBe(1);
    // A timer may fire a moment before its time by another clock.
    expect(performance.now() - started).toBeGreaterThan(PROGRESS_OPEN_TIMEOUT_MS - 20);
    // The socket goes at once, and not only when the result is there.
    await expect.poll(() => seen.ended, { interval: 10 }).toBe(1);
    expect(get().isSimulating).toBe(true);
    await expect.poll(() => held.length, { interval: 10 }).toBe(2);
    release();
    await ended();
    expect(get().charResult).not.toBeNull();
    expect(seen).toMatchObject({ sockets: 1, submitted: 0, http: 1 });
  });

  it("runs nothing when the source was changed before the socket opened", async () => {
    conditions.socket = "held";
    get().runCharacterize();
    await expect.poll(() => seen.sockets, { interval: 10 }).toBe(1);
    otherSource();
    release();
    await ended();
    await expect.poll(() => seen.ended, { interval: 10 }).toBe(1);
    expect(get()).toMatchObject(nothingShown);
    expect(seen).toMatchObject({ submitted: 0, http: 0 });
  });

  it("runs nothing when the source was changed and the socket never opens", async () => {
    conditions.socket = "held";
    get().runCharacterize();
    otherSource();
    await ended();
    expect(get()).toMatchObject(nothingShown);
    await expect.poll(() => seen.ended, { interval: 10 }).toBe(1);
    expect(seen).toMatchObject({ submitted: 0, http: 0 });
  });

  it.each([["result", "held"], ["failure", "lost"]] as const)("drops a %s that arrives after the source changed", async (_, answer) => {
    Object.assign(conditions, { socket: "refused", answer });
    get().runCharacterize();
    await expect.poll(() => held.length, { interval: 10 }).toBe(1);
    otherSource();
    release();
    await ended();
    expect(get()).toMatchObject(nothingShown);
  });

  it("names an answer that is no characterisation, and says when there is none", async () => {
    Object.assign(conditions, { socket: "refused", answer: "empty" });
    get().runCharacterize();
    await ended();
    expect(get().error).toBe("Malformed characterisation result");
    conditions.answer = "none";
    get().runCharacterize();
    await ended();
    expect(get().error).toMatch(/\S/);
    expect(get().error).not.toBe("Malformed characterisation result");
    expect(get()).toMatchObject({ analysisExperimentKey: null, charResult: null });
  });

  it("runs in a browser without web sockets", async () => {
    const own = globalThis.WebSocket;
    Reflect.deleteProperty(globalThis, "WebSocket");
    try {
      await characterised();
    } finally {
      Object.defineProperty(globalThis, "WebSocket", { configurable: true, writable: true, value: own });
    }
    expect(get().analysisExperimentKey).not.toBeNull();
    expect(seen).toMatchObject({ sockets: 0, http: 1 });
  });
});

/**
 * A browser may have queued an event before the page let go of its socket. Neither the service nor the
 * relay can time that queue, so no real run reaches these guards on demand. The socket stays Node's own;
 * the subclass only notes it, and the cases call the handlers it had, as the queue would. The nearest
 * real runs are above: a socket that ends after its result, one lost in a run, and one given up in time.
 */
describe("events that were already on their way", () => {
  const own = globalThis.WebSocket;
  const sockets: WebSocket[] = [];

  beforeEach(() => {
    sockets.length = 0;
    vi.stubGlobal("WebSocket", class extends own {
      constructor(url: string | URL, protocols?: string | string[]) { super(url, protocols); sockets.push(this); }
    });
  });
  afterEach(() => { Object.defineProperty(globalThis, "WebSocket", { configurable: true, writable: true, value: own }); });

  /**
   * Start a run and keep the handlers its socket has.
   *
   * @returns Calls for each event, as the browser would deliver it.
   */
  function startKept() {
    get().runCharacterize();
    const socket = sockets.at(-1);
    if (socket === undefined) throw new Error("The run opened no socket.");
    const { onopen, onmessage, onerror, onclose } = socket;
    return {
      open: () => { onopen?.call(socket, new Event("open")); },
      message: (frame: object) => { onmessage?.call(socket, new MessageEvent("message", { data: JSON.stringify(frame) })); },
      error: () => { onerror?.call(socket, new Event("error")); },
      close: () => { onclose?.call(socket, new CloseEvent("close")); },
      /** The handlers the page still has on the socket. */
      left: () => [socket.onopen, socket.onmessage, socket.onerror, socket.onclose].filter((handler) => handler !== null),
    };
  }

  it("leaves a later run and its result alone when an earlier one's end arrives", async () => {
    const earlier = startKept();
    expect(earlier.left()).toHaveLength(4);
    await ended();
    expect(earlier.left()).toEqual([]);
    const completed = get();
    expect(completed.charResult).not.toBeNull();
    earlier.close();
    expect(get()).toBe(completed);
    const later = startKept();
    const running = get();
    earlier.message({ type: "error", msg: "obsolete" });
    earlier.close();
    expect(get()).toBe(running);
    await ended();
    later.error();
    expect(get().error).toBeNull();
    expect(get().analysisExperimentKey).not.toBeNull();
    expect(seen).toMatchObject({ submitted: 2, http: 0 });
  });

  it("does not take a dropped run up again when its source comes back", async () => {
    conditions.frames = "held";
    const dropped = startKept();
    await expect.poll(() => seen.submitted, { interval: 10 }).toBe(1);
    otherSource();
    dropped.message({ type: "progress", pct: 40, msg: "late" });
    expect(get()).toMatchObject(nothingShown);
    useStudioStore.setState({ sourceMode: "model" });
    const left = get();
    dropped.message({ type: "progress", pct: 60, msg: "later" });
    dropped.message({ type: "error", msg: "later still" });
    expect(get()).toBe(left);
  });

  it("runs once over HTTP, whatever still arrives from the socket it gave up", async () => {
    conditions.socket = "held";
    const socket = startKept();
    socket.error();
    // The run turns to HTTP at once, without waiting for the opening limit.
    expect(socket.left()).toEqual([]);
    socket.error();
    socket.close();
    socket.open();
    socket.close();
    socket.message({ type: "error", msg: "obsolete" });
    await ended();
    expect(get().error).toBeNull();
    expect(get().charResult).not.toBeNull();
    expect(seen).toMatchObject({ submitted: 0, http: 1 });
  });

  it("runs once over HTTP when the socket refuses to send", async () => {
    conditions.socket = "held";
    const socket = startKept();
    // The real socket throws, since it is not open yet.
    socket.open();
    await expect.poll(() => seen.http, { interval: 10 }).toBe(1);
    socket.close();
    await ended();
    expect(get().error).toBeNull();
    expect(get().charResult).not.toBeNull();
    expect(seen).toMatchObject({ submitted: 0, http: 1 });
  });
});

/**
 * Two guards that no real socket reaches: the page itself sets the open handler that submits the run, and
 * it clears the opening limit before it submits. They hold for a browser whose sockets behave otherwise.
 * The sockets stay Node's own and carry the real run; only when the page reads or sets the handler is
 * arranged. The nearest real runs are above: a socket that opened in time, and one that did not.
 */
describe("a socket whose open handler behaves unlike any known one", () => {
  const own = globalThis.WebSocket;
  const openHandler = Object.getOwnPropertyDescriptor(own.prototype, "onopen");
  afterEach(() => { Object.defineProperty(globalThis, "WebSocket", { configurable: true, writable: true, value: own }); });

  it("runs once over HTTP when the socket does not show the handler that submits the run", async () => {
    vi.stubGlobal("WebSocket", class extends own {
      constructor(url: string | URL) {
        super(url);
        Object.defineProperty(this, "onopen", { get: () => null, set: (handler: unknown) => { openHandler?.set?.call(this, handler); } });
      }
    });
    await characterised();
    expect(get().error).toBeNull();
    expect(seen).toMatchObject({ sockets: 1, submitted: 0, http: 1 });
  });

  it("keeps to a socket that was open at once, when its opening limit passes in the run", async () => {
    conditions.frames = "held";
    const open = new own(`${window.location.origin.replace("http", "ws")}/ws/progress`);
    await new Promise((resolve) => { open.addEventListener("open", resolve, { once: true }); });
    let set = 0;
    let submit: WebSocket["onopen"] = null;
    Object.defineProperty(open, "onopen", {
      configurable: true,
      get: () => submit,
      set: (handler: typeof submit) => { submit = handler; set += 1; if (set === 2) handler?.call(open, new Event("open")); },
    });
    vi.stubGlobal("WebSocket", function openAlready() { return open; });
    get().runCharacterize();
    await expect.poll(() => seen.submitted, { interval: 10 }).toBe(1);
    await new Promise((resolve) => { setTimeout(resolve, PROGRESS_OPEN_TIMEOUT_MS + 500); });
    expect(get().isSimulating).toBe(true);
    expect(seen.http).toBe(0);
    release();
    await ended();
    expect(get()).toMatchObject({ error: null });
    expect(get().charResult).not.toBeNull();
    expect(seen).toMatchObject({ sockets: 1, submitted: 1, http: 0 });
  });
});
