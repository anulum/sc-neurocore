// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the events of training runs, followed on a running service

// @vitest-environment happy-dom

import { once } from "node:events";
import { createServer, type RequestListener, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import type { Request as DomRequest, Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loginStudioBrowserUser } from "./api/adminApi";
import { startTraining, stopTraining } from "./api/client";
import { setStudioAuthToken } from "./api/http";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import { createFetchStudioTrainingSource } from "./studioTrainingFetchSource";
import { connectStudioTrainingEventSource, type StudioTrainingStreamEventSource } from "./studioTrainingStream";
import { trainingRequestBody } from "./trainingRequest";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const password = crypto.randomUUID();
/** The requests as they left the page. */
let asked: DomRequest[] = [];
/** What to do when an answer has arrived and the page does not have it yet. */
let onArrival: () => void = () => undefined;
let service: CandidateTestServer | null = null;
let token = "";

/** Everything one connection told the page, in the order it came, and the marks of arrivals there were at each epoch. */
interface Followed { source: StudioTrainingStreamEventSource; heard: string[]; marks: number[] }

/** How many arrivals of an event are marked on the page's timeline. */
const arrivals = () => performance.getEntriesByName("studio:training-event-received", "mark").length;

/**
 * Follow a run and write down what is told of it.
 *
 * @param job - The run.
 * @returns The connection and what it told so far.
 */
function follow(job: string): Followed {
  const heard: string[] = [], marks: number[] = [];
  const source = connectStudioTrainingEventSource(job, {
    onDisconnected: () => { heard.push("lost"); },
    onEpoch: ({ epoch }) => { heard.push(`epoch ${String(epoch)}`); marks.push(arrivals()); },
    onError: (message) => { heard.push(`error: ${message}`); },
    onTerminal: (status) => { heard.push(status); },
  });
  return { source, heard, marks };
}

/**
 * Start a run on the service.
 *
 * @param epochs - How many epochs it has.
 * @returns The run.
 */
async function run(epochs: number): Promise<string> {
  const { trainingConfig } = useStudioStore.getState();
  return (await startTraining(trainingRequestBody({ ...trainingConfig, epochs, hidden: [16], seed: 11 }))).job_id;
}

/** The last request that left the page. */
const lastAsked = (): DomRequest => {
  const request = asked.at(-1);
  if (request === undefined) throw new Error("Nothing was asked.");
  return request;
};

beforeAll(async () => {
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => { asked.push(request); return Promise.resolve(); },
    afterAsyncResponse: () => { onArrival(); return Promise.resolve(); },
  };
  service = await startCandidateTestServer(password, ["studio.admin"]);
}, 300_000);

beforeEach(async () => {
  dom.happyDOM.setURL(service?.origin ?? "");
  setStudioAuthToken(null);
  token = (await loginStudioBrowserUser("alice", password)).access_token;
  setStudioAuthToken(token);
  asked = [];
  onArrival = () => undefined;
});

afterAll(async () => {
  setStudioAuthToken(null);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await service?.stop();
});

describe("the events of a run on the service", () => {
  it("come to its end, asked for with the token in the header and never in the address", async () => {
    performance.clearMarks();
    const job = await run(2);
    const { heard, marks } = follow(job);
    const request = lastAsked();
    expect(request.url).toBe(`${service?.origin ?? ""}/api/training/stream/${job}`);
    expect(request.headers.get("authorization")).toBe(`Bearer ${token}`);
    expect(request.headers.get("accept")).toBe("text/event-stream");
    expect(request.redirect).toBe("error");
    await expect.poll(() => heard, { timeout: 90_000 }).toEqual(["epoch 0", "epoch 1", "completed"]);
    // The page keeps no connection to a run that has ended, and marks the arrival of its epochs only, each before it is handed on.
    expect(request.signal.aborted).toBe(true);
    expect([marks, arrivals()]).toEqual([[1, 2], 2]);
    performance.clearMarks();
  }, 120_000);

  it("stop at once for a page that closes them, and go on for another one", async () => {
    const job = await run(1_000_000);
    const closed = follow(job), other = follow(job);
    await expect.poll(() => [closed.heard.length, other.heard.length].every((count) => count > 0), { timeout: 90_000 }).toBe(true);
    closed.source.close();
    closed.source.close();
    const until = closed.heard.length, from = other.heard.length;
    await expect.poll(() => other.heard.length, { timeout: 90_000 }).toBeGreaterThan(from + 2);
    expect(closed.heard).toHaveLength(until);
    expect(closed.heard).not.toContain("lost");

    await stopTraining(job);
    await expect.poll(() => other.heard.at(-1), { timeout: 90_000 }).toBe("stopped");
    expect(closed.heard).toHaveLength(until);
  }, 240_000);

  it("are not heard by a page that closed them before the answer or as it arrived", async () => {
    const job = await run(1);
    const before = follow(job);
    before.source.close();
    // The answer is there, and the page closes the connection before it reads it: at once, or while the
    // answer is handed on to it, which takes some steps.
    const during: Followed[] = [];
    for (let steps = 0; steps < 12; steps += 1) {
      const one = follow(job);
      during.push(one);
      const arrived = new Promise<void>((resolve) => {
        onArrival = () => {
          onArrival = () => undefined;
          void (async () => {
            for (let step = 0; step < steps; step += 1) await Promise.resolve();
            one.source.close();
            resolve();
          })();
        };
      });
      await arrived;
    }
    const { heard } = follow(job);
    await expect.poll(() => heard, { timeout: 90_000 }).toEqual(["epoch 0", "completed"]);
    expect([before, ...during].flatMap((closed) => closed.heard)).toEqual([]);
  }, 240_000);

  it("say why there are none, and are lost once for a page where nobody is signed in", async () => {
    const unknown = follow("sj_unknown");
    await expect.poll(() => unknown.heard, { timeout: 30_000 }).toEqual(["error: Job not found"]);
    expect(lastAsked().signal.aborted).toBe(true);

    setStudioAuthToken(null);
    const refused = follow("sj_unknown");
    expect(lastAsked().headers.get("authorization")).toBeNull();
    await expect.poll(() => refused.heard, { timeout: 30_000 }).toEqual(["lost"]);
    expect(lastAsked().signal.aborted).toBe(true);
  }, 90_000);

  it("are asked for on this page's service only", () => {
    for (const address of [
      "https://other.example/api/training/stream/sj_training", "//other.example/api/training/stream/sj_training",
      "/api/training/stream/", "/api/training/stream/a/b", "/api/training/stream/a?b", "/api/training/stream/a#b", "/api/training/status/a",
    ]) {
      expect(() => createFetchStudioTrainingSource(address)).toThrow("Training event stream path is invalid");
    }
    expect(asked).toEqual([]);
  });

  it("are lost once when the service ends in the middle of a run", async () => {
    const lost = await startCandidateTestServer(password, ["studio.admin"]);
    try {
      dom.happyDOM.setURL(lost.origin);
      setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
      const { heard } = follow(await run(1_000_000));
      await expect.poll(() => heard.length, { timeout: 90_000 }).toBeGreaterThan(0);
      process.kill(lost.pid, "SIGKILL");
      await expect.poll(() => heard.at(-1), { timeout: 60_000 }).toBe("lost");
      expect(heard.filter((word) => word === "lost")).toHaveLength(1);
    } finally {
      await lost.stop();
    }
  }, 300_000);
});

// What stands between a page and its service can cut an answer anywhere or answer in its place. The service of
// this repository does neither, so these bytes are written here and sent over a real connection.
describe("the bytes of an answer", () => {
  let between: Server | null = null;

  /**
   * Answer the page from a server of our own.
   *
   * @param answer - What it does with a request.
   */
  async function answerWith(answer: RequestListener): Promise<void> {
    between = createServer(answer);
    between.listen(0, "127.0.0.1");
    await once(between, "listening");
    dom.happyDOM.setURL(`http://127.0.0.1:${String((between.address() as AddressInfo).port)}`);
  }

  const epoch = (number: number) => JSON.stringify({
    event: "epoch", data: { epoch: number, train_loss: 0.2, train_accuracy: 0.8, val_loss: 0.3, val_accuracy: 0.7 },
  });

  afterEach(async () => {
    between?.closeAllConnections();
    between?.close();
    if (between !== null) await once(between, "close");
    between = null;
  });

  it("make the same events wherever they are cut", async () => {
    const [head, tail] = [epoch(1).slice(0, 60), epoch(1).slice(60)];
    const parts = [
      ": a comment without data\n\n", `data: ${head}`, `${tail}\r\n\r`, `\ndata: ${epoch(2)}\n\ndata: not JSON\n\n`,
      // One event over two lines, and one name this page does not know.
      'data: {"event":\ndata: "heartbeat"}\n\n', 'id: 7\ndata:{"event":\ndata:"interrupted"}\n\n', `data: ${epoch(3)}\n\n`,
    ];
    await answerWith((_request, response) => {
      response.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8" });
      const send = (): void => {
        const part = parts.shift();
        if (part === undefined) response.end();
        else response.write(part, () => { setTimeout(send, 20); });
      };
      send();
    });
    const { heard } = follow("sj_training");
    await expect.poll(() => heard, { timeout: 30_000 }).toEqual(["epoch 1", "epoch 2", "interrupted"]);
    // The epoch after the end is not read any more.
    await expect.poll(() => parts, { timeout: 30_000 }).toEqual([]);
    expect(heard).toHaveLength(3);
  }, 60_000);

  const events = { "Content-Type": "text/event-stream" };
  it.each<[string, RequestListener]>([
    ["end before the run does", (_request, response) => { response.writeHead(200, events).end(": nothing yet\n\n"); }],
    ["are a page of a gateway", (_request, response) => { response.writeHead(200, { "Content-Type": "text/html" }).end(`data: ${epoch(1)}\n\n`); }],
    ["are of no kind", (_request, response) => { response.writeHead(200).end(`data: ${epoch(1)}\n\n`); }],
    ["are missing", (_request, response) => { response.writeHead(204, events).end(); }],
    ["hold one event above the limit", (_request, response) => { response.writeHead(200, events); response.write(`data: ${epoch(1)}${" ".repeat(1_048_577)}\n\n`); }],
    ["never end an event", (_request, response) => { response.writeHead(200, events); response.write(`data: ${epoch(1)}${" ".repeat(1_048_577)}`); }],
  ])("lose the connection once when they %s", async (_what, answer) => {
    await answerWith(answer);
    const { heard } = follow("sj_training");
    await expect.poll(() => heard, { timeout: 30_000 }).toEqual(["lost"]);
    expect(lastAsked().signal.aborted).toBe(true);
  }, 60_000);

  it("hold an event up to the limit", async () => {
    const frame = `data: ${epoch(1)}`;
    await answerWith((_request, response) => {
      response.writeHead(200, events).end(`${frame}${" ".repeat(1_048_576 - frame.length)}\n\ndata: {"event":"completed"}\n\n`);
    });
    const { heard } = follow("sj_training");
    await expect.poll(() => heard, { timeout: 30_000 }).toEqual(["epoch 1", "completed"]);
  }, 60_000);

  it("are not taken from another address, which does not get the token either", async () => {
    const reached: (string | undefined)[] = [];
    const elsewhere = createServer((request, response) => {
      reached.push(request.headers.authorization);
      response.writeHead(200, events).end(`data: ${epoch(1)}\n\n`);
    });
    elsewhere.listen(0, "127.0.0.1");
    await once(elsewhere, "listening");
    try {
      const { port } = elsewhere.address() as AddressInfo;
      await answerWith((request, response) => {
        response.writeHead(307, { Location: `http://127.0.0.1:${String(port)}${request.url ?? ""}` }).end();
      });
      const { heard } = follow("sj_training");
      await expect.poll(() => heard, { timeout: 30_000 }).toEqual(["lost"]);
      expect(reached).toEqual([]);
    } finally {
      elsewhere.close();
      await once(elsewhere, "close");
    }
  }, 60_000);
});
