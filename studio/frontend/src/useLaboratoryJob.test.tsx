// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the laboratory job hook under a lost job, transient poll failure, duplicate submission and refused cancellation
// @vitest-environment happy-dom

import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { submitFit } from "./api/fitsApi";
import { useLaboratoryJob } from "./useLaboratoryJob";

type Observed = ReturnType<typeof useLaboratoryJob<unknown>>;

interface LoopbackStub {
  origin: string;
  close: () => Promise<void>;
}

let host: HTMLDivElement;
let root: Root;
let observed: Observed;
let activeServer: LoopbackStub | null = null;

/**
 * Mount the hook and keep its latest return value.
 *
 * @param props - The workbench key under test.
 * @returns Nothing; the hook's state is published to `observed`.
 */
function Probe({ storageKey }: { storageKey: string }): null {
  observed = useLaboratoryJob<unknown>(storageKey);
  return null;
}

/**
 * Start a loopback HTTP server bound to `127.0.0.1:0` and point HappyDOM at it.
 *
 * @param handler - Request handler producing real HTTP responses.
 * @returns The bound origin and an async shutdown callback.
 */
async function startLoopback(
  handler: (req: IncomingMessage, res: ServerResponse) => void,
): Promise<LoopbackStub> {
  const server = createServer(handler);
  await new Promise<void>((resolve) => { server.listen(0, "127.0.0.1", resolve); });
  const { port } = server.address() as AddressInfo;
  const origin = `http://127.0.0.1:${String(port)}`;
  const dom = window as unknown as Window;
  const previous = dom.location.href;
  dom.happyDOM.setURL(origin);
  const stub: LoopbackStub = {
    origin,
    close: () => new Promise<void>((resolve, reject) => {
      dom.happyDOM.setURL(previous);
      server.close((err) => { if (err) reject(err); else resolve(); });
      server.closeAllConnections();
    }),
  };
  activeServer = stub;
  return stub;
}

/**
 * Poll until a predicate on the rendered hook state becomes true.
 *
 * @param predicate - Condition to wait for.
 * @param timeoutMs - Maximum wait in milliseconds.
 */
async function waitFor(predicate: () => boolean, timeoutMs = 4000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) {
      throw new Error(`Timed out waiting for state; observed=${JSON.stringify({ status: observed.status, error: observed.error, id: observed.id, busy: observed.busy })}`);
    }
    await act(async () => { await new Promise<void>((resolve) => { setTimeout(resolve, 15); }); });
  }
}

const environment = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
const originalAct = environment.IS_REACT_ACT_ENVIRONMENT;

beforeEach(() => {
  environment.IS_REACT_ACT_ENVIRONMENT = true;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  host.remove();
  if (originalAct === undefined) delete environment.IS_REACT_ACT_ENVIRONMENT;
  else environment.IS_REACT_ACT_ENVIRONMENT = originalAct;
  for (const key of ["lost", "retry", "running", "twice", "old", "new", "mismatch", "aborted"]) sessionStorage.removeItem(key);
  if (activeServer !== null) {
    await activeServer.close();
    activeServer = null;
  }
});

describe("useLaboratoryJob", () => {
  it("stops polling a job the server no longer shows this caller", async () => {
    let polls = 0;
    await startLoopback((req, res) => {
      if (req.method === "GET" && req.url === "/api/fits/jobs/job-1") {
        polls += 1;
        res.writeHead(404, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ detail: { message: "No such job." } }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
    sessionStorage.setItem("lost", "job-1");

    act(() => { root.render(<Probe storageKey="lost" />); });
    await waitFor(() => observed.status === "unavailable");

    expect(observed.status).toBe("unavailable");
    expect(observed.error).toBe("No such job.");
    expect(observed.busy).toBe(false);
    expect(observed.cancel).toBeNull();
    await act(async () => { await new Promise<void>((resolve) => { setTimeout(resolve, 600); }); });
    expect(polls).toBe(1);
  });

  it("retries after a transient status failure and settles once the server recovers", async () => {
    let polls = 0;
    await startLoopback((req, res) => {
      if (req.method === "GET" && req.url === "/api/fits/jobs/job-retry") {
        polls += 1;
        if (polls === 1) {
          res.writeHead(503, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: { message: "Temporary gateway busy." } }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ job_id: "job-retry", status: "completed", result: { recovered: true }, error: null, admission: {} }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
    sessionStorage.setItem("retry", "job-retry");

    act(() => { root.render(<Probe storageKey="retry" />); });
    await waitFor(() => observed.status === "status unavailable; retrying");
    expect(observed.error).toBe("Temporary gateway busy.");
    expect(observed.busy).toBe(true);

    await waitFor(() => observed.status === "completed");
    expect(polls).toBeGreaterThanOrEqual(2);
    expect(observed.result).toEqual({ recovered: true });
    expect(observed.busy).toBe(false);
  });

  it("admits one submission while the first is still pending", async () => {
    let posts = 0;
    let releasePost: (() => void) | null = null;
    await startLoopback((req, res) => {
      if (req.method === "POST" && req.url === "/api/fits/jobs") {
        posts += 1;
        releasePost = () => {
          res.writeHead(202, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ job_id: "job-2", status_route: "/api/fits/jobs/job-2" }));
        };
        return;
      }
      if (req.method === "GET" && req.url === "/api/fits/jobs/job-2") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ job_id: "job-2", status: "completed", result: { ok: true }, error: null, admission: {} }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const submit = () => submitFit({
      catalogue_model: "LIFNeuron", observable: "v",
      domains: [{ name: "tau", low: 5, high: 20, scale: "linear" }], fixed: {},
      train: [{ name: "pulse", current: [0, 1, 0], observed: [0, 0.1, 0.09] }],
      holdout: [{ name: "rest", current: [0, 0, 0], observed: [0, 0, 0] }],
      seed: 42, generations: 2, population: 8,
    });
    act(() => { root.render(<Probe storageKey="twice" />); });
    let first: Promise<void> = Promise.resolve();
    act(() => { first = observed.start(submit); });
    expect(observed.busy).toBe(true);
    await act(async () => { await observed.start(submit); });
    await waitFor(() => releasePost !== null);
    expect(posts).toBe(1);
    act(() => { root.render(null); });

    await act(async () => {
      releasePost?.();
      await first;
    });
    act(() => { root.render(<Probe storageKey="twice" />); });
    await waitFor(() => observed.status === "completed");
    expect(observed.id).toBe("job-2");
    expect(observed.result).toEqual({ ok: true });
    expect(posts).toBe(1);
  });

  it("keeps the job and reports why a cancellation was refused, without overwriting a terminal result", async () => {
    let completeNow = false;
    let releaseSecondCancel: (() => void) | null = null;
    let cancels = 0;
    await startLoopback((req, res) => {
      if (req.method === "GET" && req.url === "/api/fits/jobs/job-3") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(
          completeNow
            ? { job_id: "job-3", status: "completed", result: { done: 1 }, error: null, admission: {} }
            : { job_id: "job-3", status: "running", result: null, error: null, admission: {} },
        ));
        return;
      }
      if (req.method === "POST" && req.url === "/api/fits/jobs/job-3/cancel") {
        cancels += 1;
        if (cancels === 1) {
          res.writeHead(503, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: { message: "The supervisor did not answer." } }));
          return;
        }
        releaseSecondCancel = () => {
          res.writeHead(409, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: { message: "Already finished." } }));
        };
        return;
      }
      res.writeHead(404);
      res.end();
    });
    sessionStorage.setItem("running", "job-3");

    act(() => { root.render(<Probe storageKey="running" />); });
    await waitFor(() => observed.status === "running" && observed.cancel !== null);
    const cancel = observed.cancel;
    expect(cancel).not.toBeNull();

    await act(async () => { await cancel?.(); });
    await waitFor(() => observed.error === "The supervisor did not answer.");
    expect(observed.status).toBe("running");
    expect(observed.busy).toBe(true);

    let staleCancel: Promise<void> = Promise.resolve();
    act(() => { staleCancel = cancel ? cancel() : Promise.resolve(); });
    await waitFor(() => releaseSecondCancel !== null);
    completeNow = true;
    await waitFor(() => observed.status === "completed");
    await act(async () => {
      releaseSecondCancel?.();
      await staleCancel;
    });
    expect(observed.status).toBe("completed");
    expect(observed.result).toEqual({ done: 1 });
    expect(observed.error).toBeNull();
  });

  it.each([200, 503])("ignores a delayed HTTP %i after moving to another receipt", async code => {
    let release: (() => void) | undefined;
    await startLoopback((req, res) => {
      if (req.url === "/api/fits/jobs/old") {
        release = () => {
          res.writeHead(code, { "Content-Type": "application/json" });
          res.end(JSON.stringify(code === 200
            ? { job_id: "old", status: "completed", result: { trial: 1 } }
            : { detail: { message: "Old job offline" } }));
        };
        return;
      }
      res.writeHead(req.url === "/api/fits/jobs/new" ? 200 : 404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ job_id: "new", status: "completed", result: { trial: 2 }, error: null }));
    });
    sessionStorage.setItem("old", "old");
    sessionStorage.setItem("new", "new");
    act(() => { root.render(<Probe storageKey="old" />); });
    await waitFor(() => release !== undefined);
    act(() => { root.render(<Probe storageKey="new" />); });
    await waitFor(() => observed.status === "completed");
    await act(async () => {
      release?.();
      await (window as unknown as Window).happyDOM.waitUntilComplete();
    });
    expect(observed.id).toBe("new");
    expect(observed.status).toBe("completed");
    expect(observed.result).toEqual({ trial: 2 });
    expect(observed.error).toBeNull();
  });

  it("refuses another receipt's result and recovers on the correct response", async () => {
    let polls = 0;
    await startLoopback((req, res) => {
      const first = ++polls === 1;
      res.writeHead(req.url === "/api/fits/jobs/mine" ? 200 : 404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({
        job_id: first ? "other" : "mine", status: "completed", result: { trial: first ? 1 : 2 }, error: null,
      }));
    });
    sessionStorage.setItem("mismatch", "mine");
    act(() => { root.render(<Probe storageKey="mismatch" />); });
    await waitFor(() => observed.status === "status unavailable; retrying");
    expect(observed.result).toBeNull();
    expect(observed.error).toBe("The response belongs to a different job.");
    await waitFor(() => observed.status === "completed");
    expect(observed.result).toEqual({ trial: 2 });
    expect(observed.error).toBeNull();
  });

  it("retains a visible admission error until the last panel closes", async () => {
    await startLoopback((_req, res) => {
      res.writeHead(422, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ detail: { message: "Missing recording" } }));
    });
    act(() => { root.render(<><Probe storageKey="aborted" /><Probe storageKey="aborted" /></>); });
    await act(async () => {
      await observed.start(() => submitFit({
        observable: "v", domains: [], fixed: {}, train: [], holdout: [], seed: 1, generations: 2, population: 8,
      }));
    });
    act(() => { root.render(<Probe storageKey="aborted" />); });
    expect(observed.error).toBe("Missing recording");
    act(() => { root.render(null); });
    act(() => { root.render(<Probe storageKey="aborted" />); });
    expect(observed.error).toBeNull();
  });

  it.each([true, false])("keeps an abort reason only in a still open panel (closed: %s)", async closed => {
    const controller = new AbortController();
    act(() => { root.render(<Probe storageKey="aborted" />); });
    let pending!: Promise<void>;
    act(() => {
      pending = observed.start(async () => {
        await new Promise<void>(resolve => {
          controller.signal.addEventListener("abort", () => { resolve(); }, { once: true });
        });
        controller.signal.throwIfAborted();
        throw new Error("Admission unexpectedly continued");
      });
    });
    expect(observed.busy).toBe(true);
    if (closed) act(() => { root.render(null); });
    await act(async () => {
      controller.abort("Import cancelled before submission");
      await pending;
    });
    if (closed) act(() => { root.render(<Probe storageKey="aborted" />); });
    expect(observed.status).toBe("idle");
    expect(observed.busy).toBe(false);
    expect(observed.error).toBe(closed ? null : "Import cancelled before submission");
  });
});
