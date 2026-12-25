// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Benchmark consent against an isolated local databank
// @vitest-environment happy-dom

import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";
import { fetchDatabank, runBenchmark } from "../src/api/client";
import { startCandidateTestServer } from "../src/candidateTestServer";
import BenchmarkContribution from "../src/components/BenchmarkContribution";

/** Locate an action by its visible text. */
function action(label: string): HTMLButtonElement {
  const button = Array.from(document.querySelectorAll("button")).find((item) => item.textContent === label);
  if (!button) throw new Error("Missing " + label);
  return button;
}

it("records a single consent while the contribution is being saved", async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  try {
    await act(async () => { root.render(<BenchmarkContribution />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    await act(async () => { action("Run on my machine").click(); });
    expect(action("running…").disabled).toBe(true);
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect((await fetchDatabank()).count).toBe(0);
    const preview = container.querySelector("pre");
    const request: unknown = JSON.parse(preview?.textContent ?? "");
    expect(request).toHaveProperty("submission.environment.cpu", expect.any(String));
    expect(request).toMatchObject({
      handle: "", submission: { kernel: "dcls_max_forward_batch_q88" },
    });
    container.querySelector("summary")?.click();
    const send = action("Contribute");
    await act(async () => { send.click(); });
    const pending = [send.disabled, action("Run on my machine").disabled];
    await act(async () => { send.click(); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect((await fetchDatabank()).count).toBe(1);
    expect(pending).toEqual([true, true]);
    expect(container.textContent).toContain("contributed");
    expect(container.textContent).toContain("Databank leaderboard (1)");
    expect(container.querySelector("pre")).toBeNull();

    await act(async () => { action("Run on my machine").click(); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    container.querySelector("summary")?.click();
    const input = container.querySelector("input");
    if (!input) throw new Error("The contribution has no attribution field");
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(input, "invalid/handle");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const nextPreview = container.querySelector("pre")?.textContent;
    expect(nextPreview).toContain("invalid/handle");
    await act(async () => { action("Contribute").click(); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(container.querySelector('[role="alert"]')?.textContent)
      .toContain("The service refused the contribution. Nothing was saved. Reason: contributor.handle must be");
    expect(container.querySelector("pre")?.textContent).toBe(nextPreview);
    expect(action("Contribute").disabled).toBe(false);
    expect((await fetchDatabank()).count).toBe(1);
  } finally {
    await act(async () => { root.unmount(); });
    container.remove();
    await server.stop();
  }
}, 90_000);

it("says why a benchmark gave no result and why the databank could not be read, until either succeeds", async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const server = await startCandidateTestServer();
  // An address where nobody listens.
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  const gone = `http://127.0.0.1:${String((closed.address() as AddressInfo).port)}`;
  closed.close();
  await once(closed, "close");
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const former = settings.interceptor;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
  const alerts = () => [...container.querySelectorAll('[role="alert"]')].map((alert) => alert.textContent);
  /** The words a request to nobody ends with. */
  const reasonOf = async (request: () => Promise<unknown>) => request().then(() => "", (failure: unknown) => (failure as Error).message);
  let release: () => void = () => undefined;
  try {
    dom.happyDOM.setURL(gone);
    const unread = await reasonOf(fetchDatabank);
    const unmeasured = await reasonOf(() => runBenchmark({ n_channels: 512, n_taps: 32, repeats: 12 }));
    expect([unread, unmeasured]).not.toContain("");
    await act(async () => { root.render(<BenchmarkContribution />); });
    await settle();
    const databank = `The contributed measurements could not be read: ${unread} Read them again`;
    expect(alerts()).toEqual([databank]);

    // Nothing is offered for a contribution, and the button can be pressed again.
    await act(async () => { action("Run on my machine").click(); });
    await settle();
    expect(alerts()).toEqual([`The benchmark gave no result: ${unmeasured}`, databank]);
    expect(container.querySelector("details")).toBeNull();
    expect(action("Run on my machine").disabled).toBe(false);

    dom.happyDOM.setURL(server.origin);
    await act(async () => { action("Read them again").click(); });
    await settle();
    expect(alerts()).toEqual([`The benchmark gave no result: ${unmeasured}`]);
    await act(async () => { action("Run on my machine").click(); });
    expect(alerts()).toEqual([]);
    await settle();
    expect(alerts()).toEqual([]);
    expect(container.querySelector("details")).not.toBeNull();

    // The list of a contribution that is read late does not replace the one that was asked for after it.
    const held: Promise<void>[] = [new Promise((resolve) => { release = resolve; })];
    let nextList = server.origin;
    settings.interceptor = {
      afterAsyncResponse: async ({ request }) => {
        if (request.url.endsWith("/api/benchmarks/contribute")) dom.happyDOM.setURL(nextList);
        if (request.url.endsWith("/api/benchmarks/databank")) await held.shift();
      },
    };
    /** Read the page again and again, each time after React has drawn what arrived: inside one long `act` it draws nothing. */
    const seen = <Read,>(read: () => Read, timeout = 30_000) => expect.poll(async () => {
      await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
      return read();
    }, { timeout });
    const leaderboard = () => /Databank leaderboard \((\d+)\)/.exec(container.textContent)?.[1];
    /** Run the benchmark and contribute what it gave. */
    const contribute = async () => {
      if (container.querySelector("summary") === null) {
        await act(async () => { action("Run on my machine").click(); });
        await seen(() => container.querySelector("summary"), 60_000).not.toBeNull();
      }
      container.querySelector("summary")?.click();
      await act(async () => { action("Contribute").click(); });
      await seen(() => container.querySelector('[role="status"]')?.textContent).toBe("✓ contributed — thank you");
    };
    await contribute();
    await seen(() => held.length).toBe(0);
    expect(leaderboard()).toBeUndefined();
    await contribute();
    await seen(leaderboard).toBe("2");
    release();
    await settle();
    expect(leaderboard()).toBe("2");

    // A list that cannot be read after a contribution leaves the former one on the page and says so.
    nextList = gone;
    await contribute();
    await settle();
    expect(alerts()).toEqual([databank]);
    expect(leaderboard()).toBe("2");
    dom.happyDOM.setURL(server.origin);
    await act(async () => { action("Read them again").click(); });
    await settle();
    expect(alerts()).toEqual([]);
    expect(leaderboard()).toBe("3");
  } finally {
    release();
    settings.interceptor = former;
    await act(async () => { root.unmount(); });
    container.remove();
    await server.stop();
  }
}, 180_000);
