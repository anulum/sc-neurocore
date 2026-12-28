// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — measuring and contributing on the live service, and what is said when either fails

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchDatabank } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { failureText } from "../failureText";
import BenchmarkContribution from "./BenchmarkContribution";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const waiting = { timeout: hostTime(120_000) };
let server: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  gone = `http://127.0.0.1:${String((closed.address() as AddressInfo).port)}`;
  closed.close();
  await once(closed, "close");
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
});

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

const notes = () => Array.from(host.querySelectorAll('[role="alert"]'), (note) => note.textContent);
const preview = () => host.querySelector("pre")?.textContent;
const board = () => /Databank leaderboard \((\d+)\)/.exec(host.textContent)?.[1];

/**
 * Press a button once it is there and can be pressed.
 *
 * @param label - What stands on it.
 */
async function press(label: string): Promise<void> {
  const button = () => Array.from(host.querySelectorAll("button")).find((item) => item.textContent === label && !item.disabled);
  await expect.poll(button, waiting).toBeDefined();
  button()?.click();
}

/** Measure, and wait until the preview of a contribution stands. */
async function measure(): Promise<void> {
  await press("Run on my machine");
  await expect.poll(preview, waiting).toContain("dcls_max_forward_batch_q88");
}

/**
 * Write the name to contribute under.
 *
 * @param handle - The name.
 */
async function name(handle: string): Promise<void> {
  const input = host.querySelector("input");
  if (input === null) throw new Error("There is no field for a name");
  Reflect.set(HTMLInputElement.prototype, "value", handle, input);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  await expect.poll(preview).toContain(JSON.stringify(handle));
}

describe("a contribution", () => {
  it("is not saved when the service refuses it, says so with the reason, and is saved once that is put right", async () => {
    const { count } = await fetchDatabank();
    root.render(<BenchmarkContribution />);
    await measure();
    await name("invalid/handle");
    const written = preview();
    await press("Contribute");
    await expect.poll(notes, waiting).toEqual([
      "The service refused the contribution. Nothing was saved. Reason: contributor.handle must be <=40 chars of letters/digits/space/.-_",
    ]);
    expect(preview()).toBe(written);
    expect((await fetchDatabank()).count).toBe(count);
    await name("timing-lab");
    await press("Contribute");
    await expect.poll(() => host.textContent, waiting).toContain("✓ contributed — thank you");
    expect(notes()).toEqual([]);
    expect(preview()).toBeUndefined();
    await expect.poll(board, waiting).toBe(String(count + 1));
    expect(host.textContent).toContain(" · timing-lab");
  });

  it("is unconfirmed when no answer comes, and may have been saved", async () => {
    root.render(<BenchmarkContribution />);
    await measure();
    dom.happyDOM.setURL(gone);
    // The reason of this environment names the address that was asked.
    const reason = (await fetchDatabank().then(() => "", failureText)).replace("/databank", "/contribute");
    expect(reason).toContain("/api/benchmarks/contribute");
    await press("Contribute");
    await expect.poll(notes, waiting).toEqual([`Contribution unconfirmed. Check the databank before trying again. Reason: ${reason}`]);
    expect(preview()).toContain("dcls_max_forward_batch_q88");
  });
});
