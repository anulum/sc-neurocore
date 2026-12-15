// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Benchmark consent against an isolated local databank
// @vitest-environment happy-dom

import { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";
import { fetchDatabank } from "../src/api/client";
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
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("unconfirmed");
    expect(container.querySelector("pre")?.textContent).toBe(nextPreview);
    expect(action("Contribute").disabled).toBe(false);
    expect((await fetchDatabank()).count).toBe(1);
  } finally {
    await act(async () => { root.unmount(); });
    container.remove();
    await server.stop();
  }
}, 90_000);
