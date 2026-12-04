// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Mounted workbench shortcuts with the real simulation API
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import App from "../src/App";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

it("runs one real simulation for a plain Space press and leaves modified keys to their owners", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const originalInterceptor = settings.interceptor;
  const originalHeaders = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const submitted: number[] = [];

  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await useStudioStore.getState().loadModels();
    await expect.poll(() => useStudioStore.getState().isSimulating, { timeout: 15_000 }).toBe(false);
    await useStudioStore.getState().selectModel("PerfectIntegratorNeuron");
    await expect.poll(() => useStudioStore.getState().result?.model_name, { timeout: 15_000 })
      .toBe("PerfectIntegratorNeuron");
    await act(async () => {
      root.render(<App />);
      await dom.happyDOM.waitUntilComplete();
    });
    await act(async () => {
      await expect.poll(() => useStudioStore.getState().capabilities.length, { timeout: 15_000 }).toBeGreaterThan(0);
      await expect.poll(() => useStudioStore.getState().isSimulating, { timeout: 15_000 }).toBe(false);
    });
    const heading = container.querySelector<HTMLElement>("#studio-title");
    if (heading === null) throw new Error("The real workbench heading is missing.");
    heading.focus();
    settings.interceptor = {
      afterAsyncResponse: ({ request, response }) => {
        if (request.method === "POST" && new URL(request.url).pathname === "/api/models/simulate") {
          submitted.push(response.status);
        }
        return Promise.resolve();
      },
    };

    const space = new KeyboardEvent("keydown", { key: " ", code: "Space", bubbles: true, cancelable: true });
    const command = new KeyboardEvent("keydown", { key: " ", code: "Space", ctrlKey: true,
      bubbles: true, cancelable: true });
    const repeated = new KeyboardEvent("keydown", { key: " ", code: "Space", repeat: true,
      bubbles: true, cancelable: true });
    await act(async () => {
      heading.dispatchEvent(command);
      heading.dispatchEvent(space);
      await expect.poll(() => submitted, { timeout: 15_000 }).toEqual([200]);
      await dom.happyDOM.waitUntilComplete();
    });
    expect(command.defaultPrevented).toBe(false);
    expect(space.defaultPrevented).toBe(true);
    expect(submitted).toEqual([200]);
    expect(useStudioStore.getState().result?.model_name).toBe("PerfectIntegratorNeuron");

    await act(async () => {
      heading.dispatchEvent(repeated);
      await dom.happyDOM.waitUntilComplete();
    });
    expect(repeated.defaultPrevented).toBe(true);
    expect(submitted).toEqual([200]);
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = originalInterceptor;
    settings.requestHeaders = originalHeaders;
    container.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 65_000);
