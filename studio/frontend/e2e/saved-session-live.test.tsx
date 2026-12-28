// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser sessions and server revision ownership
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";
import App from "../src/App";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

it("opens a browser session without inheriting an unrelated server revision or late project responses", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const previous = settings.interceptor;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const originalFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  const previousURL = dom.location.href;
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  let pending: Promise<unknown[]> | undefined;
  let release!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; });
  const responses: number[] = [];
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await get().loadModels();
    await expect.poll(() => get().isSimulating).toBe(false);
    await get().selectModel("PerfectIntegratorNeuron");
    await expect.poll(() => get().result?.model_name).toBe("PerfectIntegratorNeuron");
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const button = (label: string) => Array.from(host.querySelectorAll("button"))
      .find(item => item.getAttribute("aria-label") === label);
    const press = (label: string): void => {
      const control = button(label);
      if (!control || control.disabled) throw new Error("Unavailable action " + label);
      act(() => { control.click(); });
    };
    const session = "integrator baseline";
    const open = "Open session " + session;
    const original = get().current;
    const baseline = get().result;
    const samples = baseline?.states;
    expect(samples).toBeDefined();
    press("Save session");
    const input = host.querySelector("dialog input");
    const submit = host.querySelector("dialog button[type=submit]");
    if (!(input instanceof HTMLInputElement) || !(submit instanceof HTMLButtonElement)) {
      throw new Error("Session prompt unavailable");
    }
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(input, session);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    act(() => { submit.click(); });
    expect(button(open)).toBeDefined();

    const project = "different-current";
    await act(async () => {
      get().setCurrent(0.25);
      await expect.poll(() => get().result).not.toBe(baseline);
      await get().saveProjectToServer(project);
    });
    expect(get().projectRevision).toMatchObject({ name: project, revision: 1 });
    const receipt = "Export " + project + " project evidence bundle";
    expect(button(receipt)).toBeDefined();

    // Only defer delivery of real replies, after the server has accepted the writes.
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        const path = new URL(request.url).pathname;
        if (path !== "/api/project/save" && path !== "/api/project/load/" + project) return;
        responses.push(response.status);
        await hold;
      },
    };
    const beforeRestore = get().result;
    expect(beforeRestore?.states.v?.some(value => value > 0)).toBe(true);
    expect(beforeRestore?.states).not.toEqual(samples);
    // Both actions update the live toolbar immediately. Let the page show that state before reopening.
    await act(async () => {
      pending = Promise.all([get().loadProjectFromServer(project), get().saveProjectToServer("other")]);
      await expect.poll(() => responses.length).toBe(2);
    });
    expect(responses).toEqual([200, 200]);
    press(open);
    expect(get().current).toBe(original);
    expect.soft(get().projectRevision).toBeNull();
    expect.soft(button(receipt)).toBeUndefined();
    await act(async () => { release(); await pending; });
    expect.soft(get().current).toBe(original);
    expect.soft(get().projectRevision).toBeNull();
    expect.soft(get().projectSaveResult).toBeNull();
    expect(get().serverProjects.some(item => item.name === "other")).toBe(true);
    await act(async () => {
      await expect.poll(() => get().result).not.toBe(beforeRestore);
      await expect.poll(() => get().isSimulating).toBe(false);
      await dom.happyDOM.waitUntilComplete();
    });
    expect(get().result?.states).toEqual(samples);
    press("Delete session " + session);
    expect(button(open)).toBeUndefined();
  } finally {
    try {
      await act(async () => {
        release();
        root.unmount();
        await pending;
        await dom.happyDOM.waitUntilComplete();
      });
    } finally {
      localStorage.removeItem("sc-studio-onboarding-dismissed");
      dom.happyDOM.setURL(previousURL);
      settings.interceptor = previous;
      settings.requestHeaders = headers;
      host.remove();
      useStudioStore.setState(initial, true);
      if (originalFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", originalFlag);
      else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
      await server.stop();
    }
  }
});
