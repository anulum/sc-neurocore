// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A sweep from a parameter at 0 is refused in the mounted workbench; a sweep from a non-zero one runs
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, expect, it, vi } from "vitest";
import App from "../src/App";
import { analysisRequestMessage } from "../src/analysisRequestMessages";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
afterAll(() => {
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
});

it("refuses to sweep a parameter at 0 on any axis and sweeps the same model's non-zero parameter", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const get = useStudioStore.getState;
  const initial = get();
  const settings = dom.happyDOM.settings.fetch;
  const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  // Every request the page starts, recorded as it leaves; nothing is answered here, the service answers it.
  const requests: string[] = [];
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      beforeAsyncRequest: ({ request }) => {
        requests.push(`${request.method} ${new URL(request.url).pathname}`);
        return Promise.resolve();
      },
    };
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    await settle();

    // PerfectIntegratorNeuron declares v_reset = 0 and v_threshold = 1.
    const browse = Array.from(container.querySelectorAll("button")).find(button => button.textContent.trim() === "Browse models");
    if (!browse) throw new Error("The catalogue control is missing.");
    act(() => { browse.click(); });
    await settle();
    const row = Array.from(container.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
      .find(item => (item.getAttribute("title") ?? "").startsWith("PerfectIntegratorNeuron:"));
    if (!row) throw new Error("The PerfectIntegratorNeuron row is missing.");
    act(() => { row.click(); });
    await expect.poll(async () => { await settle(); return get().result?.model_name ?? null; }, { timeout: 20_000, interval: 100 })
      .toBe("PerfectIntegratorNeuron");
    expect(get().modelParams).toMatchObject({ v_reset: 0, v_threshold: 1 });

    const choose = (label: string, value: string) => {
      const list = Array.from(container.querySelectorAll("label"))
        .find(item => item.textContent.startsWith(label))?.querySelector("select");
      if (!list) throw new Error(`The ${label} list is missing.`);
      act(() => {
        list.value = value;
        list.dispatchEvent(new Event("change", { bubbles: true }));
      });
    };
    const open = (view: string) => {
      const tab = container.querySelector<HTMLElement>(`#studio-view-tab-${view}`);
      if (!tab) throw new Error(`The ${view} view tab is missing.`);
      act(() => { tab.click(); });
      expect(container.querySelector('[role="tab"][aria-selected="true"]')?.id).toBe(`studio-view-tab-${view}`);
    };
    const refusal = () => {
      const alert = container.querySelector<HTMLElement>('[data-testid="analysis-job-control-request-error"]');
      return alert === null ? null : { code: alert.dataset.errorCode, text: alert.textContent };
    };
    const submit = () => {
      const button = container.querySelector<HTMLButtonElement>('[data-testid="analysis-job-control-submit"]');
      if (!button) throw new Error("The analysis submit control is missing.");
      return button;
    };
    const expectRefused = (code: string) => {
      expect(refusal()).toStrictEqual({ code, text: analysisRequestMessage(code) });
      expect(submit().disabled).toBe(true);
    };

    open("bifurcation");
    choose("Sweep X", "v_reset");
    expectRefused("analysis_selection_sweep_value_zero");

    open("heatmap");
    choose("Sweep Y", "v_threshold");
    expectRefused("analysis_selection_heatmap_value_x_zero");
    choose("Sweep X", "v_threshold");
    choose("Sweep Y", "v_reset");
    expectRefused("analysis_selection_heatmap_value_y_zero");
    // Nothing was submitted while every sweep was refused, counting requests still in flight.
    await settle();
    expect(requests.filter(entry => entry.startsWith("POST /api/analysis/jobs"))).toStrictEqual([]);

    // The same model's non-zero parameter is swept from a fifth to three times its value.
    open("bifurcation");
    choose("Sweep X", "v_threshold");
    expect(refusal()).toBeNull();
    expect(submit().disabled).toBe(false);
    act(() => { submit().click(); });
    await expect.poll(async () => {
      await settle();
      return container.querySelector('[data-testid="analysis-job-control-error"]')?.getAttribute("data-error-code")
        ?? get().bifResult?.analysis_metadata.status;
    }, { timeout: 60_000, interval: 0 }).toBe("completed");
    const swept = get().bifResult;
    if (!swept) throw new Error("The sweep did not reach the plot.");
    expect(swept.param_name).toBe("v_threshold");
    expect(swept.param_values).toHaveLength(40);
    expect(new Set(swept.param_values).size).toBe(40);
    expect(swept.param_values[0]).toBeCloseTo(0.2, 12);
    expect(swept.param_values.at(-1)).toBeCloseTo(3, 12);
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = original.headers;
    settings.interceptor = original.interceptor;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    container.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 180_000);
