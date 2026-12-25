// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Generated Python and notebook command ownership
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import App from "../src/App";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

it("withdraws obsolete Python and keeps the latest generation when responses finish out of order", async () => {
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
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  let release!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; });
  const responses: number[] = [];
  let evaluationStatus: number | undefined;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await get().loadModels();
    await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
    await get().selectModel("PerfectIntegratorNeuron");
    await expect.poll(() => get().result?.model_name, { timeout: 20_000 }).toBe("PerfectIntegratorNeuron");
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        const path = new URL(request.url).pathname;
        if (path === "/api/dcls/evaluate") evaluationStatus = response.status;
        if (path !== "/api/codegen") return;
        responses.push(response.status);
        // Hold only delivery of the second genuine response to the store.
        if (responses.length === 2) await hold;
      },
    };
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const generate = host.querySelector<HTMLButtonElement>('[data-testid="run-codegen"]');
    if (!generate) throw new Error("Missing Generate code");
    const script = () => host.querySelector('[data-testid="codegen-script"]')?.textContent;
    await act(async () => {
      generate.click();
      await expect.poll(() => get().codeExperimentSha256, { timeout: 15_000 }).toMatch(/^[a-f0-9]{64}$/);
    });
    const copy = () => host.querySelector<HTMLButtonElement>('[aria-label^="Copy the Python one-liner"]');
    const firstLine = get().codeOneliner;
    expect(firstLine).toContain("PerfectIntegratorNeuron");
    expect(copy()?.textContent).toBe(firstLine);
    const original = get().codeExperimentSha256;
    const rerun = host.querySelector<HTMLButtonElement>('[aria-label="Simulate"] button');
    if (!rerun || rerun.disabled) throw new Error("Missing Run action");
    const prior = get().result;
    await act(async () => {
      rerun.click();
      await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
    });
    expect(get().result).not.toBe(prior);
    expect(get().result?.model_name).toBe("PerfectIntegratorNeuron");
    expect(copy()?.textContent).toBe(firstLine);
    // Navigation alone must preserve the script. Verify each mounted destination
    // and the return to Code before changing the actual experiment below.
    const panel = host.querySelector<HTMLElement>("#studio-view-panel");
    if (!panel) throw new Error("Missing view panel");
    const openView = async (view: string, via = "#studio-view-tab-" + view) => {
      const target = host.querySelector<HTMLButtonElement>(via);
      if (!target) throw new Error("Missing navigation control " + via);
      expect(target.disabled).toBe(false);
      act(() => { target.click(); });
      await act(async () => { await dom.happyDOM.waitUntilComplete(); });
      expect(panel.getAttribute("aria-labelledby")).toBe("studio-view-tab-" + view);
      expect(host.querySelector("#studio-view-tab-" + view)?.getAttribute("aria-selected")).toBe("true");
    };
    await openView("canvas");
    expect(panel.querySelector<HTMLButtonElement>('[aria-label="Undo the last graph edit"]')?.disabled).toBe(true);
    await openView("delays");
    expect(panel.textContent).toContain("Learnable synaptic delays");
    expect(panel.querySelectorAll('input[type="range"]')).toHaveLength(3);
    // The slider evaluation is debounced. Leaving as soon as the controls
    // appear can cancel the request before a user would see the kernel.
    await act(async () => {
      await expect.poll(() => evaluationStatus, { timeout: 15_000 }).toBe(200);
      await dom.happyDOM.waitUntilComplete();
    });
    expect(panel.querySelectorAll("svg rect title")).toHaveLength(12);
    expect(panel.textContent).toContain("tap 3: gate 1.000");
    expect(panel.textContent).toContain("12 active taps");
    await openView("candidate");
    expect(panel.querySelector('[aria-label="Import candidate package file"]')).not.toBeNull();
    await openView("fit");
    expect(panel.textContent).toContain("Selected catalogue model (PerfectIntegratorNeuron)");
    await openView("train");
    expect([...panel.querySelectorAll('[role="status"]')].map(({ textContent }) => textContent)).toContain("Training idle");
    await openView("review");
    expect(panel.textContent).toContain("Save or open a project");
    await openView("admin", '[data-card="evidence"] button');
    expect(panel.querySelector('[aria-label="Refresh operator status"]')).not.toBeNull();
    await openView("code");
    expect(responses).toEqual([200]);
    expect(script()).toContain(original);
    expect(copy()?.textContent).toBe(firstLine);
    act(() => { get().setCurrent(get().current + 1); });
    expect(script()).toBeUndefined();
    expect(copy()).toBeNull();
    expect(host.querySelector('[data-testid="codegen-experiment"]')).toBeNull();
    expect(host.textContent).toContain("Generate code");
    let earlier!: Promise<void>;
    await act(async () => {
      earlier = get().runCodegen();
      await expect.poll(() => responses.length, { timeout: 15_000 }).toBe(2);
    });
    await act(async () => {
      get().setCurrent(get().current + 1);
      await get().runCodegen();
    });
    const latest = get().codeExperimentSha256;
    expect(latest).toMatch(/^[a-f0-9]{64}$/);
    expect(latest).not.toBe(original);
    expect(script()).toContain(latest);
    await act(async () => { release(); await earlier; await dom.happyDOM.waitUntilComplete(); });
    expect(responses).toEqual([200, 200, 200]);
    expect(copy()?.textContent).toBe(get().codeOneliner);
    expect(copy()?.textContent).not.toBe(firstLine);
    await act(async () => { copy()?.click(); });
    expect(await navigator.clipboard.readText()).toBe(get().codeOneliner);
    expect(host.textContent).toContain("Python one-liner copied");
    const previousClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    try {
      Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
      await act(async () => { copy()?.click(); });
      const manual = host.querySelector<HTMLTextAreaElement>('[aria-label="Python one-liner for manual copying"]');
      expect(manual?.readOnly).toBe(true);
      expect(manual?.value).toBe(get().codeOneliner);
      expect(host.textContent).not.toContain("Python one-liner copied");
    } finally {
      if (previousClipboard) Object.defineProperty(navigator, "clipboard", previousClipboard);
      else Reflect.deleteProperty(navigator, "clipboard");
    }
    expect(get().codeExperimentSha256).toBe(latest);
    expect(script()).toContain(latest);
    await act(async () => {
      const stale = get().runCodegen();
      get().setCurrent(get().current + 1);
      await stale;
      // The edited current schedules another real run after code generation settles.
      await expect.poll(() => get().result?.current_trace[0], { timeout: 20_000 }).toBe(get().current);
      await dom.happyDOM.waitUntilComplete();
    });
    expect(responses).toEqual([200, 200, 200, 200]);
    expect(get().codeExperimentSha256).toBe("");
    expect(host.querySelector('[aria-label="Python one-liner for manual copying"]')).toBeNull();
    expect(script()).toBeUndefined();
    expect(copy()).toBeNull();
  } finally {
    release();
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 95_000);

it("requires a fresh Sweep Y after its parameter moves to Sweep X", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await get().loadModels();
    await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
    await get().selectModel("Izhikevich2007Neuron");
    await expect.poll(() => get().result?.model_name, { timeout: 20_000 }).toBe("Izhikevich2007Neuron");
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    act(() => { get().setActiveTab("heatmap"); });
    const [x, y] = host.querySelectorAll<HTMLSelectElement>('[aria-label="Sweep parameters"] select');
    if (!x || !y) throw new Error("Missing sweep selectors");
    const choose = (axis: HTMLSelectElement, name: string) => {
      act(() => {
        axis.value = name;
        axis.dispatchEvent(new Event("change", { bubbles: true }));
      });
      expect(axis.value).toBe(name);
    };
    choose(x, "a");
    choose(y, "b");
    choose(x, "b");
    expect(get().sweepParamY).toBe("");
    choose(x, "a");
    expect(y.value).toBe("");
    choose(y, "b");
    choose(x, "");
    expect(y.value).toBe("b");
    choose(x, "a");
    expect(get().sweepParamY).toBe("b");
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 95_000);

it("offers a catalogue seed once and centres the measured sweep on the active trial", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await get().loadModels();
    await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
    useStudioStore.setState({ trial: "fresh" });
    await get().selectModel("PoissonNeuron");
    await expect.poll(() => get().result?.model_name, { timeout: 20_000 }).toBe("PoissonNeuron");
    const recorded = get().result?.experiment?.randomness.seed;
    if (typeof recorded !== "number") throw new Error("Expected a recorded Poisson seed");
    expect(get().seed).toBeNull();
    expect(get().modelParams.seed).toBeUndefined();
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const [x, y] = host.querySelectorAll<HTMLSelectElement>('[aria-label="Sweep parameters"] select');
    if (!x || !y) throw new Error("Missing sweep selectors");
    expect(x.querySelectorAll('option[value="seed"]')).toHaveLength(1);
    act(() => {
      x.value = "seed";
      x.dispatchEvent(new Event("change", { bubbles: true }));
      get().setActiveTab("bifurcation");
    });
    expect(y.querySelector('option[value="seed"]')).toBeNull();
    await act(async () => { await get().runBifurcation(); });
    expect(get().error).toBeNull();
    const start = Math.max(0, Math.min(recorded - 20, 65535 - 39));
    expect(get().bifResult?.param_values).toEqual(Array.from({ length: 40 }, (_, i) => start + i));
    const fresh = get().result;
    await act(async () => {
      get().setTrial("replay");
      await expect.poll(() => get().result !== fresh && get().result?.experiment?.randomness.seed,
        { timeout: 20_000 }).toBe(44257);
    });
    await act(async () => { await get().runBifurcation(); });
    expect(get().error).toBeNull();
    expect(get().bifResult?.param_values).toEqual(Array.from({ length: 40 }, (_, i) => 44237 + i));
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 95_000);
