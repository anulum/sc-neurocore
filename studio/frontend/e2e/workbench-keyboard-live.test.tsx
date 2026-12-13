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
import { verifyEvidenceCartExportRoundTrip, type EvidenceCartExportBundle } from "../src/evidenceCart";
import SimulationPlot from "../src/components/SimulationPlot";
import { drewNonFinite, mockPlotContext } from "../src/plots/mockPlotContext";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

it("keeps shortcuts, visible results and recordings in sync from startup through a model change", async () => {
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
    settings.interceptor = {
      afterAsyncResponse: ({ request, response }) => {
        if (request.method === "POST" && new URL(request.url).pathname === "/api/models/simulate") {
          submitted.push(response.status);
        }
        return Promise.resolve();
      },
    };

    act(() => { root.render(<App />); });
    const heading = container.querySelector<HTMLElement>("#studio-title");
    if (heading === null) throw new Error("The real workbench heading is missing.");
    const press = (key: string) => {
      heading.dispatchEvent(new KeyboardEvent("keydown", {
        key, code: key === " " ? "Space" : `Digit${key}`, bubbles: true, cancelable: true,
      }));
    };
    // A real request is in flight. Until the registry arrives neither action is available.
    expect(useStudioStore.getState().capabilitiesLoading).toBe(true);
    act(() => { press(" "); press("3"); });
    expect(useStudioStore.getState().activeTab).toBe("trace");
    expect(useStudioStore.getState().isSimulating).toBe(false);
    await act(async () => {
      await dom.happyDOM.waitUntilComplete();
    });
    expect(submitted).toEqual([]);
    await act(async () => {
      await expect.poll(() => useStudioStore.getState().capabilities.length, { timeout: 15_000 }).toBeGreaterThan(0);
      await expect.poll(() => useStudioStore.getState().isSimulating, { timeout: 15_000 }).toBe(false);
    });
    heading.focus();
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

    const expectPanel = (view: string) => {
      const id = `studio-view-tab-${view}`;
      expect(container.querySelector('[role="tab"][aria-selected="true"]')?.id).toBe(id);
      expect(container.querySelector('main[role="tabpanel"]')?.getAttribute("aria-labelledby")).toBe(id);
    };
    expect(container.querySelector("#studio-view-tab-phase")).toBeNull();
    act(() => { press("2"); });
    expectPanel("trace");
    await act(async () => {
      await useStudioStore.getState().selectModel("AdExNeuron");
      await expect.poll(() => useStudioStore.getState().result?.model_name, { timeout: 15_000 })
        .toBe("AdExNeuron");
      await dom.happyDOM.waitUntilComplete();
    });
    const recordings = Array.from(container.querySelectorAll("button"))
      .find(button => button.textContent === "Recordings");
    if (!recordings) throw new Error("Missing recordings control.");
    act(() => { recordings.click(); });
    expect(container.querySelector('main[role="region"] #recordings-heading')).not.toBeNull();
    act(() => { press("2"); });
    expect(recordings.getAttribute("aria-pressed")).toBe("false");
    expectPanel("phase");
    act(() => { press("3"); });
    expectPanel("fi-curve");
    act(() => { press("4"); });
    expectPanel("bifurcation");
    act(() => { press("5"); });
    expectPanel("sensitivity");
    act(() => { press("1"); });
    expectPanel("trace");
    expect(submitted).toEqual([200, 200]);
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

it("draws a standalone network, then follows the selected cell into phase and interval views", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const headers = dom.happyDOM.settings.fetch.requestHeaders;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    dom.happyDOM.settings.fetch.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    act(() => { root.render(<SimulationPlot />); });
    const canvas = host.querySelector("canvas");
    if (!canvas?.parentElement) throw new Error("Plot did not mount");
    // happy-dom has no rasterizer. Record the actual drawing commands here.
    // The live Chromium journey independently checks the pixels.
    const drawing = mockPlotContext();
    const context = vi.spyOn(canvas, "getContext").mockReturnValue(drawing.ctx);
    const bounds = vi.spyOn(canvas.parentElement, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 600, 400));
    try {
      await act(async () => { await get().runNetwork(); });
      expect(get().result).toBeNull();
      const net = get().networkResult;
      if (!net) throw new Error("Network simulation returned no result");
      expect(drawing.texts.map(({ text }) => text)).toContain(`${String(net.n_spikes)} spikes`);
      expect(canvas.getAttribute("aria-label")).toContain("E-I network of");
      const tableButton = Array.from(host.querySelectorAll("button")).find((b) => b.textContent === "Data table");
      if (!tableButton) throw new Error("Network table unavailable");
      act(() => { tableButton.click(); });
      expect(host.querySelector("caption")?.textContent).toBe("E-I network: mean rate per population");

      const models = ["PerfectIntegratorNeuron", "AdExNeuron"];
      await act(async () => { await get().runMultiSimulate(models); });
      expect(get().result).toBeNull();
      expect(host.querySelector("caption")?.textContent).toBe("Overlaid runs");
      expect(Array.from(host.querySelectorAll("tbody th"), (cell) => cell.textContent)).toEqual(models);
      for (const name of models) {
        expect(drawing.texts.some(({ text }) => text.startsWith(name + " · "))).toBe(true);
      }

      await act(async () => {
        useStudioStore.setState({ current: 800, duration: 200 });
        await get().selectModel("AdExNeuron");
        await expect.poll(() => get().result?.model_name, { timeout: 15_000 }).toBe("AdExNeuron");
      });
      const run = get().result;
      if (!run?.stats.isi_histogram) throw new Error("Expected repeated firing in the driven AdEx cell");
      act(() => { get().setActiveTab("phase"); });
      expect(drawing.texts.map(({ text }) => text)).toContain(Object.keys(run.states)[1]);
      expect(canvas.getAttribute("aria-label")).toContain("Phase portrait");
      act(() => { get().setActiveTab("isi"); });
      expect(drawing.texts.map(({ text }) => text)).toContain("ISI (ms)");
      expect(host.querySelector("caption")?.textContent).toBe("Interspike intervals per bin");
      const counts = Array.from(host.querySelectorAll("tbody tr td:last-child"), (cell) => Number(cell.textContent));
      expect(counts).toEqual(run.stats.isi_histogram.counts);
      expect(counts.reduce((sum, n) => sum + n, 0)).toBe(run.spike_count - 1);
      expect(drewNonFinite(drawing)).toBe(false);
    } finally {
      context.mockRestore();
      bounds.mockRestore();
    }
  } finally {
    act(() => { root.unmount(); });
    host.remove();
    useStudioStore.setState(initial, true);
    dom.happyDOM.settings.fetch.requestHeaders = headers;
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 65_000);

it("inspects the original run without resubmission and exports its trace with the guided f-I curve", async () => {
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
  const urls = vi.spyOn(URL, "createObjectURL");
  const responses: number[] = [];
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    await get().selectModel("PerfectIntegratorNeuron");
    await expect.poll(() => get().result?.model_name, { timeout: 15_000 }).toBe("PerfectIntegratorNeuron");
    // Start with a selected model and no trace, as before the first manual run.
    useStudioStore.setState({ result: null, resultExperimentKey: null });
    settings.interceptor = {
      afterAsyncResponse: ({ request, response }) => {
        if (new URL(request.url).pathname === "/api/models/simulate") responses.push(response.status);
        return Promise.resolve();
      },
    };
    act(() => { root.render(<App />); });
    expect(get().capabilities).toHaveLength(0);
    const pending = host.querySelector<HTMLButtonElement>('[data-card="simulation"] button');
    if (!pending) throw new Error("Missing simulation card during startup");
    act(() => { pending.click(); });
    expect(get().isSimulating).toBe(false);
    await act(async () => {
      await expect.poll(() => get().capabilities.length, { timeout: 15_000 }).toBeGreaterThan(0);
    });
    const card = host.querySelector<HTMLButtonElement>('[data-card="simulation"] button');
    const strip = host.querySelector('[data-testid="evidence-cart-strip"]');
    const download = strip?.querySelector("button");
    if (!card || !download) throw new Error("Missing operator controls");
    expect(card.textContent).toBe("Run simulation");
    expect(download.disabled).toBe(true);
    act(() => { card.click(); });
    expect(card.textContent).toBe("Inspect progress");
    act(() => { card.click(); });
    expect(document.activeElement?.id).toBe("studio-run-status");
    expect(document.activeElement?.textContent).toContain("Simulation running");
    await act(async () => {
      await expect.poll(() => get().isSimulating, { timeout: 15_000 }).toBe(false);
      await dom.happyDOM.waitUntilComplete();
    });
    const trace = get().result;
    if (!trace) throw new Error("Missing manual simulation");
    expect(strip?.textContent).toContain("simulation:1");
    expect(card.textContent).toBe("Inspect trace");
    act(() => { get().setActiveTab("fi-curve"); });
    await act(async () => { card.click(); await dom.happyDOM.waitUntilComplete(); });
    expect(responses).toEqual([200]);
    expect(get().result).toBe(trace);
    expect(get().activeTab).toBe("trace");

    const next = host.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
    if (!next) throw new Error("Missing guided controls");
    expect(next.textContent).toContain("Run f-I analysis");
    await act(async () => {
      next.click();
      await expect.poll(() => get().fiResult, { timeout: 20_000 }).not.toBeNull();
      await dom.happyDOM.waitUntilComplete();
    });
    expect(strip?.textContent).toContain("analysis:1");
    await act(async () => {
      download.click();
      await expect.poll(() => urls.mock.calls.length).toBe(1);
    });
    const file = urls.mock.calls[0]?.[0];
    if (!(file instanceof Blob)) throw new Error("Missing exported cart");
    const bundle = JSON.parse(await file.text()) as EvidenceCartExportBundle;
    expect(bundle.entry_count).toBe(2);
    expect(bundle.kind_counts).toEqual({ simulation: 1, analysis: 1 });
    expect(bundle.entries[0]?.payload).toEqual({ ...trace, source_mode: "model" });
    expect(bundle.entries[1]?.payload).toEqual({ analysis_kind: "fi_curve", result: get().fiResult,
      source_mode: "model", source_name: "PerfectIntegratorNeuron" });
    expect(await verifyEvidenceCartExportRoundTrip(bundle)).toMatchObject({ ok: true });
    expect(strip?.textContent).toContain(bundle.bundle_sha256.slice(0, 12));
  } finally {
    urls.mockRestore();
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 65_000);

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
        if (new URL(request.url).pathname !== "/api/codegen") return;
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
    const original = get().codeExperimentSha256;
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
    await expect.poll(async () => {
      await act(async () => { await dom.happyDOM.waitUntilComplete(); });
      return panel.querySelectorAll("svg rect title").length;
    }, { timeout: 15_000 }).toBe(12);
    expect(panel.textContent).toContain("tap 3: gate 1.000");
    expect(panel.textContent).toContain("12 active taps");
    await openView("candidate");
    expect(panel.querySelector('[aria-label="Import candidate package file"]')).not.toBeNull();
    await openView("fit");
    expect(panel.textContent).toContain("Selected catalogue model (PerfectIntegratorNeuron)");
    await openView("train");
    expect(panel.querySelector('[role="status"]')?.textContent).toContain("Training idle");
    await openView("review");
    expect(panel.textContent).toContain("Save or open a project");
    await openView("admin", '[data-card="evidence"] button');
    expect(panel.querySelector('[aria-label="Refresh operator status"]')).not.toBeNull();
    await openView("code");
    expect(responses).toEqual([200]);
    expect(script()).toContain(original);
    act(() => { get().setCurrent(get().current + 1); });
    expect(script()).toBeUndefined();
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
    expect(get().codeExperimentSha256).toBe(latest);
    expect(script()).toContain(latest);
    await act(async () => {
      const stale = get().runCodegen();
      get().setCurrent(get().current + 1);
      await stale;
      await dom.happyDOM.waitUntilComplete();
    });
    expect(responses).toEqual([200, 200, 200, 200]);
    expect(get().codeExperimentSha256).toBe("");
    expect(script()).toBeUndefined();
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

it("shows why a silent baseline has undefined elasticity after a real sensitivity job", async () => {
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
    useStudioStore.setState({ current: 0, sweepParam: "" });
    settings.interceptor = {
      afterAsyncResponse: ({ request, response }) => {
        if (request.method === "POST" && new URL(request.url).pathname === "/api/analysis/jobs") {
          submitted.push(response.status);
        }
        return Promise.resolve();
      },
    };

    act(() => { root.render(<App />); });
    const heading = container.querySelector<HTMLElement>("#studio-title");
    if (heading === null) throw new Error("The real workbench heading is missing.");
    const press = (key: string) => {
      heading.dispatchEvent(new KeyboardEvent("keydown", {
        key, code: key === " " ? "Space" : `Digit${key}`, bubbles: true, cancelable: true,
      }));
    };
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const submit = () => container.querySelector<HTMLButtonElement>('[data-testid="analysis-job-control-submit"]');
    act(() => { press("4"); });
    expect(submit()?.disabled).toBe(true);
    expect(container.querySelector('[data-testid="analysis-job-control-request-error"]')).not.toBeNull();
    expect(submitted).toEqual([]);
    act(() => { press("5"); });
    expect(submit()?.disabled).toBe(false);
    act(() => { submit()?.click(); });
    await expect.poll(async () => {
      await act(async () => { await dom.happyDOM.waitUntilComplete(); });
      return container.querySelector('[data-testid="analysis-job-control-error"]')?.getAttribute("data-error-code")
        ?? useStudioStore.getState().sensResult?.analysis_metadata.status;
    }, { timeout: 25_000, interval: 0 }).toBe("completed");
    expect(submitted).toHaveLength(1);
    expect(container.querySelector('[data-testid="analysis-job-control-error"]')?.textContent).toBeUndefined();
    const result = useStudioStore.getState().sensResult;
    expect(result?.analysis_metadata.status).toBe("completed");
    expect(result?.base_rate).toBe(0);
    const reason = "no spikes at the base configuration; the elasticity is undefined";
    expect(result?.sensitivities).toContainEqual(expect.objectContaining({ sensitivity: null, reason }));
    const table = Array.from(container.querySelectorAll("button")).find(button => button.textContent === "Data table");
    act(() => { table?.click(); });
    const ranking = Array.from(container.querySelectorAll("table")).find(element =>
      element.querySelector("caption")?.textContent.startsWith("Rate elasticity per parameter"));
    expect(ranking?.textContent).toContain(reason);
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = originalInterceptor;
    settings.requestHeaders = originalHeaders;
    container.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 145_000);
