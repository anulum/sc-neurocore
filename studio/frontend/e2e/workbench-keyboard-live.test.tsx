// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Mounted workbench shortcuts with the real simulation API
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { resolveObjectURL } from "node:buffer";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, expect, it, vi } from "vitest";
import type { ReplayPack } from "../src/api/types";
import App from "../src/App";
import { verifyEvidenceCartExportRoundTrip, type EvidenceCartExportBundle } from "../src/evidenceCart";
import SimulationPlot from "../src/components/SimulationPlot";
import { drawPlotPanel, type Drawing } from "../src/plots/plotTestSupport";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { PLOT_BG, PLOT_COLORS, PLOT_GRID } from "../src/simulationPlotCanvas";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
afterAll(() => {
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
});

/** The colour of each line that is no part of a grid, in the order they were drawn. */
const traceColours = ({ lines }: Drawing): string[] => lines.map(({ colour }) => colour).filter((colour) => colour !== PLOT_GRID);

/** The filled marks of one width, such as the dots of a raster. */
const marks = ({ rects }: Drawing, width: number) => rects.filter((rect) => !rect.outline && Math.abs(rect.width - width) < 0.001);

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
    if (!canvas) throw new Error("Plot did not mount");
    const shown = drawPlotPanel(canvas, dom, 600, 400);
    try {
      act(() => { get().setActiveTab("network"); });
      const start = host.querySelector<HTMLButtonElement>(".view-empty button");
      expect(start?.textContent).toBe("Run E-I network");
      await act(async () => {
        start?.click();
        await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
      });
      expect(get().result).toBeNull();
      const net = get().networkResult;
      if (!net) throw new Error("Network simulation returned no result");
      const network = shown();
      expect(network.texts.map(({ text }) => text)).toContain(
        `${String(net.n_spikes)} spikes, mean rates E ${String(net.mean_exc_rate)} Hz and I ${String(net.mean_inh_rate)} Hz`,
      );
      expect(marks(network, 1.5)).toHaveLength(net.n_spikes);
      expect(traceColours(network)).toEqual(["#4fc3f7", "#ff5252"]);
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
      const overlay = shown();
      expect(traceColours(overlay)).toEqual([PLOT_COLORS[0], PLOT_COLORS[1]]);
      models.forEach((name, i) => {
        expect(overlay.texts.find(({ text }) => text.startsWith(name + " · "))?.colour).toBe(PLOT_COLORS[i]);
      });

      await act(async () => {
        useStudioStore.setState({ current: 800, duration: 200 });
        await get().selectModel("AdExNeuron");
        await expect.poll(() => get().result?.model_name, { timeout: 15_000 }).toBe("AdExNeuron");
      });
      const run = get().result;
      if (!run?.stats.isi_histogram) throw new Error("Expected repeated firing in the driven AdEx cell");
      act(() => { get().setActiveTab("phase"); });
      const portrait = shown();
      expect(portrait.texts.map(({ text }) => text)).toContain(Object.keys(run.states)[1]);
      // One stroke from each sample to the next, and a dot where the orbit starts.
      expect(traceColours(portrait)).toHaveLength(run.time.length - 1);
      expect(portrait.shapes).toHaveLength(1);
      expect(canvas.getAttribute("aria-label")).toContain("Phase portrait");
      act(() => { get().setActiveTab("isi"); });
      const histogram = shown();
      expect(histogram.texts.map(({ text }) => text)).toContain("ISI (ms)");
      expect(histogram.rects.filter(({ colour }) => colour === PLOT_COLORS[0]))
        .toHaveLength(run.stats.isi_histogram.counts.filter((n) => n > 0).length);
      expect(host.querySelector("caption")?.textContent).toBe("Interspike intervals per bin");
      const counts = Array.from(host.querySelectorAll("tbody tr td:last-child"), (cell) => Number(cell.textContent));
      expect(counts).toEqual(run.stats.isi_histogram.counts);
      expect(counts.reduce((sum, n) => sum + n, 0)).toBe(run.spike_count - 1);
      act(() => { get().setActiveTab("sta"); });
      expect(host.querySelector("table")).toBeNull();
      expect(canvas.getAttribute("aria-label")).toContain("first recorded state");
      const average = host.querySelector<HTMLButtonElement>(".view-empty button");
      expect(average?.textContent).toBe("Compute STA");
      act(() => { average?.click(); });
      const sta = get().staResult;
      if (!sta) throw new Error("Expected an average of complete spike windows");
      expect(sta.time_ms[sta.time_ms.length / 2]).toBe(0);
      expect(host.querySelector("caption")?.textContent).toContain("by time relative to the spike");
      const triggered = shown();
      expect(triggered.texts.map(({ text }) => text)).toContain(
        `STA (${sta.left_out === 0 ? "" : `${String(sta.n_spikes)} of `}${String(run.spike_count)} spikes, window ±10 ms)`);
      expect(traceColours(triggered)).toEqual([PLOT_COLORS[0]]);
      await act(async () => {
        useStudioStore.setState({ current: 0 });
        await get().runSimulation();
      });
      expect(get().result?.spike_count).toBe(0);
      expect(get().staResult).toBeNull();
      act(() => { get().setActiveTab("sta"); });
      expect(host.querySelector("table")).toBeNull();
      expect(canvas.getAttribute("aria-label")).toContain("0 spikes");
      // Without an average only the ground is left on the canvas.
      expect(shown()).toMatchObject({ texts: [], rects: [{ colour: PLOT_BG, width: 600, height: 400 }], lines: [], shapes: [] });
    } finally {
      dom.happyDOM.settings.canvasAdapter = null;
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
  // The files that the page hands to the browser, taken while their addresses still hold.
  const saved: NonNullable<ReturnType<typeof resolveObjectURL>>[] = [];
  const keep = ({ target }: Event) => {
    const file = target instanceof HTMLAnchorElement ? resolveObjectURL(target.href) : undefined;
    if (file !== undefined) saved.push(file);
  };
  window.addEventListener("click", keep, true);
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
      await expect.poll(() => saved.length).toBe(1);
    });
    const [file] = saved;
    if (file === undefined) throw new Error("Missing exported cart");
    const bundle = JSON.parse(await file.text()) as EvidenceCartExportBundle;
    expect(bundle.entry_count).toBe(2);
    expect(bundle.kind_counts).toEqual({ simulation: 1, analysis: 1 });
    expect(bundle.entries[0]?.payload).toEqual({ ...trace, source_mode: "model" });
    expect(bundle.entries[1]?.payload).toEqual({ analysis_kind: "fi_curve", result: get().fiResult,
      source_mode: "model", source_name: "PerfectIntegratorNeuron" });
    expect(await verifyEvidenceCartExportRoundTrip(bundle)).toMatchObject({ ok: true });
    expect(strip?.textContent).toContain(bundle.bundle_sha256.slice(0, 12));

    const exportFile = async (id: string): Promise<NonNullable<ReturnType<typeof resolveObjectURL>>> => {
      // Happy DOM navigates to downloaded blobs. Keep the application origin as Chromium does.
      dom.happyDOM.setURL(server.origin);
      const button = host.querySelector<HTMLButtonElement>(`[data-testid="export-replay-${id}"]`);
      if (!button) throw new Error("Missing replay control");
      expect(button.disabled, button.outerHTML).toBe(false);
      const index = saved.length;
      await act(async () => {
        button.click();
        await expect.poll(() => get().error ?? saved.length, { timeout: 15_000 }).toBe(index + 1);
      });
      const replay = saved[index];
      if (replay === undefined) throw new Error("Missing replay document");
      return replay;
    };
    const pack = JSON.parse(await (await exportFile("pack")).text()) as ReplayPack;
    expect(pack.request.name).toBe("PerfectIntegratorNeuron");
    expect(pack.experiment_identity_sha256).toMatch(/^[a-f0-9]{64}$/);
    const notebook = await exportFile("notebook");
    expect(notebook.type).toBe("application/x-ipynb+json");
    const documentText = await notebook.text();
    expect(JSON.parse(documentText)).toMatchObject({ nbformat: 4 });
    expect(documentText).toContain(pack.experiment_identity_sha256);
  } finally {
    window.removeEventListener("click", keep, true);
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 65_000);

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

it("identifies the requested word format from both precision controls through the measured trace", async () => {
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
  const get = useStudioStore.getState;

  const { loader } = await import("@monaco-editor/react");
  const monaco = await import("monaco-editor");
  const lanes = monaco.editor.EditorOptions.overviewRulerLanes;
  const originalLanes = lanes.defaultValue;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    // Use the installed editor without its raster-only overview in happy-dom.
    lanes.defaultValue = 0;
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    loader.config({ monaco });
    useStudioStore.setState({ sourceMode: "ode", modelQFormat: "Q16.16" });
    await act(async () => { root.render(<App />); });
    await act(async () => {
      await expect.poll(() => get().capabilities.length, { timeout: 20_000 }).toBeGreaterThan(0);
      await expect.poll(() => get().isSimulating, { timeout: 20_000 }).toBe(false);
    });
    act(() => { get().setActiveTab("precision"); });
    const panel = container.querySelector("main");
    const canvas = panel?.querySelector("canvas");
    if (!canvas) throw new Error("Missing precision canvas");
    const shown = drawPlotPanel(canvas, dom, 600, 400);
    try {
      const check = panel?.querySelector<HTMLButtonElement>(".view-empty button");
      if (!check) throw new Error("Missing precision action");
      expect(check.textContent).toBe("Check Q16.16 precision");
      expect(canvas.getAttribute("aria-label")).toContain("Q16.16");
      const toolbar = container.querySelector('[aria-label="Code and hardware"]');
      expect(toolbar?.textContent).toContain("Check Q16.16 precision");
      await act(async () => {
        check.click();
        await expect.poll(() => get().isSimulating, { timeout: 25_000 }).toBe(false);
      });
      expect(get().error).toBeNull();
      expect(get().precResult?.arithmetic?.q_format).toBe("Q16.16");
      expect(canvas.getAttribute("aria-label")).toContain("Q16.16 candidate");
      const compared = shown();
      expect(compared.texts.some(({ text }) => text.includes("Q16.16 kernel"))).toBe(true);
      // The two runs, and below them the errors of quantised parameters and of the kernel.
      expect(traceColours(compared)).toEqual(["#4fc3f7", "#ff5252", "#b39ddb", "#ffb74d"]);
      const table = Array.from(container.querySelectorAll("button")).find(button => button.textContent === "Data table");
      act(() => { table?.click(); });
      expect(panel?.querySelector("caption")?.textContent).toContain("Q16.16 against float64");
      act(() => { get().setModelQFormat(""); });
      expect(toolbar?.textContent).toContain("Check Q8.8 precision");
      expect(panel?.querySelector("caption")?.textContent).toContain("Q16.16 against float64");
      const rerun = Array.from(container.querySelectorAll("button")).find(button => button.textContent === "Check Q8.8 precision");
      if (!rerun) throw new Error("Missing default precision action");
      await act(async () => {
        rerun.click();
        await expect.poll(() => get().isSimulating, { timeout: 25_000 }).toBe(false);
      });
      expect(get().error).toBeNull();
      expect(get().precResult?.arithmetic?.q_format).toBe("Q8.8");
      expect(panel?.querySelector("caption")?.textContent).toContain("Q8.8 against float64");
      const again = shown();
      expect(again.texts.some(({ text }) => text.includes("Q8.8 kernel"))).toBe(true);
      expect(traceColours(again)).toHaveLength(4);
    } finally {
      dom.happyDOM.settings.canvasAdapter = null;
    }
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    lanes.defaultValue = originalLanes;
    settings.interceptor = originalInterceptor;
    settings.requestHeaders = originalHeaders;
    container.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);
it("keeps the plotted measurements and table aligned through sweeps and direct analyses", async () => {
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
    if (!canvas) throw new Error("Plot did not mount");
    const shown = drawPlotPanel(canvas, dom, 600, 400);
    try {
      await act(async () => {
        useStudioStore.setState({ current: 500, duration: 80 });
        await get().selectModel("Izhikevich2007Neuron");
        await expect.poll(() => get().result?.model_name, { timeout: 20_000 }).toBe("Izhikevich2007Neuron");
      });
      const table = Array.from(host.querySelectorAll("button")).find(button => button.textContent === "Data table");
      act(() => { table?.click(); });
      expect(host.querySelector("caption")?.textContent).toContain("Trace data");
      act(() => {
        get().setSweepParam("a");
        get().setSweepParamY("b");
        get().setActiveTab("bifurcation");
      });
      expect(host.querySelector("table")).toBeNull();
      await act(async () => { await get().runBifurcation(); });
      expect(get().error).toBeNull();
      expect(get().bifResult?.param_name).toBe("a");
      expect(host.querySelector("caption")?.textContent).toContain("at each value of a");
      expect(marks(shown(), 2)).toHaveLength(get().bifResult?.attractors.flat().length ?? NaN);
      await act(async () => { await get().runHeatmap(); });
      expect(get().error).toBeNull();
      expect(host.querySelector("caption")?.textContent).toBe("Firing rate (Hz): rows b, columns a");
      expect(host.querySelectorAll("tbody tr")).toHaveLength(15);
      const map = shown();
      // One parameter along each axis, and the range of the rates above the map.
      expect(map.texts.map(({ text, upwards }) => [text, upwards])).toEqual(expect.arrayContaining([
        ["a", false], ["b", true], [expect.stringMatching(/^firing rate [0-9.]+–[0-9.]+ Hz$/), false],
      ]));
      const measured = get().heatmapResult?.rates.flat().length;
      expect(measured).toBe(225);
      // A cell for each measurement, on the ground of the plot and of its panel.
      expect(map.rects.filter(({ outline }) => !outline)).toHaveLength(225 + 2);
      await act(async () => { await get().runSensitivity(); });
      expect(get().error).toBeNull();
      expect(host.querySelector("caption")?.textContent).toContain("Rate elasticity");
      const bars = get().sensResult?.sensitivities.slice(0, 15).filter(({ sensitivity }) => sensitivity !== null && sensitivity > 0);
      expect(bars?.length).toBeGreaterThan(0);
      expect(shown().rects.filter(({ colour }) => colour === PLOT_COLORS[0])).toHaveLength(bars?.length ?? NaN);
      expect(canvas.getAttribute("aria-label")).toContain("base rate");
      await act(async () => {
        await get().runCompare({ model_name: "AdExNeuron", params: {}, duration: 80, current: 500, protocol: "constant" });
      });
      expect(get().error).toBeNull();
      expect(host.querySelector("caption")?.textContent).toBe("A/B comparison");
      expect(host.querySelector("table")?.textContent).toContain("AdExNeuron");
      expect(traceColours(shown())).toEqual([PLOT_COLORS[0], PLOT_COLORS[1]]);
      act(() => { get().setActiveTab("freq"); });
      const frequency = host.querySelector<HTMLButtonElement>(".view-empty button");
      expect(frequency?.textContent).toBe("Measure frequency response");
      await act(async () => {
        frequency?.click();
        await expect.poll(() => get().isSimulating, { timeout: 50_000 }).toBe(false);
      });
      expect(get().error).toBeNull();
      expect(host.querySelector("caption")?.textContent).toContain("Response at each drive frequency");
      // The gain above and the phase lag below.
      expect(traceColours(shown())).toEqual(["#4fc3f7", "#ce93d8"]);
      act(() => { get().setActiveTab("characterize"); });
      const characterize = host.querySelector<HTMLButtonElement>(".view-empty button");
      expect(characterize?.textContent).toBe("Characterize");
      await act(async () => {
        characterize?.click();
        await expect.poll(() => get().isSimulating, { timeout: 50_000 }).toBe(false);
      });
      expect(get().error).toBeNull();
      expect(host.querySelector("caption")?.textContent).toBe("Characterisation");
      const statuses = get().charResult?.fi_curve.statuses?.filter((status) => status === "measured");
      expect(statuses?.length).toBeGreaterThan(0);
      expect(marks(shown(), 4)).toHaveLength(statuses?.length ?? NaN);
      act(() => { get().setActiveTab("heatmap"); });
      expect(host.querySelector("caption")?.textContent).toBe("Firing rate (Hz): rows b, columns a");
      expect(shown().rects.filter(({ outline }) => !outline)).toHaveLength(225 + 2);
    } finally {
      dom.happyDOM.settings.canvasAdapter = null;
    }
  } finally {
    act(() => { root.unmount(); });
    host.remove();
    useStudioStore.setState(initial, true);
    dom.happyDOM.settings.fetch.requestHeaders = headers;
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 160_000);

it("keeps the latest trace import when older results and refusals arrive late", async () => {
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
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (new URL(request.url).pathname !== "/api/import-trace") return;
        responses.push(response.status);
        if (responses.length < 3) await hold;
      },
    };
    const samples = Array.from({ length: 12 }, (_, i) => i - 60);
    const times = samples.map((_, i) => i * i / 10);
    const original = get().result;
    let early!: Promise<void>;
    let refused!: Promise<void>;
    await act(async () => {
      early = get().importCSV(samples.join("\n"));
      await expect.poll(() => responses).toEqual([200]);
      refused = get().importCSV(samples.map((_, i) => i % 2 ? "1e308" : "-1e308").join("\n"));
      await expect.poll(() => responses).toEqual([200, 422]);
    });

    const paste = (csv: string): void => {
      const open = Array.from(host.querySelectorAll("button")).find(button => button.textContent === "Import trace");
      if (!open) throw new Error("Missing import action");
      act(() => { open.click(); });
      const input = host.querySelector("dialog textarea");
      const submit = Array.from(host.querySelectorAll<HTMLButtonElement>("dialog button")).find(button => button.textContent === "Import");
      if (!input || !submit) throw new Error("Missing import form");
      act(() => {
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(input, csv);
        input.dispatchEvent(new Event("input", { bubbles: true }));
      });
      act(() => { submit.click(); });
    };
    paste("0\n1");
    expect(get().error).toBe("Need at least 10 data points");
    paste(["time,v", ...samples.map((v, i) => `${String(times[i])},${String(v + 1)}`)].join("\n"));
    await act(async () => {
      await expect.poll(() => get().importedTrace?.time).toEqual(times);
      release();
      await Promise.all([early, refused]);
    });
    expect(responses).toEqual([200, 422, 200]);
    expect(get().importedTrace).toMatchObject({ time: times, voltage: samples.map(v => v + 1) });
    expect(get().error).toBeNull();
    expect(get().result).toBe(original);
    expect(get().activeTab).toBe("trace");
    // Another panel's alert must survive an unrelated successful import.
    await act(async () => { await get().runNullclines(); });
    expect(get().error).toContain("Nullclines need");
    await act(async () => { await get().importCSV(samples.join("\n")); });
    expect(get().error).toContain("Nullclines need");
    expect(get().importedTrace?.voltage).toEqual(samples);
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
}, 65_000);

it("only overlays nullclines on the phase portrait for their own experiment", async () => {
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
  const { loader } = await import("@monaco-editor/react");
  const monaco = await import("monaco-editor");
  const lanes = monaco.editor.EditorOptions.overviewRulerLanes;
  const originalLanes = lanes.defaultValue;
  try {
    // Use the installed editor without its raster-only overview in happy-dom.
    lanes.defaultValue = 0;
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    loader.config({ monaco });

    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const press = (label: string): void => {
      const button = Array.from(host.querySelectorAll("button")).find(item => item.textContent === label);
      if (!button || button.disabled) throw new Error("Unavailable button " + label);
      act(() => { button.click(); });
    };
    act(() => {
      useStudioStore.setState({ equations: ["dv/dt = w", "dw/dt = -v"], odeInit: { w: 0, v: 1 },
        odeParams: {}, threshold: "", reset: "", dt: 0.01, duration: 5, current: 0, protocol: "constant" });
    });
    press("ODE");
    await act(async () => {
      await expect.poll(() => get().result?.states.w?.length, { timeout: 15_000 }).toBe(500);
    });
    press("Nullclines");
    await act(async () => {
      await expect.poll(() => get().nullclineResult?.var_names, { timeout: 15_000 }).toEqual(["w", "v"]);
    });
    expect(get().error).toBeNull();
    expect(get().nullclineResult?.nullcline_0.points.length).toBeGreaterThan(0);
    expect(get().nullclineResult?.nullcline_1.points.length).toBeGreaterThan(0);
    const caption = () => host.querySelector("canvas[aria-label]")?.getAttribute("aria-label");
    expect(caption()).toContain("w-nullcline");
    press("Data table");
    expect(host.querySelector("caption")?.textContent).toContain("Phase portrait");
    const previous = get().result;
    await act(async () => {
      get().setOdeInit("v", 2);
      await expect.poll(() => get().result, { timeout: 15_000 }).not.toBe(previous);
    });
    expect(get().result?.states.v?.[0]).toBeCloseTo(2);
    expect(caption()).toContain("nullclines not computed");
    press("Nullclines");
    await act(async () => {
      await expect.poll(() => get().isSimulating, { timeout: 15_000 }).toBe(false);
    });
    expect(caption()).toContain("Phase portrait of v against w");
    expect(host.querySelector("tbody tr")?.firstElementChild?.textContent).toBe("w");
    press("Models");
    expect(get().sourceMode).toBe("model");
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    lanes.defaultValue = originalLanes;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 70_000);

it("keeps a restored project visible when earlier project lists arrive late", async () => {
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
    act(() => { root.render(<App />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const name = "restoration-order";
    const button = (label: string) => Array.from(host.querySelectorAll("button"))
      .find(item => item.getAttribute("aria-label")?.startsWith(label));
    const press = (label: string): void => {
      const control = button(label);
      if (!control || control.disabled) throw new Error("Unavailable action " + label);
      act(() => { control.click(); });
    };
    const open = "Open project " + name + " r1";
    const restore = "Restore " + name + ", deleted ";
    await act(async () => { await get().saveProjectToServer(name); });
    expect(get().error).toBeNull();
    expect(button(open)).toBeDefined();
    press("Show deleted projects");
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(button(restore)).toBeUndefined();
    press("Delete project " + name);
    await act(async () => {
      await expect.poll(() => get().deletedProjects.some(item => item.name === name)).toBe(true);
      await expect.poll(() => get().serverProjects.some(item => item.name === name)).toBe(false);
    });
    expect(button(open)).toBeUndefined();
    // Delay only delivery. Both snapshots were read from disk before the restore.
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        const path = new URL(request.url).pathname;
        if (path !== "/api/project/list" && path !== "/api/project/deleted") return;
        responses.push(response.status);
        if (responses.length <= 2) await hold;
      },
    };
    const old = Promise.all([get().listServerProjects(), get().listDeletedServerProjects()]);
    await expect.poll(() => responses.length).toBe(2);
    press(restore);
    await act(async () => {
      await expect.poll(() => get().deletedProjects.some(item => item.name === name)).toBe(false);
      await expect.poll(() => get().serverProjects.some(item => item.name === name)).toBe(true);
    });
    expect(button(open)).toBeDefined();
    expect(button(restore)).toBeUndefined();
    await act(async () => { release(); await old; });
    expect(responses).toEqual([200, 200, 200, 200]);
    expect.soft(button(restore)).toBeUndefined();
    expect(button(open)).toBeDefined();
    expect(get()).toMatchObject({ error: null, serverProjectsError: null, deletedProjectsError: null });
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
}, 65_000);
