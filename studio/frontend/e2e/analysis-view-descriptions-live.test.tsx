// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Accessible analysis view descriptions in the mounted workbench
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, expect, it, vi } from "vitest";
import App from "../src/App";
import { validateAnalysisJobResult } from "../src/analysisJobValidation";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { useStudioStore } from "../src/stores/studio";

// Monaco installs document-level handlers for the lifetime of this DOM.
// Restore clipboard access only after all workbench interactions have ended.
const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
afterAll(() => {
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
});

it("counts each kind of point the service found in a live sweep and keeps the name with its view", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const get = useStudioStore.getState;
  const initial = get();
  const settings = dom.happyDOM.settings.fetch;
  const originalHeaders = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    // The workbench reads the service capabilities and catalogue before it offers a view.
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    await settle();

    // Choose the model from the catalogue and set the drive with the workbench's own sliders.
    const browse = Array.from(container.querySelectorAll("button")).find(button => button.textContent.trim() === "Browse models");
    if (!browse) throw new Error("The catalogue control is missing.");
    act(() => { browse.click(); });
    await settle();
    const row = Array.from(container.querySelectorAll<HTMLButtonElement>("button.model-row-select"))
      .find(item => (item.getAttribute("title") ?? "").startsWith("AdExNeuron:"));
    if (!row) throw new Error("The AdExNeuron row is missing.");
    act(() => { row.click(); });
    await expect.poll(async () => { await settle(); return get().result?.model_name ?? null; }, { timeout: 20_000, interval: 100 })
      .toBe("AdExNeuron");
    const slide = async (label: string, value: number) => {
      const slider = container.querySelector<HTMLInputElement>(`input[type="range"][aria-label="${label}"]`);
      if (!slider) throw new Error(`The ${label} slider is missing.`);
      act(() => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(slider, String(value));
        slider.dispatchEvent(new Event("input", { bubbles: true }));
      });
      await settle();
    };
    // At the strongest drive the slider offers, the resting potential decides whether the
    // neuron settles or keeps spiking, so its sweep holds both kinds of point.
    await slide("I", 100);
    await slide("T (ms)", 80);
    expect(get().current).toBe(100);
    expect(get().duration).toBe(80);
    await expect.poll(async () => { await settle(); return get().isSimulating; }, { timeout: 20_000, interval: 100 }).toBe(false);
    const heading = container.querySelector<HTMLElement>("#studio-title");
    if (heading === null) throw new Error("The workbench heading is missing.");
    const press = (key: string) => {
      act(() => { heading.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })); });
    };
    const canvasName = () => container.querySelector("canvas[aria-label]")?.getAttribute("aria-label") ?? "";
    const expectView = (view: string) => {
      const id = `studio-view-tab-${view}`;
      expect(container.querySelector('[role="tab"][aria-selected="true"]')?.id).toBe(id);
      expect(container.querySelector('main[role="tabpanel"]')?.getAttribute("aria-labelledby")).toBe(id);
    };

    // Choose the swept parameter from the Sweep X list, as a reader does.
    const sweep = Array.from(container.querySelectorAll("label"))
      .find(label => label.textContent.startsWith("Sweep X"))?.querySelector("select");
    if (!sweep) throw new Error("The sweep parameter list is missing.");
    act(() => {
      sweep.value = "v_rest";
      sweep.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(get().sweepParam).toBe("v_rest");

    press("4");
    expectView("bifurcation");
    const unrun = canvasName();
    expect(unrun).not.toContain("Extrema of");
    expect(unrun).not.toBe("");

    const submit = container.querySelector<HTMLButtonElement>('[data-testid="analysis-job-control-submit"]');
    if (!submit || submit.disabled) throw new Error("The analysis cannot be submitted.");
    act(() => { submit.click(); });
    await expect.poll(async () => {
      await act(async () => { await dom.happyDOM.waitUntilComplete(); });
      return container.querySelector('[data-testid="analysis-job-control-error"]')?.getAttribute("data-error-code")
        ?? get().bifResult?.analysis_metadata.status;
    }, { timeout: 60_000, interval: 0 }).toBe("completed");
    expect(get().error).toBeNull();
    expect(get().bifResult?.param_name).toBe("v_rest");

    // The case needs several points of each kind from the service itself;
    // stop here if the live classification no longer gives them.
    const bif = get().bifResult;
    if (!bif) throw new Error("The sweep did not reach the plot.");
    expect(bif.param_values.length).toBeGreaterThanOrEqual(5);
    expect(bif.param_values.every(Number.isFinite)).toBe(true);
    expect(validateAnalysisJobResult(bif, "bifurcation").ok).toBe(true);
    const emptied = { ...bif, param_values: [], attractors: [], attractor_kinds: [] };
    expect(validateAnalysisJobResult(emptied, "bifurcation"))
      .toEqual({ ok: false, error: "bifurcation_param_values_invalid" });
    expect(get().bifResult).toBe(bif);
    const kinds = bif.attractor_kinds ?? [];
    expect(kinds).toHaveLength(bif.param_values.length);
    const fixed = kinds.filter(kind => kind === "fixed_point").length;
    const oscillating = kinds.filter(kind => kind === "extrema").length;
    expect(fixed).toBeGreaterThanOrEqual(2);
    expect(oscillating).toBeGreaterThanOrEqual(2);
    expect(fixed + oscillating).toBe(kinds.length);

    const described = canvasName();
    expect(described.startsWith(`Extrema of ${bif.variable ?? "the first state"} swept over v_rest from `)).toBe(true);
    expect(described).toContain(`in ${String(kinds.length)} points under a ${bif.protocol ?? ""} drive: ` +
      `${String(fixed)} points settle to a fixed point; ${String(oscillating)} points show oscillation extrema. `);
    expect(described).not.toMatch(/too few samples|no point was classified/);
    expect(described.endsWith("This is a sampled sweep, not a numerical continuation.")).toBe(true);

    const tableButton = Array.from(container.querySelectorAll("button")).find(button => button.textContent === "Data table");
    if (!tableButton) throw new Error("The data table control is missing.");
    act(() => { tableButton.click(); });
    const caption = `Extrema of ${bif.variable ?? "the first state"} at each value of v_rest`;
    const sweepTable = Array.from(container.querySelectorAll("table"))
      .find(table => table.querySelector("caption")?.textContent === caption);
    if (!sweepTable) throw new Error("The sweep table is missing.");
    const bodyRows = Array.from(sweepTable.querySelectorAll("tbody tr"));
    // Each row is announced by the swept value it belongs to.
    expect(bodyRows.every(row => row.firstElementChild?.tagName === "TH"
      && row.firstElementChild.getAttribute("scope") === "row")).toBe(true);
    const rows = bodyRows.map(row => Array.from(row.querySelectorAll("th, td")).map(cell => cell.textContent));
    expect(rows).toHaveLength(bif.param_values.length);
    // A reading carries four significant digits of the server's value.
    const expectReading = (cell: string | undefined, value: number) => {
      expect(Math.abs(Number(cell) - value)).toBeLessThanOrEqual(5e-4 * Math.abs(value));
    };
    rows.forEach((cells, index) => {
      const extrema = bif.attractors[index] ?? [];
      expect(extrema.length).toBeGreaterThan(0);
      expectReading(cells[0], bif.param_values[index] ?? Number.NaN);
      const label = kinds[index] === "fixed_point" ? "fixed point" : "extrema";
      expect(cells.slice(1, 3)).toEqual([label, String(extrema.length)]);
      expectReading(cells[3], Math.min(...extrema));
      expectReading(cells[4], Math.max(...extrema));
    });

    // Another view with no result of its own never inherits the sweep's words.
    press("5");
    expectView("sensitivity");
    expect(canvasName()).not.toContain("oscillation extrema");
    expect(Array.from(container.querySelectorAll("caption")).map(item => item.textContent)).not.toContain(caption);
    press("4");
    expectView("bifurcation");
    expect(canvasName()).toBe(described);
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.requestHeaders = originalHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    container.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);
