// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for what the plot panel says beside its canvas

// @vitest-environment happy-dom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { FICurveResponse } from "../api/client";
import { completedRun } from "../plots/plotTestSupport";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";

const initial = useStudioStore.getState();
let host: HTMLDivElement;
let root: Root;

const fiResult: FICurveResponse = {
  analysis_metadata: {
    analysis_type: "fi_curve",
    evidence_classification: "analysis",
    input_sha256: "3".repeat(64),
    output_keys: ["currents", "rates"],
    result_sha256: "4".repeat(64),
    schema_version: "studio.analysis-result.v1",
    source: "ode",
    status: "completed",
  },
  currents: [0, 1],
  rates: [0, 10],
};

/**
 * Show the panel with a completed run in the store.
 *
 * @param state - The fields the case sets itself.
 */
function show(state: Partial<ReturnType<typeof useStudioStore.getState>> = {}): void {
  act(() => {
    useStudioStore.setState({ activeTab: "trace", result: completedRun({ v: [0, 0.1] }), ...state });
    root.render(<SimulationPlot />);
  });
}

/** The names of the panel's buttons. */
const buttons = (): (string | null)[] => Array.from(host.querySelectorAll("button"), (button) => button.textContent);

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
});

describe("SimulationPlot", () => {
  it("names the evidence of the run beside its trace", () => {
    show();

    for (const item of ["class simulation", "source model", "status completed", "in 1111111111", "out 2222222222"]) {
      expect(host.textContent).toContain(item);
    }
  });

  it("names the evidence of an analysis beside its view, and not that of the run", () => {
    show({ activeTab: "fi-curve", fiResult });

    for (const item of ["type fi_curve", "class analysis", "in 3333333333", "out 4444444444"]) {
      expect(host.textContent).toContain(item);
    }
    expect(host.textContent).not.toContain("class simulation");
  });

  it("says an analysis view is empty instead of passing the trace off as its result", () => {
    show({ activeTab: "bifurcation" });

    expect(host.querySelector("h2.visually-hidden")?.textContent).toBe("Bifurcation");
    const status = host.querySelector('[role="status"]');
    expect(status?.textContent).toContain("No bifurcation diagram yet");
    expect(status?.textContent).toContain("Choose a parameter in Sweep X");
    expect(host.querySelector("canvas")?.getAttribute("aria-label")).toMatch(/^Bifurcation: No bifurcation diagram yet\./);
    // The trace's own table and evidence are not offered under another view's name.
    expect(buttons()).not.toContain("Data table");
    expect(host.textContent).not.toContain("class simulation");
  });

  it("offers the action that fills an empty view, unless a run is in progress", () => {
    show({ activeTab: "network" });

    expect(host.textContent).toContain("No E-I network run yet");
    expect(buttons()).toEqual(["Run E-I network"]);
    expect(host.querySelector("button")?.disabled).toBe(false);
    show({ activeTab: "network", isSimulating: true });
    expect(host.querySelector("button")?.disabled).toBe(true);
  });

  it("opens the table of the run and puts it away again, and its button says which it is", () => {
    show();
    const button = host.querySelector("button");
    const table = () => [button?.getAttribute("aria-pressed"), host.querySelector("table")?.textContent.includes("0.1") ?? null];
    expect(button?.textContent).toBe("Data table");
    expect(table()).toEqual(["false", null]);
    act(() => { button?.click(); });
    expect(table()).toEqual(["true", true]);
    act(() => { button?.click(); });
    expect(table()).toEqual(["false", null]);
  });

  it("says in the place of the table that nothing has run yet", () => {
    show({ result: null });
    expect(buttons()).toContain("Data table");
    act(() => { Array.from(host.querySelectorAll("button")).find(({ textContent }) => textContent === "Data table")?.click(); });
    expect(host.textContent).toContain("Nothing has run yet.");
    expect(host.querySelector("table")).toBeNull();
    // The first run puts its table there.
    show();
    expect(host.textContent).not.toContain("Nothing has run yet.");
    expect(host.querySelector("table")?.textContent).toContain("0.1");
  });

  it("keeps the trace view's table and heading", () => {
    show();

    expect(host.querySelector("h2.visually-hidden")?.textContent).toBe("Trace");
    expect(buttons()).toEqual(["Data table"]);
    expect(host.querySelector('[role="status"]')).toBeNull();
  });
});
