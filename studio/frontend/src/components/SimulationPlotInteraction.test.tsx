// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — trace cursor geometry through the mounted workbench plot
// @vitest-environment happy-dom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { AnalysisResultMetadata, SimulateResponse } from "../api/client";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";

const initial = useStudioStore.getState();
let host: HTMLDivElement;
let root: Root;
let canvas: HTMLCanvasElement;

/** A post-step ramp makes every tooltip value independently predictable. */
function ramp(): SimulateResponse {
  const time = Array.from({ length: 1001 }, (_, i) => i + 1);
  return {
    current_trace: time.map(() => 1), time, states: { v: time }, dt: 1,
    model_name: "custom", n_steps: time.length, spikes: [], spike_count: 0,
    run_metadata: {
      dt: 1, evidence_classification: "simulation", input_sha256: "1".repeat(64), n_steps: time.length,
      result_sha256: "2".repeat(64), sample_count: time.length, schema_version: "studio.simulation-run.v1",
      source: "ode", spike_count: 0, status: "completed", state_variables: ["v"],
    },
    stats: { isi_cv: null, isi_histogram: null, isi_mean_ms: null, rate_hz: 0 },
  };
}

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => {
    useStudioStore.setState({ activeTab: "trace", result: ramp() });
    root.render(<SimulationPlot />);
  });
  const element = host.querySelector("canvas");
  if (element === null) throw new Error("Trace did not mount");
  canvas = element;
  // The 336 px time axis starts at page coordinate 72.
  canvas.getBoundingClientRect = () => new DOMRect(20, 10, 400, 300);
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
  vi.unstubAllGlobals();
});

/**
 * Dispatch a pointer gesture in page coordinates.
 *
 * @param type - Browser event.
 * @param clientX - Horizontal position.
 * @param deltaY - Signed wheel movement.
 */
function gesture(type: string, clientX: number, deltaY = 0): void {
  const init = { bubbles: true, clientX, clientY: 60, deltaY };
  act(() => {
    canvas.dispatchEvent(type === "wheel" ? Object.assign(new WheelEvent(type, init), { clientX }) : new MouseEvent(type, init));
  });
}

it("keeps the cursor sample anchored and converts a drag using only the time axis", () => {
  gesture("mousemove", 156);
  expect(host.textContent).toContain("t=251.0 step=250 v=251.00");
  gesture("wheel", 156, -1);
  gesture("mousemove", 156);
  expect(host.textContent).toContain("t=251.0 step=250 v=251.00");
  gesture("mousedown", 156);
  gesture("mousemove", 198);
  expect(host.textContent).not.toContain("step=");
  gesture("mouseup", 198);
  gesture("mousemove", 156);
  expect(host.textContent).toContain("t=151.0 step=150 v=151.00");
  gesture("dblclick", 156);
  expect(host.textContent).not.toContain("step=");
  gesture("mousemove", 156);
  expect(host.textContent).toContain("step=250 ");
});

it("discards a pending drag and previous readings on replacement or tab change", () => {
  gesture("wheel", 156, -1);
  gesture("mousedown", 156);
  act(() => { useStudioStore.setState({ result: ramp() }); });
  gesture("mousemove", 240);
  expect(host.textContent).toContain("step=500 ");
  act(() => { useStudioStore.setState({ result: ramp() }); });
  expect(host.textContent).not.toContain("step=");
  gesture("mousemove", 240);
  act(() => { useStudioStore.setState({ activeTab: "fi-curve" }); });
  expect(host.textContent).not.toContain("step=");
});

it("ignores axis margins and clears readings on pan, exit and resize", () => {
  gesture("wheel", 50, -1);
  gesture("mousedown", 156);
  gesture("mousemove", 240);
  expect(host.textContent).toContain("step=500 ");
  gesture("mousemove", 55);
  expect(host.textContent).not.toContain("step=");
  gesture("wheel", 240, -1);
  gesture("wheel", 240, 1);
  gesture("mousemove", 72);
  expect(host.textContent).toContain("step=20 ");
  act(() => { window.dispatchEvent(new Event("resize")); });
  expect(host.textContent).not.toContain("step=");
  gesture("mousemove", 240);
  gesture("mouseout", 240);
  expect(host.textContent).not.toContain("step=");
});

it("leaves blank time outside the run unlabelled and never borrows a missing state value", () => {
  act(() => { useStudioStore.setState({ result: { ...ramp(), states: { v: [7] } } }); });
  gesture("mousemove", 240);
  expect(host.textContent).toContain("step=500 v=unavailable");
  gesture("wheel", 240, 1);
  gesture("mousemove", 72);
  expect(host.textContent).not.toContain("step=");
  gesture("mousemove", 240);
  expect(host.textContent).toContain("step=500 ");
});

it("keeps a one-step interval readable and ignores gestures without a time axis", () => {
  const result = { ...ramp(), time: [1, 2], n_steps: 2, states: { v: [4, 7] }, current_trace: [1, 1] };
  act(() => { useStudioStore.setState({ result }); });
  gesture("wheel", 240, -1);
  gesture("mousedown", 156);
  gesture("mousemove", 408);
  expect(host.textContent).toContain("step=1 v=7.00");
  gesture("mouseout", 408);
  canvas.getBoundingClientRect = () => new DOMRect();
  gesture("mousemove", 72);
  expect(host.textContent).not.toContain("step=");
  canvas.getBoundingClientRect = () => new DOMRect(20, 10, 400, 300);
  act(() => { useStudioStore.setState({ result: { ...result, time: [] } }); });
  gesture("wheel", 240, -1);
  gesture("mousemove", 240);
  expect(host.textContent).not.toContain("step=");
  act(() => { useStudioStore.setState({ activeTab: "fi-curve" }); });
  gesture("wheel", 240, 1);
  gesture("mousemove", 240);
  expect(host.textContent).not.toContain("step=");
});

it("distinguishes a missing f-I measurement from silence and withdraws unmatched rates", () => {
  const metadata: AnalysisResultMetadata = {
    analysis_type: "fi_curve", evidence_classification: "analysis", input_sha256: "3".repeat(64),
    output_keys: ["currents", "rates"], result_sha256: "4".repeat(64),
    schema_version: "studio.analysis-result.v1", source: "ode", status: "completed",
  };
  const show = (currents: number[], rates: number[]) => {
    act(() => {
      useStudioStore.setState({ activeTab: "fi-curve",
        fiResult: { analysis_metadata: metadata, currents, rates } });
    });
    return canvas.getAttribute("aria-label");
  };
  expect(show([], [])).toContain("No measured points");
  const open = Array.from(host.querySelectorAll("button")).find((item) => item.textContent === "Data table");
  if (!open) throw new Error("Missing access to the measurements");
  act(() => { open.click(); });
  expect(show([2], [0])).toContain("no spikes at the sampled currents");
  expect(host.querySelector("tbody td")?.textContent).toBe("0");
  expect(show([2], [0, 70])).toContain("Unmatched currents and rates");
  expect(host.querySelector("tbody tr")).toBeNull();
  expect(show([2], [-1])).toContain("Invalid current or firing rate");
  expect(show([2, 4], [0, 70])).toContain("first firing measured at I = 4 (70 Hz)");
  expect(host.querySelector("tbody tr:last-child td")?.textContent).toBe("70");
});
