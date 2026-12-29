// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — trace cursor geometry through the mounted workbench plot
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import type { AnalysisResultMetadata, SimulateResponse } from "../api/client";
import { completedRun, drawPlotPanel, extentOf, type Drawing } from "../plots/plotTestSupport";
import { PLOT_COLORS } from "../simulationPlotCanvas";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";

const initial = useStudioStore.getState();
let host: HTMLDivElement;
let root: Root;
let canvas: HTMLCanvasElement;
let shown: () => Drawing;
const page = window as unknown as Window;

/** A post-step ramp makes every tooltip value independently predictable. */
function ramp(): SimulateResponse {
  const time = Array.from({ length: 1001 }, (_, i) => i + 1);
  return completedRun({ v: time }, { time, dt: 1 });
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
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
  shown = drawPlotPanel(canvas, page, 400, 300);
  // The 336 px time axis starts at page coordinate 72.
  canvas.getBoundingClientRect = () => new DOMRect(20, 10, 400, 300);
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
  page.happyDOM.settings.canvasAdapter = null;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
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

/** Where the canvas shows the crosshair, or `null` where it shows none. */
function crosshair(): number | null {
  // Its dashes are the only shape in the picture of a run without a recording.
  const [rule] = shown().shapes;
  if (rule === undefined) return null;
  const { x, width } = extentOf(rule.parts);
  return Math.round(x + width / 2);
}

/** The times the canvas names as the ends of its window, or `null` for the whole run. */
function zoomed(): string | null {
  return shown().texts.map(({ text }) => /zoomed to (\S+) /.exec(text)?.[1]).find((window) => window !== undefined) ?? null;
}

it("draws the crosshair under the pointer and the window a wheel, a drag and a double click ask for", () => {
  act(() => { window.dispatchEvent(new Event("resize")); });
  expect(crosshair()).toBeNull();
  gesture("mousemove", 156);
  expect(crosshair()).toBe(136);
  gesture("wheel", 156, -1);
  // A quarter of the axis lies left of the pointer, and keeps lying there: 251 - 200 and 251 + 600.
  expect(zoomed()).toBe("51–851");
  gesture("mousemove", 160);
  expect(crosshair()).toBe(140);
  gesture("mousedown", 156);
  gesture("mousemove", 198);
  expect(zoomed()).toBe("-49–751");
  gesture("mousemove", 240);
  expect(crosshair()).toBeNull();
  gesture("mouseup", 240);
  gesture("mousemove", 240);
  expect(crosshair()).toBe(220);
  gesture("mouseout", 240);
  expect(crosshair()).toBeNull();
  gesture("dblclick", 156);
  const whole = shown();
  expect(whole.texts.some(({ text }) => text.includes("zoomed"))).toBe(false);
  expect(whole.lines.filter(({ colour }) => colour === PLOT_COLORS[0])).toHaveLength(1);
});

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

it("holds the reading by the edges with more room, so that it stays on the plot", () => {
  /** Where the reading stands for a pointer at this place of the plot. */
  const placed = (x: number, y: number) => {
    act(() => { canvas.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, clientX: 20 + x, clientY: 10 + y })); });
    const reading = Array.from(host.querySelectorAll("div")).find((element) => element.children.length === 0 && element.textContent.startsWith("t="));
    if (reading === undefined) throw new Error("The plot shows no reading");
    const { left, right, top, bottom } = reading.style;
    return { left, right, top, bottom };
  };

  expect(placed(100, 60)).toEqual({ left: "110px", right: "", top: "70px", bottom: "" });
  expect(placed(300, 60)).toEqual({ left: "", right: "110px", top: "70px", bottom: "" });
  expect(placed(300, 250)).toEqual({ left: "", right: "110px", top: "", bottom: "60px" });
  expect(placed(100, 250)).toEqual({ left: "110px", right: "", top: "", bottom: "60px" });
  // In the middle there is as much room on both sides.
  expect(placed(200, 150)).toEqual({ left: "210px", right: "", top: "160px", bottom: "" });
});

it("discards a pending drag and previous readings on replacement or tab change", () => {
  gesture("wheel", 156, -1);
  gesture("mousedown", 156);
  act(() => { useStudioStore.setState({ result: ramp() }); });
  expect(zoomed()).toBeNull();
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
  // A window inside the run has samples on both sides of it, which the margins do not show.
  gesture("wheel", 240, -1);
  for (const margin of [55, 412]) {
    gesture("mousemove", 240);
    expect(host.textContent).toContain("step=500 ");
    gesture("mousemove", margin);
    expect(host.textContent).not.toContain("step=");
  }
});

it("leaves the window alone while the panel has no width or shows another view", () => {
  gesture("wheel", 156, -1);
  expect(zoomed()).toBe("51–851");
  gesture("mousedown", 156);
  canvas.getBoundingClientRect = () => new DOMRect();
  gesture("mousemove", 198);
  gesture("wheel", 198, -1);
  canvas.getBoundingClientRect = () => new DOMRect(20, 10, 400, 300);
  act(() => { useStudioStore.setState({ activeTab: "fi-curve" }); });
  gesture("wheel", 156, -1);
  gesture("mousedown", 156);
  gesture("mousemove", 198);
  act(() => { useStudioStore.setState({ activeTab: "trace" }); });
  gesture("mousemove", 240);
  expect(zoomed()).toBe("51–851");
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

it("shows the time at the run's step and a small state at its size", () => {
  // The calcium of a Purkinje cell stays below 0.0001 while its potential is some tens of millivolts.
  const time = Array.from({ length: 1001 }, (_, i) => (i + 1) * 0.05);
  const states = { v: time.map(() => -61.0234), ca: time.map(() => 0.0000871), w: time.map(() => 0) };
  act(() => { useStudioStore.setState({ result: { ...ramp(), dt: 0.05, time, states, current_trace: time.map(() => 1) } }); });
  gesture("mousemove", 240);
  expect(host.textContent).toContain("t=25.05 step=500 v=-61.02 ca=0.0000871 w=0.00");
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
