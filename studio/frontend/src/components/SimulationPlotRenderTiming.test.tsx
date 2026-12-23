// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for the render timing mark of the plot

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { completedRun, drawPlotPanel, type Drawing } from "../plots/plotTestSupport";
import { PLOT_COLORS } from "../simulationPlotCanvas";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";

const page = window as unknown as Window;
const initial = useStudioStore.getState();
let root: Root;
let host: HTMLDivElement;
let shown: () => Drawing;

/**
 * Put the plot on the page, in a panel of this size.
 *
 * @param width - The width of the panel in CSS pixels.
 */
function mount(width = 400): void {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<SimulationPlot />); });
  shown = drawPlotPanel(host.querySelector("canvas"), page, width, 300);
}

/** Take the plot from the page. */
function unmount(): void {
  act(() => { root.unmount(); });
  host.remove();
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  useStudioStore.setState({ activeTab: "trace", result: null });
  mount();
});

afterEach(() => {
  unmount();
  useStudioStore.setState(initial, true);
  page.happyDOM.settings.canvasAdapter = null;
  performance.clearMarks();
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
});

/** The trace-drawn marks recorded so far. */
const marks = (): number => performance.getEntriesByName("studio:trace-drawn", "mark").length;

/** How many traces the canvas shows. */
const traces = (): number => shown().lines.filter(({ colour }) => colour === PLOT_COLORS[0]).length;

/**
 * Put a state into the store and let the plot draw it.
 *
 * @param state - The fields of the case.
 */
function show(state: Partial<ReturnType<typeof useStudioStore.getState>>): void {
  act(() => { useStudioStore.setState(state); });
}

/** Make the plot draw again, as a window of another size does. */
function redraw(): void {
  act(() => { window.dispatchEvent(new Event("resize")); });
}

describe("SimulationPlot render timing", () => {
  it("marks each new result's trace once, and not a redraw of the same trace", () => {
    show({ result: completedRun({ v: [0, 0.1] }) });
    expect([marks(), traces()]).toEqual([1, 1]);
    redraw();
    expect([marks(), traces()]).toEqual([1, 1]);
    show({ result: completedRun({ v: [0, 0.2] }) });
    expect([marks(), traces()]).toEqual([2, 1]);
  });

  it("marks nothing while another view, or no result, is drawn", () => {
    redraw();
    expect([marks(), traces()]).toEqual([0, 0]);
    show({ activeTab: "bifurcation", result: completedRun({ v: [0, 0.1] }) });
    expect([marks(), traces()]).toEqual([0, 0]);
  });

  it("marks a result only when its panel has room for the trace", () => {
    unmount();
    mount(99);
    show({ result: completedRun({ v: [0, 0.1] }) });
    expect(marks()).toBe(0);
    shown = drawPlotPanel(host.querySelector("canvas"), page, 400, 300);
    redraw();
    expect([marks(), traces()]).toEqual([1, 1]);
  });

  it("draws the same page and picture where the timeline takes no marks", () => {
    const result = completedRun({ v: [0, 0.1] });
    show({ result });
    const [markup, picture] = [host.innerHTML, shown()];
    unmount();
    performance.clearMarks();
    // A page without User Timing has no such method.
    Object.defineProperty(performance, "mark", { configurable: true, value: undefined });
    try {
      show({ result: null });
      mount();
      show({ result });
      expect(marks()).toBe(0);
      expect(host.innerHTML).toBe(markup);
      expect(shown()).toEqual(picture);
    } finally {
      Reflect.deleteProperty(performance, "mark");
    }
    expect(typeof performance.mark).toBe("function");
  });
});
