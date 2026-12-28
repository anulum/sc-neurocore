// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for choosing parameters by a click on the heatmap

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { drawPlotPanel, type Drawing, type DrawnRect } from "../plots/plotTestSupport";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";
import { hostTime } from "../hostTime";

const { getState, setState } = useStudioStore;
const initial = getState();
const page = window as unknown as Window;
let server: CandidateTestServer | undefined;
let root: Root;
let host: HTMLDivElement;
let canvas: HTMLCanvasElement;
let shown: () => Drawing;
/** Hardware compiled for the parameters in force before a click. */
const PREVIOUS = "module previous; endmodule";

beforeAll(async () => {
  server = await startCandidateTestServer();
  page.happyDOM.setURL(server.origin);
  page.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
});
afterAll(async () => { await server?.stop(); });

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<SimulationPlot />); });
  const element = host.querySelector("canvas");
  if (element === null) throw new Error("The plot did not mount");
  canvas = element;
  shown = drawPlotPanel(canvas, page, 400, 300);
  // The canvas fills its panel, which stands somewhere on the page.
  canvas.getBoundingClientRect = () => new DOMRect(20, 10, 400, 300);
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  setState(initial, true);
  page.happyDOM.settings.canvasAdapter = null;
  Object.assign(window, { devicePixelRatio: 1 });
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
});

/**
 * Wait until the service has answered the run in progress.
 *
 * @throws {Error} When the run is still in progress after thirty seconds, or longer on a busy host.
 */
async function settled(): Promise<void> {
  const end = Date.now() + hostTime(120_000);
  while (getState().isSimulating) {
    if (Date.now() > end) throw new Error("The run did not end");
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
  }
}

/**
 * Sweep two parameters through the service and show the map.
 *
 * @param sourceMode - Whether a catalogue model or the author's equation is swept.
 * @returns The map, and its cells as the canvas shows them, row by row from the lowest.
 */
async function sweep(sourceMode: "model" | "ode") {
  // Choosing the model runs it, and it draws at random: without a seed only a fresh run is allowed.
  act(() => { setState({ trial: "fresh" }); });
  await act(async () => { await getState().selectModel("SCStochasticRateAdaptationNeuron"); });
  await settled();
  expect(getState().error).toBeNull();
  act(() => {
    setState({
      sourceMode, trial: "replay", seed: null, dt: 1, duration: 64, current: 60, protocol: "constant",
      equations: ["dv/dt = -v / tau + gain * I"], odeParams: { tau: 5, gain: 3 },
      modelParams: { f_max: 240, delta_a: 0.05, seed: 194 }, activeTab: "heatmap", verilogSrc: PREVIOUS,
      sweepParam: sourceMode === "ode" ? "tau" : "f_max", sweepParamY: sourceMode === "ode" ? "gain" : "delta_a",
    });
  });
  await act(async () => { await getState().runHeatmap(); });
  expect(getState().error).toBeNull();
  const map = getState().heatmapResult;
  if (map === null) throw new Error("No map came back");
  // Before the cells come the ground of the plot and that of its panel.
  const cells = shown().rects.filter(({ outline }) => !outline).slice(2);
  expect(cells).toHaveLength(map.x_values.length * map.y_values.length);
  return { map, cells };
}

/**
 * Click on the canvas.
 *
 * @param x - Where, in device pixels from its left edge.
 * @param y - Where, in device pixels from its top edge.
 */
function click(x: number, y: number): void {
  const init = { bubbles: true, clientX: 20 + x / window.devicePixelRatio, clientY: 10 + y / window.devicePixelRatio };
  act(() => { canvas.dispatchEvent(new MouseEvent("click", init)); });
}

/** The middle of a cell; each is drawn one CSS pixel over its neighbours. */
const middle = ({ x, y, width, height }: DrawnRect): [number, number] =>
  [x + (width - window.devicePixelRatio) / 2, y + (height - window.devicePixelRatio) / 2];

it.each([["model", 1], ["ode", 2]] as const)("runs the %s again with the values of the cell under the pointer, at %i device pixels each", async (sourceMode, ratio) => {
  Object.assign(window, { devicePixelRatio: ratio });
  const { map, cells } = await sweep(sourceMode);
  const [column, row] = [2, 3];
  const cell = cells[row * map.x_values.length + column];
  if (cell === undefined) throw new Error("The map has no such cell");

  click(...middle(cell));

  // The view changes at once, and hardware compiled for the former parameters goes.
  expect(getState()).toMatchObject({ isSimulating: true, activeTab: "trace", verilogSrc: "" });
  await settled();
  expect(getState().error).toBeNull();
  expect(sourceMode === "model" ? getState().modelParams : getState().odeParams).toMatchObject({
    [map.param_x]: map.x_values[column], [map.param_y]: map.y_values[row],
  });
  expect(getState().result?.stats.rate_hz).toBe(map.rates[row]?.[column]);
});

it("takes the outermost cells and nothing past them", async () => {
  const { map, cells } = await sweep("ode");
  const [left, bottom] = [cells[0], cells[0]];
  const [right, top] = [cells[map.x_values.length - 1], cells.at(-1)];
  if (!left || !bottom || !right || !top) throw new Error("The map has no cells");
  const { odeParams, result } = getState();
  const [x, y] = middle(left);

  click(left.x - 2, y);
  click(right.x + right.width + 1, y);
  click(x, top.y - 2);
  click(x, bottom.y + bottom.height + 1);

  expect(getState()).toMatchObject({ activeTab: "heatmap", isSimulating: false, error: null, verilogSrc: PREVIOUS });
  expect(getState().odeParams).toBe(odeParams);
  expect(getState().result).toBe(result);

  click(...middle(right));
  expect(getState().odeParams).toMatchObject({ [map.param_x]: map.x_values.at(-1), [map.param_y]: map.y_values[0] });
  await settled();

  act(() => { getState().setActiveTab("heatmap"); });
  // The first run made the map one of another experiment, which a click says.
  click(...middle(top));
  expect(getState().error).toContain("computed with other settings");
  expect(getState().odeParams).toMatchObject({ [map.param_y]: map.y_values[0] });
});

it("takes a click for a choice only on the heatmap", async () => {
  const { cells } = await sweep("ode");
  const [cell] = cells;
  if (cell === undefined) throw new Error("The map has no cells");
  const { odeParams } = getState();
  act(() => { getState().setActiveTab("trace"); });

  click(...middle(cell));

  expect(getState()).toMatchObject({ activeTab: "trace", isSimulating: false, error: null });
  expect(getState().odeParams).toBe(odeParams);
  act(() => { setState({ activeTab: "heatmap", heatmapResult: null }); });
  click(...middle(cell));
  expect(getState()).toMatchObject({ activeTab: "heatmap", isSimulating: false, error: null });
});
