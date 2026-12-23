// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Heatmap selection preserves exact inactive seed inputs

// @vitest-environment happy-dom

import { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";

import type { HeatmapResponse } from "./api/client";
import { selectStudioHeatmapPoint } from "./studioHeatmapSelection";

const { getState, setState } = useStudioStore;
const initial = getState();
let server: CandidateTestServer | undefined;
beforeAll(async () => {
  server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
}, 90_000);
afterAll(async () => { await server?.stop(); });

afterEach(() => { setState(initial, true); });

/**
 * Compute a fresh grid through the Workbench and its local analysis service.
 *
 * @param sourceMode - Run catalogue dynamics or the authored equation.
 * @param axis - Substitute the model seed for one parameter when requested.
 * @returns The measured grid retained by the store.
 */
async function measure(sourceMode: "model" | "ode", axis: "x" | "y" | null = null) {
  setState({ trial: "fresh" });
  await getState().selectModel("SCStochasticRateAdaptationNeuron");
  expect(getState().modelDetail?.name).toBe("SCStochasticRateAdaptationNeuron");
  await expect.poll(() => getState().isSimulating, { timeout: 30_000 }).toBe(false);
  expect(getState().error).toBeNull();
  setState({
    sourceMode,
    equations: ["dv/dt = -v / tau + gain * I"], odeParams: { tau: 5, gain: 3 },
    modelParams: { f_max: 240, delta_a: 0.05, seed: 9223372036854775807n },
    dt: 1, duration: 64, current: 60, protocol: "constant",
    sweepParam: sourceMode === "ode" ? "tau" : axis === "x" ? "seed" : "f_max",
    sweepParamY: sourceMode === "ode" ? "gain" : axis === "y" ? "seed" : "delta_a",
    seed: axis ? 194 : null, trial: "replay",
  });
  await getState().runHeatmap();
  expect(getState().error).toBeNull();
  const map = getState().heatmapResult;
  if (!map) throw new Error("No heatmap returned");
  return map;
}

it.each(["model", "ode"] as const)("replays a measured %s cell without rounding the model seed", async (mode) => {
  const map = await measure(mode);
  await selectStudioHeatmapPoint(map, 2, 3, getState, setState);
  const state = getState();
  expect(state.error).toBeNull();
  expect(state.activeTab).toBe("trace");
  expect(state.result?.stats.rate_hz).toBe(map.rates[3]?.[2]);
  expect(mode === "model" ? state.modelParams : state.odeParams).toMatchObject({
    [map.param_x]: map.x_values[2], [map.param_y]: map.y_values[3],
  });
  if (mode === "model") {
    expect(state.result?.experiment?.randomness.seed).toBe(9223372036854775807n);
    expect(state.odeParams).toEqual({ tau: 5, gain: 3 });
  } else {
    expect(state.modelParams.seed).toBe(9223372036854775807n);
  }
}, 90_000);

it("replays a cell only while both axes of its heatmap are the chosen ones", async () => {
  const map = await measure("ode");
  const { odeParams } = getState();
  for (const [sweepParam, sweepParamY] of [["gain", "tau"], ["tau", ""], ["", "gain"]] as const) {
    setState({ sweepParam, sweepParamY, error: null });
    await selectStudioHeatmapPoint(map, 0, 0, getState, setState);
    expect(getState().error).toContain("other settings");
    expect(getState().odeParams).toBe(odeParams);
  }
  setState({ sweepParam: "tau", sweepParamY: "gain", error: null });
  await selectStudioHeatmapPoint(map, 0, 0, getState, setState);
  expect(getState().error).toBeNull();
  expect(getState().odeParams).toEqual({ tau: map.x_values[0], gain: map.y_values[0] });
}, 90_000);

it.each(["x", "y"] as const)("uses the selected %s coordinate as the only seed, and refuses a second point meanwhile", async (axis) => {
  const busy = "Another run is still in progress; start this one again when it has finished.";
  const map = await measure("model", axis);
  const pending = selectStudioHeatmapPoint(map, 2, 3, getState, setState);
  expect(getState().isSimulating).toBe(true);
  await selectStudioHeatmapPoint(map, 0, 0, getState, setState);
  expect(getState().seed).toBe(axis === "x" ? 189 : 190);
  expect(getState().error).toBe(busy);
  await pending;
  const state = getState();
  // The refusal stays after the first point's run: it reports a request that did not run.
  expect(state.error).toBe(busy);
  expect(state.modelParams.seed).toBeUndefined();
  expect(state.result?.experiment?.randomness.seed).toBe(axis === "x" ? 189 : 190);
  expect(state.result?.stats.rate_hz).toBe(map.rates[3]?.[2]);
}, 90_000);

it("refuses stale, blank and inexact cells before changing the experiment", async () => {
  const map = await measure("model", "x");
  const { modelParams, result } = getState();
  const refuse = async (cell: HeatmapResponse, expected: string) => {
    setState({ heatmapResult: cell, error: null });
    await selectStudioHeatmapPoint(cell, 0, 0, getState, setState);
    expect(getState().error).toContain(expected);
    expect(getState().modelParams).toBe(modelParams);
    expect(getState().result).toBe(result);
  };
  await refuse({ ...map, x_values: [Number.NaN] }, "finite values");
  await refuse({ ...map, x_values: [2 ** 53] }, "exact seed coordinate");
  await refuse({ ...map, rates: [[]] }, "no measured firing rate");
  const legacy = { ...map };
  delete legacy.randomness;
  await refuse(legacy, "no recorded seed");
  setState({ heatmapExperimentKey: null });
  await refuse(map, "other settings");
  expect(getState().modelParams.seed).toBe(9223372036854775807n);
}, 90_000);
