// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — sweeps that stay within what the model takes

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { fetchStudioJobs } from "../api/client";
import { hostTime } from "../hostTime";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { useStudioStore } from "./studio";
import { studioSweepLimits } from "./studioHeavyAnalysis";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

/** Wait until nothing runs any more, and nothing is about to. */
async function idle(): Promise<void> {
  await new Promise<void>((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
}

/** Open a model with a short run. */
async function open(name: string): Promise<void> {
  await get().selectModel(name);
  useStudioStore.setState({ duration: 20 });
  await idle();
  expect(get()).toMatchObject({ error: null, selectedModelName: name });
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 120_000);

afterEach(async () => {
  await idle();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = originalHeaders;
  await server?.stop();
});

it("sweeps a number of steps in whole steps", async () => {
  await open("GranuleCell");
  expect(get().modelDetail?.params.find(({ name }) => name === "sub_steps")).toMatchObject({ default: 4, range: [1, 64] });
  useStudioStore.setState({ sweepParam: "sub_steps" });
  await get().runBifurcation();
  const { bifResult, error } = get();
  expect(error).toBeNull();
  expect(bifResult?.param_values).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
}, 300_000);

it("sweeps a share up to the whole, on either axis", async () => {
  await open("GalvesLocherbachNeuron");
  const decay = get().modelDetail?.params.find(({ name }) => name === "decay");
  expect(decay).toMatchObject({ default: 0.95, range: [0, 1] });
  const other = get().modelDetail?.params.find(({ name, range }) => name !== "decay" && range !== null && get().modelParams[name] !== 0)?.name ?? "";
  useStudioStore.setState({ sweepParam: "decay", sweepParamY: other });
  await get().runHeatmap();
  const { error, heatmapResult } = get();
  expect([error, heatmapResult?.param_x, heatmapResult?.param_y]).toEqual([null, "decay", other]);
  expect(heatmapResult?.x_values).toHaveLength(15);
  expect([heatmapResult?.x_values[0], heatmapResult?.x_values.at(-1)]).toEqual([expect.closeTo(0.19, 12), 1]);
}, 300_000);

it("says that a parameter takes too few values, and starts no job", async () => {
  await open("CazellesMapNeuron");
  const before = (await fetchStudioJobs()).jobs.length;
  useStudioStore.setState({ sweepParam: "exponent", sweepParamY: "a2" });
  await get().runBifurcation();
  expect(get().error).toBe("analysis_selection_sweep_values_few");
  await get().runHeatmap();
  expect(get().error).toBe("analysis_selection_heatmap_values_x_few");
  useStudioStore.setState({ sweepParam: "a2", sweepParamY: "exponent" });
  await get().runHeatmap();
  expect(get().error).toBe("analysis_selection_heatmap_values_y_few");
  expect((await fetchStudioJobs()).jobs).toHaveLength(before);
}, 200_000);

it("knows the limits of the open model only", async () => {
  await open("GranuleCell");
  expect(studioSweepLimits(get())).toMatchObject({
    e_na: { range: [30, 100], whole: false }, h: { range: null, whole: false }, sub_steps: { range: [1, 64], whole: true },
  });
  expect(studioSweepLimits({ ...get(), sourceMode: "ode" })).toEqual({});
  expect(studioSweepLimits({ ...get(), modelDetail: null })).toEqual({});
}, 120_000);

it("knows no limits of a model whose parameters the service cannot describe", async () => {
  await get().selectModel("GLMNeuron");
  await idle();
  expect(get().modelDetail).toMatchObject({ name: "GLMNeuron", parameter_kinds: null });
  expect(studioSweepLimits(get())).toEqual({});
}, hostTime(120_000));

it("withdraws a sweep whose settings a part of the page changes before the page is busy with it", async () => {
  await open("GranuleCell");
  useStudioStore.setState({ sweepParam: "sub_steps" });
  // The first thing a run changes in the store is what it withdraws of an earlier one, and everyone who follows the store hears of it.
  const busy: boolean[] = [];
  const leave = useStudioStore.subscribe(({ isSimulating }) => {
    if (busy.push(isSimulating) === 1) useStudioStore.setState({ duration: 21 });
  });
  await get().runBifurcation();
  leave();
  // Its settings are gone, so the page is never busy with it, and says at its end that it was withdrawn.
  expect(new Set(busy)).toEqual(new Set([false]));
  expect(get()).toMatchObject({ bifResult: null, analysisExperimentKey: null, error: null, isSimulating: false, withdrawnRuns: ["bifurcation"] });
}, hostTime(300_000));
