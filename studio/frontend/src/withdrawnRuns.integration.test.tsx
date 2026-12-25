// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a run whose settings change meanwhile says in its view that it brought nothing

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "./App";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import WithdrawnRunNotice from "./components/WithdrawnRunNotice";
import { useStudioStore } from "./stores/studio";
import type { StudioState, ViewTab } from "./stores/studioTypes";
import { freshEquationWork, settledEquationsState } from "./studioEquationWork";
import { withdrawnRunText } from "./withdrawnRuns";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let hurried: CandidateTestServer | undefined;
/** An address where a service has stopped, so that a request to it fails. */
let gone = "";
let host: HTMLDivElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  // The same service with one second for each of its jobs: an analysis that takes longer ends then.
  hurried = await startCandidateTestServer(undefined, undefined, "host", undefined, 1);
  const stopped = await startCandidateTestServer();
  gone = stopped.origin;
  await stopped.stop();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 180_000);

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  useStudioStore.setState({ sourceMode: "ode", ...settledEquationsState({ ...freshEquationWork(),
    equations: ["dv/dt = v - v**3 / 3 - w + I", "dw/dt = 0.08 * (v + 0.7 - 0.8 * w)"],
    odeInit: { v: -1, w: -0.5 }, odeParams: {}, threshold: "v > 9", reset: "" }), current: 0.5, dt: 0.1, duration: 50, protocol: "constant" });
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<WithdrawnRunNotice />); });
});

/** Wait until nothing runs any more, and nothing waits for its turn. */
async function idle(): Promise<void> {
  await act(async () => {
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 200_000, interval: 25 }).toBe(false);
  });
}

afterEach(async () => {
  await idle();
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
}, 220_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
  await Promise.all([server?.stop(), hurried?.stop()]);
}, 60_000);

const region = () => host.querySelector('[data-testid="withdrawn-run"]');
const said = () => region()?.textContent;

/** A run with the view that it is for, the field of its result, and a change of its settings. */
interface Run {
  readonly view: ViewTab;
  readonly result: keyof StudioState;
  readonly prepare?: () => Promise<unknown>;
  readonly start: () => unknown;
  readonly change: Partial<StudioState>;
}

const LONGER = { duration: 60 };
/** The equations the page starts with fire and are reset, as a circuit needs it. */
const circuit = () => {
  const { equations, odeInit, odeParams, threshold, reset } = initial;
  useStudioStore.setState({ equations, odeInit, odeParams, threshold, reset });
  return Promise.resolve();
};
const population = async () => {
  await get().addPopulation("excitatory");
  get().updatePopulation(get().graphPopulations[0]?.id ?? "", { count: 1 });
};

it.each<Run>([
  { view: "precision", result: "precResult", start: () => get().runPrecision(), change: LONGER },
  { view: "phase", result: "nullclineResult", start: () => get().runNullclines(), change: LONGER },
  { view: "freq", result: "freqResult", start: () => get().runFreqResponse(), change: LONGER },
  { view: "compare", result: "compareResult", start: () => get().runCompare("AdExNeuron"), change: LONGER },
  { view: "multi", result: "multiResults", start: () => get().runMultiSimulate(["AdExNeuron"]), change: LONGER },
  { view: "network", result: "networkResult", start: () => get().runNetwork(), change: LONGER },
  { view: "characterize", result: "charResult", change: LONGER, start: () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: "AdExNeuron", modelParams: {} });
    get().runCharacterize();
  } },
  { view: "verilog", result: "compileTraceability", prepare: circuit, start: () => get().runCompile(), change: { reset: "v = -60" } },
  { view: "ir", result: "irResult", prepare: circuit, start: () => get().runBuildIR(), change: { reset: "v = -60" } },
  { view: "canvas", result: "graphSimResult", prepare: population, start: () => get().simulateGraphAction(), change: LONGER },
  { view: "canvas", result: "pipelineResult", prepare: population, start: () => get().runPipelineAction(), change: LONGER },
])("says so in the view $view, until the run is started again: $result", async ({ view, result, prepare, start, change }) => {
  await act(async () => { await prepare?.(); });
  act(() => { get().setActiveTab(view); });
  act(() => { start(); });
  expect(get()).toMatchObject({ isSimulating: true, activeTab: view, withdrawnRuns: [] });
  act(() => { useStudioStore.setState(change); });
  await idle();
  expect(get()).toMatchObject({ [result]: null, error: null, pipelineRunning: false, withdrawnRuns: [view] });
  expect(said()).toBe(withdrawnRunText(view));
  act(() => { get().setActiveTab("isi"); });
  expect(said()).toBe("");
  act(() => { get().setActiveTab(view); });
  expect(said()).toBe(withdrawnRunText(view));

  // The region stays while its words go, so that a screen reader speaks them when they come.
  const status = region();
  expect(status?.getAttribute("role")).toBe("status");
  act(() => { start(); });
  expect([get().isSimulating, said()]).toEqual([true, ""]);
  await idle();
  expect(get()).toMatchObject({ error: null, withdrawnRuns: [] });
  expect(get()[result]).not.toBeNull();
  expect(region()).toBe(status);
  expect(said()).toBe("");
}, 300_000);

it("names the run of each view, and what the phase plane adds to the simulation", () => {
  expect(withdrawnRunText("characterize")).toBe(
    "Characterization: the settings changed during the run, so its outcome is not shown. Start it again for the settings now on the page.");
  expect(withdrawnRunText("phase")).toMatch(/^Nullclines: the settings changed /);
  expect(withdrawnRunText("verilog")).toMatch(/^RTL: the settings changed /);
  expect(withdrawnRunText("canvas")).toBe(
    "The network or its settings changed during the run, so its outcome is not shown. Start it again for the network now on the page.");
});

it("says so of a run that the service never answered, instead of the refusal of settings that are gone", async () => {
  dom.happyDOM.setURL(gone);
  act(() => { void get().runCompare("AdExNeuron"); });
  act(() => { useStudioStore.setState(LONGER); });
  await idle();
  expect(get()).toMatchObject({ error: null, withdrawnRuns: ["compare"] });
  expect(said()).toBe(withdrawnRunText("compare"));
  act(() => { void get().runCompare("AdExNeuron"); });
  await idle();
  expect(get().error).not.toBeNull();
  expect(said()).toBe("");
}, 150_000);

it("says so of an analysis that runs as a job, and says why instead when the settings cannot be sent at all", async () => {
  dom.happyDOM.setURL(hurried?.origin ?? "");
  act(() => { void get().runFICurve(); });
  await expect.poll(() => get().isSimulating).toBe(true);
  act(() => { useStudioStore.setState(LONGER); });
  await idle();
  expect(get()).toMatchObject({ fiResult: null, error: null, withdrawnRuns: ["fi-curve"] });
  expect(said()).toBe(withdrawnRunText("fi-curve"));

  act(() => { void get().runFICurve(); });
  expect(get().withdrawnRuns).toEqual([]);
  act(() => { useStudioStore.setState({ dt: Number.NaN }); });
  await idle();
  expect(get()).toMatchObject({ fiResult: null, withdrawnRuns: [] });
  expect(get().error).toContain("NaN");
  expect(said()).toBe("");
}, 150_000);

it("says it of each view on its own, and nothing once another experiment is open", async () => {
  act(() => { void get().runFreqResponse(); });
  act(() => { useStudioStore.setState(LONGER); });
  await idle();
  act(() => { void get().runNetwork(); });
  act(() => { useStudioStore.setState({ duration: 80 }); });
  await idle();
  expect(get().withdrawnRuns).toEqual(["freq", "network"]);
  await act(async () => { await get().loadPreset("fpga_precision"); });
  await idle();
  act(() => { get().setActiveTab("freq"); });
  expect([get().withdrawnRuns, said()]).toEqual([[], ""]);
}, 150_000);

it("tells another person at the page nothing of a network somebody else had run", async () => {
  await act(async () => { await population(); });
  for (const start of [() => get().simulateGraphAction(), () => get().runPipelineAction()]) {
    act(() => { void start(); });
    act(() => { useStudioStore.setState({ authSession: { authenticated: true, principal_id: "ada", roles: [] } }); });
    await idle();
    expect(get()).toMatchObject({ error: null, graphSimResult: null, pipelineResult: null, pipelineRunning: false, withdrawnRuns: [] });
    act(() => { useStudioStore.setState({ authSession: null }); });
  }
}, 150_000);

it("says so on the page above the view, and not above the recordings", async () => {
  // The page opens with a model, as it does for a reader; the editor of the equations is not part of this.
  act(() => { useStudioStore.setState(initial, true); });
  await act(async () => { root.render(<App />); await Promise.resolve(); });
  await act(async () => {
    await expect.poll(() => get().capabilities.length > 0 && get().modelDetail !== null, { timeout: 60_000 }).toBe(true);
  });
  await idle();
  expect(get()).toMatchObject({ error: null, selectedModelName: get().modelDetail?.name });
  act(() => { get().runCharacterize(); });
  act(() => { useStudioStore.setState(LONGER); });
  await idle();
  expect(get()).toMatchObject({ activeTab: "characterize", charResult: null, error: null, withdrawnRuns: ["characterize"] });
  expect(host.querySelector("main > :first-child")).toBe(region());
  expect(said()).toBe(withdrawnRunText("characterize"));

  // The recordings take the place of the view, and of what is said about it.
  const recordings = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === "Recordings");
  act(() => { recordings?.click(); });
  expect([host.querySelector("main")?.getAttribute("role"), region()]).toEqual(["region", null]);
  act(() => { recordings?.click(); });
  expect(said()).toBe(withdrawnRunText("characterize"));
}, 150_000);
