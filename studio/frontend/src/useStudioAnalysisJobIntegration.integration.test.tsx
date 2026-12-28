// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the jobs of the analysis panel beside everything else on the page, on a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:net";
import { act, useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { initialAnalysisJobState } from "./analysisJob";
import type { AnalysisJobKind } from "./api/client";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import { panelAnalysisOnView, SAME_ANALYSIS_REFUSAL } from "./panelAnalysis";
import { studioRunRefusalState } from "./studioAnalysisState";
import { studioAnalysisKey } from "./studioExperimentKey";
import { applyStudioPanelAnalysisPatch } from "./studioPanelAnalysisPatch";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import {
  applyCompletedAnalysisJobResult, useStudioAnalysisJobIntegration, type UseStudioAnalysisJobIntegrationResult,
} from "./useStudioAnalysisJobIntegration";
import { hostTime } from "./hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** What a page of the service itself says; the service takes no request that changes something without it. */
const ownPage = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
let server: CandidateTestServer | undefined;
/** The running service, and an address where nobody listens. */
let origin = "", gone = "";
/** Every request that left the page. */
const requests: string[] = [];
/** What the answer to a simulation waits for before it reaches the page; the answer stays as it is. */
let held: Promise<void> | null = null;
let host: HTMLElement;
let root: Root;
/** What the panel has from the hook since it was last drawn. */
let panel: UseStudioAnalysisJobIntegrationResult;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (request.url.endsWith("/api/simulate")) await held;
    },
  };
});

/**
 * The analysis panel, as the workbench joins it to the store.
 *
 * @param props - The analysis it shows, and whether the service offers it.
 * @returns The name of the analysis.
 */
function Panel({ analysis, offered = true }: { analysis: AnalysisJobKind; offered?: boolean }) {
  const state = useStudioStore();
  const integration = useStudioAnalysisJobIntegration({
    simulation: studioSimulationConfigInput(state), analysis, sweepParam: state.sweepParam, sweepParamY: state.sweepParamY,
  }, {
    disabled: state.isSimulating, capabilityEnabled: offered, mayStart: () => studioRunRefusalState(get()) === null,
    applyPatch: (patch) => { applyStudioPanelAnalysisPatch(patch, get, useStudioStore.setState); },
  });
  useEffect(() => { panel = integration; });
  return <output>{integration.selectedAnalysisLabel}</output>;
}

/** Draw the panel for an analysis. */
const show = (analysis: AnalysisJobKind, offered = true) => { act(() => { root.render(<Panel analysis={analysis} offered={offered} />); }); };

beforeEach(() => {
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = ownPage;
  requests.length = 0;
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = -v / tau + gain * I"], threshold: "v > 1", reset: "v = 0",
    odeParams: { tau: 5, gain: 3 }, odeInit: { v: 0 }, dt: 0.1, duration: 10, current: 1, sweepParam: "tau", sweepParamY: "gain",
  });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  show("fi_curve");
});

afterEach(async () => {
  held = null;
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  try {
    await server?.stop();
  } finally {
    if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
    else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  }
});

/** Start what the panel shows, as often as asked before it is drawn again. */
function start(times = 1): void {
  const { request, startJob } = panel;
  if (!request.ok) throw new Error(request.error);
  act(() => { for (let n = 0; n < times; n++) startJob(request.value); });
}

/**
 * Flush each update from the service before reading the panel. A separate
 * polling timer would let responses update React between two calls to act.
 *
 * @param ready - Condition the caller will assert after rendering.
 * @param reference - Maximum wait in milliseconds on a free processor.
 * @param tick - How frequently to inspect the rendered result, in milliseconds.
 */
async function waitForPanel(ready: () => boolean, reference: number, tick = 50): Promise<void> {
  const deadline = Date.now() + hostTime(reference);
  do {
    await act(async () => { await new Promise(resolve => setTimeout(resolve, tick)); });
  } while (!ready() && Date.now() < deadline);
}

/** Wait until the job of the panel is in a phase. */
async function reaches(phase: string): Promise<void> {
  await waitForPanel(() => panel.state.phase === phase, 150_000);
  expect(panel.state.phase).toBe(phase);
}

/** Read the job number as soon as the page receives its submission receipt. */
async function waitForReceipt(): Promise<void> {
  await waitForPanel(() => panel.state.jobId !== null, 120_000, 5);
  expect(panel.state.jobId).not.toBeNull();
}

/** How many jobs the page has asked for. */
const submitted = () => requests.filter((request) => request === "POST /api/analysis/jobs").length;

/** Run what is on the page while the service takes the page for another one, and give the sentence of its refusal. */
async function refusedRun(): Promise<string> {
  settings.requestHeaders = [];
  await act(async () => { await get().runSimulation(); });
  settings.requestHeaders = ownPage;
  const { error } = get();
  if (error === null) throw new Error("The run was not refused.");
  return error;
}

it("runs once however often it is started, and puts the result on the page with what it was computed from", async () => {
  expect([host.textContent, panel.canSubmit]).toEqual(["f-I curve", true]);
  start(2);
  expect([panel.busy, panel.canSubmit]).toEqual([true, false]);
  await reaches("completed");
  expect(submitted()).toBe(1);
  expect(get().fiResult?.analysis_metadata).toMatchObject({ analysis_type: "fi_curve", source: "ode", status: "completed" });
  expect(get()).toMatchObject({
    activeTab: "fi-curve", error: null, isSimulating: false, stageFailure: null,
    analysisExperimentKey: studioAnalysisKey(studioSimulationConfigInput(get()), "fi_curve", get()),
  });
  expect([panel.busy, panel.canSubmit, panel.state.error]).toEqual([false, true, null]);
});

/** The identity of an analysis of what is on the page. */
const keyOf = (kind: AnalysisJobKind) => studioAnalysisKey(studioSimulationConfigInput(get()), kind, get());

it("is not started once more by the store while it runs, and the message for that goes with it", async () => {
  // Both are pressed before the page is drawn again.
  let second: Promise<void> = Promise.resolve();
  const { request, startJob } = panel;
  if (!request.ok) throw new Error(request.error);
  act(() => {
    startJob(request.value);
    expect(get().panelAnalysis).toEqual({ experiment: keyOf("fi_curve"), kind: "fi_curve" });
    second = get().runFICurve();
  });
  await act(async () => { await second; });
  expect(get()).toMatchObject({ error: SAME_ANALYSIS_REFUSAL, isSimulating: false, stageFailure: null });
  await reaches("completed");
  expect(submitted()).toBe(1);
  expect(get()).toMatchObject({ error: null, panelAnalysis: null, analysisExperimentKey: keyOf("fi_curve") });
  expect(get().fiResult).not.toBeNull();

  // Once it has ended, the store may compute it again.
  await act(async () => { await get().runFICurve(); });
  expect([submitted(), get().error]).toEqual([2, null]);
});

it("is not started while the store runs one, even before the page is drawn again", async () => {
  const { request, startJob } = panel;
  if (!request.ok) throw new Error(request.error);
  let first: Promise<void> = Promise.resolve();
  act(() => {
    first = get().runFICurve();
    startJob(request.value);
  });
  await act(async () => { await first; });
  expect([submitted(), panel.state.phase, get().panelAnalysis, get().error]).toEqual([1, "idle", null, null]);
  expect(get().fiResult).not.toBeNull();
});

it("leaves the store free for another analysis, and for the same one with other settings", async () => {
  start();
  await act(async () => { await get().runBifurcation(); });
  expect([submitted(), get().error, get().bifResult === null]).toEqual([2, null, false]);
  await reaches("completed");
  start();
  act(() => { useStudioStore.setState({ duration: 20 }); });
  await act(async () => { await get().runFICurve(); });
  expect([submitted(), get().error]).toEqual([4, null]);
  await reaches("completed");
});

it("holds nothing back while its state is not known, and does again once it is", async () => {
  // Long enough to be still running when the service is heard of again.
  act(() => { useStudioStore.setState({ dt: 0.01, duration: 20_000 }); });
  const running = { experiment: keyOf("fi_curve"), kind: "fi_curve" };
  start();
  await waitForReceipt();
  dom.happyDOM.setURL(gone);
  await reaches("unknown");
  expect(get().panelAnalysis).toBeNull();
  dom.happyDOM.setURL(origin);
  await reaches("running");
  expect(get().panelAnalysis).toEqual(running);
  // A panel that has left the page follows nothing.
  act(() => { root.render(<></>); });
  expect(get().panelAnalysis).toBeNull();
  expect((await fetch(`/api/studio/jobs/${String(panel.state.jobId)}/cancel`, { method: "POST" })).ok).toBe(true);
});

it("is not started where the service does not offer it, nor with settings that are no longer on the page", () => {
  const { request } = panel;
  if (!request.ok) throw new Error(request.error);
  act(() => { useStudioStore.setState({ duration: 20 }); });
  act(() => { panel.startJob(request.value); });
  show("fi_curve", false);
  expect([host.textContent, panel.disabled, panel.canSubmit, panel.request.ok]).toEqual(["f-I curve", true, false, true]);
  start();
  expect([submitted(), panel.state.phase]).toEqual([0, "idle"]);
});

it("does not put a result on the page once its settings are others", async () => {
  start();
  act(() => { useStudioStore.setState({ duration: 20 }); });
  await reaches("completed");
  expect(get()).toMatchObject({ fiResult: null, analysisExperimentKey: null });
});

it("does not put a sweep on the page once another parameter is chosen for it", async () => {
  show("bifurcation");
  expect(panelAnalysisOnView(get())).toBe(false);
  start();
  const running = [panelAnalysisOnView(get())];
  // The second parameter is none of this sweep's.
  for (const change of [{ sweepParamY: "tau" }, { sweepParam: "gain" }]) {
    act(() => { useStudioStore.setState(change); });
    running.push(panelAnalysisOnView(get()));
  }
  expect(running).toEqual([true, true, false]);
  await reaches("completed");
  expect(get()).toMatchObject({ bifResult: null, analysisExperimentKey: null });
});

it("says which parameter a sweep still needs, and puts its result on the page once it is chosen", async () => {
  act(() => { useStudioStore.setState({ sweepParamY: "" }); });
  show("heatmap");
  expect(panel).toMatchObject({ selection: null, selectedAnalysisLabel: null, disabled: true, canSubmit: false });
  expect(panel.request).toEqual({ ok: false, error: panel.selectionError });
  expect(panel.selectionError).toBeTruthy();
  act(() => { useStudioStore.setState({ sweepParamY: "gain" }); });
  expect(panel.selectionError).toBeNull();
  start();
  await reaches("completed");
  const key = studioAnalysisKey(studioSimulationConfigInput(get()), "heatmap", get());
  expect(get()).toMatchObject({ heatmapResult: { param_x: "tau", param_y: "gain" }, analysisExperimentKey: key, heatmapExperimentKey: key });
});

it("starts nothing for equations that have no identity, and shows no result once they have none", async () => {
  const [equation = ""] = get().equations;
  start();
  // One half of a surrogate pair can be typed, but not sealed.
  act(() => { useStudioStore.setState({ equations: [`${equation} # \ud83e`] }); });
  expect(panelAnalysisOnView(get())).toBe(false);
  await reaches("completed");
  expect(get()).toMatchObject({ fiResult: null, analysisExperimentKey: null });
  start();
  expect([submitted(), panel.state.phase]).toEqual([1, "completed"]);
  expect(get().stageFailure).toMatchObject({ stage: "analyse" });

  // The page takes the next one as before.
  act(() => { useStudioStore.setState({ equations: [equation] }); });
  start();
  await waitForPanel(() => get().fiResult?.analysis_metadata.status === "completed", 120_000);
  expect(get().fiResult?.analysis_metadata.status).toBe("completed");
  expect(submitted()).toBe(2);
});

it("takes a job's result only when it has ended and is of the analysis that was asked for", async () => {
  const patches: unknown[] = [];
  const applyPatch = (patch: unknown) => { patches.push(patch); };
  expect(applyCompletedAnalysisJobResult({ kind: "fi_curve", state: initialAnalysisJobState(), applyPatch })).toEqual({ applied: false, error: null });
  expect(patches).toEqual([]);
  start();
  await reaches("completed");
  const refused = applyCompletedAnalysisJobResult({ kind: "heatmap", state: panel.state, applyPatch });
  expect(refused.applied).toBe(false);
  expect(refused.error).toBeTruthy();
  expect(patches).toMatchObject([{ error: expect.stringContaining(refused.error ?? "") as string, isSimulating: false }]);
  expect(applyCompletedAnalysisJobResult({ kind: "fi_curve", state: panel.state })).toEqual({ applied: true, error: null });
});

it("puts a result under its own name while the panel shows another analysis, whose parameters it does not have", async () => {
  start();
  show("heatmap");
  act(() => { useStudioStore.setState({ sweepParam: "gain", sweepParamY: "tau" }); });
  await reaches("completed");
  expect(get().fiResult?.analysis_metadata.analysis_type).toBe("fi_curve");
  expect(get().heatmapResult).toBeNull();
});

it.each([["before", false], ["after", true]] as const)("leaves a run alone that ends %s the job", async (_name, later) => {
  let release: () => void = () => undefined;
  if (later) held = new Promise((resolve) => { release = resolve; });
  start();
  let run: Promise<void> = Promise.resolve();
  act(() => { run = get().runSimulation(); });
  expect(get().isSimulating).toBe(true);
  if (!later) await act(async () => { await run; });
  await reaches("completed");
  expect([get().isSimulating, get().result === null, get().fiResult === null]).toEqual([later, later, false]);
  release();
  await act(async () => { await run; });
  expect([get().isSimulating, get().result === null, get().fiResult === null, get().error]).toEqual([false, false, false, null]);
});

it("leaves the reason on the page why a run was refused, and gives its own beside it", async () => {
  start();
  const reason = await refusedRun();
  await reaches("completed");
  expect([get().error, get().fiResult === null, panel.state.error]).toEqual([reason, false, null]);

  // Nobody takes the next one.
  dom.happyDOM.setURL(gone);
  start();
  await reaches("failed");
  expect(panel.state.error).toBeTruthy();
  expect(panel.state.error).not.toBe(reason);
  expect(get().error).toBe(reason);

  // One that somebody ends is no result either, and the panel is free for the next.
  dom.happyDOM.setURL(origin);
  start();
  await waitForReceipt();
  await act(async () => {
    expect((await fetch(`/api/studio/jobs/${String(panel.state.jobId)}/cancel`, { method: "POST" })).ok).toBe(true);
  });
  await reaches("cancelled");
  expect([get().error, panel.canSubmit, panel.state.error === null]).toEqual([reason, true, false]);
  start();
  await reaches("completed");
  expect(panel.state.error).toBeNull();
});
