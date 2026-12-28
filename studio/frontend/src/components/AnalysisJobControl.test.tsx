// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the button and the status line of an analysis job, with jobs of the service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:net";
import { act, useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { analysisJobPhaseLabel, initialAnalysisJobState, type AnalysisJobPhase } from "../analysisJob";
import { analysisJobErrorMessage, analysisRequestMessage } from "../analysisRequestMessages";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { applyStudioPanelAnalysisPatch } from "../studioPanelAnalysisPatch";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { useStudioAnalysisJobIntegration, type UseStudioAnalysisJobIntegrationResult } from "../useStudioAnalysisJobIntegration";
import AnalysisJobControl, { decideAnalysisJobControlStart, isAnalysisJobControlSubmitEnabled } from "./AnalysisJobControl";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The running service, and an address where nobody listens. */
let origin = "", gone = "";
/** How many jobs the page has asked for. */
let submitted = 0;
/** What the answer to a simulation waits for before it reaches the page; the answer stays as it is. */
let held: Promise<void> | null = null;
let letGo: () => void = () => undefined;
let host: HTMLElement;
let root: Root;
/** What the control was last drawn with. */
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
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "POST" && request.url.endsWith("/api/analysis/jobs")) submitted += 1;
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (request.url.endsWith("/api/simulate")) await held;
    },
  };
});

/**
 * The control, joined to the store and the service as the workbench joins it.
 *
 * @returns The control.
 */
function Panel() {
  const state = useStudioStore();
  const integration = useStudioAnalysisJobIntegration({
    simulation: studioSimulationConfigInput(state), analysis: "fi_curve", sweepParam: state.sweepParam, sweepParamY: state.sweepParamY,
  }, {
    disabled: state.isSimulating,
    applyPatch: (patch) => { applyStudioPanelAnalysisPatch(patch, get, useStudioStore.setState); },
  });
  useEffect(() => { panel = integration; });
  const { busy, canSubmit, request, selectedAnalysisLabel, startJob, state: job } = integration;
  return <AnalysisJobControl busy={busy} canSubmit={canSubmit} request={request} startJob={startJob} state={job}
    selectedAnalysisLabel={selectedAnalysisLabel ?? "analysis"} />;
}

beforeEach(() => {
  submitted = 0;
  dom.happyDOM.setURL(origin);
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = -v / tau + gain * I"], threshold: "v > 1", reset: "v = 0",
    odeParams: { tau: 5, gain: 3 }, odeInit: { v: 0 }, dt: 0.1, duration: 10, current: 1, sweepParam: "tau", sweepParamY: "gain",
  });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<Panel />); });
});

afterEach(async () => {
  held = null;
  letGo();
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

/**
 * A part of the control.
 *
 * @param id - Which one.
 * @returns The part, or nothing where the control does not show it.
 */
const part = (id: string) => host.querySelector(`[data-testid="analysis-job-${id}"]`);

/** The button of the control. */
function button(): HTMLButtonElement {
  const found = part("control-submit");
  if (!(found instanceof HTMLButtonElement)) throw new Error("The control has no button.");
  return found;
}

/** What the button is: its text, whether it can be pressed, and whether it says that it is busy. */
const offers = () => [button().textContent, !button().disabled, button().getAttribute("aria-busy")];

/** The phase, as a program and as the reader is told. */
const phase = () => [part("control-phase")?.getAttribute("data-phase"), part("control-phase")?.textContent];

/** Press the button. */
const press = () => { act(() => { button().click(); }); };

/**
 * Flush responses inside act before inspecting the phase drawn by the control.
 *
 * @param name - The phase.
 */
async function reaches(name: AnalysisJobPhase): Promise<void> {
  const deadline = Date.now() + hostTime(150_000);
  do {
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 20)); });
  } while (phase()[0] !== name && Date.now() < deadline);
  expect(phase()[0]).toBe(name);
}

it("starts the job that the panel asks for, and tells how it goes until its end", async () => {
  expect([part("control-selection")?.textContent, phase(), offers()]).toEqual(["Selected: f-I curve", ["idle", "Phase: idle"], ["Run async analysis", true, "false"]]);
  expect([part("control-request-error"), part("control-error"), part("control-completed-summary")]).toEqual([null, null, null]);
  press();
  expect([phase(), offers()]).toEqual([["submitting", "Phase: submitting"], ["submitting", false, "true"]]);
  await reaches("running");
  expect(offers()).toEqual(["running", false, "true"]);
  await reaches("completed");
  expect([submitted, offers()]).toEqual([1, ["Run async analysis", true, "false"]]);
  const meta = get().fiResult?.analysis_metadata;
  expect(["type", "class", "schema", "status"].map((name) => part(`meta-${name}`)?.textContent))
    .toEqual(["fi_curve", meta?.evidence_classification, meta?.schema_version, "completed"]);
  // The strip names the result; the numbers are in the plot.
  expect(host.textContent).not.toContain("currents");
});

it("starts nothing that the service would refuse, and says why", () => {
  act(() => { useStudioStore.setState({ dt: Number.NaN }); });
  const { busy, canSubmit, request, startJob } = panel;
  if (request.ok) throw new Error("A step that is no number was taken.");
  const said = part("control-request-error");
  expect([said?.getAttribute("data-error-code"), said?.textContent, said?.getAttribute("role")])
    .toEqual([request.error, analysisRequestMessage(request.error), "alert"]);
  expect(said?.textContent).toBe("The time step must be a positive, finite number.");
  expect([offers()[1], isAnalysisJobControlSubmitEnabled({ busy, canSubmit: true, request })]).toEqual([false, false]);
  press();
  expect(decideAnalysisJobControlStart({ busy, canSubmit, request, startJob })).toBe("blocked_invalid");
  expect([submitted, phase()[0]]).toEqual([0, "idle"]);
});

it("starts nothing while the page or a job is busy", async () => {
  held = new Promise((resolve) => { letGo = resolve; });
  let run: Promise<void> = Promise.resolve();
  act(() => { run = get().runSimulation(); });
  expect([get().isSimulating, offers()]).toEqual([true, ["Run async analysis", false, "false"]]);
  expect(decideAnalysisJobControlStart(panel)).toBe("blocked_busy");
  await act(async () => {
    letGo();
    await run;
    await dom.happyDOM.waitUntilComplete();
  });
  expect(get().isSimulating).toBe(false);
  expect([submitted, offers()[1]]).toEqual([0, true]);

  // Asked twice before it is drawn again, the control hands the second start to nobody.
  const { request, startJob } = panel;
  act(() => { expect(decideAnalysisJobControlStart({ busy: false, canSubmit: true, request, startJob })).toBe("started"); });
  expect([panel.busy, decideAnalysisJobControlStart({ busy: true, canSubmit: true, request, startJob })]).toEqual([true, "blocked_busy"]);
  expect(isAnalysisJobControlSubmitEnabled({ busy: true, canSubmit: true, request })).toBe(false);
  await reaches("completed");
  expect(submitted).toBe(1);
});

it("says why a job has failed, and offers the next one", async () => {
  dom.happyDOM.setURL(gone);
  press();
  await reaches("failed");
  const said = part("control-error"), { error } = panel.state;
  if (error === null) throw new Error("The failure has no reason.");
  expect([said?.getAttribute("data-error-code"), said?.textContent, said?.getAttribute("role")]).toEqual([error, analysisJobErrorMessage(error), "alert"]);
  expect([offers(), part("control-completed-summary")]).toEqual([["Run async analysis", true, "false"], null]);
});

it.each<AnalysisJobPhase>([
  "submitting", "pending", "running", "completed", "failed", "cancelled", "timed_out", "interrupted", "unknown", "unread", "malformed",
])("has words for the phase %s", (name) => {
  const html = renderToStaticMarkup(<AnalysisJobControl busy={false} canSubmit request={{ ok: false, error: "analysis_request_dt_invalid" }}
    selectedAnalysisLabel="f-I curve" startJob={() => undefined} state={{ ...initialAnalysisJobState(), phase: name }} />);
  expect(html).toContain(`data-phase="${name}">Phase: ${analysisJobPhaseLabel(name)}<`);
  // Without a result there is nothing to sum up, whatever the phase.
  expect(html).not.toContain("analysis-job-control-completed-summary");
});
