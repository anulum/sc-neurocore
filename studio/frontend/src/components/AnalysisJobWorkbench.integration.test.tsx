// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of one analysis job on a page, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { analysisJobPhaseLabel, createAnalysisJobSession, initialAnalysisJobState, type AnalysisJobViewState } from "../analysisJob";
import { buildAnalysisJobRequest, type AnalysisJobSelection } from "../analysisJobRequest";
import { fetchStudioJobRecord } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import type { StudioSimulationConfigInput } from "../studioSimulationConfig";
import { attachAnalysisJobReactBinding, useAnalysisJob, type UseAnalysisJobResult } from "../useAnalysisJob";
import AnalysisJobWorkbench from "./AnalysisJobWorkbench";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
/** The experiment the editor starts with, and a model of the catalogue. */
const equations: StudioSimulationConfigInput = { ...useStudioStore.getState(), sourceMode: "ode" };
const model: StudioSimulationConfigInput = {
  ...equations, sourceMode: "model", selectedModelName: "PerfectIntegratorNeuron", modelParams: { tau: 10, capacitance: 1 },
};
const CURVE: AnalysisJobSelection = { analysis: "fi_curve" };
let server: CandidateTestServer | undefined;
/** Every request that leaves the page, and when. */
const requests: { what: string; at: number }[] = [];
/** When the service's answer to each of them arrived. */
const answers: { what: string; at: number }[] = [];
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push({ what: `${request.method} ${new URL(request.url).pathname}`, at: performance.now() });
      return Promise.resolve();
    },
    afterAsyncResponse: ({ request }) => {
      answers.push({ what: `${request.method} ${new URL(request.url).pathname}`, at: performance.now() });
      return Promise.resolve();
    },
  };
  dom.happyDOM.setURL(server.origin);
});

beforeEach(() => {
  requests.length = 0;
  answers.length = 0;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  root.unmount();
  await dom.happyDOM.waitUntilComplete();
  host.remove();
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

const part = (id: string) => host.querySelector(`[data-testid="analysis-job-${id}"]`);
const phase = () => part("control-phase")?.getAttribute("data-phase");

/** The one button of the workbench. */
function button(): HTMLButtonElement {
  const found = part("control-submit");
  if (!(found instanceof HTMLButtonElement)) throw new Error("The workbench has no button.");
  return found;
}

/**
 * Check that the page asks the service nothing more.
 *
 * @param during - For how long, in milliseconds.
 */
async function expectSilence(during: number): Promise<void> {
  await dom.happyDOM.waitUntilComplete();
  const asked = requests.length;
  await new Promise((resolve) => { setTimeout(resolve, during); });
  expect(requests.slice(asked)).toEqual([]);
}

it.each<[string, AnalysisJobSelection]>([
  ["f-I curve", CURVE],
  ["Sensitivity", { analysis: "sensitivity" }],
  ["Bifurcation", { analysis: "bifurcation", sweep: { sweepParam: "tau", parameterValue: 10 } }],
  ["2-D sweep", {
    analysis: "heatmap", sweep: { sweepParamX: "tau", parameterValueX: 10, sweepParamY: "capacitance", parameterValueY: 2 },
  }],
])("offers the %s of a model and of equations, and asks nothing before the press", async (label, selection) => {
  for (const input of [model, equations]) {
    root.render(<AnalysisJobWorkbench key={input.sourceMode} simulationInput={input} selection={selection} selectedAnalysisLabel={label} />);
    await expect.poll(() => part("control-selection")?.textContent).toBe(`Selected: ${label}`);
    expect(part("workbench")?.contains(part("control"))).toBe(true);
    expect([phase(), part("control-phase")?.textContent]).toEqual(["idle", `Phase: ${analysisJobPhaseLabel("idle")}`]);
    expect([button().disabled, button().textContent, part("control-request-error"), part("control-error")]).toEqual([false, "Run async analysis", null, null]);
  }
  expect(requests).toEqual([]);
});

it("says why an experiment cannot be sent, until it can", async () => {
  const show = (dt: number) => {
    root.render(<AnalysisJobWorkbench simulationInput={{ ...model, dt }} selection={CURVE} selectedAnalysisLabel="f-I curve" />);
  };
  show(Number.NaN);
  await expect.poll(() => part("control-request-error")?.getAttribute("data-error-code")).toBe("analysis_request_dt_invalid");
  expect(part("control-request-error")?.textContent).toMatch(/ .*\.$/);
  expect(button().disabled).toBe(true);
  button().click();
  expect([phase(), requests]).toEqual(["idle", []]);
  show(0.1);
  await expect.poll(() => button().disabled).toBe(false);
  expect(part("control-request-error")).toBeNull();
});

it("runs one analysis at a time, from the press to its end", async () => {
  const hookOptions = { pollIntervalMs: 20 };
  root.render(<AnalysisJobWorkbench simulationInput={equations} selection={CURVE} selectedAnalysisLabel="f-I curve" hookOptions={hookOptions} />);
  await expect.poll(() => part("control-submit")).not.toBeNull();
  button().click();
  await expect.poll(phase, { interval: 5 }).toBe("running");
  expect([button().disabled, button().getAttribute("aria-busy"), button().textContent]).toEqual([true, "true", analysisJobPhaseLabel("running")]);
  button().click();
  await expect.poll(phase).toBe("completed");
  expect(part("control-completed-summary")?.textContent).toMatch(/^fi_curve · \w+ · studio\.\S+ · completed$/);
  expect([button().disabled, button().getAttribute("aria-busy"), button().textContent]).toEqual([false, "false", "Run async analysis"]);

  expect(requests.filter(({ what }) => what.startsWith("POST")).map(({ what }) => what)).toEqual(["POST /api/analysis/jobs"]);
  // It asks as often as it was told to, not twice a second: less than 400 ms can pass from an answer to the next question.
  // The shortest pause tells, since a busy host makes the others longer.
  const times = (calls: typeof requests) => calls.filter(({ what }) => what.startsWith("GET")).map(({ at }) => at);
  const asked = times(requests), heard = times(answers);
  const pauses = asked.slice(1).map((at, place) => at - (heard[place] ?? Number.NaN));
  expect(Math.min(...pauses)).toBeLessThan(400);
  await expectSilence(200);
});

it("asks nothing more about its job once it has left the page", async () => {
  root.render(<AnalysisJobWorkbench simulationInput={equations} selection={CURVE} selectedAnalysisLabel="f-I curve" />);
  await expect.poll(() => part("control-submit")).not.toBeNull();
  button().click();
  await expect.poll(phase).toBe("running");
  const job = requests.at(-1)?.what.split("/").at(-1) ?? "";
  root.render(null);
  await expect.poll(() => part("workbench")).toBeNull();
  await expectSilence(1_500);
  // The job is the service's own; it is ended here only so that it does not outlast the case.
  expect(["running", "completed"]).toContain((await fetchStudioJobRecord(job)).status);
  await fetch(`/api/studio/jobs/${job}/cancel`, { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
});

/** A view that hands its job on. */
function View({ hand }: { hand: (job: UseAnalysisJobResult) => void }) {
  const job = useAnalysisJob();
  useEffect(() => { hand(job); }, [hand, job]);
  return <output />;
}

it("starts nothing for a view that is gone", async () => {
  const jobs: UseAnalysisJobResult[] = [];
  const hand = (job: UseAnalysisJobResult) => { jobs.push(job); };
  root.render(<View hand={hand} />);
  await expect.poll(() => jobs.at(-1)).toMatchObject({ busy: false, canSubmit: true, state: initialAnalysisJobState() });
  root.render(null);
  await expect.poll(() => host.querySelector("output")).toBeNull();
  const built = buildAnalysisJobRequest(equations, CURVE);
  if (!built.ok) throw new Error(built.error);
  jobs.at(-1)?.startJob(built.value);
  await expectSilence(200);
  expect(requests).toEqual([]);
});

it("reports where a session begins, and nothing it says after it was let go", () => {
  const states: AnalysisJobViewState[] = [];
  /** How the session of the page speaks; the Studio's own falls silent by itself, a caller's need not. */
  const speak: ((state: AnalysisJobViewState) => void)[] = [];
  const binding = attachAnalysisJobReactBinding({
    createSession: (options) => {
      speak.push((state) => { options.onChange?.(state); });
      return createAnalysisJobSession(options);
    },
    onState: (state) => { states.push(state); },
  });
  expect(states).toEqual([initialAnalysisJobState()]);
  expect(binding.getState()).toEqual(initialAnalysisJobState());
  const running: AnalysisJobViewState = { ...initialAnalysisJobState(), phase: "running", jobId: "sj_1" };
  speak[0]?.(running);
  expect(states).toEqual([initialAnalysisJobState(), running]);
  binding.dispose();
  speak[0]?.({ ...running, phase: "completed" });
  expect(states).toEqual([initialAnalysisJobState(), running]);
  expect(requests).toEqual([]);

  // Nobody has to listen.
  const unheard = attachAnalysisJobReactBinding({});
  expect(unheard.getState()).toEqual(initialAnalysisJobState());
  unheard.dispose();
});
