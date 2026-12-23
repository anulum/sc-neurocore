// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the header says of an analysis of the service that has no result
// @vitest-environment happy-dom

import { once } from "node:events";
import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";

import { createAnalysisJobSession, type AnalysisJobSession, type AnalysisJobViewState } from "./analysisJob";
import { fetchStudioJobAtStatusRoute, submitAnalysisJob, type AnalysisJobRequestBody } from "./api/client";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import AnalysisJobControl from "./components/AnalysisJobControl";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const usual = settings.requestHeaders;
/** The usual service, and one that gives its jobs a second each. */
let server: CandidateTestServer | undefined, hurried: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let session: AnalysisJobSession, states: AnalysisJobViewState[];
/** A curve that keeps the service busy for as long as a case needs it. */
const LONG = { model_name: "AdExNeuron", dt: 0.1, duration: 5_000, i_min: 0, i_max: 50, i_steps: 50 };

beforeAll(async () => {
  [server, hurried] = await Promise.all([
    startCandidateTestServer(), startCandidateTestServer(undefined, undefined, "host", undefined, 1),
  ]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
}, 120_000);

afterEach(async () => {
  session.dispose();
  await dom.happyDOM.waitUntilComplete();
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = usual;
  await Promise.all([server?.stop(), hurried?.stop()]);
}, 60_000);

/** Start an analysis on a service. */
function start(at: string | undefined, payload: AnalysisJobRequestBody["payload"]): Promise<void> {
  dom.happyDOM.setURL(at ?? "");
  states = [];
  session = createAnalysisJobSession({
    api: { submit: submitAnalysisJob, fetchJob: fetchStudioJobAtStatusRoute }, pollIntervalMs: 50,
    onChange: (state) => { states.push(state); },
  });
  return session.startJob({ analysis: "fi_curve", payload });
}

const reaches = (phase: string) => expect.poll(() => states.at(-1)?.phase, { timeout: 60_000, interval: 10 }).toBe(phase);

/** The alert that the header shows for the newest state. */
function said(): string | undefined {
  const state = states.at(-1);
  if (state === undefined) throw new Error("The analysis has no state.");
  const page = document.createElement("div");
  page.innerHTML = renderToStaticMarkup(<AnalysisJobControl busy={false} canSubmit request={{ ok: true, value: { analysis: "fi_curve", payload: LONG } }}
    selectedAnalysisLabel="f-I curve" startJob={() => undefined} state={state} />);
  const alerts = [...page.querySelectorAll('[role="alert"]')];
  expect(alerts).toHaveLength(1);
  return alerts[0]?.textContent;
}

it("tells of a cancelled analysis that it was cancelled", async () => {
  await start(server?.origin, LONG);
  await fetch(`/api/studio/jobs/${String(states.at(-1)?.jobId)}/cancel`, { method: "POST" });
  await reaches("cancelled");
  expect(said()).toBe("The analysis was cancelled.");
}, 90_000);

it("tells of one that took too long that it was stopped", async () => {
  await start(hurried?.origin, LONG);
  await reaches("timed_out");
  expect(said()).toBe("The analysis took longer than the service allows and was stopped.");
}, 90_000);

it("does not call an analysis failed while the service does not answer", async () => {
  await start(server?.origin, LONG);
  const job = String(states.at(-1)?.jobId);
  dom.happyDOM.setURL(gone);
  await expect.poll(() => states.at(-1)?.error, { timeout: 30_000 }).not.toBeNull();
  expect(said()).toMatch(/^The service did not answer \(.+\)\. The job goes on there, and its state is asked for again\.$/);
  dom.happyDOM.setURL(server?.origin ?? "");
  await fetch(`/api/studio/jobs/${job}/cancel`, { method: "POST" });
  await reaches("cancelled");
}, 90_000);

it("names the reason of one that nobody took, without saying where it failed", async () => {
  await start(gone, LONG);
  await reaches("failed");
  const reason = states.at(-1)?.error;
  expect(reason).toBeTruthy();
  expect(said()).toBe(`The analysis failed (${String(reason)}).`);
}, 60_000);
