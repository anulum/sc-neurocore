// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evidence bundle request lifecycle through public store
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const BUNDLE = "/api/studio/evidence/bundle";
const REFRESH = new Set(["/api/studio/operator/status", "/api/studio/jobs"]);
const cases = [["admin", "evidenceBundle", "evidenceBundleError"],
  ["project", "projectEvidenceBundle", "projectEvidenceBundleError"],
  ["compile", "compileEvidenceBundle", "compileEvidenceBundleError"],
  ["synthesis", "synthesisEvidenceBundle", "synthesisEvidenceBundleError"]] as const;
const request = { audit_limit: 10, analysis_results: [], command_replay: null,
  default_flow_attestations: [], default_flow_runs: [], include_audit: true,
  job_ids: [], model_scan_results: [], project_name: null, simulation_results: [],
  weight_restore_results: [], weight_restore_attach_results: [] };
/** The service refuses an audit limit below one (its bundle request has ge=1): a natural failing export. */
const refused = { ...request, audit_limit: 0 };
let server: CandidateTestServer | undefined;
/** Every request the page starts, recorded as it leaves. */
const departures: { method: string; path: string }[] = [];
/** Which live answers to hold; they are released unchanged. */
let holding: ((method: string, path: string) => boolean) | null = null;
/** Answers held at the moment, in arrival order. */
let held = 0;
/** Lets every held answer through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request: leaving }) => {
      departures.push({ method: leaving.method, path: new URL(leaving.url).pathname });
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request: answered }) => {
      if (!holding?.(answered.method, new URL(answered.url).pathname)) return;
      held += 1;
      await new Promise<void>((release) => { releases.push(release); });
    },
  };
}, 120_000);

beforeEach(() => {
  departures.length = 0; holding = null; held = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
});

afterEach(async () => {
  holding = null;
  for (const release of releases.splice(0)) release();
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** Wait, in real time, for a condition the live exchange settles. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + 60_000;
  while (!condition()) {
    expect(Date.now()).toBeLessThan(deadline);
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

/** Let the automatic simulation a source change schedules start and finish, so no request outlives the test. */
async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS));
  await until(() => !get().isSimulating && !get().simulationQueued);
}

/** Release every held answer. */
function release(): void {
  holding = null;
  for (const open of releases.splice(0)) open();
}

/** Switch the experiment between its two source modes. */
function changeExperiment(): void {
  get().setSourceMode(get().sourceMode === "model" ? "ode" : "model");
}

it.each(cases)("%s withdraws the old bundle during a failed rerun", async (surface, field, errorField) => {
  await get().createEvidenceBundleForSurface(surface, request);
  expect(get()[field]).not.toBeNull();
  const run = get().createEvidenceBundleForSurface(surface, refused);
  const during = get()[field];
  await run;
  expect(during).toBeNull();
  expect(get()[field]).toBeNull();
  expect(get()[errorField]).not.toBeNull();
}, 60_000);

it.each(cases.slice(1))("%s drops stale bundle success and failure", async (surface, field, errorField) => {
  for (const exported of [request, refused]) {
    holding = (method, path) => method === "POST" && path === BUNDLE;
    const run = get().createEvidenceBundleForSurface(surface, exported);
    await until(() => held === 1);
    changeExperiment();
    release(); held = 0;
    await run;
    expect(get()[field]).toBeNull();
    expect(get()[errorField]).toContain("workspace changed during export");
    await settle();
  }
}, 90_000);

it.each(cases)("%s refuses a duplicate export without state mutation", async (surface) => {
  holding = (method, path) => method === "POST" && path === BUNDLE;
  const run = get().createEvidenceBundleForSurface(surface, request);
  const state = get();
  const duplicate = get().createEvidenceBundleForSurface(surface, request);
  const after = get();
  await until(() => held === 1);
  release();
  expect(after).toBe(state);
  await run; await duplicate;
  expect(departures.filter((item) => item.method === "POST" && item.path === BUNDLE)).toHaveLength(1);
}, 60_000);

it("admin export remains valid while the selected experiment changes", async () => {
  holding = (method, path) => method === "POST" && path === BUNDLE;
  const run = get().createEvidenceBundle(request);
  await until(() => held === 1);
  changeExperiment();
  release();
  await run;
  expect(get().evidenceBundle?.job_id).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(get().evidenceBundleError).toBeNull();
}, 60_000);

it("independent surface exports can overlap", async () => {
  holding = (method, path) => method === "POST" && path === BUNDLE;
  const a = get().createEvidenceBundleForSurface("compile", request);
  const b = get().createEvidenceBundleForSurface("synthesis", request);
  await until(() => held === 2);
  release();
  await Promise.all([a, b]);
  const compiled = get().compileEvidenceBundle?.job_id;
  const synthesised = get().synthesisEvidenceBundle?.job_id;
  expect(compiled).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(synthesised).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(compiled).not.toBe(synthesised);
}, 60_000);

it("drops synthesis bundle completion after job identity changes during refresh", async () => {
  holding = (method, path) => method === "GET" && REFRESH.has(path);
  const run = get().createEvidenceBundleForSurface("synthesis", request);
  await until(() => held === 2);
  useStudioStore.setState({ latestSynthesisJobId: "sj_changed" });
  release();
  await run;
  expect(get().synthesisEvidenceBundle).toBeNull();
  expect(get().synthesisEvidenceBundleLoading).toBe(false);
}, 60_000);

it("reports the current input's own error when a refused export ends after the input became unsealable", async () => {
  holding = (method, path) => method === "POST" && path === BUNDLE;
  const run = get().createEvidenceBundleForSurface("project", refused);
  await until(() => held === 1);
  useStudioStore.setState({ dt: Number.NaN });
  release();
  await run;
  expect(get().projectEvidenceBundle).toBeNull();
  expect(get().projectEvidenceBundleError).toContain("NaN");
  expect(get().projectEvidenceBundleLoading).toBe(false);
}, 60_000);

it.each(cases)("%s clears its previous bundle context while a new export runs", async (surface) => {
  await get().createEvidenceBundleForSurface(surface, request);
  const first = get().bundleContexts[surface];
  expect(first?.jobId).toMatch(/^sj_[0-9a-f]{16}$/);
  holding = (method, path) => method === "POST" && path === BUNDLE;
  const run = get().createEvidenceBundleForSurface(surface, request);
  expect(get().bundleContexts[surface]).toBeUndefined();
  await until(() => held === 1);
  release();
  await run;
  const second = get().bundleContexts[surface];
  expect(second?.jobId).toMatch(/^sj_[0-9a-f]{16}$/);
  expect(second?.jobId).not.toBe(first?.jobId);
}, 60_000);

it("reports unsealable project input without making a request", async () => {
  useStudioStore.setState({ dt: Number.NaN });
  await get().createEvidenceBundleForSurface("project", request);
  expect(departures.filter((item) => item.method === "POST")).toEqual([]);
  expect(get().projectEvidenceBundleError).toContain("NaN");
  expect(get().projectEvidenceBundleLoading).toBe(false);
}, 60_000);

it("preserves a historical project bundle without qualifying a changed experiment", async () => {
  await get().createEvidenceBundleForSurface("project", request);
  const decisions = { trainingSkipped: false, evidenceExportSatisfied: false };
  expect(studioGuidedFlowInputs(get(), decisions).evidenceExported).toBe(true);
  const old = get().projectEvidenceBundle;
  changeExperiment();
  expect(studioGuidedFlowInputs(get(), decisions).evidenceExported).toBe(false);
  expect(get().projectEvidenceBundle).toBe(old);
}, 60_000);

it("does not count an administrative bundle as experiment export", async () => {
  await get().createEvidenceBundle(request);
  expect(get().evidenceBundle).not.toBeNull();
  expect(studioGuidedFlowInputs(get(), {
    trainingSkipped: false, evidenceExportSatisfied: false,
  }).evidenceExported).toBe(false);
}, 60_000);
