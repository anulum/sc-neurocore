// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — laboratory jobs that the service lost or no longer shows

// @vitest-environment happy-dom

import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import { loginStudioBrowserUser, logoutStudioBrowserUser } from "./api/adminApi";
import { laboratoryJob, submitFit, type FitRequestBody } from "./api/fitsApi";
import { setStudioAuthToken } from "./api/http";
import { jobReaches, loseServer, startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useLaboratoryJob } from "./useLaboratoryJob";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
let server: CandidateTestServer | null = null;
let host: HTMLDivElement;
let root: Root;
/** The path of every request that left the page. */
const requests: string[] = [];

/** A fit that keeps its worker busy for longer than any case here. */
async function longFit(): Promise<FitRequestBody> {
  const files = join(import.meta.dirname, "../e2e/fixtures");
  const recording = async (name: string) => {
    const rows = (await readFile(join(files, name), "utf8")).trim().split("\n").slice(1).map((row) => row.split(",").map(Number));
    return { name, current: rows.map(([current = NaN]) => current), observed: rows.map(([, observed = NaN]) => observed) };
  };
  const { model } = JSON.parse(await readFile(join(files, "LeakyIntegratorToFit.candidate.json"), "utf8")) as { model: Record<string, unknown> };
  return {
    schema: model,
    observable: "v", fixed: { current_gain: 1, C: 1 }, seed: 7, generations: 500, population: 100,
    domains: [{ name: "v_rest", low: -80, high: -50, scale: "linear" }, { name: "tau_m", low: 1, high: 50, scale: "log" }],
    train: [await recording("step-plus-5.csv"), await recording("step-minus-4.csv")], holdout: [await recording("step-plus-8.csv")],
  };
}

/** Submit the long fit and wait until a worker has it. */
async function runningFit(): Promise<string> {
  const { job_id } = await submitFit(await longFit());
  await jobReaches(() => laboratoryJob(job_id), "running");
  return job_id;
}

/** One laboratory as far as its job is concerned. */
function Laboratory({ storageKey }: { storageKey: string }) {
  const { status, busy, error, result } = useLaboratoryJob<unknown>(storageKey);
  return <li data-busy={busy} data-result={result !== null} data-error={error ?? ""}>{status}</li>;
}

const laboratories = () => [...host.querySelectorAll("li")].map(({ textContent: status, dataset: { busy, result, error } }) => ({ status, busy, result, error }));
const until = async (seen: () => boolean) => {
  await expect.poll(async () => {
    await act(async () => { await delay(20); });
    return seen();
  }, { timeout: 30_000, interval: 1 }).toBe(true);
};
/** Leave the page alone for longer than two of its questions are apart, and count what it asked. */
async function asked(): Promise<number> {
  await dom.happyDOM.waitUntilComplete();
  const before = requests.length;
  await act(async () => { await delay(1_000); });
  return requests.length - before;
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => { requests.push(new URL(request.url).pathname); return Promise.resolve(); },
  };
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  act(() => { root.unmount(); });
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  sessionStorage.clear();
  setStudioAuthToken(null);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  const last = server;
  server = null;
  await last?.stop();
});

it("tells that the service lost a job or cannot know its outcome, and asks no more", async () => {
  const lost = server = await startCandidateTestServer();
  dom.happyDOM.setURL(lost.origin);
  const here = await runningFit(), elsewhere = await runningFit();
  await loseServer(lost, elsewhere);
  server = null;
  server = await startCandidateTestServer(undefined, undefined, "host", undefined, undefined, lost.root);
  dom.happyDOM.setURL(server.origin);

  sessionStorage.setItem("lost-here", here);
  sessionStorage.setItem("lost-elsewhere", elsewhere);
  requests.length = 0;
  act(() => { root.render(<><Laboratory storageKey="lost-here" /><Laboratory storageKey="lost-elsewhere" /></>); });
  expect(laboratories().map(({ status, busy }) => [status, busy])).toEqual([["recovering", "true"], ["recovering", "true"]]);
  await until(() => laboratories().every(({ status }) => status !== "recovering"));
  // One question for each job is all the page has asked, before this case asks for itself.
  expect(await asked()).toBe(0);
  expect([...requests].sort()).toEqual([here, elsewhere].map((job) => `/api/fits/jobs/${job}`).sort());
  const { error: reason } = await laboratoryJob(here);
  expect(reason).toMatch(/\S/);
  // The service gives no reason for a job that may still end well where it is.
  expect((await laboratoryJob(elsewhere)).error).toBeNull();
  expect(laboratories()).toEqual([
    { status: "interrupted", busy: "false", result: "false", error: reason },
    { status: "unknown", busy: "false", result: "false", error: "" },
  ]);
}, 120_000);

it("asks no more for a job once the person's session has ended elsewhere", async () => {
  const password = crypto.randomUUID();
  server = await startCandidateTestServer(password, ["studio.admin"]);
  dom.happyDOM.setURL(server.origin);
  const { access_token: token } = await loginStudioBrowserUser("alice", password);
  setStudioAuthToken(token);
  sessionStorage.setItem("left", await runningFit());
  act(() => { root.render(<Laboratory storageKey="left" />); });
  await until(() => laboratories()[0]?.status === "running");
  expect(laboratories()).toEqual([{ status: "running", busy: "true", result: "false", error: "" }]);
  // While the job runs, the page goes on asking.
  expect(await asked()).toBeGreaterThan(0);

  await act(async () => { await logoutStudioBrowserUser(); });
  await until(() => laboratories()[0]?.status !== "running");
  expect(laboratories()[0]).toMatchObject({ status: "unavailable", busy: "false", result: "false" });
  expect(laboratories()[0]?.error).toMatch(/\S/);
  expect(await asked()).toBe(0);
}, 90_000);
