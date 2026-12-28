// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a laboratory's job from its submission to its end, and jobs that the service lost or no longer shows

// @vitest-environment happy-dom

import { execFile } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createServer, request as httpRequest } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";

import type { Window } from "happy-dom";
import { act, useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loginStudioBrowserUser, logoutStudioBrowserUser } from "./api/adminApi";
import { laboratoryJob, submitFit, type FitRequestBody } from "./api/fitsApi";
import { setStudioAuthToken } from "./api/http";
import { jobReaches, loseServer, startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { failureText } from "./failureText";
import { useLaboratoryJob } from "./useLaboratoryJob";
import { hostTime } from "./hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
let server: CandidateTestServer | null = null;
let host: HTMLDivElement;
let root: Root;
/** What the hook gave the laboratory drawn last. */
let job: ReturnType<typeof useLaboratoryJob<unknown>>;
/** The method and path of every request that left the page. */
const requests: string[] = [];
/** The mark of a request from the page's own origin, without which the service takes no request that changes something. */
const OWN = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
/** A request, or the answer to one, that waits on its way until it is let go; nothing in it is read or changed. */
let held: { what: string; answer: boolean; arrived: () => void; until: Promise<void> } | null = null;

/**
 * Hold the next request of a kind, or its answer.
 *
 * @param what - Its method and path.
 * @param answer - Whether the answer is held instead of the request.
 * @returns When it is held, and what lets it go.
 */
function hold(what: string, answer = false): { arrived: Promise<void>; letGo: () => void } {
  let letGo: () => void = () => undefined, arrived: () => void = () => undefined;
  const until = new Promise<void>((resolve) => { letGo = resolve; });
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  held = { what, answer, arrived, until };
  holding.push(letGo);
  return { arrived: reached, letGo };
}
/** Lets everything go that a case has held. */
const holding: (() => void)[] = [];
/** Wait with a request or an answer that is to be held. */
async function pass(what: string, answer: boolean): Promise<void> {
  if (held?.what !== what || held.answer !== answer) return;
  const { arrived, until } = held;
  held = null;
  arrived();
  await until;
}

/**
 * A fit of a model to recordings.
 *
 * @param size - How long it takes: the default keeps its worker busy for longer than any case here.
 * @returns The request.
 */
async function fit(size: { generations: number; population: number; seed?: number } = { generations: 500, population: 100 }): Promise<FitRequestBody> {
  const files = join(import.meta.dirname, "../e2e/fixtures");
  const recording = async (name: string) => {
    const rows = (await readFile(join(files, name), "utf8")).trim().split("\n").slice(1).map((row) => row.split(",").map(Number));
    return { name, current: rows.map(([current = NaN]) => current), observed: rows.map(([, observed = NaN]) => observed) };
  };
  const { model } = JSON.parse(await readFile(join(files, "LeakyIntegratorToFit.candidate.json"), "utf8")) as { model: Record<string, unknown> };
  return {
    schema: model,
    observable: "v", fixed: { current_gain: 1, C: 1 }, seed: 7, ...size,
    domains: [{ name: "v_rest", low: -80, high: -50, scale: "linear" }, { name: "tau_m", low: 1, high: 50, scale: "log" }],
    train: [await recording("step-plus-5.csv"), await recording("step-minus-4.csv")], holdout: [await recording("step-plus-8.csv")],
  };
}

/** Submit the long fit and wait until a worker has it. */
async function runningFit(): Promise<string> {
  const { job_id } = await submitFit(await fit());
  await jobReaches(() => laboratoryJob(job_id), "running");
  return job_id;
}

/** One laboratory as far as its job is concerned. */
function Laboratory({ storageKey }: { storageKey: string }) {
  const seen = useLaboratoryJob<unknown>(storageKey);
  useEffect(() => { job = seen; });
  const { status, busy, error, result } = seen;
  return <li data-busy={busy} data-result={result !== null} data-error={error ?? ""}>{status}</li>;
}

const laboratories = () => [...host.querySelectorAll("li")].map(({ textContent: status, dataset: { busy, result, error } }) => ({ status, busy, result, error }));
const until = async (seen: () => boolean, timeout = 120_000) => {
  await expect.poll(async () => {
    await act(async () => { await delay(20); });
    return seen();
  }, { timeout: hostTime(timeout), interval: 1 }).toBe(true);
};
/** Leave the page alone for longer than two of its questions are apart, and count what it asked. */
async function asked(): Promise<number> {
  await dom.happyDOM.waitUntilComplete();
  const before = requests.length;
  await act(async () => { await delay(1_000); });
  return requests.length - before;
}
/** Wait until the page asks once more. */
async function asksAgain(): Promise<void> {
  const before = requests.length;
  await until(() => requests.length > before);
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  settings.requestHeaders = OWN;
  requests.length = 0;
  const name = ({ method, url }: { method: string; url: string }) => `${method} ${new URL(url).pathname}`;
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push(name(request));
      await pass(name(request), false);
    },
    afterAsyncResponse: async ({ request }) => { await pass(name(request), true); },
  };
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  for (const letGo of holding.splice(0)) letGo();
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

/**
 * Finish a job as the other machine does that has it: through the ledger, in the name of the supervisor that holds it.
 *
 * @param root - The files of the service.
 * @param id - The job.
 * @param result - What it brought.
 */
async function finishElsewhere(root: string, id: string, result: object): Promise<void> {
  const repo = join(import.meta.dirname, "../../..");
  await promisify(execFile)(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", ["-c", [
    "import json, sys",
    "from pathlib import Path",
    "from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger",
    "root, job, result = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])",
    "(owner,) = (row['lease_owner'] for row in StudioJobLedger(root=root).live_rows() if row['job_id'] == job)",
    "ledger = StudioJobLedger(root=root, supervisor=owner)",
    "ledger.transition(job, 'completed', finished_at_utc=ledger.timestamp(), result=result, actor=owner)",
  ].join("\n"), join(root, "jobs"), id, JSON.stringify(result)], { env: { ...process.env, PYTHONPATH: join(repo, "src") } });
}

it("tells that the service lost a job, and goes on asking about one that may still end elsewhere", async () => {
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
  const questions = (id: string) => requests.filter((request) => request === `GET /api/fits/jobs/${id}`).length;
  await until(() => questions(elsewhere) >= 2);
  // One question is all the page has asked about the job that is over, before this case asks for itself.
  expect(questions(here)).toBe(1);
  const { error: reason } = await laboratoryJob(here);
  expect(reason).toMatch(/\S/);
  // The service gives no reason for a job that may still end well where it is.
  expect((await laboratoryJob(elsewhere)).error).toBeNull();
  expect(laboratories()).toEqual([
    { status: "interrupted", busy: "false", result: "false", error: reason },
    { status: "unknown", busy: "false", result: "false", error: "The job may still be running: the service cannot tell its state at the moment." },
  ]);

  await finishElsewhere(lost.root, elsewhere, { fitted: { v_rest: -65 } });
  await until(() => laboratories()[1]?.status !== "unknown");
  expect(laboratories()[1]).toEqual({ status: "completed", busy: "false", result: "true", error: "" });
  expect(await asked()).toBe(0);
});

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
  await asksAgain();

  await act(async () => { await logoutStudioBrowserUser(); });
  await until(() => laboratories()[0]?.status !== "running");
  expect(laboratories()[0]).toMatchObject({ status: "unavailable", busy: "false", result: "false" });
  expect(laboratories()[0]?.error).toMatch(/\S/);
  expect(await asked()).toBe(0);
});

describe("a job of a laboratory", () => {
  let open: CandidateTestServer | undefined;
  let gone = "";
  const SHORT = { generations: 2, population: 8 };
  const show = (...keys: string[]) => {
    act(() => { root.render(<>{keys.map((key, index) => <Laboratory key={index} storageKey={key} />)}</>); });
  };
  /** Have the service finish a short fit. */
  const finishedFit = async (seed: number) => {
    const { job_id } = await submitFit(await fit({ ...SHORT, seed }));
    await jobReaches(() => laboratoryJob(job_id), "completed");
    return job_id;
  };

  beforeAll(async () => {
    const listener = createServer().listen(0, "127.0.0.1");
    await once(listener, "listening");
    gone = `http://127.0.0.1:${String((listener.address() as AddressInfo).port)}`;
    listener.close();
    open = await startCandidateTestServer();
  });
  beforeEach(() => { dom.happyDOM.setURL(open?.origin ?? ""); });
  afterAll(async () => { await open?.stop(); });

  it("the service does not know is told with its reason, and asked for once", async () => {
    const reason = failureText(await laboratoryJob("sj_0000000000000000").catch((error: unknown) => error));
    sessionStorage.setItem("lost", "sj_0000000000000000");
    requests.length = 0;
    show("lost");
    await until(() => job.status !== "recovering");
    expect(laboratories()).toEqual([{ status: "unavailable", busy: "false", result: "false", error: reason }]);
    expect(job.cancel).toBeNull();
    expect(await asked()).toBe(0);
    expect(requests).toEqual(["GET /api/fits/jobs/sj_0000000000000000"]);
  });

  it("is asked for again while the service cannot be reached, until it ends", async () => {
    const { job_id } = await submitFit(await fit({ generations: 4, population: 10 }));
    sessionStorage.setItem("away", job_id);
    dom.happyDOM.setURL(gone);
    show("away");
    await until(() => job.status !== "recovering");
    expect(laboratories()[0]).toMatchObject({ status: "status unavailable; retrying", busy: "true", result: "false" });
    expect(job.error).toMatch(/\S/);
    await asksAgain();
    dom.happyDOM.setURL(open?.origin ?? "");
    await until(() => job.status === "completed");
    expect(laboratories()).toEqual([{ status: "completed", busy: "false", result: "true", error: "" }]);
    expect(job.result).toEqual((await laboratoryJob(job_id)).result);
  });

  it("is submitted once while its submission is on the way, also when the laboratory is closed meanwhile", async () => {
    const request = await fit(SHORT);
    show("once");
    expect(laboratories()).toEqual([{ status: "idle", busy: "false", result: "false", error: "" }]);
    const submission = hold("POST /api/fits/jobs");
    let first: Promise<void> = Promise.resolve();
    act(() => { first = job.start(() => submitFit(request)); });
    expect([job.busy, job.cancel]).toEqual([true, null]);
    await act(async () => { await job.start(() => submitFit(request)); });
    await submission.arrived;
    show();
    submission.letGo();
    await act(async () => { await first; });
    show("once");
    await until(() => job.status === "completed");
    expect([job.id, job.result === null]).toEqual([sessionStorage.getItem("once"), false]);
    expect(requests.filter((request) => request.startsWith("POST"))).toEqual(["POST /api/fits/jobs"]);
  });

  it("goes on when the service refuses to cancel it, and a refusal after its end changes nothing", async () => {
    const { job_id } = await submitFit(await fit({ generations: 20, population: 20 }));
    sessionStorage.setItem("going", job_id);
    show("going");
    await until(() => job.status === "running");
    const { cancel } = job;
    if (cancel === null) throw new Error("A running job cannot be cancelled.");
    // The next question for its state waits, so that its answer cannot take the refusal away before it is read.
    const question = hold(`GET /api/fits/jobs/${job_id}`);
    await question.arrived;
    settings.requestHeaders = [];
    await act(async () => { await cancel(); });
    expect([job.status, job.busy, job.error === null]).toEqual(["running", true, false]);
    question.letGo();

    const second = hold(`POST /api/fits/jobs/${job_id}/cancel`);
    let late: Promise<void> = Promise.resolve();
    act(() => { late = cancel(); });
    await second.arrived;
    await until(() => job.status === "completed", 600_000);
    second.letGo();
    await act(async () => { await late; });
    expect(requests.filter((request) => request.startsWith("POST"))).toHaveLength(3);
    expect([job.status, job.error, job.result === null, job.cancel]).toEqual(["completed", null, false, null]);
  });

  it.each(["its end", "its refusal"])("is left alone by %s when the laboratory has gone on to another job", async (kind) => {
    const other = await finishedFit(1);
    const former = kind === "its end" ? await finishedFit(2) : "sj_0000000000000000";
    sessionStorage.setItem("former", former);
    sessionStorage.setItem("other", other);
    const answer = hold(`GET /api/fits/jobs/${former}`, true);
    show("former");
    await answer.arrived;
    show("other");
    await until(() => job.status === "completed");
    answer.letGo();
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect([job.id, job.status, job.error]).toEqual([other, "completed", null]);
    expect(job.result).toEqual((await laboratoryJob(other)).result);
  });

  it("does not take the result of another job that a gateway sends for its own", async () => {
    const [mine, other] = [await finishedFit(3), await finishedFit(4)];
    let answered = 0;
    // The gateway asks the service for the wrong job once; every answer is the service's own.
    const gateway = createServer((incoming, outgoing) => {
      answered += 1;
      const path = answered === 1 ? incoming.url?.replace(mine, other) : incoming.url;
      incoming.pipe(httpRequest(`${open?.origin ?? ""}${path ?? ""}`, { method: incoming.method }, (answer) => {
        outgoing.writeHead(answer.statusCode ?? 502, answer.headers);
        answer.pipe(outgoing);
      }));
    }).listen(0, "127.0.0.1");
    try {
      await once(gateway, "listening");
      dom.happyDOM.setURL(`http://127.0.0.1:${String((gateway.address() as AddressInfo).port)}`);
      sessionStorage.setItem("mixed", mine);
      show("mixed");
      await until(() => job.status !== "recovering");
      expect([job.status, job.result, job.error]).toEqual(["status unavailable; retrying", null, "The response belongs to a different job."]);
      await until(() => job.status === "completed");
      dom.happyDOM.setURL(open?.origin ?? "");
      expect([job.error, answered]).toEqual([null, 2]);
      expect(job.result).toEqual((await laboratoryJob(mine)).result);
    } finally {
      gateway.closeAllConnections();
      gateway.close();
    }
  });

  it("the service does not admit is told with its reason until the last laboratory of it closes", async () => {
    const nothing: FitRequestBody = { observable: "v", domains: [], fixed: {}, train: [], holdout: [], seed: 1, generations: 2, population: 8 };
    const reason = failureText(await submitFit(nothing).catch((error: unknown) => error));
    show("refused", "refused");
    await act(async () => { await job.start(() => submitFit(nothing)); });
    const told = { status: "idle", busy: "false", result: "false", error: reason };
    expect(laboratories()).toEqual([told, told]);
    show("refused");
    expect(laboratories()).toEqual([told]);
    show();
    show("refused");
    expect(laboratories()).toEqual([{ ...told, error: "" }]);
  });

  it.each([true, false])("called off before it is submitted says why only where the laboratory is still open (closed: %s)", async (closed) => {
    const calledOff = new AbortController();
    show("called-off");
    let pending: Promise<void> = Promise.resolve();
    act(() => {
      pending = job.start(async () => {
        await once(calledOff.signal, "abort");
        calledOff.signal.throwIfAborted();
        return submitFit(await fit(SHORT));
      });
    });
    expect(job.busy).toBe(true);
    if (closed) show();
    await act(async () => { calledOff.abort("Import cancelled before submission"); await pending; });
    if (closed) show("called-off");
    expect([job.status, job.busy, job.error]).toEqual(["idle", false, closed ? null : "Import cancelled before submission"]);
    expect(requests).toEqual([]);
  });
});
