// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live operator refresh ownership at the browser store
// @vitest-environment happy-dom

import { randomBytes } from "node:crypto";
import type { Window } from "happy-dom";
import { expect, it } from "vitest";
import { buildAdminShellModel } from "../src/adminShell";
import type { AnalysisJobReceipt, StudioJobRecord } from "../src/api/types";
import { useStudioStore } from "../src/stores/studio";
import { startCandidateTestServer } from "../src/candidateTestServer";

it("withdraws readiness on logout with an accepted refresh in flight and reloads it on sign-in", async () => {
  const password = randomBytes(32).toString("base64url");
  const server = await startCandidateTestServer(password, ["studio.admin"]);
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const originalInterceptor = settings.interceptor;
  const originalHeaders = settings.requestHeaders;
  const initial = useStudioStore.getState();
  const get = useStudioStore.getState;
  const replies = new Map<string, number>();
  let release!: () => void;
  const delivery = new Promise<void>((resolve) => { release = resolve; });
  let refresh: Promise<void> | undefined;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    await get().loginBrowserUser("alice", password);
    expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "alice" });
    expect(get().operatorStatus).not.toBeNull();

    // Allow the real API to answer normally and pause only browser-side delivery.
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response: delivered }) => {
        const path = new URL(request.url).pathname;
        replies.set(path, delivered.status);
        if (path === "/api/studio/operator/status") await delivery;
      },
    };
    refresh = get().loadOperatorStatus();
    await expect.poll(() => [
      replies.get("/api/studio/operator/status"), replies.get("/api/studio/jobs"),
    ], { timeout: 15_000 }).toEqual([200, 200]);
    await get().logoutBrowserUser();
    expect(get().authSession?.authenticated).toBe(false);
    expect(get()).toMatchObject({ operatorStatus: null, jobStatus: null, jobRecords: [] });
    release();
    await refresh;
    expect(get()).toMatchObject({ operatorStatus: null, jobStatus: null, jobRecords: [], auditLoading: false });

    settings.interceptor = originalInterceptor;
    await get().loginBrowserUser("alice", password);
    expect(get().authSession?.authenticated).toBe(true);
    expect(get().operatorStatus).not.toBeNull();
    await get().logoutBrowserUser();
  } finally {
    release();
    await refresh;
    settings.interceptor = originalInterceptor;
    settings.requestHeaders = originalHeaders;
    await server.stop();
    useStudioStore.setState(initial, true);
  }
}, 65_000);

it("shows the admitted catalogue job and replaces its running label with the worker finish time", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const originalUrl = window.location.href;
  const settings = dom.happyDOM.settings.fetch;
  const originalHeaders = settings.requestHeaders;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    const response = await fetch(server.origin + "/api/analysis/jobs", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ analysis: "simulate", payload: { name: "AiharaMapNeuron",
        dt: 0.1, current: 0.125, duration: 1 } }),
    });
    expect(response.status).toBe(200);
    const receipt = await response.json() as Pick<AnalysisJobReceipt, "job" | "job_id" | "status_route">;
    const row = (record: StudioJobRecord) => buildAdminShellModel({
      ...useStudioStore.getState(), jobRecords: [record],
    }).jobRecords[0];
    expect(row(receipt.job)).toMatchObject({ jobId: receipt.job_id, finishedAt: "running" });

    const read = async () => {
      const reply = await fetch(server.origin + receipt.status_route);
      expect(reply.status).toBe(200);
      return await reply.json() as StudioJobRecord;
    };
    await expect.poll(async () => (await read()).status, { timeout: 45_000 }).toBe("completed");
    const completed = await read();
    expect(completed.finished_at_utc).toBeTruthy();
    expect(row(completed)).toMatchObject({
      jobId: receipt.job_id, status: "completed", finishedAt: completed.finished_at_utc,
    });
    expect(completed.result).toMatchObject({ n_steps: 10, dt: 0.1 });
  } finally {
    settings.requestHeaders = originalHeaders;
    dom.happyDOM.setURL(originalUrl);
    await server.stop();
  }
}, 75_000);
