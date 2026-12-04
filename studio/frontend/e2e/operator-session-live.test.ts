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
