// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio sign-in against the live service, its accounts and the browser's session storage

// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";
import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchStudioAuthSession, setStudioAuthToken } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTH_STORAGE_KEY, unauthenticatedStudioAuthSession } from "../studioAuthSession";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** Every request as it leaves, without the preflight questions a change of address brings, and the token it carries. */
const requests: { call: string; token: string | null }[] = [];
const calls = () => requests.map((request) => request.call);
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;

const LOGIN = "/api/studio/auth/login", LOGOUT = "/api/studio/auth/logout", SESSION = "/api/studio/auth/session";

beforeAll(async () => {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  server = await startCandidateTestServer(password, ["studio.admin"]);
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "OPTIONS") return;
      requests.push({
        call: `${request.method} ${new URL(request.url).pathname}`, token: request.headers.get("authorization"),
      });
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 90_000);

beforeEach(() => {
  dom.happyDOM.setURL(origin);
  sessionStorage.clear();
  setStudioAuthToken(null);
  requests.length = 0;
});

afterEach(() => {
  held = null;
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** The token the browser's session storage holds. */
const storedToken = () => sessionStorage.getItem(STUDIO_AUTH_STORAGE_KEY);

/** The token the page's next request carries. */
async function sentToken(): Promise<string | null> {
  requests.length = 0;
  await fetchStudioAuthSession().catch(() => undefined);
  return requests[0]?.token ?? null;
}

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  return release;
}

/**
 * Wait until the page has made a request.
 *
 * @param call - Its method and path.
 */
const asked = async (call: string) => {
  await expect.poll(() => calls().includes(call), { timeout: 30_000, interval: 20 }).toBe(true);
};

/**
 * The client's own message for a request that fails.
 *
 * @param request - The request.
 * @returns The message.
 */
async function refusalOf(request: () => Promise<unknown>): Promise<string> {
  try { await request(); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error("The request did not fail.");
}

describe("the session check", () => {
  it("asks the server nothing when no token is stored, and reads the user as signed out", async () => {
    useStudioStore.setState({ authSession: { authenticated: true, principal_id: "alice", roles: ["studio.admin"] } });
    setStudioAuthToken("a token of an earlier session");
    await get().loadAuthSession();
    expect(requests).toStrictEqual([]);
    expect(get().authSession).toEqual(unauthenticatedStudioAuthSession());
    expect(await sentToken()).toBeNull();
  }, 60_000);

  it("hands a stored token to the client and loads the session it opens", async () => {
    await get().loginBrowserUser("alice", password);
    const token = storedToken();
    expect(token).not.toBeNull();
    // The page is opened again: only the browser's storage remembers the session.
    useStudioStore.setState(initial, true);
    setStudioAuthToken(null);
    requests.length = 0;
    await get().loadAuthSession();
    expect(requests).toStrictEqual([{ call: `GET ${SESSION}`, token: `Bearer ${token ?? ""}` }]);
    expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "alice", roles: ["studio.admin"] });
    expect(get()).toMatchObject({ authLoading: false, authError: null });
  }, 60_000);

  it("drops a stored token when the session cannot be read, and gives the reason", async () => {
    await get().loginBrowserUser("alice", password);
    dom.happyDOM.setURL(gone);
    const reason = await refusalOf(fetchStudioAuthSession);
    await get().loadAuthSession();
    expect(storedToken()).toBeNull();
    expect(get()).toMatchObject({ authError: reason, authLoading: false });
    expect(get().authSession).toEqual(unauthenticatedStudioAuthSession());
    dom.happyDOM.setURL(origin);
    expect(await sentToken()).toBeNull();
  }, 60_000);

  it("drops a stored token the service does not know, and gives its refusal", async () => {
    sessionStorage.setItem(STUDIO_AUTH_STORAGE_KEY, "unknown");
    setStudioAuthToken("unknown");
    const reason = await refusalOf(fetchStudioAuthSession);
    await get().loadAuthSession();
    expect(storedToken()).toBeNull();
    expect(get().authError).toBe(reason);
  }, 60_000);
});

describe("signing in", () => {
  it("stores the token, hands it to the client, loads the session and then the operator status", async () => {
    await get().loginBrowserUser("alice", password);
    const token = `Bearer ${storedToken() ?? ""}`;
    expect(calls().slice(0, 2)).toStrictEqual([`POST ${LOGIN}`, `GET ${SESSION}`]);
    expect(calls()).toContain("GET /api/studio/operator/status");
    expect(requests.slice(1).map((request) => request.token)).toStrictEqual(requests.slice(1).map(() => token));
    expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "alice", roles: ["studio.admin"] });
    expect(get().operatorStatus).not.toBeNull();
    expect(get()).toMatchObject({ authLoading: false, authError: null });
  }, 60_000);

  it("shows the request as loading until the service answers", async () => {
    useStudioStore.setState({ authError: "earlier" });
    const release = holdAnswer(LOGIN);
    const signingIn = get().loginBrowserUser("alice", password);
    await asked(`POST ${LOGIN}`);
    expect(get()).toMatchObject({ authLoading: true, authError: null });
    release();
    await signingIn;
    expect(get().authLoading).toBe(false);
  }, 60_000);

  it("reports a refused sign-in by the service's reason, and keeps no token", async () => {
    await get().loginBrowserUser("alice", "wrong");
    expect(calls()).toStrictEqual([`POST ${LOGIN}`]);
    expect(get().authError).toMatch(/\S/);
    expect(get().authError).not.toBe("Login failed");
    expect(get().authSession).toEqual(unauthenticatedStudioAuthSession());
    expect(get().authLoading).toBe(false);
    expect(storedToken()).toBeNull();
    expect(await sentToken()).toBeNull();
  }, 60_000);

  it("removes the new token again when the session it should open cannot be read", async () => {
    dom.happyDOM.setURL(gone);
    const reason = await refusalOf(fetchStudioAuthSession);
    dom.happyDOM.setURL(origin);
    requests.length = 0;
    const release = holdAnswer(LOGIN);
    const signingIn = get().loginBrowserUser("alice", password);
    await asked(`POST ${LOGIN}`);
    dom.happyDOM.setURL(gone);
    release();
    await signingIn;
    expect(storedToken()).toBeNull();
    expect(get().authError).toBe(reason);
    expect(calls()).toStrictEqual([`POST ${LOGIN}`, `GET ${SESSION}`]);
    dom.happyDOM.setURL(origin);
    expect(await sentToken()).toBeNull();
  }, 60_000);
});

describe("signing out", () => {
  /** Sign in, start a training run and follow it, with a graph run on screen and its recovery pending. */
  async function followTraining(): Promise<void> {
    await get().loginBrowserUser("alice", password);
    useStudioStore.setState({
      trainingConfig: { ...get().trainingConfig, dataset: "synthetic", epochs: 1 },
      graphJobRecovery: {
        schema_version: "studio.graph.job-recovery.v1", owner: "alice", selectedJobId: null, submission: null,
      },
      graphSimResult: { success: true },
    });
    await get().startTraining();
    expect(get().trainingJobId).not.toBeNull();
    await expect.poll(() => get().trainingJobs.length, { timeout: 30_000, interval: 50 }).toBeGreaterThan(0);
  }

  /** Every state the sign-out must leave, whatever the service answered. */
  function expectSignedOut(): void {
    expect(storedToken()).toBeNull();
    expect(get().authSession).toEqual(unauthenticatedStudioAuthSession());
    expect(get()).toMatchObject({
      authLoading: false,
      trainingJobs: [], trainingJobsError: null, trainingJobsLoading: false,
      trainingJobId: null, trainingStatus: "idle", trainingEpochs: [],
      trainingObservedConfig: null, trainingExperimentKey: null,
      graphJobRecovery: null, graphSimResult: null,
    });
  }

  it("lets go of the training before the service answers, and forgets the session, the token and the jobs", async () => {
    await followTraining();
    const token = storedToken();
    // A list of the runs is on its way while the reader signs out. It must not land any more.
    const releaseList = holdAnswer("/api/training/jobs");
    requests.length = 0;
    const listing = get().loadTrainingJobs();
    await asked("GET /api/training/jobs");
    await expect.poll(() => held, { timeout: 30_000, interval: 20 }).toBeNull();
    useStudioStore.setState({ trainingJobs: [] });
    const releaseLogout = holdAnswer(LOGOUT);
    const signingOut = get().logoutBrowserUser();
    await asked(`POST ${LOGOUT}`);
    expect(get()).toMatchObject({ authLoading: true, graphJobRecovery: null, graphSimResult: null });
    releaseList();
    await listing;
    expect(get().trainingJobs).toStrictEqual([]);
    releaseLogout();
    await signingOut;
    expectSignedOut();
    expect(get().authError).toBeNull();
    expect(await sentToken()).toBeNull();
    // The service has revoked the token, not only the page forgotten it.
    setStudioAuthToken(token);
    expect(await refusalOf(fetchStudioAuthSession)).toMatch(/\S/);
  }, 90_000);

  it("asks for no list of a person's runs when one starts while they sign out", async () => {
    await get().loginBrowserUser("alice", password);
    useStudioStore.setState({ trainingConfig: { ...get().trainingConfig, dataset: "synthetic", epochs: 1 } });
    const releaseStart = holdAnswer("/api/training/start");
    const starting = get().startTraining();
    await expect.poll(() => held, { timeout: 30_000, interval: 20 }).toBeNull();
    const releaseLogout = holdAnswer(LOGOUT);
    const signingOut = get().logoutBrowserUser();
    await asked(`POST ${LOGOUT}`);
    // Until the service has answered the sign-out, the page still has the token and would be given the list.
    expect(storedToken()).not.toBeNull();
    requests.length = 0;
    releaseStart();
    await starting;
    releaseLogout();
    await signingOut;
    await dom.happyDOM.waitUntilComplete();
    expect(calls()).toEqual([]);
    expectSignedOut();
  }, 90_000);

  it("signs out on the page even when the service cannot be reached, and gives the reason", async () => {
    await followTraining();
    dom.happyDOM.setURL(gone);
    await get().logoutBrowserUser();
    expectSignedOut();
    expect(get().authError).toBe(await refusalOf(() => fetch(LOGOUT, { method: "POST" })));
    dom.happyDOM.setURL(origin);
    expect(await sentToken()).toBeNull();
  }, 90_000);
});
