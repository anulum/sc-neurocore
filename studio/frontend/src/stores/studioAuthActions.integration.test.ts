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

import { downloadTrainingCheckpoint, fetchStudioAuthSession, fetchTrainingStatus, setStudioAuthToken, startTraining, stopTraining } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTH_STORAGE_KEY, unauthenticatedStudioAuthSession } from "../studioAuthSession";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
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
/** Keeps the page's next request for a path on its way to the service, once set, until released. */
let onItsWay: { path: string; until: Promise<void> } | null = null;

const IMPORT = "/api/import-trace", LOGIN = "/api/studio/auth/login", LOGOUT = "/api/studio/auth/logout", SESSION = "/api/studio/auth/session";

beforeAll(async () => {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  // One run goes on beside the last cases. The service ends a job after five minutes unless told otherwise, and a loaded
  // machine can take longer than that for them.
  server = await startCandidateTestServer(password, ["studio.admin"], "host", undefined, 3_600);
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "OPTIONS") return;
      requests.push({
        call: `${request.method} ${new URL(request.url).pathname}`, token: request.headers.get("authorization"),
      });
      if (onItsWay?.path !== new URL(request.url).pathname) return;
      const { until } = onItsWay;
      onItsWay = null;
      await until;
    },
    // Only the way of a real request and the delivery of a real answer take longer; neither is changed.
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
  onItsWay = null;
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
 * Keep the page's next request for a path on its way.
 *
 * @param path - The path.
 * @returns Lets the request reach the service.
 */
function holdRequest(path: string): () => void {
  let release: () => void = () => undefined;
  onItsWay = { path, until: new Promise((resolve) => { release = resolve; }) };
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
    // Of the training, only the form and the lists it offers are nobody's; a field added later is a run's until it is named here.
    const form = ["trainingConfig", "trainingSurrogates", "trainingSurrogatesError", "trainingTargetProfiles", "trainingTargetProfilesError"];
    const ofRuns = (state: object) => Object.fromEntries(Object.entries(state).filter(([key]) => key.startsWith("training") && !form.includes(key)));
    expect(ofRuns(get())).toEqual(ofRuns(initial));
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
    // What the page says of a run it was asked for in vain is the person's as well.
    await get().selectTrainingJob(randomUUID());
    expect(get().trainingJobsError).toMatch(/\S/);
    dom.happyDOM.setURL(gone);
    await get().logoutBrowserUser();
    expectSignedOut();
    expect(get().authError).toBe(await refusalOf(() => fetch(LOGOUT, { method: "POST" })));
    dom.happyDOM.setURL(origin);
    expect(await sentToken()).toBeNull();
  }, 90_000);

  it("forgets the names of the projects, the kept and the deleted ones", async () => {
    await get().loginBrowserUser("alice", password);
    for (const name of ["kept", "thrown-away"]) await get().saveProjectToServer(name);
    await get().deleteServerProject("thrown-away", null);
    expect(get().serverProjects.map((project) => project.name)).toContain("kept");
    expect(get().deletedProjects.map((project) => project.name)).toContain("thrown-away");
    useStudioStore.setState({
      serverProjectsError: "The list is out of date.", deletedProjectsError: "So is this one.", projectOpenNotice: 'The project "kept" was not opened.',
    });
    get().writeReviewComment({ body: "Not sent yet" });
    expect(Object.values(get().reviewDrafts)).toMatchObject([{ body: "Not sent yet" }]);
    await get().logoutBrowserUser();
    expect(get()).toMatchObject({
      serverProjects: [], serverProjectsError: null, deletedProjects: [], deletedProjectsError: null, projectOpenNotice: null, reviewDrafts: {},
    });
  }, 60_000);

  it("lets neither a list of projects, nor a project, nor the refusal of one arrive after it", async () => {
    await get().loginBrowserUser("alice", password);
    await get().saveProjectToServer("kept");
    for (const [path, action] of [
      ["/api/project/list", get().listServerProjects],
      ["/api/project/deleted", get().listDeletedServerProjects],
      ["/api/project/load/kept", () => get().loadProjectFromServer("kept")],
      ["/api/project/load/never-saved", () => get().loadProjectFromServer("never-saved")],
    ] as const) {
      await get().loginBrowserUser("alice", password);
      useStudioStore.setState({ projectRevision: null });
      const release = holdAnswer(path);
      const late = action();
      await expect.poll(() => held, { timeout: 30_000, interval: 20 }).toBeNull();
      await get().logoutBrowserUser();
      const left = get();
      release();
      await late;
      expect(get(), path).toBe(left);
    }
  }, 60_000);

  describe("with runs on the page", () => {
    const RESTORE = "/api/studio/training/weight-restore", LIVE = "/api/studio/training/weight-restore/attach/live";
    const CRITERION = { metric: "val_accuracy", threshold: 0, rationale: "Any accuracy will do." } as const;
    /** A finished run with weights, and one that goes on for as long as these cases take. */
    let source = "", running = "";

    beforeAll(async () => {
      dom.happyDOM.setURL(origin);
      await get().loginBrowserUser("alice", password);
      const settled = trainingRequestBody({ ...initial.trainingConfig, epochs: 1 });
      source = (await startTraining(settled)).job_id;
      await jobReaches(() => fetchTrainingStatus(source), "completed");
      running = (await startTraining({ ...settled, epochs: 1_000_000 })).job_id;
      await new Promise<void>((resolve, reject) => {
        const events = connectStudioTrainingEventSource(running, {
          onEpoch: () => { events.close(); resolve(); },
          onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
          onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
        });
      });
    }, 360_000);

    beforeEach(async () => {
      await get().loginBrowserUser("alice", password);
      await get().loadTrainingJobs();
    }, 60_000);

    afterAll(async () => {
      dom.happyDOM.setURL(origin);
      await get().loginBrowserUser("alice", password);
      await stopTraining(running);
    }, 60_000);

    /** See that the page shows what a case is about, and that nothing of it is left once the person has signed out. */
    async function signOutWith(...fields: (keyof typeof initial)[]): Promise<void> {
      expect(get().error).toBeNull();
      for (const field of fields) expect(get()[field], field).not.toBeNull();
      await get().logoutBrowserUser();
      expectSignedOut();
    }

    it("forgets the verdict of a run and its conversion", async () => {
      await get().selectTrainingJob(source);
      get().setTrainingConfig("epochs", 1);
      get().setTrainingConfig("model_kind", "qcfs_conversion");
      get().setTrainingConfig("preregistration", { ...CRITERION, metric: "conversion_accuracy_drop", threshold: 1 });
      await get().startTraining();
      await expect.poll(() => get().trainingPreregistrationVerdict, { timeout: 240_000, interval: 50 }).not.toBeNull();
      await signOutWith("trainingPreregistrationVerdict", "trainingConversionResult");
    }, 270_000);

    it("forgets a checkpoint and the verification of its weights", async () => {
      await get().importTrainingCheckpointText(downloadTrainingCheckpoint(source).then((checkpoint) => checkpoint.text()));
      await get().verifyTrainingWeightRestoreArtifact();
      await signOutWith("trainingWeightRestorePlan", "trainingWeightRestoreVerification");
    }, 60_000);

    it("forgets restored weights and the runs they were given to", async () => {
      await get().selectTrainingJob(source);
      await get().materializeTrainingWeights();
      get().setTrainingConfig("epochs", 1);
      await get().attachTrainingWeights();
      await signOutWith("trainingWeightMaterialization", "trainingWeightAttach");

      await get().loginBrowserUser("alice", password);
      await get().loadTrainingJobs();
      await get().selectTrainingJob(source);
      await get().materializeTrainingWeights();
      await get().selectTrainingJob(running);
      await get().liveAttachTrainingWeights();
      await signOutWith("trainingWeightLiveAttach");
    }, 270_000);

    it("forgets as well what is asked for while it is on its way to the service", async () => {
      await get().saveProjectToServer("kept");
      for (const [path, action] of [
        ["/api/project/list", get().listServerProjects],
        ["/api/project/deleted", get().listDeletedServerProjects],
        ["/api/project/load/kept", () => get().loadProjectFromServer("kept")],
        ["/api/training/jobs", get().loadTrainingJobs],
        [`/api/training/status/${source}`, () => get().selectTrainingJob(source)],
        [RESTORE, get().materializeTrainingWeights],
      ] as const) {
        await get().loginBrowserUser("alice", password);
        await get().loadTrainingJobs();
        useStudioStore.setState({ projectRevision: null, trainingJobId: source });
        requests.length = 0;
        const arrive = holdRequest(LOGOUT);
        const signingOut = get().logoutBrowserUser();
        await asked(`POST ${LOGOUT}`);
        // The service still knows the person, so it answers; the answer comes once they are gone.
        const release = holdAnswer(path);
        const late = action();
        await expect.poll(() => held, { timeout: 90_000, interval: 20 }).toBeNull();
        arrive();
        await signingOut;
        const left = get();
        release();
        await late;
        expect(get(), path).toBe(left);
        expectSignedOut();
      }
    }, 120_000);

    it.each([
      ["a trace", Array.from({ length: 12 }, (_, i) => String(i - 60)).join("\n")],
      ["the refusal of one", Array.from({ length: 12 }, (_, i) => i % 2 === 0 ? "1e308" : "-1e308").join("\n")],
    ])("gives nobody %s whose import was running when they left, or begins while they leave", async (_, csv) => {
      await get().loginBrowserUser("alice", password);
      const release = holdAnswer(IMPORT);
      const running = get().importCSV(csv);
      await expect.poll(() => held, { timeout: 90_000, interval: 20 }).toBeNull();
      const arrive = holdRequest(LOGOUT);
      const signingOut = get().logoutBrowserUser();
      await asked(`POST ${LOGOUT}`);
      const leaving = get();
      expect(leaving.signedOut).toBe(true);
      release();
      await running;
      expect(get()).toBe(leaving);
      const releaseSecond = holdAnswer(IMPORT);
      const begun = get().importCSV(csv);
      await expect.poll(() => held, { timeout: 90_000, interval: 20 }).toBeNull();
      arrive();
      await signingOut;
      const left = get();
      releaseSecond();
      await begun;
      expect(get()).toBe(left);
      expect(get()).toMatchObject({ importedTrace: null, error: null, signedOut: true });

      // The same import is answered, or refused, for the person who stays.
      useStudioStore.setState(initial, true);
      await get().loginBrowserUser("alice", password);
      await get().importCSV(csv);
      expect([get().importedTrace === null, get().error === null]).toEqual(csv.includes("e308") ? [true, false] : [false, true]);
    }, 120_000);

    it("gives a late answer on weights to nobody, also when the same run is on the page again", async () => {
      await get().selectTrainingJob(source);
      await get().materializeTrainingWeights();
      await get().selectTrainingJob(running);
      const release = holdAnswer(LIVE);
      const late = get().liveAttachTrainingWeights();
      await expect.poll(() => held, { timeout: 90_000, interval: 20 }).toBeNull();
      await get().logoutBrowserUser();
      await get().loginBrowserUser("alice", password);
      await get().loadTrainingJobs();
      await get().selectTrainingJob(running);
      release();
      await late;
      expect(get()).toMatchObject({ error: null, trainingJobId: running, trainingWeightLiveAttach: null });
    }, 270_000);

    it("lets no late answer bring them back, nor a late refusal", async () => {
      /** Sign out while the answer to an action is on its way, and let it arrive after that. */
      async function signOutBefore(path: string, action: () => Promise<void>): Promise<void> {
        const release = holdAnswer(path);
        const late = action();
        await expect.poll(() => held, { timeout: 90_000, interval: 20 }).toBeNull();
        await get().logoutBrowserUser();
        release();
        await late;
        expectSignedOut();
        expect(get().error).toBeNull();
        await get().loginBrowserUser("alice", password);
        await get().loadTrainingJobs();
        await get().selectTrainingJob(source);
      }

      await get().selectTrainingJob(source);
      await signOutBefore(RESTORE, get().materializeTrainingWeights);
      const forgotten = "sj_0000000000000000";
      useStudioStore.setState({ trainingJobId: forgotten });
      await signOutBefore(RESTORE, get().materializeTrainingWeights);

      const checkpoint = await (await downloadTrainingCheckpoint(source)).text();
      for (const job of [source, forgotten]) {
        await get().importTrainingCheckpointText(checkpoint);
        const plan = get().trainingWeightRestorePlan;
        if (plan === null) throw new Error("The checkpoint has no weights.");
        useStudioStore.setState({ trainingWeightRestorePlan: { ...plan, source_job_id: job } });
        await signOutBefore(`/api/studio/jobs/${job}/artifacts/${plan.weights_artifact.relative_path}`, get().verifyTrainingWeightRestoreArtifact);
      }

      await get().selectTrainingJob(source);
      await get().materializeTrainingWeights();
      const restored = get().trainingWeightMaterialization;
      await get().selectTrainingJob(running);
      await signOutBefore(LIVE, get().liveAttachTrainingWeights);
      useStudioStore.setState({ trainingJobId: source, trainingWeightMaterialization: restored });
      await signOutBefore(LIVE, get().liveAttachTrainingWeights);

      const saved: string[] = [];
      const watch = (event: Event) => {
        if (!(event.target instanceof HTMLAnchorElement) || event.target.download === "") return;
        event.preventDefault();
        saved.push(event.target.download);
      };
      document.addEventListener("click", watch, true);
      try {
        await get().exportTrainingCheckpoint();
        expect(saved).toEqual([`training_checkpoint_${source}.json`]);
        await signOutBefore(`/api/training/checkpoint/${source}`, get().exportTrainingCheckpoint);
        useStudioStore.setState({ trainingJobId: forgotten });
        await signOutBefore(`/api/training/checkpoint/${forgotten}`, get().exportTrainingCheckpoint);
        // Neither the file nor the refusal reaches whoever sits at the page after the sign-out.
        expect(saved).toHaveLength(1);
      } finally { document.removeEventListener("click", watch, true); }
    }, 270_000);
  });
});
