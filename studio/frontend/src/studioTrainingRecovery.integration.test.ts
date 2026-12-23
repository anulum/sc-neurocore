// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — runs of a training service that was lost

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, expect, it } from "vitest";

import { loginStudioBrowserUser } from "./api/adminApi";
import { fetchTrainingJobs, startTraining, type TrainingEpochMetrics } from "./api/client";
import { setStudioAuthToken } from "./api/http";
import { loseServer, startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import { connectStudioTrainingEventSource } from "./studioTrainingStream";
import { trainingRequestBody } from "./trainingRequest";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = crypto.randomUUID();
/** What the runs were started with; the form on the page says something else. */
const recorded = { ...initial.trainingConfig, epochs: 1_000_000, seed: 11, hidden: [16] };
let server: CandidateTestServer | null = null;
/** Two runs of a service that was killed: the workers of one are known to be gone, the other ran on another machine. */
let here = "", elsewhere = "";
/** What the first service told of the first epoch of the run here. */
let told: TrainingEpochMetrics;

/**
 * Open the page of a service and sign in there.
 *
 * @param at - The service.
 */
async function signIn(at: CandidateTestServer): Promise<void> {
  dom.happyDOM.setURL(at.origin);
  setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
}

/** Start a run that goes on until it is stopped, and wait for its first epoch. */
async function runningTraining(): Promise<[job: string, first: TrainingEpochMetrics]> {
  const { job_id } = await startTraining(trainingRequestBody(recorded));
  const first = await new Promise<TrainingEpochMetrics>((resolve, reject) => {
    const events = connectStudioTrainingEventSource(job_id, {
      onEpoch: (epoch) => { events.close(); resolve(epoch); },
      onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
      onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
    });
  });
  return [job_id, first];
}

beforeAll(async () => {
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const lost = server = await startCandidateTestServer(password, ["studio.admin"]);
  await signIn(lost);
  [here, told] = await runningTraining();
  [elsewhere] = await runningTraining();
  await loseServer(lost, elsewhere);
  server = null;
  server = await startCandidateTestServer(password, ["studio.admin"], "host", undefined, undefined, lost.root);
  await signIn(server);
}, 300_000);

afterAll(async () => {
  useStudioStore.setState(initial, true);
  setStudioAuthToken(null);
  settings.requestHeaders = original;
  await server?.stop();
});

it("shows the runs a lost service left behind, with their settings, and leaves the form alone", async () => {
  const kept = await fetchTrainingJobs();
  expect(kept.map(({ job_id, status }) => [job_id, status])).toEqual([[here, "interrupted"], [elsewhere, "unknown"]]);

  await get().loadTrainingJobs();
  expect(get()).toMatchObject({ trainingJobs: kept, trainingJobsError: null, trainingJobId: elsewhere, trainingStatus: "unknown" });
  await get().selectTrainingJob(here);
  await expect.poll(() => get().trainingStatus, { timeout: 30_000, interval: 20 }).toBe("interrupted");
  expect(get()).toMatchObject({ trainingJobId: here, trainingJobsError: null, error: null });
  // What the form leaves open the service settles, and says so.
  expect(initial.trainingConfig.max_grad_norm).toBeUndefined();
  expect(get().trainingObservedConfig).toEqual({ ...recorded, max_grad_norm: 1 });
  expect(get().trainingConfig).toEqual(initial.trainingConfig);
  // The run on screen is not one of the form's settings.
  expect(get().trainingExperimentKey).toBeNull();
  await expect.poll(() => get().trainingEpochs[0], { timeout: 30_000, interval: 20 }).toEqual(told);

  // Every one of these routes asks who is there: the answers above came for the person who signed in.
  const origin = server?.origin ?? "";
  for (const path of ["jobs", `status/${here}`, `stream/${here}`]) {
    expect((await fetch(`${origin}/api/training/${path}`)).status).toBe(401);
  }
}, 60_000);

it("says how a run ended when it is stopped after its end", async () => {
  await get().loadTrainingJobs();
  await get().selectTrainingJob(here);
  await expect.poll(() => get().trainingStatus, { timeout: 30_000, interval: 20 }).toBe("interrupted");
  // The page does not know the end, as when the events were lost with the service.
  useStudioStore.setState({ trainingStatus: "unknown" });
  await get().stopTraining();
  expect(get()).toMatchObject({ trainingJobId: here, trainingStatus: "interrupted", error: null });
}, 60_000);
