// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of how a training run goes on
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { epochsToContinue } from "../trainingResume";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** Every request of the page as it leaves, by method and path. */
const requests: string[] = [];
let server: CandidateTestServer | undefined;
/** A run that has done two epochs. */
let finished = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => { requests.push(`${request.method} ${new URL(request.url).pathname}`); return Promise.resolve(); },
  };
  finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 2 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(finished), "completed");
}, 360_000);

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
  const picker = () => host.querySelector<HTMLSelectElement>("#training-retained-job");
  await shows(() => [...picker()?.options ?? []].some((option) => option.value === finished));
  const runs = picker();
  if (runs === null) throw new Error("The page has no list of runs.");
  runs.value = finished;
  runs.dispatchEvent(new Event("change", { bubbles: true }));
  await shows(() => host.querySelector("[role=status]")?.textContent === "Training completed" && get().trainingObservedConfig !== null);
  requests.length = 0;
}, 60_000);

afterEach(async () => {
  root.unmount();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
}, 90_000);

/** Wait until the page shows something; the page runs by itself, as it does for a reader. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { timeout: 90_000, interval: 20 }).toBe(true);
}

/** The button with a name. */
function button(name: string): HTMLButtonElement {
  const found = [...host.querySelectorAll("button")].find((candidate) => candidate.textContent.trim() === name);
  if (found === undefined) throw new Error(`The page has no button ${name}.`);
  return found;
}

/** What the page says beside the button that resumes the run. */
const needs = () => host.ownerDocument.getElementById(button("Resume from checkpoint").getAttribute("aria-describedby") ?? "")?.textContent ?? null;

const NEEDS = "This run has done 2 epochs. To resume it, set Epochs to 3 or more.";

it.each([1, 2])("does not resume a run of two epochs with a total of %i, and names the smallest total", async (total) => {
  get().setTrainingConfig("epochs", total);
  await expect.poll(needs, { timeout: 10_000, interval: 20 }).toBe(NEEDS);
  expect(button("Resume from checkpoint").disabled).toBe(true);
  const before = get();
  await get().attachTrainingWeights("exact_resume");
  expect(get()).toEqual({ ...before, error: NEEDS });
  expect(requests).toEqual([]);
}, 60_000);

it("resumes a run of two epochs with a total of three, which trains the third alone", async () => {
  get().setTrainingConfig("epochs", 3);
  await shows(() => !button("Resume from checkpoint").disabled);
  expect(needs()).toBeNull();
  button("Resume from checkpoint").click();
  await expect.poll(() => get().error ?? get().trainingWeightAttach, { timeout: 90_000, interval: 20 })
    .toMatchObject({ mode: "exact_resume", source_job_id: finished });
  expect(needs()).toBeNull();
  await expect.poll(() => get().trainingStatus, { timeout: 150_000, interval: 50 }).toBe("completed");
  expect(get().trainingEpochs.map(({ epoch }) => epoch)).toEqual([2]);
  // It has done three now, and says so.
  await expect.poll(needs, { timeout: 10_000, interval: 20 }).toBe("This run has done 3 epochs. To resume it, set Epochs to 4 or more.");
}, 300_000);

it("starts a new run from the same weights that is shorter than the run they come from", async () => {
  get().setTrainingConfig("epochs", 1);
  await expect.poll(needs, { timeout: 10_000, interval: 20 }).toBe(NEEDS);
  expect(button("Attach (warm-start)").disabled).toBe(false);
  button("Attach (warm-start)").click();
  await expect.poll(() => get().error ?? get().trainingWeightAttach, { timeout: 90_000, interval: 20 })
    .toMatchObject({ mode: "warm_start", source_job_id: finished });
  await expect.poll(() => get().trainingStatus, { timeout: 150_000, interval: 50 }).toBe("completed");
  expect(get().trainingEpochs.map(({ epoch }) => epoch)).toEqual([0]);
}, 300_000);

it("leaves to the service what the page does not know", () => {
  const ran = { ...initial.trainingConfig, epochs: 1 };
  expect(epochsToContinue({ trainingStatus: "completed", trainingObservedConfig: ran, trainingConfig: ran }))
    .toBe("This run has done 1 epoch. To resume it, set Epochs to 2 or more.");
  expect(epochsToContinue({ trainingStatus: "stopped", trainingObservedConfig: ran, trainingConfig: ran })).toBeNull();
  expect(epochsToContinue({ trainingStatus: "completed", trainingObservedConfig: null, trainingConfig: ran })).toBeNull();
});
