// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Weights of one training run given to another on the page, against the live Studio service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
/** A finished run, and one that goes on for as long as these cases take. */
let finished = "", running = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  // One run goes on beside all cases. The service ends a job after five minutes unless told otherwise, and a loaded
  // machine can take longer than that for this file.
  server = await startCandidateTestServer(undefined, undefined, "host", undefined, 3_600);
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(finished), "completed");
  running = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
  await new Promise<void>((resolve, reject) => {
    const events = connectStudioTrainingEventSource(running, {
      onEpoch: () => { events.close(); resolve(); },
      onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
      onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
    });
  });
}, 360_000);

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
  await shows(() => [finished, running].every((run) => [...picker().options].some((option) => option.value === run)));
}, 60_000);

afterEach(async () => {
  root.unmount();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  if (running !== "") await stopTraining(running);
  settings.requestHeaders = headers;
  await server?.stop();
}, 90_000);

/** Wait until the page shows something; the page runs by itself, as it does for a reader. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { timeout: 90_000, interval: 20 }).toBe(true);
}

/** The list of retained runs. */
function picker(): HTMLSelectElement {
  const list = host.querySelector("#training-retained-job");
  if (!(list instanceof HTMLSelectElement)) throw new Error("The page has no list of runs.");
  return list;
}

/** The button with a name. */
function button(name: string): HTMLButtonElement {
  const found = [...host.querySelectorAll("button")].find((candidate) => candidate.textContent.trim() === name);
  if (found === undefined) throw new Error(`The page has no button ${name}.`);
  return found;
}

/** Press a button as the reader does. */
function press(name: string): void {
  expect(button(name).disabled).toBe(false);
  button(name).click();
}

/** Choose a run in the list as the reader does, and wait until the page follows it. */
async function choose(run: string, status: string): Promise<void> {
  picker().value = run;
  picker().dispatchEvent(new Event("change", { bubbles: true }));
  await shows(() => picker().value === run && host.querySelector("[role=status]")?.textContent === `Training ${status}`);
}

/** Restore the weights of the finished run, and see that a run without an end is still missing. */
async function restore(): Promise<void> {
  expect(button("Live attach").disabled).toBe(true);
  await choose(finished, "completed");
  press("Materialize weights");
  await shows(() => host.textContent.includes("studio.training.weight-restore.v1"));
  expect(button("Live attach").disabled).toBe(true);
}

/** Give the restored weights to the run on the page, and read there which run they went to. */
async function give(target: string): Promise<void> {
  // The service takes weights once the process of the run works, which its first epoch shows.
  await shows(() => useStudioStore.getState().trainingEpochs.length > 0);
  press("Live attach");
  await expect.poll(() => useStudioStore.getState().error ?? useStudioStore.getState().trainingWeightLiveAttach, { timeout: 90_000, interval: 20 })
    .toMatchObject({ target_job_id: target, source_job_id: finished });
  expect(host.textContent).toMatch(new RegExp(`Target\\W*${target}\\W*Source\\W*${finished}`));
}

it("gives the restored weights of a finished run to one chosen from the list", async () => {
  await restore();
  await choose(running, "running");
  await give(running);
}, 240_000);

it("gives the restored weights of a finished run to one started after them", async () => {
  await restore();
  useStudioStore.getState().setTrainingConfig("epochs", 1_000_000);
  press("Train");
  await shows(() => host.querySelector("[role=status]")?.textContent === "Training running");
  const started = useStudioStore.getState().trainingJobId ?? "";
  expect([finished, running]).not.toContain(started);
  await give(started);
  await stopTraining(started);
}, 240_000);
