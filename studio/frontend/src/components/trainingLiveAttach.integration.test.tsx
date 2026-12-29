// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the page says of weights given to a run that goes on, against the live Studio service

// @vitest-environment happy-dom

import { existsSync } from "node:fs";
import { mkdir, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
import { jobReaches, observeCandidateRequests, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** A finished run, and one that goes on for as long as these cases take. */
let finished = "", running = "";
const { interceptor, holdAnswer, releaseAnswers } = observeCandidateRequests();
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = interceptor;
  finished = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1 }))).job_id;
  await jobReaches(() => fetchTrainingStatus(finished), "completed");
  running = (await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 1_000_000 }))).job_id;
});

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
  await shows(() => get().trainingJobs.length > 1);
  await get().selectTrainingJob(finished);
  await get().materializeTrainingWeights();
  expect(get()).toMatchObject({ error: null, trainingWeightMaterialization: { source_job_id: finished } });
});

afterEach(async () => {
  releaseAnswers();
  root.unmount();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  if (running !== "") await stopTraining(running);
  settings.interceptor = original.interceptor;
  settings.requestHeaders = original.headers;
  await server?.stop();
});

/** The request that gives weights to a run that goes on. */
const GIVE = "POST /api/studio/training/weight-restore/attach/live";

/** Wait until the page shows something; the page runs by itself, as it does for a reader. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { interval: 20 }).toBe(true);
}

/** What the page says of the weights that the run on it was given. */
function said(): string {
  return [...host.querySelectorAll("[role=status]")].at(-1)?.textContent ?? "";
}

/** Follow the run that goes on until its process works, which its first epoch on the page shows. */
async function follow(run: string): Promise<void> {
  await get().selectTrainingJob(run);
  await shows(() => get().trainingEpochs.length > 0);
}

/** Press "Live attach" as the reader does. */
function give(): void {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent.trim() === "Live attach");
  expect(button?.disabled).toBe(false);
  button?.click();
}

/** Put a command where the process of the run looks for one when an epoch begins. */
async function command(run: string, text: string): Promise<void> {
  const job = join(server?.root ?? "", "jobs", run), folder = join(job, ".studio_control");
  await shows(() => existsSync(job));
  await mkdir(folder, { recursive: true });
  await writeFile(join(folder, "damaged.tmp"), text);
  await rename(join(folder, "damaged.tmp"), join(folder, "command.json"));
}

it("says before which epoch the run took them", async () => {
  await follow(running);
  expect(said()).toBe("");
  give();
  await shows(() => /^Live attach ?taken before epoch \d+Target/.test(said()));
  expect(said()).toContain(`${running}Source${finished}`);
  expect(get()).toMatchObject({ error: null, trainingStatus: "running" });

  // Whoever comes back to the run reads it as well, without the request.
  await get().selectTrainingJob(finished);
  await shows(() => said() === "");
  await follow(running);
  await shows(() => /^Live attach ?taken before epoch \d+$/.test(said()));
});

it.each([
  ["cannot read", "{", "invalid_command", "the run could not read the request"],
  ["cannot use", JSON.stringify({
    action: "attach_weights", restore_plan: {}, architecture_fingerprint: "", weights_seed_path: "gone", metadata_seed_path: "gone",
  }), "incompatible", "they do not fit this run"],
])("says why the run refused what it %s, and that it goes on", async (_, text, word, reason) => {
  await follow(running);
  await command(running, text);
  // The page first reads again what the run said in the cases before; none of that has this word.
  await shows(() => get().trainingLiveAttachOutcome?.refusal === word);
  const epoch = get().trainingLiveAttachOutcome?.epoch ?? -1;
  await shows(() => said() === `Live attachrefused before epoch ${String(epoch)}: ${reason}. The run goes on with its own weights.`);
  await shows(() => (get().trainingEpochs.at(-1)?.epoch ?? -1) > epoch);
  expect(get()).toMatchObject({ error: null, trainingStatus: "running" });
});

it("keeps what the run said before the service's answer was read", async () => {
  await follow(running);
  await command(running, "{");
  await shows(() => said().includes("refused before epoch"));
  const answer = holdAnswer(GIVE);
  give();
  await answer.answered;
  await shows(() => said().includes("taken before epoch"));
  expect(get().trainingWeightLiveAttach).toBeNull();
  const outcome = get().trainingLiveAttachOutcome;
  answer.release();
  await shows(() => get().trainingWeightLiveAttach !== null);
  expect(get().trainingLiveAttachOutcome).toEqual(outcome);
  expect(said()).toContain(`Target${running}`);
});

it("says nothing of them beside another run that was chosen meanwhile", async () => {
  await follow(running);
  const answer = holdAnswer(GIVE);
  const given = get().liveAttachTrainingWeights();
  await answer.answered;
  await get().selectTrainingJob(finished);
  answer.release();
  await given;
  expect(get()).toMatchObject({ error: null, trainingJobId: finished, trainingWeightLiveAttach: null, trainingLiveAttachOutcome: null });
  await shows(() => said() === "");
});

it("leaves out what the run before says of its own while another one is being chosen", async () => {
  // The process of a run looks for a command when an epoch begins, long after the page has put one there.
  get().setTrainingConfig("epochs", 1);
  await get().startTraining();
  const told = get().trainingJobId ?? "";
  await command(told, "{");
  await shows(() => get().trainingLiveAttachOutcome !== null && get().trainingStatus === "completed");

  // The page follows the run again, and its events are kept from it until the reader has begun to choose another one.
  const events = `GET /api/training/stream/${told}`, page = holdAnswer(events);
  await get().selectTrainingJob(told);
  expect(get().trainingLiveAttachOutcome).toBeNull();
  await page.answered;
  // Whoever asks for the same events after the page has them after the page.
  const observer = holdAnswer(events), heard: string[] = [];
  const ended = new Promise<string>((resolve) => {
    connectStudioTrainingEventSource(told, {
      onEpoch: () => undefined, onLiveAttach: ({ refusal }) => { heard.push(refusal ?? "taken"); },
      onDisconnected: () => { resolve("lost"); }, onError: resolve, onTerminal: resolve,
    });
  });
  await observer.answered;
  const status = holdAnswer(`GET /api/training/status/${finished}`), choosing = get().selectTrainingJob(finished);
  await status.answered;
  page.release();
  observer.release();
  expect(await ended).toBe("completed");
  expect(heard).toEqual(["invalid_command"]);
  expect(get()).toMatchObject({ trainingJobId: told, trainingLiveAttachOutcome: null });
  status.release();
  await choosing;
  expect(get()).toMatchObject({ error: null, trainingJobId: finished, trainingLiveAttachOutcome: null });
});

it("drops what a run said of earlier ones, and says that it ended before it could take these", async () => {
  // One sample in a batch: the second and last epoch is still going when the weights are delivered.
  get().setTrainingConfig("epochs", 2);
  get().setTrainingConfig("batch_size", 1);
  await get().startTraining();
  await command(get().trainingJobId ?? "", "{");
  await shows(() => said().includes("refused before epoch") && get().trainingEpochs.length > 0);
  give();
  await shows(() => said().startsWith("Live attachrequested for the run's next epochTarget"));
  expect(get().trainingStatus).toBe("running");
  await shows(() => get().trainingStatus === "completed");
  await shows(() => said().startsWith("Live attachnot taken: the run ended before its next epochTarget"));
  expect(get().trainingEpochs.map(({ epoch }) => epoch)).toEqual([0, 1]);
});
