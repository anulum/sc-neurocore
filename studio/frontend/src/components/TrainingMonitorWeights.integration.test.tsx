// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Weights of one training run given to another on the page, against the live Studio service

// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchStudioJobArtifact, fetchTrainingStatus, startTraining, stopTraining } from "../api/client";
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
  server = await startCandidateTestServer();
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
});

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
  await shows(() => [finished, running].every((run) => [...picker().options].some((option) => option.value === run)));
});

afterEach(async () => {
  root.unmount();
  await useStudioStore.getState().logoutBrowserUser();
  await dom.happyDOM.waitUntilComplete();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  if (running !== "") await stopTraining(running);
  settings.requestHeaders = headers;
  await server?.stop();
});

/** Wait until the page shows something; the page runs by itself, as it does for a reader. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { interval: 20 }).toBe(true);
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
  await expect.poll(() => useStudioStore.getState().error ?? useStudioStore.getState().trainingWeightLiveAttach, { interval: 20 })
    .toMatchObject({ target_job_id: target, source_job_id: finished });
  expect(host.textContent).toMatch(new RegExp(`Target\\W*${target}\\W*Source\\W*${finished}`));
}

it("gives the restored weights of a finished run to one chosen from the list", async () => {
  await restore();
  await choose(running, "running");
  await give(running);
});

it("gives the restored weights of a finished run to one started after them", async () => {
  await restore();
  useStudioStore.getState().setTrainingConfig("epochs", 1_000_000);
  press("Train");
  await shows(() => host.querySelector("[role=status]")?.textContent === "Training running");
  const started = useStudioStore.getState().trainingJobId ?? "";
  expect([finished, running]).not.toContain(started);
  await give(started);
  await stopTraining(started);
});

it("imports the checkpoint saved by the panel and verifies its registered weights", async () => {
  await choose(finished, "completed");
  const registration = (await fetchTrainingStatus(finished)).artifacts
    ?.find((file) => file.relative_path === "training/model_state.pt");
  if (!registration) throw new Error("The completed run has no registered weights.");
  const weights = await fetchStudioJobArtifact(finished, registration.relative_path);
  const digest = createHash("sha256").update(new Uint8Array(await weights.arrayBuffer())).digest("hex");
  expect(registration.sha256).toBe(digest);
  expect(registration.size_bytes).toBe(weights.size);
  const badge = host.querySelector<HTMLElement>('[role="status"]');
  expect(badge?.style.color).toBe("#4fc3f7");

  const saved: { name: string; text: Promise<string> }[] = [];
  const keep = (event: Event) => {
    const link = event.target;
    if (!(link instanceof HTMLAnchorElement) || link.download === "") return;
    // The real anchor is live only during the click. Keep this test page on the monitor.
    event.preventDefault();
    const contents = resolveObjectURL(link.href);
    if (!contents) throw new Error("The exported checkpoint has no readable bytes.");
    saved.push({ name: link.download, text: contents.text() });
  };
  document.addEventListener("click", keep, true);
  try {
    press("Export checkpoint");
    await expect.poll(() => saved).toHaveLength(1);
  } finally {
    document.removeEventListener("click", keep, true);
  }
  const [file] = saved;
  if (!file) throw new Error("No checkpoint was saved.");
  expect(file.name).toBe(`training_checkpoint_${finished}.json`);
  const json = await file.text;
  expect(JSON.parse(json)).toMatchObject({
    job_id: finished,
    status: "completed",
    weight_checkpoint: { weights_artifact: registration },
  });

  const input = host.querySelector('input[aria-label="Import training checkpoint file"]');
  if (!(input instanceof HTMLInputElement)) throw new Error("Missing checkpoint input.");
  let opened = 0;
  input.addEventListener("click", () => { opened += 1; });
  press("Import checkpoint");
  expect(opened).toBe(1);
  input.dispatchEvent(new Event("change", { bubbles: true }));
  expect(picker().value).toBe(finished);
  expect(host.textContent).not.toContain("Verify weights");

  const transfer = new DataTransfer();
  transfer.items.add(new File([json], file.name, { type: "application/json" }));
  input.files = transfer.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
  await shows(() => host.textContent.includes("Verify weights"));
  expect(host.querySelector('[role="status"]')?.textContent).toBe("Training checkpoint:completed");
  // The checkpoint names the same job as a real option, but the page shows
  // the imported snapshot. No retained run is selected on its behalf.
  expect([...picker().options].map((option) => option.value)).toEqual(expect.arrayContaining([finished, running]));
  expect(picker().value).toBe("");
  expect(picker().selectedOptions[0]?.textContent).toBe("Choose a run");
  const field = (name: string) => [...host.querySelectorAll("span")].find((item) => item.textContent === name)
    ?.nextElementSibling?.textContent;
  expect(field("Registered files")).toBe("unavailable");
  expect(field("Verified")).toBe("pending");

  press("Verify weights");
  await expect.poll(() => field("Verified")).toBe(digest.slice(0, 12));
  expect(useStudioStore.getState()).toMatchObject({
    trainingWeightRestorePlan: { source_job_id: finished, weights_artifact: registration },
    trainingWeightRestoreVerification: { actual_sha256: digest },
    error: null,
  });
});
