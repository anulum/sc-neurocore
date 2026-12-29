// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — how the training view names the state of a real run

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchStudioJobAtStatusRoute, fetchTrainingStatus, startTraining, submitModelScanJob } from "../api/client";
import { jobReaches, loseServer, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
/** A run that goes on until somebody ends it. */
const endless = { ...initial.trainingConfig, epochs: 1_000_000 };
/** The service: at first one without a run, later the one that came after the loss of a run. */
let server: CandidateTestServer | undefined;
/** A run whose worker is on a machine that cannot be reached. */
let lost = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(async () => {
  useStudioStore.setState({ trainingConfig: endless });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
  await shows(() => announced().length > 0);
});

afterEach(async () => {
  root.unmount();
  // Signing out closes the active stream. Let pending reads finish before clearing the next page.
  await useStudioStore.getState().logoutBrowserUser();
  await dom.happyDOM.waitUntilComplete();
  expect(useStudioStore.getState().trainingJobId).toBeNull();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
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

/** A button of the page, or `undefined` while there is none with this name. */
const button = (name: string) => [...host.querySelectorAll("button")].find((candidate) => candidate.textContent.trim() === name);

/** What the page announces about the state of the run. */
const announced = () => [...host.querySelectorAll('[role="status"]')]
  .map(({ textContent }) => textContent).filter((text) => text.startsWith("Training "));

it("announces each state of a run once, from the start to the stop", async () => {
  // The page opens the latest retained run by itself. This service has none, so nothing but the reader changes the state.
  expect(announced()).toEqual(["Training idle"]);
  const states: string[] = [];
  const watch = new MutationObserver(() => {
    const now = announced().join(" and ");
    if (now !== states.at(-1)) states.push(now);
  });
  watch.observe(host, { characterData: true, childList: true, subtree: true });
  try {
    button("Train")?.click();
    await shows(() => announced().includes("Training running"));
    expect([button("Train"), button("Stop")?.disabled, button("Stop")?.title]).toEqual([undefined, false, "Request cooperative stop"]);
    button("Stop")?.click();
    await shows(() => announced().includes("Training stopped"));
  } finally { watch.disconnect(); }
  // Nowhere two of them, and none a second time.
  expect(new Set(states).size).toBe(states.length);
  expect(states.filter((state) => state === "Training running" || state === "Training stopped")).toEqual(["Training running", "Training stopped"]);
  expect(states.every((state) => /^Training [a-z]+$/.test(state))).toBe(true);
  expect(button("Train")?.disabled).toBe(false);
  // The word "Training" is spoken only; the badge shows the bare state.
  const [state] = [...host.querySelectorAll('[role="status"]')].filter(({ textContent }) => textContent === "Training stopped");
  expect(state?.querySelector(".visually-hidden")?.textContent).toBe("Training ");
  if (!(state instanceof HTMLElement)) throw new Error("Missing stopped badge.");
  expect(state.style.color).toBe("var(--text-muted)");
  const id = useStudioStore.getState().trainingJobId;
  if (id === null) throw new Error("The stopped run has no identity.");
  await expect.poll(async () => (await fetchTrainingStatus(id)).artifacts).toBeInstanceOf(Array);
  const { artifacts } = await fetchTrainingStatus(id);
  if (!artifacts) throw new Error("The service lost the inventory of the stopped run.");
  const files = artifacts.length ? artifacts.map((file) => file.relative_path).join(" / ") : "none registered";
  const label = [...host.querySelectorAll("span")].find((item) => item.textContent === "Registered files");
  await expect.poll(() => label?.nextElementSibling?.textContent).toBe(files);
});

describe("after the loss of a run", () => {
  beforeAll(async () => {
    const first = server;
    if (first === undefined) throw new Error("The service has not started.");
    // Another job is at work beside it, on the machine of the service.
    const [run, scan] = await Promise.all([startTraining(trainingRequestBody(endless)), submitModelScanJob()]);
    lost = run.job_id;
    await jobReaches(() => fetchTrainingStatus(lost), "running");
    await jobReaches(() => fetchStudioJobAtStatusRoute(scan.status_route), "running");
    await loseServer(first, lost);
    server = await startCandidateTestServer(undefined, undefined, "host", undefined, undefined, first.root);
    dom.happyDOM.setURL(server.origin);
  });

  beforeEach(async () => {
    // It is the latest run, so the page opens it; what a case does comes after that.
    await shows(() => announced().includes("Training unknown"));
  });

  it("tells a layer that hardly fires from a silent one, and a small loss from none", async () => {
    const epoch = {
      epoch: 0, train_loss: 0.0000312, train_accuracy: 0.0004, val_loss: 0, val_accuracy: 0.9375,
      layer_spike_rates: { "lifs.0": 0.1674, "lifs.1": 0.00031, "lifs.2": 0 }, param_snapshot: { "lifs.0.beta": 0.00042 },
    };
    useStudioStore.setState({ trainingEpochs: [epoch] });
    await shows(() => host.textContent.includes("Layer Spike Rates"));
    for (const text of ["lifs.016.7%", "lifs.10.03%", "lifs.20.0%", "beta: 0.00042", "Train Loss: 0.0000312", "Val Loss: 0.0000",
      "Train Acc: 0.04%", "Val Acc: 93.8%"]) expect(host.textContent).toContain(text);
  });

  it("neither stops nor replaces a run of which nobody knows whether it goes on", async () => {
    expect([...picker().options].find(({ value }) => value === lost)?.textContent).toBe(`${lost} · unknown`);
    picker().value = lost;
    picker().dispatchEvent(new Event("change", { bubbles: true }));
    await shows(() => announced().includes("Training unknown"));
    expect(host.textContent).toContain("Run status is uncertain; refresh runs to reconnect");
    const badge = host.querySelector<HTMLElement>('[role="status"]');
    expect(badge?.style.color).toBe("#ffc107");
    const label = [...host.querySelectorAll("span")].find((item) => item.textContent === "Registered files");
    expect(label?.nextElementSibling?.textContent).toBe("unavailable");
    expect(button("Train")).toBeUndefined();
    expect([button("Stop")?.disabled, button("Stop")?.title]).toEqual([true, "Refresh to confirm the run before stopping"]);
    expect(button("Resume from checkpoint")?.disabled).toBe(true);
  });
});
