// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the marks for what the network and the training view have drawn

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act, type ReactElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining, type TrainingEpochMetrics } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import NetworkCanvas from "./NetworkCanvas";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** A run of two epochs that has ended. */
let run = "";
/** What the run reported. */
const epochs: TrainingEpochMetrics[] = [];
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const { job_id } = await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs: 2 }));
  await new Promise<void>((resolve, reject) => {
    const events = connectStudioTrainingEventSource(job_id, {
      onEpoch: (epoch) => { epochs.push(epoch); },
      onTerminal: () => { events.close(); resolve(); },
      onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
      onError: (message) => { reject(new Error(message)); },
    });
  });
  // The last event comes before the service has recorded the end, and the training view lists what is recorded.
  await jobReaches(() => fetchTrainingStatus(job_id), "completed");
  run = job_id;
}, 300_000);

beforeEach(() => {
  // The page has followed the run to its end. With no run on it, the training view would choose this one, drop the epochs
  // that a case shows and ask for them again, and no case waits until they have come.
  useStudioStore.setState({ trainingJobId: run, trainingStatus: "completed" });
  performance.clearMarks();
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await close();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = headers;
  await server?.stop();
});

/** How often a view has marked that it drew. */
const marks = (name: string) => performance.getEntriesByName(`studio:${name}`, "mark").length;

/** Close the view, and let its last requests come to their end. */
async function close(): Promise<void> {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
}

/**
 * Draw a view, and wait until the service has answered what it asked for.
 *
 * @param view - The view.
 */
async function show(view: ReactElement): Promise<void> {
  await act(async () => { root.render(view); await dom.happyDOM.waitUntilComplete(); });
}

/** What the view shows. React gives each opened view its own ids. */
const drawn = () => host.innerHTML.replace(/_r_[0-9a-z]+_/g, "");

/**
 * Close the view that is open, and draw one from its beginning.
 *
 * @param view - The view to draw.
 * @returns What it shows.
 */
async function opened(view: ReactElement): Promise<string> {
  await close();
  performance.clearMarks();
  root = createRoot(host);
  await show(view);
  return drawn();
}

/**
 * Draw a view in a browser that keeps no marks. A page without User Timing has no such method; this DOM has it, so it is
 * taken away for the drawing. The other cases of this file read the real marks.
 *
 * @param view - The view.
 * @returns What it shows.
 */
async function withoutMarks(view: ReactElement): Promise<string> {
  Object.defineProperty(performance, "mark", { configurable: true, value: undefined });
  try {
    return await opened(view);
  } finally {
    Reflect.deleteProperty(performance, "mark");
  }
}

it("marks a network each time that it is drawn anew, and none while there is none", async () => {
  await show(<NetworkCanvas />);
  expect([get().graphPopulations, marks("network-drawn")]).toEqual([[], 0]);
  await act(() => get().addPopulation("excitatory"));
  await act(() => get().addPopulation("inhibitory"));
  expect(get().graphPopulations).toHaveLength(2);
  expect(marks("network-drawn")).toBe(2);
  await show(<NetworkCanvas />);
  expect(marks("network-drawn")).toBe(2);
  const [first] = get().graphPopulations;
  act(() => { get().updatePopulation(first?.id ?? "", { position: { x: 240, y: 10 } }); });
  expect(marks("network-drawn")).toBe(3);
  act(() => { host.querySelector<HTMLButtonElement>("button[aria-pressed]")?.click(); });
  expect(host.querySelector("table")).not.toBeNull();
  expect(marks("network-drawn")).toBe(4);
}, 60_000);

it("marks the charts of a training once for each new epoch", async () => {
  expect(epochs.map(({ epoch }) => epoch)).toEqual([0, 1]);
  await show(<TrainingMonitor />);
  expect(marks("training-chart-drawn")).toBe(0);
  for (const [seen, expected] of [[1, 1], [1, 1], [2, 2]] as const) {
    act(() => { useStudioStore.setState({ trainingEpochs: epochs.slice(0, seen) }); });
    expect(marks("training-chart-drawn")).toBe(expected);
  }
}, 60_000);

it("shows the same views in a browser without such marks", async () => {
  await act(() => get().addPopulation("excitatory"));
  useStudioStore.setState({ trainingEpochs: epochs });
  for (const [view, name] of [[<NetworkCanvas key="network" />, "network-drawn"], [<TrainingMonitor key="training" />, "training-chart-drawn"]] as const) {
    // The first opening asks the service for what the view needs; the two that are compared have it from the start.
    await opened(view);
    const [usual, marked] = [await opened(view), marks(name)];
    expect(marked).toBeGreaterThan(0);
    expect(await withoutMarks(view)).toBe(usual);
    expect(marks(name)).toBe(0);
  }
}, 90_000);
