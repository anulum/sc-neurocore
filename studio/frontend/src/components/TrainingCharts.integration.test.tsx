// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the charts of a real training run and the numbers beside them

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { fetchTrainingStatus, startTraining } from "../api/client";
import type { TrainingEpochMetrics } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { trainingRequestBody } from "../trainingRequest";
import TrainingMonitor from "./TrainingMonitor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The runs by the number of their epochs. */
const runs = new Map<number, string>();
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  for (const epochs of [1, 3]) {
    const { job_id: job } = await startTraining(trainingRequestBody({ ...initial.trainingConfig, epochs }));
    await jobReaches(() => fetchTrainingStatus(job), "completed");
    runs.set(epochs, job);
  }
}, 360_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<TrainingMonitor />);
});

afterEach(async () => {
  root.unmount();
  await dom.happyDOM.abort();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = originalHeaders;
  await server?.stop();
}, 90_000);

/** Choose a run in the page's own list and wait for its charts. */
async function open(epochs: number): Promise<TrainingEpochMetrics[]> {
  const job = runs.get(epochs) ?? "";
  const picker = () => host.querySelector<HTMLSelectElement>("#training-retained-job");
  await expect.poll(() => [...picker()?.options ?? []].some(({ value }) => value === job), { timeout: 90_000, interval: 20 }).toBe(true);
  const list = picker();
  if (list === null) throw new Error("The page has no list of runs.");
  list.value = job;
  list.dispatchEvent(new Event("change", { bubbles: true }));
  await expect.poll(() => get().trainingEpochs.length, { timeout: 90_000, interval: 20 }).toBe(epochs);
  await expect.poll(() => host.querySelectorAll("svg[role=img]").length, { timeout: 10_000, interval: 20 }).toBe(2);
  return get().trainingEpochs;
}

/** The chart of a metric. */
function chart(name: string): Element {
  const found = host.querySelector(`svg[aria-label^="${name} by epoch"]`);
  if (found === null) throw new Error(`The page has no chart of ${name}.`);
  return found;
}

/** The numbers beside the vertical axis of a chart, each with the height of its mark. */
const marks = (svg: Element) => [...svg.querySelectorAll("[data-axis=y]")].map((mark) => ({
  text: mark.querySelector("text")?.textContent ?? "", y: Number(mark.querySelector("line")?.getAttribute("y1")),
}));

/** The points of a chart's lines. */
const points = (svg: Element) => [...svg.querySelectorAll("path")].map((line) =>
  (line.getAttribute("d") ?? "").slice(1).split(" L").map((point) => point.split(",").map(Number)));

it.each([
  ["loss", ["train_loss", "val_loss"]],
  ["accuracy", ["train_accuracy", "val_accuracy"]],
] as const)("gives each mark of the %s its own number, which is the value drawn at its height", async (name, keys) => {
  const epochs = await open(3);
  const svg = chart(name), numbered = marks(svg);
  expect(numbered.length).toBeGreaterThanOrEqual(2);
  expect(new Set(numbered.map(({ text }) => text)).size).toBe(numbered.length);

  const values = keys.flatMap((key) => epochs.map((epoch) => epoch[key]));
  const heights = points(svg).flat().map(([, y = Number.NaN]) => y);
  expect(heights).toHaveLength(values.length);
  const low = Math.min(...values), high = Math.max(...values), bottom = Math.max(...heights), top = Math.min(...heights);
  for (const { text, y } of numbered) {
    expect(Number(text)).toBeGreaterThanOrEqual(low);
    expect(Number(text)).toBeLessThanOrEqual(high);
    // A tenth of a pixel, to which the lines are written, is less than a hundredth of the axis.
    expect(Math.abs(low + ((bottom - y) / (bottom - top)) * (high - low) - Number(text))).toBeLessThan((high - low) / 100);
  }
}, 150_000);

it("draws a run of one epoch as a point for each of its values", async () => {
  const [epoch] = await open(1);
  expect(epoch?.train_loss).not.toBe(epoch?.val_loss);
  for (const name of ["loss", "accuracy"]) {
    const drawn = [...chart(name).querySelectorAll("circle")].map((point) => ["cx", "cy"].map((place) => Number(point.getAttribute(place))));
    expect(drawn).toHaveLength(2);
    expect(drawn.flat().every(Number.isFinite)).toBe(true);
    expect(points(chart(name))).toEqual([]);
  }
  const [trained = 0, validated = 0] = [...chart("loss").querySelectorAll("circle")].map((point) => Number(point.getAttribute("cy")));
  // The greater loss is drawn higher.
  expect(trained < validated).toBe((epoch?.train_loss ?? 0) > (epoch?.val_loss ?? 0));
}, 150_000);
